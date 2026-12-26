//
//  NFKMLXNeuralG2P.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXNN

// A neural grapheme-to-phoneme model: a compact encoder-decoder transformer (reusing the Whisper
// transformer block) that maps a word's letters to its phonemes. It needs no external dependency, so it
// is the in-toolkit phonemizer path for text-to-speech (the espeak path is `NFKMLXEspeakPhonemizer`).
// No checkpoint is published: `NFKMLXNeuralG2PTraining.swift` trains one on a lexicon such as CMUdict, and
// the phoneme symbols are the caller's.

/// Neural G2P dimensions and special tokens.
public struct NFKMLXG2PConfiguration: Sendable {
    public var graphemeVocab: Int = 40
    public var phonemeVocab: Int = 80
    public var state: Int = 128
    public var heads: Int = 4
    public var encoderLayers: Int = 2
    public var decoderLayers: Int = 2
    public var maxLength: Int = 64
    public var startToken: Int = 0
    public var endToken: Int = 1
    public init() {}
}

/// The encoder-decoder G2P network.
public final class NFKMLXG2PNet: Module {
    @ModuleInfo(key: "grapheme_embedding") var graphemeEmbedding: Embedding
    @ModuleInfo(key: "phoneme_embedding") var phonemeEmbedding: Embedding
    @ModuleInfo(key: "encoder") var encoder: [NFKWhisperBlock]
    @ModuleInfo(key: "decoder") var decoder: [NFKWhisperBlock]
    @ModuleInfo(key: "ln") var ln: LayerNorm

    let configuration: NFKMLXG2PConfiguration

    init(_ configuration: NFKMLXG2PConfiguration) {
        self.configuration = configuration
        _graphemeEmbedding.wrappedValue = Embedding(embeddingCount: configuration.graphemeVocab, dimensions: configuration.state)
        _phonemeEmbedding.wrappedValue = Embedding(embeddingCount: configuration.phonemeVocab, dimensions: configuration.state)
        _encoder.wrappedValue = (0 ..< configuration.encoderLayers).map { _ in NFKWhisperBlock(state: configuration.state, heads: configuration.heads, cross: false) }
        _decoder.wrappedValue = (0 ..< configuration.decoderLayers).map { _ in NFKWhisperBlock(state: configuration.state, heads: configuration.heads, cross: true) }
        _ln.wrappedValue = LayerNorm(dimensions: configuration.state)
    }

    func encode(_ graphemes: MLXArray) -> MLXArray {
        var x = graphemeEmbedding(graphemes) + NFKMLXWhisperNet.sinusoids(length: graphemes.shape[1], channels: configuration.state)
        for block in encoder { x = block(x, audio: nil, mask: nil) }
        return x
    }

    /// Greedy grapheme-id sequence → phoneme-id sequence (start token excluded).
    func phonemeIDs(for graphemeIDs: [Int]) -> [Int] {
        guard !graphemeIDs.isEmpty else { return [] }
        let graphemes = MLXArray(graphemeIDs.map { Int32($0) }).reshaped([1, graphemeIDs.count])
        let memory = encode(graphemes)

        var tokens = [configuration.startToken]
        for _ in 0 ..< configuration.maxLength {
            let tokenArray = MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count])
            let logits = logits(phonemes: tokenArray, memory: memory, memoryMask: nil)
            let next = logits[0, tokens.count - 1].argMax().item(Int.self)
            if next == configuration.endToken { break }
            tokens.append(next)
        }
        return Array(tokens.dropFirst())
    }

    /// The logits that follow each phoneme, given the encoded letters.
    func logits(phonemes: MLXArray, memory: MLXArray, memoryMask: MLXArray?) -> MLXArray {
        let length = phonemes.dim(1)
        var x = phonemeEmbedding(phonemes) + NFKMLXWhisperNet.sinusoids(length: length, channels: configuration.state)
        let mask = NFKMLXWhisperNet.causalMask(length)
        for block in decoder { x = block(x, audio: memory, mask: mask, audioMask: memoryMask) }
        return ln(x).matmul(phonemeEmbedding.weight.transposed(1, 0))
    }
}

/// The in-toolkit neural phonemizer: text → grapheme ids → the G2P model → phoneme symbols.
@objc(NFKMLXNeuralG2P)
public final class NFKMLXNeuralG2P: NSObject, NFKMLXPhonemizer, @unchecked Sendable {

    private let net: NFKMLXG2PNet
    private let phonemeSymbols: [String]?

    /// - Parameters:
    ///   - configuration: model dimensions and special tokens.
    ///   - phonemeSymbols: maps a phoneme id to its symbol; when nil, ids are returned as strings.
    public init(configuration: NFKMLXG2PConfiguration = NFKMLXG2PConfiguration(), phonemeSymbols: [String]? = nil) {
        self.net = NFKMLXG2PNet(configuration)
        self.phonemeSymbols = phonemeSymbols
        super.init()
    }

    /// Loads a safetensors checkpoint into the model.
    public func loadWeights(from url: URL, remap: (String) -> String = { $0 }) throws {
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: url)
        let raw = checkpoint.arrays
        let mapped = raw.map { key, value in (remap(key), value) }
        try NFKMLXWeights.apply(mapped, to: net)
    }

    /// Each word's phonemes, one word at a time, which is how the model is trained. A punctuation mark after a word answers
    /// itself where it is one of the phoneme symbols, and nothing otherwise.
    public func phonemes(for text: String) -> [String] {
        text.lowercased().split(whereSeparator: \.isWhitespace).flatMap { written -> [String] in
            let said = net.phonemeIDs(for: Self.graphemeIDs(word: String(written))).map(symbol)
            let marks = written.reversed().prefix { !$0.isLetter }.reversed().map(String.init)
            return said + marks.filter { phonemeSymbols?.contains($0) ?? false }
        }
    }

    private func symbol(_ id: Int) -> String {
        guard let phonemeSymbols, phonemeSymbols.indices.contains(id) else {
            return String(id)
        }
        return phonemeSymbols[id]
    }

    /// The id a symbol names, the inverse of what ``phonemes(for:)`` answers.
    func phonemeID(_ symbol: String) -> Int? {
        guard let phonemeSymbols else {
            return Int(symbol).flatMap { (0 ..< net.configuration.phonemeVocab).contains($0) ? $0 : nil }
        }
        return phonemeSymbols.firstIndex(of: symbol).flatMap { $0 < net.configuration.phonemeVocab ? $0 : nil }
    }

    /// The network, which `NFKMLXWeights.save` writes after a run. Introduced in InferKit 0.4.0.
    public var model: NFKMLXG2PNet { net }

    /// The ids of a word from its first letter to its last. What surrounds them, such as a quotation mark, is not spelling.
    static func graphemeIDs(word: String) -> [Int] {
        guard let first = word.firstIndex(where: \.isLetter), let last = word.lastIndex(where: \.isLetter) else {
            return []
        }
        return word[first ... last].unicodeScalars.map(graphemeID)
    }

    /// Grapheme id: `a`–`z` → 1–26, space → 27, everything else → 0.
    static func graphemeID(_ scalar: Unicode.Scalar) -> Int {
        if scalar >= "a", scalar <= "z" { return Int(scalar.value - Unicode.Scalar("a").value) + 1 }
        if scalar == " " { return 27 }
        return 0
    }
}
