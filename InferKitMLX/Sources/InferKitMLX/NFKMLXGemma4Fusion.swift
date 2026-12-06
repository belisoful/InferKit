//
//  NFKMLXGemma4Fusion.swift
//  InferKitMLX
//
//  The multimodal fusion that joins the Gemma 4 vision and audio towers to the text decoder: a tower's
//  soft tokens are projected into the language model's space by a `Gemma4MultimodalEmbedder`, and the
//  projected tokens replace the text embeddings at the placeholder positions the tokenizer emitted for
//  the image or audio.
//
//  The embedder and the splice are the novel pieces and are verified here. Running the whole chain end
//  to end (image/audio to an answer) additionally needs the released tri-modal weights — the vision and
//  audio towers, the embedders, and the E-series decoder together — which the text-only E2B release does
//  not carry; the components are each at reference parity.
//

import Foundation
import CoreGraphics
import MLX
import MLXNN

/// Projects a tower's soft tokens into the language model's embedding space: a scale-free RMS norm,
/// then a bias-free linear projection to the text hidden size.
public final class NFKMLXGemma4MultimodalEmbedder: Module {
    @ModuleInfo(key: "embedding_projection") var projection: Linear
    let epsilon: Float

    public init(multimodalHidden: Int, textHidden: Int, eps: Float = 1e-6) {
        _projection.wrappedValue = Linear(multimodalHidden, textHidden, bias: false)
        epsilon = eps
        super.init()
    }

    public func callAsFunction(_ softTokens: MLXArray) -> MLXArray {
        projection(NFKReferenceRounding.scaledNorm(softTokens, weight: nil, eps: epsilon))
    }
}

/// The splice that fuses projected soft tokens into a text embedding sequence.
public enum NFKMLXGemma4Fusion {
    /// Replaces the embeddings at the placeholder positions with the projected soft tokens, in order.
    /// `textEmbeddings` is `[1, sequence, hidden]`, `softTokens` is `[count, hidden]`, and
    /// `isPlaceholder` marks the sequence positions that carry a soft token (their count must equal
    /// `softTokens`'s). This is the same `where`-over-a-gathered-index splice the SmolVLM fusion uses. The
    /// soft tokens take the text embeddings' type, as the reference casts them.
    public static func fuse(textEmbeddings: MLXArray, softTokens: MLXArray,
                            isPlaceholder: [Bool]) -> MLXArray {
        let sequence = isPlaceholder.count
        let hidden = textEmbeddings.shape[textEmbeddings.ndim - 1]
        let flatSoft = softTokens.reshaped([-1, hidden])

        var featureIndex = [Int32](repeating: 0, count: sequence)
        var placeholder = [Float](repeating: 0, count: sequence)
        var counter: Int32 = 0
        for position in 0 ..< sequence where isPlaceholder[position] {
            featureIndex[position] = counter
            counter += 1
            placeholder[position] = 1
        }
        let gathered = flatSoft.take(MLXArray(featureIndex), axis: 0).asType(textEmbeddings.dtype)  // [sequence, hidden]
        let mask = MLXArray(placeholder).reshaped([sequence, 1]) .> 0
        let text = textEmbeddings.reshaped([sequence, hidden])
        return MLX.where(mask, gathered, text).reshaped([1, sequence, hidden])
    }
}

/// An image as the Gemma 4 vision tower reads it: its patches, their positions, the soft tokens it yields, and
/// a digest of its pixels.
typealias NFKGemma4PreparedImage = (pixels: MLXArray, positions: MLXArray, count: Int, digest: UInt64)

/// The full `Gemma4ForConditionalGeneration` chain: an image and/or audio and a token sequence with
/// placeholder tokens in, a generated continuation out. It processes the image and audio into the
/// towers, projects their soft tokens into the decoder's space, splices them at the placeholder
/// positions, and runs the E-series decoder over the fused embeddings.
///
/// The fused prompt prefills the decoder's key-value cache, and each generated token, which is text, then
/// runs alone through it. The whole numeric path is verified only once the
/// released tri-modal weights are available; every component it chains is at reference parity.
public final class NFKMLXGemma4ConditionalGeneration {
    private let decoder: NFKMLXGemmaNet
    private let visionTower: NFKMLXGemma4VisionNet?
    private let visionEmbedder: NFKMLXGemma4MultimodalEmbedder?
    private let audioTower: NFKMLXGemma4AudioNet?
    private let audioEmbedder: NFKMLXGemma4MultimodalEmbedder?
    private let imageProcessor: NFKMLXGemma4ImageProcessor
    private let featureExtractor: NFKMLXGemma4AudioFeatureExtractor
    private let imageTokenId: Int
    private let audioTokenId: Int
    private let padTokenId: Int
    private let stopTokens: Set<Int>

    public init(decoder: NFKMLXGemmaNet,
                visionTower: NFKMLXGemma4VisionNet? = nil,
                visionEmbedder: NFKMLXGemma4MultimodalEmbedder? = nil,
                audioTower: NFKMLXGemma4AudioNet? = nil,
                audioEmbedder: NFKMLXGemma4MultimodalEmbedder? = nil,
                imageProcessor: NFKMLXGemma4ImageProcessor = NFKMLXGemma4ImageProcessor(),
                featureExtractor: NFKMLXGemma4AudioFeatureExtractor = NFKMLXGemma4AudioFeatureExtractor(),
                imageTokenId: Int, audioTokenId: Int, padTokenId: Int, stopTokens: Set<Int> = []) {
        self.decoder = decoder
        self.visionTower = visionTower
        self.visionEmbedder = visionEmbedder
        self.audioTower = audioTower
        self.audioEmbedder = audioEmbedder
        self.imageProcessor = imageProcessor
        self.featureExtractor = featureExtractor
        self.imageTokenId = imageTokenId
        self.audioTokenId = audioTokenId
        self.padTokenId = padTokenId
        self.stopTokens = stopTokens
    }

    /// The main embeddings for a token sequence, with the image and audio soft tokens spliced in at
    /// their placeholder positions. A caller with pre-computed soft tokens can splice them directly;
    /// this is the seam the generation loop reuses each step.
    public func fusedEmbeddings(tokens: [Int], visionSoftTokens: MLXArray?,
                                audioSoftTokens: MLXArray?) -> (embeddings: MLXArray, tokens: MLXArray) {
        // A placeholder is embedded as the pad token; the soft token replaces it afterward.
        let padded = tokens.map { ($0 == imageTokenId || $0 == audioTokenId) ? padTokenId : $0 }
        let ids = MLXArray(padded.map(Int32.init)).reshaped([1, padded.count])
        var embeddings = decoder.embed(ids)
        if let visionSoftTokens {
            embeddings = NFKMLXGemma4Fusion.fuse(textEmbeddings: embeddings, softTokens: visionSoftTokens,
                                                 isPlaceholder: tokens.map { $0 == imageTokenId })
        }
        if let audioSoftTokens {
            embeddings = NFKMLXGemma4Fusion.fuse(textEmbeddings: embeddings, softTokens: audioSoftTokens,
                                                 isPlaceholder: tokens.map { $0 == audioTokenId })
        }
        return (embeddings, ids)
    }

    /// The projected vision soft tokens for an image, `[count, hidden]`, or nil when no vision tower is
    /// configured.
    ///
    /// @discussion `count` is the image's own soft tokens: `(rows / k) · (columns / k)` for the resized
    /// patch grid and the pooling kernel `k`, which is the count the release's processor writes
    /// placeholders for. The pooled cells only the processor's padding reaches are dropped, as the
    /// reference's `Gemma4VisionModel` strips them after its pooler.
    public func visionSoftTokens(for image: CGImage) -> MLXArray? {
        prepared(image, by: imageProcessor).flatMap(visionSoftTokens(prepared:))
    }

    /// An image as the vision tower reads it: its patches and their positions, how many soft tokens it yields
    /// (the pooled cells a patch reaches, known before the tower runs), and a digest of its pixels; nil when no
    /// vision tower is configured. `softTokenBudget` replaces the processor's budget for this image; one
    /// outside ``NFKMLXGemma4ImageProcessor/supportedSoftTokenBudgets`` throws.
    func preparedImage(_ image: CGImage, softTokenBudget: Int? = nil) throws -> NFKGemma4PreparedImage? {
        prepared(image, by: try imageProcessor.budgeted(softTokenBudget))
    }

    private func prepared(_ image: CGImage, by processor: NFKMLXGemma4ImageProcessor) -> NFKGemma4PreparedImage? {
        guard let visionTower else { return nil }
        let (pixels, positions) = processor.process(image)
        let kernel = visionTower.configuration.poolingKernelSize
        let count = Self.pooledCells(positionIds: positions, kernel: kernel,
                                     cellCount: pixels.shape[0] / (kernel * kernel)).count
        return (pixels, positions, count, NFKMLXVisionImage.digest(of: pixels))
    }

    /// The projected vision soft tokens of a prepared image, `[count, hidden]`.
    func visionSoftTokens(prepared: NFKGemma4PreparedImage) -> MLXArray? {
        guard let visionTower, let visionEmbedder else { return nil }
        let (pixels, positions) = (prepared.pixels, prepared.positions)
        let soft = visionTower.softTokens(pixels.reshaped([1, pixels.shape[0], pixels.shape[1]]),
                                          positionIds: positions.reshaped([1, positions.shape[0], 2]))
        let projected = visionEmbedder(soft).reshaped([-1, decoderHidden])
        let kept = Self.pooledCells(positionIds: positions, kernel: visionTower.configuration.poolingKernelSize,
                                    cellCount: projected.dim(0))
        guard kept.count < projected.dim(0) else { return projected }
        return projected.take(MLXArray(kept), axis: 0)
    }

    /// The pooled cells at least one patch averages into, ascending: the reference pooler's mask, which
    /// keeps a cell whose one-hot column is not all zero. A cell is `x / k + (maxX + 1) / k · (y / k)` for
    /// a patch at `(x, y)`; a padding patch `(-1, -1)` is clamped to `(0, 0)` and lands in cell 0, as in
    /// the reference.
    static func pooledCells(positionIds: MLXArray, kernel: Int, cellCount: Int) -> [Int32] {
        let flat = positionIds.asType(.int32).asArray(Int32.self).map { max(Int($0), 0) }
        let xs = stride(from: 0, to: flat.count, by: 2).map { flat[$0] }
        let ys = stride(from: 1, to: flat.count, by: 2).map { flat[$0] }
        let columnsPerRow = ((xs.max() ?? 0) + 1) / kernel
        var reached = [Bool](repeating: false, count: cellCount)
        for (x, y) in zip(xs, ys) {
            let cell = x / kernel + columnsPerRow * (y / kernel)
            if cell < cellCount {
                reached[cell] = true
            }
        }
        return reached.indices.filter { reached[$0] }.map(Int32.init)
    }

    /// The projected audio soft tokens for a waveform, or nil when no audio tower is configured.
    public func audioSoftTokens(for waveform: [Float]) -> MLXArray? {
        preparedAudio(waveform)?.soft
    }

    /// A clip's projected soft tokens and a digest of the features the tower read; nil when no audio tower is
    /// configured.
    func preparedAudio(_ waveform: [Float]) -> (soft: MLXArray, digest: UInt64)? {
        guard let audioTower, let audioEmbedder else { return nil }
        let features = featureExtractor.features(waveform)
        let encoded = audioTower(features.reshaped([1, features.shape[0], features.shape[1]]))
        return (audioEmbedder(encoded).reshaped([-1, decoderHidden]), NFKMLXVisionImage.digest(of: features))
    }

    private var decoderHidden: Int { decoder.configuration.hiddenSize }

    /// The towers and embedders the chain holds, which a description of the model counts.
    var towerModules: [Module] { [visionTower, visionEmbedder, audioTower, audioEmbedder].compactMap { $0 } }

    /// The placeholder ids an image's and a clip's soft tokens take in a prompt.
    var placeholderIds: (image: Int, audio: Int) { (imageTokenId, audioTokenId) }

    /// Greedy generation from an image and/or audio and a placeholder-carrying prompt, through the decoder's
    /// cache: the prompt, its soft tokens spliced in, prefills it, and each new token runs alone. The prompt
    /// carries one image placeholder per ``visionSoftTokens(for:)`` token and one audio placeholder per
    /// ``audioSoftTokens(for:)`` token.
    public func generate(promptTokens: [Int], image: CGImage? = nil, waveform: [Float]? = nil,
                         maxTokens: Int = 64) -> [Int] {
        guard maxTokens > 0 else { return [] }
        let visionSoft = image.flatMap(visionSoftTokens)
        let audioSoft = waveform.flatMap(audioSoftTokens)
        let (embeddings, ids) = fusedEmbeddings(tokens: promptTokens, visionSoftTokens: visionSoft,
                                                audioSoftTokens: audioSoft)
        let cached = NFKMLXGemmaLanguage.cachedGeneration(decoder)
        let cache = cached.makeCache()
        var logits = cached.prefill(ids.asArray(Int32.self).map(Int.init), embeddings: embeddings, cache: cache)
        var produced = [Int]()
        for index in 0 ..< maxTokens {
            let next = logits.argMax(axis: -1).item(Int.self)
            if stopTokens.contains(next) { break }
            produced.append(next)
            guard index + 1 < maxTokens else { break }
            logits = cached.step(MLXArray(Int32(next)), cache: cache)
        }
        return produced
    }
}
