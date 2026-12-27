//
//  NFKMLXNeuralG2PTraining.swift
//  InferKitMLX
//
//  Training the pronunciation model on a lexicon: the cross-entropy of each phoneme given the word and the phonemes before it.
//  The model is this package's own and has no published checkpoint, so a consumer trains it, on CMUdict or on their own words.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// A word and how it is said.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXPronunciation: Sendable, Equatable {
    public var word: String
    /// The symbols, each one of the model's phoneme symbols.
    public var phonemes: [String]

    public init(word: String, phonemes: [String]) {
        self.word = word
        self.phonemes = phonemes
    }

    /// Reads a lexicon in CMUdict's format: a word, white space, and its phonemes on each line.
    ///
    /// A line that starts with `;;;` or `#` is a comment, and so is what follows ` #`. `WORD(2)` is another pronunciation of
    /// `WORD`. An entry whose first character is not a letter, such as a punctuation mark's name, is left out.
    public static func lexicon(contentsOf url: URL) throws -> [NFKMLXPronunciation] {
        let data = try Data(contentsOf: url)
        guard let text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .isoLatin1) else {
            throw NFKMLXError.unsupportedInput
        }
        return text.split(whereSeparator: \.isNewline).compactMap { line in
            guard let first = line.first, first.isLetter else {
                return nil
            }
            let entry = line.range(of: " #").map { line[..<$0.lowerBound] } ?? line
            let fields = entry.split(whereSeparator: \.isWhitespace).map(String.init)
            guard fields.count > 1 else {
                return nil
            }
            let word = fields[0].prefix { $0 != "(" }
            return NFKMLXPronunciation(word: word.lowercased(), phonemes: Array(fields.dropFirst()))
        }
    }
}

/// The objective the pronunciation model trains against.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXNeuralG2PObjective {
    /// The cross-entropy of each target, a mean over the ones `mask` holds: what torch's `cross_entropy` gives with the padding
    /// ignored.
    ///
    /// - Parameters:
    ///   - logits: `[N, T, phonemes]`.
    ///   - targets: `[N, T]` ids.
    ///   - mask: `[N, T]`, true where a row holds a target.
    public static func loss(logits: MLXArray, targets: MLXArray, mask: MLXArray) -> MLXArray {
        let known = mask.asType(.float32)
        let probabilities = logSoftmax(logits.asType(.float32), axis: -1)
        let chosen = takeAlong(probabilities, targets.expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
        return -(chosen * known).sum() / known.sum()
    }
}

extension NFKMLXG2PNet {

    /// The logits `[N, T, phonemes]` that follow each of `phonemes`, for words padded to one length.
    ///
    /// `mask` is `[N, S]`, true where a row holds a letter.
    func logits(graphemes: MLXArray, mask: MLXArray, phonemes: MLXArray) -> MLXArray {
        let rows = graphemes.dim(0), letters = graphemes.dim(1), heads = configuration.heads
        let hidden = MLX.where(mask, MLXArray(Float(0)), MLXArray(Float(-1e9))).reshaped([rows, 1, 1, letters])
        let letterMask = broadcast(hidden, to: [rows, heads, 1, letters]).reshaped([rows * heads, 1, letters])
        var memory = graphemeEmbedding(graphemes) + NFKMLXWhisperNet.sinusoids(length: letters, channels: configuration.state)
        for block in encoder { memory = block(memory, audio: nil, mask: letterMask) }
        return logits(phonemes: phonemes, memory: memory, memoryMask: letterMask)
    }
}

extension NFKMLXNeuralG2P {

    /// Trains the model on a lexicon, returning the loss from each step.
    ///
    /// The whole path is three calls: `NFKMLXNeuralG2P(phonemeSymbols:)` or ``g2p(weightsURL:phonemeSymbols:)`` to build, this to
    /// train, and `NFKMLXWeights.save(g2p.model, to:)` to write a file `g2pWithWeightsURL:phonemeSymbols:error:` loads. Saved as
    /// `g2p.safetensors` in the FastSpeech2 voice's release directory, it lets the voice read text.
    ///
    /// The model has no published training, so the optimizer's settings are this package's own.
    ///
    /// - Parameters:
    ///   - g2p: the model. Every parameter trains.
    ///   - pronunciations: one batch per step. Words may differ in length within a batch. An error it throws ends the run.
    ///   - optimizer: nil uses torch's Adam at `learningRate`, with a rate that climbs over the first tenth of the run and then
    ///     falls linearly to zero.
    ///   - steps: how many updates.
    ///   - clipGradientNorm: bounds the global gradient norm.
    ///   - learningRate: Adam's highest rate. An optimizer passed in carries its own.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil uses the climb and fall above, over the default optimizer.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ g2p: NFKMLXNeuralG2P, pronunciations: @escaping (Int) throws -> [NFKMLXPronunciation], optimizer: Optimizer? = nil,
        learningRate: Float = 1e-3, steps: Int, clipGradientNorm: Float? = 1, accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32, learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        var latest = try g2p.batch(pronunciations(0))
        // The trainer's batches cannot throw, so a bad one ends the run and is reported after it.
        var failure: Error?
        let losses = try NFKMLXFineTune.run(
            g2p.model,
            freezing: { g2p.model.unfreeze() },
            optimizer: optimizer,
            reference: { NFKMLXAdam(learningRate: learningRate) },
            referenceSchedule: { .linearWithWarmup(steps: steps, warmupSteps: steps / 10) },
            steps: steps,
            arrays: { index in
                if index > 0, failure == nil {
                    do {
                        latest = try g2p.batch(pronunciations(index))
                    } catch {
                        failure = error
                    }
                }
                return latest
            },
            loss: { net, arrays in
                NFKMLXNeuralG2PObjective.loss(logits: net.logits(graphemes: arrays[0], mask: arrays[1], phonemes: arrays[2]),
                                              targets: arrays[3], mask: arrays[4])
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
            observer: { step in failure == nil && (observer?(step) ?? true) })
        if let failure {
            throw failure
        }
        return losses
    }

    /// Words and phonemes as the network reads them: the letters and which are letters, the phonemes behind the start token, and
    /// the phonemes before the end token with which of them are phonemes.
    func batch(_ pronunciations: [NFKMLXPronunciation]) throws -> [MLXArray] {
        guard !pronunciations.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a step needs at least one word")
        }
        let configuration = model.configuration
        let spelled = pronunciations.map { Self.graphemeIDs(word: $0.word.lowercased()) }
        let said = try pronunciations.map { entry -> [Int32] in
            let ids = try entry.phonemes.map { symbol -> Int32 in
                guard let id = phonemeID(symbol), id != configuration.startToken, id != configuration.endToken else {
                    throw NFKMLXError.trainingDataMismatch("\"\(symbol)\", in \"\(entry.word)\", is not one of the model's phoneme symbols")
                }
                return Int32(id)
            }
            guard ids.count < configuration.maxLength else {
                throw NFKMLXError.trainingDataMismatch("\"\(entry.word)\" has \(ids.count) phonemes, past the model's \(configuration.maxLength - 1)")
            }
            return ids
        }
        if let index = spelled.firstIndex(where: \.isEmpty) {
            throw NFKMLXError.trainingDataMismatch("\"\(pronunciations[index].word)\" holds no letter")
        }
        let rows = pronunciations.count, letters = spelled.map(\.count).max() ?? 0, length = (said.map(\.count).max() ?? 0) + 1
        let start = Int32(configuration.startToken), end = Int32(configuration.endToken)
        var graphemes = [Int32](), isLetter = [Bool](), inputs = [Int32](), targets = [Int32](), isTarget = [Bool]()
        for (word, phonemes) in zip(spelled, said) {
            let gap = letters - word.count, rest = length - phonemes.count - 1
            graphemes += word.map(Int32.init) + [Int32](repeating: 0, count: gap)
            isLetter += [Bool](repeating: true, count: word.count) + [Bool](repeating: false, count: gap)
            inputs += [start] + phonemes + [Int32](repeating: end, count: rest)
            targets += phonemes + [Int32](repeating: end, count: rest + 1)
            isTarget += [Bool](repeating: true, count: phonemes.count + 1) + [Bool](repeating: false, count: rest)
        }
        return [MLXArray(graphemes, [rows, letters]), MLXArray(isLetter, [rows, letters]), MLXArray(inputs, [rows, length]),
                MLXArray(targets, [rows, length]), MLXArray(isTarget, [rows, length])]
    }

    /// Trains the model on a lexicon file and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `g2pWithWeightsURL:phonemeSymbols:error:` loads the result with the same symbols. Blocking; call it off the
    /// main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: a file an earlier run wrote, or nil to start from random weights.
    ///   - lexiconURL: a lexicon in CMUdict's format. See ``NFKMLXPronunciation/lexicon(contentsOf:)``.
    ///   - phonemeSymbols: the symbol of each phoneme id. The first two are the start and end tokens. For the FastSpeech2 voice
    ///     they are its `vocab.json` in the order of its ids.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:lexiconURL:phonemeSymbols:options:outputURL:error:)
    public static func fineTune(weightsURL: URL?, lexiconURL: URL, phonemeSymbols: [String],
                                options: NFKMLXNeuralG2PFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        let known = Set(phonemeSymbols), lexicon = try NFKMLXPronunciation.lexicon(contentsOf: lexiconURL)
            .filter { entry in entry.phonemes.allSatisfy(known.contains) }
        guard !lexicon.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("\(lexiconURL.lastPathComponent) holds no word said in the given phoneme symbols")
        }
        let g2p = try weightsURL.map { try Self.g2p(weightsURL: $0, phonemeSymbols: phonemeSymbols) }
            ?? NFKMLXNeuralG2P(phonemeSymbols: phonemeSymbols)
        let sampler = NFKMLXBatchSampler(count: lexicon.count, batchSize: max(options.batchSize, 1), seed: options.seed)
        let losses = try fineTune(g2p, pronunciations: { step in sampler.indices(forStep: step).map { lexicon[$0] } },
                                  learningRate: options.learningRate, steps: options.steps)
        try NFKMLXWeights.save(g2p.model, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

/// The settings of a pronunciation run from Objective-C.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXNeuralG2PFineTuneOptions)
public final class NFKMLXNeuralG2PFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 20_000
    /// How many words each step reads.
    @objc public var batchSize = 128
    /// Adam's highest rate.
    @objc public var learningRate: Float = 1e-3
    /// Seeds the order of the words.
    @objc public var seed: UInt64 = 0
}
