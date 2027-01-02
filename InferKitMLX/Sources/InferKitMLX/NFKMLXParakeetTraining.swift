//
//  NFKMLXParakeetTraining.swift
//  InferKitMLX
//
//  Fine-tunes Parakeet-TDT on clips and their transcripts. The objective is NeMo's token-and-duration transducer
//  loss as the releases' own `model_config.yaml` sets it, with the spectrogram masks, the dropout, the optimizer, and
//  the schedule the same files name.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// What a Parakeet fine-tune trains. Introduced in InferKit 0.4.0.
public enum NFKMLXParakeetTrainable: Sendable, Equatable {

    /// The prediction network and the joint, with the 600-million-parameter encoder frozen: new words and names in
    /// speech the release already hears. The encoder runs once a step, outside the pass the gradient takes.
    case transducer

    /// The encoder beside them, for recordings that sound unlike the ones the release was trained on. The encoder's
    /// batch normalizations stay as released: a run reads one clip at a time, whose statistics would replace the ones
    /// inference reads.
    case everything
}

/// The token-and-duration transducer loss Parakeet trains with: the negative log-likelihood of the transcript over
/// every way to emit its tokens and advance through the clip's frames, summed over the batch and divided by its token
/// count (NeMo's `mean_volume`).
///
/// @discussion A step of an alignment emits a token or the blank and advances by one of ``durations``; the blank
/// advances by one frame or more. The token scores are lowered by ``sigma`` (the logit under-normalization of
/// arXiv 2304.06795), so the loss of an utterance sits above its negative log-likelihood by ``sigma`` a step.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXParakeetObjective: Sendable {

    /// The blank's index, which follows the vocabulary.
    public let blank: Int
    /// The frames a step can advance, in the joint's order. 0 and 1 are among them.
    public let durations: [Int]
    /// The amount every token's log-probability is lowered by. The releases train at 0.02.
    public let sigma: Float
    /// How often a group of four clips trains on the plain transducer loss, which reads the token scores alone and
    /// advances a frame at each blank. The releases train at 0.1, NeMo's `omega`.
    public let transducerShare: Float

    /// The objective of a network with `configuration`'s vocabulary and durations.
    public init(configuration: NFKMLXParakeetConfiguration, sigma: Float = 0.02, transducerShare: Float = 0.1) {
        blank = configuration.blank
        durations = configuration.durations
        self.sigma = sigma
        self.transducerShare = transducerShare
    }

    /// One utterance's loss, before the division by its token count.
    ///
    /// - Parameters:
    ///   - logits: the joint's raw logits `[frames, labels + 1, vocabulary + 1 + durations]`.
    ///   - labels: the transcript's token ids `[labels]`.
    public func negativeLogLikelihood(logits: MLXArray, labels: MLXArray) -> MLXArray {
        negativeLogLikelihood(scores: scores(logits: logits, labels: labels))
    }

    /// One utterance's plain transducer loss over the token logits, before the division by its token count.
    public func transducerNegativeLogLikelihood(logits: MLXArray, labels: MLXArray) -> MLXArray {
        transducerNegativeLogLikelihood(scores: scores(logits: logits, labels: labels))
    }

    /// The log-probabilities an alignment reads, `[frames, labels + 1, 2 + durations]`: the blank's, the next label's
    /// (the blank's again in the last column, which no label leaves), and each duration's.
    func scores(logits: MLXArray, labels: MLXArray) -> MLXArray {
        let wide = logits.asType(.float32), count = labels.dim(0)
        let tokens = wide[0..., 0..., 0 ..< (blank + 1)]
        let total = logSumExp(tokens, axis: -1, keepDims: true)
        let next = concatenated([labels.asType(.int32), MLXArray([Int32(blank)])], axis: 0).reshaped([1, count + 1, 1])
        let emitted = takeAlong(tokens, next, axis: 2)
        let skips = wide[0..., 0..., (blank + 1)...]
        return concatenated([tokens[0..., 0..., blank ..< (blank + 1)] - total, emitted - total,
                             skips - logSumExp(skips, axis: -1, keepDims: true)], axis: -1)
    }

    func transducerNegativeLogLikelihood(scores: MLXArray) -> MLXArray {
        let count = scores.dim(1) - 1
        return NFKMLXNemotronASRObjective.negativeLogLikelihood(blanks: scores[0..., 0..., 0],
                                                                emitted: scores[0..., 0 ..< count, 1])
    }

    /// The forward variable `α(t, u)`, the first `u` labels emitted on arrival at frame `t`, a frame at a time.
    ///
    /// @discussion What arrives at frame `t` from earlier frames is a sum over the durations; the labels emitted without
    /// advancing then chain along `u`. With `C` the running sum of their scores, `α(t, ·) = C + logcumsumexp(arrivals − C)`.
    func negativeLogLikelihood(scores: MLXArray) -> MLXArray {
        let frames = scores.dim(0), count = scores.dim(1) - 1
        let blanks = scores[0..., 0..., 0] - sigma, emitted = scores[0..., 0 ..< count, 1] - sigma
        let blankArcs = durations.indices.map { blanks + scores[0..., 0..., 2 + $0] }
        let labelArcs = durations.indices.map { emitted + scores[0..., 0 ..< count, 2 + $0] }
        guard let still = durations.firstIndex(of: 0) else {
            preconditionFailure("a token-and-duration joint holds a duration of 0")
        }
        let advancing = durations.indices.filter { durations[$0] > 0 }
        // Far below any score, and finite: an infinity here would turn the gradient into NaN.
        let unreachable = MLXArray([Float(-1e30)]), zero = MLXArray([Float(0)])
        var alphas = [MLXArray]()
        for frame in 0 ..< frames {
            let chained = concatenated([zero, labelArcs[still][frame].cumsum()], axis: 0)
            guard frame > 0 else {
                alphas.append(chained)
                continue
            }
            var arrivals = [MLXArray]()
            for index in advancing where durations[index] <= frame {
                let origin = frame - durations[index], left = alphas[origin]
                arrivals.append(left + blankArcs[index][origin])
                arrivals.append(concatenated([unreachable, left[0 ..< count] + labelArcs[index][origin]], axis: 0))
            }
            let arrived = logSumExp(MLX.stacked(arrivals), axis: 0)
            alphas.append(chained + (arrived - chained).logCumsumExp(axis: 0))
        }
        let exits = advancing.filter { durations[$0] <= frames }.map { index -> MLXArray in
            let origin = frames - durations[index]
            return alphas[origin][count] + blankArcs[index][origin, count]
        }
        return -logSumExp(MLX.stacked(exits), axis: 0)
    }

    /// The batch's loss: `scores` and the token count of each utterance, `plain` naming the ones that train on the plain
    /// transducer loss.
    func loss(_ utterances: [(scores: MLXArray, plain: Bool)]) -> MLXArray {
        let losses = utterances.map {
            $0.plain ? transducerNegativeLogLikelihood(scores: $0.scores) : negativeLogLikelihood(scores: $0.scores)
        }
        let tokens = utterances.reduce(0) { $0 + $1.scores.dim(1) - 1 }
        return MLX.stacked(losses).sum() / Float(max(tokens, 1))
    }
}

/// One clip and its transcript as a Parakeet fine-tune reads them. ``NFKMLXParakeetExampleReader`` builds one with a
/// release's tokenizer. Introduced in InferKit 0.4.0.
public struct NFKMLXParakeetTrainingExample {
    /// The clip's normalized log-mel features `[1, frames, mels]`.
    public var features: MLXArray
    /// The transcript's token ids, without the blank.
    public var labels: [Int]

    public init(features: MLXArray, labels: [Int]) {
        self.features = features
        self.labels = labels
    }
}

/// Builds training examples with a Parakeet release's tokenizer and front end. Introduced in InferKit 0.4.0.
public struct NFKMLXParakeetExampleReader {
    private let net: NFKMLXParakeetNet
    private let segmenter: NFKMLXSentencePieceSegmenter

    /// A reader for `net` with the SentencePiece model of the release at `releaseURL`, its `.nemo` archive or the
    /// unpacked directory.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a release without a `*_tokenizer.model`, and for one whose
    ///   vocabulary is another size than the network's.
    public init(net: NFKMLXParakeetNet, releaseURL: URL) throws {
        guard let model = try NFKMLXParakeet.member(ofRelease: releaseURL, suffix: "_tokenizer.model") else {
            throw NFKMLXError.unsupportedConfiguration("\(releaseURL.lastPathComponent) holds no *_tokenizer.model")
        }
        try self.init(net: net, segmenter: NFKMLXSentencePieceSegmenter(model: try NFKMLXSentencePieceModel(data: model)))
    }

    init(net: NFKMLXParakeetNet, segmenter: NFKMLXSentencePieceSegmenter) throws {
        guard segmenter.pieceCount == net.configuration.vocabulary else {
            throw NFKMLXError.unsupportedConfiguration(
                "the tokenizer holds \(segmenter.pieceCount) pieces and the network \(net.configuration.vocabulary)")
        }
        self.net = net
        self.segmenter = segmenter
    }

    /// The token ids of a transcript.
    public func labels(for text: String) -> [Int] { segmenter.encode(text) }

    /// An example that teaches the model to answer `text` for a mono clip.
    ///
    /// - Parameters:
    ///   - samples: the clip, from a tenth of a second to 40 seconds, resampled from `sampleRate` to 16 kHz.
    ///   - sampleRate: the rate `samples` was recorded at, in hertz.
    ///   - text: the transcript, written the way the model is to write it; the releases write cased text with
    ///     punctuation.
    ///
    /// - Throws: `NFKMLXError.trainingDataMismatch` for a clip outside those lengths, which NVIDIA's configuration
    ///   leaves out of training, and for a text without a token.
    public func example(samples: [Float], sampleRate: Int, text: String) throws -> NFKMLXParakeetTrainingExample {
        let rate = net.configuration.sampleRate
        let matched = NFKMLXAudioRate.matched(samples, from: sampleRate, to: rate)
        guard matched.count >= rate / 10, matched.count <= 40 * rate else {
            throw NFKMLXError.trainingDataMismatch(
                "the clip lasts \(Float(matched.count) / Float(rate)) seconds; a clip lasts from 0.1 to 40, so cut a longer "
                + "one with its transcript")
        }
        let labels = self.labels(for: text)
        guard !labels.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("the transcript holds no token")
        }
        return NFKMLXParakeetTrainingExample(features: net.frontEnd.features(matched), labels: labels)
    }
}

extension NFKMLXParakeet {

    /// The dropout the releases set throughout the encoder, and in the prediction network and the joint.
    /// Introduced in InferKit 0.4.0.
    @objc public static let referenceEncoderDropout: Float = 0.1
    @objc public static let referenceTransducerDropout: Float = 0.2

    /// The rate `net`'s release names in its `model_config.yaml`: 1e-4 for v2, whose vocabulary holds 1,024 pieces, and
    /// 1e-5 for v3. Introduced in InferKit 0.4.0.
    public static func referenceLearningRate(for net: NFKMLXParakeetNet) -> Float {
        net.configuration.vocabulary > 1024 ? 1e-5 : 1e-4
    }

    /// The releases' optimizer: AdamW with betas (0.9, 0.98) and a weight decay of 0.001.
    ///
    /// @discussion The prediction network's LSTM keeps one bias where PyTorch keeps two that each receive the gradient.
    /// The one steps at twice the rate and half the decay, which moves it as the pair's sum moves.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func referenceOptimizer(for net: NFKMLXParakeetNet, learningRate: Float? = nil) -> Optimizer {
        NFKMLXReferenceOptimizers.adamW(learningRate: learningRate ?? referenceLearningRate(for: net), betas: (0.9, 0.98),
                                        over: net) { key in
            key.contains(".lstm.") && key.hasSuffix(".bias") ? (2, 5e-4) : (1, 1e-3)
        }
    }

    /// The releases' `CosineAnnealing` over a run of `steps`: from `peakRate` down to 1e-6, with no warmup.
    /// Introduced in InferKit 0.4.0.
    public static func referenceSchedule(steps: Int, peakRate: Float) -> NFKMLXLearningRateSchedule {
        .cosine(steps: steps, endScale: min(1e-6 / max(peakRate, 1e-6), 1))
    }

    /// The releases' `spec_augment`: two bands of up to 27 mel bins and ten spans of up to 5% of the clip, set to zero.
    /// Introduced in InferKit 0.4.0.
    public static var referenceAugmentation: NFKMLXVADSpecAugment { NFKMLXCanary.referenceAugmentation }

    // MARK: - Training

    /// Trains a Parakeet network on clips and their transcripts, returning each step's loss.
    ///
    /// @discussion The loss, the masks, the dropout, the optimizer, and the schedule are the releases'. NVIDIA trains
    /// every weight; `.transducer` leaves the encoder as released. The front end adds no dither, which NeMo's adds at 1e-5.
    /// NeMo draws between the two losses once for every four clips, and so does this.
    ///
    /// ``save(_:toDirectoryURL:release:)`` writes the network for ``backend(directoryURL:)``.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(releaseURL:)``.
    ///   - examples: supplies one batch for each index, from ``NFKMLXParakeetExampleReader``.
    ///   - trainable: what the run trains. Freezing is applied here and persists on `net`.
    ///   - objective: the loss; nil is the releases'.
    ///   - augmentation: the masks drawn on each clip's features; nil trains on them unmasked.
    ///   - encoderDropout: the dropout inside the encoder, where it trains.
    ///   - transducerDropout: the dropout after each of the prediction network's layers and before the joint's output.
    ///   - learningRate: AdamW's rate; nil is ``referenceLearningRate(for:)``. Read when `optimizer` is nil.
    ///   - optimizer: replaces ``referenceOptimizer(for:learningRate:)``.
    ///   - steps: how many updates.
    ///   - seed: seeds the masks, the dropout, and the draw between the two losses.
    ///   - clipGradientNorm: the global gradient norm's bound; nil, the releases' setting, clips nothing.
    ///   - recomputesBlocksInBackward: recomputes each encoder layer and each part of the joint in the backward pass,
    ///     which holds one of them at a time.
    ///   - accumulationSteps: how many batches each update averages.
    ///   - precision: the precision the passes compute in.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil uses ``referenceSchedule(steps:peakRate:)`` with the
    ///     reference optimizer, and holds the rate of an `optimizer` of yours.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Minutes long; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXParakeetNet,
        examples: (Int) throws -> [NFKMLXParakeetTrainingExample],
        trainable: NFKMLXParakeetTrainable = .transducer,
        objective: NFKMLXParakeetObjective? = nil,
        augmentation: NFKMLXVADSpecAugment? = referenceAugmentation,
        encoderDropout: Float = referenceEncoderDropout,
        transducerDropout: Float = referenceTransducerDropout,
        learningRate: Float? = nil,
        optimizer: Optimizer? = nil,
        steps: Int,
        seed: UInt64 = 0,
        clipGradientNorm: Float? = nil,
        recomputesBlocksInBackward: Bool = true,
        accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        let objective = objective ?? NFKMLXParakeetObjective(configuration: net.configuration)
        let rate = learningRate ?? referenceLearningRate(for: net)
        let run = NFKParakeetTrainingRun(trainable: trainable, objective: objective, encoderDropout: encoderDropout,
                                         transducerDropout: transducerDropout, recomputes: recomputesBlocksInBackward)
        // The first batch is read before anything changes.
        let first = try checked(examples(0), configuration: net.configuration)
        var draws = run.draws(seed: seed, step: 0, count: first.count)
        return try NFKMLXFineTune.run(
            net,
            freezing: { freeze(net, trainable: trainable) },
            optimizer: optimizer,
            reference: { referenceOptimizer(for: net, learningRate: rate) },
            referenceSchedule: { referenceSchedule(steps: steps, peakRate: rate) },
            steps: steps,
            arrays: { step in
                let batch = step == 0 ? first : try checked(examples(step), configuration: net.configuration)
                draws = run.draws(seed: seed, step: step, count: batch.count)
                return run.arrays(net, batch, augmentation: augmentation, draws: draws)
            },
            loss: { net, arrays in run.loss(net, arrays, draws: draws) },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: observer)
    }

    static func freeze(_ net: NFKMLXParakeetNet, trainable: NFKMLXParakeetTrainable) {
        net.unfreeze()
        switch trainable {
        case .transducer:
            net.encoder.freeze()
        case .everything:
            for (_, module) in net.namedModules() where module is BatchNorm {
                module.freeze()
            }
        }
    }

    private static func checked(_ batch: [NFKMLXParakeetTrainingExample],
                                configuration: NFKMLXParakeetConfiguration) throws -> [NFKMLXParakeetTrainingExample] {
        guard !batch.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a batch holds one clip or more")
        }
        for example in batch {
            let shape = example.features.shape
            guard shape.count == 3, shape[0] == 1, shape[1] > 0, shape[2] == configuration.mels else {
                throw NFKMLXError.trainingDataMismatch("a clip's features are [1, frames, \(configuration.mels)], not \(shape)")
            }
            guard !example.labels.isEmpty, example.labels.allSatisfy({ (0 ..< configuration.vocabulary).contains($0) }) else {
                throw NFKMLXError.trainingDataMismatch(
                    "a transcript holds one token or more, each below \(configuration.vocabulary)")
            }
        }
        return batch
    }

    // MARK: - Loading

    /// The network of a release, ready to fine-tune: its `.nemo` archive, the unpacked directory, or a directory
    /// ``save(_:toDirectoryURL:release:)`` wrote. Introduced in InferKit 0.4.0.
    public static func network(releaseURL url: URL) throws -> NFKMLXParakeetNet {
        guard let table = try member(ofRelease: url, suffix: "_tokenizer.vocab") else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) holds no *_tokenizer.vocab piece table")
        }
        var configuration = NFKMLXParakeetConfiguration.tdt06B
        configuration.vocabulary = NFKMLXParakeetVocabulary(text: String(decoding: table, as: UTF8.self)).pieces.count
        let net = NFKMLXParakeetNet(configuration)
        try loadWeights(into: net, checkpoint: isDirectory(url) ? try releaseCheckpoint(inDirectory: url)
                        : try NFKMLXNemoArchive(url: url).checkpoint(named: "model_weights.ckpt"))
        return net
    }

    private static func isDirectory(_ url: URL) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) && isDirectory.boolValue
    }

    /// The release's file whose name ends in `suffix`, from the archive or the unpacked directory.
    static func member(ofRelease url: URL, suffix: String) throws -> Data? {
        guard isDirectory(url) else {
            return try NFKMLXNemoArchive(url: url).member(suffix: suffix)
        }
        return try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)
            .first { $0.lastPathComponent.hasSuffix(suffix) }.map { try Data(contentsOf: $0) }
    }
}

/// The parts of a Parakeet training step that hold for a whole run.
struct NFKParakeetTrainingRun {
    let trainable: NFKMLXParakeetTrainable
    let objective: NFKMLXParakeetObjective
    let encoderDropout: Float
    let transducerDropout: Float
    let recomputes: Bool

    /// The clips NeMo's joint scores at once (`fused_batch_size`), which share one draw between the two losses.
    static let groupSize = 4

    /// What a step draws: a seed for its masks and dropout, and which clips train on the plain transducer loss.
    struct Draws {
        var seed: UInt64
        var plain: [Bool]
    }

    func draws(seed: UInt64, step: Int, count: Int) -> Draws {
        let stepSeed = NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(step))
        var generator = NFKMLXSplitMix64(seed: stepSeed)
        let groups = (0 ... count / Self.groupSize).map { _ in Float.random(in: 0 ..< 1, using: &generator) < objective.transducerShare }
        return Draws(seed: stepSeed, plain: (0 ..< count).map { groups[$0 / Self.groupSize] })
    }

    /// Two arrays a clip: its masked features, or their encoder frames where the encoder is frozen, and its labels.
    func arrays(_ net: NFKMLXParakeetNet, _ batch: [NFKMLXParakeetTrainingExample], augmentation: NFKMLXVADSpecAugment?,
                draws: Draws) -> [MLXArray] {
        batch.enumerated().flatMap { index, example -> [MLXArray] in
            let seed = NFKMLXSmolVLMNet.dropoutSeed(draws.seed, UInt64(index))
            let features = withRandomState(MLXRandom.RandomState(seed: seed)) {
                let masked = augmentation?(example.features) ?? example.features
                eval(masked)
                return masked
            }
            let input = trainable == .everything ? features : net.frozenEncoding(features)
            return [input, MLXArray(example.labels.map(Int32.init))]
        }
    }

    func loss(_ net: NFKMLXParakeetNet, _ arrays: [MLXArray], draws: Draws) -> MLXArray {
        let utterances = stride(from: 0, to: arrays.count, by: 2).map { start -> (scores: MLXArray, plain: Bool) in
            let index = start / 2, seed = NFKMLXSmolVLMNet.dropoutSeed(draws.seed, UInt64(index))
            var encoded = arrays[start]
            if trainable == .everything {
                encoded = net.encoder.trainingStates(encoded, dropout: encoderDropout,
                                                     dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(seed, 1 << 32),
                                                     recomputesBlocks: recomputes)
            }
            let scores = net.latticeScores(encoded: encoded, labels: arrays[start + 1], objective: objective,
                                           dropout: transducerDropout, dropoutSeed: seed, recomputes: recomputes)
            return (scores, draws.plain[index])
        }
        return objective.loss(utterances)
    }
}

extension NFKMLXParakeetNet {

    /// The clip's encoder frames from an encoder that does not train, computed in its own type.
    func frozenEncoding(_ features: MLXArray) -> MLXArray {
        encode(features: features.asType(encoder.preEncode.out.weight.dtype))
    }

    /// The joint's raw logits over the whole alignment lattice, `[frames, labels + 1, vocabulary + 1 + durations]`: every
    /// encoder frame against the prediction network's output at the start and after each of `labels`.
    ///
    /// - Parameters:
    ///   - encoded: the encoder frames `[1, frames, width]`, from ``encode(features:)``.
    ///   - labels: the transcript's token ids `[labels]`.
    ///
    /// Introduced in InferKit 0.4.0.
    public func latticeLogits(encoded: MLXArray, labels: MLXArray) -> MLXArray {
        let (frames, predicted) = projections(encoded: encoded, labels: labels, dropout: 0, dropoutSeed: 0)
        return joint.output(relu(frames + predicted))
    }

    /// The encoder frames `[frames, 1, joint]` and the prediction network's outputs `[1, labels + 1, joint]` at the
    /// joint's width. The network starts from a zero vector, as decoding does.
    private func projections(encoded: MLXArray, labels: MLXArray, dropout: Float,
                             dropoutSeed: UInt64) -> (frames: MLXArray, predicted: MLXArray) {
        let embedded = decoder.prediction.embed(labels.reshaped([1, -1]).asType(.int32))
        let start = MLXArray.zeros([1, 1, embedded.dim(2)], dtype: embedded.dtype)
        let states = decoder.prediction.rnn.trainingStates(concatenated([start, embedded], axis: 1), dropout: dropout,
                                                           dropoutSeed: dropoutSeed)
        return (joint.enc(encoded[0]).expandedDimensions(axis: 1), joint.pred(states[0]).expandedDimensions(axis: 0))
    }

    /// What the objective reads of ``latticeLogits(encoded:labels:)``, computed for 32 frames at a time. The multilingual
    /// release scores 8,198 classes at every point of the lattice, and the objective reads seven of them.
    func latticeScores(encoded: MLXArray, labels: MLXArray, objective: NFKMLXParakeetObjective, dropout: Float,
                       dropoutSeed seed: UInt64, recomputes: Bool) -> MLXArray {
        let (frames, predicted) = projections(encoded: encoded, labels: labels, dropout: dropout,
                                              dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(seed, 1 << 33))
        let output = joint.output, count = frames.dim(0)
        let parts = stride(from: 0, to: count, by: 32).map { first -> MLXArray in
            NFKMLXSmolVLMNet.run(output, on: frames[first ..< min(first + 32, count)], other: predicted,
                                 dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(seed, 1 << 34 + UInt64(first)),
                                 recomputes: recomputes) { frames, predicted in
                let hidden = NFKDropout.apply(relu(frames + predicted), rate: dropout, active: dropout > 0)
                return objective.scores(logits: output(hidden), labels: labels)
            }
        }
        return concatenated(parts, axis: 0)
    }
}

extension NFKParakeetJoint {
    /// The linear that scores the tokens, the blank, and the durations.
    var output: Linear { jointNet[2] as! Linear }
}

extension NFKParakeetStackedLSTM {

    /// The outputs `[1, T, H]` over a whole sequence `[1, T, in]`, with the dropout NeMo places between the layers and
    /// after the last one.
    func trainingStates(_ x: MLXArray, dropout: Float, dropoutSeed seed: UInt64) -> MLXArray {
        lstm.enumerated().reduce(x) { states, layer in
            let output = layer.element(states, hidden: nil, cell: nil).0
            return withRandomState(MLXRandom.RandomState(seed: NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(layer.offset)))) {
                NFKDropout.apply(output, rate: dropout, active: dropout > 0)
            }
        }
    }
}

// MARK: - Objective-C

/// The settings of an Objective-C Parakeet fine-tune (``NFKMLXParakeetFineTuning``), at the releases' defaults.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXParakeetFineTuneOptions)
public final class NFKMLXParakeetFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// How many clips each batch holds, and how many batches each update averages.
    @objc public var batchSize = 4
    @objc public var accumulationSteps = 1
    /// Trains the encoder beside the prediction network and the joint.
    @objc public var trainsEncoder = false
    /// Masks bands and spans of each clip's spectrogram.
    @objc public var masksSpectrogram = true
    /// The dropout inside the encoder, where it trains, and in the prediction network and the joint.
    @objc public var encoderDropout = NFKMLXParakeet.referenceEncoderDropout
    @objc public var transducerDropout = NFKMLXParakeet.referenceTransducerDropout
    /// AdamW's rate at the start; 0 or less, the default, is the release's own.
    @objc public var learningRate: Float = 0
    /// The global gradient norm's bound; 0 or less, the default, clips nothing.
    @objc public var clipGradientNorm: Float = 0
    /// Seeds the order of the clips, the masks, and the dropout.
    @objc public var seed: UInt64 = 0
    /// Recomputes each encoder layer and each part of the joint in the backward pass, which holds one at a time.
    @objc public var recomputesBlocksInBackward = true
    /// Computes the passes in bfloat16. The trained weights keep a float32 copy.
    @objc public var trainsInHalfPrecision = false
}

/// Parakeet's fine-tune from Objective-C: clips and transcripts in, a directory the backend loads out.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXParakeetFineTuning)
public final class NFKMLXParakeetFineTuning: NSObject {

    /// Fine-tunes a release on one transcript per clip and writes the network to `outputDirectoryURL`, returning each
    /// step's loss.
    ///
    /// @discussion `+[NFKMLXParakeet backendWithDirectoryURL:error:]` loads the written directory. The run reads the clips
    /// in a seeded order, reshuffled each pass, and holds every clip's features, 51 KB a second. Blocking and minutes long;
    /// call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - releaseURL: the release's `.nemo` archive or the unpacked directory.
    ///   - audio: each example's clip of up to 40 seconds, an `NFKAudioAsset` with a WAV file or WAV data.
    ///   - texts: each clip's transcript.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing, apart from the release.
    @objc(fineTuneWithReleaseURL:audio:texts:options:outputDirectoryURL:error:)
    public static func fineTune(releaseURL: URL, audio: [Any], texts: [String], options: NFKMLXParakeetFineTuneOptions,
                                outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !audio.isEmpty, audio.count == texts.count else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune reads one text per clip: \(audio.count) clips, \(texts.count) texts")
        }
        let net = try NFKMLXParakeet.network(releaseURL: releaseURL)
        let reader = try NFKMLXParakeetExampleReader(net: net, releaseURL: releaseURL)
        let examples = try zip(audio, texts).enumerated().map { index, pair -> NFKMLXParakeetTrainingExample in
            let clip = try NFKMLXAudioInput.clip(of: pair.0, key: "audio[\(index)]")
            let example = try reader.example(samples: clip.mono, sampleRate: clip.sampleRate, text: pair.1)
            eval(example.features)
            return example
        }
        let sampler = NFKMLXBatchSampler(count: examples.count, batchSize: options.batchSize, seed: options.seed)
        let losses = try NFKMLXParakeet.fineTune(
            net, examples: { step in sampler.indices(forStep: step).map { examples[$0] } },
            trainable: options.trainsEncoder ? .everything : .transducer,
            augmentation: options.masksSpectrogram ? NFKMLXParakeet.referenceAugmentation : nil,
            encoderDropout: options.encoderDropout, transducerDropout: options.transducerDropout,
            learningRate: options.learningRate > 0 ? options.learningRate : nil, steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward,
            accumulationSteps: options.accumulationSteps, precision: options.trainsInHalfPrecision ? .bfloat16 : .float32)
        try NFKMLXParakeet.save(net, toDirectoryURL: outputDirectoryURL, release: releaseURL)
        return losses.map { NSNumber(value: $0) }
    }
}
