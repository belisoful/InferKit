//
//  NFKMLXModernBERTTraining.swift
//  InferKitMLX
//
//  Fine-tuning the ModernBERT reranker on labeled pairs as sentence-transformers trains a ModernBERT cross-encoder
//  (b202eac, `training_gooaq_bce.py` over `BinaryCrossEntropyLoss`): binary cross-entropy on the relevance logit with
//  the relevant pairs weighted by the count of irrelevant ones beside each, AdamW at 2e-5 without weight decay, the
//  gradient norm bounded at 1, and a linear warm-up over a tenth of the run before a linear decay to zero.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// Which parameters a ModernBERT reranker fine-tune moves.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXModernBERTTrainable)
public enum NFKMLXModernBERTTrainable: Int, Sendable {
    /// The prediction head and the classifier over a frozen encoder: the smallest run.
    case head
    /// Every parameter, which is what the reference trains.
    case all
}

/// One labeled pair: a query, a document, and whether the document answers it.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXModernBERTTrainingPair: Sendable {
    public var query: String
    public var document: String
    /// 1 for a relevant document and 0 for an irrelevant one. A grade between them trains toward that probability.
    public var label: Float

    public init(query: String, document: String, label: Float) {
        self.query = query
        self.document = document
        self.label = label
    }

    public init(query: String, document: String, isRelevant: Bool) {
        self.init(query: query, document: document, label: isRelevant ? 1 : 0)
    }
}

/// sentence-transformers' `BinaryCrossEntropyLoss`: the mean binary cross-entropy of the relevance logits.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXModernBERTObjective: Sendable {
    /// The weight on a relevant pair's term. The reference sets it to the irrelevant pairs per relevant one, 5 in its script.
    public var positiveWeight: Float

    public init(positiveWeight: Float = 1) {
        self.positiveWeight = positiveWeight
    }

    /// The irrelevant pairs per relevant one in `pairs`, or 1 where either kind is absent.
    public init(balancing pairs: [NFKMLXModernBERTTrainingPair]) {
        let relevant = pairs.map(\.label).reduce(0, +)
        let irrelevant = Float(pairs.count) - relevant
        self.init(positiveWeight: relevant > 0 && irrelevant > 0 ? irrelevant / relevant : 1)
    }

    /// The loss of `logits` against `labels`, in torch's `BCEWithLogitsLoss` form with its `pos_weight`.
    public func loss(logits: MLXArray, labels: MLXArray) -> MLXArray {
        let weight = 1 + (positiveWeight - 1) * labels
        let softplus = log1p(exp(-abs(logits))) + maximum(-logits, 0)
        return ((1 - labels) * logits + weight * softplus).mean()
    }
}

extension NFKMLXModernBertRerankerNet {

    /// The relevance logits `[batch]` of padded pairs, for a run over ``logits(tokens:attentionMask:)``.
    ///
    /// - Parameters:
    ///   - tokens: `[batch, length]` token ids, shorter pairs padded on the right.
    ///   - attentionMask: `[batch, length]`, true at a pair's own tokens. Nil where no pair is padded.
    ///
    /// Introduced in InferKit 0.4.0.
    public func logits(tokens: MLXArray, attentionMask: MLXArray?) -> MLXArray {
        let hidden = model(tokens, attentionMask: attentionMask)
        guard let attentionMask else {
            return classifier(head(hidden.mean(axis: 1))).squeezed(axis: -1)
        }
        let weights = attentionMask.asType(hidden.dtype).expandedDimensions(axis: -1)
        return classifier(head((hidden * weights).sum(axis: 1) / weights.sum(axis: 1))).squeezed(axis: -1)
    }
}

extension NFKMLXModernBERTReranker {

    /// The reference run's settings: AdamW at 2e-5 without weight decay, the gradient norm bounded at 1, and a tenth of
    /// the run to warm up. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 2e-5
    public static let referenceClipGradientNorm: Float = 1
    public static let referenceWarmupRatio = 0.1
    /// The encoder's position limit, where the reference cuts a longer pair. Introduced in InferKit 0.4.0.
    public static let maximumTokenCount = 8192

    /// The release's network, or an untrained one of `configuration` when `directoryURL` is nil.
    /// Introduced in InferKit 0.4.0.
    public static func network(configuration: NFKMLXModernBertConfiguration = .gteReranker,
                               directoryURL: URL?) throws -> NFKMLXModernBertRerankerNet {
        let net = NFKMLXModernBertRerankerNet(configuration)
        if let directoryURL {
            try loadWeights(into: net, fromDirectory: directoryURL)
        }
        return net
    }

    /// A reranker over `net`, which shares its weights: a fine-tune of either changes the other's scores.
    /// Introduced in InferKit 0.4.0.
    public convenience init(network net: NFKMLXModernBertRerankerNet, tokenizer: NFKTokenizer) {
        self.init(net: net, tokenizer: tokenizer, configuration: net.configuration)
    }

    /// Freezes what `trainable` leaves alone. Introduced in InferKit 0.4.0.
    public static func freeze(_ net: NFKMLXModernBertRerankerNet, trainable: NFKMLXModernBERTTrainable) {
        net.unfreeze()
        if trainable == .head {
            net.model.freeze()
        }
    }

    /// Fine-tunes this reranker on labeled pairs, returning the loss from each step. The reranker scores with the tuned
    /// weights when it returns; ``save(toDirectoryURL:releaseDirectoryURL:)`` keeps them.
    ///
    /// - Parameters:
    ///   - pairs: the pairs, relevant and irrelevant. The reference reads five hard negatives beside each relevant one.
    ///   - steps: how many updates.
    ///   - batchSize: pairs per step, padded together. The reference reads 64.
    ///   - trainable: ``NFKMLXModernBERTTrainable/all`` is the reference's.
    ///   - objective: nil weights the relevant pairs by the irrelevant ones per relevant one in `pairs`.
    ///   - optimizer: nil uses torch's AdamW at `learningRate` without weight decay, warmed up over a tenth of the run
    ///     and decayed linearly to zero.
    ///   - learningRate: the reference's rate.
    ///   - maximumTokens: the pair length above which its longer side is cut, as the reference's tokenizer cuts it.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference bounds it at 1.
    ///   - recomputesBlocksInBackward: holds one block's activations at a time through the backward pass.
    ///   - seed: seeds the order each pass over `pairs` takes.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil uses the reference's, over the reference's optimizer.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread, and
    /// score with this reranker after it returns. Introduced in InferKit 0.4.0.
    @discardableResult
    public func fineTune(
        pairs: [NFKMLXModernBERTTrainingPair],
        steps: Int,
        batchSize: Int = 8,
        trainable: NFKMLXModernBERTTrainable = .all,
        objective: NFKMLXModernBERTObjective? = nil,
        optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate,
        maximumTokens: Int = maximumTokenCount,
        clipGradientNorm: Float? = referenceClipGradientNorm,
        recomputesBlocksInBackward: Bool = false,
        seed: UInt64 = 0,
        accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        guard !pairs.isEmpty, batchSize > 0, pairs.allSatisfy({ (0 ... 1).contains($0.label) }) else {
            throw NFKMLXError.trainingDataMismatch("a reranker trains on pairs labeled from 0 to 1")
        }
        let rows = try pairs.map { try trainingTokens($0, maximumTokens: maximumTokens) }
        let net = net
        let objective = objective ?? NFKMLXModernBERTObjective(balancing: pairs)
        let sampler = NFKMLXBatchSampler(count: pairs.count, batchSize: min(batchSize, pairs.count), seed: seed)
        let recomputed = net.model.recomputesBlocksInBackward
        net.model.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { net.model.recomputesBlocksInBackward = recomputed }
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: { Self.freeze(net, trainable: trainable) },
                optimizer: optimizer,
                reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: 0) },
                referenceSchedule: {
                    .linearWithWarmup(steps: steps, warmupSteps: Int((Double(steps) * Self.referenceWarmupRatio).rounded(.up)))
                },
                steps: steps,
                arrays: { step in
                    let picked = sampler.indices(forStep: step)
                    return Self.batch(picked.map { rows[$0] }, labels: picked.map { pairs[$0].label })
                },
                loss: { net, arrays in
                    objective.loss(logits: net.logits(tokens: arrays[0], attentionMask: arrays[1]).asType(.float32),
                                   labels: arrays[2])
                },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, observer: observer)
        }
    }

    /// Writes the reranker to `directoryURL` as a release directory: `model.safetensors` in the published names beside
    /// the configuration and tokenizer files of `releaseDirectoryURL`. ``reranker(directoryURL:)`` and transformers load
    /// it. Introduced in InferKit 0.4.0.
    @objc(saveToDirectoryURL:releaseDirectoryURL:error:)
    public func save(toDirectoryURL directoryURL: URL, releaseDirectoryURL: URL) throws {
        try NFKMLXSaveDirectory.requireApart(directoryURL, from: releaseDirectoryURL)
        try FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
        try NFKMLXReleaseCopy.describe(directoryURL, as: releaseDirectoryURL)
        let arrays = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        try NFKMLXReleaseCopy.write(arrays, to: directoryURL.appendingPathComponent("model.safetensors"))
    }

    /// A pair's `[CLS] query [SEP] document [SEP]` ids, its longer side cut where the pair passes `maximumTokens`.
    func trainingTokens(_ pair: NFKMLXModernBERTTrainingPair, maximumTokens: Int) throws -> [Int32] {
        guard let tokenizer else {
            throw NFKMLXError.trainingDataMismatch("the reranker has no tokenizer to encode the pairs with")
        }
        guard maximumTokens > 3 else {
            throw NFKMLXError.trainingDataMismatch("a pair needs room for its three marker tokens and its text")
        }
        let query = tokenizer.encode(pair.query).map(\.int32Value)
        let document = tokenizer.encode(pair.document).map(\.int32Value)
        let kept = Self.keptLengths(query.count, document.count, limit: maximumTokens - 3)
        let c = net.configuration
        return [Int32(c.clsToken)] + query.prefix(kept.first) + [Int32(c.sepToken)] + document.prefix(kept.second)
            + [Int32(c.sepToken)]
    }

    /// tokenizers' `longest_first`: the longer side gives up tokens until the two are even, then both do, the second
    /// side keeping an odd token.
    static func keptLengths(_ first: Int, _ second: Int, limit: Int) -> (first: Int, second: Int) {
        guard first + second > limit else { return (first, second) }
        let shorter = min(first, second)
        var kept = (shorter, max(shorter, limit - shorter))
        if kept.0 + kept.1 > limit {
            kept = (limit / 2, limit / 2 + limit % 2)
        }
        return first > second ? (kept.1, kept.0) : kept
    }

    /// The token ids, the mask, and the labels of a step's pairs, padded on the right.
    static func batch(_ rows: [[Int32]], labels: [Float]) -> [MLXArray] {
        let length = rows.map(\.count).max() ?? 0
        let tokens = rows.flatMap { $0 + [Int32](repeating: paddingToken, count: length - $0.count) }
        let mask = rows.flatMap { row in (0 ..< length).map { $0 < row.count } }
        return [MLXArray(tokens, [rows.count, length]), MLXArray(mask, [rows.count, length]), MLXArray(labels)]
    }

    /// The release's `pad_token_id`. The mask hides it from every token that counts.
    static let paddingToken: Int32 = 50_283
}

// MARK: - Objective-C

/// The settings of a reranker fine-tune from Objective-C. The defaults are the reference's, except the batch, which is
/// 8 where the script reads 64.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXModernBERTFineTuneOptions)
public final class NFKMLXModernBERTFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 100
    /// How many pairs each step reads.
    @objc public var batchSize = 8
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// Which parameters move.
    @objc public var trainable = NFKMLXModernBERTTrainable.all
    /// AdamW's rate.
    @objc public var learningRate = NFKMLXModernBERTReranker.referenceLearningRate
    /// The weight on a relevant pair; 0, the default, is the irrelevant pairs per relevant one.
    @objc public var positiveWeight: Float = 0
    /// The global gradient norm's bound; 0 clips nothing.
    @objc public var clipGradientNorm = NFKMLXModernBERTReranker.referenceClipGradientNorm
    /// The pair length above which its longer side is cut.
    @objc public var maximumTokens = NFKMLXModernBERTReranker.maximumTokenCount
    /// Seeds the order the pairs train in.
    @objc public var seed: UInt64 = 0
    /// Holds one block's activations at a time through the backward pass.
    @objc public var recomputesBlocksInBackward = false
    /// Computes the passes in bfloat16, as the reference's script does. The weights stay float32.
    @objc public var trainsInHalfPrecision = false
}

extension NFKMLXModernBERTReranker {

    /// Fine-tunes this reranker on labeled pairs, returning each step's loss.
    ///
    /// @discussion The three arrays run in parallel; a label is 1 for a document that answers its query and 0 for one that
    /// does not. The reranker scores with the tuned weights when this returns, and `saveToDirectoryURL:releaseDirectoryURL:error:`
    /// keeps them. Blocking; call it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(fineTuneWithQueries:documents:labels:options:error:)
    public func fineTune(queries: [String], documents: [String], labels: [NSNumber],
                         options: NFKMLXModernBERTFineTuneOptions) throws -> [NSNumber] {
        guard queries.count == documents.count, queries.count == labels.count else {
            throw NFKMLXError.trainingDataMismatch("each query needs one document and one label")
        }
        let pairs = queries.indices.map {
            NFKMLXModernBERTTrainingPair(query: queries[$0], document: documents[$0], label: labels[$0].floatValue)
        }
        let losses = try fineTune(
            pairs: pairs, steps: options.steps, batchSize: options.batchSize, trainable: options.trainable,
            objective: options.positiveWeight > 0 ? NFKMLXModernBERTObjective(positiveWeight: options.positiveWeight) : nil,
            learningRate: options.learningRate, maximumTokens: options.maximumTokens,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward, seed: options.seed,
            accumulationSteps: options.accumulationSteps, precision: options.trainsInHalfPrecision ? .bfloat16 : .float32)
        return losses.map { NSNumber(value: $0) }
    }
}
