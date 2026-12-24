//
//  NFKMLXGroundingDINOTraining.swift
//  InferKitMLX
//
//  Grounding DINO's fine-tuning: the objective transformers trains it with (`GroundingDinoForObjectDetectionLoss`,
//  after transformers PR #31828), the training settings of the paper's Table 8, and the recipe that runs them
//  through `NFKMLXFineTune.run`.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// The boxes one training image holds.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXGroundingDINOTarget {
    /// Each box's phrase, an index into the example's phrases.
    public var phrases: [Int]
    /// The boxes, `[N, 4]`, as center, width, and height normalized to the image.
    public var boxes: MLXArray

    public init(phrases: [Int], boxes: MLXArray) {
        self.phrases = phrases
        self.boxes = boxes
    }
}

/// One training example: a normalized image, the phrases its prompt lists, and its boxes.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXGroundingDINOExample {
    /// `[1, H, W, 3]`, as ``NFKMLXGroundingDINO/pixels(from:)`` prepares an image.
    public var pixels: MLXArray
    /// The phrases, joined into one prompt as the processor joins a label list (`"cat. dog."`).
    public var phrases: [String]
    /// The boxes and their phrases.
    public var target: NFKMLXGroundingDINOTarget

    public init(pixels: MLXArray, phrases: [String], target: NFKMLXGroundingDINOTarget) {
        self.pixels = pixels
        self.phrases = phrases
        self.target = target
    }
}

/// Grounding DINO's training objective: a Hungarian match of queries to boxes, then a sigmoid focal loss
/// on each query's tokens against its box's phrase, an L1 box loss, and a generalized IoU loss, on the
/// decoder's last layer and on the selected two-stage proposals. A proposal's logits are the query
/// embeddings scored against the phrase before the encoder, and its box is the decoder's detached starting
/// reference, as transformers computes them.
///
/// @discussion A matched query's target tokens are its phrase's tokens (the label map); every other
/// token of every query is a negative. The match costs a query's focal terms averaged over the phrase's
/// tokens. The defaults are the paper's Table 8 and transformers' configuration. Introduced in InferKit 0.4.0.
public struct NFKMLXGroundingDINOObjective: Sendable {
    public var classCost: Float = 1
    public var boxCost: Float = 5
    public var generalizedIoUCost: Float = 2
    public var focalAlpha: Float = 0.25
    public var classWeight: Float = 2
    public var boxWeight: Float = 5
    public var generalizedIoUWeight: Float = 2
    /// Whether the two-stage proposals carry the same three terms, as the two-stage release trains.
    public var includesProposals = true

    public init() {}

    /// The phrase-to-token map of a prompt's ids, `[phrases, T]`: tokens between two delimiters
    /// (`[CLS]`, `[SEP]`, `.`, `?`, `[PAD]`) form one phrase, in order.
    public static func labelMaps(ids: [Int]) -> MLXArray {
        let delimiters: Set<Int> = [101, 102, 1012, 1029, 0]
        var group = 0
        var groups = [Int]()
        for id in ids {
            if delimiters.contains(id) {
                group += 1
                groups.append(0)
            } else {
                groups.append(group)
            }
        }
        let labels = Array(Set(groups.filter { $0 > 0 })).sorted()
        var values = [Float](repeating: 0, count: labels.count * ids.count)
        for (row, label) in labels.enumerated() {
            for (column, value) in groups.enumerated() where value == label {
                values[row * ids.count + column] = 1
            }
        }
        return MLXArray(values, [labels.count, ids.count])
    }

    static func corners(_ boxes: MLXArray) -> MLXArray {
        let center = boxes[0..., 0 ..< 2], size = boxes[0..., 2 ..< 4]
        return concatenated([center - 0.5 * size, center + 0.5 * size], axis: -1)
    }

    /// The minimum-cost assignment of `logits` `[Q, T]` and `boxes` `[Q, 4]` to the target's boxes.
    func match(logits: MLXArray, boxes: MLXArray, maps: MLXArray, target: NFKMLXGroundingDINOTarget)
        -> [(query: Int, target: Int)] {
        let count = target.phrases.count
        guard count > 0 else { return [] }
        let probability = sigmoid(stopGradient(logits))
        let wanted = maps[MLXArray(target.phrases.map(Int32.init))]
        let normalized = wanted / wanted.sum(axis: -1, keepDims: true)
        let negative = (1 - 0.25) * pow(probability, 2) * -log(1 - probability + 1e-8)
        let positive = 0.25 * pow(1 - probability, 2) * -log(probability + 1e-8)
        let classTerm = matmul(positive - negative, normalized.transposed(1, 0))
        let predicted = stopGradient(boxes)
        let l1 = MLX.abs(predicted[0..., .newAxis, 0...] - target.boxes[.newAxis, 0..., 0...]).sum(axis: -1)
        let overlap = NFKSAM3BoxMetrics.generalizedIoU(Self.corners(predicted), Self.corners(target.boxes))
        let cost = boxCost * l1 + classCost * classTerm - generalizedIoUCost * overlap
        let finite = which(logicalOr(isNaN(cost), MLX.abs(cost) .== Float.infinity), MLXArray(Float.greatestFiniteMagnitude), cost)
        eval(finite)
        let rows = finite.dim(0)
        let assignment = NFKMLXHungarian.assign(cost: finite.asArray(Float.self), rows: rows, columns: count)
        return assignment.enumerated().map { (query: $1, target: $0) }.sorted { $0.query < $1.query }
    }

    /// The three terms of one prediction set: `classification`, `box`, and `generalizedIoU`, each
    /// normalized by the target's box count (at least one).
    func terms(logits: MLXArray, boxes: MLXArray, maps: MLXArray, target: NFKMLXGroundingDINOTarget)
        -> [String: MLXArray] {
        let matches = match(logits: logits, boxes: boxes, maps: maps, target: target)
        let normalizer = Float(max(target.phrases.count, 1))
        var onehot = [Float](repeating: 0, count: logits.dim(0) * logits.dim(1))
        let mapValues = maps.asArray(Float.self)
        let tokens = logits.dim(1)
        for pair in matches {
            let phrase = target.phrases[pair.target]
            for token in 0 ..< tokens {
                onehot[pair.query * tokens + token] = mapValues[phrase * tokens + token]
            }
        }
        let targets = MLXArray(onehot, logits.shape)
        let probability = sigmoid(logits)
        let matched = probability * targets + (1 - probability) * (1 - targets)
        let focal = NFKSAM3Focal.crossEntropy(logits, targets) * pow(1 - matched, 2)
            * (focalAlpha * targets + (1 - focalAlpha) * (1 - targets))
        var result = ["classification": focal.sum() / normalizer]
        guard !matches.isEmpty else {
            result["box"] = MLXArray(Float(0))
            result["generalizedIoU"] = MLXArray(Float(0))
            return result
        }
        let queries = MLXArray(matches.map { Int32($0.query) })
        let chosen = boxes[queries]
        let wanted = target.boxes[MLXArray(matches.map { Int32($0.target) })]
        result["box"] = MLX.abs(chosen - wanted).sum() / normalizer
        result["generalizedIoU"] = (1 - NFKSAM3BoxMetrics.diagonalGeneralizedIoU(Self.corners(chosen),
                                                                                 Self.corners(wanted))).sum() / normalizer
        return result
    }

    /// Every term by name: `classification`, `box`, and `generalizedIoU` for the decoder, and the same with
    /// a `Proposals` suffix for the selected two-stage proposals.
    public func losses(_ output: NFKMLXGroundingDINOOutput, ids: [Int], target: NFKMLXGroundingDINOTarget) -> [String: MLXArray] {
        let maps = Self.labelMaps(ids: ids)
        var result = terms(logits: output.logits, boxes: output.boxes, maps: maps, target: target)
        if includesProposals {
            for (name, value) in terms(logits: output.proposalLogits, boxes: output.proposalBoxes, maps: maps, target: target) {
                result[name + "Proposals"] = value
            }
        }
        return result
    }

    /// The weighted total of ``losses(_:ids:target:)``.
    public func loss(_ output: NFKMLXGroundingDINOOutput, ids: [Int], target: NFKMLXGroundingDINOTarget) -> MLXArray {
        let terms = losses(output, ids: ids, target: target)
        let weights = ["classification": classWeight, "box": boxWeight, "generalizedIoU": generalizedIoUWeight]
        var total = MLXArray(Float(0))
        for (name, weight) in weights {
            for suffix in ["", "Proposals"] {
                if let value = terms[name + suffix] {
                    total = total + weight * value
                }
            }
        }
        return total
    }
}

/// What a Grounding DINO fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXGroundingDINOTrainable: Sendable {
    /// Every parameter, as the paper trains it, the Swin and BERT backbones at a tenth of the rate.
    case everything
    /// The fusion encoder, the decoder, and the heads, with the Swin and BERT backbones frozen.
    case detector
}

extension NFKMLXGroundingDINO {

    /// The prompt the processor builds from a label list: each label with a trailing period, joined by spaces.
    static func prompt(_ phrases: [String]) -> String {
        phrases.map { query($0) }.joined(separator: " ")
    }

    /// The token ids of the prompt the processor builds from `phrases` (`"cat. dog."`), cut to the
    /// network's text length: the ids ``NFKMLXGroundingDINOText`` and the objective read. Introduced in
    /// InferKit 0.4.0.
    public func tokenIDs(phrases: [String]) -> [Int] {
        Array(tokenizer.encode(Self.prompt(phrases)).prefix(net.configuration.maxTextLength))
    }

    /// An image as the release's processor prepares it, `[1, H, W, 3]`, for an
    /// ``NFKMLXGroundingDINOExample``. Introduced in InferKit 0.4.0.
    public static func pixels(from image: CGImage) throws -> MLXArray {
        let rgb = try NFKMLXGroundingDINOImageProcessing.rgbBytes(from: image)
        try NFKMLXGroundingDINOImageProcessing.verifyShape(width: rgb.width, height: rgb.height)
        return NFKMLXGroundingDINOImageProcessing.pixels(rgb: rgb.bytes, width: rgb.width, height: rgb.height)
    }

    /// Reads a release directory (`config.json`, `model.safetensors`, `vocab.txt`) into a model to fine-tune.
    /// `weightsURL`, when given, replaces the release's weights with a file ``save(to:)`` wrote.
    /// Introduced in InferKit 0.4.0.
    @objc(modelWithDirectoryURL:weightsURL:error:)
    public static func model(directoryURL: URL, weightsURL: URL?) throws -> NFKMLXGroundingDINO {
        let model = try load(directoryURL: directoryURL)
        if let weightsURL {
            try model.net.load(weightsURL: weightsURL)
        }
        return model
    }

    /// Writes the network's weights, which ``model(directoryURL:weightsURL:)`` and
    /// `backendWithDirectoryURL:weightsURL:error:` read back. Introduced in InferKit 0.4.0.
    @objc(saveToURL:error:)
    public func save(to url: URL) throws {
        try NFKMLXWeights.save(net, to: url)
    }

    /// The paper's group rates: the Swin and BERT backbones at 1e-5, everything else at 1e-4, all at weight
    /// decay 1e-4.
    static func referenceOptimizer(for net: NFKMLXGroundingDINONet) -> Optimizer {
        NFKMLXReferenceOptimizers.adamW(learningRate: 1e-4, over: net) { key in
            (key.hasPrefix("backbone.") || key.hasPrefix("text_backbone.") ? 0.1 : 1, 1e-4)
        }
    }

    /// The target of the recipe's packed rows, each a phrase index then its box.
    static func target(rows: [Float]) -> NFKMLXGroundingDINOTarget {
        let count = rows.count / 5
        var phrases = [Int](), boxes = [Float]()
        phrases.reserveCapacity(count)
        boxes.reserveCapacity(count * 4)
        for row in 0 ..< count {
            phrases.append(Int(rows[row * 5]))
            boxes.append(contentsOf: rows[(row * 5 + 1) ..< (row * 5 + 5)])
        }
        return NFKMLXGroundingDINOTarget(phrases: phrases, boxes: MLXArray(boxes, [count, 4]))
    }

    static func applyFreezing(_ trainable: NFKMLXGroundingDINOTrainable, to net: NFKMLXGroundingDINONet) {
        net.unfreeze()
        if trainable == .detector {
            net.backbone.freeze()
            net.textBackbone.freeze()
        }
    }

    /// Fine-tunes the model on a consumer's own labeled images, returning the loss from each step.
    ///
    /// The whole path is three calls: ``model(directoryURL:weightsURL:)`` to build, this to train, and
    /// ``save(to:)`` to write a checkpoint that `backendWithDirectoryURL:weightsURL:error:` loads.
    ///
    /// - Parameters:
    ///   - model: the model, from ``model(directoryURL:weightsURL:)``.
    ///   - examples: supplies one image per step. Augmentation is the caller's.
    ///   - trainable: every parameter, or the detector with both backbones frozen.
    ///   - objective: transformers' criterion.
    ///   - optimizer: the update rule. Nil uses the paper's AdamW groups.
    ///   - steps: how many images to train on.
    ///   - clipGradientNorm: bounds the global gradient norm before the update. The paper clips at 0.1.
    ///   - accumulationSteps: how many images each update averages; `steps` counts updates.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil keeps the rate constant.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// @discussion The forward is the inference forward: the reference's dropout (0.1) and fusion
    /// drop-path (0.1) are not applied. A run is minutes; call it off the render thread. Introduced in
    /// InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ model: NFKMLXGroundingDINO,
        examples: @escaping (Int) -> NFKMLXGroundingDINOExample,
        trainable: NFKMLXGroundingDINOTrainable = .everything,
        objective: NFKMLXGroundingDINOObjective = NFKMLXGroundingDINOObjective(),
        optimizer: Optimizer? = nil,
        steps: Int,
        clipGradientNorm: Float? = 0.1,
        accumulationSteps: Int = 1,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        let net = model.net
        return try NFKMLXFineTune.run(
            net,
            freezing: { applyFreezing(trainable, to: net) },
            optimizer: optimizer,
            reference: { referenceOptimizer(for: net) },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { step in
                let example = examples(step)
                let ids = model.tokenIDs(phrases: example.phrases)
                let rows = zip(example.target.phrases, example.target.boxes.asArray(Float.self).chunked(4))
                    .flatMap { [Float($0)] + $1 }
                return [example.pixels, MLXArray(ids.map(Int32.init)),
                        MLXArray(rows, [example.target.phrases.count, 5])]
            },
            loss: { net, arrays in
                let ids = arrays[1].asArray(Int32.self).map(Int.init)
                let target = Self.target(rows: arrays[2].asArray(Float.self))
                let text = NFKMLXGroundingDINOText(ids: ids, maxLength: net.configuration.maxTextLength)
                let output = net.detect(net.imageFeatures(arrays[0]), text: text)
                return objective.loss(output, ids: ids, target: target)
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
            learningRateSchedule: learningRateSchedule,
            checkpoint: checkpoint,
            observer: observer)
    }
}

private extension Array {
    func chunked(_ size: Int) -> [ArraySlice<Element>] {
        stride(from: 0, to: count, by: size).map { self[$0 ..< Swift.min($0 + size, count)] }
    }
}
