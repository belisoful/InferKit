//
//  NFKMLXMatteTraining.swift
//  InferKitMLX
//
//  Fine-tuning the salient-object networks on a consumer's own pictures and masks: IS-Net (xuebinqin/DIS at b6764e2,
//  `train_valid_inference_main.py`) and U²-Net (xuebinqin/U-2-Net at ac7e1c8, `u2net_train.py`). Both score every side
//  map with a binary cross-entropy against the whole mask, add the scores, and train every weight with Adam at 1e-3.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// One training picture for a background-removal network: the plate as the network reads it and the matte it should give.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXMatteTrainingExample {
    /// `[H, W, 3]`, prepared as the network's own loader prepares it.
    public var plate: MLXArray
    /// `[H, W, 1]`, 1 on the subject and 0 on the background.
    public var matte: MLXArray

    public init(plate: MLXArray, matte: MLXArray) {
        self.plate = plate
        self.matte = matte
    }
}

/// Which parameters a background-removal fine-tune moves.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXMatteTrainable)
public enum NFKMLXMatteTrainable: Int, Sendable {
    /// The decoder and the output convolutions. The encoder keeps its weights and its normalization statistics, which
    /// suits a small set and a batch of one.
    case decoder
    /// Every parameter, as the reference trains.
    case everything
}

/// The reference's `muti_bce_loss_fusion`: the mean binary cross-entropy of each map against the matte, added up.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXSideMapObjective: Sendable {

    public init() {}

    /// - Parameters:
    ///   - logits: each map before its sigmoid, `[N, H, W, 1]` at the matte's size.
    ///   - matte: `[N, H, W, 1]` in `0...1`.
    public func loss(logits: [MLXArray], matte: MLXArray) -> MLXArray {
        logits.reduce(MLXArray(Float(0))) { $0 + NFKProbabilityEntropy.mean($1, matte) }
    }
}

/// torch's `BCELoss` over a float32 `sigmoid`, the pair these trainers score a map with.
///
/// It equals the cross-entropy of the logit where the sigmoid can tell a value from 1. Past a logit of 16.6 it cannot: a
/// background pixel called subject that surely costs the full 100 and has no gradient, so a wrong label in the training
/// set stops pulling. `BCEWithLogitsLoss` has neither.
enum NFKProbabilityEntropy {

    /// The mean over every pixel of `map`, which is taken before its sigmoid.
    ///
    /// @discussion Only a float64 map tells the two settings apart. Its probability is still rounded to float32 by default, so
    /// a float64 step saturates where training does. `roundsProbability: false` keeps it in float64, for a reference whose
    /// float64 step takes the sigmoid there.
    static func mean(_ map: MLXArray, _ target: MLXArray, roundsProbability: Bool = true) -> MLXArray {
        let map = NFKFloat64Layers.full(map), read = roundsProbability ? map.asType(.float32) : map
        // torch's own order of operations, whose rounding decides which pixels read exactly 1.
        let probability = stopGradient(1 / (1 + NFKFloat64Layers.exponential(-read))).asType(map.dtype)
        let rest = 1 - probability
        let hit: MLXArray = maximum(log(probability), Float(-100))
        let miss: MLXArray = maximum(log(rest), Float(-100))
        let cost: MLXArray = -(target * hit + (1 - target) * miss)
        // The two backward passes multiplied out: `BCELoss` divides by the spread it holds above 1e-12, and the sigmoid
        // multiplies by the spread itself.
        let spread: MLXArray = probability * rest
        let slope: MLXArray = stopGradient((probability - target) * spread / maximum(spread, Float(1e-12)))
        return (cost + slope * (map - stopGradient(map))).mean()
    }
}

/// A network the side-map objective trains.
protocol NFKSideMapNetwork: Module {
    /// Every map the reference's trainer scores, before its sigmoid, at the input's size.
    func trainingLogits(_ plates: MLXArray) -> [MLXArray]
    /// The parts a ``NFKMLXMatteTrainable/decoder`` run trains.
    var decoderParts: [Module] { get }
}

enum NFKSideMapRecipe {

    static func freeze(_ net: some NFKSideMapNetwork, trainable: NFKMLXMatteTrainable) {
        net.unfreeze()
        if trainable == .decoder {
            net.freeze()
            net.decoderParts.forEach { $0.unfreeze() }
        }
    }

    static func validate(_ batch: [NFKMLXMatteTrainingExample]) throws {
        guard let first = batch.first else {
            throw NFKMLXError.trainingDataMismatch("a batch needs at least one example")
        }
        for example in batch {
            let shape = example.plate.shape
            guard shape.count == 3, shape[2] == 3, example.matte.shape == [shape[0], shape[1], 1], shape == first.plate.shape,
                  min(shape[0], shape[1]) >= 64 else {
                throw NFKMLXError.trainingDataMismatch("a batch's plates [H, W, 3] and mattes [H, W, 1] share one size of at least "
                                                      + "64 pixels a side; got \(shape) and \(example.matte.shape)")
            }
        }
    }

    static func run<Net: NFKSideMapNetwork>(
        _ net: Net, examples: @escaping (Int) throws -> [NFKMLXMatteTrainingExample], trainable: NFKMLXMatteTrainable,
        optimizer: Optimizer?, learningRate: Float, steps: Int, clipGradientNorm: Float?, accumulationSteps: Int,
        precision: NFKMLXTrainingPrecision, learningRateSchedule: NFKMLXLearningRateSchedule?,
        checkpoint: NFKMLXTrainingCheckpoint?, observer: NFKMLXTrainer.Observer?
    ) throws -> [Float] {
        let first = try examples(0)
        try validate(first)
        let objective = NFKMLXSideMapObjective()
        return try NFKMLXFineTune.run(
            net,
            freezing: { freeze(net, trainable: trainable) },
            optimizer: optimizer,
            reference: { NFKMLXAdam(learningRate: learningRate) },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { step in
                let batch = step == 0 ? first : try examples(step)
                try validate(batch)
                return [MLX.stacked(batch.map(\.plate)), MLX.stacked(batch.map(\.matte))]
            },
            loss: { net, batch in objective.loss(logits: net.trainingLogits(batch[0]), matte: batch[1]) },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, observer: observer)
    }

    /// The plate `[H, W, 3]` and the matte `[H, W]` of an example's images, `0...1`.
    static func tensors(image: CGImage, matte: CGImage) throws -> (plate: MLXArray, matte: MLXArray) {
        guard image.width == matte.width, image.height == matte.height else {
            throw NFKMLXError.trainingDataMismatch("the matte is \(matte.width)×\(matte.height) and its image "
                                                  + "\(image.width)×\(image.height)")
        }
        return (try NFKMLXTrainingData.tensor(image), try NFKMLXTrainingData.matte(matte))
    }

    static func flipped(_ example: NFKMLXMatteTrainingExample, axis: Int) -> NFKMLXMatteTrainingExample {
        let indices = MLXArray((0 ..< example.plate.dim(axis)).reversed().map { Int32($0) })
        return NFKMLXMatteTrainingExample(plate: example.plate.take(indices, axis: axis),
                                          matte: example.matte.take(indices, axis: axis))
    }
}

// MARK: - IS-Net

extension NFKMLXISNetNet: NFKSideMapNetwork {
    func trainingLogits(_ plates: MLXArray) -> [MLXArray] { sideLogits(plates) }
    var decoderParts: [Module] { [stage5d, stage4d, stage3d, stage2d, stage1d, side1, side2, side3, side4, side5, side6] }
}

extension NFKMLXISNet {

    /// The reference's Adam rate. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-3

    /// Builds the network itself, ready to fine-tune: from the release or a file `NFKMLXWeights.save` wrote, or untrained
    /// when `weightsURL` is nil. Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?) throws -> NFKMLXISNetNet {
        let net = NFKMLXISNetNet()
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        return net
    }

    /// Reads one training example as the reference's loader does: both images resized to a square, read back from 8 bits,
    /// the plate less 0.5, and with a seed mirrored half of the time.
    ///
    /// - Parameters:
    ///   - image: the picture.
    ///   - matte: a grayscale image of the picture's size, white on the subject.
    ///   - seed: draws the mirroring. Nil leaves the picture as it is.
    ///   - side: the square's side. The release trains at ``inputSize``; half of it takes a quarter of the memory.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(image: CGImage, matte: CGImage, seed: UInt64? = nil,
                                       side: Int = inputSize) throws -> NFKMLXMatteTrainingExample {
        let (plate, alpha) = try NFKSideMapRecipe.tensors(image: image, matte: matte)
        func read(_ x: MLXArray, channels: Int) -> MLXArray {
            let batched = x.reshaped([1, image.height, image.width, channels])
            let resized = NFKMLXResample.resizeBilinear(batched, height: side, width: side)
            // `type(torch.uint8)` cuts the fraction off. The margin keeps a whole level from falling below itself.
            return (floor(resized * 255 + 1e-3) / 255).reshaped([side, side, channels])
        }
        var example = NFKMLXMatteTrainingExample(plate: read(plate, channels: 3) - 0.5, matte: read(alpha, channels: 1))
        if let seed {
            var generator = NFKMLXSplitMix64(seed: seed)
            if Bool.random(using: &generator) {
                example = NFKSideMapRecipe.flipped(example, axis: 1)
            }
        }
        eval(example.plate, example.matte)
        return example
    }

    /// Fine-tunes the network on a consumer's own mattes, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:)`` to build, this to train, and `NFKMLXWeights.save` to write a
    /// file `backendWithWeightsURL:error:` loads.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``trainingExample(image:matte:seed:side:)``. The reference reads eight. An
    ///     error it throws ends the run.
    ///   - trainable: ``NFKMLXMatteTrainable/everything`` is the reference's.
    ///   - optimizer: nil uses torch's Adam at `learningRate`, held constant.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - learningRate: Adam's rate. An optimizer passed in carries its own.
    ///   - steps: how many updates.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil holds it constant, over the reference's optimizer.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A step at 1024 pixels takes gigabytes and seconds; call it off the
    /// render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXISNetNet, examples: @escaping (Int) throws -> [NFKMLXMatteTrainingExample],
        trainable: NFKMLXMatteTrainable = .everything, optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate, steps: Int, clipGradientNorm: Float? = nil, accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32, learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try NFKSideMapRecipe.run(net, examples: examples, trainable: trainable, optimizer: optimizer, learningRate: learningRate,
                                 steps: steps, clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
                                 precision: precision, learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
                                 observer: observer)
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXISNet backendWithWeightsURL:error:]` loads the result. Blocking; call it off the main and render
    /// threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: the release, or a file an earlier run wrote.
    ///   - images: each example's picture, a `CGImage`.
    ///   - mattes: each picture's grayscale matte at its size, white on the subject, a `CGImage`.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:images:mattes:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, images: [Any], mattes: [Any], options: NFKMLXMatteFineTuneOptions,
                                outputURL: URL) throws -> [NSNumber] {
        let pictures = try options.pictures(images, mattes)
        let net = try network(weightsURL: weightsURL)
        let losses = try fineTune(
            net, examples: options.batches(pictures) { picture, seed in
                try trainingExample(image: picture.image, matte: picture.matte, seed: seed,
                                    side: options.side > 0 ? options.side : inputSize)
            },
            trainable: options.trainable, learningRate: options.learningRate, steps: options.steps,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

// MARK: - U²-Net

extension NFKMLXU2NetNet: NFKSideMapNetwork {
    /// The fused map, then the six side maps.
    func trainingLogits(_ plates: MLXArray) -> [MLXArray] {
        let maps = sideLogits(plates)
        return [NFKFloat64Convolution.apply(outconv, concatenated(maps, axis: 3))] + maps
    }

    var decoderParts: [Module] {
        [stage5d, stage4d, stage3d, stage2d, stage1d, side1, side2, side3, side4, side5, side6, outconv]
    }
}

extension NFKMLXU2Net {

    /// The reference's Adam rate. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-3
    /// The square the reference cuts out of each resized picture. Introduced in InferKit 0.4.0.
    @objc public static let trainingSize = 288

    /// Builds the network itself, ready to fine-tune: from the release or a file `NFKMLXWeights.save` wrote, or untrained
    /// when `weightsURL` is nil. Introduced in InferKit 0.4.0.
    public static func network(variant: NFKMLXU2NetVariant = .full, weightsURL: URL?) throws -> NFKMLXU2NetNet {
        let net = NFKMLXU2NetNet(light: variant == .light)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        return net
    }

    /// Reads one training example as the reference's loader does: the picture resized to ``inputSize`` and its matte with
    /// it by nearest neighbor, both flipped top to bottom half of the time, cut to ``trainingSize`` at a random place,
    /// and normalized.
    ///
    /// - Parameters:
    ///   - image: the picture.
    ///   - matte: a grayscale image of the picture's size, white on the subject.
    ///   - seed: draws the flip and the cut. Nil reads the whole square as it is.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(image: CGImage, matte: CGImage,
                                       seed: UInt64? = nil) throws -> NFKMLXMatteTrainingExample {
        let (plate, alpha) = try NFKSideMapRecipe.tensors(image: image, matte: matte)
        let side = inputSize
        let columns = nearest(from: image.width, to: side), rows = nearest(from: image.height, to: side)
        var example = NFKMLXMatteTrainingExample(
            plate: resized(plate),
            matte: alpha.take(MLXArray(rows), axis: 0).take(MLXArray(columns), axis: 1).expandedDimensions(axis: 2))
        if let seed {
            var generator = NFKMLXSplitMix64(seed: seed)
            if Bool.random(using: &generator) {
                example = NFKSideMapRecipe.flipped(example, axis: 0)
            }
            let top = Int.random(in: 0 ..< side - trainingSize, using: &generator)
            let left = Int.random(in: 0 ..< side - trainingSize, using: &generator)
            let (down, across) = (top ..< top + trainingSize, left ..< left + trainingSize)
            example = NFKMLXMatteTrainingExample(plate: example.plate[down, across], matte: example.matte[down, across])
        }
        // `ToTensorLab` divides the cut plate, and its label, by their own maximum before the normalization.
        example.plate = normalized(example.plate)
        let peak = example.matte.max()
        example.matte = MLX.where(peak .< 1e-6, example.matte, example.matte / maximum(peak, 1e-6))
        eval(example.plate, example.matte)
        return example
    }

    /// scikit-image's nearest-neighbor source index of each output pixel.
    static func nearest(from inSize: Int, to outSize: Int) -> [Int32] {
        (0 ..< outSize).map { index in
            let center = (Double(index) + 0.5) * Double(inSize) / Double(outSize) - 0.5
            return Int32(min(max(Int(center.rounded()), 0), inSize - 1))
        }
    }

    /// Fine-tunes the network on a consumer's own mattes, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(variant:weightsURL:)`` to build, this to train, and `NFKMLXWeights.save` to
    /// write a file `backendWithVariant:weightsURL:error:` loads.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``trainingExample(image:matte:seed:)``. The reference reads twelve. An error
    ///     it throws ends the run.
    ///   - trainable: ``NFKMLXMatteTrainable/everything`` is the reference's.
    ///   - optimizer: nil uses torch's Adam at `learningRate`, held constant.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - learningRate: Adam's rate. An optimizer passed in carries its own.
    ///   - steps: how many updates.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil holds it constant, over the reference's optimizer.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXU2NetNet, examples: @escaping (Int) throws -> [NFKMLXMatteTrainingExample],
        trainable: NFKMLXMatteTrainable = .everything, optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate, steps: Int, clipGradientNorm: Float? = nil, accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32, learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try NFKSideMapRecipe.run(net, examples: examples, trainable: trainable, optimizer: optimizer, learningRate: learningRate,
                                 steps: steps, clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
                                 precision: precision, learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
                                 observer: observer)
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXU2Net backendWithVariant:weightsURL:error:]` loads the result. The parameters are those of
    /// `+[NFKMLXISNet fineTuneWithWeightsURL:images:mattes:options:outputURL:error:]`; the training size is the reference's.
    /// Blocking; call it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(fineTuneWithVariant:weightsURL:images:mattes:options:outputURL:error:)
    public static func fineTune(variant: NFKMLXU2NetVariant, weightsURL: URL, images: [Any], mattes: [Any],
                                options: NFKMLXMatteFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        let pictures = try options.pictures(images, mattes)
        let net = try network(variant: variant, weightsURL: weightsURL)
        let losses = try fineTune(
            net, examples: options.batches(pictures) { picture, seed in
                try trainingExample(image: picture.image, matte: picture.matte, seed: seed)
            },
            trainable: options.trainable, learningRate: options.learningRate, steps: options.steps,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

// MARK: - Objective-C

/// The settings of a background-removal fine-tune from Objective-C. The defaults are the reference's, except the batch.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXMatteFineTuneOptions)
public class NFKMLXMatteFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 100
    /// How many pictures each step reads. The references read eight and twelve.
    @objc public var batchSize = 1
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// Which parameters move.
    @objc public var trainable = NFKMLXMatteTrainable.everything
    /// Adam's rate.
    @objc public var learningRate: Float = 1e-3
    /// The global gradient norm's bound; 0, the default, clips nothing.
    @objc public var clipGradientNorm: Float = 0
    /// IS-Net's training side in pixels; 0, the default, is the release's 1024.
    @objc public var side = 0
    /// Seeds the order of the pictures and what each step draws for them.
    @objc public var seed: UInt64 = 0

    struct Picture {
        let image: CGImage
        let matte: CGImage
    }

    func pictures(_ images: [Any], _ mattes: [Any]) throws -> [Picture] {
        guard !images.isEmpty, images.count == mattes.count else {
            throw NFKMLXError.trainingDataMismatch("each picture needs one matte")
        }
        return try zip(images, mattes).map {
            Picture(image: try NFKMLXImageBridge.cgImage(fromValue: $0), matte: try NFKMLXImageBridge.cgImage(fromValue: $1))
        }
    }

    /// Each step's batch: pictures in a shuffled order that changes at every pass, read by `read` under a seed of their own.
    func batches<Example>(_ pictures: [Picture], read: @escaping (Picture, UInt64) throws -> Example) -> (Int) throws -> [Example] {
        let size = max(batchSize, 1)
        let sampler = NFKMLXBatchSampler(count: pictures.count, batchSize: size, seed: seed)
        return { [seed] step in
            try sampler.indices(forStep: step).enumerated().map { slot, index in
                try read(pictures[index], seed &+ UInt64(step * size + slot))
            }
        }
    }
}
