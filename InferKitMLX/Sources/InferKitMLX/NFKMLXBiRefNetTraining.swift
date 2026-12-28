//
//  NFKMLXBiRefNetTraining.swift
//  InferKitMLX
//
//  Fine-tuning BiRefNet on a consumer's own pictures and mattes: the step of ZhengPeng7/BiRefNet at 0dcc783 (`train.py`,
//  `loss.py`, `config.py`). Four maps are scored against the matte, and three heads learn where the picture's own edges
//  meet the object's.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// What a BiRefNet is trained for. The reference weighs its loss, sets its rate, and closes a run by the task.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXBiRefNetTask)
public enum NFKMLXBiRefNetTask: Int, Sendable {
    /// Background removal over any subject, the released checkpoint's own task.
    case general
    /// Crisp masks of one object: the reference's DIS5K, COD, and HRSOD settings.
    case dichotomous
    /// Soft mattes: hair, fur, and glass.
    case matting
}

/// The reference's loss over a training pass's maps.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXBiRefNetObjective: Sendable, Equatable {
    /// The weight of the mean binary cross-entropy.
    public var crossEntropy: Float
    /// The weight of one less the intersection over the union, added up over the batch's pictures.
    public var overlap: Float
    /// The weight of the mean absolute difference.
    public var absoluteDifference: Float
    /// The weight of the structural dissimilarity under an 11-pixel Gaussian window.
    public var similarity: Float
    /// The weight of the gradient maps' cross-entropy.
    public var edges: Float = 1

    /// The reference's weights for `task`, in the closing pass numbered `closingPass` from one, or before the closing
    /// passes at zero.
    public init(task: NFKMLXBiRefNetTask = .general, closingPass: Int = 0) {
        crossEntropy = 30
        overlap = task == .matting ? 0 : 0.5
        absoluteDifference = task == .dichotomous ? 0 : 100
        similarity = 10
        guard closingPass > 0 else { return }
        let passes = Float(closingPass)
        if task == .matting {
            similarity *= powf(0.9, passes)
        } else {
            crossEntropy = 0
            overlap *= powf(0.5, passes)
            absoluteDifference *= powf(0.9, passes)
        }
    }

    /// - Parameters:
    ///   - maps: each scored map before its sigmoid, `[N, h, w, 1]` at any size.
    ///   - edgeMaps: the gradient heads' maps before the sigmoid, one for each of `maps` but the last.
    ///   - plates: the pictures the network read, `[N, H, W, 3]`.
    ///   - matte: `[N, H, W, 1]` in `0...1`.
    public func loss(maps: [MLXArray], edgeMaps: [MLXArray], plates: MLXArray, matte: MLXArray) -> MLXArray {
        let (height, width) = (matte.dim(1), matte.dim(2))
        func whole(_ map: MLXArray) -> MLXArray {
            NFKMLXResample.resizeBilinearAlignCorners(NFKFloat64Layers.full(map), height: height, width: width)
        }
        let maps = maps.map(whole)
        var total = MLXArray(Float(0))
        for map in maps {
            total = total + score(map, matte)
        }
        guard edges != 0, !edgeMaps.isEmpty else { return total }
        // The label is the picture's Laplacian where the map itself sees the object, and the map learns from it too.
        let drawn = Self.laplacian(NFKFloat64Layers.full(plates))
        for (edgeMap, map) in zip(edgeMaps, maps) {
            total = total + edges * Self.crossEntropy(whole(edgeMap), NFKFloat64Layers.sigmoid(drawn * map))
        }
        return total
    }

    /// One map's part of the loss.
    private func score(_ map: MLXArray, _ matte: MLXArray) -> MLXArray {
        let probability = NFKFloat64Layers.sigmoid(map)
        var total = MLXArray(Float(0))
        if crossEntropy != 0 {
            total = total + crossEntropy * Self.crossEntropy(map, matte)
        }
        if overlap != 0 {
            total = total + overlap * Self.missedOverlap(probability, matte)
        }
        if absoluteDifference != 0 {
            total = total + absoluteDifference * abs(probability - matte).mean()
        }
        if similarity != 0 {
            total = total + similarity * Self.dissimilarity(probability, matte)
        }
        return total
    }

    /// The mean binary cross-entropy of a map against its target, from the map before its sigmoid. The reference's `BCELoss`
    /// reads the sigmoid, so it saturates where a float32 one does.
    static func crossEntropy(_ map: MLXArray, _ target: MLXArray) -> MLXArray {
        NFKProbabilityEntropy.mean(map, target, roundsProbability: false)
    }

    /// One less the intersection over the union of each picture, added up: the reference returns the batch's sum.
    static func missedOverlap(_ probability: MLXArray, _ matte: MLXArray) -> MLXArray {
        let intersection = (probability * matte).sum(axes: [1, 2, 3])
        let union = probability.sum(axes: [1, 2, 3]) + matte.sum(axes: [1, 2, 3]) - intersection
        return (1 - intersection / union).sum()
    }

    /// The reference's window, row by row. It forms the window in float32, and the variances subtract nearly equal blurs,
    /// so the rounding of its sum shows in the gradient.
    static let similarityWindow: [Float] = {
        let line = (-5 ... 5).map { (offset: Int) -> Float in Float(exp(-Double(offset * offset) / 4.5)) }
        let sum = Float(line.reduce(0.0) { $0 + Double($1) })
        let shares = line.map { $0 / sum }
        return shares.flatMap { (row: Float) -> [Float] in shares.map { row * $0 } }
    }()

    /// `1 - (1 + SSIM) / 2` under an 11-pixel Gaussian of deviation 1.5, zeros past the border.
    static func dissimilarity(_ probability: MLXArray, _ matte: MLXArray) -> MLXArray {
        let window = MLXArray(similarityWindow, [1, 11, 11, 1])
        func blurred(_ x: MLXArray) -> MLXArray {
            guard x.dtype == .float64 else { return conv2d(x, window, padding: 5) }
            return NFKFloat64Convolution.convolve(NFKMLXResample.spatiallyPadded(x, 5, value: 0), window)
        }
        let meanA = blurred(probability), meanB = blurred(matte)
        let squareA = meanA.square(), squareB = meanB.square(), product = meanA * meanB
        let varianceA = blurred(probability.square()) - squareA
        let varianceB = blurred(matte.square()) - squareB
        let covariance = blurred(probability * matte) - product
        let c1: Float = 0.01 * 0.01, c2: Float = 0.03 * 0.03
        let numerator = (2 * product + c1) * (2 * covariance + c2)
        let denominator = (squareA + squareB + c1) * (varianceA + varianceB + c2)
        return 1 - (1 + (numerator / denominator).mean()) / 2
    }

    /// kornia's 5×5 Laplacian of the plates' channel mean, its kernel over its absolute sum, the border reflected.
    static func laplacian(_ plates: MLXArray) -> MLXArray {
        func reflected(_ count: Int) -> MLXArray {
            let inside = (0 ..< count).map { Int32($0) }
            return MLXArray([2, 1] + inside + [Int32(count - 2), Int32(count - 3)])
        }
        let gray = plates.mean(axis: 3, keepDims: true)
        let bordered = gray.take(reflected(plates.dim(1)), axis: 1).take(reflected(plates.dim(2)), axis: 2)
        var kernel = [Float](repeating: 1.0 / 48, count: 25)
        kernel[12] = -24.0 / 48
        return NFKFloat64Convolution.convolve(bordered, MLXArray(kernel, [1, 5, 5, 1]))
    }
}

extension NFKMLXBiRefNetModel {

    /// What the reference's trainer scores: the three decoder stages' side maps, coarse to fine, and the final map, each
    /// before its sigmoid; and the gradient heads' maps of the same three stages.
    func trainingMaps(_ plates: MLXArray) -> (maps: [MLXArray], edgeMaps: [MLXArray]) {
        let result = decoded(plates)
        let maps = zip([decoder.sideMap4, decoder.sideMap3, decoder.sideMap2], result.blocks).map(NFKFloat64Convolution.apply)
            + [result.logit]
        let edgeMaps = zip([decoder.edgeMap4[0], decoder.edgeMap3[0], decoder.edgeMap2[0]], result.gates)
            .map(NFKFloat64Convolution.apply)
        return (maps, edgeMaps)
    }

    /// Chooses what a run trains. A backbone that trains drops residuals as the reference's does.
    func prepare(training trainable: NFKMLXMatteTrainable) {
        unfreeze()
        if trainable == .decoder {
            encoder.backbone.freeze()
        }
        encoder.backbone.setStochasticDepth(trainable == .everything ? 0.2 : 0)
    }

    /// Sets the part of the values the decoder's blocks drop in training.
    func setDropout(_ rate: Float) {
        for module in modules() {
            (module as? NFKASPPDeformable)?.dropout = rate
        }
    }
}

extension NFKMLXBiRefNet {

    /// The reference's AdamW rate: 1e-4 for dichotomous masks and 1e-5 for the other tasks at a batch of four, scaled by
    /// the square root of the batch. Introduced in InferKit 0.4.0.
    public static func referenceLearningRate(task: NFKMLXBiRefNetTask = .general, batchSize: Int) -> Float {
        (task == .dichotomous ? 1e-4 : 1e-5) * (Float(batchSize) / 4).squareRoot()
    }

    /// Reads one training example as the reference's data set does: both images resized to a square, read back from 8
    /// bits, and the plate normalized.
    ///
    /// With a seed the example varies as the reference's does: half are mirrored; the brightness and the contrast move
    /// between a half and one and a half, the color between none and twice, and the sharpness up to three times; a fifth
    /// are turned by up to 15 degrees; and one pixel in 667 turns black or white.
    ///
    /// - Parameters:
    ///   - image: the picture.
    ///   - matte: a grayscale image of the picture's size, white on the subject.
    ///   - seed: draws the changes. Nil leaves the picture as it is.
    ///   - side: the square's side, a multiple of 32. The release trains at ``inputSize``; half of it takes a quarter of
    ///     the memory.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(image: CGImage, matte: CGImage, seed: UInt64? = nil,
                                       side: Int = inputSize) throws -> NFKMLXMatteTrainingExample {
        let (plate, alpha) = try NFKSideMapRecipe.tensors(image: image, matte: matte)
        func read(_ x: MLXArray, channels: Int) -> MLXArray {
            NFKMLXImagePreparation.openCVLinearResized(x.reshaped([image.height, image.width, channels]), height: side, width: side)
        }
        let mean = MLXArray([Float(0.485), 0.456, 0.406]), deviation = MLXArray([Float(0.229), 0.224, 0.225])
        var pixels = read(plate, channels: 3), mask = read(alpha, channels: 1)
        if let seed {
            (pixels, mask) = varied(pixels, mask, seed: seed)
        }
        let example = NFKMLXMatteTrainingExample(plate: (pixels - mean) / deviation, matte: mask)
        eval(example.plate, example.matte)
        return example
    }

    /// The reference's `preproc`: a mirror, four changes of color, a turn, and specks, in its order and its steps.
    private static func varied(_ plate: MLXArray, _ matte: MLXArray, seed: UInt64) -> (plate: MLXArray, matte: MLXArray) {
        var generator = NFKMLXSplitMix64(seed: seed)
        var (picture, mask) = (NFKPillowPicture(plate), NFKPillowPicture(matte))
        if Bool.random(using: &generator) {
            (picture, mask) = (picture.mirrored(), mask.mirrored())
        }
        func tenths(_ range: ClosedRange<Int>) -> Double { Double(Int.random(in: range, using: &generator)) / 10 }
        picture = picture.brightness(tenths(5 ... 15)).contrast(tenths(5 ... 15)).saturation(tenths(0 ... 20))
            .sharpness(tenths(0 ... 30))
        if Double.random(in: 0 ..< 1, using: &generator) > 0.8 {
            let degrees = Double(Int.random(in: -15 ..< 15, using: &generator))
            (picture, mask) = (picture.rotated(degrees: degrees), mask.rotated(degrees: degrees))
        }
        for _ in 0 ..< Int(0.0015 * Double(picture.width * picture.height)) {
            let place = Int.random(in: 0 ..< picture.width * picture.height, using: &generator) * 3
            let level: UInt8 = Bool.random(using: &generator) ? 255 : 0
            picture.pixels.replaceSubrange(place ..< place + 3, with: [level, level, level])
        }
        return (picture.tensor, mask.tensor)
    }

    /// The closing pass update `step` falls in, counted from one, or zero before them.
    static func closingPass(of step: Int, steps: Int, closingPasses: Int, stepsPerPass: Int) -> Int {
        let start = steps - closingPasses * stepsPerPass
        guard closingPasses > 0, stepsPerPass > 0, step >= start else { return 0 }
        return (step - start) / stepsPerPass + 1
    }

    /// Fine-tunes the network on a consumer's own mattes, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:configuration:)`` to build, this to train, and
    /// `NFKMLXWeights.save` to write a file `backendWithWeightsURL:error:` loads.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``trainingExample(image:matte:seed:side:)``. The reference reads eight. An
    ///     error it throws ends the run.
    ///   - task: weighs the loss and picks the rate.
    ///   - trainable: ``NFKMLXMatteTrainable/decoder`` trains the squeeze block and the decoder over a frozen backbone.
    ///     ``NFKMLXMatteTrainable/everything`` is the reference's, and takes the backbone's gradients and moments too.
    ///   - optimizer: nil uses torch's AdamW with a decay of 0.01, held constant.
    ///   - learningRate: nil uses ``referenceLearningRate(task:batchSize:)`` for the first batch's size.
    ///   - closingPasses: how many passes over the set the run ends with under the closing weights of
    ///     ``NFKMLXBiRefNetObjective/init(task:closingPass:)``. The reference closes with 20, 40 for its largest
    ///     dichotomous set, and 10 for mattes; nothing closes here unless asked.
    ///   - stepsPerPass: how many updates one pass over the set takes.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil holds the reference's constant rate.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: draws the dropout and the backbone's skipped residuals, so a run repeats. Nil draws them from MLX's own random state.
    ///   - observer: receives each step and can end the run early.
    ///   - steps: how many updates to train for.
    ///
    /// A step takes gigabytes and seconds; call it off the render thread.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXBiRefNetModel, examples: @escaping (Int) throws -> [NFKMLXMatteTrainingExample],
        task: NFKMLXBiRefNetTask = .general, trainable: NFKMLXMatteTrainable = .decoder, optimizer: Optimizer? = nil,
        learningRate: Float? = nil, steps: Int, closingPasses: Int = 0, stepsPerPass: Int = 0,
        clipGradientNorm: Float? = nil, accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        func batch(_ step: Int) throws -> [NFKMLXMatteTrainingExample] {
            let batch = try examples(step)
            try NFKSideMapRecipe.validate(batch)
            guard batch[0].plate.dim(0) % 32 == 0, batch[0].plate.dim(1) % 32 == 0 else {
                throw NFKMLXError.trainingDataMismatch("a plate's sides are multiples of 32; got \(batch[0].plate.shape)")
            }
            return batch
        }
        let first = try batch(0)
        var objective = NFKMLXBiRefNetObjective(task: task)
        let rate = learningRate ?? referenceLearningRate(task: task, batchSize: first.count)
        return try NFKMLXFineTune.run(
            net,
            freezing: { net.prepare(training: trainable) },
            optimizer: optimizer,
            reference: { NFKMLXReferenceOptimizers.adamW(learningRate: rate, weightDecay: 1e-2) },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { step in
                let examples = step == 0 ? first : try batch(step)
                let pass = closingPass(of: step / max(accumulationSteps, 1), steps: steps, closingPasses: closingPasses,
                                       stepsPerPass: stepsPerPass)
                objective = NFKMLXBiRefNetObjective(task: task, closingPass: pass)
                return [MLX.stacked(examples.map(\.plate)), MLX.stacked(examples.map(\.matte))]
            },
            loss: { net, arrays in
                let (plates, mattes) = (arrays[0], arrays[1])
                let scored = net.trainingMaps(plates)
                return objective.loss(maps: scored.maps, edgeMaps: scored.edgeMaps, plates: plates, matte: mattes)
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: observer)
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXBiRefNet backendWithWeightsURL:error:]` loads the result. Blocking; call it off the main and
    /// render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: the release, or a file an earlier run wrote.
    ///   - images: each example's picture, a `CGImage`.
    ///   - mattes: each picture's grayscale matte at its size, white on the subject, a `CGImage`.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:images:mattes:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, images: [Any], mattes: [Any], options: NFKMLXBiRefNetFineTuneOptions,
                                outputURL: URL) throws -> [NSNumber] {
        let pictures = try options.pictures(images, mattes)
        let net = try network(weightsURL: weightsURL)
        let batchSize = max(options.batchSize, 1)
        let updatesPerPass = (pictures.count + batchSize - 1) / batchSize / max(options.accumulationSteps, 1)
        let losses = try fineTune(
            net, examples: options.batches(pictures) { picture, seed in
                try trainingExample(image: picture.image, matte: picture.matte, seed: seed,
                                    side: options.side > 0 ? options.side : inputSize)
            },
            task: options.task, trainable: options.trainable,
            learningRate: options.learningRate > 0 ? options.learningRate : nil, steps: options.steps,
            closingPasses: options.closingPasses, stepsPerPass: max(updatesPerPass, 1),
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps, seed: options.seed)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

// MARK: - Objective-C

/// The settings of a BiRefNet fine-tune from Objective-C.
///
/// @discussion Two inherited defaults differ: `trainable` is the decoder, and a `learningRate` of 0 is the reference's for
/// the task and the batch. `side` is the training side in pixels, a multiple of 32; 0 is the release's 1024.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXBiRefNetFineTuneOptions)
public final class NFKMLXBiRefNetFineTuneOptions: NFKMLXMatteFineTuneOptions {
    /// Weighs the loss and picks the rate.
    @objc public var task = NFKMLXBiRefNetTask.general
    /// How many passes over the pictures the run ends with under the reference's closing weights; 0, the default, is none.
    @objc public var closingPasses = 0

    @objc public override init() {
        super.init()
        trainable = .decoder
        learningRate = 0
    }
}
