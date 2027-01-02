//
//  NFKMLXMODNetTraining.swift
//  InferKitMLX
//
//  Training MODNet on a consumer's own portraits, with mattes or without them, as ZHKKKe/MODNet (28165a4) publishes both
//  steps in `src/trainer.py`:
//  - `supervised_training_iter` scores the three branches against a matte: the low-resolution one on the blurred matte
//    at a sixteenth of the size, the high-resolution one inside the trimap's unknown band, and the fused matte
//    everywhere with four times the weight inside the band.
//  - `soc_adaptation_iter` asks the branches of a trained network to agree with each other on unlabeled pictures.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// One labeled portrait: the picture, its matte, and the trimap that marks where the matte is uncertain.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXMODNetTrainingExample {
    /// `[H, W, 3]` in `0...1`, each side a multiple of 32.
    public var image: MLXArray
    /// `[H, W, 1]` in `0...1`.
    public var matte: MLXArray
    /// `[H, W, 1]`: 1 on the subject, 0 on the background, and 0.5 in the band between.
    public var trimap: MLXArray

    /// A nil `trimap` is ``NFKMLXMODNet/trimap(of:band:)`` at its default band.
    public init(image: MLXArray, matte: MLXArray, trimap: MLXArray? = nil) {
        self.image = image
        self.matte = matte
        self.trimap = trimap ?? NFKMLXMODNet.trimap(of: matte)
    }
}

/// The supervised loss of `supervised_training_iter`.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXMODNetObjective: Sendable {
    /// The weight of the low-resolution branch's squared error.
    public var semanticScale: Float
    /// The weight of the high-resolution branch's absolute error inside the band.
    public var detailScale: Float
    /// The weight of the fused matte's two absolute errors.
    public var matteScale: Float

    public init(semanticScale: Float = 10, detailScale: Float = 10, matteScale: Float = 1) {
        self.semanticScale = semanticScale
        self.detailScale = detailScale
        self.matteScale = matteScale
    }

    /// The three terms, weighted.
    ///
    /// - Parameters:
    ///   - prediction: the branches' maps, from ``NFKMLXMODNetNet/branches(_:)``.
    ///   - image: `[N, H, W, 3]` in `0...1`. The compositional error reads it in the network's own `-1...1`.
    ///   - trimap: `[N, H, W, 1]`.
    ///   - matte: `[N, H, W, 1]`.
    public func terms(prediction: (semantic: MLXArray, detail: MLXArray, matte: MLXArray), image: MLXArray,
                      trimap: MLXArray, matte: MLXArray) -> (semantic: MLXArray, detail: MLXArray, matte: MLXArray) {
        let known = trimap .!= 0.5
        let semantic = (prediction.semantic - Self.semanticTarget(matte)).square().mean()
        let detail = abs(MLX.where(known, trimap, prediction.detail) - MLX.where(known, trimap, matte)).mean()

        let picture = image * 2 - 1
        let boundary = MLX.where(known, trimap, prediction.matte)
        let error = abs(prediction.matte - matte).mean()
        let plain = error + 4 * abs(boundary - matte).mean()
        let composition = picture * matte
        let everywhere = abs(picture * prediction.matte - composition).mean()
        let composed = everywhere + 4 * abs(picture * boundary - composition).mean()
        return (semanticScale * semantic, detailScale * detail, matteScale * (plain + composed))
    }

    /// The matte at a sixteenth of its size, blurred.
    static func semanticTarget(_ matte: MLXArray) -> MLXArray {
        blurred(NFKMLXResample.resizeBilinear(matte, height: matte.dim(1) / 16, width: matte.dim(2) / 16))
    }

    /// `GaussianBlurLayer(1, 3)`: a 3 by 3 kernel over a mirrored border. SciPy filters a 3 by 3 impulse whose own border
    /// reflects, so the tails of a Gaussian of deviation 0.8 fold back into the kernel.
    static func blurred(_ x: MLXArray) -> MLXArray {
        let spread: Double = 2 * 0.8 * 0.8
        let tails: [Double] = [0, 1, 4, 9].map { (square: Double) -> Double in exp(-square / spread) }
        let near: Double = tails[1] + tails[2]
        let total: Double = tails[0] + 2 * (near + tails[3])
        let side: Double = near / total
        let row: [Double] = [side, 1 - 2 * side, side]
        let kernel: [Float] = row.flatMap { a in row.map { b in Float(a * b) } }
        return NFKFloat64Convolution.convolve(NFKMLXResample.reflectPadded(x, 1), MLXArray(kernel, [1, 3, 3, 1]))
    }
}

/// The label-free loss of `soc_adaptation_iter`.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXMODNetConsistencyObjective: Sendable {
    /// The weight of the disagreement between the low-resolution branch and the fused matte.
    public var semanticScale: Float
    /// The weight of the drift from the network's earlier detail and matte along the subject's boundary.
    public var detailScale: Float

    public init(semanticScale: Float = 100, detailScale: Float = 1) {
        self.semanticScale = semanticScale
        self.detailScale = detailScale
    }

    /// The two terms, weighted. `earlier` holds the detail and the matte the network gave before the pass over the set.
    ///
    /// @discussion A picture in which the network finds no subject has no boundary and adds nothing to the second term.
    /// The reference divides by its boundary's zero pixels there, and the step that follows makes nearly every weight NaN.
    public func terms(prediction: (semantic: MLXArray, detail: MLXArray, matte: MLXArray),
                      earlier: (detail: MLXArray, matte: MLXArray)) -> (semantic: MLXArray, detail: MLXArray) {
        let (semantic, detail, matte) = prediction
        let band = Self.boundary(semantic: stopGradient(semantic), matte: stopGradient(matte))
        let small = NFKMLXMODNetObjective.semanticTarget(matte)
        func target(_ map: MLXArray) -> MLXArray {
            let map = stopGradient(map)
            return map * (map .> 0.01).asType(map.dtype)
        }
        let agreement = (semantic - target(small)).square().mean() + (small - target(semantic)).square().mean()
        func drift(_ map: MLXArray, _ reference: MLXArray) -> MLXArray {
            ((band * abs(map - reference)).sum(axes: [1, 2, 3]) / maximum(band.sum(axes: [1, 2, 3]), 1)).mean()
        }
        return (semanticScale * agreement, detailScale * (drift(detail, earlier.detail) + drift(matte, earlier.matte)))
    }

    /// 1 where a square of a twentieth of the picture's size holds both subject and background, by the network's own maps.
    static func boundary(semantic: MLXArray, matte: MLXArray) -> MLXArray {
        let (height, width) = (matte.dim(1), matte.dim(2))
        let coarse = NFKMLXResample.resizeBilinear((semantic .> 0.1).asType(.float32), height: height, width: width)
        let subject = (matte .> 0.1).asType(.float32) * coarse
        let side = NFKMLXMODNet.boundarySide(height: height, width: width)
        return (NFKMLXMODNet.dilated(subject, side: side) .!= NFKMLXMODNet.eroded(subject, side: side)).asType(.float32)
    }
}

extension NFKMLXMODNet {

    /// The supervised reference's SGD rate. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 0.01
    /// The adaptation's Adam rate. Introduced in InferKit 0.4.0.
    public static let referenceAdaptationRate: Float = 1e-5

    /// Builds the network itself, ready to train: from the release or a file `NFKMLXWeights.save` wrote, or untrained when
    /// `weightsURL` is nil. Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, configuration: NFKMLXMODNetConfiguration = .base) throws -> NFKMLXMODNetNet {
        let net = makeNet(configuration)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        net.train(false)
        return net
    }

    // MARK: Examples

    /// The trimap of a matte `[H, W, 1]`: 1 where the square of `band` pixels around a pixel is all subject, 0 where it is
    /// all background, and 0.5 elsewhere. The reference leaves its trimaps to the caller; a nil `band` is the twentieth of
    /// the picture's size its adaptation step marks a boundary with. Introduced in InferKit 0.4.0.
    public static func trimap(of matte: MLXArray, band: Int? = nil) -> MLXArray {
        let batched = matte.reshaped([1, matte.dim(0), matte.dim(1), 1])
        let side = max(band ?? boundarySide(height: matte.dim(0), width: matte.dim(1)), 1)
        let subject = eroded((batched .>= 1).asType(.float32), side: side)
        let reached = dilated((batched .> 0).asType(.float32), side: side)
        return MLX.where(subject .== 1, MLXArray(Float(1)), MLX.where(reached .== 0, MLXArray(Float(0)), MLXArray(Float(0.5))))[0]
    }

    static func boundarySide(height: Int, width: Int) -> Int { Int(Double(height + width) / 2 * 0.05) }

    /// SciPy's `grey_dilation` of `[N, H, W, 1]` maps in `0...1` over a square of `side` pixels. An even square reaches one
    /// pixel further down and right.
    static func dilated(_ x: MLXArray, side: Int) -> MLXArray {
        largest(x, side: side, before: (side - 1) / 2)
    }

    /// SciPy's `grey_erosion`, whose even square reaches one pixel further up and left.
    static func eroded(_ x: MLXArray, side: Int) -> MLXArray {
        1 - largest(1 - x, side: side, before: side / 2)
    }

    /// The largest value of each `side` by `side` window that starts `before` pixels above and left of a pixel, cut at the
    /// picture's edge. SciPy mirrors the edge, and a mirrored pixel is always one the cut window holds.
    private static func largest(_ x: MLXArray, side: Int, before: Int) -> MLXArray {
        guard side > 1 else { return x }
        let margin = IntOrPair((before, side - 1 - before))
        let across = MaxPool2d(kernelSize: IntOrPair((1, side)), stride: 1)(padded(x, widths: [0, 0, margin, 0]))
        return MaxPool2d(kernelSize: IntOrPair((side, 1)), stride: 1)(padded(across, widths: [0, margin, 0, 0]))
    }

    /// Reads one labeled portrait: the picture and its matte with the shorter side at `side` pixels, cut to a square.
    ///
    /// @discussion The reference publishes its training step and leaves the loader to the caller, so the cut is this
    /// package's own. The resize is the area interpolation of the reference's inference script.
    ///
    /// - Parameters:
    ///   - image: the picture.
    ///   - matte: a grayscale image of the picture's size, white on the subject.
    ///   - seed: draws where the square falls and whether it is mirrored. Nil takes the middle, as it is.
    ///   - side: the square's side, a multiple of 32.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(image: CGImage, matte: CGImage, seed: UInt64? = nil,
                                       side: Int = 512) throws -> NFKMLXMODNetTrainingExample {
        let (plate, alpha) = try NFKSideMapRecipe.tensors(image: image, matte: matte)
        let both = square(concatenated([plate, alpha.expandedDimensions(axis: 2)], axis: 2), side: side, seed: seed)
        let example = NFKMLXMODNetTrainingExample(image: both[0..., 0..., 0 ..< 3], matte: both[0..., 0..., 3...])
        eval(example.image, example.matte, example.trimap)
        return example
    }

    /// The unlabeled ``trainingExample(image:matte:seed:side:)``: a picture `[side, side, 3]` for `adapt`.
    /// Introduced in InferKit 0.4.0.
    public static func adaptationImage(_ image: CGImage, seed: UInt64? = nil, side: Int = 512) throws -> MLXArray {
        let picture = square(try NFKMLXTrainingData.tensor(image), side: side, seed: seed)
        eval(picture)
        return picture
    }

    private static func square(_ x: MLXArray, side: Int, seed: UInt64?) -> MLXArray {
        let scale = Double(side) / Double(min(x.dim(0), x.dim(1)))
        let height = max(Int((Double(x.dim(0)) * scale).rounded()), side), width = max(Int((Double(x.dim(1)) * scale).rounded()), side)
        let resized = NFKMLXImagePreparation.resizedByArea(x.expandedDimensions(axis: 0), height: height, width: width)[0]
        guard let seed else {
            let (top, left) = ((height - side) / 2, (width - side) / 2)
            return resized[top ..< top + side, left ..< left + side]
        }
        var generator = NFKMLXSplitMix64(seed: seed)
        let top = Int.random(in: 0 ... height - side, using: &generator), left = Int.random(in: 0 ... width - side, using: &generator)
        let cut = resized[top ..< top + side, left ..< left + side]
        return Bool.random(using: &generator) ? cut[0..., .stride(by: -1)] : cut
    }

    // MARK: Training

    /// Freezes what `trainable` leaves alone: the encoder, for ``NFKMLXMatteTrainable/decoder``.
    static func freeze(_ net: NFKMLXMODNetNet, trainable: NFKMLXMatteTrainable) {
        net.unfreeze()
        if trainable == .decoder {
            net.backbone.freeze()
        }
    }

    /// Fine-tunes the network on labeled portraits, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:configuration:)`` to build, this to train, and
    /// `NFKMLXWeights.save` to write a file `backendWithWeightsURL:error:` loads.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``trainingExample(image:matte:seed:side:)``. The reference reads 16. An
    ///     error it throws ends the run.
    ///   - trainable: ``NFKMLXMatteTrainable/everything`` is the reference's.
    ///   - objective: the weights of the three branches' losses; the reference's by default.
    ///   - optimizer: nil uses torch's SGD at `learningRate` with momentum 0.9, a tenth of the rate after each quarter of
    ///     the run.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - learningRate: the rate the optimizer starts from.
    ///   - steps: how many updates to train for.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil takes a tenth of it after each quarter of the run,
    ///     with the reference's optimizer.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXMODNetNet, examples: @escaping (Int) throws -> [NFKMLXMODNetTrainingExample],
        trainable: NFKMLXMatteTrainable = .everything, objective: NFKMLXMODNetObjective = NFKMLXMODNetObjective(),
        optimizer: Optimizer? = nil, learningRate: Float = referenceLearningRate, steps: Int,
        clipGradientNorm: Float? = nil, accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        func read(_ step: Int) throws -> [MLXArray] {
            let batch = try examples(step)
            try validate(batch.map(\.image))
            guard batch.allSatisfy({ $0.matte.shape == [$0.image.dim(0), $0.image.dim(1), 1] && $0.trimap.shape == $0.matte.shape }) else {
                throw NFKMLXError.trainingDataMismatch("a portrait's matte and trimap are [H, W, 1] at its picture's size")
            }
            return [MLX.stacked(batch.map(\.image)), MLX.stacked(batch.map(\.trimap)), MLX.stacked(batch.map(\.matte))]
        }
        let first = try read(0), quarter = max(steps / 4, 1)
        return try NFKMLXFineTune.run(
            net,
            freezing: { freeze(net, trainable: trainable) },
            optimizer: optimizer,
            reference: { NFKMLXReferenceOptimizers.sgd(learningRate: learningRate, momentum: 0.9, over: net) { _ in (1, 0) } },
            referenceSchedule: { .multiStep(milestones: [quarter, 2 * quarter, 3 * quarter], gamma: 0.1) },
            steps: steps,
            arrays: { step in step == 0 ? first : try read(step) },
            loss: { net, arrays in
                let terms = objective.terms(prediction: net.branches(arrays[0]), image: arrays[0], trimap: arrays[1], matte: arrays[2])
                return terms.semantic + terms.detail + terms.matte
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
            observer: observer)
    }

    /// Adapts a trained network to a consumer's own pictures without any matte, returning the loss from each step.
    ///
    /// @discussion The low-resolution branch and the fused matte learn to agree with each other, and the detail and the
    /// matte along the subject's boundary are held near what the network gave before the pass. The normalizations keep the
    /// release's running statistics. The step needs a network that mattes already; an untrained one has nothing to agree on.
    ///
    /// - Parameters:
    ///   - net: the trained network.
    ///   - images: one batch per step `[N, H, W, 3]` in `0...1`, each side a multiple of 32. The reference reads one
    ///     picture. An error it throws ends the run.
    ///   - optimizer: nil uses torch's Adam at `learningRate` with betas 0.9 and 0.99, held constant.
    ///   - objective: the weights of the consistency terms; the reference's by default.
    ///   - stepsPerPass: how many steps a pass over the pictures takes. Each pass begins by copying the network it is held
    ///     near.
    ///   - learningRate: the rate the optimizer starts from.
    ///   - steps: how many updates to train for.
    ///   - clipGradientNorm: bounds the global gradient norm.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil holds it constant, with the reference's optimizer.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func adapt(
        _ net: NFKMLXMODNetNet, images: @escaping (Int) throws -> MLXArray, stepsPerPass: Int,
        objective: NFKMLXMODNetConsistencyObjective = NFKMLXMODNetConsistencyObjective(), optimizer: Optimizer? = nil,
        learningRate: Float = referenceAdaptationRate, steps: Int, clipGradientNorm: Float? = nil,
        accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        func read(_ step: Int) throws -> MLXArray {
            let batch = try images(step)
            guard batch.ndim == 4 else {
                throw NFKMLXError.trainingDataMismatch("a batch of pictures is [N, H, W, 3]; got \(batch.shape)")
            }
            try validate([batch[0]])
            return batch
        }
        let first = try read(0), earlier = makeNet(net.configuration)
        var copied = false
        let carried = NFKMLXCarriedState(
            name: "earlier", arrays: { Dictionary(uniqueKeysWithValues: earlier.parameters().flattened()) },
            restore: { stored in
                guard !stored.isEmpty else { return }
                try NFKMLXWeights.apply(stored.map { ($0.key, $0.value) }, to: earlier, verifyShapes: true)
                earlier.train(false)
                copied = true
            })
        return try NFKMLXFineTune.run(
            net,
            carrying: [carried],
            freezing: { freeze(net, trainable: .everything) },
            optimizer: optimizer,
            reference: { NFKMLXAdam(learningRate: learningRate, betas: (0.9, 0.99)) },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { step in
                let pictures = step == 0 ? first : try read(step)
                // A run resumed within a pass from a file that holds no copy is held to the checkpoint's own weights.
                if !copied || step % max(stepsPerPass, 1) == 0 {
                    copied = true
                    earlier.update(parameters: net.parameters().mapValues { $0 * 1 })
                    earlier.train(false)
                    eval(earlier.parameters())
                }
                // Before the loss, since a half-precision step casts the statistics by the mode it starts in.
                net.holdNormalizationStatistics()
                let held = earlier.branches(pictures)
                eval(held.detail, held.matte)
                return [pictures, held.detail, held.matte]
            },
            loss: { net, arrays in
                let terms = objective.terms(prediction: net.branches(arrays[0]), earlier: (arrays[1], arrays[2]))
                return terms.semantic + terms.detail
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
            observer: observer)
    }

    private static func validate(_ images: [MLXArray]) throws {
        guard let first = images.first else {
            throw NFKMLXError.trainingDataMismatch("a batch needs at least one picture")
        }
        for image in images where image.ndim != 3 || image.dim(2) != 3 || image.shape != first.shape
            || image.dim(0) % 32 != 0 || image.dim(1) % 32 != 0 || min(image.dim(0), image.dim(1)) < 64 {
            throw NFKMLXError.trainingDataMismatch("a batch's pictures [H, W, 3] share one size of 64 pixels or more, each side a "
                                                  + "multiple of 32; got \(image.shape)")
        }
    }

    // MARK: Objective-C

    /// Fine-tunes the network on labeled portraits and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXMODNet backendWithWeightsURL:error:]` loads the result. Blocking; call it off the main and render
    /// threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: the release, or a file an earlier run wrote.
    ///   - images: each portrait, a `CGImage`.
    ///   - mattes: each portrait's grayscale matte at its size, white on the subject, a `CGImage`.
    ///   - options: the run's settings. Its `learningRate` default of 1e-3 is a tenth of the reference's; its `side` of 0
    ///     is 512.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:images:mattes:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, images: [Any], mattes: [Any], options: NFKMLXMatteFineTuneOptions,
                                outputURL: URL) throws -> [NSNumber] {
        let pictures = try options.pictures(images, mattes)
        let net = try network(weightsURL: weightsURL)
        let side = options.side > 0 ? options.side : 512
        let losses = try fineTune(
            net, examples: options.batches(pictures) { picture, seed in
                try trainingExample(image: picture.image, matte: picture.matte, seed: seed, side: side)
            },
            trainable: options.trainable, learningRate: options.learningRate, steps: options.steps,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// Adapts the network to unlabeled pictures and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion Reads `steps`, `side`, `batchSize`, `accumulationSteps`, `clipGradientNorm`, and `seed` from `options`,
    /// and runs at the reference's own rate of 1e-5. Blocking; call it off the main and render threads.
    /// Introduced in InferKit 0.4.0.
    @objc(adaptWithWeightsURL:images:options:outputURL:error:)
    public static func adapt(weightsURL: URL, images: [Any], options: NFKMLXMatteFineTuneOptions,
                             outputURL: URL) throws -> [NSNumber] {
        guard !images.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("the adaptation needs at least one picture")
        }
        let pictures = try images.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let net = try network(weightsURL: weightsURL)
        let size = max(options.batchSize, 1), side = options.side > 0 ? options.side : 512, seed = options.seed
        let sampler = NFKMLXBatchSampler(count: pictures.count, batchSize: size, seed: seed)
        let losses = try adapt(
            net, images: { step in
                MLX.stacked(try sampler.indices(forStep: step).enumerated().map { slot, index in
                    try adaptationImage(pictures[index], seed: seed &+ UInt64(step * size + slot), side: side)
                })
            },
            stepsPerPass: (pictures.count + size - 1) / size, steps: options.steps,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}
