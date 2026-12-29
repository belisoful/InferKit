//
//  NFKMLXMarigoldTraining.swift
//  InferKitMLX
//
//  Fine-tuning Marigold depth on a consumer's own pictures and depth maps, the way its authors train it (prs-eth/Marigold at
//  2bfbdea, `src/trainer/marigold_depth_trainer.py`): the depth map goes through the image autoencoder, the UNet predicts the
//  velocity of its noised latent beside the picture's latent, and the squared error counts only where the depth is known.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

// MARK: - The objective

/// The objective Marigold trains against.
///
/// @discussion Each picture takes its own timestep, uniform over the 1000 training steps. The loss is the mean squared error of
/// the predicted velocity over the latent cells whose every pixel has a known depth. Measured against the trainer's step by
/// `run_reference.py marigold_loss`. Introduced in InferKit 0.4.0.
public struct NFKMLXMarigoldObjective: Sendable {
    /// Whether the noise schedule ends at no signal at all, as the trainer's does for the v1.1 releases. The v1.0 releases
    /// train and sample on Stable Diffusion's own schedule, which false, the default, keeps.
    public var rescalesTerminalSNR: Bool
    /// How much of the coarser draws joins the noise (multi-resolution noise). Nil draws plain noise.
    public var multiResolutionStrength: Float?
    /// Scales the strength by each picture's timestep, so an almost clean latent takes almost plain noise.
    public var annealsNoise: Bool

    public init(rescalesTerminalSNR: Bool = false, multiResolutionStrength: Float? = 0.9, annealsNoise: Bool = true) {
        self.rescalesTerminalSNR = rescalesTerminalSNR
        self.multiResolutionStrength = multiResolutionStrength
        self.annealsNoise = annealsNoise
    }

    /// The objective on the noise schedule of the release at `directoryURL`, as its `scheduler/scheduler_config.json` states it.
    public static func release(directoryURL: URL) throws -> NFKMLXMarigoldObjective {
        NFKMLXMarigoldObjective(rescalesTerminalSNR: try NFKMLXMarigoldModel.Schedule(directoryURL: directoryURL).rescalesTerminalSNR)
    }

    private static let plain = NFKVelocitySchedule(NFKMLXMarigoldModel.makeScheduler())
    private static let rescaled = NFKVelocitySchedule(NFKMLXMarigoldModel.makeScheduler(.init(rescalesTerminalSNR: true)))

    var schedule: NFKVelocitySchedule { rescalesTerminalSNR ? Self.rescaled : Self.plain }

    /// `latents` `[B, h, w, C]` noised to `timesteps` `[B]`.
    public func noised(_ latents: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        schedule.noised(latents, noise: noise, timesteps: timesteps)
    }

    /// The velocity the prediction is scored against.
    public func target(latents: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        schedule.velocity(latents, noise: noise, timesteps: timesteps)
    }

    /// The batch's loss.
    ///
    /// - Parameters:
    ///   - prediction: the velocity the network predicts.
    ///   - latents: the clean depth latents.
    ///   - noise: the noise mixed into them.
    ///   - timesteps: each example's timestep, `[B]`.
    ///   - valid: `[B, h, w, 1]`, 1 where the latent cell's depth is known.
    public func loss(prediction: MLXArray, latents: MLXArray, noise: MLXArray, timesteps: MLXArray, valid: MLXArray) -> MLXArray {
        let error = prediction.asType(.float32) - target(latents: latents, noise: noise, timesteps: timesteps)
        let known = valid.asType(.float32)
        return (error.square() * known).sum() / (known.sum() * Float(latents.dim(3)))
    }

    /// The trainer's multi-resolution noise: a draw at the latent's size, and one more at each of `levels`' sizes, enlarged and
    /// weighted by a rising power of each picture's strength, all brought back to a standard deviation of 1.
    static func multiResolutionNoise(_ noise: MLXArray, levels: [MLXArray], strengths: MLXArray) -> MLXArray {
        let strengths = strengths.reshaped([-1, 1, 1, 1])
        var weight = MLXArray.ones(like: strengths), sum = noise
        for level in levels {
            sum = sum + weight * NFKMLXResample.resizeBilinear(level, height: noise.dim(1), width: noise.dim(2))
            weight = weight * strengths
        }
        return sum / sqrt(variance(sum, ddof: 1))
    }

    /// The sizes the coarser draws take: each reduces the one before by a random factor between 2 and 4 raised to its index, so
    /// the first keeps the latent's size, until one side is a single cell or ten are drawn.
    static func levelSizes(height: Int, width: Int, factor: () -> Float) -> [(height: Int, width: Int)] {
        var sizes = [(height: Int, width: Int)](), size = (height: height, width: width)
        for index in 0 ..< 10 {
            let factor = powf(factor(), Float(index))
            size = (max(1, Int(Float(size.height) / factor)), max(1, Int(Float(size.width) / factor)))
            sizes.append(size)
            if size.height == 1 || size.width == 1 {
                break
            }
        }
        return sizes
    }

    /// One batch's random draws: a timestep per picture, and the noise.
    func draws(shape: [Int], seed: UInt64) -> (timesteps: MLXArray, noise: MLXArray) {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 12)
        let timesteps = MLXRandom.randInt(low: 0, high: NFKMLXSDObjective.trainingSteps, [shape[0]], key: keys[0]).asType(.int32)
        let noise = MLXRandom.normal(shape, key: keys[1])
        guard let strength = multiResolutionStrength else {
            return (timesteps, noise)
        }
        var generator = NFKMLXSplitMix64(seed: seed)
        let sizes = Self.levelSizes(height: shape[1], width: shape[2]) { Float.random(in: 2 ..< 4, using: &generator) }
        let levels = sizes.enumerated().map { index, size in
            MLXRandom.normal([shape[0], size.height, size.width, shape[3]], key: keys[index + 2])
        }
        let share = annealsNoise ? timesteps.asType(.float32) / Float(NFKMLXSDObjective.trainingSteps) : MLXArray.ones([shape[0]])
        return (timesteps, Self.multiResolutionNoise(noise, levels: levels, strengths: strength * share))
    }
}

// MARK: - Examples

/// A picture and its depth as the UNet trains on them.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXMarigoldTrainingExample {
    /// The picture's latent, `[h, w, 4]`, scaled.
    public var image: MLXArray
    /// The depth map's latent, `[h, w, 4]`, scaled.
    public var depth: MLXArray
    /// 1 where the latent cell's depth is known, `[h, w, 1]`.
    public var valid: MLXArray
    /// The empty prompt's states the UNet cross-attends to, `[tokens, crossAttentionDimensions]`.
    public var context: MLXArray

    public init(image: MLXArray, depth: MLXArray, valid: MLXArray, context: MLXArray) {
        self.image = image
        self.depth = depth
        self.valid = valid
        self.context = context
    }
}

/// Builds training examples from pictures and depth maps with a release's own autoencoder.
///
/// @discussion The picture is resized as inference resizes it. The depth is mapped so its 2nd percentile is −1 and its 98th is 1,
/// clipped, which leaves its unit and its offset out of what the model learns, and takes the nearest value of each output pixel.
/// Release the reader once every example is built: the UNet trains without it. Introduced in InferKit 0.4.0.
public final class NFKMLXMarigoldExampleReader {

    /// The longer side a picture trains at, in pixels. The trainer's pictures are 640 × 480.
    public let resolution: Int
    let vae: NFKMLXSDAutoencoder
    let context: MLXArray

    /// Reads `vae/`, `text_encoder/`, and `tokenizer/` of a release directory. The text encoder is released once it has encoded
    /// the empty prompt.
    public convenience init(directoryURL: URL, resolution: Int = 640) throws {
        let files = try NFKMLXSDReleaseFiles(directoryURL: directoryURL)
        let vae = NFKMLXSDAutoencoder(configuration: .stableDiffusion)
        try NFKMLXStableDiffusionModels.loadVAEWeights(into: vae, from: files.vae)
        try self.init(vae: vae, context: NFKMLXMarigold.emptyPromptContext(textEncoderURL: files.textEncoder,
                                                                           tokenizerURL: files.tokenizer), resolution: resolution)
    }

    init(vae: NFKMLXSDAutoencoder, context: MLXArray, resolution: Int) throws {
        guard resolution > 0 else {
            throw NFKMLXError.unsupportedConfiguration("a training resolution is a positive number of pixels, not \(resolution)")
        }
        self.vae = vae
        self.context = context
        self.resolution = resolution
        vae.train(false)
    }

    /// An example from a picture and its depth.
    ///
    /// - Parameters:
    ///   - image: the picture the depth belongs to.
    ///   - depth: the distance of each pixel in any unit, `[height, width]` at the picture's size, larger farther away. A value
    ///     that is 0, negative, or not finite is unknown and trains nothing.
    ///   - flipped: mirrors both left to right, which the trainer does to half of its pictures.
    /// - Throws: `NFKMLXError.trainingDataMismatch` for a depth of another size, or one that holds a single distance.
    public func example(image: CGImage, depth: MLXArray, flipped: Bool = false) throws -> NFKMLXMarigoldTrainingExample {
        guard depth.shape == [image.height, image.width] else {
            throw NFKMLXError.trainingDataMismatch("a depth map is its picture's size, \(image.height) × \(image.width), not \(depth.shape)")
        }
        let stride = 1 << (vae.configuration.blockChannels.count - 1)
        var plate = try NFKMLXTrainingData.tensor(image), normalized = try Self.normalized(depth.asType(.float32).asArray(Float.self))
        if flipped {
            plate = plate[0..., .stride(by: -1)]
            normalized = Self.mirrored(normalized, width: image.width)
        }
        let (pixels, padding) = try NFKMLXMarigoldModel.processed(plate, resolution: resolution, stride: stride)
        let rows = pixels.dim(1) - padding.bottom, columns = pixels.dim(2) - padding.right
        func fitted(_ values: [Float], mode: PadMode) -> MLXArray {
            let map = Self.nearest(MLXArray(values, [image.height, image.width]), height: rows, width: columns)
            return padded(map, widths: [IntOrPair((0, padding.bottom)), IntOrPair((0, padding.right))], mode: mode)
        }
        let map = fitted(normalized.values, mode: .edge), known = fitted(normalized.known, mode: .constant)
        let plates = broadcast(map.reshaped([1, map.dim(0), map.dim(1), 1]), to: [1, map.dim(0), map.dim(1), 3])
        let scale = vae.configuration.scaleFactor
        let example = NFKMLXMarigoldTrainingExample(image: vae.encode(pixels).mean[0] * scale, depth: vae.encode(plates).mean[0] * scale,
                                                    valid: Self.cells(known, stride: stride).expandedDimensions(axis: -1),
                                                    context: context)
        eval(example.image, example.depth, example.valid)
        guard example.valid.max().item(Float.self) > 0 else {
            throw NFKMLXError.trainingDataMismatch("a depth map needs a region of \(stride) × \(stride) known pixels or more at the "
                                                  + "training resolution")
        }
        return example
    }

    /// An example whose depth is a gray image: black where the depth is unknown, brighter farther away. A 16-bit image keeps its
    /// precision.
    public func example(image: CGImage, depthImage: CGImage, flipped: Bool = false) throws -> NFKMLXMarigoldTrainingExample {
        try example(image: image, depth: Self.depth(of: depthImage), flipped: flipped)
    }

    /// A gray image's stored values, `[height, width]` in 0…1.
    static func depth(of image: CGImage) throws -> MLXArray {
        guard let space = image.colorSpace, space.model == .monochrome else {
            throw NFKMLXError.trainingDataMismatch("a depth map is a gray image")
        }
        let (width, height) = (image.width, image.height)
        var values = [UInt16](repeating: 0, count: width * height)
        let isDrawn = values.withUnsafeMutableBytes { bytes -> Bool in
            let info = CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Little.rawValue
            guard let canvas = CGContext(data: bytes.baseAddress, width: width, height: height, bitsPerComponent: 16,
                                         bytesPerRow: width * 2, space: space, bitmapInfo: info) else {
                return false
            }
            canvas.interpolationQuality = .none
            canvas.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard isDrawn else {
            throw NFKMLXError.unsupportedInput
        }
        return MLXArray(values.map { Float($0) / 65_535 }, [height, width])
    }

    struct Normalized {
        var values: [Float]
        /// 1 where the depth is known.
        var known: [Float]
    }

    /// The trainer's `ScaleShiftDepthNormalizer`: −1 at the 2nd percentile of the known values, 1 at the 98th, clipped.
    static func normalized(_ depth: [Float]) throws -> Normalized {
        let known = depth.map { $0.isFinite && $0 > 0 }
        let sorted = zip(depth, known).compactMap { $1 ? $0 : nil }.sorted()
        func quantile(_ share: Double) -> Float {
            let place = share * Double(sorted.count - 1), low = Int(place)
            let high = min(low + 1, sorted.count - 1)
            return sorted[low] + Float(place - Double(low)) * (sorted[high] - sorted[low])
        }
        guard !sorted.isEmpty, quantile(0.98) > quantile(0.02) else {
            throw NFKMLXError.trainingDataMismatch("a depth map holds two distances or more")
        }
        let near = quantile(0.02), range = quantile(0.98) - near
        let values = zip(depth, known).map { value, isKnown -> Float in
            isKnown ? min(max((value - near) / range * 2 - 1, -1), 1) : -1
        }
        return Normalized(values: values, known: known.map { $0 ? 1 : 0 })
    }

    private static func mirrored(_ map: Normalized, width: Int) -> Normalized {
        func mirror(_ values: [Float]) -> [Float] {
            stride(from: 0, to: values.count, by: width).flatMap { values[$0 ..< $0 + width].reversed() }
        }
        return Normalized(values: mirror(map.values), known: mirror(map.known))
    }

    /// Which latent cells have every pixel known, `[h, w]`, from the known pixels `[H, W]`.
    static func cells(_ known: MLXArray, stride: Int) -> MLXArray {
        known.reshaped([known.dim(0) / stride, stride, known.dim(1) / stride, stride]).min(axes: [1, 3])
    }

    /// Resamples `[H, W]` to the value nearest each output pixel's center, torch's `nearest-exact`.
    static func nearest(_ map: MLXArray, height: Int, width: Int) -> MLXArray {
        func places(_ count: Int, _ source: Int) -> MLXArray {
            MLXArray((0 ..< count).map { Int32((2 * $0 + 1) * source / (2 * count)) })
        }
        return map.take(places(height, map.dim(0)), axis: 0).take(places(width, map.dim(1)), axis: 1)
    }
}

// MARK: - The recipe

extension NFKMLXMarigold {

    /// The trainer's rate for the whole UNet. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 3e-5
    /// diffusers' rate for Stable Diffusion's adapters. Introduced in InferKit 0.4.0.
    public static let adapterLearningRate: Float = 1e-4

    /// The UNet of a release directory (`unet/`), ready to fine-tune. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXSDUNet {
        let unet = NFKMLXSDUNet(configuration: .marigold)
        let file = try NFKMLXSDReleaseFiles.weightsURL(in: directoryURL, folder: "unet", base: "diffusion_pytorch_model")
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: unet, from: file, precision: precision)
        return unet
    }

    /// The trainer's `IterExponential`: a climb from nothing over `warmupSteps`, then an exponential fall that reaches `finalRatio`
    /// at `steps`. The trainer falls to 0.01 over 25,000 updates after 100. Introduced in InferKit 0.4.0.
    public static func schedule(steps: Int = 25_000, finalRatio: Float = 0.01, warmupSteps: Int = 100) -> NFKMLXLearningRateSchedule {
        NFKMLXLearningRateSchedule { step in
            if step < warmupSteps {
                return Float(step) / Float(warmupSteps)
            }
            guard step < steps else {
                return finalRatio
            }
            return expf(Float(step - warmupSteps) / Float(steps - warmupSteps) * logf(finalRatio))
        }
    }

    /// Fine-tunes a Marigold UNet on a consumer's own depth maps, returning the loss from each step.
    ///
    /// The customization path is four calls: ``NFKMLXMarigoldExampleReader`` for the examples, ``network(directoryURL:precision:)``
    /// to build, this to train, and a save. Adapters go to
    /// ``NFKMLXTextToImage/saveAdapters(of:toDirectoryURL:baseModel:)`` and come back through
    /// ``backend(directoryURL:adapterURLs:strengths:)``. A whole UNet goes to `NFKMLXWeights.save` and comes back through
    /// ``backend(directoryURL:unetWeightsURL:)``.
    ///
    /// - Parameters:
    ///   - unet: the network to train. Its adapters stay on it, and a second run goes on from them.
    ///   - examples: one batch per step; every example of a batch has one size. An error it throws ends the run.
    ///   - trainable: what trains: LoRA adapters on every attention by default, or the whole UNet.
    ///   - objective: ``NFKMLXMarigoldObjective/release(directoryURL:)`` reads the release's noise schedule.
    ///   - optimizer: nil uses torch's Adam at `learningRate`.
    ///   - learningRate: nil is ``adapterLearningRate`` for adapters and ``referenceLearningRate`` for the whole UNet.
    ///   - steps: how many updates.
    ///   - seed: seeds the adapters, the timesteps, and the noise.
    ///   - recomputesBlocksInBackward: holds one block's activations at a time through the backward pass; on by default.
    ///   - clipGradientNorm: bounds the global gradient norm; the trainer clips nothing.
    ///   - accumulationSteps: how many batches each update averages. The trainer reads 32 pictures an update, two at a time.
    ///   - learningRateSchedule: nil is ``schedule(steps:finalRatio:warmupSteps:)`` over the run with a warm-up of a tenth of it,
    ///     100 updates at most, and a constant rate with a caller's optimizer.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ unet: NFKMLXSDUNet, examples: @escaping (Int) throws -> [NFKMLXMarigoldTrainingExample],
        trainable: NFKMLXLatentTrainable = .adapters, objective: NFKMLXMarigoldObjective = .init(),
        optimizer: Optimizer? = nil, learningRate: Float? = nil, steps: Int, seed: UInt64 = 0,
        recomputesBlocksInBackward: Bool = true, clipGradientNorm: Float? = nil, accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32, learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        let recipe = NFKLatentRecipe(
            trainable: trainable, optimizer: optimizer, steps: steps, seed: seed, recomputesBlocksInBackward: recomputesBlocksInBackward,
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, observer: observer)
        let rate = learningRate ?? (trainable == .everything ? referenceLearningRate : adapterLearningRate)
        return try recipe.run(
            unet,
            reference: { NFKMLXAdam(learningRate: rate) },
            referenceSchedule: { schedule(steps: steps, warmupSteps: min(100, steps / 10)) },
            batch: { index in
                let batch = try examples(index)
                try validate(batch, configuration: unet.configuration)
                return arrays(batch, objective: objective, seed: seed &+ UInt64(index) &* 0x9e37_79b9)
            },
            loss: { loss($0, $1, objective: objective) })
    }

    /// A batch as the arrays the loss reads: the pictures' latents, the depths', the known cells, the context, the timesteps,
    /// and the noise.
    static func arrays(_ batch: [NFKMLXMarigoldTrainingExample], objective: NFKMLXMarigoldObjective, seed: UInt64) -> [MLXArray] {
        let depth = MLX.stacked(batch.map(\.depth)).asType(.float32)
        let (timesteps, noise) = objective.draws(shape: depth.shape, seed: seed)
        return [MLX.stacked(batch.map(\.image)).asType(.float32), depth, MLX.stacked(batch.map(\.valid)),
                MLX.stacked(batch.map(\.context)), timesteps, noise]
    }

    /// The loss of `unet` on one prepared batch.
    static func loss(_ unet: NFKMLXSDUNet, _ arrays: [MLXArray], objective: NFKMLXMarigoldObjective) -> MLXArray {
        let (image, depth, timesteps, noise) = (arrays[0], arrays[1], arrays[4], arrays[5])
        let noisy = objective.noised(depth, noise: noise, timesteps: timesteps)
        // The pass runs in the type the weights hold, and the loss in float32.
        let type = unet.convIn.weight.dtype
        let prediction = unet(concatenated([image, noisy], axis: 3).asType(type), timestep: timesteps, context: arrays[3].asType(type))
        return objective.loss(prediction: prediction, latents: depth, noise: noise, timesteps: timesteps, valid: arrays[2])
    }

    static func validate(_ batch: [NFKMLXMarigoldTrainingExample], configuration: NFKMLXSDUNetConfiguration) throws {
        guard let first = batch.first else {
            throw NFKMLXError.trainingDataMismatch("a batch needs at least one example")
        }
        let channels = configuration.outputChannels
        for example in batch {
            guard example.image.shape == first.image.shape, example.depth.shape == first.image.shape, first.image.ndim == 3,
                  first.image.dim(2) == channels, example.valid.shape == [first.image.dim(0), first.image.dim(1), 1] else {
                throw NFKMLXError.trainingDataMismatch("a batch's pictures and depth maps share one size, and their latents hold \(channels) channels")
            }
            guard example.context.ndim == 2, example.context.shape == first.context.shape,
                  example.context.dim(1) == configuration.crossAttentionDimensions else {
                throw NFKMLXError.trainingDataMismatch("the empty prompt's states are \(configuration.crossAttentionDimensions) wide for this release")
            }
        }
    }

    // MARK: - Objective-C

    /// Fine-tunes a release on pictures and their depth maps and writes the result to `outputDirectoryURL`, returning each step's
    /// loss.
    ///
    /// @discussion Adapters are written as `pytorch_lora_weights.safetensors`, which
    /// `backendWithDirectoryURL:adapterURLs:strengths:error:` holds beside the release. A whole UNet is written as
    /// `diffusion_pytorch_model.safetensors`, which `backendWithDirectoryURL:unetWeightsURL:error:` runs in the release's place.
    /// The pictures of one batch share one size. The run reads them in a seeded order, reshuffled each pass. Blocking and minutes
    /// long; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - images: the pictures, each a `CGImage`.
    ///   - depths: each picture's depth, a gray `CGImage` of the picture's size: black where unknown, brighter farther away.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneWithDirectoryURL:images:depths:options:outputDirectoryURL:error:)
    public static func fineTune(directoryURL: URL, images: [Any], depths: [Any], options: NFKMLXMarigoldFineTuneOptions,
                                outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !images.isEmpty, images.count == depths.count else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune reads one picture or more and as many depth maps: "
                                                  + "\(images.count) pictures, \(depths.count) depth maps")
        }
        let pictures = try images.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let maps = try depths.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let examples = try encoded(pictures, maps, directoryURL: directoryURL, options: options)
        let unet = try network(directoryURL: directoryURL)
        let sampler = NFKMLXBatchSampler(count: examples.count, batchSize: max(options.batchSize, 1), seed: options.seed)
        let losses = try fineTune(
            unet, examples: { step in sampler.indices(forStep: step).map { examples[$0] } }, trainable: options.trainable,
            objective: .release(directoryURL: directoryURL), learningRate: options.learningRate > 0 ? options.learningRate : nil,
            steps: options.steps, seed: options.seed, accumulationSteps: options.accumulationSteps)
        _ = try NFKLatentRecipe.save(unet, trainable: options.trainable, toDirectoryURL: outputDirectoryURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// Each picture as it is and, where the options ask, mirrored. The autoencoder is released on return.
    private static func encoded(_ pictures: [CGImage], _ maps: [CGImage], directoryURL: URL,
                                options: NFKMLXMarigoldFineTuneOptions) throws -> [NFKMLXMarigoldTrainingExample] {
        let examples = try NFKMLXTrainingEngine.withoutBufferCache {
            let reader = try NFKMLXMarigoldExampleReader(directoryURL: directoryURL, resolution: options.resolution)
            return try zip(pictures, maps).flatMap { picture, map in
                try (options.mirrors ? [false, true] : [false]).map { try reader.example(image: picture, depthImage: map, flipped: $0) }
            }
        }
        NFKMLXGPU.clearCache()
        return examples
    }
}

/// The settings of a Marigold fine-tune run from Objective-C.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXMarigoldFineTuneOptions)
public final class NFKMLXMarigoldFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 1000
    /// How many pictures each batch holds, and how many batches each update averages.
    @objc public var batchSize = 1
    @objc public var accumulationSteps = 4
    /// Trains the whole UNet, as the authors do, in place of adapters. It needs about 14 GB before any activation.
    @objc public var trainsWholeNetwork = false
    /// The adapters' rank, and their alpha; an alpha of 0, the default, is the rank.
    @objc public var rank = 4
    @objc public var alpha: Float = 0
    /// Adam's highest rate; 0, the default, is 1e-4 for adapters and 3e-5 for the whole UNet.
    @objc public var learningRate: Float = 0
    /// The longer side the pictures train at, in pixels.
    @objc public var resolution = 640
    /// Trains on each picture's mirror image too.
    @objc public var mirrors = true
    /// Seeds the adapters, the order of the pictures, the timesteps, and the noise.
    @objc public var seed: UInt64 = 0

    var trainable: NFKMLXLatentTrainable {
        trainsWholeNetwork ? .everything : .lora(rank: rank, alpha: alpha > 0 ? alpha : Float(rank))
    }
}
