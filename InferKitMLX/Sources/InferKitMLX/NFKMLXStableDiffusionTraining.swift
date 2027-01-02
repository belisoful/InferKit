//
//  NFKMLXStableDiffusionTraining.swift
//  InferKitMLX
//
//  Fine-tuning Stable Diffusion 1.5, 2.1, and 1.5 Inpainting the way diffusers' example trainers do
//  (huggingface/diffusers at 6edb1d8, `examples/text_to_image/train_text_to_image_lora.py` and
//  `examples/research_projects/dreambooth_inpaint/train_dreambooth_inpaint_lora.py`): LoRA adapters on the
//  query, key, value, and output projections of every attention in the UNet; a uniform timestep per image; the
//  squared error of the predicted noise, or of the velocity where the release predicts it, optionally weighted
//  by the clamped signal-to-noise ratio; and AdamW at a constant rate.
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

/// The objective diffusers' Stable Diffusion trainers train with.
///
/// @discussion Each image takes its own timestep, uniform over the 1000 training steps. Its latent `x` becomes
/// `√ᾱ·x + √(1 − ᾱ)·ε`, and the UNet's prediction is scored against `ε`, or against the velocity
/// `√ᾱ·ε − √(1 − ᾱ)·x` for a release that predicts it. The loss is the mean squared error over the batch.
///
/// Measured against the trainer's step by `run_reference.py sd_lora_loss`. Introduced in InferKit 0.4.0.
public struct NFKMLXSDObjective: Sendable {
    /// What the release predicts; a sample-predicting release has no trainer here.
    public var predictionType: NFKDiffusionPredictionType
    /// The trainer's `--snr_gamma`: each image's error is weighted by `min(SNR, γ)`, over the SNR for noise and
    /// over the SNR plus one for velocity (Min-SNR, arXiv 2303.09556, which recommends 5). Nil, the trainer's
    /// default, weighs every timestep alike.
    public var snrGamma: Float?
    /// The trainer's `--noise_offset`: this much of one more normal draw per image and channel joins the noise,
    /// which lets a run learn very dark and very bright images. 0 by default.
    public var noiseOffset: Float

    public init(predictionType: NFKDiffusionPredictionType = .epsilon, snrGamma: Float? = nil, noiseOffset: Float = 0) {
        self.predictionType = predictionType
        self.snrGamma = snrGamma
        self.noiseOffset = noiseOffset
    }

    /// How many timesteps the releases train over.
    public static let trainingSteps = 1000

    /// The releases' cumulative signal ratio at each training step.
    static let signalRatios: [Float] = {
        let schedule = NFKDDIMScheduler()
        return (0 ..< trainingSteps).map { schedule.alphaBar(at: $0) }
    }()

    /// The signal ratio `ᾱ` of each of `timesteps` `[B]`, as `[B]`.
    static func signalRatio(at timesteps: MLXArray) -> MLXArray {
        MLXArray(signalRatios).take(timesteps, axis: 0)
    }

    /// `latents` `[B, h, w, C]` noised to `timesteps` `[B]`.
    public static func noised(_ latents: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        let ratio = signalRatio(at: timesteps).reshaped([-1, 1, 1, 1])
        return sqrt(ratio) * latents + sqrt(1 - ratio) * noise
    }

    /// What the prediction is scored against: the noise, or the velocity of the noised latents.
    public func target(latents: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        switch predictionType {
        case .epsilon:
            return noise
        case .sample:
            return latents
        case .vPrediction:
            let ratio = Self.signalRatio(at: timesteps).reshaped([-1, 1, 1, 1])
            return sqrt(ratio) * noise - sqrt(1 - ratio) * latents
        }
    }

    /// The batch's loss for `prediction`, in float32 whatever the prediction's type.
    public func loss(prediction: MLXArray, latents: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        let error = prediction.asType(.float32) - target(latents: latents, noise: noise, timesteps: timesteps)
        guard let snrGamma else { return error.square().mean() }
        let ratio = Self.signalRatio(at: timesteps)
        let snr = ratio / (1 - ratio)
        let clamped = minimum(snr, MLXArray(snrGamma))
        let weights = predictionType == .vPrediction ? clamped / (snr + 1) : clamped / snr
        return (error.square().mean(axes: [1, 2, 3]) * weights).mean()
    }

    /// One batch's random draws: a timestep per image, and the noise with its offset.
    func draws(shape: [Int], key: MLXArray) -> (timesteps: MLXArray, noise: MLXArray) {
        let keys = MLXRandom.split(key: key, into: 3)
        let timesteps = MLXRandom.randInt(low: 0, high: Self.trainingSteps, [shape[0]], key: keys[0]).asType(.int32)
        var noise = MLXRandom.normal(shape, key: keys[1])
        if noiseOffset != 0 {
            noise = noise + noiseOffset * MLXRandom.normal([shape[0], 1, 1, shape[3]], key: keys[2])
        }
        return (timesteps, noise)
    }
}

// MARK: - Examples

/// One training example: an image's latent distribution and its caption's states, with a mask and the masked
/// image's distribution for the inpainting release.
///
/// @discussion The trainers draw a fresh latent from the autoencoder's distribution at every step, so an example
/// holds the distribution. ``NFKMLXSDExampleReader`` builds one from an image. Introduced in InferKit 0.4.0.
public struct NFKMLXSDTrainingExample {

    /// What the inpainting UNet reads beside the noisy latent.
    public struct Inpainting {
        /// 1 where the image is to be painted, `[h, w, 1]` at the latent's size.
        public var mask: MLXArray
        /// The latent distribution of the image with the painted region at zero, `[h, w, 4]` each.
        public var maskedMean: MLXArray
        public var maskedLogVariance: MLXArray

        public init(mask: MLXArray, maskedMean: MLXArray, maskedLogVariance: MLXArray) {
            self.mask = mask
            self.maskedMean = maskedMean
            self.maskedLogVariance = maskedLogVariance
        }
    }

    /// The latent distribution, `[h, w, 4]` each, unscaled.
    public var mean: MLXArray
    public var logVariance: MLXArray
    /// The caption's states, `[tokens, crossAttentionDimensions]`.
    public var context: MLXArray
    public var inpainting: Inpainting?
    /// What the autoencoder's latents are multiplied by before the UNet reads them.
    public var scaleFactor: Float

    public init(mean: MLXArray, logVariance: MLXArray, context: MLXArray, inpainting: Inpainting? = nil,
                scaleFactor: Float = NFKMLXSDVAEConfiguration.stableDiffusion.scaleFactor) {
        self.mean = mean
        self.logVariance = logVariance
        self.context = context
        self.inpainting = inpainting
        self.scaleFactor = scaleFactor
    }
}

/// The trainers' `random_mask`: a rectangle or an ellipse of random size and place, on the pixels Pillow paints.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXSDRandomMask {

    /// A mask `[height, width, 1]`, 1 inside the shape.
    ///
    /// @discussion Each side of the shape is uniform between nothing and the image's side, its center uniform over
    /// the places the shape fits, and the two shapes are equally likely. A shape without a width or a height may be
    /// centered on the far edge, one past the last pixel, and then covers nothing. Neither does an ellipse with no size at all.
    public static func mask(width: Int, height: Int, using generator: inout some RandomNumberGenerator) -> MLXArray {
        let half = (x: Int.random(in: 0 ... width, using: &generator) / 2,
                    y: Int.random(in: 0 ... height, using: &generator) / 2)
        let center = (x: Int.random(in: half.x ... width - half.x, using: &generator),
                      y: Int.random(in: half.y ... height - half.y, using: &generator))
        return shape(width: width, height: height, center: center, half: half, isEllipse: Bool.random(using: &generator))
    }

    /// The shape reaching `half` to each side of `center`, both ends included, cut to the picture.
    static func shape(width: Int, height: Int, center: (x: Int, y: Int), half: (x: Int, y: Int), isEllipse: Bool) -> MLXArray {
        let reach = isEllipse ? ellipseReach(half) : Array(repeating: half.x, count: half.y + 1)
        var values = [Float](repeating: 0, count: width * height)
        for y in max(center.y - half.y, 0) ..< min(center.y + half.y + 1, height) where abs(y - center.y) < reach.count {
            let across = reach[abs(y - center.y)]
            for x in max(center.x - across, 0) ..< min(center.x + across + 1, width) {
                values[y * width + x] = 1
            }
        }
        return MLXArray(values, [height, width, 1])
    }

    /// How far an ellipse reaches to each side of its center, on its middle row and each one below.
    ///
    /// @discussion Pillow walks the outline from its widest point to its lowest one, and each time takes the pixel
    /// nearest the curve of the one below, the one below and inward, and the one inward, the first of equals. The pixel
    /// that enters a row bounds it. An ellipse with no size at all paints nothing.
    static func ellipseReach(_ half: (x: Int, y: Int)) -> [Int] {
        guard half.x > 0 || half.y > 0 else { return [] }
        let (across, down) = (half.x * half.x, half.y * half.y)
        func distance(_ point: (x: Int, y: Int)) -> Int {
            abs(across * point.y * point.y + down * point.x * point.x - across * down)
        }
        var reach = [half.x], point = half
        point.y = 0
        while point.x > 0 || point.y < half.y {
            var next = (x: point.x, y: point.y + 1)
            if point.x > 0 {
                for candidate in [(x: point.x - 1, y: point.y + 1), (x: point.x - 1, y: point.y)]
                where distance(candidate) < distance(next) {
                    next = candidate
                }
            }
            point = next
            if point.y == reach.count {
                reach.append(point.x)
            }
        }
        return reach
    }
}

/// Builds training examples from images and captions with a release's own autoencoder, text tower, and tokenizer.
///
/// @discussion An image is resized to the training resolution on its shorter side with Lanczos resampling and cut
/// to a square, as the trainers' transforms do. ``example(image:caption:width:height:flipped:)`` keeps the whole
/// picture at a size of the caller's instead. A caption reads as inference reads a prompt. Release the reader once
/// every example is built: the UNet trains without it.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXSDExampleReader {

    /// The side of a training image in pixels, a multiple of the autoencoder's stride.
    public let resolution: Int

    /// What a training example's width and height divide by: 64 pixels for the published releases.
    public let sideMultiple: Int
    let vae: NFKMLXSDAutoencoder
    private let textEncoder: NFKMLXSDTextEncoderNet
    private let tokenizer: NFKMLXSDPromptTokenizer?
    private var contexts = [String: MLXArray]()

    /// Reads `vae/`, `text_encoder/`, and `tokenizer/` of a release directory.
    ///
    /// - Parameters:
    ///   - configuration: the release's geometry, `.stableDiffusion15` for the inpainting release too.
    ///   - directoryURL: the release.
    ///   - resolution: nil trains at the release's own size, 512 pixels for 1.5 and 2.1 base.
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a release this recipe does not train, or a resolution
    ///   that is not a multiple of 64.
    public convenience init(configuration: NFKMLXSDTextToImageConfiguration = .stableDiffusion15, directoryURL: URL,
                            resolution: Int? = nil) throws {
        try NFKSDRecipe.requireTrainable(configuration)
        let files = try NFKMLXSDReleaseFiles(directoryURL: directoryURL)
        let vae = NFKMLXSDAutoencoder(configuration: configuration.vae)
        try NFKMLXStableDiffusionModels.loadVAEWeights(into: vae, from: files.vae)
        try self.init(configuration: configuration, vae: vae,
                      textEncoder: NFKMLXSDTextEncoder.net(configuration: configuration.textEncoder,
                                                           weightsURL: files.textEncoder),
                      tokenizer: NFKMLXSDPromptTokenizer(directoryURL: files.tokenizer), resolution: resolution)
    }

    init(configuration: NFKMLXSDTextToImageConfiguration, vae: NFKMLXSDAutoencoder,
         textEncoder: NFKMLXSDTextEncoderNet, tokenizer: NFKMLXSDPromptTokenizer?, resolution: Int?) throws {
        let side = resolution ?? configuration.sampleSize * configuration.latentStride
        // Every level of the UNet but the last halves the latent, so a side divides by both strides.
        let multiple = configuration.latentStride << (configuration.unet.blockChannels.count - 1)
        guard side > 0, side % multiple == 0 else {
            throw NFKMLXError.unsupportedConfiguration("a training resolution is a multiple of \(multiple), not \(side)")
        }
        self.resolution = side
        sideMultiple = multiple
        self.vae = vae
        self.textEncoder = textEncoder
        self.tokenizer = tokenizer
        vae.train(false)
        textEncoder.train(false)
    }

    /// An example for text-to-image training.
    ///
    /// - Parameters:
    ///   - image: any size; its longer side is cut.
    ///   - caption: the sentence the image teaches. Past 75 tokens it is truncated, as a prompt is.
    ///   - cropSeed: places the cut at random, as the trainer does by default; nil cuts the center
    ///     (`--center_crop`).
    ///   - flipped: mirrors the image left to right (`--random_flip` for the images a caller chooses).
    public func example(image: CGImage, caption: String, cropSeed: UInt64? = nil,
                        flipped: Bool = false) throws -> NFKMLXSDTrainingExample {
        example(pixels: try square(image, cropSeed: cropSeed, flipped: flipped), caption: caption)
    }

    /// An example for text-to-image training that keeps the whole picture, scaled to `width` × `height`.
    ///
    /// @discussion Each side is scaled on its own, so sides away from the picture's proportions stretch it. Every
    /// example of a batch has one size; group pictures of similar proportions to train them together. Introduced in
    /// InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - image: any size.
    ///   - caption: the sentence the image teaches. Past 75 tokens it is truncated, as a prompt is.
    ///   - width: the example's width in pixels, a multiple of ``sideMultiple``.
    ///   - height: the example's height in pixels, a multiple of ``sideMultiple``.
    ///   - flipped: mirrors the image left to right.
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a side that is not such a multiple.
    public func example(image: CGImage, caption: String, width: Int, height: Int,
                        flipped: Bool = false) throws -> NFKMLXSDTrainingExample {
        example(pixels: try whole(image, width: width, height: height, flipped: flipped), caption: caption)
    }

    /// An example for inpainting training.
    ///
    /// - Parameters:
    ///   - image: the complete picture.
    ///   - mask: white over the region to paint, the image's size; it takes the image's own cut. Nil draws one from
    ///     `seed` (``NFKMLXSDRandomMask``), as the trainer does at every step.
    ///   - caption: the sentence the picture teaches; the empty sentence for a run without prompts.
    ///   - seed: seeds the drawn mask.
    ///   - cropSeed: places the cut at random; nil cuts the center.
    ///   - flipped: mirrors the image and its mask left to right.
    public func inpaintingExample(image: CGImage, mask: CGImage? = nil, caption: String = "", seed: UInt64 = 0,
                                  cropSeed: UInt64? = nil, flipped: Bool = false) throws -> NFKMLXSDTrainingExample {
        let pixels = try square(image, cropSeed: cropSeed, flipped: flipped)
        let plate: MLXArray
        if let mask {
            guard mask.width == image.width, mask.height == image.height else {
                throw NFKMLXError.trainingDataMismatch("a mask is its image's size, \(image.width) × \(image.height), "
                                                      + "not \(mask.width) × \(mask.height)")
            }
            let cut = try square(mask, cropSeed: cropSeed, flipped: flipped)
            plate = (cut.mean(axis: -1, keepDims: true) .>= 0.5).asType(.float32)
        } else {
            var generator = NFKMLXSplitMix64(seed: seed)
            plate = NFKMLXSDRandomMask.mask(width: resolution, height: resolution, using: &generator)
                .reshaped([1, resolution, resolution, 1])
        }
        var example = example(pixels: pixels, caption: caption)
        // The masked picture is the picture at mid gray under the mask, in the autoencoder's −1…1.
        let (maskedMean, maskedLogVariance) = moments(ofSigned: (pixels * 2 - 1) * (1 - plate))
        let side = example.mean.dim(0)
        let latentMask = NFKMLXResample.resizeNearest(plate, height: side, width: side)[0]
        eval(latentMask)
        example.inpainting = .init(mask: latentMask, maskedMean: maskedMean, maskedLogVariance: maskedLogVariance)
        return example
    }

    private func example(pixels: MLXArray, caption: String) -> NFKMLXSDTrainingExample {
        let (mean, logVariance) = moments(ofSigned: pixels * 2 - 1)
        return NFKMLXSDTrainingExample(mean: mean, logVariance: logVariance, context: captionStates(caption),
                                       scaleFactor: vae.configuration.scaleFactor)
    }

    /// `image` as a square `[1, resolution, resolution, 3]` in 0…1.
    func square(_ image: CGImage, cropSeed: UInt64?, flipped: Bool) throws -> MLXArray {
        let tensor = try NFKMLXTrainingData.tensor(image)
        let (height, width) = (tensor.dim(0), tensor.dim(1))
        guard min(height, width) > 0 else { throw NFKMLXError.trainingDataMismatch("a training image is empty") }
        let short = min(height, width)
        let rows = height == short ? resolution : resolution * height / short
        let columns = width == short ? resolution : resolution * width / short
        let resized = NFKMLXResample.resizeAntialiased(tensor.expandedDimensions(axis: 0), height: rows, width: columns,
                                                       filter: .lanczos)
        var top = Int((Double(rows - resolution) / 2).rounded(.toNearestOrEven))
        var left = Int((Double(columns - resolution) / 2).rounded(.toNearestOrEven))
        if let cropSeed {
            var generator = NFKMLXSplitMix64(seed: cropSeed)
            top = Int.random(in: 0 ... rows - resolution, using: &generator)
            left = Int.random(in: 0 ... columns - resolution, using: &generator)
        }
        let cut = resized[0..., top ..< top + resolution, left ..< left + resolution, 0...]
        return flipped ? Self.mirrored(cut) : cut
    }

    /// The whole of `image` as `[1, height, width, 3]` in 0…1.
    func whole(_ image: CGImage, width: Int, height: Int, flipped: Bool) throws -> MLXArray {
        guard width > 0, height > 0, width % sideMultiple == 0, height % sideMultiple == 0 else {
            throw NFKMLXError.unsupportedConfiguration("a training example's sides are multiples of \(sideMultiple), not "
                                                      + "\(width) × \(height)")
        }
        let tensor = try NFKMLXTrainingData.tensor(image)
        guard min(tensor.dim(0), tensor.dim(1)) > 0 else {
            throw NFKMLXError.trainingDataMismatch("a training image is empty")
        }
        let resized = NFKMLXResample.resizeAntialiased(tensor.expandedDimensions(axis: 0), height: height, width: width,
                                                       filter: .lanczos)
        return flipped ? Self.mirrored(resized) : resized
    }

    private static func mirrored(_ pixels: MLXArray) -> MLXArray {
        pixels.take(MLXArray((0 ..< pixels.dim(2)).reversed().map { Int32($0) }), axis: 2)
    }

    private func moments(ofSigned pixels: MLXArray) -> (MLXArray, MLXArray) {
        let (mean, logVariance) = vae.encode(pixels)
        eval(mean, logVariance)
        return (mean[0], logVariance[0])
    }

    /// The text encoder's states of `caption`, `[tokens, width]`, which an example carries. Those of `""` stand in for a
    /// caption a run leaves out. Introduced in InferKit 0.4.0.
    public func captionStates(_ caption: String) -> MLXArray {
        if let known = contexts[caption] {
            return known
        }
        let length = textEncoder.configuration.contextLength
        let tokens = tokenizer?.tokens(for: caption, contextLength: length) ?? Array(repeating: 0, count: length)
        let states = textEncoder.encode(tokens).hidden[0]
        eval(states)
        contexts[caption] = states
        return states
    }
}

// MARK: - The recipe

/// Which parameters a Stable Diffusion fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXSDTrainable: Sendable {
    /// LoRA adapters on `to_q`, `to_k`, `to_v`, and `to_out.0` of every attention in the UNet, the trainers'
    /// targets, with everything else frozen.
    case lora(rank: Int, alpha: Float)

    /// The trainers' default: rank 4, alpha 4.
    public static let reference = NFKMLXSDTrainable.lora(rank: 4, alpha: 4)
}

/// The training step both entry points share.
enum NFKSDRecipe {

    static let targetNames = ["to_q", "to_k", "to_v", "to_out"]

    /// Refuses a release whose objective this recipe does not hold.
    static func requireTrainable(_ configuration: NFKMLXSDTextToImageConfiguration) throws {
        guard configuration.secondaryTextEncoder == nil, configuration.unet.additionEmbedding == nil else {
            throw NFKMLXError.unsupportedConfiguration("SDXL's training step needs more memory than a device holds, and has no "
                                                      + "recipe here; fine-tune Stable Diffusion 1.5 or 2.1")
        }
        guard configuration.sampler == .ddim, configuration.unet.timeConditionProjectionDimensions == nil else {
            throw NFKMLXError.unsupportedConfiguration("a few-step distillation trains against its teacher, which this recipe does "
                                                      + "not hold; fine-tune the release it was distilled from")
        }
    }

    static func freeze(_ trainable: NFKMLXSDTrainable, in unet: NFKMLXSDUNet, seed: UInt64) throws {
        switch trainable {
        case .lora(let rank, let alpha):
            let held = unet.leafModules().flattened().contains { $0.1 is NFKMLXLoRAAdapter }
            try NFKMLXLoRA.apply(to: unet, rank: rank, alpha: alpha) { path, _ in
                (path.contains(".attn1.") || path.contains(".attn2.")) && targetNames.contains { path.hasSuffix(".\($0)") }
            }
            // A second run on one network goes on from its adapters.
            if !held {
                NFKTransformerAdapters.initializeGaussian(unet, rank: rank, key: MLXRandom.key(seed &+ 1))
            }
        }
    }

    static func validate(_ batch: [NFKMLXSDTrainingExample], configuration: NFKMLXSDUNetConfiguration) throws {
        guard let first = batch.first else {
            throw NFKMLXError.trainingDataMismatch("a batch needs at least one example")
        }
        let paints = configuration.inputChannels == 2 * configuration.outputChannels + 1
        for example in batch {
            guard example.mean.ndim == 3, example.mean.shape == first.mean.shape, example.mean.shape == example.logVariance.shape,
                  example.mean.dim(2) == configuration.outputChannels else {
                throw NFKMLXError.trainingDataMismatch("a batch's latents share one size and hold \(configuration.outputChannels) channels")
            }
            guard example.context.ndim == 2, example.context.shape == first.context.shape,
                  example.context.dim(1) == configuration.crossAttentionDimensions else {
                throw NFKMLXError.trainingDataMismatch("a batch's captions share one length and are "
                                                      + "\(configuration.crossAttentionDimensions) wide for this release")
            }
            guard (example.inpainting != nil) == paints else {
                throw NFKMLXError.trainingDataMismatch(paints ? "the inpainting UNet trains on examples with a mask"
                                                       : "a mask trains the inpainting UNet; this one reads the latent alone")
            }
        }
    }

    /// A batch as the arrays the loss reads: the drawn latents, the captions, the timesteps, the noise, and the
    /// mask with the masked image's drawn latents where the UNet paints.
    static func arrays(_ batch: [NFKMLXSDTrainingExample], objective: NFKMLXSDObjective, key: MLXArray) -> [MLXArray] {
        let keys = MLXRandom.split(key: key, into: 3)
        let scale = batch[0].scaleFactor
        func drawn(_ mean: [MLXArray], _ logVariance: [MLXArray], _ key: MLXArray) -> MLXArray {
            let mean = MLX.stacked(mean).asType(.float32)
            return scale * NFKMLXSDAutoencoder.latentSample(mean: mean, logVariance: MLX.stacked(logVariance).asType(.float32),
                                                            noise: MLXRandom.normal(mean.shape, key: key))
        }
        let latents = drawn(batch.map(\.mean), batch.map(\.logVariance), keys[0])
        let draws = objective.draws(shape: latents.shape, key: keys[1])
        var arrays = [latents, MLX.stacked(batch.map(\.context)), draws.timesteps, draws.noise]
        let painted = batch.compactMap(\.inpainting)
        if !painted.isEmpty {
            let masked = drawn(painted.map(\.maskedMean), painted.map(\.maskedLogVariance), keys[2])
            arrays.append(concatenated([MLX.stacked(painted.map(\.mask)).asType(.float32), masked], axis: 3))
        }
        return arrays
    }

    /// The loss of `unet` on ``arrays(_:objective:key:)``.
    static func loss(_ unet: NFKMLXSDUNet, _ arrays: [MLXArray], objective: NFKMLXSDObjective) -> MLXArray {
        let (latents, context, timesteps, noise) = (arrays[0], arrays[1], arrays[2], arrays[3])
        var input = NFKMLXSDObjective.noised(latents, noise: noise, timesteps: timesteps)
        if arrays.count > 4 {
            input = concatenated([input, arrays[4]], axis: 3)
        }
        // The pass runs in the type the frozen weights hold, and the loss in float32.
        let type = unet.convIn.weight.dtype
        let prediction = unet(input.asType(type), timestep: timesteps, context: context.asType(type))
        return objective.loss(prediction: prediction, latents: latents, noise: noise, timesteps: timesteps)
    }

    static func run(_ unet: NFKMLXSDUNet, examples: @escaping (Int) throws -> [NFKMLXSDTrainingExample],
                    trainable: NFKMLXSDTrainable, objective: NFKMLXSDObjective, optimizer: Optimizer?, learningRate: Float,
                    weightDecay: Float, steps: Int, seed: UInt64, clipGradientNorm: Float?,
                    recomputesBlocksInBackward: Bool, accumulationSteps: Int, precision: NFKMLXTrainingPrecision,
                    learningRateSchedule: NFKMLXLearningRateSchedule?, checkpoint: NFKMLXTrainingCheckpoint?,
                    observer: NFKMLXTrainer.Observer?) throws -> [Float] {
        let configuration = unet.configuration
        func batch(_ step: Int) throws -> [NFKMLXSDTrainingExample] {
            let batch = try examples(step)
            try validate(batch, configuration: configuration)
            return batch
        }
        let first = try batch(0)
        var stepKeys = NFKMLXStepKeys(seed: seed, count: 2)
        let recomputed = unet.recomputesBlocksInBackward
        unet.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { unet.recomputesBlocksInBackward = recomputed }
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                unet,
                freezing: { try freeze(trainable, in: unet, seed: seed) },
                optimizer: optimizer,
                reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay) },
                referenceSchedule: { .constant },
                steps: steps,
                arrays: { step in
                    arrays(step == 0 ? first : try batch(step), objective: objective, key: stepKeys.keys(at: step)[1])
                },
                loss: { loss($0, $1, objective: objective) },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
                observer: observer)
        }
    }
}

extension NFKMLXTextToImage {

    /// The trainers' optimizer settings: AdamW at 1e-4 with a weight decay of 0.01, and the gradient norm clipped
    /// to 1. The inpainting trainer's own default rate is 5e-6. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-4
    public static let referenceWeightDecay: Float = 0.01
    public static let referenceGradientNorm: Float = 1

    /// The UNet of a release directory (`unet/`), ready to fine-tune.
    ///
    /// - Parameters:
    ///   - configuration: the release's geometry.
    ///   - directoryURL: the release.
    ///   - precision: `.checkpoint` keeps the weights as published; the adapters train in float32 either way under
    ///     ``fineTune(_:examples:trainable:objective:optimizer:learningRate:weightDecay:steps:seed:clipGradientNorm:recomputesBlocksInBackward:accumulationSteps:precision:learningRateSchedule:checkpoint:observer:)``'s
    ///     `.bfloat16`.
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for SDXL and the few-step distillations.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(configuration: NFKMLXSDTextToImageConfiguration = .stableDiffusion15, directoryURL: URL,
                               precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXSDUNet {
        try NFKSDRecipe.requireTrainable(configuration)
        let unet = NFKMLXSDUNet(configuration: configuration.unet)
        let file = try NFKMLXSDReleaseFiles.weightsURL(in: directoryURL, folder: "unet", base: "diffusion_pytorch_model")
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: unet, from: file, precision: precision)
        return unet
    }

    /// Fine-tunes a Stable Diffusion UNet on a consumer's own images, returning the loss from each step.
    ///
    /// The customization path is four calls: ``NFKMLXSDExampleReader`` for the examples,
    /// ``network(configuration:directoryURL:precision:)`` to build, this to train, and
    /// ``saveAdapters(of:toDirectoryURL:baseModel:)`` to write the adapters, which
    /// ``backend(model:directoryURL:adapterURLs:strengths:)`` holds beside the release.
    ///
    /// - Parameters:
    ///   - unet: the network to train. Its adapters stay on it, and a second run goes on from them.
    ///   - examples: one batch per step; every example of a batch has one size. An error it throws ends the run.
    ///   - trainable: the trainer's LoRA, rank 4.
    ///   - objective: the noise objective; pass `.init(predictionType: .vPrediction)` for a release that predicts
    ///     the velocity, such as Stable Diffusion 2.1 at 768.
    ///   - optimizer: nil uses torch's AdamW at `learningRate` and `weightDecay`, at a constant rate.
    ///   - learningRate: AdamW's rate. An optimizer passed in carries its own.
    ///   - weightDecay: AdamW's weight decay. An optimizer passed in carries its own.
    ///   - steps: how many updates.
    ///   - seed: seeds the adapters, the latents, the timesteps, and the noise.
    ///   - clipGradientNorm: scales the gradients down to this norm where theirs is larger; nil leaves them.
    ///   - recomputesBlocksInBackward: holds one block's activations at a time through the backward pass; on by
    ///     default. The gradients are the plain backward's.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: `.bfloat16` computes the passes in bfloat16 over float32 adapters.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil keeps the trainers' constant rate.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ unet: NFKMLXSDUNet,
        examples: @escaping (Int) throws -> [NFKMLXSDTrainingExample],
        trainable: NFKMLXSDTrainable = .reference,
        objective: NFKMLXSDObjective = .init(),
        optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate,
        weightDecay: Float = referenceWeightDecay,
        steps: Int,
        seed: UInt64 = 0,
        clipGradientNorm: Float? = referenceGradientNorm,
        recomputesBlocksInBackward: Bool = true,
        accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try NFKSDRecipe.run(unet, examples: examples, trainable: trainable, objective: objective, optimizer: optimizer,
                            learningRate: learningRate, weightDecay: weightDecay, steps: steps, seed: seed,
                            clipGradientNorm: clipGradientNorm, recomputesBlocksInBackward: recomputesBlocksInBackward,
                            accumulationSteps: accumulationSteps, precision: precision,
                            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, observer: observer)
    }

    /// Writes `unet`'s adapters as `pytorch_lora_weights.safetensors`, the file and layout diffusers'
    /// `save_lora_weights` writes, and returns its URL. diffusers, and every loader here that takes a Stable
    /// Diffusion adapter, reads it. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - unet: the network whose adapters are written.
    ///   - directory: the folder to write into, created where missing.
    ///   - baseModel: the release the adapters were trained on, such as its repository, for the file to state.
    @discardableResult
    public static func saveAdapters(of unet: NFKMLXSDUNet, toDirectoryURL directory: URL,
                                    baseModel: String? = nil) throws -> URL {
        try NFKMLXSDLoRA.save(adaptersOf: unet, toDirectoryURL: directory, baseModel: baseModel)
    }

    /// Writes `unet`'s adapters as ``saveAdapters(of:toDirectoryURL:baseModel:)`` does, to a `.safetensors` file the
    /// caller names. diffusers looks for `pytorch_lora_weights.safetensors` and takes another name as its
    /// `weight_name`. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - unet: the network whose adapters are written.
    ///   - file: the file to write; its folder is created where missing.
    ///   - baseModel: the release the adapters were trained on, such as its repository, for the file to state.
    public static func saveAdapters(of unet: NFKMLXSDUNet, toFileURL file: URL, baseModel: String? = nil) throws {
        try NFKMLXSDLoRA.save(adaptersOf: unet, toFileURL: file, baseModel: baseModel)
    }
}

extension NFKMLXStableDiffusionInpaint {

    /// The inpainting UNet of a release directory, ready to fine-tune.
    ///
    /// @discussion ``NFKMLXTextToImage/fineTune(_:examples:trainable:objective:optimizer:learningRate:weightDecay:steps:seed:clipGradientNorm:recomputesBlocksInBackward:accumulationSteps:precision:learningRateSchedule:checkpoint:observer:)``
    /// trains it on examples ``NFKMLXSDExampleReader/inpaintingExample(image:mask:caption:seed:cropSeed:flipped:)``
    /// builds, and ``backend(directoryURL:adapterURLs:strengths:)`` holds the result. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXSDUNet {
        var configuration = NFKMLXSDTextToImageConfiguration.stableDiffusion15
        configuration.unet = .inpainting
        return try NFKMLXTextToImage.network(configuration: configuration, directoryURL: directoryURL, precision: precision)
    }
}

extension NFKMLXSDLoRA {

    /// The name diffusers saves and looks for.
    static let fileName = "pytorch_lora_weights.safetensors"

    /// Writes the adapters `unet` holds under `unet.<diffusers path>.lora.down.weight` and `.lora.up.weight`, the
    /// names the trainers save, with their rank, alpha, and targets in the metadata diffusers reads.
    /// Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - unet: the network whose adapters are written.
    ///   - directory: the folder to write into, created where missing.
    ///   - baseModel: the release the adapters were trained on, such as its repository, for the file to state.
    /// - Throws: `NFKMLXError.checkpointNotWritable` when the UNet holds none, or holds adapters of different ranks.
    @discardableResult
    public static func save(adaptersOf unet: NFKMLXSDUNet, toDirectoryURL directory: URL,
                            baseModel: String? = nil) throws -> URL {
        let file = directory.appendingPathComponent(fileName)
        try save(adaptersOf: unet, toFileURL: file, baseModel: baseModel)
        return file
    }

    /// Writes the adapters as ``save(adaptersOf:toDirectoryURL:baseModel:)`` does, to a `.safetensors` file the caller
    /// names, creating its folder where missing. Introduced in InferKit 0.4.0.
    ///
    /// @discussion The metadata states the Stable Diffusion generation under ModelSpec's `modelspec.architecture`, read
    /// from the UNet's text width, and `baseModel` under PEFT's `base_model_name_or_path`.
    ///
    /// - Parameters:
    ///   - unet: the network whose adapters are written.
    ///   - file: the file to write; its folder is created where missing.
    ///   - baseModel: the release the adapters were trained on, such as its repository, for the file to state.
    public static func save(adaptersOf unet: NFKMLXSDUNet, toFileURL file: URL, baseModel: String? = nil) throws {
        var arrays = [String: MLXArray]()
        var settings: (rank: Int, scale: Float)?
        for (path, layer) in unet.leafModules().flattened() {
            guard let adapter = layer as? NFKMLXLoRAAdapter else { continue }
            let rank = adapter.loraA.dim(1)
            guard settings.map({ $0.rank == rank && $0.scale == adapter.scale }) ?? true else {
                throw NFKMLXError.checkpointNotWritable("the UNet's adapters differ in rank or scale; one file states one of each")
            }
            settings = (rank, adapter.scale)
            let stored = "unet." + diffusersPath(path)
            arrays["\(stored).lora.down.weight"] = adapter.loraA.transposed().asType(.float32)
            arrays["\(stored).lora.up.weight"] = adapter.loraB.transposed().asType(.float32)
        }
        guard let settings else {
            throw NFKMLXError.checkpointNotWritable("the UNet holds no LoRA adapter to write")
        }
        var configuration: [String: Any] = [
            "unet.r": settings.rank, "unet.lora_alpha": Double(settings.scale * Float(settings.rank)),
            "unet.init_lora_weights": "gaussian", "unet.target_modules": ["to_k", "to_out.0", "to_q", "to_v"],
        ]
        configuration["unet.base_model_name_or_path"] = baseModel
        var metadata = ["format": "pt"]
        metadata["lora_adapter_metadata"] = String(
            decoding: try JSONSerialization.data(withJSONObject: configuration, options: [.sortedKeys]), as: UTF8.self)
        metadata["modelspec.architecture"] = architecture(textWidth: unet.configuration.crossAttentionDimensions)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try MLX.save(arrays: arrays, metadata: metadata, url: file)
    }

    /// ModelSpec's name for a LoRA of the Stable Diffusion generation whose captions are `textWidth` wide; nil for a
    /// width no release has.
    static func architecture(textWidth: Int) -> String? {
        switch textWidth {
        case 768: return "stable-diffusion-v1/lora"
        case 1024: return "stable-diffusion-v2/lora"
        default: return nil
        }
    }
}

// MARK: - Objective-C

/// The settings of a Stable Diffusion fine-tune run from Objective-C. The defaults are diffusers' trainers'.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXStableDiffusionFineTuneOptions)
public final class NFKMLXStableDiffusionFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// The adapters' rank, and their alpha; an alpha of 0, the default, is the rank.
    @objc public var rank = 4
    @objc public var alpha: Float = 0
    /// How many images each step reads.
    @objc public var batchSize = 1
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// AdamW's rate and decoupled weight decay.
    @objc public var learningRate = NFKMLXTextToImage.referenceLearningRate
    @objc public var weightDecay = NFKMLXTextToImage.referenceWeightDecay
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm = NFKMLXTextToImage.referenceGradientNorm
    /// The side the images train at, in pixels; 0, the default, is the release's own.
    @objc public var resolution = 0
    /// Weighs each image's error by its clamped signal-to-noise ratio (Min-SNR); 0, the default, weighs all alike.
    @objc public var snrGamma: Float = 0
    /// Joins this much of one draw per image and channel to the noise. 0 by default.
    @objc public var noiseOffset: Float = 0
    /// Seeds the adapters, the masks, the latents, the timesteps, and the noise.
    @objc public var seed: UInt64 = 0
    /// Holds one block's activations at a time through the backward pass.
    @objc public var recomputesBlocksInBackward = true
    /// Holds the UNet in bfloat16 and computes the passes in it, in less memory and with slower steps. The adapters keep a
    /// float32 copy.
    @objc public var trainsInHalfPrecision = false
    /// The release the adapters are trained on, such as its repository, for the written file to state. Nil by default.
    @objc public var baseModelName: String?

    var trainable: NFKMLXSDTrainable { .lora(rank: rank, alpha: alpha > 0 ? alpha : Float(rank)) }
}

/// Stable Diffusion's fine-tune from Objective-C: images in, an adapter file out. Introduced in InferKit 0.4.0.
@objc(NFKMLXStableDiffusionFineTuning)
public final class NFKMLXStableDiffusionFineTuning: NSObject {

    /// Fine-tunes a text-to-image release on one caption per image and writes the adapters to `outputDirectoryURL`,
    /// returning each step's loss.
    ///
    /// @discussion The result is `pytorch_lora_weights.safetensors`, which
    /// `+[NFKMLXTextToImage backendWithModel:directoryURL:adapterURLs:strengths:error:]` holds beside the release.
    ///
    /// Each image is resized to the training side and cut to its center square. The run reads the images in order and
    /// starts over after the last one; shuffle them beforehand. Blocking and minutes long; call it off the main and
    /// render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - model: Stable Diffusion 1.5 or 2.1 base; another release is refused.
    ///   - directoryURL: the release.
    ///   - images: each example's image, a `CGImage`.
    ///   - captions: the sentence each image teaches.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneWithModel:directoryURL:images:captions:options:outputDirectoryURL:error:)
    public static func fineTune(model: NFKMLXStableDiffusionModel, directoryURL: URL, images: [Any], captions: [String],
                                options: NFKMLXStableDiffusionFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        let configuration = NFKMLXStableDiffusionRelease(model).configuration
        try NFKSDRecipe.requireTrainable(configuration)
        try require(images.count, matching: captions.count, named: "captions")
        let images = try images.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let examples = try encoded(configuration: configuration, directoryURL: directoryURL, options: options) { reader in
            try zip(images, captions).map { try reader.example(image: $0, caption: $1) }
        }
        let unet = try NFKMLXTextToImage.network(configuration: configuration, directoryURL: directoryURL)
        return try train(unet, predictionType: configuration.predictionType, options: options,
                         outputDirectoryURL: outputDirectoryURL) { step in
            (0 ..< max(options.batchSize, 1)).map { examples[(step * max(options.batchSize, 1) + $0) % examples.count] }
        }
    }

    /// Fine-tunes the inpainting release on complete pictures, writing the adapters to `outputDirectoryURL`.
    ///
    /// @discussion The result is `pytorch_lora_weights.safetensors`, which
    /// `+[NFKMLXStableDiffusionInpaint backendWithDirectoryURL:adapterURLs:strengths:error:]` holds beside the
    /// release. Without masks the run draws a new one for every image it reads, as the published trainer does, and
    /// keeps the autoencoder loaded for it. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the inpainting release.
    ///   - images: each complete picture, a `CGImage`.
    ///   - masks: each image's mask, a `CGImage` of the image's size, white over the region to paint; nil draws them.
    ///   - captions: the sentence each picture teaches, which a request then states under `NFKInputPrompt`; nil trains
    ///     on the empty sentence a request without a prompt reads.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneInpaintingWithDirectoryURL:images:masks:captions:options:outputDirectoryURL:error:)
    public static func fineTuneInpainting(directoryURL: URL, images: [Any], masks: [Any]?, captions: [String]?,
                                          options: NFKMLXStableDiffusionFineTuneOptions,
                                          outputDirectoryURL: URL) throws -> [NSNumber] {
        try require(images.count, matching: captions?.count, named: "captions")
        try require(images.count, matching: masks?.count, named: "masks")
        let images = try images.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let captions = captions ?? Array(repeating: "", count: images.count)
        let size = max(options.batchSize, 1)
        let batches: (Int) throws -> [NFKMLXSDTrainingExample]
        if let masks {
            let masks = try masks.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
            let examples = try encoded(configuration: .stableDiffusion15, directoryURL: directoryURL, options: options) { reader in
                try images.indices.map { try reader.inpaintingExample(image: images[$0], mask: masks[$0], caption: captions[$0]) }
            }
            batches = { step in (0 ..< size).map { examples[(step * size + $0) % examples.count] } }
        } else {
            let reader = try NFKMLXSDExampleReader(directoryURL: directoryURL,
                                                   resolution: options.resolution > 0 ? options.resolution : nil)
            batches = { step in
                try (0 ..< size).map { member in
                    let index = step * size + member
                    return try reader.inpaintingExample(image: images[index % images.count],
                                                        caption: captions[index % images.count],
                                                        seed: options.seed &+ UInt64(index))
                }
            }
        }
        let unet = try NFKMLXStableDiffusionInpaint.network(directoryURL: directoryURL)
        return try train(unet, predictionType: .epsilon, options: options, outputDirectoryURL: outputDirectoryURL,
                         batches: batches)
    }

    private static func require(_ images: Int, matching count: Int?, named name: String) throws {
        guard images > 0, count ?? images == images else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune reads one image or more and as many \(name): "
                                                  + "\(images) images, \(count ?? images) \(name)")
        }
    }

    /// The examples `build` makes with a reader that is released on return.
    private static func encoded(configuration: NFKMLXSDTextToImageConfiguration, directoryURL: URL,
                                options: NFKMLXStableDiffusionFineTuneOptions,
                                _ build: (NFKMLXSDExampleReader) throws -> [NFKMLXSDTrainingExample]) throws
        -> [NFKMLXSDTrainingExample] {
        let examples = try NFKMLXTrainingEngine.withoutBufferCache {
            try build(NFKMLXSDExampleReader(configuration: configuration, directoryURL: directoryURL,
                                            resolution: options.resolution > 0 ? options.resolution : nil))
        }
        NFKMLXGPU.clearCache()
        return examples
    }

    private static func train(_ unet: NFKMLXSDUNet, predictionType: NFKDiffusionPredictionType,
                              options: NFKMLXStableDiffusionFineTuneOptions, outputDirectoryURL: URL,
                              batches: @escaping (Int) throws -> [NFKMLXSDTrainingExample]) throws -> [NSNumber] {
        if options.trainsInHalfPrecision {
            NFKMLXStableDiffusionTrainingRunner.halve(unet)
        }
        let losses = try NFKMLXTextToImage.fineTune(
            unet, examples: batches, trainable: options.trainable,
            objective: NFKMLXSDObjective(predictionType: predictionType, snrGamma: options.snrGamma > 0 ? options.snrGamma : nil,
                                         noiseOffset: options.noiseOffset),
            learningRate: options.learningRate, weightDecay: options.weightDecay, steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward, accumulationSteps: options.accumulationSteps,
            precision: options.trainsInHalfPrecision ? .bfloat16 : .float32)
        try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: outputDirectoryURL, baseModel: options.baseModelName)
        return losses.map { NSNumber(value: $0) }
    }
}
