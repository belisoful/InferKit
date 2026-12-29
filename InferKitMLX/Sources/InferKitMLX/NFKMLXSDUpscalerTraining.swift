//
//  NFKMLXSDUpscalerTraining.swift
//  InferKitMLX
//
//  Fine-tuning the ×4 latent upscaler on a consumer's own pictures, at the objective its authors published
//  (`LatentUpscaleDiffusion` in Stability-AI/stablediffusion's `ldm/models/diffusion/ddpm.py`, with
//  `configs/stable-diffusion/x4-upscaling.yaml`): the UNet predicts the velocity of the large picture's noised latent, reading
//  the small picture noised to a level of its own, drawn below 350, and the caption.
//
//  The published code reads its small pictures from a dataset it does not describe. A caller supplies them, or takes a plain
//  bicubic reduction of the large ones.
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

/// The objective the ×4 upscaler trains against.
///
/// @discussion Each picture takes its own timestep, uniform over the 1000 training steps, and its small picture its own noise
/// level, uniform below ``maximumNoiseLevel``, which the UNet reads as its class. The loss is the mean squared error of the
/// predicted velocity. Measured against the published training step by `run_reference.py sd_upscaler_loss`. Introduced in
/// InferKit 0.4.0.
public struct NFKMLXSDUpscalerObjective: Sendable {
    /// The noise levels run from 0 up to this one, which no draw reaches: 350, as published. A request's own level is 20.
    public var maximumNoiseLevel: Int

    public init(maximumNoiseLevel: Int = 350) {
        self.maximumNoiseLevel = maximumNoiseLevel
    }

    /// The latents and the small pictures share one schedule.
    static let schedule = NFKVelocitySchedule(NFKMLXSDUpscalerModel.makeScheduler())

    /// `clean` `[B, h, w, C]`, latents or small pictures, noised to `timesteps` `[B]`.
    public static func noised(_ clean: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        schedule.noised(clean, noise: noise, timesteps: timesteps)
    }

    /// The velocity the prediction is scored against.
    public static func target(latents: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        schedule.velocity(latents, noise: noise, timesteps: timesteps)
    }

    /// The batch's loss, in float32 whatever the prediction's type.
    public static func loss(prediction: MLXArray, latents: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        (prediction.asType(.float32) - target(latents: latents, noise: noise, timesteps: timesteps)).square().mean()
    }
}

// MARK: - Examples

/// A picture, its reduction, and its caption as the UNet trains on them.
///
/// @discussion The published trainer draws a fresh latent from the autoencoder's distribution at every step, so an example holds
/// the distribution. Introduced in InferKit 0.4.0.
public struct NFKMLXSDUpscalerTrainingExample {
    /// The large picture's latent distribution, `[h, w, 4]` each, unscaled.
    public var mean: MLXArray
    public var logVariance: MLXArray
    /// The small picture, `[h, w, 3]` in −1…1: one pixel per latent cell.
    public var small: MLXArray
    /// The caption's states, `[tokens, 1024]`.
    public var context: MLXArray

    public init(mean: MLXArray, logVariance: MLXArray, small: MLXArray, context: MLXArray) {
        self.mean = mean
        self.logVariance = logVariance
        self.small = small
        self.context = context
    }
}

/// Builds training examples from pictures with a release's own autoencoder and text encoder.
///
/// @discussion An example is a square cut from the picture at its own scale, so its detail is the detail the model learns to add.
/// Release the reader once every example is built: the UNet trains without it. Introduced in InferKit 0.4.0.
public final class NFKMLXSDUpscalerExampleReader {

    /// How many times larger the model's output is.
    static let factor = 4

    /// The side of the cut from a large picture, in pixels: 512 as published, or another multiple of 32.
    public let resolution: Int
    private let reader: NFKMLXSDExampleReader

    /// Reads `vae/`, `text_encoder/`, and `tokenizer/` of a release directory.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a resolution that is not a multiple of 32.
    public convenience init(directoryURL: URL, resolution: Int = 512) throws {
        self.init(reader: try NFKMLXSDExampleReader(configuration: Self.configuration, directoryURL: directoryURL,
                                                    resolution: resolution))
    }

    init(reader: NFKMLXSDExampleReader) {
        self.reader = reader
        self.resolution = reader.resolution
    }

    private static let configuration: NFKMLXSDTextToImageConfiguration = {
        var configuration = NFKMLXSDTextToImageConfiguration.stableDiffusion21V
        configuration.unet = .upscaler
        configuration.vae = .upscaler
        configuration.sampleSize = 128
        return configuration
    }()

    /// An example from a picture.
    ///
    /// - Parameters:
    ///   - image: the large picture, ``resolution`` pixels or more on each side.
    ///   - small: the same picture as the model will be given it, a quarter of its width and height. A run learns to undo whatever
    ///     separates the two: a camera's blur, compression, a scan's grain. Nil reduces the cut itself (bicubic, antialiased),
    ///     which teaches detail alone.
    ///   - caption: what the picture shows; empty for a model that will run without a prompt.
    ///   - cropSeed: places the cut at random; nil cuts the center.
    ///   - flipped: mirrors both left to right.
    /// - Throws: `NFKMLXError.trainingDataMismatch` for a picture smaller than the cut, or a pair whose sizes do not match.
    public func example(image: CGImage, small: CGImage? = nil, caption: String = "", cropSeed: UInt64? = nil,
                        flipped: Bool = false) throws -> NFKMLXSDUpscalerTrainingExample {
        guard min(image.width, image.height) >= resolution else {
            throw NFKMLXError.trainingDataMismatch("a training picture holds a cut of \(resolution) × \(resolution) pixels; "
                                                  + "this one is \(image.width) × \(image.height)")
        }
        if let small, small.width * Self.factor != image.width || small.height * Self.factor != image.height {
            throw NFKMLXError.trainingDataMismatch("a small picture is a quarter of its large one's \(image.width) × \(image.height), "
                                                  + "not \(small.width) × \(small.height)")
        }
        let (top, left) = origin(of: image, seed: cropSeed)
        let side = resolution / Self.factor
        let large = cut(try NFKMLXTrainingData.tensor(image), top: top * Self.factor, left: left * Self.factor, side: resolution)
        let reduced = try small.map { cut(try NFKMLXTrainingData.tensor($0), top: top, left: left, side: side) }
            ?? NFKMLXResample.resizeAntialiased(large, height: side, width: side, filter: .bicubic)
        func signed(_ plate: MLXArray) -> MLXArray {
            (flipped ? plate[0..., 0..., .stride(by: -1)] : plate) * 2 - 1
        }
        let (mean, logVariance) = reader.vae.encode(signed(large))
        let example = NFKMLXSDUpscalerTrainingExample(mean: mean[0], logVariance: logVariance[0], small: signed(reduced)[0],
                                                      context: reader.captionStates(caption))
        eval(example.mean, example.logVariance, example.small)
        return example
    }

    /// Where the cut starts, in the small picture's pixels, so both pictures are cut at the same place.
    private func origin(of image: CGImage, seed: UInt64?) -> (top: Int, left: Int) {
        let rows = (image.height - resolution) / Self.factor, columns = (image.width - resolution) / Self.factor
        guard let seed else { return (rows / 2, columns / 2) }
        var generator = NFKMLXSplitMix64(seed: seed)
        return (Int.random(in: 0 ... rows, using: &generator), Int.random(in: 0 ... columns, using: &generator))
    }

    private func cut(_ plate: MLXArray, top: Int, left: Int, side: Int) -> MLXArray {
        plate[top ..< top + side, left ..< left + side].expandedDimensions(axis: 0)
    }
}

// MARK: - The recipe

extension NFKMLXSDUpscaler {

    /// The published rate and torch's own weight decay for AdamW, at a constant rate. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-4
    public static let referenceWeightDecay: Float = 0.01

    /// The UNet of a release directory (`unet/`), ready to fine-tune. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXSDUNet {
        let unet = NFKMLXSDUNet(configuration: .upscaler)
        let file = try NFKMLXSDReleaseFiles.weightsURL(in: directoryURL, folder: "unet", base: "diffusion_pytorch_model")
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: unet, from: file, precision: precision)
        return unet
    }

    /// Fine-tunes the ×4 upscaler's UNet on a consumer's own pictures, returning the loss from each step.
    ///
    /// The customization path is four calls: ``NFKMLXSDUpscalerExampleReader`` for the examples,
    /// ``network(directoryURL:precision:)`` to build, this to train, and a save. Adapters go to
    /// ``NFKMLXTextToImage/saveAdapters(of:toDirectoryURL:baseModel:)`` and come back through
    /// ``backend(directoryURL:adapterURLs:strengths:)``. A whole UNet goes to `NFKMLXWeights.save` and comes back through
    /// ``backend(directoryURL:unetWeightsURL:)``.
    ///
    /// - Parameters:
    ///   - unet: the network to train. Its adapters stay on it, and a second run goes on from them.
    ///   - examples: one batch per step; every example of a batch has one size. An error it throws ends the run.
    ///   - trainable: what trains: LoRA adapters on every attention by default, or the whole UNet.
    ///   - objective: the range the small pictures' noise levels are drawn from; the published one by default.
    ///   - optimizer: nil uses torch's AdamW at `learningRate` and `weightDecay`.
    ///   - steps: how many updates.
    ///   - seed: seeds the adapters, the latents, the timesteps, the noise levels, and the noise.
    ///   - recomputesBlocksInBackward: holds one block's activations at a time through the backward pass; on by default.
    ///   - clipGradientNorm: bounds the global gradient norm; the published configuration clips nothing.
    ///   - accumulationSteps: how many batches each update averages.
    ///   - learningRateSchedule: nil keeps the published constant rate.
    ///   - learningRate: the rate the optimizer starts from.
    ///   - weightDecay: the decoupled weight decay of the optimizer nil builds.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ unet: NFKMLXSDUNet, examples: @escaping (Int) throws -> [NFKMLXSDUpscalerTrainingExample],
        trainable: NFKMLXLatentTrainable = .adapters, objective: NFKMLXSDUpscalerObjective = .init(), optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate, weightDecay: Float = referenceWeightDecay, steps: Int, seed: UInt64 = 0,
        recomputesBlocksInBackward: Bool = true, clipGradientNorm: Float? = nil, accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32, learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        let recipe = NFKLatentRecipe(
            trainable: trainable, optimizer: optimizer, steps: steps, seed: seed, recomputesBlocksInBackward: recomputesBlocksInBackward,
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, observer: observer)
        return try recipe.run(
            unet,
            reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay) },
            referenceSchedule: { .constant },
            batch: { index in
                let batch = try examples(index)
                try validate(batch, configuration: unet.configuration)
                return arrays(batch, objective: objective, seed: seed &+ UInt64(index) &* 0x9e37_79b9)
            },
            loss: { loss($0, $1) })
    }

    /// A batch as the arrays the loss reads: the drawn latents, the noised small pictures, the captions, the timesteps, the noise,
    /// and the small pictures' noise levels.
    static func arrays(_ batch: [NFKMLXSDUpscalerTrainingExample], objective: NFKMLXSDUpscalerObjective, seed: UInt64) -> [MLXArray] {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 5)
        let mean = MLX.stacked(batch.map(\.mean)).asType(.float32), logVariance = MLX.stacked(batch.map(\.logVariance)).asType(.float32)
        let sample = NFKMLXSDAutoencoder.latentSample(mean: mean, logVariance: logVariance, noise: MLXRandom.normal(mean.shape, key: keys[0]))
        let small = MLX.stacked(batch.map(\.small)).asType(.float32)
        let steps = MLXRandom.randInt(low: 0, high: NFKMLXSDObjective.trainingSteps, [batch.count], key: keys[1]).asType(.int32)
        let levels = MLXRandom.randInt(low: 0, high: objective.maximumNoiseLevel, [batch.count], key: keys[2]).asType(.int32)
        let noised = NFKMLXSDUpscalerObjective.noised(small, noise: MLXRandom.normal(small.shape, key: keys[3]), timesteps: levels)
        return [sample * NFKMLXSDVAEConfiguration.upscaler.scaleFactor, noised, MLX.stacked(batch.map(\.context)), steps,
                MLXRandom.normal(mean.shape, key: keys[4]), levels]
    }

    /// The loss of `unet` on ``arrays(_:objective:seed:)``.
    static func loss(_ unet: NFKMLXSDUNet, _ arrays: [MLXArray]) -> MLXArray {
        let (latents, small, context, timesteps, noise) = (arrays[0], arrays[1], arrays[2], arrays[3], arrays[4])
        let noisy = NFKMLXSDUpscalerObjective.noised(latents, noise: noise, timesteps: timesteps)
        // The pass runs in the type the weights hold, and the loss in float32.
        let type = unet.convIn.weight.dtype
        let prediction = unet(concatenated([noisy, small], axis: 3).asType(type), timestep: timesteps, context: context.asType(type),
                              classLabel: arrays[5])
        return NFKMLXSDUpscalerObjective.loss(prediction: prediction, latents: latents, noise: noise, timesteps: timesteps)
    }

    static func validate(_ batch: [NFKMLXSDUpscalerTrainingExample], configuration: NFKMLXSDUNetConfiguration) throws {
        guard let first = batch.first else {
            throw NFKMLXError.trainingDataMismatch("a batch needs at least one example")
        }
        let channels = configuration.outputChannels
        for example in batch {
            guard example.mean.ndim == 3, example.mean.shape == first.mean.shape, example.logVariance.shape == first.mean.shape,
                  example.mean.dim(2) == channels else {
                throw NFKMLXError.trainingDataMismatch("a batch's pictures share one size, and their latents hold \(channels) channels")
            }
            guard example.small.shape == [first.mean.dim(0), first.mean.dim(1), configuration.inputChannels - channels] else {
                throw NFKMLXError.trainingDataMismatch("a small picture holds one color pixel per latent cell, not \(example.small.shape)")
            }
            guard example.context.ndim == 2, example.context.shape == first.context.shape,
                  example.context.dim(1) == configuration.crossAttentionDimensions else {
                throw NFKMLXError.trainingDataMismatch("a batch's captions share one length and are "
                                                      + "\(configuration.crossAttentionDimensions) wide for this release")
            }
        }
    }

    // MARK: - Objective-C

    /// Fine-tunes a release on pictures and writes the result to `outputDirectoryURL`, returning each step's loss.
    ///
    /// @discussion Adapters are written as `pytorch_lora_weights.safetensors`, which
    /// `backendWithDirectoryURL:adapterURLs:strengths:error:` holds beside the release. A whole UNet is written as
    /// `diffusion_pytorch_model.safetensors`, which `backendWithDirectoryURL:unetWeightsURL:error:` runs in the release's place.
    /// The run reads the pictures in a seeded order, reshuffled each pass. Blocking and minutes long; call it off the main and
    /// render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - images: the large pictures, each a `CGImage`.
    ///   - smallImages: each picture as the model will be given it, a quarter of its width and height; nil reduces the large ones.
    ///   - captions: one sentence per picture, or nil for none.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneWithDirectoryURL:images:smallImages:captions:options:outputDirectoryURL:error:)
    public static func fineTune(directoryURL: URL, images: [Any], smallImages: [Any]?, captions: [String]?,
                                options: NFKMLXSDUpscalerFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !images.isEmpty, smallImages.map({ $0.count == images.count }) ?? true,
              captions.map({ $0.count == images.count }) ?? true else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune reads one picture or more, with a small picture and a caption for each "
                                                  + "or none at all")
        }
        let large = try images.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let small = try smallImages?.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let examples = try NFKMLXTrainingEngine.withoutBufferCache {
            try encoded(large, small, captions, directoryURL: directoryURL, options: options)
        }
        let unet = try network(directoryURL: directoryURL)
        let sampler = NFKMLXBatchSampler(count: examples.count, batchSize: max(options.batchSize, 1), seed: options.seed)
        let losses = try fineTune(
            unet, examples: { step in sampler.indices(forStep: step).map { examples[$0] } }, trainable: options.trainable,
            learningRate: options.learningRate, weightDecay: options.weightDecay, steps: options.steps, seed: options.seed,
            accumulationSteps: options.accumulationSteps)
        _ = try NFKLatentRecipe.save(unet, trainable: options.trainable, toDirectoryURL: outputDirectoryURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// `cutsPerImage` cuts of each picture. The autoencoder and the text encoder are released on return.
    private static func encoded(_ large: [CGImage], _ small: [CGImage]?, _ captions: [String]?, directoryURL: URL,
                                options: NFKMLXSDUpscalerFineTuneOptions) throws -> [NFKMLXSDUpscalerTrainingExample] {
        let reader = try NFKMLXSDUpscalerExampleReader(directoryURL: directoryURL, resolution: options.resolution)
        var examples = [NFKMLXSDUpscalerTrainingExample]()
        for index in large.indices {
            for cut in 0 ..< max(options.cutsPerImage, 1) {
                let seed = options.seed &+ UInt64(index * 1000 + cut)
                examples.append(try reader.example(image: large[index], small: small?[index], caption: captions?[index] ?? "",
                                                   cropSeed: seed, flipped: options.mirrors && cut % 2 == 1))
            }
        }
        NFKMLXGPU.clearCache()
        return examples
    }
}

/// The settings of a ×4 upscaler fine-tune run from Objective-C.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSDUpscalerFineTuneOptions)
public final class NFKMLXSDUpscalerFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 1000
    /// How many cuts each batch holds, and how many batches each update averages.
    @objc public var batchSize = 1
    @objc public var accumulationSteps = 1
    /// Trains the whole UNet, as the authors do, in place of adapters. It needs about 8 GB before any activation.
    @objc public var trainsWholeNetwork = false
    /// The adapters' rank, and their alpha; an alpha of 0, the default, is the rank.
    @objc public var rank = 4
    @objc public var alpha: Float = 0
    /// AdamW's rate and weight decay.
    @objc public var learningRate = NFKMLXSDUpscaler.referenceLearningRate
    @objc public var weightDecay = NFKMLXSDUpscaler.referenceWeightDecay
    /// The side of each cut in pixels, a multiple of 32.
    @objc public var resolution = 512
    /// How many cuts each picture gives, at seeded places.
    @objc public var cutsPerImage = 4
    /// Mirrors every second cut left to right.
    @objc public var mirrors = true
    /// Seeds the adapters, the cuts, their order, the timesteps, and the noise.
    @objc public var seed: UInt64 = 0

    var trainable: NFKMLXLatentTrainable {
        trainsWholeNetwork ? .everything : .lora(rank: rank, alpha: alpha > 0 ? alpha : Float(rank))
    }
}
