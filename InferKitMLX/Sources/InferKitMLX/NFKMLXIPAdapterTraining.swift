//
//  NFKMLXIPAdapterTraining.swift
//  InferKitMLX
//
//  Training an IP-Adapter over a Stable Diffusion release as its authors' script does (tencent-ailab/IP-Adapter at
//  62e4af9, `tutorial_train.py`): the image projection and every cross-attention's `to_k_ip` and `to_v_ip` learn
//  over the frozen UNet, the two projections starting from the UNet's own `to_k` and `to_v`; the noise's squared
//  error at a uniform timestep; the caption, the reference image, or both left out of one example in twenty each;
//  and AdamW at a constant rate.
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

/// A Stable Diffusion UNet with an IP-Adapter's projections in its cross-attentions, as one trainable network.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXIPAdapterNet: Module {
    @ModuleInfo(key: "unet") var unet: NFKMLXSDUNet
    @ModuleInfo(key: "image_proj_model") var imageProjection: NFKMLXIPAdapterImageProjection

    /// The width of the reference embedding the projection reads.
    public let imageEmbeddingDimensions: Int

    init(unet: NFKMLXSDUNet, adapter: NFKMLXIPAdapter) {
        imageEmbeddingDimensions = adapter.imageProjection.imageEmbeds.weight.dim(1)
        _unet.wrappedValue = unet
        _imageProjection.wrappedValue = adapter.imageProjection
    }

    /// The adapter as inference holds it, over this network's UNet.
    public var adapter: NFKMLXIPAdapter { NFKMLXIPAdapter(imageProjection: imageProjection) }
}

/// One IP-Adapter training example: a picture and its caption, with the reference image's embedding.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXIPAdapterTrainingExample {
    /// The picture's latents and the caption's states, as ``NFKMLXSDExampleReader/example(image:caption:cropSeed:flipped:)``
    /// builds them.
    public var picture: NFKMLXSDTrainingExample
    /// The CLIP image embedding of the reference, from the encoder a request's `NFKMLXInputImageEmbedding` comes from.
    /// The published script embeds the picture itself.
    public var imageEmbedding: MLXArray

    public init(picture: NFKMLXSDTrainingExample, imageEmbedding: MLXArray) {
        self.picture = picture
        self.imageEmbedding = imageEmbedding
    }
}

/// How often a training step leaves a condition out, which is what classifier-free guidance later relies on.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXIPAdapterDropRates: Sendable {
    /// The share of examples without the reference image, without the caption, and without either.
    public var image: Float
    public var caption: Float
    public var both: Float

    public init(image: Float = 0.05, caption: Float = 0.05, both: Float = 0.05) {
        self.image = image
        self.caption = caption
        self.both = both
    }

    /// What `draw`, uniform in 0..<1, leaves out: the script's one draw over the three rates in turn.
    func dropped(at draw: Float) -> (image: Bool, caption: Bool) {
        if draw < image { return (true, false) }
        if draw < image + caption { return (false, true) }
        return draw < image + caption + both ? (true, true) : (false, false)
    }
}

extension NFKMLXIPAdapter {

    /// The script's optimizer settings: AdamW at 1e-4 with a weight decay of 0.01, without a gradient bound.
    /// Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-4
    public static let referenceWeightDecay: Float = 0.01

    /// A release's UNet with an adapter to train.
    ///
    /// - Parameters:
    ///   - configuration: Stable Diffusion 1.5 or 2.1.
    ///   - directoryURL: the release.
    ///   - adapterURL: a released or trained adapter to continue from. Nil starts a new one, its key and value
    ///     projections copied from the UNet's own.
    ///   - imageEmbeddingDimensions: the reference encoder's embedding width; 1024 for CLIP ViT-H/14.
    ///   - tokenCount: the image tokens a new adapter's projection writes, 4 in the published ones.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(configuration: NFKMLXSDTextToImageConfiguration = .stableDiffusion15, directoryURL: URL,
                               adapterURL: URL? = nil, imageEmbeddingDimensions: Int = 1024,
                               tokenCount: Int = 4) throws -> NFKMLXIPAdapterNet {
        let unet = try NFKMLXTextToImage.network(configuration: configuration, directoryURL: directoryURL)
        return try network(over: unet, adapterURL: adapterURL, imageEmbeddingDimensions: imageEmbeddingDimensions,
                           tokenCount: tokenCount)
    }

    static func network(over unet: NFKMLXSDUNet, adapterURL: URL?, imageEmbeddingDimensions: Int,
                        tokenCount: Int) throws -> NFKMLXIPAdapterNet {
        if let adapterURL {
            let adapter = try load(from: adapterURL, into: unet)
            guard adapter.imageProjection.imageEmbeds.weight.dim(1) == imageEmbeddingDimensions else {
                throw NFKMLXError.weightsMismatch("the adapter reads an embedding of \(adapter.imageProjection.imageEmbeds.weight.dim(1)) "
                                                  + "values, and the run's hold \(imageEmbeddingDimensions)")
            }
            // The published files hold float16, which AdamW's small steps would round away.
            adapter.imageProjection.apply { $0.asType(.float32) }
            for attention in unet.crossAttentions {
                attention.toKIP?.apply { $0.asType(.float32) }
                attention.toVIP?.apply { $0.asType(.float32) }
            }
            return NFKMLXIPAdapterNet(unet: unet, adapter: adapter)
        }
        for attention in unet.crossAttentions {
            // The copies are the adapter's own arrays; the UNet's stay as released.
            try attention.attachIPAdapter(keyWeight: attention.toK.weight * 1, valueWeight: attention.toV.weight * 1)
        }
        let projection = NFKMLXIPAdapterImageProjection(imageEmbedDim: imageEmbeddingDimensions,
                                                        crossAttentionDim: unet.configuration.crossAttentionDimensions,
                                                        numTokens: tokenCount)
        return NFKMLXIPAdapterNet(unet: unet, adapter: NFKMLXIPAdapter(imageProjection: projection))
    }

    /// Trains `net`'s adapter on a consumer's own images, returning the loss from each step.
    ///
    /// - Parameters:
    ///   - net: the network ``network(configuration:directoryURL:adapterURL:imageEmbeddingDimensions:tokenCount:)`` builds.
    ///     Its UNet stays as released.
    ///   - examples: one batch per step. The script reads eight. An error it throws ends the run.
    ///   - emptyCaption: the empty sentence's states (``NFKMLXSDExampleReader/captionStates(_:)`` of `""`), which stand
    ///     in for a caption left out.
    ///   - dropRates: how often a step leaves the reference, the caption, or both out.
    ///   - objective: the noise objective; `.init(predictionType: .vPrediction)` for a release that predicts the velocity.
    ///   - optimizer: nil uses torch's AdamW at `learningRate` and `weightDecay`, at a constant rate.
    ///   - seed: seeds the latents, the timesteps, the noise, and what a step leaves out.
    ///   - clipGradientNorm: nil, the script's choice, clips nothing.
    ///   - recomputesBlocksInBackward: holds one block's activations at a time through the backward pass.
    ///   - learningRate: the rate the optimizer starts from.
    ///   - weightDecay: the decoupled weight decay of the optimizer nil builds.
    ///   - steps: how many updates to train for.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: the schedule over the run. Nil is the reference's constant rate.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXIPAdapterNet,
        examples: @escaping (Int) throws -> [NFKMLXIPAdapterTrainingExample],
        emptyCaption: MLXArray,
        dropRates: NFKMLXIPAdapterDropRates = .init(),
        objective: NFKMLXSDObjective = .init(),
        optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate,
        weightDecay: Float = referenceWeightDecay,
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
        func batch(_ step: Int) throws -> [NFKMLXIPAdapterTrainingExample] {
            let batch = try examples(step)
            try validate(batch, for: net)
            return batch
        }
        let first = try batch(0)
        guard emptyCaption.size == first[0].picture.context.size else {
            throw NFKMLXError.trainingDataMismatch("the empty caption's states have the shape of an example's")
        }
        var stepKeys = NFKMLXStepKeys(seed: seed, count: 3)
        let recomputed = net.unet.recomputesBlocksInBackward
        net.unet.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { net.unet.recomputesBlocksInBackward = recomputed }
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: { freeze(net) },
                optimizer: optimizer,
                reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay) },
                referenceSchedule: { .constant },
                steps: steps,
                arrays: { step in
                    let current = step == 0 ? first : try batch(step)
                    let keys = stepKeys.keys(at: step)
                    let drops = MLXRandom.uniform(low: 0, high: 1, [current.count], key: keys[2]).asArray(Float.self)
                        .map { dropRates.dropped(at: $0) }
                    return arrays(current, emptyCaption: emptyCaption, drops: drops, objective: objective, key: keys[1])
                },
                loss: { loss($0, $1, objective: objective) },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
                observer: observer)
        }
    }

    /// Freezes everything but the image projection and the cross-attentions' `to_k_ip` and `to_v_ip`.
    static func freeze(_ net: NFKMLXIPAdapterNet) {
        net.freeze()
        net.imageProjection.unfreeze()
        for attention in net.unet.crossAttentions {
            attention.toKIP?.unfreeze()
            attention.toVIP?.unfreeze()
        }
    }

    static func validate(_ batch: [NFKMLXIPAdapterTrainingExample], for net: NFKMLXIPAdapterNet) throws {
        try NFKSDRecipe.validate(batch.map(\.picture), configuration: net.unet.configuration)
        guard batch.allSatisfy({ $0.imageEmbedding.size == net.imageEmbeddingDimensions }) else {
            throw NFKMLXError.trainingDataMismatch("an image embedding holds \(net.imageEmbeddingDimensions) values for this adapter")
        }
    }

    /// ``NFKSDRecipe/arrays(_:objective:key:)`` with the captions `drops` leaves out replaced by the empty one, and the
    /// image embeddings after them, zero where the reference is left out.
    static func arrays(_ batch: [NFKMLXIPAdapterTrainingExample], emptyCaption: MLXArray, drops: [(image: Bool, caption: Bool)],
                       objective: NFKMLXSDObjective, key: MLXArray) -> [MLXArray] {
        let pictures = zip(batch, drops).map { example, drop in
            var picture = example.picture
            if drop.caption {
                picture.context = emptyCaption.reshaped(picture.context.shape)
            }
            return picture
        }
        let embeddings = zip(batch, drops).map { example, drop in
            let embedding = example.imageEmbedding.reshaped([-1]).asType(.float32)
            return drop.image ? MLXArray.zeros(like: embedding) : embedding
        }
        return NFKSDRecipe.arrays(pictures, objective: objective, key: key) + [MLX.stacked(embeddings)]
    }

    static func loss(_ net: NFKMLXIPAdapterNet, _ arrays: [MLXArray], objective: NFKMLXSDObjective) -> MLXArray {
        let (latents, context, timesteps, noise) = (arrays[0], arrays[1], arrays[2], arrays[3])
        let type = net.unet.convIn.weight.dtype
        let noised = NFKMLXSDObjective.noised(latents, noise: noise, timesteps: timesteps)
        let tokens = net.imageProjection(arrays[4].asType(net.imageProjection.imageEmbeds.weight.dtype))
        let prediction = net.unet(noised.asType(type), timestep: timesteps, context: context.asType(type),
                                  imageConditioning: NFKSDImageConditioning(tokens: tokens.asType(type), scale: 1))
        return objective.loss(prediction: prediction, latents: latents, noise: noise, timesteps: timesteps)
    }

    /// Writes the adapter in the published layout, `image_proj.{proj,norm}.*` and `ip_adapter.<n>.to_{k,v}_ip.weight`,
    /// which ``load(from:into:imageEmbedDim:numTokens:)``, ``NFKMLXTextToImage/imageAdapterBackend(model:directoryURL:adapterURL:scale:)``,
    /// and diffusers' `load_ip_adapter` read. Introduced in InferKit 0.4.0.
    public static func save(_ net: NFKMLXIPAdapterNet, to url: URL) throws {
        var arrays = [String: MLXArray]()
        for (path, value) in net.imageProjection.parameters().flattened() {
            arrays["image_proj." + path.replacingOccurrences(of: "image_embeds.", with: "proj.")] = value
        }
        for (index, attention) in net.unet.crossAttentions.enumerated() {
            guard let key = attention.toKIP, let value = attention.toVIP else {
                throw NFKMLXError.checkpointNotWritable("the UNet's cross-attention \(index) holds no adapter")
            }
            // The published numbering counts the self-attention before each cross-attention.
            arrays["ip_adapter.\(2 * index + 1).to_k_ip.weight"] = key.weight
            arrays["ip_adapter.\(2 * index + 1).to_v_ip.weight"] = value.weight
        }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try MLX.save(arrays: arrays.mapValues { $0.asType(.float32) }, metadata: ["format": "pt"], url: url)
    }
}

// MARK: - Objective-C

/// The settings of an IP-Adapter training run from Objective-C. The defaults are the published script's, except the
/// batch, which is 1 where the script reads 8.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXIPAdapterFineTuneOptions)
public final class NFKMLXIPAdapterFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 1000
    /// How many images each step reads.
    @objc public var batchSize = 1
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// AdamW's rate and decoupled weight decay.
    @objc public var learningRate = NFKMLXIPAdapter.referenceLearningRate
    @objc public var weightDecay = NFKMLXIPAdapter.referenceWeightDecay
    /// The global gradient norm's bound; 0, the default, clips nothing.
    @objc public var clipGradientNorm: Float = 0
    /// The side the images train at, in pixels; 0, the default, is the release's own.
    @objc public var resolution = 0
    /// How often a step leaves out the reference, the caption, or both.
    @objc public var imageDropRate: Float = 0.05
    @objc public var captionDropRate: Float = 0.05
    @objc public var bothDropRate: Float = 0.05
    /// Seeds the latents, the timesteps, the noise, and what a step leaves out.
    @objc public var seed: UInt64 = 0
    /// Holds one block's activations at a time through the backward pass.
    @objc public var recomputesBlocksInBackward = true
    /// Holds the UNet in bfloat16 and computes the passes in it, in less memory and with slower steps. The adapter keeps a
    /// float32 copy.
    @objc public var trainsInHalfPrecision = false

    var dropRates: NFKMLXIPAdapterDropRates { .init(image: imageDropRate, caption: captionDropRate, both: bothDropRate) }
}

/// IP-Adapter training from Objective-C: images in, an adapter file out. Introduced in InferKit 0.4.0.
@objc(NFKMLXIPAdapterFineTuning)
public final class NFKMLXIPAdapterFineTuning: NSObject {

    /// Trains an adapter over a release and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXTextToImage imageAdapterBackendWithModel:directoryURL:adapterURL:scale:error:]` loads the
    /// result. Each image is resized to the training side and cut to its center square, and the run reads the images in
    /// order, starting over after the last one. Blocking and minutes long; call it off the main and render threads.
    /// Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - model: Stable Diffusion 1.5 or 2.1 base; another release is refused.
    ///   - directoryURL: the release.
    ///   - adapterURL: an adapter to continue from, or nil for a new one.
    ///   - images: each example's image, a `CGImage`.
    ///   - captions: the sentence that describes each image.
    ///   - imageEmbeddings: each reference's CLIP image embedding, as a request's `NFKMLXInputImageEmbedding` gives it.
    ///     They share one width.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithModel:directoryURL:adapterURL:images:captions:imageEmbeddings:options:outputURL:error:)
    public static func fineTune(model: NFKMLXStableDiffusionModel, directoryURL: URL, adapterURL: URL?, images: [Any],
                                captions: [String], imageEmbeddings: [[NSNumber]], options: NFKMLXIPAdapterFineTuneOptions,
                                outputURL: URL) throws -> [NSNumber] {
        guard let width = imageEmbeddings.first?.count, width > 0, images.count == captions.count,
              images.count == imageEmbeddings.count, imageEmbeddings.allSatisfy({ $0.count == width }) else {
            throw NFKMLXError.trainingDataMismatch("an adapter trains on one caption and one image embedding per image, the "
                                                  + "embeddings of one width")
        }
        let configuration = NFKMLXStableDiffusionRelease(model).configuration
        try NFKSDRecipe.requireTrainable(configuration)
        let pictures = try images.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let (examples, emptyCaption) = try NFKMLXTrainingEngine.withoutBufferCache {
            try read(pictures, captions: captions, embeddings: imageEmbeddings, configuration: configuration,
                     directoryURL: directoryURL, options: options)
        }
        NFKMLXGPU.clearCache()
        let net = try NFKMLXIPAdapter.network(configuration: configuration, directoryURL: directoryURL, adapterURL: adapterURL,
                                              imageEmbeddingDimensions: width)
        if options.trainsInHalfPrecision {
            halveReleased(net)
        }
        let size = max(options.batchSize, 1)
        let losses = try NFKMLXIPAdapter.fineTune(
            net, examples: { step in (0 ..< size).map { examples[(step * size + $0) % examples.count] } },
            emptyCaption: emptyCaption, dropRates: options.dropRates,
            objective: NFKMLXSDObjective(predictionType: configuration.predictionType),
            learningRate: options.learningRate, weightDecay: options.weightDecay, steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward, accumulationSteps: options.accumulationSteps,
            precision: options.trainsInHalfPrecision ? .bfloat16 : .float32)
        try NFKMLXIPAdapter.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// Converts what the release holds to bfloat16. The adapter stays float32, and a new one starts from the released
    /// float32 projections.
    static func halveReleased(_ net: NFKMLXIPAdapterNet) {
        NFKMLXIPAdapter.freeze(net)
        NFKMLXStableDiffusionTrainingRunner.halve(net) { !$0.trainableParameters().isEmpty }
    }

    /// The examples and the empty caption's states; the reader they come from is released on return.
    private static func read(_ pictures: [CGImage], captions: [String], embeddings: [[NSNumber]],
                             configuration: NFKMLXSDTextToImageConfiguration, directoryURL: URL,
                             options: NFKMLXIPAdapterFineTuneOptions) throws
        -> ([NFKMLXIPAdapterTrainingExample], MLXArray) {
        let reader = try NFKMLXSDExampleReader(configuration: configuration, directoryURL: directoryURL,
                                               resolution: options.resolution > 0 ? options.resolution : nil)
        let examples = try pictures.indices.map { index in
            NFKMLXIPAdapterTrainingExample(picture: try reader.example(image: pictures[index], caption: captions[index]),
                                           imageEmbedding: MLXArray(embeddings[index].map(\.floatValue)))
        }
        return (examples, reader.captionStates(""))
    }
}
