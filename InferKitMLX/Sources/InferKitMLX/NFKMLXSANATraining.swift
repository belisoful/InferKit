//
//  NFKMLXSANATraining.swift
//  InferKitMLX
//
//  Fine-tuning SANA the way NVlabs' LoRA trainer does (`train_scripts/train_dreambooth_lora_sana.py` in NVlabs/Sana, which
//  derives from diffusers' script of that name): LoRA adapters, Gaussian-initialized, on the query, key, and value projections of
//  both attentions; a timestep index drawn uniformly into `FlowMatchEulerDiscreteScheduler`'s table at shift 1; the latent noised
//  as `(1 − σ)·x + σ·noise`; the velocity target `noise − x`; the mean squared error; and AdamW at 1e-4 with weight decay 1e-4,
//  the gradient norm clipped to 1, and a constant rate.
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

/// One training example: an image's scaled latent and its caption's features.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXSANATrainingExample {
    /// The autoencoder's latent times its scale factor, `[32, h, w]`.
    public var latent: MLXArray
    /// The text encoder's features, `[tokens, 2304]`, without padding.
    public var caption: MLXArray

    public init(latent: MLXArray, caption: MLXArray) {
        self.latent = latent
        self.caption = caption
    }
}

/// The objective of NVlabs' SANA LoRA trainer at its default `weighting_scheme` (`none`).
///
/// @discussion A draw `u` on `[0, 1)` picks the index `⌊1000·u⌋` into the scheduler's table, which runs from 1 down to 0.001. The
/// trainer reads the release's own scheduler settings into a scheduler that ignores their `flow_shift`, so it trains at shift 1
/// while the release samples at 3. The transformer reads `1000·σ` as its timestep. The loss is the squared error against
/// `noise − x`, averaged over each example and then over the batch.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXSANAObjective {

    /// The table's shift under the trainer.
    public static let referenceShift: Float = 1

    /// The sigmas `[B]` for uniform draws `u` `[B]`. A `shift` above 1 trains on noisier latents.
    public static func sigmas(uniform u: MLXArray, shift: Float = referenceShift) -> MLXArray {
        NFKMLXFlux3Objective.sigmas(uniform: u, shift: shift)
    }

    /// One example's loss: `latent` and `noise` `[C, h, w]`, `caption` `[tokens, channels]`, and a scalar `sigma`.
    public static func loss(_ net: NFKMLXSANATransformerNet, latent: MLXArray, caption: MLXArray, sigma: MLXArray,
                            noise: MLXArray) -> MLXArray {
        let level = sigma.reshaped([1])
        let noisy = (1 - level) * latent + level * noise
        let dtype = NFKReferenceRounding.parameterType(of: net)
        let prediction = net(noisy.asType(dtype), capFeats: caption.asType(dtype), t: level * 1000)
        return (prediction.asType(.float32) - (noise - latent)).square().mean()
    }
}

/// Which parameters a SANA fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXSANATrainable: Sendable {
    /// LoRA adapters on `to_q`, `to_k`, and `to_v` of every block's self- and cross-attention, the trainer's default
    /// `target_modules`, with peft's Gaussian initialization; everything else frozen.
    case lora(rank: Int, alpha: Float)

    /// The trainer's defaults: rank 4, alpha 4.
    public static let reference = NFKMLXSANATrainable.lora(rank: 4, alpha: 4)

    static func targets(_ path: String) -> Bool {
        path.hasPrefix("transformer_blocks.") && [".to_q", ".to_k", ".to_v"].contains(where: path.hasSuffix)
    }
}

extension NFKMLXSANAGenerator {

    /// The trainer's AdamW settings (betas 0.9 and 0.999, epsilon 1e-8) and its bound on the gradient's norm. Introduced in
    /// InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-4
    public static let referenceWeightDecay: Float = 1e-4
    public static let referenceGradientNorm: Float = 1

    /// Builds a release's transformer from its directory, ready to fine-tune. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL) throws -> NFKMLXSANATransformerNet {
        let directory = directoryURL.appendingPathComponent("transformer")
        let net = NFKMLXSANATransformerNet(try NFKMLXSANATransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXSANATransformerNet.loadWeights(into: net, fromDirectory: directory)
        return net
    }

    // MARK: - Examples

    /// Encodes pictures and their captions as the trainer does, one example per picture.
    ///
    /// @discussion Each picture's shorter side is resized to `resolution`, and a square of that side is cut from its center, or
    /// from a place drawn from `cropSeed`. The text encoder loads, reads every caption, and is released before the autoencoder
    /// loads. Gemma 2 takes about 10 GB at float32. Blocking; call it off the main and render threads. Introduced in InferKit
    /// 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - images: the pictures.
    ///   - captions: one sentence per picture. DreamBooth gives every picture the same one.
    ///   - resolution: the side the release was trained at, 1024 or 512; a multiple of 32.
    ///   - cropSeed: nil cuts the center.
    ///   - mirrors: adds each picture's mirror image as an example of its own.
    ///   - followsHumanInstruction: encodes each caption behind the pipeline's complex human instruction, as the generator encodes
    ///     a prompt by default. The trainer leaves the instruction out unless it is given one.
    public static func trainingExamples(directoryURL: URL, images: [CGImage], captions: [String], resolution: Int = 1024,
                                        cropSeed: UInt64? = nil, mirrors: Bool = false,
                                        followsHumanInstruction: Bool = false) throws -> [NFKMLXSANATrainingExample] {
        guard let tokenizer = NFKMLXGemmaTokenizer(directoryURL: directoryURL.appendingPathComponent("tokenizer")) else {
            throw NFKMLXError.unsupportedConfiguration("the release's tokenizer/ carries no readable tokenizer.json")
        }
        return try trainingExamples(
            images: images, captions: captions, resolution: resolution, cropSeed: cropSeed, mirrors: mirrors,
            followsHumanInstruction: followsHumanInstruction, tokenizer: tokenizer,
            loadTextEncoder: { try loadTextEncoder(fromDirectory: directoryURL.appendingPathComponent("text_encoder")) },
            loadAutoencoder: {
                let vae = NFKMLXDCAutoencoderNet(.sana)
                let files = try NFKMLXReleaseWeights.files(inDirectory: directoryURL.appendingPathComponent("vae"))
                try NFKMLXDCAutoencoderNet.loadWeights(into: vae, from: files[0])
                return vae
            })
    }

    static func trainingExamples(images: [CGImage], captions: [String], resolution: Int, cropSeed: UInt64?, mirrors: Bool,
                                 followsHumanInstruction: Bool, tokenizer: NFKMLXGemmaTokenizer,
                                 loadTextEncoder: () throws -> NFKMLXGemma2Net,
                                 loadAutoencoder: () throws -> NFKMLXDCAutoencoderNet) throws -> [NFKMLXSANATrainingExample] {
        guard !images.isEmpty, images.count == captions.count else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune reads one picture or more and a caption for each: "
                                                  + "\(images.count) pictures, \(captions.count) captions")
        }
        let features = try captionFeatures(Set(captions), instructed: followsHumanInstruction, tokenizer: tokenizer,
                                           loadTextEncoder: loadTextEncoder)
        NFKMLXGPU.clearCache()
        let vae = try loadAutoencoder()
        let stride = 1 << (vae.configuration.blockOutChannels.count - 1)
        guard resolution > 0, resolution % stride == 0 else {
            throw NFKMLXError.unsupportedConfiguration("a training resolution is a multiple of \(stride), not \(resolution)")
        }
        var examples = [NFKMLXSANATrainingExample]()
        for (index, image) in images.enumerated() {
            let seed = cropSeed.map { $0 &+ UInt64(index) }
            let plate = try square(image, side: resolution, seed: seed) * 2 - 1
            for pixels in mirrors ? [plate, plate[0..., 0..., .stride(by: -1), 0...]] : [plate] {
                let latent = vae.encode(pixels)[0].transposed(2, 0, 1) * vae.configuration.scaleFactor
                eval(latent)
                examples.append(NFKMLXSANATrainingExample(latent: latent, caption: features[captions[index]]!))
            }
        }
        NFKMLXGPU.clearCache()
        return examples
    }

    /// Each caption's features, from one load of the text encoder, which is released on return.
    private static func captionFeatures(_ captions: Set<String>, instructed: Bool, tokenizer: NFKMLXGemmaTokenizer,
                                        loadTextEncoder: () throws -> NFKMLXGemma2Net) throws -> [String: MLXArray] {
        let stage = NFKSANATextStage(try loadTextEncoder())
        let instruction = instructed ? NFKMLXSANAPrompt.instructionTokenCount(tokenizer: tokenizer) : nil
        var features = [String: MLXArray]()
        for caption in captions {
            let states = stage.features(NFKMLXSANAPrompt.encoding(caption, tokenizer: tokenizer, instructionTokens: instruction))
            eval(states)
            features[caption] = states
        }
        return features
    }

    /// `[1, side, side, 3]` in `0...1`: the shorter side resized to `side` as Pillow's bilinear filter resizes it, then a cut.
    static func square(_ image: CGImage, side: Int, seed: UInt64?) throws -> MLXArray {
        let plate = try NFKMLXTrainingData.tensor(image).expandedDimensions(axis: 0)
        let shorter = min(image.width, image.height)
        let height = image.height * side / shorter, width = image.width * side / shorter
        let sized = NFKMLXResample.resizeAntialiased(plate, height: height, width: width)
        var top = (height - side) / 2, left = (width - side) / 2
        if let seed {
            var generator = NFKMLXSplitMix64(seed: seed)
            top = Int.random(in: 0 ... height - side, using: &generator)
            left = Int.random(in: 0 ... width - side, using: &generator)
        }
        return sized[0..., top ..< top + side, left ..< left + side, 0...]
    }

    // MARK: - The recipe

    /// Fine-tunes a SANA transformer on a consumer's own pictures, returning the loss from each step.
    ///
    /// The customization path is four calls: ``trainingExamples(directoryURL:images:captions:resolution:cropSeed:mirrors:followsHumanInstruction:)``
    /// for the examples, ``network(directoryURL:)`` to build, this to train, and ``saveAdapters(of:to:)`` to write the adapters
    /// ``backend(directoryURL:residency:adapterURLs:strengths:)`` holds beside the release.
    ///
    /// - Parameters:
    ///   - net: the transformer to train. Its adapters stay on it, and a second run goes on from them.
    ///   - examples: one batch per step. The examples of a batch may differ in size and caption length. An error it throws ends
    ///     the run.
    ///   - trainable: the trainer's LoRA (rank 4, alpha 4).
    ///   - shift: the noise table's shift, the trainer's 1 by default.
    ///   - optimizer: nil uses torch's AdamW at `learningRate` and `weightDecay`.
    ///   - steps: how many updates.
    ///   - seed: seeds the adapters, the draws, and the noise.
    ///   - clipGradientNorm: the trainer clips the global norm to 1.
    ///   - recomputesBlocksInBackward: holds one block's activations at a time through the backward pass (the trainer's
    ///     `--gradient_checkpointing`); on by default.
    ///   - accumulationSteps: how many batches each update averages.
    ///   - learningRateSchedule: nil runs the trainer's constant rate with the reference optimizer.
    ///   - learningRate: the rate the optimizer starts from.
    ///   - weightDecay: the decoupled weight decay of the optimizer nil builds.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread. Introduced in
    /// InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXSANATransformerNet, examples: @escaping (Int) throws -> [NFKMLXSANATrainingExample],
        trainable: NFKMLXSANATrainable = .reference, shift: Float = NFKMLXSANAObjective.referenceShift,
        optimizer: Optimizer? = nil, learningRate: Float = referenceLearningRate, weightDecay: Float = referenceWeightDecay,
        steps: Int, seed: UInt64 = 0, clipGradientNorm: Float? = referenceGradientNorm, recomputesBlocksInBackward: Bool = true,
        accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        // The first batch is read before anything changes.
        let first = try arrays(examples(0), net: net, shift: shift, seed: seed)
        let recomputed = net.recomputesBlocksInBackward
        net.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { net.recomputesBlocksInBackward = recomputed }
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: { try freeze(net, trainable: trainable, seed: seed) },
                optimizer: optimizer,
                reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay) },
                referenceSchedule: { .constant },
                steps: steps,
                arrays: { step in
                    step == 0 ? first
                        : try arrays(examples(step), net: net, shift: shift, seed: seed &+ UInt64(step) &* 0x9e37_79b9)
                },
                loss: { net, arrays in loss(net, arrays) },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
                observer: observer)
        }
    }

    /// Four arrays an example: its latent, its caption, its sigma, and its noise.
    static func arrays(_ batch: [NFKMLXSANATrainingExample], net: NFKMLXSANATransformerNet, shift: Float,
                       seed: UInt64) throws -> [MLXArray] {
        try validate(batch, configuration: net.config)
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: batch.count + 1)
        let sigmas = NFKMLXSANAObjective.sigmas(uniform: MLXRandom.uniform(low: 0, high: 1, [batch.count], key: keys[0]), shift: shift)
        return batch.enumerated().flatMap { index, example in
            [example.latent, example.caption, sigmas[index], MLXRandom.normal(example.latent.shape, key: keys[index + 1])]
        }
    }

    static func loss(_ net: NFKMLXSANATransformerNet, _ arrays: [MLXArray]) -> MLXArray {
        let losses = Swift.stride(from: 0, to: arrays.count, by: 4).map { start in
            NFKMLXSANAObjective.loss(net, latent: arrays[start], caption: arrays[start + 1], sigma: arrays[start + 2],
                                     noise: arrays[start + 3])
        }
        return MLX.stacked(losses).mean()
    }

    private static func validate(_ batch: [NFKMLXSANATrainingExample], configuration: NFKMLXSANAConfiguration) throws {
        guard !batch.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a batch holds one example or more")
        }
        for example in batch {
            guard example.latent.ndim == 3, example.latent.dim(0) == configuration.inChannels,
                  example.latent.dim(1) % configuration.patchSize == 0, example.latent.dim(2) % configuration.patchSize == 0 else {
                throw NFKMLXError.trainingDataMismatch("a latent is \(configuration.inChannels) channels over a grid of whole patches, "
                                                      + "not \(example.latent.shape)")
            }
            guard example.caption.ndim == 2, example.caption.dim(0) > 0, example.caption.dim(1) == configuration.captionChannels else {
                throw NFKMLXError.trainingDataMismatch("a caption's features are \(configuration.captionChannels) wide for this release, "
                                                      + "not \(example.caption.shape)")
            }
        }
    }

    /// Adds the adapters, or trains the ones a net already holds.
    private static func freeze(_ net: NFKMLXSANATransformerNet, trainable: NFKMLXSANATrainable, seed: UInt64) throws {
        guard case .lora(let rank, let alpha) = trainable else { return }
        net.freeze()
        if net.leafModules().flattened().contains(where: { $0.1 is NFKMLXLoRAAdapter }) {
            for (_, layer) in net.leafModules().flattened() where layer is NFKMLXLoRAAdapter {
                layer.unfreeze(recursive: false, keys: ["lora_a", "lora_b"])
            }
            return
        }
        try NFKMLXLoRA.apply(to: net, rank: rank, alpha: alpha) { path, _ in NFKMLXSANATrainable.targets(path) }
        NFKTransformerAdapters.initializeGaussian(net, rank: rank, key: MLXRandom.key(seed &+ 1))
    }

    /// Writes `net`'s adapters to `url` in diffusers' layout, which the trainer saves and
    /// ``backend(directoryURL:residency:adapterURLs:strengths:)`` holds. Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXSANATransformerNet, to url: URL) throws {
        try NFKTransformerAdapters.save(net, to: url)
    }

    // MARK: - Objective-C

    /// Fine-tunes a release on pictures and their captions and writes the adapters to `outputURL`, returning each step's loss.
    ///
    /// @discussion `backendWithDirectoryURL:residency:adapterURLs:strengths:error:` holds the written file beside the release. The
    /// text encoder and the autoencoder are released before the transformer loads. The run reads the pictures in a seeded order,
    /// reshuffled each pass. Blocking and minutes long; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - images: the pictures, each a `CGImage`.
    ///   - captions: one sentence per picture.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write, in a directory that exists.
    @objc(fineTuneWithDirectoryURL:images:captions:options:outputURL:error:)
    public static func fineTune(directoryURL: URL, images: [Any], captions: [String], options: NFKMLXSANAFineTuneOptions,
                                outputURL: URL) throws -> [NSNumber] {
        let examples = try trainingExamples(
            directoryURL: directoryURL, images: images.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }, captions: captions,
            resolution: options.resolution, cropSeed: options.cropsAtRandom ? options.seed : nil, mirrors: options.mirrors,
            followsHumanInstruction: options.followsHumanInstruction)
        let net = try network(directoryURL: directoryURL)
        let sampler = NFKMLXBatchSampler(count: examples.count, batchSize: options.batchSize, seed: options.seed)
        let losses = try fineTune(
            net, examples: { step in sampler.indices(forStep: step).map { examples[$0] } },
            trainable: .lora(rank: options.rank, alpha: options.alpha > 0 ? options.alpha : Float(options.rank)),
            learningRate: options.learningRate, weightDecay: options.weightDecay, steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps)
        try saveAdapters(of: net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

/// The settings of a SANA fine-tune run from Objective-C, at the trainer's defaults.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSANAFineTuneOptions)
public final class NFKMLXSANAFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// How many pictures each batch holds, and how many batches each update averages.
    @objc public var batchSize = 1
    @objc public var accumulationSteps = 4
    /// The adapters' rank, and their alpha; an alpha of 0, the default, is the rank.
    @objc public var rank = 4
    @objc public var alpha: Float = 0
    /// AdamW's rate and weight decay.
    @objc public var learningRate: Float = 1e-4
    @objc public var weightDecay: Float = 1e-4
    /// The bound on the gradient's global norm; 0 leaves it unbounded.
    @objc public var clipGradientNorm: Float = 1
    /// The side the pictures train at, in pixels: a multiple of 32.
    @objc public var resolution = 1024
    /// Cuts each picture's square from a random place instead of the center.
    @objc public var cropsAtRandom = false
    /// Trains on each picture's mirror image too.
    @objc public var mirrors = false
    /// Encodes each caption behind the pipeline's complex human instruction.
    @objc public var followsHumanInstruction = false
    /// Seeds the adapters, the order of the pictures, the draws, and the noise.
    @objc public var seed: UInt64 = 0
}
