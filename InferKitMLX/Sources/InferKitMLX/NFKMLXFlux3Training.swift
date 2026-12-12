//
//  NFKMLXFlux3Training.swift
//  InferKitMLX
//
//  Fine-tuning the FLUX 3 Image Klein base transformer the way diffusers' DreamBooth LoRA trainer does
//  (`examples/dreambooth/train_dreambooth_lora_flux3_klein.py`): LoRA adapters, Gaussian-initialized, on the
//  attention and feed-forward projections of every block, over a base that may be quantized; a timestep index
//  drawn uniformly into `FlowMatchEulerDiscreteScheduler`'s table at the release's static shift 6.93; the image
//  latent's mode patchified, whitened by the autoencoder's batch-norm statistics, and noised as
//  `(1 − σ)·x + σ·noise`; the velocity target `noise − x`; the mean squared error; and AdamW at 1e-4 with weight
//  decay 1e-4, the gradient norm clipped to 1, and a constant rate.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// One training example: an image's whitened latent tokens and its prompt's conditioning.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXFlux3TrainingExample {
    /// The patchified, whitened latent tokens `[height·width, 128]`, row-major.
    public var latents: MLXArray
    /// The text conditioning `[textTokens, 20480]`.
    public var text: MLXArray
    /// The latent grid in patches (the image's pixels over 16).
    public var height: Int
    public var width: Int

    public init(latents: MLXArray, text: MLXArray, height: Int, width: Int) {
        self.latents = latents
        self.text = text
        self.height = height
        self.width = width
    }
}

/// The objective diffusers' FLUX 3 Image Klein LoRA trainer trains with, at its default `weighting_scheme`
/// (`none`).
///
/// @discussion A draw `u` on `[0, 1)` picks the index `⌊1000·u⌋` into the scheduler's table, `σ = α·s/(1 + (α −
/// 1)·s)` for `s = (1000 − i)/1000` in float32, with the release's shift α 6.93. The noised tokens are `(1 −
/// σ)·x + σ·noise`, the transformer reads `σ` as its timestep, and the loss is the squared error against `noise
/// − x`, averaged over each example and then over the batch.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXFlux3Objective {
    /// The release's static shift.
    public static let referenceShift: Float = 6.93

    /// `FlowMatchEulerDiscreteScheduler(shift:, use_dynamic_shifting: false)`'s sigmas after construction,
    /// float32, from 1 down.
    public static func sigmaTable(shift: Float = referenceShift) -> [Float] {
        (0 ..< 1000).map { index in
            let s = Float(1000 - index) / 1000
            return shift * s / (1 + (shift - 1) * s)
        }
    }

    /// The sigmas `[B]` the trainer takes for uniform draws `u` `[B]`.
    public static func sigmas(uniform u: MLXArray, shift: Float = referenceShift) -> MLXArray {
        let indices = clip(floor(u.asType(.float32) * 1000).asType(.int32), min: 0, max: 999)
        return MLXArray(sigmaTable(shift: shift))[indices]
    }

    /// The batch's loss for `net` on `latents` `[B, seq, 128]` and `text` `[B, textSeq, 20480]` at `sigma`
    /// `[B]` with `noise`, over a `height`×`width` latent grid. The inputs enter in the type of the
    /// transformer's weights; the loss is float32.
    public static func loss(_ net: NFKMLXFlux3TransformerNet, latents: MLXArray, text: MLXArray, sigma: MLXArray,
                            noise: MLXArray, height: Int, width: Int) -> MLXArray {
        let s = sigma.reshaped([-1, 1, 1])
        let noisy = (1 - s) * latents + s * noise
        let dtype = NFKReferenceRounding.parameterType(of: net)
        let prediction = net(noisy.asType(dtype), encoderHidden: text.asType(dtype), timestep: sigma.asType(dtype),
                             imageIds: NFKMLXFlux3TransformerNet.imageIds(height: height, width: width),
                             textIds: NFKMLXFlux3TransformerNet.textIds(length: text.dim(1)))
        return (prediction.asType(.float32) - (noise - latents)).square().mean(axes: [1, 2]).mean()
    }
}

/// Which parameters a FLUX 3 fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXFlux3Trainable: Sendable {
    /// LoRA adapters on `to_q`, `to_k`, `to_v`, `to_out.0`, `ff.linear_in`, and `ff.linear_out` of every mode
    /// and single block, the trainer's default `target_modules`, with peft's Gaussian initialization (the down
    /// projection drawn at deviation 1/rank, the up projection zero); everything else frozen.
    case lora(rank: Int, alpha: Float)

    /// The trainer's defaults: rank 4, alpha 4.
    public static let reference = NFKMLXFlux3Trainable.lora(rank: 4, alpha: 4)

    /// Whether `path` names one of the trainer's target projections.
    static func targets(_ path: String) -> Bool {
        let blocks = ["mode_blocks.", "txt_mode_blocks.", "single_transformer_blocks."]
        guard blocks.contains(where: path.hasPrefix) else { return false }
        return [".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0", ".ff.linear_in", ".ff.linear_out"]
            .contains(where: path.hasSuffix)
    }
}

extension NFKMLXFlux3 {

    /// The trainer's optimizer settings: AdamW (betas 0.9 and 0.999, epsilon 1e-8) at 1e-4 with weight decay
    /// 1e-4, the gradient norm clipped to 1, and a constant rate.
    ///
    /// Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-4
    public static let referenceWeightDecay: Float = 1e-4
    public static let referenceGradientNorm: Float = 1

    /// Builds the base release's transformer from its directory, ready to fine-tune. `quantizationBits` packs
    /// every linear layer after the load, so the adapters train over the packed weights (QLoRA); the release
    /// loads at its stored bfloat16 first, 11.1 GB.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for the distilled release, whose flow map the trainer
    ///   does not train.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, quantizationBits: Int? = nil,
                               quantizationGroupSize: Int = 64) throws -> NFKMLXFlux3TransformerNet {
        let directory = directoryURL.appendingPathComponent("transformer")
        let configuration = try NFKMLXFlux3TransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        guard !configuration.flowMap else {
            throw NFKMLXError.unsupportedConfiguration(
                "the trainer fine-tunes the base release; the distilled release's flow map takes no LoRA recipe")
        }
        let net = NFKMLXFlux3TransformerNet(configuration)
        try NFKMLXFlux3TransformerNet.loadWeights(into: net, from: directory, precision: .checkpoint)
        if let quantizationBits {
            try NFKMLXQuantization.quantize(module: net, bits: quantizationBits, groupSize: quantizationGroupSize)
            eval(net)
            NFKMLXGPU.clearCache()
        }
        return net
    }

    /// Fine-tunes the FLUX 3 Image Klein base transformer on a consumer's own images, returning the loss from
    /// each step.
    ///
    /// The customization path is four calls: ``trainingExample(image:prompt:)`` for each image,
    /// ``network(directoryURL:quantizationBits:quantizationGroupSize:)`` to build, this to train, and
    /// ``saveAdapters(of:to:)`` to write the adapters the backend factories load (`adapterURLs:`).
    ///
    /// - Parameters:
    ///   - net: the base transformer to train.
    ///   - examples: one batch per step; every example in a batch holds the same latent grid and text length.
    ///   - trainable: the trainer's LoRA (rank 4, alpha 4). Adapters persist on `net`.
    ///   - optimizer: nil uses torch's AdamW at `learningRate` and `weightDecay`.
    ///   - learningRate: the reference optimizer's learning rate, the trainer's 1e-4 by default.
    ///   - weightDecay: the reference optimizer's decoupled weight decay, the trainer's 1e-4 by default.
    ///   - steps: how many updates to run.
    ///   - seed: seeds the draws, the noise, and the adapters' initialization.
    ///   - clipGradientNorm: the trainer clips the global norm to 1.
    ///   - recomputesBlocksInBackward: recomputes each block's activations in the backward pass (the trainer's
    ///     `--gradient_checkpointing`); on by default, so a step holds one block's activations at a time.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - learningRateSchedule: nil runs the trainer's constant rate with the reference optimizer.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// The trainer runs under mixed-precision autocast; this runs in the type the weights load at. A step is
    /// multi-second; call it off the render thread.
    ///
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXFlux3TransformerNet,
        examples: (Int) -> [NFKMLXFlux3TrainingExample],
        trainable: NFKMLXFlux3Trainable = .reference,
        optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate,
        weightDecay: Float = referenceWeightDecay,
        steps: Int,
        seed: UInt64 = 0,
        clipGradientNorm: Float? = referenceGradientNorm,
        recomputesBlocksInBackward: Bool = true,
        accumulationSteps: Int = 1,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        guard !net.config.flowMap else {
            throw NFKMLXError.unsupportedConfiguration("the trainer fine-tunes the base release's transformer")
        }
        var key = MLXRandom.key(seed)
        var grid = (height: 0, width: 0)
        let recomputed = net.recomputesBlocksInBackward
        net.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { net.recomputesBlocksInBackward = recomputed }
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: {
                    switch trainable {
                    case .lora(let rank, let alpha):
                        try NFKMLXLoRA.apply(to: net, rank: rank, alpha: alpha) { path, _ in
                            NFKMLXFlux3Trainable.targets(path)
                        }
                        initializeGaussian(net, rank: rank, key: MLXRandom.key(seed &+ 1))
                    }
                },
                optimizer: optimizer,
                reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay) },
                referenceSchedule: { .constant },
                steps: steps,
                arrays: { step in
                    let batch = examples(step)
                    guard let first = batch.first else { return [] }
                    grid = (first.height, first.width)
                    let latents = MLX.stacked(batch.map(\.latents))
                    let keys = MLXRandom.split(key: key, into: 3)
                    key = keys[0]
                    let sigma = NFKMLXFlux3Objective.sigmas(
                        uniform: MLXRandom.uniform(low: 0, high: 1, [batch.count], key: keys[1]))
                    return [latents, MLX.stacked(batch.map(\.text)), sigma, MLXRandom.normal(latents.shape, key: keys[2])]
                },
                loss: { net, arrays in
                    NFKMLXFlux3Objective.loss(net, latents: arrays[0], text: arrays[1], sigma: arrays[2], noise: arrays[3],
                                              height: grid.height, width: grid.width)
                },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
        }
    }

    /// peft's `init_lora_weights="gaussian"`: every adapter's down projection drawn from a normal of deviation
    /// 1/rank, its up projection zero.
    static func initializeGaussian(_ net: Module, rank: Int, key: MLXArray) {
        var next = key
        var parameters = [(String, MLXArray)]()
        for (path, layer) in net.leafModules().flattened() {
            guard let adapter = layer as? NFKMLXLoRAAdapter else { continue }
            let keys = MLXRandom.split(key: next, into: 2)
            next = keys[0]
            parameters.append(("\(path).lora_a", MLXRandom.normal(adapter.loraA.shape, key: keys[1]) * (1 / Float(rank))))
            parameters.append(("\(path).lora_b", MLXArray.zeros(adapter.loraB.shape)))
        }
        net.update(parameters: ModuleParameters.unflattened(parameters))
    }

    /// Encodes one image as the trainer's preprocessing does: the autoencoder's latent mode, patchified and
    /// whitened by the batch-norm statistics, and the prompt through the text encoder.
    ///
    /// - Parameters:
    ///   - image: `[1, 16h, 16w, 3]` in `[0, 1]`, already cut and sized as the trainer's bucketing leaves it.
    ///   - prompt: the image's caption.
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a size that is not a multiple of 16.
    ///
    /// Introduced in InferKit 0.4.0.
    public func trainingExample(image: MLXArray, prompt: String) throws -> NFKMLXFlux3TrainingExample {
        let (height, width) = (image.dim(1), image.dim(2))
        guard height % 16 == 0, width % 16 == 0, height > 0, width > 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a training image is a multiple of 16 pixels on each side, not \(width)×\(height)")
        }
        let text = try encode(prompt: prompt)
        let latents = try encodedLatents(image * 2 - 1)
        return NFKMLXFlux3TrainingExample(latents: latents[0], text: text[0], height: height / 16, width: width / 16)
    }

    /// Writes `net`'s adapters to `url` in diffusers' layout (`transformer.<path>.lora_A.weight` and
    /// `lora_B.weight`, the rank and alpha under `lora_adapter_metadata`), which the trainer saves and the
    /// backend factories load.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXFlux3TransformerNet, to url: URL) throws {
        var arrays = [String: MLXArray]()
        var rank = 0, alpha: Float = 0
        for (path, layer) in net.leafModules().flattened() {
            guard let adapter = layer as? NFKMLXLoRAAdapter else { continue }
            // Module `[in, rank]` and `[rank, out]` are peft's `lora_A [rank, in]` and `lora_B [out, rank]`.
            let down = adapter.loraA.transposed(1, 0), up = adapter.loraB.transposed(1, 0)
            rank = down.dim(0)
            alpha = adapter.scale * Float(rank)
            arrays["transformer.\(path).lora_A.weight"] = down
            arrays["transformer.\(path).lora_B.weight"] = up
        }
        guard !arrays.isEmpty else {
            throw NFKMLXError.loRANotApplicable("the transformer holds no adapter to save")
        }
        // diffusers writes the component's LoraConfig with each key under the component's prefix.
        let configuration: [String: Any] = ["transformer.r": rank, "transformer.lora_alpha": alpha,
                                            "transformer.init_lora_weights": "gaussian"]
        let metadata = String(decoding: try JSONSerialization.data(withJSONObject: configuration, options: [.sortedKeys]),
                              as: UTF8.self)
        try MLX.save(arrays: arrays, metadata: ["lora_adapter_metadata": metadata, "format": "pt"], url: url)
    }
}
