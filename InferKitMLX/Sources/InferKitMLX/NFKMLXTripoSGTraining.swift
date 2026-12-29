//
//  NFKMLXTripoSGTraining.swift
//  InferKitMLX
//
//  TripoSG customization: the rectified-flow objective assembled from MIDI-3D's published training pieces,
//  the transformer's LoRA recipe, the data path from a mesh to the latent the transformer learns to produce
//  (area-weighted surface samples with face normals, farthest-point queries, the autoencoder's encoder), the
//  adapters' file a pipeline holds beside the released transformer, and the Objective-C entry that runs the
//  whole path from meshes and images.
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

// MARK: - Objective

/// TripoSG's training objective, assembled from the training pieces MIDI-3D publishes
/// (VAST-AI-Research/MIDI-3D at b6ec9f6, the only published training code for this transformer family).
/// Introduced in InferKit 0.4.0.
///
/// @discussion MIDI-3D's `training_step` is unpublished, so the composition is InferKit's; each piece is
/// MIDI-3D's own:
/// - the noise level σ = sigmoid(n) for a standard normal n (`compute_density_for_timestep_sampling` with
///   `logit_normal_dist`), the transformer reading t = 1000 · σ, and the noising reading σ back as t / 1000,
///   both in float32 (`_sigma_to_t`, `_t_to_sigma`);
/// - the noised latent x_σ = (1 − σ) x₀ + σ ε (`RectifiedFlowScheduler.scale_noise`);
/// - the target x₀ − ε, the velocity the scheduler's step `x + (σᵢ − σᵢ₊₁) · v` integrates toward σ = 0;
/// - the weight 1 (`compute_loss_weighting` with `logit_normal_dist`) on the squared error, averaged over each
///   sample's elements and then over the batch;
/// - the condition replaced by zeros with probability 0.1 (`image_drop_prob`), the zero condition the
///   pipeline's guidance pairs with.
///
/// `run_reference.py triposg_objective` scores the same tensors through MIDI-3D's functions.
public enum NFKMLXTripoSGObjective {

    /// The probability a step trains on the zero condition (`image_drop_prob`).
    public static let unconditionalProbability: Float = 0.1

    /// The noise levels σ = sigmoid(n) `[B]` of standard normal draws `normal` `[B]`.
    public static func sigmas(normal: MLXArray) -> MLXArray {
        sigmoid(normal.asType(.float32))
    }

    /// `count` noise levels drawn from `key`.
    public static func sampleSigmas(_ count: Int, key: MLXArray) -> MLXArray {
        sigmas(normal: MLXRandom.normal([count], key: key))
    }

    /// The timesteps `[B]` the transformer reads for drawn levels `u` `[B]`, and the levels `[B]` the noising
    /// reads back from them: t = u · trainTimesteps, then t / trainTimesteps, each rounded to float32 as the
    /// scheduler computes them.
    public static func timesteps(levels u: MLXArray, trainTimesteps: Int = 1000) -> (timesteps: MLXArray, sigmas: MLXArray) {
        let scale = Float(trainTimesteps)
        let t = u.asType(.float32).asArray(Float.self).map { $0 * scale }
        return (MLXArray(t), MLXArray(t.map { $0 / scale }))
    }

    /// The noised latents (1 − σ) x₀ + σ ε, σ `[B]` broadcast over every axis after the first.
    public static func noised(_ x0: MLXArray, noise: MLXArray, sigma: MLXArray) -> MLXArray {
        let shaped = sigma.asType(.float32).reshaped([sigma.dim(0)] + Array(repeating: 1, count: x0.ndim - 1))
        return (1 - shaped) * x0.asType(.float32) + shaped * noise.asType(.float32)
    }

    /// The velocity the transformer is trained to predict, x₀ − ε.
    public static func target(_ x0: MLXArray, noise: MLXArray) -> MLXArray {
        x0.asType(.float32) - noise.asType(.float32)
    }

    /// The squared error in float32, averaged over each sample's elements and then over the batch.
    public static func loss(prediction: MLXArray, target: MLXArray) -> MLXArray {
        let errors = square(prediction.asType(.float32) - target.asType(.float32))
        return mean(mean(errors.reshaped([errors.dim(0), -1]), axis: 1))
    }

    /// The objective on clean latents `x0` `[B, N, latentChannels]`, noise like them, timesteps `[B]` and the
    /// levels read back from them (``timesteps(levels:trainTimesteps:)``), and the conditions of the
    /// transformer's cross-attentions: the image's for the image release; the prompt's in `condition` and
    /// the image's in `secondCondition` for scribble.
    public static func loss(_ transformer: NFKMLXTripoSGTransformer, x0: MLXArray, noise: MLXArray, timesteps: MLXArray,
                            sigmas: MLXArray, condition: MLXArray, secondCondition: MLXArray? = nil) -> MLXArray {
        let prediction = transformer(noised(x0, noise: noise, sigma: sigmas), timestep: timesteps, condition: condition,
                                     secondCondition: secondCondition)
        return loss(prediction: prediction, target: target(x0, noise: noise))
    }
}

// MARK: - Recipe

/// What a TripoSG fine-tune trains. Introduced in InferKit 0.4.0.
///
/// @discussion MIDI-3D publishes no LoRA configuration for the transformer, so the targets follow the names
/// diffusers gives the attention projections, the set the objective's record trains through PEFT.
public enum NFKMLXTripoSGTrainable: Sendable, Equatable {
    /// Low-rank detours on `to_q`, `to_k`, `to_v`, and `to_out.0` of every attention (self-attention, the
    /// cross-attention, and scribble's second cross-attention); everything else frozen.
    case attentionLoRA(rank: Int, alpha: Float)
    /// The attention targets and the feed-forward's two linears, `ff.net.0.proj` and `ff.net.2`.
    case attentionAndFeedForwardLoRA(rank: Int, alpha: Float)
    /// Every weight of the transformer. At float32 the weights, their gradients, and AdamW's two moments hold
    /// 4 × 5.76 GB before any activation, past a 32 GB machine's working set: an offline run.
    case all

    /// LoRA at rank 16 on the attention projections.
    public static let reference = NFKMLXTripoSGTrainable.attentionLoRA(rank: 16, alpha: 16)

    /// Whether the layer at `path` takes a detour.
    func targets(_ path: String) -> Bool {
        guard path.hasPrefix("blocks.") else { return false }
        let last = path.split(separator: ".").last.map(String.init) ?? ""
        if ["to_q", "to_k", "to_v"].contains(last) || path.hasSuffix(".to_out.0") {
            return true
        }
        guard case .attentionAndFeedForwardLoRA = self else { return false }
        return path.hasSuffix(".ff.net.0.proj") || path.hasSuffix(".ff.net.2")
    }
}

/// One training example: an object's latent and the conditions of its image (and, for scribble, its prompt).
/// Introduced in InferKit 0.4.0.
public struct NFKMLXTripoSGTrainingExample {
    /// `[1, tokens, latentChannels]`, from ``NFKMLXTripoSGSurfaceEncoder/latent(of:draw:seed:)``.
    public let latent: MLXArray
    /// DINOv2's tokens of the image and, for scribble, CLIP's of the prompt, from
    /// ``NFKMLXTripoSGPipeline/trainingConditions(images:prompts:)``.
    public let condition: NFKMLXTripoSGCondition

    public init(latent: MLXArray, condition: NFKMLXTripoSGCondition) {
        self.latent = latent
        self.condition = condition
    }

    /// The transformer's first and second cross-attention contexts: the image alone for the image release;
    /// the prompt, then the image, for scribble.
    var contexts: [MLXArray] {
        condition.text.map { [$0, condition.image] } ?? [condition.image]
    }
}

/// TripoSG's fine-tuning recipe, its network builders, and its data path. Introduced in InferKit 0.4.0.
public enum NFKMLXTripoSGTraining {
    /// MIDI-3D's optimizer: AdamW at 5e-5 (betas 0.9 and 0.999, eps 1e-8) with decoupled weight decay 0.01,
    /// at a constant rate (`ConstantLR`, factor 1).
    public static let referenceLearningRate: Float = 5e-5
    public static let referenceWeightDecay: Float = 0.01
    /// MIDI-3D's `gradient_clip_val`: the global gradient norm clipped to 1.
    public static let referenceGradientNorm: Float = 1
    /// The surface points MIDI-3D's loader samples per object (`num_surface_samples_per_object`).
    public static let referenceSurfacePoints = 20480

    // MARK: Networks

    /// The transformer of a release directory (`transformer/`), ready to fine-tune, at `precision`.
    /// `quantizationBits` packs its linear layers as they are read, and the adapters train over the packed
    /// weights (QLoRA).
    public static func network(directoryURL: URL, precision: NFKMLXTripoSGPrecision = .float32, quantizationBits: Int? = nil,
                               quantizationGroupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize) throws
        -> NFKMLXTripoSGTransformer {
        let release = try NFKMLXTripoSGRelease(directoryURL: directoryURL)
        let net = NFKMLXTripoSGTransformer(release.configuration)
        try NFKMLXTripoSGPipeline.loadTransformer(into: net, from: release.component("transformer"), dtype: precision.dtype,
                                                  streamed: [], bits: quantizationBits, groupSize: quantizationGroupSize)
        return net
    }

    /// A transformer at `configuration` with the weights `NFKMLXWeights.save` wrote at `weightsURL` (a merged
    /// fine-tune), or random weights where `weightsURL` is nil.
    public static func network(weightsURL: URL?, configuration: NFKMLXTripoSGConfiguration) throws -> NFKMLXTripoSGTransformer {
        let net = NFKMLXTripoSGTransformer(configuration)
        if let weightsURL {
            try NFKMLXWeights.apply(try MLX.loadArrays(url: weightsURL).map { ($0.key, $0.value) }, to: net, verifyShapes: true)
        }
        return net
    }

    /// The autoencoder's encoder of a release directory (`vae/`), at float32.
    public static func surfaceEncoder(directoryURL: URL) throws -> NFKMLXTripoSGSurfaceEncoder {
        let release = try NFKMLXTripoSGRelease(directoryURL: directoryURL)
        let encoder = NFKMLXTripoSGSurfaceEncoder(release.configuration)
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: release.component("vae"), precision: .float32,
                                                                 remap: { NFKMLXTripoSGPipeline.isEncoderKey($0) ? $0 : nil })
        try NFKMLXWeights.apply(arrays, to: encoder, verifyShapes: true)
        return encoder
    }

    /// An encoder of random weights at `configuration`.
    public static func surfaceEncoder(configuration: NFKMLXTripoSGConfiguration) -> NFKMLXTripoSGSurfaceEncoder {
        NFKMLXTripoSGSurfaceEncoder(configuration)
    }

    // MARK: Fine-tuning

    /// Applies `trainable` to `transformer`: LoRA detours on the targets, everything else frozen, or every
    /// weight. A detour over a half-precision base returns the base's type, as PEFT casts an adapter's sum back.
    static func freeze(_ transformer: NFKMLXTripoSGTransformer, _ trainable: NFKMLXTripoSGTrainable) throws {
        switch trainable {
        case .all:
            guard !transformer.leafModules().flattened().contains(where: { $0.1 is QuantizedLinear }) else {
                throw NFKMLXError.unsupportedConfiguration("a packed transformer trains through LoRA; its packed weights do not train")
            }
            transformer.unfreeze()
        case .attentionLoRA(let rank, let alpha), .attentionAndFeedForwardLoRA(let rank, let alpha):
            try NFKMLXLoRA.apply(to: transformer, rank: rank, alpha: alpha) { path, _ in trainable.targets(path) }
            for (_, layer) in transformer.leafModules().flattened() {
                if let adapter = layer as? NFKMLXLoRALinear, adapter.weight.dtype != .float32 {
                    adapter.resultType = adapter.weight.dtype
                }
            }
        }
    }

    /// The tensors step `step` trains on: the example's latent, its noise, the timestep and the level read
    /// back from it, and the cross-attention contexts, which the step replaces together by zeros with probability
    /// ``NFKMLXTripoSGObjective/unconditionalProbability``.
    static func draws(_ example: NFKMLXTripoSGTrainingExample, step: Int, seed: UInt64, trainTimesteps: Int = 1000) -> [MLXArray] {
        let keys = MLXRandom.split(key: MLXRandom.key(seed &+ UInt64(step)), into: 3)
        let drops = MLXRandom.uniform(0 ..< 1, [1], key: keys[0]).item(Float.self) < NFKMLXTripoSGObjective.unconditionalProbability
        let levels = NFKMLXTripoSGObjective.timesteps(levels: NFKMLXTripoSGObjective.sampleSigmas(1, key: keys[2]),
                                                      trainTimesteps: trainTimesteps)
        let contexts = example.contexts.map { drops ? MLXArray.zeros(like: $0) : $0 }
        return [example.latent, MLXRandom.normal(example.latent.shape, key: keys[1]), levels.timesteps, levels.sigmas] + contexts
    }

    /// Fine-tunes TripoSG's transformer on objects, one per step (cycling), returning each step's loss.
    ///
    /// The customization path is five calls: ``NFKMLXTripoSGPipeline/trainingConditions(images:prompts:)`` for the
    /// images, ``surface(of:count:seed:)`` and ``NFKMLXTripoSGSurfaceEncoder/latent(of:draw:seed:)`` for the meshes,
    /// ``network(directoryURL:precision:quantizationBits:quantizationGroupSize:)`` to build, this to train, and
    /// ``saveAdapters(of:to:baseModel:)`` to write the adapters, which `NFKMLXTripoSGLoadOptions.adapters` and the
    /// factory's `adapterURLs:strengths:` hold beside the released transformer.
    ///
    /// - Parameters:
    ///   - transformer: the transformer to train; LoRA adapters persist on it.
    ///   - examples: the latents and conditions.
    ///   - trainable: LoRA at rank 16 on the attention projections by default.
    ///   - optimizer: nil uses torch's AdamW (bias-corrected) at `learningRate` and `weightDecay`, at a
    ///     constant rate.
    ///   - learningRate: the reference optimizer's rate, MIDI-3D's 5e-5 by default.
    ///   - weightDecay: the reference optimizer's decoupled weight decay, MIDI-3D's 0.01 by default.
    ///   - steps: how many updates.
    ///   - seed: seeds the levels, the noise, the condition dropout, and the adapters' initialization.
    ///   - clipGradientNorm: MIDI-3D clips the global norm to 1.
    ///   - recomputesBlocksInBackward: recomputes each transformer block's activations in the backward pass
    ///     (``NFKMLXTripoSGTransformer/recomputesBlocksInBackward``, MIDI-3D's `gradient_checkpointing`), on by
    ///     default; the transformer's own setting returns after the run. The loss and the gradients are the
    ///     plain backward's.
    ///   - accumulationSteps: how many examples each update averages.
    ///   - learningRateSchedule: nil runs the reference optimizer at a constant rate.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// - Throws: `NFKMLXError.nothingToTrain` without examples, and `NFKMLXError.trainingDataMismatch` for an
    ///   example whose latent or conditions the transformer does not read.
    ///
    /// @discussion MIDI-3D trains under bfloat16 autocast; this runs in the type the transformer loads at. A
    /// float32 base holds the reference's arithmetic; a bfloat16 base or an 8-bit one is the 16 GB tier's path. The
    /// self-attention over the 2,049 tokens and the cross-attention over the condition hold one block of 512
    /// queries' scores at a time in float32 (`NFKMLXBlockedAttention`). A step is seconds; call it off the
    /// render thread.
    @discardableResult
    public static func fineTune(
        _ transformer: NFKMLXTripoSGTransformer,
        examples: [NFKMLXTripoSGTrainingExample],
        trainable: NFKMLXTripoSGTrainable = .reference,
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
        guard !examples.isEmpty else { throw NFKMLXError.nothingToTrain("no training examples") }
        try verify(examples, for: transformer.configuration)
        return try fineTune(
            transformer, example: { examples[$0 % examples.count] }, trainable: trainable, optimizer: optimizer,
            learningRate: learningRate, weightDecay: weightDecay, steps: steps, seed: seed, clipGradientNorm: clipGradientNorm,
            recomputesBlocksInBackward: recomputesBlocksInBackward, accumulationSteps: accumulationSteps,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, observer: observer)
    }

    /// The run over examples read one at a time: `example` answers the one that batch `step` trains on.
    @discardableResult
    static func fineTune(
        _ transformer: NFKMLXTripoSGTransformer, example: @escaping (Int) throws -> NFKMLXTripoSGTrainingExample,
        trainable: NFKMLXTripoSGTrainable, optimizer: Optimizer? = nil, learningRate: Float, weightDecay: Float, steps: Int,
        seed: UInt64, clipGradientNorm: Float?, recomputesBlocksInBackward: Bool, accumulationSteps: Int,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint?,
        observer: NFKMLXTrainer.Observer?
    ) throws -> [Float] {
        let recomputed = transformer.recomputesBlocksInBackward
        transformer.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { transformer.recomputesBlocksInBackward = recomputed }
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                transformer, freezing: { try freeze(transformer, trainable) }, optimizer: optimizer,
                reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay) },
                referenceSchedule: { .constant }, steps: steps,
                arrays: { step in draws(try example(step), step: step, seed: seed) },
                loss: { net, arrays in
                    NFKMLXTripoSGObjective.loss(net, x0: arrays[0], noise: arrays[1], timesteps: arrays[2], sigmas: arrays[3],
                                                condition: arrays[4], secondCondition: arrays.count > 5 ? arrays[5] : nil)
                },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
        }
    }

    /// Refuses an example the transformer does not read: a latent of another channel count, a missing prompt
    /// for scribble, or a condition of another width.
    static func verify(_ examples: [NFKMLXTripoSGTrainingExample], for configuration: NFKMLXTripoSGConfiguration) throws {
        let widths = configuration.secondConditionWidth.map { [configuration.conditionWidth, $0] } ?? [configuration.conditionWidth]
        for (index, example) in examples.enumerated() {
            let contexts = example.contexts
            guard example.latent.ndim == 3, example.latent.dim(0) == 1, example.latent.dim(2) == configuration.latentChannels,
                  contexts.count == widths.count, zip(contexts, widths).allSatisfy({ $0.ndim == 3 && $0.dim(0) == 1 && $0.dim(2) == $1 }) else {
                throw NFKMLXError.trainingDataMismatch(
                    "example \(index) is not a [1, N, \(configuration.latentChannels)] latent with "
                    + (widths.count == 2 ? "a prompt's and an image's conditions" : "an image's condition")
                    + " of width \(widths.map(String.init).joined(separator: " and "))")
            }
        }
    }

    // MARK: Adapters

    /// Writes the transformer's adapters to `url` in diffusers' layout: `transformer.<module>.lora_A.weight`
    /// `[rank, inputs]` and `lora_B.weight` `[outputs, rank]`, with the rank, alpha, and target modules in the
    /// `lora_adapter_metadata` diffusers reads back. The base stays as the release ships it, so the file is the
    /// whole of the run; a run over a packed base writes the same file. `baseModel`, the repository of the base, is
    /// recorded under PEFT's `base_model_name_or_path`.
    public static func saveAdapters(of transformer: NFKMLXTripoSGTransformer, to url: URL, baseModel: String? = nil) throws {
        var arrays = [String: MLXArray]()
        var rank = 0, alpha: Float = 0
        var targets = Set<String>()
        for (path, layer) in transformer.leafModules().flattened() {
            guard let adapter = layer as? NFKMLXLoRAAdapter else { continue }
            let down = adapter.loraA.transposed(1, 0), up = adapter.loraB.transposed(1, 0)
            rank = down.dim(0)
            alpha = adapter.scale * Float(rank)
            arrays["transformer.\(path).lora_A.weight"] = down
            arrays["transformer.\(path).lora_B.weight"] = up
            targets.insert(Self.targetName(path))
        }
        guard !arrays.isEmpty else {
            throw NFKMLXError.loRANotApplicable("the transformer holds no adapter to save")
        }
        var configuration: [String: Any] = ["transformer.r": rank, "transformer.lora_alpha": alpha,
                                            "transformer.target_modules": targets.sorted()]
        configuration["transformer.base_model_name_or_path"] = baseModel
        let text = String(decoding: try JSONSerialization.data(withJSONObject: configuration, options: [.sortedKeys]), as: UTF8.self)
        try MLX.save(arrays: arrays, metadata: ["format": "pt", "lora_adapter_metadata": text], url: url)
    }

    /// The PEFT target-module name of an adapted layer's path.
    static func targetName(_ path: String) -> String {
        for suffix in ["to_out.0", "ff.net.0.proj", "ff.net.2"] where path.hasSuffix("." + suffix) {
            return suffix
        }
        return path.split(separator: ".").last.map(String.init) ?? path
    }

    // MARK: Data

    /// A surface sample `[1, count, 6]` of `mesh` (positions, then unit face normals) in the mesh's own
    /// coordinates, as MIDI-3D's loader samples a mesh (`trimesh.sample.sample_surface` with face normals).
    ///
    /// @discussion Each point picks a triangle with probability proportional to its area, then a uniform
    /// point on it: a + u (b − a) + v (c − a) for uniform u and v, reflected to 1 − u and 1 − v where u + v
    /// exceeds 1. The normal is the triangle's, (b − a) × (c − a) normalized, so a counter-clockwise triangle's
    /// normal points out. The latent is read in the decoder's frame (glTF's: y up, inside the ±1 cube the
    /// extraction reads), which is where a mesh the pipeline generates already lies; a consumer's mesh is
    /// placed there first.
    ///
    /// - Throws: `NFKMLXError.trainingDataMismatch` for a mesh without a triangle of positive area.
    public static func surface(of mesh: NFKMesh, count: Int = referenceSurfacePoints, seed: UInt64 = 0) throws -> MLXArray {
        typealias Point = SIMD3<Double>
        func point(_ index: UInt32) -> Point {
            let p = mesh.position(at: UInt(index))
            return Point(Double(p.x), Double(p.y), Double(p.z))
        }
        func cross(_ a: Point, _ b: Point) -> Point {
            Point(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
        }
        var triangles = [(origin: Point, first: Point, second: Point, normal: Point)]()
        var cumulative = [Double]()
        var total = 0.0
        for face in 0 ..< mesh.faceCount {
            let triangle = mesh.face(at: face)
            let a = point(triangle.a), b = point(triangle.b), c = point(triangle.c)
            let product = cross(b - a, c - a)
            let length = (product * product).sum().squareRoot()
            total += length / 2
            triangles.append((a, b - a, c - a, length > 0 ? product / length : Point(0, 0, 0)))
            cumulative.append(total)
        }
        guard count > 0, total > 0 else {
            throw NFKMLXError.trainingDataMismatch("a surface sample needs a positive count and a mesh with a triangle of positive area")
        }
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 2)
        let picks = MLXRandom.uniform(0 ..< 1, [count], key: keys[0]).asArray(Float.self)
        let lengths = MLXRandom.uniform(0 ..< 1, [count, 2], key: keys[1]).asArray(Float.self)
        var rows = [Float]()
        rows.reserveCapacity(count * 6)
        for index in 0 ..< count {
            // The first triangle whose cumulative area exceeds the draw, so a triangle of zero area is never picked.
            let value = Double(picks[index]) * total
            var low = 0, high = cumulative.count - 1
            while low < high {
                let middle = (low + high) / 2
                if cumulative[middle] > value {
                    high = middle
                } else {
                    low = middle + 1
                }
            }
            var u = Double(lengths[2 * index]), v = Double(lengths[2 * index + 1])
            if u + v > 1 {
                (u, v) = (1 - u, 1 - v)
            }
            let triangle = triangles[low]
            let position = triangle.origin + u * triangle.first + v * triangle.second
            rows += [position.x, position.y, position.z, triangle.normal.x, triangle.normal.y, triangle.normal.z].map { Float($0) }
        }
        return MLXArray(rows).reshaped([1, count, 6])
    }
}

// MARK: - Surface encoder

/// How a latent is read from the encoder's posterior. Introduced in InferKit 0.4.0.
@objc(NFKMLXTripoSGLatentDraw)
public enum NFKMLXTripoSGLatentDraw: Int, Sendable {
    /// The mean plus the deviation times a standard normal draw, as the release's `inference_vae.py` encodes.
    case sample
    /// The posterior's mean.
    case mean
}

/// The encoding half of TripoSG's autoencoder: a surface's points with their normals to the posterior over the
/// latent set the transformer generates. Build one with ``NFKMLXTripoSGTraining/surfaceEncoder(directoryURL:)``.
/// The release's training keeps it frozen (`vae.requires_grad_(False)`). Introduced in InferKit 0.4.0.
///
/// @discussion The encoding follows the release's `_sample_features` and `_encode`:
/// 1. `4 · tokens` candidate points drawn from the surface's N, without replacement where N holds that many
///    and with replacement otherwise;
/// 2. farthest-point sampling keeps `tokens` of them (`torch_cluster.fps` at ratio 1/4), starting from the
///    first candidate, which is itself a uniform draw, so the release's random start in training mode draws
///    from the same distribution;
/// 3. the kept points query every surface point through the encoder's cross-attention, then refine
///    themselves; the `quant` projection gives the posterior's mean and log-variance.
///
/// The cross-attention runs over blocks of queries, so a block's scores over every surface point stay near
/// 256 MB whatever N is; each query's result is the same as in one pass.
public final class NFKMLXTripoSGSurfaceEncoder: Module {
    @ModuleInfo(key: "encoder") var encoder: NFKMLXTripoSGEncoder
    @ModuleInfo(key: "quant") var quant: Linear

    public let configuration: NFKMLXTripoSGConfiguration

    init(_ configuration: NFKMLXTripoSGConfiguration) {
        self.configuration = configuration
        _encoder.wrappedValue = NFKMLXTripoSGEncoder(configuration)
        _quant.wrappedValue = NFKTrainingLinear(configuration.encoderWidth, 2 * configuration.latentChannels)
    }

    /// The bytes of float32 scores a block of the cross-attention's queries holds at most.
    static let scoreBlockBytes = 1 << 28

    /// The latent `[1, tokens, latentChannels]` of a surface sample `[1, N, 6]` (positions, then normals, from
    /// ``NFKMLXTripoSGTraining/surface(of:count:seed:)``), its candidate points and posterior draw seeded by
    /// `seed`.
    public func latent(of surface: MLXArray, draw: NFKMLXTripoSGLatentDraw = .sample, seed: UInt64 = 0) -> MLXArray {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 2)
        let moments = self.moments(points: surface, queries: queries(of: surface, key: keys[0]))
        switch draw {
        case .mean:
            return moments[.ellipsis, 0 ..< configuration.latentChannels].asType(.float32)
        case .sample:
            let noise = MLXRandom.normal([moments.dim(0), moments.dim(1), configuration.latentChannels], key: keys[1])
            return NFKMLXTripoSGAutoencoder.sample(moments: moments, noise: noise)
        }
    }

    /// The surface indices of the encoder's queries: `4 · tokens` candidates drawn from `key`, then the
    /// farthest-point selection of `tokens` of them.
    func queries(of surface: MLXArray, key: MLXArray) -> [Int] {
        let count = surface.dim(1), candidates = 4 * configuration.tokens
        let chosen: [Int]
        if candidates > count {
            chosen = MLXRandom.randInt(Int32(0) ..< Int32(count), [candidates], key: key).asArray(Int32.self).map(Int.init)
        } else {
            chosen = argSort(MLXRandom.uniform(0 ..< 1, [count], key: key))[..<candidates].asType(.int32).asArray(Int32.self).map(Int.init)
        }
        let positions = surface[0, MLXArray(chosen.map(Int32.init))][0..., 0 ..< 3].asType(.float32).asArray(Float.self)
        return NFKTripoSGFarthestPoints.sample(positions, count: configuration.tokens).map { chosen[$0] }
    }

    /// The posterior's moments `[1, tokens, 2 · latentChannels]` (mean, then log-variance) of surface points
    /// `[1, N, 6]`, queried at `queries` (indices into N).
    func moments(points: MLXArray, queries: [Int], scoreBytes: Int = scoreBlockBytes) -> MLXArray {
        func embedded(_ rows: MLXArray) -> MLXArray {
            concatenated([NFKTripoSGFrequencyEmbedding.embed(rows[.ellipsis, 0 ..< 3], frequencies: configuration.frequencies),
                          rows[.ellipsis, 3...].asType(.float32)], axis: -1)
        }
        guard let first = encoder.blocks.first, let cross = first.attn2 else {
            preconditionFailure("the encoder opens with a cross-attention block")
        }
        let context = cross.contextKeysValues(encoder.projIn(embedded(points)))
        eval(context.keys, context.values)
        let h = encoder.projIn(embedded(points[0..., MLXArray(queries.map { Int32($0) })]))
        let rows = max(1, scoreBytes / max(1, cross.heads * points.dim(1) * 4))
        var parts = [MLXArray]()
        for start in stride(from: 0, to: queries.count, by: rows) {
            let part = first(h[0..., start ..< min(start + rows, queries.count)], keys: context.keys, values: context.values)
            eval(part)
            parts.append(part)
        }
        var refined = parts.count == 1 ? parts[0] : concatenated(parts, axis: 1)
        for block in encoder.blocks.dropFirst() {
            refined = block(refined)
        }
        return quant(encoder.normOut(refined))
    }
}

// MARK: - Recomputed blocks

extension NFKTripoSGBlock {
    /// The block with its activations recomputed from its input and its skip in the backward pass
    /// (``NFKMLXCustomFunction/recomputed(_:_:)``). The conditions enter as constants: no gradient reaches them.
    func recomputed(_ x: MLXArray, conditions: NFKTripoSGConditions, skip: MLXArray?) -> MLXArray {
        let block = NFKMLXCustomFunction.recomputed(self) { arrays in
            [self(arrays[0], conditions: conditions, skip: arrays.count > 1 ? arrays[1] : nil)]
        }
        return block(skip.map { [x, $0] } ?? [x])[0]
    }
}

// MARK: - Held adapters

/// A LoRA adapter file in diffusers' layout and the strength a pipeline holds it at. Introduced in InferKit 0.4.0.
public struct NFKMLXTripoSGAdapter: Sendable, Equatable {
    public var url: URL
    public var strength: Float

    public init(url: URL, strength: Float = 1) {
        self.url = url
        self.strength = strength
    }
}

extension NFKMLXDiTAdapters {
    /// The refusal of adapters on a TripoSG transformer whose blocks stream.
    static let tripoSGStreamRefusal = "TripoSG holds adapters beside layers held in memory; load it with a residency that holds every block"

    /// Holds adapters beside TripoSG's transformer, named as diffusers names it (the layout
    /// ``NFKMLXTripoSGTraining/saveAdapters(of:to:baseModel:)`` writes). A transformer that reads blocks from the release on
    /// each pass is refused: a held detour wraps the layer the stream writes weights into.
    @discardableResult
    static func hold(_ adapters: [NFKMLXTripoSGAdapter], in transformer: NFKMLXTripoSGTransformer) throws -> [Float] {
        guard !adapters.isEmpty else { return [] }
        guard transformer.layerStream == nil else {
            throw NFKMLXError.unsupportedConfiguration(tripoSGStreamRefusal)
        }
        return try hold(adapters.map { (url: $0.url, strength: $0.strength) }, in: transformer,
                        layout: NFKMLXDiTAdapterLayout(family: "TripoSG"))
    }
}

// MARK: - Training conditions

extension NFKMLXTripoSGPipeline {
    /// The conditions of several training images (straight RGBA8 pixels), prepared as the release prepares an
    /// image, and for scribble of their prompts, in order. Each network loads once for the whole set.
    ///
    /// - Throws: `NFKMLXError.trainingDataMismatch` when scribble's prompts are missing or their count differs.
    ///
    /// Introduced in InferKit 0.4.0.
    public func trainingConditions(images: [(rgba: [UInt8], width: Int, height: Int)],
                                   prompts: [String]? = nil) throws -> [NFKMLXTripoSGCondition] {
        if variant == .scribble {
            guard let prompts, prompts.count == images.count else {
                throw NFKMLXError.trainingDataMismatch("TripoSG-scribble trains on one prompt per image")
            }
        }
        let prepared: [(pixels: [UInt8], width: Int, height: Int)]
        if variant == .base, let birefnet {
            prepared = try staging.use(birefnet) { model in
                try images.map { image in
                    try NFKTripoSGImagePreparation.prepare(rgba: image.rgba, width: image.width, height: image.height) {
                        NFKTripoSGImagePreparation.birefnetProbability(resized: $0, model: model)
                    }
                }
            }
        } else {
            prepared = try images.map { try preparedImage(rgba: $0.rgba, width: $0.width, height: $0.height) }
        }
        let pixels = prepared.map { NFKTripoSGImagePreparation.dinoPixels(rgb: $0.pixels, width: $0.width, height: $0.height) }
        let conditions: [MLXArray] = try staging.with(dinov2) { model in pixels.map { model($0) } }
        var texts = [MLXArray?](repeating: nil, count: images.count)
        if variant == .scribble, let prompts, let textEncoder, let tokenizer {
            let encoded: [MLXArray] = try staging.with(textEncoder) { net in
                prompts.map { net.encode(tokenizer.tokens(for: $0, contextLength: Self.promptLength)).hidden }
            }
            texts = encoded.map { $0 }
        }
        return zip(conditions, texts).map { NFKMLXTripoSGCondition(image: $0, text: $1) }
    }
}

// MARK: - Objective-C

/// The settings of an Objective-C fine-tune (``NFKMLXTripoSGFineTuning``). The defaults are MIDI-3D's optimizer
/// and data settings over LoRA at rank 16 on the attention projections. Introduced in InferKit 0.4.0.
@objc(NFKMLXTripoSGFineTuneOptions)
public final class NFKMLXTripoSGFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// The adapters' rank and alpha.
    @objc public var rank = 16
    @objc public var alpha: Float = 16
    /// Whether the feed-forward's two linears take adapters beside the attention projections.
    @objc public var adaptsFeedForward = false
    /// AdamW's rate and decoupled weight decay, MIDI-3D's 5e-5 and 0.01.
    @objc public var learningRate = NFKMLXTripoSGTraining.referenceLearningRate
    @objc public var weightDecay = NFKMLXTripoSGTraining.referenceWeightDecay
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm = NFKMLXTripoSGTraining.referenceGradientNorm
    /// Seeds the surface samples, the latents' draws, the levels, the noise, the condition dropout, and the
    /// adapters' initialization.
    @objc public var seed: UInt64 = 0
    /// Recomputes each transformer block in the backward pass, which holds one block's activations at a time.
    @objc public var recomputesBlocksInBackward = true
    /// The precision the frozen transformer loads at: float32 holds the reference's arithmetic; bfloat16 is the
    /// 16 GB tier's path.
    @objc public var precision: NFKMLXTripoSGPrecision = .float32
    /// Packs the frozen transformer's linear layers to 2, 3, 4, 5, 6, or 8 bits as they are read (QLoRA); 0
    /// keeps them at ``precision``. 8 is the 16 GB tier's other path.
    @objc public var quantizationBits = 0
    /// The surface points sampled per mesh.
    @objc public var surfacePoints = NFKMLXTripoSGTraining.referenceSurfacePoints
    /// How each mesh's latent is read from the encoder's posterior.
    @objc public var latentDraw: NFKMLXTripoSGLatentDraw = .sample

    var trainable: NFKMLXTripoSGTrainable {
        adaptsFeedForward ? .attentionAndFeedForwardLoRA(rank: rank, alpha: alpha) : .attentionLoRA(rank: rank, alpha: alpha)
    }
}

/// TripoSG's fine-tune from Objective-C: meshes and their images in, an adapter file out, which
/// `+[NFKMLXTripoSGFactory backendWithVariant:directoryURL:birefnetWeightsURL:residency:adapterURLs:strengths:error:]`
/// holds beside the released transformer. Introduced in InferKit 0.4.0.
@objc(NFKMLXTripoSGFineTuning)
public final class NFKMLXTripoSGFineTuning: NSObject {

    /// Fine-tunes a release's transformer on objects and writes the adapters to `adapterURL`, returning each
    /// step's loss.
    ///
    /// The stages run in turn, each released before the next loads: the conditions (BiRefNet where an image has
    /// no usable alpha, DINOv2, and CLIP for scribble), the latents (the autoencoder's encoder over each mesh's
    /// surface sample), then the transformer's training.
    ///
    /// - Parameters:
    ///   - directoryURL: the release (VAST-AI/TripoSG or VAST-AI/TripoSG-scribble).
    ///   - birefnetWeightsURL: BiRefNet's `model.safetensors`, which the image release reads for an image without
    ///     a usable alpha; nil refuses such an image.
    ///   - meshes: the objects, in the decoder's frame (glTF's, inside the ±1 cube).
    ///   - images: each object's image, a `CGImage`, `CVPixelBuffer`, or any value `NFKInputImage` takes.
    ///   - prompts: scribble's prompt for each object; nil for the image release.
    ///   - options: the run's settings.
    ///   - adapterURL: the `.safetensors` file the adapters are written to.
    ///
    /// Blocking and minutes long; run it off the main and render threads.
    @objc(fineTuneWithDirectoryURL:birefnetWeightsURL:meshes:images:prompts:options:adapterURL:error:)
    public static func fineTune(directoryURL: URL, birefnetWeightsURL: URL?, meshes: [NFKMesh], images: [Any], prompts: [String]?,
                                options: NFKMLXTripoSGFineTuneOptions, adapterURL: URL) throws -> [NSNumber] {
        guard !meshes.isEmpty, meshes.count == images.count else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune reads one image per mesh: \(meshes.count) meshes, \(images.count) images")
        }
        let conditions = try self.conditions(directoryURL: directoryURL, birefnetWeightsURL: birefnetWeightsURL, images: images,
                                             prompts: prompts)
        let latents = try self.latents(directoryURL: directoryURL, meshes: meshes, options: options)
        NFKMLXGPU.clearCache()
        let transformer = try NFKMLXTripoSGTraining.network(directoryURL: directoryURL, precision: options.precision,
                                                            quantizationBits: options.quantizationBits > 0 ? options.quantizationBits : nil)
        let losses = try NFKMLXTripoSGTraining.fineTune(
            transformer, examples: zip(latents, conditions).map { NFKMLXTripoSGTrainingExample(latent: $0, condition: $1) },
            trainable: options.trainable, learningRate: options.learningRate, weightDecay: options.weightDecay, steps: options.steps,
            seed: options.seed, clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward)
        try NFKMLXTripoSGTraining.saveAdapters(of: transformer, to: adapterURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// A budget past any machine's, so a pipeline built for its condition stages alone plans every stage as
    /// loadable; the transformer it never loads does not limit it.
    static let unplannedBudget = 1 << 50

    /// The images' conditions through a staged pipeline, which loads each network once for the set and
    /// releases it after.
    static func conditions(directoryURL: URL, birefnetWeightsURL: URL?, images: [Any],
                           prompts: [String]?) throws -> [NFKMLXTripoSGCondition] {
        let pipeline = try NFKMLXTripoSGPipeline(release: NFKMLXTripoSGRelease(directoryURL: directoryURL),
                                                 birefnetWeightsURL: birefnetWeightsURL,
                                                 options: NFKMLXTripoSGLoadOptions(residency: .staged), budget: unplannedBudget)
        let pixels = try images.map { try NFKMLXImageBridge.rgbaBytes(from: $0, colorSpace: CGColorSpaceCreateDeviceRGB()) }
        return try pipeline.trainingConditions(images: pixels.map { (rgba: $0.bytes, width: $0.width, height: $0.height) },
                                               prompts: prompts)
    }

    /// The meshes' latents through the release's encoder, each mesh's surface sample and posterior draw seeded
    /// by the run's seed plus the mesh's index.
    static func latents(directoryURL: URL, meshes: [NFKMesh], options: NFKMLXTripoSGFineTuneOptions) throws -> [MLXArray] {
        let encoder = try NFKMLXTripoSGTraining.surfaceEncoder(directoryURL: directoryURL)
        return try meshes.enumerated().map { index, mesh in
            let seed = options.seed &+ UInt64(index)
            let latent = encoder.latent(of: try NFKMLXTripoSGTraining.surface(of: mesh, count: options.surfacePoints, seed: seed),
                                        draw: options.latentDraw, seed: seed)
            eval(latent)
            return latent
        }
    }
}
