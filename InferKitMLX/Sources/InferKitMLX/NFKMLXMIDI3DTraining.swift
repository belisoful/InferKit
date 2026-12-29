//
//  NFKMLXMIDI3DTraining.swift
//  InferKitMLX
//
//  MIDI-3D customization: the rectified-flow objective over a scene's objects, which share the transformer's
//  scene attention, the transformer's LoRA recipe, the data path from a scene's meshes to the latents the
//  transformer learns to produce, and the Objective-C entry that runs the whole path from meshes, a
//  photograph, and its segmentation.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// One training scene: each object's latent and the conditions of its view of the scene. Introduced in
/// InferKit 0.4.0.
public struct NFKMLXMIDI3DTrainingScene {
    /// `[objects, tokens, latentChannels]`, each from ``NFKMLXTripoSGSurfaceEncoder/latent(of:draw:seed:)`` over
    /// the object's surface in the scene's frame.
    public let latents: MLXArray
    /// CLIP's and DINOv2's conditions of the objects, in the latents' order, from
    /// ``NFKMLXMIDI3DPipeline/condition(rgb:labels:width:height:padsImage:)``.
    public let condition: NFKMLXMIDI3DCondition

    public init(latents: MLXArray, condition: NFKMLXMIDI3DCondition) {
        self.latents = latents
        self.condition = condition
    }
}

/// MIDI-3D's fine-tuning recipe, its network builders, and its data path. Introduced in InferKit 0.4.0.
///
/// @discussion MIDI-3D's `training_step` is unpublished. The objective is ``NFKMLXTripoSGObjective``'s, the
/// composition InferKit assembles from MIDI-3D's own training pieces, over a batch of one scene:
/// - each object draws its own noise level and noise;
/// - every object's conditions are replaced together by zeros with probability 0.1 (`image_drop_prob`), the
///   whole-scene zero condition the pipeline's guidance pairs with;
/// - the batch's objects share the scene attention of blocks 8 to 12; where `instancesPerStep` is set, a scene
///   with fewer objects is padded with objects of the same scene drawn with replacement, which attend alone,
///   and a scene with more keeps a random subset of that many, as MIDI-3D's data module and attention
///   processor train (`padding`, `num_instances_per_batch`);
/// - the loss averages each object's mean squared velocity error over the batch.
public enum NFKMLXMIDI3DTraining {
    /// MIDI-3D's optimizer, gradient bound, and surface sample, which are TripoSG's.
    public static let referenceLearningRate = NFKMLXTripoSGTraining.referenceLearningRate
    public static let referenceWeightDecay = NFKMLXTripoSGTraining.referenceWeightDecay
    public static let referenceGradientNorm = NFKMLXTripoSGTraining.referenceGradientNorm
    public static let referenceSurfacePoints = NFKMLXTripoSGTraining.referenceSurfacePoints

    // MARK: Networks

    /// The transformer of a release directory, with its scene attention, ready to fine-tune, at `precision`.
    /// `quantizationBits` packs its linear layers as they are read, and the adapters train over the packed
    /// weights (QLoRA).
    public static func network(directoryURL: URL, precision: NFKMLXTripoSGPrecision = .float32, quantizationBits: Int? = nil,
                               quantizationGroupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize) throws
        -> NFKMLXTripoSGTransformer {
        let release = try NFKMLXMIDI3DRelease(directoryURL: directoryURL)
        let net = NFKMLXTripoSGTransformer(release.configuration)
        try NFKMLXTripoSGPipeline.loadTransformer(into: net, from: release.component("transformer"), dtype: precision.dtype,
                                                  streamed: [], bits: quantizationBits, groupSize: quantizationGroupSize)
        return net
    }

    /// The autoencoder's encoder of a release directory (`vae/`), at float32.
    public static func surfaceEncoder(directoryURL: URL) throws -> NFKMLXTripoSGSurfaceEncoder {
        let release = try NFKMLXMIDI3DRelease(directoryURL: directoryURL)
        let encoder = NFKMLXTripoSGSurfaceEncoder(release.configuration)
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: release.component("vae"), precision: .float32,
                                                                 remap: { NFKMLXTripoSGPipeline.isEncoderKey($0) ? $0 : nil })
        try NFKMLXWeights.apply(arrays, to: encoder, verifyShapes: true)
        return encoder
    }

    // MARK: Batches

    /// The objects step `key` trains on: their indices into the scene, and how many of the first share the
    /// scene attention (the rest attend alone).
    static func batch(objects: Int, instancesPerStep: Int?, key: MLXArray) -> (indices: [Int], shared: Int) {
        guard let instancesPerStep, instancesPerStep != objects else {
            return (Array(0 ..< objects), objects)
        }
        if objects < instancesPerStep {
            let pad = MLXRandom.randInt(0 ..< objects, [instancesPerStep - objects], key: key).asArray(Int32.self).map(Int.init)
            return (Array(0 ..< objects) + pad, objects)
        }
        let order = argSort(MLXRandom.uniform(0 ..< 1, [objects], key: key)).asArray(Int32.self).map(Int.init)
        return (Array(order.prefix(instancesPerStep)), instancesPerStep)
    }

    /// The tensors step `step` trains on: the batch's latents, its noise, each object's timestep and the
    /// level read back from it, the two conditions (replaced together by zeros with probability
    /// ``NFKMLXTripoSGObjective/unconditionalProbability``), and the count of objects sharing the scene.
    static func draws(_ scene: NFKMLXMIDI3DTrainingScene, step: Int, seed: UInt64, instancesPerStep: Int?,
                      trainTimesteps: Int = 1000) -> [MLXArray] {
        let keys = MLXRandom.split(key: MLXRandom.key(seed &+ UInt64(step)), into: 4)
        let batch = batch(objects: scene.latents.dim(0), instancesPerStep: instancesPerStep, key: keys[3])
        let indices = MLXArray(batch.indices.map(Int32.init))
        let latents = scene.latents.take(indices, axis: 0)
        let drops = MLXRandom.uniform(0 ..< 1, [1], key: keys[0]).item(Float.self) < NFKMLXTripoSGObjective.unconditionalProbability
        let levels = NFKMLXTripoSGObjective.timesteps(levels: NFKMLXTripoSGObjective.sampleSigmas(batch.indices.count, key: keys[2]),
                                                      trainTimesteps: trainTimesteps)
        let contexts = [scene.condition.embedding, scene.condition.tokens].map { context -> MLXArray in
            let taken = context.take(indices, axis: 0)
            return drops ? MLXArray.zeros(like: taken) : taken
        }
        return [latents, MLXRandom.normal(latents.shape, key: keys[1]), levels.timesteps, levels.sigmas] + contexts
            + [MLXArray(Int32(batch.shared))]
    }

    /// The objective on one step's draws (``draws(_:step:seed:instancesPerStep:trainTimesteps:)``).
    static func loss(_ transformer: NFKMLXTripoSGTransformer, arrays: [MLXArray]) -> MLXArray {
        let (x0, noise, timesteps, sigmas) = (arrays[0], arrays[1], arrays[2], arrays[3])
        let shared = Int(arrays[6].item(Int32.self))
        var groups = [NFKMLXTripoSGInstanceGroup(count: shared, shared: true)]
        if x0.dim(0) > shared {
            groups.append(NFKMLXTripoSGInstanceGroup(count: x0.dim(0) - shared, shared: false))
        }
        let conditions = NFKTripoSGConditions(first: arrays[4], second: arrays[5], instanceGroups: groups)
        let prediction = transformer.forward(NFKMLXTripoSGObjective.noised(x0, noise: noise, sigma: sigmas), timestep: timesteps,
                                             conditions: conditions, observe: nil)
        return NFKMLXTripoSGObjective.loss(prediction: prediction, target: NFKMLXTripoSGObjective.target(x0, noise: noise))
    }

    // MARK: Fine-tuning

    /// Fine-tunes MIDI-3D's transformer on scenes, one per step (cycling), returning each step's loss.
    ///
    /// The customization path is five calls: ``NFKMLXMIDI3DPipeline/condition(rgb:labels:width:height:padsImage:)``
    /// for each scene's photograph, ``NFKMLXTripoSGTraining/surface(of:count:seed:)`` and
    /// ``NFKMLXTripoSGSurfaceEncoder/latent(of:draw:seed:)`` (from ``surfaceEncoder(directoryURL:)``) for its
    /// meshes, ``network(directoryURL:precision:quantizationBits:quantizationGroupSize:)`` to build, this to
    /// train, and ``NFKMLXTripoSGTraining/saveAdapters(of:to:baseModel:)`` to write the adapters, which
    /// `NFKMLXTripoSGLoadOptions.adapters` and the factory's `adapterURLs:strengths:` hold beside the released
    /// transformer.
    ///
    /// - Parameters:
    ///   - transformer: the transformer to train; LoRA adapters persist on it.
    ///   - scenes: the latents and conditions.
    ///   - trainable: LoRA at rank 16 on the attention projections by default.
    ///   - instancesPerStep: the objects a step trains on, padding or subsetting each scene to it; nil trains
    ///     on each scene's objects as they are.
    ///   - optimizer: nil uses torch's AdamW (bias-corrected) at `learningRate` and `weightDecay`, at a
    ///     constant rate.
    ///   - learningRate: the reference optimizer's rate, MIDI-3D's 5e-5 by default.
    ///   - weightDecay: the reference optimizer's decoupled weight decay, MIDI-3D's 0.01 by default.
    ///   - steps: how many updates.
    ///   - seed: seeds the levels, the noise, the condition dropout, the object draws, and the adapters'
    ///     initialization.
    ///   - clipGradientNorm: MIDI-3D clips the global norm to 1.
    ///   - recomputesBlocksInBackward: recomputes each transformer block's activations in the backward pass, on by
    ///     default; the transformer's own setting returns after the run.
    ///   - accumulationSteps: how many scenes each update averages.
    ///   - learningRateSchedule: nil runs the reference optimizer at a constant rate.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// - Throws: `NFKMLXError.nothingToTrain` without scenes, and `NFKMLXError.trainingDataMismatch` for a scene
    ///   whose latents or conditions the transformer does not read.
    ///
    /// @discussion A step runs the transformer over every object of the batch at once, so its activations grow
    /// with the object count; ``NFKMLXTripoSGTransformer/recomputesBlocksInBackward`` holds one block's at a time.
    @discardableResult
    public static func fineTune(
        _ transformer: NFKMLXTripoSGTransformer,
        scenes: [NFKMLXMIDI3DTrainingScene],
        trainable: NFKMLXTripoSGTrainable = .reference,
        instancesPerStep: Int? = nil,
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
        guard !scenes.isEmpty else { throw NFKMLXError.nothingToTrain("no training scenes") }
        try verify(scenes, instancesPerStep: instancesPerStep, for: transformer.configuration)
        return try fineTune(
            transformer, scene: { scenes[$0 % scenes.count] }, trainable: trainable, instancesPerStep: instancesPerStep,
            optimizer: optimizer, learningRate: learningRate, weightDecay: weightDecay, steps: steps, seed: seed,
            clipGradientNorm: clipGradientNorm, recomputesBlocksInBackward: recomputesBlocksInBackward,
            accumulationSteps: accumulationSteps, learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
            observer: observer)
    }

    /// The run over scenes read one at a time: `scene` answers the one that batch `step` trains on.
    @discardableResult
    static func fineTune(
        _ transformer: NFKMLXTripoSGTransformer, scene: @escaping (Int) throws -> NFKMLXMIDI3DTrainingScene,
        trainable: NFKMLXTripoSGTrainable, instancesPerStep: Int?, optimizer: Optimizer? = nil, learningRate: Float,
        weightDecay: Float, steps: Int, seed: UInt64, clipGradientNorm: Float?, recomputesBlocksInBackward: Bool,
        accumulationSteps: Int, learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint?,
        observer: NFKMLXTrainer.Observer?
    ) throws -> [Float] {
        let recomputed = transformer.recomputesBlocksInBackward
        transformer.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { transformer.recomputesBlocksInBackward = recomputed }
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                transformer, freezing: { try NFKMLXTripoSGTraining.freeze(transformer, trainable) }, optimizer: optimizer,
                reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay) },
                referenceSchedule: { .constant }, steps: steps,
                arrays: { step in draws(try scene(step), step: step, seed: seed, instancesPerStep: instancesPerStep) },
                loss: { net, arrays in loss(net, arrays: arrays) },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
        }
    }

    /// Refuses a scene the transformer does not read: latents of another shape, conditions of another width
    /// or object count, or a step size below one object.
    static func verify(_ scenes: [NFKMLXMIDI3DTrainingScene], instancesPerStep: Int?,
                       for configuration: NFKMLXTripoSGConfiguration) throws {
        if let instancesPerStep, instancesPerStep < 1 {
            throw NFKMLXError.trainingDataMismatch("a step trains on at least one object, not \(instancesPerStep)")
        }
        for (index, scene) in scenes.enumerated() {
            let latents = scene.latents, condition = scene.condition
            guard latents.ndim == 3, latents.dim(0) > 0, latents.dim(2) == configuration.latentChannels,
                  condition.objects == latents.dim(0), condition.tokens.dim(0) == latents.dim(0),
                  condition.embedding.dim(-1) == configuration.conditionWidth,
                  condition.tokens.dim(-1) == configuration.secondConditionWidth else {
                throw NFKMLXError.trainingDataMismatch(
                    "scene \(index) holds latents \(latents.shape), an embedding \(condition.embedding.shape), and tokens \(condition.tokens.shape); "
                    + "the transformer reads one latent of \(configuration.latentChannels) channels and conditions of widths "
                    + "\(configuration.conditionWidth) and \(configuration.secondConditionWidth ?? 0) an object")
            }
        }
    }
}

// MARK: - Objective-C

/// The settings of an Objective-C fine-tune (``NFKMLXMIDI3DFineTuning``). The defaults are MIDI-3D's optimizer
/// and data settings over LoRA at rank 16 on the attention projections. Introduced in InferKit 0.4.0.
@objc(NFKMLXMIDI3DFineTuneOptions)
public final class NFKMLXMIDI3DFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// The adapters' rank and alpha.
    @objc public var rank = 16
    @objc public var alpha: Float = 16
    /// Whether the feed-forward's two linears take adapters beside the attention projections.
    @objc public var adaptsFeedForward = false
    /// The objects a step trains on, padding or subsetting each scene to it; 0 trains on each scene's objects
    /// as they are.
    @objc public var instancesPerStep = 0
    /// AdamW's rate and decoupled weight decay, MIDI-3D's 5e-5 and 0.01.
    @objc public var learningRate = NFKMLXMIDI3DTraining.referenceLearningRate
    @objc public var weightDecay = NFKMLXMIDI3DTraining.referenceWeightDecay
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm = NFKMLXMIDI3DTraining.referenceGradientNorm
    /// Seeds the surface samples, the latents' draws, the batches, the levels, the noise, the condition
    /// dropout, and the adapters' initialization.
    @objc public var seed: UInt64 = 0
    /// Recomputes each transformer block in the backward pass, which holds one block's activations at a time.
    @objc public var recomputesBlocksInBackward = true
    /// The precision the frozen transformer loads at: float32 holds the reference's arithmetic.
    @objc public var precision: NFKMLXTripoSGPrecision = .float32
    /// Packs the frozen transformer's linear layers to 2, 3, 4, 5, 6, or 8 bits as they are read (QLoRA); 0
    /// keeps them at ``precision``.
    @objc public var quantizationBits = 0
    /// The surface points sampled per mesh.
    @objc public var surfacePoints = NFKMLXMIDI3DTraining.referenceSurfacePoints
    /// How each mesh's latent is read from the encoder's posterior.
    @objc public var latentDraw: NFKMLXTripoSGLatentDraw = .sample

    var trainable: NFKMLXTripoSGTrainable {
        adaptsFeedForward ? .attentionAndFeedForwardLoRA(rank: rank, alpha: alpha) : .attentionLoRA(rank: rank, alpha: alpha)
    }
}

/// MIDI-3D's fine-tune from Objective-C: scenes in (each a photograph, its segmentation, and one mesh an
/// object), an adapter file out, which
/// `+[NFKMLXMIDI3DFactory backendWithDirectoryURL:residency:adapterURLs:strengths:error:]` holds beside the
/// released transformer. Introduced in InferKit 0.4.0.
@objc(NFKMLXMIDI3DFineTuning)
public final class NFKMLXMIDI3DFineTuning: NSObject {

    /// Fine-tunes a release's transformer on scenes and writes the adapters to `adapterURL`, returning each
    /// step's loss.
    ///
    /// The stages run in turn, each released before the next loads: the conditions (CLIP and DINOv2), the
    /// latents (the autoencoder's encoder over each mesh's surface sample), then the transformer's training.
    ///
    /// - Parameters:
    ///   - directoryURL: the release (VAST-AI/MIDI-3D).
    ///   - images: each scene's photograph, any value `NFKInputImage` takes.
    ///   - segmentations: each scene's label map, any value `NFKInputMask` takes, read as the backend reads it.
    ///   - meshes: each scene's objects in ascending label order, in the scene's frame (glTF's).
    ///   - options: the run's settings.
    ///   - adapterURL: the `.safetensors` file the adapters are written to.
    ///
    /// Blocking and minutes long; run it off the main and render threads.
    @objc(fineTuneWithDirectoryURL:images:segmentations:meshes:options:adapterURL:error:)
    public static func fineTune(directoryURL: URL, images: [Any], segmentations: [Any], meshes: [[NFKMesh]],
                                options: NFKMLXMIDI3DFineTuneOptions, adapterURL: URL) throws -> [NSNumber] {
        guard !images.isEmpty, images.count == segmentations.count, images.count == meshes.count else {
            throw NFKMLXError.trainingDataMismatch(
                "a fine-tune reads one segmentation and one mesh list per image: \(images.count) images, \(segmentations.count) segmentations, \(meshes.count) mesh lists")
        }
        let conditions = try self.conditions(directoryURL: directoryURL, images: images, segmentations: segmentations)
        let latents = try self.latents(directoryURL: directoryURL, meshes: meshes, options: options)
        NFKMLXGPU.clearCache()
        let transformer = try NFKMLXMIDI3DTraining.network(directoryURL: directoryURL, precision: options.precision,
                                                           quantizationBits: options.quantizationBits > 0 ? options.quantizationBits : nil)
        let losses = try NFKMLXMIDI3DTraining.fineTune(
            transformer, scenes: zip(latents, conditions).map { NFKMLXMIDI3DTrainingScene(latents: $0, condition: $1) },
            trainable: options.trainable, instancesPerStep: options.instancesPerStep > 0 ? options.instancesPerStep : nil,
            learningRate: options.learningRate, weightDecay: options.weightDecay, steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward)
        try NFKMLXTripoSGTraining.saveAdapters(of: transformer, to: adapterURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// The scenes' conditions through a staged pipeline, which loads each encoder once for the set and
    /// releases it after.
    static func conditions(directoryURL: URL, images: [Any], segmentations: [Any]) throws -> [NFKMLXMIDI3DCondition] {
        let pipeline = try NFKMLXMIDI3DPipeline(release: NFKMLXMIDI3DRelease(directoryURL: directoryURL),
                                                options: NFKMLXTripoSGLoadOptions(residency: .staged),
                                                budget: NFKMLXTripoSGFineTuning.unplannedBudget)
        let prepared = try zip(images, segmentations).map { image, segmentation in
            let rgb = try NFKMLXImageBridge.rgbBytes(from: image, colorSpace: CGColorSpaceCreateDeviceRGB())
            let labels = try NFKMLXMIDI3DFactory.labels(from: segmentation)
            guard labels.width == rgb.width, labels.height == rgb.height else {
                throw NFKMLXError.trainingDataMismatch("a segmentation is \(labels.width) × \(labels.height) and its image \(rgb.width) × \(rgb.height)")
            }
            return (rgb: rgb, labels: labels.bytes)
        }
        return try pipeline.conditions(prepared.map { (rgb: $0.rgb.bytes, labels: $0.labels, width: $0.rgb.width, height: $0.rgb.height) })
    }

    /// The scenes' latents through the release's encoder, `[objects, tokens, latentChannels]` a scene, each
    /// mesh's surface sample and posterior draw seeded by the run's seed plus the mesh's running index.
    static func latents(directoryURL: URL, meshes: [[NFKMesh]], options: NFKMLXMIDI3DFineTuneOptions) throws -> [MLXArray] {
        let encoder = try NFKMLXMIDI3DTraining.surfaceEncoder(directoryURL: directoryURL)
        var index = 0
        return try meshes.map { objects in
            guard !objects.isEmpty else {
                throw NFKMLXError.trainingDataMismatch("a scene holds at least one mesh")
            }
            let latents = try objects.map { mesh -> MLXArray in
                let seed = options.seed &+ UInt64(index)
                index += 1
                let latent = encoder.latent(of: try NFKMLXTripoSGTraining.surface(of: mesh, count: options.surfacePoints, seed: seed),
                                            draw: options.latentDraw, seed: seed)
                eval(latent)
                return latent
            }
            let scene = concatenated(latents, axis: 0)
            eval(scene)
            return scene
        }
    }
}

// MARK: - Training conditions

extension NFKMLXMIDI3DPipeline {
    /// The conditions of several segmented photographs, in order, each encoder loading once for the set.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a segmentation that marks no object.
    ///
    /// Introduced in InferKit 0.4.0.
    public func conditions(_ scenes: [(rgb: [UInt8], labels: [UInt8], width: Int, height: Int)],
                           padsImage: Bool = false) throws -> [NFKMLXMIDI3DCondition] {
        let pixels = try scenes.map { scene -> (clip: MLXArray, dino: MLXArray) in
            let prepared = padsImage ? NFKMIDI3DPreparation.padded(rgb: scene.rgb, labels: scene.labels, width: scene.width, height: scene.height)
                : (rgb: scene.rgb, labels: scene.labels, width: scene.width, height: scene.height)
            let objects = NFKMIDI3DPreparation.objects(rgb: prepared.rgb, labels: prepared.labels, width: prepared.width,
                                                       height: prepared.height)
            guard !objects.isEmpty else {
                throw NFKMLXError.unsupportedConfiguration("a segmentation marks no object: MIDI-3D reads every nonzero label as one object")
            }
            return (concatenated(objects.map { NFKMIDI3DPreparation.clipPixels($0, width: prepared.width, height: prepared.height) }, axis: 0),
                    concatenated(objects.map {
                        NFKMIDI3DPreparation.dinoPixels($0, scene: prepared.rgb, width: prepared.width, height: prepared.height)
                    }, axis: 0))
        }
        let embeddings: [MLXArray] = try staging.with(imageEncoder) { encoder in
            pixels.map { scene in
                let out = encoder(scene.clip).expandedDimensions(axis: 1)
                eval(out)
                return out
            }
        }
        let tokens: [MLXArray] = try staging.with(dinov2) { encoder in
            let type = NFKReferenceRounding.parameterType(of: encoder.embeddings.patchEmbeddings.projection)
            return pixels.map { scene in
                let out = encoder(scene.dino.asType(type))
                eval(out)
                return out
            }
        }
        return zip(embeddings, tokens).map { NFKMLXMIDI3DCondition(embedding: $0, tokens: $1) }
    }
}
