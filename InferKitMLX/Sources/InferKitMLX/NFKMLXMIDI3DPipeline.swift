//
//  NFKMLXMIDI3DPipeline.swift
//  InferKitMLX
//
//  MIDI-3D's pipeline: the objects of a segmented photograph, their conditions, one shared sampling of
//  every object's latents, and each object's surface.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN

/// The conditions of a scene's objects: CLIP's projected embedding of each object and DINOv2's tokens of
/// the object, the scene, and the mask. Introduced in InferKit 0.4.0.
public struct NFKMLXMIDI3DCondition {
    /// `[objects, 1, 768]`.
    public let embedding: MLXArray
    /// `[objects, 1 + 36 · 36, 1024]`.
    public let tokens: MLXArray

    public init(embedding: MLXArray, tokens: MLXArray) {
        self.embedding = embedding
        self.tokens = tokens
    }

    /// The scene's object count.
    public var objects: Int { embedding.dim(0) }
}

/// MIDI-3D from a release directory. Build one with ``init(directoryURL:options:)``; run it off the render
/// thread. Introduced in InferKit 0.4.0.
///
/// @discussion The stages are CLIP's image encoder, DINOv2, the transformer, and the autoencoder's decoder.
/// They run strictly in turn: the conditions are computed and their stages released before the transformer
/// loads, and the latents pass to the decoder after the transformer is released. Residency, precision,
/// packing, and held adapters behave as ``NFKMLXTripoSGPipeline``'s do. A scene of n objects samples one
/// batch of n latents (2n under guidance); the transformer's blocks 8 to 12 let each object attend to every
/// object of its scene copy.
public final class NFKMLXMIDI3DPipeline: @unchecked Sendable {
    public let configuration: NFKMLXTripoSGConfiguration
    /// The release's entry point: 50 steps at guidance 7.
    public let sampling: NFKMLXTripoSGSampling
    public let precision: NFKMLXTripoSGPrecision
    /// How many transformer blocks a pass reads from the release; 0 where every block is held.
    public private(set) var streamedBlockCount = 0
    /// The strengths the adapters held beside the transformer load at, in load order.
    public let adapterStrengths: [Float]

    let staging: NFKMLXStagedModel
    let imageEncoder: NFKMLXStage<NFKMLXMIDI3DImageEncoder>
    let dinov2: NFKMLXStage<NFKMLXDinov2Model>
    let transformer: NFKMLXStage<NFKMLXTripoSGTransformer>
    let autoencoder: NFKMLXStage<NFKMLXTripoSGAutoencoder>

    /// Whether the networks stay loaded between runs.
    public var holdsStagesResident: Bool { staging.resident }

    /// The release at `directoryURL` (VAST-AI/MIDI-3D).
    public convenience init(directoryURL: URL, options: NFKMLXTripoSGLoadOptions = NFKMLXTripoSGLoadOptions()) throws {
        try self.init(release: NFKMLXMIDI3DRelease(directoryURL: directoryURL), options: options, budget: NFKMLXResidencyBudget.current())
    }

    init(release: NFKMLXMIDI3DRelease, options: NFKMLXTripoSGLoadOptions, budget: Int) throws {
        let configuration = release.configuration
        let dtype = options.precision.dtype
        self.configuration = configuration
        sampling = release.sampling
        precision = options.precision
        if let bits = options.quantizationBits {
            guard [2, 3, 4, 5, 6, 8].contains(bits), [32, 64, 128].contains(options.quantizationGroupSize) else {
                throw NFKMLXError.unsupportedConfiguration(
                    "MIDI-3D's transformer packs to 2, 3, 4, 5, 6, or 8 bits at a group size of 32, 64, or 128, not \(bits) at \(options.quantizationGroupSize)")
            }
            guard options.residency != .streamed else {
                throw NFKMLXError.unsupportedConfiguration("a packed transformer holds every block; load it resident, staged, or automatic")
            }
        }

        let transformerDirectory = release.component("transformer")
        let transformerFootprint = try options.quantizationBits.map {
            try NFKMLXTripoSGPipeline.packedFootprint(directory: transformerDirectory, dtype: dtype, bits: $0, groupSize: options.quantizationGroupSize)
        } ?? NFKMLXTripoSGPipeline.transformerFootprint(directory: transformerDirectory, dtype: dtype)
        let footprints = [
            NFKMLXStageFootprint(bytes: try NFKMLXStageWeights.bytes(inDirectory: release.component("image_encoder_1"), holding: dtype)),
            NFKMLXStageFootprint(bytes: try NFKMLXStageWeights.bytes(inDirectory: release.component("image_encoder_2"), holding: dtype)),
            transformerFootprint,
            try NFKMLXTripoSGPipeline.decoderFootprint(directory: release.component("vae"), dtype: dtype),
        ]
        let names = ["CLIP", "DINOv2", "transformer", "decoder"]
        let plan = try NFKMLXResidencyBudget.plan(footprints, residency: options.residency, budget: budget)
        if !plan.holdsStagesResident {
            try NFKMLXResidencyBudget.verifyEachStageLoads(footprints, plan: plan, budget: budget, names: names)
        }
        let streamed = plan.streams(2) ? Set(plan.heldLayers(2, of: transformerFootprint).upperBound ..< configuration.layers) : []
        guard options.adapters.isEmpty || streamed.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration(NFKMLXDiTAdapters.tripoSGStreamRefusal)
        }
        streamedBlockCount = streamed.count
        adapterStrengths = options.adapters.map(\.strength)

        staging = NFKMLXStagedModel(resident: plan.holdsStagesResident)
        let clipConfiguration = release.imageEncoder, clipDirectory = release.component("image_encoder_1")
        imageEncoder = NFKMLXStage { try NFKMLXMIDI3DImageEncoder.load(directory: clipDirectory, configuration: clipConfiguration, dtype: dtype) }
        let dinov2Configuration = release.dinov2, dinov2Directory = release.component("image_encoder_2")
        dinov2 = NFKMLXStage { try NFKMLXDinov2.model(directoryURL: dinov2Directory, configuration: dinov2Configuration, dtype: dtype) }
        let bits = options.quantizationBits, groupSize = options.quantizationGroupSize, adapters = options.adapters
        transformer = NFKMLXStage {
            let net = NFKMLXTripoSGTransformer(configuration)
            try NFKMLXTripoSGPipeline.loadTransformer(into: net, from: transformerDirectory, dtype: dtype, streamed: streamed, bits: bits,
                                                      groupSize: groupSize)
            try NFKMLXDiTAdapters.hold(adapters, in: net)
            return net
        }
        let vaeDirectory = release.component("vae")
        autoencoder = NFKMLXStage {
            let vae = NFKMLXTripoSGAutoencoder(configuration)
            try NFKMLXTripoSGPipeline.loadAutoencoder(into: vae, from: vaeDirectory, dtype: dtype)
            return vae
        }
        if plan.holdsStagesResident {
            try staging.use(imageEncoder) { _ in }
            try staging.use(dinov2) { _ in }
            try staging.use(transformer) { _ in }
            try staging.use(autoencoder) { _ in }
        }
    }

    /// A pipeline of random networks at `configuration`, which holds its stages resident: a test's or an
    /// example's run of the networks without a release.
    init(randomAt configuration: NFKMLXTripoSGConfiguration, imageEncoder clip: NFKMLXMIDI3DImageEncoderConfiguration,
         dinov2 encoder: NFKMLXDinov2Configuration) {
        self.configuration = configuration
        sampling = .base
        precision = .float32
        adapterStrengths = []
        staging = NFKMLXStagedModel(resident: true)
        imageEncoder = NFKMLXStage { NFKMLXMIDI3DImageEncoder(clip) }
        dinov2 = NFKMLXStage { NFKMLXDinov2Model(encoder) }
        transformer = NFKMLXStage { NFKMLXTripoSGTransformer(configuration) }
        autoencoder = NFKMLXStage { NFKMLXTripoSGAutoencoder(configuration) }
    }

    // MARK: Conditions

    /// The conditions of the objects a label map segments in an RGB8 photograph, in ascending label order.
    /// `padsImage` grows the image about objects near its border first, as the script's
    /// `--do-image-padding` does.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the labels mark no object or their count is not
    ///   the image's pixel count.
    public func condition(rgb: [UInt8], labels: [UInt8], width: Int, height: Int, padsImage: Bool = false) throws -> NFKMLXMIDI3DCondition {
        guard rgb.count == width * height * 3, labels.count == width * height else {
            throw NFKMLXError.unsupportedConfiguration("MIDI-3D reads an RGB8 image and one label a pixel of the same size")
        }
        return try conditions([(rgb: rgb, labels: labels, width: width, height: height)], padsImage: padsImage)[0]
    }

    /// The conditions of prepared pixels: CLIP's `[objects, 224, 224, 3]` and DINOv2's `[objects, 512, 512, 7]`.
    public func condition(clipPixels: MLXArray, dinoPixels: MLXArray) throws -> NFKMLXMIDI3DCondition {
        let embedding = try staging.with(imageEncoder) { encoder -> MLXArray in
            let out = encoder(clipPixels).expandedDimensions(axis: 1)
            eval(out)
            return out
        }
        let tokens = try staging.with(dinov2) { encoder -> MLXArray in
            let out = encoder(dinoPixels.asType(NFKReferenceRounding.parameterType(of: encoder.embeddings.patchEmbeddings.projection)))
            eval(out)
            return out
        }
        return NFKMLXMIDI3DCondition(embedding: embedding, tokens: tokens)
    }

    // MARK: Sampling

    /// The noise a run starts from for `seed`: `[objects, tokens, latentChannels]`, standard normal.
    public func noise(seed: UInt64, objects: Int) -> MLXArray {
        MLXRandom.normal([objects, configuration.tokens, configuration.latentChannels], key: MLXRandom.key(seed))
    }

    /// The transformer's conditions: CLIP's embedding in the first cross-attention, DINOv2's tokens in the
    /// second, each stacked after a zero condition of its shape under guidance, and one shared instance run
    /// a scene copy.
    func conditions(_ condition: NFKMLXMIDI3DCondition, guides: Bool) -> NFKTripoSGConditions {
        func paired(_ x: MLXArray) -> MLXArray {
            guides ? concatenated([MLXArray.zeros(like: x), x], axis: 0) : x
        }
        let conditions = NFKTripoSGConditions(first: paired(condition.embedding), second: paired(condition.tokens),
                                              instanceGroups: NFKMLXTripoSGInstanceGroup.scenes(objects: condition.objects,
                                                                                                copies: guides ? 2 : 1))
        eval(conditions.first, conditions.second!)
        return conditions
    }

    /// The latents `[objects, tokens, latentChannels]` sampled from `noise` under `condition`.
    public func sample(noise: MLXArray, condition: NFKMLXMIDI3DCondition, sampling: NFKMLXTripoSGSampling? = nil) throws -> MLXArray {
        try sample(noise: noise, condition: condition, sampling: sampling, observe: nil, observeTransformer: nil)
    }

    /// ``sample(noise:condition:sampling:)`` reporting the sampler's seams at each step and the transformer's
    /// at each call.
    func sample(noise: MLXArray, condition: NFKMLXMIDI3DCondition, sampling: NFKMLXTripoSGSampling?,
                observe: ((Int, String, MLXArray) -> Void)?, observeTransformer: ((Int, String, MLXArray) -> Void)?) throws -> MLXArray {
        guard noise.dim(0) == condition.objects else {
            throw NFKMLXError.unsupportedConfiguration("the noise holds \(noise.dim(0)) objects and the condition \(condition.objects)")
        }
        let sampling = sampling ?? self.sampling
        let conditions = self.conditions(condition, guides: sampling.guides)
        return try staging.with(transformer) { net in
            var call = 0
            let latents = sampling.sample(noise, velocity: { x, t in
                let step = call
                call += 1
                var seam: ((String, MLXArray) -> Void)?
                if let observeTransformer {
                    seam = { name, value in observeTransformer(step, name, value) }
                }
                return net.forward(x, timestep: t, conditions: conditions, observe: seam)
            }, observe: observe)
            try net.verifyStream()
            return latents
        }
    }

    // MARK: Decoding

    /// The decoder's logits `[N]` in float32 (positive inside) of world points `[N, 3]` under one object's
    /// latents `[1, tokens, latentChannels]`.
    public func logits(latents: MLXArray, points: MLXArray) throws -> MLXArray {
        try staging.with(autoencoder) { vae in
            vae.logits(points.reshaped([1, -1, 3]), cache: vae.cache(latents))[0]
        }
    }

    /// Each object's mesh, in the scene's frame (glTF's), counter-clockwise seen from outside, extracted as
    /// the release extracts it at `octreeDepth` (8 at its entry point).
    public func meshes(latents: MLXArray, octreeDepth: Int = 8) throws -> [NFKMesh] {
        try staging.use(autoencoder) { vae in
            var meshes = [NFKMesh](), previous: NFKMIDI3DSurface.Box?
            for index in 0 ..< latents.dim(0) {
                let cache = vae.cache(latents[index ..< index + 1])
                let extracted = try NFKMIDI3DSurface.extract(octreeDepth: octreeDepth, previous: previous) { points in
                    try NFKMLXRunScope.verify()
                    let logits = vae.logits(points.reshaped([1, -1, 3]), cache: cache)[0]
                    eval(logits)
                    return logits
                }
                meshes.append(extracted.mesh)
                previous = extracted.box
            }
            return meshes
        }
    }

    /// The scene of a segmented photograph: each object's mesh in ascending label order.
    public func generate(rgb: [UInt8], labels: [UInt8], width: Int, height: Int, seed: UInt64,
                         sampling: NFKMLXTripoSGSampling? = nil, padsImage: Bool = false,
                         octreeDepth: Int = 8) throws -> [NFKMesh] {
        let condition = try self.condition(rgb: rgb, labels: labels, width: width, height: height, padsImage: padsImage)
        let latents = try sample(noise: noise(seed: seed, objects: condition.objects), condition: condition, sampling: sampling)
        return try meshes(latents: latents, octreeDepth: octreeDepth)
    }

    /// One mesh of every object's mesh in order.
    public static func merged(_ meshes: [NFKMesh]) throws -> NFKMesh {
        try NFKMIDI3DSurface.merged(meshes)
    }
}
