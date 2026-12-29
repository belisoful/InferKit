//
//  NFKMLXTripoSGPipeline.swift
//  InferKitMLX
//
//  TripoSG end to end, as the release's `inference_triposg.py` and `inference_triposg_scribble.py` run it:
//  the image prepared (BiRefNet's mask where the image has no usable alpha), DINOv2's condition (and CLIP's
//  for scribble), the rectified-flow sampler over the latent set, and the decoder's field extracted to a
//  mesh. Each network is a stage, held or loaded for its turn as the residency plan says; a transformer
//  larger than its share of the working set streams its blocks.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN

/// The element type a TripoSG pipeline holds its networks at. Introduced in InferKit 0.4.0.
///
/// @discussion float32 is the default and the precision parity is measured at; the scribble release's
/// float16 tensors widen to it exactly. At bfloat16 and float16 the networks compute in the half type,
/// and the parts whose rounding the result is sensitive to stay float32: the timestep sinusoid and the
/// points' frequency embedding (rounded to the half type after), every float32 LayerNorm and the query-key
/// RMS norms' mean square (as the release computes them), the guidance combination, the sampler step and
/// the latents across steps, and the decoder's logits.
@objc(NFKMLXTripoSGPrecision)
public enum NFKMLXTripoSGPrecision: Int, Sendable {
    case float32
    case bfloat16
    case float16

    var dtype: DType {
        switch self {
        case .float32: return .float32
        case .bfloat16: return .bfloat16
        case .float16: return .float16
        }
    }
}

/// How a TripoSG latent becomes a surface. Introduced in InferKit 0.4.0.
@objc(NFKMLXTripoSGExtraction)
public enum NFKMLXTripoSGExtraction: Int, Sendable {
    /// The octree refinement of the decoder's field, then dual marching cubes: the image release's default.
    case dualMarchingCubes
    /// A dense grid refined once near the surface, then marching cubes: the scribble release's default.
    case hierarchicalMarchingCubes

    func method(octreeDepth: Int) -> NFKTripoSGExtractionMethod {
        switch self {
        case .dualMarchingCubes: return .dualMarchingCubes(octreeDepth: octreeDepth)
        case .hierarchicalMarchingCubes: return .hierarchicalMarchingCubes(octreeDepth: octreeDepth)
        }
    }
}

/// How a TripoSG pipeline loads: its residency, its precision, and the transformer's weight quantization.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXTripoSGLoadOptions: Sendable, Equatable {
    public var residency: NFKMLXResidency = .automatic
    public var precision: NFKMLXTripoSGPrecision = .float32
    /// Packs the transformer's linear layers to 2, 3, 4, 5, 6, or 8 bits as they are read; nil holds them at
    /// ``precision``. A packed transformer holds every block, so it does not stream.
    public var quantizationBits: Int?
    public var quantizationGroupSize = NFKMLXLoadOptions.defaultQuantizationGroupSize
    /// LoRA adapters held unmerged beside the transformer's layers, in load order, each at its strength
    /// (``NFKMLXTripoSGTraining/saveAdapters(of:to:baseModel:)`` writes them). A transformer holding adapters holds
    /// every block, so it does not stream.
    public var adapters: [NFKMLXTripoSGAdapter] = []

    public init(residency: NFKMLXResidency = .automatic, precision: NFKMLXTripoSGPrecision = .float32, quantizationBits: Int? = nil,
                adapters: [NFKMLXTripoSGAdapter] = []) {
        self.residency = residency
        self.precision = precision
        self.quantizationBits = quantizationBits
        self.adapters = adapters
    }
}

/// The conditions a run reads: DINOv2's tokens of the image and, for scribble, CLIP's of the prompt.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXTripoSGCondition {
    /// `[1, 257, 1024]`.
    public let image: MLXArray
    /// `[1, 77, 768]`; nil for the image release.
    public let text: MLXArray?

    public init(image: MLXArray, text: MLXArray? = nil) {
        self.image = image
        self.text = text
    }
}

/// TripoSG or TripoSG-scribble from a release directory. Build one with
/// ``init(directoryURL:birefnetWeightsURL:options:)``; run it off the render thread. Introduced in InferKit
/// 0.4.0.
///
/// @discussion The stages are BiRefNet (the image release, for an image without a usable alpha), DINOv2,
/// CLIP's text tower (scribble), the transformer, and the autoencoder's decoder. They run strictly in turn:
/// the condition is computed and its stage released before the transformer loads, and the latents pass to
/// the decoder after the transformer is released.
///
/// - ``NFKMLXResidency/automatic`` holds every stage where the stages fit the working set together, stages
///   them where they do not, and streams the transformer's blocks where the transformer alone does not fit.
/// - ``NFKMLXResidency/streamed`` holds the first transformer blocks that fit and reads the others from the
///   release on every pass, in pass order. The guidance pair runs as one batch, so a step reads each
///   streamed block once.
/// - ``NFKMLXResidency/paged`` holds the stages as ``NFKMLXResidency/staged`` does: the transformer has no
///   routed experts.
///
/// The decoder computes the latent set's refined tokens and its cross-attention's keys and values once per
/// latent, and every query of the field reads them.
public final class NFKMLXTripoSGPipeline: @unchecked Sendable {
    public let variant: NFKMLXTripoSGVariant
    public let configuration: NFKMLXTripoSGConfiguration
    /// The release entry point's sampling: 50 steps at guidance 7, or 16 without guidance for scribble.
    public let sampling: NFKMLXTripoSGSampling
    public let precision: NFKMLXTripoSGPrecision
    /// How many transformer blocks a pass reads from the release; 0 where every block is held.
    public private(set) var streamedBlockCount = 0
    /// The bytes a transformer pass reads from the release; 0 where every block is held.
    public private(set) var streamedBytesPerPass = 0
    /// The strengths the adapters held beside the transformer load at, in load order; empty without adapters.
    public let adapterStrengths: [Float]

    let staging: NFKMLXStagedModel
    let birefnet: NFKMLXStage<NFKMLXBiRefNetModel>?
    let dinov2: NFKMLXStage<NFKMLXDinov2Model>
    let textEncoder: NFKMLXStage<NFKMLXSDTextEncoderNet>?
    let tokenizer: NFKMLXSDPromptTokenizer?
    let transformer: NFKMLXStage<NFKMLXTripoSGTransformer>
    let autoencoder: NFKMLXStage<NFKMLXTripoSGAutoencoder>

    /// The prompt length CLIP's tower reads.
    static let promptLength = 77

    /// Whether the networks stay loaded between runs.
    public var holdsStagesResident: Bool { staging.resident }

    /// The release at `directoryURL` (VAST-AI/TripoSG or VAST-AI/TripoSG-scribble) with BiRefNet's
    /// `model.safetensors` at `birefnetWeightsURL`, which the image release reads for an image without a
    /// usable alpha (nil refuses such an image; scribble never reads it).
    public convenience init(directoryURL: URL, birefnetWeightsURL: URL?, options: NFKMLXTripoSGLoadOptions = NFKMLXTripoSGLoadOptions()) throws {
        try self.init(release: NFKMLXTripoSGRelease(directoryURL: directoryURL), birefnetWeightsURL: birefnetWeightsURL, options: options,
                      budget: NFKMLXResidencyBudget.current())
    }

    init(release: NFKMLXTripoSGRelease, birefnetWeightsURL: URL?, options: NFKMLXTripoSGLoadOptions, budget: Int) throws {
        let configuration = release.configuration
        let dtype = options.precision.dtype
        variant = release.variant
        self.configuration = configuration
        sampling = release.sampling
        precision = options.precision
        if let bits = options.quantizationBits {
            guard [2, 3, 4, 5, 6, 8].contains(bits), [32, 64, 128].contains(options.quantizationGroupSize) else {
                throw NFKMLXError.unsupportedConfiguration(
                    "TripoSG's transformer packs to 2, 3, 4, 5, 6, or 8 bits at a group size of 32, 64, or 128, not \(bits) at \(options.quantizationGroupSize)")
            }
            guard options.residency != .streamed else {
                throw NFKMLXError.unsupportedConfiguration("a packed transformer holds every block; load it resident, staged, or automatic")
            }
        }
        let birefnetURL = release.variant == .base ? birefnetWeightsURL : nil

        var footprints = [NFKMLXStageFootprint](), names = [String]()
        if let birefnetURL {
            footprints.append(NFKMLXStageFootprint(bytes: try NFKMLXStageWeights.bytes(inDirectory: birefnetURL, holding: .float32)))
            names.append("BiRefNet")
        }
        footprints.append(NFKMLXStageFootprint(bytes: try NFKMLXStageWeights.bytes(inDirectory: release.component("image_encoder_dinov2"),
                                                                                   holding: dtype)))
        names.append("DINOv2")
        if release.textEncoder != nil {
            footprints.append(NFKMLXStageFootprint(bytes: try NFKMLXStageWeights.bytes(inDirectory: release.component("text_encoder"),
                                                                                       holding: dtype)))
            names.append("CLIP")
        }
        let transformerDirectory = release.component("transformer")
        let transformerFootprint = try options.quantizationBits.map {
            try Self.packedFootprint(directory: transformerDirectory, dtype: dtype, bits: $0, groupSize: options.quantizationGroupSize)
        } ?? Self.transformerFootprint(directory: transformerDirectory, dtype: dtype)
        let transformerIndex = footprints.count
        footprints.append(transformerFootprint)
        names.append("transformer")
        footprints.append(try Self.decoderFootprint(directory: release.component("vae"), dtype: dtype))
        names.append("decoder")

        let plan = try NFKMLXResidencyBudget.plan(footprints, residency: options.residency, budget: budget)
        if !plan.holdsStagesResident {
            try NFKMLXResidencyBudget.verifyEachStageLoads(footprints, plan: plan, budget: budget, names: names)
        }
        let streamed = plan.streams(transformerIndex)
            ? Set(plan.heldLayers(transformerIndex, of: transformerFootprint).upperBound ..< configuration.layers) : []
        guard options.adapters.isEmpty || streamed.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration(NFKMLXDiTAdapters.tripoSGStreamRefusal)
        }
        streamedBlockCount = streamed.count
        streamedBytesPerPass = streamed.reduce(0) { $0 + transformerFootprint.layerBytes[$1] }
        adapterStrengths = options.adapters.map(\.strength)

        staging = NFKMLXStagedModel(resident: plan.holdsStagesResident)
        birefnet = birefnetURL.map { url in
            NFKMLXStage {
                let model = NFKMLXBiRefNetModel()
                try NFKMLXBiRefNet.loadWeights(into: model, from: url)
                return model
            }
        }
        let dinov2Configuration = release.dinov2
        dinov2 = NFKMLXStage { try NFKMLXDinov2.model(directoryURL: release.component("image_encoder_dinov2"), configuration: dinov2Configuration, dtype: dtype) }
        textEncoder = try release.textEncoder.map { text in
            let files = try NFKMLXReleaseWeights.files(inDirectory: release.component("text_encoder"))
            guard files.count == 1 else {
                throw NFKMLXError.unsupportedConfiguration("the text encoder is read from one weight file")
            }
            return NFKMLXStage {
                try NFKMLXSDTextEncoder.net(configuration: text, weightsURL: files[0], precision: .float32,
                                            castingTo: dtype == .float32 ? nil : dtype)
            }
        }
        tokenizer = try release.textEncoder.map { _ in try NFKMLXSDPromptTokenizer(directoryURL: release.component("tokenizer")) }
        let bits = options.quantizationBits, groupSize = options.quantizationGroupSize, adapters = options.adapters
        transformer = NFKMLXStage {
            let net = NFKMLXTripoSGTransformer(configuration)
            try Self.loadTransformer(into: net, from: transformerDirectory, dtype: dtype, streamed: streamed, bits: bits, groupSize: groupSize)
            try NFKMLXDiTAdapters.hold(adapters, in: net)
            return net
        }
        let vaeDirectory = release.component("vae")
        autoencoder = NFKMLXStage {
            let vae = NFKMLXTripoSGAutoencoder(configuration)
            try Self.loadAutoencoder(into: vae, from: vaeDirectory, dtype: dtype)
            return vae
        }
        if plan.holdsStagesResident {
            try loadResident()
        }
    }

    /// A pipeline of random networks at `configuration`, which holds its stages resident: a test's or an
    /// example's run of the networks without a release.
    init(randomAt configuration: NFKMLXTripoSGConfiguration, variant: NFKMLXTripoSGVariant, dinov2 encoder: NFKMLXDinov2Configuration,
         textEncoder text: NFKMLXSDTextEncoderConfiguration? = nil) {
        self.variant = variant
        self.configuration = configuration
        sampling = variant == .base ? .base : .scribble
        precision = .float32
        adapterStrengths = []
        staging = NFKMLXStagedModel(resident: true)
        birefnet = nil
        dinov2 = NFKMLXStage { NFKMLXDinov2Model(encoder) }
        textEncoder = text.map { tower in NFKMLXStage { NFKMLXSDTextEncoderNet(configuration: tower) } }
        tokenizer = nil
        transformer = NFKMLXStage { NFKMLXTripoSGTransformer(configuration) }
        autoencoder = NFKMLXStage { NFKMLXTripoSGAutoencoder(configuration) }
    }

    private func loadResident() throws {
        if let birefnet {
            try staging.use(birefnet) { _ in }
        }
        try staging.use(dinov2) { _ in }
        if let textEncoder {
            try staging.use(textEncoder) { _ in }
        }
        try staging.use(transformer) { _ in }
        try staging.use(autoencoder) { _ in }
    }

    // MARK: Loading

    /// What a released transformer holds at `dtype`, each block counted as a repeated layer in pass order.
    static func transformerFootprint(directory: URL, dtype: DType) throws -> NFKMLXStageFootprint {
        try NFKMLXLayerStream.footprint(directory: directory, precision: dtype == .float32 ? .float32 : .checkpoint,
                                        converting: dtype == .float32 ? nil : dtype, includes: { _ in true },
                                        layerOf: { NFKMLXTripoSGTransformer.block(ofKey: $0)?.layer })
    }

    /// What a transformer holds with its linear layers packed to `bits`: each packed matrix as its words plus
    /// a scale and a bias per group at `dtype`, everything else at `dtype`. It streams nothing.
    static func packedFootprint(directory: URL, dtype: DType, bits: Int, groupSize: Int) throws -> NFKMLXStageFootprint {
        var bytes = 0
        for url in try NFKMLXReleaseWeights.files(inDirectory: directory) {
            for (key, entry) in try NFKMLXSafetensors.entries(inFile: url) {
                let count = entry.shape.reduce(1, *)
                let packs = key.hasSuffix(".weight") && entry.shape.count == 2 && entry.shape[1] % groupSize == 0
                bytes += packs ? count * bits / 8 + 2 * (count / groupSize) * dtype.size : count * dtype.size
            }
        }
        return NFKMLXStageFootprint(bytes: bytes)
    }

    /// What the autoencoder's decoding half holds at `dtype`: everything outside the encoder.
    static func decoderFootprint(directory: URL, dtype: DType) throws -> NFKMLXStageFootprint {
        let bytes = try NFKMLXReleaseWeights.files(inDirectory: directory).reduce(0) { total, url in
            try NFKMLXSafetensors.entries(inFile: url).reduce(total) { total, item in
                guard !isEncoderKey(item.key) else { return total }
                return total + item.value.shape.reduce(1, *) * dtype.size
            }
        }
        return NFKMLXStageFootprint(bytes: bytes)
    }

    static func isEncoderKey(_ key: String) -> Bool { key.hasPrefix("encoder.") || key.hasPrefix("quant.") }

    /// The tensor a stored one becomes at `dtype`: float32 widens it exactly (after the reader), a 16-bit
    /// type converts it as it is read.
    private static func cast(to dtype: DType) -> (String, MLXArray) -> (String, MLXArray)? {
        { key, value in (key, dtype == .float32 || !value.dtype.isFloatingPoint ? value : value.asType(dtype)) }
    }

    /// Loads a released `transformer/` directory into `net` at `dtype`, leaving the `streamed` blocks in the
    /// release to be read in their turn on every pass, or packing every linear layer to `bits` as it is read.
    static func loadTransformer(into net: NFKMLXTripoSGTransformer, from directory: URL, dtype: DType, streamed: Set<Int>,
                                bits: Int?, groupSize: Int) throws {
        let precision: NFKMLXWeightPrecision = dtype == .float32 ? .float32 : .checkpoint
        if let bits {
            guard streamed.isEmpty else {
                throw NFKMLXError.unsupportedConfiguration("a packed transformer holds every block; it does not stream")
            }
            let packing = try NFKMLXReadQuantization.prepare(net, bits: bits, groupSize: groupSize)
            let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, transform: cast(to: dtype),
                                                                     expand: { packing.expand($0, $1) })
            try NFKMLXWeights.apply(arrays, to: net, verifyShapes: true)
            NFKMLXGPU.releaseCachedMemory()
            return
        }
        let conversion: DType? = dtype == .float32 ? nil : dtype
        let vacated = try NFKMLXLayerStream.vacating(streamed, of: net.blocks, prefix: "blocks.", directory: directory, precision: precision,
                                                     converting: conversion, layerOf: NFKMLXTripoSGTransformer.block(ofKey:))
        let held: (String) -> String? = { key in
            NFKMLXTripoSGTransformer.block(ofKey: key).map { streamed.contains($0.layer) } == true ? nil : key
        }
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, remap: held,
                                                                 transform: cast(to: dtype))
        try NFKMLXWeights.apply(arrays + (vacated?.placeholders ?? []), to: net, verifyShapes: true)
        net.layerStream = vacated?.stream
        vacated?.stream.prime()
    }

    /// Loads a released `vae/` directory's decoding half into `vae` (built without its encoder) at `dtype`,
    /// or the whole autoencoder into one built with it.
    static func loadAutoencoder(into vae: NFKMLXTripoSGAutoencoder, from directory: URL, dtype: DType) throws {
        let includesEncoder = vae.encoder != nil
        let arrays = try NFKMLXReleaseWeights.materializedArrays(
            inDirectory: directory, precision: dtype == .float32 ? .float32 : .checkpoint,
            remap: { includesEncoder || !isEncoderKey($0) ? $0 : nil }, transform: cast(to: dtype))
        try NFKMLXWeights.apply(arrays, to: vae, verifyShapes: true)
    }

    // MARK: Conditions

    /// The prepared RGB8 image the processor reads, from straight RGBA8 pixels: the image release's
    /// preparation (BiRefNet's mask for an image without a usable alpha), or for scribble the color with the
    /// alpha dropped.
    func preparedImage(rgba: [UInt8], width: Int, height: Int) throws -> (pixels: [UInt8], width: Int, height: Int) {
        guard variant == .base else {
            let rgb = stride(from: 0, to: rgba.count, by: 4).flatMap { rgba[$0 ..< $0 + 3] }
            return (rgb, width, height)
        }
        let mask: (([Float]) throws -> [Float])? = birefnet.map { stage in
            { resized in try self.staging.use(stage) { NFKTripoSGImagePreparation.birefnetProbability(resized: resized, model: $0) } }
        }
        return try NFKTripoSGImagePreparation.prepare(rgba: rgba, width: width, height: height, mask: mask)
    }

    /// DINOv2's tokens `[1, 1 + h·w, width]` of normalized pixels `[1, H, W, 3]`.
    public func imageCondition(pixels: MLXArray) throws -> MLXArray {
        try staging.with(dinov2) { $0(pixels) }
    }

    /// DINOv2's tokens of straight RGBA8 pixels, prepared as the release prepares them.
    public func imageCondition(rgba: [UInt8], width: Int, height: Int) throws -> MLXArray {
        let prepared = try preparedImage(rgba: rgba, width: width, height: height)
        return try imageCondition(pixels: NFKTripoSGImagePreparation.dinoPixels(rgb: prepared.pixels, width: prepared.width,
                                                                                  height: prepared.height))
    }

    /// CLIP's last hidden states `[1, 77, 768]` of a prompt padded to 77 tokens.
    public func textCondition(prompt: String) throws -> MLXArray {
        guard let textEncoder, let tokenizer else {
            throw NFKMLXError.unsupportedConfiguration("the image release reads no prompt")
        }
        return try staging.with(textEncoder) { $0.encode(tokenizer.tokens(for: prompt, contextLength: Self.promptLength)).hidden }
    }

    // MARK: Sampling

    /// The noise a run starts from for `seed`: `[1, tokens, latentChannels]`, standard normal.
    public func noise(seed: UInt64) -> MLXArray {
        MLXRandom.normal([1, configuration.tokens, configuration.latentChannels], key: MLXRandom.key(seed))
    }

    /// The transformer's conditions for one step: the image release reads the image in its one
    /// cross-attention; scribble reads the prompt in the first and the image in the second at the two
    /// confidences. Under guidance each is stacked after a zero condition of its shape, once for every step.
    func conditions(_ condition: NFKMLXTripoSGCondition, guides: Bool, promptConfidence: Float,
                    scribbleConfidence: Float) throws -> NFKTripoSGConditions {
        func paired(_ x: MLXArray) -> MLXArray {
            guides ? concatenated([MLXArray.zeros(like: x), x], axis: 0) : x
        }
        guard variant == .scribble else {
            return NFKTripoSGConditions(first: paired(condition.image))
        }
        guard let text = condition.text else {
            throw NFKMLXError.unsupportedConfiguration("TripoSG-scribble reads a prompt beside the image")
        }
        let conditions = NFKTripoSGConditions(first: paired(text), second: paired(condition.image), firstScale: promptConfidence,
                                              secondScale: scribbleConfidence)
        eval([conditions.first] + (conditions.second.map { [$0] } ?? []))
        return conditions
    }

    /// The latents `[1, tokens, latentChannels]` sampled from `noise` under `condition`. `promptConfidence`
    /// and `scribbleConfidence` scale scribble's text and image cross-attentions (1 and 0.4 at its entry
    /// point); the image release ignores them.
    public func sample(noise: MLXArray, condition: NFKMLXTripoSGCondition, sampling: NFKMLXTripoSGSampling? = nil,
                       promptConfidence: Float = 1, scribbleConfidence: Float = 0.4) throws -> MLXArray {
        try sample(noise: noise, condition: condition, sampling: sampling, promptConfidence: promptConfidence,
                   scribbleConfidence: scribbleConfidence, observe: nil, observeTransformer: nil)
    }

    /// ``sample(noise:condition:sampling:promptConfidence:scribbleConfidence:)`` reporting the sampler's seams
    /// at each step and the transformer's at each call.
    func sample(noise: MLXArray, condition: NFKMLXTripoSGCondition, sampling: NFKMLXTripoSGSampling?, promptConfidence: Float,
                scribbleConfidence: Float, observe: ((Int, String, MLXArray) -> Void)?,
                observeTransformer: ((Int, String, MLXArray) -> Void)?) throws -> MLXArray {
        let sampling = sampling ?? self.sampling
        let conditions = try self.conditions(condition, guides: sampling.guides, promptConfidence: promptConfidence,
                                             scribbleConfidence: scribbleConfidence)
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

    /// The decoder's logits `[N]` in float32 (positive inside) of world points `[N, 3]` under `latents`.
    public func logits(latents: MLXArray, points: MLXArray) throws -> MLXArray {
        try staging.with(autoencoder) { vae in
            vae.logits(points.reshaped([1, -1, 3]), cache: vae.cache(latents))[0]
        }
    }

    /// The mesh of `latents`' field extracted by `extraction` at `octreeDepth`: positions in the decoder's
    /// space, which is glTF's frame (the release writes its GLB from these coordinates unchanged), and
    /// triangles counter-clockwise seen from outside.
    public func mesh(latents: MLXArray, extraction: NFKMLXTripoSGExtraction, octreeDepth: Int) throws -> NFKMesh {
        try staging.use(autoencoder) { vae in
            let cache = vae.cache(latents)
            return try NFKTripoSGSurface.extract(method: extraction.method(octreeDepth: octreeDepth),
                                                 bounds: NFKTripoSGSurface.defaultBounds, chunk: NFKTripoSGSurface.defaultChunk) { points in
                try NFKMLXRunScope.verify()
                let logits = vae.logits(points.reshaped([1, -1, 3]), cache: cache)[0]
                eval(logits)
                return logits
            }
        }
    }

    /// The default extraction: dual marching cubes at depth 9 for the image release, hierarchical marching
    /// cubes at depth 8 for scribble, as each entry point runs.
    var defaultExtraction: (method: NFKMLXTripoSGExtraction, octreeDepth: Int) {
        variant == .base ? (.dualMarchingCubes, 9) : (.hierarchicalMarchingCubes, 8)
    }
}
