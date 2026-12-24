//
//  NFKMLXTrellisPipeline.swift
//  InferKitMLX
//
//  TRELLIS end to end: the release's preprocessing, the rectified-flow sampler with guidance on an
//  interval, the two generation stages, and the decoders to a mesh and Gaussians, as
//  `TrellisImageTo3DPipeline` and `TrellisTextTo3DPipeline` run them.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN

/// The sampler of one stage: Euler steps of the flow from noise at t = 1 to t = 0 over a timetable bent
/// toward t = 1 by `rescale`, with classifier-free guidance where t lies in the guidance interval.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXTrellisSampling: Sendable, Equatable {
    public var steps = 25
    public var guidance: Float = 5
    public var guidanceInterval: ClosedRange<Double> = 0.5 ... 1
    public var rescale: Double = 3

    public init() {}

    /// The image release's setting for both stages.
    public static let image = NFKMLXTrellisSampling()

    /// The text releases' setting for both stages.
    public static let text: NFKMLXTrellisSampling = {
        var sampling = NFKMLXTrellisSampling()
        sampling.guidance = 7.5
        sampling.guidanceInterval = 0.5 ... 0.95
        return sampling
    }()

    /// The (t, next t) pairs: `steps + 1` evenly spaced points from 1 to 0, each mapped to
    /// rescale · t / (1 + (rescale − 1) · t), in double precision as numpy computes them.
    public var timetable: [(Double, Double)] {
        let points = (0 ... steps).map { index -> Double in
            let t = index == steps ? 0 : Double(index) * (-1 / Double(steps)) + 1
            return rescale * t / (1 + (rescale - 1) * t)
        }
        return (0 ..< steps).map { (points[$0], points[$0 + 1]) }
    }

    /// The sample after every step from `noise`. `modulation(time)` prepares the flow's timestep modulation
    /// once per step for the float32 time t · 1000, and `velocity(x, modulation, conditional)` evaluates the
    /// flow at `x` with the condition (true) or the unconditional one (false).
    func sample<Modulation>(_ noise: MLXArray, modulation: (Float) -> Modulation,
                            velocity: (MLXArray, Modulation, Bool) -> MLXArray) -> MLXArray {
        var x = noise
        for (index, (t, next)) in timetable.enumerated() {
            let step = modulation(Float(1000 * t))
            var v = velocity(x, step, true)
            if guidanceInterval.contains(t) {
                v = (1 + guidance) * v - guidance * velocity(x, step, false)
            }
            x = x - Float(t - next) * v
            eval(x)
            guard NFKMLXRunScope.continues(after: index + 1, of: steps) else { break }
        }
        return x
    }
}

/// The release's image preparation: the alpha's tight box (alpha > 0.8 of full) widened by a fifth,
/// cropped (outside the image reads transparent black), resized to 518 × 518 with Pillow's Lanczos over
/// premultiplied RGBA, then the color multiplied by the alpha and truncated to 8 bits.
enum NFKTrellisImagePreparation {
    /// The tight box of an object, by its first and last pixel on each axis.
    struct ObjectBox: Equatable {
        let minX: Int, minY: Int, maxX: Int, maxY: Int

        /// The crop's side: the box's longer extent widened by a fifth.
        var cropSide: Int { Int(Double(max(maxX - minX, maxY - minY)) * 1.2) }

        /// Refuses an object whose crop is empty.
        func verify() throws {
            guard cropSide / 2 > 0 else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the object covers \(maxX - minX + 1) × \(maxY - minY + 1) pixels, and its longer side takes at least \(NFKTrellisImagePreparation.minimumObjectSide)")
            }
        }
    }

    /// The least pixels an object's longer side takes. The crop is the box's extent (its last pixel less its
    /// first) widened by a fifth, and half of it truncates to zero below this.
    static let minimumObjectSide = 3

    /// The box of the pixels whose alpha is above 0.8 of full, or nil where no pixel's is.
    static func objectBox(rgba: [UInt8], width: Int, height: Int) -> ObjectBox? {
        var minX = width, minY = height, maxX = -1, maxY = -1
        for y in 0 ..< height {
            for x in 0 ..< width where Float(rgba[(y * width + x) * 4 + 3]) > 0.8 * 255 {
                minX = min(minX, x)
                maxX = max(maxX, x)
                minY = min(minY, y)
                maxY = max(maxY, y)
            }
        }
        return maxX < 0 ? nil : ObjectBox(minX: minX, minY: minY, maxX: maxX, maxY: maxY)
    }

    /// The box `prepare(rgba:width:height:side:)` crops to: the object's, or the whole image's where no pixel
    /// has an alpha above 0.8 of full.
    static func cropBox(rgba: [UInt8], width: Int, height: Int) -> ObjectBox {
        objectBox(rgba: rgba, width: width, height: height)
            ?? ObjectBox(minX: 0, minY: 0, maxX: width - 1, maxY: height - 1)
    }

    /// The prepared 8-bit RGB image `side × side × 3` (the release's 518) from straight RGBA8 pixels. An
    /// image with no alpha below 255 is used whole. The object's longer side takes at least
    /// ``minimumObjectSide`` pixels, which `ObjectBox.verify()` checks.
    static func prepare(rgba: [UInt8], width: Int, height: Int, side: Int = 518) -> [UInt8] {
        let object = cropBox(rgba: rgba, width: width, height: height)
        let centerX = Double(object.minX + object.maxX) / 2, centerY = Double(object.minY + object.maxY) / 2
        let half = Double(object.cropSide / 2)
        // PIL's crop rounds a fractional box half to even.
        let box = [centerX - half, centerY - half, centerX + half, centerY + half].map { Int($0.rounded(.toNearestOrEven)) }
        let cropWidth = box[2] - box[0], cropHeight = box[3] - box[1]
        var crop = [UInt8](repeating: 0, count: cropWidth * cropHeight * 4)
        for y in 0 ..< cropHeight {
            let sourceY = y + box[1]
            guard sourceY >= 0 && sourceY < height else { continue }
            for x in 0 ..< cropWidth {
                let sourceX = x + box[0]
                guard sourceX >= 0 && sourceX < width else { continue }
                for c in 0 ..< 4 {
                    crop[(y * cropWidth + x) * 4 + c] = rgba[(sourceY * width + sourceX) * 4 + c]
                }
            }
        }
        let resized = NFKMLXPillowLanczos.resizeRGBA(crop, width: cropWidth, height: cropHeight, outWidth: side, outHeight: side)
        var prepared = [UInt8](repeating: 0, count: side * side * 3)
        for pixel in 0 ..< side * side {
            let alpha = Float(resized[pixel * 4 + 3]) / 255
            for c in 0 ..< 3 {
                prepared[pixel * 3 + c] = UInt8(Float(resized[pixel * 4 + c]) / 255 * alpha * 255)
            }
        }
        return prepared
    }
}

/// Flow checkpoints that replace the release's, such as a fine-tune saved with `NFKMLXWeights.save`.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXTrellisFlowWeights: Sendable {
    public var structure: URL?
    public var latent: URL?
    public init(structure: URL? = nil, latent: URL? = nil) {
        self.structure = structure
        self.latent = latent
    }
}

/// What a TRELLIS run produces. Introduced in InferKit 0.4.0.
public struct NFKMLXTrellisOutputs: OptionSet, Sendable {
    public let rawValue: Int
    public init(rawValue: Int) { self.rawValue = rawValue }
    /// The FlexiCubes mesh with a color per vertex.
    public static let mesh = NFKMLXTrellisOutputs(rawValue: 1)
    /// The Gaussians.
    public static let gaussians = NFKMLXTrellisOutputs(rawValue: 2)
    public static let all: NFKMLXTrellisOutputs = [.mesh, .gaussians]
}

/// A generated object: the sparse structure, the structured latent, and the decoded representations.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXTrellisResult {
    /// The occupied voxels `[N, 3]` of the 64³ grid.
    public let voxels: MLXArray
    /// The denormalized structured latent `[N, latentChannels]`.
    public let latent: MLXArray
    public let mesh: NFKMesh?
    public let gaussians: NFKGaussianSplats?
}

/// One network of a staged pipeline: built from its checkpoint on first use, then kept while the pipeline
/// holds its stages resident, or released when its stage ends. Releasing waits for the GPU stream before
/// MLX's buffer cache is returned, since another model's run in flight may read a cached buffer.
final class NFKTrellisStage<Network>: @unchecked Sendable {
    private let build: () throws -> Network
    private var network: Network?
    private let lock = NSLock()
    let keepsResident: Bool

    init(keepsResident: Bool, build: @escaping () throws -> Network) {
        self.keepsResident = keepsResident
        self.build = build
    }

    /// Runs `body` on the network, building it first when it is not held. It throws where the current run was
    /// cancelled (``NFKMLXRunScope``).
    func use<T>(_ body: (Network) throws -> T) throws -> T {
        try NFKMLXRunScope.verify()
        let result = try { try body(held()) }()
        if !keepsResident {
            NFKMLXGPU.releaseCachedMemory()
        }
        try NFKMLXRunScope.verify()
        return result
    }

    private func held() throws -> Network {
        try lock.withLock {
            if let network {
                return network
            }
            let fresh = try build()
            if keepsResident {
                network = fresh
            }
            return fresh
        }
    }
}

/// The stages a model runs beside TRELLIS's own, planned with them.
struct NFKTrellisCompanionStages {
    var names = [String]()
    var footprints = [NFKMLXStageFootprint]()
}

/// A TRELLIS pipeline: the conditioner (DINOv2 for the image release, CLIP's text tower for the text
/// ones), the two flows, and the three decoders. Build one with `image(directoryURL:encoderWeightsURL:)` or
/// `text(directoryURL:imageReleaseDirectoryURL:textEncoderDirectoryURL:)`. Staged, a pipeline loads each
/// network for its stage and releases it after; resident, it keeps them all. Run it off the render
/// thread. Introduced in InferKit 0.4.0.
public final class NFKMLXTrellisPipeline: @unchecked Sendable {
    public let configuration: NFKMLXTrellisConfiguration
    public let structureSampling: NFKMLXTrellisSampling
    public let latentSampling: NFKMLXTrellisSampling
    /// Whether the networks stay loaded between stages.
    public let holdsStagesResident: Bool
    let imageEncoder: NFKTrellisStage<NFKMLXTrellisImageEncoder>?
    let textEncoder: NFKTrellisStage<NFKMLXSDTextEncoderNet>?
    let tokenizer: NFKMLXSDPromptTokenizer?
    let structureFlow: NFKTrellisStage<NFKMLXTrellisStructureFlow>
    let structureDecoder: NFKTrellisStage<NFKMLXTrellisStructureDecoder>
    let latentFlow: NFKTrellisStage<NFKMLXTrellisLatentFlow>
    let meshDecoder: NFKTrellisStage<NFKMLXTrellisMeshDecoder>
    let gaussianDecoder: NFKTrellisStage<NFKMLXTrellisGaussianDecoder>?
    /// How the mesh decoder's features become a surface: FlexiCubes for the TRELLIS releases, marching
    /// cubes over the averaged corner SDF for Hi3DGen.
    let surfaceExtraction: NFKTrellisSurfaceExtraction
    let latentMean: MLXArray
    let latentDeviation: MLXArray

    /// An image pipeline of random networks at `configuration`, which holds its stages resident: a test's
    /// or an example's run of the whole path without a release.
    public static func random(configuration: NFKMLXTrellisConfiguration) -> NFKMLXTrellisPipeline {
        NFKMLXTrellisPipeline(randomAt: configuration)
    }

    private init(randomAt configuration: NFKMLXTrellisConfiguration) {
        self.configuration = configuration
        structureSampling = .image
        latentSampling = .image
        holdsStagesResident = true
        imageEncoder = NFKTrellisStage(keepsResident: true) { try NFKMLXTrellis.imageEncoder(weightsURL: nil, configuration: configuration) }
        textEncoder = nil
        tokenizer = nil
        structureFlow = NFKTrellisStage(keepsResident: true) { try NFKMLXTrellis.structureFlow(weightsURL: nil, configuration: configuration) }
        structureDecoder = NFKTrellisStage(keepsResident: true) {
            try NFKMLXTrellis.structureDecoder(weightsURL: nil, configuration: configuration)
        }
        latentFlow = NFKTrellisStage(keepsResident: true) { try NFKMLXTrellis.latentFlow(weightsURL: nil, configuration: configuration) }
        meshDecoder = NFKTrellisStage(keepsResident: true) { try NFKMLXTrellis.meshDecoder(weightsURL: nil, configuration: configuration) }
        gaussianDecoder = NFKTrellisStage(keepsResident: true) {
            try NFKMLXTrellis.gaussianDecoder(weightsURL: nil, configuration: configuration)
        }
        latentMean = MLXArray.zeros([1, configuration.latentChannels])
        latentDeviation = MLXArray.ones([1, configuration.latentChannels])
        surfaceExtraction = .flexiCubes
    }

    /// `companions` are the stages the caller runs beside these: they join the plan, so the pipeline holds its
    /// stages resident only where every network fits together.
    init(release: NFKMLXTrellisRelease, encoderWeightsURL: URL?, textEncoderDirectoryURL: URL?, quantizationBits: Int?,
         residency: NFKMLXResidency, overrides: NFKMLXTrellisFlowWeights = NFKMLXTrellisFlowWeights(),
         surfaceExtraction: NFKTrellisSurfaceExtraction = .flexiCubes,
         companions: NFKTrellisCompanionStages = NFKTrellisCompanionStages(),
         budget: Int = NFKMLXResidencyBudget.current()) throws {
        let configuration = release.configuration
        self.configuration = configuration
        self.surfaceExtraction = surfaceExtraction
        structureSampling = release.structureSampling
        latentSampling = release.latentSampling
        let stages = release.stageBytes(textEncoderDirectoryURL: textEncoderDirectoryURL, encoderWeightsURL: encoderWeightsURL)
        let plan = try NFKMLXResidencyBudget.plan(stages.map { NFKMLXStageFootprint(bytes: $0.bytes) } + companions.footprints,
                                                  residency: residency, budget: budget)
        if !plan.holdsStagesResident {
            // A staged flow is packed as it loads, so it holds its packed size for its turn.
            let held = stages.map { stage in
                NFKMLXStageFootprint(bytes: stage.isFlow ? Self.packed(stage.bytes, bits: quantizationBits) : stage.bytes)
            }
            try NFKMLXResidencyBudget.verifyEachStageLoads(held + companions.footprints, plan: plan, budget: budget,
                                                           names: stages.map(\.name) + companions.names)
        }
        let resident = plan.holdsStagesResident
        holdsStagesResident = resident
        func quantized<Network: Module>(_ network: Network) throws -> Network {
            if let bits = quantizationBits {
                try NFKMLXQuantization.quantize(module: network, bits: bits, groupSize: NFKMLXLoadOptions.defaultQuantizationGroupSize)
            }
            return network
        }
        imageEncoder = encoderWeightsURL.map { url in
            NFKTrellisStage(keepsResident: resident) { try NFKMLXTrellis.imageEncoder(weightsURL: url, configuration: configuration) }
        }
        textEncoder = textEncoderDirectoryURL.map { directory in
            NFKTrellisStage(keepsResident: resident) {
                // The release is the whole CLIPModel, which carries the text projection; the pipeline reads the
                // last hidden states, as CLIPTextModel returns them.
                var tower = NFKMLXSDTextEncoderConfiguration.stableDiffusion15
                tower.projectionDimensions = 768
                return try NFKMLXSDTextEncoder.net(configuration: tower,
                                                   weightsURL: directory.appendingPathComponent("model.safetensors"), precision: .float32)
            }
        }
        tokenizer = try textEncoderDirectoryURL.map { try NFKMLXSDPromptTokenizer(directoryURL: $0) }
        let structureFlowURL = try overrides.structure ?? release.checkpoint("sparse_structure_flow_model")
        let structureDecoderURL = try release.checkpoint("sparse_structure_decoder")
        let latentFlowURL = try overrides.latent ?? release.checkpoint("slat_flow_model")
        let meshDecoderURL = try release.checkpoint("slat_decoder_mesh")
        let gaussianDecoderURL = release.hasCheckpoint("slat_decoder_gs") ? try release.checkpoint("slat_decoder_gs") : nil
        structureFlow = NFKTrellisStage(keepsResident: resident) {
            try quantized(NFKMLXTrellis.structureFlow(weightsURL: structureFlowURL, configuration: configuration))
        }
        structureDecoder = NFKTrellisStage(keepsResident: resident) {
            try NFKMLXTrellis.structureDecoder(weightsURL: structureDecoderURL, configuration: configuration)
        }
        latentFlow = NFKTrellisStage(keepsResident: resident) {
            try quantized(NFKMLXTrellis.latentFlow(weightsURL: latentFlowURL, configuration: configuration))
        }
        meshDecoder = NFKTrellisStage(keepsResident: resident) {
            try NFKMLXTrellis.meshDecoder(weightsURL: meshDecoderURL, configuration: configuration)
        }
        gaussianDecoder = gaussianDecoderURL.map { url in
            NFKTrellisStage(keepsResident: resident) {
                try NFKMLXTrellis.gaussianDecoder(weightsURL: url, configuration: configuration)
            }
        }
        latentMean = MLXArray(release.latentMean).reshaped([1, -1])
        latentDeviation = MLXArray(release.latentDeviation).reshaped([1, -1])
    }

    /// What `bytes` of float32 weights hold packed to `bits`, with a float32 scale and bias for each group of
    /// the default size; `bytes` where nothing is packed.
    static func packed(_ bytes: Int, bits: Int?) -> Int {
        guard let bits else { return bytes }
        let groupSize = NFKMLXLoadOptions.defaultQuantizationGroupSize
        return bytes * (bits * groupSize + 64) / (32 * groupSize)
    }

    /// The image release (`microsoft/TRELLIS-image-large`) from its directory and DINOv2 ViT-L/14 with
    /// registers (`dinov2_vitl14_reg4_pretrain.pth`, which the release loads through `torch.hub`).
    /// `quantizationBits` packs the two flows' linear layers; `residency` holds the stages resident or
    /// loads each for its stage (`.automatic` holds them where the memory budget allows).
    public static func image(directoryURL: URL, encoderWeightsURL: URL, quantizationBits: Int? = nil,
                             residency: NFKMLXResidency = .automatic,
                             flows: NFKMLXTrellisFlowWeights = NFKMLXTrellisFlowWeights()) throws -> NFKMLXTrellisPipeline {
        let release = try NFKMLXTrellisRelease(directoryURL: directoryURL, imageReleaseDirectoryURL: directoryURL)
        guard release.isImageConditioned else {
            throw NFKMLXError.unsupportedConfiguration("\(directoryURL.lastPathComponent) is a text release; build it with text(…)")
        }
        return try NFKMLXTrellisPipeline(release: release, encoderWeightsURL: encoderWeightsURL, textEncoderDirectoryURL: nil,
                                         quantizationBits: quantizationBits, residency: residency, overrides: flows)
    }

    /// A text release (`microsoft/TRELLIS-text-base`, `-large`, or `-xlarge`) from its directory, the image
    /// release's directory (which holds the decoders the text releases name), and CLIP ViT-L/14
    /// (`openai/clip-vit-large-patch14`: `model.safetensors`, `vocab.json`, `merges.txt`).
    public static func text(directoryURL: URL, imageReleaseDirectoryURL: URL, textEncoderDirectoryURL: URL,
                            quantizationBits: Int? = nil, residency: NFKMLXResidency = .automatic,
                            flows: NFKMLXTrellisFlowWeights = NFKMLXTrellisFlowWeights()) throws -> NFKMLXTrellisPipeline {
        let release = try NFKMLXTrellisRelease(directoryURL: directoryURL, imageReleaseDirectoryURL: imageReleaseDirectoryURL)
        guard !release.isImageConditioned else {
            throw NFKMLXError.unsupportedConfiguration("\(directoryURL.lastPathComponent) is an image release; build it with image(…)")
        }
        return try NFKMLXTrellisPipeline(release: release, encoderWeightsURL: nil, textEncoderDirectoryURL: textEncoderDirectoryURL,
                                         quantizationBits: quantizationBits, residency: residency, overrides: flows)
    }

    /// Whether the pipeline reads an image (else a prompt).
    public var isImageConditioned: Bool { imageEncoder != nil }

    /// The prepared RGB image the encoder reads (`imageSize` square, the release's 518), from straight RGBA8
    /// pixels. The object (the pixels whose alpha is above 0.8 of full, or the whole image where none is)
    /// covers at least 3 pixels on its longer side.
    public func preparedImage(rgba: [UInt8], width: Int, height: Int) -> [UInt8] {
        NFKTrellisImagePreparation.prepare(rgba: rgba, width: width, height: height, side: configuration.imageSize)
    }

    /// The condition and the unconditional condition for prepared pixels (`imageSize² × 3`): DINOv2's
    /// tokens and zeros.
    public func condition(prepared: [UInt8]) throws -> (condition: MLXArray, unconditional: MLXArray) {
        guard let imageEncoder else {
            throw NFKMLXError.unsupportedConfiguration("a text release reads a prompt, not an image")
        }
        let side = configuration.imageSize
        let image = MLXArray(prepared.map { Float($0) / 255 }).reshaped([1, side, side, 3])
        let condition = try imageEncoder.use { encoder -> MLXArray in
            let tokens = encoder(image)
            eval(tokens)
            return tokens
        }
        return (condition, MLXArray.zeros(like: condition))
    }

    /// The condition and the unconditional condition for a prompt: CLIP's last hidden states for the
    /// prompt and for the empty prompt, each padded to 77 tokens.
    public func condition(prompt: String) throws -> (condition: MLXArray, unconditional: MLXArray) {
        guard let textEncoder, let tokenizer else {
            throw NFKMLXError.unsupportedConfiguration("the image release reads an image, not a prompt")
        }
        return try textEncoder.use { net in
            let length = net.configuration.contextLength
            let condition = net.encode(tokenizer.tokens(for: prompt, contextLength: length)).hidden
            let unconditional = net.encode(tokenizer.tokens(for: "", contextLength: length)).hidden
            eval(condition, unconditional)
            return (condition, unconditional)
        }
    }

    /// The structure latent sampled from `noise` `[1, R, R, R, structureChannels]`.
    public func sampleStructure(noise: MLXArray, condition: MLXArray, unconditional: MLXArray,
                                sampling: NFKMLXTrellisSampling? = nil) throws -> MLXArray {
        try structureFlow.use { flow in
            (sampling ?? structureSampling).sample(noise, modulation: flow.wideModulation(at:)) { x, modulation, conditional in
                flow.velocity(x, modulation: modulation, condition: conditional ? condition : unconditional)
            }
        }
    }

    /// The occupancy logits `[1, 4R, 4R, 4R, 1]` of a structure latent.
    public func occupancy(_ structure: MLXArray) throws -> MLXArray {
        try structureDecoder.use { decoder in
            let logits = decoder(structure)
            eval(logits)
            return logits
        }
    }

    /// The normalized structured latent sampled from `noise` `[N, latentChannels]` on `voxels` `[N, 3]`.
    public func sampleLatent(noise: MLXArray, voxels: MLXArray, condition: MLXArray, unconditional: MLXArray,
                             sampling: NFKMLXTrellisSampling? = nil) throws -> MLXArray {
        let grid = NFKTrellisVoxelGrid(voxels, resolution: configuration.occupancyResolution)
        return try latentFlow.use { flow in
            (sampling ?? latentSampling).sample(noise, modulation: flow.wideModulation(at:)) { x, modulation, conditional in
                flow.velocity(x, grid: grid, modulation: modulation, condition: conditional ? condition : unconditional)
            }
        }
    }

    /// The structured latent denormalized with the release's per-channel mean and deviation.
    public func denormalized(_ latent: MLXArray) -> MLXArray {
        latent * latentDeviation + latentMean
    }

    /// The run after the condition: noise from `seed`, both stages, and the decoders `outputs` names.
    public func generate(condition: MLXArray, unconditional: MLXArray, seed: UInt64, outputs: NFKMLXTrellisOutputs = .all,
                         structureSampling: NFKMLXTrellisSampling? = nil, latentSampling: NFKMLXTrellisSampling? = nil) throws
        -> NFKMLXTrellisResult {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 2)
        let side = configuration.structureResolution
        let structureNoise = MLXRandom.normal([1, side, side, side, configuration.structureChannels], key: keys[0])
        // The structure and the latent stage take half of the reported progress each.
        let structure = try NFKMLXRunScope.part(0, of: 2) {
            try sampleStructure(noise: structureNoise, condition: condition, unconditional: unconditional,
                                sampling: structureSampling)
        }
        let voxels = NFKMLXTrellisStructureDecoder.occupiedVoxels(try occupancy(structure)[0])
        guard voxels.dim(0) > 0 else {
            throw NFKMLXError.unsupportedConfiguration("the structure stage left no voxel occupied")
        }
        let latentNoise = MLXRandom.normal([voxels.dim(0), configuration.latentChannels], key: keys[1])
        let latent = denormalized(try NFKMLXRunScope.part(1, of: 2) {
            try sampleLatent(noise: latentNoise, voxels: voxels, condition: condition, unconditional: unconditional,
                             sampling: latentSampling)
        })
        eval(latent)
        return try decode(latent: latent, voxels: voxels, outputs: outputs)
    }

    /// The mesh and the Gaussians of a denormalized structured latent on `voxels`.
    public func decode(latent: MLXArray, voxels: MLXArray, outputs: NFKMLXTrellisOutputs = .all) throws -> NFKMLXTrellisResult {
        let grid = NFKTrellisVoxelGrid(voxels, resolution: configuration.occupancyResolution)
        var gaussians: NFKGaussianSplats?
        var mesh: NFKMesh?
        if outputs.contains(.gaussians) {
            guard let gaussianDecoder else {
                throw NFKMLXError.unsupportedConfiguration("the release carries no Gaussian decoder")
            }
            gaussians = try gaussianDecoder.use { decoder in
                try NFKTrellisExport.splats(decoder.gaussians(decoder.features(latent, grid: grid), grid: grid))
            }
        }
        if outputs.contains(.mesh) {
            let extraction = surfaceExtraction
            let surface = try meshDecoder.use { decoder -> NFKTrellisSurface in
                let (features, fine) = decoder.features(latent, grid: grid)
                return extraction.surface(coordinates: fine.coordinates, features: features.asArray(Float.self),
                                          resolution: fine.resolution)
            }
            mesh = try NFKTrellisExport.mesh(surface)
        }
        return NFKMLXTrellisResult(voxels: voxels, latent: latent, mesh: mesh, gaussians: gaussians)
    }
}

/// The surface extraction a release's mesh decoder feeds.
enum NFKTrellisSurfaceExtraction: Sendable {
    /// TRELLIS: FlexiCubes over the corner SDFs, deformations, and weights.
    case flexiCubes
    /// Hi3DGen: marching cubes over the averaged corner SDF, each vertex moved by the deformed grid.
    case marchingCubes

    func surface(coordinates: [Int32], features: [Float], resolution: Int) -> NFKTrellisSurface {
        switch self {
        case .flexiCubes:
            return NFKTrellisFlexiCubes.surface(coordinates: coordinates, features: features, resolution: resolution)
        case .marchingCubes:
            return NFKHi3DGenSurface.surface(coordinates: coordinates, features: features, resolution: resolution)
        }
    }
}

/// The decoders' frame (z up) into glTF's (y up, the object facing +z): (x, y, z) → (x, z, −y), a
/// quarter turn about x, as the release's GLB export turns its mesh.
enum NFKTrellisExport {
    static func mesh(_ surface: NFKTrellisSurface) throws -> NFKMesh {
        var positions = [Float](repeating: 0, count: surface.positions.count)
        var colors = [Float](repeating: 0, count: surface.vertexCount * 3)
        for vertex in 0 ..< surface.vertexCount {
            positions[vertex * 3] = surface.positions[vertex * 3]
            positions[vertex * 3 + 1] = surface.positions[vertex * 3 + 2]
            positions[vertex * 3 + 2] = -surface.positions[vertex * 3 + 1]
            for c in 0 ..< 3 {
                colors[vertex * 3 + c] = surface.colors[vertex * 6 + c]
            }
        }
        let data = { (values: [Float]) in values.withUnsafeBufferPointer { Data(buffer: $0) } }
        return try NFKMesh(positions: data(positions), normals: nil, colors: data(colors), textureCoordinates: nil,
                           indices: surface.triangles.withUnsafeBufferPointer { Data(buffer: $0) })
    }

    static func splats(_ gaussians: NFKTrellisGaussians) throws -> NFKGaussianSplats {
        let raw = gaussians.positions.asArray(Float.self)
        let rawRotations = gaussians.rotations.asArray(Float.self)
        let count = raw.count / 3
        var positions = [Float](repeating: 0, count: raw.count)
        var rotations = [Float](repeating: 0, count: rawRotations.count)
        let half = Float(0.5).squareRoot()
        for index in 0 ..< count {
            positions[index * 3] = raw[index * 3]
            positions[index * 3 + 1] = raw[index * 3 + 2]
            positions[index * 3 + 2] = -raw[index * 3 + 1]
            // (√½, −√½, 0, 0) ⊗ q: the same quarter turn applied to the orientation.
            let (w, x, y, z) = (rawRotations[index * 4], rawRotations[index * 4 + 1], rawRotations[index * 4 + 2], rawRotations[index * 4 + 3])
            rotations[index * 4] = half * (w + x)
            rotations[index * 4 + 1] = half * (x - w)
            rotations[index * 4 + 2] = half * (y + z)
            rotations[index * 4 + 3] = half * (z - y)
        }
        let data = { (values: [Float]) in values.withUnsafeBufferPointer { Data(buffer: $0) } }
        return try NFKGaussianSplats(positions: data(positions), scales: data(gaussians.scales.asArray(Float.self)),
                                     rotations: data(rotations), opacities: data(gaussians.opacities.asArray(Float.self)),
                                     colors: data(gaussians.colors.asArray(Float.self)))
    }
}

/// A release directory's `pipeline.json` and checkpoint configurations, checked against what the port
/// reads.
struct NFKMLXTrellisRelease {
    let configuration: NFKMLXTrellisConfiguration
    let structureSampling: NFKMLXTrellisSampling
    let latentSampling: NFKMLXTrellisSampling
    let latentMean: [Float]
    let latentDeviation: [Float]
    let isImageConditioned: Bool
    private let checkpoints: [String: URL]

    static let imageReleasePrefix = "JeffreyXiang/TRELLIS-image-large/"

    init(directoryURL: URL, imageReleaseDirectoryURL: URL) throws {
        let pipeline = try Self.json(directoryURL.appendingPathComponent("pipeline.json"))
        guard let args = pipeline["args"] as? [String: Any], let models = args["models"] as? [String: String],
              let normalization = args["slat_normalization"] as? [String: [Double]],
              let mean = normalization["mean"], let deviation = normalization["std"] else {
            throw NFKMLXError.weightsMismatch("pipeline.json names no models or structured-latent normalization")
        }
        var checkpoints = [String: URL]()
        for (name, path) in models {
            checkpoints[name] = path.hasPrefix(Self.imageReleasePrefix)
                ? imageReleaseDirectoryURL.appendingPathComponent(String(path.dropFirst(Self.imageReleasePrefix.count)))
                : directoryURL.appendingPathComponent(path)
        }
        self.checkpoints = checkpoints
        latentMean = mean.map(Float.init)
        latentDeviation = deviation.map(Float.init)
        isImageConditioned = args["image_cond_model"] != nil
        if isImageConditioned {
            guard args["image_cond_model"] as? String == "dinov2_vitl14_reg" else {
                throw NFKMLXError.unsupportedConfiguration("the image conditioner is \(args["image_cond_model"] ?? "unnamed"), not dinov2_vitl14_reg")
            }
        } else {
            guard args["text_cond_model"] as? String == "openai/clip-vit-large-patch14" else {
                throw NFKMLXError.unsupportedConfiguration("the text conditioner is \(args["text_cond_model"] ?? "unnamed"), not CLIP ViT-L/14")
            }
        }
        structureSampling = try Self.sampling(args["sparse_structure_sampler"])
        latentSampling = try Self.sampling(args["slat_sampler"])

        var configuration = NFKMLXTrellisConfiguration()
        let structure = try Self.arguments(checkpoints, "sparse_structure_flow_model", name: "SparseStructureFlowModel")
        let latent = try Self.arguments(checkpoints, "slat_flow_model", name: "SLatFlowModel")
        for (args, patch) in [(structure, 1), (latent, 2)] {
            guard args["pe_mode"] as? String ?? "ape" == "ape", args["patch_size"] as? Int == patch,
                  !(args["share_mod"] as? Bool ?? false), args["qk_rms_norm"] as? Bool == true,
                  args["in_channels"] as? Int == 8, args["out_channels"] as? Int == 8, args["mlp_ratio"] as? Int ?? 4 == 4 else {
                throw NFKMLXError.unsupportedConfiguration("a flow sets a positional mode, patch, shared modulation, or width the port does not read")
            }
        }
        guard let width = structure["model_channels"] as? Int, latent["model_channels"] as? Int == width,
              let blocks = structure["num_blocks"] as? Int, latent["num_blocks"] as? Int == blocks,
              let condition = structure["cond_channels"] as? Int, latent["cond_channels"] as? Int == condition,
              let io = latent["io_block_channels"] as? [Int], io.count == 1, let ioBlocks = latent["num_io_res_blocks"] as? Int,
              structure["resolution"] as? Int == 16, latent["resolution"] as? Int == 64 else {
            throw NFKMLXError.unsupportedConfiguration("the two flows differ in width, depth, or condition, which the port holds in common, or a flow names no residual-block geometry")
        }
        let heads = structure["num_heads"] as? Int ?? width / 64
        configuration.flowWidth = width
        configuration.flowBlocks = blocks
        configuration.flowHeads = heads
        configuration.flowHidden = width * 4
        configuration.conditionWidth = condition
        configuration.crossAttentionHeadNorm = structure["qk_rms_norm_cross"] as? Bool ?? false
        configuration.latentCrossAttentionHeadNorm = latent["qk_rms_norm_cross"] as? Bool ?? false
        configuration.latentFlowIOWidth = io[0]
        configuration.latentFlowIOBlocks = ioBlocks
        let decoder = try Self.arguments(checkpoints, "slat_decoder_mesh", name: "SLatMeshDecoder")
        guard decoder["model_channels"] as? Int == configuration.decoderWidth, decoder["num_blocks"] as? Int == configuration.decoderBlocks,
              decoder["attn_mode"] as? String == "swin", decoder["window_size"] as? Int == configuration.decoderWindow,
              (decoder["representation_config"] as? [String: Any])?["use_color"] as? Bool == true else {
            throw NFKMLXError.unsupportedConfiguration("the mesh decoder is not the 768-wide swin decoder with colors the port reads")
        }
        self.configuration = configuration
    }

    /// One network's name and the bytes it holds at float32, and whether it is a flow, which a packed load
    /// quantizes.
    struct StageBytes {
        let name: String
        let bytes: Int
        var isFlow = false
    }

    /// The bytes each network holds at float32: twice its half-precision checkpoint, and the conditioner's.
    func stageBytes(textEncoderDirectoryURL: URL?, encoderWeightsURL: URL?) -> [StageBytes] {
        func size(_ url: URL?) -> Int {
            guard let url, let attributes = try? FileManager.default.attributesOfItem(atPath: url.path) else { return 0 }
            return (attributes[.size] as? NSNumber)?.intValue ?? 0
        }
        func network(_ name: String, _ model: String, isFlow: Bool = false) -> StageBytes {
            StageBytes(name: name, bytes: 2 * size(try? checkpoint(model)), isFlow: isFlow)
        }
        return [
            StageBytes(name: "DINOv2", bytes: size(encoderWeightsURL)),
            // The text tower is a quarter of the whole CLIP checkpoint.
            StageBytes(name: "CLIP", bytes: size(textEncoderDirectoryURL?.appendingPathComponent("model.safetensors")) / 4),
            network("the structure flow", "sparse_structure_flow_model", isFlow: true),
            network("the structure decoder", "sparse_structure_decoder"),
            network("the latent flow", "slat_flow_model", isFlow: true),
            network("the mesh decoder", "slat_decoder_mesh"),
            network("the Gaussian decoder", "slat_decoder_gs"),
        ]
    }

    func hasCheckpoint(_ name: String) -> Bool { checkpoints[name] != nil }

    func checkpoint(_ name: String) throws -> URL {
        guard let base = checkpoints[name] else {
            throw NFKMLXError.weightsMismatch("pipeline.json names no \(name)")
        }
        return base.appendingPathExtension("safetensors")
    }

    static func json(_ url: URL) throws -> [String: Any] {
        guard let data = try? Data(contentsOf: url), let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.weightsMismatch("\(url.lastPathComponent) is missing or not a JSON object")
        }
        return object
    }

    static func arguments(_ checkpoints: [String: URL], _ model: String, name: String) throws -> [String: Any] {
        guard let base = checkpoints[model] else {
            throw NFKMLXError.weightsMismatch("pipeline.json names no \(model)")
        }
        let config = try json(base.appendingPathExtension("json"))
        guard config["name"] as? String == name, let args = config["args"] as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(model) is \(config["name"] ?? "unnamed"), not \(name)")
        }
        return args
    }

    static func sampling(_ value: Any?) throws -> NFKMLXTrellisSampling {
        guard let sampler = value as? [String: Any], sampler["name"] as? String == "FlowEulerGuidanceIntervalSampler",
              let params = sampler["params"] as? [String: Any], let interval = params["cfg_interval"] as? [Double], interval.count == 2 else {
            throw NFKMLXError.unsupportedConfiguration("a sampler is not FlowEulerGuidanceIntervalSampler with a guidance interval")
        }
        if let sigma = (sampler["args"] as? [String: Any])?["sigma_min"] as? Double, sigma != 1e-5 {
            throw NFKMLXError.unsupportedConfiguration("the sampler's sigma_min is \(sigma), not 1e-5")
        }
        var sampling = NFKMLXTrellisSampling()
        sampling.steps = params["steps"] as? Int ?? 25
        sampling.guidance = Float(params["cfg_strength"] as? Double ?? 5)
        sampling.guidanceInterval = interval[0] ... interval[1]
        sampling.rescale = params["rescale_t"] as? Double ?? 1
        return sampling
    }
}
