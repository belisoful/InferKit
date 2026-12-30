//
//  NFKMLXSPAR3DBackend.swift
//  InferKitMLX
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN

// MARK: - Request options

/// The output keys the SPAR3D backend adds to the core's. Introduced in InferKit 0.4.0.
@objc(NFKMLXSPAR3DOutputKey)
public final class NFKMLXSPAR3DOutputKey: NSObject {
    /// The RENI++ environment map, present where `NFKMLXStableFast3DParameterKey.estimateIllumination` is
    /// set: a `CGImage` 128 pixels wide and 64 high, an equirectangular map with z up in the reference's
    /// frame, its components float32 in the extended linear sRGB color space (radiance, unbounded above).
    @objc public static let environmentMap = "NFKMLXOutputEnvironmentMap"
}

/// One SPAR3D run's settings. Introduced in InferKit 0.4.0.
public struct NFKMLXSPAR3DOptions: Sendable {
    public var textureResolution: Int = 1024
    public var threshold: Float = 9.5
    /// The framing's scale: the square crop's side is the foreground box's longer side times this ratio.
    public var foregroundRatio: Double = 1.3
    public var textureFormat: String = NFKMeshTextureMIMETypePNG
    public var estimateIllumination: Bool = false
    public var guidanceScale: Float = 3
    /// The seed of the point diffusion model's noise.
    public var seed: UInt64 = 0
    public init() {}
    public static let `default` = NFKMLXSPAR3DOptions()

    /// The mesh's settings, which Stable Fast 3D's geometry reads.
    var mesh: NFKMLXStableFast3DOptions {
        var options = NFKMLXStableFast3DOptions()
        options.textureResolution = textureResolution
        options.threshold = threshold
        options.textureFormat = textureFormat
        return options
    }
}

/// One SPAR3D reconstruction. Introduced in InferKit 0.4.0.
public struct NFKMLXSPAR3DReconstruction {
    public let mesh: NFKMesh
    /// The points the reconstruction conditioned on, in the mesh's frame: the diffusion model's sample with
    /// its box normalized, or the caller's own.
    public let points: NFKPointCloud
    public let materials: (roughness: Float, metallic: Float)
    /// The environment map `[64, 128, 3]`, packed, where the run estimated it.
    public let environmentMap: [Float]?
}

// MARK: - The staged model

/// SPAR3D's three stages and the grid, as one run reads them.
final class NFKMLXSPAR3DModel: @unchecked Sendable {
    let configuration: NFKMLXSPAR3DConfiguration
    let grid: NFKMLXTetrahedralGrid
    let staging: NFKMLXStagedModel
    let pointDiffusion: NFKMLXStage<NFKMLXSPAR3DPointDiffusionNet>
    let reconstruction: NFKMLXStage<NFKMLXSPAR3DNet>
    let estimators: NFKMLXStage<NFKMLXSPAR3DEstimatorNet>
    let schedule: NFKMLXSPAR3DSchedule

    init(configuration: NFKMLXSPAR3DConfiguration, grid: NFKMLXTetrahedralGrid, resident: Bool,
         pointDiffusion: @escaping () throws -> NFKMLXSPAR3DPointDiffusionNet,
         reconstruction: @escaping () throws -> NFKMLXSPAR3DNet,
         estimators: @escaping () throws -> NFKMLXSPAR3DEstimatorNet) {
        self.configuration = configuration
        self.grid = grid
        staging = NFKMLXStagedModel(resident: resident)
        self.pointDiffusion = NFKMLXStage(pointDiffusion)
        self.reconstruction = NFKMLXStage(reconstruction)
        self.estimators = NFKMLXStage(estimators)
        schedule = NFKMLXSPAR3DSchedule(trainingSteps: configuration.trainingSteps, samplingSteps: configuration.samplingSteps)
    }

    /// Loads the three stages now, for a resident release, so a misfit surfaces at construction and the
    /// first run pays no load.
    func loadResident() throws {
        try staging.use(pointDiffusion) { _ in }
        try staging.use(reconstruction) { _ in }
        try staging.use(estimators) { _ in }
    }

    /// The whole run from straight RGBA8 pixels: the framing and `prepare_image`, the point diffusion
    /// model's sample (unless `points` holds the caller's own, `[count · 6]` in the reference's frame), the
    /// reconstruction and its bake, the materials, and the illumination where the options ask for it.
    func reconstruct(rgba: [UInt8], width: Int, height: Int, points callerPoints: [Float]?,
                     options: NFKMLXSPAR3DOptions) throws -> NFKMLXSPAR3DReconstruction {
        try NFKMLXSPAR3D.verifyFraming(rgba: rgba, width: width, height: height, foregroundRatio: options.foregroundRatio)
        let reconstructionConfiguration = configuration.reconstruction
        let (color, mask) = NFKMLXSPAR3D.conditioning(rgba: rgba, width: width, height: height, side: reconstructionConfiguration.imageSize,
                                                      foregroundRatio: options.foregroundRatio,
                                                      background: reconstructionConfiguration.background)
        let images = color.expandedDimensions(axis: 0), masks = mask.expandedDimensions(axis: 0)
        return try staging.exclusively {
            let channels = configuration.pointChannels
            let points: [Float]
            if let callerPoints {
                points = callerPoints
            } else {
                let noise = MLXRandom.normal([1, configuration.pointCount, channels], key: MLXRandom.key(options.seed))
                let sample = try staging.use(pointDiffusion) { net in
                    try NFKMLXSPAR3D.samplePoints(net: net, condition: net.condition(images), noise: noise, schedule: schedule,
                                                  guidanceScale: options.guidanceScale)
                }
                points = NFKMLXSPAR3D.normalizedBox(sample, count: configuration.pointCount, channels: channels)
            }
            let pointArray = MLXArray(points).reshaped([1, points.count / channels, channels])
            let (baked, triplaneTokens) = try staging.use(reconstruction) { net -> (NFKMLXStableFast3DGeometry.Baked?, MLXArray) in
                let tokens = net.triplaneTokens(imageTokens: net.imageTokens(images), pointTokens: net.pointTokens(pointArray))
                let sceneCode = net.sceneCodes(tokens)[0]
                eval(tokens, sceneCode)
                try NFKMLXRunScope.verify()
                let baked = try NFKMLXStableFast3DGeometry.baked(fields: NFKSF3DNetworkFields(net: net, sceneCode: sceneCode),
                                                                 configuration: reconstructionConfiguration, grid: grid,
                                                                 options: options.mesh)
                return (baked, tokens)
            }
            let (materials, environment) = try staging.use(estimators) { net -> (NFKMLXSPAR3DMaterials, MLXArray?) in
                let materials = net.materials(images, masks: masks)
                let environment = options.estimateIllumination ? net.illumination(triplaneTokens)[0] : nil
                eval(materials.roughness, materials.metallic)
                if let environment { eval(environment) }
                return (materials, environment)
            }
            let roughness = materials.roughness[0].item(Float.self), metallic = materials.metallic[0].item(Float.self)
            let mesh = try NFKMLXStableFast3DGeometry.finished(baked, roughness: roughness, metallic: metallic)
            return NFKMLXSPAR3DReconstruction(mesh: mesh, points: try NFKMLXSPAR3D.pointCloud(points, channels: channels),
                                              materials: (roughness, metallic), environmentMap: environment?.asArray(Float.self))
        }
    }
}

// MARK: - Backend

/// SPAR3D as an InferKit backend: an image under `NFKInputImage` in, a textured `NFKMesh` under
/// `NFKOutputMesh` and the points it conditioned on under `NFKOutputPointCloud` out. A point cloud under
/// `NFKInputPointCloud`, in the mesh's frame with colors, takes the place of the diffusion model's sample,
/// the release's way to edit a reconstruction through its points. Introduced in InferKit 0.4.0.
@objc(NFKMLXSPAR3DBackend)
public final class NFKMLXSPAR3DBackend: NSObject, NFKInferenceBackend {

    let model: NFKMLXSPAR3DModel
    private let identifier: String

    init(model: NFKMLXSPAR3DModel, identifier: String) {
        self.model = model
        self.identifier = identifier
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }

    @objc public var supportedParameterKeys: Set<String> {
        [NFKMLXStableFast3DParameterKey.textureResolution, NFKMLXStableFast3DParameterKey.threshold,
         NFKMLXStableFast3DParameterKey.foregroundRatio, NFKMLXStableFast3DParameterKey.textureFormat,
         NFKMLXStableFast3DParameterKey.estimateIllumination, NFKParameterGuidanceScale, NFKParameterSeed]
    }
    @objc public var supportedInputKeys: Set<String> { [NFKInputImage, NFKInputPointCloud] }
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputMesh, NFKOutputPointCloud, NFKMLXSPAR3DOutputKey.environmentMap] }

    /// Whether the three stages stay loaded between runs.
    public var holdsStagesResident: Bool { model.staging.resident }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    private func compute(_ request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXRunLimits.verify(request, reading: supportedParameterKeys)
        guard let value = request.input(forKey: NFKInputImage) else {
            throw NFKMLXError.unsupportedInput
        }
        let options = try Self.options(from: request)
        var points: [Float]? = nil
        if let given = request.input(forKey: NFKInputPointCloud) {
            guard let cloud = given as? NFKPointCloud else {
                throw NFKMLXError.unsupportedConfiguration("NFKInputPointCloud holds an NFKPointCloud")
            }
            points = try NFKMLXSPAR3D.referencePoints(cloud)
        }
        let image = try NFKMLXImageBridge.rgbaBytes(from: value, colorSpace: CGColorSpaceCreateDeviceRGB())
        let reconstruction = try model.reconstruct(rgba: image.bytes, width: image.width, height: image.height, points: points,
                                                   options: options)
        var outputs: [String: Any] = [NFKOutputMesh: reconstruction.mesh, NFKOutputPointCloud: reconstruction.points]
        if let environment = reconstruction.environmentMap {
            let rows = model.configuration.environmentResolution
            outputs[NFKMLXSPAR3DOutputKey.environmentMap] = try Self.environmentImage(environment, width: 2 * rows, height: rows)
        }
        return NFKInferenceResult(outputs: outputs)
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        NFKMLXRunScope.submit { try self.runInference(for: request) }
    }

    /// An environment map of packed RGB radiance as a float image, alpha skipped.
    static func environmentImage(_ radiance: [Float], width: Int, height: Int) throws -> CGImage {
        guard radiance.count == width * height * 3 else {
            throw NFKMLXError.unsupportedConfiguration("an environment map of \(width) by \(height) holds \(width * height * 3) floats, not \(radiance.count)")
        }
        var texels = [Float](repeating: 1, count: width * height * 4)
        for texel in 0 ..< width * height {
            for channel in 0 ..< 3 { texels[texel * 4 + channel] = radiance[texel * 3 + channel] }
        }
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.floatComponents.rawValue
                                    | CGBitmapInfo.byteOrder32Little.rawValue)
        guard let space = CGColorSpace(name: CGColorSpace.extendedLinearSRGB),
              let provider = CGDataProvider(data: texels.withUnsafeBufferPointer { Data(buffer: $0) } as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 32, bitsPerPixel: 128,
                                  bytesPerRow: width * 16, space: space, bitmapInfo: info, provider: provider,
                                  decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
            throw NFKMLXError.unsupportedConfiguration("the environment map does not make a float image")
        }
        return image
    }

    static func options(from request: NFKInferenceRequest) throws -> NFKMLXSPAR3DOptions {
        let shared = try NFKMLXStableFast3DBackend.options(from: request, foregroundRatios: NFKMLXSPAR3D.foregroundRatios)
        var options = NFKMLXSPAR3DOptions.default
        options.textureResolution = shared.textureResolution
        options.textureFormat = shared.textureFormat
        options.estimateIllumination = shared.estimateIllumination
        options.seed = shared.seed
        if request.parameter(forKey: NFKMLXStableFast3DParameterKey.threshold) != nil { options.threshold = shared.threshold }
        if request.parameter(forKey: NFKMLXStableFast3DParameterKey.foregroundRatio) != nil {
            options.foregroundRatio = shared.foregroundRatio
        }
        if let value = try NFKObject3DParameters.number(NFKParameterGuidanceScale, of: request, in: 0 ... 100) {
            options.guidanceScale = value.floatValue
        }
        return options
    }
}

// MARK: - Factories and loading

/// SPAR3D (Stability AI's Stable Point-Aware 3D) as an InferKit backend, and its registration for the
/// Objective-C path. Introduced in InferKit 0.4.0.
@objc(NFKMLXSPAR3D)
public final class NFKMLXSPAR3D: NSObject {

    /// The registry name the model builds under.
    @objc public static let modelName = "spar3d"
    /// The release repository and the revision the port is measured at.
    @objc public static let repository = "stabilityai/stable-point-aware-3d"
    @objc public static let revision = "5699918cb34f55cd7d828493d2725f3038313761"
    /// The checkpoint's file name in the release.
    @objc public static let weightsFileName = "model.safetensors"
    /// The tetrahedral grid's file name. The release's code repository holds it; the weights repository does
    /// not. It is Stable Fast 3D's grid, byte for byte.
    @objc public static let gridFileName = NFKMLXStableFast3D.gridFileName
    /// The grid's address, at the code repository's commit the port is measured at.
    @objc public static let gridURL = URL(string: "https://raw.githubusercontent.com/Stability-AI/stable-point-aware-3d/fdc311b16809e6a8adc2f5a3407ebb3db1a95bd1/load/tets/160_tets.npz")!

    /// The checkpoint prefixes each stage reads.
    static let pointDiffusionPrefixes = ["pdiff_camera_embedder.", "pdiff_image_tokenizer.", "pdiff_backbone."]
    static let reconstructionPrefixes = ["camera_embedder.", "image_tokenizer.", "point_embedder.", "tokenizer.", "backbone.",
                                         "post_processor.", "decoder."]
    static let estimatorPrefixes = ["image_estimator.", "global_estimator."]

    // MARK: Networks

    /// The point diffusion network with the checkpoint's `pdiff_*` tensors loaded; nil weights is the random
    /// initialization. `dtype` converts every floating tensor as it loads, and `quantizationBits` packs the
    /// linear layers whose input width is a multiple of `groupSize`.
    public static func pointDiffusionNetwork(weightsURL: URL?, configuration: NFKMLXSPAR3DConfiguration = .released,
                                             castingTo dtype: DType? = nil, quantizationBits: Int? = nil,
                                             groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize) throws -> NFKMLXSPAR3DPointDiffusionNet {
        try prepared(NFKMLXSPAR3DPointDiffusionNet(configuration), weightsURL: weightsURL, prefixes: pointDiffusionPrefixes,
                     configuration: configuration, castingTo: dtype, quantizationBits: quantizationBits, groupSize: groupSize)
    }

    /// The reconstruction network with its checkpoint tensors loaded, as ``pointDiffusionNetwork(weightsURL:configuration:castingTo:quantizationBits:groupSize:)`` loads its own.
    public static func reconstructionNetwork(weightsURL: URL?, configuration: NFKMLXSPAR3DConfiguration = .released,
                                             castingTo dtype: DType? = nil, quantizationBits: Int? = nil,
                                             groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize) throws -> NFKMLXSPAR3DNet {
        try prepared(NFKMLXSPAR3DNet(configuration), weightsURL: weightsURL, prefixes: reconstructionPrefixes,
                     configuration: configuration, castingTo: dtype, quantizationBits: quantizationBits, groupSize: groupSize)
    }

    /// The material and illumination estimators with their checkpoint tensors loaded, as
    /// ``pointDiffusionNetwork(weightsURL:configuration:castingTo:quantizationBits:groupSize:)`` loads its own.
    public static func estimatorNetwork(weightsURL: URL?, configuration: NFKMLXSPAR3DConfiguration = .released,
                                        castingTo dtype: DType? = nil, quantizationBits: Int? = nil,
                                        groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize) throws -> NFKMLXSPAR3DEstimatorNet {
        try prepared(NFKMLXSPAR3DEstimatorNet(configuration), weightsURL: weightsURL, prefixes: estimatorPrefixes,
                     configuration: configuration, castingTo: dtype, quantizationBits: quantizationBits, groupSize: groupSize)
    }

    private static func prepared<Net: Module>(_ net: Net, weightsURL: URL?, prefixes: [String], configuration: NFKMLXSPAR3DConfiguration,
                                              castingTo dtype: DType?, quantizationBits: Int?, groupSize: Int) throws -> Net {
        if let bits = quantizationBits {
            guard (2 ... 8).contains(bits) else {
                throw NFKMLXError.unsupportedConfiguration("a packed load takes 2 to 8 bits, not \(bits)")
            }
            // MLX's quantizer aborts the process on any other group size.
            guard [32, 64, 128].contains(groupSize) else {
                throw NFKMLXError.unsupportedConfiguration("a packed load takes a group size of 32, 64, or 128, not \(groupSize)")
            }
        }
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL, prefixes: prefixes, configuration: configuration, castingTo: dtype)
        } else if let dtype {
            net.update(parameters: net.parameters().mapValues { $0.asType(dtype) })
        }
        if let bits = quantizationBits {
            try NFKMLXQuantization.quantize(module: net, bits: bits, groupSize: groupSize)
        }
        return net
    }

    // MARK: Backends

    /// Builds a SPAR3D backend from the release's checkpoint (`model.safetensors`) and the tetrahedral grid
    /// (`160_tets.npz`). A nil `weightsURL` builds random weights (`isReady` is true). Run inference off the
    /// render thread.
    @objc(backendWithWeightsURL:gridURL:error:)
    public static func backend(weightsURL: URL?, gridURL: URL) throws -> any NFKInferenceBackend {
        try backend(weightsURL: weightsURL, grid: try NFKMLXTetrahedralGrid(contentsOf: gridURL))
    }

    /// Builds from a checkpoint and a grid already read, such as `NFKMLXTetrahedralGrid.lattice(divisions:)`.
    @objc(backendWithWeightsURL:grid:error:)
    public static func backend(weightsURL: URL?, grid: NFKMLXTetrahedralGrid) throws -> any NFKInferenceBackend {
        try backend(weightsURL: weightsURL, grid: grid, options: NFKMLXLoadOptions())
    }

    /// Builds from a directory holding the checkpoint and the grid side by side.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(weightsURL: directoryURL.appendingPathComponent(weightsFileName),
                    gridURL: directoryURL.appendingPathComponent(gridFileName))
    }

    /// Downloads the checkpoint from Hugging Face and the grid from its code repository into the cache,
    /// then builds. Blocking on the network; run off the render thread. A nil `revision` reads the measured
    /// one. The release is gated: the Hugging Face token has to belong to an account that accepted its
    /// terms.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let weights = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsFileName, revision: revision ?? self.revision,
                                                        cacheDirectoryURL: cacheDirectoryURL)
            return try backend(weightsURL: weights, gridURL: try downloadedGrid(cacheDirectoryURL: cacheDirectoryURL))
        }
    }

    /// The asynchronous form of the download factory: downloads on a background queue, then builds and
    /// delivers the backend (or an error) to `completionHandler`.
    @objc(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        let handler = NFKSF3DCompletion(completionHandler)
        Task.detached(priority: .userInitiated) {
            do {
                handler.call(try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL), nil)
            } catch {
                handler.call(nil, error)
            }
        }
    }

    /// The backend at the load options' residency, precision, and packing. The stages' footprints come from
    /// the checkpoint's header at the precision they load at; without weights the stages stay resident.
    static func backend(weightsURL: URL?, grid: NFKMLXTetrahedralGrid, options: NFKMLXLoadOptions,
                        budget: Int = NFKMLXResidencyBudget.current()) throws -> NFKMLXSPAR3DBackend {
        let configuration = NFKMLXSPAR3DConfiguration.released
        // float32 is the load without a cast: the float32 release with Alpha-CLIP's float16 tower widened.
        let dtype = try options.cast(of: modelName, offering: [NFKModelPrecisionBFloat16: .bfloat16],
                                     reading: [NFKModelPrecisionFloat32])
        let bits = options.quantizationBits, groupSize = options.quantizationGroupSize
        if bits != nil && options.residency == .streamed {
            throw NFKMLXError.unsupportedConfiguration("a packed SPAR3D holds every block; load it resident, staged, or automatic")
        }
        var resident = true
        if let weightsURL {
            let footprints = try stageFootprints(weightsURL: weightsURL, holding: dtype ?? .float32)
            let plan = try NFKMLXResidencyBudget.plan(footprints, residency: options.residency, budget: budget)
            if !plan.holdsStagesResident {
                try NFKMLXResidencyBudget.verifyEachStageLoads(footprints, plan: plan, budget: budget,
                                                               names: ["point diffusion", "reconstruction", "estimators"])
            }
            resident = plan.holdsStagesResident
        }
        let model = NFKMLXSPAR3DModel(configuration: configuration, grid: grid, resident: resident,
                                      pointDiffusion: {
                                          try pointDiffusionNetwork(weightsURL: weightsURL, configuration: configuration, castingTo: dtype,
                                                                    quantizationBits: bits, groupSize: groupSize)
                                      },
                                      reconstruction: {
                                          try reconstructionNetwork(weightsURL: weightsURL, configuration: configuration, castingTo: dtype,
                                                                    quantizationBits: bits, groupSize: groupSize)
                                      },
                                      estimators: {
                                          try estimatorNetwork(weightsURL: weightsURL, configuration: configuration, castingTo: dtype,
                                                               quantizationBits: bits, groupSize: groupSize)
                                      })
        if weightsURL != nil && resident {
            try model.loadResident()
        }
        return NFKMLXSPAR3DBackend(model: model, identifier: modelName)
    }

    /// Each stage's bytes at `dtype`, read from the checkpoint's header: the point diffusion model, the
    /// reconstruction network, and the estimators, in run order. A stage holds no streamable layers: each is
    /// a few gigabytes at float32 and loads on its own on the smallest machine the catalog lists.
    static func stageFootprints(weightsURL: URL, holding dtype: DType) throws -> [NFKMLXStageFootprint] {
        let widths = ["F64": 8, "F32": 4, "F16": 2, "BF16": 2]
        let entries = try NFKMLXSafetensors.entries(inFile: weightsURL)
        return [pointDiffusionPrefixes, reconstructionPrefixes, estimatorPrefixes].map { prefixes in
            let bytes = entries.reduce(0) { total, item in
                guard prefixes.contains(where: item.key.hasPrefix), !droppedKey(item.key) else { return total }
                let stored = item.value.byteCount
                guard let width = widths[item.value.dtype] else { return total + stored }
                return total + stored / width * dtype.size
            }
            return NFKMLXStageFootprint(bytes: bytes)
        }
    }

    /// Registers SPAR3D (`spar3d`) with `NFKMLXModelRegistry`. The location is the release directory a
    /// catalog download fills (the grid comes from the cache's URL downloads when the directory does not
    /// hold it) or the checkpoint itself. `NFKModelLoadOptionResidency` holds or stages the three networks,
    /// `NFKModelLoadOptionPrecision` `bfloat16` converts the release as it loads and `checkpoint` keeps the
    /// float32 run, and `NFKModelLoadOptionQuantizationBits` packs the linear layers.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName, consumes: [NFKModelLoadOptionResidency, NFKModelLoadOptionPrecision,
                                                                NFKModelLoadOptionQuantizationBits,
                                                                NFKModelLoadOptionQuantizationGroupSize]) { location, options in
            let files = try releaseFiles(at: location)
            return try backend(weightsURL: files.weights, grid: try NFKMLXTetrahedralGrid(contentsOf: files.grid), options: options)
        }
    }

    /// The checkpoint and the grid for a registry location: a directory holding the checkpoint (and the grid,
    /// or a cache whose URL downloads hold it), or the checkpoint file.
    static func releaseFiles(at location: URL?) throws -> (weights: URL, grid: URL) {
        guard let location else {
            throw NFKMLXError.weightsMismatch("SPAR3D needs its release directory, which holds \(weightsFileName)")
        }
        var isDirectory: ObjCBool = false
        FileManager.default.fileExists(atPath: location.path, isDirectory: &isDirectory)
        let directory = isDirectory.boolValue ? location : location.deletingLastPathComponent()
        let weights = isDirectory.boolValue ? directory.appendingPathComponent(weightsFileName) : location
        let beside = directory.appendingPathComponent(gridFileName)
        if FileManager.default.fileExists(atPath: beside.path) {
            return (weights, beside)
        }
        // The cache keeps a repository's snapshot at <cache>/<org>/<name>/<revision> and a URL download
        // under <cache>/@url.
        var root = directory
        for _ in 0 ..< 3 { root = root.deletingLastPathComponent() }
        for root in [root, NFKHFHub.defaultCacheDirectoryURL()] {
            for url in [gridURL, NFKMLXStableFast3D.gridURL] {
                if let cached = NFKHFHub(cacheDirectoryURL: root).localURL(for: url, fileName: nil),
                   FileManager.default.fileExists(atPath: cached.path) {
                    return (weights, cached)
                }
            }
        }
        throw NFKMLXError.weightsMismatch("the tetrahedral grid \(gridFileName) is not beside \(weightsFileName) or downloaded")
    }

    /// The grid in the cache's URL downloads, fetched first when it is not there.
    static func downloadedGrid(cacheDirectoryURL: URL?) throws -> URL {
        let hub = NFKMLXHub.hub(cacheDirectoryURL: cacheDirectoryURL)
        guard let local = hub.localURL(for: gridURL, fileName: nil) else {
            throw NFKMLXError.weightsMismatch("the cache has no place for \(gridURL.absoluteString)")
        }
        if !FileManager.default.fileExists(atPath: local.path) {
            try FileManager.default.createDirectory(at: local.deletingLastPathComponent(), withIntermediateDirectories: true)
            try hub.fetch(gridURL, toFileURL: local)
        }
        return local
    }

    // MARK: Weights

    /// Loads the checkpoint tensors under `prefixes` into `net`.
    ///
    /// Both DINOv2 tokenizers' position embeddings are resized from the 518-pixel training grid to the
    /// conditioning size, as the release's `interpolate_pos_encoding` resizes them on every forward.
    /// Alpha-CLIP's fused input projection takes `NFKCLIPAttention`'s names, and the beta heads' nested lists
    /// take their module names (`NFKSF3DBetaHead.moduleKey(_:)`). Convolution weights move from PyTorch's
    /// layout to MLX's. The float16 tensors of the Alpha-CLIP tower load as float32 unless `dtype` names
    /// another type: the reference's CPU run reads them at float32.
    public static func loadWeights<Net: Module>(into net: Net, from url: URL, prefixes: [String],
                                                configuration: NFKMLXSPAR3DConfiguration = .released,
                                                castingTo dtype: DType? = nil) throws {
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: url) { key in
            prefixes.contains(where: key.hasPrefix) && !droppedKey(key)
        }
        let grid = configuration.reconstruction.patchGrid
        let positionKeys: Set<String> = ["image_tokenizer.model.embeddings.position_embeddings",
                                         "pdiff_image_tokenizer.model.embeddings.position_embeddings"]
        let target = dtype ?? .float32
        let arrays = checkpoint.arrays.map { key, value -> (String, MLXArray) in
            var value = value
            var name = NFKSF3DBetaHead.moduleKey(key)
            if positionKeys.contains(key) && value.dim(1) != grid * grid + 1 {
                value = NFKMLXStableFast3D.resizedPositionEmbeddings(value, grid: grid)
            } else if checkpoint.needsConvTranspose && value.ndim == 4 && key != "tokenizer.embeddings" {
                value = value.transposed(0, 2, 3, 1)
            }
            if key.hasSuffix(".attn.in_proj.weight") {
                name = String(key.dropLast("in_proj.weight".count)) + "in_proj_weight"
            } else if key.hasSuffix(".attn.in_proj.bias") {
                name = String(key.dropLast("in_proj.bias".count)) + "in_proj_bias"
            }
            if [.float32, .float16, .bfloat16].contains(value.dtype) && value.dtype != target {
                value = value.asType(target)
            }
            return (name, value)
        }
        try NFKMLXWeights.apply(arrays, to: net)
    }

    /// Whether the forward never reads a checkpoint tensor: the mask tokens, the bounding boxes, the
    /// renderer's background, and Alpha-CLIP's text tower.
    static func droppedKey(_ key: String) -> Bool {
        if ["bbox", "renderer.bbox", "background.env_color", "image_tokenizer.model.embeddings.mask_token",
            "pdiff_image_tokenizer.model.embeddings.mask_token"].contains(key) {
            return true
        }
        return key.hasPrefix("image_estimator.model.") && !key.hasPrefix("image_estimator.model.visual.")
    }

    // MARK: Preparation

    /// The foreground ratios the framing takes: the crop's side as a multiple of the object's longer side.
    static let foregroundRatios = 1.0 ... 4.0

    /// Refuses a ratio outside ``foregroundRatios``, and one above the release's 1.3 that frames an object of
    /// the image in a square past ``NFKObject3DFraming/maximumSide``.
    static func verifyFraming(rgba: [UInt8], width: Int, height: Int, foregroundRatio: Double) throws {
        try NFKObject3DParameters.verify(foregroundRatio, in: foregroundRatios, named: NFKMLXStableFast3DParameterKey.foregroundRatio)
        let objectSide = NFKMLXStableFast3D.objectSide(rgba: rgba, width: width, height: height)
        let side = Double(objectSide) * foregroundRatio
        guard side <= NFKObject3DFraming.maximumSide || foregroundRatio <= NFKMLXSPAR3DOptions.default.foregroundRatio else {
            throw NFKMLXError.unsupportedConfiguration(
                String(format: "%@ at %g frames an object of %ld pixels in a square of %.0f, past the %.0f it takes; use a smaller image or a ratio of at most %g",
                       NFKMLXStableFast3DParameterKey.foregroundRatio, foregroundRatio, objectSide, side, NFKObject3DFraming.maximumSide,
                       max(NFKMLXSPAR3DOptions.default.foregroundRatio, NFKObject3DFraming.maximumSide / Double(max(objectSide, 1)))))
        }
    }

    /// The conditioning image and its mask, `[side, side, 3]` and `[side, side, 1]`, from straight RGBA8
    /// pixels: the demo's `foreground_crop` (a square of the foreground box's longer side times
    /// `foregroundRatio` around its center, transparent black outside the image; an opaque image is used as
    /// it is), the release's `prepare_image` (Pillow's default resize to `side`, the composite on
    /// `background`), and the model's antialiased resize to `side`.
    public static func conditioning(rgba: [UInt8], width: Int, height: Int, side: Int, foregroundRatio: Double,
                                    background: Float) -> (color: MLXArray, mask: MLXArray) {
        let framed = NFKMLXStableFast3D.cropped(rgba: rgba, width: width, height: height) { $0 * foregroundRatio }
        let resized = NFKMLXStableFast3D.pilResized(framed.pixels, width: framed.width, height: framed.height, to: side)
        let values = MLXArray(resized.map { Float($0) / 255 }).reshaped([side, side, 4])
        let mask = values[0..., 0..., 3 ..< 4]
        let color = NFKMLXStableFast3D.lerp(MLXArray(background), values[0..., 0..., 0 ..< 3], weight: mask)
        return (NFKMLXTripoSR.resizeAntialiased(color, side: side), NFKMLXTripoSR.resizeAntialiased(mask, side: side))
    }

    // MARK: Points

    /// The points `[count · channels]` in the reference's frame as a cloud in the mesh's frame: each position
    /// turned as the mesh's export turns its vertices, `(x, y, z) → (y, z, x)`, the colors kept.
    static func pointCloud(_ points: [Float], channels: Int) throws -> NFKPointCloud {
        let count = points.count / channels
        var positions = [Float](), colors = [Float]()
        positions.reserveCapacity(count * 3)
        colors.reserveCapacity(count * 3)
        for point in 0 ..< count {
            let base = point * channels
            positions += [points[base + 1], points[base + 2], points[base]]
            colors += [points[base + 3], points[base + 4], points[base + 5]]
        }
        func data(_ values: [Float]) -> Data { values.withUnsafeBufferPointer { Data(buffer: $0) } }
        return try NFKPointCloud(positions: data(positions), normals: nil, colors: data(colors))
    }

    /// A caller's cloud in the mesh's frame as the reference's points, `[count · 6]`: each position turned
    /// back, `(X, Y, Z) → (Z, X, Y)`, then its color.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a cloud without points or colors.
    static func referencePoints(_ cloud: NFKPointCloud) throws -> [Float] {
        guard cloud.count > 0, cloud.colors != nil else {
            throw NFKMLXError.unsupportedConfiguration("SPAR3D conditions on a cloud of at least one point with colors")
        }
        var out = [Float]()
        out.reserveCapacity(Int(cloud.count) * 6)
        for index in 0 ..< cloud.count {
            let p = cloud.position(at: index), c = cloud.color(at: index)
            out += [p.z, p.x, p.y, c.x, c.y, c.z]
        }
        return out
    }
}
