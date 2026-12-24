//
//  NFKMLXMIDI3DBackend.swift
//  InferKitMLX
//
//  MIDI-3D as an InferKit backend: a photograph and its segmentation in, the scene's objects under
//  NFKOutputMeshes and their merged mesh under NFKOutputMesh out. The factories build the release from a
//  directory or a download, and register it by name.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// Request parameter keys a MIDI-3D backend reads. Introduced in InferKit 0.4.0.
@objc(NFKMLXMIDI3DParameterKey)
public final class NFKMLXMIDI3DParameterKey: NSObject {
    /// NSNumber (integer): the sampling steps (50 when absent).
    @objc public static let steps = "midi3DSteps"
    /// NSNumber (float): the guidance strength against the zero conditions (7 when absent); a strength of 1
    /// or less runs without guidance.
    @objc public static let guidance = "midi3DGuidance"
    /// NSNumber (integer): the extraction's grid depth, each read having 2^depth + 1 points a side (8 when
    /// absent, 2 to 9).
    @objc public static let octreeDepth = "midi3DOctreeDepth"
    /// NSNumber (Boolean): grows the image about objects near its border before conditioning, as the release
    /// script's `--do-image-padding` does (off when absent).
    @objc public static let padsImage = "midi3DPadsImage"
}

/// MIDI-3D as an InferKit backend. Build one through ``NFKMLXMIDI3DFactory``. Introduced in InferKit 0.4.0.
///
/// @discussion The backend reads the photograph under `NFKInputImage` and its segmentation under
/// `NFKInputMask`: a label map of the photograph's size whose luminance (Pillow's `L` of its color) names
/// each pixel's object, 0 for none. Every distinct nonzero label is one object, in ascending label order.
/// A backend holding a ``segmentation`` reads phrases under `NFKInputPrompt` in place of a mask and builds the
/// label map from them, as the release's demo does.
/// The objects come back under `NFKOutputMeshes` in that order, each in the scene's frame, and merged under
/// `NFKOutputMesh`. Parameters: `NFKParameterSeed` (42 when absent), the ``NFKMLXMIDI3DParameterKey`` keys,
/// and, where the pipeline holds adapters, `NFKParameterAdapterStrengths`.
@objc(NFKMLXMIDI3DBackend)
public final class NFKMLXMIDI3DBackend: NSObject, NFKInferenceBackend {
    public let pipeline: NFKMLXMIDI3DPipeline
    private let lock = NSLock()

    init(pipeline: NFKMLXMIDI3DPipeline) {
        self.pipeline = pipeline
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { NFKMLXMIDI3DFactory.modelName }
    /// Whether the networks stay loaded between runs (else each loads for its stage).
    @objc public var holdsStagesResident: Bool { pipeline.holdsStagesResident }
    /// How many transformer blocks each pass reads from the release; 0 where every block is held.
    @objc public var streamedBlockCount: Int { pipeline.streamedBlockCount }

    /// The grounded segmentation that labels a photograph from phrases when a request carries no mask; nil
    /// requires a mask. Introduced in InferKit 0.4.0.
    @objc public var segmentation: NFKMLXGroundedSegmentation? {
        get { segmentationLock.withLock { heldSegmentation } }
        set { segmentationLock.withLock { heldSegmentation = newValue } }
    }
    private var heldSegmentation: NFKMLXGroundedSegmentation?
    private let segmentationLock = NSLock()

    @objc public var supportedInputKeys: Set<String> {
        segmentation == nil ? [NFKInputImage, NFKInputMask] : [NFKInputImage, NFKInputMask, NFKInputPrompt]
    }
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputMeshes, NFKOutputMesh] }
    @objc public var supportedParameterKeys: Set<String> {
        NFKMLXDiTAdapters.parameterKeys([NFKParameterSeed, NFKMLXMIDI3DParameterKey.steps, NFKMLXMIDI3DParameterKey.guidance,
                                         NFKMLXMIDI3DParameterKey.octreeDepth, NFKMLXMIDI3DParameterKey.padsImage],
                                        holding: pipeline.adapterStrengths)
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    private func compute(_ request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXRunLimits.verify(request, reading: supportedParameterKeys)
        guard let imageValue = request.input(forKey: NFKInputImage) else {
            throw NFKMLXError.unsupportedInput
        }
        let image = try NFKMLXImageBridge.rgbBytes(from: imageValue, colorSpace: CGColorSpaceCreateDeviceRGB())
        let labels = try self.labels(request, image: image)
        guard labels.width == image.width, labels.height == image.height else {
            throw NFKMLXError.unsupportedConfiguration(
                "MIDI-3D's segmentation is \(labels.width) × \(labels.height) and its photograph \(image.width) × \(image.height)")
        }
        func number(_ key: String) throws -> NSNumber? { try NFKObject3DParameters.number(key, of: request) }
        var sampling = pipeline.sampling
        if let steps = try number(NFKMLXMIDI3DParameterKey.steps) { sampling.steps = max(1, steps.intValue) }
        if let guidance = try number(NFKMLXMIDI3DParameterKey.guidance) { sampling.guidance = guidance.floatValue }
        let depth = try number(NFKMLXMIDI3DParameterKey.octreeDepth)?.intValue ?? NFKMIDI3DSurface.defaultOctreeDepth
        let pads = try number(NFKMLXMIDI3DParameterKey.padsImage)?.boolValue ?? false
        let seed = try number(NFKParameterSeed)?.uint64Value ?? 42
        let strengths = try NFKMLXAdapterRun.strengths(for: request, loaded: pipeline.adapterStrengths)
        let meshes = try lock.withLock { () -> [NFKMesh] in
            try NFKMLXRunScope.verify()
            let condition = try pipeline.condition(rgb: image.bytes, labels: labels.bytes, width: image.width, height: image.height,
                                                   padsImage: pads)
            // The held adapters read the run's strengths as each step builds its graph.
            let latents = try NFKMLXAdapterRun.$strengths.withValue(strengths) {
                try pipeline.sample(noise: pipeline.noise(seed: seed, objects: condition.objects), condition: condition, sampling: sampling)
            }
            return try pipeline.meshes(latents: latents, octreeDepth: depth)
        }
        return NFKInferenceResult(outputs: [NFKOutputMeshes: meshes, NFKOutputMesh: try NFKMLXMIDI3DPipeline.merged(meshes)])
    }

    /// The request's label map, or the one ``segmentation`` builds from its phrases.
    private func labels(_ request: NFKInferenceRequest, image: (bytes: [UInt8], width: Int, height: Int)) throws
        -> (bytes: [UInt8], width: Int, height: Int) {
        if let maskValue = request.input(forKey: NFKInputMask) {
            return try NFKMLXMIDI3DFactory.labels(from: maskValue)
        }
        guard let segmentation, let prompt = request.input(forKey: NFKInputPrompt) else {
            throw NFKMLXError.unsupportedInput
        }
        let phrases = try NFKMLXGroundedSegmentation.phrases(prompt)
        return (try segmentation.luminanceLabels(rgb: image.bytes, width: image.width, height: image.height, phrases: phrases),
                image.width, image.height)
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        NFKMLXRunScope.submit { try self.runInference(for: request) }
    }
}

/// Delivers an asynchronous factory's result across the detached task.
private final class NFKMIDI3DCompletion: @unchecked Sendable {
    let handler: ((any NFKInferenceBackend)?, Error?) -> Void
    init(_ handler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) { self.handler = handler }
    func call(_ backend: (any NFKInferenceBackend)?, _ error: Error?) { handler(backend, error) }
}

/// MIDI-3D's factories, registration, and release facts. Introduced in InferKit 0.4.0.
@objc(NFKMLXMIDI3DFactory)
public final class NFKMLXMIDI3DFactory: NSObject {
    /// The registry name: `midi-3d`.
    @objc public static let modelName = "midi-3d"
    /// The release's repository.
    @objc public static let repo = "VAST-AI/MIDI-3D"
    /// The pinned revision.
    @objc public static let revision = "194c4af7479412b28ac5d20bf2467e3c30054150"

    // MARK: Local factories

    /// The release from its directory, at float32.
    @objc(backendWithDirectoryURL:residency:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, options: NFKMLXTripoSGLoadOptions(residency: residency))
    }

    /// The release from its directory at `precision`, its transformer's linear layers packed to
    /// `quantizationBits` (2, 3, 4, 5, 6, or 8) as they are read; 0 keeps them at `precision`.
    @objc(backendWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXTripoSGPrecision,
                               quantizationBits: Int) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL,
                    options: NFKMLXTripoSGLoadOptions(residency: residency, precision: precision,
                                                      quantizationBits: quantizationBits > 0 ? quantizationBits : nil))
    }

    /// The release from its directory at float32 with LoRA adapters held beside the transformer, each a
    /// diffusers safetensors file at the strength in `strengths` at its index. A request sets each one's
    /// strength through `NFKParameterAdapterStrengths`, an array in the order of `adapterURLs`. A transformer
    /// holding adapters holds every block.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the counts differ or the residency streams the
    ///   transformer, and `NFKMLXError.loRANotApplicable` when an adapter does not fit the transformer.
    @objc(backendWithDirectoryURL:residency:adapterURLs:strengths:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency, adapterURLs: [URL],
                               strengths: [NSNumber]) throws -> any NFKInferenceBackend {
        let adapters = try NFKMLXDiTAdapters.adapters(adapterURLs, strengths: strengths).map {
            NFKMLXTripoSGAdapter(url: $0.url, strength: $0.strength)
        }
        return try backend(directoryURL: directoryURL, options: NFKMLXTripoSGLoadOptions(residency: residency, adapters: adapters))
    }

    /// The release from its directory at float32, holding `segmentation`, so a request may carry phrases under
    /// `NFKInputPrompt` in place of a segmentation under `NFKInputMask`. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:segmentation:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency,
                               segmentation: NFKMLXGroundedSegmentation) throws -> any NFKInferenceBackend {
        let backend = try backend(directoryURL: directoryURL, options: NFKMLXTripoSGLoadOptions(residency: residency))
        backend.segmentation = segmentation
        return backend
    }

    static func backend(directoryURL: URL, options: NFKMLXTripoSGLoadOptions) throws -> NFKMLXMIDI3DBackend {
        NFKMLXMIDI3DBackend(pipeline: try NFKMLXMIDI3DPipeline(directoryURL: directoryURL, options: options))
    }

    // MARK: Download factories

    /// Downloads the release (`repo` at `revision`; nil for the pinned one) into `cacheDirectoryURL` (nil for
    /// the default cache), then builds at float32. Blocking on the network; run off the render thread.
    @objc(backendWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func backend(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try backend(directoryURL: try download(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL),
                        options: NFKMLXTripoSGLoadOptions(residency: residency))
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:residency:)``: downloads on a
    /// background task, then builds and delivers the backend (or an error) to `completionHandler`.
    @objc(backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func backend(repo: String?, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        let handler = NFKMIDI3DCompletion(completionHandler)
        Task.detached(priority: .userInitiated) {
            do {
                handler.call(try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: residency), nil)
            } catch {
                handler.call(nil, error)
            }
        }
    }

    static var components: [NFKMLXReleaseComponent] {
        func weights(_ folder: String, _ base: String) -> [String] {
            ["\(folder)/\(base).safetensors", "\(folder)/\(base).safetensors.index.json"]
        }
        return [
            NFKMLXReleaseComponent(required: ["model_index.json", "scheduler/scheduler_config.json",
                                              "feature_extractor_1/preprocessor_config.json",
                                              "feature_extractor_2/preprocessor_config.json"]),
            NFKMLXReleaseComponent(required: ["transformer/config.json"], weights: weights("transformer", "diffusion_pytorch_model")),
            NFKMLXReleaseComponent(required: ["vae/config.json"], weights: weights("vae", "diffusion_pytorch_model")),
            NFKMLXReleaseComponent(required: ["image_encoder_1/config.json"], weights: weights("image_encoder_1", "model")),
            NFKMLXReleaseComponent(required: ["image_encoder_2/config.json"], weights: weights("image_encoder_2", "model")),
        ]
    }

    static func download(repo: String?, revision: String?, cacheDirectoryURL: URL?) throws -> URL {
        try NFKMLXReleaseDownload.directory(repo: repo ?? self.repo, revision: revision ?? (repo == nil ? self.revision : nil),
                                            cacheDirectoryURL: cacheDirectoryURL, components: components)
    }

    /// The precision an `NFKModelPrecision*` load option names: float32 when none; `checkpoint` is the
    /// release's stored bfloat16.
    static func precision(named name: String?) throws -> NFKMLXTripoSGPrecision {
        switch name {
        case nil, NFKModelPrecisionFloat32: return .float32
        case NFKModelPrecisionBFloat16, NFKModelPrecisionCheckpoint: return .bfloat16
        case NFKModelPrecisionFloat16: return .float16
        case let other?:
            throw NFKMLXError.unsupportedConfiguration("\(modelName) loads at float32, bfloat16, or float16, not \(other)")
        }
    }

    // MARK: Segmentation

    /// The label of each pixel of a segmentation: Pillow's `L` of its color,
    /// `(19595 · r + 38470 · g + 7471 · b + 32768) >> 16`, which keeps a gray level and maps a palette color as
    /// the release's `convert("L")` does. A gray image is read in its own color space and an RGB one in its
    /// own, so no color management moves a label.
    static func labels(from value: Any) throws -> (bytes: [UInt8], width: Int, height: Int) {
        let cf = value as CFTypeRef
        if CFGetTypeID(cf) == CGImage.typeID {
            let image = cf as! CGImage
            let space = image.colorSpace
            if space?.model == .monochrome, let space {
                return try grayBytes(image, space: space)
            }
            let own = space?.model == .indexed ? space?.baseColorSpace : space
            let rgb = try NFKMLXImageBridge.rgbBytes(from: image, colorSpace: own ?? CGColorSpaceCreateDeviceRGB())
            return (luminance(rgb.bytes), rgb.width, rgb.height)
        }
        let rgb = try NFKMLXImageBridge.rgbBytes(from: value, colorSpace: CGColorSpaceCreateDeviceRGB())
        return (luminance(rgb.bytes), rgb.width, rgb.height)
    }

    static func luminance(_ rgb: [UInt8]) -> [UInt8] {
        (0 ..< rgb.count / 3).map { index in
            let r = UInt32(rgb[index * 3]), g = UInt32(rgb[index * 3 + 1]), b = UInt32(rgb[index * 3 + 2])
            return UInt8((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16)
        }
    }

    private static func grayBytes(_ image: CGImage, space: CGColorSpace) throws -> (bytes: [UInt8], width: Int, height: Int) {
        let (width, height) = (image.width, image.height)
        var bytes = [UInt8](repeating: 0, count: width * height)
        let drawn = bytes.withUnsafeMutableBytes { raw -> Bool in
            guard let context = CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width,
                                          space: space, bitmapInfo: CGImageAlphaInfo.none.rawValue) else {
                return false
            }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else {
            throw NFKMLXError.unsupportedConfiguration("MIDI-3D reads an 8-bit gray segmentation; this one's color space draws no such bitmap")
        }
        return (bytes, width, height)
    }

    // MARK: Registry

    /// Registers the release with `NFKMLXModelRegistry` under `midi-3d`. The location is the release directory
    /// a catalog download fills. `NFKModelLoadOptionResidency` holds the stages, `NFKModelLoadOptionPrecision`
    /// names float32, bfloat16, or float16, `NFKModelLoadOptionQuantizationBits` (with
    /// `NFKModelLoadOptionQuantizationGroupSize`) packs the transformer's linear layers as they are read, and
    /// `NFKModelLoadOptionAdapters` holds LoRA adapters beside the transformer.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName,
                                     consumes: [NFKModelLoadOptionResidency, NFKModelLoadOptionPrecision, NFKModelLoadOptionQuantizationBits,
                                                NFKModelLoadOptionQuantizationGroupSize, NFKModelLoadOptionAdapters]) { location, options in
            var loadOptions = NFKMLXTripoSGLoadOptions(residency: options.residency, precision: try precision(named: options.precisionName),
                                                       quantizationBits: options.quantizationBits)
            loadOptions.quantizationGroupSize = options.quantizationGroupSize
            loadOptions.adapters = try options.adapters().map { NFKMLXTripoSGAdapter(url: $0.url, strength: $0.strength) }
            let directory = try location ?? download(repo: nil, revision: nil, cacheDirectoryURL: nil)
            return try backend(directoryURL: directory, options: loadOptions)
        }
    }
}
