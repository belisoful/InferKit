//
//  NFKMLXTripoSGBackend.swift
//  InferKitMLX
//
//  TripoSG as an InferKit backend: an image (and for scribble a prompt) in, a mesh under NFKOutputMesh
//  out. The factories build either release from a directory or a download, and register both by name.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// Request parameter keys a TripoSG backend reads. Introduced in InferKit 0.4.0.
@objc(NFKMLXTripoSGParameterKey)
public final class NFKMLXTripoSGParameterKey: NSObject {
    /// NSNumber (integer): the sampling steps (50 for the image release, 16 for scribble).
    @objc public static let steps = "tripoSGSteps"
    /// NSNumber (float): the guidance strength against the zero condition (7 for the image release, 0 for
    /// scribble); a strength of 1 or less runs without guidance.
    @objc public static let guidance = "tripoSGGuidance"
    /// NSString: the surface extraction, ``extractionDualMarchingCubes`` or
    /// ``extractionHierarchicalMarchingCubes`` (the image release's default is dual marching cubes, scribble's
    /// hierarchical).
    @objc public static let extraction = "tripoSGExtraction"
    /// NSNumber (integer): the extraction's octree depth, the finest grid having 2^depth cells a side (9 for
    /// the image release, 8 for scribble).
    @objc public static let octreeDepth = "tripoSGOctreeDepth"
    /// NSNumber (float): scribble's text cross-attention scale (1 when absent).
    @objc public static let promptConfidence = "tripoSGPromptConfidence"
    /// NSNumber (float): scribble's image cross-attention scale (0.4 when absent).
    @objc public static let scribbleConfidence = "tripoSGScribbleConfidence"
    /// NSNumber (integer): the face count the mesh is simplified to, as the release's `simplify_mesh` does it:
    /// close vertices welded, then edges collapsed by quadric error (`-[NFKMesh meshBySimplifyingToFaceCount:error:]`).
    /// Absent or not positive keeps the extracted mesh, as does a mesh with no more faces than the count.
    @objc public static let faces = "tripoSGFaces"

    /// The ``extraction`` value for the octree refinement with dual marching cubes.
    @objc public static let extractionDualMarchingCubes = "dualMarchingCubes"
    /// The ``extraction`` value for the hierarchical grid with marching cubes.
    @objc public static let extractionHierarchicalMarchingCubes = "hierarchicalMarchingCubes"
}

/// TripoSG as an InferKit backend. Build one through ``NFKMLXTripoSGFactory``. Introduced in InferKit 0.4.0.
///
/// @discussion The image release reads `NFKInputImage`; scribble reads `NFKInputImage` (the scribble) and
/// `NFKInputPrompt`. The mesh comes back under `NFKOutputMesh`. Parameters: `NFKParameterSeed` (42 when
/// absent), the ``NFKMLXTripoSGParameterKey`` keys, and, where the pipeline holds adapters,
/// `NFKParameterAdapterStrengths` (an array in load order).
@objc(NFKMLXTripoSGBackend)
public final class NFKMLXTripoSGBackend: NSObject, NFKInferenceBackend {
    public let pipeline: NFKMLXTripoSGPipeline
    private let identifier: String
    private let lock = NSLock()

    init(pipeline: NFKMLXTripoSGPipeline, identifier: String) {
        self.pipeline = pipeline
        self.identifier = identifier
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }
    /// Whether the networks stay loaded between runs (else each loads for its stage).
    @objc public var holdsStagesResident: Bool { pipeline.holdsStagesResident }
    /// How many transformer blocks each pass reads from the release; 0 where every block is held.
    @objc public var streamedBlockCount: Int { pipeline.streamedBlockCount }

    @objc public var supportedInputKeys: Set<String> {
        pipeline.variant == .scribble ? [NFKInputImage, NFKInputPrompt] : [NFKInputImage]
    }
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputMesh] }
    @objc public var supportedParameterKeys: Set<String> {
        let common: Set<String> = [NFKParameterSeed, NFKMLXTripoSGParameterKey.steps, NFKMLXTripoSGParameterKey.guidance,
                                   NFKMLXTripoSGParameterKey.extraction, NFKMLXTripoSGParameterKey.octreeDepth,
                                   NFKMLXTripoSGParameterKey.faces]
        let keys = NFKMLXDiTAdapters.parameterKeys(common, holding: pipeline.adapterStrengths)
        guard pipeline.variant == .scribble else { return keys }
        return keys.union([NFKMLXTripoSGParameterKey.promptConfidence, NFKMLXTripoSGParameterKey.scribbleConfidence])
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    private func compute(_ request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXRunLimits.verify(request, reading: supportedParameterKeys)
        guard let value = request.input(forKey: NFKInputImage) else {
            throw NFKMLXError.unsupportedInput
        }
        let prompt = request.input(forKey: NFKInputPrompt) as? String
        if pipeline.variant == .scribble && prompt == nil {
            throw NFKMLXError.unsupportedInput
        }
        let image = try NFKMLXImageBridge.rgbaBytes(from: value, colorSpace: CGColorSpaceCreateDeviceRGB())
        func number(_ key: String) throws -> NSNumber? { try NFKObject3DParameters.number(key, of: request) }
        var sampling = pipeline.sampling
        if let steps = try number(NFKMLXTripoSGParameterKey.steps) { sampling.steps = max(1, steps.intValue) }
        if let guidance = try number(NFKMLXTripoSGParameterKey.guidance) { sampling.guidance = guidance.floatValue }
        var (extraction, depth) = pipeline.defaultExtraction
        if let name = request.parameter(forKey: NFKMLXTripoSGParameterKey.extraction) {
            switch name as? String {
            case NFKMLXTripoSGParameterKey.extractionDualMarchingCubes: extraction = .dualMarchingCubes
            case NFKMLXTripoSGParameterKey.extractionHierarchicalMarchingCubes: extraction = .hierarchicalMarchingCubes
            default:
                throw NFKMLXError.unsupportedConfiguration("TripoSG extracts by \(NFKMLXTripoSGParameterKey.extractionDualMarchingCubes) or "
                                                           + "\(NFKMLXTripoSGParameterKey.extractionHierarchicalMarchingCubes), not \(name)")
            }
        }
        if let value = try number(NFKMLXTripoSGParameterKey.octreeDepth) { depth = value.intValue }
        guard (5 ... 10).contains(depth) else {
            throw NFKMLXError.unsupportedConfiguration("TripoSG's octree depth is 5 to 10, not \(depth)")
        }
        let promptConfidence = try number(NFKMLXTripoSGParameterKey.promptConfidence)?.floatValue ?? 1
        let scribbleConfidence = try number(NFKMLXTripoSGParameterKey.scribbleConfidence)?.floatValue ?? 0.4
        let faces = try number(NFKMLXTripoSGParameterKey.faces)?.intValue ?? 0
        guard faces >= 0 else {
            throw NFKMLXError.unsupportedConfiguration("\(NFKMLXTripoSGParameterKey.faces) takes 0 or more, not \(faces)")
        }
        let seed = try number(NFKParameterSeed)?.uint64Value ?? 42
        let strengths = try NFKMLXAdapterRun.strengths(for: request, loaded: pipeline.adapterStrengths)
        let mesh = try lock.withLock { () -> NFKMesh in
            try NFKMLXRunScope.verify()
            let condition = NFKMLXTripoSGCondition(image: try pipeline.imageCondition(rgba: image.bytes, width: image.width, height: image.height),
                                                   text: try prompt.map { try pipeline.textCondition(prompt: $0) })
            // The held adapters read the run's strengths as each step builds its graph.
            let latents = try NFKMLXAdapterRun.$strengths.withValue(strengths) {
                try pipeline.sample(noise: pipeline.noise(seed: seed), condition: condition, sampling: sampling,
                                    promptConfidence: promptConfidence, scribbleConfidence: scribbleConfidence)
            }
            let mesh = try pipeline.mesh(latents: latents, extraction: extraction, octreeDepth: depth)
            return faces > 0 ? try mesh.simplified(toFaceCount: UInt(faces)) : mesh
        }
        return NFKInferenceResult(outputs: [NFKOutputMesh: mesh])
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        NFKMLXRunScope.submit { try self.runInference(for: request) }
    }
}

/// Delivers an asynchronous factory's result across the detached task.
private final class NFKTripoSGCompletion: @unchecked Sendable {
    let handler: ((any NFKInferenceBackend)?, Error?) -> Void
    init(_ handler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) { self.handler = handler }
    func call(_ backend: (any NFKInferenceBackend)?, _ error: Error?) { handler(backend, error) }
}

/// TripoSG's factories, registration, and release facts. Introduced in InferKit 0.4.0.
@objc(NFKMLXTripoSGFactory)
public final class NFKMLXTripoSGFactory: NSObject {

    struct Specification {
        let name: String
        let repo: String
        let revision: String
    }

    static func specification(_ variant: NFKMLXTripoSGVariant) -> Specification {
        switch variant {
        case .base:
            return Specification(name: "triposg", repo: "VAST-AI/TripoSG", revision: "2c1c516d22d58db486a058d98d31bb6177344e06")
        case .scribble:
            return Specification(name: "triposg-scribble", repo: "VAST-AI/TripoSG-scribble",
                                 revision: "e70b06bad2dece5b6a359aa8cd12f538cabd7095")
        }
    }

    /// The repository BiRefNet's mask weights download from, which the image release reads for an image
    /// without a usable alpha.
    @objc public static let birefnetRepo = "ZhengPeng7/BiRefNet"

    /// The registry name of a variant: `triposg` or `triposg-scribble`.
    @objc public static func modelName(for variant: NFKMLXTripoSGVariant) -> String { specification(variant).name }

    // MARK: Local factories

    /// The image release from its directory and BiRefNet's `model.safetensors`, at float32.
    @objc(backendWithDirectoryURL:birefnetWeightsURL:residency:error:)
    public static func backend(directoryURL: URL, birefnetWeightsURL: URL?, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(variant: .base, directoryURL: directoryURL, birefnetWeightsURL: birefnetWeightsURL, residency: residency)
    }

    /// A release from its directory, at float32. The image release reads BiRefNet's `model.safetensors` for an
    /// image without a usable alpha (nil refuses such an image); scribble reads no BiRefNet.
    @objc(backendWithVariant:directoryURL:birefnetWeightsURL:residency:error:)
    public static func backend(variant: NFKMLXTripoSGVariant, directoryURL: URL, birefnetWeightsURL: URL?,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(variant: variant, directoryURL: directoryURL, birefnetWeightsURL: birefnetWeightsURL, residency: residency,
                    precision: .float32, quantizationBits: 0)
    }

    /// A release from its directory at `precision`, its transformer's linear layers packed to
    /// `quantizationBits` (2, 3, 4, 5, 6, or 8) as they are read; 0 keeps them at `precision`.
    @objc(backendWithVariant:directoryURL:birefnetWeightsURL:residency:precision:quantizationBits:error:)
    public static func backend(variant: NFKMLXTripoSGVariant, directoryURL: URL, birefnetWeightsURL: URL?, residency: NFKMLXResidency,
                               precision: NFKMLXTripoSGPrecision, quantizationBits: Int) throws -> any NFKInferenceBackend {
        let options = NFKMLXTripoSGLoadOptions(residency: residency, precision: precision,
                                               quantizationBits: quantizationBits > 0 ? quantizationBits : nil)
        return try backend(variant: variant, directoryURL: directoryURL, birefnetWeightsURL: birefnetWeightsURL, options: options)
    }

    /// A release from its directory at float32 with LoRA adapters held beside the transformer: each a diffusers
    /// safetensors file (``NFKMLXTripoSGTraining/saveAdapters(of:to:baseModel:)`` writes one), at the strength in
    /// `strengths` at its index. The adapters stay unmerged, so they stack, and a request sets each one's strength
    /// through `NFKParameterAdapterStrengths`, an array in the order of `adapterURLs`. A transformer holding
    /// adapters holds every block.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the counts differ or the residency streams the
    ///   transformer, and `NFKMLXError.loRANotApplicable` when an adapter does not fit TripoSG (at construction for
    ///   a resident release, at the first run for a staged one).
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithVariant:directoryURL:birefnetWeightsURL:residency:adapterURLs:strengths:error:)
    public static func backend(variant: NFKMLXTripoSGVariant, directoryURL: URL, birefnetWeightsURL: URL?, residency: NFKMLXResidency,
                               adapterURLs: [URL], strengths: [NSNumber]) throws -> any NFKInferenceBackend {
        let adapters = try NFKMLXDiTAdapters.adapters(adapterURLs, strengths: strengths).map {
            NFKMLXTripoSGAdapter(url: $0.url, strength: $0.strength)
        }
        return try backend(variant: variant, directoryURL: directoryURL, birefnetWeightsURL: birefnetWeightsURL,
                           options: NFKMLXTripoSGLoadOptions(residency: residency, adapters: adapters))
    }

    static func backend(variant: NFKMLXTripoSGVariant, directoryURL: URL, birefnetWeightsURL: URL?,
                        options: NFKMLXTripoSGLoadOptions) throws -> NFKMLXTripoSGBackend {
        let release = try NFKMLXTripoSGRelease(directoryURL: directoryURL)
        guard release.variant == variant else {
            throw NFKMLXError.unsupportedConfiguration("\(directoryURL.lastPathComponent) is \(specification(release.variant).name), not \(specification(variant).name)")
        }
        let pipeline = try NFKMLXTripoSGPipeline(release: release, birefnetWeightsURL: birefnetWeightsURL, options: options,
                                                 budget: NFKMLXResidencyBudget.current())
        return NFKMLXTripoSGBackend(pipeline: pipeline, identifier: specification(variant).name)
    }

    // MARK: Download factories

    /// Downloads a release (`repo` at `revision`; nil for the pinned one) and, for the image release,
    /// BiRefNet into `cacheDirectoryURL` (nil for the default cache), then builds at float32. Blocking on the
    /// network; run off the render thread.
    @objc(backendWithVariant:repo:revision:cacheDirectoryURL:residency:error:)
    public static func backend(variant: NFKMLXTripoSGVariant, repo: String?, revision: String?, cacheDirectoryURL: URL?,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let files = try download(variant: variant, repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(variant: variant, directoryURL: files.release, birefnetWeightsURL: files.birefnet,
                               options: NFKMLXTripoSGLoadOptions(residency: residency))
        }
    }

    /// The asynchronous form of ``backend(variant:repo:revision:cacheDirectoryURL:residency:)``: downloads on a
    /// background task, then builds and delivers the backend (or an error) to `completionHandler`.
    @objc(backendWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func backend(variant: NFKMLXTripoSGVariant, repo: String?, revision: String?, cacheDirectoryURL: URL?,
                               residency: NFKMLXResidency, completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        let handler = NFKTripoSGCompletion(completionHandler)
        Task.detached(priority: .userInitiated) {
            do {
                handler.call(try backend(variant: variant, repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                                         residency: residency), nil)
            } catch {
                handler.call(nil, error)
            }
        }
    }

    struct Files {
        let release: URL
        let birefnet: URL?
    }

    static func components(_ variant: NFKMLXTripoSGVariant) -> [NFKMLXReleaseComponent] {
        func weights(_ folder: String, _ base: String) -> [String] {
            ["\(folder)/\(base).safetensors", "\(folder)/\(base).safetensors.index.json"]
        }
        var components = [
            NFKMLXReleaseComponent(required: ["model_index.json", "scheduler/scheduler_config.json",
                                              "feature_extractor_dinov2/preprocessor_config.json"]),
            NFKMLXReleaseComponent(required: ["transformer/config.json"], weights: weights("transformer", "diffusion_pytorch_model")),
            NFKMLXReleaseComponent(required: ["vae/config.json"], weights: weights("vae", "diffusion_pytorch_model")),
            NFKMLXReleaseComponent(required: ["image_encoder_dinov2/config.json"], weights: weights("image_encoder_dinov2", "model")),
        ]
        if variant == .scribble {
            components += [
                NFKMLXReleaseComponent(required: ["text_encoder/config.json"], weights: weights("text_encoder", "model")),
                NFKMLXReleaseComponent(required: ["tokenizer/vocab.json", "tokenizer/merges.txt"],
                                       optional: ["tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json"]),
            ]
        }
        return components
    }

    static func download(variant: NFKMLXTripoSGVariant, repo: String?, revision: String?, cacheDirectoryURL: URL?) throws -> Files {
        let spec = specification(variant)
        let release = try NFKMLXReleaseDownload.directory(repo: repo ?? spec.repo, revision: revision ?? (repo == nil ? spec.revision : nil),
                                                          cacheDirectoryURL: cacheDirectoryURL, components: components(variant))
        return Files(release: release, birefnet: variant == .base ? try downloadedBiRefNet(cacheDirectoryURL: cacheDirectoryURL) : nil)
    }

    static func downloadedBiRefNet(cacheDirectoryURL: URL?) throws -> URL {
        try NFKMLXDownload.weightsURL(repo: birefnetRepo, weightsPath: "model.safetensors", revision: nil, cacheDirectoryURL: cacheDirectoryURL)
    }

    /// The precision an `NFKModelPrecision*` load option names: float32 when none; `checkpoint` is the
    /// release's stored type (float32 for the image release, float16 for scribble).
    static func precision(named name: String?, variant: NFKMLXTripoSGVariant) throws -> NFKMLXTripoSGPrecision {
        switch name {
        case nil, NFKModelPrecisionFloat32: return .float32
        case NFKModelPrecisionBFloat16: return .bfloat16
        case NFKModelPrecisionFloat16: return .float16
        case NFKModelPrecisionCheckpoint: return variant == .base ? .float32 : .float16
        case let other?:
            throw NFKMLXError.unsupportedConfiguration("\(specification(variant).name) loads at float32, bfloat16, or float16, not \(other)")
        }
    }

    // MARK: Registry

    /// Registers both releases with `NFKMLXModelRegistry` under `triposg` and `triposg-scribble`. The location
    /// is the release directory a catalog download fills; BiRefNet comes from the cache, downloaded when
    /// missing. `NFKModelLoadOptionResidency` holds the stages, `NFKModelLoadOptionPrecision` names float32,
    /// bfloat16, or float16, `NFKModelLoadOptionQuantizationBits` (with
    /// `NFKModelLoadOptionQuantizationGroupSize`) packs the transformer's linear layers as they are read, and
    /// `NFKModelLoadOptionAdapters` holds LoRA adapters beside the transformer.
    @objc public static func register() {
        for variant in NFKMLXTripoSGVariant.allCases {
            NFKMLXModelRegistry.register(name: specification(variant).name,
                                         consumes: [NFKModelLoadOptionResidency, NFKModelLoadOptionPrecision,
                                                    NFKModelLoadOptionQuantizationBits, NFKModelLoadOptionQuantizationGroupSize,
                                                    NFKModelLoadOptionAdapters]) { location, options in
                var loadOptions = NFKMLXTripoSGLoadOptions(residency: options.residency,
                                                        precision: try precision(named: options.precisionName, variant: variant),
                                                        quantizationBits: options.quantizationBits)
                loadOptions.quantizationGroupSize = options.quantizationGroupSize
                loadOptions.adapters = try options.adapters().map { NFKMLXTripoSGAdapter(url: $0.url, strength: $0.strength) }
                let release: URL, birefnet: URL?
                if let location {
                    release = location
                    birefnet = variant == .base ? try downloadedBiRefNet(cacheDirectoryURL: nil) : nil
                } else {
                    let files = try download(variant: variant, repo: nil, revision: nil, cacheDirectoryURL: nil)
                    (release, birefnet) = (files.release, files.birefnet)
                }
                return try backend(variant: variant, directoryURL: release, birefnetWeightsURL: birefnet, options: loadOptions)
            }
        }
    }
}
