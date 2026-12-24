//
//  NFKMLXSkyReelsV3ReferenceBackend.swift
//  InferKitMLX
//
//  SkyReels V3 reference-to-video's factories and its backend behind the InferKit contract.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

extension NFKMLXGenerationParameterKey {
    /// The guidance scale of a generator's reference images (`NSNumber`), read beside `NFKParameterGuidanceScale`.
    /// SkyReels V3 reference-to-video reads it. Introduced in InferKit 0.4.0.
    @objc public static let referenceGuidanceScale = "NFKMLXParameterReferenceGuidanceScale"
    /// The size table a generator picks a clip's size from (`NSString`, such as `480P`, `540P`, or `720P`). SkyReels V3
    /// reference-to-video reads it. Introduced in InferKit 0.4.0.
    @objc public static let resolution = "NFKMLXParameterResolution"
}

extension NFKMLXSkyReelsV3ReferenceGenerator {

    // MARK: Factories

    /// Assembles the model from a downloaded release directory, holding it as ``NFKMLXResidency/automatic`` decides.
    @objc(generatorWithDirectoryURL:error:)
    public static func generator(directoryURL: URL) throws -> NFKMLXSkyReelsV3ReferenceGenerator {
        try generator(directoryURL: directoryURL, residency: .automatic)
    }

    /// Assembles the model from a downloaded release directory, holding it as `residency` says.
    ///
    /// @discussion The release stores umT5-XXL at float32 (22.7 GB) and the transformer at bfloat16 (28.6 GB). umT5
    /// runs at float32 where the plan affords it and at bfloat16 otherwise. Where the transformer and the autoencoder
    /// do not fit, the plan streams the blocks it cannot hold (``streamedLayerCount``). The release has no routed
    /// experts, so ``NFKMLXResidency/paged`` holds it as ``NFKMLXResidency/staged`` does.
    @objc(generatorWithDirectoryURL:residency:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV3ReferenceGenerator {
        try generator(directoryURL: directoryURL, residency: residency, precision: .checkpoint, bits: nil)
    }

    /// Assembles the model holding it as `residency` says, the transformer's weights at `precision` and its block
    /// weights packed to `quantizationBits` (2 to 8; 0 packs nothing) as each block loads.
    @objc(generatorWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                                 quantizationBits: Int) throws -> NFKMLXSkyReelsV3ReferenceGenerator {
        try generator(directoryURL: directoryURL, residency: residency, precision: precision,
                      bits: quantizationBits == 0 ? nil : quantizationBits)
    }

    static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                          bits: Int?, budget: Int? = nil, groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize,
                          streamedBlocks: Set<Int>? = nil) throws -> NFKMLXSkyReelsV3ReferenceGenerator {
        let json = try NFKMLXWanRelease.json(directoryURL.appendingPathComponent("transformer/config.json"))
        guard (json["_class_name"] as? String) == "SkyReelsC1WanI2v3DModel",
              (json["in_channels"] as? Int) == (json["out_channels"] as? Int) else {
            throw NFKMLXError.unsupportedConfiguration("the release's transformer is not SkyReels V3's reference transformer")
        }
        let base = try NFKMLXWanVideoGenerator.generator(
            directoryURL: directoryURL, residency: residency, transformerType: nil, precision: precision, bits: bits,
            budget: budget, groupSize: groupSize, streamedBlocks: streamedBlocks)
        return NFKMLXSkyReelsV3ReferenceGenerator(base: base)
    }

    /// Downloads the release (``releaseRepo`` when `repo` is nil) and assembles the model, holding it as `residency`
    /// says. A file already in the cache is not fetched again. The call blocks on the network; run it off the main and
    /// render threads.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                                 residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV3ReferenceGenerator {
        try NFKMLXBuildHolds.keeping {
            let directory = try NFKMLXReleaseDownload.directory(
                repo: repo ?? releaseRepo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                components: NFKMLXWanVideoGenerator.releaseComponents)
            return try generator(directoryURL: directory, residency: residency)
        }
    }

    /// The asynchronous form of ``generator(repo:revision:cacheDirectoryURL:residency:)``. The handler runs on a
    /// background queue.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                                 completionHandler: @escaping (NFKMLXSkyReelsV3ReferenceGenerator?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try generator(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: residency)
        }
    }

    // MARK: Adapters

    /// Merges a LoRA file (finetrainers', diffusers', DiffSynth-Studio's, or musubi-tuner's layout, as
    /// ``NFKMLXWanVideoGenerator/addAdapter(at:scale:)`` reads it) into the transformer at `scale`. Introduced in
    /// InferKit 0.4.0.
    @objc(addAdapterAtURL:scale:error:)
    public func addAdapter(at url: URL, scale: Float) throws {
        try base.addAdapter(at: url, scale: scale)
    }

    /// Removes every adapter. Introduced in InferKit 0.4.0.
    @objc public func removeAdapters() {
        base.removeAdapters()
    }

    // MARK: Backend

    /// The request inputs the backend reads.
    static let backendInputKeys: Set<String> = [NFKInputPrompt, NFKInputNegativePrompt, NFKInputImage, NFKInputImages]

    /// The request parameters the backend reads.
    static let backendParameterKeys: Set<String> = [
        NFKParameterDurationSeconds, NFKParameterFramesPerSecond, NFKParameterSeed, NFKParameterSteps,
        NFKParameterGuidanceScale, NFKMLXGenerationParameterKey.referenceGuidanceScale, NFKMLXGenerationParameterKey.flowShift,
        NFKMLXGenerationParameterKey.resolution,
    ]

    /// A request's reference images in order: `NFKInputImage`'s, then `NFKInputImages`'.
    static func references(_ request: NFKInferenceRequest) throws -> [CGImage] {
        let images = try [NFKInputImage, NFKInputImages].flatMap { try NFKMLXGenerationBackend.images(request, $0) }
        guard (1 ... maximumReferences).contains(images.count) else {
            throw NFKMLXError.unsupportedConfiguration(
                "a SkyReels V3 reference clip reads 1 to \(maximumReferences) images under NFKInputImage and "
                + "NFKInputImages, not \(images.count)")
        }
        return images
    }

    /// The size table a request names under ``NFKMLXGenerationParameterKey/resolution``, or `current` where it names
    /// none. The three SkyReels V3 backends read it here.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a value that is not one of the names of `sizes`.
    static func requestedResolution<Table>(_ request: NFKInferenceRequest, current: String,
                                           sizes: [String: Table]) throws -> String {
        guard let value = request.parameter(forKey: NFKMLXGenerationParameterKey.resolution) else { return current }
        guard let name = value as? String, sizes[name] != nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(NFKMLXGenerationParameterKey.resolution) is one of the strings "
                + "\(sizes.keys.sorted().joined(separator: ", ")), not \(value)")
        }
        return name
    }

    /// The generator behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` (required), `NFKInputNegativePrompt`, and the reference images under
    /// `NFKInputImage` and `NFKInputImages` (1 to 4 in all, `NFKInputImage`'s first, each a `CGImage`, `CVPixelBuffer`,
    /// or texture; either key takes one image or an array), and returns an
    /// `NFKVideoAsset` (a QuickTime movie in the temporary directory) under `NFKOutputVideo`. Parameters:
    /// `NFKParameterDurationSeconds` (5, whole seconds), `NFKParameterFramesPerSecond` (``framesPerSecond``), `NFKParameterSeed`
    /// (0), `NFKParameterSteps` (``steps``), `NFKParameterGuidanceScale` (``guidance``),
    /// ``NFKMLXGenerationParameterKey/referenceGuidanceScale`` (``imageGuidance``),
    /// ``NFKMLXGenerationParameterKey/flowShift`` (``flowShift``), and ``NFKMLXGenerationParameterKey/resolution``
    /// (``resolution``). A request's values apply to that request only. Introduced in InferKit 0.4.0.
    @objc(inferenceBackend)
    public func inferenceBackend() -> any NFKInferenceBackend {
        NFKMLXGenerationBackend(identifier: Self.modelName, inputKeys: Self.backendInputKeys,
                                parameterKeys: Self.backendParameterKeys,
                                outputKeys: [NFKOutputVideo]) { [self] request, job in
            let prompt = try NFKMLXGenerationBackend.requiredText(request, NFKInputPrompt)
            let negative = NFKMLXGenerationBackend.text(request, NFKInputNegativePrompt)
            let references = try Self.references(request)
            func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
            let saved = (steps, guidance, imageGuidance, flowShift, resolution, framesPerSecond)
            defer { (steps, guidance, imageGuidance, flowShift, resolution, framesPerSecond) = saved }
            steps = parameter(NFKParameterSteps)?.intValue ?? steps
            guidance = parameter(NFKParameterGuidanceScale)?.floatValue ?? guidance
            imageGuidance = parameter(NFKMLXGenerationParameterKey.referenceGuidanceScale)?.floatValue ?? imageGuidance
            flowShift = parameter(NFKMLXGenerationParameterKey.flowShift)?.floatValue ?? flowShift
            resolution = try Self.requestedResolution(request, current: resolution, sizes: Self.sizes)
            framesPerSecond = parameter(NFKParameterFramesPerSecond)?.doubleValue ?? framesPerSecond
            job.reportProgress(0)
            let clip = try video(forPrompt: prompt, references: references, negativePrompt: negative,
                                 seconds: try NFKMLXSkyReelsV3ExtensionGenerator.wholeSeconds(
                                     parameter(NFKParameterDurationSeconds)) ?? 5,
                                 seed: NFKMLXGenerationBackend.seed(request))
            if job.status == .cancelled { return nil }
            let result = try NFKMLXGenerationBackend.videoResult(clip, framesPerSecond: framesPerSecond,
                                                                 identifier: Self.modelName)
            job.reportProgress(1)
            return result
        }
    }

    /// Assembles the model from a release directory behind the InferKit contract. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL).inferenceBackend()
    }

    /// ``backend(directoryURL:)`` holding the stages as `residency` says. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL, residency: residency).inferenceBackend()
    }

    /// ``backend(directoryURL:residency:)`` with the transformer at `precision` and its block weights packed to
    /// `quantizationBits`. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                               quantizationBits: Int) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL, residency: residency, precision: precision,
                      quantizationBits: quantizationBits).inferenceBackend()
    }

    /// Downloads the release and returns the model behind the InferKit contract. The call blocks on the network; run it
    /// off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func backend(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try generator(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                          residency: residency).inferenceBackend()
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:residency:)``. The handler runs on a
    /// background queue. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func backend(repo: String?, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: residency)
        }
    }

    /// Registers the backend under ``modelName``. The registry's URL is the release directory; nil is refused.
    /// Introduced in InferKit 0.4.0.
    @objc public static func register() {
        NFKMLXGenerationBackend.registerDirectoryModel(modelName) { try backend(directoryURL: $0) }
    }
}
