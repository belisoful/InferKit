//
//  NFKMLXSkyReelsV3ExtensionBackend.swift
//  InferKitMLX
//
//  SkyReels V3 video extension behind the InferKit contract: a source video continued in its shot or across a cut.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX

extension NFKMLXGenerationParameterKey {
    /// How a video-extension generator continues its source (`NSNumber`): an ``NFKMLXSkyReelsV3ExtensionMode`` raw
    /// value, 0 for the same shot and 1 for a cut to a new one. SkyReels V3 video extension reads it. Introduced in
    /// InferKit 0.4.0.
    @objc public static let extensionMode = "NFKMLXParameterExtensionMode"
}

extension NFKMLXSkyReelsV3ExtensionGenerator {

    /// The request inputs the backend reads.
    static let backendInputKeys: Set<String> = [NFKInputPrompt, NFKInputNegativePrompt, NFKMLXVideoInputKey.sourceVideo]

    /// The request parameters the backend reads.
    static let backendParameterKeys: Set<String> = [
        NFKParameterDurationSeconds, NFKParameterFramesPerSecond, NFKParameterSeed, NFKParameterSteps,
        NFKParameterGuidanceScale, NFKMLXGenerationParameterKey.flowShift, NFKMLXGenerationParameterKey.resolution,
        NFKMLXGenerationParameterKey.extensionMode,
    ]

    /// The generator behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` (required), `NFKInputNegativePrompt`, and the source video under
    /// ``NFKMLXVideoInputKey/sourceVideo`` (required, an `NFKVideoAsset` with a file URL), and returns the continuation
    /// as an `NFKVideoAsset` (a QuickTime movie in the temporary directory) under `NFKOutputVideo`. Parameters:
    /// ``NFKMLXGenerationParameterKey/extensionMode`` (0, the same shot), `NFKParameterDurationSeconds` (5),
    /// `NFKParameterFramesPerSecond` (``framesPerSecond``), `NFKParameterSeed` (0), `NFKParameterSteps` (``steps``),
    /// `NFKParameterGuidanceScale` (``guidance``), ``NFKMLXGenerationParameterKey/flowShift`` (``flowShift``), and
    /// ``NFKMLXGenerationParameterKey/resolution`` (``resolution``). A request's values apply to that request only.
    /// Introduced in InferKit 0.4.0.
    @objc(inferenceBackend)
    public func inferenceBackend() -> any NFKInferenceBackend {
        NFKMLXGenerationBackend(identifier: Self.modelName, inputKeys: Self.backendInputKeys,
                                parameterKeys: Self.backendParameterKeys,
                                outputKeys: [NFKOutputVideo]) { [self] request, job in
            let prompt = try NFKMLXGenerationBackend.requiredText(request, NFKInputPrompt)
            let negative = NFKMLXGenerationBackend.text(request, NFKInputNegativePrompt)
            guard let source = try NFKMLXWanFunGenerator.video(request, NFKMLXVideoInputKey.sourceVideo) else {
                throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 extension reads a source video")
            }
            func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
            let rawMode = parameter(NFKMLXGenerationParameterKey.extensionMode)?.intValue ?? 0
            guard let mode = NFKMLXSkyReelsV3ExtensionMode(rawValue: rawMode) else {
                throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 extension mode is 0 or 1, not \(rawMode)")
            }
            let saved = (steps, guidance, flowShift, resolution, framesPerSecond)
            defer { (steps, guidance, flowShift, resolution, framesPerSecond) = saved }
            steps = parameter(NFKParameterSteps)?.intValue ?? steps
            guidance = parameter(NFKParameterGuidanceScale)?.floatValue ?? guidance
            flowShift = parameter(NFKMLXGenerationParameterKey.flowShift)?.floatValue ?? flowShift
            resolution = request.parameter(forKey: NFKMLXGenerationParameterKey.resolution) as? String ?? resolution
            framesPerSecond = parameter(NFKParameterFramesPerSecond)?.doubleValue ?? framesPerSecond
            job.reportProgress(0)
            let clip = try video(forPrompt: prompt, extending: NFKMLXSkyReelsV2Generator.clip(source.frames), mode: mode,
                                 seconds: parameter(NFKParameterDurationSeconds)?.intValue ?? 5, negativePrompt: negative,
                                 seed: NFKMLXGenerationBackend.seed(request))
            if job.status == .cancelled { return nil }
            let result = try NFKMLXGenerationBackend.videoResult(clip, framesPerSecond: framesPerSecond,
                                                                 identifier: Self.modelName)
            job.reportProgress(1)
            return result
        }
    }

    // MARK: Backend factories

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

    /// ``backend(directoryURL:residency:)`` with the transformers at `precision` and their block weights packed to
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
