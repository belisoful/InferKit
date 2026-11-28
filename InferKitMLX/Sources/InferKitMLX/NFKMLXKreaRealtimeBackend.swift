//
//  NFKMLXKreaRealtimeBackend.swift
//  InferKitMLX
//
//  Krea Realtime 14B behind the InferKit contract: text-to-video, and video-to-video from a source video.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

extension NFKMLXKreaRealtimeGenerator {

    /// The request inputs the backend reads.
    static let backendInputKeys: Set<String> = [NFKInputPrompt, NFKMLXVideoInputKey.sourceVideo]

    /// The request parameters the backend reads.
    static let backendParameterKeys: Set<String> = [
        NFKParameterFrameCount, NFKParameterWidth, NFKParameterHeight, NFKParameterFramesPerSecond, NFKParameterSeed,
        NFKParameterSteps, NFKParameterStrength, NFKMLXGenerationParameterKey.flowShift,
    ]

    /// The generator behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` (required) and returns an `NFKVideoAsset` (a QuickTime movie in
    /// the temporary directory) under `NFKOutputVideo`. Its mode follows its inputs:
    ///
    /// - a prompt alone → text to video, `NFKParameterFrameCount` (81), `NFKParameterWidth` (832), and
    ///   `NFKParameterHeight` (480);
    /// - a video under ``NFKMLXVideoInputKey/sourceVideo`` → video to video at the source's size, regenerated at
    ///   `NFKParameterStrength` (0.3), over the blocks its frames fill.
    ///
    /// Further parameters: `NFKParameterSteps` (``inferenceSteps``), `NFKParameterFramesPerSecond`
    /// (``framesPerSecond``, the movie's rate), `NFKParameterSeed` (0), and ``NFKMLXGenerationParameterKey/flowShift``
    /// (``shift``). A request's values apply to that request only. Introduced in InferKit 0.4.0.
    @objc(inferenceBackend)
    public func inferenceBackend() -> any NFKInferenceBackend {
        NFKMLXGenerationBackend(identifier: Self.modelName, inputKeys: Self.backendInputKeys,
                                parameterKeys: Self.backendParameterKeys,
                                outputKeys: [NFKOutputVideo]) { [self] request, job in
            let prompt = try NFKMLXGenerationBackend.requiredText(request, NFKInputPrompt)
            func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
            let source = try NFKMLXWanFunGenerator.video(request, NFKMLXVideoInputKey.sourceVideo)
            let saved = (shift, framesPerSecond, inferenceSteps)
            defer { (shift, framesPerSecond, inferenceSteps) = saved }
            shift = parameter(NFKMLXGenerationParameterKey.flowShift)?.floatValue ?? shift
            framesPerSecond = parameter(NFKParameterFramesPerSecond)?.doubleValue ?? framesPerSecond
            inferenceSteps = parameter(NFKParameterSteps)?.intValue ?? inferenceSteps
            let seed = NFKMLXGenerationBackend.seed(request)
            job.reportProgress(0)
            let clip: MLXArray
            if let source {
                clip = try video(forPrompt: prompt, transforming: NFKMLXSkyReelsV2Generator.clip(source.frames),
                                 strength: parameter(NFKParameterStrength)?.floatValue ?? 0.3, seed: seed)
            } else {
                clip = try video(forPrompt: prompt, frames: parameter(NFKParameterFrameCount)?.intValue ?? 81,
                                 width: parameter(NFKParameterWidth)?.intValue ?? 832,
                                 height: parameter(NFKParameterHeight)?.intValue ?? 480, seed: seed)
            }
            if job.status == .cancelled { return nil }
            let result = try NFKMLXGenerationBackend.videoResult(clip, framesPerSecond: framesPerSecond,
                                                                 identifier: Self.modelName)
            job.reportProgress(1)
            return result
        }
    }

    // MARK: Backend factories

    /// Assembles the model from a release directory, held as ``NFKMLXResidency/automatic`` decides, behind the
    /// InferKit contract (``inferenceBackend()``). Introduced in InferKit 0.4.0.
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
    /// `quantizationBits`, as ``generator(directoryURL:residency:precision:quantizationBits:)`` reads them.
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                               quantizationBits: Int) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL, residency: residency, precision: precision,
                      quantizationBits: quantizationBits).inferenceBackend()
    }

    /// Downloads the release (``releaseRepo`` when `repo` is nil) and ``baseRepo``'s files and returns the model
    /// behind the InferKit contract. The call blocks on the network; run it off the main and render threads.
    /// Introduced in InferKit 0.4.0.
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

    /// Registers the backend under ``modelName``. The registry's URL is a release directory
    /// (``generator(directoryURL:)``); nil is refused. Introduced in InferKit 0.4.0.
    @objc public static func register() {
        NFKMLXGenerationBackend.registerDirectoryModel(modelName) { try backend(directoryURL: $0) }
    }
}
