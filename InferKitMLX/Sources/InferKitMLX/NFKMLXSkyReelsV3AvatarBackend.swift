//
//  NFKMLXSkyReelsV3AvatarBackend.swift
//  InferKitMLX
//
//  SkyReels V3 talking avatar behind the InferKit contract: a portrait and a speech track in, the portrait speaking it
//  out.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX

extension NFKMLXGenerationParameterKey {
    /// The guidance scale of a generator's speech (`NSNumber`), read beside `NFKParameterGuidanceScale`. SkyReels V3's
    /// talking avatar reads it. Introduced in InferKit 0.4.0.
    @objc public static let audioGuidanceScale = "NFKMLXParameterAudioGuidanceScale"
}

extension NFKMLXSkyReelsV3AvatarGenerator {

    /// The request inputs the backend reads.
    static let backendInputKeys: Set<String> = [NFKInputPrompt, NFKInputNegativePrompt, NFKInputImage, NFKInputAudio]

    /// The request parameters the backend reads.
    static let backendParameterKeys: Set<String> = [
        NFKParameterSeed, NFKParameterSteps, NFKParameterGuidanceScale, NFKMLXGenerationParameterKey.audioGuidanceScale,
        NFKMLXGenerationParameterKey.flowShift, NFKMLXGenerationParameterKey.resolution,
    ]

    /// The generator behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` (required), `NFKInputNegativePrompt`, the portrait under
    /// `NFKInputImage` (required, a `CGImage`, `CVPixelBuffer`, or texture), and the speech under `NFKInputAudio`
    /// (required, an `NFKAudioAsset`, an encoded file's `Data`, or an `AVAudioPCMBuffer` at any rate, its channels averaged and resampled
    /// to 16 kHz), and returns an `NFKVideoAsset` (a QuickTime movie at 25 frames a second in the temporary directory
    /// whose audio track is the speech, cut to the clip, as the reference muxes it) under `NFKOutputVideo`. Parameters: `NFKParameterSeed` (0), `NFKParameterSteps` (``steps``),
    /// `NFKParameterGuidanceScale` (``textGuidance``), ``NFKMLXGenerationParameterKey/audioGuidanceScale``
    /// (``audioGuidance``), ``NFKMLXGenerationParameterKey/flowShift`` (``shift``), and
    /// ``NFKMLXGenerationParameterKey/resolution`` (``resolution``). A request's values apply to that request only.
    /// Introduced in InferKit 0.4.0.
    @objc(inferenceBackend)
    public func inferenceBackend() -> any NFKInferenceBackend {
        NFKMLXGenerationBackend(identifier: Self.modelName, inputKeys: Self.backendInputKeys,
                                parameterKeys: Self.backendParameterKeys,
                                outputKeys: [NFKOutputVideo]) { [self] request, job in
            let prompt = try NFKMLXGenerationBackend.requiredText(request, NFKInputPrompt)
            let negative = NFKMLXGenerationBackend.text(request, NFKInputNegativePrompt)
            guard let picture = request.input(forKey: NFKInputImage) else {
                throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 avatar request needs a portrait under NFKInputImage")
            }
            let image = try NFKMLXGenerationBackend.cgImage(fromInput: picture)
            let speech = try NFKMLXWanS2VGenerator.speechSamples(request.input(forKey: NFKInputAudio),
                                                                 model: "SkyReels V3 avatar")
            func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
            let saved = (steps, textGuidance, audioGuidance, shift, resolution)
            defer { (steps, textGuidance, audioGuidance, shift, resolution) = saved }
            steps = parameter(NFKParameterSteps)?.intValue ?? steps
            textGuidance = parameter(NFKParameterGuidanceScale)?.floatValue ?? textGuidance
            audioGuidance = parameter(NFKMLXGenerationParameterKey.audioGuidanceScale)?.floatValue ?? audioGuidance
            shift = parameter(NFKMLXGenerationParameterKey.flowShift)?.floatValue ?? shift
            resolution = try NFKMLXSkyReelsV3ReferenceGenerator.requestedResolution(request, current: resolution, sizes: sizes)
            job.reportProgress(0)
            let clip = try video(forPrompt: prompt, image: image, speech: speech, negativePrompt: negative,
                                 seed: NFKMLXGenerationBackend.seed(request))
            if job.status == .cancelled { return nil }
            let result = try NFKMLXGenerationBackend.videoResult(
                clip, framesPerSecond: framesPerSecond,
                soundtrack: NFKMLXVideoFile.Soundtrack(samples: speech, sampleRate: NFKMLXSkyReelsV3AvatarAudio.sampleRate,
                                                       channels: 1),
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

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:residency:)``. The handler runs on a background
    /// queue. Introduced in InferKit 0.4.0.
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
