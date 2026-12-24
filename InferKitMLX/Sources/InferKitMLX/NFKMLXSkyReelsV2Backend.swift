//
//  NFKMLXSkyReelsV2Backend.swift
//  InferKitMLX
//
//  SkyReels V2 diffusion forcing behind the InferKit contract: text-to-video, image-to-video, and video extension.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

extension NFKMLXVideoInputKey {
    /// The video a video-to-video generator continues (an `NFKVideoAsset` with a file URL). SkyReels V2 reads it.
    /// Introduced in InferKit 0.4.0.
    @objc public static let sourceVideo = "NFKMLXInputSourceVideo"
}

extension NFKMLXGenerationParameterKey {
    /// The iterations each causal block of a diffusion-forcing clip trails the one before it (`NSNumber` integer,
    /// the reference's `ar_step`); 0 steps every frame together. Introduced in InferKit 0.4.0.
    @objc public static let autoregressiveStep = "NFKMLXParameterAutoregressiveStep"
    /// The latent frames of a diffusion-forcing causal block (`NSNumber` integer, `causal_block_size`).
    /// Introduced in InferKit 0.4.0.
    @objc public static let causalBlockSize = "NFKMLXParameterCausalBlockSize"
    /// The frames one window of a long clip holds (`NSNumber` integer, `base_num_frames`). Introduced in
    /// InferKit 0.4.0.
    @objc public static let baseFrameCount = "NFKMLXParameterBaseFrameCount"
    /// The frames each later window reads back from the one before (`NSNumber` integer, `overlap_history`); 0 runs
    /// a clip as one window. Introduced in InferKit 0.4.0.
    @objc public static let overlapFrameCount = "NFKMLXParameterOverlapFrameCount"
    /// The timestep a clean prefix reads under a matching blend of noise (`NSNumber` integer,
    /// `addnoise_condition`), 0 for none. Introduced in InferKit 0.4.0.
    @objc public static let prefixNoiseCondition = "NFKMLXParameterPrefixNoiseCondition"
}

extension NFKMLXSkyReelsV2Generator {

    /// The request inputs the backend reads.
    static let backendInputKeys: Set<String> = [NFKInputPrompt, NFKInputNegativePrompt, NFKInputImage,
                                                NFKMLXVideoInputKey.lastImage, NFKMLXVideoInputKey.sourceVideo]

    /// The request parameters the backend reads.
    static let backendParameterKeys: Set<String> = [
        NFKParameterFrameCount, NFKParameterWidth, NFKParameterHeight, NFKParameterFramesPerSecond, NFKParameterSeed,
        NFKParameterSteps, NFKParameterGuidanceScale, NFKMLXGenerationParameterKey.flowShift,
        NFKMLXGenerationParameterKey.autoregressiveStep, NFKMLXGenerationParameterKey.causalBlockSize,
        NFKMLXGenerationParameterKey.baseFrameCount, NFKMLXGenerationParameterKey.overlapFrameCount,
        NFKMLXGenerationParameterKey.prefixNoiseCondition,
    ]

    /// The overlap a video extension reads where neither the request nor the generator sets one, the README's
    /// `--overlap_history 17` for video extension.
    static let extensionOverlapHistory = 17
    /// The prefix noise a video extension reads where neither the request nor the generator sets one, the README's
    /// `--addnoise_condition 20` for video extension.
    static let extensionNoiseCondition = 20

    /// The whole rate ``framesPerSecond`` holds for a clip at `rate`: 16, the rate the 1.3B transformer has a class
    /// of its own for, only where `rate` is exactly 16.
    static func conditioningRate(_ rate: Double) -> Int {
        let whole = Int(rate.rounded())
        return whole == 16 && rate != 16 ? 17 : max(whole, 1)
    }

    /// The generator behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` (required) and `NFKInputNegativePrompt`. Its mode follows its
    /// inputs:
    /// - an image under `NFKInputImage` (and a last one under ``NFKMLXVideoInputKey/lastImage``) → image-to-video;
    /// - a video under ``NFKMLXVideoInputKey/sourceVideo`` → video extension, the result holding the source first;
    /// - neither → text-to-video.
    ///
    /// It returns an `NFKVideoAsset` (a QuickTime movie in the temporary directory) under `NFKOutputVideo`.
    /// Parameters: `NFKParameterFrameCount` (the ``variant``'s, 97 at 540P and 121 at 720P, or 120 for an extension),
    /// `NFKParameterWidth` and `NFKParameterHeight` (the ``variant``'s, 960 × 544 or 1280 × 720; for image-to-video
    /// with neither side set, swapped for a portrait image, and the image cropped to the clip's shape as ``video(forPrompt:image:lastImage:negativePrompt:frames:width:height:seed:)``
    /// describes), `NFKParameterFramesPerSecond` (``framesPerSecond``, the movie's rate, kept to the
    /// fraction, and the rate whose class the 1.3B transformer reads: 16 or any other), `NFKParameterSeed` (0), `NFKParameterSteps` (``steps``),
    /// `NFKParameterGuidanceScale` (``guidance``, or ``imageGuidance`` for image-to-video),
    /// ``NFKMLXGenerationParameterKey/flowShift`` (``flowShift`` or ``imageFlowShift``),
    /// ``NFKMLXGenerationParameterKey/autoregressiveStep`` (``arStep``),
    /// ``NFKMLXGenerationParameterKey/causalBlockSize`` (``causalBlockSize``),
    /// ``NFKMLXGenerationParameterKey/baseFrameCount`` (``baseFrames``),
    /// ``NFKMLXGenerationParameterKey/overlapFrameCount`` (``overlapHistory``; for an extension where it is 0,
    /// `extensionOverlapHistory`), and ``NFKMLXGenerationParameterKey/prefixNoiseCondition`` (``addNoiseCondition``;
    /// for an extension where it is 0, `extensionNoiseCondition`). A request's values apply to
    /// that request only. Introduced in InferKit 0.4.0.
    @objc(inferenceBackend)
    public func inferenceBackend() -> any NFKInferenceBackend {
        NFKMLXGenerationBackend(identifier: Self.modelName, inputKeys: Self.backendInputKeys,
                                parameterKeys: Self.backendParameterKeys,
                                outputKeys: [NFKOutputVideo]) { [self] request, job in
            let prompt = try NFKMLXGenerationBackend.requiredText(request, NFKInputPrompt)
            let negative = NFKMLXGenerationBackend.text(request, NFKInputNegativePrompt)
            func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
            let image = try NFKMLXGenerationBackend.image(request, NFKInputImage)
            let lastImage = try NFKMLXGenerationBackend.image(request, NFKMLXVideoInputKey.lastImage)
            let source = try NFKMLXWanFunGenerator.video(request, NFKMLXVideoInputKey.sourceVideo)
            if image != nil, source != nil {
                throw NFKMLXError.unsupportedConfiguration("a request starts at an image or continues a video, not both")
            }
            if lastImage != nil, image == nil {
                throw NFKMLXError.unsupportedConfiguration("a last image needs a first one under NFKInputImage")
            }
            let saved = (steps, guidance, imageGuidance, flowShift, imageFlowShift, arStep)
            let savedWindow = (causalBlockSize, baseFrames, overlapHistory, addNoiseCondition, framesPerSecond)
            defer {
                (steps, guidance, imageGuidance, flowShift, imageFlowShift, arStep) = saved
                (causalBlockSize, baseFrames, overlapHistory, addNoiseCondition, framesPerSecond) = savedWindow
            }
            steps = parameter(NFKParameterSteps)?.intValue ?? steps
            if let scale = parameter(NFKParameterGuidanceScale)?.floatValue {
                (guidance, imageGuidance) = (scale, scale)
            }
            if let shift = parameter(NFKMLXGenerationParameterKey.flowShift)?.floatValue {
                (flowShift, imageFlowShift) = (shift, shift)
            }
            arStep = parameter(NFKMLXGenerationParameterKey.autoregressiveStep)?.intValue ?? arStep
            causalBlockSize = parameter(NFKMLXGenerationParameterKey.causalBlockSize)?.intValue ?? causalBlockSize
            baseFrames = parameter(NFKMLXGenerationParameterKey.baseFrameCount)?.intValue ?? baseFrames
            overlapHistory = parameter(NFKMLXGenerationParameterKey.overlapFrameCount)?.intValue
                ?? (source != nil && overlapHistory == 0 ? Self.extensionOverlapHistory : overlapHistory)
            addNoiseCondition = parameter(NFKMLXGenerationParameterKey.prefixNoiseCondition)?.intValue
                ?? (source != nil && addNoiseCondition == 0 ? Self.extensionNoiseCondition : addNoiseCondition)
            let rate = parameter(NFKParameterFramesPerSecond)?.doubleValue ?? Double(framesPerSecond)
            framesPerSecond = Self.conditioningRate(rate)
            let requestedWidth = parameter(NFKParameterWidth)?.intValue
            let requestedHeight = parameter(NFKParameterHeight)?.intValue
            let (width, height) = (requestedWidth ?? variant.width, requestedHeight ?? variant.height)
            let seed = NFKMLXGenerationBackend.seed(request)
            job.reportProgress(0)
            let clip: MLXArray
            if let image {
                clip = try video(forPrompt: prompt, image: image, lastImage: lastImage, negativePrompt: negative,
                                 frames: parameter(NFKParameterFrameCount)?.intValue, width: requestedWidth,
                                 height: requestedHeight, seed: seed)
            } else if let source {
                clip = try video(forPrompt: prompt, extending: try Self.clip(source.frames), negativePrompt: negative,
                                 frames: parameter(NFKParameterFrameCount)?.intValue ?? 120, width: width, height: height,
                                 seed: seed)
            } else {
                clip = try video(forPrompt: prompt, negativePrompt: negative,
                                 frames: parameter(NFKParameterFrameCount)?.intValue, width: width, height: height,
                                 seed: seed)
            }
            if job.status == .cancelled { return nil }
            let result = try NFKMLXGenerationBackend.videoResult(clip, framesPerSecond: rate,
                                                                 identifier: Self.modelName)
            job.reportProgress(1)
            return result
        }
    }

    // MARK: Backend factories

    /// Assembles the model from a downloaded 540P release directory, held as ``NFKMLXResidency/automatic`` decides,
    /// behind the InferKit contract (``inferenceBackend()``). Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL).inferenceBackend()
    }

    /// ``backend(directoryURL:)`` holding the stages as `residency` says. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL, residency: residency).inferenceBackend()
    }

    /// ``backend(directoryURL:residency:)`` for a release at `variant`'s resolution, as
    /// ``generator(directoryURL:variant:residency:)`` reads it. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:variant:residency:error:)
    public static func backend(directoryURL: URL, variant: NFKMLXSkyReelsV2Variant,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL, variant: variant, residency: residency).inferenceBackend()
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

    /// ``backend(directoryURL:residency:precision:quantizationBits:)`` for a release at `variant`'s resolution.
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:variant:residency:precision:quantizationBits:error:)
    public static func backend(directoryURL: URL, variant: NFKMLXSkyReelsV2Variant, residency: NFKMLXResidency,
                               precision: NFKMLXWeightPrecision, quantizationBits: Int) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL, variant: variant, residency: residency, precision: precision,
                      quantizationBits: quantizationBits).inferenceBackend()
    }

    /// Downloads a release (``releaseRepo`` when `repo` is nil, ``largeReleaseRepo``, or
    /// ``highResolutionReleaseRepo``) and returns the model behind the InferKit contract, at the resolution of the
    /// release `repo` names (540P for any other). The call blocks on the network; run it off the main and render
    /// threads. Introduced in InferKit 0.4.0.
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

    /// Downloads a release at `variant`'s resolution (its ``NFKMLXSkyReelsV2Variant/releaseRepo`` when `repo` is nil)
    /// and returns the model behind the InferKit contract with that resolution's defaults. The call blocks on the
    /// network; run it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(backendWithVariant:repo:revision:cacheDirectoryURL:residency:error:)
    public static func backend(variant: NFKMLXSkyReelsV2Variant, repo: String?, revision: String?,
                               cacheDirectoryURL: URL?, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try generator(variant: variant, repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                          residency: residency).inferenceBackend()
        }
    }

    /// The asynchronous form of ``backend(variant:repo:revision:cacheDirectoryURL:residency:)``. The handler runs on a
    /// background queue. Introduced in InferKit 0.4.0.
    @objc(backendWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func backend(variant: NFKMLXSkyReelsV2Variant, repo: String?, revision: String?,
                               cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(variant: variant, repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                        residency: residency)
        }
    }

    /// Registers the backend under each release's name (``modelName``, `skyreels-v2-df-14b-540p`, and
    /// `skyreels-v2-df-14b-720p`), each at its release's resolution (``variant(forModelName:)``). The registry's URL is
    /// the release directory; nil is refused. Introduced in InferKit 0.4.0.
    @objc public static func register() {
        for release in releases {
            NFKMLXGenerationBackend.registerDirectoryModel(release.name) {
                try backend(directoryURL: $0, variant: release.variant, residency: .automatic)
            }
        }
    }
}
