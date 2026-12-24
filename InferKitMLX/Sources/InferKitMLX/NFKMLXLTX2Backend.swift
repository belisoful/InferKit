//
//  NFKMLXLTX2Backend.swift
//  InferKitMLX
//
//  LTX-2 behind the InferKit contract.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX

/// The LTX-2 request parameters that have no core `NFKParameter*` key.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXLTX2ParameterKey)
public final class NFKMLXLTX2ParameterKey: NSObject {
    /// The soundtrack's classifier-free guidance scale, as an `NSNumber`. See
    /// ``NFKMLXLTX2Generator/audioGuidance``, which a request without the key reads. Introduced in InferKit
    /// 0.4.0.
    @objc public static let audioGuidanceScale = "NFKMLXLTX2ParameterAudioGuidanceScale"
    /// The spatio-temporal guidance scale of both modalities, as an `NSNumber`; 0 skips the perturbed pass.
    /// See ``NFKMLXLTX2Generator/spatioTemporalGuidance``. Introduced in InferKit 0.4.0.
    @objc public static let spatioTemporalGuidanceScale = "NFKMLXLTX2ParameterSpatioTemporalGuidanceScale"
    /// The modality guidance scale of both modalities, as an `NSNumber`; 1 skips the isolated pass. See
    /// ``NFKMLXLTX2Generator/modalityGuidance``. Introduced in InferKit 0.4.0.
    @objc public static let modalityGuidanceScale = "NFKMLXLTX2ParameterModalityGuidanceScale"
    /// The guidance rescale of both modalities, as an `NSNumber`; 0 turns it off. See
    /// ``NFKMLXLTX2Generator/guidanceRescale``. Introduced in InferKit 0.4.0.
    @objc public static let guidanceRescale = "NFKMLXLTX2ParameterGuidanceRescale"
    /// Whether the prompt is first rewritten by LTX-2.5's prompt enhancer (an `NSNumber` Boolean), the
    /// generator's ``NFKMLXLTX2Generator/enhancesPrompts`` by default. Introduced in InferKit 0.4.0.
    @objc public static let promptEnhancement = "NFKMLXLTX2ParameterPromptEnhancement"
    /// The step the denoising passes take, an `NSNumber` holding an ``NFKMLXLTX2Sampler`` raw value; the
    /// generator's ``NFKMLXLTX2Generator/sampler`` by default. Introduced in InferKit 0.4.0.
    @objc public static let sampler = "NFKMLXLTX2ParameterSampler"
}

extension NFKMLXLTX2Generator {

    /// Whether the DFR recipe runs on the loaded release: LTX-2.5's distilled transformer with its spatial
    /// upsampler.
    var takesDFR: Bool { variant == .ltx25 && hasSpatialUpsampler }

    /// The request inputs the backend reads: the first frame only where the release runs DFR.
    var backendInputKeys: Set<String> {
        Set([NFKInputPrompt, NFKInputNegativePrompt]).union(takesDFR ? [NFKInputImage] : [])
    }

    /// The request parameters the backend reads: the step count only where the generator holds no
    /// ``sigmas``, and each optional path's keys only where the release holds the path's components.
    var backendParameterKeys: Set<String> {
        var keys: Set<String> = [
            NFKParameterFrameCount, NFKParameterWidth, NFKParameterHeight, NFKParameterFramesPerSecond,
            NFKParameterSeed, NFKParameterGuidanceScale, NFKMLXLTX2ParameterKey.audioGuidanceScale,
            NFKMLXLTX2ParameterKey.spatioTemporalGuidanceScale, NFKMLXLTX2ParameterKey.modalityGuidanceScale,
            NFKMLXLTX2ParameterKey.guidanceRescale, NFKMLXLTX2ParameterKey.sampler,
        ]
        if sigmas == nil { keys.insert(NFKParameterSteps) }
        if hasDiffusionDecoder { keys.insert(NFKMLXLTX2ParameterKey.diffusionDecode) }
        if hasSpatialUpsampler { keys.insert(NFKMLXLTX2ParameterKey.twoStageRefinement) }
        if hasTemporalUpsampler { keys.insert(NFKMLXLTX2ParameterKey.temporalUpsampling) }
        if canEnhancePrompts { keys.insert(NFKMLXLTX2ParameterKey.promptEnhancement) }
        return takesDFR ? keys.union(Self.dfrParameterKeys) : keys
    }

    /// Refuses a request that asks for DFR, or gives the first frame DFR opens on, where the release does not
    /// run it. A switch whose component the release lacks is refused by the clip itself.
    func verifyDFR(_ request: NFKInferenceRequest) throws {
        guard variant != .ltx25 else { return }
        if request.input(forKey: NFKInputImage) != nil {
            throw NFKMLXError.unsupportedConfiguration(
                "\(modelName) takes no \(NFKInputImage); LTX-2.5's DFR recipe is what opens on a first frame")
        }
        if NFKMLXGenerationBackend.number(request, NFKMLXLTX2ParameterKey.dfr)?.boolValue == true {
            throw NFKMLXError.unsupportedConfiguration(
                "\(modelName) takes no \(NFKMLXLTX2ParameterKey.dfr); DFR runs on \(NFKMLXLTX2Variant.ltx25.modelName)")
        }
    }

    /// The generator behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` (required), `NFKInputNegativePrompt`, and, on a release that
    /// runs DFR, `NFKInputImage` (the still a DFR clip opens on), and returns an
    /// `NFKVideoAsset` (a QuickTime movie in the temporary directory whose audio track is the generated
    /// soundtrack) under `NFKOutputVideo` and the soundtrack alone as an `NFKAudioAsset` (a stereo WAV at
    /// ``audioSampleRate``) under `NFKOutputAudio`. Parameters: `NFKParameterFrameCount` (the duration head's
    /// prediction where the release ships one, else 121),
    /// `NFKParameterWidth` (768), `NFKParameterHeight` (512), `NFKParameterFramesPerSecond` (the generator's
    /// ``frameRate``), `NFKParameterSeed` (0), `NFKParameterSteps` and `NFKParameterGuidanceScale` (the
    /// generator's ``steps`` and ``guidance``), the ``NFKMLXLTX2ParameterKey`` scales, and
    /// ``NFKMLXLTX2ParameterKey/sampler`` (the generator's ``sampler``). The backend declares what the loaded
    /// release reads: a switch only where the release holds its component, and `NFKParameterSteps` only where
    /// the generator holds no ``sigmas`` when the backend is made, which a distilled release does. A request's
    /// values apply to that request only. The job reports progress after each denoising step. Introduced in
    /// InferKit 0.4.0.
    @objc(inferenceBackend)
    public func inferenceBackend() -> any NFKInferenceBackend {
        let declared = backendParameterKeys
        return NFKMLXGenerationBackend(identifier: modelName, inputKeys: backendInputKeys, parameterKeys: declared,
                                       outputKeys: [NFKOutputVideo, NFKOutputAudio]) { [self] request, job in
            try verifyDFR(request)
            let prompt = try NFKMLXGenerationBackend.requiredText(request, NFKInputPrompt)
            let negative = NFKMLXGenerationBackend.text(request, NFKInputNegativePrompt)
            func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
            let saved = (steps, guidance, audioGuidance, spatioTemporalGuidance, modalityGuidance, guidanceRescale,
                         frameRate, enhancesPrompts, sampler)
            defer {
                (steps, guidance, audioGuidance, spatioTemporalGuidance, modalityGuidance, guidanceRescale,
                 frameRate, enhancesPrompts, sampler) = saved
            }
            if let value = parameter(NFKMLXLTX2ParameterKey.sampler) {
                guard let chosen = NFKMLXLTX2Sampler(rawValue: value.intValue) else {
                    throw NFKMLXError.unsupportedConfiguration("\(value) names no NFKMLXLTX2Sampler")
                }
                sampler = chosen
            }
            enhancesPrompts = parameter(NFKMLXLTX2ParameterKey.promptEnhancement)?.boolValue ?? enhancesPrompts
            if declared.contains(NFKParameterSteps) {
                steps = parameter(NFKParameterSteps)?.intValue ?? steps
            }
            guidance = parameter(NFKParameterGuidanceScale)?.floatValue ?? guidance
            audioGuidance = parameter(NFKMLXLTX2ParameterKey.audioGuidanceScale)?.floatValue ?? audioGuidance
            spatioTemporalGuidance = parameter(NFKMLXLTX2ParameterKey.spatioTemporalGuidanceScale)?.floatValue
                ?? spatioTemporalGuidance
            modalityGuidance = parameter(NFKMLXLTX2ParameterKey.modalityGuidanceScale)?.floatValue ?? modalityGuidance
            guidanceRescale = parameter(NFKMLXLTX2ParameterKey.guidanceRescale)?.floatValue ?? guidanceRescale
            frameRate = parameter(NFKParameterFramesPerSecond)?.floatValue ?? frameRate
            let restoreDecodePaths = applyingDecodePathParameters(parameter)
            defer { restoreDecodePaths() }
            let restoreDFR = applyingDFRParameters(parameter)
            defer { restoreDFR() }
            let restoreImage = try applyingDFRImage(request)
            defer { restoreImage() }
            try decodePaths.verifyAvailable()
            job.reportProgress(0)
            let total = reportedSteps
            let (video, audio) = try clip(forPrompt: prompt, negativePrompt: negative,
                                          frames: parameter(NFKParameterFrameCount)?.intValue,
                                          width: parameter(NFKParameterWidth)?.intValue ?? 768,
                                          height: parameter(NFKParameterHeight)?.intValue ?? 512,
                                          seed: NFKMLXGenerationBackend.seed(request)) { step in
                job.reportProgress(Double(step + 1) / Double(total + 1))
            }
            if job.status == .cancelled { return nil }
            let result = try Self.result(video: video, audio: audio, framesPerSecond: Double(outputFrameRate),
                                         sampleRate: audioSampleRate, identifier: modelName)
            job.reportProgress(1)
            return result
        }
    }

    /// The movie with its soundtrack under `NFKOutputVideo` and the soundtrack alone under `NFKOutputAudio`.
    static func result(video: MLXArray, audio: MLXArray, framesPerSecond: Double, sampleRate: Int,
                       identifier: String) throws -> NFKInferenceResult {
        let frames = try (0 ..< video.dim(0)).map { try NFKMLXGenerationBackend.cgImage(video[$0]) }
        guard let first = frames.first else { throw NFKMLXError.noOutput }
        let samples = audio.asType(.float32).reshaped([-1]).asArray(Float.self)
        let channels = audio.dim(1)
        let soundtrack = NFKMLXVideoFile.Soundtrack(samples: samples, sampleRate: sampleRate, channels: channels)
        let stem = FileManager.default.temporaryDirectory.appendingPathComponent("\(identifier)-\(UUID().uuidString)")
        let movie = stem.appendingPathExtension("mov"), wave = stem.appendingPathExtension("wav")
        try NFKMLXVideoFile.write(frames, framesPerSecond: framesPerSecond, soundtrack: soundtrack, to: movie)
        try NFKMLXWaveFile.write(samples: samples, sampleRate: sampleRate, channels: channels, to: wave)
        let seconds = Double(samples.count / channels) / Double(sampleRate)
        return NFKInferenceResult(outputs: [
            NFKOutputVideo: NFKVideoAsset(fileURL: movie, durationSeconds: Double(frames.count) / framesPerSecond,
                                          framesPerSecond: framesPerSecond,
                                          dimensions: CGSize(width: first.width, height: first.height)),
            NFKOutputAudio: NFKAudioAsset(fileURL: wave, durationSeconds: seconds, sampleRate: Double(sampleRate),
                                          channelCount: channels),
        ])
    }

    /// Assembles the model from a downloaded release directory, held as ``NFKMLXResidency/automatic``
    /// decides, and returns it behind the InferKit contract (``inferenceBackend()``). The directory's
    /// transformer says which release it is. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL).inferenceBackend()
    }

    /// ``backend(directoryURL:)`` holding the stages as `residency` says. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL, residency: residency).inferenceBackend()
    }

    /// ``NFKMLXLTX2Generator/generator(directoryURL:variant:residency:)`` as a backend. Introduced in InferKit
    /// 0.4.0.
    @objc(backendWithDirectoryURL:variant:residency:error:)
    public static func backend(directoryURL: URL, variant: NFKMLXLTX2Variant,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL, variant: variant, residency: residency).inferenceBackend()
    }

    /// Downloads `variant`'s release (its ``NFKMLXLTX2Variant/releaseRepo`` when `repo` is nil) and returns
    /// the model behind the InferKit contract.
    ///
    /// @discussion LTX-2.3 is about 95 GB to download and LTX-2.5, whose repository is gated, about 70 GB. A file already in
    /// the cache is not fetched again. The call blocks on the network, so run it off the main and render
    /// threads. Introduced in InferKit 0.4.0.
    @objc(backendWithVariant:repo:revision:cacheDirectoryURL:residency:error:)
    public static func backend(variant: NFKMLXLTX2Variant, repo: String?, revision: String?, cacheDirectoryURL: URL?,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try generator(variant: variant, repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                          residency: residency).inferenceBackend()
        }
    }

    /// The asynchronous form of ``backend(variant:repo:revision:cacheDirectoryURL:residency:)``. The handler
    /// runs on a background queue. Introduced in InferKit 0.4.0.
    @objc(backendWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func backend(variant: NFKMLXLTX2Variant, repo: String?, revision: String?, cacheDirectoryURL: URL?,
                               residency: NFKMLXResidency,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(variant: variant, repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                        residency: residency)
        }
    }

    /// Registers every variant under its ``NFKMLXLTX2Variant/modelName``. The registry's URL is the
    /// release directory; nil is refused, and so is a directory holding the other release. The load options
    /// the factory reads are the residency, the transformer's precision, and a runtime weight quantization
    /// of the transformer. Introduced in InferKit 0.4.0.
    @objc public static func register() {
        for variant in NFKMLXLTX2Variant.allCases {
            NFKMLXModelRegistry.register(name: variant.modelName,
                                         consumes: [NFKModelLoadOptionResidency, NFKModelLoadOptionPrecision,
                                                    NFKModelLoadOptionQuantizationBits,
                                                    NFKModelLoadOptionQuantizationGroupSize]) { location, options in
                guard let location else {
                    throw NFKMLXError.unsupportedConfiguration(
                        "\(variant.modelName) needs the release directory; there is no random-weights form")
                }
                _ = try options.cast(of: variant.modelName, offering: [:], reading: [NFKModelPrecisionFloat32, NFKModelPrecisionBFloat16])
                return try generator(directoryURL: location, residency: options.residency, options: options,
                                     variant: variant).inferenceBackend()
            }
        }
    }
}
