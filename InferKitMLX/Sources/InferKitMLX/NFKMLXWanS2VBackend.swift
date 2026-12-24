//
//  NFKMLXWanS2VBackend.swift
//  InferKitMLX
//
//  Wan 2.2 S2V-14B speech-to-video behind the InferKit contract.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

extension NFKMLXGenerationParameterKey {
    /// The most segments a segmented video generator generates (`NSNumber` integer). Wan 2.2 S2V reads it
    /// (`--num_clip`); absent, it generates as many as the speech covers. Introduced in InferKit 0.4.0.
    @objc public static let segmentCount = "NFKMLXParameterSegmentCount"
    /// Whether a video generator starts the clip from its reference image (`NSNumber` Boolean). Wan 2.2 S2V reads
    /// it (`--start_from_ref`); its default is false. Introduced in InferKit 0.4.0.
    @objc public static let startsFromReference = "NFKMLXParameterStartsFromReference"
    /// The flow shift of a flow-matching sampler's schedule (`NSNumber` float). Wan 2.2 S2V reads it; its default
    /// is ``NFKMLXWanS2VGenerator/shift``. Introduced in InferKit 0.4.0.
    @objc public static let flowShift = "NFKMLXParameterFlowShift"
}

extension NFKMLXWanS2VGenerator {

    /// The request inputs the backend reads.
    static let backendInputKeys: Set<String> = [NFKInputPrompt, NFKInputNegativePrompt, NFKInputImage, NFKInputAudio,
                                                NFKInputVideo]

    /// The request parameters the backend reads.
    static let backendParameterKeys: Set<String> = [
        NFKParameterWidth, NFKParameterHeight, NFKParameterSeed, NFKParameterSteps, NFKParameterGuidanceScale,
        NFKMLXGenerationParameterKey.segmentLength, NFKMLXGenerationParameterKey.segmentCount,
        NFKMLXGenerationParameterKey.startsFromReference, NFKMLXGenerationParameterKey.flowShift,
    ]

    /// Mono 16 kHz samples from an audio input (an `NFKAudioAsset` or WAV `Data`, or an `AVAudioPCMBuffer`), the
    /// channels averaged and the rate resampled to 16 kHz, as `librosa.load(path, sr=16000)` loads them. `model`
    /// names the model in the error a request without speech raises.
    static func speechSamples(_ value: Any?, model: String = "Wan 2.2 S2V") throws -> [Float] {
        let (samples, rate, channels) = try NFKMLXGenerationBackend.audio(
            value, missing: "a \(model) request needs speech under NFKInputAudio")
        let mono = channels > 1
            ? (0 ..< samples.count / channels).map { frame in
                (0 ..< channels).reduce(Float(0)) { $0 + samples[frame * channels + $1] } / Float(channels)
            }
            : samples
        return NFKMLXAudioRate.matched(mono, from: rate, to: NFKMLXWav2Vec2Processor.sampleRate)
    }

    /// The first `count` frames of a pose video at 16 frames per second as the reference reads them
    /// (`read_last_n_frames(reverse=True)`): every `round(rate / 16)`-th frame from the first.
    static func poseFrames(_ clip: NFKMLXVideoFile.Clip, count: Int) -> [CGImage] {
        poseIndices(frameCount: clip.frames.count, framesPerSecond: clip.framesPerSecond, count: count).map { clip.frames[$0] }
    }

    /// ``poseFrames(_:count:)`` of the video at `url`, decoding only the frames it takes.
    static func poseFrames(at url: URL, count: Int) throws -> [CGImage] {
        let timing = try NFKMLXVideoFile.timing(of: url)
        let indices = poseIndices(frameCount: timing.frameCount, framesPerSecond: timing.framesPerSecond, count: count)
        guard !indices.isEmpty else { return [] }
        return try NFKMLXVideoFile.read(url, frames: indices, frameLimit: indices.count).frames
    }

    /// The source frames ``poseFrames(_:count:)`` takes from a video of `frameCount` frames at `framesPerSecond`.
    static func poseIndices(frameCount: Int, framesPerSecond: Double, count: Int) -> [Int] {
        let interval = max(1, Int((framesPerSecond / 16).rounded(.toNearestOrEven)))
        return Array(stride(from: 0, to: frameCount, by: interval).prefix(max(count, 0)))
    }

    /// A bound on the segments `speechSamples` 16 kHz samples drive at 16 frames a second: the pipeline's whole
    /// segments plus one (`NFKMLXWanS2VPipeline.buckets`), and one more for the feature rows wav2vec2's
    /// interpolation rounds up, so a pose read never stops short of the clip.
    static func segmentBound(speechSamples: Int, framesPerSegment: Int) -> Int {
        speechSamples * 16 / NFKMLXWav2Vec2Processor.sampleRate / max(framesPerSegment, 1) + 2
    }

    /// The clip size of a `width` × `height` reference image within `maximumArea`, and the segment settings of a
    /// run, refused where no clip can be made of them.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for an area under 64 × 64, a picture whose shape leaves a
    ///   side under 64 within the area, a segment length that is no positive multiple of 4, or a segment count
    ///   below 1.
    static func verifiedClipSize(imageWidth width: Int, imageHeight height: Int, maximumArea: Int) throws
        -> (width: Int, height: Int) {
        guard width > 0, height > 0, maximumArea >= 64 * 64 else {
            throw NFKMLXError.unsupportedConfiguration(
                "an S2V clip's area (\(NFKParameterWidth) × \(NFKParameterHeight)) is at least 64 × 64 pixels, not \(maximumArea)")
        }
        let size = clipSize(imageWidth: width, imageHeight: height, maximumArea: maximumArea)
        guard size.width >= 64, size.height >= 64 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a \(width) × \(height) reference image has no clip of 64-pixel sides within \(maximumArea) pixels")
        }
        return size
    }

    static func verify(framesPerSegment: Int, segments: Int?) throws {
        guard framesPerSegment > 0, framesPerSegment % 4 == 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "an S2V segment generates a positive multiple of 4 frames, not \(framesPerSegment)")
        }
        guard segments.map({ $0 >= 1 }) ?? true else {
            throw NFKMLXError.unsupportedConfiguration("an S2V clip is at least one segment, not \(segments ?? 0)")
        }
    }

    /// The area a request's sides bound the clip to: a side the request leaves out is `generate.py`'s 1280 or
    /// 720, and nil where it gives neither.
    static func requestedArea(width: Int?, height: Int?) -> Int? {
        width == nil && height == nil ? nil : (width ?? 1280) * (height ?? 720)
    }

    /// The generator behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` (required), `NFKInputNegativePrompt`, the reference image
    /// under `NFKInputImage` (required), the speech under `NFKInputAudio` (required, at any rate, resampled to 16 kHz
    /// by `speechSamples(_:model:)`),
    /// and a pose video under `NFKInputVideo` (an `NFKVideoAsset` with a file URL, `poseFrames(_:count:)`). It
    /// returns an `NFKVideoAsset` (a QuickTime movie at 16 frames per second in the temporary directory whose audio
    /// track is the speech, cut to the clip, as the reference's `merge_video_audio` muxes it) under `NFKOutputVideo`. Parameters: `NFKParameterWidth` × `NFKParameterHeight` bound the clip's area
    /// (``maximumArea``; with one of the two, the other is 1280 or 720), `NFKParameterSeed` (0), `NFKParameterSteps` and `NFKParameterGuidanceScale` (``steps``
    /// and ``guidance``), ``NFKMLXGenerationParameterKey/segmentLength`` (``framesPerSegment``),
    /// ``NFKMLXGenerationParameterKey/segmentCount``, ``NFKMLXGenerationParameterKey/startsFromReference``, and
    /// ``NFKMLXGenerationParameterKey/flowShift`` (``shift``). A request's values apply to that request only.
    /// Introduced in InferKit 0.4.0.
    @objc(inferenceBackend)
    public func inferenceBackend() -> any NFKInferenceBackend {
        let identifier = Self.modelName
        return NFKMLXGenerationBackend(identifier: identifier, inputKeys: Self.backendInputKeys,
                                       parameterKeys: Self.backendParameterKeys,
                                       outputKeys: [NFKOutputVideo]) { [self] request, job in
            let prompt = try NFKMLXGenerationBackend.requiredText(request, NFKInputPrompt)
            let negative = NFKMLXGenerationBackend.text(request, NFKInputNegativePrompt)
            guard let image = try NFKMLXGenerationBackend.image(request, NFKInputImage) else {
                throw NFKMLXError.unsupportedConfiguration("an S2V request needs a reference image under NFKInputImage")
            }
            let speech = try Self.speechSamples(request.input(forKey: NFKInputAudio))
            func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
            let saved = (steps, guidance, shift, framesPerSegment, maximumArea)
            defer { (steps, guidance, shift, framesPerSegment, maximumArea) = saved }
            steps = parameter(NFKParameterSteps)?.intValue ?? steps
            guidance = parameter(NFKParameterGuidanceScale)?.floatValue ?? guidance
            shift = parameter(NFKMLXGenerationParameterKey.flowShift)?.doubleValue ?? shift
            framesPerSegment = parameter(NFKMLXGenerationParameterKey.segmentLength)?.intValue ?? framesPerSegment
            maximumArea = Self.requestedArea(width: parameter(NFKParameterWidth)?.intValue,
                                             height: parameter(NFKParameterHeight)?.intValue) ?? maximumArea
            let segments = parameter(NFKMLXGenerationParameterKey.segmentCount)?.intValue
            try Self.verify(framesPerSegment: framesPerSegment, segments: segments)
            let size = try Self.verifiedClipSize(imageWidth: image.width, imageHeight: image.height, maximumArea: maximumArea)
            let reference = try Self.preparedPicture(image, width: size.width, height: size.height)
            var pose: MLXArray?
            if let value = request.input(forKey: NFKInputVideo) {
                guard let asset = value as? NFKVideoAsset, let url = asset.fileURL else {
                    throw NFKMLXError.unsupportedConfiguration("the pose video is an NFKVideoAsset with a file URL")
                }
                let count = framesPerSegment * min(segments ?? Int.max, Self.segmentBound(speechSamples: speech.count,
                                                                                          framesPerSegment: framesPerSegment))
                pose = stacked(try Self.poseFrames(at: url, count: count).map {
                    try Self.preparedPicture($0, width: size.width, height: size.height)
                })
            }
            job.reportProgress(0)
            let clip = try generate(prompt: prompt, negativePrompt: negative, reference: reference, audio: speech,
                                    pose: pose,
                                    startsFromReference: parameter(NFKMLXGenerationParameterKey.startsFromReference)?.boolValue ?? false,
                                    segments: segments, seed: NFKMLXGenerationBackend.seed(request),
                                    progress: { job.reportProgress(0.99 * $0) })
            if job.status == .cancelled { return nil }
            let output = try NFKMLXGenerationBackend.videoResult(
                clip, framesPerSecond: framesPerSecond,
                soundtrack: NFKMLXVideoFile.Soundtrack(samples: speech, sampleRate: NFKMLXWav2Vec2Processor.sampleRate, channels: 1),
                identifier: identifier)
            job.reportProgress(1)
            return output
        }
    }

    /// Generates a clip and returns its frames as `CGImage`s: `referenceImage` speaking `audio` (mono 16 kHz
    /// samples as `NSNumber` floats or one WAV `NSData`), optionally driven by `poseFrames`, as
    /// ``video(forPrompt:negativePrompt:referenceImage:audio:poseFrames:startsFromReference:segments:seed:)``
    /// describes; `segments` 0 generates as many as the speech covers. Objective-C reads each element as
    /// `(__bridge CGImageRef)`. Introduced in InferKit 0.4.0.
    @objc(framesForPrompt:negativePrompt:referenceImage:audio:poseFrames:startsFromReference:segments:seed:error:)
    public func frames(forPrompt prompt: String, negativePrompt: String?, referenceImage: CGImage, audio: Any,
                       poseFrames: [Any]?, startsFromReference: Bool, segments: Int, seed: UInt64) throws -> [Any] {
        let samples: [Float]
        if let numbers = audio as? [NSNumber] {
            samples = numbers.map(\.floatValue)
        } else {
            samples = try Self.speechSamples(audio)
        }
        let poses = try poseFrames?.map { try NFKMLXGenerationBackend.cgImage(fromInput: $0) }
        let clip = try video(forPrompt: prompt, negativePrompt: negativePrompt, referenceImage: referenceImage,
                             audio: samples, poseFrames: poses, startsFromReference: startsFromReference,
                             segments: segments == 0 ? nil : segments, seed: seed)
        return try (0 ..< clip.dim(0)).map { try NFKMLXImageBridge.cgImage(from: clip[$0], options: NFKMLXImageOptions()) }
    }

    // MARK: Backend factories

    /// Assembles the model from a downloaded release directory, held as ``NFKMLXResidency/automatic`` decides,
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

    /// ``backend(directoryURL:residency:)`` with the weights at `precision` and the transformer's block weights
    /// packed to `quantizationBits`, as ``generator(directoryURL:residency:precision:quantizationBits:)`` reads
    /// them. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                               quantizationBits: Int) throws -> any NFKInferenceBackend {
        try generator(directoryURL: directoryURL, residency: residency, precision: precision,
                      quantizationBits: quantizationBits).inferenceBackend()
    }

    /// Downloads the release (or `repo`) and returns the model behind the InferKit contract. Introduced in
    /// InferKit 0.4.0.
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
        NFKMLXGenerationBackend.registerDirectoryModel(modelName) { directory in
            try generator(directoryURL: directory).inferenceBackend()
        }
    }
}

extension NFKMLXGenerationBackend {

    /// The samples of an audio input: a WAV file's (an `NFKAudioAsset`), WAV `Data`'s, or an `AVAudioPCMBuffer`'s.
    ///
    /// - Throws: `missing` for an absent input, and an error naming the accepted forms for one that cannot be read.
    static func audio(_ value: Any?, missing: String) throws -> (samples: [Float], sampleRate: Int, channels: Int) {
        guard let value else { throw NFKMLXError.unsupportedConfiguration(missing) }
        guard let audio = NFKMLXLiveAudio.samples(from: value), !audio.samples.isEmpty, audio.sampleRate > 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "the audio under \(NFKInputAudio) is unreadable; it is a WAV file (an NFKAudioAsset with a file URL), "
                + "WAV data, or a float32 or int16 AVAudioPCMBuffer, and holds at least one sample")
        }
        return audio
    }

    /// ``videoResult(_:framesPerSecond:identifier:)`` with `soundtrack` muxed as the movie's audio track, cut to
    /// the clip's duration where it runs longer: the shorter of the two, as the Wan and SkyReels references mux a
    /// clip and its driving audio.
    static func videoResult(_ clip: MLXArray, framesPerSecond: Double, soundtrack: NFKMLXVideoFile.Soundtrack,
                            identifier: String) throws -> NFKInferenceResult {
        let frames = try (0 ..< clip.dim(0)).map { try cgImage(clip[$0]) }
        guard let first = frames.first else { throw NFKMLXError.noOutput }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(identifier)-\(UUID().uuidString).mov")
        try NFKMLXVideoFile.write(frames, framesPerSecond: framesPerSecond,
                                  soundtrack: soundtrack.cut(toSeconds: Double(frames.count) / framesPerSecond), to: url)
        let asset = NFKVideoAsset(fileURL: url,
                                  durationSeconds: Double(frames.count) / framesPerSecond,
                                  framesPerSecond: framesPerSecond,
                                  dimensions: CGSize(width: first.width, height: first.height))
        return NFKInferenceResult(outputs: [NFKOutputVideo: asset])
    }
}

extension NFKMLXVideoFile.Soundtrack {

    /// The soundtrack's first `seconds`, or the whole soundtrack where it is no longer.
    func cut(toSeconds seconds: Double) -> NFKMLXVideoFile.Soundtrack {
        let frames = min(samples.count / max(channels, 1), Int((seconds * Double(sampleRate)).rounded(.up)))
        return NFKMLXVideoFile.Soundtrack(samples: Array(samples.prefix(frames * channels)), sampleRate: sampleRate,
                                          channels: channels)
    }
}
