//
//  NFKMLXQwen3TTSBackend.swift
//  InferKitMLX
//
//  Qwen3-TTS as an InferKit speech backend: the request keys, the five releases, and the Objective-C
//  factories.
//

import Foundation
import InferKit
import MLX

/// The request-parameter keys for the Qwen3-TTS options that have no core key, so an Objective-C caller
/// sets them per request the way it sets `NFKParameterTemperature`.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXQwen3TTSParameterKey)
public final class NFKMLXQwen3TTSParameterKey: NSObject {
    /// The language to speak, an `NSString` naming one of ``NFKMLXQwen3TTS/languageNames`` or `auto`, the
    /// default, which lets the talker infer it.
    @objc public static let language = "NFKMLXQwen3TTSParameterLanguage"
    /// A description of the voice or the delivery, an `NSString`. VoiceDesign releases describe their voice
    /// with it, and CustomVoice releases above 0.6B direct their speaker's delivery; other releases ignore it.
    @objc public static let instruction = "NFKMLXQwen3TTSParameterInstruction"
    /// The transcript of the clip under `NFKInputVoiceReference`, an `NSString`. With it a Base release
    /// clones in context, from the clip's codes and its x-vector; without it, from the x-vector alone.
    @objc public static let referenceTranscript = "NFKMLXQwen3TTSParameterReferenceTranscript"
    /// Whether the whole text enters before the first frame, an `NSNumber` Boolean. The default follows the
    /// reference: false for a cloned voice, which then reads one text token per frame, and true otherwise.
    @objc public static let nonStreamingText = "NFKMLXQwen3TTSParameterNonStreamingText"
    /// The code predictor's sampling temperature, an `NSNumber` float; the release's default is 0.9.
    @objc public static let predictorTemperature = "NFKMLXQwen3TTSParameterPredictorTemperature"
    /// The code predictor's top-k, an `NSNumber` integer; the release's default is 50.
    @objc public static let predictorTopK = "NFKMLXQwen3TTSParameterPredictorTopK"
}

/// The published Qwen3-TTS 12 Hz releases. Introduced in InferKit 0.4.0.
@objc public enum NFKMLXQwen3TTSRelease: Int, Sendable, CaseIterable {
    /// `Qwen/Qwen3-TTS-12Hz-0.6B-Base`: voice cloning.
    case base0_6B
    /// `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`: nine named speakers.
    case customVoice0_6B
    /// `Qwen/Qwen3-TTS-12Hz-1.7B-Base`: voice cloning.
    case base1_7B
    /// `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`: nine named speakers, directed by an instruction.
    case customVoice1_7B
    /// `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`: a voice an instruction describes.
    case voiceDesign1_7B

    /// The release's Hugging Face repository.
    public var repository: String {
        switch self {
        case .base0_6B: return "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
        case .customVoice0_6B: return "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
        case .base1_7B: return "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        case .customVoice1_7B: return "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
        case .voiceDesign1_7B: return "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
        }
    }

    /// The commit the release is measured at, which a download without a revision fetches.
    public var revision: String {
        switch self {
        case .base0_6B: return "5d83992436eae1d760afd27aff78a71d676296fc"
        case .customVoice0_6B: return "85e237c12c027371202489a0ec509ded67b5e4b5"
        case .base1_7B: return "fd4b254389122332181a7c3db7f27e918eec64e3"
        case .customVoice1_7B: return "0c0e3051f131929182e2c023b9537f8b1c68adfe"
        case .voiceDesign1_7B: return "5ecdb67327fd37bb2e042aab12ff7391903235d3"
        }
    }

    /// The release's `NFKMLXModelRegistry` name.
    public var modelName: String {
        switch self {
        case .base0_6B: return "qwen3-tts-12hz-0.6b-base"
        case .customVoice0_6B: return "qwen3-tts-12hz-0.6b-customvoice"
        case .base1_7B: return "qwen3-tts-12hz-1.7b-base"
        case .customVoice1_7B: return "qwen3-tts-12hz-1.7b-customvoice"
        case .voiceDesign1_7B: return "qwen3-tts-12hz-1.7b-voicedesign"
        }
    }
}

/// Holds a loaded release and the last cloned voice, so a run of requests in one voice prepares it once.
private final class NFKQwen3TTSHolder: @unchecked Sendable {
    let model: NFKMLXQwen3TTS
    private let lock = NSLock()
    private var cloned: (clip: Data, transcript: String?, voice: NFKMLXQwen3TTSVoice)?

    init(_ model: NFKMLXQwen3TTS) {
        self.model = model
    }

    func voice(for request: NFKInferenceRequest) throws -> NFKMLXQwen3TTSVoice? {
        guard let clip = try NFKMLXChatterbox.referenceClip(of: request) else {
            if model.variant == .base {
                throw NFKMLXError.unsupportedConfiguration(
                    "a Qwen3-TTS Base release clones the voice of a clip under \(NFKInputVoiceReference)")
            }
            return nil
        }
        guard model.variant == .base else {
            throw NFKMLXError.unsupportedConfiguration("only a Qwen3-TTS Base release clones a voice")
        }
        let transcript = NFKMLXGenerationBackend.parameterText(request, NFKMLXQwen3TTSParameterKey.referenceTranscript)
        lock.lock()
        defer { lock.unlock() }
        if let cloned, cloned.clip == clip, cloned.transcript == transcript {
            return cloned.voice
        }
        guard let wave = NFKMLXWaveFile.read(clip) else {
            throw NFKMLXError.unsupportedConfiguration("the \(NFKInputVoiceReference) clip is not a readable WAV")
        }
        let samples = NFKMLXQwen3TTS.resampled(wave.samples, from: wave.sampleRate)
        let voice = try model.voice(samples: samples, transcript: transcript)
        eval(voice.embedding)
        if let codes = voice.codes { eval(codes) }
        cloned = (clip, transcript, voice)
        return voice
    }
}

extension NFKMLXQwen3TTS {

    /// The request parameters every release reads beside `NFKParameterSampleRate`.
    private static let sharedParameterKeys: Set<String> = [
        NFKParameterTemperature, NFKParameterTopK, NFKParameterTopP, NFKParameterRepetitionPenalty,
        NFKParameterMaxTokens, NFKParameterSeed, NFKMLXQwen3TTSParameterKey.language,
        NFKMLXQwen3TTSParameterKey.nonStreamingText, NFKMLXQwen3TTSParameterKey.predictorTemperature,
        NFKMLXQwen3TTSParameterKey.predictorTopK,
    ]

    /// The request parameters a release reads beside `NFKParameterSampleRate`: the shared ones, the speaker
    /// of a CustomVoice release, the clip transcript of a Base release, and the instruction where the
    /// release reads one.
    static func requestParameterKeys(for configuration: NFKMLXQwen3TTSConfiguration) -> Set<String> {
        var keys = sharedParameterKeys
        if configuration.variant == .customVoice {
            keys.insert(NFKParameterVoice)
        }
        if configuration.variant == .base {
            keys.insert(NFKMLXQwen3TTSParameterKey.referenceTranscript)
        }
        if configuration.readsInstruction {
            keys.insert(NFKMLXQwen3TTSParameterKey.instruction)
        }
        return keys
    }

    /// The request inputs a release reads beside the text: a Base release's voice clip.
    static func requestInputKeys(for configuration: NFKMLXQwen3TTSConfiguration) -> Set<String> {
        configuration.variant == .base ? [NFKInputVoiceReference] : []
    }

    /// The speaker a CustomVoice release uses when a request names none.
    static let defaultSpeakerName = "vivian"

    /// The speaker of a request to a CustomVoice release: the one it names, else ``defaultSpeakerName`` where
    /// the release has it, else the release's first by name. Nil for a release without speakers.
    static func speakerName(requested: String?, among names: [String]) -> String? {
        if let requested { return requested }
        return names.contains(defaultSpeakerName) ? defaultSpeakerName : names.first
    }

    /// `samples` at 24 kHz: `torchaudio.functional.resample`'s windowed sinc where the clip has another rate.
    /// The reference resamples with librosa's default soxr filter, so a clip recorded at 24 kHz is the one
    /// whose voice matches the reference's exactly.
    static func resampled(_ samples: [Float], from rate: Int) -> [Float] {
        guard rate != sampleRateHertz else { return samples }
        let front = NFKMLXLTX2MelFrontEnd(sampleRate: sampleRateHertz)
        return front.resampled(MLXArray(samples).reshaped([1, -1]), from: rate).reshaped([-1]).asArray(Float.self)
    }

    static let sampleRateHertz = 24_000

    /// The release's sampling defaults with the request's settings over them.
    func options(for request: NFKInferenceRequest) throws -> NFKMLXQwen3TTSGenerationOptions {
        try Self.options(for: request, over: defaultOptions)
    }

    /// `defaults` with the request's settings over them. Throws for a top-p outside (0, 1].
    static func options(for request: NFKInferenceRequest,
                        over defaults: NFKMLXQwen3TTSGenerationOptions) throws -> NFKMLXQwen3TTSGenerationOptions {
        var options = defaults
        func number(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
        if let value = number(NFKParameterTemperature) {
            options.temperature = value.floatValue
            options.sampling = value.floatValue > 0
        }
        if let value = number(NFKParameterTopK) { options.topK = value.intValue }
        if let value = try NFKMLXStepSampling.topP(from: request) { options.topP = value }
        if let value = number(NFKParameterRepetitionPenalty) { options.repetitionPenalty = value.floatValue }
        if let value = number(NFKParameterMaxTokens) { options.maximumTokens = value.intValue }
        if let value = number(NFKParameterSeed) { options.seed = value.uint64Value }
        if let value = number(NFKMLXQwen3TTSParameterKey.predictorTemperature) {
            options.predictorTemperature = value.floatValue
            options.predictorSampling = value.floatValue > 0
        }
        if let value = number(NFKMLXQwen3TTSParameterKey.predictorTopK) { options.predictorTopK = value.intValue }
        return options
    }

    /// The release as a speech backend: text under `NFKInputPrompt` → a 24 kHz WAV under `NFKOutputAudio`.
    ///
    /// @discussion The release decides the voice:
    /// - Base: the voice of the WAV clip under `NFKInputVoiceReference`, cloned in context when
    ///   ``NFKMLXQwen3TTSParameterKey/referenceTranscript`` gives its transcript and from its x-vector alone
    ///   otherwise. A Base request without a clip fails.
    /// - CustomVoice: the speaker `NFKParameterVoice` names, one of ``speakerNames``. Without one it is
    ///   `vivian`, or the first of ``speakerNames`` in a release that has no such speaker.
    /// - VoiceDesign: the voice ``NFKMLXQwen3TTSParameterKey/instruction`` describes.
    ///
    /// The backend declares the parameters and inputs its release reads: `NFKParameterVoice` for CustomVoice,
    /// the clip and its transcript for Base, and the instruction for VoiceDesign and for CustomVoice above
    /// 0.6B.
    ///
    /// The talker samples at the release's `generation_config.json` defaults, which `NFKParameterTemperature`
    /// (0 is greedy), `NFKParameterTopK`, `NFKParameterTopP`, `NFKParameterRepetitionPenalty`,
    /// `NFKParameterMaxTokens` (frames, 8192 by default), and `NFKParameterSeed` override for one request.
    /// The talker and the speaker encoder load at `precision`; the codec loads at its stored float32.
    ///
    /// `NFKOutputFinishReason` is `NFKFinishReasonLength` when the talker ran to its token limit, which leaves
    /// the end of the text unspoken, and `NFKFinishReasonStop` when it ended the speech itself.
    /// Introduced in InferKit 0.4.0.
    public static func speechBackend(directoryURL: URL, precision: NFKMLXWeightPrecision = .checkpoint,
                                     identifier: String? = nil) throws -> NFKMLXSpeechBackend {
        speechBackend(model: try load(directoryURL: directoryURL, precision: precision), identifier: identifier)
    }

    /// The release as a speech backend under catalog load options: their precision (the stored bfloat16
    /// where they name none) and a runtime weight quantization of the talker and its code predictor.
    static func speechBackend(directoryURL: URL, loadOptions: NFKMLXLoadOptions,
                              identifier: String) throws -> NFKMLXSpeechBackend {
        let model = try load(directoryURL: directoryURL, precision: loadOptions.precision ?? .checkpoint)
        try loadOptions.applyWeightQuantization(to: model.net.talker)
        return speechBackend(model: model, identifier: identifier)
    }

    /// A loaded release as a speech backend, as ``speechBackend(directoryURL:precision:identifier:)`` describes.
    public static func speechBackend(model: NFKMLXQwen3TTS, identifier: String? = nil) -> NFKMLXSpeechBackend {
        let holder = NFKQwen3TTSHolder(model)
        return NFKMLXSpeechBackend(identifier: identifier ?? "qwen3-tts",
                                   configuration: NFKMLXSpeechConfiguration(sampleRate: model.sampleRate, hasFixedRate: true),
                                   parameterKeys: requestParameterKeys(for: model.net.configuration),
                                   inputKeys: requestInputKeys(for: model.net.configuration),
                                   outputKeys: [NFKOutputFinishReason]) { text, _, request in
            let model = holder.model
            let speaker = NFKMLXQwen3TTS.speakerName(
                requested: NFKMLXGenerationBackend.parameterText(request, NFKParameterVoice), among: model.speakerNames)
            if model.variant == .customVoice, speaker == nil {
                throw NFKMLXError.unsupportedConfiguration(
                    "this Qwen3-TTS CustomVoice release names no speakers, so \(NFKParameterVoice) has none to select")
            }
            let voice = try holder.voice(for: request)
            let nonStreaming = NFKMLXGenerationBackend.number(request, NFKMLXQwen3TTSParameterKey.nonStreamingText)?.boolValue
            let (waveform, reachedLimit) = try model.speech(
                text: text,
                language: NFKMLXGenerationBackend.parameterText(request, NFKMLXQwen3TTSParameterKey.language) ?? "auto",
                speaker: model.variant == .customVoice ? speaker : nil,
                instruction: NFKMLXGenerationBackend.parameterText(request, NFKMLXQwen3TTSParameterKey.instruction),
                voice: voice, nonStreaming: nonStreaming, options: try model.options(for: request))
            return NFKMLXSpeechRender(waveform, reachedLimit: reachedLimit)
        }
    }

    /// Builds the backend from a release directory at its stored bfloat16.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> NFKMLXSpeechBackend {
        try speechBackend(directoryURL: directoryURL)
    }

    /// Builds the backend from a release directory at `precision`.
    @objc(backendWithDirectoryURL:precision:error:)
    public static func backend(directoryURL: URL, precision: NFKMLXWeightPrecision) throws -> NFKMLXSpeechBackend {
        try speechBackend(directoryURL: directoryURL, precision: precision)
    }

    static let requiredFiles = ["config.json", "generation_config.json", "vocab.json", "merges.txt",
                                "tokenizer_config.json", "speech_tokenizer/config.json",
                                "speech_tokenizer/model.safetensors"]
    static let optionalFiles = ["preprocessor_config.json", "speech_tokenizer/preprocessor_config.json"]
    static let weightFiles = ["model.safetensors"]

    /// Downloads a release and builds the backend at `precision`.
    ///
    /// @discussion The download is the talker, the speaker encoder where the release has one, the text
    /// tokenizer, and the 12 Hz speech tokenizer: about 2.5 GB for a 0.6B release and 4.5 GB for a 1.7B one. A
    /// file already in the cache is not fetched again. The call blocks on the network, so run it off the
    /// main and render threads. Introduced in InferKit 0.4.0.
    @objc(backendWithRelease:revision:cacheDirectoryURL:precision:error:)
    public static func backend(release: NFKMLXQwen3TTSRelease, revision: String?, cacheDirectoryURL: URL?,
                               precision: NFKMLXWeightPrecision) throws -> NFKMLXSpeechBackend {
        try NFKMLXBuildHolds.keeping {
            let directory = try NFKMLXReleaseDownload.directory(
                repo: release.repository, revision: revision ?? release.revision, cacheDirectoryURL: cacheDirectoryURL,
                required: requiredFiles, optional: optionalFiles, weights: weightFiles)
            return try speechBackend(directoryURL: directory, precision: precision, identifier: release.modelName)
        }
    }

    /// The asynchronous form of ``backend(release:revision:cacheDirectoryURL:precision:)``. The handler runs on
    /// a background queue. Introduced in InferKit 0.4.0.
    @objc(backendWithRelease:revision:cacheDirectoryURL:precision:completionHandler:)
    public static func backend(release: NFKMLXQwen3TTSRelease, revision: String?, cacheDirectoryURL: URL?,
                               precision: NFKMLXWeightPrecision,
                               completionHandler: @escaping (NFKMLXSpeechBackend?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try backend(release: release, revision: revision, cacheDirectoryURL: cacheDirectoryURL, precision: precision)
        }
    }

    /// Registers each release's name with `NFKMLXModelRegistry`; the registry's URL is the release
    /// directory, loaded at its stored bfloat16. Introduced in InferKit 0.4.0.
    @objc public static func register() {
        for release in NFKMLXQwen3TTSRelease.allCases {
            NFKMLXModelRegistry.register(name: release.modelName) { url in
                guard let url else {
                    throw NFKMLXError.unsupportedConfiguration("\(release.modelName) builds from a release directory")
                }
                return try speechBackend(directoryURL: url, identifier: release.modelName)
            }
        }
    }
}
