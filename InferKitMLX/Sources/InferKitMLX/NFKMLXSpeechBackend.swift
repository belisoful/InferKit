//
//  NFKMLXSpeechBackend.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX

/// How the speech backend renders and writes audio.
public struct NFKMLXSpeechConfiguration: @unchecked Sendable {
    /// The output sample rate in hertz.
    public var sampleRate: Int
    /// The directory the WAV file is written to. Defaults to the temporary directory.
    public var outputDirectory: URL
    /// Whether the closure generates at ``sampleRate`` whatever rate it is handed, as a model with one
    /// native rate does. The backend then hands the closure ``sampleRate`` and resamples its waveform to
    /// the rate a request names under `NFKParameterSampleRate`. False, the closure generates at the rate
    /// it is handed. Introduced in InferKit 0.4.0.
    public var hasFixedRate: Bool

    public init(sampleRate: Int = 24000, outputDirectory: URL = FileManager.default.temporaryDirectory,
                hasFixedRate: Bool = false) {
        self.sampleRate = sampleRate
        self.outputDirectory = outputDirectory
        self.hasFixedRate = hasFixedRate
    }
}

/// A synthesis: the waveform and what the model reports beside it, keyed as the result carries it.
struct NFKMLXSpeechRender {
    var waveform: MLXArray
    var outputs: [String: Any] = [:]

    init(_ waveform: MLXArray, outputs: [String: Any] = [:]) {
        self.waveform = waveform
        self.outputs = outputs
    }

    /// A model that writes its speech token by token: `reachedLimit` when the loop ended at its token limit
    /// without the model's stop token, which leaves the speech short of the text.
    init(_ waveform: MLXArray, reachedLimit: Bool) {
        self.init(waveform, outputs: [NFKOutputFinishReason: reachedLimit ? NFKFinishReasonLength : NFKFinishReasonStop])
    }
}

/// An InferKit backend for a bring-your-own MLX text-to-speech model.
///
/// Where the image backends map an `MLXArray` to an `MLXArray`, a speech model maps text to a mono
/// waveform: supply a `@Sendable (String) -> MLXArray` closure returning samples in `-1...1`, and the
/// backend reads the prompt (`NFKInputPrompt`, or the concatenated user content of `NFKInputMessages`),
/// runs the closure, writes a 16-bit PCM WAV file, and returns an `NFKAudioAsset` under
/// `NFKOutputAudio`. Because the closure is Swift over `MLXArray`, the backend is constructed from
/// Swift (directly or through `NFKMLXModelRegistry`); an Objective-C consumer drives it through the
/// `NFKInferenceBackend` protocol.
@objc(NFKMLXSpeechBackend)
public final class NFKMLXSpeechBackend: NSObject, NFKInferenceBackend {

    /// Maps input text to a mono waveform `[N]` in `-1...1`, generated at the given sample rate. A closure
    /// over a model with one native rate sets ``NFKMLXSpeechConfiguration/hasFixedRate``, and the backend
    /// resamples its waveform to the rate a request names.
    public typealias Synthesize = @Sendable (_ text: String, _ sampleRate: Int) -> MLXArray

    /// Maps input text to a mono waveform as ``Synthesize`` does, reading the request's own parameters.
    /// Introduced in InferKit 0.4.0.
    public typealias RequestSynthesize = @Sendable (_ text: String, _ sampleRate: Int,
                                                    _ request: NFKInferenceRequest) throws -> MLXArray

    /// ``RequestSynthesize`` for a model that reports outputs beside its waveform.
    typealias Render = @Sendable (_ text: String, _ sampleRate: Int, _ request: NFKInferenceRequest) throws -> NFKMLXSpeechRender

    private let lifecycle: NFKMLXLifecycle<Render>
    private let identifier: String
    private let ready: Bool
    private let configuration: NFKMLXSpeechConfiguration
    private let requestParameterKeys: Set<String>
    private let requestInputKeys: Set<String>
    private let renderOutputKeys: Set<String>

    public convenience init(identifier: String = "mlx-speech",
                            isReady: Bool = true,
                            configuration: NFKMLXSpeechConfiguration = NFKMLXSpeechConfiguration(),
                            synthesize: @escaping Synthesize) {
        self.init(identifier: identifier, isReady: isReady, configuration: configuration, parameterKeys: [],
                  requestSynthesize: { text, sampleRate, _ in synthesize(text, sampleRate) })
    }

    /// A backend whose closure reads the request's parameters beside the text.
    ///
    /// - Parameters:
    ///   - identifier: the backend's `backendIdentifier`.
    ///   - isReady: whether the backend reports itself ready to run.
    ///   - configuration: the output sample rate and file settings.
    ///   - parameterKeys: the request parameters `requestSynthesize` reads, which the backend declares beside
    ///     `NFKParameterSampleRate`.
    ///   - inputKeys: the request inputs `requestSynthesize` reads, which the backend declares beside
    ///     `NFKInputPrompt` and `NFKInputMessages`, such as `NFKInputVoiceReference`.
    ///   - requestSynthesize: maps the text, the sample rate, and the request to a mono waveform.
    ///
    /// Introduced in InferKit 0.4.0.
    public convenience init(identifier: String = "mlx-speech",
                            isReady: Bool = true,
                            configuration: NFKMLXSpeechConfiguration = NFKMLXSpeechConfiguration(),
                            parameterKeys: Set<String>,
                            inputKeys: Set<String> = [],
                            requestSynthesize: @escaping RequestSynthesize) {
        self.init(identifier: identifier, isReady: isReady, configuration: configuration, parameterKeys: parameterKeys,
                  inputKeys: inputKeys, outputKeys: [],
                  render: { text, sampleRate, request in
                      NFKMLXSpeechRender(try requestSynthesize(text, sampleRate, request))
                  })
    }

    /// A backend whose closure returns outputs beside the waveform: `outputKeys`, which the backend declares
    /// beside `NFKOutputAudio`.
    init(identifier: String, isReady: Bool = true, configuration: NFKMLXSpeechConfiguration, parameterKeys: Set<String>,
         inputKeys: Set<String> = [], outputKeys: Set<String>, render: @escaping Render) {
        self.identifier = identifier
        self.ready = isReady
        self.configuration = configuration
        self.requestParameterKeys = parameterKeys
        self.requestInputKeys = inputKeys
        self.renderOutputKeys = outputKeys
        self.lifecycle = NFKMLXLifecycle(render)
        super.init()
    }

    // MARK: NFKInferenceBackend

    @objc public var isReady: Bool { ready }

    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { requestParameterKeys.union([NFKParameterSampleRate]) }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { requestInputKeys.union([NFKInputPrompt, NFKInputMessages]) }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { renderOutputKeys.union([NFKOutputAudio]) }

    /// `NFKModelInfoResidentBytes` and `NFKModelInfoPeakBytes` from the last measured load, and
    /// `NFKModelInfoResidency` from a build with load options; empty before either. Introduced in
    /// InferKit 0.4.0.
    @objc public var modelInfo: [String: Any] { lifecycle.modelInfo(over: [:]) }

    // MARK: Unloading

    /// Frees the synthesis closure and the model it holds, then MLX's cache; the next run or ``prepare()`` loads the
    /// model again. It does nothing for a backend built from a closure alone, which has no source to load
    /// from: only one that `NFKMLXModelRegistry` or a download factory built from weights can unload. With
    /// runs in flight, the model is freed when the last of them ends. Introduced in InferKit 0.4.0.
    @objc public func unload() {
        lifecycle.unload()
    }

    /// Whether the backend holds its model. Introduced in InferKit 0.4.0.
    @objc public var isLoaded: Bool { lifecycle.isLoaded }

    /// The rise in MLX's active memory over the model's last load, or 0 while it is unloaded or before a
    /// measured load. Introduced in InferKit 0.4.0.
    @objc public var residentByteCount: Int { lifecycle.residentByteCount }

    /// The peak of MLX's active memory during the model's last measured load, above its level before it.
    /// Introduced in InferKit 0.4.0.
    @objc public var peakByteCount: Int { lifecycle.peakByteCount }

    /// The load options the backend was built with, keyed by `NFKModelLoadOption*` keys, as requested with
    /// defaults filled; empty for a backend built without options. Introduced in InferKit 0.4.0.
    @objc public var loadOptionValues: [String: Any] { lifecycle.loadOptionValues }

    /// Loads the model when it is unloaded. Introduced in InferKit 0.4.0.
    @objc(prepareWithError:)
    public func prepare() throws {
        try lifecycle.prepare()
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        let job = submitInferenceJob(for: request)
        let semaphore = DispatchSemaphore(value: 0)
        job.completionHandler = { _ in semaphore.signal() }
        semaphore.wait()
        if let result = job.result {
            return result
        }
        if let error = job.error {
            throw error
        }
        throw NFKMLXError.noOutput
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        let job = NFKInferenceJob()
        let lifecycle = self.lifecycle
        let configuration = self.configuration
        Task.detached(priority: .userInitiated) {
            do {
                let result = try lifecycle.withState {
                    try NFKMLXSpeechBackend.run(request, configuration: configuration, render: $0)
                }
                job.finish(with: result)
            } catch {
                job.finish(withError: error as NSError)
            }
        }
        return job
    }

    private static func run(_ request: NFKInferenceRequest,
                            configuration: NFKMLXSpeechConfiguration,
                            render: Render) throws -> NFKInferenceResult {
        let text = self.text(from: request)
        guard !text.isEmpty else { throw NFKMLXError.unsupportedInput }

        let sampleRate = max(try requestedSampleRate(of: request) ?? configuration.sampleRate, 1)
        let generatedRate = configuration.hasFixedRate ? configuration.sampleRate : sampleRate

        let rendered = try render(text, generatedRate, request)
        let waveform = rendered.waveform
        eval(waveform)
        guard waveform.size > 0 else { throw NFKMLXError.noOutput }
        let generated = waveform.asType(Float.self).asArray(Float.self)
        let samples = NFKMLXAudioRate.matched(generated, from: generatedRate, to: sampleRate)

        let url = configuration.outputDirectory.appendingPathComponent("mlx-speech-\(UUID().uuidString).wav")
        try NFKMLXWaveFile.write(samples: samples, sampleRate: sampleRate, to: url)

        let asset = NFKAudioAsset(fileURL: url,
                                  durationSeconds: Double(samples.count) / Double(sampleRate),
                                  sampleRate: Double(sampleRate),
                                  channelCount: 1)
        return NFKInferenceResult(outputs: rendered.outputs.merging([NFKOutputAudio: asset]) { _, audio in audio })
    }

    /// The sample rates a request can ask for, in hertz. The resampler's filter grows with the rate, so a
    /// rate far past audio's own takes gigabytes.
    static let sampleRates = 8000 ... 192_000

    /// The sample rate the request names, or nil where it names none. Throws for a rate outside
    /// ``sampleRates``.
    static func requestedSampleRate(of request: NFKInferenceRequest) throws -> Int? {
        guard let value = (request.parameter(forKey: NFKParameterSampleRate) as? NSNumber)?.doubleValue else { return nil }
        guard value >= Double(sampleRates.lowerBound), value <= Double(sampleRates.upperBound) else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(NFKParameterSampleRate) takes \(sampleRates.lowerBound) to \(sampleRates.upperBound) hertz, not \(value)")
        }
        return Int(value)
    }

    /// The prompt string: `NFKInputPrompt`, or the joined user content of `NFKInputMessages`.
    static func text(from request: NFKInferenceRequest) -> String {
        if let prompt = request.input(forKey: NFKInputPrompt) as? String, !prompt.isEmpty {
            return prompt
        }
        guard let messages = request.input(forKey: NFKInputMessages) as? [[String: Any]] else {
            return ""
        }
        return messages.compactMap { message in
            (message["role"] as? String) == "user" ? message["content"] as? String : nil
        }.joined(separator: " ")
    }
}

extension NFKMLXSpeechBackend: NFKMLXReloading {

    var canReload: Bool { lifecycle.canReload }

    func setLoadOptions(_ options: NFKMLXLoadOptions) {
        lifecycle.setLoadOptions(options)
    }

    func enableReload(_ build: @escaping () throws -> any NFKInferenceBackend, measurement: NFKMLXLoadMeasurement?) {
        lifecycle.enableReload(building: build, as: NFKMLXSpeechBackend.self, measurement: measurement) {
            try $0.lifecycle.loadedState()
        }
    }
}
