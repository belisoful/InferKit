//
//  NFKMLXCanaryBackend.swift
//  InferKitMLX
//
//  A speech-to-text backend for Canary-1B-v2. Raw audio becomes the FastConformer's normalized log-mel
//  features (the Parakeet front end, reused), the encoder turns them into frames, and the Transformer
//  decoder generates the transcription from a task prompt built out of control tokens. Greedy,
//  re-decoding the growing sequence each step. A recording of 40 seconds or more is read in overlapping
//  chunks whose transcripts are merged, as NeMo reads one file.
//
//  The prompt is Canary's ASR turn: `▁<|startofcontext|><|startoftranscript|><|emo:undefined|>
//  <|src|><|tgt|><|pnc|><|noitn|><|notimestamp|><|nodiarize|>`. A source language equal to the target
//  transcribes; a different target translates. `NFKParameterSourceLanguage` defaults to `en`, and
//  `NFKParameterTargetLanguage` to the source.
//

import Foundation
import InferKit
import MLX

/// Holds the model and tokenizer across the async job boundary.
final class NFKCanaryBackendHolder: @unchecked Sendable {
    let net: NFKMLXCanaryNet
    let tokenizer: NFKMLXCanaryTokenizer
    init(net: NFKMLXCanaryNet, tokenizer: NFKMLXCanaryTokenizer) {
        self.net = net
        self.tokenizer = tokenizer
    }
}

/// A speech-to-text backend over Canary-1B-v2: audio under `NFKInputAudio` is transcribed in the language
/// `NFKParameterSourceLanguage` names (`en` by default), or translated when `NFKParameterTargetLanguage`
/// names another. Each is one of ``NFKMLXCanary/supportedLanguages``, and a translation has English on one
/// side.
@objc(NFKMLXCanaryBackend)
public final class NFKMLXCanaryBackend: NSObject, NFKInferenceBackend {
    private let holder: NFKCanaryBackendHolder
    private let identifier: String
    /// The strengths the held adapters were loaded at, in load order; empty for a model that holds none.
    private let adapterStrengths: [Float]

    init(net: NFKMLXCanaryNet, tokenizer: NFKMLXCanaryTokenizer, identifier: String, adapterStrengths: [Float] = []) {
        holder = NFKCanaryBackendHolder(net: net, tokenizer: tokenizer)
        self.identifier = identifier
        self.adapterStrengths = adapterStrengths
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }
    @objc public var supportedInputKeys: Set<String> { [NFKInputAudio] }

    /// The request parameters the backend reads, with `NFKParameterAdapterStrengths` where the model holds adapters.
    @objc public var supportedParameterKeys: Set<String> {
        let keys: Set<String> = [NFKParameterSourceLanguage, NFKParameterTargetLanguage]
        return adapterStrengths.isEmpty ? keys : keys.union([NFKParameterAdapterStrengths])
    }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputText] }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        let job = submitInferenceJob(for: request)
        let semaphore = DispatchSemaphore(value: 0)
        job.completionHandler = { _ in semaphore.signal() }
        semaphore.wait()
        if let result = job.result { return result }
        if let error = job.error { throw error }
        throw NFKMLXError.noOutput
    }

    /// Runs the request as a job that reports its progress and can be cancelled.
    ///
    /// @discussion The progress is the share of the recording decoded. The job reports no partial text, since a
    /// chunk's text is joined with the next one's where the two overlap. Cancelling the job ends the decode at
    /// the next token.
    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        let holder = self.holder, loaded = adapterStrengths
        return NFKMLXRunScope.submit {
            let (source, target) = try Self.languages(from: request)
            let (samples, rate) = try NFKMLXAudioInput.mono(from: request)
            let configuration = holder.net.configuration.encoderConfiguration
            let matched = NFKMLXAudioRate.matched(samples, from: rate, to: configuration.sampleRate)
            try NFKMLXAudioRate.require(matched, atLeast: configuration.hopSamples, sampleRate: configuration.sampleRate)
            let prompt = holder.tokenizer.transcriptionPrompt(source: source, target: target, punctuation: true)
            let strengths = try NFKMLXAdapterRun.strengths(for: request, loaded: loaded)
            let hours = NFKMLXAdapterRun.$strengths.withValue(strengths) {
                holder.net.recognizeRecording(matched, prompt: prompt)
            }
            let text = hours.map { holder.tokenizer.text(for: $0) }.joined(separator: " ")
            return NFKInferenceResult(outputs: [NFKOutputText: text])
        }
    }

    /// The request's source language, `en` by default, and its target, the source by default. Throws for
    /// a language Canary does not read and for a translation with English on neither side.
    static func languages(from request: NFKInferenceRequest) throws -> (source: String, target: String) {
        try languages(source: request.parameter(forKey: NFKParameterSourceLanguage),
                      target: request.parameter(forKey: NFKParameterTargetLanguage))
    }

    /// ``languages(from:)`` over the two values themselves.
    static func languages(source: Any?, target: Any?) throws -> (source: String, target: String) {
        func language(_ value: Any?, _ key: String) throws -> String? {
            guard let value else { return nil }
            guard let code = (value as? String)?.lowercased(), NFKMLXCanary.supportedLanguages.contains(code) else {
                throw NFKMLXError.unsupportedConfiguration(
                    "\(key) is one of Canary's languages: \(NFKMLXCanary.supportedLanguages.joined(separator: ", "))")
            }
            return code
        }
        let source = try language(source, NFKParameterSourceLanguage) ?? "en"
        let target = try language(target, NFKParameterTargetLanguage) ?? source
        guard source == target || source == "en" || target == "en" else {
            throw NFKMLXError.unsupportedConfiguration("Canary translates to and from English, not \(source) to \(target)")
        }
        return (source, target)
    }
}

extension NFKMLXCanary {
    /// Builds the recognizer from a release directory holding `tokenizer.json` and the weights: either
    /// the `canary-1b-v2.nemo` archive the repository serves, read in place, the unpacked
    /// `model_weights.ckpt`, or the file ``save(_:toDirectoryURL:release:)`` writes. Blocking on the load; run off the render thread.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, adapters: [])
    }

    /// ``backend(directoryURL:)`` with LoRA files held beside the encoder's and the decoder's linear layers, each at
    /// its strength, unmerged; the release's weights stay as published. Introduced in InferKit 0.4.0.
    ///
    /// @discussion ``saveAdapters(of:toDirectoryURL:baseModel:)`` writes such a file, and one PEFT saves over NeMo's
    /// model reads the same. A request scales them with `NFKParameterAdapterStrengths`.
    public static func backend(directoryURL: URL, adapters: [(url: URL, strength: Float)],
                               configuration: NFKMLXCanaryConfiguration = .v2) throws -> any NFKInferenceBackend {
        let tokenizer = try NFKMLXCanaryTokenizer(tokenizerURL: directoryURL.appendingPathComponent("tokenizer.json"))
        let net = try network(directoryURL: directoryURL, configuration: configuration)
        let strengths = try NFKMLXDecoderAdapters.hold(adapters, in: net, modulePath: adapterModulePath)
        return NFKMLXCanaryBackend(net: net, tokenizer: tokenizer, identifier: modelName, adapterStrengths: strengths)
    }

    /// The checkpoint a directory holds: the weights ``save(_:toDirectoryURL:release:)`` wrote, else the
    /// unpacked `model_weights.ckpt` where the directory has one, else `model_weights.ckpt` inside the directory's `.nemo` archive. The archive also carries
    /// `timestamps_asr_model_weights.ckpt`, which this model does not read.
    static func releaseCheckpoint(inDirectory directoryURL: URL) throws -> NFKMLXWeights.Checkpoint {
        let saved = directoryURL.appendingPathComponent(NFKMLXNemoSave.weightsFile)
        if FileManager.default.fileExists(atPath: saved.path) {
            return try NFKMLXWeights.materializedCheckpoint(url: saved)
        }
        let unpacked = directoryURL.appendingPathComponent("model_weights.ckpt")
        if FileManager.default.fileExists(atPath: unpacked.path) {
            return try NFKMLXWeights.materializedCheckpoint(url: unpacked)
        }
        let archiveURL = directoryURL.appendingPathComponent(weightFiles[0])
        guard FileManager.default.fileExists(atPath: archiveURL.path) else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(directoryURL.lastPathComponent) holds neither model_weights.ckpt nor \(weightFiles[0])")
        }
        return try NFKMLXNemoArchive(url: archiveURL).checkpoint(named: "model_weights.ckpt")
    }

    /// Writes a trained network as a directory ``backend(directoryURL:)`` loads: its weights, the front end's
    /// window and filterbank, and the `tokenizer.json` of `release`, the directory the network came from.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a network that still holds adapters, which
    ///   `NFKMLXLoRA.merge(into:)` folds in, and for a directory that is `release` itself.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func save(_ net: NFKMLXCanaryNet, toDirectoryURL directory: URL, release: URL) throws {
        let tokenizer = try Data(contentsOf: release.appendingPathComponent("tokenizer.json"))
        try NFKMLXNemoSave.write(net, frontEnd: net.frontEnd, toDirectoryURL: directory, release: release,
                                 tokenizer: tokenizer, named: "tokenizer.json")
    }

    // The repo's `model.safetensors` carries transformers names this loader does not read, so the
    // weights come from the `.nemo` archive the parity measurement read.
    static let requiredFiles = ["tokenizer.json"]
    static let optionalFiles = [String]()
    static let weightFiles = ["canary-1b-v2.nemo"]

    /// Downloads the Canary-1B-v2 release into the hub cache and builds the recognizer.
    ///
    /// @discussion The download fetches `tokenizer.json` and the release's `.nemo` archive, and the
    /// build reads `model_weights.ckpt` from inside the archive without unpacking it. A file already in
    /// the cache is not fetched again. The call blocks on the network; run it off the render thread. The
    /// public release is `nvidia/canary-1b-v2`.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try backend(directoryURL: try NFKMLXReleaseDownload.directory(
                repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                required: requiredFiles, optional: optionalFiles, weights: weightFiles))
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:)``.
    @objc(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) { try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL) }
    }

    /// Registers `canary-1b-v2` with `NFKMLXModelRegistry`; the registry's URL is the release directory as
    /// the repository serves it, or one with the archive unpacked.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName) { url in
            guard let url else {
                throw NFKMLXError.unsupportedConfiguration("canary-1b-v2 builds from a release directory, not without weights")
            }
            return try backend(directoryURL: url)
        }
    }

    /// A random-weights recognizer at the released geometry (or `configuration`), for shape checks.
    public static func backend(configuration: NFKMLXCanaryConfiguration = .v2) -> any NFKInferenceBackend {
        let net = NFKMLXCanaryNet(configuration)
        net.train(false)
        let empty = NFKMLXCanaryTokenizer.empty
        return NFKMLXCanaryBackend(net: net, tokenizer: empty, identifier: modelName)
    }
}
