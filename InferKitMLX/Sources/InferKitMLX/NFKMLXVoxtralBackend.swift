//
//  NFKMLXVoxtralBackend.swift
//  InferKitMLX
//
//  A speech-to-text backend for Voxtral-Mini. Raw audio becomes the Whisper 128-band log-mel features
//  the audio encoder reads (reusing `NFKMLXMel.logMel`), the encoder and projector turn them into
//  audio embeddings, and the Llama decoder generates the transcription with the audio embeddings
//  scattered into the transcription prompt. The prompt prefills the decoder's key-value cache and each new token
//  runs alone; a conversation's cache is kept between requests, its clip keyed by a digest of its features.
//
//  The prompt is Voxtral's transcription request, read from mistral-common:
//  `<s> [INST] [BEGIN_AUDIO] [AUDIO]×N [/INST] lang:<code> [TRANSCRIBE]`, where the audio placeholder is
//  repeated once per projected audio embedding. The tokenizer is the release's tekken.
//

import Foundation
import InferKit
import MLX

/// Holds the model and tokenizer across the async job boundary.
final class NFKVoxtralBackendHolder: @unchecked Sendable {
    let net: NFKMLXVoxtralNet
    let tokenizer: NFKMLXTekkenTokenizer
    init(net: NFKMLXVoxtralNet, tokenizer: NFKMLXTekkenTokenizer) {
        self.net = net
        self.tokenizer = tokenizer
    }
}

/// A speech-to-text backend over Voxtral-Mini: audio under `NFKInputAudio` is transcribed; the language
/// code comes from `NFKInputPrompt` (default `en`).
@objc(NFKMLXVoxtralBackend)
public final class NFKMLXVoxtralBackend: NSObject, NFKInferenceBackend {
    private let holder: NFKVoxtralBackendHolder
    private let identifier: String
    private let stopToken: Int

    /// A 30-second window at 16 kHz, the fixed clip length the Whisper encoder reads.
    static let windowSamples = 30 * 16000
    /// The rate the encoder's features are taken at.
    static let sampleRate = 16000
    /// The language a request that names none is transcribed in.
    static let defaultLanguage = "en"

    /// One generation at a time: a run moves a conversation's cache through the shared decoder.
    private let generationLock = NSLock()
    /// The conversations' caches, read and written under `generationLock`.
    private let conversations = NFKMLXConversationKeeper<NFKMLXPromptCache>(byteBudget: 0)
    /// The release directory, which names the default spill directory, or nil for a model built without one.
    private let releaseDirectoryURL: URL?
    private let modelInfoCache = NFKMLXModelInfoCache()
    /// The strengths the held adapters were loaded at, in load order; empty for a model that holds none.
    private let adapterStrengths: [Float]
    /// The shared dense decoder.
    private var decoder: NFKMLXGraniteTextNet { holder.net.languageModel }

    /// The model's parameter count, weight bytes, precision, and quantization, with the bytes its release
    /// directory occupies on disk and the keys and values a position takes (`NFKModelInfo*` keys).
    /// Introduced in InferKit 0.4.0.
    @objc public var modelInfo: [String: Any] {
        modelInfoCache.value {
            var info = NFKMLXModelDescription.info(of: [holder.net], releaseDirectoryURL: releaseDirectoryURL)
            let c = decoder.config
            let elementBytes = decoder.model.embedTokens.weight.dtype.size
            info[NFKModelInfoKeyValueBytesPerToken] = 2 * c.layerCount * c.keyValueHeadCount * c.headDimensions * elementBytes
            return info
        }
    }

    /// The bytes a run's keys and values take over the positions a transcription prompt and its reply reach.
    private var runBytes: Int { NFKMLXConversationBudget.runBytes(info: modelInfo, positions: 4096) }

    init(net: NFKMLXVoxtralNet, tokenizer: NFKMLXTekkenTokenizer, identifier: String,
         releaseDirectoryURL: URL? = nil, adapterStrengths: [Float] = []) {
        self.releaseDirectoryURL = releaseDirectoryURL
        self.adapterStrengths = adapterStrengths
        holder = NFKVoxtralBackendHolder(net: net, tokenizer: tokenizer)
        self.identifier = identifier
        stopToken = tokenizer.eosTokenId
        super.init()
    }

    public var isReady: Bool { true }
    public var backendIdentifier: String { identifier }
    @objc public var supportedInputKeys: Set<String> { [NFKInputAudio, NFKInputPrompt] }

    /// The request parameters the backend reads, with `NFKParameterAdapterStrengths` where the model holds adapters.
    @objc public var supportedParameterKeys: Set<String> {
        let keys: Set<String> = [NFKParameterMaxTokens, NFKParameterConversationKey, NFKMLXGenerationParameterKey.reusesPromptCache]
        return adapterStrengths.isEmpty ? keys : keys.union([NFKParameterAdapterStrengths])
    }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputText, NFKOutputUsage, NFKOutputFinishReason] }

    /// The tokens a transcription writes at most when a request names no `NFKParameterMaxTokens`: the
    /// release card's transcription example generates up to 500.
    static let defaultMaximumTokens = 500

    /// The most tokens `request` lets the decoder write. A run refuses one below 0.
    static func tokenLimit(for request: NFKInferenceRequest) -> Int {
        let requested = (request.parameter(forKey: NFKParameterMaxTokens) as? NSNumber)?.intValue
        return requested ?? defaultMaximumTokens
    }

    /// Voxtral's transcription request for a clip of `audioCount` embeddings, as mistral-common writes it:
    /// `<s> [INST] [BEGIN_AUDIO] [AUDIO]×N [/INST] lang:<code> [TRANSCRIBE]`.
    static func promptTokens(language: String, audioCount: Int, audioToken: Int, tokenizer: NFKMLXTekkenTokenizer) -> [Int] {
        func special(_ name: String) -> Int { tokenizer.specialTokenId(name) ?? -1 }
        return [tokenizer.bosTokenId, special("[INST]"), special("[BEGIN_AUDIO]")]
            + Array(repeating: audioToken, count: audioCount) + [special("[/INST]")]
            + tokenizer.encode("lang:\(language)").map(\.intValue) + [special("[TRANSCRIBE]")]
    }

    /// The log-mel features `[1, frames, mels]` of 16 kHz samples, padded with silence or cut to the 30-second window.
    static func features(_ samples: [Float], mels: Int) -> MLXArray {
        let window = samples.prefix(windowSamples) + [Float](repeating: 0, count: max(windowSamples - samples.count, 0))
        return NFKMLXMel.logMel(Array(window), sampleRate: sampleRate, nMels: mels)
    }

    /// A run's outputs: the text, the usage, and whether the reply ended its turn or reached `limit`.
    static func outputs(text: String, promptTokens: Int, cached: Int, produced: Int, limit: Int) -> [String: Any] {
        [NFKOutputText: text,
         NFKOutputUsage: NFKMLXUsage.outputs(inputTokens: promptTokens, cachedTokens: cached,
                                             outputTokens: produced, reasoningTokens: nil),
         NFKOutputFinishReason: NFKMLXContextRoom.finishReason(produced: produced, limit: limit)]
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try run(request) }
    }

    /// The shortest time between two partial results a job reports.
    var partialResultInterval: TimeInterval = 0.05

    /// Runs the request as a job that reports the text as it generates.
    ///
    /// @discussion Each partial result holds the text so far under `NFKOutputText`, and the progress is the
    /// share of the token limit produced. The clip runs through the audio tower before the first token.
    /// Cancelling the job ends generation at the next token and drops the conversation the run continued.
    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        NFKMLXGenerationJob.submit(partialResultInterval: partialResultInterval) { [self] job in
            try run(request, job: job)
        }
    }

    private func run(_ request: NFKInferenceRequest, job: NFKMLXGenerationJob? = nil) throws -> NFKInferenceResult {
        let holder = self.holder
        let stopToken = self.stopToken
        let language = request.prompt.flatMap { $0.isEmpty ? nil : $0 } ?? Self.defaultLanguage
        let limit = Self.tokenLimit(for: request)
        try NFKMLXContextRoom.requireLimit(limit, source: identifier)
        let (samples, rate) = try NFKMLXAudioInput.mono(from: request)
        let config = holder.net.config, tokenizer = holder.tokenizer
        let mel = Self.features(NFKMLXAudioRate.matched(samples, from: rate, to: Self.sampleRate), mels: config.audioMels)
        let strengths = try NFKMLXAdapterRun.strengths(for: request, loaded: adapterStrengths)
        let decode: ([Int]) -> String = { ids in tokenizer.decode(ids.map { NSNumber(value: $0) }) }
        // The held adapters, the encoder's among them, read the run's strengths as each pass builds its graph.
        let outputs = try NFKMLXAdapterRun.$strengths.withValue(strengths) {
            let audio = holder.net.audioEmbeddings(mel)
            let tokens = Self.promptTokens(language: language, audioCount: audio.dim(0), audioToken: config.audioTokenId,
                                           tokenizer: tokenizer)
            let (produced, cached) = try generate(tokens, audio: audio, digest: NFKMLXVisionImage.digest(of: mel),
                                                  request: request, limit: limit, stop: stopToken, strengths: strengths,
                                                  onToken: NFKMLXLanguageBackend.tokenObserver(
                                                      job, prompt: tokens, limit: limit, stops: nil, decode: decode))
            return Self.outputs(text: decode(produced), promptTokens: tokens.count, cached: cached,
                                produced: produced.count, limit: limit)
        }
        return NFKInferenceResult(outputs: outputs)
    }

    /// Generation through the conversation the request names or its prompt continues, under the generation lock.
    private func generate(_ tokens: [Int], audio: MLXArray, digest: UInt64, request: NFKInferenceRequest, limit: Int,
                          stop: Int, strengths: [Float]?,
                          onToken: ((Int) -> Bool)?) throws -> (produced: [Int], cached: Int) {
        generationLock.lock(); defer { generationLock.unlock() }
        try NFKMLXRunScope.verify()
        conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
        return try NFKMLXAudioConversation.run(decoder: decoder, tokens: tokens, audio: audio, audioToken: holder.net.config.audioTokenId,
                                               digest: digest, conversations: conversations, request: request,
                                               limit: limit, stop: stop, adapterStrengths: strengths, onToken: onToken) {
            NFKMLXConversationBudget.afforded(info: modelInfo, runBytes: runBytes)
        }
    }

    // MARK: Conversation caches

    /// The bytes the conversations' caches may hold together.
    ///
    /// @discussion A request continues the conversation its `NFKParameterConversationKey` names, or, naming
    /// none, the kept conversation its prompt continues furthest, so a follow-up turn prefills only what it
    /// adds. When the caches outgrow the budget, the least recently used conversations are written to
    /// ``conversationSpillDirectoryURL`` and dropped, never the one a request just ran. Until it is set, the
    /// budget is what the memory planned beside the model affords after one run's cache at the context
    /// length, recomputed each run; setting it fixes it, and lowering it drops down to it at once. Introduced
    /// in InferKit 0.4.0.
    @objc public var conversationCacheByteBudget: Int {
        get {
            generationLock.lock(); defer { generationLock.unlock() }
            return conversations.states.byteBudget
        }
        set {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.fixBudget(newValue)
        }
    }

    /// How many conversations hold a cache. Introduced in InferKit 0.4.0.
    @objc public var conversationCacheCount: Int {
        generationLock.lock(); defer { generationLock.unlock() }
        return conversations.states.count
    }

    /// The bytes the conversations' caches occupy. Introduced in InferKit 0.4.0.
    @objc public var conversationCacheBytes: Int {
        generationLock.lock(); defer { generationLock.unlock() }
        return conversations.states.heldBytes
    }

    /// Drops one named conversation's cache, in memory and on disk. Introduced in InferKit 0.4.0.
    @objc(resetPromptCacheForConversation:)
    public func resetPromptCache(forConversation conversation: String) {
        generationLock.lock(); defer { generationLock.unlock() }
        conversations.states.remove(conversation)
        conversations.spill?.remove(named: conversation)
        conversations.refresh()
    }

    /// Drops every conversation's cache in memory; spilled ones stay on disk. Introduced in InferKit 0.4.0.
    @objc public func resetPromptCache() {
        generationLock.lock(); defer { generationLock.unlock() }
        conversations.states.removeAll()
        conversations.refresh()
    }

    /// Writes every conversation's cache to the spill directory and drops it from memory when no run is in
    /// progress, and returns the bytes they held; returns 0 at once while a run holds them.
    /// `NFKInferenceServer` calls it to relieve memory, and the reloadable backend before it unloads the model.
    /// Introduced in InferKit 0.4.0.
    @objc public func releaseIdleConversationCaches() -> Int {
        guard generationLock.try() else { return 0 }
        defer { generationLock.unlock() }
        return conversations.releaseAll(spills: adapterStrengths.isEmpty)
    }

    /// The directory conversations the memory budget lets go are written to, so a later request continues one
    /// without its prefill, after an unload or a restart too; nil writes none. A backend over a release
    /// directory defaults to a directory under the user's caches that only the same release and weights read.
    /// A model that holds adapters writes none. Introduced in InferKit 0.4.0.
    @objc public var conversationSpillDirectoryURL: URL? {
        get {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
            return conversations.spill?.directory
        }
        set {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.setSpillDirectory(newValue)
        }
    }

    /// The bytes the spilled conversations may take on disk; the least recently written go first past it.
    /// Defaults to 8 GiB. Introduced in InferKit 0.4.0.
    @objc public var conversationSpillByteBudget: Int {
        get {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
            return conversations.spill?.byteBudget ?? NFKMLXConversationSpill.defaultByteBudget
        }
        set {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
            conversations.spill?.byteBudget = newValue
        }
    }

    /// The conversation caches as of the last run or change: `conversation_caches`,
    /// `conversation_cache_bytes`, and `conversation_cache_byte_budget`. `NFKInferenceServer` serves it under
    /// the model's "status". It never waits on a run in progress. Introduced in InferKit 0.4.0.
    @objc public var backendStatus: [String: Any] { conversations.status }
}

/// Building a speech-to-text backend from a Voxtral-Mini release directory.
public extension NFKMLXVoxtral {

    /// Builds a Voxtral transcription backend from a released directory, reading its `config.json`,
    /// weights, and `tekken.json`. Run inference off the render thread; the prompt prefills the decoder's cache
    /// and each new token runs alone.
    ///
    /// @discussion `adapters` names LoRA files to hold beside the encoder's, the projector's, and the decoder's
    /// linear layers, each at its strength, unmerged; the release's weights stay as published.
    /// ``saveAdapters(of:toDirectoryURL:baseModel:)`` writes such a file, and PEFT's own under transformers' names
    /// for the model reads the same. A request scales them with `NFKParameterAdapterStrengths`.
    static func backend(directoryURL: URL, precision: NFKMLXWeightPrecision = .checkpoint,
                        adapters: [(url: URL, strength: Float)] = []) throws -> any NFKInferenceBackend {
        guard let tokenizer = NFKMLXTekkenTokenizer(tekkenURL: directoryURL.appendingPathComponent("tekken.json")) else {
            throw NFKMLXError.unsupportedConfiguration("the Voxtral release has no readable tekken.json")
        }
        let net = try net(fromDirectory: directoryURL)
        try loadWeights(into: net, fromDirectory: directoryURL, precision: precision)
        let strengths = try hold(adapters, in: net)
        return NFKMLXVoxtralBackend(net: net, tokenizer: tokenizer, identifier: voxtralModelName,
                                    releaseDirectoryURL: directoryURL, adapterStrengths: strengths)
    }

    /// Holds LoRA files beside `net`'s layers and returns their strengths. A `.float32` load keeps the decoder's
    /// projections in the release's bfloat16 and computes in the embedding table's float32, so the table names the
    /// type the adapters are held at.
    @discardableResult
    internal static func hold(_ adapters: [(url: URL, strength: Float)], in net: NFKMLXVoxtralNet) throws -> [Float] {
        try NFKMLXDecoderAdapters.hold(adapters, in: net, modulePath: adapterModulePath,
                                       type: net.languageModel.model.embedTokens.weight.dtype)
    }

    /// The network's module path of a layer an adapter names, read through ``NFKMLXDecoderAdapters/layerPath(_:)``.
    /// transformers 4 names the encoder, the projector, and the decoder from the model itself, as the release does;
    /// transformers 5 puts them under `model.`.
    internal static func adapterModulePath(_ path: String) -> String? {
        if path == "lm_head" || path.hasPrefix("model.layers.") {
            return "language_model." + path
        }
        let parts = ["audio_tower.", "multi_modal_projector.", "language_model."]
        let bare = path.hasPrefix("model.") ? String(path.dropFirst("model.".count)) : path
        return parts.contains { bare.hasPrefix($0) } ? remap(bare) : nil
    }

    /// The Objective-C entry: builds a Voxtral transcription backend from a release directory.
    @objc(voxtralBackendWithDirectoryURL:error:)
    static func voxtralBackend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL)
    }

    /// The registry name a Voxtral backend reports.
    @objc static let voxtralModelName = "voxtral-mini-3b"

    internal static let requiredFiles = ["config.json", "tekken.json"]
    internal static let optionalFiles = [String]()
    // The transformers-named weights; the release's `consolidated.safetensors` uses Mistral's own names.
    internal static let weightFiles = ["model.safetensors", "model.safetensors.index.json"]

    /// Downloads a Voxtral release into the hub cache and builds the transcription backend.
    ///
    /// @discussion The download fetches `config.json`, `tekken.json`, and the weight shards the index
    /// names. A file already in the cache is not fetched again. The call blocks on the network; run it
    /// off the render thread. The public release is `mistralai/Voxtral-Mini-3B-2507`.
    @objc(voxtralBackendWithRepo:revision:cacheDirectoryURL:error:)
    static func voxtralBackend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try backend(directoryURL: try NFKMLXReleaseDownload.directory(
            repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
            required: requiredFiles, optional: optionalFiles, weights: weightFiles))
    }

    /// The asynchronous form of ``voxtralBackend(repo:revision:cacheDirectoryURL:)``.
    @objc(voxtralBackendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    static func voxtralBackend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try voxtralBackend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Registers `voxtral-mini-3b` with `NFKMLXModelRegistry`; the registry's URL is the release directory.
    @objc static func register() {
        NFKMLXModelRegistry.register(name: voxtralModelName) { url in
            guard let url else {
                throw NFKMLXError.unsupportedConfiguration("voxtral-mini-3b builds from a release directory, not without weights")
            }
            return try voxtralBackend(directoryURL: url)
        }
    }
}
