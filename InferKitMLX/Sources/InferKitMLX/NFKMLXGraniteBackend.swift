//
//  NFKMLXGraniteBackend.swift
//  InferKitMLX
//
//  A text-generation backend for the Granite 4.0-H decoder. The decoder is hybrid: its Mamba-2 layers
//  carry a convolution window and a recurrent scan state, and its attention layers a key-value cache.
//  A generation prefills the prompt once and then runs one token a step against those caches.
//
//  The tokenizer is Granite's byte-level BPE (the GPT-2 family), read from the release's `tokenizer.json`
//  through the shared release-tokenizer reader. A raw prompt is encoded after the begin-of-sequence
//  marker the tokenizer defines; generation stops at the end-of-sequence marker. A message list renders
//  through the release's chat template, which the instruct releases ship as `chat_template.jinja`.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXRandom

/// Holds the decoder's forward and the tokenizer across the async job boundary. `MLXArray` and the
/// tokenizer are not `Sendable`, so the crossing is made explicit, as the other language backends do.
final class NFKGraniteBackendHolder: @unchecked Sendable {
    let logits: (MLXArray) -> MLXArray
    /// The decoder's layer kinds and its cached step: the logits `[batch, vocabulary]` at the last of the
    /// tokens given, which continue the positions the cache holds. Nil runs the whole sequence through `logits` each step.
    let cached: (layerTypes: [NFKMLXGraniteLayerKind], logits: (MLXArray, NFKMLXGraniteCache) -> MLXArray)?
    let tokenizer: NFKTokenizer
    init(logits: @escaping (MLXArray) -> MLXArray,
         cached: (layerTypes: [NFKMLXGraniteLayerKind], logits: (MLXArray, NFKMLXGraniteCache) -> MLXArray)?,
         tokenizer: NFKTokenizer) {
        self.logits = logits
        self.cached = cached
        self.tokenizer = tokenizer
    }
}

/// A text-generation backend over a Granite 4.0-H decoder.
///
/// @discussion A lone `NFKInputPrompt` is the text as written, with no chat turn around it.
@objc(NFKMLXGraniteBackend)
public final class NFKMLXGraniteBackend: NSObject, NFKInferenceBackend {
    private let holder: NFKGraniteBackendHolder
    private let identifier: String
    private let beginOfSequence: Int?
    private let stopTokens: Set<Int>
    /// The release's chat template, which a message list renders through.
    private let chatTemplate: String?
    /// What ends a turn the template opened: the end-of-sequence id and every id the generation
    /// config lists.
    private let templateStopTokens: Set<Int>
    private let describedModules: [Module]
    private let releaseDirectoryURL: URL?
    /// The sampling the release's generation config sets: step 3 of ``NFKMLXGenerationOptions``' sampling order.
    private let releaseSampling: NFKMLXReleaseSampling?
    private let modelInfoCache = NFKMLXModelInfoCache()
    /// One generation at a time: a run threads its caches through the shared decoder.
    private let generationLock = NSLock()
    /// The named conversations' kept prefills, read and written under `generationLock`.
    private let conversations = NFKMLXConversationKeeper<NFKMLXGranitePromptCache>(byteBudget: 2 << 30)

    /// A backend over `net` that generates with the decoder's caches.
    convenience init(net: NFKMLXGraniteHybridNet, tokenizer: NFKTokenizer, identifier: String,
                     releaseDirectoryURL: URL? = nil) {
        self.init(logits: { net($0) }, cached: (net.config.layerTypes, { net.lastLogits($0, cache: $1) }),
                  tokenizer: tokenizer, identifier: identifier, modules: [net],
                  releaseDirectoryURL: releaseDirectoryURL)
    }

    init(logits: @escaping (MLXArray) -> MLXArray,
         cached: (layerTypes: [NFKMLXGraniteLayerKind], logits: (MLXArray, NFKMLXGraniteCache) -> MLXArray)? = nil,
         tokenizer: NFKTokenizer, identifier: String, modules: [Module] = [], releaseDirectoryURL: URL? = nil) {
        self.holder = NFKGraniteBackendHolder(logits: logits, cached: cached, tokenizer: tokenizer)
        self.identifier = identifier
        self.describedModules = modules
        self.releaseDirectoryURL = releaseDirectoryURL
        releaseSampling = NFKMLXReleaseSampling(directoryURL: releaseDirectoryURL)
        beginOfSequence = tokenizer.bosTokenId >= 0 ? tokenizer.bosTokenId : nil
        stopTokens = tokenizer.eosTokenId >= 0 ? Set([tokenizer.eosTokenId]) : []
        chatTemplate = releaseDirectoryURL.flatMap(NFKMLXLanguage.chatTemplate(inDirectory:))
        templateStopTokens = stopTokens.union(NFKMLXToolCalling.generationConfigStops(directoryURL: releaseDirectoryURL))
        super.init()
    }

    public var isReady: Bool { true }
    public var backendIdentifier: String { identifier }

    /// The decoder's parameter count, weight bytes, precision, and quantization, with the bytes its
    /// release directory occupies on disk and the `model_type` and `max_position_embeddings` its
    /// `config.json` states (`NFKModelInfo*` keys). Introduced in InferKit 0.4.0.
    /// The positions the release's configuration states, which bound a prompt and its reply.
    private var contextLength: Int? { modelInfo[NFKModelInfoContextLength] as? Int }

    @objc public var modelInfo: [String: Any] {
        modelInfoCache.value {
            NFKMLXModelDescription.info(of: describedModules, releaseDirectoryURL: releaseDirectoryURL)
        }
    }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> {
        let keys: Set<String> = [NFKParameterTemperature, NFKParameterTopP, NFKParameterTopK, NFKParameterMaxTokens,
                                 NFKParameterSeed, NFKParameterRepetitionPenalty, NFKParameterStopSequences, NFKParameterTools,
                                 NFKMLXGenerationParameterKey.toolCallFormat,
                                 NFKParameterConversationKey, NFKMLXGenerationParameterKey.reusesPromptCache]
        return adapterStrengths.isEmpty ? keys : keys.union([NFKParameterAdapterStrengths])
    }

    /// The bytes the conversations' prompt caches may hold together.
    ///
    /// @discussion A request continues the conversation its `NFKParameterConversationKey` names, or, naming
    /// none, the kept conversation its prompt continues furthest, so the turns of several chats served at
    /// once each prefill only what they add. When the caches outgrow the budget, the least recently used
    /// conversations are written to ``conversationSpillDirectoryURL`` and dropped, never the one a request
    /// just ran. Until it is set, the budget is what the memory planned beside the model affords after one
    /// run's keys and values at the context, recomputed each run; setting it fixes it, and lowering it drops
    /// down to it at once. Introduced in InferKit 0.4.0.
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

    /// How many conversations hold a prompt cache. Introduced in InferKit 0.4.0.
    @objc public var conversationCacheCount: Int {
        generationLock.lock(); defer { generationLock.unlock() }
        return conversations.states.count
    }

    /// The bytes the conversations' prompt caches occupy. Introduced in InferKit 0.4.0.
    @objc public var conversationCacheBytes: Int {
        generationLock.lock(); defer { generationLock.unlock() }
        return conversations.states.heldBytes
    }

    /// Drops one conversation's prompt cache. Introduced in InferKit 0.4.0.
    @objc(resetPromptCacheForConversation:)
    public func resetPromptCache(forConversation conversation: String) {
        generationLock.lock(); defer { generationLock.unlock() }
        conversations.states.remove(conversation)
        conversations.spill?.remove(named: conversation)
        conversations.refresh()
    }

    /// Drops every conversation's prompt cache. Introduced in InferKit 0.4.0.
    @objc public func resetPromptCache() {
        generationLock.lock(); defer { generationLock.unlock() }
        conversations.states.removeAll()
        conversations.refresh()
    }

    /// Writes every conversation's prompt cache to the spill directory and drops it from memory when no run is
    /// in progress, and returns the bytes they held; returns 0 at once while a run holds them.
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
            resolveSpill()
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
            resolveSpill()
            return conversations.spill?.byteBudget ?? NFKMLXConversationSpill.defaultByteBudget
        }
        set {
            generationLock.lock(); defer { generationLock.unlock() }
            resolveSpill()
            conversations.spill?.byteBudget = newValue
        }
    }

    /// The conversation caches as of the last run or change: `conversation_caches`,
    /// `conversation_cache_bytes`, and `conversation_cache_byte_budget`. `NFKInferenceServer` serves it
    /// under the model's "status". It never waits on a run in progress. Introduced in InferKit 0.4.0.
    @objc public var backendStatus: [String: Any] { conversations.status }

    /// Settles the spill directory, defaulting it from the release on first use.
    private func resolveSpill() {
        conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
    }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { [NFKInputPrompt, NFKInputMessages] }

    /// The result keys the backend writes: the reply, the tool calls and the assistant turn of a tool
    /// request, and the usage. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { NFKMLXToolCalling.outputKeys.union([NFKOutputUsage, NFKOutputFinishReason]) }

    /// The strengths the held adapters were loaded at, in load order; empty for a model that holds none.
    var adapterStrengths: [Float] = []

    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    /// The shortest time between two partial results a job reports.
    var partialResultInterval: TimeInterval = 0.05

    /// Runs the request as a job that reports the reply as it generates.
    ///
    /// @discussion Each partial result holds the reply so far under `NFKOutputText`, and the progress is the
    /// share of the token limit produced. Cancelling the job ends generation at the next token and drops the
    /// conversation the run continued. Introduced in InferKit 0.4.0.
    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        NFKMLXGenerationJob.submit(partialResultInterval: partialResultInterval) { [self] job in
            try compute(request, job: job)
        }
    }

    private func compute(_ request: NFKInferenceRequest, job: NFKMLXGenerationJob? = nil) throws -> NFKInferenceResult {
        // The held adapters read the run's strengths as each pass builds its graph.
        try NFKMLXAdapterRun.$strengths.withValue(try NFKMLXAdapterRun.strengths(for: request, loaded: adapterStrengths)) {
            try run(request, job: job)
        }
    }

    private func run(_ request: NFKInferenceRequest, job: NFKMLXGenerationJob? = nil) throws -> NFKInferenceResult {
        var sampling = NFKMLXStepSampling(release: releaseSampling)
        try sampling.read(request)
        var maximumTokens: Int?
        var seed: UInt64?
        if let value = request.parameter(forKey: NFKParameterMaxTokens) as? NSNumber {
            maximumTokens = value.intValue
        }
        if let value = request.parameter(forKey: NFKParameterSeed) as? NSNumber {
            seed = value.uint64Value
        }

        let conversation = NFKMLXConversation.name(of: request)
        let decode: ([Int]) -> String = { [holder] in holder.tokenizer.decode($0.map { NSNumber(value: $0) }) }
        if let (promptTokens, format) = try templatePrompt(for: request) {
            try sampling.readRepetitionPenalty(request, prompt: promptTokens)
            let callMarkers = NFKMLXToolCalling.callMarkers(for: request, format: format)
            let stopSequences = try NFKMLXStopSequences(request: request, callMarkers: callMarkers)
            let (produced, limit, cached) = try generate(promptTokens, sampling: sampling, maxTokens: maximumTokens,
                                                         seed: seed, stops: templateStopTokens,
                                                         conversation: conversation,
                                                         reuses: NFKMLXConversation.reuses(request)) { limit in
                NFKMLXLanguageBackend.tokenObserver(job, prompt: promptTokens, limit: limit, callMarkers: callMarkers,
                                                    stops: stopSequences, decode: decode)
            }
            let (reply, stopped) = NFKMLXStopSequences.cut(decode(produced), at: stopSequences)
            var outputs = NFKMLXToolCalling.outputs(answer: reply, reasoning: "", request: request, format: format, source: identifier)
            outputs[NFKOutputFinishReason] = NFKMLXContextRoom.finishReason(produced: produced.count, limit: limit, outputs: outputs,
                                                                            stopped: stopped)
            outputs[NFKOutputUsage] = NFKMLXUsage.outputs(inputTokens: promptTokens.count, cachedTokens: cached,
                                                          outputTokens: produced.count, reasoningTokens: nil)
            return NFKInferenceResult(outputs: outputs)
        }
        let promptTokens = try tokens(for: request)
        try sampling.readRepetitionPenalty(request, prompt: promptTokens)
        let stopSequences = try NFKMLXStopSequences(request: request)
        let (produced, limit, cached) = try generate(promptTokens, sampling: sampling, maxTokens: maximumTokens,
                                                     seed: seed, stops: stopTokens, conversation: conversation,
                                                     reuses: NFKMLXConversation.reuses(request)) { limit in
            NFKMLXLanguageBackend.tokenObserver(job, prompt: promptTokens, limit: limit, stops: stopSequences, decode: decode)
        }
        let (reply, stopped) = NFKMLXStopSequences.cut(decode(produced), at: stopSequences)
        return NFKInferenceResult(outputs: [
            NFKOutputText: reply,
            NFKOutputUsage: NFKMLXUsage.outputs(inputTokens: promptTokens.count, cachedTokens: cached,
                                                outputTokens: produced.count, reasoningTokens: nil),
            NFKOutputFinishReason: NFKMLXContextRoom.finishReason(produced: produced.count, limit: limit, stopped: stopped),
        ])
    }

    /// The prompt as token ids: the begin-of-sequence marker, then the encoded text. A message list on a
    /// release without a chat template is joined into plain text.
    private func tokens(for request: NFKInferenceRequest) throws -> [Int] {
        var ids = [Int]()
        if let bos = beginOfSequence { ids.append(bos) }
        if request.messages == nil, let prompt = request.prompt {
            ids += holder.tokenizer.encode(prompt).map(\.intValue)
            return ids
        }
        guard let messages = try NFKMLXMessageContent.messages(of: request) else { throw NFKMLXError.unsupportedInput }
        let joined = messages.compactMap { $0["content"] as? String }.joined(separator: "\n\n")
        ids += holder.tokenizer.encode(joined).map(\.intValue)
        return ids
    }

    /// The input tokens a run of the request costs: a message list rendered through the release's
    /// template, or the prompt, tokenized as a run tokenizes it. Runs no model. Introduced in InferKit 0.4.0.
    @objc(tokenCountForRequest:error:)
    public func tokenCount(for request: NFKInferenceRequest) throws -> NSNumber {
        if let (promptTokens, _) = try templatePrompt(for: request) {
            return NSNumber(value: promptTokens.count)
        }
        return NSNumber(value: try tokens(for: request).count)
    }

    /// A message list's prompt as token ids, rendered through the release's own template, and the
    /// syntax a tool request's calls are read in. Nil for a raw prompt, and for a release without a
    /// template, whose messages are joined. An instruct release answers only the turns its template
    /// writes: given the joined text, Granite 4.0-H 1B ends its reply before its first token. A
    /// reasoning effort is refused here, since the backend has no way to apply it.
    private func templatePrompt(for request: NFKInferenceRequest) throws -> ([Int], NFKMLXToolCallFormat?)? {
        try NFKMLXUsage.refuseReasoningEffort(in: request, model: identifier)
        if let (text, format) = try NFKMLXToolCalling.toolPrompt(for: request, template: chatTemplate, source: identifier) {
            return (holder.tokenizer.encode(text).map(\.intValue), format)
        }
        guard let chatTemplate, let messages = try NFKMLXMessageContent.messages(of: request) else { return nil }
        let text = try NFKMLXChatTemplateRenderer.render(
            chatTemplate, messages: NFKMLXToolCalling.templateMessages(messages, format: nil, source: identifier))
        return (holder.tokenizer.encode(text).map(\.intValue), nil)
    }

    /// Generation: the prompt runs through the decoder once, then each new token alone against the
    /// decoder's caches. A named conversation whose last prompt this one extends starts from that
    /// prompt's kept prefill, and `cached` counts the tokens it held. A backend built without a cached
    /// step runs the whole growing sequence each step.
    private func generate(_ promptTokens: [Int], sampling: NFKMLXStepSampling, maxTokens: Int?, seed: UInt64?,
                          stops: Set<Int>, conversation: String?, reuses: Bool,
                          onToken makeOnToken: (Int) -> ((Int) -> Bool)?) throws -> (tokens: [Int], limit: Int, cached: Int) {
        generationLock.lock(); defer { generationLock.unlock() }
        try NFKMLXRunScope.verify()
        let limit = try NFKMLXContextRoom.bounded(maxTokens, promptTokens: promptTokens.count,
                                                  contextLength: contextLength, source: identifier)
        let onToken = makeOnToken(limit)
        var produced = [Int]()
        guard let cached = holder.cached else {
            var sequence = promptTokens
            for index in 0 ..< max(limit, 0) {
                let logits = holder.logits(MLXArray(sequence.map(Int32.init)).reshaped([1, sequence.count]))
                let next = sampling.next(logits[0, sequence.count - 1], seed: seed, step: index)
                if stops.contains(next) { break }
                produced.append(next)
                sequence.append(next)
                if let onToken, !onToken(next) { break }
            }
            return (produced, limit, 0)
        }
        resolveSpill()
        // A conversation's prefill computed at other adapter strengths starts over.
        let strengths = NFKMLXAdapterRun.strengths
        let layerTypes = cached.layerTypes
        let (name, state) = conversations.conversation(
            named: conversation, reuses: reuses, prompt: promptTokens, signature: "granite",
            usable: { $0.adapterStrengths == strengths },
            make: {
                let made = NFKMLXGranitePromptCache()
                made.adapterStrengths = strengths
                return made
            },
            read: { url, record in try NFKMLXGranitePromptCache.load(from: url, tokens: record.tokens, layerTypes: layerTypes) })
        let kept = name == nil ? nil : state
        defer {
            // A failed evaluation left a prefill no later prompt may extend, and a cancelled run is dropped as one.
            conversations.finish(name, failed: NFKMLXRunScope.wasInterrupted, afforded: NFKMLXConversationBudget.afforded(
                info: modelInfo, runBytes: NFKMLXConversationBudget.runBytes(info: modelInfo, positions: nil)), spills: adapterStrengths.isEmpty)
        }
        let (cache, start) = kept?.begin(promptTokens, layerTypes: cached.layerTypes)
            ?? (NFKMLXGraniteCache(layerTypes: cached.layerTypes), 0)
        var pending = Array(promptTokens[start...])
        for index in 0 ..< max(limit, 0) {
            let logits = cached.logits(MLXArray(pending.map(Int32.init)).reshaped([1, pending.count]), cache)
            if index == 0 {
                kept?.finish(promptTokens, cache: cache)
            }
            let next = sampling.next(logits[0], seed: seed, step: index)
            // A failed evaluation samples as token 0.
            if NFKMLXErrorScope.hasFailed || stops.contains(next) { break }
            produced.append(next)
            if let onToken, !onToken(next) { break }
            pending = [next]
        }
        return (produced, limit, start)
    }
}

/// Building a text-generation backend from a Granite 4.0-H release directory.
public extension NFKMLXGraniteHybrid {

    /// Builds a text-generation backend from a released Granite 4.0-H directory, reading its
    /// `config.json`, weights, and `tokenizer.json`. Run inference off the render thread.
    static func backend(directoryURL: URL,
                        precision: NFKMLXWeightPrecision = .checkpoint) throws -> any NFKInferenceBackend {
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: directoryURL) else {
            throw NFKMLXError.unsupportedConfiguration("the Granite release has no readable tokenizer")
        }
        let net = makeNet(try configuration(fromDirectory: directoryURL))
        try loadWeights(into: net, fromDirectory: directoryURL, precision: precision)
        return NFKMLXGraniteBackend(net: net, tokenizer: tokenizer, identifier: graniteModelName,
                                    releaseDirectoryURL: directoryURL)
    }

    /// Builds a text-generation backend from a released Granite 4.0-H directory with a mixture size's
    /// routed experts held as `residency` plans them (`loadWeights(into:fromDirectory:precision:residency:)`).
    /// A dense size loads resident under every residency. A paged load is inference-only. Introduced in
    /// InferKit 0.4.0.
    static func backend(directoryURL: URL, precision: NFKMLXWeightPrecision = .checkpoint,
                        residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: precision, residency: residency, identifier: graniteModelName)
    }

    /// The Objective-C entry: builds a Granite 4.0-H text-generation backend from a release directory.
    @objc(graniteBackendWithDirectoryURL:error:)
    static func graniteBackend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL)
    }

    /// The Objective-C entry that holds a mixture size's routed experts as `residency` says. Introduced in
    /// InferKit 0.4.0.
    @objc(graniteBackendWithDirectoryURL:residency:error:)
    static func graniteBackend(directoryURL: URL, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, residency: residency)
    }

    internal static let requiredFiles = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    internal static let optionalFiles = ["vocab.json", "merges.txt", "added_tokens.json", "chat_template.jinja",
                                         "generation_config.json"]
    internal static let weightFiles = ["model.safetensors.index.json", "model.safetensors"]

    /// Downloads a Granite 4.0-H release and builds its text-generation backend.
    ///
    /// @discussion The download fetches `config.json`, `tokenizer.json`, `tokenizer_config.json`,
    /// whichever of `vocab.json`, `merges.txt`, `added_tokens.json`, `chat_template.jinja`, and
    /// `generation_config.json` the repo serves, and the
    /// weights (a single `model.safetensors` or every shard a `model.safetensors.index.json` names)
    /// into the hub cache under `cacheDirectoryURL`, or the default cache when nil. A cached file is
    /// not fetched again. The call blocks on the network; call it off the render thread. It serves
    /// the `ibm-granite/granite-4.0-h-*` releases, such as `ibm-granite/granite-4.0-h-1b`, which are
    /// not gated. Introduced in InferKit 0.4.0.
    @objc(graniteBackendWithRepo:revision:cacheDirectoryURL:error:)
    static func graniteBackend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try backend(directoryURL: try NFKMLXReleaseDownload.directory(
            repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
            required: requiredFiles, optional: optionalFiles, weights: weightFiles))
    }

    /// The asynchronous form of ``graniteBackend(repo:revision:cacheDirectoryURL:)``. Introduced in
    /// InferKit 0.4.0.
    @objc(graniteBackendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    static func graniteBackend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try graniteBackend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Registers `granite-4.0-h` and `granite-4.0-h-tiny` with `NFKMLXModelRegistry`; the registry's URL
    /// is the release directory. Both hold a mixture's routed experts as ``NFKMLXResidency/automatic``
    /// plans them: resident where the release fits the working set, paged where it does not.
    @objc static func register() {
        for name in [graniteModelName, graniteTinyModelName] {
            NFKMLXModelRegistry.register(name: name) { url in
                guard let url else {
                    throw NFKMLXError.unsupportedConfiguration("\(name) builds from a release directory, not without weights")
                }
                return try backend(directoryURL: url, precision: .checkpoint, residency: .automatic, identifier: name)
            }
        }
    }

    /// The registry name a Granite 4.0-H backend reports.
    @objc static let graniteModelName = "granite-4.0-h"

    /// The registry name of Granite 4.0-H Tiny (`ibm-granite/granite-4.0-h-tiny`), a mixture of experts.
    /// Introduced in InferKit 0.4.0.
    @objc static let graniteTinyModelName = "granite-4.0-h-tiny"
}

extension NFKMLXGraniteHybrid {

    /// Builds the backend from a release directory, held as `residency` says, reporting `identifier`: the
    /// name the registry builds it under.
    static func backend(directoryURL: URL, precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                        identifier: String, adapters: [(url: URL, strength: Float)] = []) throws -> any NFKInferenceBackend {
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: directoryURL) else {
            throw NFKMLXError.unsupportedConfiguration("the Granite release has no readable tokenizer")
        }
        let net = makeNet(try configuration(fromDirectory: directoryURL))
        try loadWeights(into: net, fromDirectory: directoryURL, precision: precision, residency: residency)
        let backend = NFKMLXGraniteBackend(net: net, tokenizer: tokenizer, identifier: identifier,
                                           releaseDirectoryURL: directoryURL)
        backend.adapterStrengths = try NFKMLXDecoderAdapters.hold(adapters, in: net)
        return backend
    }
}
