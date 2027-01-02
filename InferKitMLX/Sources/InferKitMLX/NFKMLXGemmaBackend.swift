//
//  NFKMLXGemmaBackend.swift
//  InferKitMLX
//
//  A text-generation backend for the Gemma 4 decoders (E2B/E4B, the 26B-A4B mixture, and the 12B
//  unified), so a consumer runs them through the InferKit contract like any other backend. The Gemma
//  decoders generate through a key-value cache: the prompt prefills it, and each new token then runs
//  alone. A drafted run re-runs the growing sequence each round.
//
//  Gemma's tokenizer is a byte-fallback BPE the core reader cannot produce (its `tokenizer.model`
//  scores are merge ranks, not unigram log-probabilities), so this backend uses `NFKMLXGemmaTokenizer`.
//  A conversation renders through the release's chat template, Gemma 4's `<|turn>` format; a tokenizer
//  that carries `<start_of_turn>` takes its turns from those special-token ids instead.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXRandom

/// Holds the decoder's forward and the tokenizer across the async job boundary. `MLXArray` and the
/// modules are not `Sendable`; the backend runs generation on a background queue, so the pieces are
/// carried through an unchecked holder, as the core language backend does.
final class NFKGemmaBackendHolder: @unchecked Sendable {
    let logits: (MLXArray) -> MLXArray
    let tokenizer: NFKMLXGemmaTokenizer
    /// The draft decoder's logits, which propose tokens for `logits` to verify; nil where nothing drafts.
    let draft: ((MLXArray) -> MLXArray)?
    /// Generation through the decoder's cache; nil for a decoder built without one.
    let cached: NFKGemmaCachedGeneration?
    /// A Gemma 4 drafter reading the decoder's passes; nil where none drafts.
    let assistant: NFKGemma4AssistedDraft?
    /// An EAGLE-3 draft reading the decoder's states; nil where none drafts.
    let eagle: NFKGemmaEagleDraft?
    init(logits: @escaping (MLXArray) -> MLXArray, tokenizer: NFKMLXGemmaTokenizer,
         draft: ((MLXArray) -> MLXArray)? = nil, cached: NFKGemmaCachedGeneration? = nil,
         assistant: NFKGemma4AssistedDraft? = nil, eagle: NFKGemmaEagleDraft? = nil) {
        self.logits = logits
        self.tokenizer = tokenizer
        self.draft = draft
        self.cached = cached
        self.assistant = assistant
        self.eagle = eagle
    }
}

/// What a tool request renders with: the declarations it offers, the syntax its calls are read in, and the
/// model name an assistant turn's record carries.
struct NFKGemmaToolRendering {
    let declarations: [[String: Any]]?
    let format: NFKMLXToolCallFormat?
    let source: String

    /// The rendering a request asks for, or nil for a request that neither offers tools nor carries an exchange.
    init?(request: NFKInferenceRequest, template: String?, source: String) throws {
        guard NFKMLXToolCalling.carriesTools(request) else { return nil }
        declarations = NFKMLXToolCalling.templateTools(for: request)
        format = try NFKMLXToolCalling.format(for: request, template: template)
        self.source = source
    }
}

/// A text-generation backend over a Gemma 4 decoder.
///
/// @discussion A lone `NFKInputPrompt` is the text as written, with no chat turn around it.
@objc(NFKMLXGemmaBackend)
public final class NFKMLXGemmaBackend: NSObject, NFKInferenceBackend {
    private let holder: NFKGemmaBackendHolder
    private let identifier: String
    private let beginOfSequence: Int?
    private let startOfTurn: Int?
    private let endOfTurn: Int?
    /// What ends a run, for a raw prompt and a conversation alike: `<eos>`, Gemma 3's `<end_of_turn>`,
    /// Gemma 4's `<turn|>`, the `<|tool_response>` a model writes when it waits on a call, and every id
    /// the generation config lists. The reference's `generate` ends on the generation config's ids
    /// whatever the prompt, and for Gemma 4 those are `<eos>`, `<turn|>`, and `<|tool_response>`.
    private let stopTokens: Set<Int>
    /// The release's chat template, which a tool request and a Gemma 4 conversation render through.
    private let chatTemplate: String?
    /// Whether the tokenizer carries Gemma 4's turn markers, which a conversation without a template
    /// is built from.
    private let carriesTurnMarkers: Bool
    private let describedModules: [Module]
    private let releaseDirectoryURL: URL?
    /// One cached generation at a time: a run moves a conversation's cache through the shared decoder.
    private let generationLock = NSLock()
    /// The conversations' caches, read and written under `generationLock`.
    private let conversations = NFKMLXConversationKeeper<NFKMLXGemma4Conversation>(byteBudget: 0)
    /// The sampling the release's generation config sets: step 3 of ``NFKMLXGenerationOptions``' sampling order.
    private let releaseSampling: NFKMLXReleaseSampling?
    private let modelInfoCache = NFKMLXModelInfoCache()

    /// The store a paged mixture reads its routed experts from, or nil where they are resident. Its
    /// cache budget can be changed between requests. Introduced in InferKit 0.4.0.
    @objc public let expertStore: NFKMLXExpertStore?

    /// Whether the 26B-A4B mixture's routed experts are paged: left in the release and read as the
    /// router reaches them. Introduced in InferKit 0.4.0.
    @objc public var pagesExperts: Bool { expertStore != nil }

    /// The decoder layers a streamed load leaves in the release, read in their turn on every pass; nil
    /// where every layer is held.
    private let layerStream: NFKMLXLayerStream?

    /// How many decoder layers the model leaves in the release, read in their turn on every pass; 0
    /// where every layer is held. Introduced in InferKit 0.4.0.
    @objc public var streamedLayerCount: Int { layerStream?.layers.count ?? 0 }

    /// The bytes each pass reads from the release for the streamed layers; 0 where every layer is held.
    /// Introduced in InferKit 0.4.0.
    @objc public var streamedBytesPerPass: Int { layerStream?.bytesPerPass ?? 0 }

    /// Whether generation drafts, with a smaller Gemma 4 release of the same vocabulary, with the release's
    /// drafter, or with an EAGLE-3 draft
    /// (``NFKMLXGemmaLanguage/backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)``).
    /// Introduced in InferKit 0.4.0.
    @objc public var hasDraftModel: Bool { holder.draft != nil || holder.assistant != nil || holder.eagle != nil }

    /// The tokens a draft proposes each round where a request sets no `NFKMLXGenerationParameterKey.draftTokens`;
    /// 0 decodes without the draft.
    ///
    /// @discussion A release drafter starts at 3. On the E2B drafter, 3 a round matched the release's
    /// ``releaseDraftTokens`` (6) on code and outran it on prose, where 6 a round keeps one proposal in eight.
    /// Setting this to ``releaseDraftTokens`` drafts as the release's configuration does. An EAGLE-3 draft starts
    /// at its release's `speculative_tokens`, a draft release at 4, and a backend without a draft at 0.
    /// Introduced in InferKit 0.4.0.
    @objc public var defaultDraftTokens: Int

    /// The tokens a round the release drafter's configuration proposes (`num_assistant_tokens`), or an EAGLE-3
    /// draft's (`speculative_tokens`), or 0 without either. Introduced in InferKit 0.4.0.
    @objc public var releaseDraftTokens: Int {
        holder.assistant?.net.configuration.proposals ?? holder.eagle?.draft.configuration.proposalsPerRound ?? 0
    }

    /// The tokens a release drafter proposes each round by default.
    static let assistedDraftTokens = 3

    /// What the last request that drafted did: its verifying passes and its kept proposals.
    /// Introduced in InferKit 0.4.0.
    public private(set) var lastSpeculativeReport = NFKMLXSpeculativeReport()

    /// The strengths the held adapters were loaded at, in load order; empty for a model that holds none.
    var adapterStrengths: [Float] = []

    init(logits: @escaping (MLXArray) -> MLXArray, tokenizer: NFKMLXGemmaTokenizer, identifier: String,
         expertStore: NFKMLXExpertStore? = nil, layerStream: NFKMLXLayerStream? = nil,
         draft: ((MLXArray) -> MLXArray)? = nil, modules: [Module] = [], releaseDirectoryURL: URL? = nil,
         cached: NFKGemmaCachedGeneration? = nil, assistant: NFKGemma4AssistedDraft? = nil,
         eagle: NFKGemmaEagleDraft? = nil) {
        self.holder = NFKGemmaBackendHolder(logits: logits, tokenizer: tokenizer, draft: draft, cached: cached,
                                            assistant: assistant, eagle: eagle)
        self.identifier = identifier
        self.describedModules = modules
        self.releaseDirectoryURL = releaseDirectoryURL
        releaseSampling = NFKMLXReleaseSampling(directoryURL: releaseDirectoryURL)
        self.expertStore = expertStore
        self.layerStream = layerStream
        beginOfSequence = tokenizer.id(forToken: "<bos>")
        startOfTurn = tokenizer.id(forToken: "<start_of_turn>")
        endOfTurn = tokenizer.id(forToken: "<end_of_turn>")
        let turnEnds = ["<eos>", "<end_of_turn>", "<turn|>", "<|tool_response>"].compactMap { tokenizer.id(forToken: $0) }
        stopTokens = Set(turnEnds).union(NFKMLXToolCalling.generationConfigStops(directoryURL: releaseDirectoryURL))
        chatTemplate = releaseDirectoryURL.flatMap(NFKMLXLanguage.chatTemplate(inDirectory:))
        carriesTurnMarkers = tokenizer.id(forToken: "<|turn>") != nil && tokenizer.id(forToken: "<turn|>") != nil
        defaultDraftTokens = assistant != nil ? Self.assistedDraftTokens
            : eagle.map { $0.draft.configuration.proposalsPerRound ?? NFKMLXGenerationOptions().draftTokens }
            ?? (draft != nil ? NFKMLXGenerationOptions().draftTokens : 0)
        super.init()
    }

    public var isReady: Bool { true }
    public var backendIdentifier: String { identifier }

    /// The decoder's parameter count, weight bytes, precision, and quantization, with the bytes its
    /// release directory occupies on disk and the `model_type` and `max_position_embeddings` its
    /// `config.json` states, and the residency, `paged` or `resident` (`NFKModelInfo*` keys). The 26B-A4B
    /// mixture's paged experts count toward its parameters; its weight bytes are what memory holds, which
    /// leaves out experts read from the release, and a streamed decoder reports `streamed`. Introduced
    /// in InferKit 0.4.0.
    /// The positions the release's configuration states, which bound a prompt and its reply.
    private var contextLength: Int? { modelInfo[NFKModelInfoContextLength] as? Int }

    @objc public var modelInfo: [String: Any] {
        modelInfoCache.value {
            var info = NFKMLXModelDescription.info(of: describedModules, releaseDirectoryURL: releaseDirectoryURL)
            info[NFKModelInfoResidency] = pagesExperts ? NFKModelResidencyPaged
                : layerStream != nil ? NFKModelResidencyStreamed : NFKModelResidencyResident
            return info
        }
    }

    /// The expert cache now, where the model pages its experts: `expert_cache_bytes` and
    /// `expert_cache_byte_budget`; empty where it holds them resident. `NFKInferenceServer` serves it under
    /// the model's "status". Introduced in InferKit 0.4.0.
    @objc public var backendStatus: [String: Any] {
        conversations.status.merging(expertStore?.statusFigures ?? [:]) { $1 }
    }

    /// The bytes the conversations' caches may hold together.
    ///
    /// @discussion A request continues the conversation its `NFKParameterConversationKey` names, or, naming
    /// none, the kept conversation its prompt continues furthest, so a follow-up turn prefills only what it
    /// adds. When the caches outgrow the budget, the least recently used conversations are written to
    /// ``conversationSpillDirectoryURL`` and dropped, never the one a request just ran. Until it is set, the
    /// budget is what the memory planned beside the model affords after one run's keys and values at the
    /// context length, recomputed each run; setting it fixes it, and lowering it drops down to it at once.
    /// Introduced in InferKit 0.4.0.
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

    /// Releases up to `byteCount` of the routed experts the model caches, keeping `keepingByteCount`, and
    /// returns the bytes freed; 0 where the model holds its experts resident. The cache's budget is
    /// unchanged. Introduced in InferKit 0.4.0.
    @objc public func releaseExpertCacheByteCount(_ byteCount: Int, keepingByteCount: Int) -> Int {
        expertStore?.releaseCachedBytes(byteCount, keeping: keepingByteCount) ?? 0
    }

    /// The request parameters the backend reads, with `NFKMLXGenerationParameterKey.draftTokens` where
    /// a draft model proposes tokens, `NFKParameterAdapterStrengths` where the model holds adapters, and
    /// `NFKParameterReasoningEffort` where a conversation renders in Gemma 4's turn format.
    /// Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> {
        var keys: Set<String> = [NFKParameterTemperature, NFKParameterTopP, NFKParameterTopK, NFKParameterMaxTokens,
                                 NFKParameterSeed, NFKParameterRepetitionPenalty, NFKParameterStopSequences,
                                 NFKParameterTools, NFKMLXGenerationParameterKey.toolCallFormat]
        if readsReasoningEffort {
            keys.insert(NFKParameterReasoningEffort)
        }
        if hasDraftModel {
            keys.insert(NFKMLXGenerationParameterKey.draftTokens)
        }
        if !adapterStrengths.isEmpty {
            keys.insert(NFKParameterAdapterStrengths)
        }
        if holder.cached != nil {
            keys.insert(NFKParameterConversationKey)
            keys.insert(NFKMLXGenerationParameterKey.reusesPromptCache)
            keys.formUnion(NFKMLXLoopedDepth.parameterKeys)
        }
        return keys
    }

    /// Whether a reasoning effort reaches the model: its conversations render in Gemma 4's turn format,
    /// through a template that reads `enable_thinking` or, without a template, the turns built here.
    private var readsReasoningEffort: Bool {
        guard startOfTurn == nil || endOfTurn == nil else { return false }
        return chatTemplate.map { $0.contains("enable_thinking") } ?? carriesTurnMarkers
    }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { [NFKInputPrompt, NFKInputMessages] }

    /// The result keys the backend writes: the reply, the thinking a Gemma 4 conversation showed before
    /// it, the tool calls and the assistant turn of a tool request, and the usage. Introduced in
    /// InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> {
        NFKMLXToolCalling.outputKeys.union([NFKOutputReasoning, NFKOutputUsage, NFKOutputFinishReason])
    }

    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    /// The shortest time between two partial results a job reports.
    var partialResultInterval: TimeInterval = 0.05

    /// Runs the request as a job that reports the reply as it generates.
    ///
    /// @discussion Each partial result holds the answer so far under `NFKOutputText` and the thinking so far
    /// under `NFKOutputReasoning`, split as the finished result is split, and the progress is the share of the
    /// token limit produced. Cancelling the job ends generation at the next token and drops the conversation
    /// the run continued. Introduced in InferKit 0.4.0.
    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        NFKMLXGenerationJob.submit(partialResultInterval: partialResultInterval) { [self] job in
            try compute(request, job: job)
        }
    }

    private func compute(_ request: NFKInferenceRequest, job: NFKMLXGenerationJob? = nil) throws -> NFKInferenceResult {
        let depth = try loopedDepth(for: request)
        // The held adapters read the run's strengths, and the decoder its depth, as each pass builds its graph.
        return try NFKMLXLoopRun.$depth.withValue(.some(depth)) {
            try NFKMLXAdapterRun.$strengths.withValue(try NFKMLXAdapterRun.strengths(for: request, loaded: adapterStrengths)) {
                try run(request, job: job)
            }
        }
    }

    /// The looped depth a request runs at over the depth set on a cached decoder, or nil where it runs a single
    /// pass. A decoder without a cache runs a single pass only, and a drafted run takes no looped depth: the
    /// drafter reads hidden states of the stock stack.
    private func loopedDepth(for request: NFKInferenceRequest) throws -> NFKMLXLoopedDepth? {
        guard let cached = holder.cached else {
            guard let depth = try NFKMLXLoopedDepth.resolved(parameters: request.parameters, model: nil), depth.isLooped else {
                return nil
            }
            throw NFKMLXError.unsupportedConfiguration("\(identifier) runs its layers once; it takes no looped depth")
        }
        guard let depth = try cached.loopedDepth(for: request) else { return nil }
        guard draftTokens(for: request) == 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(identifier) drafts through the stock stack; a looped depth runs with "
                + "\(NFKMLXGenerationParameterKey.draftTokens) set to 0")
        }
        return depth
    }

    /// The tokens a draft proposes each round for `request`: the request's count, else ``defaultDraftTokens``, and
    /// 0 without a draft model.
    private func draftTokens(for request: NFKInferenceRequest) -> Int {
        guard hasDraftModel else { return 0 }
        if let value = request.parameter(forKey: NFKMLXGenerationParameterKey.draftTokens) as? NSNumber {
            return value.intValue
        }
        return defaultDraftTokens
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
        let draftTokens = draftTokens(for: request)

        if let (promptTokens, format) = try toolPrompt(for: request) {
            try sampling.readRepetitionPenalty(request, prompt: promptTokens)
            let callMarkers = NFKMLXToolCalling.callMarkers(for: request, format: format)
            let stopSequences = try NFKMLXStopSequences(request: request, format: .gemmaChannels, callMarkers: callMarkers)
            let (produced, limit, cachedTokens) = try generate(promptTokens, sampling: sampling, maxTokens: maximumTokens,
                                                               seed: seed, stops: stopTokens, draftTokens: draftTokens,
                                                               request: request) { limit in
                NFKMLXLanguageBackend.tokenObserver(job, prompt: promptTokens, limit: limit, format: .gemmaChannels,
                                                    callMarkers: callMarkers, stops: stopSequences, decode: decode)
            }
            let (reasoning, answer, reasoningTokens, stopped) = split(produced, thinks: true, at: stopSequences)
            var outputs = NFKMLXToolCalling.outputs(answer: answer, reasoning: reasoning,
                                                    request: request, format: format, source: identifier)
            if !reasoning.isEmpty {
                outputs[NFKOutputReasoning] = reasoning
            }
            outputs[NFKOutputFinishReason] = NFKMLXContextRoom.finishReason(produced: produced.count, limit: limit, outputs: outputs,
                                                                            stopped: stopped)
            outputs[NFKOutputUsage] = NFKMLXUsage.outputs(inputTokens: promptTokens.count, cachedTokens: cachedTokens,
                                                          outputTokens: produced.count, reasoningTokens: reasoningTokens)
            return NFKInferenceResult(outputs: outputs)
        }
        let promptTokens = try tokens(for: request)
        let conversation = rendersConversation(request)
        try sampling.readRepetitionPenalty(request, prompt: promptTokens)
        let reasoningFormat: NFKMLXReasoningFormat? = conversation ? .gemmaChannels : nil
        let stopSequences = try NFKMLXStopSequences(request: request, format: reasoningFormat)
        let (produced, limit, cachedTokens) = try generate(promptTokens, sampling: sampling, maxTokens: maximumTokens,
                                                           seed: seed,
                                                           stops: stopTokens,
                                                           draftTokens: draftTokens, request: request) { limit in
            NFKMLXLanguageBackend.tokenObserver(job, prompt: promptTokens, limit: limit, format: reasoningFormat,
                                                stops: stopSequences, decode: decode)
        }
        let (reasoning, answer, reasoningTokens, stopped) = split(produced, thinks: conversation, at: stopSequences)
        var outputs: [String: Any] = [
            NFKOutputText: answer,
            NFKOutputUsage: NFKMLXUsage.outputs(inputTokens: promptTokens.count, cachedTokens: cachedTokens,
                                                outputTokens: produced.count, reasoningTokens: reasoningTokens),
            NFKOutputFinishReason: NFKMLXContextRoom.finishReason(produced: produced.count, limit: limit, stopped: stopped),
        ]
        if !reasoning.isEmpty {
            outputs[NFKOutputReasoning] = reasoning
        }
        return NFKInferenceResult(outputs: outputs)
    }

    /// A reply as the thinking it showed, its answer, and the thinking's token count. A reply to a
    /// Gemma 4 conversation (`thinks`) is split at its `<|channel>thought` … `<channel|>` channel; any
    /// other reply is the answer whole, and its thinking share is unknown. The answer ends before its first
    /// match of `stops`, and `stopped` says whether it held one.
    private func split(_ produced: [Int], thinks: Bool, at stops: NFKMLXStopSequences?)
        -> (reasoning: String, answer: String, reasoningTokens: Int?, stopped: Bool) {
        let (reply, stopped) = NFKMLXStopSequences.cut(decode(produced), at: stops)
        let (reasoning, answer, reasoningTokens) = NFKMLXUsage.split(reply, format: thinks ? .gemmaChannels : nil,
                                                                     produced: produced, decode: decode)
        return (reasoning, answer, reasoningTokens, stopped)
    }

    private var decode: ([Int]) -> String { { [holder] in holder.tokenizer.decode($0) } }

    /// The input tokens a run of the request costs: a tool request's prompt rendered through the
    /// release's template, or the conversation or prompt tokenized as a run tokenizes it. Runs no
    /// model. Introduced in InferKit 0.4.0.
    @objc(tokenCountForRequest:error:)
    public func tokenCount(for request: NFKInferenceRequest) throws -> NSNumber {
        if let (promptTokens, _) = try toolPrompt(for: request) {
            return NSNumber(value: promptTokens.count)
        }
        return NSNumber(value: try tokens(for: request).count)
    }

    /// A tool request's prompt as token ids and the syntax its calls are read in, or nil for a request
    /// that offers no tools. A tool request renders the release's own template, which writes Gemma 4's
    /// tool syntax and reads the request's reasoning effort as its thinking switch.
    private func toolPrompt(for request: NFKInferenceRequest) throws -> ([Int], NFKMLXToolCallFormat?)? {
        guard let chatTemplate else { return nil }
        let variables = try NFKMLXGemmaLanguage.thinkingVariables(try NFKMLXGemmaLanguage.thinking(for: request),
                                                                  template: chatTemplate)
        guard let (text, format) = try NFKMLXToolCalling.toolPrompt(for: request, template: chatTemplate, source: identifier,
                                                                   bosToken: "<bos>", eosToken: "<eos>",
                                                                   variables: variables) else {
            return nil
        }
        return (holder.tokenizer.encode(text), format)
    }

    /// Whether a request's messages render as a Gemma 4 conversation: a message list on a tokenizer
    /// that has no `<start_of_turn>` turns.
    private func rendersConversation(_ request: NFKInferenceRequest) -> Bool {
        request.messages != nil && (startOfTurn == nil || endOfTurn == nil)
    }

    /// The prompt as token ids. A raw prompt is encoded after the begin-of-sequence marker. A message
    /// list on a tokenizer with `<start_of_turn>` is built into those turns, with the special markers
    /// taken as ids. Otherwise it renders as a Gemma 4 conversation through
    /// `NFKMLXGemmaLanguage.conversationText(_:template:mediaPrefix:)`, which needs the release's
    /// chat template or the tokenizer's `<|turn>` markers, and which takes the request's reasoning
    /// effort as the thinking switch. Any other prompt refuses an effort, which would reach the model
    /// nowhere.
    func tokens(for request: NFKInferenceRequest) throws -> [Int] {
        let thinking = try NFKMLXGemmaLanguage.thinking(for: request)
        if rendersConversation(request), let messages = request.messages {
            guard chatTemplate != nil || carriesTurnMarkers else { throw NFKMLXError.unsupportedInput }
            return holder.tokenizer.encode(try NFKMLXGemmaLanguage.conversationText(messages, template: chatTemplate,
                                                                                    thinking: thinking))
        }
        guard thinking == nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "a reasoning effort reaches \(identifier) through a Gemma 4 conversation under NFKInputMessages")
        }
        var ids = [Int]()
        if let bos = beginOfSequence { ids.append(bos) }
        if request.messages == nil, let prompt = request.prompt {
            ids += holder.tokenizer.encode(prompt)
            return ids
        }
        guard let messages = try NFKMLXMessageContent.messages(of: request), let startOfTurn, let endOfTurn else {
            throw NFKMLXError.unsupportedInput
        }
        for message in messages {
            let role = (message["role"] as? String) == "assistant" ? "model" : (message["role"] as? String ?? "user")
            let content = (message["content"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            ids.append(startOfTurn)
            ids += holder.tokenizer.encode(role + "\n" + content)
            ids.append(endOfTurn)
            ids += holder.tokenizer.encode("\n")
        }
        ids.append(startOfTurn)
        ids += holder.tokenizer.encode("model\n")
        return ids
    }

    /// Generation. With `draftTokens` above 0, a release drafter's or an EAGLE-3 draft's proposals verify through
    /// the decoder's cache each round, and a draft model's run the whole growing sequence through the decoder.
    /// Otherwise a cached decoder continues the conversation `request` names or its prompt's prefix finds,
    /// prefills the rest, and runs each new token alone, and a decoder without a cache runs the whole growing
    /// sequence each step. A step whose streamed layer could not be read throws,
    /// and the next request reads the release again. Answers the tokens produced, the limit, and how many of
    /// the prompt's tokens a kept cache already held. `onToken` builds, from the
    /// limit, the callback that sees each token; its false ends the run.
    func generate(_ promptTokens: [Int], sampling: NFKMLXStepSampling, maxTokens: Int?, seed: UInt64?,
                  stops: Set<Int>, draftTokens: Int, request: NFKInferenceRequest? = nil,
                  onToken makeOnToken: (Int) -> ((Int) -> Bool)? = { _ in nil })
        throws -> (tokens: [Int], limit: Int, cached: Int) {
        var tokens = promptTokens
        var produced = [Int]()
        let limit = try NFKMLXContextRoom.bounded(maxTokens, promptTokens: promptTokens.count,
                                                  contextLength: contextLength, source: identifier)
        let onToken = makeOnToken(limit)
        try NFKMLXRunScope.verify()
        if let assistant = holder.assistant, draftTokens > 0 {
            var report = NFKMLXSpeculativeReport()
            defer { lastSpeculativeReport = report }
            return (try NFKMLXGemma4AssistedDrafting.generate(
                prompt: promptTokens, assistant: assistant, verify: verifyStream, proposals: draftTokens,
                sampling: sampling, limit: limit, seed: seed, stops: stops, report: &report, onToken: onToken), limit, 0)
        }
        if let eagle = holder.eagle, draftTokens > 0 {
            var report = NFKMLXSpeculativeReport()
            defer { lastSpeculativeReport = report }
            return (try eagle.generate(prompt: promptTokens, verify: verifyStream, proposals: draftTokens, sampling: sampling,
                                       limit: limit, seed: seed, stops: stops, report: &report, onToken: onToken), limit, 0)
        }
        if let draft = holder.draft, draftTokens > 0 {
            return (try speculate(promptTokens, draft: draft, proposals: draftTokens, sampling: sampling,
                                  limit: limit, seed: seed, stops: stops, onToken: onToken), limit, 0)
        }
        if let cached = holder.cached {
            guard limit > 0 else { return ([], limit, 0) }
            let (produced, start) = try conversationGenerate(promptTokens, cached: cached, sampling: sampling, limit: limit,
                                                             seed: seed, stops: stops, request: request, onToken: onToken)
            return (produced, limit, start)
        }
        for step in 0 ..< max(limit, 0) {
            let input = MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])
            let logits = holder.logits(input)[0, tokens.count - 1]
            let next = sampling.next(logits, seed: seed, step: step)
            try verifyStream()
            if stops.contains(next) { break }
            produced.append(next)
            tokens.append(next)
            if let onToken, !onToken(next) { break }
        }
        return (produced, limit, 0)
    }

    /// Cached generation against the conversation the request names or its prompt continues, or a cache kept
    /// for no later request where it turns reuse off. The kept conversation snapshots its sliding layers at
    /// the prompt's generation prompt, the last turn marker, and at the prompt's end, and keeps every position
    /// the run writes; a run
    /// that fails or is cancelled discards it. Answers the tokens produced and the position the prefill started at.
    private func conversationGenerate(_ promptTokens: [Int], cached: NFKGemmaCachedGeneration,
                                      sampling: NFKMLXStepSampling, limit: Int, seed: UInt64?, stops: Set<Int>,
                                      request: NFKInferenceRequest?, onToken: ((Int) -> Bool)?) throws -> (produced: [Int], start: Int) {
        generationLock.lock(); defer { generationLock.unlock() }
        try NFKMLXRunScope.verify()
        let c = cached.configuration
        let strengths = NFKMLXAdapterRun.strengths
        let depth = NFKMLXLoopRun.active(over: cached.loopedDepth())
        conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
        // A conversation's cache computed at other adapter strengths or another looped depth starts over.
        let (name, state) = conversations.conversation(
            named: request.flatMap(NFKMLXConversation.name(of:)), reuses: request.map(NFKMLXConversation.reuses) ?? false,
            prompt: promptTokens,
            signature: NFKMLXGemma4Conversation.optionsSignature(slidingWindow: c.slidingWindow, loopedDepth: depth),
            usable: { $0.adapterStrengths == strengths && $0.loopedDepth == depth },
            make: {
                let made = NFKMLXGemma4Conversation(layerTypes: c.layerTypes, slidingWindow: c.slidingWindow,
                                                    storingLayers: c.firstSharedLayer, loopedDepth: depth)
                made.adapterStrengths = strengths
                return made
            },
            read: { url, record in
                try NFKMLXGemma4Conversation.load(from: url, tokens: record.tokens, layerTypes: c.layerTypes,
                                                  slidingWindow: c.slidingWindow, storingLayers: c.firstSharedLayer,
                                                  loopedDepth: depth)
            })
        var failed = true
        defer {
            conversations.finish(name, failed: failed, afforded: NFKMLXConversationBudget.afforded(
                info: modelInfo, runBytes: keyValueBytes(c, positions: contextLength, depth: depth)),
                spills: adapterStrengths.isEmpty)
        }
        let start = state.resume(for: promptTokens)
        let fresh = Array(promptTokens[start...])
        let turnStart = turnMarker.flatMap { marker in promptTokens.lastIndex(of: marker) }
        let snapshotAt = name == nil ? [] : NFKMLXGemma4Conversation.snapshotPositions(
            start: start, end: promptTokens.count, turnStart: turnStart)
        let (produced, fed) = try cachedGenerate(fresh, cached: cached, cache: state.cache, sampling: sampling,
                                                 limit: limit, seed: seed, stops: stops,
                                                 snapshotAt: snapshotAt, atSnapshot: { _ in state.snapshot() },
                                                 onToken: onToken)
        guard !NFKMLXRunScope.wasInterrupted else { return (produced, start) }
        state.record(fresh + fed)
        failed = false
        return (produced, start)
    }

    /// The marker a turn opens with, whose last place in a prompt is where its generation prompt begins.
    private var turnMarker: Int? { holder.tokenizer.id(forToken: "<|turn>") ?? startOfTurn }

    /// The bytes one run's keys and values take over `positions` positions at `depth`, at the decoder's
    /// activation width.
    private func keyValueBytes(_ c: NFKMLXGemmaConfiguration, positions: Int?, depth: NFKMLXLoopedDepth?) -> Int {
        let elementBytes = (describedModules.first?.parameters().flattened().first?.1.dtype.size) ?? 4
        return NFKGemmaCachedGeneration.keyValueBytes(c, positions: positions, elementBytes: elementBytes, depth: depth)
    }

    /// Generation through `cache`: the prompt prefills it, pausing at `snapshotAt` for `atSnapshot`, then each
    /// new token runs alone. Answers the tokens produced and the produced tokens a step ran through the cache.
    func cachedGenerate(_ promptTokens: [Int], cached: NFKGemmaCachedGeneration, cache: NFKMLXGemma3Cache,
                        sampling: NFKMLXStepSampling, limit: Int, seed: UInt64?, stops: Set<Int>,
                        snapshotAt: [Int] = [], atSnapshot: (NFKMLXGemma3Cache) -> Void = { _ in },
                        onToken: ((Int) -> Bool)? = nil)
        throws -> (produced: [Int], fed: [Int]) {
        let logits = cached.prefill(promptTokens, cache: cache, stops: snapshotAt, atStop: atSnapshot)
        try verifyStream()
        var produced = [Int]()
        var fed = [Int]()
        // Each pass is built on the previous token before that token is read, so the graph of one pass is
        // built while the GPU runs the one before it. A run that stops leaves one pass unread.
        var token = sampling.token(logits, seed: seed, step: 0)
        asyncEval(token)
        for index in 0 ..< limit {
            var following: MLXArray?
            if index + 1 < limit {
                following = sampling.token(cached.step(token, cache: cache), seed: seed, step: index + 1)
                asyncEval(following!)
            }
            let next = token.item(Int.self)
            if following != nil {
                fed.append(next)
            }
            try verifyStream()
            if stops.contains(next) || NFKMLXErrorScope.hasFailed { break }
            produced.append(next)
            if let onToken, !onToken(next) { break }
            guard let following else { break }
            token = following
        }
        return (produced, fed)
    }

    /// Throws a streamed layer's failed read and clears it, so the next request reads the release again.
    private func verifyStream() throws {
        if let failure = layerStream?.readFailure {
            layerStream?.clearFailure()
            throw failure
        }
    }

    /// Drafted generation over the whole growing sequence, sampling as `sampling` says. Each round the draft proposes up to `proposals` tokens, one pass of
    /// its own over the growing sequence each, and one pass of the decoder over the sequence and every
    /// proposal scores them all: the leading proposals it agrees with are kept, with the decoder's own
    /// token after them, so a round yields up to `proposals` + 1 tokens for one pass of the decoder.
    ///
    /// @discussion At temperature 0 each kept token is the decoder's argmax given the tokens before it, so
    /// the reply is the greedy reply. Above 0 the proposals pass a rejection test that leaves the reply
    /// distributed as the decoder alone samples it (``NFKMLXLanguageNet/verifyBySampling(rows:proposals:proposalDistributions:options:)``).
    private func speculate(_ promptTokens: [Int], draft: (MLXArray) -> MLXArray, proposals count: Int,
                           sampling: NFKMLXStepSampling, limit: Int, seed: UInt64?, stops: Set<Int>,
                           onToken: ((Int) -> Bool)?) throws -> [Int] {
        var report = NFKMLXSpeculativeReport()
        defer { lastSpeculativeReport = report }
        return try NFKMLXPrefillDrafting.generate(prompt: promptTokens, draft: draft, target: holder.logits,
                                                  verify: verifyStream, proposals: count, sampling: sampling,
                                                  limit: limit, seed: seed, stops: stops, report: &report, onToken: onToken)
    }
}

/// Building a text-generation backend from a Gemma 4 release directory.
public extension NFKMLXGemmaLanguage {

    /// Builds a text-generation backend from a released Gemma directory, reading its `config.json`,
    /// weights, and tokenizer. The Gemma 4 E-series, the 26B-A4B mixture, and the 12B unified decoder
    /// are all dispatched from the config's model type, and a Gemma 3 release goes to
    /// ``NFKMLXGemma3``'s backend. Run inference off the render thread.
    static func backend(directoryURL: URL,
                        precision: NFKMLXWeightPrecision = .float32) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: precision, residency: .automatic)
    }

    /// ``backend(directoryURL:precision:)`` with the 26B-A4B mixture's routed experts held as
    /// `residency` plans them: ``NFKMLXResidency/paged`` leaves them in the release and reads each as
    /// the router reaches it, and ``NFKMLXResidency/automatic`` pages only where the release is known
    /// not to fit whole. The dense decoders (the E-series, the 31B, and the 12B unified) have nothing
    /// to page: ``NFKMLXResidency/automatic`` holds them whole where the release fits and streams the
    /// layers it cannot hold otherwise, as ``NFKMLXResidency/streamed`` does wherever the release does
    /// not fit. The release directory has to stay in place for the life of a paged or streamed backend.
    /// Introduced in InferKit 0.4.0.
    static func backend(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32,
                        residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: precision, residency: residency, adapters: [])
    }

    /// `backend(directoryURL:precision:residency:)` with released LoRA adapters held beside the decoder's layers,
    /// unmerged, at their strengths (`NFKMLXDecoderAdapters`: PEFT's and mlx-lm's layouts, read through
    /// `NFKMLXGemma3.adapterModulePath(_:)`); a run's `NFKParameterAdapterStrengths` sets them. A decoder that
    /// streams layers holds none.
    internal static func backend(directoryURL: URL, precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                                 adapters: [(url: URL, strength: Float)]) throws -> any NFKInferenceBackend {
        let configURL = directoryURL.appendingPathComponent("config.json")
        // A Gemma 3 release (`gemma3` / `gemma3_text`) has its own decoder and a cached generation loop.
        if NFKMLXGemma3.isGemma3(configURL: configURL) {
            return try NFKMLXGemma3.backend(directoryURL: directoryURL, precision: precision, residency: residency,
                                            adapters: adapters)
        }
        // Gemma 2 runs on that decoder too.
        if NFKMLXGemma2.isGemma2(configURL: configURL) {
            return try NFKMLXGemma2.backend(directoryURL: directoryURL, precision: precision, residency: residency,
                                            adapters: adapters)
        }
        guard let tokenizer = NFKMLXGemmaTokenizer(directoryURL: directoryURL) else {
            throw NFKMLXError.unsupportedConfiguration("the Gemma release has no readable tokenizer.json")
        }
        let decoder = try textDecoder(directoryURL: directoryURL, precision: precision, residency: residency, streams: true)
        let backend = NFKMLXGemmaBackend(logits: decoder.logits, tokenizer: tokenizer, identifier: modelName,
                                         expertStore: decoder.expertStore, layerStream: decoder.layerStream,
                                         modules: [decoder.module], releaseDirectoryURL: directoryURL,
                                         cached: decoder.cached)
        backend.adapterStrengths = try holdAdapters(adapters, in: decoder.module, layerStream: decoder.layerStream)
        return backend
    }

    /// Holds `adapters` beside a Gemma 4 decoder's layers and returns their strengths in load order.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a decoder that streams layers, and
    ///   `NFKMLXError.loRANotApplicable` for an adapter the decoder cannot hold, before any layer changes.
    internal static func holdAdapters(_ adapters: [(url: URL, strength: Float)], in decoder: Module,
                                      layerStream: NFKMLXLayerStream?) throws -> [Float] {
        guard !adapters.isEmpty else { return [] }
        guard layerStream == nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(modelName) holds adapters beside layers held in memory; load it with a residency that holds every layer")
        }
        return try NFKMLXDecoderAdapters.hold(adapters, in: decoder, modulePath: NFKMLXGemma3.adapterModulePath)
    }

    /// Builds a text-generation backend from a Gemma 4 release with a smaller Gemma 4 release of the same
    /// vocabulary drafting for it: the 31B streamed with the E2B held beside it, for instance.
    ///
    /// @discussion A plain run decodes through the release's key-value cache, one pass of the release per
    /// token, and a streamed one reads every layer it does not hold on each. With a draft, a round re-runs the
    /// growing sequence: one pass of the draft per proposal and one pass of the release over every proposal
    /// (`NFKMLXGenerationParameterKey.draftTokens` a round, ``NFKMLXGemmaBackend/defaultDraftTokens`` by default,
    /// 0 to decode without it). At
    /// temperature 0 the reply is the release's greedy reply. The draft loads held at its release's own
    /// precision and is quantized to `draftBits` (4 by default; nil keeps it at that precision), its
    /// embeddings included, since a draft's precision moves how many proposals are kept and never the
    /// reply: the E2B's per-layer embedding alone is 4.7 GB at bfloat16. A release drafter
    /// (`gemma-4-*-it-assistant`) verifies through the release's cache each round and is held at `precision`
    /// whatever `draftBits` asks: it holds 79 million parameters, and 4 bits lowers the E2B drafter's kept
    /// proposals from 12% to 1.6%. An EAGLE-3 draft (``NFKMLXEagle3Draft``) reads the states entering three of the
    /// release's layers, verifies through its cache each round, and is held at its release's own precision. The
    /// release is held as `residency` plans it against what the draft leaves of the working set. Introduced in
    /// InferKit 0.4.0.
    static func backend(directoryURL: URL, draftDirectoryURL: URL, precision: NFKMLXWeightPrecision = .float32,
                        residency: NFKMLXResidency = .automatic, draftBits: Int? = 4) throws -> NFKMLXGemmaBackend {
        try backend(directoryURL: directoryURL, draftDirectoryURL: draftDirectoryURL, precision: precision,
                    residency: residency, draftBits: draftBits, adapters: [])
    }

    /// The drafted backend with released LoRA adapters held beside the release's decoder (not the draft's) at
    /// their strengths, as `backend(directoryURL:precision:residency:adapters:)` holds them.
    internal static func backend(directoryURL: URL, draftDirectoryURL: URL, precision: NFKMLXWeightPrecision,
                                 residency: NFKMLXResidency, draftBits: Int?,
                                 adapters: [(url: URL, strength: Float)]) throws -> NFKMLXGemmaBackend {
        let configURL = directoryURL.appendingPathComponent("config.json")
        guard !NFKMLXGemma3.isGemma3(configURL: configURL),
              !NFKMLXGemma3.isGemma3(configURL: draftDirectoryURL.appendingPathComponent("config.json")) else {
            throw NFKMLXError.unsupportedConfiguration("a Gemma 3 release drafts through NFKMLXGemma3's backend")
        }
        guard !NFKMLXGemma2.isGemma2(configURL: configURL) else {
            throw NFKMLXError.unsupportedConfiguration("a Gemma 2 release drafts through NFKMLXGemma2's backend")
        }
        guard let tokenizer = NFKMLXGemmaTokenizer(directoryURL: directoryURL) else {
            throw NFKMLXError.unsupportedConfiguration("the Gemma release has no readable tokenizer.json")
        }
        if isAssistant(directoryURL: draftDirectoryURL) {
            return try assistedBackend(directoryURL: directoryURL, assistantDirectoryURL: draftDirectoryURL,
                                       precision: precision, residency: residency, tokenizer: tokenizer,
                                       adapters: adapters)
        }
        if NFKMLXEagle3Draft.isRelease(at: draftDirectoryURL) {
            return try eagleBackend(directoryURL: directoryURL, draftDirectoryURL: draftDirectoryURL, precision: precision,
                                    residency: residency, tokenizer: tokenizer, adapters: adapters)
        }
        let draft = try textDecoder(directoryURL: draftDirectoryURL, precision: draftBits == nil ? precision : .checkpoint,
                                    residency: .resident, streams: false)
        if let draftBits {
            try NFKMLXQuantization.quantize(module: draft.module, bits: draftBits, includeEmbeddings: true)
            // The weights the quantized ones replace go before the release is planned, which they would
            // otherwise crowd.
            eval(draft.module)
            NFKMLXGPU.clearCache()
        }
        let draftBytes = NFKMLXLanguage.heldBytes(of: draft.module)
        let budget = NFKMLXResidencyBudget.current()
        let decoder = try textDecoder(directoryURL: directoryURL, precision: precision, residency: residency, streams: true,
                                      budget: budget > 0 ? Swift.max(budget - draftBytes, 1) : 0, reserving: draftBytes)
        guard draft.vocabularySize == decoder.vocabularySize else {
            throw NFKMLXError.unsupportedConfiguration(
                "the draft's vocabulary has \(draft.vocabularySize) entries where the model's has "
                + "\(decoder.vocabularySize); a draft must share the model's vocabulary")
        }
        let backend = NFKMLXGemmaBackend(logits: decoder.logits, tokenizer: tokenizer, identifier: modelName,
                                         expertStore: decoder.expertStore, layerStream: decoder.layerStream,
                                         draft: draft.logits, modules: [decoder.module], releaseDirectoryURL: directoryURL,
                                         cached: decoder.cached)
        backend.adapterStrengths = try holdAdapters(adapters, in: decoder.module, layerStream: decoder.layerStream)
        return backend
    }

    /// The release with its drafter (`gemma-4-*-it-assistant`) beside it, both at `precision`.
    private static func assistedBackend(directoryURL: URL, assistantDirectoryURL: URL, precision: NFKMLXWeightPrecision,
                                        residency: NFKMLXResidency, tokenizer: NFKMLXGemmaTokenizer,
                                        adapters: [(url: URL, strength: Float)]) throws -> NFKMLXGemmaBackend {
        let net = try assistant(directoryURL: assistantDirectoryURL, precision: precision)
        let draftBytes = NFKMLXLanguage.heldBytes(of: net)
        let budget = NFKMLXResidencyBudget.current()
        let decoder = try textDecoder(directoryURL: directoryURL, precision: precision, residency: residency, streams: true,
                                      budget: budget > 0 ? Swift.max(budget - draftBytes, 1) : 0, reserving: draftBytes)
        let c = net.configuration
        guard c.backboneHiddenSize == decoder.hiddenSize, c.text.vocabularySize == decoder.vocabularySize else {
            throw NFKMLXError.unsupportedConfiguration(
                "the drafter reads a \(c.backboneHiddenSize)-wide model of \(c.text.vocabularySize) tokens where the model is "
                + "\(decoder.hiddenSize) wide with \(decoder.vocabularySize); a drafter pairs with the release it was trained beside")
        }
        let backend = NFKMLXGemmaBackend(logits: decoder.logits, tokenizer: tokenizer, identifier: modelName,
                                         expertStore: decoder.expertStore, layerStream: decoder.layerStream,
                                         modules: [decoder.module], releaseDirectoryURL: directoryURL, cached: decoder.cached,
                                         assistant: NFKGemma4AssistedDraft(net: net, configuration: decoder.configuration,
                                                                           makeCache: decoder.cached.makeCache,
                                                                           target: decoder.assisted, embed: decoder.embed))
        backend.adapterStrengths = try holdAdapters(adapters, in: decoder.module, layerStream: decoder.layerStream)
        return backend
    }

    /// The Objective-C entry for a release with a smaller release drafting for it at 4 bits, or with its
    /// drafter at `precision`;
    /// see ``backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)``. Introduced in
    /// InferKit 0.4.0.
    @objc(gemmaBackendWithDirectoryURL:draftDirectoryURL:precision:residency:error:)
    static func gemmaBackend(directoryURL: URL, draftDirectoryURL: URL, precision: NFKMLXWeightPrecision,
                             residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, draftDirectoryURL: draftDirectoryURL, precision: precision,
                    residency: residency)
    }

    /// A Gemma 4 text decoder from a release directory, the E-series, the 31B, the mixture, or the 12B
    /// unified as its config's model type says, with its logits, held as `residency` plans it and streamed
    /// where `streams` allows.
    internal static func textDecoder(directoryURL: URL, precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                                     streams: Bool, budget: Int = NFKMLXResidencyBudget.current(), reserving reserved: Int = 0)
        throws -> (logits: (MLXArray) -> MLXArray, module: Module, layerStream: NFKMLXLayerStream?,
                   expertStore: NFKMLXExpertStore?, vocabularySize: Int, cached: NFKGemmaCachedGeneration,
                   hiddenSize: Int, configuration: NFKMLXGemmaConfiguration,
                   assisted: (MLXArray, NFKMLXGemma3Cache) -> NFKGemma4TargetPass, embed: (MLXArray) -> MLXArray) {
        let configURL = directoryURL.appendingPathComponent("config.json")
        if try isUnified(configURL) {
            let net = makeUnifiedNet(try unifiedConfiguration(fromHuggingFace: configURL))
            try loadUnifiedWeights(into: net, fromDirectory: directoryURL, precision: precision, residency: residency,
                                   streams: streams, budget: budget, reserving: reserved)
            return ({ net($0) }, net, net.layerStream, nil, net.configuration.vocabularySize, cachedGeneration(net),
                    net.configuration.hiddenSize, net.configuration, { net.assistedPass($0, cache: $1) }, { net.embed($0) })
        }
        let net = makeNet(try configuration(fromHuggingFace: configURL))
        try loadWeights(into: net, fromDirectory: directoryURL, precision: precision, residency: residency,
                        streams: streams, budget: budget, reserving: reserved)
        return ({ net($0) }, net, net.layerStream, net.expertStore, net.configuration.vocabularySize, cachedGeneration(net),
                net.configuration.hiddenSize, net.configuration, { net.assistedPass($0, cache: $1) }, { net.embed($0) })
    }

    /// Generation through the cache of the E-series, mixture, or 31B decoder.
    internal static func cachedGeneration(_ net: NFKMLXGemmaNet) -> NFKGemmaCachedGeneration {
        NFKGemmaCachedGeneration(configuration: net.configuration, makeCache: net.makeCache,
                                 loopedDepth: { net.loopedDepth },
                                 pass: { net.lastLogits($0, embeddings: $1, blocks: $2, cache: $3) })
    }

    /// Generation through the cache of the 12B unified decoder.
    internal static func cachedGeneration(_ net: NFKMLXGemma4UnifiedNet) -> NFKGemmaCachedGeneration {
        NFKGemmaCachedGeneration(configuration: net.configuration, makeCache: net.makeCache,
                                 loopedDepth: { net.loopedDepth },
                                 pass: { net.lastLogits($0, embeddings: $1, blocks: $2, cache: $3) })
    }

    /// The Objective-C entry: builds a Gemma text-generation backend from a release directory.
    @objc(gemmaBackendWithDirectoryURL:error:)
    static func gemmaBackend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL)
    }

    /// The Objective-C entry holding the mixture's routed experts as `residency` says; see
    /// ``backend(directoryURL:precision:residency:)``. Introduced in InferKit 0.4.0.
    @objc(gemmaBackendWithDirectoryURL:residency:error:)
    static func gemmaBackend(directoryURL: URL, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, residency: residency)
    }

    /// The Objective-C entry loading the decoder at `precision` and holding it as `residency` says; see
    /// ``backend(directoryURL:precision:residency:)``. A release larger than memory loads at its own
    /// precision (``NFKMLXWeightPrecision/checkpoint``) and streams what it cannot hold. Introduced in
    /// InferKit 0.4.0.
    @objc(gemmaBackendWithDirectoryURL:precision:residency:error:)
    static func gemmaBackend(directoryURL: URL, precision: NFKMLXWeightPrecision,
                             residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: precision, residency: residency)
    }

    // The optional files are the chat template a Gemma 3 release carries, which the dispatch to
    // ``NFKMLXGemma3`` reads.
    internal static let requiredFiles = ["config.json", "tokenizer.json"]
    internal static let optionalFiles = ["chat_template.jinja", "tokenizer_config.json"]
    internal static let weightFiles = ["model.safetensors.index.json", "model.safetensors"]

    /// The commits the Gemma 4 and MedGemma 2 releases were measured at, by repository: the Gemma 4 E2B,
    /// E4B, 12B, 26B-A4B, and 31B, and the MedGemma 2 E4B and 26B-A4B.
    ///
    /// @discussion A download that names no revision of one of these repositories reads the commit
    /// listed here. The Gemma 4 E2B, E4B, and 12B commits are the ones whose `tokenizer.json` drops the
    /// merges that built Google's glitch tokens. The 26B-A4B and 31B commits are the ones their picture
    /// records were measured at. Introduced in InferKit 0.4.0.
    @objc static let measuredRevisions: [String: String] = [
        "google/gemma-4-E2B-it": "4adf15748de9e1a0097b6274cee9c15836c41c37",
        "google/gemma-4-E4B-it": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        "google/gemma-4-12B-it": "43c9d014b231474fa7212dbb48a762566c2b255d",
        "google/gemma-4-26B-A4B-it": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        "google/gemma-4-31B-it": "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "google/medgemma-2-E4B-it": "394ee9f08c07a240872abc64a7b63e0bb8cbc13b",
        "google/medgemma-2-26B-A4B-it": "7b3cfd24a9016d61812993108993b225c840f38e",
    ]

    /// The revision a download of `repo` reads: `revision`, else the commit ``measuredRevisions`` lists,
    /// else nil for the default branch.
    internal static func downloadRevision(repo: String, revision: String?) -> String? {
        revision ?? measuredRevisions[repo]
    }

    /// Downloads a Gemma release and builds its text-generation backend.
    ///
    /// @discussion The download fetches `config.json`, `tokenizer.json`, the chat template where the
    /// repo serves one, and the weights (a single `model.safetensors` or every shard a
    /// `model.safetensors.index.json` names) into the hub cache under `cacheDirectoryURL`, or the
    /// default cache when nil. A nil `revision` reads the commit ``measuredRevisions`` lists for `repo`,
    /// and the default branch of any other repository. A cached file is not fetched again. The call
    /// blocks on the network; call it off the render thread. It serves the Gemma 4 releases, such as
    /// `google/gemma-4-E2B-it` and `google/gemma-4-E4B-it`, which are not gated, and the Gemma 3 releases
    /// the directory factory dispatches to ``NFKMLXGemma3``. The `google/gemma-3-*` repos are gated: the
    /// caller sets `NFKHFHub.defaultAccessToken` before the first download, or names the ungated
    /// `unsloth/gemma-3-*` mirrors. Introduced in InferKit 0.4.0.
    @objc(gemmaBackendWithRepo:revision:cacheDirectoryURL:error:)
    static func gemmaBackend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try backend(directoryURL: try NFKMLXReleaseDownload.directory(
            repo: repo, revision: downloadRevision(repo: repo, revision: revision), cacheDirectoryURL: cacheDirectoryURL,
            required: requiredFiles, optional: optionalFiles, weights: weightFiles))
    }

    /// The asynchronous form of ``gemmaBackend(repo:revision:cacheDirectoryURL:)``. Introduced in
    /// InferKit 0.4.0.
    @objc(gemmaBackendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    static func gemmaBackend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                             completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try gemmaBackend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// ``gemmaBackend(repo:revision:cacheDirectoryURL:)`` holding the mixture's routed experts as
    /// `residency` says. Introduced in InferKit 0.4.0.
    @objc(gemmaBackendWithRepo:revision:cacheDirectoryURL:residency:error:)
    static func gemmaBackend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                             residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: try NFKMLXReleaseDownload.directory(
            repo: repo, revision: downloadRevision(repo: repo, revision: revision), cacheDirectoryURL: cacheDirectoryURL,
            required: requiredFiles, optional: optionalFiles, weights: weightFiles), residency: residency)
    }

    /// The asynchronous form of ``gemmaBackend(repo:revision:cacheDirectoryURL:residency:)``.
    /// Introduced in InferKit 0.4.0.
    @objc(gemmaBackendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    static func gemmaBackend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                             residency: NFKMLXResidency,
                             completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try gemmaBackend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                             residency: residency)
        }
    }

    /// The registry name a Gemma backend reports.
    @objc static let gemmaModelName = "gemma4"

    private static var modelName: String { gemmaModelName }

    /// A conversation in Gemma 4's turn format: the release's chat template when `template` is set,
    /// and otherwise the same text built here for plain-text turns.
    ///
    /// @discussion The release's template writes `<bos>`, a `<|turn>system\n…<turn|>\n` turn from a leading
    /// system or developer message, a `<|turn>user\n…<turn|>\n` or `<|turn>model\n…<turn|>\n` turn per
    /// message (a user turn trimmed, a model turn without its thinking channel), and the generation prompt
    /// `<|turn>model\n<|channel>thought\n<channel|>`, which opens the reply with an empty thinking
    /// channel. A non-empty `mediaPrefix` opens the first user turn, where the release's processor places
    /// an image or a clip; messages with no user turn then throw.
    ///
    /// `thinking` is the template's `enable_thinking`, and nil leaves the template's default, off. On, the
    /// template opens a system turn with `<|think|>` and ends the generation prompt at `<|turn>model\n`, so
    /// the reply opens its own thinking channel. The E-series template ends the generation prompt there
    /// with thinking off too; the text built here without a template writes the empty channel, as the
    /// 12B, 26B-A4B, and 31B template does.
    internal static func conversationText(_ messages: [[String: Any]], template: String?,
                                          mediaPrefix: String = "", thinking: Bool? = nil) throws -> String {
        guard !mediaPrefix.isEmpty else {
            return try conversationText(messages, template: template, mediaPrefixes: [:], thinking: thinking)
        }
        guard let index = messages.firstIndex(where: { $0["role"] as? String == "user" }) else {
            throw NFKMLXError.unsupportedConfiguration("the messages carry no user turn to place the media in")
        }
        return try conversationText(messages, template: template, mediaPrefixes: [index: mediaPrefix], thinking: thinking)
    }

    /// Whether a request's reasoning effort turns Gemma 4's thinking on, or nil where it names none.
    ///
    /// @discussion The release has one switch, the `<|think|>` marker that opens the system turn.
    /// `NFKReasoningEffortLight` and `none` leave it off, as the language backend reads them, and every other
    /// level turns it on.
    static func thinking(for request: NFKInferenceRequest) throws -> Bool? {
        guard let effort = request.parameter(forKey: NFKParameterReasoningEffort) else { return nil }
        guard let level = effort as? String, !level.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration(
                "NFKParameterReasoningEffort is a level name: light, moderate, or deep")
        }
        return level != NFKReasoningEffortLight && level != "none"
    }

    /// The bindings `template` reads for `thinking`. A template without the switch refuses thinking on,
    /// which it would render as thinking off.
    static func thinkingVariables(_ thinking: Bool?, template: String) throws -> [String: Any] {
        guard let thinking else { return [:] }
        guard !thinking || template.contains("enable_thinking") else {
            throw NFKMLXError.unsupportedConfiguration("the release's chat template reads no thinking switch")
        }
        return ["enable_thinking": thinking]
    }

    /// ``conversationText(_:template:mediaPrefix:)`` with media per message: `mediaPrefixes[index]` opens the
    /// user turn at `index` and `mediaSuffixes[index]` closes it, as the release's template writes a content
    /// part before or after the text; media for a message of another role throw.
    ///
    /// A request that offers tools or carries a tool exchange (`tools`) renders through the release's template,
    /// which writes the declarations into the system turn and the exchange in Gemma 4's tool syntax; its
    /// messages are prepared as ``NFKMLXToolCalling/templateMessages(_:format:source:)`` prepares them, after
    /// the media are placed. Without a template such a request throws.
    internal static func conversationText(_ messages: [[String: Any]], template: String?,
                                          mediaPrefixes: [Int: String],
                                          mediaSuffixes: [Int: String] = [:], thinking: Bool? = nil,
                                          tools: NFKGemmaToolRendering? = nil) throws -> String {
        var messages = try NFKMLXMessageContent.flattened(messages)
        for index in Set(mediaPrefixes.keys).union(mediaSuffixes.keys) {
            let prefix = mediaPrefixes[index] ?? "", suffix = mediaSuffixes[index] ?? ""
            if prefix.isEmpty && suffix.isEmpty {
                continue
            }
            guard messages.indices.contains(index), messages[index]["role"] as? String == "user" else {
                throw NFKMLXError.unsupportedConfiguration("media belong to a user turn")
            }
            let content = ((messages[index]["content"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            messages[index]["content"] = prefix + content + suffix
        }
        if let tools {
            guard let template else {
                throw NFKMLXError.unsupportedConfiguration("tools reach Gemma 4 through the release's chat template")
            }
            return try NFKMLXChatTemplateRenderer.render(
                template, messages: NFKMLXToolCalling.templateMessages(messages, format: tools.format, source: tools.source),
                bosToken: "<bos>", eosToken: "<eos>", tools: tools.declarations,
                variables: try thinkingVariables(thinking, template: template))
        }
        if let template {
            return try NFKMLXChatTemplateRenderer.render(template, messages: messages, bosToken: "<bos>", eosToken: "<eos>",
                                                         variables: try thinkingVariables(thinking, template: template))
        }
        let thinks = thinking == true
        var text = "<bos>"
        let leadingRole = messages.first?["role"] as? String
        let opensWithSystem = leadingRole == "system" || leadingRole == "developer"
        if thinks || opensWithSystem {
            text += "<|turn>system\n" + (thinks ? "<|think|>\n" : "")
            if opensWithSystem {
                text += turnContent(messages.removeFirst(), ofModel: false)
            }
            text += "<turn|>\n"
        }
        for message in messages where message["role"] as? String != "tool" {
            let role = message["role"] as? String ?? "user"
            let turn = role == "assistant" ? "model" : role
            text += "<|turn>\(turn)\n" + turnContent(message, ofModel: turn == "model") + "<turn|>\n"
        }
        return text + "<|turn>model\n" + (thinks ? "" : "<|channel>thought\n<channel|>")
    }

    /// A message's text as the template writes it: trimmed, and for a model turn without the
    /// `<|channel>…<channel|>` thinking it carried.
    private static func turnContent(_ message: [String: Any], ofModel: Bool) -> String {
        var content = (message["content"] as? String) ?? ""
        if ofModel {
            content = content.components(separatedBy: "<channel|>").map { part in
                part.range(of: "<|channel>").map { String(part[..<$0.lowerBound]) } ?? part
            }.joined()
        }
        return content.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Whether a config describes the unified decoder rather than the E-series or the mixture.
    static func isUnified(_ configURL: URL) throws -> Bool {
        let data = try Data(contentsOf: configURL)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        let text = (json["text_config"] as? [String: Any]) ?? json
        let kind = (text["model_type"] as? String) ?? (json["model_type"] as? String) ?? ""
        return kind.hasPrefix("gemma4_unified")
    }
}
