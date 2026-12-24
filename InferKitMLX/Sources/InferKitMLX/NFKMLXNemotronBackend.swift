//
//  NFKMLXNemotronBackend.swift
//  InferKitMLX
//
//  A text-generation backend for the Nemotron-H decoder (Nemotron Nano 2). The decoder is hybrid: its
//  Mamba-2 layers carry a recurrent state and its attention layers keys and values, and generation runs
//  through both: the prompt fills them, and each new token then runs alone; a conversation's cache is kept
//  between requests. A drafted run re-runs the growing sequence each round.
//
//  The tokenizer is Nemotron's byte-level BPE, read from the release's `tokenizer.json` through the
//  shared release-tokenizer reader. Its post-processor writes `<s>` before a sequence, so a raw prompt
//  follows that marker, as the release's own tokenizer call returns it. A message list renders through
//  the release's chat template, which writes no begin marker. Generation stops at the end-of-sequence
//  marker and at every id the generation config lists.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXRandom

/// Holds the decoder's forward and the tokenizer across the async job boundary. `MLXArray` and the
/// tokenizer are not `Sendable`, so the crossing is made explicit, as the other language backends do.
final class NFKNemotronBackendHolder: @unchecked Sendable {
    let logits: (MLXArray) -> MLXArray
    let tokenizer: NFKTokenizer
    let draft: ((MLXArray) -> MLXArray)?
    /// Generation through the decoder's cache; nil for a decoder built without one.
    let cached: NFKRecurrentCachedGeneration?
    init(logits: @escaping (MLXArray) -> MLXArray, tokenizer: NFKTokenizer, draft: ((MLXArray) -> MLXArray)? = nil,
         cached: NFKRecurrentCachedGeneration? = nil) {
        self.logits = logits
        self.tokenizer = tokenizer
        self.draft = draft
        self.cached = cached
    }
}

/// A text-generation backend over a Nemotron-H decoder.
///
/// @discussion A lone `NFKInputPrompt` is the text as written, with no chat turn around it.
@objc(NFKMLXNemotronBackend)
public final class NFKMLXNemotronBackend: NSObject, NFKInferenceBackend {
    private let holder: NFKNemotronBackendHolder
    private let identifier: String
    /// What ends a run: the end-of-sequence id and every id the generation config lists.
    private let stopTokens: Set<Int>
    /// The release's chat template, which a message list renders through.
    private let chatTemplate: String?
    /// The release's begin and end markers, which its chat template reads as `bos_token` and `eos_token`.
    private let chatMarkers: NFKMLXChatMarkers
    private let describedModules: [Module]
    private let releaseDirectoryURL: URL?
    /// The sampling the release's generation config sets: step 3 of ``NFKMLXGenerationOptions``' sampling order.
    private let releaseSampling: NFKMLXReleaseSampling?
    private let modelInfoCache = NFKMLXModelInfoCache()
    private let layerStream: NFKMLXLayerStream?
    /// One cached generation at a time: a run moves a conversation's cache through the shared decoder.
    private let generationLock = NSLock()
    /// The conversations' caches, read and written under `generationLock`.
    private let conversations = NFKMLXConversationKeeper<NFKMLXRecurrentConversation>(byteBudget: 0)

    /// How many decoder blocks the model leaves in the release, read in their turn on every pass; 0
    /// where every block is held. Introduced in InferKit 0.4.0.
    @objc public var streamedLayerCount: Int { layerStream?.layers.count ?? 0 }

    /// The bytes each pass reads from the release for the streamed blocks; 0 where every block is held.
    /// Introduced in InferKit 0.4.0.
    @objc public var streamedBytesPerPass: Int { layerStream?.bytesPerPass ?? 0 }

    /// Whether generation drafts with a smaller Nemotron-H release of the same vocabulary
    /// (``NFKMLXNemotronH/backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)``).
    /// Introduced in InferKit 0.4.0.
    @objc public var hasDraftModel: Bool { holder.draft != nil }

    /// The rounds, proposals, and kept proposals of the last drafted generation. Introduced in InferKit 0.4.0.
    public private(set) var lastSpeculativeReport = NFKMLXSpeculativeReport()

    init(logits: @escaping (MLXArray) -> MLXArray, tokenizer: NFKTokenizer, identifier: String,
         modules: [Module] = [], releaseDirectoryURL: URL? = nil, layerStream: NFKMLXLayerStream? = nil,
         draft: ((MLXArray) -> MLXArray)? = nil, cached: NFKRecurrentCachedGeneration? = nil) {
        self.holder = NFKNemotronBackendHolder(logits: logits, tokenizer: tokenizer, draft: draft, cached: cached)
        self.identifier = identifier
        self.layerStream = layerStream
        self.describedModules = modules
        self.releaseDirectoryURL = releaseDirectoryURL
        releaseSampling = NFKMLXReleaseSampling(directoryURL: releaseDirectoryURL)
        let endOfSequence: Set<Int> = tokenizer.eosTokenId >= 0 ? [tokenizer.eosTokenId] : []
        stopTokens = endOfSequence.union(NFKMLXToolCalling.generationConfigStops(directoryURL: releaseDirectoryURL))
        chatTemplate = releaseDirectoryURL.flatMap(NFKMLXLanguage.chatTemplate(inDirectory:))
        chatMarkers = NFKMLXChatMarkers(directoryURL: releaseDirectoryURL)
        super.init()
    }

    public var isReady: Bool { true }
    public var backendIdentifier: String { identifier }

    /// The positions the release's configuration states, which bound a prompt and its reply.
    private var contextLength: Int? { modelInfo[NFKModelInfoContextLength] as? Int }

    /// The decoder's parameter count, weight bytes, precision, and quantization, with the bytes its
    /// release directory occupies on disk, the `model_type` and `max_position_embeddings` its
    /// `config.json` states, and the residency, `streamed` for a decoder that streams its blocks
    /// (`NFKModelInfo*` keys). Introduced in InferKit 0.4.0.
    @objc public var modelInfo: [String: Any] {
        modelInfoCache.value {
            var info = NFKMLXModelDescription.info(of: describedModules, releaseDirectoryURL: releaseDirectoryURL)
            info[NFKModelInfoResidency] = layerStream != nil ? NFKModelResidencyStreamed : NFKModelResidencyResident
            return info
        }
    }

    /// The request parameters the backend reads, with `NFKMLXGenerationParameterKey.draftTokens` where
    /// a draft model proposes tokens. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> {
        var keys: Set<String> = [NFKParameterTemperature, NFKParameterTopP, NFKParameterTopK, NFKParameterMaxTokens,
                                 NFKParameterSeed, NFKParameterRepetitionPenalty, NFKParameterStopSequences, NFKParameterTools,
                                 NFKMLXGenerationParameterKey.toolCallFormat]
        if hasDraftModel {
            keys.insert(NFKMLXGenerationParameterKey.draftTokens)
        }
        if !adapterStrengths.isEmpty {
            keys.insert(NFKParameterAdapterStrengths)
        }
        if holder.cached != nil {
            keys.insert(NFKParameterConversationKey)
            keys.insert(NFKMLXGenerationParameterKey.reusesPromptCache)
        }
        return keys
    }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { [NFKInputPrompt, NFKInputMessages] }

    /// The result keys the backend writes: the reply, the tool calls and the assistant turn, the
    /// reasoning a templated chat shows, and the usage. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> {
        NFKMLXToolCalling.outputKeys.union([NFKOutputReasoning, NFKOutputUsage, NFKOutputFinishReason])
    }

    /// The strengths the held adapters were loaded at, in load order; empty for a model that holds none.
    var adapterStrengths: [Float] = []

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
        var draftTokens = hasDraftModel ? NFKMLXGenerationOptions().draftTokens : 0
        if hasDraftModel, let value = request.parameter(forKey: NFKMLXGenerationParameterKey.draftTokens) as? NSNumber {
            draftTokens = value.intValue
        }

        let (promptTokens, format, reasoningFormat) = try prompt(for: request)
        try sampling.readRepetitionPenalty(request, prompt: promptTokens)
        let decode: ([Int]) -> String = { [holder] in holder.tokenizer.decode($0.map { NSNumber(value: $0) }) }
        let opensChain = NFKMLXPartialReply.opensChain(promptTokens, format: reasoningFormat, decode: decode)
        let callMarkers = NFKMLXToolCalling.callMarkers(for: request, format: format)
        let stopSequences = try NFKMLXStopSequences(request: request, format: reasoningFormat, opensChain: opensChain,
                                                    callMarkers: callMarkers)
        let (produced, limit, cachedTokens) = try generate(promptTokens, sampling: sampling, maxTokens: maximumTokens,
                                                           seed: seed, stops: stopTokens, draftTokens: draftTokens,
                                                           request: request) { limit in
            NFKMLXLanguageBackend.tokenObserver(job, prompt: promptTokens, limit: limit, format: reasoningFormat,
                                                callMarkers: callMarkers, stops: stopSequences, decode: decode)
        }
        let (reply, stopped) = NFKMLXStopSequences.cut(decode(produced), at: stopSequences)
        let (reasoning, answer, reasoningTokens) = NFKMLXUsage.split(reply, format: reasoningFormat,
                                                                     opensChain: opensChain, produced: produced, decode: decode)
        var outputs = NFKMLXToolCalling.outputs(answer: answer, reasoning: reasoning, request: request, format: format,
                                                source: identifier)
        if !reasoning.isEmpty {
            outputs[NFKOutputReasoning] = reasoning
        }
        outputs[NFKOutputFinishReason] = NFKMLXContextRoom.finishReason(produced: produced.count, limit: limit, outputs: outputs,
                                                                        stopped: stopped)
        outputs[NFKOutputUsage] = NFKMLXUsage.outputs(inputTokens: promptTokens.count, cachedTokens: cachedTokens,
                                                      outputTokens: produced.count, reasoningTokens: reasoningTokens)
        return NFKInferenceResult(outputs: outputs)
    }

    /// The input tokens a run of the request costs: its prompt rendered or joined, and tokenized as a
    /// run tokenizes it. Runs no model. Introduced in InferKit 0.4.0.
    @objc(tokenCountForRequest:error:)
    public func tokenCount(for request: NFKInferenceRequest) throws -> NSNumber {
        NSNumber(value: try prompt(for: request).tokens.count)
    }

    /// A run's prompt as token ids, the syntax its calls are read in, and the markers its reasoning is
    /// split at.
    ///
    /// @discussion
    /// - A raw prompt → its ids after the begin marker the release's tokenizer writes before a sequence
    ///   (``NFKMLXLanguage/plainPromptTokens(_:tokenizer:)``).
    /// - A message list on a release with a chat template → the template's rendering, with the
    ///   request's tools. Both releases ship one, and it opens the assistant turn with `<think>`, so
    ///   the chain is split out of the reply.
    /// - A message list on a release without one → the contents joined, read as a raw prompt.
    ///
    /// A reasoning effort is refused, since the template reads none: it switches thinking on `/think`
    /// and `/no_think` in a message's text.
    func prompt(for request: NFKInferenceRequest) throws
        -> (tokens: [Int], format: NFKMLXToolCallFormat?, reasoning: NFKMLXReasoningFormat?) {
        try NFKMLXUsage.refuseReasoningEffort(in: request, model: identifier)
        if request.messages == nil, let prompt = request.prompt {
            return (NFKMLXLanguage.plainPromptTokens(prompt, tokenizer: holder.tokenizer), nil, nil)
        }
        guard let original = try NFKMLXMessageContent.messages(of: request) else { throw NFKMLXError.unsupportedInput }
        guard let chatTemplate else {
            let joined = original.compactMap { $0["content"] as? String }.joined(separator: "\n\n")
            return (NFKMLXLanguage.plainPromptTokens(joined, tokenizer: holder.tokenizer), nil, nil)
        }
        let format = try NFKMLXToolCalling.format(for: request, template: chatTemplate)
        let messages = NFKMLXToolCalling.templateMessages(original, format: format, source: identifier)
        let text = try NFKMLXChatTemplateRenderer.render(chatTemplate, messages: messages,
                                                         bosToken: chatMarkers.bosToken, eosToken: chatMarkers.eosToken,
                                                         tools: NFKMLXToolCalling.templateTools(for: request))
        return (holder.tokenizer.encode(text).map(\.intValue), format,
                NFKMLXReasoningFormat.detected(inChatTemplate: chatTemplate))
    }

    /// Generation. With a draft and `draftTokens` above 0, each round of proposals re-runs the growing
    /// sequence (``NFKMLXPrefillDrafting``). Otherwise a cached decoder continues the conversation the request
    /// names or its prompt continues and runs each new token alone (``NFKMLXRecurrentGeneration``), and a
    /// decoder without a cache runs the whole growing sequence each step. Answers the tokens produced, the
    /// limit, and how many of the prompt's tokens a kept cache already held.
    private func generate(_ promptTokens: [Int], sampling: NFKMLXStepSampling, maxTokens: Int?, seed: UInt64?,
                          stops: Set<Int>, draftTokens: Int, request: NFKInferenceRequest,
                          onToken makeOnToken: (Int) -> ((Int) -> Bool)?)
        throws -> (tokens: [Int], limit: Int, cached: Int) {
        var tokens = promptTokens
        var produced = [Int]()
        let limit = try NFKMLXContextRoom.bounded(maxTokens, promptTokens: promptTokens.count,
                                                  contextLength: contextLength, source: identifier)
        let onToken = makeOnToken(limit)
        try NFKMLXRunScope.verify()
        if let draft = holder.draft, draftTokens > 0 {
            var report = NFKMLXSpeculativeReport()
            defer { lastSpeculativeReport = report }
            return (try NFKMLXPrefillDrafting.generate(prompt: promptTokens, draft: draft, target: holder.logits,
                                                       verify: verifyStream, proposals: draftTokens, sampling: sampling,
                                                       limit: max(limit, 0), seed: seed, stops: stops, report: &report,
                                                       onToken: onToken),
                    limit, 0)
        }
        if let cached = holder.cached {
            guard limit > 0 else { return ([], limit, 0) }
            generationLock.lock(); defer { generationLock.unlock() }
            try NFKMLXRunScope.verify()
            conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
            let (produced, start) = try NFKMLXRecurrentGeneration.run(
                promptTokens, turnStart: nil, cached: cached, conversations: conversations, request: request,
                sampling: sampling, limit: limit, seed: seed, stops: stops,
                afforded: { NFKMLXConversationBudget.afforded(info: modelInfo, runBytes: conversationBytes(cached)) },
                spills: adapterStrengths.isEmpty, verify: verifyStream, onToken: onToken)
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

    /// The bytes one run's cache takes: the attention layers' keys and values at the context length, and the
    /// Mamba layers' state for the live cache and the kept snapshots.
    private func conversationBytes(_ cached: NFKRecurrentCachedGeneration) -> Int {
        guard let net = describedModules.first as? NFKMLXNemotronHNet else { return 0 }
        let c = net.config
        return NFKMLXRecurrentGeneration.bytes(positions: contextLength ?? 0, attentionLayers: cached.attentionLayers.count,
                                               keyValueHeads: c.keyValueHeadCount, headDimensions: c.headDimensions,
                                               mamba: c.mambaConfiguration,
                                               mambaLayers: cached.mambaLayers.filter { $0 }.count,
                                               elementBytes: net.lmHead.weight.dtype.size)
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


    /// Throws a streamed block's failed read and clears it, so the next request reads the release again.
    private func verifyStream() throws {
        if let failure = layerStream?.readFailure {
            layerStream?.clearFailure()
            throw failure
        }
    }
}

/// Building a text-generation backend from a Nemotron-H release directory.
public extension NFKMLXNemotronH {
    /// Generation through the decoder's cache: the Mamba layers' recurrent state and the attention layers' keys
    /// and values.
    internal static func cachedGeneration(_ net: NFKMLXNemotronHNet) -> NFKRecurrentCachedGeneration {
        let kinds = net.config.layerTypes
        return NFKRecurrentCachedGeneration(mambaLayers: kinds.map { $0 == .mamba },
                                            attentionLayers: kinds.indices.filter { kinds[$0] == .attention },
                                            attentionHeads: net.config.headCount) { tokens, cache in
            net.lastLogits(tokens, cache: cache)
        }
    }

    /// Builds a text-generation backend from a released Nemotron Nano 2 directory, reading its
    /// `config.json`, weights, and `tokenizer.json`. Run inference off the render thread; the prompt fills the
    /// decoder's cache, and each new token runs alone.
    static func backend(directoryURL: URL,
                        precision: NFKMLXWeightPrecision = .checkpoint) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: precision, residency: .automatic)
    }

    /// ``backend(directoryURL:precision:)`` holding the decoder as `residency` says. Under
    /// ``NFKMLXResidency/automatic`` a release that fits the working set loads whole, and one that does
    /// not, such as the 9B at float32 on a 32 GB machine, holds the first blocks that fit and reads the
    /// others from the release on every pass (``NFKMLXNemotronBackend/streamedLayerCount``);
    /// ``NFKMLXResidency/streamed`` streams wherever the decoder does not fit whole. A failed read fails
    /// the request, and the next request reads every block again. Introduced in InferKit 0.4.0.
    static func backend(directoryURL: URL, precision: NFKMLXWeightPrecision,
                        residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: precision, residency: residency,
                    budget: NFKMLXResidencyBudget.current())
    }

    /// Builds a text-generation backend from a Nemotron-H release with a smaller Nemotron-H release of the
    /// same vocabulary drafting for it: Nemotron Nano 9B v2 drafted by Nemotron 3 Nano 4B, for instance.
    ///
    /// @discussion A plain run decodes through the decoder's cache, one pass of the release per token. With
    /// a draft, a round re-runs the growing sequence: one pass of the draft per proposal and one pass of the
    /// release over every proposal (`NFKMLXGenerationParameterKey.draftTokens` a round, 4 by default, 0 to decode without it).
    /// At temperature 0 the reply is the release's greedy reply. The draft loads at its release's own
    /// precision and is quantized to `draftBits` (4 by default; nil keeps it at `precision`), its embeddings
    /// included, since a draft's precision moves how many proposals are kept and never the reply. The
    /// release is held as `residency` plans it against what the draft leaves of the working set.
    /// Introduced in InferKit 0.4.0.
    static func backend(directoryURL: URL, draftDirectoryURL: URL, precision: NFKMLXWeightPrecision = .checkpoint,
                        residency: NFKMLXResidency = .automatic, draftBits: Int? = 4) throws -> NFKMLXNemotronBackend {
        try backend(directoryURL: directoryURL, precision: precision, residency: residency,
                    budget: NFKMLXResidencyBudget.current(), draftDirectoryURL: draftDirectoryURL, draftBits: draftBits)
    }

    /// The Objective-C entry for a release with a smaller release drafting for it, the draft at 4 bits; see
    /// ``backend(directoryURL:draftDirectoryURL:precision:residency:draftBits:)``. Introduced in InferKit 0.4.0.
    @objc(nemotronBackendWithDirectoryURL:draftDirectoryURL:precision:residency:error:)
    static func nemotronBackend(directoryURL: URL, draftDirectoryURL: URL, precision: NFKMLXWeightPrecision,
                                residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, draftDirectoryURL: draftDirectoryURL, precision: precision,
                    residency: residency)
    }

    internal static func backend(directoryURL: URL, precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                                 budget: Int, identifier: String = nemotronModelName, draftDirectoryURL: URL? = nil,
                                 draftBits: Int? = 4, adapters: [(url: URL, strength: Float)] = []) throws -> NFKMLXNemotronBackend {
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: directoryURL) else {
            throw NFKMLXError.unsupportedConfiguration("the Nemotron release has no readable tokenizer")
        }
        let configuration = try configuration(fromDirectory: directoryURL)
        var draft: NFKMLXNemotronHNet?
        if let draftDirectoryURL {
            let draftNet = makeNet(try self.configuration(fromDirectory: draftDirectoryURL))
            guard draftNet.config.vocabularySize == configuration.vocabularySize else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the draft's vocabulary has \(draftNet.config.vocabularySize) entries where the model's has "
                    + "\(configuration.vocabularySize); a draft must share the model's vocabulary")
            }
            try loadWeights(into: draftNet, fromDirectory: draftDirectoryURL, precision: draftBits == nil ? precision : .checkpoint)
            if let draftBits {
                try NFKMLXQuantization.quantize(module: draftNet, bits: draftBits, includeEmbeddings: true)
                // The weights the quantized ones replace go before the release is planned, which they would
                // otherwise crowd.
                eval(draftNet)
                NFKMLXGPU.clearCache()
            }
            draft = draftNet
        }
        let draftBytes = draft.map { NFKMLXLanguage.heldBytes(of: $0) } ?? 0
        let net = makeNet(configuration)
        try loadWeights(into: net, fromDirectory: directoryURL, precision: precision, residency: residency,
                        budget: budget > 0 ? Swift.max(budget - draftBytes, 1) : 0, reserving: draftBytes)
        let backend = NFKMLXNemotronBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: identifier,
                                            modules: [net], releaseDirectoryURL: directoryURL, layerStream: net.layerStream,
                                            draft: draft.map { draft in { draft($0) } }, cached: cachedGeneration(net))
        backend.adapterStrengths = try holdAdapters(adapters, in: net)
        return backend
    }

    /// Holds released LoRA adapters beside `net`'s layers, unmerged, and returns their strengths in load order
    /// (`NFKMLXDecoderAdapters`: PEFT's and mlx-lm's layouts, each with its `adapter_config.json`). transformers
    /// names the stack `backbone.`, which the port names `model.`.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a decoder that streams layers, and
    ///   `NFKMLXError.loRANotApplicable` for an adapter the decoder cannot hold, before any layer changes.
    internal static func holdAdapters(_ adapters: [(url: URL, strength: Float)], in net: NFKMLXNemotronHNet) throws -> [Float] {
        guard !adapters.isEmpty else { return [] }
        guard net.layerStream == nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(nemotronModelName) holds adapters beside layers held in memory; load it with a residency that holds every layer")
        }
        return try NFKMLXDecoderAdapters.hold(adapters, in: net) { path in
            path.hasPrefix("backbone.") ? "model." + path.dropFirst("backbone.".count) : path
        }
    }

    /// The Objective-C entry: builds a Nemotron Nano 2 text-generation backend from a release directory.
    @objc(nemotronBackendWithDirectoryURL:error:)
    static func nemotronBackend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL)
    }

    /// The Objective-C entry for ``backend(directoryURL:precision:residency:)``. Introduced in InferKit 0.4.0.
    @objc(nemotronBackendWithDirectoryURL:precision:residency:error:)
    static func nemotronBackend(directoryURL: URL, precision: NFKMLXWeightPrecision,
                                residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: precision, residency: residency)
    }

    internal static let requiredFiles = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    internal static let optionalFiles = ["vocab.json", "merges.txt", "added_tokens.json", "chat_template.jinja",
                                         "generation_config.json"]
    internal static let weightFiles = ["model.safetensors.index.json", "model.safetensors"]

    /// Downloads a Nemotron Nano 2 release and builds its text-generation backend.
    ///
    /// @discussion The download fetches `config.json`, `tokenizer.json`, `tokenizer_config.json`,
    /// whichever of `vocab.json`, `merges.txt`, `added_tokens.json`, `chat_template.jinja`, and
    /// `generation_config.json` the repo serves, and the weights: every shard the release's
    /// `model.safetensors.index.json` names, or its single `model.safetensors`, into the hub cache under
    /// `cacheDirectoryURL`, or the default cache when nil. A cached file is not fetched again. The call
    /// blocks on the network; call it off the render thread. It serves `nvidia/NVIDIA-Nemotron-Nano-9B-v2`
    /// and `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, neither of them gated. Introduced in InferKit 0.4.0.
    @objc(nemotronBackendWithRepo:revision:cacheDirectoryURL:error:)
    static func nemotronBackend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try backend(directoryURL: try NFKMLXReleaseDownload.directory(
                        repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                        required: requiredFiles, optional: optionalFiles, weights: weightFiles),
                    precision: .checkpoint, residency: .automatic, budget: NFKMLXResidencyBudget.current(),
                    identifier: repo == nemotron3NanoRepository ? nemotron3NanoModelName : nemotronModelName)
    }

    /// The asynchronous form of ``nemotronBackend(repo:revision:cacheDirectoryURL:)``. Introduced in
    /// InferKit 0.4.0.
    @objc(nemotronBackendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    static func nemotronBackend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                                completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try nemotronBackend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Registers `nemotron-nano-2` with `NFKMLXModelRegistry`; the registry's URL is the release directory.
    @objc static func register() {
        NFKMLXModelRegistry.register(name: nemotronModelName) { url in
            guard let url else {
                throw NFKMLXError.unsupportedConfiguration("nemotron-nano-2 builds from a release directory, not without weights")
            }
            return try nemotronBackend(directoryURL: url)
        }
    }

    /// The registry name a Nemotron Nano 2 backend reports.
    @objc static let nemotronModelName = "nemotron-nano-2"

    /// The registry name of Nemotron 3 Nano 4B, a smaller Nemotron-H release of Nemotron Nano 2's vocabulary
    /// that drafts for it. Introduced in InferKit 0.4.0.
    @objc static let nemotron3NanoModelName = "nemotron-3-nano-4b"

    /// The repository Nemotron 3 Nano 4B is released in.
    static let nemotron3NanoRepository = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
}
