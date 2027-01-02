//
//  NFKMLXGemma3Backend.swift
//  InferKitMLX
//
//  A Gemma 3 release as an InferKit backend: text in, text out, and in a multimodal release an image
//  beside the text. The decoder generates through a hybrid key-value cache (one unbounded for the full
//  layers, one bounded to the window for the sliding ones), so a step costs one token's work rather
//  than the whole sequence's.
//
//  Introduced in InferKit 0.3.1.
//

import Foundation
import CoreGraphics
import InferKit
import MLX
import MLXNN

/// Holds the model across the async job boundary. `MLXArray` and the modules are not `Sendable`; the
/// backend runs generation on a background task, so the model is carried through an unchecked holder,
/// as the core language backend does.
final class NFKGemma3Holder: @unchecked Sendable {
    let model: NFKMLXGemma3Model
    init(_ model: NFKMLXGemma3Model) { self.model = model }
}

/// A cancellation flag a job's handler sets and the generation loop reads between tokens.
final class NFKGemma3CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    var isCancelled: Bool { lock.lock(); defer { lock.unlock() }; return cancelled }
    func cancel() { lock.lock(); cancelled = true; lock.unlock() }
}

/// Text generation, and image understanding, over a Gemma 3 release.
///
/// A lone `NFKInputPrompt` is the text as written, with no chat turn around it.
/// The backend encodes that text after `<bos>`, or reads `NFKInputMessages` (rendered through
/// the release's own chat template), plus, in a multimodal release, images under `NFKInputImage` and
/// `NFKInputImages` (each a `CGImage`, `CVPixelBuffer`, or `MTLTexture`). Each image's 256 soft tokens go where
/// the text spells `<start_of_image>`, or before the text of the turn it belongs to: the turn a message's
/// `NFKMessageMetadataKey` `imageCount` names, else the last user turn. `NFKMLXGenerationParameterKey.panAndScan`
/// adds each elongated image's crops. Returns `NFKOutputText`. `NFKParameterTemperature`, `NFKParameterTopP`,
/// `NFKParameterTopK`, `NFKParameterMaxTokens`, and `NFKParameterSeed` override the defaults; the output can be
/// held to JSON, a JSON Schema, or a list of choices; the cache can be quantized; the prefill can run in chunks;
/// and a request can name its own chat template. Tools under `NFKParameterTools` render through the release's
/// template where it renders tools (FunctionGemma), else through InferKit's Gemma 3 tool template, and the calls
/// come back under `NFKOutputToolCalls`. The loop keys run the stack at a looped depth. A submitted job reports
/// each token through `partialResult` and honors cancellation between tokens. A request continues the
/// conversation its `NFKParameterConversationKey` names, or, naming none, the kept conversation its prompt
/// continues furthest, and prefills only what its prompt adds. Each image's positions are kept under a digest of
/// its pixels, so a follow-up about the same images does not run the vision tower again, and one with another
/// image continues nothing past that image's first position.
@objc(NFKMLXGemma3Backend)
public final class NFKMLXGemma3Backend: NSObject, NFKInferenceBackend {
    private let holder: NFKGemma3Holder
    private let identifier: String
    /// Generation is serialized: two runs through one set of networks would interleave their work.
    private let generationLock = NSLock()
    /// The named conversations' caches, read and written under `generationLock`.
    private let conversations = NFKMLXConversationKeeper<NFKMLXGemma3PromptCache>(byteBudget: 2 << 30)

    /// The positions the release states, which bound a prompt and its reply, or nil where unknown.
    private let contextLength: Int?
    /// The sampling the release's generation config sets: step 3 of ``NFKMLXGenerationOptions``' sampling order.
    private let releaseSampling: NFKMLXReleaseSampling?
    /// The strengths the held adapters were loaded at, in load order; empty for a model that holds none.
    private let adapterStrengths: [Float]

    init(model: NFKMLXGemma3Model, identifier: String, contextLength: Int? = nil, releaseSampling: NFKMLXReleaseSampling? = nil,
         adapterStrengths: [Float] = []) {
        holder = NFKGemma3Holder(model)
        self.identifier = identifier
        self.contextLength = contextLength
        self.releaseSampling = releaseSampling
        self.adapterStrengths = adapterStrengths
        super.init()
    }

    public var isReady: Bool { true }
    public var backendIdentifier: String { identifier }

    /// How many decoder layers a streamed load leaves in the release and reads on every pass; 0 where
    /// every layer is held. Introduced in InferKit 0.4.0.
    @objc public var streamedLayerCount: Int { holder.model.decoder.layerStream?.layers.count ?? 0 }

    /// The bytes each pass reads from the release for its streamed layers; 0 where every layer is held.
    /// Introduced in InferKit 0.4.0.
    @objc public var streamedBytesPerPass: Int { holder.model.decoder.layerStream?.bytesPerPass ?? 0 }

    /// Whether generation drafts with a smaller release (`NFKMLXGemma3Model.useDraft(_:)`).
    /// Introduced in InferKit 0.4.0.
    @objc public var hasDraftModel: Bool { holder.model.draft != nil }

    private let modelInfoCache = NFKMLXModelInfoCache()

    /// The decoder's and, where the release carries them, the vision tower's and projector's parameter
    /// count, weight bytes, precision, and quantization, and the residency: `streamed` where the decoder
    /// streams layers, else `resident` (`NFKModelInfo*` keys). Introduced in InferKit 0.4.0.
    @objc public var modelInfo: [String: Any] {
        modelInfoCache.value {
            let model = holder.model
            let modules: [Module?] = [model.decoder, model.vision, model.projector]
            var info = NFKMLXModelDescription.info(of: modules.compactMap { $0 })
            info[NFKModelInfoResidency] = streamedLayerCount > 0 ? NFKModelResidencyStreamed : NFKModelResidencyResident
            return info
        }
    }

    /// The request parameters the backend reads: sampling, the output constraints, the cache and prefill
    /// settings, a chat template, tools and their call format, the loop keys, the draft's proposals, pan and scan
    /// where the release reads images, and `NFKParameterAdapterStrengths` where the model holds adapters.
    /// Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> {
        var keys = Self.parameterKeys(readsImages: holder.model.acceptsImages)
        if !adapterStrengths.isEmpty {
            keys.insert(NFKParameterAdapterStrengths)
        }
        return keys
    }

    /// The parameters a Gemma 3 backend reads, with pan and scan where the release reads images.
    static func parameterKeys(readsImages: Bool) -> Set<String> {
        readsImages ? sharedParameterKeys.union([NFKMLXGenerationParameterKey.panAndScan]) : sharedParameterKeys
    }

    /// The inputs a Gemma 3 backend reads, with the images where the release reads them.
    static func inputKeys(readsImages: Bool) -> Set<String> {
        readsImages ? [NFKInputPrompt, NFKInputMessages, NFKInputImage, NFKInputImages] : [NFKInputPrompt, NFKInputMessages]
    }

    /// The parameters every Gemma 3 backend reads.
    private static let sharedParameterKeys: Set<String> = Set([
        NFKMLXGenerationParameterKey.draftTokens, NFKParameterTemperature, NFKParameterTopP, NFKParameterTopK, NFKParameterMaxTokens, NFKParameterSeed,
        NFKParameterRepetitionPenalty, NFKParameterStopSequences,
        NFKParameterConversationKey, NFKParameterJSONSchema, NFKParameterOutputFormat, NFKParameterChoices,
        NFKParameterTools, NFKModelLoadOptionContextLength, NFKModelLoadOptionCacheBits, NFKModelLoadOptionCacheGroupSize,
        NFKMLXGenerationParameterKey.contextWindow, NFKMLXGenerationParameterKey.cacheQuantizationBits,
        NFKMLXGenerationParameterKey.cacheQuantizationGroupSize, NFKMLXGenerationParameterKey.cacheQuantizationPerChannelKeys,
        NFKMLXGenerationParameterKey.prefillChunkSize, NFKMLXGenerationParameterKey.chatTemplate,
        NFKMLXGenerationParameterKey.reusesPromptCache, NFKMLXGenerationParameterKey.outputFormat,
        NFKMLXGenerationParameterKey.choices, NFKMLXGenerationParameterKey.toolCallFormat,
    ]).union(NFKMLXLoopedDepth.parameterKeys)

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

    /// Drops every conversation's prompt cache. Introduced in InferKit 0.4.0.
    @objc public func resetPromptCache() {
        generationLock.lock(); defer { generationLock.unlock() }
        conversations.states.removeAll()
        conversations.refresh()
    }

    /// The conversation caches as of the last run or change: `conversation_caches`,
    /// `conversation_cache_bytes`, and `conversation_cache_byte_budget`. `NFKInferenceServer` serves it
    /// under the model's "status". It never waits on a run in progress. Introduced in InferKit 0.4.0.
    @objc public var backendStatus: [String: Any] { conversations.status }

    /// Settles the spill directory: none until a caller sets one, since the backend is built without its release.
    private func resolveSpill() {
        conversations.resolveSpill(release: nil, identifier: identifier) { [:] }
    }

    /// The request inputs the backend reads: the images where the release carries a vision tower. Introduced in
    /// InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { Self.inputKeys(readsImages: holder.model.acceptsImages) }

    /// The result keys the backend writes: the reply, the tool calls and the turn to append next, the usage, and
    /// the finish reason. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> {
        NFKMLXToolCalling.outputKeys.union([NFKOutputUsage, NFKOutputFinishReason])
    }

    /// Whether the release carries a vision tower, so a request may attach `NFKInputImage`.
    @objc public var acceptsImages: Bool { holder.model.acceptsImages }

    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try run(request, onToken: nil) }
    }

    /// Runs a request, handing `onToken` the tokens produced so far, the markers the reply's tool calls open
    /// with, and the run's stop sequences. Answering false ends the run.
    private func run(_ request: NFKInferenceRequest, onToken: (([Int], [String], NFKMLXStopSequences?) -> Bool)?) throws -> NFKInferenceResult {
        var options = try generationOptions(for: request)
        let depth = try loopedDepth(for: request)
        let strengths = try NFKMLXAdapterRun.strengths(for: request, loaded: adapterStrengths)
        let model = holder.model
        try options.cacheQuantization?.validate(headDimensions: model.decoder.configuration.headDimensions)
        let prompt = try preparedPrompt(for: request, options: options)
        let ids = prompt.ids
        options.maxTokens = try NFKMLXContextRoom.bounded(options.chosenMaxTokens, promptTokens: ids.count,
                                                          contextLength: contextLength, window: options.contextWindow,
                                                          source: identifier)
        if let stops = prompt.extraStops {
            options.stopTokens = Set([model.tokens.endOfSequence, model.tokens.endOfTurn]).union(stops)
        }
        options.constraint = constraint(for: options)

        let conversation = NFKMLXConversation.name(of: request)
        let reuses = NFKMLXConversation.reuses(request) && options.reusesPromptCache
        let prepared = try model.preparedImages(prompt.images, panAndScan: prompt.panAndScan)
        let key = try model.conversationKey(tokens: ids, digests: prepared.images.map(\.digest))
        generationLock.lock(); defer { generationLock.unlock() }
        let configuration = model.decoder.configuration
        let quantization = options.cacheQuantization
        resolveSpill()
        // A conversation's cache computed at other adapter strengths, another looped depth, or another
        // quantization starts over.
        let (name, kept) = conversations.conversation(
            named: conversation, reuses: reuses, prompt: key,
            signature: NFKMLXGemma3PromptCache.signature(slidingWindow: configuration.slidingWindow, loopedDepth: depth),
            usable: { $0.adapterStrengths == strengths && $0.serves(loopedDepth: depth, quantization: quantization) },
            make: {
                let made = NFKMLXGemma3PromptCache(kinds: configuration.layerTypes, slidingWindow: configuration.slidingWindow,
                                                   loopedDepth: depth, quantization: quantization)
                made.adapterStrengths = strengths
                return made
            },
            read: { url, record in
                try NFKMLXGemma3PromptCache.load(from: url, tokens: record.tokens, kinds: configuration.layerTypes,
                                                 slidingWindow: configuration.slidingWindow, loopedDepth: depth)
            })
        let promptCache = name == nil ? nil : kept
        defer {
            conversations.finish(name, failed: NFKMLXErrorScope.hasFailed, afforded: NFKMLXConversationBudget.afforded(
                info: modelInfo, runBytes: NFKMLXConversationBudget.runBytes(info: modelInfo, positions: options.contextWindow)),
                spills: adapterStrengths.isEmpty && quantization == nil)
        }
        let callMarkers = NFKMLXToolCalling.callMarkers(for: request, format: prompt.toolCallFormat)
        let stops = try NFKMLXStopSequences(request: request, callMarkers: callMarkers)
        var produced = [Int]()
        let proceeds = NFKMLXStopSequences.watching(stops, decode: model.decode) { token in
            produced.append(token)
            return onToken?(produced, callMarkers, stops) ?? true
        }
        // The held adapters read the run's strengths, and the decoder the run's depth, as each pass builds its graph.
        try NFKMLXLoopRun.$depth.withValue(.some(depth)) {
            try NFKMLXAdapterRun.$strengths.withValue(strengths) {
                try model.generate(tokens: ids, images: prepared.images, options: options, promptCache: promptCache) { token in
                    proceeds?(token) ?? true
                }
            }
        }
        let (reply, stopped) = NFKMLXStopSequences.cut(model.decode(produced), at: stops)
        var outputs = NFKMLXToolCalling.outputs(answer: reply, reasoning: "", request: request,
                                                format: prompt.toolCallFormat, source: identifier)
        outputs[NFKOutputUsage] = NFKMLXUsage.outputs(inputTokens: ids.count, cachedTokens: promptCache?.sharedPrefixLength ?? 0,
                                                      outputTokens: produced.count, reasoningTokens: nil)
        outputs[NFKOutputFinishReason] = NFKMLXContextRoom.finishReason(produced: produced.count, limit: options.maxTokens,
                                                                        outputs: outputs, stopped: stopped)
        return NFKInferenceResult(outputs: outputs)
    }

    /// The options a request runs with: the release's sampling, then the request's sampling, every MLX
    /// generation key it carries, and its JSON Schema.
    private func generationOptions(for request: NFKInferenceRequest) throws -> NFKMLXGenerationOptions {
        var options = NFKMLXGenerationOptions()
        if let releaseSampling {
            options.temperature = releaseSampling.temperature
            options.topP = releaseSampling.topP
            options.topK = releaseSampling.topK
        }
        if let value = request.parameter(forKey: NFKParameterTemperature) as? NSNumber {
            options.temperature = value.floatValue
        }
        if let value = try NFKMLXStepSampling.topP(from: request) {
            options.topP = value
        }
        if let value = request.parameter(forKey: NFKParameterTopK) as? NSNumber {
            options.topK = value.intValue
        }
        if let value = try NFKMLXRepetitionPenalty.value(from: request) {
            options.repetitionPenalty = value
        }
        if let value = request.parameter(forKey: NFKParameterMaxTokens) as? NSNumber {
            options.maxTokens = value.intValue
        }
        if let value = request.parameter(forKey: NFKParameterSeed) as? NSNumber {
            options.seed = value.uint64Value
        }
        try NFKMLXLanguageBackend.applyMLXParameters(from: request, to: &options)
        if let schema = request.parameter(forKey: NFKParameterJSONSchema) {
            guard let dictionary = schema as? [String: Any] else {
                throw NFKMLXError.unsupportedConfiguration("NFKParameterJSONSchema is a JSON Schema object")
            }
            options.jsonSchema = try NFKMLXJSONSchema(json: dictionary)
        }
        return options
    }

    /// The looped depth a request runs at (``NFKMLXLoopedDepth/resolved(parameters:model:)``) over the depth set on
    /// the decoder, checked against its stack, or nil where it runs a single pass. Gemma 3 has no looped core of
    /// its own, so a request for more than one pass names one under ``NFKMLXGenerationParameterKey/loopCore``.
    private func loopedDepth(for request: NFKInferenceRequest) throws -> NFKMLXLoopedDepth? {
        let decoder = holder.model.decoder
        guard let depth = try NFKMLXLoopedDepth.resolved(parameters: request.parameters, model: decoder.loopedDepth) else {
            return nil
        }
        try decoder.configuration.validate(depth)
        return depth.isLooped ? depth : nil
    }

    /// The vocabulary's bytes, read from the tokenizer once and kept for every constrained request.
    private var vocabulary: NFKMLXVocabulary?

    /// The constraint a request asks for: a custom one, then a schema, then JSON, then the choices, each ended by
    /// the end of the model's turn.
    private func constraint(for options: NFKMLXGenerationOptions) -> (any NFKMLXTokenConstraint)? {
        if let custom = options.constraint { return custom }
        guard options.jsonSchema != nil || options.jsonOutput || options.choices != nil else { return nil }
        let model = holder.model
        let kept = vocabulary ?? model.tokenizer.constraintVocabulary(size: model.decoder.configuration.vocabularySize,
                                                                      endToken: model.tokens.endOfTurn)
        vocabulary = kept
        if let schema = options.jsonSchema { return NFKMLXJSONSchemaConstraint(schema: schema, vocabulary: kept) }
        if options.jsonOutput { return NFKMLXJSONConstraint(vocabulary: kept, root: options.jsonRoot) }
        return NFKMLXChoiceConstraint(choices: options.choices ?? [], vocabulary: kept)
    }

    /// The input tokens a run of the request costs: its prompt or chat turns, with its images' tokens
    /// where it attaches any, tokenized as a run tokenizes them. Runs no model. Introduced in
    /// InferKit 0.4.0.
    @objc(tokenCountForRequest:error:)
    public func tokenCount(for request: NFKInferenceRequest) throws -> NSNumber {
        NSNumber(value: try preparedPrompt(for: request, options: try generationOptions(for: request)).ids.count)
    }

    /// A run's prompt: its ids, its images in prompt order, the pan and scan they are read with, the syntax its
    /// tool calls are read in, and the stops a tool request adds.
    private struct Prompt {
        let ids: [Int]
        let images: [Any]
        let panAndScan: NFKMLXGemma3PanAndScan?
        let toolCallFormat: NFKMLXToolCallFormat?
        let extraStops: Set<Int>?
    }

    /// A run's prompt as token ids.
    ///
    /// @discussion A message list renders through the template the request names, else, where it carries tools
    /// and the release's template renders none, InferKit's Gemma 3 tool template (``NFKMLXToolCallFormat/pythonic``),
    /// else the release's own template. A requested `"none"` or `"chatml"` builds the text the generic decoder
    /// backend builds. FunctionGemma ends a call's turn at `<start_function_response>`, which joins the stops.
    private func preparedPrompt(for request: NFKInferenceRequest, options: NFKMLXGenerationOptions) throws -> Prompt {
        try NFKMLXUsage.refuseReasoningEffort(in: request, model: identifier)
        let model = holder.model
        let images = try NFKMLXVisionPrompt.images(of: request)
        if !images.isEmpty, !model.acceptsImages {
            throw NFKMLXError.unsupportedConfiguration(
                "\(identifier) is a text-only release; an image needs a multimodal Gemma 3 (4B and up)")
        }
        let panAndScan = (request.parameter(forKey: NFKMLXGenerationParameterKey.panAndScan) as? NSNumber)?.boolValue == true
            ? NFKMLXGemma3PanAndScan() : nil
        let crops = images.map { panAndScan?.crops(width: $0.width, height: $0.height).count ?? 0 }
        let tools = NFKMLXToolCalling.templateTools(for: request)
        let carriesTools = NFKMLXToolCalling.carriesTools(request)

        var format: NFKMLXToolCallFormat?
        let ids: [Int]
        if let messages = try NFKMLXMessageContent.messages(of: request) {
            var template: String?
            switch options.chatTemplate {
            case .jinja(let source, _, _):
                template = source
                format = NFKMLXToolCallFormat.detected(inChatTemplate: source)
            case .none where (try? NFKMLXLanguageBackend.requestedChatTemplate(in: request)) == nil:
                if carriesTools, !model.templateRendersTools {
                    template = NFKMLXGemma3Model.toolTemplate
                    format = .pythonic
                } else {
                    format = model.chatTemplate.flatMap(NFKMLXToolCallFormat.detected(inChatTemplate:))
                }
            default:
                if options.toolCallFormatIsStated { format = options.toolCallFormat }
                let text = try NFKMLXLanguageBackend.prompt(from: request, template: options.chatTemplate, source: identifier,
                                                            toolCallFormat: format) ?? ""
                return Prompt(ids: model.promptTokens(text, imageCount: images.count, crops: crops), images: images,
                              panAndScan: panAndScan, toolCallFormat: format, extraStops: nil)
            }
            if options.toolCallFormatIsStated { format = options.toolCallFormat }
            let counts = try Self.imageCounts(of: messages, total: images.count)
            let prepared = carriesTools ? NFKMLXToolCalling.templateMessages(messages, format: format, source: identifier) : messages
            guard prepared.count == counts.count || images.isEmpty else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the \(format?.name ?? "chosen") tool format splits the conversation's turns, which leaves its images no turn")
            }
            ids = try model.chatTokens(messages: prepared, imageCounts: counts, crops: crops, template: template,
                                       tools: carriesTools ? tools : nil)
        } else if let prompt = request.prompt {
            if options.toolCallFormatIsStated { format = options.toolCallFormat }
            ids = model.promptTokens(prompt, imageCount: images.count, crops: crops)
        } else {
            throw NFKMLXError.unsupportedInput
        }
        let responseOpens = format == .functionGemma ? model.tokenizer.id(forToken: "<start_function_response>") : nil
        return Prompt(ids: ids, images: images, panAndScan: panAndScan, toolCallFormat: format,
                      extraStops: carriesTools ? responseOpens.map { [$0] } : nil)
    }

    /// How many images each message carries: the counts the messages state under their `NFKMessageMetadataKey`
    /// `imageCount`, else every image in the last user turn.
    static func imageCounts(of messages: [[String: Any]], total: Int) throws -> [Int] {
        let stated = messages.contains { (($0[NFKMessageMetadataKey] as? [String: Any])?["imageCount"]) != nil }
        if stated || total == 0 {
            return try NFKMLXVisionPrompt.imageCounts(of: messages, total: total)
        }
        guard let last = messages.lastIndex(where: { ($0["role"] as? String ?? "user") == "user" }) else {
            throw NFKMLXError.unsupportedConfiguration("a conversation's images need a user turn to belong to")
        }
        return messages.indices.map { $0 == last ? total : 0 }
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        let job = NFKInferenceJob()
        let flag = NFKGemma3CancelFlag()
        job.cancellationHandler = { flag.cancel() }
        let maximum = max((request.parameter(forKey: NFKParameterMaxTokens) as? NSNumber)?.intValue ?? 256, 1)
        Task.detached(priority: .userInitiated) { [self] in
            do {
                let result = try NFKMLXErrorScope.run { try run(request) { produced, callMarkers, stops in
                    let reply = self.holder.model.decode(produced)
                    let partial = NFKInferenceResult(outputs: NFKMLXPartialReply.outputs(
                        stops?.settled(reply) ?? reply, format: nil, opensChain: false, callMarkers: callMarkers))
                    job.reportProgress(min(Double(produced.count) / Double(maximum), 0.99), partialResult: partial)
                    return !flag.isCancelled
                } }
                if !flag.isCancelled { job.finish(with: result) }
            } catch {
                job.finish(withError: error as NSError)
            }
        }
        return job
    }
}

/// Building Gemma 3 from a release directory: the model object, and the backend around it.
///
/// `NFKMLXGemma3` is a released `google/gemma-3-*` directory (through the ungated `unsloth/gemma-3-*`
/// mirrors): the text decoder for every size, and the SigLIP vision tower and projector for the
/// multimodal 4B / 12B / 27B. Run inference off the render thread.
@objc(NFKMLXGemma3)
public final class NFKMLXGemma3: NSObject {

    /// The registry name a Gemma 3 backend reports.
    @objc public static let modelName = "gemma3"

    private let holder: NFKGemma3Holder

    /// The loaded model.
    public var model: NFKMLXGemma3Model { holder.model }

    /// How many decoder layers a streamed load leaves in the release and reads on every pass; 0 where
    /// every layer is held. Introduced in InferKit 0.4.0.
    @objc public var streamedLayerCount: Int { holder.model.decoder.layerStream?.layers.count ?? 0 }

    /// The bytes each pass reads from the release for its streamed layers; 0 where every layer is held.
    /// Introduced in InferKit 0.4.0.
    @objc public var streamedBytesPerPass: Int { holder.model.decoder.layerStream?.bytesPerPass ?? 0 }

    /// Whether generation drafts with a smaller release (`NFKMLXGemma3Model.useDraft(_:)`).
    /// Introduced in InferKit 0.4.0.
    @objc public var hasDraftModel: Bool { holder.model.draft != nil }

    init(model: NFKMLXGemma3Model) {
        holder = NFKGemma3Holder(model)
        super.init()
    }

    /// Loads a release: `config.json`, the weights (single-file or sharded), `tokenizer.json`, and the
    /// chat template. A multimodal release's vision tower and projector load beside the decoder.
    ///
    /// - Parameter directory: the release directory.
    /// - Parameter precision: `.float32` (the default, what the parity records were measured at) or
    ///   `.checkpoint` to keep the released bf16, which halves the memory.
    /// - Parameter residency: how the decoder is held. `.automatic` (the default) holds it whole where
    ///   the release fits the machine's working set and streams its layers where it does not;
    ///   `.streamed` streams the layers that do not fit; `.resident`, `.staged`, and `.paged` hold it
    ///   whole and refuse a release that does not fit. Introduced in InferKit 0.4.0.
    public static func load(directoryURL directory: URL, precision: NFKMLXWeightPrecision = .float32,
                            residency: NFKMLXResidency = .automatic) throws -> NFKMLXGemma3 {
        NFKMLXGemma3(model: try model(directoryURL: directory, precision: precision, residency: residency))
    }

    /// The Objective-C entry: loads a release directory.
    @objc(gemma3WithDirectoryURL:error:)
    public static func gemma3(directoryURL: URL) throws -> NFKMLXGemma3 {
        try load(directoryURL: directoryURL)
    }

    /// The Objective-C entry: loads a release directory at float32, its decoder held as `residency`
    /// says. Introduced in InferKit 0.4.0.
    @objc(gemma3WithDirectoryURL:residency:error:)
    public static func gemma3(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXGemma3 {
        try load(directoryURL: directoryURL, residency: residency)
    }

    /// Answers a question about an image (greedy, through the chat template). The release must be a
    /// multimodal one.
    @objc(answerForImage:question:error:)
    public func answer(image: CGImage, question: String) throws -> String {
        try holder.model.answer(image: image, question: question)
    }

    /// Answers a plain question (greedy, through the chat template).
    @objc(answerForQuestion:error:)
    public func answer(question: String) throws -> String {
        try holder.model.answer(image: nil, question: question)
    }

    /// Builds a backend from a release directory, its decoder held as `residency` says (see
    /// ``load(directoryURL:precision:residency:)``), with `adapters` held beside its decoder at their strengths
    /// (`holdAdapters(_:in:)`). `NFKParameterAdapterStrengths` sets a run's strengths.
    public static func backend(directoryURL directory: URL, precision: NFKMLXWeightPrecision = .float32,
                               residency: NFKMLXResidency = .automatic,
                               adapters: [(url: URL, strength: Float)] = []) throws -> any NFKInferenceBackend {
        try backend(model: try model(directoryURL: directory, precision: precision, residency: residency),
                    identifier: modelName, directoryURL: directory, adapters: adapters)
    }

    /// The backend over `model`, loaded from the release at `directory`, reporting `identifier`.
    static func backend(model: NFKMLXGemma3Model, identifier: String, directoryURL directory: URL,
                        adapters: [(url: URL, strength: Float)] = []) throws -> NFKMLXGemma3Backend {
        NFKMLXGemma3Backend(model: model, identifier: identifier,
                            contextLength: NFKMLXModelDescription.contextLength(inDirectory: directory),
                            releaseSampling: NFKMLXReleaseSampling(directoryURL: directory),
                            adapterStrengths: try holdAdapters(adapters, in: model))
    }

    /// Holds released LoRA adapters beside `model`'s decoder layers, unmerged, and returns their strengths in
    /// load order (``NFKMLXDecoderAdapters``: PEFT's and mlx-lm's layouts, each with its `adapter_config.json`).
    /// A layer is read through ``adapterModulePath(_:)``. Introduced in InferKit 0.4.0.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a decoder that streams layers, and
    ///   `NFKMLXError.loRANotApplicable` for an adapter the decoder cannot hold, before any layer changes.
    static func holdAdapters(_ adapters: [(url: URL, strength: Float)], in model: NFKMLXGemma3Model) throws -> [Float] {
        guard !adapters.isEmpty else { return [] }
        guard model.decoder.layerStream == nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(modelName) holds adapters beside layers held in memory; load it with a residency that holds every layer")
        }
        return try NFKMLXDecoderAdapters.hold(adapters, in: model.decoder, modulePath: adapterModulePath)
    }

    /// An adapter's layer, as ``NFKMLXDecoderAdapters`` reads it, as a path of the text decoder, or nil for a
    /// layer outside it (the vision tower, the projector). transformers names the decoder `model.` in a text
    /// release and in a multimodal one (whose `model.language_model.` the reader reads as `model.`),
    /// `language_model.model.` in a multimodal one before transformers 4.52, and nothing in an adapter trained
    /// on the bare text model, whose layers begin `layers.`.
    static func adapterModulePath(_ path: String) -> String? {
        if path.hasPrefix("layers.") {
            return path
        }
        for prefix in ["model.", "language_model.model."] where path.hasPrefix(prefix) {
            return String(path.dropFirst(prefix.count))
        }
        return nil
    }

    /// The Objective-C entry: builds a backend from a release directory.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: .float32)
    }

    /// The Objective-C entry: builds a backend from a release directory at float32, its decoder held as
    /// `residency` says. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: .float32, residency: residency)
    }

    /// Loads a release with a smaller release of the same vocabulary drafting for it (see
    /// `NFKMLXGemma3Model.useDraft(_:)`): the 27B streamed with the 4B held beside it, for instance.
    ///
    /// @discussion The draft loads held: its decoder alone, quantized to `draftBits` from the release's
    /// own precision (4 by default; nil keeps it at `precision`). A draft only proposes tokens, so its
    /// precision moves how many proposals are kept and never the output, and quantized it leaves the
    /// release more of the working set: a 4B draft at 4 bits holds about 3 GB where it would hold
    /// 8 GB at bfloat16. The release is held as `residency` says, planned against what the draft
    /// leaves. Introduced in InferKit 0.4.0.
    public static func load(directoryURL directory: URL, draftDirectoryURL: URL,
                            precision: NFKMLXWeightPrecision = .float32,
                            residency: NFKMLXResidency = .automatic, draftBits: Int? = 4) throws -> NFKMLXGemma3 {
        NFKMLXGemma3(model: try model(directoryURL: directory, draftDirectoryURL: draftDirectoryURL,
                                      precision: precision, residency: residency, draftBits: draftBits))
    }

    /// Builds a backend from a release with a smaller release drafting for it (see
    /// ``load(directoryURL:draftDirectoryURL:precision:residency:draftBits:)``), the draft at 4 bits.
    /// `NFKMLXGenerationParameterKey.draftTokens` sets the proposals per round, and 0 decodes without
    /// the draft. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:draftDirectoryURL:precision:residency:error:)
    public static func backend(directoryURL directory: URL, draftDirectoryURL: URL, precision: NFKMLXWeightPrecision,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(model: try model(directoryURL: directory, draftDirectoryURL: draftDirectoryURL,
                                     precision: precision, residency: residency),
                    identifier: modelName, directoryURL: directory)
    }

    /// The model for a release with the draft release's decoder, quantized to `draftBits`, set as its
    /// draft. The release is planned against what the held draft leaves of the working set.
    static func model(directoryURL directory: URL, draftDirectoryURL: URL, precision: NFKMLXWeightPrecision,
                      residency: NFKMLXResidency, draftBits: Int? = 4) throws -> NFKMLXGemma3Model {
        // A quantized draft loads at the release's own precision; widening it first only raises the peak.
        let draftParts = try load(directory: draftDirectoryURL, precision: draftBits == nil ? precision : .checkpoint,
                                  decoder: true, residency: .resident, vision: false)
        guard let drafter = draftParts.decoder else { throw NFKMLXError.noOutput }
        if let draftBits {
            try NFKMLXQuantization.quantize(module: drafter, bits: draftBits)
            // The quantized arrays are lazy over the weights they replace. Evaluated here, those weights
            // are freed now and cleared from MLX's buffer cache, where they would otherwise sit, larger
            // than the quantized draft, beside the release the plan sizes without them.
            eval(drafter)
            NFKMLXGPU.clearCache()
        }
        let draft = NFKMLXGemma3Model(decoder: drafter, vision: nil, projector: nil, tokenizer: draftParts.tokenizer,
                                      tokens: draftParts.tokens, chatTemplate: nil)
        let draftBytes = drafter.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }
        let budget = NFKMLXResidencyBudget.current()
        let parts = try load(directory: directory, precision: precision, decoder: true, residency: residency,
                             budget: budget > 0 ? Swift.max(budget - draftBytes, 1) : 0, reserving: draftBytes)
        guard let decoder = parts.decoder else { throw NFKMLXError.noOutput }
        let model = NFKMLXGemma3Model(decoder: decoder, vision: parts.vision, projector: parts.projector,
                                      tokenizer: parts.tokenizer, tokens: parts.tokens,
                                      chatTemplate: chatTemplate(inDirectory: directory))
        try model.useDraft(draft)
        return model
    }

    static let requiredFiles = ["config.json", "tokenizer.json"]
    static let optionalFiles = ["chat_template.jinja", "tokenizer_config.json"]
    static let weightFiles = ["model.safetensors.index.json", "model.safetensors"]

    /// The release directory a download of `repo` fills.
    static func releaseDirectory(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> URL {
        try NFKMLXReleaseDownload.directory(
            repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
            required: requiredFiles, optional: optionalFiles, weights: weightFiles)
    }

    /// Downloads a Gemma 3 release and loads it.
    ///
    /// @discussion The download fetches `config.json`, `tokenizer.json`, the chat template
    /// (`chat_template.jinja`, or `tokenizer_config.json` where the template lives there), and the
    /// weights (a single `model.safetensors` or every shard a `model.safetensors.index.json` names)
    /// into the hub cache under `cacheDirectoryURL`, or the default cache when nil. A cached file is
    /// not fetched again. The call blocks on the network; call it off the render thread. It serves
    /// the Gemma 3 releases, such as `google/gemma-3-270m-it`, `google/gemma-3-1b-it`, and
    /// `google/gemma-3-4b-it`. The `google/gemma-3-*` repos are gated: the caller
    /// sets `NFKHFHub.defaultAccessToken` before the first download, or names the ungated mirrors
    /// such as `unsloth/gemma-3-270m-it`. Introduced in InferKit 0.4.0.
    @objc(gemma3WithRepo:revision:cacheDirectoryURL:error:)
    public static func gemma3(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> NFKMLXGemma3 {
        try NFKMLXBuildHolds.keeping {
            try load(directoryURL: try releaseDirectory(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL))
        }
    }

    /// The asynchronous form of ``gemma3(repo:revision:cacheDirectoryURL:)``, delivered on a
    /// background queue. Introduced in InferKit 0.4.0.
    @objc(gemma3WithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func gemma3(repo: String, revision: String?, cacheDirectoryURL: URL?,
                              completionHandler: @escaping (NFKMLXGemma3?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try gemma3(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Downloads a Gemma 3 release, as ``gemma3(repo:revision:cacheDirectoryURL:)`` describes, and
    /// builds the backend. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try backend(directoryURL: try releaseDirectory(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL))
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:)``. Introduced in
    /// InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Whether a release's `config.json` names a Gemma 3 (`gemma3` or `gemma3_text`).
    static func isGemma3(configURL: URL) -> Bool {
        guard let data = try? Data(contentsOf: configURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        let kind = (json["model_type"] as? String) ?? ""
        return kind == "gemma3" || kind == "gemma3_text"
    }

    /// The model object for a release directory, every part loaded, the decoder held as `residency`
    /// says (see ``load(directoryURL:precision:residency:)``).
    public static func model(directoryURL directory: URL, precision: NFKMLXWeightPrecision = .float32,
                             residency: NFKMLXResidency = .automatic) throws -> NFKMLXGemma3Model {
        let parts = try load(directory: directory, precision: precision, decoder: true, residency: residency)
        guard let decoder = parts.decoder else { throw NFKMLXError.noOutput }
        return NFKMLXGemma3Model(decoder: decoder, vision: parts.vision, projector: parts.projector,
                                 tokenizer: parts.tokenizer, tokens: parts.tokens,
                                 chatTemplate: chatTemplate(inDirectory: directory))
    }

    /// The vision tower and projector of a multimodal release alone, the decoder left on disk — what
    /// a test of the vision path loads.
    static func visionParts(directoryURL directory: URL, precision: NFKMLXWeightPrecision = .float32)
        throws -> (vision: NFKMLXGemma3VisionNet, projector: NFKMLXGemma3MultimodalProjector) {
        let parts = try load(directory: directory, precision: precision, decoder: false)
        guard let vision = parts.vision, let projector = parts.projector else {
            throw NFKMLXError.unsupportedConfiguration("\(directory.lastPathComponent) carries no vision tower")
        }
        return (vision, projector)
    }

    /// Everything a release directory describes, its weights read once and partitioned by prefix.
    /// `decoder` false leaves the language model unloaded (its weights are most of the file). A
    /// streamed decoder's streamed layers are not read here; their stream reads them in their turn.
    static func load(directory: URL, precision: NFKMLXWeightPrecision, decoder wantsDecoder: Bool,
                     residency: NFKMLXResidency = .automatic, budget: Int = NFKMLXResidencyBudget.current(),
                     reserving reserved: Int = 0, vision wantsVision: Bool = true, wrappers: Set<String> = []) throws
        -> (decoder: NFKMLXGemma3Net?, vision: NFKMLXGemma3VisionNet?, projector: NFKMLXGemma3MultimodalProjector?,
            tokenizer: NFKMLXGemmaTokenizer, tokens: NFKMLXGemma3Tokens) {
        let configURL = directory.appendingPathComponent("config.json")
        let data = try Data(contentsOf: configURL)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("config.json is not a JSON object")
        }
        let textConfiguration = try NFKMLXGemma3Language.configuration(fromJSON: json, wrappers: wrappers)
        guard let tokenizer = NFKMLXGemmaTokenizer(directoryURL: directory) else {
            throw NFKMLXError.unsupportedConfiguration("the Gemma release has no readable tokenizer.json")
        }
        let streamed = wantsDecoder
            ? try streamedLayers(directory: directory, precision: precision,
                                 includesVision: wantsVision && json["vision_config"] != nil,
                                 residency: residency, budget: budget, reserving: reserved)
            : []

        let decoder = wantsDecoder ? NFKMLXGemma3Net(textConfiguration) : nil
        let placeholders = try decoder.map {
            try NFKMLXGemma3Language.stream(streamed, of: $0, directory: directory, precision: precision)
        } ?? []

        var vision: NFKMLXGemma3VisionNet?
        var projector: NFKMLXGemma3MultimodalProjector?
        var tokensPerImage = 256
        if wantsVision, let visionJSON = json["vision_config"] as? [String: Any] {
            func integer(_ key: String, _ fallback: Int) -> Int { (visionJSON[key] as? NSNumber)?.intValue ?? fallback }
            let visionConfiguration = NFKMLXSigLIPConfiguration(
                hiddenSize: integer("hidden_size", 1152), layerCount: integer("num_hidden_layers", 27),
                headCount: integer("num_attention_heads", 16), intermediateSize: integer("intermediate_size", 4304),
                patchSize: integer("patch_size", 14), imageSize: integer("image_size", 896),
                layerNormEpsilon: (visionJSON["layer_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6)
            tokensPerImage = (json["mm_tokens_per_image"] as? NSNumber)?.intValue ?? 256
            vision = NFKMLXGemma3VisionNet(visionConfiguration)
            projector = NFKMLXGemma3MultimodalProjector(
                visionHidden: visionConfiguration.hiddenSize, textHidden: textConfiguration.hiddenSize,
                patchesPerSide: visionConfiguration.grid, tokensPerImage: tokensPerImage,
                eps: visionConfiguration.layerNormEpsilon)
        }

        // Every shard is read once and partitioned by prefix; a 4-D vision convolution weight takes
        // the PyTorch → MLX channel transpose. A tensor nobody wants is skipped before it is converted.
        var decoderWeights = [(String, MLXArray)]()
        var visionWeights = [(String, MLXArray)]()
        var projectorWeights = [(String, MLXArray)]()
        let wanted: (String) -> String? = { key in
            if NFKMLXGemma3Language.decoderName(of: key) != nil {
                guard wantsDecoder, NFKMLXGemma3Language.heldDecoderName(of: key, streamed: streamed) != nil else {
                    return nil
                }
                return key
            }
            if visionName(of: key) != nil || projectorName(of: key) != nil { return vision != nil ? key : nil }
            return nil
        }
        for (key, value) in try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, remap: wanted) {
            if let name = NFKMLXGemma3Language.decoderName(of: key) {
                decoderWeights.append((name, value))
            } else if let name = visionName(of: key) {
                visionWeights.append((name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value))
            } else if let name = projectorName(of: key) {
                projectorWeights.append((name, value))
            }
        }
        if let decoder {
            try NFKMLXWeights.apply(decoderWeights + placeholders, to: decoder)
            decoder.layerStream?.prime()
        }
        if let vision, let projector {
            try NFKMLXWeights.apply(visionWeights, to: vision)
            try NFKMLXWeights.apply(projectorWeights, to: projector)
        }

        let tokens = markerTokens(json: json, tokenizer: tokenizer, tokensPerImage: tokensPerImage)
        return (decoder, vision, projector, tokenizer, tokens)
    }

    /// The decoder layers a load leaves in the release under `residency`; empty where it holds them all.
    ///
    /// @discussion `.automatic` holds the decoder whole where the release passes the check every load
    /// makes, so a release that loaded before loads the same way, and plans a stream only where that
    /// check fails. `.streamed` always plans. Every other residency holds the decoder whole, and the
    /// check refuses a release that does not fit. `reserved` is what something held beside the decoder,
    /// such as a draft, takes from the check; `budget` already leaves it out.
    static func streamedLayers(directory: URL, precision: NFKMLXWeightPrecision, includesVision: Bool,
                               residency: NFKMLXResidency, budget: Int, reserving reserved: Int = 0) throws -> Set<Int> {
        try NFKMLXLayerStream.plannedLayers(residency: residency, budget: budget, footprint: {
            try decoderFootprint(directory: directory, precision: precision, includesVision: includesVision)
        }, fitsWhole: {
            try NFKMLXReleaseWeights.verifyFits(inDirectory: directory, precision: precision, reserve: reserved)
        })
    }

    /// The decoder, and the vision tower and projector where they load beside it, as one stage whose
    /// repeated layers are counted apart, at the bytes `precision` holds them in.
    static func decoderFootprint(directory: URL, precision: NFKMLXWeightPrecision,
                                 includesVision: Bool) throws -> NFKMLXStageFootprint {
        try NFKMLXLayerStream.footprint(directory: directory, precision: precision, includes: { key in
            NFKMLXGemma3Language.decoderName(of: key) != nil
                || (includesVision && (visionName(of: key) != nil || projectorName(of: key) != nil))
        }, layerOf: { key in
            NFKMLXGemma3Language.decoderName(of: key).flatMap { NFKMLXLayerStream.layer(ofDecoderName: $0)?.layer }
        })
    }

    /// The vision tower's module key for a checkpoint key, or nil for a tensor that is not the tower's.
    /// A release written by transformers 4.x names it `vision_tower.vision_model.`; 5.x nests it under
    /// `model.`.
    static func visionName(of key: String) -> String? {
        NFKMLXGemma3Language.stripped(key, prefixes: ["model.vision_tower.vision_model.", "vision_tower.vision_model."])
    }

    /// The projector's module key for a checkpoint key, or nil.
    static func projectorName(of key: String) -> String? {
        NFKMLXGemma3Language.stripped(key, prefixes: ["model.multi_modal_projector.", "multi_modal_projector."])
    }

    /// The marker ids: the tokenizer's added tokens first, the config's indices as the fallback.
    static func markerTokens(json: [String: Any], tokenizer: NFKMLXGemmaTokenizer,
                             tokensPerImage: Int) -> NFKMLXGemma3Tokens {
        var tokens = NFKMLXGemma3Tokens(tokensPerImage: tokensPerImage)
        func configured(_ key: String) -> Int? { (json[key] as? NSNumber)?.intValue }
        tokens.beginOfSequence = tokenizer.id(forToken: "<bos>") ?? configured("bos_token_id") ?? tokens.beginOfSequence
        tokens.endOfSequence = tokenizer.id(forToken: "<eos>") ?? tokens.endOfSequence
        tokens.startOfTurn = tokenizer.id(forToken: "<start_of_turn>") ?? tokens.startOfTurn
        tokens.endOfTurn = tokenizer.id(forToken: "<end_of_turn>") ?? tokens.endOfTurn
        tokens.startOfImage = tokenizer.id(forToken: "<start_of_image>") ?? configured("boi_token_index") ?? tokens.startOfImage
        tokens.endOfImage = tokenizer.id(forToken: "<end_of_image>") ?? configured("eoi_token_index") ?? tokens.endOfImage
        tokens.imageSoftToken = tokenizer.id(forToken: "<image_soft_token>") ?? configured("image_token_index") ?? tokens.imageSoftToken
        tokens.padToken = tokenizer.id(forToken: "<pad>") ?? configured("pad_token_id") ?? tokens.padToken
        return tokens
    }

    /// The release's chat template. See ``NFKMLXReleaseChatTemplate(inDirectory:)``.
    static func chatTemplate(inDirectory directory: URL) -> String? {
        NFKMLXReleaseChatTemplate(inDirectory: directory)
    }
}
