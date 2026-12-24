//
//  NFKMLXGemma4Assistant.swift
//  InferKitMLX
//
//  The Gemma 4 multi-token-prediction drafters (`google/gemma-4-*-it-assistant`, `Gemma4AssistantForCausalLM`):
//  four query-only decoder layers that read the target's hidden state and the keys and values of two of its
//  layers, and propose the tokens the target then verifies in one pass.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN
import MLXRandom

/// The geometry of a Gemma 4 drafter release, read from its `config.json` and `generation_config.json`.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXGemma4AssistantConfiguration: Sendable {
    /// The drafter's own layers: its width, heads, feed-forward, layer kinds, and rotaries.
    public var text: NFKMLXGemmaConfiguration
    /// The target's hidden width (`backbone_hidden_size`), which the drafter reads and writes.
    public var backboneHiddenSize: Int
    /// Whether the logits come from the centroid head (`use_ordered_embeddings`, the E2B and E4B drafters).
    public var usesOrderedEmbeddings: Bool
    /// The centroids of the centroid head (`num_centroids`).
    public var centroidCount: Int
    /// The centroids whose tokens the centroid head scores (`centroid_intermediate_top_k`).
    public var centroidTopK: Int
    /// The proposals a round makes (`num_assistant_tokens`).
    public var proposals: Int

    public init(text: NFKMLXGemmaConfiguration, backboneHiddenSize: Int, usesOrderedEmbeddings: Bool,
                centroidCount: Int = 2048, centroidTopK: Int = 32, proposals: Int = 6) {
        self.text = text
        self.backboneHiddenSize = backboneHiddenSize
        self.usesOrderedEmbeddings = usesOrderedEmbeddings
        self.centroidCount = centroidCount
        self.centroidTopK = centroidTopK
        self.proposals = proposals
    }
}

/// A drafter layer's attention: queries only, over the target's keys and values, at the scale 1 the
/// per-head norm implies.
final class NFKGemma4AssistantAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: NFKGemmaNorm
    @ModuleInfo(key: "o_proj") var outputProjection: Linear

    let headCount: Int
    let width: Int
    let rope: RoPE
    let proportionalRope: NFKGemmaRotary?
    let inverseFrequencies: [Float]

    init(_ c: NFKMLXGemmaConfiguration, kind: NFKMLXGemmaAttentionKind) {
        headCount = c.headCount
        width = c.headDimensions(for: kind)
        rope = RoPE(dimensions: width, traditional: false, base: c.ropeTheta(for: kind))
        proportionalRope = kind == .full
            ? NFKGemmaRotary(width: width, theta: c.globalRopeTheta, proportion: c.globalPartialRotaryFactor) : nil
        let theta = c.ropeTheta(for: kind)
        let width = self.width
        inverseFrequencies = proportionalRope?.frequencies
            ?? (0 ..< width / 2).map { 1 / powf(theta, Float(2 * $0) / Float(width)) }
        _queryProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.headCount * width, bias: false)
        _queryNorm.wrappedValue = NFKGemmaNorm(dimensions: width, eps: c.rmsEpsilon)
        _outputProjection.wrappedValue = NFKTrainingLinear(c.headCount * width, c.hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, position: Int, keys: MLXArray, values: MLXArray, mask: MLXArray?) -> MLXArray {
        let (batch, length) = (x.shape[0], x.shape[1])
        var queries = queryNorm(queryProjection(x).reshaped([batch, length, headCount, width])).transposed(0, 2, 1, 3)
        if NFKReferenceRounding.isReduced(queries) {
            queries = NFKReferenceRounding.rotary(queries, inverseFrequencies: MLXArray(inverseFrequencies), offset: position)
        } else if let proportionalRope {
            queries = proportionalRope(queries, offset: position)
        } else {
            queries = rope(queries, offset: position)
        }
        let attended = NFKReferenceRounding.attention(queries: queries, keys: keys.asType(queries.dtype),
                                                      values: values.asType(queries.dtype), scale: 1,
                                                      mask: mask.map { $0.asType(queries.dtype) })
        return outputProjection(attended.transposed(0, 2, 1, 3).reshaped([batch, length, headCount * width]))
    }
}

/// A drafter layer: Gemma 4's block with its key-value projections absent.
final class NFKGemma4AssistantBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKGemma4AssistantAttention
    @ModuleInfo(key: "mlp") var feedForward: NFKGemmaFeedForward
    @ModuleInfo(key: "input_layernorm") var inputNorm: NFKGemmaNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: NFKGemmaNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedForwardNorm: NFKGemmaNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedForwardNorm: NFKGemmaNorm
    @ParameterInfo(key: "layer_scalar") var layerScalar: MLXArray

    init(_ c: NFKMLXGemmaConfiguration, kind: NFKMLXGemmaAttentionKind, layer: Int) {
        _attention.wrappedValue = NFKGemma4AssistantAttention(c, kind: kind)
        _feedForward.wrappedValue = NFKGemmaFeedForward(hiddenSize: c.hiddenSize,
                                                        intermediateSize: c.intermediateSize(atLayer: layer))
        _inputNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _postAttentionNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _preFeedForwardNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _postFeedForwardNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _layerScalar.wrappedValue = MLXArray.ones([1])
        super.init()
    }

    func callAsFunction(_ x: MLXArray, position: Int, keys: MLXArray, values: MLXArray, mask: MLXArray?) -> MLXArray {
        let attended = x + postAttentionNorm(attention(inputNorm(x), position: position, keys: keys, values: values,
                                                       mask: mask))
        let lifted = attended + postFeedForwardNorm(feedForward(preFeedForwardNorm(attended)))
        return lifted * layerScalar
    }
}

/// The drafter's text model (`model.*`): its token table, which serves only as the tied output projection,
/// its layers, and its final norm.
final class NFKGemma4AssistantStack: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [NFKGemma4AssistantBlock]
    @ModuleInfo(key: "norm") var norm: NFKGemmaNorm

    init(_ c: NFKMLXGemmaConfiguration) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0 ..< c.layerCount).map { NFKGemma4AssistantBlock(c, kind: c.layerTypes[$0], layer: $0) }
        _norm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        super.init()
    }
}

/// The centroid head (`masked_embedding`) of the E2B and E4B drafters: the hidden state scores the centroids,
/// and only the tokens of the best `centroidTopK` of them are scored against the token table.
final class NFKGemma4CentroidHead: Module {
    @ModuleInfo(key: "centroids") var centroids: Linear
    /// Each centroid's tokens, `[centroids, vocabulary / centroids]` (`token_ordering`).
    var tokenOrdering: MLXArray {
        get { ordering.table }
        set { ordering.table = newValue }
    }
    // A box, which module reflection does not enter: an index table stays out of the parameters a precision or
    // a quantization changes and a strict load expects.
    private let ordering: NFKGemma4IndexTable
    let topK: Int

    init(hidden: Int, centroidCount: Int, vocabularySize: Int, topK: Int) {
        _centroids.wrappedValue = NFKTrainingLinear(hidden, centroidCount, bias: false)
        ordering = NFKGemma4IndexTable(
            MLXArray(Array(0 ..< Int32(vocabularySize))).reshaped([centroidCount, vocabularySize / centroidCount]))
        self.topK = topK
        super.init()
    }

    /// The logits over the vocabulary for one hidden row `[hidden]`: the scored tokens' dot products, and every
    /// other token one below the least of them, as the reference fills them.
    func callAsFunction(_ hidden: MLXArray, table: Embedding, vocabularySize: Int) -> MLXArray {
        let scores = centroids(hidden)
        let best = argPartition(-scores, kth: topK - 1, axis: -1)[..<topK]
        let selected = tokenOrdering.take(best, axis: 0).reshaped([-1])
        let rows = table(selected)
        let logits = matmul(rows, hidden.asType(rows.dtype))
        let fill = logits.min() - 1
        let full = MLX.broadcast(fill, to: [vocabularySize]).asType(logits.dtype)
        return putAlong(full, selected, values: logits, axis: 0)
    }
}

/// An integer table a module holds beside its parameters.
final class NFKGemma4IndexTable {
    var table: MLXArray
    init(_ table: MLXArray) { self.table = table }
}

/// A Gemma 4 drafter (`Gemma4AssistantForCausalLM`, `Gemma4UnifiedAssistantForCausalLM`).
///
/// @discussion One step reads the target's scaled embedding of a token beside a hidden state of the target's
/// width, projects the pair into the drafter's width (`pre_projection`), and runs four layers whose queries
/// attend over the target's keys and values at one position: the full layers over every key given, the sliding
/// layers over the last `sliding_window` + 1. The final norm's output gives the logits (the tied token table, or
/// the centroid head) and, through `post_projection`, the hidden state the next step reads. Introduced in
/// InferKit 0.4.0.
public final class NFKMLXGemma4AssistantNet: Module {
    @ModuleInfo(key: "pre_projection") var preProjection: Linear
    @ModuleInfo(key: "post_projection") var postProjection: Linear
    @ModuleInfo(key: "model") var model: NFKGemma4AssistantStack
    @ModuleInfo(key: "masked_embedding") var centroidHead: NFKGemma4CentroidHead?

    /// The drafter's geometry. Introduced in InferKit 0.4.0.
    public let configuration: NFKMLXGemma4AssistantConfiguration

    init(_ c: NFKMLXGemma4AssistantConfiguration) {
        configuration = c
        _preProjection.wrappedValue = NFKTrainingLinear(2 * c.backboneHiddenSize, c.text.hiddenSize, bias: false)
        _postProjection.wrappedValue = NFKTrainingLinear(c.text.hiddenSize, c.backboneHiddenSize, bias: false)
        _model.wrappedValue = NFKGemma4AssistantStack(c.text)
        if c.usesOrderedEmbeddings {
            _centroidHead.wrappedValue = NFKGemma4CentroidHead(hidden: c.text.hiddenSize, centroidCount: c.centroidCount,
                                                               vocabularySize: c.text.vocabularySize, topK: c.centroidTopK)
        }
        super.init()
    }

    /// One draft step: `inputs` `[1, 1, 2 · backbone]` (the target's scaled embedding of a token, then a hidden
    /// state), the position of the target's newest token, and the target's keys and values by layer kind, each
    /// `[1, heads, positions, width]`. Answers the logits `[vocabulary]` and the next step's hidden state
    /// `[1, 1, backbone]`. Introduced in InferKit 0.4.0.
    public func step(_ inputs: MLXArray, position: Int,
                     shared: [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]) -> (logits: MLXArray, hidden: MLXArray) {
        let c = configuration.text
        var hidden = preProjection(inputs.asType(preProjection.weight.dtype))
        for (index, layer) in model.layers.enumerated() {
            let kind = c.layerTypes[index]
            guard let (keys, values) = shared[kind] else { continue }
            let mask = kind == .sliding ? Self.windowMask(keys: keys.dim(2), window: c.slidingWindow) : nil
            hidden = layer(hidden, position: position, keys: keys, values: values, mask: mask)
        }
        hidden = model.norm(hidden)
        let row = hidden.reshaped([-1])
        let logits = centroidHead?(row, table: model.embedTokens, vocabularySize: c.vocabularySize)
            ?? model.embedTokens.asLinear(hidden).reshaped([-1])
        return (logits, postProjection(hidden))
    }

    /// The additive mask that admits the last `window` + 1 of `keys` keys, or nil where they all fit.
    static func windowMask(keys: Int, window: Int) -> MLXArray? {
        guard keys > window + 1 else { return nil }
        let admitted = MLXArray(Array(0 ..< Int32(keys))) .>= MLXArray(Int32(keys - window - 1))
        return MLX.where(admitted, MLXArray(Float(0)), MLXArray(Float(-1e9))).reshaped([1, 1, 1, keys])
    }
}

/// What a drafted round reads from one pass of the target over a sequence: the post-norm hidden state and the
/// logits at every position, and the keys and values of the last layer of each kind that computes its own.
struct NFKGemma4TargetPass {
    let hidden: MLXArray
    let logits: MLXArray
    let shared: [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]
}

/// A drafter beside the target whose passes it reads.
struct NFKGemma4AssistedDraft {
    let net: NFKMLXGemma4AssistantNet
    /// The target's configuration, which shapes its cache.
    let configuration: NFKMLXGemmaConfiguration
    /// An empty cache for the target at its looped depth.
    let makeCache: () -> NFKMLXGemma3Cache
    /// The target's pass over tokens `[1, length]` that follow the positions the cache holds.
    let target: (MLXArray, NFKMLXGemma3Cache) -> NFKGemma4TargetPass
    /// The target's scaled embedding of tokens `[1, length]`.
    let embed: (MLXArray) -> MLXArray
}

/// Drafted generation with a Gemma 4 drafter, as transformers' `SinglePositionMultiTokenCandidateGenerator`
/// drafts and `generate` verifies.
enum NFKMLXGemma4AssistedDrafting {

    /// Up to `limit` tokens after `prompt`, sampled as `sampling` says.
    ///
    /// @discussion A pass of the target over the prompt gives the first token. Each round then drafts up to
    /// `count` tokens, greedily, at the position of the newest token: the first step reads the target's
    /// embedding of that token and the target's hidden state at the position the last verification accepted
    /// through (the prompt's first position after the prompt pass, as the reference reads it), and each later
    /// step the drafter's own hidden state and its last proposal. One pass of the target over the newest token and
    /// the proposals, through its cache, verifies them: greedily, the leading proposals equal to the target's
    /// argmax and the target's token after them; sampled, the reference's rejection test against the drafter's
    /// raw distributions. The rejected proposals then roll back out of the cache, which always succeeds: the
    /// sliding layers trim to their window before a pass appends. The keys and values a round reads are what the
    /// last pass left in the cache, cut to the sequence's length as the reference's cache returns them: the full
    /// layer's from the first position, the sliding layer's from `sliding_window` − 1 positions before the last
    /// pass's first new position. At temperature 0 the reply is the target's greedy reply.
    /// A repetition penalty applies to the target's rows, each over the prompt, the kept tokens, and the
    /// proposals before it, and leaves the drafter's proposals and their distributions raw.
    static func generate(prompt: [Int], assistant: NFKGemma4AssistedDraft, verify: () throws -> Void,
                         proposals count: Int, sampling: NFKMLXStepSampling, limit: Int, seed: UInt64?,
                         stops: Set<Int>, report: inout NFKMLXSpeculativeReport,
                         onProposals: (([Int]) -> Void)? = nil, onToken: ((Int) -> Bool)? = nil) throws -> [Int] {
        guard !prompt.isEmpty, limit > 0 else { return [] }
        let options = sampling.generationOptions
        let penalty = NFKMLXRepetitionPenalty(options.repetitionPenalty, prompt: prompt)
        if let seed { MLXRandom.seed(seed) }
        func input(_ sequence: [Int]) -> MLXArray { MLXArray(sequence.map(Int32.init)).reshaped([1, sequence.count]) }
        let window = assistant.net.configuration.text.slidingWindow

        var tokens = prompt
        var produced = [Int]()
        func emit(_ token: Int) -> Bool {
            guard produced.count < limit, !stops.contains(token) else { return false }
            produced.append(token)
            tokens.append(token)
            penalty?.append(token)
            return onToken?(token) ?? true
        }
        let target = assistant.configuration
        let cache = assistant.makeCache()
        guard cache.loopedDepth == nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "a Gemma 4 drafter reads the stock stack it was trained beside; it drafts for no looped depth")
        }
        let storingKinds = Array(target.layerTypes.prefix(target.firstSharedLayer))
        var pass = assistant.target(input(tokens), cache)
        eval(pass.logits, pass.hidden)
        try verify()
        let first = pass.logits[tokens.count - 1]
        guard emit(NFKMLXLanguageNet.sample(penalty?.penalized(first) ?? first, options: options)) else { return produced }
        var hiddenIndex = 0

        while produced.count < limit {
            let length = tokens.count
            let shared = Self.shared(pass.shared, length: length, firstNew: 0, window: window)
            var hidden = pass.hidden[hiddenIndex].reshaped([1, 1, -1])
            var fed = input([tokens[length - 1]])
            var drafted = [MLXArray]()
            var distributions = [MLXArray]()
            for _ in 0 ..< Swift.min(count, limit - produced.count - 1) {
                let embedded = assistant.embed(fed).asType(hidden.dtype)
                let (logits, next) = assistant.net.step(concatenated([embedded, hidden], axis: -1),
                                                        position: length - 1, shared: shared)
                let token = logits.argMax().asType(.int32)
                if options.temperature > 0 {
                    distributions.append(softmax(logits.asType(.float32), axis: -1))
                }
                drafted.append(token)
                hidden = next
                fed = token.reshaped([1, 1])
            }
            // The round's steps evaluate together, so the GPU never waits on a step's token; the proposals after a
            // drafted stop token are dropped, as drafting stopping there would leave them.
            var proposals = drafted.isEmpty ? [] : stacked(drafted).asArray(Int32.self).map(Int.init)
            if let stop = proposals.firstIndex(where: { stops.contains($0) }) {
                proposals = Array(proposals.prefix(through: stop))
                distributions = Array(distributions.prefix(proposals.count))
            }
            onProposals?(proposals)
            pass = assistant.target(input([tokens[length - 1]] + proposals), cache)
            var rows = pass.logits
            eval(rows, pass.hidden)
            try verify()
            rows = penalty?.penalized(rows: rows, proposals: proposals) ?? rows
            let (accepted, following) = options.temperature > 0
                ? NFKMLXLanguageNet.verifyBySampling(rows: rows, proposals: proposals,
                                                     proposalDistributions: distributions, options: options)
                : NFKMLXLanguageNet.verifyGreedily(rows: rows, proposals: proposals)
            report.rounds += 1
            report.proposed += proposals.count
            report.accepted += accepted
            guard cache.rollback(by: proposals.count - accepted, kinds: storingKinds) else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the cache could not roll back \(proposals.count - accepted) rejected proposals")
            }
            hiddenIndex = accepted
            for token in proposals.prefix(accepted) + [following] {
                guard emit(token) else { return produced }
            }
        }
        return produced
    }

    /// The target's keys and values as its cache would return them after a pass whose new positions start at
    /// `firstNew`, cut to `length` entries: a sliding layer's cache keeps `window` − 1 positions before the new
    /// ones.
    static func shared(_ pass: [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)], length: Int,
                       firstNew: Int, window: Int) -> [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)] {
        var cut = [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]()
        for (kind, state) in pass {
            let positions = state.keys.dim(2)
            let start = kind == .sliding ? Swift.max(0, firstNew - (window - 1)) : 0
            let end = Swift.min(positions, start + length)
            cut[kind] = (state.keys[0..., 0..., start ..< end], state.values[0..., 0..., start ..< end])
        }
        return cut
    }
}

public extension NFKMLXGemmaLanguage {

    /// Whether `directoryURL` holds a Gemma 4 drafter release (`gemma4_assistant`, `gemma4_unified_assistant`).
    /// Introduced in InferKit 0.4.0.
    static func isAssistant(directoryURL: URL) -> Bool {
        guard let data = try? Data(contentsOf: directoryURL.appendingPathComponent("config.json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        return assistantModelTypes.contains(json["model_type"] as? String ?? "")
    }

    /// The `model_type` values the drafter loader reads. Introduced in InferKit 0.4.0.
    static let assistantModelTypes: Set<String> = ["gemma4_assistant", "gemma4_unified_assistant"]

    /// A drafter release's geometry, from its `config.json` and, where it ships one, its `generation_config.json`.
    /// Introduced in InferKit 0.4.0.
    static func assistantConfiguration(directoryURL: URL) throws -> NFKMLXGemma4AssistantConfiguration {
        let url = directoryURL.appendingPathComponent("config.json")
        guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
              assistantModelTypes.contains(json["model_type"] as? String ?? ""),
              let text = json["text_config"] as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(directoryURL.lastPathComponent) is not a Gemma 4 drafter release")
        }
        func integer(_ object: [String: Any], _ key: String, _ fallback: Int) -> Int {
            (object[key] as? NSNumber)?.intValue ?? fallback
        }
        var theta: Float = 10_000
        var globalTheta: Float = 1_000_000
        var globalFactor: Float = 0.25
        if let rope = text["rope_parameters"] as? [String: Any] {
            theta = ((rope["sliding_attention"] as? [String: Any])?["rope_theta"] as? NSNumber)?.floatValue ?? theta
            let full = rope["full_attention"] as? [String: Any]
            globalTheta = (full?["rope_theta"] as? NSNumber)?.floatValue ?? globalTheta
            globalFactor = (full?["partial_rotary_factor"] as? NSNumber)?.floatValue ?? globalFactor
        }
        let layers = integer(text, "num_hidden_layers", 4)
        let kinds = (text["layer_types"] as? [String])?.compactMap { NFKMLXGemmaAttentionKind(rawValue: $0) }
        guard let kinds, kinds.count == layers else {
            throw NFKMLXError.unsupportedConfiguration("the drafter's layer_types do not name its \(layers) layers")
        }
        let textConfiguration = NFKMLXGemmaConfiguration(
            hiddenSize: integer(text, "hidden_size", 256), layerCount: layers,
            intermediateSize: integer(text, "intermediate_size", 2048),
            vocabularySize: integer(text, "vocab_size", 262_144),
            rmsEpsilon: (text["rms_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6,
            headCount: integer(text, "num_attention_heads", 4),
            keyValueHeadCount: integer(text, "num_key_value_heads", 1),
            headDimensions: integer(text, "head_dim", 256),
            globalHeadDimensions: integer(text, "global_head_dim", 512),
            slidingWindow: integer(text, "sliding_window", 512),
            ropeTheta: theta, globalRopeTheta: globalTheta, globalPartialRotaryFactor: globalFactor,
            perLayerInputSize: 0, sharedKeyValueLayers: layers,
            sharedLayerIntermediateSize: (text["use_double_wide_mlp"] as? NSNumber)?.boolValue == true
                ? nil : integer(text, "intermediate_size", 2048),
            finalLogitSoftcap: 0, layerTypes: kinds)
        var proposals = 6
        if let data = try? Data(contentsOf: directoryURL.appendingPathComponent("generation_config.json")),
           let generation = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            proposals = integer(generation, "num_assistant_tokens", proposals)
        }
        return NFKMLXGemma4AssistantConfiguration(
            text: textConfiguration, backboneHiddenSize: integer(json, "backbone_hidden_size", 1536),
            usesOrderedEmbeddings: (json["use_ordered_embeddings"] as? NSNumber)?.boolValue ?? false,
            centroidCount: integer(json, "num_centroids", 2048),
            centroidTopK: integer(json, "centroid_intermediate_top_k", 32), proposals: proposals)
    }

    /// A drafter from its release directory at `precision`. Introduced in InferKit 0.4.0.
    static func assistant(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXGemma4AssistantNet {
        let net = NFKMLXGemma4AssistantNet(try assistantConfiguration(directoryURL: directoryURL))
        let orderingKey = "masked_embedding.token_ordering"
        var ordering: MLXArray?
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directoryURL, precision: precision,
                                                                 remap: { key in key == orderingKey ? nil : key })
        if let head = net.centroidHead {
            ordering = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directoryURL, precision: .checkpoint,
                                                                   remap: { key in key == orderingKey ? key : nil }).first?.1
            guard let ordering else {
                throw NFKMLXError.weightsMismatch("the drafter's centroid head has no \(orderingKey)")
            }
            head.tokenOrdering = ordering.asType(.int32).reshaped(head.tokenOrdering.shape)
        }
        try NFKMLXWeights.apply(arrays, to: net, verifyShapes: true)
        return net
    }
}
