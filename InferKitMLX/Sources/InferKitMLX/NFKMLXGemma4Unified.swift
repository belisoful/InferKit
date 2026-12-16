//
//  NFKMLXGemma4Unified.swift
//  InferKitMLX
//
//  The Gemma 4 unified text decoder (`gemma4_unified_text`, the 12B), a DIFFERENT decoder from the
//  E-series `gemma4_text`: it has no per-layer input embeddings and no mixture of experts, only the
//  sandwich-normed block with a per-layer scalar. Its attention is the same one the E-series runs — a
//  learned query and key norm, a scale-free value norm, attention at scale 1, per-layer head widths
//  (a full layer runs 512 where a sliding one runs its own), the proportional rotary on the full
//  layers, and key/value sharing on the trailing layers — so `NFKGemmaAttention` and
//  `NFKGemmaFeedForward` are reused directly, and only the block and the model are new here.
//

import Foundation
import MLX
import MLXNN

/// One unified decoder layer: attention and feed-forward, each sandwiched between a pre- and a
/// post-normalization and added back, then scaled by a learned per-layer scalar. This is the E-series
/// block WITHOUT the per-layer input embedding it folds in and without the routed-expert branch.
final class NFKGemma4UnifiedBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKGemmaAttention
    @ModuleInfo(key: "mlp") var feedForward: NFKGemmaFeedForward
    @ModuleInfo(key: "input_layernorm") var inputNorm: NFKGemmaNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: NFKGemmaNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedForwardNorm: NFKGemmaNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedForwardNorm: NFKGemmaNorm
    @ParameterInfo(key: "layer_scalar") var layerScalar: MLXArray

    init(_ c: NFKMLXGemmaConfiguration, kind: NFKMLXGemmaAttentionKind, layer: Int) {
        _attention.wrappedValue = NFKGemmaAttention(c, kind: kind)
        _feedForward.wrappedValue = NFKGemmaFeedForward(
            hiddenSize: c.hiddenSize, intermediateSize: c.intermediateSize(atLayer: layer))
        _inputNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _postAttentionNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _preFeedForwardNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _postFeedForwardNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _layerScalar.wrappedValue = MLXArray.ones([1])
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?,
                        shared: (keys: MLXArray, values: MLXArray)?,
                        cache: NFKMLXKeyValueCache? = nil, layer: Int = 0, keepsCache: Bool = true)
        -> (output: MLXArray, keys: MLXArray, values: MLXArray) {
        let (mixed, keys, values) = attention(inputNorm(x), mask: mask, shared: shared, cache: cache, layer: layer,
                                              keepsCache: keepsCache)
        let attended = x + postAttentionNorm(mixed)
        let lifted = attended + postFeedForwardNorm(feedForward(preFeedForwardNorm(attended)))
        return (lifted * layerScalar, keys, values)
    }
}

/// The Gemma 4 unified text decoder.
public final class NFKMLXGemma4UnifiedNet: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [NFKGemma4UnifiedBlock]
    @ModuleInfo(key: "norm") var norm: NFKGemmaNorm

    let configuration: NFKMLXGemmaConfiguration

    /// The layers a streamed load leaves in the release, read in their turn on every pass; nil where
    /// every layer is held. Introduced in InferKit 0.4.0.
    public internal(set) var layerStream: NFKMLXLayerStream?

    /// The looped depth every pass runs at, or nil for the stock stack. A cache made for one depth serves only
    /// that depth. Introduced in InferKit 0.4.0.
    public internal(set) var loopedDepth: NFKMLXLoopedDepth?

    /// Sets the looped depth, or nil for the stock stack. Throws unless the core starts and ends on whole
    /// periods of the layer kinds and ends before the first layer that shares earlier keys and values.
    /// Introduced in InferKit 0.4.0.
    public func setLoopedDepth(_ depth: NFKMLXLoopedDepth?) throws {
        try depth.map(configuration.validate)
        loopedDepth = depth
    }

    /// The looped depth a pass runs at, the run's (``NFKMLXLoopRun``) over the net's, nil where it runs a single
    /// pass: what a cache for this decoder is made for.
    var activeLoopedDepth: NFKMLXLoopedDepth? { NFKMLXLoopRun.active(over: loopedDepth) }

    /// An empty cache for this decoder at its looped depth.
    func makeCache() -> NFKMLXGemma3Cache {
        NFKMLXGemma3Cache(layerCount: configuration.layerCount, slidingWindow: configuration.slidingWindow,
                          loopedDepth: activeLoopedDepth)
    }

    /// Throws the first failed read of a streamed layer, as ``NFKMLXGemmaNet/verifyStream()`` does.
    /// Introduced in InferKit 0.4.0.
    public func verifyStream() throws {
        if let failure = layerStream?.readFailure {
            throw failure
        }
    }

    init(_ c: NFKMLXGemmaConfiguration) {
        configuration = c
        _embedTokens.wrappedValue = Embedding(embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0 ..< c.layerCount).map {
            NFKGemma4UnifiedBlock(c, kind: c.layerTypes[$0], layer: $0)
        }
        _norm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        super.init()
    }

    /// The hidden state entering the stack, then the state each layer produced, matching the
    /// reference's `output_hidden_states` so the isolation harness can locate a divergence.
    func hiddenStates(_ tokens: MLXArray) -> [MLXArray] {
        var trace = [MLXArray]()
        _ = forward(tokens, trace: &trace)
        return trace
    }

    func callAsFunction(_ tokens: MLXArray) -> MLXArray {
        var trace = [MLXArray]()
        return forward(tokens, trace: &trace)
    }

    /// ``hiddenStates(_:)`` and the logits from one pass, which a streamed decoder reads its release once for.
    func pass(_ tokens: MLXArray) -> (states: [MLXArray], logits: MLXArray) {
        var trace = [MLXArray]()
        let logits = forward(tokens, trace: &trace)
        return (trace, logits)
    }

    /// The scaled token embedding, the main stream a caller splices media soft tokens into. Introduced in
    /// InferKit 0.4.0.
    public func embed(_ tokens: MLXArray) -> MLXArray {
        embedTokens(tokens) * sqrt(Float(configuration.hiddenSize))
    }

    /// The logits over a sequence whose embeddings are supplied, the media soft tokens spliced in, with each
    /// picture's soft tokens numbered by `blocks` (``NFKMLXGemmaCachedPass/blocks(of:media:)``).
    func logits(fromEmbeddings embeddings: MLXArray, tokens: MLXArray, blocks: [Int]? = nil) -> MLXArray {
        var trace = [MLXArray]()
        return forward(embeddings, length: tokens.dim(1), trace: &trace, blocks: blocks)
    }

    /// The final normalized hidden state at every position, and the logits, of the pass
    /// ``logits(fromEmbeddings:tokens:blocks:)`` runs.
    func normalized(fromEmbeddings embeddings: MLXArray, tokens: MLXArray, blocks: [Int]?) -> (hidden: MLXArray, logits: MLXArray) {
        var trace = [MLXArray]()
        let logits = forward(embeddings, length: tokens.dim(1), trace: &trace, blocks: blocks)
        return (trace[trace.count - 1], logits)
    }

    /// The logits `[batch, vocabulary]` at the last of `tokens`, which follow the positions `cache` holds; the
    /// cache takes the new positions. `embeddings`, where given, replace the token embedding, and `blocks`
    /// numbers the media blocks from the first position the cache holds.
    func lastLogits(_ tokens: MLXArray, embeddings: MLXArray? = nil, blocks: [Int]? = nil,
                    cache: NFKMLXGemma3Cache) -> MLXArray {
        var trace = [MLXArray]()
        return forward(embeddings ?? embed(tokens), length: tokens.dim(1), trace: &trace, cache: cache,
                       blocks: blocks)[0..., 0]
    }

    /// The final normalized hidden state `[batch, length, hidden]` of the pass ``lastLogits(_:embeddings:blocks:cache:)``
    /// runs over `tokens` through `cache`.
    func normalized(_ tokens: MLXArray, cache: NFKMLXGemma3Cache) -> MLXArray {
        var trace = [MLXArray]()
        _ = forward(embed(tokens), length: tokens.dim(1), trace: &trace, cache: cache)
        return trace[trace.count - 1]
    }

    /// The tied projection of `hidden`, before the release's logit soft cap.
    func uncappedLogits(_ hidden: MLXArray) -> MLXArray {
        embedTokens.asLinear(hidden)
    }

    private func forward(_ tokens: MLXArray, trace: inout [MLXArray], cache: NFKMLXGemma3Cache? = nil) -> MLXArray {
        forward(embed(tokens), length: tokens.dim(1), trace: &trace, cache: cache)
    }

    /// The pass a drafter reads (``NFKMLXGemma4AssistantNet``): the post-norm hidden state and the logits at every
    /// position of `tokens` `[1, length]`, and the keys and values of the last layer of each kind that computes
    /// its own.
    func assistedPass(_ tokens: MLXArray) -> NFKGemma4TargetPass {
        var trace = [MLXArray]()
        var shared = [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]()
        let logits = forward(embed(tokens), length: tokens.dim(1), trace: &trace, keeping: { shared = $0 })
        return NFKGemma4TargetPass(hidden: trace[trace.count - 1][0], logits: logits[0], shared: shared)
    }

    /// ``assistedPass(_:)`` over `tokens` that follow the positions `cache` holds: the cache takes the new
    /// positions, the hidden state and logits cover them alone, and the keys and values are what each layer's
    /// cache holds after the pass.
    func assistedPass(_ tokens: MLXArray, cache: NFKMLXGemma3Cache) -> NFKGemma4TargetPass {
        var trace = [MLXArray]()
        var shared = [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]()
        let logits = forward(embed(tokens), length: tokens.dim(1), trace: &trace, cache: cache, everyPosition: true,
                             keeping: { shared = $0 })
        return NFKGemma4TargetPass(hidden: trace[trace.count - 1][0], logits: logits[0], shared: shared)
    }

    /// The pass over `embeddings`, through `cache` where one is given; a cached pass projects only its last
    /// position unless `everyPosition` is set.
    private func forward(_ embeddings: MLXArray, length: Int, trace: inout [MLXArray], cache: NFKMLXGemma3Cache? = nil,
                         blocks: [Int]? = nil, everyPosition: Bool = false,
                         keeping: (([NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]) -> Void)? = nil) -> MLXArray {
        let c = configuration

        var hidden = embeddings
        trace.append(hidden)

        let masks = NFKMLXGemmaCachedPass.masks(length: length, cache: cache, window: c.slidingWindow,
                                                blocks: blocks, media: c.mediaAttention)
        let depth = activeLoopedDepth
        precondition(cache == nil || cache?.loopedDepth == depth, "a cache serves the looped depth it was made for")
        // A sharing layer reuses the keys and values of the last non-sharing layer OF ITS OWN KIND.
        var latest = [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]()
        hidden = c.stack(hidden, depth: depth) { index, slot, keepsCache, input in
            let layer = layers[index]
            let kind = c.layerTypes[index]
            let shared = index >= c.firstSharedLayer ? latest[kind] : nil
            guard let (next, keys, values) = NFKMLXLayerStream.run(layerStream, layer: layer, index: index, {
                layer(input, mask: masks.mask(for: kind), shared: shared, cache: cache?.cache(for: kind), layer: slot,
                      keepsCache: keepsCache)
            }, keeping: { [$0.output, $0.keys, $0.values] }) else {
                trace.append(input)
                return nil
            }
            trace.append(next)
            if index < c.firstSharedLayer {
                latest[kind] = (keys, values)
            }
            return next
        }
        cache?.advance(by: length)
        keeping?(latest)
        hidden = norm(hidden)
        if !trace.isEmpty { trace[trace.count - 1] = hidden }
        if cache != nil, !everyPosition {
            hidden = hidden[0..., (length - 1) ..< length]
        }

        var logits = embedTokens.asLinear(hidden)
        if c.finalLogitSoftcap > 0 {
            logits = tanh(logits / c.finalLogitSoftcap) * c.finalLogitSoftcap
        }
        return logits
    }
}

/// Building the unified decoder and reading its configuration.
public extension NFKMLXGemmaLanguage {

    /// Builds a unified decoder network.
    static func makeUnifiedNet(_ configuration: NFKMLXGemmaConfiguration) -> NFKMLXGemma4UnifiedNet {
        NFKMLXGemma4UnifiedNet(configuration)
    }

    /// Reads a released `gemma4_unified_text` `config.json` (the decoder sits under `text_config` in a
    /// multimodal release) into a configuration.
    ///
    /// @discussion The unified decoder is a different architecture from the E-series, so its own model
    /// type is required. The full-attention layers run a wider head (`global_head_dim`, or the width a
    /// `per_layer_config` states) and the proportional rotary; the sliding layers run their own head width and
    /// a plain rotary.
    static func unifiedConfiguration(fromHuggingFace url: URL) throws -> NFKMLXGemmaConfiguration {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) is not a JSON object")
        }
        let text = (json["text_config"] as? [String: Any]) ?? json
        let kind = (text["model_type"] as? String) ?? (json["model_type"] as? String) ?? ""
        guard kind == "gemma4_unified_text" || kind == "gemma4_unified" else {
            throw NFKMLXError.unsupportedConfiguration("this reads a gemma4 unified text decoder, not \(kind)")
        }
        func integer(_ key: String, _ fallback: Int) -> Int { (text[key] as? NSNumber)?.intValue ?? fallback }
        func real(_ key: String, _ fallback: Float) -> Float { (text[key] as? NSNumber)?.floatValue ?? fallback }

        var theta: Float = real("rope_theta", 10_000)
        var globalTheta: Float = 1_000_000
        var globalFactor: Float = 0.25
        if let rope = text["rope_parameters"] as? [String: Any] {
            if let sliding = rope["sliding_attention"] as? [String: Any] {
                theta = (sliding["rope_theta"] as? NSNumber)?.floatValue ?? theta
            }
            if let full = rope["full_attention"] as? [String: Any] {
                globalTheta = (full["rope_theta"] as? NSNumber)?.floatValue ?? globalTheta
                globalFactor = (full["partial_rotary_factor"] as? NSNumber)?.floatValue ?? globalFactor
            }
        }
        let hidden = integer("hidden_size", 3840)
        let heads = integer("num_attention_heads", 16)
        let (globalHeadDimensions, globalKeyValueHeadCount) = try fullAttentionGeometry(
            text, headDimensions: integer("global_head_dim", 512),
            keyValueHeadCount: (text["num_global_key_value_heads"] as? NSNumber)?.intValue)
        var configuration = NFKMLXGemmaConfiguration(
            hiddenSize: hidden,
            layerCount: integer("num_hidden_layers", 48),
            intermediateSize: integer("intermediate_size", 15360),
            vocabularySize: integer("vocab_size", 262_144),
            rmsEpsilon: real("rms_norm_eps", 1e-6),
            headCount: heads,
            keyValueHeadCount: integer("num_key_value_heads", heads),
            globalKeyValueHeadCount: globalKeyValueHeadCount,
            attentionKeyEqualsValue: (text["attention_k_eq_v"] as? NSNumber)?.boolValue ?? false,
            headDimensions: integer("head_dim", hidden / max(heads, 1)),
            globalHeadDimensions: globalHeadDimensions,
            slidingWindow: integer("sliding_window", 1024),
            ropeTheta: theta, globalRopeTheta: globalTheta, globalPartialRotaryFactor: globalFactor,
            perLayerInputSize: 0,
            sharedKeyValueLayers: integer("num_kv_shared_layers", 0),
            finalLogitSoftcap: real("final_logit_softcapping", 0),
            layerTypes: (text["layer_types"] as? [String])?
                .compactMap { NFKMLXGemmaAttentionKind(rawValue: $0) })
        configuration.mediaAttention = try mediaAttention(text, reaching: .blocks)
        return configuration
    }

    /// Loads the unified decoder from a released directory, taking only the language model's tensors.
    static func loadUnifiedWeights(into net: NFKMLXGemma4UnifiedNet, fromDirectory directory: URL,
                                   precision: NFKMLXWeightPrecision = .float32) throws {
        try loadUnifiedWeights(into: net, fromDirectory: directory, precision: precision, residency: .resident)
    }

    /// ``loadUnifiedWeights(into:fromDirectory:precision:)`` streaming, where `streams` allows it, the layers
    /// `residency` plans to leave in the release (``streamedLayers(directory:precision:residency:budget:reserving:)``,
    /// ``NFKMLXGemma4UnifiedNet/layerStream``). Only a caller that checks
    /// ``NFKMLXGemma4UnifiedNet/verifyStream()`` after each pass may pass `streams`.
    internal static func loadUnifiedWeights(into net: NFKMLXGemma4UnifiedNet, fromDirectory directory: URL,
                                            precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                                            streams: Bool = false, budget: Int = NFKMLXResidencyBudget.current(),
                                            reserving reserved: Int = 0) throws {
        if streams {
            let streamed = try streamedLayers(directory: directory, precision: precision, residency: residency,
                                              budget: budget, reserving: reserved)
            if !streamed.isEmpty {
                net.layerStream = try loadStreamedWeights(into: net, layers: net.layers, fromDirectory: directory,
                                                          precision: precision, streamed: streamed)
                return
            }
        }
        let prefix = "model.language_model."
        let mapped = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, remap: {
            $0.hasPrefix(prefix) ? String($0.dropFirst(prefix.count)) : nil
        })
        try NFKMLXWeights.apply(mapped, to: net)
    }
}
