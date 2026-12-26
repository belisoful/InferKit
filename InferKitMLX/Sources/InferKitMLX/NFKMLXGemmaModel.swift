//
//  NFKMLXGemmaModel.swift
//  InferKitMLX
//
//  The Gemma 4 text decoder (`gemma4_text`). A fourth architecture family here, and the one whose
//  distinguishing feature is **per-layer input embeddings**: alongside the ordinary token embedding,
//  every layer receives its own slice of a second, much wider embedding, gated into the residual after
//  the feed-forward. Attention alternates a sliding window with occasional full attention, and the
//  layers past `sharedKeyValueLayers` reuse an earlier layer's keys and values rather than computing
//  their own.
//
//  BUILT, NOT MEASURED. Gemma 4 is not in any released `transformers` (4.57.6 is the newest on PyPI and
//  stops at gemma3n), and the version that supports it requires Python 3.10 while this machine has
//  3.9.6 — so there is no oracle here and no parity record. The verification is structural, and on the
//  same footing as the hybrid decoder's rather than DeepSeek's: this checkpoint is bf16, so a float
//  module's parameters correspond one-to-one with it and the shape comparison is exact.
//
//  Scope: the text decoder. The release is tri-modal — it also carries a vision tower and an audio
//  Conformer — which are separate features, named in a test rather than left unsaid.
//

import Foundation
import MLX
import MLXFast
import MLXNN

/// Whether a layer attends over a window or over everything before it.
public enum NFKMLXGemmaAttentionKind: String, Sendable {
    case sliding = "sliding_attention"
    case full = "full_attention"
}

/// How a Gemma 4 decoder's attention treats the soft tokens of one picture or one video frame, as a release's
/// `use_bidirectional_attention` states it. Introduced in InferKit 0.4.0.
public enum NFKMLXGemmaMediaAttention: Sendable {
    /// Causal on every layer, as for text: the E-series.
    case causal
    /// A picture's soft tokens attend to each other in both directions on the sliding layers, inside the
    /// window, and causally on the full layers: `"vision"` in a `gemma4` release (the 26B-A4B and the 31B).
    case slidingBlocks
    /// A picture's soft tokens attend to each other in both directions on every layer, past the sliding window
    /// too: `"vision"` in a `gemma4_unified` release (the 12B).
    case blocks
}

/// The geometry of a Gemma 4 text decoder.
public struct NFKMLXGemmaConfiguration: Sendable {
    public var hiddenSize: Int
    public var layerCount: Int
    public var intermediateSize: Int
    public var vocabularySize: Int
    public var rmsEpsilon: Float
    public var headCount: Int
    public var keyValueHeadCount: Int
    /// The key-value head count of the FULL-attention layers, which a release that shares keys and
    /// values states separately (`num_global_key_value_heads`). Nil leaves every layer on
    /// `keyValueHeadCount`.
    public var globalKeyValueHeadCount: Int?
    /// Whether a FULL-attention layer reuses its key projection as its value projection. The
    /// checkpoint of such a release carries no `v_proj` on those layers.
    public var attentionKeyEqualsValue: Bool
    public var headDimensions: Int
    /// A FULL-attention layer runs wider heads than a sliding one. The config names this separately
    /// (`global_head_dim`), and using `head_dim` for both makes seven of the layers the wrong size.
    public var globalHeadDimensions: Int
    public var slidingWindow: Int
    /// Rotary base for the sliding layers.
    public var ropeTheta: Float
    /// Rotary base for the FULL-attention layers, which the config states separately.
    public var globalRopeTheta: Float
    /// The fraction of a full-attention head the rotary turns; a sliding head turns entirely.
    public var globalPartialRotaryFactor: Float
    /// The width of each layer's own input embedding.
    public var perLayerInputSize: Int
    /// Layers at or past this index reuse an earlier layer's keys and values.
    public var sharedKeyValueLayers: Int
    /// The feed-forward width in the layers that share keys and values.
    ///
    /// The config does NOT state this. It was read from the released checkpoint: E2B's first fifteen
    /// layers compute their own keys and values with a 6144-wide feed-forward, and the last twenty —
    /// exactly `num_kv_shared_layers` — share them and run 12288 instead. Sharing the cache and
    /// widening the feed-forward go together.
    public var sharedLayerIntermediateSize: Int

    /// The logits are squashed through `tanh` at this scale; 0 disables it.
    public var finalLogitSoftcap: Float
    public var layerTypes: [NFKMLXGemmaAttentionKind]

    /// The row count of the per-layer input embedding, which is a Gemma constant (`vocab_size_per_layer_input`,
    /// 262144) rather than the token vocabulary. The two coincide on the E-series because its token
    /// vocabulary IS 262144, so reading the token vocabulary here was correct there and wrong in general.
    public var perLayerVocabularySize: Int

    /// The number of routed experts, or 0 for a dense feed-forward. The 26B-A4B release turns this on;
    /// every layer then runs a routed branch beside its dense MLP (`enable_moe_block`).
    public var expertCount: Int
    /// The experts each token routes to.
    public var activeExpertCount: Int
    /// The feed-forward width inside each expert, distinct from the dense `intermediateSize`.
    public var moeIntermediateSize: Int

    /// Whether the block runs the routed-expert branch beside its dense feed-forward.
    public var isMixtureOfExperts: Bool { expertCount > 0 }

    /// How the attention treats a picture's soft tokens. Introduced in InferKit 0.4.0.
    public var mediaAttention: NFKMLXGemmaMediaAttention = .causal

    public init(hiddenSize: Int = 1536, layerCount: Int = 35, intermediateSize: Int = 6144,
                vocabularySize: Int = 262_144, rmsEpsilon: Float = 1e-6, headCount: Int = 8,
                keyValueHeadCount: Int = 1, globalKeyValueHeadCount: Int? = nil,
                attentionKeyEqualsValue: Bool = false, headDimensions: Int = 256,
                globalHeadDimensions: Int = 512, slidingWindow: Int = 512,
                ropeTheta: Float = 10_000, globalRopeTheta: Float = 1_000_000,
                globalPartialRotaryFactor: Float = 0.25, perLayerInputSize: Int = 256,
                sharedKeyValueLayers: Int = 20, sharedLayerIntermediateSize: Int? = nil,
                finalLogitSoftcap: Float = 30,
                layerTypes: [NFKMLXGemmaAttentionKind]? = nil,
                perLayerVocabularySize: Int = 262_144,
                expertCount: Int = 0, activeExpertCount: Int = 0, moeIntermediateSize: Int = 0) {
        self.hiddenSize = hiddenSize
        self.layerCount = layerCount
        self.intermediateSize = intermediateSize
        self.vocabularySize = vocabularySize
        self.rmsEpsilon = rmsEpsilon
        self.headCount = headCount
        self.keyValueHeadCount = keyValueHeadCount
        self.globalKeyValueHeadCount = globalKeyValueHeadCount
        self.attentionKeyEqualsValue = attentionKeyEqualsValue
        self.headDimensions = headDimensions
        self.globalHeadDimensions = globalHeadDimensions
        self.slidingWindow = slidingWindow
        self.ropeTheta = ropeTheta
        self.globalRopeTheta = globalRopeTheta
        self.globalPartialRotaryFactor = globalPartialRotaryFactor
        self.perLayerInputSize = perLayerInputSize
        self.sharedKeyValueLayers = sharedKeyValueLayers
        self.sharedLayerIntermediateSize = sharedLayerIntermediateSize ?? (intermediateSize * 2)
        self.finalLogitSoftcap = finalLogitSoftcap
        self.layerTypes = layerTypes ?? Array(repeating: .sliding, count: layerCount)
        self.perLayerVocabularySize = perLayerVocabularySize
        self.expertCount = expertCount
        self.activeExpertCount = activeExpertCount
        self.moeIntermediateSize = moeIntermediateSize
    }

    /// The released `google/gemma-4-E2B-it` text decoder: every fifth layer attends globally.
    public static let e2b = NFKMLXGemmaConfiguration(layerTypes: (0 ..< 35).map { $0 % 5 == 4 ? .full : .sliding })

    /// A tiny mixture-of-experts geometry, matching the `gemma4_moe` reference record. It exercises the
    /// routed branch beside the dense feed-forward without a released checkpoint.
    public static let tinyMixture = NFKMLXGemmaConfiguration(
        hiddenSize: 64, layerCount: 2, intermediateSize: 96, vocabularySize: 131, headCount: 4,
        keyValueHeadCount: 2, headDimensions: 16, globalHeadDimensions: 512, slidingWindow: 64,
        globalPartialRotaryFactor: 0.25, perLayerInputSize: 32, sharedKeyValueLayers: 0,
        finalLogitSoftcap: 0, layerTypes: [.sliding, .full], perLayerVocabularySize: 131,
        expertCount: 6, activeExpertCount: 2, moeIntermediateSize: 48)

    /// A tiny unified-decoder geometry, matching the `gemma4_unified` reference record: the sandwich
    /// block with no per-layer input embedding and no mixture, over a sliding/full layer mix.
    public static let unifiedTiny = NFKMLXGemmaConfiguration(
        hiddenSize: 64, layerCount: 3, intermediateSize: 96, vocabularySize: 131, headCount: 4,
        keyValueHeadCount: 2, headDimensions: 16, globalHeadDimensions: 512, slidingWindow: 64,
        globalPartialRotaryFactor: 0.25, perLayerInputSize: 0, sharedKeyValueLayers: 0,
        finalLogitSoftcap: 0, layerTypes: [.sliding, .sliding, .full])

    /// A tiny geometry whose FULL-attention layer shares its key and value projections
    /// (`attention_k_eq_v`) and runs its own key-value head count, which is what the 26B-A4B, the
    /// 12B unified, and the 31B releases all do. The two counts are set apart so a net that ignores
    /// the override builds the wrong shape rather than the right one by coincidence.
    public static let sharedKeyValueTiny = NFKMLXGemmaConfiguration(
        hiddenSize: 64, layerCount: 2, intermediateSize: 96, vocabularySize: 131, headCount: 4,
        keyValueHeadCount: 2, globalKeyValueHeadCount: 1, attentionKeyEqualsValue: true,
        headDimensions: 16, globalHeadDimensions: 32, slidingWindow: 64,
        globalPartialRotaryFactor: 0.25, perLayerInputSize: 0, sharedKeyValueLayers: 0,
        finalLogitSoftcap: 0, layerTypes: [.sliding, .full], perLayerVocabularySize: 131)

    /// The released `google/gemma-4-12B-it` unified text decoder: every sixth layer attends globally
    /// through one key-value head whose keys are its values, and no layer takes a per-layer input or
    /// shares another layer's keys and values. A picture's positions attend to each other in both
    /// directions (``NFKMLXGemmaMediaAttention/blocks``), as the release's `use_bidirectional_attention` states.
    public static let twelveB: NFKMLXGemmaConfiguration = {
        var configuration = NFKMLXGemmaConfiguration(
            hiddenSize: 3840, layerCount: 48, intermediateSize: 15360, headCount: 16,
            keyValueHeadCount: 8, globalKeyValueHeadCount: 1, attentionKeyEqualsValue: true,
            slidingWindow: 1024, perLayerInputSize: 0, sharedKeyValueLayers: 0,
            layerTypes: (0 ..< 48).map { $0 % 6 == 5 ? .full : .sliding })
        configuration.mediaAttention = .blocks
        return configuration
    }()

    /// The first layer that shares keys and values with an earlier one.
    var firstSharedLayer: Int { layerCount - sharedKeyValueLayers }

    /// The feed-forward width at this depth.
    func intermediateSize(atLayer layer: Int) -> Int {
        layer >= firstSharedLayer ? sharedLayerIntermediateSize : intermediateSize
    }

    /// The length of the stack's repeating pattern of layer kinds: 5 for four sliding layers then one full. A
    /// looped core starts and ends on it.
    var layerPatternPeriod: Int {
        (1 ... Swift.max(1, layerTypes.count)).first { period in
            layerTypes.indices.allSatisfy { layerTypes[$0] == layerTypes[$0 % period] }
        } ?? layerTypes.count
    }

    /// Throws unless `depth`'s core lies inside the stack on whole periods of its layer pattern
    /// (``NFKMLXLoopedDepth/validate(layerCount:period:)``) and ends before the first layer that shares
    /// another's keys and values, whose donors the core's last pass writes.
    func validate(_ depth: NFKMLXLoopedDepth) throws {
        try depth.validate(layerCount: layerCount, period: layerPatternPeriod)
        guard depth.core.upperBound <= firstSharedLayer else {
            throw NFKMLXError.unsupportedConfiguration(
                "the looped core \(depth.core) must end by layer \(firstSharedLayer), where the layers sharing "
                + "earlier keys and values begin")
        }
    }

    /// The kind of the rows each slot of a cache for `depth` stores, nil for a slot of the shared tail, which
    /// stores none: what ``NFKMLXGemma3Cache/rollback(by:kinds:)`` moves.
    func storingSlotKinds(_ depth: NFKMLXLoopedDepth?) -> [NFKMLXGemmaAttentionKind?] {
        (depth?.slotLayers(layerCount: layerCount) ?? Array(0 ..< layerCount)).map {
            $0 < firstSharedLayer ? layerTypes[$0] : nil
        }
    }

    /// The stack's pass from `input`, at `depth` where one is set: `run` runs layer `index` through cache slot
    /// `slot`, keeping what it writes where `keepsCache` is true, and returns nil where a streamed read failed.
    func stack(_ input: MLXArray, depth: NFKMLXLoopedDepth?,
               _ run: (_ index: Int, _ slot: Int, _ keepsCache: Bool, _ hidden: MLXArray) -> MLXArray?) -> MLXArray {
        guard let depth else {
            var hidden = input
            for index in 0 ..< layerCount {
                hidden = run(index, index, true, hidden) ?? hidden
            }
            return hidden
        }
        return depth.run(input, layerCount: layerCount) { index, pass, hidden in
            run(index, depth.slot(layer: index, pass: pass, layerCount: layerCount),
                !depth.core.contains(index) || depth.keepsCache(pass: pass), hidden)
        }
    }

    /// The rotary base a layer of this kind uses.
    func ropeTheta(for kind: NFKMLXGemmaAttentionKind) -> Float {
        kind == .full ? globalRopeTheta : ropeTheta
    }

    /// How many of a head's channels the rotary turns. A sliding head turns entirely; a full head
    /// turns only `globalPartialRotaryFactor` of its width.
    func rotaryDimensions(for kind: NFKMLXGemmaAttentionKind) -> Int {
        kind == .full ? Int(Float(headDimensions(for: kind)) * globalPartialRotaryFactor)
                      : headDimensions(for: kind)
    }

    /// The head width a layer of this kind runs.
    func headDimensions(for kind: NFKMLXGemmaAttentionKind) -> Int {
        kind == .full ? globalHeadDimensions : headDimensions
    }

    /// The key-value head count a layer of this kind runs.
    ///
    /// The separate full-attention count is gated on `attention_k_eq_v`: the reference applies the
    /// override only for a release that also shares the two projections.
    func keyValueHeadCount(for kind: NFKMLXGemmaAttentionKind) -> Int {
        guard kind == .full, attentionKeyEqualsValue, let global = globalKeyValueHeadCount else {
            return keyValueHeadCount
        }
        return global
    }

    /// Whether a layer of this kind reuses its key projection as its value projection.
    func sharesKeyAndValue(for kind: NFKMLXGemmaAttentionKind) -> Bool {
        attentionKeyEqualsValue && kind == .full
    }

    /// The width of the second embedding, which holds every layer's own input.
    var perLayerEmbeddingWidth: Int { layerCount * perLayerInputSize }

    /// Whether the release carries a per-layer input embedding at all.
    ///
    /// The E-series sets `hidden_size_per_layer_input`; the larger releases (the 26B-A4B, the 12B,
    /// the 31B) set it to zero and their checkpoints carry none of the per-layer tensors.
    var hasPerLayerInput: Bool { perLayerInputSize > 0 }
}

/// Gemma 4's normalization: a plain RMS scale, `x · w`, with the weight initialized to one.
///
/// Gemma **3** used `x · (1 + w)`, and assuming Gemma 4 inherited it is what first made this port
/// wrong: the per-layer isolation harness put the divergence at `input_layernorm` on layer 0, whose
/// input was exact. Read the model's own source rather than the family's reputation.
final class NFKGemmaNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let epsilon: Float

    init(dimensions: Int, eps: Float) {
        _weight.wrappedValue = MLXArray.ones([dimensions])
        epsilon = eps
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        NFKReferenceRounding.scaledNorm(x, weight: weight, eps: epsilon)
    }
}

/// Gemma 4 attention: grouped queries, per-head normalization, and a window that most layers use.
final class NFKGemmaAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "k_proj") var keyProjection: Linear
    @ModuleInfo(key: "v_proj") var valueProjection: Linear?
    @ModuleInfo(key: "o_proj") var outputProjection: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: NFKGemmaNorm
    @ModuleInfo(key: "k_norm") var keyNorm: NFKGemmaNorm

    let configuration: NFKMLXGemmaConfiguration
    /// Values are RMS-normalized with NO learned scale, so this carries no parameter and a structural
    /// check cannot see it. It still changes every number the layer produces.
    let valueEpsilon: Float
    let kind: NFKMLXGemmaAttentionKind
    let rope: RoPE
    /// Present only on a full-attention layer, whose rotary is the `proportional` kind.
    let proportionalRope: NFKGemmaRotary?

    init(_ c: NFKMLXGemmaConfiguration, kind: NFKMLXGemmaAttentionKind) {
        configuration = c
        self.kind = kind
        let width = c.headDimensions(for: kind)
        rope = RoPE(dimensions: width, traditional: false, base: c.ropeTheta(for: kind))
        proportionalRope = kind == .full
            ? NFKGemmaRotary(width: width, theta: c.globalRopeTheta,
                             proportion: c.globalPartialRotaryFactor)
            : nil
        inverseFrequencies = proportionalRope?.frequencies
            ?? (0 ..< width / 2).map { 1 / powf(c.ropeTheta(for: kind), Float(2 * $0) / Float(width)) }
        _queryProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.headCount * width, bias: false)
        let keyValueHeads = c.keyValueHeadCount(for: kind)
        _keyProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, keyValueHeads * width, bias: false)
        _valueProjection.wrappedValue = c.sharesKeyAndValue(for: kind)
            ? nil : NFKTrainingLinear(c.hiddenSize, keyValueHeads * width, bias: false)
        _outputProjection.wrappedValue = NFKTrainingLinear(c.headCount * width, c.hiddenSize, bias: false)
        _queryNorm.wrappedValue = NFKGemmaNorm(dimensions: width, eps: c.rmsEpsilon)
        _keyNorm.wrappedValue = NFKGemmaNorm(dimensions: width, eps: c.rmsEpsilon)
        valueEpsilon = c.rmsEpsilon
        super.init()
    }

    /// This layer's rotary inverse frequencies `[width / 2]`, zero past a proportional rotary's turned pairs.
    let inverseFrequencies: [Float]

    /// Applies the rotary at positions from `offset` to the leading channels only, which is what a partial
    /// factor means.
    private func turned(_ x: MLXArray, offset: Int) -> MLXArray {
        if NFKReferenceRounding.isReduced(x) {
            return NFKReferenceRounding.rotary(x, inverseFrequencies: MLXArray(inverseFrequencies), offset: offset)
        }
        if let proportionalRope { return proportionalRope(x, offset: offset) }
        return rope(x, offset: offset)
    }

    /// - Parameters:
    ///   - mask: an additive mask over the keys this pass attends to, the layer kind's
    ///     (``NFKMLXGemmaCachedPass/masks(length:cache:window:blocks:media:)``).
    ///   - shared: keys and values from an earlier layer, for a layer that shares them.
    ///   - cache: the cache of this layer's kind, whose position count is the rotary offset; a layer that
    ///     computes its own keys and values writes them there and attends over everything it retains.
    ///   - layer: the cache slot the layer reads and writes.
    ///   - keepsCache: false for a looped pass that attends through the slot's rows without writing its own
    ///     (``NFKMLXKeyValueCache/peek(slot:keys:values:)``).
    /// - Returns: the attention output and the keys and values this layer used.
    func callAsFunction(_ x: MLXArray, mask: MLXArray?,
                        shared: (keys: MLXArray, values: MLXArray)?,
                        cache: NFKMLXKeyValueCache? = nil, layer: Int = 0, keepsCache: Bool = true)
        -> (output: MLXArray, keys: MLXArray, values: MLXArray) {
        let c = configuration
        let (batch, length) = (x.shape[0], x.shape[1])
        let width = c.headDimensions(for: kind)
        let offset = cache?.offset ?? 0

        var queries = queryNorm(queryProjection(x)
            .reshaped([batch, length, c.headCount, width])).transposed(0, 2, 1, 3)
        queries = turned(queries, offset: offset)

        // A sharing layer reuses an earlier layer's keys and values rather than projecting its own.
        // Its checkpoint still carries k_proj and v_proj; the reference ignores them, so this does too.
        var keys: MLXArray
        var values: MLXArray
        if let shared {
            keys = shared.keys
            values = shared.values
        } else {
            let heads = c.keyValueHeadCount(for: kind)
            let projected = keyProjection(x).reshaped([batch, length, heads, width])
            keys = keyNorm(projected).transposed(0, 2, 1, 3)
            keys = turned(keys, offset: offset)
            // A sharing layer takes the key PROJECTION as its value, before the norm and the rotary.
            var v: MLXArray
            if let valueProjection {
                v = valueProjection(x).reshaped([batch, length, heads, width])
            } else {
                v = projected
            }
            v = NFKReferenceRounding.scaledNorm(v, weight: nil, eps: valueEpsilon)
            values = v.transposed(0, 2, 1, 3)
            if let cache {
                (keys, values) = keepsCache
                    ? cache.update(layer: layer, keys: keys, values: values)
                    : cache.peek(slot: layer, keys: keys, values: values)
            }
        }

        // The masks are built float32, and a `.checkpoint`-precision load makes this a bf16 module;
        // the fused attention refuses a mask that does not promote to its own type, so the mask takes
        // the queries' dtype. Invisible at float32, which is why no float32 run ever raised it.
        let effective = mask.map { $0.asType(queries.dtype) }
        // The queries are already per-head normalized, so the reference attends at scale 1.
        let attended = NFKReferenceRounding.attention(queries: queries, keys: keys, values: values,
                                                      scale: 1, mask: effective)
        let output = outputProjection(attended.transposed(0, 2, 1, 3)
            .reshaped([batch, length, c.headCount * width]))
        return (output, keys, values)
    }
}

/// One decoder layer, including the gate that folds in this layer's own input embedding.
final class NFKGemmaBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKGemmaAttention
    @ModuleInfo(key: "mlp") var feedForward: NFKGemmaFeedForward
    @ModuleInfo(key: "input_layernorm") var inputNorm: NFKGemmaNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: NFKGemmaNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedForwardNorm: NFKGemmaNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedForwardNorm: NFKGemmaNorm
    @ModuleInfo(key: "post_per_layer_input_norm") var postPerLayerNorm: NFKGemmaNorm?
    @ModuleInfo(key: "per_layer_input_gate") var perLayerGate: Linear?
    @ModuleInfo(key: "per_layer_projection") var perLayerProjection: Linear?
    @ParameterInfo(key: "layer_scalar") var layerScalar: MLXArray

    // The routed-expert branch, present only in a mixture release. It runs BESIDE the dense feed-forward
    // and the two are summed; both are normalized separately before the sum, and the sum passes through
    // the dense `post_feedforward_layernorm` as usual.
    @ModuleInfo(key: "router") var router: NFKGemmaRouter?
    @ModuleInfo(key: "experts") var experts: NFKGemmaExperts?
    @ModuleInfo(key: "post_feedforward_layernorm_1") var postFeedForwardNorm1: NFKGemmaNorm?
    @ModuleInfo(key: "post_feedforward_layernorm_2") var postFeedForwardNorm2: NFKGemmaNorm?
    @ModuleInfo(key: "pre_feedforward_layernorm_2") var preFeedForwardNorm2: NFKGemmaNorm?

    let hiddenSize: Int

    init(_ c: NFKMLXGemmaConfiguration, kind: NFKMLXGemmaAttentionKind, layer: Int) {
        hiddenSize = c.hiddenSize
        _attention.wrappedValue = NFKGemmaAttention(c, kind: kind)
        _feedForward.wrappedValue = NFKGemmaFeedForward(
            hiddenSize: c.hiddenSize, intermediateSize: c.intermediateSize(atLayer: layer))
        _inputNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _postAttentionNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _preFeedForwardNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _postFeedForwardNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        if c.hasPerLayerInput {
            _postPerLayerNorm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
            _perLayerGate.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.perLayerInputSize, bias: false)
            _perLayerProjection.wrappedValue = NFKTrainingLinear(c.perLayerInputSize, c.hiddenSize, bias: false)
        }
        _layerScalar.wrappedValue = MLXArray.ones([1])
        if c.isMixtureOfExperts {
            _router.wrappedValue = NFKGemmaRouter(hiddenSize: c.hiddenSize, expertCount: c.expertCount,
                                                  activeExperts: c.activeExpertCount, eps: c.rmsEpsilon)
            _experts.wrappedValue = NFKGemmaExperts(expertCount: c.expertCount, hiddenSize: c.hiddenSize,
                                                    moeIntermediateSize: c.moeIntermediateSize)
            _postFeedForwardNorm1.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
            _postFeedForwardNorm2.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
            _preFeedForwardNorm2.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        }
        super.init()
    }

    func callAsFunction(_ x: MLXArray, perLayerInput: MLXArray?, mask: MLXArray?,
                        shared: (keys: MLXArray, values: MLXArray)?,
                        cache: NFKMLXKeyValueCache? = nil, layer: Int = 0, keepsCache: Bool = true)
        -> (output: MLXArray, keys: MLXArray, values: MLXArray) {
        let (mixed, keys, values) = attention(inputNorm(x), mask: mask, shared: shared, cache: cache, layer: layer,
                                              keepsCache: keepsCache)
        let attended = x + postAttentionNorm(mixed)
        let dense = feedForward(preFeedForwardNorm(attended))
        let combined = mixtureBranch(dense: dense, residual: attended) ?? dense
        let lifted = attended + postFeedForwardNorm(combined)

        // This layer's own slice of the second embedding. The activation sits on the GATE, not on the
        // slice, and the projection's result is added back before the layer's scalar applies.
        var folded = lifted
        if let perLayerInput, let perLayerGate, let perLayerProjection, let postPerLayerNorm {
            let gated = NFKReferenceRounding.geluTanh(perLayerGate(lifted)) * perLayerInput
            folded = lifted + postPerLayerNorm(perLayerProjection(gated))
        }

        // `layer_scalar` scales the WHOLE layer output, not only the folded term.
        return (folded * layerScalar, keys, values)
    }

    /// The routed-expert branch, or nil when this is a dense layer. The router reads the pre-feed-forward
    /// input (`residual`), NOT the normalized one, and the experts read a separately-normalized copy of
    /// it; the two normed halves — the dense feed-forward's and the experts' — are summed.
    private func mixtureBranch(dense: MLXArray, residual: MLXArray) -> MLXArray? {
        guard let router, let experts, let postFeedForwardNorm1, let postFeedForwardNorm2,
              let preFeedForwardNorm2 else {
            return nil
        }
        let denseHalf = postFeedForwardNorm1(dense)
        let flat = residual.reshaped([-1, hiddenSize])
        let (weights, indices) = router(flat)
        let routed = experts(preFeedForwardNorm2(flat), indices: indices, weights: weights)
        let expertHalf = postFeedForwardNorm2(routed.reshaped(residual.shape))
        return denseHalf + expertHalf
    }
}

/// Gemma 4's `proportional` rotary, which the full-attention layers use.
///
/// The frequencies are computed over the WHOLE head width and then truncated: the first
/// `partial_rotary_factor` of the pairs get a real frequency and the rest get **zero**, which is an
/// identity rotation. That is not the same as rotating a contiguous leading slice — with the
/// rotate-half layout a pair is (i, i + width/2), so a quarter-turned 512-wide head turns channels
/// 0…63 and 256…319, not 0…127. Getting that wrong leaves the sliding layers exact and every full
/// layer subtly off, which is what the isolation harness showed at layer 4.
final class NFKGemmaRotary {
    private let cosines: MLXArray
    private let sines: MLXArray
    let width: Int
    /// The inverse frequency of each of the `width / 2` pairs, zero past the turned ones.
    let frequencies: [Float]

    init(width: Int, theta: Float, proportion: Float, maximumPositions: Int = 4096) {
        self.width = width
        let pairs = width / 2
        let turned = Int(proportion * Float(width)) / 2
        var frequencies = [Float](repeating: 0, count: pairs)
        for pair in 0 ..< min(turned, pairs) {
            // The exponent divides by the FULL head width, not by the turned part.
            frequencies[pair] = 1 / powf(theta, Float(2 * pair) / Float(width))
        }
        self.frequencies = frequencies
        let positions = MLXArray((0 ..< maximumPositions).map(Float.init)).reshaped([maximumPositions, 1])
        let angles = positions * MLXArray(frequencies).reshaped([1, pairs])
        cosines = cos(angles)
        sines = sin(angles)
    }

    /// Applies the rotation to `x` shaped `[batch, heads, length, width]`. Positions past the precomputed
    /// table are computed from the same frequencies, so a sequence longer than the table turns as the
    /// table would have turned it.
    func callAsFunction(_ x: MLXArray, offset: Int = 0) -> MLXArray {
        let length = x.shape[2]
        let half = width / 2
        var c: MLXArray
        var s: MLXArray
        if offset + length <= cosines.dim(0) {
            c = cosines[offset ..< (offset + length)]
            s = sines[offset ..< (offset + length)]
        } else {
            let positions = MLXArray((offset ..< (offset + length)).map(Float.init)).reshaped([length, 1])
            let angles = positions * MLXArray(frequencies).reshaped([1, half])
            c = cos(angles)
            s = sin(angles)
        }
        c = c.reshaped([1, 1, length, half])
        s = s.reshaped([1, 1, length, half])
        let first = x[.ellipsis, 0 ..< half]
        let second = x[.ellipsis, half...]
        return concatenated([first * c - second * s, second * c + first * s], axis: -1)
    }
}

/// Gemma's gated feed-forward.
///
/// The same shape as the dense decoder's SwiGLU but with Gemma's own activation: the config names
/// `gelu_pytorch_tanh`, not silu. Reusing the SwiGLU cost the layer 0.99 instead of 1.0, which the
/// isolation harness located to the MLP once attention was exact.
final class NFKGemmaFeedForward: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    init(hiddenSize: Int, intermediateSize: Int) {
        _gate.wrappedValue = NFKTrainingLinear(hiddenSize, intermediateSize, bias: false)
        _up.wrappedValue = NFKTrainingLinear(hiddenSize, intermediateSize, bias: false)
        _down.wrappedValue = NFKTrainingLinear(intermediateSize, hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(NFKReferenceRounding.geluTanh(gate(x)) * up(x))
    }
}

/// `gelu_pytorch_tanh`, which is the activation Gemma names.
func geluApproximate(_ x: MLXArray) -> MLXArray {
    0.5 * x * (1 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
}

/// The Gemma 4 mixture router (the 26B-A4B release). It normalizes without a scale, applies a learned
/// per-channel scale and the `hidden^-0.5` factor, projects to the experts, softmaxes, keeps the top
/// `k`, renormalizes them to sum to one, and multiplies by a learned per-expert scale.
final class NFKGemmaRouter: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    @ParameterInfo(key: "scale") var scale: MLXArray
    @ParameterInfo(key: "per_expert_scale") var perExpertScale: MLXArray
    let epsilon: Float
    let rootSize: Float
    let activeExperts: Int

    init(hiddenSize: Int, expertCount: Int, activeExperts: Int, eps: Float) {
        _proj.wrappedValue = NFKTrainingLinear(hiddenSize, expertCount, bias: false)
        _scale.wrappedValue = MLXArray.ones([hiddenSize])
        _perExpertScale.wrappedValue = MLXArray.ones([expertCount])
        epsilon = eps
        rootSize = 1 / sqrt(Float(hiddenSize))
        self.activeExperts = activeExperts
        super.init()
    }

    /// `x` `[tokens, hidden]` → each expert's score `[tokens, experts]`, in `x`'s type, before the softmax.
    func scores(_ x: MLXArray) -> MLXArray {
        let normed = NFKReferenceRounding.isReduced(x)
            ? NFKReferenceRounding.scaledNorm(x, weight: nil, eps: epsilon)
            : x * rsqrt(mean(x * x, axis: -1, keepDims: true) + epsilon)
        return proj(NFKReferenceRounding.scaled(normed * scale, by: rootSize))
    }

    /// The experts kept in place of the router's own choice; nil keeps its own. The weights are still
    /// this router's, computed for the given experts. See ``NFKReferenceRounding/chosen(_:active:forced:)``.
    var forcedChoice: [[Int32]]?

    /// `x` `[tokens, hidden]` → every expert's probability `[tokens, experts]` in float32, a half-precision
    /// `x`'s by ``NFKReferenceRounding/softmaxProbabilities(_:)``.
    func probabilities(_ x: MLXArray) -> MLXArray {
        let scores = scores(x).asType(.float32)
        return NFKReferenceRounding.isReduced(x) ? NFKReferenceRounding.softmaxProbabilities(scores)
                                                 : softmax(scores, axis: -1, precise: true)
    }

    /// `x` `[tokens, hidden]` → the kept routing weights and expert indices, each `[tokens, k]`.
    func callAsFunction(_ x: MLXArray) -> (weights: MLXArray, indices: MLXArray) {
        // The reference keeps the probabilities, their renormalization, and the per-expert scale in
        // float32, so the weights reach the experts unrounded.
        let probabilities = probabilities(x)
        var chosen = NFKReferenceRounding.chosen(probabilities, active: activeExperts, forced: forcedChoice)
        if forcedChoice == nil {
            // `torch.topk` keeps the experts in descending probability, the order the experts sum them in.
            chosen = takeAlong(chosen, argSort(-takeAlong(probabilities, chosen, axis: -1), axis: -1), axis: -1)
        }
        var weights = takeAlong(probabilities, chosen, axis: -1)
        weights = weights / (NFKReferenceRounding.isReduced(x) ? NFKReferenceRounding.routingSum(weights)
                                                               : weights.sum(axis: -1, keepDims: true))
        weights = weights * take(perExpertScale, chosen, axis: 0).asType(.float32)
        return (weights, chosen)
    }
}

/// The Gemma 4 experts: one fused gate-and-up projection and one down projection, each stored as a
/// stacked `[experts, …]` tensor and dispatched through `gatherMM`. The output is the routing-weighted
/// sum of the selected experts, so the router's weights are applied here rather than by the block. The
/// sum is the one transformers' default `grouped_mm` experts implementation forms, which the reference runs
/// (``NFKReferenceRounding/groupedCombined(_:weights:)``).
final class NFKGemmaExperts: Module, NFKMLXPagedParameters {
    /// Nil where the experts are paged: each projection is then read from ``pagers``.
    @ParameterInfo(key: "gate_up_proj") var gateUp: MLXArray?
    @ParameterInfo(key: "down_proj") var down: MLXArray?
    let moeIntermediateSize: Int
    private(set) var pagers: (gateUp: NFKMLXExpertPager, down: NFKMLXExpertPager)?
    /// The parameters the paged form reads from the release; 0 in the resident form.
    private(set) var pagedParameterCount = 0
    var pagedHeldBytes: Int {
        pagers.map { $0.gateUp.store.heldBytes(group: $0.gateUp.group) + $0.down.store.heldBytes(group: $0.down.group) } ?? 0
    }

    init(expertCount: Int, hiddenSize: Int, moeIntermediateSize: Int) {
        _gateUp.wrappedValue = MLXArray.ones([expertCount, 2 * moeIntermediateSize, hiddenSize])
        _down.wrappedValue = MLXArray.ones([expertCount, hiddenSize, moeIntermediateSize])
        self.moeIntermediateSize = moeIntermediateSize
        super.init()
    }

    /// The paged form: no parameters, both projections read from `store` under `path`, this module's
    /// own key path.
    init(pagedFrom store: NFKMLXExpertStore, path: String, moeIntermediateSize: Int, parameterCount: Int) {
        pagers = (NFKMLXExpertPager(store: store, group: path + ".gate_up_proj"),
                  NFKMLXExpertPager(store: store, group: path + ".down_proj"))
        self.moeIntermediateSize = moeIntermediateSize
        pagedParameterCount = parameterCount
        super.init()
    }

    /// `x` `[tokens, hidden]` with `indices`/`weights` `[tokens, k]` → `[tokens, hidden]`.
    func callAsFunction(_ x: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        let expanded = x.expandedDimensions(axes: [-2, -3])
        let fused = pagers?.gateUp.gatherMM(expanded, experts: indices)
            ?? gatherMM(expanded, gateUp!.swappedAxes(-1, -2), rhsIndices: indices)
        let gate = fused[.ellipsis, 0 ..< moeIntermediateSize]
        let up = fused[.ellipsis, moeIntermediateSize...]
        let activated = NFKReferenceRounding.geluTanh(gate) * up
        let projected = pagers?.down.gatherMM(activated, experts: indices)
            ?? gatherMM(activated, down!.swappedAxes(-1, -2), rhsIndices: indices)
        return NFKReferenceRounding.groupedCombined(projected.squeezed(axis: -2), weights: weights)
    }
}

/// The Gemma 4 text decoder.
public final class NFKMLXGemmaNet: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "embed_tokens_per_layer") var embedPerLayer: Embedding?
    @ModuleInfo(key: "per_layer_model_projection") var perLayerModelProjection: Linear?
    @ModuleInfo(key: "per_layer_projection_norm") var perLayerProjectionNorm: NFKGemmaNorm?
    @ModuleInfo(key: "layers") var layers: [NFKGemmaBlock]
    @ModuleInfo(key: "norm") var norm: NFKGemmaNorm

    let configuration: NFKMLXGemmaConfiguration

    /// The routed experts of a paged load, which the mixture layers read in place of parameters; nil
    /// where every expert is resident. Introduced in InferKit 0.4.0.
    public internal(set) var expertStore: NFKMLXExpertStore?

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

    /// Throws the first failed read of a streamed layer. Every pass after a failed read skips every
    /// layer, so a caller holding a streamed decoder checks after each pass. Nothing is thrown where
    /// every layer is held. Introduced in InferKit 0.4.0.
    public func verifyStream() throws {
        if let failure = layerStream?.readFailure {
            throw failure
        }
    }

    init(_ c: NFKMLXGemmaConfiguration) {
        configuration = c
        _embedTokens.wrappedValue = Embedding(embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        if c.hasPerLayerInput {
            _embedPerLayer.wrappedValue = Embedding(embeddingCount: c.perLayerVocabularySize,
                                                    dimensions: c.perLayerEmbeddingWidth)
            _perLayerModelProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.perLayerEmbeddingWidth, bias: false)
            _perLayerProjectionNorm.wrappedValue = NFKGemmaNorm(dimensions: c.perLayerInputSize,
                                                                eps: c.rmsEpsilon)
        }
        _layers.wrappedValue = (0 ..< c.layerCount).map {
            NFKGemmaBlock(c, kind: c.layerTypes[$0], layer: $0)
        }
        _norm.wrappedValue = NFKGemmaNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        super.init()
    }

    /// The hidden state entering the stack, then the state each layer produced.
    ///
    /// The reference's `output_hidden_states` has the same shape, so comparing them one at a time says
    /// WHICH layer first diverges — which a whole-model cosine cannot.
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

    /// The scaled token embedding, the main stream a caller splices multimodal soft tokens into
    /// before calling ``logits(fromEmbeddings:tokens:)``.
    public func embed(_ tokens: MLXArray) -> MLXArray {
        embedTokens(tokens) * sqrt(Float(configuration.hiddenSize))
    }

    /// The logits over a sequence whose main embeddings are supplied directly — the multimodal path,
    /// where the vision and audio soft tokens have already replaced the placeholder embeddings. The
    /// per-layer input identity still comes from `tokens` (the placeholders read as the pad token),
    /// while the context projection reads the supplied embeddings, as the reference does.
    public func logits(fromEmbeddings embeddings: MLXArray, tokens: MLXArray) -> MLXArray {
        var trace = [MLXArray]()
        return forward(embeddings, tokens: tokens, trace: &trace)
    }

    /// ``logits(fromEmbeddings:tokens:)`` with each picture's soft tokens numbered by `blocks`
    /// (``NFKMLXGemmaCachedPass/blocks(of:media:)``), which the configuration's ``NFKMLXGemmaMediaAttention`` reads.
    func logits(fromEmbeddings embeddings: MLXArray, tokens: MLXArray, blocks: [Int]?) -> MLXArray {
        var trace = [MLXArray]()
        return forward(embeddings, tokens: tokens, trace: &trace, blocks: blocks)
    }

    /// The final normalized hidden state at every position, and the logits, of the pass
    /// ``logits(fromEmbeddings:tokens:blocks:)`` runs.
    func normalized(fromEmbeddings embeddings: MLXArray, tokens: MLXArray, blocks: [Int]?) -> (hidden: MLXArray, logits: MLXArray) {
        var trace = [MLXArray]()
        let logits = forward(embeddings, tokens: tokens, trace: &trace, blocks: blocks)
        return (trace[trace.count - 1], logits)
    }

    private func forward(_ tokens: MLXArray, trace: inout [MLXArray]) -> MLXArray {
        return forward(embed(tokens), tokens: tokens, trace: &trace)
    }

    /// Each layer's per-layer input `[batch, length, layers, width]`, or nil for a release without one.
    /// The context projection is scaled DOWN by the model width, reshaped per layer, and normalized
    /// before it meets the token's own slice of the second embedding; the sum is scaled by 1/sqrt(2).
    func perLayerInputs(embeddings: MLXArray, tokens: MLXArray) -> MLXArray? {
        guard let embedPerLayer, let perLayerModelProjection, let perLayerProjectionNorm else { return nil }
        let c = configuration
        let (batch, length) = (tokens.shape[0], tokens.shape[1])
        let identity = (embedPerLayer(tokens) * sqrt(Float(c.perLayerInputSize)))
            .reshaped([batch, length, c.layerCount, c.perLayerInputSize])
        let projected = perLayerProjectionNorm(
            NFKReferenceRounding.scaled(perLayerModelProjection(embeddings), by: 1 / sqrt(Float(c.hiddenSize)))
                .reshaped([batch, length, c.layerCount, c.perLayerInputSize]))
        return NFKReferenceRounding.scaled(projected + identity, by: 1 / sqrt(Float(2)))
    }

    /// The logits at the last position alone `[batch, vocabulary]`, which is what a decoding step reads:
    /// the tied projection then runs over one row rather than the whole sequence. Introduced in InferKit 0.4.0.
    func lastLogits(_ tokens: MLXArray) -> MLXArray {
        var trace = [MLXArray]()
        return forward(embed(tokens), tokens: tokens, trace: &trace, lastPositionOnly: true)[0..., 0]
    }

    /// The logits `[batch, vocabulary]` at the last of `tokens`, which follow the positions `cache` holds; the
    /// cache takes the new positions. `embeddings`, where given, replace the token embedding, as
    /// ``logits(fromEmbeddings:tokens:)``'s do, and `blocks` numbers the media blocks from the first position the
    /// cache holds.
    func lastLogits(_ tokens: MLXArray, embeddings: MLXArray? = nil, blocks: [Int]? = nil,
                    cache: NFKMLXGemma3Cache) -> MLXArray {
        var trace = [MLXArray]()
        return forward(embeddings ?? embed(tokens), tokens: tokens, trace: &trace, lastPositionOnly: true,
                       cache: cache, blocks: blocks)[0..., 0]
    }

    /// The final normalized hidden state `[batch, length, hidden]` of the pass ``lastLogits(_:embeddings:blocks:cache:)``
    /// runs over `tokens` through `cache`.
    func normalized(_ tokens: MLXArray, cache: NFKMLXGemma3Cache) -> MLXArray {
        var trace = [MLXArray]()
        _ = forward(embed(tokens), tokens: tokens, trace: &trace, lastPositionOnly: true, cache: cache)
        return trace[trace.count - 1]
    }

    /// The tied projection of `hidden`, before the release's logit soft cap.
    func uncappedLogits(_ hidden: MLXArray) -> MLXArray {
        embedTokens.asLinear(hidden)
    }

    /// The pass a drafter reads (``NFKMLXGemma4AssistantNet``): the post-norm hidden state and the logits at every
    /// position of `tokens` `[1, length]`, and the keys and values of the last layer of each kind that computes
    /// its own.
    func assistedPass(_ tokens: MLXArray) -> NFKGemma4TargetPass {
        var trace = [MLXArray]()
        var shared = [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]()
        let logits = forward(embed(tokens), tokens: tokens, trace: &trace, keeping: { shared = $0 })
        return NFKGemma4TargetPass(hidden: trace[trace.count - 1][0], logits: logits[0], shared: shared)
    }

    /// ``assistedPass(_:)`` over `tokens` that follow the positions `cache` holds: the cache takes the new
    /// positions, the hidden state and logits cover them alone, and the keys and values are what each layer's
    /// cache holds after the pass.
    func assistedPass(_ tokens: MLXArray, cache: NFKMLXGemma3Cache) -> NFKGemma4TargetPass {
        var trace = [MLXArray]()
        var shared = [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]()
        let logits = forward(embed(tokens), tokens: tokens, trace: &trace, cache: cache, keeping: { shared = $0 })
        return NFKGemma4TargetPass(hidden: trace[trace.count - 1][0], logits: logits[0], shared: shared)
    }

    /// The logits of `tokens` `[1, length]` after the positions `cache` holds, at the last position alone where
    /// `lastPositionOnly`, and the residual stream entering each of `layers`, concatenated
    /// `[1, length, layers.count · hidden]`: the states an EAGLE-3 draft reads. The cache takes the new positions.
    func capturedPass(_ tokens: MLXArray, cache: NFKMLXGemma3Cache, capturing layers: [Int],
                      lastPositionOnly: Bool) -> (logits: MLXArray, states: MLXArray) {
        var trace = [MLXArray]()
        let logits = forward(embed(tokens), tokens: tokens, trace: &trace, tracing: Set(layers),
                             lastPositionOnly: lastPositionOnly, cache: cache)
        return (logits, concatenated(layers.map { trace[$0] }, axis: -1))
    }

    /// `tracing` names the trace entries to keep; the others hold an empty placeholder, so the pass retains
    /// only the states a caller reads. Nil keeps every entry.
    private func forward(_ embeddings: MLXArray, tokens: MLXArray, trace: inout [MLXArray], tracing: Set<Int>? = nil,
                         lastPositionOnly: Bool = false, cache: NFKMLXGemma3Cache? = nil,
                         blocks: [Int]? = nil,
                         keeping: (([NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]) -> Void)? = nil) -> MLXArray {
        let c = configuration
        let length = tokens.shape[1]

        // The main stream is the supplied embeddings (already scaled, with any multimodal soft tokens
        // spliced in); the per-layer identity is the token's own slice of the second embedding.
        var hidden = embeddings
        let normalized = perLayerInputs(embeddings: embeddings, tokens: tokens)
        let placeholder = MLXArray(Float(0))
        func record(_ state: MLXArray, into trace: inout [MLXArray]) {
            trace.append(tracing.map { $0.contains(trace.count) } ?? true ? state : placeholder)
        }

        record(hidden, into: &trace)
        let masks = NFKMLXGemmaCachedPass.masks(length: length, cache: cache, window: c.slidingWindow,
                                                blocks: blocks, media: c.mediaAttention)
        let depth = activeLoopedDepth
        precondition(cache == nil || cache?.loopedDepth == depth, "a cache serves the looped depth it was made for")
        // The sharing layers reuse the keys and values of the LAST non-sharing layer OF THEIR OWN
        // KIND: a sliding layer shares with the last sliding one, a full layer with the last full one.
        var latest = [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)]()
        hidden = c.stack(hidden, depth: depth) { index, slot, keepsCache, input in
            let layer = layers[index]
            let kind = c.layerTypes[index]
            let shared = index >= c.firstSharedLayer ? latest[kind] : nil
            guard let (next, keys, values) = NFKMLXLayerStream.run(layerStream, layer: layer, index: index, {
                layer(input, perLayerInput: normalized?[0..., 0..., index], mask: masks.mask(for: kind), shared: shared,
                      cache: cache?.cache(for: kind), layer: slot, keepsCache: keepsCache)
            }, keeping: { [$0.output, $0.keys, $0.values] }) else {
                record(input, into: &trace)
                return nil
            }
            record(next, into: &trace)
            if index < c.firstSharedLayer {
                latest[kind] = (keys, values)
            }
            return next
        }
        cache?.advance(by: length)
        keeping?(latest)
        hidden = norm(hidden)
        // The reference records its LAST hidden state after the final normalization, so the trace
        // matches its convention rather than ending on the raw last-layer output.
        if !trace.isEmpty && tracing.map({ $0.contains(trace.count - 1) }) ?? true {
            trace[trace.count - 1] = hidden
        }
        if lastPositionOnly {
            hidden = hidden[0..., (length - 1) ..< length]
        }

        // Tied embeddings, then the soft cap the release applies to its logits.
        var logits = embedTokens.asLinear(hidden)
        if c.finalLogitSoftcap > 0 {
            logits = NFKReferenceRounding.wide(logits / c.finalLogitSoftcap) { tanh($0) } * c.finalLogitSoftcap
        }
        return logits
    }
}

/// Building the decoder and reading a release's configuration.
@objc(NFKMLXGemmaLanguage)
public final class NFKMLXGemmaLanguage: NSObject {

    static func makeNet(_ configuration: NFKMLXGemmaConfiguration = .e2b) -> NFKMLXGemmaNet {
        NFKMLXGemmaNet(configuration)
    }

    /// A causal mask that additionally forbids anything older than `window`.
    static func windowMask(_ length: Int, window: Int) -> MLXArray {
        let rows = MLXArray(0 ..< length).reshaped([length, 1])
        let columns = MLXArray(0 ..< length).reshaped([1, length])
        // Inside the window and not in the future.
        let recent = MLX.where(columns .> (rows - window), MLXArray(Float(1)), MLXArray(Float(0)))
        let causal = MLX.where(columns .<= rows, MLXArray(Float(1)), MLXArray(Float(0)))
        return MLX.where((recent * causal) .> 0, MLXArray(Float(0)), MLXArray(Float(-1e9)))
    }

    /// Reads a released `config.json`, whose decoder sits under `text_config` in a multimodal release.
    public static func configuration(fromHuggingFace url: URL) throws -> NFKMLXGemmaConfiguration {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) is not a JSON object")
        }
        let text = (json["text_config"] as? [String: Any]) ?? json
        let kind = (text["model_type"] as? String) ?? (json["model_type"] as? String) ?? ""
        // The exact type, not the prefix: `gemma4_unified_text` (the 12B) is a different architecture,
        // and a prefix guard would load its weights into this stack and produce fluent nonsense — the
        // trap the dense Qwen reader is hardened against.
        guard kind == "gemma4_text" || kind == "gemma4" else {
            throw NFKMLXError.unsupportedConfiguration("this reads a gemma4 text decoder, not \(kind)")
        }
        func integer(_ key: String, _ fallback: Int) -> Int { (text[key] as? NSNumber)?.intValue ?? fallback }
        func real(_ key: String, _ fallback: Float) -> Float { (text[key] as? NSNumber)?.floatValue ?? fallback }

        // A mixture release (`enable_moe_block`, the 26B-A4B) runs a routed branch beside every layer's
        // dense feed-forward. The dense sizes carry the expert fields nulled, so the flag is what
        // distinguishes them; when it is off the experts stay 0 and the block is dense.
        let mixture = (text["enable_moe_block"] as? NSNumber)?.boolValue ?? false
        let expertCount = mixture ? integer("num_experts", 0) : 0
        let activeExpertCount = mixture ? integer("top_k_experts", 0) : 0
        let moeIntermediateSize = mixture ? integer("moe_intermediate_size", 0) : 0

        // The two layer kinds carry their own rotary settings, which is what `rope_parameters` splits.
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

        let (globalHeadDimensions, globalKeyValueHeadCount) = try fullAttentionGeometry(
            text, headDimensions: integer("global_head_dim", 512),
            keyValueHeadCount: (text["num_global_key_value_heads"] as? NSNumber)?.intValue)

        var configuration = NFKMLXGemmaConfiguration(
            hiddenSize: integer("hidden_size", 1536),
            layerCount: integer("num_hidden_layers", 35),
            intermediateSize: integer("intermediate_size", 6144),
            vocabularySize: integer("vocab_size", 262_144),
            rmsEpsilon: real("rms_norm_eps", 1e-6),
            headCount: integer("num_attention_heads", 8),
            keyValueHeadCount: integer("num_key_value_heads", 1),
            globalKeyValueHeadCount: globalKeyValueHeadCount,
            attentionKeyEqualsValue: (text["attention_k_eq_v"] as? NSNumber)?.boolValue ?? false,
            headDimensions: integer("head_dim", 256),
            globalHeadDimensions: globalHeadDimensions,
            slidingWindow: integer("sliding_window", 512),
            ropeTheta: theta,
            globalRopeTheta: globalTheta,
            globalPartialRotaryFactor: globalFactor,
            perLayerInputSize: integer("hidden_size_per_layer_input", 256),
            sharedKeyValueLayers: integer("num_kv_shared_layers", 20),
            sharedLayerIntermediateSize: (text["use_double_wide_mlp"] as? NSNumber)?.boolValue == false
                ? integer("intermediate_size", 6144) : nil,
            finalLogitSoftcap: real("final_logit_softcapping", 30),
            layerTypes: (text["layer_types"] as? [String])?
                .compactMap { NFKMLXGemmaAttentionKind(rawValue: $0) },
            perLayerVocabularySize: integer("vocab_size_per_layer_input", 262_144),
            expertCount: expertCount, activeExpertCount: activeExpertCount,
            moeIntermediateSize: moeIntermediateSize)
        configuration.mediaAttention = try mediaAttention(text, reaching: .slidingBlocks)
        return configuration
    }

    /// The media attention a decoder's `use_bidirectional_attention` states: `reaching` for `"vision"`, causal
    /// where it is absent or null. `"all"`, the bidirectional encoder's setting, is refused.
    static func mediaAttention(_ text: [String: Any], reaching: NFKMLXGemmaMediaAttention) throws -> NFKMLXGemmaMediaAttention {
        switch text["use_bidirectional_attention"] as? String {
        case nil:
            return .causal
        case "vision":
            return reaching
        case let other?:
            throw NFKMLXError.unsupportedConfiguration("a Gemma 4 decoder attends bidirectionally over pictures alone, not \(other)")
        }
    }

    /// The checkpoint key a parameter of this module corresponds to.
    static func referenceKey(for parameter: String) -> String { "model.language_model." + parameter }

    /// Loads the decoder from a released directory, taking only the language model's tensors.
    ///
    /// The release is tri-modal, so most of it is the vision and audio towers; they are skipped rather
    /// than loaded, and a strict apply then proves the decoder's own set is complete.
    ///
    /// Reads a sharded release as well as a single-file one. E2B ships one `model.safetensors`, and
    /// every larger size splits across a shard index, so a loader reading only the single file covers
    /// the smallest model and nothing else.
    static func loadWeights(into net: NFKMLXGemmaNet, fromDirectory directory: URL,
                            precision: NFKMLXWeightPrecision = .float32,
                            skipping skipped: (String) -> Bool = { _ in false }) throws {
        let prefix = "model.language_model."
        var mapped = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, remap: {
            $0.hasPrefix(prefix) && !skipped($0) ? String($0.dropFirst(prefix.count)) : nil
        })
        mapped += sharedLayerPlaceholders(for: net, provided: Set(mapped.map(\.0)),
                                          dtype: mapped.first?.1.dtype ?? .float32)
        try NFKMLXWeights.apply(mapped, to: net)
    }

    /// Zeros for the key and value projections and key norms of the layers that share an earlier layer's
    /// keys and values, where the release leaves them out. A shared layer attends with the earlier layer's
    /// keys and values and never reads its own, so Google's releases store them and releases saved by
    /// transformers 5.15 and later (LTX-2.5's prompt enhancer) drop them.
    static func sharedLayerPlaceholders(for net: NFKMLXGemmaNet, provided: Set<String>,
                                        dtype: DType) -> [(String, MLXArray)] {
        let c = net.configuration
        guard c.firstSharedLayer < c.layerCount else { return [] }
        let parameters = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        return (c.firstSharedLayer ..< c.layerCount).flatMap { index in
            ["k_proj.weight", "v_proj.weight", "k_norm.weight"].compactMap { name -> (String, MLXArray)? in
                let key = "layers.\(index).self_attn.\(name)"
                guard !provided.contains(key), let parameter = parameters[key] else { return nil }
                return (key, MLXArray.zeros(parameter.shape, dtype: dtype))
            }
        }
    }

    /// Loads the decoder with its routed experts held as `residency` plans them. The 26B-A4B mixture
    /// stores each projection stacked in the module's own layout, so an expert pages as the release
    /// stores it.
    ///
    /// @discussion A dense decoder has no experts. Where `streams` allows it, it streams the layers
    /// `residency` plans to leave in the release (``streamedLayers(directory:precision:residency:budget:reserving:)``,
    /// ``NFKMLXGemmaNet/layerStream``); otherwise it loads resident under every residency. Only a caller
    /// that checks ``NFKMLXGemmaNet/verifyStream()`` after each pass may pass `streams`. A mixture never
    /// streams.
    static func loadWeights(into net: NFKMLXGemmaNet, fromDirectory directory: URL,
                            precision: NFKMLXWeightPrecision, residency: NFKMLXResidency, streams: Bool = false,
                            besides: Int = 0, budget: Int = NFKMLXResidencyBudget.current(),
                            reserving reserved: Int = 0) throws {
        if streams, net.configuration.expertCount == 0 {
            let streamed = try streamedLayers(directory: directory, precision: precision, residency: residency,
                                              budget: budget, reserving: reserved, besides: besides)
            if !streamed.isEmpty {
                net.layerStream = try loadStreamedWeights(into: net, layers: net.layers, fromDirectory: directory,
                                                          precision: precision, streamed: streamed)
                return
            }
        }
        let prefix = "model.language_model."
        net.expertStore = try NFKMLXExpertInventory.load(
            directory: directory, precision: precision, residency: residency,
            classify: NFKMLXExpertInventory.stacked(projections: ["gate_up_proj", "down_proj"]) {
                $0.hasPrefix(prefix) ? String($0.dropFirst(prefix.count)) : nil
            },
            install: { store in
                try net.layers.enumerated().flatMap { index, block in
                    guard let experts = block.experts, let count = experts.gateUp?.dim(0) else {
                        return [(group: String, experts: Int, parts: [String])]()
                    }
                    let path = "layers.\(index).experts"
                    let paged = NFKGemmaExperts(pagedFrom: store, path: path,
                                                moeIntermediateSize: experts.moeIntermediateSize,
                                                parameterCount: (experts.gateUp?.size ?? 0) + (experts.down?.size ?? 0))
                    try block.update(modules: ModuleChildren.unflattened([("experts", paged)]), verify: .noUnusedKeys)
                    return [(path + ".gate_up_proj", count, ["weight"]), (path + ".down_proj", count, ["weight"])]
                }
            },
            load: { try loadWeights(into: net, fromDirectory: directory, precision: precision, skipping: $0) })
    }

    /// The decoder's module key for a release tensor: the key without `model.language_model.`, or nil
    /// for a tensor of the vision or audio tower.
    static func decoderKey(of key: String) -> String? {
        key.hasPrefix("model.language_model.") ? String(key.dropFirst("model.language_model.".count)) : nil
    }

    /// The decoder layers a dense Gemma 4 release's load leaves in the release under `residency`, as
    /// ``NFKMLXLayerStream/plannedLayers(residency:budget:footprint:fitsWhole:)`` plans them; empty where it
    /// holds them all. `reserved` is what something held beside the decoder takes from the check a
    /// resident load makes; `budget` already leaves it out. `besides` is what the caller holds beside the
    /// decoder from the same release, such as the vision and audio towers, which the plan counts with the
    /// decoder's fixed bytes.
    static func streamedLayers(directory: URL, precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                               budget: Int = NFKMLXResidencyBudget.current(), reserving reserved: Int = 0,
                               besides: Int = 0) throws -> Set<Int> {
        try NFKMLXLayerStream.plannedLayers(residency: residency, budget: budget, footprint: {
            let decoder = try NFKMLXLayerStream.footprint(
                directory: directory, precision: precision, includes: { decoderKey(of: $0) != nil },
                layerOf: { decoderKey(of: $0).flatMap { NFKMLXLayerStream.layer(ofDecoderName: $0) }?.layer })
            return NFKMLXStageFootprint(bytes: decoder.bytes + besides, layerBytes: decoder.layerBytes)
        }, fitsWhole: {
            try NFKMLXReleaseWeights.verifyFits(inDirectory: directory, precision: precision, reserve: reserved)
        })
    }

    /// Loads a dense Gemma 4 release into `net`, whose decoder layers are `layers`, with its `streamed`
    /// layers left in the release and every other decoder tensor held, and returns the stream that reads
    /// the streamed layers in their turn on every pass, primed.
    static func loadStreamedWeights(into net: Module, layers: [Module], fromDirectory directory: URL,
                                    precision: NFKMLXWeightPrecision, streamed: Set<Int>) throws -> NFKMLXLayerStream? {
        guard let vacated = try NFKMLXLayerStream.vacating(streamed, of: layers, prefix: "layers.", directory: directory,
                                                           precision: precision, layerOf: { key in
            decoderKey(of: key).flatMap { NFKMLXLayerStream.layer(ofDecoderName: $0) }
        }) else { return nil }
        let held: (String) -> String? = { key in
            guard let name = decoderKey(of: key) else { return nil }
            return NFKMLXLayerStream.layer(ofDecoderName: name).map { streamed.contains($0.layer) } == true ? nil : name
        }
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, remap: held)
        try NFKMLXWeights.apply(arrays + vacated.placeholders, to: net, verifyShapes: true)
        vacated.stream.prime()
        return vacated.stream
    }
}

extension NFKMLXGemmaLanguage {

    /// The full-attention layers' head width and key-value head count: `headDimensions` and
    /// `keyValueHeadCount` (the release's `global_head_dim` and `num_global_key_value_heads`) unless a
    /// `per_layer_config` states them.
    ///
    /// @discussion Releases written by transformers 5.16 state the full-attention layers' head width, and in
    /// the larger sizes their key-value head count, per layer, where transformers reads them. A Gemma 4 decoder
    /// builds one geometry for every full-attention layer, so the overrides must name exactly those layers,
    /// each with one head width and, where any states it, one key-value head count.
    static func fullAttentionGeometry(_ text: [String: Any], headDimensions: Int,
                                      keyValueHeadCount: Int?) throws -> (headDimensions: Int, keyValueHeadCount: Int?) {
        guard let perLayer = text["per_layer_config"] as? [String: Any], !perLayer.isEmpty else {
            return (headDimensions, keyValueHeadCount)
        }
        let overrides = perLayer.compactMapValues { $0 as? [String: Any] }
        let widths = Set(overrides.values.compactMap { ($0["head_dim"] as? NSNumber)?.intValue })
        let keyValueHeads = overrides.values.map { ($0["num_key_value_heads"] as? NSNumber)?.intValue }
        let fullLayers = (text["layer_types"] as? [String]).map { types in
            Set(types.indices.filter { types[$0] == NFKMLXGemmaAttentionKind.full.rawValue })
        }
        guard overrides.count == perLayer.count, widths.count == 1,
              overrides.values.allSatisfy({ $0["head_dim"] != nil
                  && Set($0.keys).isSubset(of: ["head_dim", "num_key_value_heads"]) }),
              Set(keyValueHeads).count == 1,
              fullLayers.map({ Set(perLayer.keys.compactMap { Int($0) }) == $0 }) ?? true,
              let width = widths.first else {
            throw NFKMLXError.unsupportedConfiguration(
                "this decoder reads per-layer overrides of the full-attention head width and key-value head count only, not \(perLayer)")
        }
        return (width, (keyValueHeads.first ?? nil) ?? keyValueHeadCount)
    }
}
