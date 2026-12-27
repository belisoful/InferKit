//
//  NFKMLXLanguageModel.swift
//  InferKitMLX
//
//  A decoder-only transformer for on-device text generation, in `MLXNN`. This is the capability the
//  package was missing: the core runs a Core ML language model and the Foundation Models companion
//  wraps Apple's system model, but nothing here ran a Qwen or Llama through MLX.
//
//  The architecture is the modern dense decoder — grouped-query attention with rotary embeddings, a
//  SwiGLU feed-forward, and RMS normalization throughout — which is what Qwen3 and Llama both are.
//  They differ in a configuration, not in structure: Qwen3 normalizes queries and keys per head and
//  ties its embeddings on the smaller sizes, Llama does neither.
//
//  Module keys are the Hugging Face names (`model.layers.N.self_attn.q_proj`), so a released
//  checkpoint loads with no key remapping at all.
//

import Foundation
import MLX
import MLXFast
import MLXNN
import MLXRandom

/// Where a half-precision decoder forward rounds, by the implementation its release is published for.
/// Introduced in InferKit 0.4.0.
public enum NFKMLXHalfPrecisionPlacement: Sendable, Equatable {
    /// As torch rounds: `NFKReferenceRounding`'s rotary, attention, and SiLU, the placement a
    /// transformers release is measured at.
    case torch
    /// As mlx_lm runs: MLX's fused rotary and attention, and `silu(gate) · up` compiled as mlx_lm's
    /// `swiglu` is. An mlx_lm rotary scaling table is computed as mlx_lm computes it.
    case mlx
}

/// The geometry of a decoder-only language model.
public struct NFKMLXLanguageConfiguration: Sendable {
    public var hiddenSize: Int
    public var layerCount: Int
    public var headCount: Int
    /// Key/value heads. Fewer than `headCount` is grouped-query attention, which every current
    /// release uses: the keys and values are shared across a group of query heads.
    public var keyValueHeadCount: Int
    public var headDimensions: Int
    public var intermediateSize: Int
    public var vocabularySize: Int
    public var ropeTheta: Float
    public var rmsEpsilon: Float
    /// Whether the output projection reuses the embedding matrix, as the smaller Qwen3 sizes do.
    public var tiesWordEmbeddings: Bool
    /// Whether queries and keys are RMS-normalized per head before the rotary embedding, which Qwen3
    /// does and Llama does not. A checkpoint carries `q_norm`/`k_norm` weights exactly when it applies.
    public var normalizesQueryAndKey: Bool
    /// Whether queries and keys are RMS-normalized per head AFTER the rotary embedding, which Hunyuan's
    /// dense decoder does under the checkpoint names `query_layernorm` and `key_layernorm`. Introduced in
    /// InferKit 0.4.0.
    public var normalizesRotatedQueryAndKey: Bool = false
    /// Whether the attention projections carry biases (Qwen2 does; Qwen3 does not).
    public var attentionBias: Bool
    /// The rotary scaling the release declares, or `nil` for none. Read from the checkpoint's own
    /// `rope_scaling`; see ``NFKMLXRoPEScaling``.
    public var ropeScaling: NFKMLXRoPEScaling?
    /// How many of each head's channels the rotary embedding turns, or `nil` for all of them. Fewer
    /// than ``headDimensions`` is partial rotary (Phi rotates the first `partial_rotary_factor · head_dim`
    /// channels and passes the rest through unrotated). Defaulting to the full head keeps every model
    /// that does not set it byte-identical.
    public var rotaryDimensions: Int?
    /// Each layer's sliding window, or nil for full attention; empty when every layer attends fully.
    ///
    /// @discussion gpt-oss alternates a 128-position sliding window with full attention, and Mistral
    /// releases that state `sliding_window` band every layer to it. A sliding layer keeps every key in
    /// the cache and masks the ones further back than its window, so the cache accounting is unchanged
    /// and only what the layer sees differs. A pass whose positions all fall inside the window
    /// attends as a full layer does.
    public var slidingWindows: [Int?] = []
    /// Whether every head carries a learned attention SINK: one extra softmax logit that drains
    /// probability mass and contributes no value (gpt-oss). The softmax is written out for it.
    public var attentionSinks: Bool = false
    /// Whether the output projection carries a bias (gpt-oss does; ``attentionBias`` covers the
    /// query, key, and value projections).
    public var outputProjectionBias: Bool = false
    /// Whether the router carries a bias (gpt-oss).
    public var routerBias: Bool = false
    /// gpt-oss's expert form, or nil for the plain SwiGLU experts: a fused `gate_up_proj` whose even
    /// columns are the gate and odd columns the up projection, biases on both projections, the gate
    /// clamped above at `limit`, the up clamped to `±limit`, and `(up + 1) · gate · sigmoid(alpha · gate)`.
    public var clampedSwiGLU: NFKMLXClampedSwiGLU?
    /// Whether each RMSNorm multiplies by its weight in float32 and rounds once to the input's type, as
    /// gpt-oss's reference does. The other families round the normalized value first, as Llama's does;
    /// the two differ only below float32. Introduced in InferKit 0.4.0.
    public var normWeightInFloat32: Bool = false
    /// The release's `model_type`, or nil for a configuration built in code. Introduced in InferKit 0.4.0.
    public var modelType: String?
    /// The positions the release states it was trained to (`max_position_embeddings`), or nil when it
    /// states none. Introduced in InferKit 0.4.0.
    public var maximumPositions: Int?
    /// How a half-precision forward rounds its rotary embedding, attention, and gated activation:
    /// `torch` for a transformers release, `mlx` for an mlx_lm quantized release, which the loader sets
    /// from the release's `config.json`. Introduced in InferKit 0.4.0.
    public var halfPrecisionPlacement: NFKMLXHalfPrecisionPlacement = .torch

    public init(hiddenSize: Int = 1024, layerCount: Int = 28, headCount: Int = 16,
                keyValueHeadCount: Int = 8, headDimensions: Int = 128, intermediateSize: Int = 3072,
                vocabularySize: Int = 151_936, ropeTheta: Float = 1_000_000, rmsEpsilon: Float = 1e-6,
                tiesWordEmbeddings: Bool = true, normalizesQueryAndKey: Bool = true,
                attentionBias: Bool = false) {
        self.hiddenSize = hiddenSize
        self.layerCount = layerCount
        self.headCount = headCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDimensions = headDimensions
        self.intermediateSize = intermediateSize
        self.vocabularySize = vocabularySize
        self.ropeTheta = ropeTheta
        self.rmsEpsilon = rmsEpsilon
        self.tiesWordEmbeddings = tiesWordEmbeddings
        self.normalizesQueryAndKey = normalizesQueryAndKey
        self.attentionBias = attentionBias
    }

    /// A preset with the `model_type` and `max_position_embeddings` its release's `config.json` states,
    /// so it equals what the reader makes of that file in every stored field.
    private static func released(_ configuration: NFKMLXLanguageConfiguration, modelType: String,
                                 maximumPositions: Int) -> NFKMLXLanguageConfiguration {
        var configuration = configuration
        configuration.modelType = modelType
        configuration.maximumPositions = maximumPositions
        return configuration
    }

    /// The released `Qwen/Qwen3-0.6B` geometry.
    public static let qwen3_0_6B = released(NFKMLXLanguageConfiguration(), modelType: "qwen3", maximumPositions: 40_960)

    /// The released `Qwen/Qwen3-1.7B` geometry.
    public static let qwen3_1_7B = released(NFKMLXLanguageConfiguration(
        hiddenSize: 2048, layerCount: 28, headCount: 16, keyValueHeadCount: 8,
        headDimensions: 128, intermediateSize: 6144), modelType: "qwen3", maximumPositions: 40_960)

    /// The released `Qwen/Qwen3-4B` geometry.
    public static let qwen3_4B = released(NFKMLXLanguageConfiguration(
        hiddenSize: 2560, layerCount: 36, headCount: 32, keyValueHeadCount: 8,
        headDimensions: 128, intermediateSize: 9728), modelType: "qwen3", maximumPositions: 40_960)

    /// The released `Qwen/Qwen3-8B` geometry. Its embeddings are not tied.
    public static let qwen3_8B = released(NFKMLXLanguageConfiguration(
        hiddenSize: 4096, layerCount: 36, headCount: 32, keyValueHeadCount: 8,
        headDimensions: 128, intermediateSize: 12288, tiesWordEmbeddings: false),
        modelType: "qwen3", maximumPositions: 40_960)

    /// The released `Qwen/Qwen3-14B` geometry: 5120 wide over 40 layers of 40 heads, untied.
    public static let qwen3_14B = released(NFKMLXLanguageConfiguration(
        hiddenSize: 5120, layerCount: 40, headCount: 40, keyValueHeadCount: 8,
        headDimensions: 128, intermediateSize: 17408, tiesWordEmbeddings: false),
        modelType: "qwen3", maximumPositions: 40_960)

    /// The released `Qwen/Qwen3-32B` geometry, the largest dense size: 5120 wide over 64 layers of 64
    /// heads, untied. Its 32.8 billion parameters are 66 GB at float32 and 33 GB at the released bf16,
    /// so a 32 GB machine runs it only quantized.
    public static let qwen3_32B = released(NFKMLXLanguageConfiguration(
        hiddenSize: 5120, layerCount: 64, headCount: 64, keyValueHeadCount: 8,
        headDimensions: 128, intermediateSize: 25600, tiesWordEmbeddings: false),
        modelType: "qwen3", maximumPositions: 40_960)

    /// The released `mistralai/Mistral-Small-3.1/3.2-24B` decoder geometry, which is the text stack of
    /// a `Mistral3ForConditionalGeneration` release and what FLUX.2 [dev] reads for conditioning.
    ///
    /// @discussion Its head width is stated rather than implied: 5120 over 32 heads divides to 160,
    /// while the release sets `head_dim` 128, so the attention projections are 4096 wide and narrower
    /// than the residual. The 24 billion parameters are 48 GB at the released bf16, above what a 32 GB
    /// machine holds, so the structural check reads the released headers and the numeric check runs a
    /// small configuration of the same shape.
    public static let mistralSmall3 = released(NFKMLXLanguageConfiguration(
        hiddenSize: 5120, layerCount: 40, headCount: 32, keyValueHeadCount: 8,
        headDimensions: 128, intermediateSize: 32768, vocabularySize: 131_072,
        ropeTheta: 1_000_000_000, rmsEpsilon: 1e-5, tiesWordEmbeddings: false,
        normalizesQueryAndKey: false), modelType: "mistral", maximumPositions: 131_072)

    /// How many experts each feed-forward holds, or 0 for the dense feed-forward.
    ///
    /// @discussion A mixture of experts replaces one wide feed-forward with many narrow ones and a
    /// router that sends each token to ``activeExpertCount`` of them, so a token's cost is the
    /// active experts' width while the model's capacity is all of them. Qwen3-MoE and Mixtral are
    /// this decoder with an expert feed-forward; nothing else about the block changes.
    public var expertCount: Int = 0
    /// How many experts the router selects per token.
    public var activeExpertCount: Int = 0
    /// Each expert's intermediate width, which is the `intermediate_size` of a Mixtral release and
    /// the `moe_intermediate_size` of a Qwen3-MoE release.
    public var expertIntermediateSize: Int = 0
    /// Whether the selected experts' routing weights are renormalized to sum to one
    /// (`norm_topk_prob`). Mixtral always does; Qwen3-MoE says so in its config; Qwen2-MoE's
    /// releases leave it off.
    public var normalizesExpertWeights: Bool = true
    /// The width of the SHARED expert every token runs beside the routed ones, or 0 for none.
    ///
    /// @discussion Qwen2-MoE (Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B) adds one dense SwiGLU of this width
    /// to every layer, gated by `sigmoid(shared_expert_gate(x))`, and sums it with the routed experts'
    /// output. Qwen3-MoE and Mixtral have none.
    public var sharedExpertIntermediateSize: Int = 0
    /// Whether a scalar sigmoid gate scales the shared expert's output (Qwen2-MoE). hy_v3 adds its
    /// shared expert ungated. Introduced in InferKit 0.4.0.
    public var gatesSharedExpert: Bool = true
    /// How many leading layers keep the dense feed-forward at ``intermediateSize`` in a
    /// mixture-of-experts stack (hy_v3's `first_k_dense_replace`); 0 routes every layer. Introduced in
    /// InferKit 0.4.0.
    public var denseLeadingLayerCount: Int = 0
    /// hy_v3's router, or nil for the softmax router.
    ///
    /// @discussion The router scores each expert with a sigmoid of its float32 logit, the logit taken
    /// from the float32 hidden state. A learned per-expert bias (`expert_bias`) shifts the scores for
    /// the choice alone. The kept scores are renormalized to sum to one and multiplied by this scale
    /// (`router_scaling_factor`). Introduced in InferKit 0.4.0.
    public var sigmoidRouterScale: Float?
    /// Whether the routed experts' weighted outputs sum in float32 and round once at half precision, as
    /// transformers 5's `grouped_mm` experts implementation combines them, where the eager loop rounds each
    /// product and each add in ascending expert order. hy_v3 is read under transformers 5, whose default
    /// dispatches `grouped_mm`. Introduced in InferKit 0.4.0.
    public var sumsExpertsInFloat32: Bool = false

    /// Whether the feed-forward is a mixture of experts.
    public var isMixtureOfExperts: Bool { expertCount > 0 }

    /// A small configuration that runs with random weights, for tests.
    public static let tiny = NFKMLXLanguageConfiguration(
        hiddenSize: 64, layerCount: 2, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
        intermediateSize: 128, vocabularySize: 512, ropeTheta: 10_000)

    /// The tiny configuration with a mixture-of-experts feed-forward, for tests.
    public static let tinyMixture: NFKMLXLanguageConfiguration = {
        var configuration = tiny
        configuration.expertCount = 8
        configuration.activeExpertCount = 2
        configuration.expertIntermediateSize = 32
        return configuration
    }()
}

/// The keys and values a layer has already computed, so a step attends to the whole prefix without
/// recomputing it.
///
/// Generation is quadratic without this and linear with it: the cache is what makes a token cost one
/// step's work rather than the whole sequence's.
///
/// @discussion The rows live in a buffer that grows in blocks, with a cursor at each end, so a step
/// writes into space that is already there. Concatenating instead would copy the whole cache on every
/// token, which turns decoding back into quadratic work in a place that exists to avoid exactly that.
///
/// **A window bounds it.** `NFKMLXKeyValueCache(layerCount:window:)` keeps at most `window` positions:
/// the oldest are dropped as new ones arrive, so memory stops growing with the conversation. That is a
/// real change to what the model reads, and it is only free when the model's own attention is
/// windowed at the same width. For a model with full attention it is a deliberate approximation —
/// the model stops seeing the beginning of its context — so it is off unless asked for.
public final class NFKMLXKeyValueCache {

    /// The affine quantization a cache stores its keys and values under.
    ///
    /// @discussion Quantizing the cache shrinks what stays resident — a token's key and value fall
    /// from a float per element to `bits` — which is what lets the context grow further before the
    /// cache, rather than the weights, becomes the ceiling. It changes storage, not positions, so the
    /// offset, window, and mask accounting are identical to an unquantized cache; a step dequantizes
    /// the retained span back to the model's precision on read. `bits` is one of ``supportedBits``, and
    /// `groupSize` is one of ``supportedGroupSizes`` that divides the head dimension; ``validate(headDimensions:)``
    /// checks all three.
    public struct Quantization: Sendable, Equatable {
        /// The axis a key's quantization groups run along.
        ///
        /// @discussion A value is grouped along the head dimension either way: one position, one
        /// set of groups. A key can be grouped the same way (`headDimension`) or along the SEQUENCE
        /// (`sequence`): each channel's keys over `groupSize` consecutive positions share a scale,
        /// which is KIVI's observation. Keys carry per-channel outliers, and a per-position group has
        /// to span them, so at 4 bits the small channels lose their precision. Measured on Qwen3-0.6B
        /// (`testTheKeyValueQuantizationAxisDiagnostic`) the keys' 4-bit reconstruction error falls
        /// from 0.133 per position to 0.045 per channel, while the values barely differ by axis; end
        /// to end over a 132-token prompt (`testThePerChannelKeyCacheOnQwen3`), 8-bit per-channel keys
        /// reproduce the float cache (last-logit cosine 0.99997, the greedy continuation 24/24) where
        /// 8-bit per-position keys read 0.994, and 4-bit per-channel keys read what 8-bit per-position
        /// keys do. `sequence` is therefore the default. Positions that have not yet filled a group
        /// stay in full precision until they do, so a short prompt costs no precision at all.
        public enum KeyAxis: Sendable, Equatable {
            case headDimension
            case sequence
        }
        public let bits: Int
        public let groupSize: Int
        public let keyAxis: KeyAxis
        public init(bits: Int = 8, groupSize: Int = 64, keyAxis: KeyAxis = .sequence) {
            self.bits = bits
            self.groupSize = groupSize
            self.keyAxis = keyAxis
        }
        var groupsKeysAlongTheSequence: Bool { keyAxis == .sequence }

        /// The bit widths MLX's affine quantization packs to. Introduced in InferKit 0.4.0.
        public static let supportedBits = [2, 3, 4, 5, 6, 8]
        /// The group sizes MLX's affine quantization takes. Introduced in InferKit 0.4.0.
        public static let supportedGroupSizes = [32, 64, 128]

        /// Throws `NFKMLXError.unsupportedConfiguration` for a bit width or a group size MLX does not take,
        /// and for a group size that does not divide `headDimensions`.
        ///
        /// @discussion MLX stops the process on each of the three, so a backend validates before it builds
        /// a cache. Introduced in InferKit 0.4.0.
        public func validate(headDimensions: Int) throws {
            guard Self.supportedBits.contains(bits) else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the key-value cache quantizes to 2, 3, 4, 5, 6, or 8 bits, and the request asks for \(bits)")
            }
            guard Self.supportedGroupSizes.contains(groupSize) else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the key-value cache's quantization group size is 32, 64, or 128, and the request asks for \(groupSize)")
            }
            guard headDimensions % groupSize == 0 else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the key-value cache's quantization group size \(groupSize) does not divide the model's head dimension \(headDimensions)")
            }
        }
    }

    /// The most positions the cache retains, or `nil` for an unbounded one.
    public let window: Int?

    /// The quantization the cache stores under, or `nil` to keep keys and values in full precision.
    public let quantization: Quantization?

    /// TOTAL positions ever appended, which is NOT the retained count once a window starts dropping
    /// them. This is the rotary offset a step needs: a token's angle depends on where it actually is
    /// in the sequence, not on where it sits in the buffer.
    public private(set) var offset = 0

    private var keys: [MLXArray?]
    private var values: [MLXArray?]
    /// The scale/bias buffers a quantized cache keeps beside the packed keys and values. Nil for an
    /// unquantized cache, and the bias buffers stay nil when the quantization mode carries none.
    private var keyScales: [MLXArray?]
    private var keyBiases: [MLXArray?]
    private var valueScales: [MLXArray?]
    private var valueBiases: [MLXArray?]
    /// Per-channel key storage (`keyAxis == .sequence`): completed groups of `groupSize` positions,
    /// packed along the sequence as `[batch, heads, headDimension, groups · wordsPerGroup]` beside
    /// their scales and biases `[batch, heads, headDimension, groups]`, and the positions of the
    /// unfinished group in full precision as `[batch, heads, residual, headDimension]`.
    private var keyGroups: [MLXArray?]
    private var keyGroupScales: [MLXArray?]
    private var keyGroupBiases: [MLXArray?]
    private var keyResidual: [MLXArray?]
    /// The retained group span as `[start, end)`, and how many positions of the first retained group
    /// a window has already dropped.
    private var groupStarts: [Int]
    private var groupEnds: [Int]
    private var groupSkips: [Int]
    /// The precision the model computes in, captured on the first append so the dequantized span is
    /// handed back at the type the fused attention expects.
    private var storedDType: DType = .float32
    /// The retained span of each layer's buffer, as `[start, end)`.
    private var starts: [Int]
    private var ends: [Int]

    /// Rows are added in blocks so that a steady decode compacts rarely rather than every step.
    private static let growthBlock = 256

    public init(layerCount: Int, window: Int? = nil, quantization: Quantization? = nil) {
        precondition(window.map { $0 > 1 } ?? true, "a window keeps more than one position")
        self.window = window
        self.quantization = quantization
        keys = Array(repeating: nil, count: layerCount)
        values = Array(repeating: nil, count: layerCount)
        keyScales = Array(repeating: nil, count: layerCount)
        keyBiases = Array(repeating: nil, count: layerCount)
        valueScales = Array(repeating: nil, count: layerCount)
        valueBiases = Array(repeating: nil, count: layerCount)
        keyGroups = Array(repeating: nil, count: layerCount)
        keyGroupScales = Array(repeating: nil, count: layerCount)
        keyGroupBiases = Array(repeating: nil, count: layerCount)
        keyResidual = Array(repeating: nil, count: layerCount)
        groupStarts = Array(repeating: 0, count: layerCount)
        groupEnds = Array(repeating: 0, count: layerCount)
        groupSkips = Array(repeating: 0, count: layerCount)
        starts = Array(repeating: 0, count: layerCount)
        ends = Array(repeating: 0, count: layerCount)
    }

    /// Rows a layer currently holds.
    public func retainedLength(layer: Int = 0) -> Int { ends[layer] - starts[layer] }

    /// Whether a window has dropped the oldest positions of a layer that holds rows, so the cache no
    /// longer holds the sequence from its start. A slot a cache shared between layer kinds leaves
    /// empty is not counted.
    var hasDroppedPositions: Bool {
        ends.indices.contains { retainedLength(layer: $0) > 0 && retainedLength(layer: $0) < offset }
    }

    /// Every array the cache holds for `layer`.
    func arrays(layer: Int) -> [MLXArray] {
        [keys, values, keyScales, keyBiases, valueScales, valueBiases,
         keyGroups, keyGroupScales, keyGroupBiases, keyResidual].compactMap { $0[layer] }
    }

    /// The bytes the cache's arrays occupy, their unused capacity included.
    var allocatedBytes: Int {
        [keys, values, keyScales, keyBiases, valueScales, valueBiases,
         keyGroups, keyGroupScales, keyGroupBiases, keyResidual]
            .reduce(0) { total, layers in total + layers.reduce(0) { $0 + ($1?.nbytes ?? 0) } }
    }

    /// How many cached positions a forward pass of more than one token will attend to, which is what
    /// its mask has to be built against.
    ///
    /// @discussion With a window this is the retained length AFTER the trim the next update performs,
    /// so it is smaller than ``offset``. A mask built against the absolute offset would be wider than
    /// the keys it is applied to.
    public var maskCacheLength: Int {
        let retained = ends.isEmpty ? 0 : retainedLength(layer: 0)
        guard let window else { return retained }
        return Swift.min(retained, window - 1)
    }

    /// Drops the oldest rows so at most `window - 1` precede the incoming ones.
    ///
    /// @discussion Trimming to one short of the window means a single-token step reads exactly
    /// `window` positions and needs no sliding mask: everything retained is something it may attend
    /// to. The trim moves a cursor and copies nothing.
    private func trimForAppend(layer: Int) {
        guard let window else { return }
        let excess = retainedLength(layer: layer) - (window - 1)
        guard excess > 0 else { return }
        starts[layer] += excess
        if let quantization, quantization.groupsKeysAlongTheSequence {
            dropOldestPerChannelKeys(layer: layer, count: excess, groupSize: quantization.groupSize)
        }
    }

    /// Makes room for `extra` more rows, compacting the retained span to the front when the buffer
    /// has run out at the end.
    private func ensureCapacity(layer: Int, extra: Int, like sample: MLXArray) -> Bool {
        let capacity = keys[layer]?.dim(2) ?? 0
        if ends[layer] + extra <= capacity { return false }

        let retained = retainedLength(layer: layer)
        let needed = retained + extra
        let blocks = (needed + Self.growthBlock - 1) / Self.growthBlock
        let target = blocks * Self.growthBlock

        let shape = [sample.dim(0), sample.dim(1), target, sample.dim(3)]
        let grownKeys = MLXArray.zeros(shape, dtype: sample.dtype)
        let grownValues = MLXArray.zeros(shape, dtype: sample.dtype)
        if let existingKeys = keys[layer], let existingValues = values[layer], retained > 0 {
            grownKeys[0..., 0..., 0 ..< retained, 0...] =
                existingKeys[0..., 0..., starts[layer] ..< ends[layer], 0...]
            grownValues[0..., 0..., 0 ..< retained, 0...] =
                existingValues[0..., 0..., starts[layer] ..< ends[layer], 0...]
        }
        keys[layer] = grownKeys
        values[layer] = grownValues
        starts[layer] = 0
        ends[layer] = retained
        return true
    }

    func update(layer: Int, keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        trimForAppend(layer: layer)
        guard let quantization else {
            let length = newKeys.dim(2)
            _ = ensureCapacity(layer: layer, extra: length, like: newKeys)

            let start = ends[layer]
            keys[layer]![0..., 0..., start ..< (start + length), 0...] = newKeys
            values[layer]![0..., 0..., start ..< (start + length), 0...] = newValues
            ends[layer] += length

            return (keys[layer]![0..., 0..., starts[layer] ..< ends[layer], 0...],
                    values[layer]![0..., 0..., starts[layer] ..< ends[layer], 0...])
        }
        return updateQuantized(layer: layer, quantization, keys: newKeys, values: newValues)
    }

    /// The quantized append: the incoming rows are packed once, stored in the block-growing buffers
    /// beside their scales and biases, and the retained span dequantized back for attention. The
    /// packing is per-row along the head dimension, so a row slots in exactly as a float row does.
    private func updateQuantized(layer: Int, _ quantization: Quantization,
                                 keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        storedDType = newKeys.dtype
        let (bits, groupSize) = (quantization.bits, quantization.groupSize)
        let perChannelKeys = quantization.groupsKeysAlongTheSequence
        let packedKeyRows = perChannelKeys ? nil : quantized(newKeys, groupSize: groupSize, bits: bits)
        let (packedValues, scaledValues, biasedValues) = quantized(newValues, groupSize: groupSize, bits: bits)
        let length = newValues.dim(2)
        let batch = packedValues.dim(0), heads = packedValues.dim(1)

        if ends[layer] + length > (values[layer]?.dim(2) ?? 0) {
            let retained = retainedLength(layer: layer)
            let blocks = (retained + length + Self.growthBlock - 1) / Self.growthBlock
            let target = blocks * Self.growthBlock
            if let (packedKeys, scaledKeys, biasedKeys) = packedKeyRows {
                keys[layer] = grown(keys[layer], layer: layer, target: target, batch: batch, heads: heads,
                                    lastDim: packedKeys.dim(3), dtype: .uint32)
                keyScales[layer] = grown(keyScales[layer], layer: layer, target: target, batch: batch, heads: heads,
                                         lastDim: scaledKeys.dim(3), dtype: scaledKeys.dtype)
                keyBiases[layer] = biasedKeys.map { grown(keyBiases[layer], layer: layer, target: target, batch: batch,
                                                          heads: heads, lastDim: $0.dim(3), dtype: $0.dtype) }
            }
            values[layer] = grown(values[layer], layer: layer, target: target, batch: batch, heads: heads,
                                  lastDim: packedValues.dim(3), dtype: .uint32)
            valueScales[layer] = grown(valueScales[layer], layer: layer, target: target, batch: batch, heads: heads,
                                       lastDim: scaledValues.dim(3), dtype: scaledValues.dtype)
            valueBiases[layer] = biasedValues.map { grown(valueBiases[layer], layer: layer, target: target, batch: batch,
                                                          heads: heads, lastDim: $0.dim(3), dtype: $0.dtype) }
            starts[layer] = 0
            ends[layer] = retained
        }

        let rows = ends[layer] ..< (ends[layer] + length)
        if let (packedKeys, scaledKeys, biasedKeys) = packedKeyRows {
            keys[layer]![0..., 0..., rows, 0...] = packedKeys
            keyScales[layer]![0..., 0..., rows, 0...] = scaledKeys
            if let biasedKeys { keyBiases[layer]![0..., 0..., rows, 0...] = biasedKeys }
        }
        values[layer]![0..., 0..., rows, 0...] = packedValues
        valueScales[layer]![0..., 0..., rows, 0...] = scaledValues
        if let biasedValues { valueBiases[layer]![0..., 0..., rows, 0...] = biasedValues }
        ends[layer] += length

        let span = starts[layer] ..< ends[layer]
        let outKeys: MLXArray
        if perChannelKeys {
            outKeys = appendPerChannelKeys(layer: layer, newKeys, groupSize: groupSize, bits: bits)
        } else {
            outKeys = dequantized(keys[layer]![0..., 0..., span, 0...],
                                  scales: keyScales[layer]![0..., 0..., span, 0...],
                                  biases: keyBiases[layer].map { $0[0..., 0..., span, 0...] },
                                  groupSize: groupSize, bits: bits, dtype: storedDType)
        }
        let outValues = dequantized(values[layer]![0..., 0..., span, 0...],
                                    scales: valueScales[layer]![0..., 0..., span, 0...],
                                    biases: valueBiases[layer].map { $0[0..., 0..., span, 0...] },
                                    groupSize: groupSize, bits: bits, dtype: storedDType)
        return (outKeys, outValues)
    }

    // MARK: Keys grouped along the sequence

    /// Groups are added to the packed buffer in blocks so a steady decode compacts rarely.
    private static let groupGrowthBlock = 16

    /// Appends `newKeys` to the residual, packs every completed group of `groupSize` positions along
    /// the sequence, and returns the retained keys in position order.
    ///
    /// @discussion Packing a group means turning its `[batch, heads, groupSize, headDimension]`
    /// positions into `[batch, heads, headDimension, groupSize]`, so each channel's `groupSize` values
    /// are the last axis and share one scale. The packed buffer keeps every group's words side by side
    /// along that axis, so the retained groups dequantize in one call however many there are.
    private func appendPerChannelKeys(layer: Int, _ newKeys: MLXArray, groupSize: Int, bits: Int) -> MLXArray {
        var pending = keyResidual[layer].map { concatenated([$0, newKeys], axis: 2) } ?? newKeys
        let count = pending.dim(2)
        let complete = count / groupSize
        if complete > 0 {
            let batch = pending.dim(0), heads = pending.dim(1), headDimension = pending.dim(3)
            let grouped = pending[0..., 0..., 0 ..< complete * groupSize, 0...]
                .reshaped([batch, heads, complete, groupSize, headDimension])
                .transposed(0, 1, 4, 2, 3)
                .reshaped([batch, heads, headDimension, complete * groupSize])
            let (packed, scales, biases) = quantized(grouped, groupSize: groupSize, bits: bits)
            let words = packed.dim(3) / complete
            ensureGroupCapacity(layer: layer, extra: complete, packed: packed, scales: scales, biases: biases,
                                words: words)
            let start = groupEnds[layer]
            keyGroups[layer]![0..., 0..., 0..., (start * words) ..< ((start + complete) * words)] = packed
            keyGroupScales[layer]![0..., 0..., 0..., start ..< (start + complete)] = scales
            if let biases { keyGroupBiases[layer]![0..., 0..., 0..., start ..< (start + complete)] = biases }
            groupEnds[layer] += complete
            pending = pending[0..., 0..., (complete * groupSize) ..< count, 0...]
        }
        keyResidual[layer] = pending.dim(2) > 0 ? pending : nil
        return retainedPerChannelKeys(layer: layer, groupSize: groupSize, bits: bits)
    }

    /// The retained keys of a per-channel layer in position order: the packed groups dequantized and
    /// turned back to `[batch, heads, positions, headDimension]`, less what a window dropped from the
    /// first group, then the full-precision residual.
    private func retainedPerChannelKeys(layer: Int, groupSize: Int, bits: Int) -> MLXArray {
        var parts = [MLXArray]()
        let groups = groupEnds[layer] - groupStarts[layer]
        if groups > 0 {
            var positions = dequantizedGroups(layer: layer, groupStarts[layer] ..< groupEnds[layer],
                                              groupSize: groupSize, bits: bits)
            if groupSkips[layer] > 0 {
                positions = positions[0..., 0..., groupSkips[layer]..., 0...]
            }
            parts.append(positions)
        }
        if let residual = keyResidual[layer] { parts.append(residual) }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 2)
    }

    /// The groups in `range` dequantized to `[batch, heads, range.count · groupSize, headDimension]`.
    private func dequantizedGroups(layer: Int, _ range: Range<Int>, groupSize: Int, bits: Int) -> MLXArray {
        let words = groupSize * bits / 32
        let flat = dequantized(keyGroups[layer]![0..., 0..., 0..., (range.lowerBound * words) ..< (range.upperBound * words)],
                               scales: keyGroupScales[layer]![0..., 0..., 0..., range],
                               biases: keyGroupBiases[layer].map { $0[0..., 0..., 0..., range] },
                               groupSize: groupSize, bits: bits, dtype: storedDType)
        return flat.transposed(0, 1, 3, 2)
    }

    /// Makes room for `extra` more groups, compacting the retained ones to the front of a larger
    /// buffer when the current one has run out.
    private func ensureGroupCapacity(layer: Int, extra: Int, packed: MLXArray, scales: MLXArray,
                                     biases: MLXArray?, words: Int) {
        let capacity = keyGroupScales[layer]?.dim(3) ?? 0
        if groupEnds[layer] + extra <= capacity { return }
        let retained = groupEnds[layer] - groupStarts[layer]
        let blocks = (retained + extra + Self.groupGrowthBlock - 1) / Self.groupGrowthBlock
        let target = blocks * Self.groupGrowthBlock
        let batch = packed.dim(0), heads = packed.dim(1), headDimension = packed.dim(2)

        func grownGroups(_ existing: MLXArray?, perGroup: Int, dtype: DType) -> MLXArray {
            let fresh = MLXArray.zeros([batch, heads, headDimension, target * perGroup], dtype: dtype)
            if let existing, retained > 0 {
                fresh[0..., 0..., 0..., 0 ..< (retained * perGroup)] =
                    existing[0..., 0..., 0..., (groupStarts[layer] * perGroup) ..< (groupEnds[layer] * perGroup)]
            }
            return fresh
        }
        keyGroups[layer] = grownGroups(keyGroups[layer], perGroup: words, dtype: .uint32)
        keyGroupScales[layer] = grownGroups(keyGroupScales[layer], perGroup: 1, dtype: scales.dtype)
        keyGroupBiases[layer] = biases.map { grownGroups(keyGroupBiases[layer], perGroup: 1, dtype: $0.dtype) }
        groupStarts[layer] = 0
        groupEnds[layer] = retained
    }

    /// Drops the oldest `count` positions of a per-channel layer: whole groups by moving the start
    /// cursor, a partial group by remembering how much of it is gone, and finally the residual.
    private func dropOldestPerChannelKeys(layer: Int, count: Int, groupSize: Int) {
        var remaining = count
        while remaining > 0, groupEnds[layer] > groupStarts[layer] {
            let held = groupSize - groupSkips[layer]
            if remaining >= held {
                groupStarts[layer] += 1
                groupSkips[layer] = 0
                remaining -= held
            } else {
                groupSkips[layer] += remaining
                remaining = 0
            }
        }
        if remaining > 0, let residual = keyResidual[layer] {
            let kept = residual.dim(2) - remaining
            keyResidual[layer] = kept > 0 ? residual[0..., 0..., remaining..., 0...] : nil
        }
    }

    /// Discards the newest `count` positions of a per-channel layer: the residual first, then whole
    /// groups; a group cut part way returns its surviving positions to the residual, dequantized.
    private func rollbackPerChannelKeys(layer: Int, count: Int, groupSize: Int, bits: Int) {
        var remaining = count
        if let residual = keyResidual[layer] {
            let held = residual.dim(2)
            if remaining < held {
                keyResidual[layer] = residual[0..., 0..., 0 ..< (held - remaining), 0...]
                return
            }
            keyResidual[layer] = nil
            remaining -= held
        }
        while remaining > 0, groupEnds[layer] > groupStarts[layer] {
            let last = groupEnds[layer] - 1
            let isFirst = last == groupStarts[layer]
            let skip = isFirst ? groupSkips[layer] : 0
            let held = groupSize - skip
            if remaining >= held {
                groupEnds[layer] -= 1
                if isFirst { groupSkips[layer] = 0 }
                remaining -= held
                continue
            }
            var positions = dequantizedGroups(layer: layer, last ..< (last + 1), groupSize: groupSize, bits: bits)
            positions = positions[0..., 0..., skip ..< (groupSize - remaining), 0...]
            keyResidual[layer] = positions
            groupEnds[layer] -= 1
            if isFirst { groupSkips[layer] = 0 }
            remaining = 0
        }
    }

    /// Allocates a block-sized buffer and copies the layer's retained span to its front, reading the
    /// current `[start, end)` before the caller resets them. One target row-count grows every buffer
    /// of a quantized layer together; only the trailing width and dtype differ.
    private func grown(_ existing: MLXArray?, layer: Int, target: Int, batch: Int, heads: Int,
                       lastDim: Int, dtype: DType) -> MLXArray {
        let fresh = MLXArray.zeros([batch, heads, target, lastDim], dtype: dtype)
        let retained = retainedLength(layer: layer)
        if let existing, retained > 0 {
            fresh[0..., 0..., 0 ..< retained, 0...] = existing[0..., 0..., starts[layer] ..< ends[layer], 0...]
        }
        return fresh
    }

    /// Advances the position count once every layer has been updated for this step.
    func advance(by count: Int) { offset += count }

    /// Discards the newest `count` positions, so the next update writes over them.
    ///
    /// @discussion This is what lets a cache be REUSED rather than rebuilt: speculative decoding
    /// rolls back the draft tokens the model rejected, and a prompt cache rolls back to the point
    /// where a new prompt diverges from the last one. The rollback moves the end cursor and the
    /// position count and copies nothing, so it is exact — the retained rows are the rows the
    /// original forward wrote. Returns false, and changes nothing, when a window has already dropped
    /// what the rollback would need to reach; the caller rebuilds from scratch then.
    @discardableResult
    public func rollback(by count: Int) -> Bool {
        precondition(count >= 0, "a rollback discards a non-negative number of positions")
        guard count > 0 else { return true }
        guard ends.indices.allSatisfy({ count <= retainedLength(layer: $0) }) else { return false }
        for layer in ends.indices {
            ends[layer] -= count
            if let quantization, quantization.groupsKeysAlongTheSequence {
                rollbackPerChannelKeys(layer: layer, count: count, groupSize: quantization.groupSize,
                                       bits: quantization.bits)
            }
        }
        offset -= count
        return true
    }

    /// Whether every layer in `layers` retains at least `count` rows, so a rollback over them can
    /// succeed. A cache shared between layer kinds leaves the other kind's slots empty.
    func canRollback(by count: Int, layers: [Int]) -> Bool {
        layers.allSatisfy { count <= retainedLength(layer: $0) }
    }

    /// ``rollback(by:)`` over the layers in `layers` alone, the ones a cache shared between layer
    /// kinds serves. Returns false, and changes nothing, when one of them cannot roll back that far.
    func rollback(by count: Int, layers: [Int]) -> Bool {
        precondition(count >= 0, "a rollback discards a non-negative number of positions")
        guard count > 0 else { return true }
        guard canRollback(by: count, layers: layers) else { return false }
        for layer in layers {
            ends[layer] -= count
            if let quantization, quantization.groupsKeysAlongTheSequence {
                rollbackPerChannelKeys(layer: layer, count: count, groupSize: quantization.groupSize,
                                       bits: quantization.bits)
            }
        }
        offset -= count
        return true
    }

    /// The keys and values an update of `slot` with `newKeys` and `newValues` would return, without storing
    /// anything: the retained rows after the trim a window makes, then the new rows. A looped core pass that
    /// attends through the cache and keeps nothing (``NFKMLXLoopCacheMode/lastLoop``) reads this. A quantized
    /// cache hands its retained rows back dequantized, as an update does, and the new rows in full precision.
    func peek(slot: Int, keys newKeys: MLXArray, values newValues: MLXArray) -> (MLXArray, MLXArray) {
        guard let (heldKeys, heldValues) = retainedSpan(slot: slot) else {
            return (newKeys, newValues)
        }
        let excess = window.map { Swift.max(0, heldKeys.dim(2) - ($0 - 1)) } ?? 0
        return (concatenated([heldKeys[0..., 0..., excess..., 0...], newKeys.asType(heldKeys.dtype)], axis: 2),
                concatenated([heldValues[0..., 0..., excess..., 0...], newValues.asType(heldValues.dtype)], axis: 2))
    }

    /// The rows `slot` retains, in the model's precision, or nil where it holds none.
    private func retainedSpan(slot: Int) -> (MLXArray, MLXArray)? {
        guard retainedLength(layer: slot) > 0, let storedValues = values[slot] else {
            return nil
        }
        let span = starts[slot] ..< ends[slot]
        guard let quantization else {
            return (keys[slot]![0..., 0..., span, 0...], storedValues[0..., 0..., span, 0...])
        }
        let (bits, groupSize) = (quantization.bits, quantization.groupSize)
        let heldKeys = quantization.groupsKeysAlongTheSequence
            ? retainedPerChannelKeys(layer: slot, groupSize: groupSize, bits: bits)
            : dequantized(keys[slot]![0..., 0..., span, 0...], scales: keyScales[slot]![0..., 0..., span, 0...],
                          biases: keyBiases[slot].map { $0[0..., 0..., span, 0...] },
                          groupSize: groupSize, bits: bits, dtype: storedDType)
        let heldValues = dequantized(storedValues[0..., 0..., span, 0...],
                                     scales: valueScales[slot]![0..., 0..., span, 0...],
                                     biases: valueBiases[slot].map { $0[0..., 0..., span, 0...] },
                                     groupSize: groupSize, bits: bits, dtype: storedDType)
        return (heldKeys, heldValues)
    }

    /// Keeps the batch rows `rows` of every layer, in that order. A row may repeat: a beam search copies
    /// a prompt's one row to every beam, and each step hands the surviving beams their parents' rows.
    /// The cursors, the window, and the position count are unchanged. Introduced in InferKit 0.4.0.
    public func reorder(_ rows: MLXArray) {
        for layer in values.indices {
            keys[layer] = keys[layer]?.take(rows, axis: 0)
            values[layer] = values[layer]?.take(rows, axis: 0)
            keyScales[layer] = keyScales[layer]?.take(rows, axis: 0)
            keyBiases[layer] = keyBiases[layer]?.take(rows, axis: 0)
            valueScales[layer] = valueScales[layer]?.take(rows, axis: 0)
            valueBiases[layer] = valueBiases[layer]?.take(rows, axis: 0)
            keyGroups[layer] = keyGroups[layer]?.take(rows, axis: 0)
            keyGroupScales[layer] = keyGroupScales[layer]?.take(rows, axis: 0)
            keyGroupBiases[layer] = keyGroupBiases[layer]?.take(rows, axis: 0)
            keyResidual[layer] = keyResidual[layer]?.take(rows, axis: 0)
        }
    }

    /// The element type the model computes in, for a persisted cache to restore.
    var storedDTypeForExport: DType { storedDType }

    /// The retained rows of every layer's buffers, keyed for a safetensors file. Used by
    /// ``NFKMLXPromptCache`` to persist a prefilled prompt.
    func exportedArrays() -> [String: MLXArray] {
        var arrays = [String: MLXArray]()
        for layer in values.indices where retainedLength(layer: layer) > 0 {
            let span = starts[layer] ..< ends[layer]
            arrays["layer.\(layer).values"] = values[layer]![0..., 0..., span, 0...]
            if let scales = valueScales[layer] { arrays["layer.\(layer).value_scales"] = scales[0..., 0..., span, 0...] }
            if let biases = valueBiases[layer] { arrays["layer.\(layer).value_biases"] = biases[0..., 0..., span, 0...] }
            if let rows = keys[layer] {
                arrays["layer.\(layer).keys"] = rows[0..., 0..., span, 0...]
                if let scales = keyScales[layer] { arrays["layer.\(layer).key_scales"] = scales[0..., 0..., span, 0...] }
                if let biases = keyBiases[layer] { arrays["layer.\(layer).key_biases"] = biases[0..., 0..., span, 0...] }
                continue
            }
            // Keys grouped along the sequence: the retained groups, what a window took from the first,
            // and the full-precision residual.
            let groups = groupStarts[layer] ..< groupEnds[layer]
            if !groups.isEmpty, let packed = keyGroups[layer], let scales = keyGroupScales[layer] {
                let words = packed.dim(3) / scales.dim(3)
                arrays["layer.\(layer).key_groups"] =
                    packed[0..., 0..., 0..., (groups.lowerBound * words) ..< (groups.upperBound * words)]
                arrays["layer.\(layer).key_group_scales"] = scales[0..., 0..., 0..., groups]
                if let biases = keyGroupBiases[layer] { arrays["layer.\(layer).key_group_biases"] = biases[0..., 0..., 0..., groups] }
            }
            arrays["layer.\(layer).key_skip"] = MLXArray(Int32(groupSkips[layer]))
            if let residual = keyResidual[layer] { arrays["layer.\(layer).key_residual"] = residual }
        }
        return arrays
    }

    /// Restores what ``exportedArrays()`` wrote, at position count `offset`. The rows land at the
    /// front of fresh buffers, so a restored cache appends exactly as the original did.
    func restore(arrays: [String: MLXArray], offset: Int, storedDType: DType) {
        self.storedDType = storedDType
        for layer in values.indices {
            guard let restoredValues = arrays["layer.\(layer).values"] else { continue }
            values[layer] = restoredValues
            valueScales[layer] = arrays["layer.\(layer).value_scales"]
            valueBiases[layer] = arrays["layer.\(layer).value_biases"]
            starts[layer] = 0
            ends[layer] = restoredValues.dim(2)
            if let restoredKeys = arrays["layer.\(layer).keys"] {
                keys[layer] = restoredKeys
                keyScales[layer] = arrays["layer.\(layer).key_scales"]
                keyBiases[layer] = arrays["layer.\(layer).key_biases"]
                continue
            }
            keyGroups[layer] = arrays["layer.\(layer).key_groups"]
            keyGroupScales[layer] = arrays["layer.\(layer).key_group_scales"]
            keyGroupBiases[layer] = arrays["layer.\(layer).key_group_biases"]
            keyResidual[layer] = arrays["layer.\(layer).key_residual"]
            groupStarts[layer] = 0
            groupEnds[layer] = keyGroupScales[layer]?.dim(3) ?? 0
            groupSkips[layer] = arrays["layer.\(layer).key_skip"].map { Int($0.item(Int32.self)) } ?? 0
        }
        self.offset = offset
    }
}

/// gpt-oss's clamped SwiGLU parameters: `alpha` inside the sigmoid and the clamp `limit`.
public struct NFKMLXClampedSwiGLU: Sendable, Equatable {
    public var alpha: Float
    public var limit: Float
    public init(alpha: Float = 1.702, limit: Float = 7) {
        self.alpha = alpha
        self.limit = limit
    }
}

/// The rotary embedding, with a release's declared scaling folded in.
///
/// A model that declares no scaling rotates at `base` and this is `MLXFast.RoPE` unchanged. A model
/// that declares one supplies its own per-pair periods instead, and multiplies by the attention
/// factor — which is legitimate to do to the input because the rotation is linear, so scaling the
/// input and scaling the sines are the same operation.
struct NFKLMRotary {
    let dimensions: Int
    let base: Float
    var periods: MLXArray?
    let attentionFactor: Float
    /// LongRoPE's alternate period table, used once the sequence passes the trained window, with the
    /// length that triggers the switch. Nil for every other rotary.
    let longPeriods: MLXArray?
    let longRoPEThreshold: Int
    let placement: NFKMLXHalfPrecisionPlacement

    init(dimensions: Int, base: Float, scaling: NFKMLXRoPEScaling?, placement: NFKMLXHalfPrecisionPlacement = .torch) {
        self.dimensions = dimensions
        self.base = base
        self.placement = placement
        if let scaling, scaling.kind == .llama3, placement == .mlx {
            attentionFactor = 1
            periods = Self.mlxLlama3Periods(dimensions: dimensions, base: base, scaling: scaling)
            longPeriods = nil
            longRoPEThreshold = 0
        } else if let scaling {
            attentionFactor = scaling.attentionFactor
            if scaling.kind == .longrope {
                periods = MLXArray(scaling.longRoPEPeriods(dimensions: dimensions, base: base, useLongTable: false))
                longPeriods = MLXArray(scaling.longRoPEPeriods(dimensions: dimensions, base: base, useLongTable: true))
                longRoPEThreshold = scaling.originalMaxPositionEmbeddings
            } else {
                periods = MLXArray(scaling.rotaryPeriods(dimensions: dimensions, base: base))
                longPeriods = nil
                longRoPEThreshold = 0
            }
        } else {
            periods = nil
            attentionFactor = 1
            longPeriods = nil
            longRoPEThreshold = 0
        }
    }

    /// mlx_lm's `Llama3RoPE` period table, op for op in MLX float32.
    static func mlxLlama3Periods(dimensions: Int, base: Float, scaling: NFKMLXRoPEScaling) -> MLXArray {
        let original = Double(scaling.originalMaxPositionEmbeddings)
        let low = Double(scaling.lowFrequencyFactor), high = Double(scaling.highFrequencyFactor)
        let factor = Double(scaling.factor)
        let exponents = MLXArray(Array(stride(from: Int32(0), to: Int32(dimensions), by: 2))).asType(.float32) / Float(dimensions)
        var periods = pow(MLXArray(base), exponents)
        let wavelengths = Float(2 * Double.pi) * periods
        periods = MLX.where(wavelengths .> Float(original / low), periods * Float(factor), periods)
        let medium = (wavelengths .> Float(original / high)) .&& (wavelengths .< Float(original / low))
        let smoothing = (Float(original) / wavelengths - Float(low)) / Float(high - low)
        let smoothed = periods / ((1 - smoothing) / Float(factor) + smoothing)
        return MLX.where(medium, smoothed, periods)
    }

    func callAsFunction(_ x: MLXArray, offset: Int) -> MLXArray {
        if placement == .torch, NFKReferenceRounding.isReduced(x) {
            var active = periods
            if let longPeriods, offset + x.dim(x.ndim - 2) > longRoPEThreshold {
                active = longPeriods
            }
            let exponents = MLXArray(stride(from: 0, to: dimensions, by: 2).map { Float($0) / Float(dimensions) })
            let inverse = active.map { 1 / $0 } ?? 1 / pow(MLXArray(base), exponents)
            return NFKReferenceRounding.rotary(x, inverseFrequencies: inverse, offset: offset, factor: attentionFactor)
        }
        // The attention factor multiplies the rotated queries and keys. Scaling the input before the
        // rotation is equivalent because the rotation is linear, but ONLY the rotated channels may be
        // scaled: a partial rotary passes the tail channels through unrotated, and the reference leaves
        // those untouched (the factor rides on the cosines and sines, which the tail never sees).
        var scaled = x
        if attentionFactor != 1 {
            if dimensions < x.dim(x.ndim - 1) {
                let rotated = x[.ellipsis, 0 ..< dimensions] * attentionFactor
                scaled = concatenated([rotated, x[.ellipsis, dimensions...]], axis: -1)
            } else {
                scaled = x * attentionFactor
            }
        }
        // LongRoPE swaps to the long table once the sequence reaches past the trained window; the two
        // tables are the only per-length choice, applied uniformly across positions as the reference does.
        var active = periods
        if let longPeriods, offset + x.dim(x.ndim - 2) > longRoPEThreshold {
            active = longPeriods
        }
        return MLXFast.RoPE(scaled, dimensions: dimensions, traditional: false,
                            // The periods replace the base entirely; passing both would be ambiguous.
                            base: active == nil ? base : nil,
                            scale: 1, offset: offset, freqs: active)
    }
}

/// Grouped-query attention with rotary embeddings.
final class NFKLMAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "k_proj") var keyProjection: Linear
    @ModuleInfo(key: "v_proj") var valueProjection: Linear
    @ModuleInfo(key: "o_proj") var outputProjection: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm?
    @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm?
    @ModuleInfo(key: "query_layernorm") var rotatedQueryNorm: RMSNorm?
    @ModuleInfo(key: "key_layernorm") var rotatedKeyNorm: RMSNorm?
    /// One learned sink logit per head (gpt-oss), or nil.
    @ParameterInfo(key: "sinks") var sinks: MLXArray?

    let heads: Int
    let keyValueHeads: Int
    let headDimensions: Int
    let scale: Float
    var rope: NFKLMRotary
    /// The sliding window this layer attends within, or nil for full attention.
    let slidingWindow: Int?

    /// `inputWidth` is the width the projections read, the hidden size unless a caller widens the input,
    /// as an EAGLE-3 draft's first layer does.
    init(_ c: NFKMLXLanguageConfiguration, layer: Int = 0, inputWidth: Int? = nil) {
        heads = c.headCount
        keyValueHeads = c.keyValueHeadCount
        headDimensions = c.headDimensions
        scale = 1 / sqrt(Float(c.headDimensions))
        rope = NFKLMRotary(dimensions: c.rotaryDimensions ?? c.headDimensions, base: c.ropeTheta,
                           scaling: c.ropeScaling, placement: c.halfPrecisionPlacement)
        slidingWindow = layer < c.slidingWindows.count ? c.slidingWindows[layer] : nil
        _sinks.wrappedValue = c.attentionSinks ? MLXArray.zeros([c.headCount]) : nil

        _queryProjection.wrappedValue = NFKTrainingLinear(inputWidth ?? c.hiddenSize, c.headCount * c.headDimensions,
                                               bias: c.attentionBias)
        _keyProjection.wrappedValue = NFKTrainingLinear(inputWidth ?? c.hiddenSize, c.keyValueHeadCount * c.headDimensions,
                                             bias: c.attentionBias)
        _valueProjection.wrappedValue = NFKTrainingLinear(inputWidth ?? c.hiddenSize, c.keyValueHeadCount * c.headDimensions,
                                               bias: c.attentionBias)
        _outputProjection.wrappedValue = NFKTrainingLinear(c.headCount * c.headDimensions, c.hiddenSize,
                                                bias: c.outputProjectionBias)
        // Present exactly when the checkpoint carries them, so a strict load stays strict either way.
        _queryNorm.wrappedValue = c.normalizesQueryAndKey
            ? RMSNorm(dimensions: c.headDimensions, eps: c.rmsEpsilon) : nil
        _keyNorm.wrappedValue = c.normalizesQueryAndKey
            ? RMSNorm(dimensions: c.headDimensions, eps: c.rmsEpsilon) : nil
        _rotatedQueryNorm.wrappedValue = c.normalizesRotatedQueryAndKey
            ? RMSNorm(dimensions: c.headDimensions, eps: c.rmsEpsilon) : nil
        _rotatedKeyNorm.wrappedValue = c.normalizesRotatedQueryAndKey
            ? RMSNorm(dimensions: c.headDimensions, eps: c.rmsEpsilon) : nil
        super.init()
    }

    /// Rotate-half over the last axis, the rotation `MLXFast.RoPE(traditional: false)` performs and the
    /// form the precomputed multimodal rotary needs applied by hand.
    static func rotateHalf(_ x: MLXArray) -> MLXArray {
        let half = x.shape[x.ndim - 1] / 2
        return concatenated([-x[.ellipsis, half...], x[.ellipsis, 0 ..< half]], axis: -1)
    }

    /// `maskIsCausal` states that `mask` is the plain causal mask, aligned to the last key, which the
    /// fused kernel's causal mode reproduces; any other mask, a key-padding one among them, reaches it as
    /// an array.
    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: NFKMLXKeyValueCache?,
                        layer: Int, rope multimodalRope: (cos: MLXArray, sin: MLXArray)? = nil,
                        maskIsCausal: Bool = false) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let offset = cache?.offset ?? 0
        let projected = rotatedProjections(x, offset: offset, rope: multimodalRope)
        let queries = projected.queries
        var (keys, values) = (projected.keys, projected.values)

        if let cache {
            (keys, values) = cache.update(layer: layer, keys: keys, values: values)
        }

        let attention: MLXArray
        if sinks != nil || slidingWindow.map({ offset + length > $0 }) == true {
            attention = explicitAttention(queries: queries, keys: keys, values: values, mask: mask,
                                          offset: offset, length: length)
        } else {
            attention = attended(queries: queries, keys: keys, values: values, mask: mask, causal: maskIsCausal)
        }
        return outputProjection.decoderProduct(attention.transposed(0, 2, 1, 3)
            .reshaped([batch, length, heads * headDimensions]))
    }

    /// The queries, keys, and values of `x` at the positions from `offset`, each
    /// `[batch, heads, length, headDimensions]`, after the per-head norms and the rotary embedding.
    func rotatedProjections(_ x: MLXArray, offset: Int, rope multimodalRope: (cos: MLXArray, sin: MLXArray)? = nil)
        -> (queries: MLXArray, keys: MLXArray, values: MLXArray) {
        let (batch, length) = (x.dim(0), x.dim(1))

        var queries = queryProjection.decoderProduct(x).reshaped([batch, length, heads, headDimensions])
        var keys = keyProjection.decoderProduct(x).reshaped([batch, length, keyValueHeads, headDimensions])
        var values = valueProjection.decoderProduct(x).reshaped([batch, length, keyValueHeads, headDimensions])

        // Qwen3 normalizes each head BEFORE the rotary embedding; the norm is over the head, not the
        // whole projection, which is why it is applied while the head axis is still separate.
        if let queryNorm { queries = queryNorm(queries) }
        if let keyNorm { keys = keyNorm(keys) }

        queries = queries.transposed(0, 2, 1, 3)
        keys = keys.transposed(0, 2, 1, 3)
        values = values.transposed(0, 2, 1, 3)

        if let multimodalRope {
            // A vision-language model supplies per-position 3-D rotary tables (M-RoPE); the rotation is
            // the ordinary rotate-half, only the cosines and sines differ from the 1-D case. The head
            // axis broadcasts.
            // The tables take the queries' type, as transformers rounds its cosines and sines; float32
            // tables would promote a half-precision layer to float32 from here on.
            let cos = multimodalRope.cos.expandedDimensions(axis: 1).asType(queries.dtype)
            let sin = multimodalRope.sin.expandedDimensions(axis: 1).asType(queries.dtype)
            queries = queries * cos + NFKLMAttention.rotateHalf(queries) * sin
            keys = keys * cos + NFKLMAttention.rotateHalf(keys) * sin
        } else {
            queries = rope(queries, offset: offset)
            keys = rope(keys, offset: offset)
        }
        // Hunyuan normalizes each head after the rotary embedding, so the cache holds normalized keys.
        if let rotatedQueryNorm { queries = rotatedQueryNorm(queries) }
        if let rotatedKeyNorm { keys = rotatedKeyNorm(keys) }
        return (queries, keys, values)
    }

    /// Full attention under the layer's placement. `mask` is nil for a single query. Where `causal` states
    /// it is the plain causal mask, the mlx placement hands the fused kernel its `causal` mode, as mlx_lm
    /// does; any other mask goes as an array.
    func attended(queries: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray?, causal: Bool = false) -> MLXArray {
        if rope.placement == .mlx {
            let mode: MLXFast.ScaledDotProductAttentionMaskMode = mask.map { causal ? .causal : .array($0.asType(queries.dtype)) } ?? .none
            return NFKMLXAttention.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale,
                                                     mask: mode)
        }
        // A `.checkpoint`-precision load makes this a bf16 module, and the fused attention refuses
        // a float32 mask that does not promote to its own type — invisible at float32.
        return NFKReferenceRounding.attention(queries: queries, keys: keys, values: values, scale: scale,
                                              mask: mask.map { $0.asType(queries.dtype) })
    }

    /// Attention with the softmax written out, for what the fused kernel has no slot for: a sink
    /// logit per head, and a sliding window that also binds a single-token step against a cache
    /// holding more positions than the window.
    ///
    /// @discussion The keys are the cache's retained span, whose last position is the query's own,
    /// so a key's absolute position is recovered from the offset and the retained count; a sliding
    /// layer admits a key at most `window - 1` positions back. The sink is appended as one more
    /// column of the scores, takes its share of the softmax, and is dropped before the values are
    /// read — mass it drew is simply gone, which is the mechanism.
    private func explicitAttention(queries: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray?,
                                   offset: Int, length: Int) -> MLXArray {
        let batch = queries.dim(0), totalKeys = keys.dim(2)
        var combined = mask.map { $0.asType(queries.dtype) }
        if let slidingWindow {
            let queryPositions = MLXArray(Int32(offset) ..< Int32(offset + length)).reshaped([length, 1])
            let firstKey = offset + length - totalKeys
            let keyPositions = MLXArray(Int32(firstKey) ..< Int32(firstKey + totalKeys)).reshaped([1, totalKeys])
            let distance = queryPositions - keyPositions
            let admitted = (distance .>= 0) .&& (distance .< Int32(slidingWindow))
            let banded = MLX.where(admitted, MLXArray(Float(0)), MLXArray(-Float.infinity)).asType(queries.dtype)
            combined = combined.map { $0 + banded } ?? banded
        }
        let groups = heads / keyValueHeads
        func spread(_ x: MLXArray) -> MLXArray {      // the reference's repeat_kv: each kv head repeated for its group
            guard groups > 1 else { return x }
            return broadcast(x.expandedDimensions(axis: 2), to: [batch, keyValueHeads, groups, x.dim(2), headDimensions])
                .reshaped([batch, heads, x.dim(2), headDimensions])
        }
        var scores = NFKReferenceRounding.scaled(matmul(queries, spread(keys).transposed(0, 1, 3, 2)), by: scale)
        if let combined { scores = scores + combined }
        let probabilities: MLXArray
        if let sinks {
            let column = broadcast(sinks.reshaped([1, heads, 1, 1]).asType(scores.dtype), to: [batch, heads, length, 1])
            var logits = concatenated([scores, column], axis: -1)
            if NFKReferenceRounding.isReduced(logits) {
                // The reference subtracts the row maximum in the logits' own type, a rounded step, before
                // a softmax in that type.
                logits = logits - logits.max(axis: -1, keepDims: true)
                probabilities = NFKReferenceRounding.halfSoftmax(
                    logits, fast: softmax(logits.asType(.float32), axis: -1).asType(logits.dtype))[.ellipsis, 0 ..< totalKeys]
            } else {
                probabilities = softmax(logits, axis: -1, precise: true)[.ellipsis, 0 ..< totalKeys]
            }
        } else {
            probabilities = softmax(scores, axis: -1, precise: true)
        }
        return matmul(probabilities, spread(values))
    }
}

/// The feed-forward a block holds, dense or routed.
class NFKLMMLP: Module {
    /// Builds the form the configuration asks for at `layer`: the dense feed-forward for a dense stack
    /// and for a mixture's leading dense layers, the mixture of experts otherwise.
    static func make(_ c: NFKMLXLanguageConfiguration, layer: Int = 0) -> NFKLMMLP {
        c.isMixtureOfExperts && layer >= c.denseLeadingLayerCount ? NFKLMMixtureFeedForward(c) : NFKLMFeedForward(c)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { fatalError("a feed-forward subclass implements this") }
}

/// The SwiGLU feed-forward: a gate and an up projection multiplied, then projected back down.
final class NFKLMFeedForward: NFKLMMLP {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    /// mlx_lm's `swiglu`: `silu(gate) · up`, compiled shapeless as one fused kernel.
    private static let compiledSwiGLU = compile(shapeless: true) { (gate: MLXArray, up: MLXArray) in silu(gate) * up }

    var placement = NFKMLXHalfPrecisionPlacement.torch

    convenience init(_ c: NFKMLXLanguageConfiguration) {
        self.init(hiddenSize: c.hiddenSize, intermediateSize: c.intermediateSize)
        placement = c.halfPrecisionPlacement
    }

    init(hiddenSize: Int, intermediateSize: Int) {
        _gate.wrappedValue = NFKTrainingLinear(hiddenSize, intermediateSize, bias: false)
        _up.wrappedValue = NFKTrainingLinear(hiddenSize, intermediateSize, bias: false)
        _down.wrappedValue = NFKTrainingLinear(intermediateSize, hiddenSize, bias: false)
        super.init()
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        down.decoderProduct(activated(gate: gate.decoderProduct(x), up: up.decoderProduct(x)))
    }

    /// The gated activation under the placement.
    func activated(gate: MLXArray, up: MLXArray) -> MLXArray {
        placement == .mlx ? Self.compiledSwiGLU(gate, up) : NFKReferenceRounding.silu(gate) * up
    }
}

/// One linear map per expert, applied to each token by the experts its router chose.
///
/// @discussion The resident form is ``NFKLMSwitchLinear``; the paged form,
/// ``NFKLMPagedSwitchLinear``, holds no parameters and reads its experts from an
/// ``NFKMLXExpertStore``. A mixture declares its projections as this type so a load can put either
/// form in place.
class NFKLMExpertLinear: Module {
    var expertCount: Int { fatalError("an expert linear subclass implements this") }
    var outputSize: Int { fatalError("an expert linear subclass implements this") }
    var inputSize: Int { fatalError("an expert linear subclass implements this") }

    /// Applies expert `experts[..., j]` to `x[..., j, :]`: `x` is `[..., 1, in]` broadcast against
    /// `experts` `[..., k]`, giving `[..., k, out]`.
    func callAsFunction(_ x: MLXArray, experts: MLXArray) -> MLXArray {
        fatalError("an expert linear subclass implements this")
    }
}

/// One weight per expert, applied to each token by the experts its router chose.
///
/// @discussion The experts are stacked into a single `[experts, out, in]` tensor rather than held
/// as separate layers, so a step runs ONE gathered matrix multiplication over the chosen experts
/// instead of one multiplication per expert per token. The released checkpoints store each expert
/// separately; the loader stacks them.
class NFKLMSwitchLinear: NFKLMExpertLinear {
    @ParameterInfo(key: "weight") var weight: MLXArray

    init(experts: Int, inputSize: Int, outputSize: Int) {
        let scale = sqrt(1 / Float(inputSize))
        _weight.wrappedValue = MLXRandom.uniform(low: -scale, high: scale, [experts, outputSize, inputSize])
        super.init()
    }

    init(weight: MLXArray) {
        _weight.wrappedValue = weight
        super.init()
    }

    override var expertCount: Int { weight.dim(0) }
    override var outputSize: Int { weight.dim(1) }
    /// The input width, which a quantized subclass derives from its packing.
    override var inputSize: Int { weight.dim(2) }

    override func callAsFunction(_ x: MLXArray, experts: MLXArray) -> MLXArray {
        gatherMM(x, weight.swappedAxes(-1, -2), rhsIndices: experts)
    }

    /// The same layer with its weights affine-packed.
    func quantized(groupSize: Int, bits: Int) -> NFKLMQuantizedSwitchLinear {
        NFKLMQuantizedSwitchLinear(weight: weight, groupSize: groupSize, bits: bits)
    }
}

/// A switch linear whose expert weights are MLX affine-quantized, applied through the gathered
/// quantized matrix multiplication.
final class NFKLMQuantizedSwitchLinear: NFKLMSwitchLinear, Quantized {
    @ParameterInfo(key: "scales") var scales: MLXArray
    @ParameterInfo(key: "biases") var biases: MLXArray?
    let groupSize: Int
    let bits: Int
    let mode: QuantizationMode

    init(weight: MLXArray, groupSize: Int, bits: Int) {
        self.groupSize = groupSize
        self.bits = bits
        mode = .affine
        let (packed, scales, biases) = MLX.quantized(weight, groupSize: groupSize, bits: bits)
        _scales.wrappedValue = scales
        _biases.wrappedValue = biases
        super.init(weight: packed)
        freeze()
    }

    /// Wraps weights ALREADY packed in `mode` — gpt-oss ships its experts MXFP4, whose `_blocks` are
    /// exactly MLX's `mxfp4` words once viewed as `uint32`, and whose `_scales` are its e8m0 bytes.
    init(packed: MLXArray, scales: MLXArray, biases: MLXArray?, groupSize: Int, bits: Int,
         mode: QuantizationMode) {
        self.groupSize = groupSize
        self.bits = bits
        self.mode = mode
        _scales.wrappedValue = scales
        _biases.wrappedValue = biases
        super.init(weight: packed)
        freeze()
    }

    override var inputSize: Int { weight.dim(2) * 32 / bits }

    // MLXNN's `QuantizedLinear` re-freezes the same way; packed experts have no gradient to train.
    override func unfreeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        try super.unfreeze(recursive: recursive, keys: keys, strict: strict)
        freeze(recursive: false)
    }

    override func callAsFunction(_ x: MLXArray, experts: MLXArray) -> MLXArray {
        gatherQuantizedMM(x, weight, scales: scales, biases: biases, rhsIndices: experts,
                          transpose: true, groupSize: groupSize, bits: bits, mode: mode)
    }
}

/// A switch linear whose experts stay in an ``NFKMLXExpertStore`` and are materialized as the
/// router reaches them.
///
/// @discussion The layer holds no parameters. Each call reads the experts its indices name, stacks
/// them, and runs the gathered multiply the resident form runs over that stack, so each routed token
/// meets the matrix it meets resident. A quantized group is stored packed and multiplied packed.
final class NFKLMPagedSwitchLinear: NFKLMExpertLinear, NFKMLXPagedParameters {
    let pager: NFKMLXExpertPager
    let quantization: NFKMLXWeights.Quantization?
    /// Whether the store holds each expert `[in, out]`; see ``NFKMLXExpertSlice/inputMajor``.
    let inputMajor: Bool
    private let geometry: (experts: Int, output: Int, input: Int)

    init(pager: NFKMLXExpertPager, experts: Int, outputSize: Int, inputSize: Int,
         quantization: NFKMLXWeights.Quantization? = nil, inputMajor: Bool = false) {
        self.pager = pager
        self.quantization = quantization
        self.inputMajor = inputMajor
        geometry = (experts, outputSize, inputSize)
        super.init()
    }

    override var expertCount: Int { geometry.experts }
    override var outputSize: Int { geometry.output }
    override var inputSize: Int { geometry.input }

    var pagedParameterCount: Int { geometry.experts * geometry.output * geometry.input }
    var pagedHeldBytes: Int { pager.store.heldBytes(group: pager.group) }
    var pagedQuantization: (bits: Int, groupSize: Int)? { quantization.map { ($0.bits, $0.groupSize) } }

    override func callAsFunction(_ x: MLXArray, experts: MLXArray) -> MLXArray {
        guard let quantization else { return pager.gatherMM(x, experts: experts, inputMajor: inputMajor) }
        return pager.gatherQuantizedMM(x, experts: experts, quantization: quantization)
    }
}

/// The experts a routed feed-forward holds, in either released form.
class NFKLMExperts: Module {
    /// Builds the form the configuration asks for.
    static func make(_ c: NFKMLXLanguageConfiguration) -> NFKLMExperts {
        c.clampedSwiGLU.map { NFKLMFusedSwitchGLU(c, activation: $0) } ?? NFKLMSwitchGLU(c)
    }

    /// `x` `[batch, length, hidden]` with `experts` `[batch, length, k]` → `[batch, length, k, hidden]`.
    func callAsFunction(_ x: MLXArray, experts: MLXArray) -> MLXArray { fatalError("an experts subclass implements this") }
}

/// The experts' SwiGLU, run for each token through the experts chosen for it.
final class NFKLMSwitchGLU: NFKLMExperts {
    @ModuleInfo(key: "gate_proj") var gate: NFKLMExpertLinear
    @ModuleInfo(key: "up_proj") var up: NFKLMExpertLinear
    @ModuleInfo(key: "down_proj") var down: NFKLMExpertLinear

    init(_ c: NFKMLXLanguageConfiguration) {
        _gate.wrappedValue = NFKLMSwitchLinear(experts: c.expertCount, inputSize: c.hiddenSize,
                                               outputSize: c.expertIntermediateSize)
        _up.wrappedValue = NFKLMSwitchLinear(experts: c.expertCount, inputSize: c.hiddenSize,
                                             outputSize: c.expertIntermediateSize)
        _down.wrappedValue = NFKLMSwitchLinear(experts: c.expertCount, inputSize: c.expertIntermediateSize,
                                               outputSize: c.hiddenSize)
        super.init()
    }

    override func callAsFunction(_ x: MLXArray, experts: MLXArray) -> MLXArray {
        let expanded = x.expandedDimensions(axes: [-2, -3])
        let hidden = NFKReferenceRounding.silu(gate(expanded, experts: experts)) * up(expanded, experts: experts)
        return down(hidden, experts: experts).squeezed(axis: -2)
    }
}

/// gpt-oss's experts: one fused projection whose even columns gate and odd columns lift, biases on
/// both projections, and a clamped SwiGLU.
///
/// @discussion The release stores `gate_up_proj` as `[experts, hidden, 2 · width]` (an `x @ W`
/// layout) with the gate and up columns INTERLEAVED; the loader transposes it to this module's
/// `[experts, 2 · width, hidden]` and keeps the interleave, which is read back with a stride-2 slice,
/// so a checkpoint this module saves round-trips through the same loader unchanged.
final class NFKLMFusedSwitchGLU: NFKLMExperts {
    @ModuleInfo(key: "gate_up_proj") var gateUp: NFKLMExpertLinear
    @ParameterInfo(key: "gate_up_proj_bias") var gateUpBias: MLXArray
    @ModuleInfo(key: "down_proj") var down: NFKLMExpertLinear
    @ParameterInfo(key: "down_proj_bias") var downBias: MLXArray
    let activation: NFKMLXClampedSwiGLU

    init(_ c: NFKMLXLanguageConfiguration, activation: NFKMLXClampedSwiGLU) {
        self.activation = activation
        _gateUp.wrappedValue = NFKLMSwitchLinear(experts: c.expertCount, inputSize: c.hiddenSize,
                                                 outputSize: 2 * c.expertIntermediateSize)
        _gateUpBias.wrappedValue = MLXArray.zeros([c.expertCount, 2 * c.expertIntermediateSize])
        _down.wrappedValue = NFKLMSwitchLinear(experts: c.expertCount, inputSize: c.expertIntermediateSize,
                                               outputSize: c.hiddenSize)
        _downBias.wrappedValue = MLXArray.zeros([c.expertCount, c.hiddenSize])
        super.init()
    }

    override func callAsFunction(_ x: MLXArray, experts: MLXArray) -> MLXArray {
        let expanded = x.expandedDimensions(axes: [-2, -3])
        let fused = gateUp(expanded, experts: experts)
            + take(gateUpBias, experts, axis: 0).expandedDimensions(axis: -2).asType(x.dtype)
        let gate = clip(fused[.ellipsis, .stride(from: 0, by: 2)], max: activation.limit)
        let up = clip(fused[.ellipsis, .stride(from: 1, by: 2)], min: -activation.limit, max: activation.limit)
        let gated = (up + 1) * (gate * NFKReferenceRounding.sigmoid(NFKReferenceRounding.scaled(gate, by: activation.alpha)))
        let out = down(gated, experts: experts)
            + take(downBias, experts, axis: 0).expandedDimensions(axis: -2).asType(x.dtype)
        return out.squeezed(axis: -2)
    }
}

/// The mixture-of-experts feed-forward: a router scores every expert, the top `k` run, and their
/// outputs combine by routing weight.
///
/// @discussion The router's softmax is taken over ALL experts and the selected weights are then
/// renormalized when the configuration says so — which is the same as Mixtral's softmax over the
/// selected logits alone, so one implementation serves both families.
final class NFKLMMixtureFeedForward: NFKLMMLP {
    @ModuleInfo(key: "gate") var router: Linear
    @ModuleInfo(key: "experts") var experts: NFKLMExperts
    /// Qwen2-MoE's dense expert every token runs, and the scalar gate on its output; absent
    /// otherwise, so a strict load stays strict for the families without one.
    @ModuleInfo(key: "shared_expert") var sharedExpert: NFKLMFeedForward?
    @ModuleInfo(key: "shared_expert_gate") var sharedExpertGate: Linear?
    /// hy_v3's per-expert bias on the router's scores, which shifts the choice alone.
    @ParameterInfo(key: "expert_bias") var expertBias: MLXArray?

    let activeExpertCount: Int
    let normalizesWeights: Bool
    /// gpt-oss ranks the raw logits and softmaxes only the kept ones, in the logits' own type.
    let softmaxesKeptLogits: Bool
    let sigmoidRouterScale: Float?
    let sumsExpertsInFloat32: Bool

    init(_ c: NFKMLXLanguageConfiguration) {
        precondition(c.activeExpertCount > 0 && c.activeExpertCount <= c.expertCount,
                     "a mixture routes each token to between one and every expert")
        activeExpertCount = c.activeExpertCount
        normalizesWeights = c.normalizesExpertWeights
        softmaxesKeptLogits = c.clampedSwiGLU != nil
        sigmoidRouterScale = c.sigmoidRouterScale
        sumsExpertsInFloat32 = c.sumsExpertsInFloat32
        _router.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.expertCount, bias: c.routerBias)
        _experts.wrappedValue = NFKLMExperts.make(c)
        _sharedExpert.wrappedValue = c.sharedExpertIntermediateSize > 0
            ? NFKLMFeedForward(hiddenSize: c.hiddenSize, intermediateSize: c.sharedExpertIntermediateSize) : nil
        _sharedExpertGate.wrappedValue = c.sharedExpertIntermediateSize > 0 && c.gatesSharedExpert
            ? NFKTrainingLinear(c.hiddenSize, 1, bias: false) : nil
        _expertBias.wrappedValue = c.sigmoidRouterScale != nil ? MLXArray.zeros([c.expertCount]) : nil
        super.init()
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (weights, chosen) = route(x)
        let outputs = experts(x, experts: chosen)
        let routed = sumsExpertsInFloat32 ? NFKReferenceRounding.groupedCombined(outputs, weights: weights)
            : NFKReferenceRounding.combined(outputs, weights: weights, chosen: chosen)
        guard let sharedExpert else { return routed }
        guard let sharedExpertGate else { return routed + sharedExpert(x) }
        return routed + NFKReferenceRounding.sigmoid(sharedExpertGate(x)) * sharedExpert(x)
    }

    /// The experts kept in place of the router's own choice; nil keeps its own. See
    /// ``NFKReferenceRounding/chosen(_:active:forced:)``.
    var forcedChoice: [[Int32]]?

    /// The routing weights and chosen experts, `[..., active]` each, as the reference's router forms them.
    func route(_ x: MLXArray) -> (weights: MLXArray, chosen: MLXArray) {
        if let sigmoidRouterScale {
            let logits = matmul(x.asType(.float32), router.weight.asType(.float32).transposed())
            let scores = sigmoid(logits)
            let bias = expertBias.map { $0.asType(.float32) } ?? MLXArray(Float(0))
            let chosen = NFKReferenceRounding.chosen(scores + bias, active: activeExpertCount, forced: forcedChoice)
            let kept = takeAlong(scores, chosen, axis: -1)
            return (kept / (kept.sum(axis: -1, keepDims: true) + 1e-20) * sigmoidRouterScale, chosen)
        }
        let logits = router(x)
        let weights: MLXArray, chosen: MLXArray
        if softmaxesKeptLogits && NFKReferenceRounding.isReduced(logits) {
            chosen = NFKReferenceRounding.chosen(logits, active: activeExpertCount, forced: forcedChoice)
            let kept = takeAlong(logits, chosen, axis: -1)
            weights = NFKReferenceRounding.halfSoftmax(
                kept, fast: NFKReferenceRounding.softmaxProbabilities(kept.asType(.float32)).asType(logits.dtype))
        } else if NFKReferenceRounding.isReduced(logits) {
            (weights, chosen) = NFKReferenceRounding.routed(logits, active: activeExpertCount, normalize: normalizesWeights,
                                                            forced: forcedChoice)
        } else {
            let scores = softmax(logits, axis: -1, precise: true)
            chosen = NFKReferenceRounding.chosen(scores, active: activeExpertCount, forced: forcedChoice)
            let kept = takeAlong(scores, chosen, axis: -1)
            weights = normalizesWeights ? kept / kept.sum(axis: -1, keepDims: true) : kept
        }
        return (weights, chosen)
    }
}

/// An RMSNorm that multiplies by its weight in float32 and rounds once to the input's type, as gpt-oss's
/// reference does. MLX's `RMSNorm` rounds the normalized value first, as Llama's reference does.
final class NFKLMFloat32WeightRMSNorm: RMSNorm {
    /// The norm `c` asks for: this one where ``NFKMLXLanguageConfiguration/normWeightInFloat32``, else MLX's.
    static func make(_ c: NFKMLXLanguageConfiguration) -> RMSNorm {
        c.normWeightInFloat32
            ? NFKLMFloat32WeightRMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
            : RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let wide = x.asType(.float32)
        let normalized = wide * rsqrt((wide * wide).mean(axis: -1, keepDims: true) + eps)
        return (weight.asType(.float32) * normalized).asType(x.dtype)
    }
}

/// One transformer block: pre-normalized attention and feed-forward, each added back.
final class NFKLMBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKLMAttention
    @ModuleInfo(key: "mlp") var feedForward: NFKLMMLP
    @ModuleInfo(key: "input_layernorm") var attentionNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var feedForwardNorm: RMSNorm

    init(_ c: NFKMLXLanguageConfiguration, layer: Int = 0) {
        _attention.wrappedValue = NFKLMAttention(c, layer: layer)
        _feedForward.wrappedValue = NFKLMMLP.make(c, layer: layer)
        _attentionNorm.wrappedValue = NFKLMFloat32WeightRMSNorm.make(c)
        _feedForwardNorm.wrappedValue = NFKLMFloat32WeightRMSNorm.make(c)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?, cache: NFKMLXKeyValueCache?,
                        layer: Int, rope: (cos: MLXArray, sin: MLXArray)? = nil, maskIsCausal: Bool = false) -> MLXArray {
        callAsFunction(x) { attention, normalized in
            attention(normalized, mask: mask, cache: cache, layer: layer, rope: rope, maskIsCausal: maskIsCausal)
        }
    }

    /// The block with `attend` computing its attention over the normalized input, as a pass with its own
    /// key arrangement needs.
    func callAsFunction(_ x: MLXArray, attend: (NFKLMAttention, MLXArray) -> MLXArray) -> MLXArray {
        let attended = x + attend(attention, attentionNorm(x))
        return attended + feedForward(feedForwardNorm(attended))
    }
}

/// Opt-in multimodal conditioning for the decoder, supplied by a vision-language model. `rope` is the
/// precomputed 3-D M-RoPE table used in place of the scalar-offset rotary at every layer; the deepstack
/// adds each `features[i]` to the hidden state at the image-token positions after layer `i`, for the
/// first `features.count` layers. `featureIndex` maps each sequence position to its row in a feature
/// map, and `mask` selects the image-token positions.
struct NFKLMMultimodal {
    let rope: (cos: MLXArray, sin: MLXArray)
    let features: [MLXArray]        // per injected layer, [visualCount, hidden]
    let featureIndex: MLXArray      // [sequence] Int32
    let mask: MLXArray             // [1, sequence, 1] bool
}

/// The transformer stack, under the `model.` prefix the released checkpoints use.
final class NFKLMCore: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [NFKLMBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ c: NFKMLXLanguageConfiguration) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0 ..< c.layerCount).map { NFKLMBlock(c, layer: $0) }
        _norm.wrappedValue = NFKLMFloat32WeightRMSNorm.make(c)
        super.init()
    }
}

/// A decoder-only language model.
public final class NFKMLXLanguageNet: Module {
    @ModuleInfo(key: "model") var model: NFKLMCore
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    /// The geometry the decoder was built at. Introduced in InferKit 0.4.0.
    public let configuration: NFKMLXLanguageConfiguration

    /// The routed experts of a paged load, which the mixture layers read in place of parameters; nil
    /// where every expert is resident. Introduced in InferKit 0.4.0.
    public internal(set) var expertStore: NFKMLXExpertStore?

    /// The layers a streamed load leaves in the release, read in their turn on every pass; nil where
    /// every layer is held. Introduced in InferKit 0.4.0.
    public internal(set) var layerStream: NFKMLXLayerStream?

    init(_ c: NFKMLXLanguageConfiguration) {
        configuration = c
        _model.wrappedValue = NFKLMCore(c)
        // A tied checkpoint carries no `lm_head.weight`: the embedding matrix is the output
        // projection. Building one anyway would leave it randomly initialized and produce noise.
        _lmHead.wrappedValue = c.tiesWordEmbeddings
            ? nil : NFKTrainingLinear(c.hiddenSize, c.vocabularySize, bias: false)
        super.init()
    }

    /// Runs the stack over `tokens` `[batch, length]` and returns logits `[batch, length, vocabulary]`,
    /// through the cache when one is given. Introduced in InferKit 0.4.0.
    public func callAsFunction(_ tokens: MLXArray, cache: NFKMLXKeyValueCache? = nil) -> MLXArray {
        logits(fromHidden: hiddenStates(fromEmbeddings: model.embedTokens(tokens), cache: cache))
    }

    /// The token embedding on its own. The music AR loop feeds the model SUMMED code embeddings
    /// rather than token ids, which is why both ends of the ordinary forward are also exposed.
    func embed(_ tokens: MLXArray) -> MLXArray { model.embedTokens(tokens) }

    /// Runs the stack over already-embedded inputs and returns the post-norm hidden states
    /// `[batch, length, hidden]` — what conditions synthesis in a hidden-state-driven pipeline.
    ///
    /// `applyFinalNorm` false returns the last layer's output before the final normalization, which is
    /// what a consumer of the decoder's features rather than its logits sometimes reads: Qwen-Image's
    /// transformer is trained on the UN-normalized states, and its reference neutralizes the norm with
    /// a forward hook to get them.
    func hiddenStates(fromEmbeddings embeddings: MLXArray,
                      cache: NFKMLXKeyValueCache? = nil,
                      multimodal: NFKLMMultimodal? = nil,
                      applyFinalNorm: Bool = true) -> MLXArray {
        hiddenStates(fromEmbeddings: embeddings, cache: cache, multimodal: multimodal, applyFinalNorm: applyFinalNorm,
                     capturing: []).hidden
    }

    /// ``hiddenStates(fromEmbeddings:cache:multimodal:applyFinalNorm:)`` that also returns the residual
    /// stream entering each layer in `layers`, in that order: index k is the state after k layers, 0 the
    /// embeddings and ``NFKMLXLanguageConfiguration/layerCount`` the last layer's output before the final norm.
    /// An EAGLE-3 draft reads these states.
    func hiddenStates(fromEmbeddings embeddings: MLXArray, cache: NFKMLXKeyValueCache?,
                      multimodal: NFKLMMultimodal? = nil, applyFinalNorm: Bool = true,
                      capturing layers: [Int]) -> (hidden: MLXArray, captured: [MLXArray]) {
        var captured = [Int: MLXArray]()
        var hidden = embeddings
        let length = embeddings.shape[1]
        // A single token attends to everything cached, so it needs no mask; a prefill does. The mask
        // is built against the number of cached positions the pass will SEE, which a window makes
        // smaller than the absolute offset — a mask sized to the offset would be wider than the keys.
        let mask: MLXArray? = length > 1
            ? NFKMLXLanguageNet.causalMask(length, offset: cache?.maskCacheLength ?? 0)
            : nil
        for (index, layer) in model.layers.enumerated() {
            if layers.contains(index) {
                captured[index] = hidden
            }
            hidden = run(layer, index) {
                layer(hidden, mask: mask, cache: cache, layer: index, rope: multimodal?.rope, maskIsCausal: true)
            } keeping: { cache?.arrays(layer: index) ?? [] } ?? hidden
            // The deepstack adds a vision feature map to the image-token positions of the first several
            // layers, the reference's `_deepstack_process`, in the hidden state's type.
            if let multimodal, index < multimodal.features.count {
                let gathered = multimodal.features[index]
                    .take(multimodal.featureIndex, axis: 0)
                    .reshaped([1, length, -1])
                    .asType(hidden.dtype)
                hidden = hidden + MLX.where(multimodal.mask, gathered, MLXArray(Float(0)).asType(hidden.dtype))
            }
        }
        cache?.advance(by: length)
        captured[model.layers.count] = hidden
        return (applyFinalNorm ? model.norm(hidden) : hidden, layers.compactMap { captured[$0] })
    }

    /// The state entering the stack and the state each layer produces, with the final norm applied
    /// to the last — the reference's `output_hidden_states` convention, so a divergence is located
    /// to a layer rather than guessed at from the logits.
    /// `keyPadding` marks the positions that may be ATTENDED TO, one flag per column. A right-padded
    /// batch needs it: a pad position attends to the real tokens and to the pads before it, so masking
    /// the pad keys changes the pad positions' own states. Those states reach a caller that reads the
    /// whole padded sequence, which is why the flag is not an optimization.
    func layerStates(_ tokens: MLXArray, keyPadding: MLXArray? = nil, normalizesLast: Bool = true) -> [MLXArray] {
        layerStates(fromEmbeddings: model.embedTokens(tokens), keyPadding: keyPadding, normalizesLast: normalizesLast)
    }

    /// ``layerStates(_:keyPadding:normalizesLast:)`` over already-embedded inputs `[batch, length, hidden]`,
    /// such as a sequence with image features spliced in. `rope` replaces the rotary of positions
    /// `0 ..< length` with a caller's table `[1, length, headDim]`, for a caller whose positions are not the
    /// indices. `normalizesLast` false leaves the last state before the final norm, for a decoder built only
    /// up to the layers a caller reads.
    func layerStates(fromEmbeddings embeddings: MLXArray, keyPadding: MLXArray? = nil,
                     rope: (cos: MLXArray, sin: MLXArray)? = nil, normalizesLast: Bool = true) -> [MLXArray] {
        var hidden = embeddings
        var states = [hidden]
        var mask = NFKMLXLanguageNet.causalMask(embeddings.shape[1], offset: 0)
        if let keyPadding {
            mask = mask + MLX.where(keyPadding.reshaped([1, -1]), MLXArray(Float(0)),
                                    MLXArray(Float(-1e9)))
        }
        for (index, layer) in model.layers.enumerated() {
            hidden = run(layer, index) {
                layer(hidden, mask: mask, cache: nil, layer: index, rope: rope, maskIsCausal: keyPadding == nil)
            } keeping: { [] } ?? hidden
            states.append(hidden)
        }
        if normalizesLast {
            states[states.count - 1] = model.norm(hidden)
        }
        return states
    }

    /// Layer `index` alone over `input` `[batch, length, hidden]` under the causal mask, its weights read in
    /// first where the layer streams: the layer run on a reference's own input. Nil where the pass skips it.
    func layerOutput(_ index: Int, _ input: MLXArray) -> MLXArray? {
        let layer = model.layers[index]
        let mask = NFKMLXLanguageNet.causalMask(input.shape[1], offset: 0)
        return run(layer, index) {
            layer(input, mask: mask, cache: nil, layer: index, maskIsCausal: true)
        } keeping: { [] }
    }

    /// Layer `index`'s output from `forward` under the stream
    /// (``NFKMLXLayerStream/run(_:layer:index:_:keeping:)``); nil where the pass skips it. `state` is what
    /// the layer wrote beside its output, such as its cache rows.
    private func run(_ layer: NFKLMBlock, _ index: Int, _ forward: () -> MLXArray,
                     keeping state: () -> [MLXArray]) -> MLXArray? {
        NFKMLXLayerStream.run(layerStream, layer: layer, index: index, forward, keeping: { [$0] + state() })
    }

    /// Throws the first failed read of a streamed layer. Every pass after a failed read skips every
    /// layer, so a caller holding a streamed decoder checks after each pass. Nothing is thrown where
    /// every layer is held. Introduced in InferKit 0.4.0.
    public func verifyStream() throws {
        if let failure = layerStream?.readFailure {
            throw failure
        }
    }

    /// Whether a streamed layer's read has failed, after which generation stops.
    var streamFailed: Bool { layerStream?.readFailure != nil }

    /// Throws for a streamed decoder: its streamed layers are read from the release on every pass and
    /// hold no parameters between passes for an optimizer to update or a quantization to replace.
    func requireHeldLayers(for purpose: String) throws {
        guard layerStream == nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "a streamed decoder does not \(purpose); load it with a residency that holds every layer")
        }
    }

    /// The output projection on its own: post-norm hidden states → logits.
    func logits(fromHidden hidden: MLXArray) -> MLXArray {
        if let lmHead { return lmHead.decoderProduct(hidden) }
        return model.embedTokens.asLinear(hidden)
    }

    /// An additive mask that forbids attending to later positions.
    static func causalMask(_ length: Int, offset: Int) -> MLXArray {
        let rows = MLXArray(0 ..< length).reshaped([length, 1]) + offset
        let columns = MLXArray(0 ..< (length + offset)).reshaped([1, length + offset])
        return MLX.where(columns .<= rows, MLXArray(Float(0)), MLXArray(Float(-1e9)))
    }
}
