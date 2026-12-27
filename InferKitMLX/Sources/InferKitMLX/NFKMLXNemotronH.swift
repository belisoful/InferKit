//
//  NFKMLXNemotronH.swift
//  InferKitMLX
//
//  The Nemotron-H decoder (`NemotronHForCausalLM`, NVIDIA, NVIDIA Open Model License), the hybrid
//  Mamba-attention decoder behind Nemotron Nano 2. Its layers interleave three mixers, one per block:
//  a Mamba-2 selective-scan (reused verbatim from `NFKMLXMamba2Mixer`), grouped-query attention with
//  no positional embedding (NoPE), and a ReLU-squared dense feed-forward. A `hybrid_override_pattern`
//  string names the mixer at each depth.
//
//  Unlike Granite 4.0-H, the feed-forward is its own block rather than a per-block companion to the
//  mixer, there are no scalar multipliers on the embedding, residual, or logits, and each block carries
//  a single pre-normalization: `residual + mixer(norm(residual))`. The Mamba mixer's gated output norm
//  normalizes within `n_groups` groups (HF's `Zamba2RMSNormGated`), the one numeric departure from the
//  ungrouped Codestral/Granite mixer.
//
//  Reference: HF `transformers` `NemotronHForCausalLM` (`modeling_nemotron_h.py`).
//
//  The module tree mirrors the checkpoint's own nesting (`model.embeddings`, `model.layers.N.norm`,
//  `model.layers.N.mixer.*`, `model.norm_f`, `lm_head`) with REAL submodules, not dotted keys, so an
//  unflattened weight routes in (the SigLIP2 / Mamba keys-split-on-dot lesson).
//

import Foundation
import InferKit
import MLX
import MLXFast
import MLXNN

/// Which mixer sits at a given depth. The raw values are the checkpoint's `layers_block_type` strings.
public enum NFKMLXNemotronLayerKind: String, Sendable {
    case mamba = "linear_attention"
    case attention = "full_attention"
    case mlp
    case moe
}

/// The geometry of a Nemotron-H decoder.
public struct NFKMLXNemotronHConfiguration: Sendable {
    public var hiddenSize: Int
    public var vocabularySize: Int
    public var rmsEpsilon: Float

    // Attention layers (grouped-query, no positional embedding, standard scale).
    public var headCount: Int
    public var keyValueHeadCount: Int
    public var headDimensions: Int

    // The Mamba-2 mixer.
    public var mambaHeadCount: Int
    public var mambaHeadDimensions: Int
    public var mambaGroupCount: Int
    public var mambaStateSize: Int
    /// The positions the Mamba layers' chunked scan takes at a time (`chunk_size`).
    public var mambaChunkSize: Int
    public var mambaConvolutionKernel: Int
    public var mambaConvolutionBias: Bool
    public var mambaProjectionBias: Bool
    public var timeStepMinimum: Float

    // The ReLU-squared dense feed-forward.
    public var intermediateSize: Int
    public var mlpBias: Bool

    /// One entry per layer, from `hybrid_override_pattern`.
    public var layerTypes: [NFKMLXNemotronLayerKind]

    public var layerCount: Int { layerTypes.count }

    public init(hiddenSize: Int = 4480, vocabularySize: Int = 131_072, rmsEpsilon: Float = 1e-5,
                headCount: Int = 40, keyValueHeadCount: Int = 8, headDimensions: Int = 128,
                mambaHeadCount: Int = 128, mambaHeadDimensions: Int = 80, mambaGroupCount: Int = 8,
                mambaStateSize: Int = 128, mambaConvolutionKernel: Int = 4,
                mambaConvolutionBias: Bool = true, mambaProjectionBias: Bool = false,
                timeStepMinimum: Float = 0.001, mambaChunkSize: Int = 128, intermediateSize: Int = 15680,
                mlpBias: Bool = false, layerTypes: [NFKMLXNemotronLayerKind]) {
        self.hiddenSize = hiddenSize
        self.vocabularySize = vocabularySize
        self.rmsEpsilon = rmsEpsilon
        self.headCount = headCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDimensions = headDimensions
        self.mambaHeadCount = mambaHeadCount
        self.mambaHeadDimensions = mambaHeadDimensions
        self.mambaGroupCount = mambaGroupCount
        self.mambaStateSize = mambaStateSize
        self.mambaConvolutionKernel = mambaConvolutionKernel
        self.mambaConvolutionBias = mambaConvolutionBias
        self.mambaProjectionBias = mambaProjectionBias
        self.timeStepMinimum = timeStepMinimum
        self.mambaChunkSize = mambaChunkSize
        self.intermediateSize = intermediateSize
        self.mlpBias = mlpBias
        self.layerTypes = layerTypes
    }

    /// The geometry the reused `NFKMLXMamba2Mixer` reads for a Mamba layer. The gated output norm groups
    /// by `n_groups`, and the discretization step clamps its lower bound at `time_step_min`.
    var mambaConfiguration: NFKMLXMamba2Configuration {
        NFKMLXMamba2Configuration(
            hiddenSize: hiddenSize, layerCount: layerCount, vocabularySize: vocabularySize,
            rmsEpsilon: rmsEpsilon, intermediateSize: mambaHeadCount * mambaHeadDimensions,
            headCount: mambaHeadCount, headDimensions: mambaHeadDimensions, stateSize: mambaStateSize,
            groupCount: mambaGroupCount, convolutionKernel: mambaConvolutionKernel,
            useConvolutionBias: mambaConvolutionBias, useProjectionBias: mambaProjectionBias,
            timeStepLowerLimit: timeStepMinimum, timeStepUpperLimit: .infinity,
            gatedNormGroups: mambaGroupCount, chunkSize: mambaChunkSize)
    }

    /// The released `nvidia/NVIDIA-Nemotron-Nano-9B-v2` pattern.
    public static let nano9B = NFKMLXNemotronHConfiguration(
        layerTypes: NFKMLXNemotronHConfiguration.layerKinds(
            fromPattern: "M-M-M-MM-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M*-M-MM-M-M-M-M-M-"))

    /// Parses a `hybrid_override_pattern` string into per-layer kinds. `M` mamba, `-` mlp, `*` attention,
    /// `E` mixture of experts.
    public static func layerKinds(fromPattern pattern: String) -> [NFKMLXNemotronLayerKind] {
        pattern.map {
            switch $0 {
            case "M": return .mamba
            case "*": return .attention
            case "E": return .moe
            default: return .mlp
            }
        }
    }

    /// Reads a Nemotron-H geometry from a Hugging Face `config.json` dictionary.
    public static func configuration(fromHuggingFace json: [String: Any]) throws
        -> NFKMLXNemotronHConfiguration {
        let modelType = json["model_type"] as? String
        guard modelType == "nemotron_h" else {
            throw NFKMLXError.unsupportedConfiguration(
                "expected model_type nemotron_h, found \(modelType ?? "nil")")
        }
        func int(_ key: String, _ fallback: Int) -> Int { (json[key] as? Int) ?? fallback }
        func float(_ key: String, _ fallback: Float) -> Float {
            if let d = json[key] as? Double { return Float(d) }
            if let i = json[key] as? Int { return Float(i) }
            return fallback
        }
        let hidden = int("hidden_size", 4480)
        let heads = int("num_attention_heads", 40)
        let kinds: [NFKMLXNemotronLayerKind]
        if let explicit = json["layers_block_type"] as? [String] {
            kinds = explicit.map { NFKMLXNemotronLayerKind(rawValue: $0) ?? .mlp }
        } else if let pattern = json["hybrid_override_pattern"] as? String {
            kinds = layerKinds(fromPattern: pattern)
        } else {
            throw NFKMLXError.unsupportedConfiguration(
                "nemotron_h config has neither layers_block_type nor hybrid_override_pattern")
        }
        let groups = (json["n_groups"] as? Int) ?? (json["mamba_num_groups"] as? Int) ?? 8
        return NFKMLXNemotronHConfiguration(
            hiddenSize: hidden,
            vocabularySize: int("vocab_size", 131_072),
            rmsEpsilon: float("layer_norm_epsilon", 1e-5),
            headCount: heads,
            keyValueHeadCount: int("num_key_value_heads", 8),
            headDimensions: (json["head_dim"] as? Int) ?? (hidden / heads),
            mambaHeadCount: int("mamba_num_heads", 128),
            mambaHeadDimensions: int("mamba_head_dim", 80),
            mambaGroupCount: groups,
            mambaStateSize: (json["ssm_state_size"] as? Int) ?? (json["mamba_state_dim"] as? Int) ?? 128,
            mambaConvolutionKernel: int("conv_kernel", 4),
            mambaConvolutionBias: (json["use_conv_bias"] as? Bool) ?? true,
            mambaProjectionBias: (json["use_bias"] as? Bool) ?? false,
            timeStepMinimum: float("time_step_min", 0.001),
            mambaChunkSize: int("chunk_size", 128),
            intermediateSize: int("intermediate_size", 15680),
            mlpBias: (json["mlp_bias"] as? Bool) ?? false,
            layerTypes: kinds)
    }
}

/// Standard RMS normalization, `weight · x · rsqrt(mean(x²) + eps)`.
final class NFKNemotronRMSNorm: Module, UnaryLayer {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let epsilon: Float

    init(dimensions: Int, eps: Float) {
        _weight.wrappedValue = MLXArray.ones([dimensions])
        epsilon = eps
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let f = x.asType(.float32)
        let variance = mean(f * f, axis: -1, keepDims: true)
        return weight * (f * rsqrt(variance + epsilon)).asType(x.dtype)
    }
}

/// Grouped-query attention with no positional embedding (NoPE) and the standard `1/√headDim` scale.
final class NFKNemotronAttention: Module, UnaryLayer {
    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "k_proj") var keyProjection: Linear
    @ModuleInfo(key: "v_proj") var valueProjection: Linear
    @ModuleInfo(key: "o_proj") var outputProjection: Linear
    let headCount: Int
    let keyValueHeadCount: Int
    let headDimensions: Int
    let scale: Float

    init(_ config: NFKMLXNemotronHConfiguration) {
        headCount = config.headCount
        keyValueHeadCount = config.keyValueHeadCount
        headDimensions = config.headDimensions
        scale = 1.0 / Float(headDimensions).squareRoot()
        _queryProjection.wrappedValue = NFKTrainingLinear(config.hiddenSize, headCount * headDimensions, bias: false)
        _keyProjection.wrappedValue = NFKTrainingLinear(config.hiddenSize, keyValueHeadCount * headDimensions, bias: false)
        _valueProjection.wrappedValue = NFKTrainingLinear(config.hiddenSize, keyValueHeadCount * headDimensions, bias: false)
        _outputProjection.wrappedValue = NFKTrainingLinear(headCount * headDimensions, config.hiddenSize, bias: false)
        super.init()
    }

    /// The layer over `hidden` after the positions `cache` holds: the new keys and values join the layer's
    /// slot, and the queries attend over everything it retains, the newest causally.
    func callAsFunction(_ hidden: MLXArray, cache: NFKMLXKeyValueCache, layer: Int) -> MLXArray {
        let batch = hidden.dim(0), length = hidden.dim(1)
        let q = queryProjection(hidden).reshaped([batch, length, headCount, headDimensions]).transposed(0, 2, 1, 3)
        var k = keyProjection(hidden).reshaped([batch, length, keyValueHeadCount, headDimensions]).transposed(0, 2, 1, 3)
        var v = valueProjection(hidden).reshaped([batch, length, keyValueHeadCount, headDimensions]).transposed(0, 2, 1, 3)
        (k, v) = cache.update(layer: layer, keys: k, values: v)
        let mask = length > 1 ? NFKMLXLanguageNet.causalMask(length, offset: k.dim(2) - length).asType(q.dtype) : nil
        let out: MLXArray
        if NFKReferenceRounding.isReduced(q) {
            out = NFKReferenceRounding.attention(queries: q, keys: k, values: v, scale: scale, mask: mask)
        } else {
            out = NFKMLXAttention.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale,
                                                    mask: mask.map { .array($0) } ?? .none)
        }
        return outputProjection(out.transposed(0, 2, 1, 3).reshaped([batch, length, headCount * headDimensions]))
    }

    func callAsFunction(_ hidden: MLXArray) -> MLXArray {
        let batch = hidden.dim(0), length = hidden.dim(1)
        // No rotary: Nemotron-H uses NoPE.
        let q = queryProjection(hidden).reshaped([batch, length, headCount, headDimensions]).transposed(0, 2, 1, 3)
        let k = keyProjection(hidden).reshaped([batch, length, keyValueHeadCount, headDimensions]).transposed(0, 2, 1, 3)
        let v = valueProjection(hidden).reshaped([batch, length, keyValueHeadCount, headDimensions]).transposed(0, 2, 1, 3)
        let out: MLXArray
        if NFKReferenceRounding.isReduced(q) {
            out = NFKReferenceRounding.attention(queries: q, keys: k, values: v, scale: scale,
                                                 mask: NFKMLXLanguageNet.causalMask(length, offset: 0))
        } else {
            out = NFKMLXAttention.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .causal)
        }
        return outputProjection(out.transposed(0, 2, 1, 3).reshaped([batch, length, headCount * headDimensions]))
    }
}

/// The dense feed-forward: `down_proj(relu(up_proj(x))²)`. Ungated, unlike the gated-linear MLPs the
/// language and Granite decoders use.
final class NFKNemotronMLP: Module, UnaryLayer {
    @ModuleInfo(key: "up_proj") var upProjection: Linear
    @ModuleInfo(key: "down_proj") var downProjection: Linear

    init(_ config: NFKMLXNemotronHConfiguration) {
        _upProjection.wrappedValue = NFKTrainingLinear(config.hiddenSize, config.intermediateSize, bias: config.mlpBias)
        _downProjection.wrappedValue = NFKTrainingLinear(config.intermediateSize, config.hiddenSize, bias: config.mlpBias)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let lifted = relu(upProjection(x))
        return downProjection(lifted * lifted)
    }
}

/// One Nemotron-H block: a single pre-normalization, one mixer, and a plain residual add. The mixer is
/// a Mamba-2 scan, NoPE attention, or the ReLU-squared feed-forward, all keyed `mixer` in the checkpoint.
final class NFKMLXNemotronBlock: Module {
    @ModuleInfo(key: "norm") var norm: NFKNemotronRMSNorm
    @ModuleInfo(key: "mixer") var mixer: Module & UnaryLayer

    init(_ config: NFKMLXNemotronHConfiguration, kind: NFKMLXNemotronLayerKind) {
        _norm.wrappedValue = NFKNemotronRMSNorm(dimensions: config.hiddenSize, eps: config.rmsEpsilon)
        switch kind {
        case .mamba:
            _mixer.wrappedValue = NFKMLXMamba2Mixer(config.mambaConfiguration)
        case .attention:
            _mixer.wrappedValue = NFKNemotronAttention(config)
        case .mlp, .moe:
            _mixer.wrappedValue = NFKNemotronMLP(config)
        }
        super.init()
    }

    func callAsFunction(_ hidden: MLXArray) -> MLXArray {
        hidden + mixer(norm(hidden))
    }

    /// The block after the positions `cache` holds: a Mamba mixer continues its slot's convolution and scan,
    /// an attention mixer attends over its slot's rows, and a feed-forward reads the new positions alone.
    func callAsFunction(_ hidden: MLXArray, cache: NFKMLXRecurrentCache, layer: Int) -> MLXArray {
        let normalized = norm(hidden)
        if let mamba = mixer as? NFKMLXMamba2Mixer {
            return hidden + mamba(normalized, cache: cache.mamba[layer])
        }
        if let attention = mixer as? NFKNemotronAttention, let keyValues = cache.attention {
            return hidden + attention(normalized, cache: keyValues, layer: layer)
        }
        return hidden + mixer(normalized)
    }
}

/// The Nemotron-H backbone: the token embedding, the hybrid block stack, and the final normalization.
final class NFKMLXNemotronModel: Module {
    @ModuleInfo(key: "embeddings") var embeddings: Embedding
    @ModuleInfo(key: "layers") var layers: [NFKMLXNemotronBlock]
    @ModuleInfo(key: "norm_f") var finalNorm: NFKNemotronRMSNorm

    init(_ config: NFKMLXNemotronHConfiguration) {
        _embeddings.wrappedValue = Embedding(embeddingCount: config.vocabularySize,
                                             dimensions: config.hiddenSize)
        _layers.wrappedValue = config.layerTypes.map { NFKMLXNemotronBlock(config, kind: $0) }
        _finalNorm.wrappedValue = NFKNemotronRMSNorm(dimensions: config.hiddenSize, eps: config.rmsEpsilon)
        super.init()
    }
}

/// The Nemotron-H decoder: the embedding, the hybrid block stack, the final normalization, and the
/// untied output projection. No scalar multipliers scale any stage.
public final class NFKMLXNemotronHNet: Module {
    let config: NFKMLXNemotronHConfiguration

    @ModuleInfo(key: "model") var model: NFKMLXNemotronModel
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    /// The reader of the blocks a streamed load leaves in the release, read in their turn on every pass;
    /// nil where every block is held. Introduced in InferKit 0.4.0.
    public internal(set) var layerStream: NFKMLXLayerStream?

    /// Throws the first failed read of a streamed block. Every pass after a failed read skips every
    /// block, so a caller holding a streamed decoder checks after each pass. Nothing is thrown where
    /// every block is held. Introduced in InferKit 0.4.0.
    public func verifyStream() throws {
        if let failure = layerStream?.readFailure {
            throw failure
        }
    }

    public init(_ config: NFKMLXNemotronHConfiguration) {
        self.config = config
        _model.wrappedValue = NFKMLXNemotronModel(config)
        _lmHead.wrappedValue = NFKTrainingLinear(config.hiddenSize, config.vocabularySize, bias: false)
        super.init()
    }

    /// The state entering each block: `[embedding, block0, … , blockN-1]`, before the final
    /// normalization, for per-seam parity isolation.
    public func blockStates(_ tokens: MLXArray) -> [MLXArray] {
        var hidden = model.embeddings(tokens)
        var states = [hidden]
        for (index, layer) in model.layers.enumerated() {
            guard let next = NFKMLXLayerStream.run(layerStream, layer: layer, index: index, { layer(hidden) },
                                                   keeping: { [$0] }) else {
                continue
            }
            hidden = next
            states.append(hidden)
        }
        return states
    }

    public func hiddenStates(_ tokens: MLXArray) -> MLXArray {
        model.finalNorm(blockStates(tokens).last!)
    }

    /// The logits `[batch, vocabulary]` at the last of `tokens`, which follow the positions `cache` holds; the
    /// cache takes the new positions.
    func lastLogits(_ tokens: MLXArray, cache: NFKMLXRecurrentCache) -> MLXArray {
        let length = tokens.dim(1)
        var hidden = model.embeddings(tokens)
        for (index, layer) in model.layers.enumerated() {
            guard let next = NFKMLXLayerStream.run(layerStream, layer: layer, index: index, {
                layer(hidden, cache: cache, layer: index)
            }, keeping: { [$0] + [cache.mamba[index]?.convolutionInputs, cache.mamba[index]?.state].compactMap { $0 }
                + (cache.attention?.arrays(layer: index) ?? []) }) else {
                continue
            }
            hidden = next
        }
        cache.advance(by: length)
        return lmHead(model.finalNorm(hidden[0..., (length - 1)...]))[0..., 0]
    }

    public func callAsFunction(_ tokens: MLXArray) -> MLXArray {
        lmHead(hiddenStates(tokens))
    }
}

/// Builders and the released-weight loader for the Nemotron-H decoder.
@objc(NFKMLXNemotronH)
public final class NFKMLXNemotronH: NSObject {
    public static func makeNet(_ config: NFKMLXNemotronHConfiguration) -> NFKMLXNemotronHNet {
        NFKMLXNemotronHNet(config)
    }

    public static func configuration(fromDirectory directory: URL) throws
        -> NFKMLXNemotronHConfiguration {
        let url = directory.appendingPathComponent("config.json")
        let json = try JSONSerialization.jsonObject(with: try Data(contentsOf: url)) as? [String: Any] ?? [:]
        return try NFKMLXNemotronHConfiguration.configuration(fromHuggingFace: json)
    }

    /// Loads a released Nemotron-H decoder from its directory. The released checkpoint carries the
    /// original `backbone.*` naming (the module tree here follows the transformers-integrated `model.*`
    /// naming, which the tiny oracle records), so the backbone prefix is remapped on load. The depthwise
    /// convolution weight is squeezed `[C, 1, K]` → `[C, K]`, and any multi-token prediction (`mtp.*`)
    /// tensors a release carries are skipped, as transformers skips them.
    public static func loadWeights(into net: NFKMLXNemotronHNet, fromDirectory directory: URL,
                                   precision: NFKMLXWeightPrecision = .checkpoint) throws {
        try loadWeights(into: net, fromDirectory: directory, precision: precision, remap: moduleKey(of:))
    }

    private static func loadWeights(into net: NFKMLXNemotronHNet, fromDirectory directory: URL,
                                    precision: NFKMLXWeightPrecision, remap: (String) -> String?,
                                    adding placeholders: [(String, MLXArray)] = []) throws {
        let read = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, remap: remap)
        let merged = read.map { name, value in
            (name, name.hasSuffix("conv1d.weight") && value.ndim == 3
                 ? value.reshaped([value.dim(0), value.dim(2)]) : value)
        }
        try NFKMLXWeights.apply(merged + placeholders, to: net, verifyShapes: !placeholders.isEmpty)
    }

    /// The module key a release tensor loads into: `backbone.` read as `model.`, and nil for a
    /// multi-token prediction (`mtp.*`) tensor.
    static func moduleKey(of key: String) -> String? {
        if key.hasPrefix("mtp.") || key.hasPrefix("model.mtp") { return nil }
        return key.hasPrefix("backbone.") ? "model." + key.dropFirst("backbone.".count) : key
    }

    /// The block a release tensor belongs to and its name inside the block, or nil outside the blocks.
    static func block(ofKey key: String) -> (layer: Int, name: String)? {
        moduleKey(of: key).flatMap { name in
            name.hasPrefix("model.") ? NFKMLXLayerStream.layer(ofDecoderName: String(name.dropFirst("model.".count))) : nil
        }
    }

    /// The blocks a release's load leaves in the release under `residency`, as
    /// ``NFKMLXLayerStream/plannedLayers(residency:budget:footprint:fitsWhole:)`` plans them; empty where it
    /// holds them all.
    static func streamedLayers(directory: URL, precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                               budget: Int = NFKMLXResidencyBudget.current(), reserving reserved: Int = 0) throws -> Set<Int> {
        try NFKMLXLayerStream.plannedLayers(residency: residency, budget: budget, footprint: {
            try NFKMLXLayerStream.footprint(directory: directory, precision: precision,
                                            includes: { moduleKey(of: $0) != nil }, layerOf: { block(ofKey: $0)?.layer })
        }, fitsWhole: {
            try NFKMLXReleaseWeights.verifyFits(inDirectory: directory, precision: precision, reserve: reserved)
        })
    }

    /// Loads a released decoder with the blocks `residency` plans to leave in the release read in their
    /// turn on every pass (``NFKMLXNemotronHNet/layerStream``), and every other tensor held. Under
    /// ``NFKMLXResidency/automatic`` a release that fits loads whole, as
    /// ``loadWeights(into:fromDirectory:precision:)`` loads it. Only a caller that checks
    /// ``NFKMLXNemotronHNet/verifyStream()`` after each pass loads a streamed decoder. `reserved` is what
    /// something held beside the decoder, such as a draft, takes from the check a whole load makes; `budget`
    /// already leaves it out.
    static func loadWeights(into net: NFKMLXNemotronHNet, fromDirectory directory: URL,
                            precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                            budget: Int = NFKMLXResidencyBudget.current(), reserving reserved: Int = 0) throws {
        let streamed = try streamedLayers(directory: directory, precision: precision, residency: residency, budget: budget,
                                          reserving: reserved)
        guard let vacated = try NFKMLXLayerStream.vacating(
            streamed, of: net.model.layers, prefix: "model.layers.", directory: directory, precision: precision,
            layerOf: block(ofKey:), shaping: { name, shape in
                name.hasSuffix("conv1d.weight") && shape.count == 3 ? [shape[0], shape[2]] : shape
            }) else {
            try loadWeights(into: net, fromDirectory: directory, precision: precision)
            return
        }
        try loadWeights(into: net, fromDirectory: directory, precision: precision, remap: { key in
            block(ofKey: key).map { streamed.contains($0.layer) } == true ? nil : moduleKey(of: key)
        }, adding: vacated.placeholders)
        net.layerStream = vacated.stream
        vacated.stream.prime()
    }
}

/// The reused Mamba-2 mixer is `UnaryLayer`-shaped already; the conformance lets a block hold it beside
/// the attention and feed-forward mixers under one `mixer` key.
extension NFKMLXMamba2Mixer: UnaryLayer {}
