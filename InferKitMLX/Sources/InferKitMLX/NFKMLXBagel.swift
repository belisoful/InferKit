//
//  NFKMLXBagel.swift
//  InferKitMLX
//
//  BAGEL-7B-MoT (ByteDance Seed): one decoder that reads and writes both text and images. The decoder is
//  a Qwen2.5-7B stack in which every layer holds two complete weight sets, a mixture of transformers:
//  the understanding set reads text and SigLIP image features, and the generation set reads FLUX
//  autoencoder latents being denoised. Attention runs jointly over the whole sequence, so latents attend
//  to the text and images before them through one key-value cache.
//
//  The pieces, by key prefix in the release's `ema.safetensors`:
//  - `language_model`: the mixture-of-transformers decoder and its untied head.
//  - `vit_model`: a 26-layer SigLIP so400m tower over flattened 14×14 patches (NaViT).
//  - `connector`, `vit_pos_embed`: the projection of SigLIP features to the decoder's width and a fixed
//    2-D sine-cosine table added after it.
//  - `vae2llm`, `llm2vae`, `time_embedder`, `latent_pos_embed`: the latent token embedding and velocity
//    readout of the rectified-flow generator.
//  The FLUX.1 autoencoder (`ae.safetensors`) encodes and decodes the latents.
//

import Foundation
import InferKit
import MLX
import MLXFast
import MLXNN

// MARK: - Configuration

/// The geometry of a BAGEL release.
///
/// - Since: InferKit 0.4.0
public struct NFKMLXBagelConfiguration: Sendable {
    /// The decoder's geometry. `attentionBias` and `normalizesQueryAndKey` are set; each layer also holds
    /// a generation twin of every weight.
    public var language: NFKMLXLanguageConfiguration
    /// The SigLIP tower's geometry. The release runs one layer fewer than its `vit_config.json` states.
    public var vision: NFKMLXSigLIPConfiguration
    /// The side of the square ViT position grid the flattened patch ids index (70).
    public var visionPatchesPerSide: Int
    /// The autoencoder's latent channels (16).
    public var latentChannels: Int
    /// The autoencoder's spatial downsampling (8).
    public var autoencoderDownsample: Int
    /// The side of the square latent patch folded into one token (2).
    public var latentPatchSize: Int
    /// The side of the latent position grid the latent ids index. The release's checkpoint table is
    /// 64 × 64, as its inference script sets; its `config.json` states 32.
    public var latentPatchesPerSide: Int
    /// Whether each layer's generation weights are built. An understanding-only network answers
    /// questions about images and holds half the decoder.
    public var includesGeneration: Bool

    public init(language: NFKMLXLanguageConfiguration, vision: NFKMLXSigLIPConfiguration,
                visionPatchesPerSide: Int = 70, latentChannels: Int = 16, autoencoderDownsample: Int = 8,
                latentPatchSize: Int = 2, latentPatchesPerSide: Int = 64, includesGeneration: Bool = true) {
        self.language = language
        self.vision = vision
        self.visionPatchesPerSide = visionPatchesPerSide
        self.latentChannels = latentChannels
        self.autoencoderDownsample = autoencoderDownsample
        self.latentPatchSize = latentPatchSize
        self.latentPatchesPerSide = latentPatchesPerSide
        self.includesGeneration = includesGeneration
    }

    /// The channels of one latent token: a `latentPatchSize²` block of latent pixels (64).
    public var latentTokenChannels: Int { latentPatchSize * latentPatchSize * latentChannels }
    /// The pixel stride of one latent token (16).
    public var latentStride: Int { autoencoderDownsample * latentPatchSize }

    /// Reads a release directory's `config.json` (or `llm_config.json` and `vit_config.json`) with the
    /// overrides the reference's loader applies: QK-norm on, untied head, and one ViT layer dropped.
    ///
    /// - Since: InferKit 0.4.0
    public static func configuration(directoryURL: URL) throws -> NFKMLXBagelConfiguration {
        func json(_ name: String) -> [String: Any]? {
            guard let data = try? Data(contentsOf: directoryURL.appendingPathComponent(name)) else { return nil }
            return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        }
        let root = json("config.json") ?? [:]
        guard let llm = (root["llm_config"] as? [String: Any]) ?? json("llm_config.json"),
              let vit = (root["vit_config"] as? [String: Any]) ?? json("vit_config.json") else {
            throw NFKMLXBagelError.missingConfiguration(directoryURL.path)
        }
        return configuration(llm: llm, vit: vit, root: root)
    }

    static func configuration(llm: [String: Any], vit: [String: Any], root: [String: Any]) -> NFKMLXBagelConfiguration {
        func integer(_ dictionary: [String: Any], _ key: String, _ fallback: Int) -> Int {
            (dictionary[key] as? NSNumber)?.intValue ?? fallback
        }
        func float(_ dictionary: [String: Any], _ key: String, _ fallback: Float) -> Float {
            (dictionary[key] as? NSNumber)?.floatValue ?? fallback
        }
        var language = NFKMLXLanguageConfiguration()
        language.hiddenSize = integer(llm, "hidden_size", 3584)
        language.layerCount = integer(llm, "num_hidden_layers", 28)
        language.headCount = integer(llm, "num_attention_heads", 28)
        language.keyValueHeadCount = integer(llm, "num_key_value_heads", 4)
        language.headDimensions = language.hiddenSize / language.headCount
        language.intermediateSize = integer(llm, "intermediate_size", 18944)
        language.vocabularySize = integer(llm, "vocab_size", 152064)
        language.ropeTheta = float(llm, "rope_theta", 1_000_000)
        language.rmsEpsilon = float(llm, "rms_norm_eps", 1e-6)
        language.attentionBias = true
        language.normalizesQueryAndKey = true
        language.tiesWordEmbeddings = false
        language.maximumPositions = integer(llm, "max_position_embeddings", 32768)
        let vision = NFKMLXSigLIPConfiguration(
            hiddenSize: integer(vit, "hidden_size", 1152),
            layerCount: integer(vit, "num_hidden_layers", 27) - 1,
            headCount: integer(vit, "num_attention_heads", 16),
            intermediateSize: integer(vit, "intermediate_size", 4304),
            patchSize: integer(vit, "patch_size", 14),
            imageSize: integer(vit, "image_size", 980),
            layerNormEpsilon: float(vit, "layer_norm_eps", 1e-6))
        let autoencoder = (root["vae_config"] as? [String: Any]) ?? [:]
        return NFKMLXBagelConfiguration(
            language: language, vision: vision,
            visionPatchesPerSide: integer(root, "vit_max_num_patch_per_side", 70),
            latentChannels: integer(autoencoder, "z_channels", 16),
            autoencoderDownsample: integer(autoencoder, "downsample", 8),
            latentPatchSize: integer(root, "latent_patch_size", 2))
    }
}

/// Errors a BAGEL load or run reports.
///
/// - Since: InferKit 0.4.0
public enum NFKMLXBagelError: Error, CustomStringConvertible {
    case missingConfiguration(String)
    case missingWeights(String)
    case missingGenerationWeights
    case invalidImageSize(width: Int, height: Int, stride: Int)

    public var description: String {
        switch self {
        case .missingConfiguration(let path):
            return "No BAGEL config.json, or llm_config.json and vit_config.json, in \(path)."
        case .missingWeights(let path):
            return "No BAGEL weights (ema.safetensors) in \(path)."
        case .missingGenerationWeights:
            return "The network was loaded for understanding only and holds no generation weights."
        case .invalidImageSize(let width, let height, let stride):
            return "A BAGEL image is \(width) × \(height); both sides must be positive multiples of \(stride)."
        }
    }
}

// MARK: - Shared pieces

/// transformers' `Qwen2RMSNorm`: normalized in float32, rounded to the input's type, then scaled by the
/// weight in the weight's type.
func nfkBagelNorm(_ norm: RMSNorm, _ x: MLXArray) -> MLXArray {
    let wide = x.asType(.float32)
    let normalized = wide * rsqrt((wide * wide).mean(axis: -1, keepDims: true) + norm.eps)
    return norm.weight * normalized.asType(x.dtype)
}

/// A fixed 2-D sine-cosine table stored in the checkpoint: `pos_embed` is `[side², width]`, row `h·side + w`.
final class NFKBagelPositionTable: Module {
    @ParameterInfo(key: "pos_embed") var table: MLXArray

    init(side: Int, width: Int) {
        _table.wrappedValue = MLXArray.zeros([side * side, width])
        super.init()
    }

    func callAsFunction(_ ids: MLXArray) -> MLXArray { table[ids] }
}

/// DiT's timestep embedder: a 256-wide `[cos, sin]` frequency embedding, then two projections around a SiLU.
final class NFKBagelTimestepEmbedder: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    static let frequencyWidth = 256

    init(width: Int) {
        _fc1.wrappedValue = NFKTrainingLinear(Self.frequencyWidth, width, bias: true)
        _fc2.wrappedValue = NFKTrainingLinear(width, width, bias: true)
        super.init()
    }

    /// `timesteps` is `[n]` in `[0, 1]`, unscaled. Returns `[n, width]` in the projections' type.
    func callAsFunction(_ timesteps: MLXArray) -> MLXArray {
        let half = Self.frequencyWidth / 2
        let exponents = MLXArray((0 ..< half).map { Float($0) }) * Float(-log(10_000.0) / Double(half))
        let frequencies = MLX.exp(exponents)
        let arguments = timesteps.asType(.float32).expandedDimensions(axis: 1) * frequencies.expandedDimensions(axis: 0)
        let embedding = concatenated([MLX.cos(arguments), MLX.sin(arguments)], axis: -1).asType(fc1.weight.dtype)
        return fc2(NFKReferenceRounding.silu(fc1(embedding)))
    }
}

/// The SigLIP-to-decoder projection: two linear maps around the tanh-approximate GELU.
final class NFKBagelConnector: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(inputWidth: Int, width: Int) {
        _fc1.wrappedValue = NFKTrainingLinear(inputWidth, width, bias: true)
        _fc2.wrappedValue = NFKTrainingLinear(width, width, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(NFKReferenceRounding.geluTanh(fc1(x))) }
}

// MARK: - SigLIP NaViT tower

/// SigLIP's embedding over flattened patches: a linear map of each `patch × patch × 3` row, plus a
/// learned position row chosen by the patch's flattened id.
final class NFKBagelVisionEmbeddings: Module {
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Linear
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    init(_ c: NFKMLXSigLIPConfiguration) {
        _patchEmbedding.wrappedValue = NFKTrainingLinear(3 * c.patchSize * c.patchSize, c.hiddenSize, bias: true)
        _positionEmbedding.wrappedValue = Embedding(embeddingCount: c.positionCount, dimensions: c.hiddenSize)
        super.init()
    }
}

/// The `vision_model` subtree: embeddings, the encoder, and the closing layer norm.
final class NFKBagelVisionModel: Module {
    @ModuleInfo(key: "embeddings") var embeddings: NFKBagelVisionEmbeddings
    @ModuleInfo(key: "encoder") var encoder: NFKSigLIPEncoder
    @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm

    init(_ c: NFKMLXSigLIPConfiguration) {
        _embeddings.wrappedValue = NFKBagelVisionEmbeddings(c)
        let encoder = NFKSigLIPEncoder(c)
        // The reference runs SigLIP through flash-attn 2.
        encoder.layers.forEach { $0.attention.flashAttentionTile = 64 }
        _encoder.wrappedValue = encoder
        _postLayerNorm.wrappedValue = NFKLayerNorm(dimensions: c.hiddenSize, eps: c.layerNormEpsilon)
        super.init()
    }

    /// `patches` is `[count, patch·patch·3]` for one image and `positionIds` its `[count]` flattened ids.
    /// Every patch of the image attends to every other. Returns `[count, hidden]`.
    func callAsFunction(_ patches: MLXArray, positionIds: MLXArray) -> MLXArray {
        let embedded = embeddings.patchEmbedding(patches) + embeddings.positionEmbedding(positionIds)
        var hidden = embedded.expandedDimensions(axis: 0)
        for layer in encoder.layers {
            hidden = layer(hidden)
        }
        return postLayerNorm(hidden).squeezed(axis: 0)
    }
}

/// The `vit_model` wrapper the release's keys carry.
final class NFKBagelVision: Module {
    @ModuleInfo(key: "vision_model") var visionModel: NFKBagelVisionModel

    init(_ c: NFKMLXSigLIPConfiguration) {
        _visionModel.wrappedValue = NFKBagelVisionModel(c)
        super.init()
    }
}

// MARK: - Mixture-of-transformers decoder

/// Which weight set each row of a query chunk passes through.
///
/// @discussion An understanding chunk (text, SigLIP features) runs every row through the understanding
/// weights. A generation chunk is an image's latents between its two marker tokens: the markers take the
/// understanding weights and the latents the generation weights, and the whole chunk takes the generation
/// mode's float32 query and key norms.
enum NFKBagelRouting {
    case understanding
    case generation(latentRows: Range<Int>)
}

/// Splits `x` along its first axis into the rows before, inside, and after `rows`.
private func nfkBagelSplit(_ x: MLXArray, _ rows: Range<Int>) -> (MLXArray?, MLXArray, MLXArray?) {
    let count = x.dim(0)
    let before = rows.lowerBound > 0 ? x[0 ..< rows.lowerBound] : nil
    let after = rows.upperBound < count ? x[rows.upperBound ..< count] : nil
    return (before, x[rows], after)
}

/// Applies the understanding map to the rows outside `rows` and the generation map to those inside,
/// keeping row order.
private func nfkBagelRouted(_ x: MLXArray, _ routing: NFKBagelRouting,
                            understanding: (MLXArray) -> MLXArray,
                            generation: (MLXArray) -> MLXArray) -> MLXArray {
    switch routing {
    case .understanding:
        return understanding(x)
    case .generation(let rows):
        let (before, inside, after) = nfkBagelSplit(x, rows)
        var parts = [MLXArray]()
        if let before { parts.append(understanding(before)) }
        parts.append(generation(inside))
        if let after { parts.append(understanding(after)) }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }
}

/// `x` `[length, heads, headDim]` rotated by the rotary tables `cos` and `sin` (`[length, headDim]`) and rounded
/// to `type`.
func nfkBagelRotated(_ x: MLXArray, cos: MLXArray, sin: MLXArray, type: DType) -> MLXArray {
    let rotaryCos = cos.expandedDimensions(axis: 1), rotarySin = sin.expandedDimensions(axis: 1)
    return (x * rotaryCos + NFKLMAttention.rotateHalf(x) * rotarySin).asType(type)
}

/// `PackedAttentionMoT`: grouped-query attention whose projections and query/key norms each have a
/// generation twin.
final class NFKBagelAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "k_proj") var keyProjection: Linear
    @ModuleInfo(key: "v_proj") var valueProjection: Linear
    @ModuleInfo(key: "o_proj") var outputProjection: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var keyNorm: RMSNorm
    @ModuleInfo(key: "q_proj_moe_gen") var generationQueryProjection: Linear?
    @ModuleInfo(key: "k_proj_moe_gen") var generationKeyProjection: Linear?
    @ModuleInfo(key: "v_proj_moe_gen") var generationValueProjection: Linear?
    @ModuleInfo(key: "o_proj_moe_gen") var generationOutputProjection: Linear?
    @ModuleInfo(key: "q_norm_moe_gen") var generationQueryNorm: RMSNorm?
    @ModuleInfo(key: "k_norm_moe_gen") var generationKeyNorm: RMSNorm?

    let heads: Int
    let keyValueHeads: Int
    let headDimensions: Int
    let scale: Float

    init(_ c: NFKMLXLanguageConfiguration, includesGeneration: Bool) {
        heads = c.headCount
        keyValueHeads = c.keyValueHeadCount
        headDimensions = c.headDimensions
        scale = 1 / sqrt(Float(c.headDimensions))
        let queryWidth = c.headCount * c.headDimensions, keyWidth = c.keyValueHeadCount * c.headDimensions
        _queryProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, queryWidth, bias: true)
        _keyProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, keyWidth, bias: true)
        _valueProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, keyWidth, bias: true)
        _outputProjection.wrappedValue = NFKTrainingLinear(queryWidth, c.hiddenSize, bias: false)
        _queryNorm.wrappedValue = RMSNorm(dimensions: c.headDimensions, eps: c.rmsEpsilon)
        _keyNorm.wrappedValue = RMSNorm(dimensions: c.headDimensions, eps: c.rmsEpsilon)
        if includesGeneration {
            _generationQueryProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, queryWidth, bias: true)
            _generationKeyProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, keyWidth, bias: true)
            _generationValueProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, keyWidth, bias: true)
            _generationOutputProjection.wrappedValue = NFKTrainingLinear(queryWidth, c.hiddenSize, bias: false)
            _generationQueryNorm.wrappedValue = RMSNorm(dimensions: c.headDimensions, eps: c.rmsEpsilon)
            _generationKeyNorm.wrappedValue = RMSNorm(dimensions: c.headDimensions, eps: c.rmsEpsilon)
        }
        super.init()
    }

    /// `x` is the normalized chunk `[length, hidden]`; `cos` and `sin` are `[length, headDim]` in `x`'s
    /// type. The chunk's keys and values append to `cache` at `layer` when `update` is set; the chunk
    /// attends to the cached rows and to itself, causally when `causal` is set (aligned to the last key).
    func callAsFunction(_ x: MLXArray, routing: NFKBagelRouting, cos: MLXArray, sin: MLXArray,
                        cache: inout NFKMLXBagelContext, layer: Int, causal: Bool, update: Bool) -> MLXArray {
        let length = x.dim(0)
        let generationQuery = generationQueryProjection, generationKey = generationKeyProjection
        let generationValue = generationValueProjection
        var queries = nfkBagelRouted(x, routing, understanding: { self.queryProjection($0) },
                                     generation: { generationQuery!($0) })
            .reshaped([length, heads, headDimensions])
        var keys = nfkBagelRouted(x, routing, understanding: { self.keyProjection($0) },
                                  generation: { generationKey!($0) })
            .reshaped([length, keyValueHeads, headDimensions])
        let values = nfkBagelRouted(x, routing, understanding: { self.valueProjection($0) },
                                    generation: { generationValue!($0) })
            .reshaped([length, keyValueHeads, headDimensions])

        switch routing {
        case .understanding:
            queries = nfkBagelNorm(queryNorm, queries)
            keys = nfkBagelNorm(keyNorm, keys)
        case .generation:
            // The reference widens a generation chunk's queries and keys to float32 before its norms, so
            // they and the rotary run in float32 and round once, after the rotation.
            let generationQueryNorm = generationQueryNorm!, generationKeyNorm = generationKeyNorm!
            queries = nfkBagelRouted(queries.asType(.float32), routing,
                                     understanding: { nfkBagelNorm(self.queryNorm, $0) },
                                     generation: { nfkBagelNorm(generationQueryNorm, $0) })
            keys = nfkBagelRouted(keys.asType(.float32), routing,
                                  understanding: { nfkBagelNorm(self.keyNorm, $0) },
                                  generation: { nfkBagelNorm(generationKeyNorm, $0) })
        }

        queries = nfkBagelRotated(queries, cos: cos, sin: sin, type: x.dtype)
        keys = nfkBagelRotated(keys, cos: cos, sin: sin, type: x.dtype)

        // [1, heads, length, headDim], the layout the fused attention and the cache use.
        let chunkKeys = keys.transposed(1, 0, 2).expandedDimensions(axis: 0)
        let chunkValues = values.asType(x.dtype).transposed(1, 0, 2).expandedDimensions(axis: 0)
        var allKeys = chunkKeys, allValues = chunkValues
        if let pastKeys = cache.keys[layer], let pastValues = cache.values[layer] {
            allKeys = concatenated([pastKeys, chunkKeys], axis: 2)
            allValues = concatenated([pastValues, chunkValues], axis: 2)
        }
        if update {
            cache.keys[layer] = allKeys
            cache.values[layer] = allValues
        }
        let stackedQueries = queries.transposed(1, 0, 2).expandedDimensions(axis: 0)
        let attention: MLXArray
        if NFKReferenceRounding.isReduced(stackedQueries) {
            // The reference attends through flash-attn 2, whose tiles round the probabilities.
            let mask = causal && length > 1
                ? NFKMLXLanguageNet.causalMask(length, offset: allKeys.dim(2) - length) : nil
            attention = NFKReferenceRounding.flashAttention2(queries: stackedQueries, keys: allKeys, values: allValues,
                                                             mask: mask)
        } else {
            attention = NFKMLXAttention.scaledDotProductAttention(queries: stackedQueries, keys: allKeys, values: allValues,
                                                          scale: scale, mask: causal && length > 1 ? .causal : .none)
        }
        let merged = attention.squeezed(axis: 0).transposed(1, 0, 2).reshaped([length, heads * headDimensions])
        let generationOutput = generationOutputProjection
        return nfkBagelRouted(merged, routing, understanding: { self.outputProjection($0) },
                              generation: { generationOutput!($0) })
    }
}

/// `Qwen2MoTDecoderLayer`: a pre-normalized attention and SwiGLU feed-forward, each with a generation twin.
final class NFKBagelLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKBagelAttention
    @ModuleInfo(key: "mlp") var feedForward: NFKLMFeedForward
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionNorm: RMSNorm
    @ModuleInfo(key: "mlp_moe_gen") var generationFeedForward: NFKLMFeedForward?
    @ModuleInfo(key: "input_layernorm_moe_gen") var generationInputNorm: RMSNorm?
    @ModuleInfo(key: "post_attention_layernorm_moe_gen") var generationPostAttentionNorm: RMSNorm?

    init(_ c: NFKMLXLanguageConfiguration, includesGeneration: Bool) {
        _attention.wrappedValue = NFKBagelAttention(c, includesGeneration: includesGeneration)
        _feedForward.wrappedValue = NFKLMFeedForward(hiddenSize: c.hiddenSize, intermediateSize: c.intermediateSize)
        _inputNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _postAttentionNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        if includesGeneration {
            _generationFeedForward.wrappedValue = NFKLMFeedForward(hiddenSize: c.hiddenSize,
                                                                   intermediateSize: c.intermediateSize)
            _generationInputNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
            _generationPostAttentionNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        }
        super.init()
    }

    func callAsFunction(_ x: MLXArray, routing: NFKBagelRouting, cos: MLXArray, sin: MLXArray,
                        cache: inout NFKMLXBagelContext, layer: Int, causal: Bool, update: Bool) -> MLXArray {
        let generationInputNorm = generationInputNorm, generationPostNorm = generationPostAttentionNorm
        let generationFeedForward = generationFeedForward
        let normalized = nfkBagelRouted(x, routing, understanding: { nfkBagelNorm(self.inputNorm, $0) },
                                        generation: { nfkBagelNorm(generationInputNorm!, $0) })
        let attended = x + attention(normalized, routing: routing, cos: cos, sin: sin, cache: &cache,
                                     layer: layer, causal: causal, update: update)
        let fed = nfkBagelRouted(attended, routing,
                                 understanding: { self.feedForward(nfkBagelNorm(self.postAttentionNorm, $0)) },
                                 generation: { generationFeedForward!(nfkBagelNorm(generationPostNorm!, $0)) })
        return attended + fed
    }
}

/// The decoder's `model` subtree.
final class NFKBagelDecoder: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [NFKBagelLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "norm_moe_gen") var generationNorm: RMSNorm?

    init(_ c: NFKMLXLanguageConfiguration, includesGeneration: Bool) {
        _embedTokens.wrappedValue = Embedding(embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        _layers.wrappedValue = (0 ..< c.layerCount).map { _ in NFKBagelLayer(c, includesGeneration: includesGeneration) }
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _generationNorm.wrappedValue = includesGeneration ? RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon) : nil
        super.init()
    }
}

/// The `language_model` subtree: the decoder and its untied head.
final class NFKBagelLanguageModel: Module {
    @ModuleInfo(key: "model") var model: NFKBagelDecoder
    @ModuleInfo(key: "lm_head") var head: Linear

    init(_ c: NFKMLXLanguageConfiguration, includesGeneration: Bool) {
        _model.wrappedValue = NFKBagelDecoder(c, includesGeneration: includesGeneration)
        _head.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.vocabularySize, bias: false)
        super.init()
    }
}

// MARK: - Context

/// What the decoder has read: one key-value cache per layer and the next rotary position.
///
/// @discussion A context is a value. Copying one snapshots it, which is how the classifier-free guidance
/// contexts are taken: the text-free context is the main context before the last prompt, and the
/// image-free context never receives an image. Each text token advances the rotary position by one; an
/// image advances it by one in total, since all its tokens and its two markers share a position.
///
/// - Since: InferKit 0.4.0
public struct NFKMLXBagelContext {
    var keys: [MLXArray?]
    var values: [MLXArray?]
    /// The rotary position the next token takes.
    public internal(set) var position: Int
    /// The number of cached rows.
    public var length: Int { keys.first.flatMap { $0?.dim(2) } ?? 0 }

    init(layerCount: Int) {
        keys = Array(repeating: nil, count: layerCount)
        values = Array(repeating: nil, count: layerCount)
        position = 0
    }
}

// MARK: - Generation options

/// How classifier-free guidance renormalizes the guided velocity.
///
/// - Since: InferKit 0.4.0
@objc public enum NFKMLXBagelGuidanceRenormalization: Int, Sendable {
    /// One norm over the whole velocity, after text and image guidance.
    case global
    /// One norm per latent token, after text and image guidance.
    case channel
    /// One norm per latent token, after text guidance and before image guidance.
    case textChannel
}

/// The image-generation schedule and guidance.
///
/// - Since: InferKit 0.4.0
public struct NFKMLXBagelImageOptions: Sendable {
    /// The schedule's point count; the sampler takes one fewer step (50).
    public var timestepCount: Int = 50
    /// The schedule shift `s·t / (1 + (s − 1)·t)` (3).
    public var timestepShift: Float = 3
    /// Text guidance; 1 or less turns guidance off, image guidance included (4).
    public var textGuidanceScale: Float = 4
    /// Image guidance, for a context holding an image (1.5 for generation, 2 for editing).
    public var imageGuidanceScale: Float = 1.5
    /// Guidance applies where `lower < t ≤ upper` (0.4 to 1 for generation, 0 to 1 for editing).
    public var guidanceInterval: ClosedRange<Float> = 0.4 ... 1
    /// The renormalization (`global` for generation, `textChannel` for editing).
    public var renormalization: NFKMLXBagelGuidanceRenormalization = .global
    /// The least the renormalization may scale by (0); 1 turns it off.
    public var renormalizationMinimum: Float = 0

    public init() {}

    /// The reference's image-editing defaults.
    public static var editing: NFKMLXBagelImageOptions {
        var options = NFKMLXBagelImageOptions()
        options.imageGuidanceScale = 2
        options.guidanceInterval = 0 ... 1
        options.renormalization = .textChannel
        return options
    }

    /// The schedule's timesteps `t₀ … t_{n−2}` and their step widths.
    func schedule() -> (timesteps: [Float], steps: [Float]) {
        let count = max(timestepCount, 2)
        // torch.linspace(1, 0, n) in float32: the first half counts up from the start, the second half
        // back from the end.
        let increment = Float(0 - 1) / Float(count - 1)
        let linear = (0 ..< count).map { i -> Float in
            i < count / 2 ? 1 + increment * Float(i) : 0 - increment * Float(count - 1 - i)
        }
        let shifted = linear.map { timestepShift * $0 / (1 + (timestepShift - 1) * $0) }
        let steps = (0 ..< count - 1).map { shifted[$0] - shifted[$0 + 1] }
        return (Array(shifted[0 ..< count - 1]), steps)
    }
}

// MARK: - Network

/// The BAGEL network: the SigLIP tower and connector, the mixture-of-transformers decoder, and the
/// latent embedding and readout. It reads and extends contexts; the backend drives it.
///
/// - Since: InferKit 0.4.0
public final class NFKMLXBagelNet: Module {
    @ModuleInfo(key: "language_model") var languageModel: NFKBagelLanguageModel
    @ModuleInfo(key: "vit_model") var vision: NFKBagelVision
    @ModuleInfo(key: "connector") var connector: NFKBagelConnector
    @ModuleInfo(key: "vit_pos_embed") var visionPositions: NFKBagelPositionTable
    @ModuleInfo(key: "time_embedder") var timeEmbedder: NFKBagelTimestepEmbedder?
    @ModuleInfo(key: "vae2llm") var latentInput: Linear?
    @ModuleInfo(key: "llm2vae") var latentOutput: Linear?
    @ModuleInfo(key: "latent_pos_embed") var latentPositions: NFKBagelPositionTable?

    public let configuration: NFKMLXBagelConfiguration
    private let inverseFrequencies: [Float]
    /// The decoder layers read from the release on every pass, or nil where every layer is held.
    public internal(set) var layerStream: NFKMLXLayerStream?

    public init(_ c: NFKMLXBagelConfiguration) {
        configuration = c
        let width = c.language.hiddenSize
        _languageModel.wrappedValue = NFKBagelLanguageModel(c.language, includesGeneration: c.includesGeneration)
        _vision.wrappedValue = NFKBagelVision(c.vision)
        _connector.wrappedValue = NFKBagelConnector(inputWidth: c.vision.hiddenSize, width: width)
        _visionPositions.wrappedValue = NFKBagelPositionTable(side: c.visionPatchesPerSide, width: width)
        if c.includesGeneration {
            _timeEmbedder.wrappedValue = NFKBagelTimestepEmbedder(width: width)
            _latentInput.wrappedValue = NFKTrainingLinear(c.latentTokenChannels, width, bias: true)
            _latentOutput.wrappedValue = NFKTrainingLinear(width, c.latentTokenChannels, bias: true)
            _latentPositions.wrappedValue = NFKBagelPositionTable(side: c.latentPatchesPerSide, width: width)
        }
        let dimensions = c.language.headDimensions
        let exponents = MLXArray(stride(from: 0, to: dimensions, by: 2).map { Float($0) / Float(dimensions) })
        inverseFrequencies = (1 / pow(MLXArray(c.language.ropeTheta), exponents)).asArray(Float.self)
        super.init()
    }

    /// An empty context.
    public func emptyContext() -> NFKMLXBagelContext {
        NFKMLXBagelContext(layerCount: configuration.language.layerCount)
    }

    var activationType: DType { languageModel.model.embedTokens.weight.dtype }

    /// Throws the first failed read of a streamed layer. Every pass after a failed read skips every
    /// layer, so a context built after one is unusable. Nothing is thrown where every layer is held.
    public func verifyStream() throws {
        if let failure = layerStream?.readFailure {
            throw failure
        }
    }

    /// Whether a streamed layer's read has failed.
    var streamFailed: Bool { layerStream?.readFailure != nil }

    // MARK: Decoder

    /// transformers' Qwen2 rotary tables for `positions`, computed in float32 and rounded to `type`.
    func rotaryTables(_ positions: [Int32], type: DType) -> (cos: MLXArray, sin: MLXArray) {
        let angles = MLXArray(positions).asType(.float32).expandedDimensions(axis: 1)
            * MLXArray(inverseFrequencies).expandedDimensions(axis: 0)
        let table = concatenated([angles, angles], axis: -1)
        return (MLX.cos(table).asType(type), MLX.sin(table).asType(type))
    }

    /// Runs one query chunk `[length, hidden]` through the decoder at `positions`, attending to `context`.
    /// Returns the final-normalized hidden states.
    func decode(_ chunk: MLXArray, positions: [Int32], routing: NFKBagelRouting,
                context: inout NFKMLXBagelContext, causal: Bool, update: Bool) -> MLXArray {
        let (cos, sin) = rotaryTables(positions, type: chunk.dtype)
        var hidden = chunk
        for (index, layer) in languageModel.model.layers.enumerated() {
            let output = NFKMLXLayerStream.run(layerStream, layer: layer, index: index, {
                layer(hidden, routing: routing, cos: cos, sin: sin, cache: &context, layer: index, causal: causal,
                      update: update)
            }, keeping: { output in
                guard update, let keys = context.keys[index], let values = context.values[index] else { return [output] }
                return [output, keys, values]
            })
            // A failed read skips every later layer; the caller's verifyStream() reports it.
            guard let output else { break }
            hidden = output
        }
        let generationNorm = languageModel.model.generationNorm
        return nfkBagelRouted(hidden, routing, understanding: { nfkBagelNorm(self.languageModel.model.norm, $0) },
                              generation: { nfkBagelNorm(generationNorm!, $0) })
    }

    // MARK: Text

    /// Appends text tokens to `context`, causally, through the understanding weights. The reference wraps
    /// a prompt as `<|im_start|> prompt <|im_end|>`; `tokens` already carries those markers.
    public func append(tokens: [Int32], to context: inout NFKMLXBagelContext) {
        guard !tokens.isEmpty else { return }
        _ = textHidden(tokens: tokens, context: &context)
    }

    /// Appends `tokens` and returns their final hidden states.
    func textHidden(tokens: [Int32], context: inout NFKMLXBagelContext) -> MLXArray {
        let embedded = languageModel.model.embedTokens(MLXArray(tokens))
        let start = Int32(context.position)
        let positions = (0 ..< Int32(tokens.count)).map { start + $0 }
        let hidden = decode(embedded, positions: positions, routing: .understanding, context: &context,
                            causal: true, update: true)
        context.position += tokens.count
        return hidden
    }

    /// The next-token logits after appending `tokens`.
    func logits(appending tokens: [Int32], to context: inout NFKMLXBagelContext) -> MLXArray {
        languageModel.head(textHidden(tokens: tokens, context: &context))
    }

    /// Decodes text from `context`, starting from `startToken` (the reference starts from
    /// `<|im_start|>`) and stopping after `endToken` or `maxLength` tokens. Greedy where `temperature` is
    /// zero, otherwise sampled from `softmax(logits / temperature)`. Returns the tokens after the start,
    /// the end token excluded.
    public func generateText(from context: NFKMLXBagelContext, startToken: Int32, endToken: Int32,
                             maxLength: Int, temperature: Float = 0,
                             onToken: ((Int32) -> Bool)? = nil) -> [Int32] {
        generateText(from: context, startToken: startToken, endToken: endToken, maxLength: maxLength,
                     temperature: temperature, penalty: nil, onToken: onToken)
    }

    /// ``generateText(from:startToken:endToken:maxLength:temperature:onToken:)`` with `penalty` on the tokens it
    /// holds and those the run keeps.
    func generateText(from context: NFKMLXBagelContext, startToken: Int32, endToken: Int32, maxLength: Int,
                      temperature: Float, penalty: NFKMLXRepetitionPenalty?,
                      onToken: ((Int32) -> Bool)?) -> [Int32] {
        var working = context
        var current = startToken
        var produced = [Int32]()
        for _ in 0 ..< maxLength {
            var logits = self.logits(appending: [current], to: &working)[-1].asType(.float32)
            logits = penalty?.penalized(logits) ?? logits
            let next: Int32
            if temperature > 0 {
                next = MLXRandom.categorical(logits / temperature).item(Int32.self)
            } else {
                next = argMax(logits).item(Int32.self)
            }
            if next == endToken { break }
            produced.append(next)
            penalty?.append(Int(next))
            if let onToken, !onToken(next) { break }
            current = next
        }
        return produced
    }

    // MARK: Images in

    /// The flattened grid ids of an `rows × columns` patch grid on a table of side `side`: `h·side + w`.
    static func flattenedPositions(rows: Int, columns: Int, side: Int) -> MLXArray {
        var ids = [Int32]()
        ids.reserveCapacity(rows * columns)
        for h in 0 ..< rows {
            for w in 0 ..< columns {
                ids.append(Int32(h * side + w))
            }
        }
        return MLXArray(ids)
    }

    /// Folds an `[height, width, channels]` image into `[rows·columns, patch·patch·channels]` rows, each
    /// ordered patch row, patch column, channel.
    static func patchify(_ image: MLXArray, patch: Int) -> MLXArray {
        let (height, width, channels) = (image.dim(0), image.dim(1), image.dim(2))
        return image.reshaped([height / patch, patch, width / patch, patch, channels])
            .transposed(0, 2, 1, 3, 4)
            .reshaped([(height / patch) * (width / patch), patch * patch * channels])
    }

    /// Unfolds `[rows·columns, patch·patch·channels]` rows into an `[rows·patch, columns·patch, channels]` image.
    static func unpatchify(_ tokens: MLXArray, rows: Int, columns: Int, patch: Int, channels: Int) -> MLXArray {
        tokens.reshaped([rows, columns, patch, patch, channels])
            .transposed(0, 2, 1, 3, 4)
            .reshaped([rows * patch, columns * patch, channels])
    }

    /// The marker-embedded chunk `[start] + rows + [end]`.
    func framed(_ rows: MLXArray, start: Int32, end: Int32) -> MLXArray {
        let markers = languageModel.model.embedTokens(MLXArray([start, end]))
        return concatenated([markers[0 ..< 1], rows.asType(markers.dtype), markers[1 ..< 2]], axis: 0)
    }

    /// The SigLIP tokens of an `[height, width, 3]` image normalized to `[-1, 1]`, projected to the
    /// decoder's width with their position rows added. Both sides must be multiples of the patch size.
    func visionTokens(_ image: MLXArray) throws -> MLXArray {
        let patch = configuration.vision.patchSize
        let (height, width) = (image.dim(0), image.dim(1))
        guard height > 0, width > 0, height % patch == 0, width % patch == 0 else {
            throw NFKMLXBagelError.invalidImageSize(width: width, height: height, stride: patch)
        }
        let ids = Self.flattenedPositions(rows: height / patch, columns: width / patch,
                                          side: configuration.visionPatchesPerSide)
        let rows = Self.patchify(image.asType(vision.visionModel.embeddings.patchEmbedding.weight.dtype), patch: patch)
        let features = vision.visionModel(rows, positionIds: ids)
        return connector(features) + visionPositions(ids)
    }

    /// Appends an image's SigLIP tokens between its markers, bidirectionally, through the understanding
    /// weights. This is how BAGEL reads an image it is asked about.
    public func append(visionImage image: MLXArray, to context: inout NFKMLXBagelContext,
                       start: Int32, end: Int32) throws {
        let chunk = framed(try visionTokens(image), start: start, end: end)
        _ = decode(chunk, positions: Array(repeating: Int32(context.position), count: chunk.dim(0)),
                   routing: .understanding, context: &context, causal: false, update: true)
        context.position += 1
    }

    /// Embeds latent tokens `[rows·columns, 64]` at `timestep` with their position rows.
    func latentTokens(_ latent: MLXArray, rows: Int, columns: Int, timestep: Float) throws -> MLXArray {
        guard let latentInput, let timeEmbedder, let latentPositions else {
            throw NFKMLXBagelError.missingGenerationWeights
        }
        let ids = Self.flattenedPositions(rows: rows, columns: columns, side: configuration.latentPatchesPerSide)
        let time = timeEmbedder(MLXArray([timestep]))
        return latentInput(latent.asType(latentInput.weight.dtype)) + time + latentPositions(ids)
    }

    /// Appends a clean image's autoencoder latent (`[rows·columns, 64]` tokens, at timestep 0) between its
    /// markers. This is how BAGEL reads an image it is asked to edit.
    public func append(latentImage latent: MLXArray, rows: Int, columns: Int, to context: inout NFKMLXBagelContext,
                       start: Int32, end: Int32) throws {
        let chunk = framed(try latentTokens(latent, rows: rows, columns: columns, timestep: 0), start: start, end: end)
        _ = decode(chunk, positions: Array(repeating: Int32(context.position), count: chunk.dim(0)),
                   routing: .generation(latentRows: 1 ..< chunk.dim(0) - 1), context: &context,
                   causal: false, update: true)
        context.position += 1
    }

    // MARK: Images out

    /// The velocity of `noisy` latent tokens `[rows·columns, 64]` at `timestep`, read against `context`
    /// without changing it.
    public func velocity(_ noisy: MLXArray, rows: Int, columns: Int, timestep: Float,
                         context: NFKMLXBagelContext, start: Int32, end: Int32) throws -> MLXArray {
        guard let latentOutput else { throw NFKMLXBagelError.missingGenerationWeights }
        let chunk = framed(try latentTokens(noisy, rows: rows, columns: columns, timestep: timestep),
                           start: start, end: end)
        var reading = context
        let hidden = decode(chunk, positions: Array(repeating: Int32(context.position), count: chunk.dim(0)),
                            routing: .generation(latentRows: 1 ..< chunk.dim(0) - 1), context: &reading,
                            causal: false, update: false)
        return latentOutput(hidden[1 ..< chunk.dim(0) - 1])
    }

    /// The latent rows' velocity from the last decoder layer's output over a framed chunk `[n, width]`: the
    /// generation norm, then `llm2vae`, on the rows between the markers. This is the tail of
    /// ``velocity(_:rows:columns:timestep:context:start:end:)``.
    func latentVelocity(lastLayerOutput hidden: MLXArray) throws -> MLXArray {
        guard let latentOutput, let generationNorm = languageModel.model.generationNorm else {
            throw NFKMLXBagelError.missingGenerationWeights
        }
        return latentOutput(nfkBagelNorm(generationNorm, hidden[1 ..< hidden.dim(0) - 1]))
    }

    /// The guided velocity, as the reference's `_forward_flow` combines its three passes.
    static func guided(_ velocity: MLXArray, textFree: MLXArray?, imageFree: MLXArray?,
                       textScale: Float, imageScale: Float,
                       renormalization: NFKMLXBagelGuidanceRenormalization, minimum: Float) -> MLXArray {
        guard textScale > 1, let textFree else { return velocity }
        let textGuided = textFree + textScale * (velocity - textFree)
        // Under the release's autocast, torch.norm returns float32, the ratio stays float32, and the
        // product with it rounds once to the velocity's type.
        func norm(_ x: MLXArray, perToken: Bool) -> MLXArray {
            let wide = x.asType(.float32)
            return sqrt(perToken ? (wide * wide).sum(axis: -1, keepDims: true) : (wide * wide).sum())
        }
        func renormalized(_ guided: MLXArray, perToken: Bool) -> MLXArray {
            let ratio = clip(norm(velocity, perToken: perToken) / (norm(guided, perToken: perToken) + 1e-8),
                             min: minimum, max: 1)
            return (guided.asType(.float32) * ratio).asType(guided.dtype)
        }
        switch renormalization {
        case .textChannel:
            let scaled = renormalized(textGuided, perToken: true)
            guard imageScale > 1, let imageFree else { return scaled }
            return imageFree + imageScale * (scaled - imageFree)
        case .global, .channel:
            var combined = textGuided
            if imageScale > 1, let imageFree {
                combined = imageFree + imageScale * (textGuided - imageFree)
            }
            return renormalized(combined, perToken: renormalization == .channel)
        }
    }

    /// Denoises `noise` (`[rows·columns, 64]`, standard normal) into a clean latent by Euler steps on the
    /// shifted schedule, guided by the text-free and image-free contexts where `options` asks.
    ///
    /// @discussion The reference runs the image-free pass whenever image guidance exceeds one, and uses it
    /// only when text guidance does too; a pass it would discard is skipped here.
    public func generateLatent(noise: MLXArray, rows: Int, columns: Int, context: NFKMLXBagelContext,
                               textFreeContext: NFKMLXBagelContext?, imageFreeContext: NFKMLXBagelContext?,
                               options: NFKMLXBagelImageOptions, start: Int32, end: Int32,
                               onStep: ((Int, Int) -> Bool)? = nil) throws -> MLXArray {
        let (timesteps, steps) = options.schedule()
        var latent = noise
        for (index, t) in timesteps.enumerated() {
            let guiding = t > options.guidanceInterval.lowerBound && t <= options.guidanceInterval.upperBound
            let textScale: Float = guiding ? options.textGuidanceScale : 1
            let imageScale: Float = guiding ? options.imageGuidanceScale : 1
            var velocity = try self.velocity(latent, rows: rows, columns: columns, timestep: t, context: context,
                                              start: start, end: end)
            if textScale > 1, let textFreeContext {
                let textFree = try self.velocity(latent, rows: rows, columns: columns, timestep: t,
                                                 context: textFreeContext, start: start, end: end)
                var imageFree: MLXArray?
                if imageScale > 1, let imageFreeContext {
                    imageFree = try self.velocity(latent, rows: rows, columns: columns, timestep: t,
                                                  context: imageFreeContext, start: start, end: end)
                }
                velocity = Self.guided(velocity, textFree: textFree, imageFree: imageFree, textScale: textScale,
                                       imageScale: imageScale, renormalization: options.renormalization,
                                       minimum: options.renormalizationMinimum)
            }
            // The step width is a float32 0-d tensor in the reference: the product is formed in float32
            // with the width unrounded, and keeps the velocity's type.
            let step = (velocity.asType(.float32) * steps[index]).asType(velocity.dtype)
            latent = latent - step.asType(latent.dtype)
            eval(latent)
            if let onStep, !onStep(index + 1, timesteps.count) { break }
        }
        return latent
    }

    // MARK: Weights

    /// Renames the release's keys to this module tree: the timestep embedder's `mlp.0` / `mlp.2` become
    /// `fc1` / `fc2`, and a convolutional patch embedding `[out, 3, p, p]` is flattened to the linear
    /// form `[out, p·p·3]` the reference converts it to before loading. Generation keys are dropped from
    /// an understanding-only network.
    static func sanitized(_ weights: [String: MLXArray], includesGeneration: Bool) -> [String: MLXArray] {
        var result = [String: MLXArray]()
        for (key, value) in weights {
            if !includesGeneration, Self.isGenerationKey(key) { continue }
            var name = key
            var tensor = value
            if name.hasPrefix("time_embedder.mlp.0.") {
                name = "time_embedder.fc1." + name.dropFirst("time_embedder.mlp.0.".count)
            } else if name.hasPrefix("time_embedder.mlp.2.") {
                name = "time_embedder.fc2." + name.dropFirst("time_embedder.mlp.2.".count)
            } else if name == "vit_model.vision_model.embeddings.patch_embedding.weight", tensor.ndim == 4 {
                tensor = tensor.transposed(0, 2, 3, 1).reshaped([tensor.dim(0), -1])
            }
            result[name] = tensor
        }
        return result
    }

    /// Whether `key` belongs only to image generation.
    static func isGenerationKey(_ key: String) -> Bool {
        key.contains("_moe_gen") || key.hasPrefix("time_embedder.") || key.hasPrefix("vae2llm.")
            || key.hasPrefix("llm2vae.") || key.hasPrefix("latent_pos_embed.")
    }
}
