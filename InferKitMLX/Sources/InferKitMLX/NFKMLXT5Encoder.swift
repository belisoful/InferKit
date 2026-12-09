//
//  NFKMLXT5Encoder.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXFast
import MLXNN

// The T5 text encoder (`T5EncoderModel`), the text conditioning for several diffusion models (LTX-Video
// here; PixArt / SD3 / Flux / Wan use the same family, and Stable Audio Open the original t5-base). A stack
// of pre-normalized transformer blocks with two differences from a standard transformer: the attention is
// UNSCALED and adds a bucketed relative-position bias (computed once, shared across layers), and the norm is
// T5LayerNorm — an RMS norm with a weight and no mean subtraction. The v1.1 feed-forward is gated
// (`wo(gelu(wi_0(x)) · wi_1(x))`); the original T5's is `wo(relu(wi(x)))`.

/// T5 encoder geometry. Defaults are T5-XXL v1.1 (the LTX text encoder).
public struct NFKMLXT5Configuration: Sendable {
    public var dModel: Int
    public var layers: Int
    public var heads: Int
    public var keyDim: Int
    public var ffDim: Int
    public var vocabularySize: Int
    public var relativeBuckets: Int
    public var relativeMaxDistance: Int
    public var layerNormEps: Float
    /// umT5 gives EVERY layer its own relative-position bias; plain T5 shares block 0's across the stack.
    public var perLayerBias: Bool
    /// The v1.1 gated-GELU feed-forward (`gated-gelu`); false is the original T5's ReLU one (`relu`).
    /// Introduced in InferKit 0.4.0.
    public var gatedFeedForward: Bool

    public init(dModel: Int = 4096, layers: Int = 24, heads: Int = 64, keyDim: Int = 64, ffDim: Int = 10240,
                vocabularySize: Int = 32128, relativeBuckets: Int = 32, relativeMaxDistance: Int = 128,
                layerNormEps: Float = 1e-6, perLayerBias: Bool = false, gatedFeedForward: Bool = true) {
        self.dModel = dModel
        self.layers = layers
        self.heads = heads
        self.keyDim = keyDim
        self.ffDim = ffDim
        self.vocabularySize = vocabularySize
        self.relativeBuckets = relativeBuckets
        self.relativeMaxDistance = relativeMaxDistance
        self.layerNormEps = layerNormEps
        self.perLayerBias = perLayerBias
        self.gatedFeedForward = gatedFeedForward
    }

    public static let xxl = NFKMLXT5Configuration()

    /// The original t5-base, Stable Audio Open's text encoder: 12 layers of 768 with a ReLU feed-forward.
    /// Introduced in InferKit 0.4.0.
    public static let base = NFKMLXT5Configuration(dModel: 768, layers: 12, heads: 12, keyDim: 64, ffDim: 3072,
                                                   gatedFeedForward: false)

    /// umT5-XXL, Wan's text encoder: T5-XXL geometry with a per-layer relative-position bias.
    public static let umt5XXL = NFKMLXT5Configuration(vocabularySize: 256384, perLayerBias: true)

    public static let tiny = NFKMLXT5Configuration(dModel: 32, layers: 2, heads: 2, keyDim: 16, ffDim: 64,
                                                   vocabularySize: 128, relativeBuckets: 16, relativeMaxDistance: 32)

    public static let tinyUMT5 = NFKMLXT5Configuration(dModel: 32, layers: 3, heads: 2, keyDim: 16, ffDim: 64,
                                                       vocabularySize: 128, relativeBuckets: 16,
                                                       relativeMaxDistance: 32, perLayerBias: true)

    static let tinyReLU = NFKMLXT5Configuration(dModel: 32, layers: 2, heads: 2, keyDim: 16, ffDim: 64,
                                                vocabularySize: 128, relativeBuckets: 16, relativeMaxDistance: 32,
                                                gatedFeedForward: false)

    var inner: Int { heads * keyDim }
}

/// T5LayerNorm: an RMS norm with a learned scale and no mean subtraction. In half precision it rounds
/// as transformers' does: normalized in float32, rounded to the input's type, then scaled there.
final class NFKT5LayerNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float

    init(_ dim: Int, eps: Float) {
        self.eps = eps
        _weight.wrappedValue = MLXArray.ones([dim])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard NFKReferenceRounding.isReduced(x) else {
            return weight * (x * rsqrt(x.square().mean(axis: -1, keepDims: true) + eps))
        }
        let wide = x.asType(.float32)
        return weight.asType(x.dtype) * (wide * rsqrt(wide.square().mean(axis: -1, keepDims: true) + eps)).asType(x.dtype)
    }
}

/// T5 attention: unscaled scaled-dot-product with a relative-position bias added to the scores. Only the
/// first block carries the bias table; the encoder computes the bias once and passes it to every block.
final class NFKT5Attention: Module {
    @ModuleInfo(key: "q") var q: Linear
    @ModuleInfo(key: "k") var k: Linear
    @ModuleInfo(key: "v") var v: Linear
    @ModuleInfo(key: "o") var o: Linear
    @ModuleInfo(key: "relative_attention_bias") var relativeAttentionBias: Embedding?

    let heads: Int
    let keyDim: Int
    let configuration: NFKMLXT5Configuration
    /// MADLAD-400's dropout while it trains; nil for a text encoder that only runs inference.
    let rates: NFKDropoutRates?

    init(_ c: NFKMLXT5Configuration, hasBias: Bool, rates: NFKDropoutRates? = nil) {
        heads = c.heads
        keyDim = c.keyDim
        configuration = c
        self.rates = rates
        _q.wrappedValue = NFKTrainingLinear(c.dModel, c.inner, bias: false)
        _k.wrappedValue = NFKTrainingLinear(c.dModel, c.inner, bias: false)
        _v.wrappedValue = NFKTrainingLinear(c.dModel, c.inner, bias: false)
        _o.wrappedValue = NFKTrainingLinear(c.inner, c.dModel, bias: false)
        if hasBias {
            _relativeAttentionBias.wrappedValue = Embedding(embeddingCount: c.relativeBuckets, dimensions: c.heads)
        }
    }

    /// `[B, S, dModel]` + a `[1, heads, S, S]` bias → `[B, S, dModel]`.
    func callAsFunction(_ x: MLXArray, bias: MLXArray) -> MLXArray {
        let (batch, length) = (x.shape[0], x.shape[1])
        func split(_ t: MLXArray) -> MLXArray {
            t.reshaped([batch, length, heads, keyDim]).transposed(0, 2, 1, 3)
        }
        // T5 attention is UNSCALED; the relative-position bias enters as the additive mask.
        let rate = rates?.values.attentionDropout ?? 0
        let attended = training && rate > 0
            ? NFKDropout.attention(queries: split(q(x)), keys: split(k(x)), values: split(v(x)), scale: 1, mask: bias,
                                   rate: rate, active: true)
            : NFKReferenceRounding.attention(queries: split(q(x)), keys: split(k(x)), values: split(v(x)), scale: 1,
                                             mask: bias, halfSoftmax: true)
        return o(attended.transposed(0, 2, 1, 3).reshaped([batch, length, heads * keyDim]))
    }

    /// The bucketed relative-position bias `[1, heads, S, S]` for a sequence of length `S`.
    func computeBias(_ length: Int) -> MLXArray {
        var buckets = [Int32](repeating: 0, count: length * length)
        for i in 0 ..< length {
            for j in 0 ..< length {
                buckets[i * length + j] = Int32(Self.bucket(j - i, numBuckets: configuration.relativeBuckets,
                                                            maxDistance: configuration.relativeMaxDistance))
            }
        }
        let indices = buckets.withUnsafeBufferPointer { MLXArray($0, [length, length]) }
        let values = relativeAttentionBias!(indices)                      // [S, S, heads]
        return values.transposed(2, 0, 1).expandedDimensions(axis: 0)     // [1, heads, S, S]
    }

    /// The Mesh-TensorFlow relative-position bucketing (bidirectional, as the encoder is).
    static func bucket(_ relativePosition: Int, numBuckets: Int, maxDistance: Int) -> Int {
        var result = 0
        let half = numBuckets / 2
        if relativePosition > 0 { result += half }
        let distance = abs(relativePosition)
        let maxExact = half / 2
        if distance < maxExact {
            return result + distance
        }
        let large = maxExact + Int(log(Double(distance) / Double(maxExact))
            / log(Double(maxDistance) / Double(maxExact)) * Double(half - maxExact))
        return result + min(large, half - 1)
    }
}

/// The feed-forward: gated, `wo(gelu(wi_0(x)) · wi_1(x))` with transformers' `gelu_new`, or the original
/// T5's `wo(relu(wi(x)))`.
final class NFKT5FeedForward: Module {
    @ModuleInfo(key: "wi") var wi: Linear?
    @ModuleInfo(key: "wi_0") var wi0: Linear?
    @ModuleInfo(key: "wi_1") var wi1: Linear?
    @ModuleInfo(key: "wo") var wo: Linear
    let rates: NFKDropoutRates?

    init(_ c: NFKMLXT5Configuration, rates: NFKDropoutRates? = nil) {
        self.rates = rates
        if c.gatedFeedForward {
            _wi0.wrappedValue = NFKTrainingLinear(c.dModel, c.ffDim, bias: false)
            _wi1.wrappedValue = NFKTrainingLinear(c.dModel, c.ffDim, bias: false)
        } else {
            _wi.wrappedValue = NFKTrainingLinear(c.dModel, c.ffDim, bias: false)
        }
        _wo.wrappedValue = NFKTrainingLinear(c.ffDim, c.dModel, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let activated: MLXArray
        if let wi0, let wi1 {
            activated = NFKReferenceRounding.geluNew(wi0(x)) * wi1(x)
        } else {
            activated = relu(wi!(x))
        }
        return wo(NFKDropout.apply(activated, rate: rates?.values.activationDropout ?? 0, active: training))
    }
}

/// The self-attention sublayer: a T5LayerNorm, the attention, and a residual.
final class NFKT5SelfAttentionLayer: Module {
    @ModuleInfo(key: "SelfAttention") var attention: NFKT5Attention
    @ModuleInfo(key: "layer_norm") var layerNorm: NFKT5LayerNorm
    let rates: NFKDropoutRates?

    init(_ c: NFKMLXT5Configuration, hasBias: Bool, rates: NFKDropoutRates? = nil) {
        self.rates = rates
        _attention.wrappedValue = NFKT5Attention(c, hasBias: hasBias, rates: rates)
        _layerNorm.wrappedValue = NFKT5LayerNorm(c.dModel, eps: c.layerNormEps)
    }

    func callAsFunction(_ x: MLXArray, bias: MLXArray) -> MLXArray {
        x + NFKDropout.apply(attention(layerNorm(x), bias: bias), rate: rates?.values.dropout ?? 0, active: training)
    }
}

/// The feed-forward sublayer: a T5LayerNorm, the gated FFN, and a residual.
final class NFKT5FeedForwardLayer: Module {
    @ModuleInfo(key: "DenseReluDense") var ff: NFKT5FeedForward
    @ModuleInfo(key: "layer_norm") var layerNorm: NFKT5LayerNorm
    let rates: NFKDropoutRates?

    init(_ c: NFKMLXT5Configuration, rates: NFKDropoutRates? = nil) {
        self.rates = rates
        _ff.wrappedValue = NFKT5FeedForward(c, rates: rates)
        _layerNorm.wrappedValue = NFKT5LayerNorm(c.dModel, eps: c.layerNormEps)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + NFKDropout.apply(ff(layerNorm(x)), rate: rates?.values.dropout ?? 0, active: training)
    }
}

/// One T5 block: the self-attention sublayer then the feed-forward sublayer.
final class NFKT5Block: Module {
    @ModuleInfo(key: "layer") var layer: [Module]

    init(_ c: NFKMLXT5Configuration, hasBias: Bool, rates: NFKDropoutRates? = nil) {
        _layer.wrappedValue = [NFKT5SelfAttentionLayer(c, hasBias: hasBias, rates: rates),
                               NFKT5FeedForwardLayer(c, rates: rates)]
    }

    var selfAttention: NFKT5SelfAttentionLayer { layer[0] as! NFKT5SelfAttentionLayer }

    func callAsFunction(_ x: MLXArray, bias: MLXArray) -> MLXArray {
        (layer[1] as! NFKT5FeedForwardLayer)(selfAttention(x, bias: bias))
    }
}

/// The T5 encoder stack.
final class NFKT5Stack: Module {
    @ModuleInfo(key: "block") var block: [NFKT5Block]
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: NFKT5LayerNorm

    init(_ c: NFKMLXT5Configuration, rates: NFKDropoutRates? = nil) {
        _block.wrappedValue = (0 ..< c.layers).map { NFKT5Block(c, hasBias: c.perLayerBias || $0 == 0, rates: rates) }
        _finalLayerNorm.wrappedValue = NFKT5LayerNorm(c.dModel, eps: c.layerNormEps)
    }
}

/// The T5 encoder: a shared token embedding and the encoder stack.
final class NFKMLXT5EncoderNet: Module {
    @ModuleInfo(key: "shared") var shared: Embedding
    @ModuleInfo(key: "encoder") var encoder: NFKT5Stack

    let configuration: NFKMLXT5Configuration

    /// The reader of the blocks a streamed load leaves in the release, read in their turn on every pass;
    /// nil where every block is held. A pass reads its first streamed block when it starts and reads
    /// nothing ahead past its last, so between passes the stream holds no block.
    var layerStream: NFKMLXLayerStream?

    init(_ c: NFKMLXT5Configuration) {
        configuration = c
        _shared.wrappedValue = Embedding(embeddingCount: c.vocabularySize, dimensions: c.dModel)
        _encoder.wrappedValue = NFKT5Stack(c)
    }

    /// Token ids `[B, S]` → the text embedding `[B, S, dModel]`.
    ///
    /// `mask` `[B, S]` is 1 for a token the attention reads and 0 for padding, which transformers adds
    /// to the position bias as `(1 − mask) · finfo(dtype).min` in the model's own type; nil reads every
    /// position, as a caller that passes no attention mask to `T5EncoderModel` does.
    func callAsFunction(_ tokens: MLXArray, mask: MLXArray? = nil) -> MLXArray {
        var hidden = shared(tokens)
        let length = tokens.shape[1]
        // umT5 gives every layer its own bias; plain T5 shares block 0's across the stack.
        let sharedBias = configuration.perLayerBias ? nil
            : encoder.block[0].selfAttention.attention.computeBias(length)
        if layerStream?.readFailure == nil {
            layerStream?.prime()
        }
        for (index, block) in encoder.block.enumerated() {
            guard let output = NFKMLXLayerStream.run(layerStream, layer: block, index: index, {
                let bias = sharedBias ?? block.selfAttention.attention.computeBias(length)
                return block(hidden, bias: mask.map { bias + Self.padding($0, dtype: bias.dtype) } ?? bias)
            }, keeping: { [$0] }) else {
                continue
            }
            hidden = output
        }
        return encoder.finalLayerNorm(hidden)
    }

    /// Throws the first failed read of a streamed block, and clears it so the next pass reads every
    /// block again. Every pass after a failed read skips every block, so a caller holding a streamed
    /// encoder checks after each encoding. Nothing is thrown where every block is held.
    func verifyStream() throws {
        guard let stream = layerStream, let failure = stream.readFailure else { return }
        stream.clearFailure()
        throw failure
    }

    /// The additive padding mask `[B, 1, 1, S]` in `dtype`. The fused attention takes a mask only in the
    /// queries' type, and float32's most negative value rounds past bfloat16's range to −inf, so each
    /// type takes its own most negative finite value.
    static func padding(_ mask: MLXArray, dtype: DType) -> MLXArray {
        let minimum: Float
        switch dtype {
        case .bfloat16: minimum = -Float(bitPattern: 0x7F7F_0000)
        case .float16: minimum = -65504
        default: minimum = -Float.greatestFiniteMagnitude
        }
        return ((1 - mask.asType(.float32)) * minimum).asType(dtype).reshaped([mask.dim(0), 1, 1, mask.dim(1)])
    }
}

/// Holds the network for capture across an isolation boundary.
private final class NFKT5Holder: @unchecked Sendable {
    let net: NFKMLXT5EncoderNet
    init(_ net: NFKMLXT5EncoderNet) { self.net = net }
}

/// The T5 text encoder object.
@objc(NFKMLXT5Encoder)
public final class NFKMLXT5Encoder: NSObject {

    private let holder: NFKT5Holder

    init(net: NFKMLXT5EncoderNet) { holder = NFKT5Holder(net); super.init() }

    /// Token ids → the L2-unnormalized text embedding `[B, S, dModel]`.
    public func encode(_ tokens: MLXArray) -> MLXArray {
        let embedding = holder.net(tokens)
        eval(embedding)
        return embedding
    }

    /// Throws the first failed read of a block the encoder streams, and clears it so the next encoding
    /// reads every block again. An encoding after a failed read skips every block, so a caller holding a
    /// streamed encoder checks after each one. Nothing is thrown where every block is held.
    /// Introduced in InferKit 0.4.0.
    public func verifyStream() throws {
        try holder.net.verifyStream()
    }

    /// How many blocks the encoder leaves in the release, read in their turn on every encoding; 0 where
    /// every block is held. Introduced in InferKit 0.4.0.
    public var streamedLayerCount: Int { layerStream?.layers.count ?? 0 }

    /// The reader of the blocks the encoder leaves in the release; nil where every block is held.
    var layerStream: NFKMLXLayerStream? { holder.net.layerStream }

    /// Builds the encoder from a downloaded release directory (sharded diffusers safetensors).
    public static func encoder(configuration: NFKMLXT5Configuration = .xxl, directory: URL) throws -> NFKMLXT5Encoder {
        let net = makeNet(configuration)
        try loadWeights(into: net, from: directory)
        return NFKMLXT5Encoder(net: net)
    }

    /// The encoder geometry a Hugging Face `config.json` describes: T5 (`t5`) or umT5 (`umt5`), whose
    /// every layer carries its own relative-position bias. `feed_forward_proj` is `gated-gelu` (v1.1) or
    /// `relu` (the original T5). Where a config states none, transformers' `T5Config` reads `relu` and its
    /// `UMT5Config` and `MT5Config` read `gated-gelu`.
    static func configuration(fromHuggingFace url: URL) throws -> NFKMLXT5Configuration {
        guard let json = try JSONSerialization.jsonObject(with: try Data(contentsOf: url)) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) is not an object")
        }
        let feedForward = json["feed_forward_proj"] as? String ?? (json["model_type"] as? String == "t5" ? "relu" : "gated-gelu")
        guard feedForward == "gated-gelu" || feedForward == "relu" else {
            throw NFKMLXError.unsupportedConfiguration("T5 feed_forward_proj \(feedForward)")
        }
        let base = NFKMLXT5Configuration.xxl
        return NFKMLXT5Configuration(
            dModel: json["d_model"] as? Int ?? base.dModel, layers: json["num_layers"] as? Int ?? base.layers,
            heads: json["num_heads"] as? Int ?? base.heads, keyDim: json["d_kv"] as? Int ?? base.keyDim,
            ffDim: json["d_ff"] as? Int ?? base.ffDim, vocabularySize: json["vocab_size"] as? Int ?? base.vocabularySize,
            relativeBuckets: json["relative_attention_num_buckets"] as? Int ?? base.relativeBuckets,
            relativeMaxDistance: json["relative_attention_max_distance"] as? Int ?? base.relativeMaxDistance,
            layerNormEps: (json["layer_norm_epsilon"] as? NSNumber)?.floatValue ?? base.layerNormEps,
            perLayerBias: json["model_type"] as? String == "umt5", gatedFeedForward: feedForward == "gated-gelu")
    }

    static func makeNet(_ configuration: NFKMLXT5Configuration = .xxl) -> NFKMLXT5EncoderNet {
        NFKMLXT5EncoderNet(configuration)
    }

    /// Loads a checkpoint. All weights are at most 2-D, so no transpose applies; the module keys mirror
    /// the reference's `T5EncoderModel`.
    ///
    /// - Parameters:
    ///   - dtype: a floating type to hold the weights in, in place of `precision`'s: a release stored at
    ///     float32 (umT5-XXL, 22.7 GB) loads at bfloat16 in half the memory, the precision the reference
    ///     pipelines run it at.
    ///   - streamed: the blocks left in the release and read in their turn on every pass
    ///     (``NFKMLXT5EncoderNet/layerStream``), at the values a held load gives them. Block 0 of a plain
    ///     T5 stays held, since its relative-position table gives every block its bias.
    static func loadWeights(into net: NFKMLXT5EncoderNet, from directory: URL,
                            precision: NFKMLXWeightPrecision = .float32, dtype: DType? = nil,
                            streamed: Set<Int> = []) throws {
        guard net.configuration.perLayerBias || !streamed.contains(0) else {
            throw NFKMLXError.unsupportedConfiguration(
                "T5 block 0 carries the relative-position table every block's bias comes from, so it is held")
        }
        let vacated = try NFKMLXLayerStream.vacating(streamed, of: net.encoder.block.map { $0 as Module },
                                                     prefix: blockPrefix, directory: directory, precision: precision,
                                                     converting: dtype, layerOf: block(ofKey:))
        let held: (String) -> String? = { key in
            block(ofKey: key).map { streamed.contains($0.layer) } == true ? nil : key
        }
        let arrays = try dtype.map { try NFKMLXReleaseWeights.arrays(inDirectory: directory, converting: $0, remap: held) }
            ?? NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, remap: held)
        try NFKMLXWeights.apply(arrays + (vacated?.placeholders ?? []), to: net)
        vacated?.stream.readsAheadAcrossPasses = false
        net.layerStream = vacated?.stream
    }

    /// The checkpoint prefix of the encoder's blocks.
    static let blockPrefix = "encoder.block."

    /// The block a checkpoint key under `encoder.block.` belongs to and its name inside the block, or nil
    /// for a key outside the blocks.
    static func block(ofKey key: String) -> (layer: Int, name: String)? {
        guard key.hasPrefix("encoder.") else { return nil }
        return NFKMLXLayerStream.layer(ofDecoderName: String(key.dropFirst("encoder.".count)), layersKey: "block")
    }

    /// What a release directory's encoder holds with every floating tensor at `dtype`, read from its shard
    /// headers. The blocks from 1 on are the repeated layers, in order, and a stream may leave them in the
    /// release: layer `i` is block `i + 1`. Block 0, the embedding, and the final norm are held.
    /// transformers' `encoder.embed_tokens` copy of the embedding is not counted, since the network holds
    /// the embedding once.
    static func footprint(directory: URL, dtype: DType) throws -> NFKMLXStageFootprint {
        try NFKMLXLayerStream.footprint(directory: directory, precision: .checkpoint, converting: dtype,
                                        includes: { !$0.hasPrefix("encoder.embed_tokens.") },
                                        layerOf: { key in block(ofKey: key).flatMap { $0.layer > 0 ? $0.layer - 1 : nil } })
    }

    /// The blocks a load leaves in the release where `plan` streams the stage at `index`, whose repeated
    /// layers are the encoder's ``footprint(directory:dtype:)`` layers: the blocks past those the plan
    /// holds, numbered as the encoder numbers them. Empty where the stage does not stream.
    static func streamedBlocks(_ plan: NFKMLXResidencyPlan, stage index: Int, footprint: NFKMLXStageFootprint) -> Set<Int> {
        guard plan.streams(index) else { return [] }
        return Set((plan.heldLayers(index, of: footprint).upperBound ..< footprint.layerBytes.count).map { $0 + 1 })
    }
}
