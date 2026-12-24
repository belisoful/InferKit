//
//  NFKMLXT5Gemma2.swift
//  InferKitMLX
//
//  T5Gemma 2: an encoder-decoder built from Gemma 3 blocks. The encoder reads the prompt, and the images a
//  SigLIP tower and the Gemma 3 projector turn into soft tokens, with bidirectional attention. The decoder
//  attends in one softmax over its own keys and the encoder's (merged attention). One embedding table serves
//  the encoder, the decoder, and the output projection.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN

/// A T5Gemma 2 release's geometry: its encoder and decoder stacks, its vision tower, and its marker ids.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXT5Gemma2Configuration {
    public var encoder: NFKMLXGemma3Configuration
    public var decoder: NFKMLXGemma3Configuration
    /// The vision tower, or nil for a stack read without one.
    public var vision: NFKMLXSigLIPConfiguration?
    /// Soft tokens the projector pools one image into (`mm_tokens_per_image`).
    public var tokensPerImage: Int
    public var imageToken: Int
    public var startOfImage: Int
    /// `<end_of_image>`, whose embedding is a learned vector apart from the table.
    public var endOfImage: Int
    public var beginOfSequence: Int
    public var endOfSequence: Int

    public init(encoder: NFKMLXGemma3Configuration, decoder: NFKMLXGemma3Configuration,
                vision: NFKMLXSigLIPConfiguration? = nil, tokensPerImage: Int = 256, imageToken: Int = 256_001,
                startOfImage: Int = 255_999, endOfImage: Int = 256_000, beginOfSequence: Int = 2, endOfSequence: Int = 1) {
        self.encoder = encoder
        self.decoder = decoder
        self.vision = vision
        self.tokensPerImage = tokensPerImage
        self.imageToken = imageToken
        self.startOfImage = startOfImage
        self.endOfImage = endOfImage
        self.beginOfSequence = beginOfSequence
        self.endOfSequence = endOfSequence
    }

    /// A small geometry for weight-free tests: two layers each side over a window of 4, the second full.
    public static let tiny = NFKMLXT5Gemma2Configuration(
        encoder: NFKMLXGemma3Configuration(hiddenSize: 32, layerCount: 2, headCount: 2, keyValueHeadCount: 1,
                                           headDimensions: 16, intermediateSize: 48, vocabularySize: 64,
                                           ropeScalingFactor: 8, slidingWindow: 4, slidingWindowPattern: 2,
                                           queryPreAttnScalar: 16),
        decoder: NFKMLXGemma3Configuration(hiddenSize: 32, layerCount: 2, headCount: 2, keyValueHeadCount: 1,
                                           headDimensions: 16, intermediateSize: 48, vocabularySize: 64,
                                           ropeScalingFactor: 8, slidingWindow: 4, slidingWindowPattern: 2,
                                           queryPreAttnScalar: 16),
        tokensPerImage: 4, imageToken: 60, startOfImage: 61, endOfImage: 62)
}

/// The encoder's sliding-window mask: a window of `window` positions read both ways, `(window + 1) / 2` back
/// (the position itself included) and `window / 2` ahead, the reference's bidirectional sliding mask.
enum NFKMLXT5Gemma2Masks {
    static func encoderSliding(length: Int, window: Int) -> MLXArray {
        let rows = MLXArray(Int32(0) ..< Int32(length)).reshaped([length, 1])
        let columns = MLXArray(Int32(0) ..< Int32(length)).reshaped([1, length])
        let distance = rows - columns
        let back = (distance .>= Int32(0)) .&& (distance .< Int32((window + 1) / 2))
        let ahead = (distance .< Int32(0)) .&& ((Int32(0) - distance) .< Int32(window / 2 + 1))
        return MLX.where(back .|| ahead, MLXArray(Float(0)), MLXArray(Float(-1e9)))
    }
}

/// The decoder's attention: the decoder's own keys, rotated and cached, beside the encoder's keys and values,
/// projected through the same matrices without the rotary, attended in one softmax.
final class NFKT5Gemma2MergedAttention: Module {
    @ModuleInfo(key: "q_proj") var queryProjection: Linear
    @ModuleInfo(key: "k_proj") var keyProjection: Linear
    @ModuleInfo(key: "v_proj") var valueProjection: Linear
    @ModuleInfo(key: "o_proj") var outputProjection: Linear
    @ModuleInfo(key: "q_norm") var queryNorm: NFKGemma3Norm
    @ModuleInfo(key: "k_norm") var keyNorm: NFKGemma3Norm

    let heads: Int
    let keyValueHeads: Int
    let headDimensions: Int
    let scale: Float
    let softcap: Float
    let ropeBase: Float
    let ropeScale: Float

    init(_ c: NFKMLXGemma3Configuration, fullAttention: Bool) {
        heads = c.headCount
        keyValueHeads = c.keyValueHeadCount
        headDimensions = c.headDimensions
        scale = pow(c.queryPreAttnScalar, -0.5)
        softcap = c.attentionLogitSoftcap
        ropeBase = fullAttention ? c.ropeTheta : c.ropeLocalTheta
        ropeScale = fullAttention ? 1 / Swift.max(c.ropeScalingFactor, 1) : 1
        _queryProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.headCount * c.headDimensions, bias: false)
        _keyProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.keyValueHeadCount * c.headDimensions, bias: false)
        _valueProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.keyValueHeadCount * c.headDimensions, bias: false)
        _outputProjection.wrappedValue = NFKTrainingLinear(c.headCount * c.headDimensions, c.hiddenSize, bias: false)
        _queryNorm.wrappedValue = NFKGemma3Norm(dimensions: c.headDimensions, eps: c.rmsEpsilon)
        _keyNorm.wrappedValue = NFKGemma3Norm(dimensions: c.headDimensions, eps: c.rmsEpsilon)
        super.init()
    }

    /// The encoder's keys and values for this layer, `[batch, keyValueHeads, encoderLength, headDimensions]`.
    func crossKeysAndValues(_ encoded: MLXArray) -> (keys: MLXArray, values: MLXArray) {
        let (batch, length) = (encoded.shape[0], encoded.shape[1])
        let keys = keyNorm(keyProjection(encoded).reshaped([batch, length, keyValueHeads, headDimensions]))
        let values = valueProjection(encoded).reshaped([batch, length, keyValueHeads, headDimensions])
        return (keys.transposed(0, 2, 1, 3), values.transposed(0, 2, 1, 3))
    }

    /// - Parameters:
    ///   - selfMask: the additive mask over the decoder's own keys, or nil for every key.
    ///   - cross: this layer's encoder keys and values, every one of which every position reads.
    func callAsFunction(_ x: MLXArray, selfMask: MLXArray?, cross: (keys: MLXArray, values: MLXArray),
                        cache: NFKMLXKeyValueCache?, layer: Int) -> MLXArray {
        let (batch, length) = (x.shape[0], x.shape[1])
        var queries = queryNorm(queryProjection(x).reshaped([batch, length, heads, headDimensions])).transposed(0, 2, 1, 3)
        var keys = keyNorm(keyProjection(x).reshaped([batch, length, keyValueHeads, headDimensions])).transposed(0, 2, 1, 3)
        var values = valueProjection(x).reshaped([batch, length, keyValueHeads, headDimensions]).transposed(0, 2, 1, 3)
        let offset = cache?.offset ?? 0
        queries = NFKReferenceRounding.rotary(queries, dimensions: headDimensions, base: ropeBase, scale: ropeScale,
                                              offset: offset)
        keys = NFKReferenceRounding.rotary(keys, dimensions: headDimensions, base: ropeBase, scale: ropeScale,
                                           offset: offset)
        if let cache {
            (keys, values) = cache.update(layer: layer, keys: keys, values: values)
        }
        let ownKeys = keys.dim(2)
        let merged = (concatenated([keys, cross.keys.asType(keys.dtype)], axis: 2),
                      concatenated([values, cross.values.asType(values.dtype)], axis: 2))
        let mask = selfMask.map { own -> MLXArray in
            let open = MLXArray.zeros([own.dim(0), cross.keys.dim(2)], dtype: own.dtype)
            precondition(own.dim(1) == ownKeys, "the self mask spans the decoder's keys")
            return concatenated([own, open], axis: 1).asType(queries.dtype)
        }
        let attended = NFKReferenceRounding.attention(queries: queries, keys: merged.0, values: merged.1, scale: scale,
                                                      mask: mask, softcap: softcap)
        return outputProjection(attended.transposed(0, 2, 1, 3).reshaped([batch, length, heads * headDimensions]))
    }
}

/// A decoder block: Gemma 3's sandwich normalization around the merged attention and the feed-forward.
final class NFKT5Gemma2DecoderBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKT5Gemma2MergedAttention
    @ModuleInfo(key: "mlp") var feedForward: NFKGemma3FeedForward
    @ModuleInfo(key: "pre_self_attn_layernorm") var inputNorm: NFKGemma3Norm
    @ModuleInfo(key: "post_self_attn_layernorm") var postAttentionNorm: NFKGemma3Norm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedForwardNorm: NFKGemma3Norm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedForwardNorm: NFKGemma3Norm

    init(_ c: NFKMLXGemma3Configuration, fullAttention: Bool) {
        _attention.wrappedValue = NFKT5Gemma2MergedAttention(c, fullAttention: fullAttention)
        _feedForward.wrappedValue = NFKGemma3FeedForward(c)
        _inputNorm.wrappedValue = NFKGemma3Norm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _postAttentionNorm.wrappedValue = NFKGemma3Norm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _preFeedForwardNorm.wrappedValue = NFKGemma3Norm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _postFeedForwardNorm.wrappedValue = NFKGemma3Norm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, selfMask: MLXArray?, cross: (keys: MLXArray, values: MLXArray),
                        cache: NFKMLXKeyValueCache?, layer: Int) -> MLXArray {
        let attended = x + postAttentionNorm(attention(inputNorm(x), selfMask: selfMask, cross: cross, cache: cache,
                                                       layer: layer))
        return attended + postFeedForwardNorm(feedForward(preFeedForwardNorm(attended)))
    }
}

/// The encoder: the shared embedding table, its `<end_of_image>` vector, the Gemma 3 blocks read both ways, and
/// the vision tower and projector that fill the image placeholders.
final class NFKT5Gemma2Encoder: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: NFKT5Gemma2Embedding
    @ModuleInfo(key: "layers") var layers: [NFKGemma3Block]
    @ModuleInfo(key: "norm") var norm: NFKGemma3Norm
    @ModuleInfo(key: "vision_tower") var vision: NFKMLXGemma3VisionNet?
    @ModuleInfo(key: "multi_modal_projector") var projector: NFKMLXGemma3MultimodalProjector?

    init(_ c: NFKMLXT5Gemma2Configuration) {
        let text = c.encoder
        _embedTokens.wrappedValue = NFKT5Gemma2Embedding(vocabularySize: text.vocabularySize, dimensions: text.hiddenSize)
        _layers.wrappedValue = (0 ..< text.layerCount).map { NFKGemma3Block(text, fullAttention: text.isFullAttention(layer: $0)) }
        _norm.wrappedValue = NFKGemma3Norm(dimensions: text.hiddenSize, eps: text.rmsEpsilon)
        if let vision = c.vision {
            _vision.wrappedValue = NFKMLXGemma3VisionNet(vision)
            _projector.wrappedValue = NFKMLXGemma3MultimodalProjector(
                visionHidden: vision.hiddenSize, textHidden: text.hiddenSize, patchesPerSide: vision.grid,
                tokensPerImage: c.tokensPerImage, eps: vision.layerNormEpsilon)
        }
        super.init()
    }
}

/// The embedding table every part shares, scaled by the square root of the width, with `<end_of_image>` read
/// from a learned vector of its own.
final class NFKT5Gemma2Embedding: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "eoi_embedding") var endOfImage: MLXArray

    init(vocabularySize: Int, dimensions: Int) {
        _weight.wrappedValue = MLXRandom.normal([vocabularySize, dimensions]) * 0.02
        _endOfImage.wrappedValue = MLXArray.zeros([dimensions])
        super.init()
    }

    /// `[1, length, dimensions]` for `ids`, scaled, the `<end_of_image>` positions taking the learned vector.
    func embed(_ ids: [Int], endOfImageToken: Int) -> MLXArray {
        let table = weight
        let scale = MLXArray(sqrt(Float(table.dim(1)))).asType(table.dtype)
        let rows = take(table, MLXArray(ids.map(Int32.init)), axis: 0) * scale
        let isEnd = MLXArray(ids.map { $0 == endOfImageToken }).reshaped([ids.count, 1])
        return MLX.where(isEnd, endOfImage.asType(rows.dtype).reshaped([1, -1]), rows).expandedDimensions(axis: 0)
    }

    /// The tied output projection: hidden states against the unscaled table.
    func logits(_ hidden: MLXArray) -> MLXArray { matmul(hidden, weight.asType(hidden.dtype).T) }
}

/// The decoder: the merged-attention blocks and the final norm; it reads the encoder's embedding table.
final class NFKT5Gemma2Decoder: Module {
    @ModuleInfo(key: "layers") var layers: [NFKT5Gemma2DecoderBlock]
    @ModuleInfo(key: "norm") var norm: NFKGemma3Norm

    init(_ c: NFKMLXGemma3Configuration) {
        _layers.wrappedValue = (0 ..< c.layerCount).map { NFKT5Gemma2DecoderBlock(c, fullAttention: c.isFullAttention(layer: $0)) }
        _norm.wrappedValue = NFKGemma3Norm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        super.init()
    }
}

/// The encoder's output for one prompt and each decoder layer's keys and values over it, computed once per
/// generation.
public final class NFKMLXT5Gemma2Encoding {
    /// `[1, length, hidden]`, after the encoder's final norm.
    public let hidden: MLXArray
    let cross: [(keys: MLXArray, values: MLXArray)]

    init(hidden: MLXArray, cross: [(keys: MLXArray, values: MLXArray)]) {
        self.hidden = hidden
        self.cross = cross
    }
}

/// The T5Gemma 2 network. Introduced in InferKit 0.4.0.
public final class NFKMLXT5Gemma2Net: Module {
    @ModuleInfo(key: "encoder") var encoder: NFKT5Gemma2Encoder
    @ModuleInfo(key: "decoder") var decoder: NFKT5Gemma2Decoder

    public let configuration: NFKMLXT5Gemma2Configuration

    public init(_ c: NFKMLXT5Gemma2Configuration) {
        configuration = c
        _encoder.wrappedValue = NFKT5Gemma2Encoder(c)
        _decoder.wrappedValue = NFKT5Gemma2Decoder(c.decoder)
        super.init()
    }

    /// Whether the release carries a vision tower.
    public var readsImages: Bool { encoder.vision != nil }

    /// The encoder's states for `ids`, each run of image placeholders taking one image's soft tokens in order.
    /// `pixels` are the prepared images (`NFKMLXGemma3ImageProcessor`), `[1, size, size, 3]` each.
    func encoderStates(_ ids: [Int], pixels: [MLXArray] = [], trace: ((MLXArray) -> Void)? = nil) throws -> MLXArray {
        let c = configuration
        var hidden = encoder.embedTokens.embed(ids, endOfImageToken: c.endOfImage)
        let placeholders = ids.indices.filter { ids[$0] == c.imageToken }
        if !pixels.isEmpty || !placeholders.isEmpty {
            guard let vision = encoder.vision, let projector = encoder.projector else { throw NFKMLXError.unsupportedInput }
            guard placeholders.count == pixels.count * c.tokensPerImage else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the prompt holds \(placeholders.count) image placeholders for \(pixels.count) images of \(c.tokensPerImage)")
            }
            let soft = concatenated(pixels.map { projector(vision($0)).asType(hidden.dtype) }, axis: 1)
            let index = MLXArray(placeholders.map(Int32.init))
            let flat = hidden[0]
            flat[index] = soft[0]
            hidden = flat.expandedDimensions(axis: 0)
        }
        trace?(hidden)
        let length = ids.count
        let sliding = length > 1 ? NFKMLXT5Gemma2Masks.encoderSliding(length: length, window: c.encoder.slidingWindow)
            .asType(hidden.dtype) : nil
        for (index, layer) in encoder.layers.enumerated() {
            hidden = layer(hidden, mask: c.encoder.layerTypes[index] == .full ? nil : sliding, cache: nil, layer: index)
            trace?(hidden)
        }
        return encoder.norm(hidden)
    }

    /// The encoding a generation reads: the encoder's states and every decoder layer's projection of them.
    public func encode(_ ids: [Int], pixels: [MLXArray] = []) throws -> NFKMLXT5Gemma2Encoding {
        let hidden = try encoderStates(ids, pixels: pixels)
        return NFKMLXT5Gemma2Encoding(hidden: hidden, cross: decoder.layers.map { $0.attention.crossKeysAndValues(hidden) })
    }

    /// A cache for the decoder's own keys: unbounded for the full layers, the window for the sliding ones.
    public func makeCache(quantization: NFKMLXKeyValueCache.Quantization? = nil) -> NFKMLXGemma3Cache {
        NFKMLXGemma3Cache(layerCount: configuration.decoder.layerCount, slidingWindow: configuration.decoder.slidingWindow,
                          loopedDepth: nil, quantization: quantization)
    }

    /// The decoder's logits `[1, length, vocabulary]` for `ids` after what `cache` holds, over `encoding`.
    public func decode(_ ids: [Int], encoding: NFKMLXT5Gemma2Encoding, cache: NFKMLXGemma3Cache? = nil) -> MLXArray {
        logits(fromHidden: decoderStates(ids, encoding: encoding, cache: cache))
    }

    /// The decoder's states after its final norm.
    func decoderStates(_ ids: [Int], encoding: NFKMLXT5Gemma2Encoding, cache: NFKMLXGemma3Cache?,
                       trace: ((MLXArray) -> Void)? = nil) -> MLXArray {
        let c = configuration
        var hidden = encoder.embedTokens.embed(ids, endOfImageToken: c.endOfImage)
        trace?(hidden)
        let masks = NFKMLXGemma3Masks.make(length: ids.count, offset: cache?.offset ?? 0, window: c.decoder.slidingWindow,
                                           blockIds: nil, bidirectional: false)
        for (index, layer) in decoder.layers.enumerated() {
            let kind = c.decoder.layerTypes[index]
            hidden = layer(hidden, selfMask: kind == .full ? masks.full : masks.sliding, cross: encoding.cross[index],
                           cache: cache?.cache(for: kind), layer: index)
            trace?(hidden)
        }
        cache?.advance(by: ids.count)
        return decoder.norm(hidden)
    }

    /// The tied output projection.
    public func logits(fromHidden hidden: MLXArray) -> MLXArray {
        var logits = encoder.embedTokens.logits(hidden)
        let cap = configuration.decoder.finalLogitSoftcap
        if cap > 0 {
            logits = NFKReferenceRounding.wide(logits / cap) { tanh($0) } * cap
        }
        return logits
    }

    /// Generates from `prompt` ids: the encoder reads them once, then the decoder runs from the start token through
    /// its cache until an end token or `options.maxTokens`. `onToken` returns false to stop. A repetition penalty
    /// covers the encoder's prompt and the tokens generated.
    public func generate(prompt: [Int], pixels: [MLXArray] = [], options: NFKMLXGenerationOptions,
                         onToken: (Int) -> Bool = { _ in true }) throws -> [Int] {
        let encoding = try encode(prompt, pixels: pixels)
        let cache = makeCache(quantization: options.cacheQuantization)
        if let seed = options.seed { MLXRandom.seed(seed) }
        let stops = options.stopTokens.isEmpty ? Set([configuration.endOfSequence]) : options.stopTokens
        let penalty = NFKMLXRepetitionPenalty(options.repetitionPenalty, prompt: prompt)
        var next = [configuration.beginOfSequence]
        var produced = [Int]()
        for _ in 0 ..< Swift.max(options.maxTokens, 0) {
            let logits = decode(next, encoding: encoding, cache: cache)[0, -1]
            let token = NFKMLXLanguageNet.sample(penalty?.penalized(logits) ?? logits, options: options)
            if stops.contains(token) { break }
            produced.append(token)
            penalty?.append(token)
            if !onToken(token) { break }
            next = [token]
        }
        return produced
    }
}

/// Loading a T5Gemma 2 release and running it from Objective-C. Introduced in InferKit 0.4.0.
@objc public final class NFKMLXT5Gemma2: NSObject {
    @objc public static let modelName = "t5gemma-2-270m-270m"
    /// The released sizes, by registry name and repository.
    /// Each release with its decoder's trained context (`decoder.max_position_embeddings`), which the catalog
    /// measurements do not read from the nested configuration.
    static let releases: [(name: String, displayName: String, repository: String, contextLength: Int)] = [
        ("t5gemma-2-270m-270m", "T5Gemma 2 270M-270M", "google/t5gemma-2-270m-270m", 32_768),
        ("t5gemma-2-1b-1b", "T5Gemma 2 1B-1B", "google/t5gemma-2-1b-1b", 32_768),
        ("t5gemma-2-4b-4b", "T5Gemma 2 4B-4B", "google/t5gemma-2-4b-4b", 131_072),
    ]
    static let modelType = "t5gemma2"
    static let requiredFiles = ["config.json", "tokenizer.json"]
    static let optionalFiles = ["generation_config.json", "tokenizer_config.json", "processor_config.json"]
    static let weightFiles = ["model.safetensors.index.json", "model.safetensors"]

    /// The geometry a release's `config.json` states.
    static func configuration(fromJSON json: [String: Any]) throws -> NFKMLXT5Gemma2Configuration {
        guard json["model_type"] as? String == modelType,
              let encoderJSON = json["encoder"] as? [String: Any],
              let encoderText = encoderJSON["text_config"] as? [String: Any],
              let decoderJSON = json["decoder"] as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("this reads a t5gemma2 release with an encoder and a decoder")
        }
        func text(_ part: [String: Any], _ expected: String) throws -> NFKMLXGemma3Configuration {
            guard part["model_type"] as? String == expected else {
                throw NFKMLXError.unsupportedConfiguration("the \(expected) part names \(part["model_type"] ?? "nothing")")
            }
            if (part["use_bidirectional_attention"] as? NSNumber)?.boolValue == true {
                throw NFKMLXError.unsupportedConfiguration("a T5Gemma 2 stack states its attention direction by its role")
            }
            var renamed = part
            renamed["model_type"] = "gemma3_text"
            return try NFKMLXGemma3Language.configuration(fromJSON: renamed)
        }
        var vision: NFKMLXSigLIPConfiguration?
        if let visionJSON = encoderJSON["vision_config"] as? [String: Any] {
            func integer(_ key: String, _ fallback: Int) -> Int { (visionJSON[key] as? NSNumber)?.intValue ?? fallback }
            vision = NFKMLXSigLIPConfiguration(
                hiddenSize: integer("hidden_size", 1152), layerCount: integer("num_hidden_layers", 27),
                headCount: integer("num_attention_heads", 16), intermediateSize: integer("intermediate_size", 4304),
                patchSize: integer("patch_size", 14), imageSize: integer("image_size", 896),
                layerNormEpsilon: (visionJSON["layer_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6)
        }
        func integer(_ key: String, _ fallback: Int) -> Int {
            (json[key] as? NSNumber)?.intValue ?? (encoderJSON[key] as? NSNumber)?.intValue ?? fallback
        }
        return NFKMLXT5Gemma2Configuration(
            encoder: try text(encoderText, "t5gemma2_text"), decoder: try text(decoderJSON, "t5gemma2_decoder"),
            vision: vision, tokensPerImage: (encoderJSON["mm_tokens_per_image"] as? NSNumber)?.intValue ?? 256,
            imageToken: integer("image_token_index", 256_001), startOfImage: integer("boi_token_index", 255_999),
            endOfImage: integer("eoi_token_index", 256_000), beginOfSequence: integer("bos_token_id", 2),
            endOfSequence: integer("eos_token_id", 1))
    }

    /// The module key for a checkpoint key, or nil for a tensor the net does not hold. The encoder's blocks take
    /// Gemma 3's norm names; the tied decoder embedding and output projection, where written, are dropped.
    static func moduleName(of key: String) -> String? {
        guard key.hasPrefix("model.") else { return nil }
        var name = String(key.dropFirst("model.".count))
        if name.hasPrefix("decoder.embed_tokens.") || key.hasPrefix("lm_head.") { return nil }
        if name.hasPrefix("encoder.text_model.") {
            name = "encoder." + name.dropFirst("encoder.text_model.".count)
        }
        if name.hasPrefix("encoder.vision_tower.vision_model.") {
            return "encoder.vision_tower." + name.dropFirst("encoder.vision_tower.vision_model.".count)
        }
        if name.hasPrefix("encoder.layers.") {
            name = name.replacingOccurrences(of: ".pre_self_attn_layernorm.", with: ".input_layernorm.")
                .replacingOccurrences(of: ".post_self_attn_layernorm.", with: ".post_attention_layernorm.")
        }
        return name
    }

    /// The net, tokenizer, and release sampling a release directory holds.
    static func load(directoryURL directory: URL, precision: NFKMLXWeightPrecision)
        throws -> (net: NFKMLXT5Gemma2Net, tokenizer: NFKMLXGemmaTokenizer) {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("config.json is not a JSON object")
        }
        let net = NFKMLXT5Gemma2Net(try configuration(fromJSON: json))
        guard let tokenizer = NFKMLXGemmaTokenizer(directoryURL: directory) else {
            throw NFKMLXError.unsupportedConfiguration("the T5Gemma 2 release has no readable tokenizer.json")
        }
        try NFKMLXReleaseWeights.verifyFits(inDirectory: directory, precision: precision, reserve: 0)
        var weights = [(String, MLXArray)]()
        for (key, value) in try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision,
                                                                       remap: { moduleName(of: $0) != nil ? $0 : nil }) {
            guard let name = moduleName(of: key) else { continue }
            let isPatchConvolution = name.hasPrefix("encoder.vision_tower.") && value.ndim == 4
            weights.append((name, isPatchConvolution ? value.transposed(0, 2, 3, 1) : value))
        }
        try NFKMLXWeights.apply(weights, to: net)
        return (net, tokenizer)
    }

    /// Loads a release directory into a backend. `precision` `.checkpoint` (the default) keeps the released bf16.
    /// `identifier` names the backend, the 270M-270M's registry name by default.
    public static func backend(directoryURL directory: URL, precision: NFKMLXWeightPrecision = .checkpoint,
                               identifier: String = modelName) throws -> NFKMLXT5Gemma2Backend {
        let (net, tokenizer) = try load(directoryURL: directory, precision: precision)
        return NFKMLXT5Gemma2Backend(net: net, tokenizer: tokenizer, identifier: identifier,
                                     releaseSampling: NFKMLXReleaseSampling(directoryURL: directory))
    }

    /// The Objective-C entry: loads a release directory at its released bf16.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> NFKMLXT5Gemma2Backend {
        try backend(directoryURL: directoryURL, precision: .checkpoint)
    }

    /// Downloads a T5Gemma 2 release, such as `google/t5gemma-2-270m-270m` (gated: set
    /// `NFKHFHub.defaultAccessToken` first), into the hub cache under `cacheDirectoryURL`, or the default cache
    /// when nil, and loads it. A cached file is not fetched again. Blocks on the network.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> NFKMLXT5Gemma2Backend {
        try NFKMLXBuildHolds.keeping {
            try backend(directoryURL: try NFKMLXReleaseDownload.directory(
                repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                required: requiredFiles, optional: optionalFiles, weights: weightFiles),
                        identifier: releases.first { $0.repository == repo }?.name ?? modelName)
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:)``, delivered on a background queue.
    @objc(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }
}

/// T5Gemma 2 as an inference backend: the prompt, and any images, into the encoder; the decoder's text out.
///
/// @discussion The request reads `NFKInputPrompt`, and on a release with a vision tower `NFKInputImage` and
/// `NFKInputImages`. Each image goes where the prompt spells `<start_of_image>`, or before the prompt's text for
/// the images it spells no marker for, expanded as the reference processor expands it.
/// A lone `NFKInputPrompt` is the text as written, with no chat turn around it.
/// The encoder reads it after `<bos>`: the releases are pretrained text-to-text models with no chat template.
/// Sampling defaults to the release's generation config. Blocks; run it off the render thread. Introduced in
/// InferKit 0.4.0.
@objc public final class NFKMLXT5Gemma2Backend: NSObject, NFKInferenceBackend {
    let net: NFKMLXT5Gemma2Net
    let tokenizer: NFKMLXGemmaTokenizer
    let identifier: String
    let releaseSampling: NFKMLXReleaseSampling?
    private let lock = NSLock()

    init(net: NFKMLXT5Gemma2Net, tokenizer: NFKMLXGemmaTokenizer, identifier: String,
         releaseSampling: NFKMLXReleaseSampling?) {
        self.net = net
        self.tokenizer = tokenizer
        self.identifier = identifier
        self.releaseSampling = releaseSampling
    }

    static let parameterKeys: Set<String> = [NFKParameterTemperature, NFKParameterTopP, NFKParameterTopK,
                                             NFKParameterMaxTokens, NFKParameterSeed,
                                             NFKParameterRepetitionPenalty, NFKParameterStopSequences,
                                             NFKMLXGenerationParameterKey.cacheQuantizationBits,
                                             NFKMLXGenerationParameterKey.cacheQuantizationGroupSize,
                                             NFKMLXGenerationParameterKey.cacheQuantizationPerChannelKeys]

    static func inputKeys(readsImages: Bool) -> Set<String> {
        readsImages ? [NFKInputPrompt, NFKInputImage, NFKInputImages] : [NFKInputPrompt]
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }
    @objc public var supportedInputKeys: Set<String> { Self.inputKeys(readsImages: net.readsImages) }
    @objc public var supportedParameterKeys: Set<String> { Self.parameterKeys }
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputText, NFKOutputUsage, NFKOutputFinishReason] }

    /// The encoder ids for `prompt` with `imageCount` images: `<bos>`, then the text with each image expanded.
    func promptTokens(_ prompt: String, imageCount: Int) -> [Int] {
        let marker = "<start_of_image>"
        let spelled = prompt.components(separatedBy: marker).count - 1
        let text = String(repeating: marker, count: Swift.max(imageCount - spelled, 0)) + prompt
        let expansion = "\n\n<start_of_image>"
            + String(repeating: "<image_soft_token>", count: net.configuration.tokensPerImage) + "<end_of_image>\n\n"
        return [net.configuration.beginOfSequence] + tokenizer.encode(text.replacingOccurrences(of: marker, with: expansion))
    }

    func options(for request: NFKInferenceRequest) throws -> NFKMLXGenerationOptions {
        var options = NFKMLXGenerationOptions()
        if let releaseSampling {
            options.temperature = releaseSampling.temperature
            options.topP = releaseSampling.topP
            options.topK = releaseSampling.topK
        }
        if let value = request.parameter(forKey: NFKParameterTemperature) as? NSNumber { options.temperature = value.floatValue }
        if let value = try NFKMLXStepSampling.topP(from: request) { options.topP = value }
        if let value = request.parameter(forKey: NFKParameterTopK) as? NSNumber { options.topK = value.intValue }
        if let value = try NFKMLXRepetitionPenalty.value(from: request) { options.repetitionPenalty = value }
        if let value = request.parameter(forKey: NFKParameterMaxTokens) as? NSNumber {
            try NFKMLXContextRoom.requireLimit(value.intValue, source: identifier)
            options.maxTokens = value.intValue
        }
        if let value = request.parameter(forKey: NFKParameterSeed) as? NSNumber { options.seed = value.uint64Value }
        NFKMLXLanguageBackend.applyCacheParameters(from: request, to: &options)
        return options
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    /// The shortest time between two partial results a job reports.
    var partialResultInterval: TimeInterval = 0.05

    /// Runs the request as a job that reports the reply as it generates.
    ///
    /// @discussion Each partial result holds the reply so far under `NFKOutputText`, and the progress is the
    /// share of the token limit produced. Cancelling the job ends generation at the next token. Introduced in
    /// InferKit 0.4.0.
    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        NFKMLXGenerationJob.submit(partialResultInterval: partialResultInterval) { [self] job in
            try compute(request, job: job)
        }
    }

    private func compute(_ request: NFKInferenceRequest, job: NFKMLXGenerationJob? = nil) throws -> NFKInferenceResult {
        guard let prompt = request.input(forKey: NFKInputPrompt) as? String else {
            throw NFKMLXError.unsupportedConfiguration("T5Gemma 2 reads its input under NFKInputPrompt")
        }
        let images = try NFKMLXVisionPrompt.images(of: request)
        guard images.isEmpty || net.readsImages else { throw NFKMLXError.unsupportedInput }
        let options = try options(for: request)
        let stops = try NFKMLXStopSequences(request: request)
        try options.cacheQuantization?.validate(headDimensions: net.configuration.decoder.headDimensions)
        lock.lock()
        defer { lock.unlock() }
        try NFKMLXRunScope.verify()
        let size = net.configuration.vision?.imageSize ?? 896
        let pixels = try images.map { try NFKMLXGemma3ImageProcessor.pixelValues(from: $0, imageSize: size) }
        let ids = promptTokens(prompt, imageCount: images.count)
        let decode: ([Int]) -> String = { [tokenizer] in tokenizer.decode($0) }
        let proceeds = NFKMLXLanguageBackend.tokenObserver(job, prompt: ids, limit: options.maxTokens, stops: stops,
                                                           decode: decode)
        let produced = try net.generate(prompt: ids, pixels: pixels, options: options) { proceeds?($0) ?? true }
        let (reply, stopped) = NFKMLXStopSequences.cut(decode(produced), at: stops)
        return NFKInferenceResult(outputs: [
            NFKOutputText: reply,
            NFKOutputUsage: NFKMLXUsage.outputs(inputTokens: ids.count, cachedTokens: 0, outputTokens: produced.count,
                                                reasoningTokens: nil),
            NFKOutputFinishReason: NFKMLXContextRoom.finishReason(produced: produced.count, limit: options.maxTokens,
                                                                   stopped: stopped),
        ])
    }
}
