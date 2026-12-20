//
//  NFKMLXGroundingDINO.swift
//  InferKitMLX
//
//  Grounding DINO (IDEA Research, Apache-2.0): an open-vocabulary detector. A Swin backbone reads the
//  image, BERT reads the phrase, six encoder layers fuse the two streams, and a two-stage decoder refines
//  900 queries into boxes scored against each phrase token. This file holds the configuration, the
//  network in the transformers layout, and the checkpoint reader.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN

// MARK: - Configuration

/// The geometry of a Grounding DINO release.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXGroundingDINOConfiguration: Sendable, Equatable {
    /// The Swin stem width.
    public var swinEmbedDimensions: Int
    /// The Swin blocks per stage.
    public var swinDepths: [Int]
    /// The Swin attention heads per stage.
    public var swinHeads: [Int]
    /// The Swin attention window side.
    public var swinWindowSize: Int
    /// The width of the fusion encoder, the decoder, and every head.
    public var modelDimensions: Int = 256
    /// The fusion encoder layers.
    public var encoderLayers: Int = 6
    /// The decoder layers.
    public var decoderLayers: Int = 6
    /// The encoder attention heads; the text enhancer and the fusion attention use half.
    public var encoderHeads: Int = 8
    /// The decoder attention heads.
    public var decoderHeads: Int = 8
    /// The encoder feed-forward width; the text enhancer and the fusion attention use half.
    public var encoderFeedForward: Int = 2048
    /// The decoder feed-forward width.
    public var decoderFeedForward: Int = 2048
    /// The sampling points per head and level in the encoder's deformable attention.
    public var encoderPoints: Int = 4
    /// The sampling points per head and level in the decoder's deformable attention.
    public var decoderPoints: Int = 4
    /// The decoder queries.
    public var queries: Int = 900
    /// The longest phrase in tokens; a longer one is truncated.
    public var maxTextLength: Int = 256
    /// The temperature of the image's sine position embedding.
    public var positionTemperature: Float = 20
    /// The BERT width.
    public var textHidden: Int = 768
    /// The BERT layers.
    public var textLayers: Int = 12
    /// The BERT attention heads.
    public var textHeads: Int = 12
    /// The BERT feed-forward width.
    public var textIntermediate: Int = 3072
    /// The BERT vocabulary size.
    public var textVocabulary: Int = 30522
    /// The BERT position table length.
    public var textPositions: Int = 512

    /// The image feature levels: three Swin stages and one strided convolution over the last.
    public var featureLevels: Int { 4 }

    /// The Swin stage widths.
    public var swinStageDimensions: [Int] { (0 ..< swinDepths.count).map { swinEmbedDimensions << $0 } }

    /// `IDEA-Research/grounding-dino-tiny`: Swin-T, window 7.
    public static let tiny = NFKMLXGroundingDINOConfiguration(swinEmbedDimensions: 96, swinDepths: [2, 2, 6, 2],
                                                              swinHeads: [3, 6, 12, 24], swinWindowSize: 7)
    /// `IDEA-Research/grounding-dino-base`: Swin-B, window 12.
    public static let base = NFKMLXGroundingDINOConfiguration(swinEmbedDimensions: 128, swinDepths: [2, 2, 18, 2],
                                                              swinHeads: [4, 8, 16, 32], swinWindowSize: 12)

    /// Reads a release's `config.json`, refusing a configuration the port does not implement.
    public static func read(configURL: URL) throws -> NFKMLXGroundingDINOConfiguration {
        let data = try Data(contentsOf: configURL)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("Grounding DINO's config.json is not an object")
        }
        return try read(json: json)
    }

    /// The fields the network builds at one value, by object: a stated value other than it is refused.
    static let fixedFields: [String: [String: Any]] = [
        "": ["two_stage": true, "embedding_init_target": true, "decoder_bbox_embed_share": true,
             "two_stage_bbox_embed_share": false, "num_feature_levels": 4, "query_dim": 4,
             "position_embedding_type": "sine", "activation_function": "relu", "layer_norm_eps": 1e-5,
             "use_timm_backbone": false, "backbone": NSNull()],
        "backbone_config": ["model_type": "swin", "out_features": ["stage2", "stage3", "stage4"], "patch_size": 4,
                            "num_channels": 3, "mlp_ratio": 4, "qkv_bias": true, "hidden_act": "gelu",
                            "use_absolute_embeddings": false, "layer_norm_eps": 1e-5],
        "text_config": ["model_type": "bert", "hidden_act": "gelu", "layer_norm_eps": 1e-12,
                        "position_embedding_type": "absolute", "type_vocab_size": 2],
    ]

    static func statedValue(_ stated: Any, matches built: Any) -> Bool {
        switch (stated, built) {
        case (is NSNull, is NSNull):
            return true
        case (let stated as String, let built as String):
            return stated == built
        case (let stated as [String], let built as [String]):
            return stated == built
        case (let stated as NSNumber, let built as Bool):
            return stated.boolValue == built
        case (let stated as NSNumber, let built as Int):
            return stated.doubleValue == Double(built)
        case (let stated as NSNumber, let built as Double):
            return abs(stated.doubleValue - built) <= built * 1e-9
        default:
            return false
        }
    }

    /// Reads a release's `config.json` object, refusing every field the network reads at a value it does
    /// not build.
    static func read(json: [String: Any]) throws -> NFKMLXGroundingDINOConfiguration {
        func int(_ object: [String: Any], _ key: String, _ fallback: Int) -> Int {
            (object[key] as? NSNumber)?.intValue ?? fallback
        }
        let modelType = json["model_type"] as? String
        guard modelType == "grounding-dino" else {
            throw NFKMLXError.unsupportedConfiguration("model_type \(modelType ?? "nil") is not grounding-dino")
        }
        for (path, fields) in fixedFields.sorted(by: { $0.key < $1.key }) {
            let object = path.isEmpty ? json : json[path] as? [String: Any] ?? [:]
            for (key, built) in fields.sorted(by: { $0.key < $1.key }) {
                guard let stated = object[key], !(stated is NSNull && !(built is NSNull)) else { continue }
                guard statedValue(stated, matches: built) else {
                    let name = path.isEmpty ? key : "\(path).\(key)"
                    throw NFKMLXError.unsupportedConfiguration(
                        "Grounding DINO states \(name) \(stated), where the network builds \(built)")
                }
            }
        }
        let swin = json["backbone_config"] as? [String: Any] ?? [:]
        let text = json["text_config"] as? [String: Any] ?? [:]
        var configuration = NFKMLXGroundingDINOConfiguration(
            swinEmbedDimensions: int(swin, "embed_dim", 96),
            swinDepths: (swin["depths"] as? [NSNumber])?.map(\.intValue) ?? [2, 2, 6, 2],
            swinHeads: (swin["num_heads"] as? [NSNumber])?.map(\.intValue) ?? [3, 6, 12, 24],
            swinWindowSize: int(swin, "window_size", 7))
        configuration.modelDimensions = int(json, "d_model", 256)
        configuration.encoderLayers = int(json, "encoder_layers", 6)
        configuration.decoderLayers = int(json, "decoder_layers", 6)
        configuration.encoderHeads = int(json, "encoder_attention_heads", 8)
        configuration.decoderHeads = int(json, "decoder_attention_heads", 8)
        configuration.encoderFeedForward = int(json, "encoder_ffn_dim", 2048)
        configuration.decoderFeedForward = int(json, "decoder_ffn_dim", 2048)
        configuration.encoderPoints = int(json, "encoder_n_points", 4)
        configuration.decoderPoints = int(json, "decoder_n_points", 4)
        configuration.queries = int(json, "num_queries", 900)
        configuration.maxTextLength = int(json, "max_text_len", 256)
        configuration.positionTemperature = Float(int(json, "positional_embedding_temperature", 20))
        configuration.textHidden = int(text, "hidden_size", 768)
        configuration.textLayers = int(text, "num_hidden_layers", 12)
        configuration.textHeads = int(text, "num_attention_heads", 12)
        configuration.textIntermediate = int(text, "intermediate_size", 3072)
        configuration.textVocabulary = int(text, "vocab_size", 30522)
        configuration.textPositions = int(text, "max_position_embeddings", 512)
        guard configuration.swinDepths.count == 4, configuration.swinHeads.count == 4 else {
            throw NFKMLXError.unsupportedConfiguration("Grounding DINO's Swin backbone has four stages")
        }
        guard configuration.modelDimensions % configuration.encoderHeads == 0,
              configuration.modelDimensions % configuration.decoderHeads == 0,
              configuration.textHidden % configuration.textHeads == 0,
              configuration.modelDimensions % 32 == 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "Grounding DINO's widths divide by their head counts, and d_model by the 32 groups of its input norms")
        }
        return configuration
    }

    /// The processor values the image preparation builds, refused where `preprocessor_config.json` states
    /// another.
    static let fixedProcessorFields: [String: Any] = [
        "do_resize": true, "do_rescale": true, "do_normalize": true, "resample": 2,
        "rescale_factor": 0.00392156862745098,
    ]

    /// Refuses a `preprocessor_config.json` whose sizes, mean, or deviation differ from the image preparation's.
    static func verifyProcessor(json: [String: Any]) throws {
        for (key, built) in fixedProcessorFields.sorted(by: { $0.key < $1.key }) {
            if let stated = json[key], !statedValue(stated, matches: built) {
                throw NFKMLXError.unsupportedConfiguration(
                    "Grounding DINO's processor states \(key) \(stated), where the image preparation builds \(built)")
            }
        }
        let size = json["size"] as? [String: Any] ?? [:]
        let mean = (json["image_mean"] as? [NSNumber])?.map(\.doubleValue) ?? [0.485, 0.456, 0.406]
        let deviation = (json["image_std"] as? [NSNumber])?.map(\.doubleValue) ?? [0.229, 0.224, 0.225]
        guard (size["shortest_edge"] as? NSNumber)?.intValue ?? 800 == 800,
              (size["longest_edge"] as? NSNumber)?.intValue ?? 1333 == 1333,
              mean == [0.485, 0.456, 0.406], deviation == [0.229, 0.224, 0.225] else {
            throw NFKMLXError.unsupportedConfiguration(
                "Grounding DINO's image preparation resizes to 800 by at most 1333 and normalizes by ImageNet's mean and deviation")
        }
    }

    /// Refuses a `tokenizer_config.json` the uncased BERT tokenizer would read wrongly.
    static func verifyTokenizer(json: [String: Any]) throws {
        let tokenizerClass = json["tokenizer_class"] as? String ?? "BertTokenizer"
        let accents = json["strip_accents"]
        guard ["BertTokenizer", "BertTokenizerFast"].contains(tokenizerClass),
              (json["do_lower_case"] as? NSNumber)?.boolValue ?? true,
              (json["tokenize_chinese_chars"] as? NSNumber)?.boolValue ?? true,
              accents == nil || accents is NSNull || (accents as? NSNumber)?.boolValue == true else {
            throw NFKMLXError.unsupportedConfiguration(
                "Grounding DINO's tokenizer is BERT's uncased WordPiece with accents stripped and CJK characters split")
        }
    }
}

// MARK: - Shared pieces

/// A module holding one `dense` linear, the transformers name for a projection inside a block.
final class NFKGDINODense: Module {
    @ModuleInfo(key: "dense") var dense: Linear

    init(_ inputs: Int, _ outputs: Int) {
        _dense.wrappedValue = NFKTrainingLinear(inputs, outputs)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { dense(x) }
}

/// A projection and a post-norm residual (`BertSelfOutput`, `BertOutput`).
final class NFKGDINODenseNorm: Module {
    @ModuleInfo(key: "dense") var dense: Linear
    @ModuleInfo(key: "LayerNorm") var norm: LayerNorm

    init(_ inputs: Int, _ outputs: Int, eps: Float) {
        _dense.wrappedValue = NFKTrainingLinear(inputs, outputs)
        _norm.wrappedValue = NFKGDINOLayerNorm(dimensions: outputs, eps: eps)
    }

    func callAsFunction(_ x: MLXArray, residual: MLXArray) -> MLXArray { norm(dense(x) + residual) }
}

/// The ReLU multilayer perceptron of the box heads and the query-position head.
final class NFKGDINOMLP: Module {
    @ModuleInfo(key: "layers") var layers: [Linear]

    init(inputs: Int, hidden: Int, outputs: Int, count: Int) {
        let widths = [inputs] + Array(repeating: hidden, count: count - 1)
        let targets = Array(repeating: hidden, count: count - 1) + [outputs]
        _layers.wrappedValue = zip(widths, targets).map { NFKTrainingLinear($0, $1) }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = x
        for (index, layer) in layers.enumerated() {
            y = index < layers.count - 1 ? relu(layer(y)) : layer(y)
        }
        return y
    }
}

/// Query-key-value attention with separate projections and an output projection
/// (`GroundingDinoMultiheadAttention`). Scores are divided by the square root of the head width.
final class NFKGDINOAttention: Module {
    @ModuleInfo(key: "query") var query: Linear
    @ModuleInfo(key: "key") var key: Linear
    @ModuleInfo(key: "value") var value: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    let heads: Int

    init(dimensions: Int, heads: Int) {
        self.heads = heads
        _query.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
        _key.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
        _value.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
        _outProj.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
    }

    /// `queries`, `keys`, `values`: `[1, N, C]`. `mask`: an additive `[Nq, Nk]` bias, or nil.
    func callAsFunction(queries: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray?) -> MLXArray {
        let width = queries.dim(-1)
        let headWidth = width / heads
        func split(_ x: MLXArray) -> MLXArray { x.reshaped([x.dim(1), heads, headWidth]).transposed(1, 0, 2) }
        var scores = matmul(split(query(queries)), split(key(keys)).transposed(0, 2, 1))
            / Float(Double(headWidth).squareRoot())
        if let mask {
            scores = scores + mask
        }
        let context = matmul(NFKReferenceRounding.softmaxProbabilities(scores), split(value(values)))
        return outProj(context.transposed(1, 0, 2).reshaped([1, queries.dim(1), width]))
    }
}

/// The sine position features of `get_sine_pos_embed`: each coordinate of `positions` `[N, k]` becomes
/// `features` interleaved sines and cosines, and the coordinates are concatenated in order (x and y
/// exchanged when `exchangeXY` is set).
enum NFKGDINOSine {
    /// `temperature ** (2 · ⌊k / 2⌋ / features)` for each feature `k`: in reference arithmetic torch's float32 power
    /// (``NFKReferenceRounding/torchPower(_:_:)``), otherwise the float64 power rounded once.
    static func frequencies(_ features: Int, temperature: Double) -> MLXArray {
        let exponents = (0 ..< features).map { Float(2 * ($0 / 2)) / Float(features) }
        guard NFKMLXHalfPrecision.arithmetic == .reference else {
            return MLXArray(exponents.map { Float(pow(temperature, Double($0))) })
        }
        return MLXArray(exponents.map { NFKReferenceRounding.torchPower(Float(temperature), $0) })
    }

    static func embed(_ positions: MLXArray, features: Int, exchangeXY: Bool) -> MLXArray {
        let frequency = frequencies(features, temperature: 10000)
        var parts = (0 ..< positions.dim(-1)).map { coordinate -> MLXArray in
            let scaled = positions[0..., coordinate ..< coordinate + 1] * Float(2 * Double.pi) / frequency
            return interleaved(scaled)
        }
        if exchangeXY, parts.count > 1 {
            parts.swapAt(0, 1)
        }
        return concatenated(parts, axis: -1)
    }

    /// `[..., F]` to `[..., F]` with sine at the even features and cosine at the odd ones. In reference arithmetic
    /// they are torch's (``NFKReferenceRounding/torchSinusoid(_:sine:)``).
    static func interleaved(_ x: MLXArray) -> MLXArray {
        let features = x.dim(-1)
        let pairs = x.reshaped(x.shape.dropLast() + [features / 2, 2])
        let reference = NFKMLXHalfPrecision.arithmetic == .reference && x.dtype == .float32
        let sines = reference ? NFKReferenceRounding.torchSinusoid(pairs[.ellipsis, 0], sine: true) : sin(pairs[.ellipsis, 0])
        let cosines = reference ? NFKReferenceRounding.torchSinusoid(pairs[.ellipsis, 1], sine: false) : cos(pairs[.ellipsis, 1])
        return stacked([sines, cosines], axis: -1).reshaped(x.shape)
    }

    /// The image's normalized sine position embedding for an unpadded `height` × `width` map, `[H·W, 2F]`
    /// with the y features first.
    static func image(height: Int, width: Int, features: Int, temperature: Float) -> MLXArray {
        let frequency = frequencies(features, temperature: Double(temperature))
        let scale = Float(2 * Double.pi)
        let rows = MLXArray((1 ... height).map(Float.init))
        let columns = MLXArray((1 ... width).map(Float.init))
        let y = rows / (Float(height) + Float(1e-6)) * scale
        let x = columns / (Float(width) + Float(1e-6)) * scale
        let yFeatures = interleaved(y.reshaped([height, 1]) / frequency)                 // [H, F]
        let xFeatures = interleaved(x.reshaped([width, 1]) / frequency)                  // [W, F]
        let yGrid = broadcast(yFeatures.reshaped([height, 1, features]), to: [height, width, features])
        let xGrid = broadcast(xFeatures.reshaped([1, width, features]), to: [height, width, features])
        return concatenated([yGrid, xGrid], axis: -1).reshaped([height * width, 2 * features])
    }
}

/// `torch.special.logit(x, eps)`: the input clamped to `[eps, 1 - eps]`, then `log(x / (1 - x))`, with torch's
/// logarithm in reference arithmetic.
func nfkGDINOLogit(_ x: MLXArray, eps: Float = 1e-5) -> MLXArray {
    let clamped = clip(x, min: eps, max: 1 - eps)
    return nfkGDINOLog(clamped / (1 - clamped))
}

/// `log(x)`: torch's float32 logarithm (``NFKReferenceRounding/torchLog(_:)``) in reference arithmetic.
func nfkGDINOLog(_ x: MLXArray) -> MLXArray {
    guard NFKMLXHalfPrecision.arithmetic == .reference, x.dtype == .float32 else { return log(x) }
    return NFKReferenceRounding.torchLog(x)
}

/// `sigmoid(x)`: torch's float32 sigmoid (``NFKReferenceRounding/torchSigmoid(_:)``) in reference arithmetic.
func nfkGDINOSigmoid(_ x: MLXArray) -> MLXArray {
    guard NFKMLXHalfPrecision.arithmetic == .reference, x.dtype == .float32 else { return sigmoid(x) }
    return NFKReferenceRounding.torchSigmoid(x)
}

/// MLXNN's `LayerNorm` in the arithmetic ``NFKMLXHalfPrecision/arithmetic`` selects at every input type
/// (``NFKReferenceRounding/layerNorm(_:weight:bias:eps:moments:)``): MLX's fused kernel, or torch's float32
/// algorithm with the fused moments of the torch release the reference runs (2.14).
final class NFKGDINOLayerNorm: LayerNorm {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        NFKReferenceRounding.layerNorm(x, weight: weight, bias: bias, eps: eps, moments: .fused)
    }
}

// MARK: - Swin backbone (transformers layout)

final class NFKGDINOSwinSelfAttention: Module {
    @ModuleInfo(key: "query") var query: Linear
    @ModuleInfo(key: "key") var key: Linear
    @ModuleInfo(key: "value") var value: Linear
    @ParameterInfo(key: "relative_position_bias_table") var biasTable: MLXArray
    let heads: Int
    private let indexBox: NFKSwinIndexBox

    init(dimensions: Int, heads: Int, windowSize: Int) {
        self.heads = heads
        _query.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
        _key.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
        _value.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
        _biasTable.wrappedValue = MLXArray.zeros([(2 * windowSize - 1) * (2 * windowSize - 1), heads])
        indexBox = NFKSwinIndexBox(MLXArray(NFKSwinOps.relativePositionIndex(windowSize: windowSize)))
    }

    /// `x`: `[windows, N, C]`; `mask`: `[windows, N, N]` or nil. Returns the context `[windows, N, C]`.
    func callAsFunction(_ x: MLXArray, mask: MLXArray?) -> MLXArray {
        let (windows, n, width) = (x.dim(0), x.dim(1), x.dim(2))
        let headWidth = width / heads
        func split(_ y: MLXArray) -> MLXArray { y.reshaped([windows, n, heads, headWidth]).transposed(0, 2, 1, 3) }
        var scores = matmul(split(query(x)), split(key(x)).transposed(0, 1, 3, 2))
            / Float(Double(headWidth).squareRoot())
        scores = scores + biasTable[indexBox.value].reshaped([n, n, heads]).transposed(2, 0, 1)
        if let mask {
            scores = scores + mask.reshaped([windows, 1, n, n])
        }
        let context = matmul(NFKReferenceRounding.softmaxProbabilities(scores), split(value(x)))
        return context.transposed(0, 2, 1, 3).reshaped([windows, n, width])
    }
}

final class NFKGDINOSwinAttention: Module {
    @ModuleInfo(key: "self") var attention: NFKGDINOSwinSelfAttention
    @ModuleInfo(key: "output") var output: NFKGDINODense

    init(dimensions: Int, heads: Int, windowSize: Int) {
        _attention.wrappedValue = NFKGDINOSwinSelfAttention(dimensions: dimensions, heads: heads, windowSize: windowSize)
        _output.wrappedValue = NFKGDINODense(dimensions, dimensions)
    }
}

/// One Swin block in the transformers layout: pre-norm window attention, padded to the window multiple
/// and cyclically shifted on odd blocks, and a pre-norm GELU MLP. The backbone partitions every stage,
/// so a stage smaller than the window is padded rather than given a smaller window.
final class NFKGDINOSwinBlock: Module {
    @ModuleInfo(key: "layernorm_before") var normBefore: LayerNorm
    @ModuleInfo(key: "attention") var attention: NFKGDINOSwinAttention
    @ModuleInfo(key: "layernorm_after") var normAfter: LayerNorm
    @ModuleInfo(key: "intermediate") var intermediate: NFKGDINODense
    @ModuleInfo(key: "output") var output: NFKGDINODense
    let windowSize: Int
    let shift: Int

    init(dimensions: Int, heads: Int, windowSize: Int, shift: Int, mlpRatio: Int) {
        self.windowSize = windowSize
        self.shift = shift
        _normBefore.wrappedValue = NFKGDINOLayerNorm(dimensions: dimensions)
        _attention.wrappedValue = NFKGDINOSwinAttention(dimensions: dimensions, heads: heads, windowSize: windowSize)
        _normAfter.wrappedValue = NFKGDINOLayerNorm(dimensions: dimensions)
        _intermediate.wrappedValue = NFKGDINODense(dimensions, dimensions * mlpRatio)
        _output.wrappedValue = NFKGDINODense(dimensions * mlpRatio, dimensions)
    }

    /// `observe` receives the block's inner seams: `norm`, `attention` (the windows' attention output),
    /// `attended` (the input plus the attention), `mlp.norm`, and `mlp.hidden` (after the GELU).
    func callAsFunction(_ x: MLXArray, height h: Int, width w: Int, mask: MLXArray,
                        observe: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let normalized = normBefore(x)
        observe?("norm", normalized)
        let attended = windowAttention(normalized, height: h, width: w, mask: mask)
        observe?("attention", attended)
        let afterAttention = residual(x, attended, height: h, width: w)
        observe?("attended", afterAttention)
        let mlpNorm = normAfter(afterAttention)
        observe?("mlp.norm", mlpNorm)
        let hidden = NFKReferenceRounding.gelu(intermediate(mlpNorm))
        observe?("mlp.hidden", hidden)
        return afterAttention + output(hidden)
    }

    /// The attention of the normalized tokens `[1, h·w, C]` over the padded, shifted windows, one row per window
    /// position.
    func windowAttention(_ normalized: MLXArray, height h: Int, width w: Int, mask: MLXArray) -> MLXArray {
        var feature = normalized.reshaped([1, h, w, normalized.dim(2)])
        let (padBottom, padRight) = padding(height: h, width: w)
        if padBottom > 0 || padRight > 0 {
            feature = padded(feature, widths: [IntOrPair(0), IntOrPair((0, padBottom)), IntOrPair((0, padRight)),
                                               IntOrPair(0)])
        }
        let windows = NFKSwinOps.partition(NFKSwinOps.roll(feature, shift: shift), windowSize: windowSize)
        return attention.output(attention.attention(windows, mask: shift > 0 ? mask : nil))
    }

    /// The input `x` plus the window attention `attended` returned to the token grid.
    func residual(_ x: MLXArray, _ attended: MLXArray, height h: Int, width w: Int) -> MLXArray {
        let (padBottom, padRight) = padding(height: h, width: w)
        var merged = NFKSwinOps.reverse(attended, windowSize: windowSize, height: h + padBottom,
                                        width: w + padRight)
        merged = NFKSwinOps.unroll(merged, shift: shift)
        if padBottom > 0 || padRight > 0 {
            merged = merged[0..., 0 ..< h, 0 ..< w, 0...]
        }
        return x + merged.reshaped([1, h * w, x.dim(2)])
    }

    private func padding(height h: Int, width w: Int) -> (bottom: Int, right: Int) {
        ((windowSize - h % windowSize) % windowSize, (windowSize - w % windowSize) % windowSize)
    }
}

final class NFKGDINOSwinStage: Module {
    @ModuleInfo(key: "blocks") var blocks: [NFKGDINOSwinBlock]
    @ModuleInfo(key: "downsample") var downsample: NFKSwinPatchMerging?
    let windowSize: Int

    init(dimensions: Int, depth: Int, heads: Int, windowSize: Int, downsamples: Bool) {
        self.windowSize = windowSize
        _blocks.wrappedValue = (0 ..< depth).map {
            NFKGDINOSwinBlock(dimensions: dimensions, heads: heads, windowSize: windowSize,
                              shift: $0 % 2 == 0 ? 0 : windowSize / 2, mlpRatio: 4)
        }
        _downsample.wrappedValue = downsamples
            ? NFKSwinPatchMerging(dimensions: dimensions, norm: NFKGDINOLayerNorm(dimensions: 4 * dimensions)) : nil
    }

    /// Returns the stage output before downsampling and the next stage's tokens. `observe` receives each
    /// block's output as `blockK`, its inner seams as `blockK.<seam>`, and the downsampled tokens as `merged`.
    func callAsFunction(_ x: MLXArray, height h: Int, width w: Int,
                        observe: ((String, MLXArray) -> Void)? = nil) -> (stage: MLXArray, next: MLXArray) {
        let mask = shiftMask(height: h, width: w)
        var tokens = x
        for (index, block) in blocks.enumerated() {
            tokens = block(tokens, height: h, width: w, mask: mask,
                           observe: observe.map { observe in { observe("block\(index).\($0)", $1) } })
            observe?("block\(index)", tokens)
        }
        guard let downsample else { return (tokens, tokens) }
        let next = downsample(tokens, height: h, width: w)
        observe?("merged", next)
        return (tokens, next)
    }

    /// The shifted blocks' attention mask for an `h × w` token grid, padded to the window multiple.
    func shiftMask(height h: Int, width w: Int) -> MLXArray {
        let paddedHeight = (h + windowSize - 1) / windowSize * windowSize
        let paddedWidth = (w + windowSize - 1) / windowSize * windowSize
        return NFKSwinOps.shiftMask(height: paddedHeight, width: paddedWidth, windowSize: windowSize,
                                    shift: windowSize / 2)
    }
}

final class NFKGDINOSwinPatchEmbeddings: Module {
    @ModuleInfo(key: "projection") var projection: Conv2d

    init(width: Int) {
        _projection.wrappedValue = Conv2d(inputChannels: 3, outputChannels: width, kernelSize: 4, stride: 4)
    }
}

final class NFKGDINOSwinEmbeddings: Module {
    @ModuleInfo(key: "patch_embeddings") var patchEmbeddings: NFKGDINOSwinPatchEmbeddings
    @ModuleInfo(key: "norm") var norm: LayerNorm

    init(width: Int) {
        _patchEmbeddings.wrappedValue = NFKGDINOSwinPatchEmbeddings(width: width)
        _norm.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
    }

    /// `pixels`: `[1, H, W, 3]`, padded on the right and bottom to a multiple of four.
    func callAsFunction(_ pixels: MLXArray) -> (tokens: MLXArray, height: Int, width: Int) {
        let (h, w) = (pixels.dim(1), pixels.dim(2))
        var input = pixels
        if h % 4 != 0 || w % 4 != 0 {
            input = padded(input, widths: [IntOrPair(0), IntOrPair((0, (4 - h % 4) % 4)),
                                           IntOrPair((0, (4 - w % 4) % 4)), IntOrPair(0)])
        }
        let projected = patchEmbeddings.projection(input)
        let (gridHeight, gridWidth, channels) = (projected.dim(1), projected.dim(2), projected.dim(3))
        return (norm(projected.reshaped([1, gridHeight * gridWidth, channels])), gridHeight, gridWidth)
    }
}

final class NFKGDINOSwinEncoder: Module {
    @ModuleInfo(key: "layers") var layers: [NFKGDINOSwinStage]

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        let widths = configuration.swinStageDimensions
        _layers.wrappedValue = (0 ..< widths.count).map {
            NFKGDINOSwinStage(dimensions: widths[$0], depth: configuration.swinDepths[$0],
                              heads: configuration.swinHeads[$0], windowSize: configuration.swinWindowSize,
                              downsamples: $0 < widths.count - 1)
        }
    }
}

final class NFKGDINOSwinStageNorms: Module {
    @ModuleInfo(key: "stage2") var stage2: LayerNorm
    @ModuleInfo(key: "stage3") var stage3: LayerNorm
    @ModuleInfo(key: "stage4") var stage4: LayerNorm

    init(widths: [Int]) {
        _stage2.wrappedValue = NFKGDINOLayerNorm(dimensions: widths[1])
        _stage3.wrappedValue = NFKGDINOLayerNorm(dimensions: widths[2])
        _stage4.wrappedValue = NFKGDINOLayerNorm(dimensions: widths[3])
    }
}

/// The Swin backbone, returning the normalized outputs of stages 2, 3, and 4 as `[1, H, W, C]`.
final class NFKGDINOSwin: Module {
    @ModuleInfo(key: "embeddings") var embeddings: NFKGDINOSwinEmbeddings
    @ModuleInfo(key: "encoder") var encoder: NFKGDINOSwinEncoder
    @ModuleInfo(key: "hidden_states_norms") var norms: NFKGDINOSwinStageNorms

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        _embeddings.wrappedValue = NFKGDINOSwinEmbeddings(width: configuration.swinEmbedDimensions)
        _encoder.wrappedValue = NFKGDINOSwinEncoder(configuration)
        _norms.wrappedValue = NFKGDINOSwinStageNorms(widths: configuration.swinStageDimensions)
    }

    /// `observe` receives the patch embeddings as `swin.embeddings` and stage K's seams as `swin.layerK.<seam>`
    /// (``NFKGDINOSwinStage``).
    func callAsFunction(_ pixels: MLXArray, observe: ((String, MLXArray) -> Void)? = nil) -> [MLXArray] {
        var (tokens, h, w) = embeddings(pixels)
        observe?("swin.embeddings", tokens)
        let stageNorms = [norms.stage2, norms.stage3, norms.stage4]
        var outputs = [MLXArray]()
        for (index, stage) in encoder.layers.enumerated() {
            let (output, next) = stage(tokens, height: h, width: w,
                                       observe: observe.map { observe in { observe("swin.layer\(index).\($0)", $1) } })
            if index > 0 {
                outputs.append(stageNorms[index - 1](output).reshaped([1, h, w, output.dim(2)]))
            }
            tokens = next
            (h, w) = ((h + 1) / 2, (w + 1) / 2)
        }
        return outputs
    }
}

// MARK: - BERT text tower

final class NFKGDINOBertEmbeddings: Module {
    @ModuleInfo(key: "word_embeddings") var words: Embedding
    @ModuleInfo(key: "position_embeddings") var positions: Embedding
    @ModuleInfo(key: "token_type_embeddings") var tokenTypes: Embedding
    @ModuleInfo(key: "LayerNorm") var norm: LayerNorm

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        let width = configuration.textHidden
        _words.wrappedValue = Embedding(embeddingCount: configuration.textVocabulary, dimensions: width)
        _positions.wrappedValue = Embedding(embeddingCount: configuration.textPositions, dimensions: width)
        _tokenTypes.wrappedValue = Embedding(embeddingCount: 2, dimensions: width)
        _norm.wrappedValue = NFKGDINOLayerNorm(dimensions: width, eps: 1e-12)
    }
}

final class NFKGDINOBertSelfAttention: Module {
    @ModuleInfo(key: "query") var query: Linear
    @ModuleInfo(key: "key") var key: Linear
    @ModuleInfo(key: "value") var value: Linear

    init(width: Int) {
        _query.wrappedValue = NFKTrainingLinear(width, width)
        _key.wrappedValue = NFKTrainingLinear(width, width)
        _value.wrappedValue = NFKTrainingLinear(width, width)
    }
}

final class NFKGDINOBertAttention: Module {
    @ModuleInfo(key: "self") var attention: NFKGDINOBertSelfAttention
    @ModuleInfo(key: "output") var output: NFKGDINODenseNorm

    init(width: Int) {
        _attention.wrappedValue = NFKGDINOBertSelfAttention(width: width)
        _output.wrappedValue = NFKGDINODenseNorm(width, width, eps: 1e-12)
    }
}

/// One BERT layer: eager attention (scores divided by the square root of the head width, an additive
/// mask), post-norm, and an erf GELU feed-forward.
final class NFKGDINOBertLayer: Module {
    @ModuleInfo(key: "attention") var attention: NFKGDINOBertAttention
    @ModuleInfo(key: "intermediate") var intermediate: NFKGDINODense
    @ModuleInfo(key: "output") var output: NFKGDINODenseNorm
    let heads: Int

    init(width: Int, intermediate: Int, heads: Int) {
        self.heads = heads
        _attention.wrappedValue = NFKGDINOBertAttention(width: width)
        _intermediate.wrappedValue = NFKGDINODense(width, intermediate)
        _output.wrappedValue = NFKGDINODenseNorm(intermediate, width, eps: 1e-12)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let (n, width) = (x.dim(1), x.dim(2))
        let headWidth = width / heads
        func split(_ y: MLXArray) -> MLXArray { y.reshaped([n, heads, headWidth]).transposed(1, 0, 2) }
        let projections = attention.attention
        var scores = matmul(split(projections.query(x)), split(projections.key(x)).transposed(0, 2, 1))
            / Float(Double(headWidth).squareRoot())
        scores = scores + mask
        let context = matmul(NFKReferenceRounding.softmaxProbabilities(scores), split(projections.value(x)))
            .transposed(1, 0, 2).reshaped([1, n, width])
        let attended = attention.output(context, residual: x)
        return output(NFKReferenceRounding.gelu(intermediate(attended)), residual: attended)
    }
}

final class NFKGDINOBertEncoder: Module {
    @ModuleInfo(key: "layer") var layers: [NFKGDINOBertLayer]

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        _layers.wrappedValue = (0 ..< configuration.textLayers).map { _ in
            NFKGDINOBertLayer(width: configuration.textHidden, intermediate: configuration.textIntermediate,
                              heads: configuration.textHeads)
        }
    }
}

/// BERT without its pooler, called with Grounding DINO's per-phrase attention and positions.
final class NFKGDINOBert: Module {
    @ModuleInfo(key: "embeddings") var embeddings: NFKGDINOBertEmbeddings
    @ModuleInfo(key: "encoder") var encoder: NFKGDINOBertEncoder

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        _embeddings.wrappedValue = NFKGDINOBertEmbeddings(configuration)
        _encoder.wrappedValue = NFKGDINOBertEncoder(configuration)
    }

    /// `ids`, `positions`: `[T]` int32. `mask`: the additive `[T, T]` bias.
    func callAsFunction(ids: MLXArray, positions: MLXArray, mask: MLXArray,
                        observe: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let types = MLXArray.zeros([ids.dim(0)], type: Int32.self)
        var x = embeddings.norm(embeddings.words(ids) + embeddings.tokenTypes(types) + embeddings.positions(positions))
            .reshaped([1, ids.dim(0), -1])
        observe?("text.embeddings", x)
        for layer in encoder.layers {
            x = layer(x, mask: mask)
        }
        return x
    }
}

// MARK: - Fusion encoder

/// Multi-scale deformable attention with bilinear sampling at zero padding (`grid_sample` with
/// `align_corners=False`). A two-coordinate reference point offsets by the level's size; a four-coordinate
/// one offsets by half its box per point.
final class NFKGDINODeformableAttention: Module {
    @ModuleInfo(key: "sampling_offsets") var samplingOffsets: Linear
    @ModuleInfo(key: "attention_weights") var attentionWeights: Linear
    @ModuleInfo(key: "value_proj") var valueProj: Linear
    @ModuleInfo(key: "output_proj") var outputProj: Linear
    let heads: Int
    let levels: Int
    let points: Int

    init(dimensions: Int, heads: Int, levels: Int, points: Int) {
        self.heads = heads
        self.levels = levels
        self.points = points
        _samplingOffsets.wrappedValue = NFKTrainingLinear(dimensions, heads * levels * points * 2)
        _attentionWeights.wrappedValue = NFKTrainingLinear(dimensions, heads * levels * points)
        _valueProj.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
        _outputProj.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
    }

    /// `query`: `[1, Q, C]` with its position added. `memory`: `[1, S, C]`. `reference`: `[Q, 2]` or
    /// `[Q, 4]`, shared by every level. Returns `[1, Q, C]`. `observe` receives the projections `query`, `value`,
    /// `offsets`, and `logits`, and the weighted samples before the output projection as `sampled`.
    func callAsFunction(_ query: MLXArray, memory: MLXArray, reference: MLXArray, shapes: [(Int, Int)],
                        observe: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let (q, width) = (query.dim(1), query.dim(2))
        let headWidth = width / heads
        let projectedValue = valueProj(memory)
        let projectedOffsets = samplingOffsets(query)
        let projectedLogits = attentionWeights(query)
        observe?("query", query)
        observe?("value", projectedValue)
        observe?("offsets", projectedOffsets)
        observe?("logits", projectedLogits)
        let value = projectedValue.reshaped([memory.dim(1), heads, headWidth])
        let offsets = projectedOffsets.reshaped([q, heads, levels, points, 2])
        let logits = projectedLogits.reshaped([q, heads, levels * points])
        let weights = NFKReferenceRounding.softmaxProbabilities(logits).reshaped([q, heads, levels, points])

        var combined: MLXArray? = nil
        var start = 0
        for (level, (h, w)) in shapes.enumerated() {
            let levelValue = value[start ..< start + h * w].transposed(1, 0, 2)          // [heads, HW, hd]
            start += h * w
            let levelOffsets = offsets[0..., 0..., level]                                  // [Q, heads, P, 2]
            let locations: MLXArray
            if reference.dim(-1) == 2 {
                let normalizer = MLXArray([Float(w), Float(h)])
                locations = reference.reshaped([q, 1, 1, 2]) + levelOffsets / normalizer
            } else {
                let center = reference[0..., 0 ..< 2].reshaped([q, 1, 1, 2])
                let size = reference[0..., 2 ..< 4].reshaped([q, 1, 1, 2])
                locations = center + levelOffsets / Float(points) * size * Float(0.5)
            }
            let grid = locations.transposed(1, 0, 2, 3).reshaped([heads, q * points, 2])
            let sampled = Self.sample(levelValue, grid: grid, height: h, width: w)         // [heads, Q·P, hd]
                .reshaped([heads, q, points, headWidth])
            let levelWeights = weights[0..., 0..., level].transposed(1, 0, 2).reshaped([heads, q, points, 1])
            let terms = sampled * levelWeights                                             // [heads, Q, P, hd]
            let contribution = (1 ..< points).reduce(terms[0..., 0..., 0]) { $0 + terms[0..., 0..., $1] }
            combined = combined.map { $0 + contribution } ?? contribution
        }
        let sampled = combined!.transposed(1, 0, 2).reshaped([1, q, width])
        observe?("sampled", sampled)
        return outputProj(sampled)
    }

    /// Bilinear samples of `value` `[heads, H·W, hd]` at normalized `grid` `[heads, n, 2]`, as torch's CPU
    /// `grid_sample` forms them: each coordinate unnormalized as `(g + 1) · (size / 2) − 0.5`, the distances
    /// `w = x − ⌊x⌋` and `e = 1 − w` (and `n`, `s` along y), each corner's weight their product, and the corners
    /// added in the order north-west, north-east, south-west, south-east. A corner outside the map adds nothing.
    static func sample(_ value: MLXArray, grid: MLXArray, height: Int, width: Int) -> MLXArray {
        let (headCount, n, headWidth) = (value.dim(0), grid.dim(1), value.dim(2))
        let signed = grid * Float(2) - Float(1)
        let x = (signed[0..., 0..., 0] + Float(1)) * (Float(width) / 2) - Float(0.5)
        let y = (signed[0..., 0..., 1] + Float(1)) * (Float(height) / 2) - Float(0.5)
        let x0 = floor(x), y0 = floor(y)
        let x1 = x0 + Float(1), y1 = y0 + Float(1)
        let west = x - x0, north = y - y0
        let east = Float(1) - west, south = Float(1) - north
        let corners: [(MLXArray, MLXArray, MLXArray)] = [
            (x0, y0, south * east),
            (x1, y0, south * west),
            (x0, y1, north * east),
            (x1, y1, north * west),
        ]
        var output: MLXArray? = nil
        for (cornerX, cornerY, weight) in corners {
            let inside = logicalAnd(logicalAnd(cornerX .>= Float(0), cornerX .<= Float(width - 1)),
                                    logicalAnd(cornerY .>= Float(0), cornerY .<= Float(height - 1)))
            let column = clip(cornerX, min: Float(0), max: Float(width - 1)).asType(.int32)
            let row = clip(cornerY, min: Float(0), max: Float(height - 1)).asType(.int32)
            // An index carries no gradient, and MLX refuses to differentiate a gather through one.
            let index = stopGradient(row * Int32(width) + column)
            let gathered = takeAlong(value, broadcast(index.reshaped([headCount, n, 1]), to: [headCount, n, headWidth]),
                                     axis: 1)
            let term = gathered * (weight * inside.asType(value.dtype)).reshaped([headCount, n, 1])
            output = output.map { $0 + term } ?? term
        }
        return output!
    }
}

/// Bidirectional vision-text attention (`GroundingDinoBiMultiHeadAttention`). The scores are shifted by
/// their global maximum and clamped to ±50000; the text side's transposed scores are shifted again by
/// each row's maximum.
final class NFKGDINOBiAttention: Module {
    @ModuleInfo(key: "vision_proj") var visionProj: Linear
    @ModuleInfo(key: "text_proj") var textProj: Linear
    @ModuleInfo(key: "values_vision_proj") var valuesVisionProj: Linear
    @ModuleInfo(key: "values_text_proj") var valuesTextProj: Linear
    @ModuleInfo(key: "out_vision_proj") var outVisionProj: Linear
    @ModuleInfo(key: "out_text_proj") var outTextProj: Linear
    let heads: Int
    let embed: Int

    init(dimensions: Int, embed: Int, heads: Int) {
        self.heads = heads
        self.embed = embed
        _visionProj.wrappedValue = NFKTrainingLinear(dimensions, embed)
        _textProj.wrappedValue = NFKTrainingLinear(dimensions, embed)
        _valuesVisionProj.wrappedValue = NFKTrainingLinear(dimensions, embed)
        _valuesTextProj.wrappedValue = NFKTrainingLinear(dimensions, embed)
        _outVisionProj.wrappedValue = NFKTrainingLinear(embed, dimensions)
        _outTextProj.wrappedValue = NFKTrainingLinear(embed, dimensions)
    }

    func callAsFunction(vision: MLXArray, text: MLXArray) -> (vision: MLXArray, text: MLXArray) {
        let headWidth = embed / heads
        let scale = Float(1 / Double(headWidth).squareRoot())
        func split(_ x: MLXArray) -> MLXArray { x.reshaped([x.dim(1), heads, headWidth]).transposed(1, 0, 2) }
        let queries = split(visionProj(vision) * scale)
        var scores = matmul(queries, split(textProj(text)).transposed(0, 2, 1))             // [heads, V, T]
        scores = clip(scores - scores.max(), min: Float(-50000), max: Float(50000))
        let transposedScores = scores.transposed(0, 2, 1)                                   // [heads, T, V]
        let textScores = clip(transposedScores - transposedScores.max(axis: -1, keepDims: true),
                              min: Float(-50000), max: Float(50000))
        let visionOut = matmul(NFKReferenceRounding.softmaxProbabilities(scores), split(valuesTextProj(text)))
        let textOut = matmul(NFKReferenceRounding.softmaxProbabilities(textScores), split(valuesVisionProj(vision)))
        func merge(_ x: MLXArray) -> MLXArray { x.transposed(1, 0, 2).reshaped([1, x.dim(1), embed]) }
        return (outVisionProj(merge(visionOut)), outTextProj(merge(textOut)))
    }
}

final class NFKGDINOFusionLayer: Module {
    @ModuleInfo(key: "layer_norm_vision") var normVision: LayerNorm
    @ModuleInfo(key: "layer_norm_text") var normText: LayerNorm
    @ModuleInfo(key: "attn") var attention: NFKGDINOBiAttention
    @ParameterInfo(key: "vision_param") var visionGate: MLXArray
    @ParameterInfo(key: "text_param") var textGate: MLXArray

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        let width = configuration.modelDimensions
        _normVision.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
        _normText.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
        _attention.wrappedValue = NFKGDINOBiAttention(dimensions: width, embed: configuration.encoderFeedForward / 2,
                                                      heads: configuration.encoderHeads / 2)
        _visionGate.wrappedValue = MLXArray.ones([width]) * Float(1e-4)
        _textGate.wrappedValue = MLXArray.ones([width]) * Float(1e-4)
    }

    /// The residuals add to the normalized streams, as the reference's do. `observe` receives the attention's
    /// outputs as `attention.vision` and `attention.text`.
    func callAsFunction(vision: MLXArray, text: MLXArray,
                        observe: ((String, MLXArray) -> Void)? = nil) -> (vision: MLXArray, text: MLXArray) {
        let (normalizedVision, normalizedText) = (normVision(vision), normText(text))
        let (deltaVision, deltaText) = attention(vision: normalizedVision, text: normalizedText)
        observe?("attention.vision", deltaVision)
        observe?("attention.text", deltaText)
        return (normalizedVision + visionGate * deltaVision, normalizedText + textGate * deltaText)
    }
}

final class NFKGDINOTextEnhancerLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKGDINOAttention
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo(key: "layer_norm_before") var normBefore: LayerNorm
    @ModuleInfo(key: "layer_norm_after") var normAfter: LayerNorm

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        let width = configuration.modelDimensions
        _attention.wrappedValue = NFKGDINOAttention(dimensions: width, heads: configuration.encoderHeads / 2)
        _fc1.wrappedValue = NFKTrainingLinear(width, configuration.encoderFeedForward / 2)
        _fc2.wrappedValue = NFKTrainingLinear(configuration.encoderFeedForward / 2, width)
        _normBefore.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
        _normAfter.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
    }

    func callAsFunction(_ text: MLXArray, mask: MLXArray, position: MLXArray) -> MLXArray {
        let positioned = text + position
        let attended = normBefore(text + attention(queries: positioned, keys: positioned, values: text, mask: mask))
        return normAfter(attended + fc2(relu(fc1(attended))))
    }
}

final class NFKGDINODeformableLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKGDINODeformableAttention
    @ModuleInfo(key: "self_attn_layer_norm") var attentionNorm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo(key: "final_layer_norm") var finalNorm: LayerNorm

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        let width = configuration.modelDimensions
        _attention.wrappedValue = NFKGDINODeformableAttention(dimensions: width, heads: configuration.encoderHeads,
                                                              levels: configuration.featureLevels,
                                                              points: configuration.encoderPoints)
        _attentionNorm.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
        _fc1.wrappedValue = NFKTrainingLinear(width, configuration.encoderFeedForward)
        _fc2.wrappedValue = NFKTrainingLinear(configuration.encoderFeedForward, width)
        _finalNorm.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
    }

    /// `observe` receives the deformable attention's output as `attention` and its inner seams as `attention.<seam>`.
    func callAsFunction(_ vision: MLXArray, position: MLXArray, reference: MLXArray, shapes: [(Int, Int)],
                        observe: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let sampled = attention(vision + position, memory: vision, reference: reference, shapes: shapes,
                                observe: observe.map { observe in { observe("attention.\($0)", $1) } })
        observe?("attention", sampled)
        let attended = attentionNorm(vision + sampled)
        return finalNorm(attended + fc2(relu(fc1(attended))))
    }
}

final class NFKGDINOEncoderLayer: Module {
    @ModuleInfo(key: "text_enhancer_layer") var textEnhancer: NFKGDINOTextEnhancerLayer
    @ModuleInfo(key: "fusion_layer") var fusion: NFKGDINOFusionLayer
    @ModuleInfo(key: "deformable_layer") var deformable: NFKGDINODeformableLayer

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        _textEnhancer.wrappedValue = NFKGDINOTextEnhancerLayer(configuration)
        _fusion.wrappedValue = NFKGDINOFusionLayer(configuration)
        _deformable.wrappedValue = NFKGDINODeformableLayer(configuration)
    }
}

final class NFKGDINOEncoder: Module {
    @ModuleInfo(key: "layers") var layers: [NFKGDINOEncoderLayer]

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        _layers.wrappedValue = (0 ..< configuration.encoderLayers).map { _ in NFKGDINOEncoderLayer(configuration) }
    }
}

// MARK: - Decoder

final class NFKGDINODecoderLayer: Module {
    @ModuleInfo(key: "self_attn") var selfAttention: NFKGDINOAttention
    @ModuleInfo(key: "self_attn_layer_norm") var selfAttentionNorm: LayerNorm
    @ModuleInfo(key: "encoder_attn_text") var textAttention: NFKGDINOAttention
    @ModuleInfo(key: "encoder_attn_text_layer_norm") var textAttentionNorm: LayerNorm
    @ModuleInfo(key: "encoder_attn") var imageAttention: NFKGDINODeformableAttention
    @ModuleInfo(key: "encoder_attn_layer_norm") var imageAttentionNorm: LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    @ModuleInfo(key: "final_layer_norm") var finalNorm: LayerNorm

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        let width = configuration.modelDimensions
        _selfAttention.wrappedValue = NFKGDINOAttention(dimensions: width, heads: configuration.decoderHeads)
        _selfAttentionNorm.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
        _textAttention.wrappedValue = NFKGDINOAttention(dimensions: width, heads: configuration.decoderHeads)
        _textAttentionNorm.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
        _imageAttention.wrappedValue = NFKGDINODeformableAttention(dimensions: width, heads: configuration.decoderHeads,
                                                                   levels: configuration.featureLevels,
                                                                   points: configuration.decoderPoints)
        _imageAttentionNorm.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
        _fc1.wrappedValue = NFKTrainingLinear(width, configuration.decoderFeedForward)
        _fc2.wrappedValue = NFKTrainingLinear(configuration.decoderFeedForward, width)
        _finalNorm.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
    }

    func callAsFunction(_ hidden: MLXArray, position: MLXArray, reference: MLXArray, memory: MLXArray,
                        shapes: [(Int, Int)], text: MLXArray) -> MLXArray {
        let positioned = hidden + position
        var x = selfAttentionNorm(hidden + selfAttention(queries: positioned, keys: positioned, values: hidden, mask: nil))
        x = textAttentionNorm(x + textAttention(queries: x + position, keys: text, values: text, mask: nil))
        x = imageAttentionNorm(x + imageAttention(x + position, memory: memory, reference: reference, shapes: shapes))
        return finalNorm(x + fc2(relu(fc1(x))))
    }
}

final class NFKGDINODecoder: Module {
    @ModuleInfo(key: "layers") var layers: [NFKGDINODecoderLayer]
    @ModuleInfo(key: "layer_norm") var norm: LayerNorm
    @ModuleInfo(key: "reference_points_head") var referenceHead: NFKGDINOMLP

    init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        let width = configuration.modelDimensions
        _layers.wrappedValue = (0 ..< configuration.decoderLayers).map { _ in NFKGDINODecoderLayer(configuration) }
        _norm.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
        _referenceHead.wrappedValue = NFKGDINOMLP(inputs: 2 * width, hidden: width, outputs: width, count: 2)
    }
}

/// A conv and a group norm, one image level's projection to the model width.
final class NFKGDINOInputProjection: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d
    @ModuleInfo(key: "norm") var norm: NFKReferenceGroupNorm

    init(inputs: Int, outputs: Int, strided: Bool) {
        _conv.wrappedValue = strided
            ? Conv2d(inputChannels: inputs, outputChannels: outputs, kernelSize: 3, stride: 2, padding: 1)
            : Conv2d(inputChannels: inputs, outputChannels: outputs, kernelSize: 1)
        _norm.wrappedValue = NFKReferenceGroupNorm(groupCount: 32, dimensions: outputs, pytorchCompatible: true)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { norm(conv(x)) }
}

// MARK: - Network

/// The image features a detection reads, computed once per image and shared by every phrase.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXGroundingDINOImageFeatures {
    /// The flattened projected levels, `[1, S, C]`.
    public let sources: MLXArray
    /// The sine position plus the level embedding, `[1, S, C]`.
    public let positions: MLXArray
    /// Each level's `(height, width)`.
    public let shapes: [(Int, Int)]
}

/// A phrase prepared for the text tower: the ids, the per-phrase positions, and the block attention.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXGroundingDINOText {
    /// `[T]` int32 token ids.
    public let ids: MLXArray
    /// `[T]` int32 positions that restart after each separator.
    public let positions: MLXArray
    /// `[T, T]` booleans: whether a token attends to another.
    public let attention: MLXArray

    /// The block-diagonal attention and restarting positions of
    /// `generate_masks_with_special_tokens_and_transfer_map`. A special token (`[CLS]`, `[SEP]`, `.`,
    /// `?`) closes a phrase; a special token at either end attends only to itself.
    public init(ids tokenIDs: [Int], maxLength: Int) {
        let ids = Array(tokenIDs.prefix(maxLength))
        let count = ids.count
        var allowed = [Bool](repeating: false, count: count * count)
        var positions = [Int32](repeating: 0, count: count)
        for index in 0 ..< count {
            allowed[index * count + index] = true
        }
        let special: Set<Int> = [101, 102, 1012, 1029]
        var previous = 0
        for column in 0 ..< count where special.contains(ids[column]) {
            if column != 0, column != count - 1 {
                for row in previous + 1 ... column {
                    for other in previous + 1 ... column {
                        allowed[row * count + other] = true
                    }
                    positions[row] = Int32(row - previous - 1)
                }
            } else {
                positions[column] = 0
            }
            previous = column
        }
        self.ids = MLXArray(ids.map(Int32.init))
        self.positions = MLXArray(positions)
        self.attention = MLXArray(allowed, [count, count])
    }

    /// The additive form of ``attention``: zero where allowed and the float32 minimum elsewhere.
    var additiveMask: MLXArray {
        which(attention, MLXArray(Float(0)), MLXArray(-Float.greatestFiniteMagnitude))
    }
}

/// One detection pass's outputs.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXGroundingDINOOutput {
    /// The last decoder layer's logits against each phrase token, `[Q, T]`.
    public let logits: MLXArray
    /// The last decoder layer's boxes as normalized center, width, and height, `[Q, 4]`.
    public let boxes: MLXArray
    /// The two-stage proposals' logits, `[S, T]`, which the training objective also reads.
    public let encoderLogits: MLXArray
    /// The two-stage proposals' boxes after the sigmoid, `[S, 4]`.
    public let encoderBoxes: MLXArray
    /// The selected proposals' logits, the query embeddings against the phrase before the encoder,
    /// `[Q, T]`, which transformers' current objective scores.
    public let proposalLogits: MLXArray
    /// The selected proposals' boxes, the decoder's starting reference, `[Q, 4]`.
    public let proposalBoxes: MLXArray

    public init(logits: MLXArray, boxes: MLXArray, encoderLogits: MLXArray, encoderBoxes: MLXArray,
                proposalLogits: MLXArray, proposalBoxes: MLXArray) {
        self.logits = logits
        self.boxes = boxes
        self.encoderLogits = encoderLogits
        self.encoderBoxes = encoderBoxes
        self.proposalLogits = proposalLogits
        self.proposalBoxes = proposalBoxes
    }
}

/// Grounding DINO in the transformers layout. One image per call; the phrase is unpadded.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXGroundingDINONet: Module {
    @ModuleInfo(key: "backbone") var backbone: NFKGDINOSwin
    @ModuleInfo(key: "text_backbone") var textBackbone: NFKGDINOBert
    @ModuleInfo(key: "text_projection") var textProjection: Linear
    @ModuleInfo(key: "input_proj_vision") var inputProjections: [NFKGDINOInputProjection]
    @ParameterInfo(key: "level_embed") var levelEmbed: MLXArray
    @ModuleInfo(key: "query_position_embeddings") var queryEmbeddings: Embedding
    @ModuleInfo(key: "encoder") var encoder: NFKGDINOEncoder
    @ModuleInfo(key: "decoder") var decoder: NFKGDINODecoder
    @ModuleInfo(key: "enc_output") var encoderOutput: Linear
    @ModuleInfo(key: "enc_output_norm") var encoderOutputNorm: LayerNorm
    @ModuleInfo(key: "encoder_output_bbox_embed") var encoderBoxHead: NFKGDINOMLP
    @ModuleInfo(key: "bbox_embed") var boxHead: NFKGDINOMLP

    public let configuration: NFKMLXGroundingDINOConfiguration

    /// A network of `configuration`'s geometry on initial values; a release's weights load through
    /// ``NFKMLXGroundingDINO/model(directoryURL:weightsURL:)``.
    public init(_ configuration: NFKMLXGroundingDINOConfiguration) {
        self.configuration = configuration
        let width = configuration.modelDimensions
        let stages = configuration.swinStageDimensions
        _backbone.wrappedValue = NFKGDINOSwin(configuration)
        _textBackbone.wrappedValue = NFKGDINOBert(configuration)
        _textProjection.wrappedValue = NFKTrainingLinear(configuration.textHidden, width)
        _inputProjections.wrappedValue = stages[1...].map { NFKGDINOInputProjection(inputs: $0, outputs: width, strided: false) }
            + [NFKGDINOInputProjection(inputs: stages[3], outputs: width, strided: true)]
        _levelEmbed.wrappedValue = MLXArray.zeros([configuration.featureLevels, width])
        _queryEmbeddings.wrappedValue = Embedding(embeddingCount: configuration.queries, dimensions: width)
        _encoder.wrappedValue = NFKGDINOEncoder(configuration)
        _decoder.wrappedValue = NFKGDINODecoder(configuration)
        _encoderOutput.wrappedValue = NFKTrainingLinear(width, width)
        _encoderOutputNorm.wrappedValue = NFKGDINOLayerNorm(dimensions: width)
        _encoderBoxHead.wrappedValue = NFKGDINOMLP(inputs: width, hidden: width, outputs: 4, count: 3)
        _boxHead.wrappedValue = NFKGDINOMLP(inputs: width, hidden: width, outputs: 4, count: 3)
    }

    /// The projected image levels with their positions. `pixels`: `[1, H, W, 3]`, normalized.
    public func imageFeatures(_ pixels: MLXArray, observe: ((String, MLXArray) -> Void)? = nil) -> NFKMLXGroundingDINOImageFeatures {
        let width = configuration.modelDimensions
        let stages = backbone(pixels, observe: observe)
        for (index, stage) in stages.enumerated() {
            observe?("backbone.stage\(index + 2)", stage)
        }
        var levels = zip(stages, inputProjections).map { $1($0) }
        levels.append(inputProjections[3](stages[2]))
        var sources = [MLXArray](), positions = [MLXArray](), shapes = [(Int, Int)]()
        for (index, level) in levels.enumerated() {
            let (h, w) = (level.dim(1), level.dim(2))
            observe?("proj.level\(index)", level)
            shapes.append((h, w))
            sources.append(level.reshaped([h * w, width]))
            let sine = NFKGDINOSine.image(height: h, width: w, features: width / 2,
                                          temperature: configuration.positionTemperature)
            positions.append(sine + levelEmbed[index])
        }
        return NFKMLXGroundingDINOImageFeatures(sources: concatenated(sources, axis: 0).expandedDimensions(axis: 0),
                                                positions: concatenated(positions, axis: 0).expandedDimensions(axis: 0),
                                                shapes: shapes)
    }

    /// The encoder's two-coordinate reference points, each pixel center over its level's size, `[S, 2]`.
    static func encoderReference(_ shapes: [(Int, Int)]) -> MLXArray {
        var values = [Float]()
        for (h, w) in shapes {
            for row in 0 ..< h {
                for column in 0 ..< w {
                    values.append((Float(column) + 0.5) / Float(w))
                    values.append((Float(row) + 0.5) / Float(h))
                }
            }
        }
        return MLXArray(values, [values.count / 2, 2])
    }

    /// The two-stage proposals, `[S, 4]` in logit space, and whether each lies inside `(0.01, 0.99)`.
    static func proposals(_ shapes: [(Int, Int)]) -> (logits: MLXArray, valid: MLXArray) {
        var values = [Float]()
        var valid = [Bool]()
        for (level, (h, w)) in shapes.enumerated() {
            let size = Float(0.05) * Float(1 << level)
            for row in 0 ..< h {
                for column in 0 ..< w {
                    let box = [(Float(column) + 0.5) / Float(w), (Float(row) + 0.5) / Float(h), size, size]
                    valid.append(box.allSatisfy { $0 > Float(0.01) && $0 < Float(0.99) })
                    values.append(contentsOf: box)
                }
            }
        }
        let boxes = MLXArray(values, [valid.count, 4])
        return (nfkGDINOLog(boxes / (1 - boxes)), MLXArray(valid))
    }

    /// The phrase features after BERT and the projection, `[1, T, C]`.
    public func textFeatures(_ text: NFKMLXGroundingDINOText, observe: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let hidden = textBackbone(ids: text.ids, positions: text.positions, mask: text.additiveMask, observe: observe)
        observe?("text.bert", hidden)
        return textProjection(hidden)
    }

    /// One detection pass of a phrase over an image's features. `ranking` replaces the two-stage
    /// selection of the proposals the decoder starts from, which a parity test sets to the reference's.
    public func detect(_ image: NFKMLXGroundingDINOImageFeatures, text: NFKMLXGroundingDINOText, ranking fixed: MLXArray? = nil,
                observe: ((String, MLXArray) -> Void)? = nil) -> NFKMLXGroundingDINOOutput {
        let width = configuration.modelDimensions
        let projectedText = textFeatures(text, observe: observe)
        observe?("text.projected", projectedText)
        var textHidden = projectedText
        let textMask = text.additiveMask
        let textPosition = NFKGDINOSine.embed(text.positions.asType(.float32).reshaped([-1, 1]), features: width,
                                              exchangeXY: false).expandedDimensions(axis: 0)
        let reference = Self.encoderReference(image.shapes)

        var vision = image.sources
        for (index, layer) in encoder.layers.enumerated() {
            let prefix = "encoder.layer\(index)"
            func inner(_ part: String) -> ((String, MLXArray) -> Void)? {
                observe.map { observe in { name, value in observe("\(prefix).\(part).\(name)", value) } }
            }
            (vision, textHidden) = layer.fusion(vision: vision, text: textHidden, observe: inner("fusion"))
            observe?("\(prefix).fusion.vision", vision)
            observe?("\(prefix).fusion.text", textHidden)
            textHidden = layer.textEnhancer(textHidden, mask: textMask, position: textPosition)
            observe?("\(prefix).enhancer.text", textHidden)
            vision = layer.deformable(vision, position: image.positions, reference: reference, shapes: image.shapes,
                                      observe: inner("deformable"))
            observe?("encoder.layer\(index).vision", vision)
            observe?("encoder.layer\(index).text", textHidden)
        }

        let (anchors, proposalValid) = Self.proposals(image.shapes)
        let keep = proposalValid.reshaped([-1, 1])
        let objectQuery = encoderOutputNorm(encoderOutput(which(keep, vision[0], MLXArray(Float(0)))))
        let encoderLogits = matmul(objectQuery, textHidden[0].transposed(1, 0))             // [S, T]
        let encoderCoordinates = which(keep, encoderBoxHead(objectQuery) + anchors, MLXArray(Float.infinity))
        observe?("two_stage.logits", encoderLogits)
        observe?("two_stage.coordinates", encoderCoordinates)
        let ranking = fixed ?? argSort(-encoderLogits.max(axis: -1))[0 ..< configuration.queries]
        observe?("two_stage.topk", ranking)
        var referenceBoxes = nfkGDINOSigmoid(stopGradient(encoderCoordinates[ranking]))              // [Q, 4]
        let initialReference = referenceBoxes

        var hidden = queryEmbeddings.weight.expandedDimensions(axis: 0)
        var lastReference = initialReference
        for (index, layer) in decoder.layers.enumerated() {
            let position = decoder.referenceHead(NFKGDINOSine.embed(referenceBoxes, features: width / 2, exchangeXY: true))
            observe?("decoder.reference\(index)", referenceBoxes)
            observe?("decoder.position\(index)", position)
            hidden = layer(hidden, position: position.expandedDimensions(axis: 0), reference: referenceBoxes,
                           memory: vision, shapes: image.shapes, text: textHidden)
            observe?("decoder.layer\(index)", hidden)
            lastReference = referenceBoxes
            let delta = boxHead(hidden[0])
            observe?("decoder.delta\(index)", delta)
            referenceBoxes = stopGradient(nfkGDINOSigmoid(delta + nfkGDINOLogit(referenceBoxes)))
        }
        let final = decoder.norm(hidden[0])
        let logits = matmul(final, textHidden[0].transposed(1, 0))
        let boxes = nfkGDINOSigmoid(boxHead(final) + nfkGDINOLogit(lastReference))
        let proposalLogits = matmul(queryEmbeddings.weight, projectedText[0].transposed(1, 0))
        return NFKMLXGroundingDINOOutput(logits: logits, boxes: boxes, encoderLogits: encoderLogits,
                                         encoderBoxes: nfkGDINOSigmoid(encoderCoordinates), proposalLogits: proposalLogits,
                                         proposalBoxes: initialReference)
    }
}

// MARK: - Checkpoint reader

extension NFKMLXGroundingDINONet {

    /// The module path a transformers checkpoint key loads into, or nil for a key the port does not read
    /// (the constant relative-position index, and the decoder's tied copies of the box head).
    static func modulePath(_ key: String) -> String? {
        if key.hasSuffix("relative_position_index") {
            return nil
        }
        for tied in ["bbox_embed.", "model.decoder.bbox_embed."] where key.hasPrefix(tied) {
            let rest = key.dropFirst(tied.count)
            guard rest.hasPrefix("0.") else { return nil }
            return "bbox_embed." + rest.dropFirst(2)
        }
        guard key.hasPrefix("model.") else { return nil }
        var path = String(key.dropFirst("model.".count))
        if path.hasPrefix("backbone.conv_encoder.model.") {
            path = "backbone." + path.dropFirst("backbone.conv_encoder.model.".count)
        }
        if path.hasPrefix("input_proj_vision.") {
            let parts = path.split(separator: ".")
            guard parts.count == 4 else { return nil }
            return "input_proj_vision.\(parts[1]).\(parts[2] == "0" ? "conv" : "norm").\(parts[3])"
        }
        return path
    }

    /// Reads a transformers `model.safetensors`, or a file `NFKMLXWeights.save` wrote, into the network.
    func load(weightsURL: URL) throws {
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: weightsURL)
        guard checkpoint.needsConvTranspose else {
            try NFKMLXWeights.apply(checkpoint.arrays.map { ($0.key, $0.value) }, to: self)
            return
        }
        let mapped = checkpoint.arrays.compactMap { key, value -> (String, MLXArray)? in
            guard let path = Self.modulePath(key) else { return nil }
            return (path, checkpoint.needsConvTranspose && value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(mapped, to: self)
    }
}
