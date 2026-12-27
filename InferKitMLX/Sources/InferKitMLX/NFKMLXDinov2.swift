//
//  NFKMLXDinov2.swift
//  InferKitMLX
//
//  DINOv2 in the Hugging Face `Dinov2Model` layout, with its weights read under the names the release
//  stores: a strided patch convolution, a class token, optional register tokens, a learned position table
//  resampled bicubically to the input's patch grid, pre-norm blocks with layer scales, and a final affine
//  norm. `last_hidden_state` is the output. TripoSG and TripoSG-scribble condition on it at 224 pixels.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN

/// The geometry of a Hugging Face DINOv2 release (`config.json` of a `Dinov2Model`). Introduced in
/// InferKit 0.4.0.
public struct NFKMLXDinov2Configuration: Sendable, Equatable {
    public var width = 1024
    public var depth = 24
    public var heads = 16
    public var mlpRatio = 4
    public var patchSize = 14
    /// The image side the position table was trained at; its grid is `imageSize / patchSize` (37 for 518).
    public var imageSize = 518
    /// The register tokens inserted after the class token; 0 for `Dinov2Model`.
    public var registerTokens = 0
    public var layerNormEps: Float = 1e-6
    /// The channels a pixel carries into the patch embedding: 3, or 7 for MIDI-3D's object, scene, and mask.
    public var channels = 3

    public init() {}

    /// facebook/dinov2-large, the encoder both TripoSG releases ship.
    public static let large = NFKMLXDinov2Configuration()

    /// The patch grid side the position table holds.
    public var positionGrid: Int { imageSize / patchSize }

    /// The geometry a `Dinov2Model` `config.json` states.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a release whose blocks the port does not
    ///   compute: a SwiGLU feed-forward, an activation other than exact GELU, a layer scale other than the
    ///   learned one, an attention without biases, or another model type.
    public init(fromHuggingFace url: URL) throws {
        guard let data = try? Data(contentsOf: url),
              let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.weightsMismatch("\(url.lastPathComponent) is missing or not a JSON object")
        }
        let type = json["model_type"] as? String ?? "dinov2"
        guard type == "dinov2" || type == "dinov2_with_registers" else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) describes \(type), not DINOv2")
        }
        guard !(json["use_swiglu_ffn"] as? Bool ?? false), json["hidden_act"] as? String ?? "gelu" == "gelu",
              json["qkv_bias"] as? Bool ?? true, (json["layerscale_value"] as? NSNumber) != nil,
              json["num_channels"] as? Int ?? 3 >= 1, json["apply_layernorm"] as? Bool ?? true else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(url.lastPathComponent) sets a SwiGLU feed-forward, an activation, a layer scale, an attention bias, "
                + "no input channels, or a final norm the port does not read")
        }
        self.init()
        width = json["hidden_size"] as? Int ?? width
        depth = json["num_hidden_layers"] as? Int ?? depth
        heads = json["num_attention_heads"] as? Int ?? heads
        mlpRatio = json["mlp_ratio"] as? Int ?? mlpRatio
        patchSize = json["patch_size"] as? Int ?? patchSize
        imageSize = json["image_size"] as? Int ?? imageSize
        registerTokens = json["num_register_tokens"] as? Int ?? 0
        layerNormEps = (json["layer_norm_eps"] as? NSNumber)?.floatValue ?? layerNormEps
        channels = json["num_channels"] as? Int ?? channels
        guard width % heads == 0, imageSize % patchSize == 0 else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) states a width or grid the heads or patches do not divide")
        }
    }
}

final class NFKDinov2PatchEmbeddings: Module {
    @ModuleInfo(key: "projection") var projection: Conv2d

    init(_ configuration: NFKMLXDinov2Configuration) {
        _projection.wrappedValue = Conv2d(inputChannels: configuration.channels, outputChannels: configuration.width,
                                          kernelSize: .init(configuration.patchSize), stride: .init(configuration.patchSize))
    }
}

final class NFKDinov2Embeddings: Module {
    @ParameterInfo(key: "cls_token") var classToken: MLXArray
    @ParameterInfo(key: "mask_token") var maskToken: MLXArray
    @ParameterInfo(key: "register_tokens") var registers: MLXArray?
    @ParameterInfo(key: "position_embeddings") var positions: MLXArray
    @ModuleInfo(key: "patch_embeddings") var patchEmbeddings: NFKDinov2PatchEmbeddings

    init(_ configuration: NFKMLXDinov2Configuration) {
        let width = configuration.width
        _classToken.wrappedValue = MLXArray.zeros([1, 1, width])
        _maskToken.wrappedValue = MLXArray.zeros([1, width])
        _registers.wrappedValue = configuration.registerTokens > 0 ? MLXArray.zeros([1, configuration.registerTokens, width]) : nil
        let grid = configuration.positionGrid
        _positions.wrappedValue = MLXArray.zeros([1, grid * grid + 1, width])
        _patchEmbeddings.wrappedValue = NFKDinov2PatchEmbeddings(configuration)
    }
}

final class NFKDinov2SelfAttention: Module {
    @ModuleInfo(key: "query") var query: Linear
    @ModuleInfo(key: "key") var key: Linear
    @ModuleInfo(key: "value") var value: Linear

    init(width: Int) {
        _query.wrappedValue = NFKTrainingLinear(width, width)
        _key.wrappedValue = NFKTrainingLinear(width, width)
        _value.wrappedValue = NFKTrainingLinear(width, width)
    }
}

final class NFKDinov2SelfOutput: Module {
    @ModuleInfo(key: "dense") var dense: Linear

    init(width: Int) {
        _dense.wrappedValue = NFKTrainingLinear(width, width)
    }
}

final class NFKDinov2Attention: Module {
    @ModuleInfo(key: "attention") var attention: NFKDinov2SelfAttention
    @ModuleInfo(key: "output") var output: NFKDinov2SelfOutput
    let heads: Int

    init(width: Int, heads: Int) {
        self.heads = heads
        _attention.wrappedValue = NFKDinov2SelfAttention(width: width)
        _output.wrappedValue = NFKDinov2SelfOutput(width: width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, length, width) = (x.dim(0), x.dim(1), x.dim(2))
        let headWidth = width / heads
        func split(_ y: MLXArray) -> MLXArray { y.reshaped([batch, length, heads, headWidth]).transposed(0, 2, 1, 3) }
        let (queries, keys, values) = (split(attention.query(x)), split(attention.key(x)), split(attention.value(x)))
        let scale = 1 / Float(headWidth).squareRoot()
        let attended = NFKReferenceRounding.isReduced(x)
            ? NFKMLXAttention.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: nil)
            : NFKReferenceRounding.float32FlashAttention(queries: queries, keys: keys, values: values, scale: scale, mask: nil)
        return output.dense(attended.transposed(0, 2, 1, 3).reshaped([batch, length, width]))
    }
}

final class NFKDinov2LayerScale: Module {
    @ParameterInfo(key: "lambda1") var lambda: MLXArray

    init(width: Int) {
        _lambda.wrappedValue = MLXArray.ones([width])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { x * lambda }
}

final class NFKDinov2MLP: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(width: Int, hidden: Int) {
        _fc1.wrappedValue = NFKTrainingLinear(width, hidden)
        _fc2.wrappedValue = NFKTrainingLinear(hidden, width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(NFKReferenceRounding.gelu(fc1(x))) }
}

/// MLXNN's `LayerNorm` as DINOv2 takes it: a half-precision input as ``NFKLayerNorm`` takes it, and a float32 one
/// in the arithmetic ``NFKMLXHalfPrecision/arithmetic`` selects (``NFKReferenceRounding/layerNorm(_:weight:bias:eps:moments:)``).
final class NFKDinov2LayerNorm: LayerNorm {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard NFKReferenceRounding.isReduced(x) || NFKMLXHalfPrecision.arithmetic == .reference else {
            return super.callAsFunction(x)
        }
        return NFKReferenceRounding.layerNorm(x, weight: weight, bias: bias, eps: eps, moments: .fused)
    }
}

final class NFKDinov2Layer: Module {
    @ModuleInfo(key: "norm1") var norm1: NFKDinov2LayerNorm
    @ModuleInfo(key: "attention") var attention: NFKDinov2Attention
    @ModuleInfo(key: "layer_scale1") var scale1: NFKDinov2LayerScale
    @ModuleInfo(key: "norm2") var norm2: NFKDinov2LayerNorm
    @ModuleInfo(key: "mlp") var mlp: NFKDinov2MLP
    @ModuleInfo(key: "layer_scale2") var scale2: NFKDinov2LayerScale

    init(_ configuration: NFKMLXDinov2Configuration) {
        let width = configuration.width
        _norm1.wrappedValue = NFKDinov2LayerNorm(dimensions: width, eps: configuration.layerNormEps)
        _attention.wrappedValue = NFKDinov2Attention(width: width, heads: configuration.heads)
        _scale1.wrappedValue = NFKDinov2LayerScale(width: width)
        _norm2.wrappedValue = NFKDinov2LayerNorm(dimensions: width, eps: configuration.layerNormEps)
        _mlp.wrappedValue = NFKDinov2MLP(width: width, hidden: width * configuration.mlpRatio)
        _scale2.wrappedValue = NFKDinov2LayerScale(width: width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x = x + scale1(attention(norm1(x)))
        return x + scale2(mlp(norm2(x)))
    }
}

final class NFKDinov2Encoder: Module {
    @ModuleInfo(key: "layer") var layers: [NFKDinov2Layer]

    init(_ configuration: NFKMLXDinov2Configuration) {
        _layers.wrappedValue = (0 ..< configuration.depth).map { _ in NFKDinov2Layer(configuration) }
    }
}

/// What one DINOv2 pass produces beside its output, for a caller comparing seams.
struct NFKDinov2Trace {
    /// The resampled position table `[1, 1 + h·w, width]`.
    var positions: MLXArray?
    /// The tokens after the embeddings, before the first layer.
    var embeddings: MLXArray?
    /// The tokens after each layer the trace asked for.
    var layers = [Int: MLXArray]()
}

/// The position tables a model resampled, by patch grid.
final class NFKDinov2PositionCache: @unchecked Sendable {
    private let lock = NSLock()
    private var tables = [[Int]: MLXArray]()

    func table(rows: Int, columns: Int, make: () -> MLXArray) -> MLXArray {
        lock.withLock {
            if let cached = tables[[rows, columns]] {
                return cached
            }
            let table = make()
            eval(table)
            tables[[rows, columns]] = table
            return table
        }
    }
}

/// DINOv2 in the Hugging Face `Dinov2Model` layout, its parameters named as the release stores them. Build
/// one with ``NFKMLXDinov2/model(directoryURL:configuration:dtype:)``. Introduced in InferKit 0.4.0.
///
/// @discussion The position table holds the grid the release trained at (37² at 518 pixels). An input of
/// another patch grid resamples the table's patch part to that grid with PyTorch's bicubic kernel
/// (a = −0.75, half-pixel centers, the border clamped, no antialiasing) in float32, as `transformers`
/// interpolates it, and casts the result to the table's element type. The resampled table is computed once
/// per grid and reused.
public final class NFKMLXDinov2Model: Module {
    @ModuleInfo(key: "embeddings") var embeddings: NFKDinov2Embeddings
    @ModuleInfo(key: "encoder") var encoder: NFKDinov2Encoder
    @ModuleInfo(key: "layernorm") var layerNorm: NFKDinov2LayerNorm

    public let configuration: NFKMLXDinov2Configuration
    private let resampled = NFKDinov2PositionCache()

    public init(_ configuration: NFKMLXDinov2Configuration) {
        self.configuration = configuration
        _embeddings.wrappedValue = NFKDinov2Embeddings(configuration)
        _encoder.wrappedValue = NFKDinov2Encoder(configuration)
        _layerNorm.wrappedValue = NFKDinov2LayerNorm(dimensions: configuration.width, eps: configuration.layerNormEps)
    }

    /// `last_hidden_state` `[N, 1 + registers + h·w, width]` (class, registers, patches) for normalized
    /// pixels `[N, H, W, 3]`, channels last, whose sides the patch size divides.
    public func callAsFunction(_ pixels: MLXArray) -> MLXArray {
        forward(pixels, tracing: []).output
    }

    /// The position table for a `rows × columns` patch grid: the stored table where the grid is the trained
    /// square, else its patch part resampled bicubically in torch's float32 arithmetic (`NFKMLXBicubic.torchResize`).
    func positions(rows: Int, columns: Int) -> MLXArray {
        let grid = configuration.positionGrid
        let table = embeddings.positions
        if rows == grid && columns == grid {
            return table
        }
        let width = configuration.width
        return resampled.table(rows: rows, columns: columns) {
            let patches = table[0, 1...].asType(.float32).asArray(Float.self)
            let values = NFKMLXBicubic.torchResize(patches, rows: grid, columns: grid, channels: width,
                                                   height: rows, width: columns)
            let resized = MLXArray(values, [1, rows * columns, width])
            return concatenated([table[0..., 0 ..< 1], resized.asType(table.dtype)], axis: 1)
        }
    }

    /// The output and the seams of one pass, with the tokens after each layer in `traced`.
    func forward(_ pixels: MLXArray, tracing traced: Set<Int>) -> (output: MLXArray, trace: NFKDinov2Trace) {
        var trace = NFKDinov2Trace()
        let batch = pixels.dim(0), width = configuration.width
        let rows = pixels.dim(1) / configuration.patchSize, columns = pixels.dim(2) / configuration.patchSize
        let dtype = embeddings.positions.dtype
        let patches = embeddings.patchEmbeddings.projection(pixels.asType(dtype)).reshaped([batch, rows * columns, width])
        let table = positions(rows: rows, columns: columns)
        trace.positions = table
        var x = concatenated([broadcast(embeddings.classToken, to: [batch, 1, width]), patches], axis: 1) + table
        if let registers = embeddings.registers {
            x = concatenated([x[0..., 0 ..< 1], broadcast(registers, to: [batch, registers.dim(1), width]), x[0..., 1...]], axis: 1)
        }
        trace.embeddings = x
        for (index, layer) in encoder.layers.enumerated() {
            x = layer(x)
            if traced.contains(index) {
                trace.layers[index] = x
            }
        }
        return (layerNorm(x), trace)
    }
}

/// Building DINOv2 and reading a Hugging Face release into it. Introduced in InferKit 0.4.0.
public enum NFKMLXDinov2 {

    /// The model with the release at `directoryURL` (a directory holding `model.safetensors`, or the file
    /// itself) loaded, its floating tensors held at `dtype`: float32 widens a half-precision release
    /// exactly, and a 16-bit type converts each tensor as it is read. A nil directory builds random
    /// weights.
    public static func model(directoryURL: URL?, configuration: NFKMLXDinov2Configuration = .large,
                             dtype: DType = .float32) throws -> NFKMLXDinov2Model {
        let model = NFKMLXDinov2Model(configuration)
        if let directoryURL {
            try loadWeights(into: model, from: directoryURL, dtype: dtype)
        }
        model.train(false)
        return model
    }

    /// Reads the release at `url` into `model` with full coverage, moving the patch convolution channels
    /// last. Weights ``NFKMLXWeights/save(_:extraArrays:to:)`` wrote load as stored.
    static func loadWeights(into model: NFKMLXDinov2Model, from url: URL, dtype: DType) throws {
        let transposes = try NFKMLXReleaseWeights.needsConvTranspose(inDirectory: url)
        let transform: (String, MLXArray) -> (String, MLXArray)? = { key, value in
            let shaped = transposes && value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            return (key, dtype == .float32 || !shaped.dtype.isFloatingPoint ? shaped : shaped.asType(dtype))
        }
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: url, precision: dtype == .float32 ? .float32 : .checkpoint,
                                                                 transform: transform)
        try NFKMLXWeights.apply(arrays, to: model, verifyShapes: true)
    }
}
