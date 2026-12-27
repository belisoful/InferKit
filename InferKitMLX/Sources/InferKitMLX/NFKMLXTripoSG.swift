//
//  NFKMLXTripoSG.swift
//  InferKitMLX
//
//  TripoSG (VAST-AI, MIT weights): image to 3D through a rectified flow over a set of 2048 latent tokens.
//  A DINOv2 condition steers a 21-block transformer with long skips and a timestep token; a point-query
//  autoencoder decodes the latent set into an occupancy field queried at any point. This file holds the
//  configuration, the release reader, the transformer, the autoencoder, farthest-point sampling, and the
//  rectified-flow sampler. TripoSG-scribble adds a CLIP text condition in parallel with the image one.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN

// MARK: - Configuration

/// The geometry of a TripoSG release: its transformer, its autoencoder, and its latent set. Introduced in
/// InferKit 0.4.0.
public struct NFKMLXTripoSGConfiguration: Sendable, Equatable {
    /// The transformer's width, heads, and depth.
    public var width = 2048
    public var heads = 16
    public var layers = 21
    /// The channels of one latent token.
    public var latentChannels = 64
    /// The width of the condition the first cross-attention reads: DINOv2's 1024 for the image release,
    /// CLIP's 768 for scribble.
    public var conditionWidth = 1024
    /// The width of the condition the second, parallel cross-attention reads (DINOv2's 1024 for scribble);
    /// nil for a release with one cross-attention.
    public var secondConditionWidth: Int?
    /// The autoencoder's coordinate frequencies (1, 2, …, 2^(frequencies − 1)), heads, widths, and depths.
    public var frequencies = 8
    public var autoencoderHeads = 8
    public var encoderWidth = 512
    public var encoderLayers = 8
    public var decoderWidth = 1024
    public var decoderLayers = 16
    /// The channels an encoded point carries beside its coordinates: its normal.
    public var pointFeatureChannels = 3
    /// The latent tokens a run samples: 2048 for the image release, 512 for scribble.
    public var tokens = 2048
    /// The blocks whose self-attention spans every object of a scene: each object's queries read the keys
    /// and values of all the scene's objects (MIDI-3D's blocks 8 to 12). Empty for TripoSG's releases.
    public var multiInstanceBlocks: [Int] = []

    public init() {}

    /// VAST-AI/TripoSG.
    public static let base = NFKMLXTripoSGConfiguration()

    /// VAST-AI/TripoSG-scribble: a CLIP text condition in the first cross-attention, the image in the second,
    /// and 512 latent tokens.
    public static let scribble: NFKMLXTripoSGConfiguration = {
        var configuration = NFKMLXTripoSGConfiguration()
        configuration.conditionWidth = 768
        configuration.secondConditionWidth = 1024
        configuration.tokens = 512
        return configuration
    }()

    /// The channels of a point's frequency embedding: the coordinates, then their sines and cosines.
    public var embeddingWidth: Int { 3 * (1 + 2 * frequencies) }
}

/// The TripoSG releases. Introduced in InferKit 0.4.0.
@objc(NFKMLXTripoSGVariant)
public enum NFKMLXTripoSGVariant: Int, Sendable, CaseIterable {
    /// VAST-AI/TripoSG: an image in.
    case base
    /// VAST-AI/TripoSG-scribble: a scribble image and a prompt in.
    case scribble
}

// MARK: - Release

/// A TripoSG release directory's `model_index.json` and component configurations, checked against what
/// the port reads. A field the port does not know is refused, so a release that changes the networks fails
/// at the read rather than computing something else.
struct NFKMLXTripoSGRelease {
    let directoryURL: URL
    let variant: NFKMLXTripoSGVariant
    let configuration: NFKMLXTripoSGConfiguration
    let dinov2: NFKMLXDinov2Configuration
    let textEncoder: NFKMLXSDTextEncoderConfiguration?
    let sampling: NFKMLXTripoSGSampling

    static let commonComponents: [String: String] = [
        "feature_extractor_dinov2": "BitImageProcessor", "image_encoder_dinov2": "Dinov2Model",
        "scheduler": "RectifiedFlowScheduler", "transformer": "TripoSGDiTModel", "vae": "TripoSGVAEModel",
    ]
    static let scribbleComponents: [String: String] = ["text_encoder": "CLIPTextModelWithProjection", "tokenizer": "CLIPTokenizer"]
    static let bookkeeping: Set<String> = ["_class_name", "_diffusers_version", "_name_or_path"]

    init(directoryURL: URL) throws {
        self.directoryURL = directoryURL
        let index = try Self.json(directoryURL.appendingPathComponent("model_index.json"))
        let variant: NFKMLXTripoSGVariant
        switch index["_class_name"] as? String {
        case "TripoSGPipeline": variant = .base
        case "TripoSGScribblePipeline": variant = .scribble
        case let other: throw NFKMLXError.unsupportedConfiguration("model_index.json names \(other ?? "no pipeline"), not a TripoSG pipeline")
        }
        self.variant = variant
        let expected = variant == .base ? Self.commonComponents : Self.commonComponents.merging(Self.scribbleComponents) { $1 }
        try Self.refuseUnknown(index, known: Self.bookkeeping.union(expected.keys), file: "model_index.json")
        for (component, className) in expected {
            guard let entry = index[component] as? [Any], entry.count == 2, entry[1] as? String == className else {
                throw NFKMLXError.unsupportedConfiguration("model_index.json does not name \(component) as \(className)")
            }
        }

        var configuration = variant == .base ? NFKMLXTripoSGConfiguration.base : NFKMLXTripoSGConfiguration.scribble
        let transformer = try Self.json(directoryURL.appendingPathComponent("transformer/config.json"))
        try Self.refuseUnknown(transformer, known: Self.bookkeeping.union(["in_channels", "num_attention_heads", "width", "num_layers",
                                                                            "cross_attention_dim", "use_cross_attention_2",
                                                                            "cross_attention_2_dim"]),
                               file: "transformer/config.json")
        guard transformer["_class_name"] as? String == "TripoSGDiTModel" else {
            throw NFKMLXError.unsupportedConfiguration("transformer/config.json is not a TripoSGDiTModel")
        }
        configuration.width = transformer["width"] as? Int ?? 2048
        configuration.heads = transformer["num_attention_heads"] as? Int ?? 16
        configuration.layers = transformer["num_layers"] as? Int ?? 21
        configuration.latentChannels = transformer["in_channels"] as? Int ?? 64
        configuration.conditionWidth = transformer["cross_attention_dim"] as? Int ?? 1024
        let second = transformer["use_cross_attention_2"] as? Bool ?? false
        configuration.secondConditionWidth = second ? transformer["cross_attention_2_dim"] as? Int : nil
        guard configuration.width % configuration.heads == 0, !second || configuration.secondConditionWidth != nil,
              second == (variant == .scribble) else {
            throw NFKMLXError.unsupportedConfiguration(
                "transformer/config.json states a width its heads do not divide, or a second cross-attention the pipeline does not feed")
        }

        let vae = try Self.json(directoryURL.appendingPathComponent("vae/config.json"))
        try Self.refuseUnknown(vae, known: Self.bookkeeping.union(["embed_frequency", "embed_include_pi", "embedding_type", "in_channels",
                                                                    "latent_channels", "num_attention_heads", "num_layers_decoder",
                                                                    "num_layers_encoder", "width_decoder", "width_encoder"]),
                               file: "vae/config.json")
        guard ["Tripo2VAEModel", "TripoSGVAEModel"].contains(vae["_class_name"] as? String ?? ""),
              vae["embedding_type"] as? String ?? "frequency" == "frequency", !(vae["embed_include_pi"] as? Bool ?? false),
              vae["in_channels"] as? Int ?? 3 == 3, vae["latent_channels"] as? Int ?? 64 == configuration.latentChannels else {
            throw NFKMLXError.unsupportedConfiguration(
                "vae/config.json is not a TripoSG autoencoder with a frequency embedding without π over 3 coordinates into the transformer's latent channels")
        }
        configuration.frequencies = vae["embed_frequency"] as? Int ?? 8
        configuration.autoencoderHeads = vae["num_attention_heads"] as? Int ?? 8
        configuration.encoderWidth = vae["width_encoder"] as? Int ?? 512
        configuration.decoderWidth = vae["width_decoder"] as? Int ?? 1024
        configuration.encoderLayers = vae["num_layers_encoder"] as? Int ?? 8
        configuration.decoderLayers = vae["num_layers_decoder"] as? Int ?? 16

        let scheduler = try Self.json(directoryURL.appendingPathComponent("scheduler/scheduler_config.json"))
        try Self.refuseUnknown(scheduler, known: Self.bookkeeping.union(["num_train_timesteps", "shift", "use_dynamic_shifting"]),
                               file: "scheduler/scheduler_config.json")
        guard scheduler["_class_name"] as? String == "RectifiedFlowScheduler", !(scheduler["use_dynamic_shifting"] as? Bool ?? false) else {
            throw NFKMLXError.unsupportedConfiguration("scheduler/scheduler_config.json is not a RectifiedFlowScheduler at a static shift")
        }
        var sampling = variant == .base ? NFKMLXTripoSGSampling.base : NFKMLXTripoSGSampling.scribble
        sampling.shift = (scheduler["shift"] as? NSNumber)?.doubleValue ?? 1
        sampling.trainTimesteps = scheduler["num_train_timesteps"] as? Int ?? 1000
        self.sampling = sampling

        try Self.verifyProcessor(directoryURL.appendingPathComponent("feature_extractor_dinov2/preprocessor_config.json"))
        let dinov2 = try NFKMLXDinov2Configuration(fromHuggingFace: directoryURL.appendingPathComponent("image_encoder_dinov2/config.json"))
        guard dinov2.registerTokens == 0, dinov2.width == configuration.secondConditionWidth ?? configuration.conditionWidth else {
            throw NFKMLXError.unsupportedConfiguration("the DINOv2 encoder carries registers or a width the transformer's image condition does not read")
        }
        self.dinov2 = dinov2
        if variant == .scribble {
            let text = try NFKMLXSDTextEncoder.configuration(fromHuggingFace: directoryURL.appendingPathComponent("text_encoder/config.json"),
                                                             output: .lastHiddenState)
            guard text.width == configuration.conditionWidth else {
                throw NFKMLXError.unsupportedConfiguration("the text encoder's width is not the transformer's text condition width")
            }
            textEncoder = text
        } else {
            textEncoder = nil
        }
        self.configuration = configuration
    }

    /// A component's directory.
    func component(_ name: String) -> URL { directoryURL.appendingPathComponent(name) }

    /// The processor the pipeline names: the shortest edge to 256 with bicubic resampling, a 224 center
    /// crop, 1/255 rescaling, and ImageNet's normalization. Any other setting is refused.
    static func verifyProcessor(_ url: URL) throws {
        let json = try Self.json(url)
        let size = json["size"] as? [String: Any], crop = json["crop_size"] as? [String: Any]
        let mean = (json["image_mean"] as? [NSNumber])?.map(\.doubleValue), deviation = (json["image_std"] as? [NSNumber])?.map(\.doubleValue)
        guard size?.keys.sorted() == ["shortest_edge"], size?["shortest_edge"] as? Int == 256,
              crop?["height"] as? Int == 224, crop?["width"] as? Int == 224, json["resample"] as? Int == 3,
              json["do_resize"] as? Bool ?? true, json["do_center_crop"] as? Bool ?? true, json["do_rescale"] as? Bool ?? true,
              json["do_normalize"] as? Bool ?? true, json["do_convert_rgb"] as? Bool ?? true,
              abs(((json["rescale_factor"] as? NSNumber)?.doubleValue ?? 0) - 1.0 / 255) < 1e-12,
              mean == [0.485, 0.456, 0.406], deviation == [0.229, 0.224, 0.225],
              json["image_processor_type"] as? String ?? "BitImageProcessor" == "BitImageProcessor" else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(url.lastPathComponent) is not the 256-shortest-edge bicubic, 224-crop ImageNet processor the port reproduces")
        }
    }

    static func refuseUnknown(_ json: [String: Any], known: Set<String>, file: String) throws {
        let unknown = json.keys.filter { !known.contains($0) }.sorted()
        guard unknown.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration("\(file) sets \(unknown.joined(separator: ", ")), which the port does not read")
        }
    }

    static func json(_ url: URL) throws -> [String: Any] {
        guard let data = try? Data(contentsOf: url), let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.weightsMismatch("\(url.lastPathComponent) is missing or not a JSON object")
        }
        return object
    }
}

// MARK: - Shared layers

/// A LayerNorm computed in float32 and rounded once to the input's type, as the release's `FP32LayerNorm`.
final class NFKTripoSGWideLayerNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray
    let eps: Float

    init(dimensions: Int, eps: Float = 1e-5) {
        self.eps = eps
        _weight.wrappedValue = MLXArray.ones([dimensions])
        _bias.wrappedValue = MLXArray.zeros([dimensions])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.layerNorm(x.asType(.float32), weight: weight.asType(.float32), bias: bias.asType(.float32), eps: eps).asType(x.dtype)
    }
}

/// Per-head RMS normalization of queries or keys with a learned gain: the mean square taken in float32,
/// the normalized vector rounded to the gain's type, then scaled.
final class NFKTripoSGHeadNorm: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    let eps: Float

    init(width: Int, eps: Float = 1e-6) {
        self.eps = eps
        _weight.wrappedValue = MLXArray.ones([width])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let wide = x.asType(.float32)
        let normalized = wide * rsqrt(mean(wide * wide, axis: -1, keepDims: true) + eps)
        return normalized.asType(weight.dtype) * weight
    }
}

/// The feed-forward `net`: `net.0` the projection the exact GELU follows, `net.2` the output linear (`net.1`
/// a dropout).
final class NFKTripoSGFeedForward: Module {
    @ModuleInfo(key: "net") var net: [Module]

    init(width: Int, hidden: Int) {
        _net.wrappedValue = [NFKSD3GELUProj(width, hidden), NFKSD3Marker(), NFKTrainingLinear(hidden, width)]
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let projection = net[0] as? NFKSD3GELUProj, let output = net[2] as? Linear else {
            preconditionFailure("the feed-forward holds a projection and an output linear")
        }
        return output(NFKReferenceRounding.gelu(projection(x)))
    }
}

/// Multi-head attention as the release's processor computes it, with its head-interleaved layout.
///
/// @discussion The queries, keys, and values are separate projections without bias, named as stored. In
/// self-attention the three outputs are concatenated on channels and the concatenation is cut into one span
/// of `3 · headWidth` channels per head; each head's query, key, and value are the thirds of its span. Head
/// 0 thus reads all three from the query projection's first channels. In cross-attention the queries split
/// into heads plainly, and the key and value outputs are concatenated and cut into one span of
/// `2 · headWidth` per head, halved into key and value. The transformer normalizes each head's queries and
/// keys (RMS with a learned gain); the autoencoder normalizes the context of a cross-attention with a
/// LayerNorm before projecting it. The scale is 1/√headWidth; there is no mask and no positional encoding.
final class NFKTripoSGAttention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]
    @ModuleInfo(key: "norm_q") var normQ: NFKTripoSGHeadNorm?
    @ModuleInfo(key: "norm_k") var normK: NFKTripoSGHeadNorm?
    @ModuleInfo(key: "norm_cross") var normCross: NFKLayerNorm?

    let heads: Int
    let headWidth: Int
    let isCross: Bool

    /// - Parameters:
    ///   - contextWidth: the width a cross-attention's context arrives at; nil for self-attention.
    ///   - headNorm: whether each head's queries and keys are RMS-normalized.
    ///   - contextNorm: whether a cross-attention's context is LayerNorm-normalized first.
    init(width: Int, heads: Int, contextWidth: Int?, headNorm: Bool, contextNorm: Bool = false) {
        self.heads = heads
        headWidth = width / heads
        isCross = contextWidth != nil
        let context = contextWidth ?? width
        _toQ.wrappedValue = NFKTrainingLinear(width, width, bias: false)
        _toK.wrappedValue = NFKTrainingLinear(context, width, bias: false)
        _toV.wrappedValue = NFKTrainingLinear(context, width, bias: false)
        _toOut.wrappedValue = [NFKTrainingLinear(width, width)]
        _normQ.wrappedValue = headNorm ? NFKTripoSGHeadNorm(width: width / heads) : nil
        _normK.wrappedValue = headNorm ? NFKTripoSGHeadNorm(width: width / heads) : nil
        _normCross.wrappedValue = contextNorm ? NFKLayerNorm(dimensions: context, eps: 1e-5) : nil
    }

    /// The query, key, and value heads `[B, L, H, D]` of self-attention's three projections `[B, L, H · D]`:
    /// their concatenation cut into one span per head.
    static func interleavedSelfHeads(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, heads: Int)
        -> (MLXArray, MLXArray, MLXArray) {
        let (batch, length, width) = (q.dim(0), q.dim(1), q.dim(2))
        let d = width / heads
        let spans = concatenated([q, k, v], axis: -1).reshaped([batch, length, heads, 3 * d])
        return (spans[.ellipsis, 0 ..< d], spans[.ellipsis, d ..< 2 * d], spans[.ellipsis, (2 * d)...])
    }

    /// The key and value heads `[B, M, H, D]` of cross-attention's two projections `[B, M, H · D]`.
    static func interleavedContextHeads(_ k: MLXArray, _ v: MLXArray, heads: Int) -> (MLXArray, MLXArray) {
        let (batch, length, width) = (k.dim(0), k.dim(1), k.dim(2))
        let d = width / heads
        let spans = concatenated([k, v], axis: -1).reshaped([batch, length, heads, 2 * d])
        return (spans[.ellipsis, 0 ..< d], spans[.ellipsis, d...])
    }

    /// The normalized key and value heads `[B, H, M, D]` a cross-attention reads from `context`, which a
    /// caller that queries one context many times computes once.
    func contextKeysValues(_ context: MLXArray) -> (keys: MLXArray, values: MLXArray) {
        let source = normCross.map { $0(context) } ?? context
        var (keys, values) = Self.interleavedContextHeads(toK(source), toV(source), heads: heads)
        if let normK {
            keys = normK(keys)
        }
        return (keys.transposed(0, 2, 1, 3), values.transposed(0, 2, 1, 3))
    }

    /// The attention of `x` `[B, L, width]` over `context` (cross-attention) or over itself. A self-attention
    /// given `instanceGroups` lets each shared run's samples read the keys and values of the whole run.
    func callAsFunction(_ x: MLXArray, context: MLXArray? = nil, instanceGroups: [NFKMLXTripoSGInstanceGroup]? = nil) -> MLXArray {
        guard isCross else {
            var (queries, keys, values) = Self.interleavedSelfHeads(toQ(x), toK(x), toV(x), heads: heads)
            if let normQ, let normK {
                queries = normQ(queries)
                keys = normK(keys)
            }
            let (q, k, v) = (queries.transposed(0, 2, 1, 3), keys.transposed(0, 2, 1, 3), values.transposed(0, 2, 1, 3))
            guard let instanceGroups else {
                return attendHeads(q, keys: k, values: v)
            }
            return toOut[0](Self.grouped(q, keys: k, values: v, groups: instanceGroups).transposed(0, 2, 1, 3)
                .reshaped([x.dim(0), x.dim(1), heads * headWidth]))
        }
        guard let context else {
            preconditionFailure("a cross-attention reads a context")
        }
        let cached = contextKeysValues(context)
        return attend(x, keys: cached.keys, values: cached.values)
    }

    /// The attention of `x` `[B, L, width]` over keys and values `[B, H, M, D]` from ``contextKeysValues(_:)``.
    func attend(_ x: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        var queries = toQ(x).reshaped([batch, length, heads, headWidth])
        if let normQ {
            queries = normQ(queries)
        }
        return attendHeads(queries.transposed(0, 2, 1, 3), keys: keys, values: values)
    }

    /// Scaled dot-product attention over heads `[B, H, L, D]`, projected out.
    private func attendHeads(_ queries: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        let (batch, length, d) = (queries.dim(0), queries.dim(2), queries.dim(3))
        let out = Self.scaledDotProduct(queries, keys: keys, values: values)
        return toOut[0](out.transposed(0, 2, 1, 3).reshaped([batch, length, heads * d]))
    }

    /// Scaled dot-product attention over heads `[B, H, L, D]` against keys and values `[B, H, M, D]`.
    static func scaledDotProduct(_ queries: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        let scale = 1 / Float(queries.dim(3)).squareRoot()
        return NFKMLXBlockedAttention.applies(to: queries, mask: nil)
            ? NFKMLXBlockedAttention.attention(queries: queries, keys: keys, values: values, scale: scale)
            : NFKMLXAttention.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: nil)
    }

    /// The attention of heads `[B, H, L, D]` run by run: a shared run of n samples reads its n samples' keys
    /// and values laid end to end (`[1, H, n · L, D]`, sample-major), a separate run attends sample by sample.
    static func grouped(_ queries: MLXArray, keys: MLXArray, values: MLXArray, groups: [NFKMLXTripoSGInstanceGroup]) -> MLXArray {
        let (batch, heads, length, d) = (keys.dim(0), keys.dim(1), keys.dim(2), keys.dim(3))
        precondition(groups.reduce(0) { $0 + $1.count } == batch, "the instance groups cover the batch")
        var outputs = [MLXArray]()
        var start = 0
        for group in groups where group.count > 0 {
            let range = start ..< start + group.count
            start += group.count
            guard group.shared else {
                outputs.append(scaledDotProduct(queries[range], keys: keys[range], values: values[range]))
                continue
            }
            func scene(_ t: MLXArray) -> MLXArray {
                let joined = t[range].transposed(1, 0, 2, 3).reshaped([1, heads, group.count * length, d])
                return broadcast(joined, to: [group.count, heads, group.count * length, d])
            }
            outputs.append(scaledDotProduct(queries[range], keys: scene(keys), values: scene(values)))
        }
        return outputs.count == 1 ? outputs[0] : concatenated(outputs, axis: 0)
    }
}

// MARK: - Transformer

/// The sinusoid of the timestep and its two-layer embedding, which becomes one token of the sequence.
final class NFKTripoSGTimestepEmbedding: Module {
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(width: Int) {
        _linear1.wrappedValue = NFKTrainingLinear(width, 4 * width)
        _linear2.wrappedValue = NFKTrainingLinear(4 * width, width)
    }

    /// `[sin(t · f), cos(t · f)]` `[B, width]` in float32 for timesteps `t` `[B]` on the 0…1000 scale, with
    /// `f_i = exp(−ln 10000 · i / (width / 2))`: the sines first.
    ///
    /// The sinusoid is formed in double on the host and rounded once to float32. In float32 an argument near
    /// 1000 carries a rounding of up to 3e-5, and the GPU's `exp` can place `f` a step from torch's, which moves
    /// a sine by as much again.
    static func sinusoid(_ t: MLXArray, width: Int) -> MLXArray {
        let half = width / 2
        let frequencies = (0 ..< half).map { Foundation.exp(-Foundation.log(10000.0) * Double($0) / Double(half)) }
        let times = t.asType(.float32).reshaped([-1]).asArray(Float.self)
        var rows = [Float]()
        rows.reserveCapacity(times.count * width)
        for time in times {
            let arguments = frequencies.map { Double(time) * $0 }
            rows += arguments.map { Float(Foundation.sin($0)) }
            rows += arguments.map { Float(Foundation.cos($0)) }
        }
        return MLXArray(rows, [times.count, width])
    }

    /// The timestep token `[B, 1, width]`, its sinusoid rounded to `dtype` before the embedding.
    func callAsFunction(_ t: MLXArray, width: Int, dtype: DType) -> MLXArray {
        linear2(NFKReferenceRounding.gelu(linear1(Self.sinusoid(t, width: width).asType(dtype)))).expandedDimensions(axis: 1)
    }
}

/// One transformer block: an optional long skip, self-attention, cross-attention (two in parallel for
/// scribble), and the feed-forward, each behind a float32 LayerNorm.
final class NFKTripoSGBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: NFKTripoSGWideLayerNorm
    @ModuleInfo(key: "attn1") var attn1: NFKTripoSGAttention
    @ModuleInfo(key: "norm2") var norm2: NFKTripoSGWideLayerNorm
    @ModuleInfo(key: "attn2") var attn2: NFKTripoSGAttention
    @ModuleInfo(key: "norm2_2") var norm22: NFKTripoSGWideLayerNorm?
    @ModuleInfo(key: "attn2_2") var attn22: NFKTripoSGAttention?
    @ModuleInfo(key: "norm3") var norm3: NFKTripoSGWideLayerNorm
    @ModuleInfo(key: "ff") var ff: NFKTripoSGFeedForward
    @ModuleInfo(key: "skip_linear") var skipLinear: Linear?
    @ModuleInfo(key: "skip_norm") var skipNorm: NFKTripoSGWideLayerNorm?

    /// Whether the block's self-attention spans every object of a scene.
    let sharesInstances: Bool

    init(_ configuration: NFKMLXTripoSGConfiguration, skips: Bool, sharesInstances: Bool = false) {
        self.sharesInstances = sharesInstances
        let width = configuration.width, heads = configuration.heads
        _norm1.wrappedValue = NFKTripoSGWideLayerNorm(dimensions: width)
        _attn1.wrappedValue = NFKTripoSGAttention(width: width, heads: heads, contextWidth: nil, headNorm: true)
        _norm2.wrappedValue = NFKTripoSGWideLayerNorm(dimensions: width)
        _attn2.wrappedValue = NFKTripoSGAttention(width: width, heads: heads, contextWidth: configuration.conditionWidth, headNorm: true)
        _norm22.wrappedValue = configuration.secondConditionWidth.map { _ in NFKTripoSGWideLayerNorm(dimensions: width) }
        _attn22.wrappedValue = configuration.secondConditionWidth.map {
            NFKTripoSGAttention(width: width, heads: heads, contextWidth: $0, headNorm: true)
        }
        _norm3.wrappedValue = NFKTripoSGWideLayerNorm(dimensions: width)
        _ff.wrappedValue = NFKTripoSGFeedForward(width: width, hidden: 4 * width)
        _skipLinear.wrappedValue = skips ? NFKTrainingLinear(2 * width, width) : nil
        _skipNorm.wrappedValue = skips ? NFKTripoSGWideLayerNorm(dimensions: width) : nil
    }

    /// The skip join alone: the skip and the stream concatenated (skip first), projected, then normalized.
    func joined(_ h: MLXArray, skip: MLXArray) -> MLXArray {
        guard let skipLinear, let skipNorm else {
            preconditionFailure("a block without a skip projection joins no skip")
        }
        return skipNorm(skipLinear(concatenated([skip, h], axis: -1)))
    }

    func callAsFunction(_ x: MLXArray, conditions: NFKTripoSGConditions, skip: MLXArray?) -> MLXArray {
        var h = skip.map { joined(x, skip: $0) } ?? x
        h = h + attn1(norm1(h), instanceGroups: sharesInstances ? conditions.instanceGroups : nil)
        if let attn22, let norm22, let second = conditions.second {
            h = h + attn2(norm2(h), context: conditions.first) * conditions.firstScale
                + attn22(norm22(h), context: second) * conditions.secondScale
        } else {
            h = h + attn2(norm2(h), context: conditions.first) * conditions.firstScale
        }
        return h + ff(norm3(h))
    }
}

/// The conditions a transformer pass reads: the first cross-attention's context and scale, and for
/// scribble the second's.
struct NFKTripoSGConditions {
    let first: MLXArray
    let second: MLXArray?
    let firstScale: Float
    let secondScale: Float
    /// How the batch divides into scenes for the multi-instance blocks; nil where each sample attends alone.
    let instanceGroups: [NFKMLXTripoSGInstanceGroup]?

    init(first: MLXArray, second: MLXArray? = nil, firstScale: Float = 1, secondScale: Float = 1,
         instanceGroups: [NFKMLXTripoSGInstanceGroup]? = nil) {
        self.first = first
        self.second = second
        self.firstScale = firstScale
        self.secondScale = secondScale
        self.instanceGroups = instanceGroups
    }
}

/// A run of consecutive samples in a batch, as a multi-instance self-attention reads it. Introduced in
/// InferKit 0.4.0.
///
/// @discussion A shared run is one scene's objects: each object's queries read the keys and values of every
/// object in the run, concatenated in batch order. A separate run's samples attend alone, as MIDI-3D's
/// training pads a scene to a fixed batch.
public struct NFKMLXTripoSGInstanceGroup: Sendable, Equatable {
    public var count: Int
    public var shared: Bool

    public init(count: Int, shared: Bool) {
        self.count = count
        self.shared = shared
    }

    /// One shared run of `objects` per scene copy: `copies` is 2 under classifier-free guidance, which
    /// stacks the unconditional scene before the conditional one.
    public static func scenes(objects: Int, copies: Int) -> [NFKMLXTripoSGInstanceGroup] {
        Array(repeating: NFKMLXTripoSGInstanceGroup(count: objects, shared: true), count: copies)
    }
}

/// TripoSG's flow transformer. Introduced in InferKit 0.4.0.
///
/// @discussion The latent tokens are an unordered set: they carry no positional encoding. The timestep's
/// embedding is one more token, placed first, which takes part in every attention and skip and is dropped
/// after the output norm; nothing else reads the timestep. Blocks 0 to `layers / 2 − 1` push their outputs;
/// the middle block neither pushes nor pops; each later block pops the most recent output and joins it
/// (block `layers − 1` joins block 0's).
public final class NFKMLXTripoSGTransformer: Module {
    @ModuleInfo(key: "time_proj") var timeProjection: NFKTripoSGTimestepEmbedding
    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "blocks") var blocks: [NFKTripoSGBlock]
    @ModuleInfo(key: "norm_out") var normOut: NFKLayerNorm
    @ModuleInfo(key: "proj_out") var projOut: Linear

    public let configuration: NFKMLXTripoSGConfiguration
    /// The reader of the blocks a streamed load leaves in the release, read in their turn on every pass;
    /// nil where every block is held.
    var layerStream: NFKMLXLayerStream?

    /// Whether a gradient through the transformer recomputes each block's activations from the block's input
    /// and skip in the backward pass (activation checkpointing, MLX's `checkpoint`). A training step then holds
    /// one block's activations at a time, at the cost of a second forward pass through the blocks; the velocity
    /// and the gradients are unchanged. Off by default; ``NFKMLXTripoSGTraining/fineTune(_:examples:trainable:optimizer:learningRate:weightDecay:steps:seed:clipGradientNorm:recomputesBlocksInBackward:accumulationSteps:learningRateSchedule:checkpoint:observer:)``
    /// sets it for its run.
    ///
    /// Introduced in InferKit 0.4.0.
    public var recomputesBlocksInBackward = false

    public init(_ configuration: NFKMLXTripoSGConfiguration) {
        self.configuration = configuration
        _timeProjection.wrappedValue = NFKTripoSGTimestepEmbedding(width: configuration.width)
        _projIn.wrappedValue = NFKTrainingLinear(configuration.latentChannels, configuration.width)
        _blocks.wrappedValue = (0 ..< configuration.layers).map {
            NFKTripoSGBlock(configuration, skips: $0 > configuration.layers / 2,
                            sharesInstances: configuration.multiInstanceBlocks.contains($0))
        }
        _normOut.wrappedValue = NFKLayerNorm(dimensions: configuration.width, eps: 1e-5)
        _projOut.wrappedValue = NFKTrainingLinear(configuration.width, configuration.latentChannels)
    }

    /// The element type the transformer's weights hold, which its inputs take.
    var dtype: DType { normOut.weight?.dtype ?? .float32 }

    /// The velocity `[B, N, latentChannels]` of latents `[B, N, latentChannels]` at timesteps `[B]` (0…1000)
    /// under `condition` `[B, M, conditionWidth]`, and for scribble `secondCondition`
    /// `[B, M2, secondConditionWidth]` with the two cross-attentions' scales.
    public func callAsFunction(_ latents: MLXArray, timestep: MLXArray, condition: MLXArray, secondCondition: MLXArray? = nil,
                               conditionScale: Float = 1, secondConditionScale: Float = 1) -> MLXArray {
        forward(latents, timestep: timestep,
                conditions: NFKTripoSGConditions(first: condition, second: secondCondition, firstScale: conditionScale,
                                                 secondScale: secondConditionScale), observe: nil)
    }

    /// The velocity, reporting each seam to `observe`: `temb`, `proj_in`, `block<i>`, `block<i>.skip` (the
    /// joined skip of a skip block), and `norm_out`.
    func forward(_ latents: MLXArray, timestep: MLXArray, conditions: NFKTripoSGConditions,
                 observe: ((String, MLXArray) -> Void)?) -> MLXArray {
        let dtype = self.dtype
        let count = latents.dim(1)
        let conditions = NFKTripoSGConditions(first: conditions.first.asType(dtype), second: conditions.second?.asType(dtype),
                                              firstScale: conditions.firstScale, secondScale: conditions.secondScale,
                                              instanceGroups: conditions.instanceGroups)
        let token = timeProjection(timestep, width: configuration.width, dtype: dtype)
        observe?("temb", token)
        let projected = projIn(latents.asType(dtype))
        observe?("proj_in", projected)
        var h = concatenated([token, projected], axis: 1)
        var skips = [MLXArray]()
        let middle = configuration.layers / 2
        let recomputes = recomputesBlocksInBackward
        for (index, block) in blocks.enumerated() {
            let skip = index > middle ? skips.popLast() : nil
            if let skip, let observe, layerStream?.streams(index) != true {
                observe("block\(index).skip", block.joined(h, skip: skip))
            }
            let input = h
            h = NFKMLXLayerStream.run(layerStream, layer: block, index: index, {
                recomputes ? block.recomputed(input, conditions: conditions, skip: skip) : block(input, conditions: conditions, skip: skip)
            }, keeping: { [$0] }) ?? input
            observe?("block\(index)", h)
            if index < middle {
                skips.append(h)
            }
        }
        let normalized = normOut(h)
        observe?("norm_out", normalized)
        return projOut(normalized[0..., (normalized.dim(1) - count)...])
    }

    /// Throws the first failed read of a streamed block, and clears it so the next pass reads every block
    /// again. Nothing is thrown where every block is held.
    func verifyStream() throws {
        guard let stream = layerStream, let failure = stream.readFailure else { return }
        stream.clearFailure()
        throw failure
    }

    /// The block a released key belongs to and its name inside the block, or nil for a key outside `blocks`.
    static func block(ofKey key: String) -> (layer: Int, name: String)? {
        NFKMLXLayerStream.layer(ofDecoderName: key, layersKey: "blocks")
    }
}

// MARK: - Autoencoder

/// One autoencoder block: self-attention or cross-attention (its context LayerNorm-normalized first), then
/// the feed-forward, each behind a float32 LayerNorm.
final class NFKTripoSGAutoencoderBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: NFKTripoSGWideLayerNorm?
    @ModuleInfo(key: "attn1") var attn1: NFKTripoSGAttention?
    @ModuleInfo(key: "norm2") var norm2: NFKTripoSGWideLayerNorm?
    @ModuleInfo(key: "attn2") var attn2: NFKTripoSGAttention?
    @ModuleInfo(key: "norm3") var norm3: NFKTripoSGWideLayerNorm
    @ModuleInfo(key: "ff") var ff: NFKTripoSGFeedForward

    init(width: Int, heads: Int, cross: Bool) {
        _norm1.wrappedValue = cross ? nil : NFKTripoSGWideLayerNorm(dimensions: width)
        _attn1.wrappedValue = cross ? nil : NFKTripoSGAttention(width: width, heads: heads, contextWidth: nil, headNorm: false)
        _norm2.wrappedValue = cross ? NFKTripoSGWideLayerNorm(dimensions: width) : nil
        _attn2.wrappedValue = cross ? NFKTripoSGAttention(width: width, heads: heads, contextWidth: width, headNorm: false, contextNorm: true) : nil
        _norm3.wrappedValue = NFKTripoSGWideLayerNorm(dimensions: width)
        _ff.wrappedValue = NFKTripoSGFeedForward(width: width, hidden: 4 * width)
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray? = nil) -> MLXArray {
        var h = x
        if let attn1, let norm1 {
            h = h + attn1(norm1(h))
        }
        if let attn2, let norm2 {
            h = h + attn2(norm2(h), context: context)
        }
        return h + ff(norm3(h))
    }

    /// The cross block's output for `x` over cached keys and values from its attention's
    /// `contextKeysValues(_:)`.
    func callAsFunction(_ x: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        guard let attn2, let norm2 else {
            preconditionFailure("a self-attention block reads no cached context")
        }
        let h = x + attn2.attend(norm2(x), keys: keys, values: values)
        return h + ff(norm3(h))
    }
}

/// The frequency embedding of points: the coordinates, then the sines and the cosines of each coordinate
/// times 1, 2, …, 2^(frequencies − 1), coordinate-major (x · f₀ … x · f₇, y · f₀ …), in float32.
enum NFKTripoSGFrequencyEmbedding {
    static func embed(_ points: MLXArray, frequencies: Int) -> MLXArray {
        let wide = points.asType(.float32)
        let factors = MLXArray((0 ..< frequencies).map { Float(1 << $0) })
        let scaled = (wide.expandedDimensions(axis: -1) * factors).reshaped(Array(wide.shape.dropLast()) + [3 * frequencies])
        let (sines, cosines) = sinesAndCosines(scaled)
        return concatenated([wide, sines, cosines], axis: -1)
    }

    /// π/4 in four float32 pieces of at most 16 significant bits, the last holding the rest: each piece's product
    /// with an integer below 256 is exact.
    static let quarterPi: [Float] = [0.785400390625, -2.2271997295320034e-06, -2.7822188997106423e-11, 3.0616171314629196e-17]

    /// The sum `a + b` as its float32 rounding and the rounding's error.
    static func twoSum(_ a: MLXArray, _ b: MLXArray) -> (MLXArray, MLXArray) {
        let sum = a + b, part = sum - a
        return (sum, (a - (sum - part)) + (b - part))
    }

    /// The sines and cosines of float32 arguments `x`, each within one float32 rounding step of the float64 result
    /// for |x| < 200.
    ///
    /// The GPU's `sin` and `cos` lie up to 4 steps away. Here each argument is reduced by an even multiple y of
    /// π/4 against the pieces of `quarterPi`, the remainder r carried as two floats, and Cephes's `sinf` and `cosf`
    /// polynomials evaluated on it with r², 1 − r²/2, and the remainder's second float compensated. Every step is
    /// its own operation: a kernel fused under fast math may reassociate the compensations away.
    static func sinesAndCosines(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let magnitude = abs(x)
        let y = Float(2) * floor((floor(magnitude * Float(4 / Double.pi)) + Float(1)) * Float(0.5))
        var (r, low) = twoSum(magnitude - y * quarterPi[0], -(y * quarterPi[1]))
        low = (low - y * quarterPi[2]) - y * quarterPi[3]
        (r, low) = twoSum(r, low)

        let z = r * r
        let spread = Float(4097) * r
        let high = spread - (spread - r)
        let rest = r - high
        let squareError = ((high * high - z) + Float(2) * high * rest) + rest * rest
        let zError = squareError + Float(2) * r * low

        let half = Float(0.5) * z
        let leading = Float(1) - half
        let leadingError = (Float(1) - leading) - half
        let cosineInner = Float(2.443315711809948e-5) * z - Float(1.388731625493765e-3)
        let cosineSeries = (cosineInner * z + Float(4.166664568298827e-2)) * (z * z)
        let cosine = leading + ((leadingError - Float(0.5) * zError) + cosineSeries)
        let sineInner = Float(-1.9515295891e-4) * z + Float(8.3321608736e-3)
        let sineSeries = (sineInner * z - Float(1.6666654611e-1)) * (r * z)
        let sine = r + (low + sineSeries)

        let quadrant = y - Float(8) * floor(y * Float(0.125))
        let swapped = logicalOr(quadrant .== Float(2), quadrant .== Float(6))
        let sineMagnitude = MLX.where(swapped, cosine, sine)
        let sineSign = MLX.where((quadrant .>= Float(4)) .!= (x .< Float(0)), Float(-1), Float(1))
        let cosineSign = MLX.where(logicalOr(quadrant .== Float(2), quadrant .== Float(4)), Float(-1), Float(1))
        return (sineSign * sineMagnitude, cosineSign * MLX.where(swapped, sine, cosine))
    }
}

/// The autoencoder's encoder: sampled query points attend once to every point of the surface, then refine
/// themselves. Introduced in InferKit 0.4.0.
public final class NFKMLXTripoSGEncoder: Module {
    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "blocks") var blocks: [NFKTripoSGAutoencoderBlock]
    @ModuleInfo(key: "norm_out") var normOut: NFKLayerNorm

    init(_ configuration: NFKMLXTripoSGConfiguration) {
        let width = configuration.encoderWidth, heads = configuration.autoencoderHeads
        _projIn.wrappedValue = NFKTrainingLinear(configuration.embeddingWidth + configuration.pointFeatureChannels, width)
        _blocks.wrappedValue = [NFKTripoSGAutoencoderBlock(width: width, heads: heads, cross: true)]
            + (0 ..< configuration.encoderLayers).map { _ in NFKTripoSGAutoencoderBlock(width: width, heads: heads, cross: false) }
        _normOut.wrappedValue = NFKLayerNorm(dimensions: width, eps: 1e-5)
    }

    /// The encoded queries `[B, Q, encoderWidth]` of embedded query points `[B, Q, 54]` over embedded surface
    /// points `[B, N, 54]`; one projection reads both.
    func callAsFunction(queries: MLXArray, points: MLXArray) -> MLXArray {
        var h = projIn(queries)
        let context = projIn(points)
        for (index, block) in blocks.enumerated() {
            h = index == 0 ? block(h, context: context) : block(h)
        }
        return normOut(h)
    }
}

/// The autoencoder's decoder: the latent set refined by self-attention, then any point's logit read by one
/// cross-attention from the refined set. Introduced in InferKit 0.4.0.
public final class NFKMLXTripoSGDecoder: Module {
    @ModuleInfo(key: "proj_query") var projQuery: Linear
    @ModuleInfo(key: "blocks") var blocks: [NFKTripoSGAutoencoderBlock]
    @ModuleInfo(key: "norm_out") var normOut: NFKLayerNorm
    @ModuleInfo(key: "proj_out") var projOut: Linear

    let frequencies: Int

    init(_ configuration: NFKMLXTripoSGConfiguration) {
        let width = configuration.decoderWidth, heads = configuration.autoencoderHeads
        frequencies = configuration.frequencies
        _projQuery.wrappedValue = NFKTrainingLinear(configuration.embeddingWidth, width)
        _blocks.wrappedValue = (0 ..< configuration.decoderLayers).map { _ in NFKTripoSGAutoencoderBlock(width: width, heads: heads, cross: false) }
            + [NFKTripoSGAutoencoderBlock(width: width, heads: heads, cross: true)]
        _normOut.wrappedValue = NFKLayerNorm(dimensions: width, eps: 1e-5)
        _projOut.wrappedValue = NFKTrainingLinear(width, 1)
    }

    /// The refined latent set `[B, N, decoderWidth]` of projected latents.
    func features(_ projected: MLXArray) -> MLXArray {
        var h = projected
        for block in blocks.dropLast() {
            h = block(h)
        }
        return h
    }
}

/// What a decoder reads for every query of one latent: the cross-attention's keys and values over the
/// refined latent set, `[B, H, N, D]` each.
struct NFKTripoSGDecoderCache {
    let keys: MLXArray
    let values: MLXArray
}

/// TripoSG's point-query autoencoder: the encoder (where loaded), the latent projections, and the decoder.
/// Introduced in InferKit 0.4.0.
public final class NFKMLXTripoSGAutoencoder: Module {
    @ModuleInfo(key: "encoder") var encoder: NFKMLXTripoSGEncoder?
    @ModuleInfo(key: "quant") var quant: Linear?
    @ModuleInfo(key: "post_quant") var postQuant: Linear
    @ModuleInfo(key: "decoder") var decoder: NFKMLXTripoSGDecoder

    public let configuration: NFKMLXTripoSGConfiguration

    /// The autoencoder; `includesEncoder` false builds only what decoding reads.
    public init(_ configuration: NFKMLXTripoSGConfiguration, includesEncoder: Bool = false) {
        self.configuration = configuration
        _encoder.wrappedValue = includesEncoder ? NFKMLXTripoSGEncoder(configuration) : nil
        _quant.wrappedValue = includesEncoder ? NFKTrainingLinear(configuration.encoderWidth, 2 * configuration.latentChannels) : nil
        _postQuant.wrappedValue = NFKTrainingLinear(configuration.latentChannels, configuration.decoderWidth)
        _decoder.wrappedValue = NFKMLXTripoSGDecoder(configuration)
    }

    var dtype: DType { postQuant.weight.dtype }

    /// The projected latents and the refined set, for a caller comparing seams: `post_quant` and `kv`.
    func decoderFeatures(_ latents: MLXArray) -> (projected: MLXArray, features: MLXArray) {
        let projected = postQuant(latents.asType(dtype))
        return (projected, decoder.features(projected))
    }

    /// The cross-attention's keys and values for `latents` `[B, N, latentChannels]`, computed once and read
    /// by every query of the latent.
    func cache(_ latents: MLXArray) -> NFKTripoSGDecoderCache {
        guard let attention = decoder.blocks.last?.attn2 else {
            preconditionFailure("the decoder ends in a cross-attention block")
        }
        let cached = attention.contextKeysValues(decoderFeatures(latents).features)
        eval(cached.keys, cached.values)
        return NFKTripoSGDecoderCache(keys: cached.keys, values: cached.values)
    }

    /// The logits `[B, Q]` in float32 (positive inside) of points `[B, Q, 3]` under a cached latent.
    func logits(_ points: MLXArray, cache: NFKTripoSGDecoderCache) -> MLXArray {
        guard let block = decoder.blocks.last else {
            preconditionFailure("the decoder ends in a cross-attention block")
        }
        let embedded = NFKTripoSGFrequencyEmbedding.embed(points, frequencies: configuration.frequencies).asType(dtype)
        let h = block(decoder.projQuery(embedded), keys: cache.keys, values: cache.values)
        return -decoder.projOut(decoder.normOut(h)).asType(.float32).squeezed(axis: -1)
    }

    /// The posterior's moments `[B, tokens, 2 · latentChannels]` (mean, then log-variance) of surface points
    /// `[B, N, 3 + pointFeatureChannels]` (coordinates, then normals), the queries the points at `queries`
    /// (indices into N) pick.
    func moments(points: MLXArray, queries: [Int]) -> MLXArray {
        guard let encoder, let quant else {
            preconditionFailure("the autoencoder was built without its encoder")
        }
        func embedded(_ rows: MLXArray) -> MLXArray {
            concatenated([NFKTripoSGFrequencyEmbedding.embed(rows[.ellipsis, 0 ..< 3], frequencies: configuration.frequencies),
                          rows[.ellipsis, 3...].asType(.float32)], axis: -1).asType(dtype)
        }
        let selected = points[0..., MLXArray(queries.map { Int32($0) })]
        return quant(encoder(queries: embedded(selected), points: embedded(points)))
    }

    /// A latent `[B, tokens, latentChannels]` drawn from moments: the mean plus the deviation (the
    /// log-variance clamped to [−30, 20]) times `noise`.
    static func sample(moments: MLXArray, noise: MLXArray) -> MLXArray {
        let channels = moments.dim(-1) / 2
        let mean = moments[.ellipsis, 0 ..< channels].asType(.float32)
        let logVariance = clip(moments[.ellipsis, channels...].asType(.float32), min: -30, max: 20)
        return mean + exp(0.5 * logVariance) * noise
    }
}

// MARK: - Farthest-point sampling

/// Farthest-point sampling as `torch_cluster.fps` computes it in evaluation: the first point first, then
/// repeatedly the point farthest (squared distance in float32) from those taken, the first such point on a
/// tie.
enum NFKTripoSGFarthestPoints {
    /// `count` indices into `points` (`n × 3`, float32).
    static func sample(_ points: [Float], count: Int) -> [Int] {
        let n = points.count / 3
        guard n > 0, count > 0 else { return [] }
        var distances = [Float](repeating: .infinity, count: n)
        var taken = [0]
        taken.reserveCapacity(count)
        var last = 0
        while taken.count < min(count, n) {
            let (lx, ly, lz) = (points[last * 3], points[last * 3 + 1], points[last * 3 + 2])
            var best = 0
            var farthest = -Float.infinity
            for index in 0 ..< n {
                let dx = points[index * 3] - lx, dy = points[index * 3 + 1] - ly, dz = points[index * 3 + 2] - lz
                let distance = dx * dx + dy * dy + dz * dz
                if distance < distances[index] {
                    distances[index] = distance
                }
                if distances[index] > farthest {
                    farthest = distances[index]
                    best = index
                }
            }
            taken.append(best)
            last = best
        }
        return taken
    }
}

// MARK: - Sampler

/// The rectified-flow sampler: Euler steps from noise at σ = 1 to σ = 0 over σ_i = 1 − i/steps (bent by the
/// scheduler's shift), the transformer reading t = 1000 · σ, with classifier-free guidance against a zero
/// condition where `guidance` exceeds 1. The step, the guidance, and the latents stay float32 at every
/// precision. Introduced in InferKit 0.4.0.
public struct NFKMLXTripoSGSampling: Sendable, Equatable {
    public var steps = 50
    public var guidance: Float = 7
    public var shift: Double = 1
    public var trainTimesteps = 1000

    public init() {}

    /// The image release's entry point: 50 steps at guidance 7.
    public static let base = NFKMLXTripoSGSampling()

    /// The scribble release's entry point: 16 steps without guidance (the release is guidance-distilled).
    public static let scribble: NFKMLXTripoSGSampling = {
        var sampling = NFKMLXTripoSGSampling()
        sampling.steps = 16
        sampling.guidance = 0
        return sampling
    }()

    /// Whether a step evaluates the guidance pair.
    public var guides: Bool { guidance > 1 }

    /// The `steps + 1` noise levels, the last 0: each computed in double precision as
    /// ((1 − i/steps) · trainTimesteps) / trainTimesteps, shifted, then rounded to float32.
    public var sigmas: [Float] {
        let train = Double(trainTimesteps)
        return (0 ..< steps).map { index -> Float in
            let sigma = (1 - Double(index) / Double(steps)) * train / train
            return Float(shift * sigma / (1 + (shift - 1) * sigma))
        } + [0]
    }

    /// The timesteps the transformer reads: each σ times `trainTimesteps` in float32.
    public var timesteps: [Float] {
        sigmas.dropLast().map { $0 * Float(trainTimesteps) }
    }

    /// The latents after every step from `noise` `[S, N, C]` (S is 1, or a scene's objects). `velocity(x, t)`
    /// evaluates the transformer at latents `[B, N, C]` and timesteps `[B]`; under guidance B is 2S, the
    /// unconditional half first. `observe`
    /// receives each step's index and its seams: `x`, `t`, `out`, `guided`, and `latents_after`.
    func sample(_ noise: MLXArray, velocity: (MLXArray, MLXArray) throws -> MLXArray,
                observe: ((Int, String, MLXArray) -> Void)? = nil) rethrows -> MLXArray {
        let sigmas = self.sigmas, timesteps = self.timesteps
        var x = noise.asType(.float32)
        for step in 0 ..< steps {
            let input = guides ? concatenated([x, x], axis: 0) : x
            let t = MLXArray([Float](repeating: timesteps[step], count: input.dim(0)))
            observe?(step, "x", input)
            observe?(step, "t", t)
            let out = try velocity(input, t).asType(.float32)
            observe?(step, "out", out)
            var guided = out
            if guides {
                let samples = x.dim(0)
                let unconditional = out[0 ..< samples], conditional = out[samples ..< 2 * samples]
                guided = unconditional + MLXArray(guidance) * (conditional - unconditional)
            }
            observe?(step, "guided", guided)
            x = x + MLXArray(sigmas[step] - sigmas[step + 1]) * guided
            eval(x)
            observe?(step, "latents_after", x)
            guard NFKMLXRunScope.continues(after: step + 1, of: steps) else { break }
        }
        return x
    }
}
