//
//  NFKMLXSPAR3D.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXNN

// SPAR3D (Stable Point-Aware 3D, Stability AI, 2025) reconstructs a textured object from one image in two
// passes. A point diffusion model samples 512 colored points: a second camera-modulated DINOv2 reads the
// image, and a 24-layer Point-E transformer denoises the points over 32 DDIM steps under classifier-free
// guidance. Stable Fast 3D's reconstruction network then reads the image with the points: a 12-layer point
// transformer tokenizes them, their tokens follow the image tokens as the two-stream backbone's cross
// tokens, and the triplane, the upsampler, and the surface heads are Stable Fast 3D's. An Alpha-CLIP ViT-L/14
// at 336 pixels reads the image and its mask for the surface's roughness and metalness, and a RENI++ field
// reads the planes for an environment map. The mesh is Stable Fast 3D's (`NFKMLXStableFast3DGeometry.swift`).
// The parameter names mirror the release checkpoint (`model.safetensors`, `stabilityai/stable-point-aware-3d`).
// Tensors flow channels-last; the points are `[N, count, 6]`, the position then the color.

/// The network geometry. Defaults are the released SPAR3D. Introduced in InferKit 0.4.0.
public struct NFKMLXSPAR3DConfiguration: Sendable {
    /// The reconstruction network, the point diffusion model's image tokenizer, and the material estimator's
    /// heads, which Stable Fast 3D's geometry describes.
    public var reconstruction: NFKMLXStableFast3DConfiguration = NFKMLXSPAR3DConfiguration.releasedReconstruction
    /// The points the diffusion model samples.
    public var pointCount: Int = 512
    /// Each point's channels: the position, then the color.
    public var pointChannels: Int = 6
    public var denoiserWidth: Int = 1024
    public var denoiserLayers: Int = 24
    public var denoiserHeads: Int = 16
    public var pointTokenizerHeads: Int = 16
    public var pointTokenizerHeadDimensions: Int = 32
    public var pointTokenizerLayers: Int = 12
    public var pointTokenizerGroups: Int = 32
    /// The RENI++ latent code's vectors.
    public var environmentLatents: Int = 49
    public var environmentWidth: Int = 128
    public var environmentHeads: Int = 8
    public var environmentLayers: Int = 6
    /// The environment map's height; its width is twice the height.
    public var environmentResolution: Int = 64
    /// The diffusion process's steps and the DDIM steps that sample it.
    public var trainingSteps: Int = 1024
    public var samplingSteps: Int = 32
    public var guidanceScale: Float = 3
    /// The diffusion space of each channel: `x · scale + bias`.
    public var channelScales: [Float] = [9, 9, 9, 9, 9, 9]
    public var channelBiases: [Float] = [0, 0, 0, -4.5, -4.5, -4.5]

    public init() {}

    /// The released geometry.
    public static var released: NFKMLXSPAR3DConfiguration { NFKMLXSPAR3DConfiguration() }

    /// Stable Fast 3D's geometry with SPAR3D's camera, threshold, density bias, and material tower.
    static var releasedReconstruction: NFKMLXStableFast3DConfiguration {
        var configuration = NFKMLXStableFast3DConfiguration()
        configuration.threshold = 9.5
        configuration.densityBias = 0
        configuration.fieldOfViewRadians = 0.591627
        configuration.cameraDistance = 2.2
        configuration.clip = .vitL14At336
        configuration.estimatorWidth = 512
        configuration.remainingIslands = .spar3D
        return configuration
    }

    var environmentDirections: Int { environmentResolution * environmentResolution * 2 }
}

// MARK: - The Point-E denoiser

/// `attn`: one projection to the queries, keys, and values, laid out head by head (each head's 64 query
/// channels, then its keys, then its values), and the output projection.
final class NFKSPAR3DDenoiserAttention: Module {
    @ModuleInfo(key: "c_qkv") var cQKV: Linear
    @ModuleInfo(key: "c_proj") var cProj: Linear
    let heads: Int

    init(width: Int, heads: Int) {
        self.heads = heads
        _cQKV.wrappedValue = NFKTrainingLinear(width, width * 3)
        _cProj.wrappedValue = NFKTrainingLinear(width, width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, tokens, width) = (x.dim(0), x.dim(1), x.dim(2))
        let headDim = width / heads
        let qkv = cQKV(x).reshaped([batch, tokens, heads, 3 * headDim])
        func part(_ index: Int) -> MLXArray {
            qkv[0..., 0..., 0..., (index * headDim) ..< ((index + 1) * headDim)].transposed(0, 2, 1, 3)
        }
        let attended = MLXFast.scaledDotProductAttention(queries: part(0), keys: part(1), values: part(2),
                                                         scale: 1 / sqrtf(Float(headDim)), mask: nil)
        return cProj(attended.transposed(0, 2, 1, 3).reshaped([batch, tokens, width]))
    }
}

/// `ResidualAttentionBlock`: pre-norm attention and a pre-norm exact-GELU MLP, each added back.
final class NFKSPAR3DDenoiserBlock: Module {
    @ModuleInfo(key: "attn") var attn: NFKSPAR3DDenoiserAttention
    @ModuleInfo(key: "ln_1") var ln1: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: NFKCLIPMLP
    @ModuleInfo(key: "ln_2") var ln2: LayerNorm

    init(width: Int, heads: Int) {
        _attn.wrappedValue = NFKSPAR3DDenoiserAttention(width: width, heads: heads)
        _ln1.wrappedValue = NFKLayerNorm(dimensions: width)
        _mlp.wrappedValue = NFKCLIPMLP(dimensions: width, activation: .gelu)
        _ln2.wrappedValue = NFKLayerNorm(dimensions: width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attn(ln1(x))
        return h + mlp(ln2(h))
    }
}

final class NFKSPAR3DDenoiserStack: Module {
    @ModuleInfo(key: "resblocks") var resblocks: [NFKSPAR3DDenoiserBlock]
    init(width: Int, layers: Int, heads: Int) {
        _resblocks.wrappedValue = (0 ..< layers).map { _ in NFKSPAR3DDenoiserBlock(width: width, heads: heads) }
    }
}

/// `denoiser`: Point-E's `PointDiffusionTransformer`, conditioned by tokens (the time embedding and the image
/// tokens) placed before the point tokens.
final class NFKSPAR3DPointDiffusionTransformer: Module {
    @ModuleInfo(key: "time_embed") var timeEmbed: NFKCLIPMLP
    @ModuleInfo(key: "ln_pre") var lnPre: LayerNorm
    @ModuleInfo(key: "backbone") var backbone: NFKSPAR3DDenoiserStack
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm
    @ModuleInfo(key: "input_proj") var inputProj: Linear
    @ModuleInfo(key: "output_proj") var outputProj: Linear

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        let width = configuration.denoiserWidth
        _timeEmbed.wrappedValue = NFKCLIPMLP(dimensions: width, activation: .gelu)
        _lnPre.wrappedValue = NFKLayerNorm(dimensions: width)
        _backbone.wrappedValue = NFKSPAR3DDenoiserStack(width: width, layers: configuration.denoiserLayers,
                                                        heads: configuration.denoiserHeads)
        _lnPost.wrappedValue = NFKLayerNorm(dimensions: width)
        _inputProj.wrappedValue = NFKTrainingLinear(configuration.pointChannels, width)
        _outputProj.wrappedValue = NFKTrainingLinear(width, configuration.pointChannels)
    }
}

/// `pdiff_backbone`: the `PointEDenoiser`, which divides the points by their standard deviation and embeds
/// the image tokens with a LayerNorm and a projection.
final class NFKSPAR3DPointDenoiser: Module {
    @ModuleInfo(key: "denoiser") var denoiser: NFKSPAR3DPointDiffusionTransformer
    @ModuleInfo(key: "cond_embed") var condEmbed: [Module]
    let width: Int

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        let conditionWidth = configuration.reconstruction.dinoWidth
        width = configuration.denoiserWidth
        _denoiser.wrappedValue = NFKSPAR3DPointDiffusionTransformer(configuration)
        _condEmbed.wrappedValue = [NFKLayerNorm(dimensions: conditionWidth),
                                   NFKTrainingLinear(conditionWidth, configuration.denoiserWidth)]
    }

    /// The predicted noise `[N, count, channels]` for points `[N, count, channels]` in the diffusion space at
    /// the original process's `timesteps` (one a sample), conditioned on image tokens `[N, tokens, dinoWidth]`.
    /// `observe` receives the first call's seams under the reference's module names.
    func callAsFunction(_ x: MLXArray, timesteps: [Float], condition: MLXArray,
                        observe: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let batch = x.dim(0)
        // `torch.std` over each sample's values, unbiased.
        let deviation = sqrt(x.reshaped([batch, -1]).variance(axis: 1, keepDims: true, ddof: 1))
        let scaled = x / deviation.reshaped([batch, 1, 1])
        let time = denoiser.timeEmbed(NFKMLXSPAR3D.timestepEmbedding(timesteps, width: width))
        var embedded = condition
        for module in condEmbed {
            if let norm = module as? LayerNorm {
                embedded = norm(embedded)
            } else if let linear = module as? Linear {
                embedded = linear(embedded)
            }
        }
        let points = denoiser.inputProj(scaled)
        observe?("time_embed", time)
        observe?("cond_embed", embedded)
        observe?("input_proj", points)
        var h = denoiser.lnPre(concatenated([time.expandedDimensions(axis: 1), embedded, points], axis: 1))
        observe?("ln_pre", h)
        for (index, block) in denoiser.backbone.resblocks.enumerated() {
            h = block(h)
            observe?("block\(index)", h)
        }
        h = denoiser.lnPost(h)
        observe?("ln_post", h)
        return denoiser.outputProj(h[0..., (1 + embedded.dim(1))..., 0...])
    }
}

// MARK: - The point tokenizer

/// `BasicTransformerBlock` without cross-attention: pre-norm self-attention and the GEGLU feed-forward.
final class NFKSPAR3DPointBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "attn1") var attn1: NFKTripoAttention
    @ModuleInfo(key: "norm3") var norm3: LayerNorm
    @ModuleInfo(key: "ff") var ff: NFKTripoFeedForward

    init(width: Int, heads: Int, headDimensions: Int) {
        _norm1.wrappedValue = NFKLayerNorm(dimensions: width)
        _attn1.wrappedValue = NFKTripoAttention(width: width, contextWidth: width, heads: heads, headDimensions: headDimensions)
        _norm3.wrappedValue = NFKLayerNorm(dimensions: width)
        _ff.wrappedValue = NFKTripoFeedForward(width: width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = attn1(norm1(x)) + x
        return ff(norm3(h)) + h
    }
}

/// `point_embedder.model`: the `Transformer1D`, a GroupNorm over each channel group of every point, a
/// projection, the blocks, and a projection added to its input.
final class NFKSPAR3DPointTransformer: Module {
    @ModuleInfo(key: "norm") var norm: GroupNorm
    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "transformer_blocks") var blocks: [NFKSPAR3DPointBlock]
    @ModuleInfo(key: "proj_out") var projOut: Linear

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        let width = configuration.pointTokenizerHeads * configuration.pointTokenizerHeadDimensions
        _norm.wrappedValue = GroupNorm(groupCount: configuration.pointTokenizerGroups, dimensions: width, eps: 1e-5,
                                       affine: true, pytorchCompatible: true)
        _projIn.wrappedValue = NFKTrainingLinear(width, width)
        _blocks.wrappedValue = (0 ..< configuration.pointTokenizerLayers).map { _ in
            NFKSPAR3DPointBlock(width: width, heads: configuration.pointTokenizerHeads,
                                headDimensions: configuration.pointTokenizerHeadDimensions)
        }
        _projOut.wrappedValue = NFKTrainingLinear(width, width)
    }

    func callAsFunction(_ x: MLXArray, observe: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        var h = projIn(norm(x))
        for (index, block) in blocks.enumerated() {
            h = block(h)
            observe?("block\(index)", h)
        }
        return projOut(h) + x
    }
}

/// `point_embedder`: the `TransformerPointTokenizer`, which embeds each point, runs the point transformer,
/// and projects each point to the backbone's token width.
final class NFKSPAR3DPointTokenizer: Module {
    @ModuleInfo(key: "linear_in") var linearIn: Linear
    @ModuleInfo(key: "model") var model: NFKSPAR3DPointTransformer
    @ModuleInfo(key: "linear_out") var linearOut: Linear

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        let width = configuration.pointTokenizerHeads * configuration.pointTokenizerHeadDimensions
        _linearIn.wrappedValue = NFKTrainingLinear(configuration.pointChannels, width)
        _model.wrappedValue = NFKSPAR3DPointTransformer(configuration)
        _linearOut.wrappedValue = NFKTrainingLinear(width, configuration.reconstruction.dinoWidth)
    }

    func callAsFunction(_ points: MLXArray, observe: ((String, MLXArray) -> Void)? = nil) -> MLXArray {
        let embedded = linearIn(points)
        observe?("linear_in", embedded)
        return linearOut(model(embedded, observe: observe))
    }
}

// MARK: - The Alpha-CLIP material estimator

/// `image_estimator.model.visual`: Alpha-CLIP's image tower, OpenAI's ViT with a second patch convolution
/// over the alpha added to the first. The blocks are OpenAI's with the fused input projection the loader
/// renames to `in_proj_weight` and `in_proj_bias`.
final class NFKSPAR3DAlphaCLIPVisual: Module {
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "conv1_alpha") var conv1Alpha: Conv2d
    @ModuleInfo(key: "class_embedding") var classEmbedding: MLXArray
    @ModuleInfo(key: "positional_embedding") var positionalEmbedding: MLXArray
    @ModuleInfo(key: "ln_pre") var lnPre: LayerNorm
    @ModuleInfo(key: "transformer") var transformer: NFKCLIPTransformer
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm
    @ModuleInfo(key: "proj") var proj: MLXArray

    init(_ c: NFKMLXCLIPConfiguration) {
        let grid = c.imageResolution / c.patchSize
        _conv1.wrappedValue = NFKConv2d(inputChannels: 3, outputChannels: c.visionWidth, kernelSize: IntOrPair(c.patchSize),
                                        stride: IntOrPair(c.patchSize), bias: false)
        _conv1Alpha.wrappedValue = NFKConv2d(inputChannels: 1, outputChannels: c.visionWidth, kernelSize: IntOrPair(c.patchSize),
                                             stride: IntOrPair(c.patchSize), bias: false)
        _classEmbedding.wrappedValue = MLXArray.zeros([c.visionWidth])
        _positionalEmbedding.wrappedValue = MLXArray.zeros([grid * grid + 1, c.visionWidth])
        _lnPre.wrappedValue = NFKLayerNorm(dimensions: c.visionWidth)
        _transformer.wrappedValue = NFKCLIPTransformer(width: c.visionWidth, layers: c.visionLayers, heads: c.visionHeads,
                                                       activation: .quickGELU)
        _lnPost.wrappedValue = NFKLayerNorm(dimensions: c.visionWidth)
        _proj.wrappedValue = MLXArray.zeros([c.visionWidth, c.embedDimensions])
    }

    /// The projected class token `[N, embedDimensions]` for normalized images `[N, side, side, 3]` and
    /// normalized alphas `[N, side, side, 1]`.
    func callAsFunction(_ images: MLXArray, alpha: MLXArray) -> MLXArray {
        let type = NFKReferenceRounding.parameterType(of: conv1)
        let patches = conv1(images.asType(type)) + conv1Alpha(alpha.asType(type))
        let (batch, width) = (patches.dim(0), patches.dim(3))
        var x = patches.reshaped([batch, patches.dim(1) * patches.dim(2), width])
        x = concatenated([broadcast(classEmbedding.reshaped([1, 1, width]), to: [batch, 1, width]), x], axis: 1)
        x = lnPre(x + positionalEmbedding)
        x = transformer(x, mask: nil)
        return lnPost(x[0..., 0]).matmul(proj)
    }
}

final class NFKSPAR3DImageEstimatorModel: Module {
    @ModuleInfo(key: "visual") var visual: NFKSPAR3DAlphaCLIPVisual
    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        _visual.wrappedValue = NFKSPAR3DAlphaCLIPVisual(configuration.reconstruction.clip)
    }
}

/// `image_estimator`: the Alpha-CLIP tower and Stable Fast 3D's beta heads over its 768-wide features.
final class NFKSPAR3DImageEstimator: Module {
    @ModuleInfo(key: "model") var model: NFKSPAR3DImageEstimatorModel
    @ModuleInfo(key: "heads") var heads: NFKSF3DBetaHeads
    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        _model.wrappedValue = NFKSPAR3DImageEstimatorModel(configuration)
        _heads.wrappedValue = NFKSF3DBetaHeads(configuration.reconstruction)
    }
}

// MARK: - The RENI++ illumination estimator

/// `VNLinear` without its bias: each output vector a weighted sum of the input vectors,
/// `[…, inputs, coordinates] → […, outputs, coordinates]`.
final class NFKSPAR3DVectorLinear: Module {
    @ModuleInfo(key: "weight") var weight: MLXArray
    init(inputs: Int, outputs: Int) { _weight.wrappedValue = MLXRandom.normal([outputs, inputs]) }
    func callAsFunction(_ x: MLXArray) -> MLXArray { matmul(weight, x) }
}

/// `VNReLU`: each vector `q = W x` kept where it points along `k = U x`, and otherwise projected onto the
/// plane normal to `k` as `q − (q · k̂) k`.
final class NFKSPAR3DVectorReLU: Module {
    @ModuleInfo(key: "W") var w: MLXArray
    @ModuleInfo(key: "U") var u: MLXArray
    init(dimensions: Int) {
        _w.wrappedValue = MLXRandom.normal([dimensions, dimensions])
        _u.wrappedValue = MLXRandom.normal([dimensions, dimensions])
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let q = matmul(w, x), k = matmul(u, x)
        let alignment = (q * k).sum(axis: -1, keepDims: true)
        let length = maximum(sqrt((k * k).sum(axis: -1, keepDims: true)), Float(1e-6))
        let projected = q - (q * (k / length)).sum(axis: -1, keepDims: true) * k
        return which(alignment .>= Float(0), q, projected)
    }
}

/// `VNInvariant`: the vectors `[…, 1, coordinates]` read against the frame the MLP builds from them, one
/// invariant `[…, coordinates]`.
final class NFKSPAR3DVectorInvariant: Module {
    @ModuleInfo(key: "mlp") var mlp: [Module]
    init(coordinates: Int) {
        _mlp.wrappedValue = [NFKSPAR3DVectorLinear(inputs: 1, outputs: coordinates), NFKSPAR3DVectorReLU(dimensions: coordinates)]
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let frame = (mlp[1] as! NFKSPAR3DVectorReLU)((mlp[0] as! NFKSPAR3DVectorLinear)(x))
        // `Rearrange("... d e -> ... e d")`, then `einsum("b n d i, b n i o -> b n o")`.
        return matmul(x, frame.swappedAxes(-1, -2)).squeezed(axis: -2)
    }
}

/// `mha`: the decoder's attention from each direction to its one conditioning token. A softmax over one key
/// is one, so the attention returns the token's value projected, and the query and key projections the
/// checkpoint holds change nothing.
final class NFKSPAR3DEnvironmentAttention: Module {
    @ModuleInfo(key: "query") var query: Linear
    @ModuleInfo(key: "key") var key: Linear
    @ModuleInfo(key: "value") var value: Linear
    @ModuleInfo(key: "fc_out") var fcOut: Linear

    init(width: Int, conditionWidth: Int) {
        _query.wrappedValue = NFKTrainingLinear(width, width)
        _key.wrappedValue = NFKTrainingLinear(conditionWidth, width)
        _value.wrappedValue = NFKTrainingLinear(conditionWidth, width)
        _fcOut.wrappedValue = NFKTrainingLinear(width, width)
    }

    func callAsFunction(_ conditioning: MLXArray) -> MLXArray { fcOut(value(conditioning)) }
}

/// `AttentionLayer`: the attention added to the directions and normalized, then a ReLU MLP added and
/// normalized.
final class NFKSPAR3DEnvironmentLayer: Module {
    @ModuleInfo(key: "mha") var mha: NFKSPAR3DEnvironmentAttention
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "fc") var fc: [Module]

    init(width: Int, conditionWidth: Int) {
        _mha.wrappedValue = NFKSPAR3DEnvironmentAttention(width: width, conditionWidth: conditionWidth)
        _norm1.wrappedValue = NFKLayerNorm(dimensions: width)
        _norm2.wrappedValue = NFKLayerNorm(dimensions: width)
        _fc.wrappedValue = [NFKTrainingLinear(width, width), NFKTripoPlaceholder(), NFKTrainingLinear(width, width)]
    }

    /// - Parameters:
    ///   - x: `[N, directions, width]`.
    ///   - conditioning: `[N, 1, conditionWidth]`.
    func callAsFunction(_ x: MLXArray, conditioning: MLXArray) -> MLXArray {
        let attended = norm1(mha(conditioning) + x)
        return norm2(NFKSF3DLayers.run(fc, attended, activation: relu) + attended)
    }
}

/// `network`: the RENI++ attention decoder, a projection of the encoded directions, the layers, and a
/// projection to RGB through the exponential.
final class NFKSPAR3DEnvironmentDecoder: Module {
    @ModuleInfo(key: "residual_projection") var residualProjection: Linear
    @ModuleInfo(key: "layers") var layers: [NFKSPAR3DEnvironmentLayer]
    @ModuleInfo(key: "fc") var fc: Linear

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        let width = configuration.environmentWidth
        let conditionWidth = configuration.environmentLatents * 3
        _residualProjection.wrappedValue = NFKTrainingLinear(NFKSPAR3DEnvironmentField.encodedWidth(configuration), width)
        _layers.wrappedValue = (0 ..< configuration.environmentLayers).map { _ in
            NFKSPAR3DEnvironmentLayer(width: width, conditionWidth: conditionWidth)
        }
        _fc.wrappedValue = NFKTrainingLinear(width, 3)
    }

    func callAsFunction(_ directions: MLXArray, conditioning: MLXArray) -> MLXArray {
        var h = residualProjection(directions)
        for layer in layers {
            h = layer(h, conditioning: conditioning)
        }
        return exp(fc(h))
    }
}

/// `reni_env_map.field`: the RENI++ field with SO(2) equivariance about z, its latent code made invariant
/// by vector neurons and its directions encoded at two NeRF frequencies.
final class NFKSPAR3DEnvironmentField: Module {
    @ModuleInfo(key: "vn_proj_in") var vnProjIn: [Module]
    @ModuleInfo(key: "vn_invar") var vnInvar: NFKSPAR3DVectorInvariant
    @ModuleInfo(key: "network") var network: NFKSPAR3DEnvironmentDecoder

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        _vnProjIn.wrappedValue = [NFKTripoPlaceholder(), NFKSPAR3DVectorLinear(inputs: 1, outputs: 1)]
        _vnInvar.wrappedValue = NFKSPAR3DVectorInvariant(coordinates: 2)
        _network.wrappedValue = NFKSPAR3DEnvironmentDecoder(configuration)
    }

    /// The encoded direction's width: the inner products with the latents, the z component, and the length
    /// in the xy plane, each at two frequencies' sine and cosine, then the input.
    static func encodedWidth(_ configuration: NFKMLXSPAR3DConfiguration) -> Int { (configuration.environmentLatents + 2) * 5 }

    /// The radiance `[N, directions, 3]` toward `directions` `[directions, 3]` (z up) from latent codes
    /// `[N, latents, 3]` rotated by `rotation` `[N, 3, 3]`, before the scale.
    func callAsFunction(_ directions: MLXArray, latents: MLXArray, rotation: MLXArray) -> MLXArray {
        let batch = latents.dim(0)
        // `einsum("bik,blk->bli", R, Z)`.
        let rotated = matmul(latents, rotation.swappedAxes(-1, -2))
        let other = rotated[0..., 0..., 0 ..< 2]
        let projected = (vnProjIn[1] as! NFKSPAR3DVectorLinear)(other.expandedDimensions(axis: -2))
        let conditioning = concatenated([vnInvar(projected), rotated[0..., 0..., 2 ..< 3]], axis: -1)
            .reshaped([batch, 1, -1])
        let (dx, dy) = (directions[0..., 0], directions[0..., 1])
        let inner = other[0..., 0..., 0].expandedDimensions(axis: 1) * dx.reshaped([1, -1, 1])
            + other[0..., 0..., 1].expandedDimensions(axis: 1) * dy.reshaped([1, -1, 1])   // [N, directions, latents]
        let count = directions.dim(0)
        let invariant = broadcast(directions[0..., 2 ..< 3].expandedDimensions(axis: 0), to: [batch, count, 1])
        let length = broadcast(sqrt(dx * dx + dy * dy).reshaped([1, -1, 1]), to: [batch, count, 1])
        let directional = concatenated([inner, invariant, length], axis: -1)
        return network(NFKMLXSPAR3D.nerfEncoding(directional), conditioning: conditioning)
    }
}

/// `reni_env_map`: the field and the release's sample directions, the centers of a 64 × 128
/// equirectangular grid with z up.
final class NFKSPAR3DEnvironmentMap: Module {
    @ModuleInfo(key: "field") var field: NFKSPAR3DEnvironmentField
    @ModuleInfo(key: "sample_directions") var sampleDirections: MLXArray

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        _field.wrappedValue = NFKSPAR3DEnvironmentField(configuration)
        _sampleDirections.wrappedValue = MLXArray(NFKMLXSPAR3D.sampleDirections(resolution: configuration.environmentResolution))
            .reshaped([-1, 3])
    }
}

/// `global_estimator`: the `ReniLatentCodeEstimator`, two stride-2 3×3 convolutions over the three planes
/// stacked along the channels, a mean over the plane, and the latent code, rotation, and scale the
/// environment map reads.
final class NFKSPAR3DIlluminationEstimator: Module {
    @ModuleInfo(key: "layers") var layers: [Module]
    @ModuleInfo(key: "fc_latents") var fcLatents: Linear
    @ModuleInfo(key: "fc_rotations") var fcRotations: Linear
    @ModuleInfo(key: "fc_scale") var fcScale: Linear
    @ModuleInfo(key: "reni_env_map") var environmentMap: NFKSPAR3DEnvironmentMap

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        let reconstruction = configuration.reconstruction
        var sequence = [Module]()
        var inputs = reconstruction.tokenWidth * 3
        for _ in 0 ..< reconstruction.illuminationLayers {
            sequence.append(NFKConv2d(inputChannels: inputs, outputChannels: reconstruction.illuminationWidth, kernelSize: 3, stride: 2))
            sequence.append(NFKTripoPlaceholder())
            inputs = reconstruction.illuminationWidth
        }
        _layers.wrappedValue = sequence
        _fcLatents.wrappedValue = NFKTrainingLinear(reconstruction.illuminationWidth, configuration.environmentLatents * 3)
        _fcRotations.wrappedValue = NFKTrainingLinear(reconstruction.illuminationWidth, 6)
        _fcScale.wrappedValue = NFKTrainingLinear(reconstruction.illuminationWidth, 1)
        _environmentMap.wrappedValue = NFKSPAR3DEnvironmentMap(configuration)
    }
}

// MARK: - The three networks

/// SPAR3D's point diffusion model: its camera embedder, its modulated DINOv2, and the Point-E denoiser.
/// Introduced in InferKit 0.4.0.
public final class NFKMLXSPAR3DPointDiffusionNet: Module {
    @ModuleInfo(key: "pdiff_camera_embedder") var cameraEmbedder: NFKSF3DCameraEmbedder
    @ModuleInfo(key: "pdiff_image_tokenizer") var imageTokenizer: NFKSF3DImageTokenizer
    @ModuleInfo(key: "pdiff_backbone") var backbone: NFKSPAR3DPointDenoiser

    public let configuration: NFKMLXSPAR3DConfiguration

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        self.configuration = configuration
        _cameraEmbedder.wrappedValue = NFKSF3DCameraEmbedder(configuration.reconstruction)
        _imageTokenizer.wrappedValue = NFKSF3DImageTokenizer(configuration.reconstruction)
        _backbone.wrappedValue = NFKSPAR3DPointDenoiser(configuration)
    }

    /// The camera embedding `[N, modulationWidth]` that modulates the tokenizer.
    public func cameraEmbedding(batch: Int = 1) -> MLXArray {
        let reconstruction = configuration.reconstruction
        let embedding = cameraEmbedder(MLXArray(reconstruction.cameraCondition).reshaped([1, reconstruction.cameraInputs]))
        return broadcast(embedding, to: [batch, embedding.dim(1)])
    }

    /// The condition tokens `[N, grid² + 1, dinoWidth]` from conditioning images `[N, imageSize, imageSize, 3]`
    /// in 0...1.
    public func condition(_ images: MLXArray) -> MLXArray {
        imageTokenizer.model(images, condition: cameraEmbedding(batch: images.dim(0)))
    }

    /// The predicted noise `[N, count, channels]` for points in the diffusion space at the original process's
    /// `timesteps`, one a sample.
    public func denoise(_ points: MLXArray, timesteps: [Float], condition: MLXArray) -> MLXArray {
        backbone(points, timesteps: timesteps, condition: condition)
    }
}

/// SPAR3D's reconstruction network: Stable Fast 3D's with the point tokenizer, whose tokens follow the image
/// tokens as the backbone's cross tokens. Introduced in InferKit 0.4.0.
public final class NFKMLXSPAR3DNet: Module {
    @ModuleInfo(key: "camera_embedder") var cameraEmbedder: NFKSF3DCameraEmbedder
    @ModuleInfo(key: "image_tokenizer") var imageTokenizer: NFKSF3DImageTokenizer
    @ModuleInfo(key: "point_embedder") var pointEmbedder: NFKSPAR3DPointTokenizer
    @ModuleInfo(key: "tokenizer") var tokenizer: NFKSF3DTriplaneTokens
    @ModuleInfo(key: "backbone") var backbone: NFKSF3DBackbone
    @ModuleInfo(key: "post_processor") var postProcessor: NFKSF3DUpsampler
    @ModuleInfo(key: "decoder") var decoder: NFKSF3DDecoder

    public let configuration: NFKMLXSPAR3DConfiguration

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        self.configuration = configuration
        let reconstruction = configuration.reconstruction
        _cameraEmbedder.wrappedValue = NFKSF3DCameraEmbedder(reconstruction)
        _imageTokenizer.wrappedValue = NFKSF3DImageTokenizer(reconstruction)
        _pointEmbedder.wrappedValue = NFKSPAR3DPointTokenizer(configuration)
        _tokenizer.wrappedValue = NFKSF3DTriplaneTokens(reconstruction)
        _backbone.wrappedValue = NFKSF3DBackbone(reconstruction)
        _postProcessor.wrappedValue = NFKSF3DUpsampler(reconstruction)
        _decoder.wrappedValue = NFKSF3DDecoder(reconstruction)
    }

    /// The camera embedding `[N, modulationWidth]` that modulates the tokenizer.
    public func cameraEmbedding(batch: Int = 1) -> MLXArray {
        let reconstruction = configuration.reconstruction
        let embedding = cameraEmbedder(MLXArray(reconstruction.cameraCondition).reshaped([1, reconstruction.cameraInputs]))
        return broadcast(embedding, to: [batch, embedding.dim(1)])
    }

    /// The image tokens `[N, grid² + 1, dinoWidth]` from conditioning images `[N, imageSize, imageSize, 3]`
    /// in 0...1.
    public func imageTokens(_ images: MLXArray) -> MLXArray {
        imageTokenizer.model(images, condition: cameraEmbedding(batch: images.dim(0)))
    }

    /// The point tokens `[N, count, dinoWidth]` from points `[N, count, channels]`.
    public func pointTokens(_ points: MLXArray) -> MLXArray {
        pointEmbedder(points)
    }

    func pointTokens(_ points: MLXArray, observe: ((String, MLXArray) -> Void)?) -> MLXArray {
        pointEmbedder(points, observe: observe)
    }

    /// The backbone's triplane tokens `[N, 3 · planeSize², tokenWidth]` from image tokens and point tokens.
    public func triplaneTokens(imageTokens: MLXArray, pointTokens: MLXArray) -> MLXArray {
        backbone(tokenizer.tokens(batch: imageTokens.dim(0)), image: concatenated([imageTokens, pointTokens], axis: 1))
    }

    /// The scene codes `[N, 3, planeSize · factor, planeSize · factor, planeChannels]` from triplane tokens.
    public func sceneCodes(_ triplaneTokens: MLXArray) -> MLXArray {
        let batch = triplaneTokens.dim(0)
        let reconstruction = configuration.reconstruction
        let side = reconstruction.planeSize
        let upsampled = postProcessor(triplaneTokens.reshaped([batch * 3, side, side, reconstruction.tokenWidth]))
        return upsampled.reshaped([batch, 3, upsampled.dim(1), upsampled.dim(2), upsampled.dim(3)])
    }

    /// The three planes' bilinear samples at `positions` `[M, 3]` from one scene code, `[M, 3 · planeChannels]`.
    public func planeFeatures(_ positions: MLXArray, sceneCode: MLXArray) -> MLXArray {
        NFKSF3DTriplaneReading.planeFeatures(positions, sceneCode: sceneCode, radius: configuration.reconstruction.radius)
    }

    /// The density (after its exponential) and the vertex offset at `positions` `[M, 3]`.
    public func geometry(_ positions: MLXArray, sceneCode: MLXArray) -> (density: MLXArray, vertexOffset: MLXArray) {
        NFKSF3DTriplaneReading.geometry(planeFeatures(positions, sceneCode: sceneCode), heads: decoder.heads,
                                        densityBias: configuration.reconstruction.densityBias)
    }

    /// The albedo (after its sigmoid) and the unit perturbed normal at `positions` `[M, 3]`.
    public func surface(_ positions: MLXArray, sceneCode: MLXArray) -> (albedo: MLXArray, normal: MLXArray) {
        NFKSF3DTriplaneReading.surface(planeFeatures(positions, sceneCode: sceneCode), heads: decoder.heads)
    }
}

extension NFKMLXSPAR3DNet: NFKSF3DFieldDecoder {}

/// The materials the Alpha-CLIP estimator reads: each head's beta distribution, the roughness at its mean and
/// the metalness at its mode, `[N]` each. Introduced in InferKit 0.4.0.
public struct NFKMLXSPAR3DMaterials {
    public let roughness: MLXArray
    public let metallic: MLXArray
    public let roughnessAlpha: MLXArray
    public let roughnessBeta: MLXArray
    public let metallicAlpha: MLXArray
    public let metallicBeta: MLXArray
}

/// SPAR3D's estimators: the Alpha-CLIP material estimator and the RENI++ illumination estimator.
/// Introduced in InferKit 0.4.0.
public final class NFKMLXSPAR3DEstimatorNet: Module {
    @ModuleInfo(key: "image_estimator") var imageEstimator: NFKSPAR3DImageEstimator
    @ModuleInfo(key: "global_estimator") var illuminationEstimator: NFKSPAR3DIlluminationEstimator

    public let configuration: NFKMLXSPAR3DConfiguration

    init(_ configuration: NFKMLXSPAR3DConfiguration) {
        self.configuration = configuration
        _imageEstimator.wrappedValue = NFKSPAR3DImageEstimator(configuration)
        _illuminationEstimator.wrappedValue = NFKSPAR3DIlluminationEstimator(configuration)
    }

    /// The Alpha-CLIP features `[N, embedDimensions]` of conditioning images `[N, side, side, 3]` and their
    /// masks `[N, side, side, 1]`: a bilinear resize of both to the tower's resolution, the image times the
    /// resized mask, OpenAI's normalization of the image, and the mask normalized about one half.
    public func imageFeatures(_ images: MLXArray, masks: MLXArray) -> MLXArray {
        let side = configuration.reconstruction.clip.imageResolution
        let joined = concatenated([images, masks], axis: -1)
        let rows = NFKMLXStableFast3D.bilinearMatrix(from: joined.dim(1), to: side)
        let columns = NFKMLXStableFast3D.bilinearMatrix(from: joined.dim(2), to: side)
        let resized = matmul(matmul(rows, joined.transposed(0, 3, 1, 2)), columns.transposed(1, 0)).transposed(0, 2, 3, 1)
        let alpha = resized[0..., 0..., 0..., 3 ..< 4]
        let mean = MLXArray([Float(0.48145466), 0.4578275, 0.40821073])
        let standardDeviation = MLXArray([Float(0.26862954), 0.26130258, 0.27577711])
        let color = (resized[0..., 0..., 0..., 0 ..< 3] * alpha - mean) / standardDeviation
        return imageEstimator.model.visual(color, alpha: (alpha - Float(0.5)) / Float(0.26))
    }

    /// The roughness and metalness of conditioning images `[N, side, side, 3]` and their masks
    /// `[N, side, side, 1]`.
    public func materials(_ images: MLXArray, masks: MLXArray) -> NFKMLXSPAR3DMaterials {
        materials(features: imageFeatures(images, masks: masks))
    }

    /// The materials the heads read from Alpha-CLIP features `[N, embedDimensions]`.
    public func materials(features: MLXArray) -> NFKMLXSPAR3DMaterials {
        let heads = imageEstimator.heads
        let roughness = heads.roughness.concentrations(features, bias: 1)
        let metallic = heads.metallic.concentrations(features, bias: 1)
        return NFKMLXSPAR3DMaterials(roughness: roughness.alpha / (roughness.alpha + roughness.beta),
                                     metallic: NFKMLXStableFast3D.betaMode(alpha: metallic.alpha, beta: metallic.beta),
                                     roughnessAlpha: roughness.alpha, roughnessBeta: roughness.beta,
                                     metallicAlpha: metallic.alpha, metallicBeta: metallic.beta)
    }

    /// The pooled plane features `[N, illuminationWidth]` the latent code, rotation, and scale read from
    /// triplane tokens `[N, 3 · planeSize², tokenWidth]`.
    public func pooledPlanes(_ triplaneTokens: MLXArray) -> MLXArray {
        let reconstruction = configuration.reconstruction
        let batch = triplaneTokens.dim(0)
        let (side, width) = (reconstruction.planeSize, reconstruction.tokenWidth)
        // `[N, 3, C, H, W] → [N, 3·C, H, W]`: channel index plane · C + c.
        var h = triplaneTokens.reshaped([batch, 3, side, side, width]).transposed(0, 2, 3, 1, 4).reshaped([batch, side, side, 3 * width])
        for module in illuminationEstimator.layers {
            if let convolution = module as? Conv2d {
                h = relu(convolution(h))
            }
        }
        return h.mean(axes: [1, 2])
    }

    /// The environment map's latent code `[N, latents, 3]`, its rotation `[N, 3, 3]` with the release's output
    /// rotation applied, and its log scale `[N, 1]`, from pooled plane features.
    public func environmentCode(_ pooled: MLXArray) -> (latents: MLXArray, rotation: MLXArray, logScale: MLXArray) {
        let estimator = illuminationEstimator
        let latents = estimator.fcLatents(pooled).reshaped([pooled.dim(0), configuration.environmentLatents, 3])
        let rotation = matmul(NFKMLXSPAR3D.rotationFrom6D(estimator.fcRotations(pooled)), NFKMLXSPAR3D.outputRotation())
        return (latents, rotation, estimator.fcScale(pooled))
    }

    /// The equirectangular environment map `[N, resolution, 2 · resolution, 3]` (linear RGB, z up) the RENI++
    /// field gives for an environment code.
    public func environmentMap(latents: MLXArray, rotation: MLXArray, logScale: MLXArray) -> MLXArray {
        let map = illuminationEstimator.environmentMap
        let radiance = map.field(map.sampleDirections, latents: latents, rotation: rotation)
        let resolution = configuration.environmentResolution
        return (radiance * exp(logScale).reshaped([-1, 1, 1])).reshaped([latents.dim(0), resolution, resolution * 2, 3])
    }

    /// The environment map the illumination estimator reads from triplane tokens.
    public func illumination(_ triplaneTokens: MLXArray) -> MLXArray {
        let code = environmentCode(pooledPlanes(triplaneTokens))
        return environmentMap(latents: code.latents, rotation: code.rotation, logScale: code.logScale)
    }
}
