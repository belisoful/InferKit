//
//  NFKMLXSAM.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXNN

// Segment Anything: promptable segmentation. `NFKMLXSAMBackend` runs it as image → mask: a plate under
// `NFKInputImage` and a click point (the `NFKSAMPointKey` parameter, `[x, y]` in pixels; defaults to the
// image center) → a mask under `NFKOutputMask`. The pipeline is a ViT image encoder, a prompt encoder
// (point → sparse tokens), and a two-way-transformer mask decoder with a hypernetwork mask head.
// Tensors flow NHWC.
//
// Faithful to the reference pipeline end to end — verified at reference parity against the official
// `segment-anything` predictor (encoder seam cosine 0.999999999999; selected mask 0.999999999999 on
// `sam_vit_b`) by `NFKMLXReferenceParityTests`. SAM 2's Hiera encoder / video memory are future variants.

/// SAM dimensions. Defaults are a compact configuration; real SAM uses image 1024, embed 256.
public struct NFKMLXSAMConfiguration: Sendable {
    public var imageSize: Int = 256
    public var patchSize: Int = 16
    public var encoderEmbed: Int = 256
    public var encoderDepth: Int = 4
    public var encoderHeads: Int = 4
    public var embedDim: Int = 256                 // transformer / mask-embedding width
    public var decoderDepth: Int = 2
    public var decoderHeads: Int = 8
    public var numMaskTokens: Int = 4              // 3 multimask + 1
    /// The window size for windowed attention (blocks outside `globalAttnIndexes`).
    public var windowSize: Int = 14
    /// The encoder blocks that use global attention (all others are windowed).
    public var globalAttnIndexes: [Int] = [2, 5, 8, 11]
    /// The epsilon of the two-way transformer's four per-block layer norms. `segment-anything` builds them with
    /// PyTorch's default, 1e-5; transformers builds them with `mask_decoder_config.layer_norm_eps`, 1e-6 in every
    /// release, and its reader sets that value. Introduced in InferKit 0.4.0.
    public var decoderNormEpsilon: Float = 1e-5
    public init() {}
    var grid: Int { imageSize / patchSize }

    /// The released `sam_vit_b` geometry.
    public static var vitB: NFKMLXSAMConfiguration {
        var configuration = NFKMLXSAMConfiguration()
        configuration.imageSize = 1024
        configuration.encoderEmbed = 768
        configuration.encoderDepth = 12
        configuration.encoderHeads = 12
        return configuration
    }

    /// The released `sam_vit_l` geometry: a 1024-wide, 24-block encoder with global attention every
    /// sixth block. The prompt encoder and mask decoder are the same in every size.
    public static var vitL: NFKMLXSAMConfiguration {
        var configuration = vitB
        configuration.encoderEmbed = 1024
        configuration.encoderDepth = 24
        configuration.encoderHeads = 16
        configuration.globalAttnIndexes = [5, 11, 17, 23]
        return configuration
    }

    /// The released `sam_vit_h` geometry, the original release's default: a 1280-wide, 32-block
    /// encoder with global attention every eighth block.
    public static var vitH: NFKMLXSAMConfiguration {
        var configuration = vitB
        configuration.encoderEmbed = 1280
        configuration.encoderDepth = 32
        configuration.encoderHeads = 16
        configuration.globalAttnIndexes = [7, 15, 23, 31]
        return configuration
    }
}

/// Random Fourier positional encoding of 2-D coordinates in `0...1`.
final class NFKSAMPositionEncoding: Module {
    @ModuleInfo(key: "gaussian") var gaussian: MLXArray     // [2, dim/2]

    init(dim: Int) {
        _gaussian.wrappedValue = MLXArray.zeros([2, dim / 2])
    }

    /// `coords` `[..., 2]` in `0...1` → `[..., dim]`. With a float32 table the projection, the `2π` scaling, and
    /// the sine and cosine run in float64 on the CPU and round once, which holds them closer to the exact values
    /// than the reference's float32 arithmetic and the GPU's sine. With a half-precision table the coordinates
    /// round to its type first, as Sa2VA's SAM 2 casts them, and the product, the `2π` scaling, and each sine and
    /// cosine round in turn.
    func callAsFunction(_ coords: MLXArray) -> MLXArray {
        guard NFKReferenceRounding.isReduced(gaussian) else {
            let wide = MLX.subtract(MLX.multiply(coords.asType(.float64, stream: .cpu), MLXArray(float64: 2), stream: .cpu),
                                    MLXArray(float64: 1), stream: .cpu)
            let projected = MLX.matmul(wide, gaussian.asType(.float64, stream: .cpu), stream: .cpu)
            let scaled = MLX.multiply(projected, MLXArray(float64: 2 * Double.pi), stream: .cpu)
            return concatenated([MLX.sin(scaled, stream: .cpu), MLX.cos(scaled, stream: .cpu)], axis: -1, stream: .cpu)
                .asType(coords.dtype, stream: .cpu)
        }
        let projected = (2 * coords.asType(.float32) - 1).asType(gaussian.dtype).matmul(gaussian)
        let scaled = NFKReferenceRounding.scaled(projected, by: 2 * Float.pi)
        return concatenated([NFKReferenceRounding.wide(scaled) { sin($0) },
                             NFKReferenceRounding.wide(scaled) { cos($0) }], axis: -1)
    }

    /// The positional encoding of the `h × w` grid, flattened to `[1, h*w, dim]`.
    func grid(_ h: Int, _ w: Int) -> MLXArray {
        var coords = [Float](repeating: 0, count: h * w * 2)
        for y in 0 ..< h {
            for x in 0 ..< w {
                coords[(y * w + x) * 2] = (Float(x) + 0.5) / Float(w)
                coords[(y * w + x) * 2 + 1] = (Float(y) + 0.5) / Float(h)
            }
        }
        let array = coords.withUnsafeBufferPointer { MLXArray($0, [h * w, 2]) }
        return callAsFunction(array).reshaped([1, h * w, gaussian.shape[1] * 2])
    }
}

/// SAM's windowed multi-head attention with decomposed relative-position embeddings.
final class NFKSAMImageAttention: Module {
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "proj") var proj: Linear
    @ModuleInfo(key: "rel_pos_h") var relPosH: MLXArray
    @ModuleInfo(key: "rel_pos_w") var relPosW: MLXArray
    private let heads: Int

    init(dim: Int, heads: Int, inputSize: Int) {
        self.heads = heads
        _qkv.wrappedValue = NFKTrainingLinear(dim, dim * 3)
        _proj.wrappedValue = NFKTrainingLinear(dim, dim)
        _relPosH.wrappedValue = MLXArray.zeros([2 * inputSize - 1, dim / heads])
        _relPosW.wrappedValue = MLXArray.zeros([2 * inputSize - 1, dim / heads])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, h, w, c) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        let headDim = c / heads
        let scale = 1.0 / sqrtf(Float(headDim))

        let fused = qkv(x).reshaped([batch, h * w, 3, heads, headDim]).transposed(2, 0, 3, 1, 4)
            .reshaped([3, batch * heads, h * w, headDim])
        let q = fused[0], k = fused[1], v = fused[2]

        var attn = (q * scale).matmul(k.transposed(0, 2, 1))    // [batch*heads, h*w, h*w]
        attn = Self.addRelativePosition(attn, q: q, relPosH: relPosH, relPosW: relPosW, height: h, width: w)
        attn = softmax(attn, axis: -1)
        let out = attn.matmul(v).reshaped([batch, heads, h, w, headDim]).transposed(0, 2, 3, 1, 4).reshaped([batch, h, w, c])
        return proj(out)
    }

    /// Gathers `relPos` `[2·size-1, dim]` into `[size, size, dim]` by relative coordinate `i - j + size - 1`.
    static func relative(_ size: Int, _ relPos: MLXArray) -> MLXArray {
        let dim = relPos.shape[1]
        var index = [Int32](repeating: 0, count: size * size)
        for i in 0 ..< size {
            for j in 0 ..< size {
                index[i * size + j] = Int32(i - j + size - 1)
            }
        }
        return relPos.take(MLXArray(index), axis: 0).reshaped([size, size, dim])
    }

    /// Adds decomposed relative-position bias to the attention logits.
    static func addRelativePosition(_ attn: MLXArray, q: MLXArray, relPosH: MLXArray, relPosW: MLXArray,
                                    height: Int, width: Int) -> MLXArray {
        let batch = q.shape[0], dim = q.shape[2]
        let rh = relative(height, relPosH)                      // [h, h, dim]
        let rw = relative(width, relPosW)                       // [w, w, dim]
        let rq = q.reshaped([batch, height, width, dim])

        // relH[b,i,j,p] = Σc rq[b,i,j,c] · rh[i,p,c]; relW[b,i,j,p] = Σc rq[b,i,j,c] · rw[j,p,c].
        let relH = rq.transposed(1, 0, 2, 3)                    // [h, batch, w, dim]
            .matmul(rh.transposed(0, 2, 1).reshaped([height, 1, dim, height]))   // [h, batch, w, h]
            .transposed(1, 0, 2, 3)                             // [batch, h, w, h]
        let relW = rq.transposed(2, 0, 1, 3)                    // [w, batch, h, dim]
            .matmul(rw.transposed(0, 2, 1).reshaped([width, 1, dim, width]))     // [w, batch, h, w]
            .transposed(1, 2, 0, 3)                             // [batch, h, w, w]

        let biased = attn.reshaped([batch, height, width, height, width])
            + relH[0..., 0..., 0..., 0..., .newAxis]
            + relW[0..., 0..., 0..., .newAxis, 0...]
        return biased.reshaped([batch, height * width, height * width])
    }
}

/// A SAM ViT block: norm → (windowed) attention → residual, norm → MLP → residual.
final class NFKSAMViTBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "attn") var attn: NFKSAMImageAttention
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "lin1") var lin1: Linear
    @ModuleInfo(key: "lin2") var lin2: Linear

    private let windowSize: Int

    init(dim: Int, heads: Int, windowSize: Int, gridSize: Int) {
        self.windowSize = windowSize
        _norm1.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        _attn.wrappedValue = NFKSAMImageAttention(dim: dim, heads: heads, inputSize: windowSize > 0 ? windowSize : gridSize)
        _norm2.wrappedValue = LayerNorm(dimensions: dim, eps: 1e-6)
        _lin1.wrappedValue = NFKTrainingLinear(dim, dim * 4)
        _lin2.wrappedValue = NFKTrainingLinear(dim * 4, dim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (h, w) = (x.shape[1], x.shape[2])
        var attended = norm1(x)
        var padded = (h, w)
        if windowSize > 0 {
            (attended, padded) = Self.partition(attended, windowSize)
        }
        attended = attn(attended)
        if windowSize > 0 {
            attended = Self.unpartition(attended, windowSize, padded: padded, original: (h, w))
        }
        let residual = x + attended
        return residual + lin2(NFKReferenceRounding.gelu(lin1(norm2(residual))))
    }

    /// Partitions `[B, H, W, C]` into `[B·nH·nW, ws, ws, C]`, zero-padding to a multiple of `ws`.
    static func partition(_ x: MLXArray, _ ws: Int) -> (MLXArray, (Int, Int)) {
        let (b, h, w, c) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        let padH = (ws - h % ws) % ws, padW = (ws - w % ws) % ws
        let xp = padH > 0 || padW > 0
            ? MLX.padded(x, widths: [IntOrPair((0, 0)), IntOrPair((0, padH)), IntOrPair((0, padW)), IntOrPair((0, 0))], mode: .constant)
            : x
        let (hp, wp) = (h + padH, w + padW)
        let windows = xp.reshaped([b, hp / ws, ws, wp / ws, ws, c]).transposed(0, 1, 3, 2, 4, 5)
            .reshaped([b * (hp / ws) * (wp / ws), ws, ws, c])
        return (windows, (hp, wp))
    }

    static func unpartition(_ windows: MLXArray, _ ws: Int, padded: (Int, Int), original: (Int, Int)) -> MLXArray {
        let (hp, wp) = padded
        let c = windows.shape[3]
        let batch = windows.shape[0] / ((hp / ws) * (wp / ws))
        let x = windows.reshaped([batch, hp / ws, wp / ws, ws, ws, c]).transposed(0, 1, 3, 2, 4, 5).reshaped([batch, hp, wp, c])
        return x[0..., 0 ..< original.0, 0 ..< original.1, 0...]
    }
}

/// The ViT image encoder with windowed/global attention and SAM's convolutional neck.
final class NFKSAMImageEncoder: Module {
    @ModuleInfo(key: "patch_embed") var patchEmbed: Conv2d
    @ModuleInfo(key: "pos_embed") var posEmbed: MLXArray
    @ModuleInfo(key: "blocks") var blocks: [NFKSAMViTBlock]
    @ModuleInfo(key: "neck_conv1") var neckConv1: Conv2d
    @ModuleInfo(key: "neck_ln1") var neckLN1: LayerNorm
    @ModuleInfo(key: "neck_conv2") var neckConv2: Conv2d
    @ModuleInfo(key: "neck_ln2") var neckLN2: LayerNorm

    init(_ c: NFKMLXSAMConfiguration) {
        _patchEmbed.wrappedValue = Conv2d(inputChannels: 3, outputChannels: c.encoderEmbed,
                                          kernelSize: IntOrPair(c.patchSize), stride: IntOrPair(c.patchSize))
        _posEmbed.wrappedValue = MLXArray.zeros([1, c.grid, c.grid, c.encoderEmbed])
        let global = Set(c.globalAttnIndexes)
        _blocks.wrappedValue = (0 ..< c.encoderDepth).map { index in
            NFKSAMViTBlock(dim: c.encoderEmbed, heads: c.encoderHeads,
                           windowSize: global.contains(index) ? 0 : c.windowSize, gridSize: c.grid)
        }
        // The reference's neck convolutions carry no bias (`nn.Conv2d(..., bias=False)`).
        _neckConv1.wrappedValue = Conv2d(inputChannels: c.encoderEmbed, outputChannels: c.embedDim,
                                         kernelSize: 1, bias: false)
        _neckLN1.wrappedValue = LayerNorm(dimensions: c.embedDim, eps: 1e-6)
        _neckConv2.wrappedValue = Conv2d(inputChannels: c.embedDim, outputChannels: c.embedDim,
                                         kernelSize: 3, padding: 1, bias: false)
        _neckLN2.wrappedValue = LayerNorm(dimensions: c.embedDim, eps: 1e-6)
    }

    /// `[1, imageSize, imageSize, 3]` → `[1, grid, grid, embedDim]`.
    func callAsFunction(_ image: MLXArray) -> MLXArray {
        var x = patchEmbed(image) + posEmbed                    // [1, grid, grid, encoderEmbed]
        for block in blocks { x = block(x) }
        return neckLN2(neckConv2(neckLN1(neckConv1(x))))
    }
}

/// The prompt encoder: a click point → sparse tokens; a default dense (no-mask) embedding.
/// The reference's `mask_downscaling`: two stride-2 convolutions, each normalized over channels and
/// activated, then a 1x1 projection to the embedding width. It takes a mask at four times the
/// feature grid, which is the resolution the decoder's own low-resolution output comes back at.
final class NFKSAMMaskEmbedding: Module {
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    init(embedDimensions: Int, maskChannels: Int = 16) {
        _conv1.wrappedValue = Conv2d(inputChannels: 1, outputChannels: maskChannels / 4,
                                     kernelSize: 2, stride: 2)
        _norm1.wrappedValue = LayerNorm(dimensions: maskChannels / 4, eps: 1e-6)
        _conv2.wrappedValue = Conv2d(inputChannels: maskChannels / 4, outputChannels: maskChannels,
                                     kernelSize: 2, stride: 2)
        _norm2.wrappedValue = LayerNorm(dimensions: maskChannels, eps: 1e-6)
        _convOut.wrappedValue = Conv2d(inputChannels: maskChannels, outputChannels: embedDimensions,
                                       kernelSize: 1)
    }

    func callAsFunction(_ mask: MLXArray) -> MLXArray {
        convOut(NFKReferenceRounding.gelu(norm2(conv2(NFKReferenceRounding.gelu(norm1(conv1(mask)))))))
    }
}

final class NFKSAMPromptEncoder: Module {
    @ModuleInfo(key: "position_encoding") var positionEncoding: NFKSAMPositionEncoding
    /// `[negative, positive, box top-left, box bottom-right]`, as the reference orders its four.
    @ModuleInfo(key: "point_embeddings") var pointEmbeddings: [MLXArray]
    @ModuleInfo(key: "not_a_point_embed") var notAPointEmbed: MLXArray
    @ModuleInfo(key: "no_mask_embed") var noMaskEmbed: MLXArray
    @ModuleInfo(key: "mask_embed") var maskEmbed: NFKSAMMaskEmbedding

    init(_ c: NFKMLXSAMConfiguration) {
        _positionEncoding.wrappedValue = NFKSAMPositionEncoding(dim: c.embedDim)
        _pointEmbeddings.wrappedValue = (0 ..< 4).map { _ in MLXArray.zeros([1, c.embedDim]) }
        _notAPointEmbed.wrappedValue = MLXArray.zeros([1, c.embedDim])
        _noMaskEmbed.wrappedValue = MLXArray.zeros([1, c.embedDim])
        _maskEmbed.wrappedValue = NFKSAMMaskEmbedding(embedDimensions: c.embedDim)
    }

    /// A box `(x1, y1, x2, y2)` in `0...1` → its two corner tokens `[1, 2, embedDim]`. The corners
    /// take the third and fourth point embeddings, which is what separates a box from a click.
    func sparse(box: (Float, Float, Float, Float)) -> MLXArray {
        let corners = [box.0, box.1, box.2, box.3].withUnsafeBufferPointer { MLXArray($0, [1, 2, 2]) }
        let encoded = positionEncoding(corners)                 // [1, 2, embedDim]
        let width = notAPointEmbed.shape[1]
        return encoded + concatenated([pointEmbeddings[2].reshaped([1, 1, width]),
                                       pointEmbeddings[3].reshaped([1, 1, width])], axis: 1)
    }

    /// A low-resolution mask prompt `[1, 4·grid, 4·grid, 1]` → the dense embedding
    /// `[1, grid, grid, embedDim]`, which replaces `dense(grid:)` when a caller supplies a mask.
    func dense(mask: MLXArray) -> MLXArray { maskEmbed(mask) }

    /// A point at normalized `(x, y)` with `positive` label → the sparse tokens `[1, 2, embedDim]`.
    /// The reference pads every point-only prompt with a second token — `not_a_point_embed`, its
    /// positional encoding zeroed — and the decoder is trained on that pair, so a lone click token
    /// shifts the attention it sees.
    func sparse(pointX: Float, pointY: Float, positive: Bool) -> MLXArray {
        sparse(points: [(pointX, pointY, positive ? 1 : 0)])
    }

    /// Several points at normalized `(x, y)` with their labels → the sparse tokens
    /// `[1, points + 1, embedDim]`.
    ///
    /// A label of `-1` marks a position the model is to ignore: it takes `not_a_point_embed` INSTEAD
    /// of its positional encoding, not in addition to it. A label of 0 or 1 is a negative or positive
    /// click, and adds that label's point embedding to the encoding. `padded` appends the reference's
    /// trailing ignored point, which it adds whenever no box accompanies the clicks.
    func sparse(points: [(x: Float, y: Float, label: Int)], padded: Bool = true) -> MLXArray {
        let width = notAPointEmbed.shape[1]
        let padding = notAPointEmbed.reshaped([1, 1, width])
        var tokens = points.map { point -> MLXArray in
            guard point.label >= 0 else { return padding }
            let coords = [point.x, point.y].withUnsafeBufferPointer { MLXArray($0, [1, 1, 2]) }
            return positionEncoding(coords) + pointEmbeddings[point.label]
        }
        if padded {
            tokens.append(padding)
        }
        return concatenated(tokens, axis: 1)
    }

    /// The default dense embedding `[1, grid, grid, embedDim]` for "no mask input".
    func dense(grid: Int) -> MLXArray {
        broadcast(noMaskEmbed.reshaped([1, 1, 1, noMaskEmbed.shape[1]]),
                  to: [1, grid, grid, noMaskEmbed.shape[1]])
    }
}

/// Downsampled multi-head attention used in the mask decoder's two-way transformer.
final class NFKSAMAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    let heads: Int

    init(dim: Int, heads: Int, downsample: Int = 1) {
        self.heads = heads
        let inner = dim / downsample
        _qProj.wrappedValue = NFKTrainingLinear(dim, inner)
        _kProj.wrappedValue = NFKTrainingLinear(dim, inner)
        _vProj.wrappedValue = NFKTrainingLinear(dim, inner)
        _outProj.wrappedValue = NFKTrainingLinear(inner, dim)
    }

    func callAsFunction(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
        let batch = q.shape[0]
        let inner = qProj.weight.shape[0]
        let headDim = inner / heads
        func split(_ x: MLXArray, _ proj: Linear) -> MLXArray {
            proj(x).reshaped([batch, x.shape[1], heads, headDim]).transposed(0, 2, 1, 3)
        }
        let qh = split(q, qProj), kh = split(k, kProj), vh = split(v, vProj)
        let attended: MLXArray
        if NFKReferenceRounding.isReduced(qh) {
            attended = NFKReferenceRounding.flashAttention(queries: qh, keys: kh, values: vh,
                                                           scale: 1 / sqrtf(Float(headDim)), mask: nil)
        } else {
            attended = softmax(qh.matmul(kh.transposed(0, 1, 3, 2)) / sqrtf(Float(headDim)), axis: -1).matmul(vh)
        }
        return outProj(attended.transposed(0, 2, 1, 3).reshaped([batch, q.shape[1], inner]))
    }
}

/// One two-way block: token self-attention, token↔image cross-attention, and an MLP.
final class NFKSAMTwoWayBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: NFKSAMAttention
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "cross_token_image") var crossTokenImage: NFKSAMAttention
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: NFKSAMMLP
    @ModuleInfo(key: "norm3") var norm3: LayerNorm
    @ModuleInfo(key: "norm4") var norm4: LayerNorm
    @ModuleInfo(key: "cross_image_token") var crossImageToken: NFKSAMAttention

    let skipFirstLayerPE: Bool

    init(dim: Int, heads: Int, skipFirstLayerPE: Bool = false, normEpsilon: Float = 1e-5) {
        self.skipFirstLayerPE = skipFirstLayerPE
        _selfAttn.wrappedValue = NFKSAMAttention(dim: dim, heads: heads)
        _norm1.wrappedValue = NFKLayerNorm(dimensions: dim, eps: normEpsilon)
        _crossTokenImage.wrappedValue = NFKSAMAttention(dim: dim, heads: heads, downsample: 2)
        _norm2.wrappedValue = NFKLayerNorm(dimensions: dim, eps: normEpsilon)
        // The reference block's MLP widens to 2048 (`mlp_dim`), eight times the embedding.
        _mlp.wrappedValue = NFKSAMMLP(dim: dim, hidden: dim * 8, out: dim, layers: 2)
        _norm3.wrappedValue = NFKLayerNorm(dimensions: dim, eps: normEpsilon)
        _norm4.wrappedValue = NFKLayerNorm(dimensions: dim, eps: normEpsilon)
        _crossImageToken.wrappedValue = NFKSAMAttention(dim: dim, heads: heads, downsample: 2)
    }

    func callAsFunction(_ queries: MLXArray, _ keys: MLXArray, queryPE: MLXArray, keyPE: MLXArray) -> (MLXArray, MLXArray) {
        // The reference's first layer attends without positional terms and REPLACES the queries with the
        // attention output (`skip_first_layer_pe`) — no residual. Every later layer adds the PE and a
        // residual. Getting this wrong drifts every downstream mask just enough to flip near-tied IoU votes.
        var out: MLXArray
        if skipFirstLayerPE {
            out = selfAttn(queries, queries, queries)
        } else {
            let q = queries + queryPE
            out = queries + selfAttn(q, q, queries)
        }
        out = norm1(out)
        var q = out + queryPE
        var k = keys + keyPE
        out = norm2(out + crossTokenImage(q, k, keys))
        out = norm3(out + mlp(out))
        q = out + queryPE
        k = keys + keyPE
        let updatedKeys = norm4(keys + crossImageToken(k, q, out))
        return (out, updatedKeys)
    }
}

/// A small multi-layer perceptron (ReLU between layers).
final class NFKSAMMLP: Module {
    @ModuleInfo(key: "layers") var layers: [Linear]

    init(dim: Int, hidden: Int, out: Int, layers count: Int) {
        var linears = [Linear]()
        var input = dim
        for i in 0 ..< count {
            let output = i == count - 1 ? out : hidden
            linears.append(NFKTrainingLinear(input, output))
            input = output
        }
        _layers.wrappedValue = linears
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = x
        for (index, layer) in layers.enumerated() {
            y = layer(y)
            if index < layers.count - 1 { y = relu(y) }
        }
        return y
    }
}

/// The mask decoder: a two-way transformer, mask/IoU tokens, upscaling, and a hypernetwork mask head.
final class NFKSAMMaskDecoder: Module {
    @ModuleInfo(key: "iou_token") var iouToken: MLXArray
    @ModuleInfo(key: "mask_tokens") var maskTokens: MLXArray
    @ModuleInfo(key: "layers") var layers: [NFKSAMTwoWayBlock]
    @ModuleInfo(key: "final_attn") var finalAttn: NFKSAMAttention
    @ModuleInfo(key: "norm_final") var normFinal: LayerNorm
    @ModuleInfo(key: "up1") var up1: ConvTransposed2d
    @ModuleInfo(key: "up_ln") var upLN: LayerNorm
    @ModuleInfo(key: "up2") var up2: ConvTransposed2d
    @ModuleInfo(key: "hyper") var hyper: [NFKSAMMLP]
    @ModuleInfo(key: "iou_head") var iouHead: NFKSAMMLP

    private let numMaskTokens: Int

    init(_ c: NFKMLXSAMConfiguration) {
        numMaskTokens = c.numMaskTokens
        _iouToken.wrappedValue = MLXArray.zeros([1, c.embedDim])
        _maskTokens.wrappedValue = MLXArray.zeros([c.numMaskTokens, c.embedDim])
        _layers.wrappedValue = (0 ..< c.decoderDepth).map { index in
            NFKSAMTwoWayBlock(dim: c.embedDim, heads: c.decoderHeads, skipFirstLayerPE: index == 0,
                              normEpsilon: c.decoderNormEpsilon)
        }
        _finalAttn.wrappedValue = NFKSAMAttention(dim: c.embedDim, heads: c.decoderHeads, downsample: 2)
        _normFinal.wrappedValue = LayerNorm(dimensions: c.embedDim)
        _up1.wrappedValue = ConvTransposed2d(inputChannels: c.embedDim, outputChannels: c.embedDim / 4, kernelSize: 2, stride: 2)
        _upLN.wrappedValue = LayerNorm(dimensions: c.embedDim / 4, eps: 1e-6)
        _up2.wrappedValue = ConvTransposed2d(inputChannels: c.embedDim / 4, outputChannels: c.embedDim / 8, kernelSize: 2, stride: 2)
        _hyper.wrappedValue = (0 ..< c.numMaskTokens).map { _ in NFKSAMMLP(dim: c.embedDim, hidden: c.embedDim, out: c.embedDim / 8, layers: 3) }
        _iouHead.wrappedValue = NFKSAMMLP(dim: c.embedDim, hidden: c.embedDim, out: c.numMaskTokens, layers: 3)
    }

    /// Returns masks `[1, 4·grid, 4·grid, numMaskTokens]` and IoU scores `[1, numMaskTokens]`.
    func callAsFunction(_ image: MLXArray, imagePE: MLXArray, sparse: MLXArray) -> (masks: MLXArray, iou: MLXArray) {
        let (grid, dim) = (image.shape[1], image.shape[3])
        let tokens = concatenated([iouToken.reshaped([1, 1, dim]), maskTokens.reshaped([1, numMaskTokens, dim]), sparse], axis: 1)

        var queries = tokens
        var keys = image.reshaped([1, grid * grid, dim])
        for layer in layers {
            (queries, keys) = layer(queries, keys, queryPE: tokens, keyPE: imagePE)
        }
        let q = queries + tokens
        let k = keys + imagePE
        queries = normFinal(queries + finalAttn(q, k, keys))

        let iouOut = iouHead(queries[0..., 0])
        let maskTokenOut = queries[0..., 1 ..< (1 + numMaskTokens)]

        var upscaled = NFKReferenceRounding.gelu(upLN(up1(keys.reshaped([1, grid, grid, dim]))))
        upscaled = NFKReferenceRounding.gelu(up2(upscaled))                          // [1, 4·grid, 4·grid, dim/8]
        let (uh, uw, uc) = (upscaled.shape[1], upscaled.shape[2], upscaled.shape[3])

        var perMask = [MLXArray]()
        for i in 0 ..< numMaskTokens {
            perMask.append(hyper[i](maskTokenOut[0..., i]).reshaped([1, 1, uc]))
        }
        let weights = concatenated(perMask, axis: 1)            // [1, numMaskTokens, dim/8]
        let flatUpscaled = upscaled.reshaped([1, uh * uw, uc])
        let masks = weights.matmul(flatUpscaled.transposed(0, 2, 1))   // [1, numMaskTokens, uh*uw]
        return (masks.reshaped([1, numMaskTokens, uh, uw]).transposed(0, 2, 3, 1), iouOut)
    }
}

/// The full SAM model.
final class NFKMLXSAMNet: Module {
    @ModuleInfo(key: "image_encoder") var imageEncoder: NFKSAMImageEncoder
    @ModuleInfo(key: "prompt_encoder") var promptEncoder: NFKSAMPromptEncoder
    @ModuleInfo(key: "mask_decoder") var maskDecoder: NFKSAMMaskDecoder

    let configuration: NFKMLXSAMConfiguration

    init(_ configuration: NFKMLXSAMConfiguration) {
        self.configuration = configuration
        _imageEncoder.wrappedValue = NFKSAMImageEncoder(configuration)
        _promptEncoder.wrappedValue = NFKSAMPromptEncoder(configuration)
        _maskDecoder.wrappedValue = NFKSAMMaskDecoder(configuration)
    }

    /// Segments `image` `[1, imageSize, imageSize, 3]` around the normalized point `(x, y)`; returns a
    /// single-channel mask `[1, 4·grid, 4·grid, 1]` in `0...1` (the highest-IoU of the multimask outputs).
    func segment(_ image: MLXArray, pointX: Float, pointY: Float) -> MLXArray {
        sigmoid(maskLogits(image, pointX: pointX, pointY: pointY))
    }

    /// The mask logits ``segment(_:pointX:pointY:)`` squashes, `[1, 4·grid, 4·grid, 1]`.
    func maskLogits(_ image: MLXArray, pointX: Float, pointY: Float) -> MLXArray {
        let embedding = imageEncoder(image)
        let grid = embedding.shape[1]
        let imagePE = promptEncoder.positionEncoding.grid(grid, grid)
        let sparse = promptEncoder.sparse(pointX: pointX, pointY: pointY, positive: true)
        let dense = promptEncoder.dense(grid: grid)
        let (masks, iou) = maskDecoder(embedding + dense, imagePE: imagePE, sparse: sparse)

        // The reference's multimask output uses mask tokens 1...3 and picks the best by predicted IoU;
        // token 0 is the single-mask alternative and stays out of the comparison.
        let best = 1 + iou[0, 1...].argMax().item(Int.self)
        return masks[0..., 0..., 0..., best ..< (best + 1)]
    }
}

/// The point-prompt parameter key: `[x, y]` in pixels. Objective-C reads it as ``NFKMLXSAMParameterKey/point``.
public let NFKSAMPointKey = "samPoint"

/// The request-parameter keys the Segment Anything backends read: SAM, SAM 2, and the SAM 2 video tracker.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSAMParameterKey)
public final class NFKMLXSAMParameterKey: NSObject {
    /// The click on the object, as an `NSArray` of two finite numbers `[x, y]` in pixels of the plate, or of
    /// a clip's first frame. The center is clicked when the request gives none, and a value of another form
    /// is refused. The Swift constant `NFKSAMPointKey` names the same key. Introduced in InferKit 0.4.0.
    @objc public static let point = NFKSAMPointKey

    /// The numbers under `key`, or nil when the request gives none.
    ///
    /// - Throws: ``NFKMLXError/unsupportedConfiguration(_:)`` naming `key` when the value is not an array of at
    ///   least `count` finite numbers.
    static func coordinates(_ request: NFKInferenceRequest, _ key: String, count: Int, form: String) throws -> [Float]? {
        guard let value = request.parameter(forKey: key) else {
            return nil
        }
        guard let numbers = value as? [NSNumber], numbers.count >= count,
              numbers.allSatisfy({ $0.doubleValue.isFinite }) else {
            throw NFKMLXError.unsupportedConfiguration("\(key) takes an array of \(count) finite numbers, \(form) in pixels")
        }
        return numbers.map(\.floatValue)
    }

    /// The click in `0...1` of a `width` × `height` image, clamped to it: the center when the request gives none.
    static func normalizedPoint(_ request: NFKInferenceRequest, width: Int, height: Int) throws -> (x: Float, y: Float) {
        guard let value = try coordinates(request, point, count: 2, form: "[x, y]"), width > 0, height > 0 else {
            return (0.5, 0.5)
        }
        return (min(max(value[0] / Float(width), 0), 1), min(max(value[1] / Float(height), 0), 1))
    }
}

/// The SAM geometry to build. `compact` is the small default that runs with random weights; `vitB`,
/// `vitL`, and `vitH` match the released `sam_vit_b`, `sam_vit_l`, and `sam_vit_h` checkpoints.
@objc(NFKMLXSAMVariant)
public enum NFKMLXSAMVariant: Int {
    case compact
    case vitB
    case vitL
    case vitH
}

/// Segment Anything as an InferKit backend, and its registration.
@objc(NFKMLXSAM)

public final class NFKMLXSAM: NSObject {

    @objc public static let modelName = "sam"

    static func makeNet(_ configuration: NFKMLXSAMConfiguration = NFKMLXSAMConfiguration()) -> NFKMLXSAMNet {
        NFKMLXSAMNet(configuration)
    }

    static func configuration(for variant: NFKMLXSAMVariant) -> NFKMLXSAMConfiguration {
        switch variant {
        case .compact: return NFKMLXSAMConfiguration()
        case .vitB: return .vitB
        case .vitL: return .vitL
        case .vitH: return .vitH
        }
    }

    /// Builds a SAM backend at a chosen geometry. A released checkpoint fits only its own size
    /// (`sam_vit_b` → `.vitB`, `sam_vit_l` → `.vitL`, `sam_vit_h` → `.vitH`);
    /// `.compact` is the small default that runs with random weights.
    @objc(backendWithVariant:weightsURL:error:)
    public static func backend(variant: NFKMLXSAMVariant, weightsURL: URL?) throws -> any NFKInferenceBackend {
        let net = NFKMLXSAMNet(configuration(for: variant))
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        return backend(net: net)
    }

    /// `net` behind the InferKit contract.
    static func backend(net: NFKMLXSAMNet) -> any NFKInferenceBackend {
        let holder = NFKMLXSAMHolder(net)
        var configuration = NFKMattingConfiguration()
        configuration.emitsMatte = true
        configuration.readsHint = false
        return NFKMLXMattingBackend(identifier: modelName, configuration: configuration,
                                    forwardParameterKeys: [NFKSAMPointKey]) { plate, _, request in
            let point = try NFKMLXSAMParameterKey.normalizedPoint(request, width: plate.shape[1], height: plate.shape[0])
            return holder.segment(plate, point: point)
        }
    }

    /// Builds a SAM segmentation backend directly from optional local weights — no registry required.
    /// A nil `weightsURL` builds random weights (`isReady` is true). The request supplies the plate
    /// under `NFKInputImage` and an optional point under `NFKSAMPointKey`.
    /// Run inference off the render thread.
    @objc(backendWithWeightsURL:error:)
    public static func backend(weightsURL: URL?) throws -> any NFKInferenceBackend {
        try backend(variant: .compact, weightsURL: weightsURL)
    }

    /// Downloads the checkpoint from Hugging Face, then builds at a chosen geometry — no registry
    /// required. A released checkpoint needs its own size (`.vitB`, `.vitL`, or `.vitH`).
    /// Blocking on the network; run off the render thread.
    @objc(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(variant: NFKMLXSAMVariant, repo: String, weightsPath: String,
                               revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(variant: variant, weightsURL: url)
        }
    }

    /// Downloads the checkpoint from Hugging Face, then builds — no registry required.
    /// Blocking on the network; run off the render thread.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try backend(variant: .compact, repo: repo, weightsPath: weightsPath, revision: revision,
                        cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// The asynchronous form of the variant download factory: downloads on a background queue, then
    /// builds and delivers the backend (or an error) to `completionHandler`.
    @objc(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(variant: NFKMLXSAMVariant, repo: String, weightsPath: String,
                               revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try backend(variant: variant, weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    /// The asynchronous form of the download factory: downloads on a background queue, then builds and
    /// delivers the backend (or an error) to `completionHandler`.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        backend(variant: .compact, repo: repo, weightsPath: weightsPath, revision: revision,
                cacheDirectoryURL: cacheDirectoryURL, completionHandler: completionHandler)
    }

    /// Registers SAM (`sam`) with `NFKMLXModelRegistry`, delegating to `backend(weightsURL:)`.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName) { weightsURL in try backend(weightsURL: weightsURL) }
    }

    static func loadWeights(into net: NFKMLXSAMNet, from url: URL,
                            remap: (String) -> String = remapReferenceKey) throws {
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: url)
        let raw = checkpoint.arrays
        let mapped = raw.map { key, value -> (String, MLXArray) in
            let name = remap(key)
            guard checkpoint.needsConvTranspose, value.ndim == 4 else { return (name, value) }
            // The ViT's positional embedding is already channels-last `[1, grid, grid, embed]`, so the
            // convolution transpose would scramble it.
            if name.hasSuffix("pos_embed") { return (name, value) }
            // The mask decoder upscales with transposed convolutions, which PyTorch stores as
            // `[in, out, kH, kW]` — a different axis order from a forward convolution's `[out, in, kH, kW]`.
            if name.hasSuffix("up1.weight") || name.hasSuffix("up2.weight") {
                return (name, value.transposed(1, 2, 3, 0))
            }
            return (name, value.transposed(0, 2, 3, 1))
        }
        try NFKMLXWeights.apply(mapped, to: net)
    }

    /// Maps a released `segment_anything` checkpoint's names onto this module's. The reference nests the
    /// encoder MLP under `mlp`, keeps the neck and output upscaling as `nn.Sequential` (so their layers are
    /// positional), routes the mask decoder's attention through a `transformer` submodule, and stores the
    /// prompt embeddings as `nn.Embedding` (hence the trailing `.weight`). The layouts agree; only the
    /// names differ.
    static func remapReferenceKey(_ key: String) -> String {
        var name = key

        // Image encoder.
        name = name.replacingOccurrences(of: "image_encoder.patch_embed.proj.", with: "image_encoder.patch_embed.")
        if name.hasPrefix("image_encoder.") {
            // The encoder inlines its MLP; the mask decoder keeps a nested one, so this must not apply there.
            name = name.replacingOccurrences(of: ".mlp.lin", with: ".lin")
        }
        for (index, replacement) in [("0", "neck_conv1"), ("1", "neck_ln1"), ("2", "neck_conv2"), ("3", "neck_ln2")] {
            name = name.replacingOccurrences(of: "image_encoder.neck.\(index).",
                                             with: "image_encoder.\(replacement).")
        }

        // Mask decoder: the two-way transformer is inlined here, so drop its level and rename the
        // cross-attention directions.
        name = name.replacingOccurrences(of: "mask_decoder.transformer.final_attn_token_to_image.",
                                         with: "mask_decoder.final_attn.")
        name = name.replacingOccurrences(of: "mask_decoder.transformer.norm_final_attn.",
                                         with: "mask_decoder.norm_final.")
        name = name.replacingOccurrences(of: "mask_decoder.transformer.layers.", with: "mask_decoder.layers.")
        name = name.replacingOccurrences(of: ".cross_attn_token_to_image.", with: ".cross_token_image.")
        name = name.replacingOccurrences(of: ".cross_attn_image_to_token.", with: ".cross_image_token.")
        name = name.replacingOccurrences(of: ".mlp.lin1.", with: ".mlp.layers.0.")
        name = name.replacingOccurrences(of: ".mlp.lin2.", with: ".mlp.layers.1.")
        for (index, replacement) in [("0", "up1"), ("1", "up_ln"), ("3", "up2")] {
            name = name.replacingOccurrences(of: "mask_decoder.output_upscaling.\(index).",
                                             with: "mask_decoder.\(replacement).")
        }
        name = name.replacingOccurrences(of: "mask_decoder.output_hypernetworks_mlps.", with: "mask_decoder.hyper.")
        name = name.replacingOccurrences(of: "mask_decoder.iou_prediction_head.", with: "mask_decoder.iou_head.")
        name = name.replacingOccurrences(of: "mask_decoder.iou_token.weight", with: "mask_decoder.iou_token")
        name = name.replacingOccurrences(of: "mask_decoder.mask_tokens.weight", with: "mask_decoder.mask_tokens")

        // Prompt encoder: embeddings rather than raw parameters in the reference.
        name = name.replacingOccurrences(of: "prompt_encoder.pe_layer.positional_encoding_gaussian_matrix",
                                         with: "prompt_encoder.position_encoding.gaussian")
        name = name.replacingOccurrences(of: "prompt_encoder.no_mask_embed.weight",
                                         with: "prompt_encoder.no_mask_embed")
        name = name.replacingOccurrences(of: "prompt_encoder.not_a_point_embed.weight",
                                         with: "prompt_encoder.not_a_point_embed")
        // The mask prompt's Sequential: 0 and 3 are the strided convolutions, 1 and 4 their
        // normalizations, 6 the projection; 2 and 5 are activations carrying nothing.
        for (slot, named) in [("0", "conv1"), ("1", "norm1"), ("3", "conv2"), ("4", "norm2"), ("6", "conv_out")] {
            name = name.replacingOccurrences(of: "prompt_encoder.mask_downscaling.\(slot).",
                                             with: "prompt_encoder.mask_embed.\(named).")
        }
        if name.hasPrefix("prompt_encoder.point_embeddings."), name.hasSuffix(".weight") {
            name = String(name.dropLast(".weight".count))
        }
        return name
    }
}

final class NFKMLXSAMHolder: @unchecked Sendable {
    let net: NFKMLXSAMNet
    init(_ net: NFKMLXSAMNet) { self.net = net }

    /// The size `ResizeLongestSide` gives a `height` × `width` image: the longer side becomes `longest`
    /// and the other keeps the aspect, rounded half up.
    static func preprocessSize(height: Int, width: Int, longest: Int) -> (height: Int, width: Int) {
        let scale = Double(longest) / Double(max(height, width))
        return (max(Int(Double(height) * scale + 0.5), 1), max(Int(Double(width) * scale + 0.5), 1))
    }

    /// Runs the plate through SAM as the reference's `SamPredictor` does.
    ///
    /// @discussion
    /// - `ResizeLongestSide` resizes the plate with Pillow's bilinear filter until its longer side is the
    ///   model's input size.
    /// - `preprocess` normalizes with the ImageNet statistics on the 0...255 scale, then zero-pads the
    ///   bottom and right to the input square.
    /// - The point scales with the plate and moves to its pixel's center.
    /// - `postprocess_masks` resizes the mask logits to the input square, crops the padding, and resizes
    ///   to the plate's size, both bilinear.
    func segment(_ plate: MLXArray, point: (x: Float, y: Float)) -> MLXArray {
        let (h, w) = (plate.shape[0], plate.shape[1])
        let size = net.configuration.imageSize
        let fitted = Self.preprocessSize(height: h, width: w, longest: size)
        let resized = NFKMLXImagePreparation.pillowResized(plate, height: fitted.height, width: fitted.width,
                                                           filter: .bilinear)
        let mean = MLXArray([Float(123.675), 116.28, 103.53])
        let standardDeviation = MLXArray([Float(58.395), 57.12, 57.375])
        let normalized = (resized.reshaped([1, fitted.height, fitted.width, 3]) * 255 - mean) / standardDeviation
        let square = NFKMLXImagePreparation.padded(normalized, bottom: size - fitted.height,
                                                   right: size - fitted.width, border: .zero)
        let logits = net.maskLogits(square,
                                    pointX: (point.x * Float(fitted.width) + 0.5) / Float(size),
                                    pointY: (point.y * Float(fitted.height) + 0.5) / Float(size))
        let padded = NFKMLXResample.resizeBilinear(logits, height: size, width: size)
        let cropped = padded[0..., 0 ..< fitted.height, 0 ..< fitted.width, 0...]
        let alpha = sigmoid(NFKMLXResample.resizeBilinear(cropped, height: h, width: w)).reshaped([h, w, 1])
        return concatenated([plate, alpha], axis: 2)
    }
}

// MARK: - The transformers release

extension NFKMLXSAM {
    /// The transformers releases' `model_type`.
    static let transformersModelTypes = ["sam"]

    /// The geometry of a transformers SAM release (`facebook/sam-vit-base`, `-large`, `-huge`), by its vision
    /// encoder's width in `config.json`.
    static func variant(transformersConfigURL url: URL) throws -> NFKMLXSAMVariant {
        guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any],
              let type = json["model_type"] as? String, transformersModelTypes.contains(type),
              let vision = json["vision_config"] as? [String: Any], let width = vision["hidden_size"] as? Int else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) is not a transformers SAM configuration")
        }
        switch width {
        case 768: return .vitB
        case 1024: return .vitL
        case 1280: return .vitH
        default: throw NFKMLXError.unsupportedConfiguration("SAM reads a ViT-B, ViT-L, or ViT-H encoder, not a width of \(width)")
        }
    }

    /// The two-way transformer's layer-norm epsilon a transformers SAM configuration names, or transformers'
    /// default, 1e-6.
    static func decoderNormEpsilon(transformersConfigURL url: URL) throws -> Float {
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        let decoder = json?["mask_decoder_config"] as? [String: Any]
        return (decoder?["layer_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6
    }

    /// The network of a transformers SAM release directory: `config.json` and `model.safetensors`.
    static func net(transformersDirectoryURL directory: URL) throws -> NFKMLXSAMNet {
        let url = directory.appendingPathComponent("config.json")
        var geometry = configuration(for: try variant(transformersConfigURL: url))
        geometry.decoderNormEpsilon = try decoderNormEpsilon(transformersConfigURL: url)
        let net = NFKMLXSAMNet(geometry)
        try loadWeights(into: net, from: directory.appendingPathComponent("model.safetensors")) {
            remapReferenceKey(referenceKey(transformers: $0))
        }
        return net
    }

    /// A transformers SAM release's name as `segment_anything` names the same tensor. The two hold the same
    /// layouts. transformers names the encoder's blocks `layers`, its neck's and the mask prompt's layers by
    /// role, the heads' first and last layers `proj_in` and `proj_out`, and keeps the position table outside the
    /// prompt encoder.
    static func referenceKey(transformers key: String) -> String {
        if key == "shared_image_embedding.positional_embedding" {
            return "prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"
        }
        var name = key
        func swap(_ pairs: [(String, String)]) {
            for (from, to) in pairs {
                name = name.replacingOccurrences(of: from, with: to)
            }
        }
        if name.hasPrefix("vision_encoder.") {
            swap([("vision_encoder.", "image_encoder."), (".patch_embed.projection.", ".patch_embed.proj."),
                  ("neck.conv1.", "neck.0."), ("neck.layer_norm1.", "neck.1."), ("neck.conv2.", "neck.2."),
                  ("neck.layer_norm2.", "neck.3."), (".layers.", ".blocks."), (".layer_norm1.", ".norm1."),
                  (".layer_norm2.", ".norm2.")])
        } else if name.hasPrefix("prompt_encoder.") {
            swap([(".point_embed.", ".point_embeddings."), (".mask_embed.conv1.", ".mask_downscaling.0."),
                  (".mask_embed.layer_norm1.", ".mask_downscaling.1."), (".mask_embed.conv2.", ".mask_downscaling.3."),
                  (".mask_embed.layer_norm2.", ".mask_downscaling.4."), (".mask_embed.conv3.", ".mask_downscaling.6.")])
        } else if name.hasPrefix("mask_decoder.") {
            swap([(".layer_norm_final_attn.", ".norm_final_attn."), (".layer_norm1.", ".norm1."), (".layer_norm2.", ".norm2."),
                  (".layer_norm3.", ".norm3."), (".layer_norm4.", ".norm4."), ("upscale_conv1.", "output_upscaling.0."),
                  ("upscale_layer_norm.", "output_upscaling.1."), ("upscale_conv2.", "output_upscaling.3.")])
            if name.hasPrefix("mask_decoder.iou_prediction_head.") || name.hasPrefix("mask_decoder.output_hypernetworks_mlps.") {
                swap([(".layers.0.", ".layers.1."), (".proj_in.", ".layers.0."), (".proj_out.", ".layers.2.")])
            }
        }
        return name
    }
}

extension NFKMLXSAMNet {
    /// What every box prompt on one image shares: the image's embedding with the no-mask embedding added, and
    /// the position encoding of its grid.
    func boxContext(_ image: MLXArray) -> (image: MLXArray, position: MLXArray) {
        let embedding = imageEncoder(image)
        let grid = embedding.dim(1)
        let context = (embedding + promptEncoder.dense(grid: grid), promptEncoder.positionEncoding.grid(grid, grid))
        eval(context.0, context.1)
        return context
    }

    /// The three multimask logits `[1, 4·grid, 4·grid, 3]` for a box `(x1, y1, x2, y2)` in the input square's
    /// pixels, its corners moved to their pixels' centers and divided by the input size, as transformers'
    /// `SamPromptEncoder` places them.
    func multimaskLogits(_ context: (image: MLXArray, position: MLXArray), box: (Float, Float, Float, Float)) -> MLXArray {
        let side = Float(configuration.imageSize)
        let sparse = promptEncoder.sparse(box: ((box.0 + 0.5) / side, (box.1 + 0.5) / side, (box.2 + 0.5) / side, (box.3 + 0.5) / side))
        let (masks, _) = maskDecoder(context.image, imagePE: context.position, sparse: sparse)
        return masks[0..., 0..., 0..., 1...]
    }
}
