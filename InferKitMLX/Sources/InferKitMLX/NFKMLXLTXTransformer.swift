//
//  NFKMLXLTXTransformer.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXFast
import MLXNN

// The LTX-Video DiT (`LTXVideoTransformer3DModel`): the denoising transformer of the video-generation
// pipeline, the stage after the VAE. It operates on the VAE's latent tokens (a flattened spatiotemporal
// grid), conditioned on a text embedding (cross-attention) and a timestep (adaptive layer norm). Position
// is a 3D rotary embedding over the (frame, height, width) grid. This is the 2B model; the pipeline (a
// rectified-flow sampler) and the T5 text encoder are the remaining stages.
//
// For parity the text embedding is supplied directly (the caption projection is inside the DiT), so the
// transformer is validated in isolation, as the SD UNet is.

/// LTX DiT geometry. Defaults are the released 2B model.
public struct NFKMLXLTXTransformerConfiguration: Sendable {
    public var inChannels: Int
    public var heads: Int
    public var headDim: Int
    public var layers: Int
    public var crossAttentionDim: Int
    public var captionChannels: Int

    public init(inChannels: Int = 128, heads: Int = 32, headDim: Int = 64, layers: Int = 28,
                crossAttentionDim: Int = 2048, captionChannels: Int = 4096) {
        self.inChannels = inChannels
        self.heads = heads
        self.headDim = headDim
        self.layers = layers
        self.crossAttentionDim = crossAttentionDim
        self.captionChannels = captionChannels
    }

    public static let base = NFKMLXLTXTransformerConfiguration()

    public static let tiny = NFKMLXLTXTransformerConfiguration(
        inChannels: 16, heads: 2, headDim: 8, layers: 2, crossAttentionDim: 16, captionChannels: 32)

    var innerDim: Int { heads * headDim }
}

/// The sinusoidal timestep embedding diffusers' `Timesteps(256, flip_sin_to_cos, shift 0)` produces.
func ltxTimestepEmbedding(_ timesteps: MLXArray, channels: Int = 256) -> MLXArray {
    let half = channels / 2
    let exponent = -log(10000.0) * MLXArray(0 ..< half).asType(.float32) / Float(half)
    let emb = timesteps.reshaped([-1, 1]).asType(.float32) * NFKReferenceRounding.exponential(exponent).reshaped([1, -1])
    return concatenated([cos(emb), sin(emb)], axis: -1)                   // flip_sin_to_cos: cos first
}

/// The `AdaLayerNormSingle` timestep conditioning: a sinusoidal embedding through an MLP gives the
/// per-token modulation (`embedded_timestep`), and a SiLU + linear expands it into the six adaptive-norm
/// parameters each block uses.
final class NFKLTXTimeEmbed: Module {
    @ModuleInfo(key: "emb") var emb: NFKLTXTimestepMLP
    @ModuleInfo(key: "linear") var linear: Linear

    init(_ innerDim: Int) {
        _emb.wrappedValue = NFKLTXTimestepMLP(innerDim)
        _linear.wrappedValue = NFKTrainingLinear(innerDim, 6 * innerDim)
    }

    /// A timestep → `(temb [B, 6·inner], embedded [B, inner])`.
    func callAsFunction(_ timestep: MLXArray) -> (temb: MLXArray, embedded: MLXArray) {
        let embedded = emb(timestep)
        return (linear(silu(embedded)), embedded)
    }
}

/// `TimestepEmbedding`: linear, SiLU, linear over the sinusoidal timestep embedding.
final class NFKLTXTimestepMLP: Module {
    @ModuleInfo(key: "timestep_embedder") var embedder: NFKLTXLinearAct

    init(_ innerDim: Int) { _embedder.wrappedValue = NFKLTXLinearAct(256, innerDim, innerDim) }

    func callAsFunction(_ timestep: MLXArray) -> MLXArray { embedder(ltxTimestepEmbedding(timestep)) }
}

/// A `linear_1` → SiLU → `linear_2` block (the timestep embedder's shape).
final class NFKLTXLinearAct: Module {
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(_ inDim: Int, _ hidden: Int, _ outDim: Int) {
        _linear1.wrappedValue = NFKTrainingLinear(inDim, hidden)
        _linear2.wrappedValue = NFKTrainingLinear(hidden, outDim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { linear2(NFKReferenceRounding.silu(linear1(x))) }
}

/// The PixArt caption projection: `linear_1` → tanh-GELU → `linear_2`, mapping the text embedding to the
/// transformer width.
final class NFKLTXCaptionProjection: Module {
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(_ captionChannels: Int, _ innerDim: Int) {
        _linear1.wrappedValue = NFKTrainingLinear(captionChannels, innerDim)
        _linear2.wrappedValue = NFKTrainingLinear(innerDim, innerDim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { linear2(NFKReferenceRounding.geluTanh(linear1(x))) }
}

/// The 3D rotary position embedding over the (frame, height, width) latent grid.
struct NFKLTXRotary {
    let dim: Int
    let baseFrames: Float = 20, baseHeight: Float = 2048, baseWidth: Float = 2048
    let theta: Float = 10000.0

    /// `(cos, sin)` each `[1, frames·height·width, dim]` for the given latent grid and interpolation scale.
    func embedding(frames: Int, height: Int, width: Int, scale: (Float, Float, Float)) -> (MLXArray, MLXArray) {
        let sequence = frames * height * width
        // The grid coordinate of each token, scaled to the base resolution.
        var coordinates = [Float](repeating: 0, count: sequence * 3)
        var index = 0
        for f in 0 ..< frames {
            for h in 0 ..< height {
                for w in 0 ..< width {
                    coordinates[index * 3 + 0] = Float(f) * scale.0 / baseFrames
                    coordinates[index * 3 + 1] = Float(h) * scale.1 / baseHeight
                    coordinates[index * 3 + 2] = Float(w) * scale.2 / baseWidth
                    index += 1
                }
            }
        }
        let grid = coordinates.withUnsafeBufferPointer { MLXArray($0, [1, sequence, 3, 1]) }

        let count = dim / 6
        let ramp = MLXArray(0 ..< count).asType(.float32) / Float(max(count - 1, 1))
        var freqs = pow(MLXArray(theta), ramp) * (Float.pi / 2)          // [count]
        freqs = (grid * 2 - 1) * freqs.reshaped([1, 1, 1, count])         // [1, S, 3, count]
        let flattened = freqs.transposed(0, 1, 3, 2).reshaped([1, sequence, 3 * count])
        var cosFreqs = repeatedInterleave2(cos(flattened))               // [1, S, 6·count]
        var sinFreqs = repeatedInterleave2(sin(flattened))
        let padding = dim - 6 * count
        if padding > 0 {                                                 // the leading channels are unrotated
            cosFreqs = concatenated([MLXArray.ones([1, sequence, padding]), cosFreqs], axis: -1)
            sinFreqs = concatenated([MLXArray.zeros([1, sequence, padding]), sinFreqs], axis: -1)
        }
        return (cosFreqs, sinFreqs)
    }

    private func repeatedInterleave2(_ x: MLXArray) -> MLXArray {
        let (b, s, c) = (x.shape[0], x.shape[1], x.shape[2])
        return broadcast(x.reshaped([b, s, c, 1]), to: [b, s, c, 2]).reshaped([b, s, c * 2])
    }
}

/// Rotates adjacent channel pairs by the rotary `(cos, sin)`.
private func applyLTXRotary(_ x: MLXArray, _ rotary: (MLXArray, MLXArray)) -> MLXArray {
    let (cos, sin) = rotary
    let pairs = x.reshaped([x.shape[0], x.shape[1], -1, 2])
    let real = pairs[0..., 0..., 0..., 0], imaginary = pairs[0..., 0..., 0..., 1]
    let rotated = stacked([-imaginary, real], axis: -1).reshaped(x.shape)
    return x * cos + rotated * sin
}

/// LTX attention: query/key/value projections with an across-heads RMS norm on the query and key, an
/// optional rotary on both, and scaled dot-product attention. Self-attention rotates and reads itself;
/// cross-attention reads the text embedding and does not rotate.
final class NFKLTXAttention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]
    @ModuleInfo(key: "norm_q") var normQ: RMSNorm
    @ModuleInfo(key: "norm_k") var normK: RMSNorm

    let heads: Int
    let headDim: Int

    init(queryDim: Int, contextDim: Int, heads: Int, headDim: Int) {
        self.heads = heads
        self.headDim = headDim
        let inner = heads * headDim
        _toQ.wrappedValue = NFKTrainingLinear(queryDim, inner)
        _toK.wrappedValue = NFKTrainingLinear(contextDim, inner)
        _toV.wrappedValue = NFKTrainingLinear(contextDim, inner)
        _toOut.wrappedValue = [NFKTrainingLinear(inner, queryDim)]
        _normQ.wrappedValue = RMSNorm(dimensions: inner, eps: 1e-5)
        _normK.wrappedValue = RMSNorm(dimensions: inner, eps: 1e-5)
    }

    /// - Parameter bias: an additive attention bias broadcast over `[B, heads, queries, keys]`, which is
    ///   how the cross-attention masks the caption's padding.
    func callAsFunction(_ x: MLXArray, context: MLXArray?, rotary: (MLXArray, MLXArray)?,
                        bias: MLXArray? = nil) -> MLXArray {
        let kv = context ?? x
        var query = normQ(toQ(x))
        var key = normK(toK(kv))
        let value = toV(kv)
        if let rotary {
            query = applyLTXRotary(query, rotary)
            key = applyLTXRotary(key, rotary)
        }
        func split(_ t: MLXArray) -> MLXArray {
            t.reshaped([t.shape[0], t.shape[1], heads, headDim]).transposed(0, 2, 1, 3)
        }
        let (queries, keys, values) = (split(query), split(key), split(value))
        let scale = 1 / sqrt(Float(headDim))
        let attended = NFKMLXBlockedAttention.applies(to: queries, mask: bias)
            ? NFKMLXBlockedAttention.attention(queries: queries, keys: keys, values: values, scale: scale, mask: bias)
            : NFKMLXAttention.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: bias)
        let merged = attended.transposed(0, 2, 1, 3).reshaped([x.shape[0], x.shape[1], heads * headDim])
        return toOut[0](merged)
    }
}

/// The feed-forward: a tanh-GELU projection and a projection back.
final class NFKLTXFeedForward: Module {
    @ModuleInfo(key: "net") var net: [Module]                            // [proj(Linear), GELU marker, Linear]

    init(_ dim: Int) {
        _net.wrappedValue = [NFKLTXGEGLUProj(dim, dim * 4), NFKLTXActMarker(), NFKTrainingLinear(dim * 4, dim)]
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = (net[0] as! NFKLTXGEGLUProj)(x)
        h = geluApproximate(h)
        return (net[2] as! Linear)(h)
    }
}

/// The first feed-forward entry: a `proj` linear (diffusers' `GELU` module holds its linear under `proj`).
final class NFKLTXGEGLUProj: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    init(_ inDim: Int, _ outDim: Int) { _proj.wrappedValue = NFKTrainingLinear(inDim, outDim) }
    func callAsFunction(_ x: MLXArray) -> MLXArray { proj(x) }
}

/// A parameter-free marker occupying the activation's Sequential index.
final class NFKLTXActMarker: Module {}

/// One LTX transformer block: adaptive-norm self-attention with rotary, cross-attention to text, and an
/// adaptive-norm feed-forward. The six modulation parameters come from the timestep through the block's
/// own `scale_shift_table`.
final class NFKLTXBlock: Module {
    let norm1 = NFKLTXIdentityNorm()
    @ModuleInfo(key: "attn1") var attn1: NFKLTXAttention
    let norm2 = NFKLTXIdentityNorm()
    @ModuleInfo(key: "attn2") var attn2: NFKLTXAttention
    @ModuleInfo(key: "ff") var ff: NFKLTXFeedForward
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray

    init(_ c: NFKMLXLTXTransformerConfiguration) {
        _attn1.wrappedValue = NFKLTXAttention(queryDim: c.innerDim, contextDim: c.innerDim, heads: c.heads, headDim: c.headDim)
        _attn2.wrappedValue = NFKLTXAttention(queryDim: c.innerDim, contextDim: c.crossAttentionDim, heads: c.heads, headDim: c.headDim)
        _ff.wrappedValue = NFKLTXFeedForward(c.innerDim)
        _scaleShiftTable.wrappedValue = MLXArray.zeros([6, c.innerDim])
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray, temb: MLXArray, rotary: (MLXArray, MLXArray),
                        textBias: MLXArray? = nil) -> MLXArray {
        // temb is [B, 1, 6·inner], or [B, S, 6·inner] with a timestep per token; the block adds its table and
        // splits into the six modulation tensors.
        let ada = scaleShiftTable.reshaped([1, 1, 6, scaleShiftTable.shape[1]])
            + temb.reshaped([temb.shape[0], temb.shape[1], 6, -1])
        let shiftMSA = ada[0..., 0..., 0], scaleMSA = ada[0..., 0..., 1], gateMSA = ada[0..., 0..., 2]
        let shiftMLP = ada[0..., 0..., 3], scaleMLP = ada[0..., 0..., 4], gateMLP = ada[0..., 0..., 5]

        var hidden = x
        var normed = norm1(hidden) * (1 + scaleMSA) + shiftMSA
        hidden = hidden + attn1(normed, context: nil, rotary: rotary) * gateMSA
        hidden = hidden + attn2(hidden, context: context, rotary: nil, bias: textBias)
        normed = norm2(hidden) * (1 + scaleMLP) + shiftMLP
        return hidden + ff(normed) * gateMLP
    }
}

/// A parameter-free RMS/LayerNorm placeholder: the reference's affine-free norm carries no weights.
final class NFKLTXIdentityNorm {
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // The reference block norms are RMSNorm(elementwise_affine=false).
        x * rsqrt(x.square().mean(axis: -1, keepDims: true) + 1e-6)
    }
}

/// The LTX-Video DiT.
/// The LTX-Video 0.9.0 DiT: latent tokens and T5 caption states to a predicted velocity, over a
/// three-axis rotary on the latent grid. Introduced in InferKit 0.4.0.
public final class NFKMLXLTXTransformerNet: Module {
    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "time_embed") var timeEmbed: NFKLTXTimeEmbed
    @ModuleInfo(key: "caption_projection") var captionProjection: NFKLTXCaptionProjection
    @ModuleInfo(key: "transformer_blocks") var blocks: [NFKLTXBlock]
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray
    @ModuleInfo(key: "proj_out") var projOut: Linear

    /// The geometry the DiT was built at. Introduced in InferKit 0.4.0.
    public let configuration: NFKMLXLTXTransformerConfiguration
    let rotary: NFKLTXRotary

    /// Whether a block's activations are recomputed from its inputs in the backward pass rather than held
    /// from the forward one (gradient checkpointing, the trainer's `enable_gradient_checkpointing`). A
    /// training step then holds one block's activations at a time, at the cost of a second forward pass. The
    /// forward's values and the gradients are unchanged. Off by default.
    ///
    /// @discussion Each block runs as a custom function over its trainable arrays and its input whose
    /// backward reruns the block. The modulation, the projected text, the text bias, and the rotary tables
    /// the block reads depend on nothing a LoRA trains and enter as constants.
    ///
    /// Introduced in InferKit 0.4.0.
    public var recomputesBlocksInBackward = false

    /// A DiT at `c`, with random weights until ``NFKMLXLTXTransformer/loadWeights(into:from:)`` fills it.
    /// Introduced in InferKit 0.4.0.
    public init(_ c: NFKMLXLTXTransformerConfiguration) {
        configuration = c
        rotary = NFKLTXRotary(dim: c.innerDim)
        _projIn.wrappedValue = NFKTrainingLinear(c.inChannels, c.innerDim)
        _timeEmbed.wrappedValue = NFKLTXTimeEmbed(c.innerDim)
        _captionProjection.wrappedValue = NFKLTXCaptionProjection(c.captionChannels, c.innerDim)
        _blocks.wrappedValue = (0 ..< c.layers).map { _ in NFKLTXBlock(c) }
        _scaleShiftTable.wrappedValue = MLXArray.zeros([2, c.innerDim])
        _projOut.wrappedValue = NFKTrainingLinear(c.innerDim, c.inChannels)
    }

    /// Latent tokens `[B, S, inChannels]`, text `[B, L, captionChannels]`, a timestep, and the latent grid
    /// `(frames, height, width)` → the predicted velocity `[B, S, inChannels]`.
    ///
    /// `timestep` is `[B]`, one per clip, or `[B, S]`, one per token, as the trainer passes it with zero on
    /// the conditioning tokens; each token's modulation then reads its own.
    ///
    /// `textMask` `[B, L]` is 1 for a caption token and 0 for padding. The reference turns it into an
    /// additive `(1 − mask) · −10000` bias on the cross-attention, and so does this; nil attends to every
    /// caption position. Introduced in InferKit 0.4.0.
    public func callAsFunction(_ latent: MLXArray, text: MLXArray, timestep: MLXArray,
                        grid: (Int, Int, Int), ropeScale: (Float, Float, Float),
                        textMask: MLXArray? = nil) -> MLXArray {
        let rope = rotary.embedding(frames: grid.0, height: grid.1, width: grid.2, scale: ropeScale)
        var hidden = projIn(latent)
        let (temb, embedded) = timeEmbed(timestep.reshaped([-1]))
        let tembTokens = temb.reshaped([latent.shape[0], -1, temb.shape[temb.ndim - 1]])
        let context = captionProjection(text)
        let textBias = textMask.map {
            ((1 - $0.asType(.float32)) * -10000).reshaped([$0.dim(0), 1, 1, $0.dim(-1)]).asType(hidden.dtype)
        }
        for block in blocks {
            let run = { (x: MLXArray) in
                block(x, context: context, temb: tembTokens, rotary: rope, textBias: textBias)
            }
            hidden = recomputesBlocksInBackward
                ? NFKMLXCustomFunction.recomputed(block) { [run($0[0])] }([hidden])[0] : run(hidden)
        }
        let ada = scaleShiftTable.reshaped([1, 1, 2, configuration.innerDim])
            + embedded.reshaped([latent.shape[0], -1, 1, configuration.innerDim])
        let shift = ada[0..., 0..., 0], scale = ada[0..., 0..., 1]
        hidden = ltxLayerNorm(hidden) * (1 + scale) + shift
        return projOut(hidden)
    }
}

/// The final affine-free LayerNorm.
private func ltxLayerNorm(_ x: MLXArray) -> MLXArray {
    let mean = x.mean(axis: -1, keepDims: true)
    let variance = (x - mean).square().mean(axis: -1, keepDims: true)
    return (x - mean) * rsqrt(variance + 1e-6)
}

/// Weight loading for the LTX-Video DiT.
@objc(NFKMLXLTXTransformer)
public final class NFKMLXLTXTransformer: NSObject {

    /// A DiT at `configuration`, the released 0.9.0 geometry by default. Introduced in InferKit 0.4.0.
    public static func makeNet(_ configuration: NFKMLXLTXTransformerConfiguration = .base) -> NFKMLXLTXTransformerNet {
        NFKMLXLTXTransformerNet(configuration)
    }

    /// Loads a checkpoint (sharded diffusers safetensors). All weights are at most 2-D, so no transpose
    /// applies; the module keys mirror the reference's `LTXVideoTransformer3DModel`. Introduced in
    /// InferKit 0.4.0.
    public static func loadWeights(into net: NFKMLXLTXTransformerNet, from directory: URL) throws {
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, remap: remapReferenceKey)
        try NFKMLXWeights.apply(arrays, to: net)
    }

    /// Holds LoRA files beside `net`'s layers, unmerged, each at the strength in `strengths` at its index: the
    /// reader ``NFKMLXLTXVideoGenerator/backend(directoryURL:residency:adapterURLs:strengths:)`` holds its adapters
    /// with, for diffusers' layout, kohya's, and the trainer's (``NFKMLXLTXVideoGenerator/saveAdapters(of:to:)``).
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the counts differ, and `NFKMLXError.loRANotApplicable`
    ///   when an adapter does not fit the transformer.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func holdAdapters(at urls: [URL], strengths: [Float], in net: NFKMLXLTXTransformerNet) throws {
        try NFKMLXDiTAdapters.hold(NFKMLXDiTAdapters.adapters(urls, strengths: strengths.map { NSNumber(value: $0) }),
                                   in: net)
    }

    /// Loads a checkpoint one block at a time, packing each block's linear layers to `bits` as it arrives, so
    /// the float32 transformer is never resident whole. The layers outside the blocks keep the stored type.
    static func loadQuantizedWeights(into net: NFKMLXLTXTransformerNet, from directory: URL, bits: Int,
                                     groupSize: Int) throws {
        // Evaluating the whole network would materialize every block's initial weights, so the layers outside
        // the blocks are placed and evaluated by themselves, and each block on its own.
        let outside = try NFKMLXReleaseWeights.materializedArrays(
            inDirectory: directory, precision: .checkpoint, remap: { block(ofKey: $0) == nil ? $0 : nil })
        let provided = Set(outside.map(\.0))
        let missing = net.parameters().flattened().map(\.0)
            .filter { !$0.hasPrefix("transformer_blocks.") && !provided.contains($0) }
        guard missing.isEmpty else {
            throw NFKMLXError.weightsMismatch("the release lacks \(missing.count) transformer weight(s): "
                                              + missing.prefix(3).joined(separator: ", "))
        }
        net.update(parameters: ModuleParameters.unflattened(outside))
        eval(outside.map(\.1))
        for (index, layer) in net.blocks.enumerated() {
            let arrays = try NFKMLXReleaseWeights.materializedArrays(
                inDirectory: directory, precision: .checkpoint,
                remap: { key in block(ofKey: key).flatMap { $0.layer == index ? $0.name : nil } })
            try NFKMLXWeights.apply(arrays, to: layer, verifyShapes: true)
            try NFKMLXQuantization.quantize(module: layer, bits: bits, groupSize: groupSize)
            eval(layer)
        }
    }

    /// The block a released transformer key belongs to and its name inside the block, or nil for a key
    /// outside `transformer_blocks`.
    static func block(ofKey key: String) -> (layer: Int, name: String)? {
        NFKMLXLayerStream.layer(ofDecoderName: key, layersKey: "transformer_blocks")
    }

    /// The reference keys mirror the module names; finalized against the released checkpoint.
    static func remapReferenceKey(_ key: String) -> String? { key }

    /// The DiT geometry a diffusers `transformer/config.json` describes. A release that patchifies its
    /// latent is refused. Introduced in InferKit 0.4.0.
    public static func configuration(fromHuggingFace url: URL) throws -> NFKMLXLTXTransformerConfiguration {
        try NFKMLXLTXVideoGenerator.transformerConfiguration(fromHuggingFace: url)
    }
}
