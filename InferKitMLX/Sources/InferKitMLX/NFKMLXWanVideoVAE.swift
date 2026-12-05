//
//  NFKMLXWanVideoVAE.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXFast
import MLXNN

// The Wan 3D causal VAE (`AutoencoderKLWan`, Alibaba Wan), the autoencoder the Wan text-to-video model
// encodes into, and the last stage of the Wan pipeline. It is a CAUSAL 3D autoencoder that compresses a
// video 4× in time and 16× in space (an 8× spatial convolution stack plus a 2× pixel patchify).
//
// Unlike the LTX VAE (a clean full-clip causal forward), the Wan VAE runs a STATEFUL streaming loop: the
// encoder consumes the frames in chunks (1, then 4 at a time) and the decoder produces them one latent
// frame at a time, threading a per-convolution feature cache (`feat_cache`) that supplies each causal
// convolution's temporal context across chunk boundaries. The temporal up/downsampling happens ONLY on
// that cache path — a one-shot forward would skip it — so the streaming loop is reproduced faithfully.
//
// This is the Wan 2.2 residual VAE (`is_residual`, patch size 2): its down/up blocks carry an AvgDown3D /
// DupUp3D reshape shortcut, and the non-residual Wan 2.1 path is deliberately not implemented.

private let wanCacheFrames = 2

/// Wan VAE geometry. Defaults are the released Wan 2.2 TI2V-5B autoencoder.
public struct NFKMLXWanVAEConfiguration: Sendable {
    public var baseDim: Int
    public var decoderBaseDim: Int
    public var zDim: Int
    public var dimMult: [Int]
    public var numResBlocks: Int
    public var temporalDownsample: [Bool]
    public var patchSize: Int
    public var inChannels: Int
    /// Wan 2.2 uses residual down/up blocks (AvgDown3D / DupUp3D shortcuts); Wan 2.1 uses a flat
    /// down-block list and a halving upsampler.
    public var isResidual: Bool
    /// Whether every convolution is a single-frame one.
    ///
    /// @discussion Qwen-Image 2.1's autoencoder is this architecture specialized to one frame: its
    /// causal convolution subclasses `nn.Conv2d`, folds the temporal axis away, and refuses a feature
    /// cache, so its checkpoint's convolution weights are 4-D and every temporal kernel is 1. The
    /// temporal branches of the resamplers then never execute, because a single chunk leaves their
    /// cache slots empty.
    public var imageOnly: Bool

    public init(baseDim: Int = 160, decoderBaseDim: Int = 256, zDim: Int = 48,
                dimMult: [Int] = [1, 2, 4, 4], numResBlocks: Int = 2,
                temporalDownsample: [Bool] = [false, true, true], patchSize: Int = 2, inChannels: Int = 3,
                isResidual: Bool = true, imageOnly: Bool = false) {
        self.imageOnly = imageOnly
        self.baseDim = baseDim
        self.decoderBaseDim = decoderBaseDim
        self.zDim = zDim
        self.dimMult = dimMult
        self.numResBlocks = numResBlocks
        self.temporalDownsample = temporalDownsample
        self.patchSize = patchSize
        self.inChannels = inChannels
        self.isResidual = isResidual
    }

    public static let wan22 = NFKMLXWanVAEConfiguration()

    /// The Wan 2.1 autoencoder: 16 latent channels, no patchify, non-residual blocks.
    public static let wan21 = NFKMLXWanVAEConfiguration(
        baseDim: 96, decoderBaseDim: 96, zDim: 16, dimMult: [1, 2, 4, 4], numResBlocks: 2,
        temporalDownsample: [false, true, true], patchSize: 1, inChannels: 3, isResidual: false)

    public static let tiny = NFKMLXWanVAEConfiguration(
        baseDim: 8, decoderBaseDim: 8, zDim: 4, dimMult: [2, 2], numResBlocks: 1,
        temporalDownsample: [true], patchSize: 2, inChannels: 3)

    /// Qwen-Image 2.1's autoencoder: 64 latent channels over four spatial halvings, no patchify, and
    /// every convolution single-frame.
    public static let qwenImage21 = NFKMLXWanVAEConfiguration(
        baseDim: 96, decoderBaseDim: 144, zDim: 64, dimMult: [1, 2, 4, 8, 8], numResBlocks: 2,
        temporalDownsample: [false, true, true, true], patchSize: 1, inChannels: 4, isResidual: true,
        imageOnly: true)

    /// A small single-frame configuration in Qwen-Image's shape, for tests.
    public static let qwenImage21Tiny = NFKMLXWanVAEConfiguration(
        baseDim: 8, decoderBaseDim: 8, zDim: 4, dimMult: [2, 2], numResBlocks: 1,
        temporalDownsample: [true], patchSize: 1, inChannels: 4, isResidual: true, imageOnly: true)

    public static let tiny21 = NFKMLXWanVAEConfiguration(
        baseDim: 8, decoderBaseDim: 8, zDim: 4, dimMult: [1, 2], numResBlocks: 1,
        temporalDownsample: [true], patchSize: 1, inChannels: 3, isResidual: false)

    var temporalUpsample: [Bool] { temporalDownsample.reversed() }
    var patchedInChannels: Int { inChannels * patchSize * patchSize }
}

// MARK: Streaming cache

/// A decode carried across calls: the decoder's per-convolution cache after the latent frames decoded so far.
final class NFKWanDecodeStream {
    let cache = NFKWanCache()
}

/// A per-convolution feature cache. Each causal convolution has a slot holding the last frames of its
/// previous chunk's input; the slots persist across chunks while the index resets per chunk.
final class NFKWanCache {
    enum Entry { case empty, rep, frames(MLXArray) }
    var slots: [Int: Entry] = [:]
    var index = 0

    func resetIndex() { index = 0 }
    func next() -> Int { let i = index; index += 1; return i }
    func slot(_ i: Int) -> Entry { slots[i] ?? .empty }

    /// Stores `frames` in slot `i` as an evaluated copy, the reference's `clone()`. A slice shares its
    /// source's buffer, and an unevaluated copy reads it, so either would hold the convolution's whole
    /// chunk input until the chunk is evaluated.
    func store(_ i: Int, _ frames: MLXArray) {
        let copy = (frames * 1).asType(frames.dtype)
        eval(copy)
        slots[i] = .frames(copy)
    }

    /// The stored frames, evaluated with each chunk so the chunk's graph is released before the next.
    var heldFrames: [MLXArray] {
        slots.values.compactMap { if case .frames(let frames) = $0 { frames } else { nil } }
    }
}

/// Slices the last `n` frames off the time axis (axis 1) of an NDHWC tensor.
private func wanTail(_ x: MLXArray, _ n: Int) -> MLXArray {
    let t = x.dim(1)
    return x[0..., max(0, t - n)..., 0..., 0..., 0...]
}

// MARK: Layers

/// A causal 3D convolution (an `nn.Conv3d` subclass in the reference, so the weight is at `.weight`). The
/// temporal axis is left-padded (causal); the spatial axes are symmetric. The functional `conv3d` keeps
/// the weight under the module's own name, matching the checkpoint with no remap.
final class NFKWanCausalConv3d: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray

    let causalPad: Int                                                     // total left time-pad (2·padT)
    let spatialPad: Int
    /// The reference's image-only convolution, an `nn.Conv2d` that takes no feature cache.
    let imageOnly: Bool
    let strideT: Int

    init(_ inChannels: Int, _ outChannels: Int, kernel: (Int, Int, Int), stride: Int = 1,
         padTime: Int = 0, padSpatial: Int = 0, imageOnly: Bool = false) {
        // A single-frame release collapses every temporal kernel, pad, and stride to one, which is what
        // its 4-D convolution weights describe.
        self.imageOnly = imageOnly
        let kernelT = imageOnly ? 1 : kernel.0
        _weight.wrappedValue = MLXArray.zeros([outChannels, kernelT, kernel.1, kernel.2, inChannels])
        _bias.wrappedValue = MLXArray.zeros([outChannels])
        self.causalPad = imageOnly ? 0 : 2 * padTime
        self.spatialPad = padSpatial
        self.strideT = imageOnly ? 1 : stride
    }

    /// `x` NDHWC, `cache` the previous chunk's stored frames (or none). Prepends the cache and left-pads
    /// the remainder, so the temporal receptive field crosses the chunk boundary causally.
    func callAsFunction(_ x: MLXArray, cache: NFKWanCache.Entry) -> MLXArray {
        var prefix: MLXArray?
        var left = causalPad
        if case .frames(let c) = cache, left > 0 {
            prefix = c
            left -= c.dim(1)
        }
        return convolved(x, after: Self.leftPadded(prefix, frames: left, like: x))
    }

    /// A plain application (no caching), for the temporal resample convolutions the reference calls
    /// directly on an already-concatenated input.
    func plain(_ x: MLXArray) -> MLXArray {
        convolved(x, after: Self.leftPadded(nil, frames: causalPad, like: x))
    }

    /// `prefix` preceded by `frames` zero frames shaped as `x`'s, or nil where both are empty.
    private static func leftPadded(_ prefix: MLXArray?, frames: Int, like x: MLXArray) -> MLXArray? {
        guard frames > 0 else { return prefix }
        let zeros = MLXArray.zeros([x.dim(0), frames, x.dim(2), x.dim(3), x.dim(4)], dtype: x.dtype)
        return prefix.map { concatenated([zeros, $0], axis: 1) } ?? zeros
    }

    /// The convolution and its bias, accumulated in float32 and rounded once on a half-precision input, as
    /// torch's `conv3d` computes it.
    private func widened(_ x: MLXArray, _ convolution: (MLXArray, MLXArray) -> MLXArray) -> MLXArray {
        let bias = self.bias.reshaped([1, 1, 1, 1, -1])
        guard NFKReferenceRounding.isReduced(x) else { return convolution(x, weight) + bias }
        return (convolution(x.asType(.float32), weight.asType(.float32)) + bias.asType(.float32)).asType(x.dtype)
    }

    /// The convolution of `prefix` followed by `x` along time, the spatial padding applied by the
    /// convolution.
    ///
    /// @discussion MLX runs a 3-D convolution as one 2-D convolution per temporal tap, and each keeps its
    /// workspace until its command buffer completes: about 4 GB for one 3×3×3 convolution over four
    /// 240×416 frames of 192 channels. A stride-1 convolution over several output frames therefore runs
    /// and evaluates one output frame at a time, which computes every output element as the whole
    /// convolution does. Each output frame reads its input window as a view of `x` where the window lies
    /// past `prefix`, and is written into one output, so neither the joined input nor a second copy of
    /// the output is held.
    private func convolved(_ x: MLXArray, after prefix: MLXArray?) -> MLXArray {
        let padding = IntOrTriple((0, spatialPad, spatialPad))
        let kernelT = weight.dim(1)
        let lead = prefix?.dim(1) ?? 0
        let frames = lead + x.dim(1) - kernelT + 1
        guard strideT == 1, frames > 1 else {
            let h = prefix.map { concatenated([$0, x], axis: 1) } ?? x
            return widened(h) { conv3d($0, $1, stride: IntOrTriple((strideT, 1, 1)), padding: padding) }
        }
        func window(_ t: Int) -> MLXArray {
            guard let prefix, t < lead else { return x[0..., (t - lead) ..< (t - lead + kernelT)] }
            let head = prefix[0..., t ..< min(lead, t + kernelT)]
            let tail = t + kernelT - lead
            return tail > 0 ? concatenated([head, x[0..., 0 ..< tail]], axis: 1) : head
        }
        var out: MLXArray?
        for t in 0 ..< frames {
            let frame = widened(window(t)) { conv3d($0, $1, padding: padding) }
            if out == nil {
                var shape = frame.shape
                shape[1] = frames
                out = MLXArray.zeros(shape, dtype: frame.dtype)
            }
            out![0..., t ..< (t + 1)] = frame
            eval(out!)
        }
        return out!
    }
}

/// Runs a causal convolution through its cache slot: reads the previous chunk's frames, applies the
/// convolution, and stores this chunk's trailing frames.
func wanCausal(_ conv: NFKWanCausalConv3d, _ x: MLXArray, _ cache: NFKWanCache) -> MLXArray {
    // An image-only convolution keeps no frames: Qwen-Image 2.1's 1024 × 1024 decode would otherwise hold a
    // copy of every convolution's input until it ends.
    guard !conv.imageOnly else { return conv(x, cache: .empty) }
    let i = cache.next()
    var cacheX = wanTail(x, wanCacheFrames)
    if cacheX.dim(1) < 2, case .frames(let prev) = cache.slot(i) {
        cacheX = concatenated([wanTail(prev, 1), cacheX], axis: 1)
    }
    let out = conv(x, cache: cache.slot(i))
    cache.store(i, cacheX)
    return out
}

/// Wan's channel RMS normalization: `normalize(x)·√C·gamma`, an RMS over the channel axis.
final class NFKWanRMSNorm: Module {
    @ParameterInfo(key: "gamma") var gamma: MLXArray
    let scale: Float

    init(_ dim: Int) {
        _gamma.wrappedValue = MLXArray.ones([dim])
        self.scale = sqrt(Float(dim))
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        // The reference's `F.normalize(x) · scale · gamma`: the norm accumulated in float32 and rounded, a
        // half-precision divide, then the Python-float scale and the weight.
        if NFKReferenceRounding.isReduced(x) {
            let wide = x.asType(.float32)
            let norm = MLX.sqrt(sum(wide * wide, axis: -1, keepDims: true)).asType(x.dtype)
            let normalized = x / MLX.maximum(norm, MLXArray(Float(1e-12)).asType(x.dtype))
            return NFKReferenceRounding.scaled(normalized, by: scale) * gamma
        }
        let normed = x * rsqrt(sum(x * x, axis: -1, keepDims: true) + 1e-12)
        return normed * scale * gamma
    }
}

/// A residual block: `norm1 → SiLU → conv1 → norm2 → SiLU → conv2`, plus a 1×1 shortcut when the width
/// changes.
final class NFKWanResidualBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: NFKWanRMSNorm
    @ModuleInfo(key: "conv1") var conv1: NFKWanCausalConv3d
    @ModuleInfo(key: "norm2") var norm2: NFKWanRMSNorm
    @ModuleInfo(key: "conv2") var conv2: NFKWanCausalConv3d
    @ModuleInfo(key: "conv_shortcut") var convShortcut: NFKWanCausalConv3d?

    init(_ inDim: Int, _ outDim: Int, imageOnly: Bool = false) {
        _norm1.wrappedValue = NFKWanRMSNorm(inDim)
        _conv1.wrappedValue = NFKWanCausalConv3d(inDim, outDim, kernel: (3, 3, 3), padTime: 1,
                                                 padSpatial: 1, imageOnly: imageOnly)
        _norm2.wrappedValue = NFKWanRMSNorm(outDim)
        _conv2.wrappedValue = NFKWanCausalConv3d(outDim, outDim, kernel: (3, 3, 3), padTime: 1,
                                                 padSpatial: 1, imageOnly: imageOnly)
        _convShortcut.wrappedValue = inDim != outDim
            ? NFKWanCausalConv3d(inDim, outDim, kernel: (1, 1, 1), imageOnly: imageOnly) : nil
    }

    func callAsFunction(_ x: MLXArray, _ cache: NFKWanCache) -> MLXArray {
        let shortcut = convShortcut.map { wanCausal($0, x, cache) } ?? x
        var h: MLXArray? = wanCausal(conv1, Self.activated(norm1, x), cache)
        let activated = Self.activated(norm2, h!)
        // Released before the second convolution runs, so its buffer is not held beside that convolution's.
        h = nil
        return wanCausal(conv2, activated, cache) + shortcut
    }

    /// `silu(norm(x))`, computed and evaluated one frame at a time into one output.
    ///
    /// @discussion The norm reduces over the channel axis alone, so a frame at a time computes every
    /// element as the whole tensor does, and holds one frame's temporaries instead of the clip's.
    private static func activated(_ norm: NFKWanRMSNorm, _ x: MLXArray) -> MLXArray {
        let frames = x.dim(1)
        guard frames > 1 else { return NFKReferenceRounding.silu(norm(x)) }
        let out = MLXArray.zeros(x.shape, dtype: x.dtype)
        for t in 0 ..< frames {
            out[0..., t ..< (t + 1)] = NFKReferenceRounding.silu(norm(x[0..., t ..< (t + 1)]))
            eval(out)
        }
        return out
    }
}

/// The single-head causal self-attention over each frame's spatial map, used in the middle block.
final class NFKWanAttentionBlock: Module {
    @ModuleInfo(key: "norm") var norm: NFKWanRMSNorm
    @ModuleInfo(key: "to_qkv") var toQKV: Conv2d
    @ModuleInfo(key: "proj") var proj: Conv2d
    let dim: Int

    init(_ dim: Int) {
        self.dim = dim
        _norm.wrappedValue = NFKWanRMSNorm(dim)
        _toQKV.wrappedValue = NFKConv2d(inputChannels: dim, outputChannels: dim * 3, kernelSize: 1)
        _proj.wrappedValue = NFKConv2d(inputChannels: dim, outputChannels: dim, kernelSize: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3)
        let perFrame = x.reshaped([b * t, h, w, dim])
        let normed = norm(perFrame)
        let qkv = toQKV(normed).reshaped([b * t, h * w, 3 * dim])
        let q = qkv[0..., 0..., 0 ..< dim].expandedDimensions(axis: 1)
        let k = qkv[0..., 0..., dim ..< 2 * dim].expandedDimensions(axis: 1)
        let v = qkv[0..., 0..., 2 * dim ..< 3 * dim].expandedDimensions(axis: 1)
        let attended = NFKReferenceRounding.flashAttention(queries: q, keys: k, values: v,
                                                           scale: 1.0 / sqrt(Float(dim)), mask: nil)
        let out = proj(attended[0..., 0].reshaped([b * t, h, w, dim]))
        return out.reshaped([b, t, h, w, dim]) + x
    }
}

/// The middle block: a residual block, one attention block, and a second residual block.
final class NFKWanMidBlock: Module {
    @ModuleInfo(key: "attentions") var attentions: [NFKWanAttentionBlock]
    @ModuleInfo(key: "resnets") var resnets: [NFKWanResidualBlock]

    init(_ dim: Int, imageOnly: Bool = false) {
        _attentions.wrappedValue = [NFKWanAttentionBlock(dim)]
        _resnets.wrappedValue = [NFKWanResidualBlock(dim, dim, imageOnly: imageOnly),
                                 NFKWanResidualBlock(dim, dim, imageOnly: imageOnly)]
    }

    func callAsFunction(_ x: MLXArray, _ cache: NFKWanCache) -> MLXArray {
        var h = resnets[0](x, cache)
        h = attentions[0](h)
        h = resnets[1](h, cache)
        return h
    }
}

/// The cacheless average-pooling downsample shortcut (folds `factor_t × factor_s²` into the channel and
/// averages the groups).
private func wanAvgDown(_ x: MLXArray, factorT: Int, factorS: Int, outChannels: Int) -> MLXArray {
    let b = x.dim(0)
    var h = x
    let padT = (factorT - h.dim(1) % factorT) % factorT
    if padT > 0 {
        h = padded(h, widths: [IntOrPair(0), IntOrPair((padT, 0)), IntOrPair(0), IntOrPair(0), IntOrPair(0)])
    }
    let t = h.dim(1), height = h.dim(2), w = h.dim(3), c = h.dim(4)
    let tt = t / factorT, hh = height / factorS, ww = w / factorS
    // [B, tt, ft, hh, fs, ww, fs, C] -> [B, tt, hh, ww, C, ft, fs, fs]
    let grouped = h.reshaped([b, tt, factorT, hh, factorS, ww, factorS, c])
        .transposed(0, 1, 3, 5, 7, 2, 4, 6)
        .reshaped([b, tt, hh, ww, c * factorT * factorS * factorS])
    let groupSize = c * factorT * factorS * factorS / outChannels
    return NFKReferenceRounding.mean(grouped.reshaped([b, tt, hh, ww, outChannels, groupSize]), axis: -1,
                                     keepDims: false)
}

/// The cacheless duplicate-and-shuffle upsample shortcut (repeats the channel and interleaves it into the
/// frame and spatial axes).
private func wanDupUp(_ x: MLXArray, factorT: Int, factorS: Int, outChannels: Int, firstChunk: Bool) -> MLXArray {
    let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
    let repeats = outChannels * factorT * factorS * factorS / c
    let expanded = broadcast(x.expandedDimensions(axis: -1), to: [b, t, h, w, c, repeats])
        .reshaped([b, t, h, w, c * repeats])
    // [B, T, H, W, out, ft, fs, fs] -> [B, T, ft, H, fs, W, fs, out]
    var out = expanded.reshaped([b, t, h, w, outChannels, factorT, factorS, factorS])
        .transposed(0, 1, 5, 2, 6, 3, 7, 4)
        .reshaped([b, t * factorT, h * factorS, w * factorS, outChannels])
    if firstChunk {
        out = out[0..., (factorT - 1)..., 0..., 0..., 0...]
    }
    return out
}

/// The temporal/spatial resample with its cache logic. Spatial down is an asymmetric-pad stride-2
/// convolution; spatial up is a nearest interpolate + convolution; the temporal variants add a cached
/// `time_conv`.
final class NFKWanResample: Module {
    @ModuleInfo(key: "resample") var resample: [Module]                   // [pad/marker, Conv2d]
    @ModuleInfo(key: "time_conv") var timeConv: NFKWanCausalConv3d?
    let mode: String
    let dim: Int

    init(dim: Int, mode: String, upsampleOutDim: Int? = nil, imageOnly: Bool = false) {
        self.mode = mode
        self.dim = dim
        let outDim = upsampleOutDim ?? dim / 2
        switch mode {
        case "upsample2d", "upsample3d":
            _resample.wrappedValue = [Module(), NFKConv2d(inputChannels: dim, outputChannels: outDim, kernelSize: 3,
                                                          padding: 1)]
            _timeConv.wrappedValue = mode == "upsample3d"
                ? NFKWanCausalConv3d(dim, dim * 2, kernel: (3, 1, 1), padTime: 1, imageOnly: imageOnly) : nil
        case "downsample2d", "downsample3d":
            _resample.wrappedValue = [Module(), NFKConv2d(inputChannels: dim, outputChannels: dim, kernelSize: 3,
                                                          stride: 2)]
            _timeConv.wrappedValue = mode == "downsample3d"
                ? NFKWanCausalConv3d(dim, dim, kernel: (3, 1, 1), stride: 2, imageOnly: imageOnly) : nil
        default:
            _resample.wrappedValue = []
            _timeConv.wrappedValue = nil
        }
    }

    /// Applies the spatial resample convolution to each frame.
    ///
    /// @discussion Each frame is resampled, convolved, and evaluated on its own. MLX keeps a 3×3
    /// convolution's workspace until its command buffer completes, and the 2-D upsampler of a four-frame
    /// 480×832 chunk took about 6 GB that way with its frames as one batch.
    private func spatial(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), t = x.dim(1), c = x.dim(4)
        let frames = x.reshaped([b * t, x.dim(2), x.dim(3), c])
        let conv = resample[1] as! Conv2d
        let resampled = { (frames: MLXArray) -> MLXArray in
            self.mode.hasPrefix("downsample")
                ? padded(frames, widths: [IntOrPair(0), IntOrPair((0, 1)), IntOrPair((0, 1)), IntOrPair(0)])
                : NFKRealESRGANNet.upsampleNearest2x(frames)
        }
        let out: MLXArray
        if frames.dim(0) == 1 {
            out = conv(resampled(frames))
        } else {
            out = concatenated((0 ..< frames.dim(0)).map { i -> MLXArray in
                let frame = conv(resampled(frames[i ..< (i + 1)]))
                eval(frame)
                return frame
            }, axis: 0)
        }
        return out.reshaped([b, t, out.dim(1), out.dim(2), out.dim(3)])
    }

    func callAsFunction(_ x: MLXArray, _ cache: NFKWanCache) -> MLXArray {
        var h = x
        if mode == "upsample3d", let timeConv {
            let i = cache.next()
            if case .empty = cache.slot(i) {
                cache.slots[i] = .rep
            } else {
                let b = h.dim(0), c = h.dim(4), t = h.dim(1), height = h.dim(2), w = h.dim(3)
                // The trailing frames stored for the NEXT chunk: borrow the previous chunk's last frame
                // (or zeros in the Rep case) when this chunk has fewer than two.
                var cacheX = wanTail(h, wanCacheFrames)
                if cacheX.dim(1) < 2 {
                    switch cache.slot(i) {
                    case .frames(let prev): cacheX = concatenated([wanTail(prev, 1), cacheX], axis: 1)
                    case .rep: cacheX = concatenated([MLXArray.zeros(cacheX.shape, dtype: cacheX.dtype), cacheX], axis: 1)
                    case .empty: break
                    }
                }
                let conv: MLXArray
                if case .frames(let prev) = cache.slot(i) {
                    conv = timeConv(h, cache: .frames(prev))
                } else {
                    conv = timeConv.plain(h)                               // Rep: no cache prepend
                }
                cache.store(i, cacheX)
                // [B, T, H, W, 2C] -> split the doubled channel and interleave it as a new frame sub-axis.
                h = conv.reshaped([b, t, height, w, 2, c]).transposed(0, 1, 4, 2, 3, 5)
                    .reshaped([b, t * 2, height, w, c])
            }
        }
        h = spatial(h)
        if mode == "downsample3d", let timeConv {
            let i = cache.next()
            if case .empty = cache.slot(i) {
                cache.store(i, h)
            } else if case .frames(let prev) = cache.slot(i) {
                let cacheX = wanTail(h, 1)
                h = timeConv.plain(concatenated([wanTail(prev, 1), h], axis: 1))
                cache.store(i, cacheX)
            }
        }
        return h
    }
}

/// A residual down block: residual blocks and an optional downsampler, plus the AvgDown3D shortcut.
final class NFKWanResidualDownBlock: Module {
    @ModuleInfo(key: "avg_shortcut") var avgShortcut: NFKWanAvgShortcut
    @ModuleInfo(key: "resnets") var resnets: [NFKWanResidualBlock]
    @ModuleInfo(key: "downsampler") var downsampler: NFKWanResample?

    let factorT: Int
    let factorS: Int
    let outDim: Int

    init(_ inDim: Int, _ outDim: Int, numResBlocks: Int, temporalDownsample: Bool, downFlag: Bool,
         imageOnly: Bool = false) {
        self.factorT = temporalDownsample ? 2 : 1
        self.factorS = downFlag ? 2 : 1
        self.outDim = outDim
        _avgShortcut.wrappedValue = NFKWanAvgShortcut()
        var blocks: [NFKWanResidualBlock] = []
        var dim = inDim
        for _ in 0 ..< numResBlocks {
            blocks.append(NFKWanResidualBlock(dim, outDim, imageOnly: imageOnly))
            dim = outDim
        }
        _resnets.wrappedValue = blocks
        if downFlag {
            _downsampler.wrappedValue = NFKWanResample(
                dim: outDim, mode: temporalDownsample ? "downsample3d" : "downsample2d",
                imageOnly: imageOnly)
        } else {
            _downsampler.wrappedValue = nil
        }
    }

    func callAsFunction(_ x: MLXArray, _ cache: NFKWanCache) -> MLXArray {
        var h = x
        for resnet in resnets { h = resnet(h, cache) }
        if let downsampler { h = downsampler(h, cache) }
        return h + wanAvgDown(x, factorT: factorT, factorS: factorS, outChannels: outDim)
    }
}

/// A residual up block: an optional upsampler then residual blocks, plus the DupUp3D shortcut.
final class NFKWanResidualUpBlock: Module {
    @ModuleInfo(key: "avg_shortcut") var avgShortcut: NFKWanAvgShortcut?
    @ModuleInfo(key: "resnets") var resnets: [NFKWanResidualBlock]
    @ModuleInfo(key: "upsampler") var upsampler: NFKWanResample?

    let factorT: Int
    let factorS: Int
    let inDim: Int
    let outDim: Int

    init(_ inDim: Int, _ outDim: Int, numResBlocks: Int, temporalUpsample: Bool, upFlag: Bool,
         imageOnly: Bool = false) {
        self.factorT = temporalUpsample ? 2 : 1
        self.factorS = upFlag ? 2 : 1
        self.inDim = inDim
        self.outDim = outDim
        _avgShortcut.wrappedValue = upFlag ? NFKWanAvgShortcut() : nil
        var blocks: [NFKWanResidualBlock] = []
        var dim = inDim
        for _ in 0 ..< (numResBlocks + 1) {
            blocks.append(NFKWanResidualBlock(dim, outDim, imageOnly: imageOnly))
            dim = outDim
        }
        _resnets.wrappedValue = blocks
        if upFlag {
            _upsampler.wrappedValue = NFKWanResample(
                dim: outDim, mode: temporalUpsample ? "upsample3d" : "upsample2d",
                upsampleOutDim: outDim, imageOnly: imageOnly)
        } else {
            _upsampler.wrappedValue = nil
        }
    }

    func callAsFunction(_ x: MLXArray, _ cache: NFKWanCache, firstChunk: Bool) -> MLXArray {
        var h = x
        for resnet in resnets { h = resnet(h, cache) }
        if let upsampler { h = upsampler(h, cache) }
        if avgShortcut != nil {
            h = h + wanDupUp(x, factorT: factorT, factorS: factorS, outChannels: outDim, firstChunk: firstChunk)
        }
        return h
    }
}

/// A marker for the parameter-free AvgDown3D / DupUp3D shortcuts (they carry no weights).
final class NFKWanAvgShortcut: Module {}

/// A non-residual up block (Wan 2.1): residual blocks then an optional halving upsampler.
final class NFKWanUpBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [NFKWanResidualBlock]
    @ModuleInfo(key: "upsamplers") var upsamplers: [NFKWanResample]?

    init(_ inDim: Int, _ outDim: Int, numResBlocks: Int, temporalUpsample: Bool, upFlag: Bool,
         imageOnly: Bool = false) {
        var blocks: [NFKWanResidualBlock] = []
        var dim = inDim
        for _ in 0 ..< (numResBlocks + 1) {
            blocks.append(NFKWanResidualBlock(dim, outDim, imageOnly: imageOnly))
            dim = outDim
        }
        _resnets.wrappedValue = blocks
        _upsamplers.wrappedValue = upFlag
            ? [NFKWanResample(dim: outDim, mode: temporalUpsample ? "upsample3d" : "upsample2d",
                              imageOnly: imageOnly)] : nil
    }

    func callAsFunction(_ x: MLXArray, _ cache: NFKWanCache) -> MLXArray {
        var h = x
        for resnet in resnets { h = resnet(h, cache) }
        if let upsamplers { h = upsamplers[0](h, cache) }
        return h
    }
}

/// Runs one encoder down-block (residual stage, residual block, or resample).
private func wanEncBlock(_ m: Module, _ x: MLXArray, _ cache: NFKWanCache) -> MLXArray {
    if let b = m as? NFKWanResidualDownBlock { return b(x, cache) }
    if let b = m as? NFKWanResidualBlock { return b(x, cache) }
    if let b = m as? NFKWanResample { return b(x, cache) }
    return x
}

/// The Wan encoder (both the 2.2 residual and 2.1 non-residual paths).
final class NFKWanEncoder3d: Module {
    @ModuleInfo(key: "conv_in") var convIn: NFKWanCausalConv3d
    @ModuleInfo(key: "down_blocks") var downBlocks: [Module]
    @ModuleInfo(key: "mid_block") var midBlock: NFKWanMidBlock
    @ModuleInfo(key: "norm_out") var normOut: NFKWanRMSNorm
    @ModuleInfo(key: "conv_out") var convOut: NFKWanCausalConv3d

    init(_ config: NFKMLXWanVAEConfiguration, zDim: Int) {
        let dims = [1] + config.dimMult
        let base = config.baseDim
        let image = config.imageOnly
        _convIn.wrappedValue = NFKWanCausalConv3d(config.patchedInChannels, base * dims[0],
                                                  kernel: (3, 3, 3), padTime: 1, padSpatial: 1,
                                                  imageOnly: image)
        var blocks: [Module] = []
        let last = config.dimMult.count - 1
        for i in 0 ..< config.dimMult.count {
            if config.isResidual {
                blocks.append(NFKWanResidualDownBlock(
                    base * dims[i], base * dims[i + 1], numResBlocks: config.numResBlocks,
                    temporalDownsample: i != last ? config.temporalDownsample[i] : false,
                    downFlag: i != last, imageOnly: image))
            } else {
                var inDim = base * dims[i]
                for _ in 0 ..< config.numResBlocks {
                    blocks.append(NFKWanResidualBlock(inDim, base * dims[i + 1], imageOnly: image))
                    inDim = base * dims[i + 1]
                }
                if i != last {
                    blocks.append(NFKWanResample(dim: base * dims[i + 1],
                                                 mode: config.temporalDownsample[i] ? "downsample3d" : "downsample2d",
                                                 imageOnly: image))
                }
            }
        }
        _downBlocks.wrappedValue = blocks
        let outDim = base * dims[config.dimMult.count]
        _midBlock.wrappedValue = NFKWanMidBlock(outDim, imageOnly: image)
        _normOut.wrappedValue = NFKWanRMSNorm(outDim)
        _convOut.wrappedValue = NFKWanCausalConv3d(outDim, zDim, kernel: (3, 3, 3), padTime: 1,
                                                   padSpatial: 1, imageOnly: image)
    }

    func callAsFunction(_ x: MLXArray, _ cache: NFKWanCache) -> MLXArray {
        var h = wanCausal(convIn, x, cache)
        for block in downBlocks { h = wanEncBlock(block, h, cache) }
        h = midBlock(h, cache)
        h = NFKReferenceRounding.silu(normOut(h))
        return wanCausal(convOut, h, cache)
    }
}

/// The Wan decoder (both the 2.2 residual and 2.1 non-residual paths).
final class NFKWanDecoder3d: Module {
    @ModuleInfo(key: "conv_in") var convIn: NFKWanCausalConv3d
    @ModuleInfo(key: "mid_block") var midBlock: NFKWanMidBlock
    @ModuleInfo(key: "up_blocks") var upBlocks: [Module]
    @ModuleInfo(key: "norm_out") var normOut: NFKWanRMSNorm
    @ModuleInfo(key: "conv_out") var convOut: NFKWanCausalConv3d

    init(_ config: NFKMLXWanVAEConfiguration, zDim: Int) {
        let base = config.decoderBaseDim
        let dims = [config.dimMult.last!] + config.dimMult.reversed()
        let image = config.imageOnly
        _convIn.wrappedValue = NFKWanCausalConv3d(zDim, base * dims[0], kernel: (3, 3, 3), padTime: 1,
                                                  padSpatial: 1, imageOnly: image)
        _midBlock.wrappedValue = NFKWanMidBlock(base * dims[0], imageOnly: image)
        var blocks: [Module] = []
        let up = config.temporalUpsample
        let last = config.dimMult.count - 1
        for i in 0 ..< config.dimMult.count {
            let upFlag = i != last
            if config.isResidual {
                blocks.append(NFKWanResidualUpBlock(
                    base * dims[i], base * dims[i + 1], numResBlocks: config.numResBlocks,
                    temporalUpsample: upFlag ? up[i] : false, upFlag: upFlag, imageOnly: image))
            } else {
                // The non-residual upsampler halves the channels, so an inner stage's input is halved.
                let inDim = i > 0 ? base * dims[i] / 2 : base * dims[i]
                blocks.append(NFKWanUpBlock(
                    inDim, base * dims[i + 1], numResBlocks: config.numResBlocks,
                    temporalUpsample: upFlag ? up[i] : false, upFlag: upFlag, imageOnly: image))
            }
        }
        _upBlocks.wrappedValue = blocks
        let outDim = base * dims[config.dimMult.count]
        _normOut.wrappedValue = NFKWanRMSNorm(outDim)
        _convOut.wrappedValue = NFKWanCausalConv3d(outDim, config.patchedInChannels, kernel: (3, 3, 3),
                                                   padTime: 1, padSpatial: 1, imageOnly: image)
    }

    func callAsFunction(_ x: MLXArray, _ cache: NFKWanCache, firstChunk: Bool) -> MLXArray {
        // Each stage is evaluated before the next reads it, so a frame holds one stage's maps at a time.
        var h = wanCausal(convIn, x, cache)
        h = midBlock(h, cache)
        eval([h] + cache.heldFrames)
        let stripped = stripStart(frames: h.dim(1))
        for block in upBlocks[..<stripped] {
            h = Self.upBlock(block, h, cache, firstChunk: firstChunk)
            eval([h] + cache.heldFrames)
        }
        guard stripped < upBlocks.count else { return head(h, cache) }
        // Past the middle block an image-only decoder is local: 3×3 convolutions, per-pixel norms, nearest
        // upsampling, and the channel-to-space shortcut. So its last upsampling block and what follows run
        // over row strips, which Qwen-Image 2.1's 1024 × 1024 frame otherwise holds as 1.2 GB maps.
        let (height, width, channels) = (h.dim(2), h.dim(3), h.dim(4))
        let (scale, halo) = tailGeometry(from: stripped)
        let widest = upBlocks[stripped...].map(Self.outputChannels).max() ?? channels
        let rowBytes = scale * scale * width * widest * MemoryLayout<Float>.size
        let image = NFKMLXOrderedBlocks.rowStrips([h.reshaped([1, height, width, channels])], halo: halo,
                                                  scale: scale, bytesPerRow: rowBytes, evaluatingEach: true) { rows in
            var strip = rows[0].expandedDimensions(axis: 1)
            for block in upBlocks[stripped...] {
                strip = Self.upBlock(block, strip, cache, firstChunk: firstChunk)
            }
            return head(strip, cache)[0..., 0]
        }
        return image.expandedDimensions(axis: 1)
    }

    /// The output stage: the norm, SiLU, and the output convolution.
    private func head(_ h: MLXArray, _ cache: NFKWanCache) -> MLXArray {
        wanCausal(convOut, NFKReferenceRounding.silu(normOut(h)), cache)
    }

    /// The first up block that runs over row strips: the last that upsamples, for one frame of an
    /// image-only decoder; none otherwise.
    func stripStart(frames: Int) -> Int {
        guard frames == 1, convOut.imageOnly else { return upBlocks.count }
        return upBlocks.lastIndex(where: Self.upsamples) ?? upBlocks.count
    }

    /// The output rows per input row from up block `start` on, and the input rows an output row reads past
    /// its own: each convolution's reach (``NFKMLXOrderedBlocks/rowReach(kernel:inputChannels:outputChannels:)``)
    /// at its own resolution, through the residual blocks, the upsamplers, and the output convolution.
    func tailGeometry(from start: Int) -> (scale: Int, halo: Int) {
        var scale = 1
        var halo = 0.0
        for block in upBlocks[start...] {
            for resnet in Self.residualBlocks(block) {
                halo += Double(Self.reach(resnet.conv1) + Self.reach(resnet.conv2)) / Double(scale)
            }
            if let convolution = Self.upsampleConvolution(block) {
                scale *= 2
                halo += Double(NFKMLXOrderedBlocks.rowReach(convolution)) / Double(scale)
            }
        }
        halo += Double(Self.reach(convOut)) / Double(scale)
        return (scale, Int(halo.rounded(.up)))
    }

    private static func reach(_ convolution: NFKWanCausalConv3d) -> Int {
        let weight = convolution.weight                                    // [out, kT, kH, kW, in]
        return NFKMLXOrderedBlocks.rowReach(kernel: weight.dim(2), inputChannels: weight.dim(4),
                                            outputChannels: weight.dim(0))
    }

    private static func upsampleConvolution(_ block: Module) -> Conv2d? {
        let resample = (block as? NFKWanResidualUpBlock)?.upsampler ?? (block as? NFKWanUpBlock)?.upsamplers?.first
        return resample?.resample.last as? Conv2d
    }

    private static func upBlock(_ block: Module, _ h: MLXArray, _ cache: NFKWanCache, firstChunk: Bool) -> MLXArray {
        if let b = block as? NFKWanResidualUpBlock { return b(h, cache, firstChunk: firstChunk) }
        if let b = block as? NFKWanUpBlock { return b(h, cache) }
        return h
    }

    private static func upsamples(_ block: Module) -> Bool {
        (block as? NFKWanResidualUpBlock)?.upsampler != nil || (block as? NFKWanUpBlock)?.upsamplers != nil
    }

    private static func residualBlocks(_ block: Module) -> [NFKWanResidualBlock] {
        (block as? NFKWanResidualUpBlock)?.resnets ?? (block as? NFKWanUpBlock)?.resnets ?? []
    }

    private static func outputChannels(_ block: Module) -> Int {
        (block as? NFKWanResidualUpBlock)?.outDim ?? (block as? NFKWanUpBlock)?.resnets.last?.conv2.weight.dim(0) ?? 0
    }
}

/// The Wan 3D causal VAE.
public final class NFKMLXWanVideoVAENet: Module {
    @ModuleInfo(key: "encoder") var encoder: NFKWanEncoder3d
    @ModuleInfo(key: "quant_conv") var quantConv: NFKWanCausalConv3d
    @ModuleInfo(key: "post_quant_conv") var postQuantConv: NFKWanCausalConv3d
    @ModuleInfo(key: "decoder") var decoder: NFKWanDecoder3d

    public let configuration: NFKMLXWanVAEConfiguration
    public init(_ configuration: NFKMLXWanVAEConfiguration) {
        self.configuration = configuration
        _encoder.wrappedValue = NFKWanEncoder3d(configuration, zDim: configuration.zDim * 2)
        _quantConv.wrappedValue = NFKWanCausalConv3d(configuration.zDim * 2, configuration.zDim * 2,
                                                     kernel: (1, 1, 1), imageOnly: configuration.imageOnly)
        _postQuantConv.wrappedValue = NFKWanCausalConv3d(configuration.zDim, configuration.zDim,
                                                         kernel: (1, 1, 1), imageOnly: configuration.imageOnly)
        _decoder.wrappedValue = NFKWanDecoder3d(configuration, zDim: configuration.zDim)
    }

    /// Patchify an NDHWC video `[1, T, H, W, C]` by the spatial patch size into the channel axis.
    private func patchify(_ x: MLXArray) -> MLXArray {
        let p = configuration.patchSize
        guard p > 1 else { return x }
        let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
        // [B, T, h/p, ph, w/p, pw, C] -> [B, T, h/p, w/p, C·p·p], channel order (C, pw, ph) per the reference.
        return x.reshaped([b, t, h / p, p, w / p, p, c])
            .transposed(0, 1, 2, 4, 6, 5, 3)
            .reshaped([b, t, h / p, w / p, c * p * p])
    }

    private func unpatchify(_ x: MLXArray) -> MLXArray {
        let p = configuration.patchSize
        guard p > 1 else { return x }
        let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3)
        let c = x.dim(4) / (p * p)
        // Channel (C, pw, ph): ph pairs with height, pw with width, matching the reference's unpatchify.
        return x.reshaped([b, t, h, w, c, p, p])
            .transposed(0, 1, 2, 6, 3, 5, 4)
            .reshaped([b, t, h * p, w * p, c])
    }

    /// Encodes a video `[1, T, H, W, inChannels]` to the deterministic latent mean `[1, T', H', W', zDim]`.
    public func encode(_ video: MLXArray) -> MLXArray {
        let x = patchify(video)
        let frames = x.dim(1)
        let cache = NFKWanCache()
        let iterations = 1 + (frames - 1) / 4
        var chunks = [MLXArray]()
        for i in 0 ..< iterations {
            cache.resetIndex()
            let chunk = i == 0 ? x[0..., 0 ..< 1, 0..., 0..., 0...]
                               : x[0..., (1 + 4 * (i - 1)) ..< min(1 + 4 * i, frames), 0..., 0..., 0...]
            let encoded = encoder(chunk, cache)
            eval([encoded] + cache.heldFrames)
            chunks.append(encoded)
        }
        return quantConv(concatenated(chunks, axis: 1), cache: .empty)[0..., 0..., 0..., 0..., 0 ..< configuration.zDim]
    }

    /// The full pre-split moments (both mean and log-variance), for validation.
    public func encodeMoments(_ video: MLXArray) -> MLXArray {
        let x = patchify(video)
        let frames = x.dim(1)
        let cache = NFKWanCache()
        let iterations = 1 + (frames - 1) / 4
        var chunks = [MLXArray]()
        for i in 0 ..< iterations {
            cache.resetIndex()
            let chunk = i == 0 ? x[0..., 0 ..< 1, 0..., 0..., 0...]
                               : x[0..., (1 + 4 * (i - 1)) ..< min(1 + 4 * i, frames), 0..., 0..., 0...]
            let encoded = encoder(chunk, cache)
            eval([encoded] + cache.heldFrames)
            chunks.append(encoded)
        }
        return quantConv(concatenated(chunks, axis: 1), cache: .empty)
    }

    /// The decoder's first-frame stage outputs (conv_in, mid, up-block 0), for validation.
    public func decodeStages(_ latentFrame: MLXArray) -> (convIn: MLXArray, mid: MLXArray, up0: MLXArray) {
        let cache = NFKWanCache()
        let x = postQuantConv(latentFrame, cache: .empty)
        let convInOut = wanCausal(decoder.convIn, x, cache)
        let midOut = decoder.midBlock(convInOut, cache)
        let up0 = (decoder.upBlocks[0] as! NFKWanResidualUpBlock)(midOut, cache, firstChunk: true)
        return (convInOut, midOut, up0)
    }

    /// Decodes a latent `[1, T', H', W', zDim]` to a video `[1, T, H, W, inChannels]`, clamped to `-1...1`
    /// where `clamped`. DiffSynth-Studio's tiled decode clamps only the blended tiles.
    public func decode(_ latent: MLXArray, clamped: Bool = true) -> MLXArray {
        decode(latent, continuing: NFKWanDecodeStream(), clamped: clamped)
    }

    /// Decodes the latent frames after those `stream` has decoded, its causal cache carried from the last call, so
    /// a clip decoded a block at a time equals the clip decoded whole. As diffusers' `_decode` runs each call, the
    /// first frame of every call is decoded as a first chunk.
    func decode(_ latent: MLXArray, continuing stream: NFKWanDecodeStream, clamped: Bool = true) -> MLXArray {
        let frames = latent.dim(1)
        let cache = stream.cache
        let x = postQuantConv(latent, cache: .empty)
        var chunks = [MLXArray]()
        for i in 0 ..< frames {
            cache.resetIndex()
            let frame = x[0..., i ..< (i + 1), 0..., 0..., 0...]
            let decoded = decoder(frame, cache, firstChunk: i == 0)
            eval([decoded] + cache.heldFrames)
            chunks.append(decoded)
        }
        let video = unpatchify(concatenated(chunks, axis: 1))
        return clamped ? clip(video, min: -1, max: 1) : video
    }
}
