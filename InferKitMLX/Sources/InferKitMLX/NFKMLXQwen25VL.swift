//
//  NFKMLXQwen25VL.swift
//  InferKitMLX
//
//  Qwen2.5-VL's vision tower. Beside Qwen3-VL's, which the toolkit also runs, it has a bias-free patch
//  embedding and no learned position table (the 2D rotary is all the position it carries), RMSNorm
//  blocks with a SiLU-gated feed-forward, WINDOWED attention (tokens attend within 112-pixel windows)
//  except at four full-attention blocks, and a single patch merger without a deepstack. The windows are
//  a permutation: the tokens are reordered so each window is contiguous, attended window by window, and
//  restored to raster order after the merger. The decoder is the dense Qwen2 stack under M-RoPE with
//  Qwen2.5-VL's contiguous section layout.
//

import Foundation
import MLX
import MLXNN

/// The Qwen2.5-VL vision geometry, from a release's `vision_config`.
public struct NFKMLXQwen25VLVisionConfiguration: Sendable {
    public var depth = 32
    public var hiddenSize = 1280
    public var heads = 16
    public var intermediateSize = 3420
    public var outHiddenSize = 2048
    public var patchSize = 14
    public var temporalPatchSize = 2
    public var spatialMergeSize = 2
    public var windowSize = 112
    public var fullAttentionBlocks = [7, 15, 23, 31]

    public init(json: [String: Any]) {
        func int(_ key: String, _ fallback: Int) -> Int { (json[key] as? NSNumber)?.intValue ?? fallback }
        depth = int("depth", depth)
        hiddenSize = int("hidden_size", hiddenSize)
        heads = int("num_heads", heads)
        intermediateSize = int("intermediate_size", intermediateSize)
        outHiddenSize = int("out_hidden_size", outHiddenSize)
        patchSize = int("patch_size", patchSize)
        temporalPatchSize = int("temporal_patch_size", temporalPatchSize)
        spatialMergeSize = int("spatial_merge_size", spatialMergeSize)
        windowSize = int("window_size", windowSize)
        fullAttentionBlocks = (json["fullatt_block_indexes"] as? [NSNumber])?.map(\.intValue) ?? fullAttentionBlocks
    }

    var headDim: Int { hiddenSize / heads }
    var patchInputSize: Int { 3 * temporalPatchSize * patchSize * patchSize }
}

/// One vision block: `x + proj(attn(rms1(x)))`, then `x + down(silu(gate(rms2(x))) · up(rms2(x)))`.
final class NFKQwen25VLVisionBlock: Module {
    final class Attention: Module {
        @ModuleInfo(key: "qkv") var qkv: Linear
        @ModuleInfo(key: "proj") var proj: Linear
        init(_ width: Int) {
            _qkv.wrappedValue = NFKTrainingLinear(width, 3 * width)
            _proj.wrappedValue = NFKTrainingLinear(width, width)
        }
    }
    final class MLP: Module {
        @ModuleInfo(key: "gate_proj") var gate: Linear
        @ModuleInfo(key: "up_proj") var up: Linear
        @ModuleInfo(key: "down_proj") var down: Linear
        init(_ width: Int, _ inner: Int) {
            _gate.wrappedValue = NFKTrainingLinear(width, inner)
            _up.wrappedValue = NFKTrainingLinear(width, inner)
            _down.wrappedValue = NFKTrainingLinear(inner, width)
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray { down(NFKReferenceRounding.silu(gate(x)) * up(x)) }
    }
    @ModuleInfo(key: "norm1") var norm1: RMSNorm
    @ModuleInfo(key: "norm2") var norm2: RMSNorm
    @ModuleInfo(key: "attn") var attention: Attention
    @ModuleInfo(key: "mlp") var mlp: MLP
    let heads: Int

    init(_ c: NFKMLXQwen25VLVisionConfiguration) {
        heads = c.heads
        _norm1.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: 1e-6)
        _norm2.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: 1e-6)
        _attention.wrappedValue = Attention(c.hiddenSize)
        _mlp.wrappedValue = MLP(c.hiddenSize, c.intermediateSize)
    }

    /// `x` is `[tokens, hidden]`; `mask` is an additive `[tokens, tokens]` block mask or nil for full
    /// attention, and `segments` the lengths of the contiguous runs it lets attend within themselves.
    /// In half precision each run is attended on its own, as the reference splits them, so no masked
    /// score enters a sum.
    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray, mask: MLXArray?,
                        segments: [Int]) -> MLXArray {
        let tokens = x.dim(0), width = x.dim(1), headDim = width / heads
        let fused = attention.qkv(norm1(x)).reshaped([tokens, 3, heads, headDim])
        // The reference rotates in float32 and rounds once to the input's type.
        func rotated(_ t: MLXArray) -> MLXArray {
            let half = headDim / 2
            let wide = t.asType(.float32)
            let rotatedHalf = concatenated([-wide[0..., 0..., half...], wide[0..., 0..., ..<half]], axis: -1)
            return (wide * cos + rotatedHalf * sin).asType(t.dtype)
        }
        let q = rotated(fused[0..., 0]).transposed(1, 0, 2).expandedDimensions(axis: 0)
        let k = rotated(fused[0..., 1]).transposed(1, 0, 2).expandedDimensions(axis: 0)
        let v = fused[0..., 2].transposed(1, 0, 2).expandedDimensions(axis: 0)
        let scale = 1 / sqrt(Float(headDim))
        let attended: MLXArray
        if NFKReferenceRounding.isReduced(x) {
            var start = 0
            attended = concatenated(segments.map { length in
                defer { start += length }
                let run = start ..< start + length
                return NFKReferenceRounding.attention(queries: q[0..., 0..., run], keys: k[0..., 0..., run],
                                                      values: v[0..., 0..., run], scale: scale, mask: nil)
            }, axis: 2)
        } else {
            attended = NFKMLXAttention.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale,
                                                         mask: mask.map { .array($0) } ?? .none)
        }
        let h = x + attention.proj(attended[0].transposed(1, 0, 2).reshaped([tokens, width]))
        return h + mlp(norm2(h))
    }
}

/// The patch merger: `mlp(rms(x))` over each 2×2 block of tokens.
final class NFKQwen25VLMerger: Module {
    @ModuleInfo(key: "ln_q") var norm: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: [Linear]

    init(_ c: NFKMLXQwen25VLVisionConfiguration) {
        let merged = c.hiddenSize * c.spatialMergeSize * c.spatialMergeSize
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: 1e-6)
        _mlp.wrappedValue = [NFKTrainingLinear(merged, merged), NFKTrainingLinear(merged, c.outHiddenSize)]
    }

    func callAsFunction(_ x: MLXArray, mergeUnit: Int) -> MLXArray {
        let grouped = norm(x).reshaped([-1, x.dim(1) * mergeUnit])
        return mlp[1](NFKReferenceRounding.gelu(mlp[0](grouped)))
    }
}

/// The Qwen2.5-VL vision tower: processed patches `[patches, 3·2·14²]` over a `(t, h, w)` grid in, the
/// merged tokens `[patches / 4, outHidden]` out, in raster order.
public final class NFKMLXQwen25VLVisionNet: Module {
    @ModuleInfo(key: "patch_embed") var patchEmbed: NFKQwen25VLPatchEmbed
    @ModuleInfo(key: "blocks") var blocks: [NFKQwen25VLVisionBlock]
    @ModuleInfo(key: "merger") var merger: NFKQwen25VLMerger

    public let configuration: NFKMLXQwen25VLVisionConfiguration

    public init(_ c: NFKMLXQwen25VLVisionConfiguration) {
        configuration = c
        _patchEmbed.wrappedValue = NFKQwen25VLPatchEmbed(c)
        _blocks.wrappedValue = (0 ..< c.depth).map { _ in NFKQwen25VLVisionBlock(c) }
        _merger.wrappedValue = NFKQwen25VLMerger(c)
    }

    /// The window permutation, the rotary tables, and the attention runs every block of one image reads,
    /// all in window order.
    struct Layout {
        let order: MLXArray
        let restore: MLXArray
        let cos: MLXArray
        let sin: MLXArray
        let windowMask: MLXArray
        let imageMask: MLXArray
        let windowSegments: [Int]
        let imageSegments: [Int]
    }

    func layout(grid: (t: Int, h: Int, w: Int)) -> Layout {
        let c = configuration
        let unit = c.spatialMergeSize * c.spatialMergeSize
        let patches = grid.t * grid.h * grid.w
        let (windowOrder, windowLengths) = Self.windows(grid: grid, configuration: c)
        let order = MLXArray(windowOrder.map(Int32.init))
        let angles = Self.rotaryAngles(grid: grid, configuration: c)
            .reshaped([patches / unit, unit, -1]).take(order, axis: 0).reshaped([patches, -1])
        let doubled = concatenated([angles, angles], axis: -1)                    // [patches, headDim]
        let windowSegments = windowLengths.map { $0 * unit }
        let imageSegments = Array(repeating: grid.h * grid.w, count: grid.t)
        return Layout(order: order, restore: MLXArray(Self.inverse(windowOrder).map(Int32.init)),
                      cos: cos(doubled).expandedDimensions(axis: 1), sin: sin(doubled).expandedDimensions(axis: 1),
                      windowMask: Self.blockMask(lengths: windowSegments, total: patches),
                      imageMask: Self.blockMask(lengths: imageSegments, total: patches),
                      windowSegments: windowSegments, imageSegments: imageSegments)
    }

    /// Block `index` over window-ordered tokens: windowed attention, or full attention at the
    /// configuration's full-attention blocks.
    func block(_ index: Int, _ hidden: MLXArray, layout: Layout) -> MLXArray {
        let full = configuration.fullAttentionBlocks.contains(index)
        return blocks[index](hidden, cos: layout.cos, sin: layout.sin, mask: full ? layout.imageMask : layout.windowMask,
                             segments: full ? layout.imageSegments : layout.windowSegments)
    }

    /// The pixels take the tower's parameter type, as the reference's `get_image_features` casts them.
    public func callAsFunction(_ pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int)) -> MLXArray {
        let unit = configuration.spatialMergeSize * configuration.spatialMergeSize
        let layout = layout(grid: grid)

        // Tokens in 2×2 merge-block groups, the groups permuted into window order.
        var hidden = patchEmbed(pixelValues.asType(NFKReferenceRounding.parameterType(of: patchEmbed)))
        let patches = hidden.dim(0)
        hidden = hidden.reshaped([patches / unit, unit, -1]).take(layout.order, axis: 0).reshaped([patches, -1])
        for index in blocks.indices {
            hidden = block(index, hidden, layout: layout)
        }
        return merger(hidden, mergeUnit: unit).take(layout.restore, axis: 0)
    }

    /// The rotary angles `[patches, headDim / 2]`: each patch's height and width positions (in merge-block
    /// order) times the vision rotary's `headDim / 2` frequencies, height first.
    static func rotaryAngles(grid: (t: Int, h: Int, w: Int), configuration c: NFKMLXQwen25VLVisionConfiguration) -> MLXArray {
        let dim = c.headDim / 2
        let inverse = stride(from: 0, to: dim, by: 2).map { 1 / powf(10_000, Float($0) / Float(dim)) }
        let m = c.spatialMergeSize
        var values = [Float]()
        for _ in 0 ..< grid.t {
            for blockRow in 0 ..< grid.h / m {
                for blockColumn in 0 ..< grid.w / m {
                    for r in 0 ..< m {
                        for s in 0 ..< m {
                            let (h, w) = (blockRow * m + r, blockColumn * m + s)
                            values += inverse.map { Float(h) * $0 } + inverse.map { Float(w) * $0 }
                        }
                    }
                }
            }
        }
        return MLXArray(values).reshaped([-1, dim])
    }

    /// The reference's `get_window_index`: the merge-block groups visited window by window (each window
    /// `windowSize / merge / patch` groups on a side, raster order inside), and each window's group count.
    static func windows(grid: (t: Int, h: Int, w: Int), configuration c: NFKMLXQwen25VLVisionConfiguration)
        -> (order: [Int], lengths: [Int]) {
        let side = c.windowSize / c.spatialMergeSize / c.patchSize
        let (llmH, llmW) = (grid.h / c.spatialMergeSize, grid.w / c.spatialMergeSize)
        let (windowsH, windowsW) = ((llmH + side - llmH % side) / side, (llmW + side - llmW % side) / side)
        var order = [Int](), lengths = [Int]()
        for t in 0 ..< grid.t {
            for wh in 0 ..< windowsH {
                for ww in 0 ..< windowsW {
                    var count = 0
                    for r in 0 ..< side {
                        for s in 0 ..< side {
                            let (h, w) = (wh * side + r, ww * side + s)
                            guard h < llmH, w < llmW else { continue }
                            order.append(t * llmH * llmW + h * llmW + w)
                            count += 1
                        }
                    }
                    if count > 0 { lengths.append(count) }
                }
            }
        }
        return (order, lengths)
    }

    /// An additive mask that lets each contiguous run of `lengths` attend only within itself.
    static func blockMask(lengths: [Int], total: Int) -> MLXArray {
        var segment = [Int32](repeating: 0, count: total)
        var start = 0
        for (index, length) in lengths.enumerated() {
            for position in start ..< Swift.min(start + length, total) { segment[position] = Int32(index) }
            start += length
        }
        let ids = MLXArray(segment)
        let same = ids.reshaped([total, 1]) .== ids.reshaped([1, total])
        return MLX.where(same, MLXArray(Float(0)), MLXArray(-Float.infinity))
    }

    static func inverse(_ order: [Int]) -> [Int] {
        var result = [Int](repeating: 0, count: order.count)
        for (position, value) in order.enumerated() { result[value] = position }
        return result
    }
}

/// The bias-free tubelet embedding: a `[hidden, 3·2·14²]` projection of each flattened patch.
final class NFKQwen25VLPatchEmbed: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    init(_ c: NFKMLXQwen25VLVisionConfiguration) {
        _proj.wrappedValue = NFKTrainingLinear(c.patchInputSize, c.hiddenSize, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { proj(x) }
}

extension NFKMLXQwen25VLVisionNet {
    /// Loads `<outerPrefix>model.visual.*` (Sa2VA's `model.`), the 5-D patch convolution flattened to its
    /// linear form.
    static func load(directoryURL: URL, configuration: NFKMLXQwen25VLVisionConfiguration,
                     outerPrefix: String, dtype: DType = .float32) throws -> NFKMLXQwen25VLVisionNet {
        let net = NFKMLXQwen25VLVisionNet(configuration)
        let prefix = outerPrefix + "model.visual."
        let mapped = try NFKMLXReleaseWeights.arrays(inDirectory: directoryURL, converting: dtype) { key in
            key.hasPrefix(prefix) ? String(key.dropFirst(prefix.count)) : nil
        }.map { key, value -> (String, MLXArray) in
            let named = key.replacingOccurrences(of: "merger.mlp.2.", with: "merger.mlp.1.")
            if named == "patch_embed.proj.weight", value.ndim == 5 {
                return (named, value.reshaped([value.dim(0), -1]).asType(dtype))
            }
            return (named, value.asType(dtype))
        }
        try NFKMLXWeights.apply(mapped, to: net, verifyShapes: true)
        return net
    }
}
