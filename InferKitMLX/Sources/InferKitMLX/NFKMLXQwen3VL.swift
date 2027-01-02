//
//  NFKMLXQwen3VL.swift
//  InferKitMLX
//
//  Qwen3-VL's vision tower: the second vision-language model's image encoder, and a second vision
//  architecture beside SmolVLM's SigLIP. Where SigLIP is a plain ViT with a learned position embedding
//  and a pixel-shuffle connector, Qwen3-VL's encoder is a 2D-rotary ViT whose patches are laid out in
//  2×2 merge blocks, a bilinearly interpolated position embedding, a merger that folds each block to the
//  decoder width, and a "deepstack" of three feature maps taken from intermediate layers. The decoder is
//  the Qwen3 dense stack `NFKMLXLanguageNet` already runs.
//

import Foundation
import CoreGraphics
import InferKit
import MLX
import MLXFast
import MLXNN

/// Turns a `CGImage` into the flattened patches and grid the Qwen3-VL vision tower reads. The image is
/// smart-resized so both sides are a multiple of `patchSize · mergeSize` and the pixel budget stays in
/// range, rescaled and normalized, the single frame doubled to the temporal patch, and patchified in the
/// reference's `(t, h, w)` order. The resize is the releases' `resample: 3` as `Qwen2VLImageProcessorFast`
/// runs it: torchvision's antialiased bicubic on the 8-bit image, PIL's filter with `int16` weights.
public struct NFKMLXQwen3VLImageProcessor {
    public let patchSize: Int
    public let temporalPatchSize: Int
    public let mergeSize: Int
    public let minPixels: Int
    public let maxPixels: Int
    /// The per-channel normalization: Qwen3-VL's 0.5 / 0.5, or Qwen2.5-VL's CLIP constants.
    public let mean: [Float]
    public let std: [Float]

    /// The defaults are `Qwen/Qwen3-VL-2B-Instruct`'s. A release that bounds the pixel count
    /// differently is read with ``processor(inDirectory:)`` rather than constructed here.
    public init(patchSize: Int = 16, temporalPatchSize: Int = 2, mergeSize: Int = 2,
                minPixels: Int = 65_536, maxPixels: Int = 16_777_216,
                mean: [Float] = [0.5, 0.5, 0.5], std: [Float] = [0.5, 0.5, 0.5]) {
        self.patchSize = patchSize
        self.temporalPatchSize = temporalPatchSize
        self.mergeSize = mergeSize
        self.minPixels = minPixels
        self.maxPixels = maxPixels
        self.mean = mean
        self.std = std
    }

    /// The processor a release's `preprocessor_config.json` describes.
    ///
    /// @discussion The pixel bounds decide the resized grid, so they decide how many tokens an image
    /// occupies, and the releases disagree on them: the instruct model holds an image between 65,536
    /// and 16,777,216 pixels, while the retrieval models start at 4,096 and stop at 1,310,720. A
    /// release that names neither `min_pixels` nor `size.shortest_edge` keeps the instruct bounds.
    public static func processor(inDirectory directory: URL) -> NFKMLXQwen3VLImageProcessor {
        let url = directory.appendingPathComponent("preprocessor_config.json")
        guard let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return NFKMLXQwen3VLImageProcessor()
        }
        let size = json["size"] as? [String: Any]
        let defaults = NFKMLXQwen3VLImageProcessor()
        return NFKMLXQwen3VLImageProcessor(
            patchSize: json["patch_size"] as? Int ?? defaults.patchSize,
            temporalPatchSize: json["temporal_patch_size"] as? Int ?? defaults.temporalPatchSize,
            mergeSize: json["merge_size"] as? Int ?? defaults.mergeSize,
            minPixels: json["min_pixels"] as? Int ?? size?["shortest_edge"] as? Int ?? defaults.minPixels,
            maxPixels: json["max_pixels"] as? Int ?? size?["longest_edge"] as? Int ?? defaults.maxPixels)
    }

    /// The reference `smart_resize`: both sides a multiple of `patchSize · mergeSize`, the pixel count
    /// held within `[minPixels, maxPixels]`, the aspect ratio kept as closely as possible.
    ///
    /// @discussion A side halfway between two multiples takes the even one, as Python's `round` does:
    /// 720 at a factor of 32 is 704, where rounding away from zero gives 736.
    public func smartResize(height: Int, width: Int) -> (height: Int, width: Int) {
        let factor = patchSize * mergeSize
        var barHeight = Int((Double(height) / Double(factor)).rounded(.toNearestOrEven)) * factor
        var barWidth = Int((Double(width) / Double(factor)).rounded(.toNearestOrEven)) * factor
        if barHeight * barWidth > maxPixels {
            let beta = (Double(height * width) / Double(maxPixels)).squareRoot()
            barHeight = Swift.max(factor, Int((Double(height) / beta / Double(factor)).rounded(.down)) * factor)
            barWidth = Swift.max(factor, Int((Double(width) / beta / Double(factor)).rounded(.down)) * factor)
        } else if barHeight * barWidth < minPixels {
            let beta = (Double(minPixels) / Double(height * width)).squareRoot()
            barHeight = Int((Double(height) * beta / Double(factor)).rounded(.up)) * factor
            barWidth = Int((Double(width) * beta / Double(factor)).rounded(.up)) * factor
        }
        return (barHeight, barWidth)
    }

    /// The flattened patches `[grid_t·grid_h·grid_w, 3·temporalPatch·patch²]` and the `(t, h, w)` grid.
    ///
    /// @discussion An image with alpha is composited onto white, as the release's vision toolkit pastes it
    /// (`to_rgb` in `qwen_vl_utils`).
    public func process(_ image: CGImage) -> (pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int)) {
        let source = NFKMLXImageBridge.rgbaBytes(from: image, colorSpace: CGColorSpaceCreateDeviceRGB())
        let opaque = NFKMLXImageBridge.compositedOnWhite(rgba: source.bytes)
        var rgb = [UInt8](repeating: 0, count: source.width * source.height * 3)
        for pixel in 0 ..< source.width * source.height {
            for channel in 0 ..< 3 { rgb[pixel * 3 + channel] = opaque[pixel * 4 + channel] }
        }
        return process(rgb: rgb, width: source.width, height: source.height)
    }

    /// ``process(_:)`` for 8-bit RGB bytes, row-major, three to a pixel.
    func process(rgb: [UInt8], width sourceWidth: Int,
                 height sourceHeight: Int) -> (pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int)) {
        let (height, width) = smartResize(height: sourceHeight, width: sourceWidth)
        let bytes = NFKMLXPILResample.resampled(rgb, width: sourceWidth, height: sourceHeight,
                                                toWidth: width, toHeight: height, filter: .bicubic,
                                                precision: .torchvision)

        // Channel-first pixels, normalized by the processor's mean and std.
        var planar = [Float](repeating: 0, count: 3 * height * width)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let base = (y * width + x) * 3
                for channel in 0 ..< 3 {
                    planar[channel * height * width + y * width + x] =
                        (Float(bytes[base + channel]) / 255 - mean[channel]) / std[channel]
                }
            }
        }
        let gridT = 1, gridH = height / patchSize, gridW = width / patchSize
        let frame = MLXArray(planar).reshaped([1, 3, height, width])
        let temporal = concatenated([frame, frame], axis: 0)                // the temporal patch
        let reshaped = temporal.reshaped([gridT, temporalPatchSize, 3,
                                          gridH / mergeSize, mergeSize, patchSize,
                                          gridW / mergeSize, mergeSize, patchSize])
        let ordered = reshaped.transposed(0, 3, 6, 4, 7, 2, 1, 5, 8)
        let flattened = ordered.reshaped([gridT * gridH * gridW,
                                          3 * temporalPatchSize * patchSize * patchSize])
        return (flattened, (gridT, gridH, gridW))
    }
}

/// How M-RoPE assigns the rotary frequency pairs to the temporal, height, and width positions.
public enum NFKMLXMRoPELayout: Sendable, Equatable {
    /// Qwen3-VL's interleaved assignment (`apply_interleaved_mrope`).
    case interleaved
    /// Qwen2-VL's and Qwen2.5-VL's contiguous runs of the `mrope_section` widths.
    case chunked([Int])
}

/// The geometry of the Qwen3-VL vision encoder.
public struct NFKMLXQwen3VLVisionConfiguration: Sendable {
    public var hiddenSize: Int
    public var depth: Int
    public var headCount: Int
    public var intermediateSize: Int
    public var patchSize: Int
    public var temporalPatchSize: Int
    public var spatialMergeSize: Int
    public var outHiddenSize: Int
    public var positionGridSide: Int
    public var deepstackLayers: [Int]
    public var layerNormEpsilon: Float
    /// Whether the interpolated position embedding sums its corners at float32 and rounds once to the
    /// table's type, each tap weighted one less its distance, as transformers 5.22's
    /// `get_vision_interpolation_indices_and_weights` path does for Qwen3.5. False rounds each corner's weight and running sum at the table's type, as Qwen3-VL's
    /// `fast_pos_embed_interpolate` did. The two differ only below float32. Introduced in InferKit 0.4.0.
    public var interpolatesPositionsInFloat32 = false
    /// Whether a half-precision tower attends as torch's CPU flash `scaled_dot_product_attention` rounds
    /// (`NFKReferenceRounding.flashAttention`), the path transformers builds for Qwen3.5's tower. False takes
    /// the eager path's rounding. Introduced in InferKit 0.4.0.
    public var attendsThroughFlashKernel = false

    public init(hiddenSize: Int = 1024, depth: Int = 24, headCount: Int = 16, intermediateSize: Int = 4096,
                patchSize: Int = 16, temporalPatchSize: Int = 2, spatialMergeSize: Int = 2,
                outHiddenSize: Int = 2048, positionGridSide: Int = 48,
                deepstackLayers: [Int] = [5, 11, 17], layerNormEpsilon: Float = 1e-6) {
        self.hiddenSize = hiddenSize
        self.depth = depth
        self.headCount = headCount
        self.intermediateSize = intermediateSize
        self.patchSize = patchSize
        self.temporalPatchSize = temporalPatchSize
        self.spatialMergeSize = spatialMergeSize
        self.outHiddenSize = outHiddenSize
        self.positionGridSide = positionGridSide
        self.deepstackLayers = deepstackLayers
        self.layerNormEpsilon = layerNormEpsilon
    }

    public static let qwen3VL2B = NFKMLXQwen3VLVisionConfiguration()

    /// Reads a release's `vision_config` from its `config.json`. The 2B and 4B share one tower; the 8B,
    /// 32B, and 30B-A3B run a deeper, wider one (27 blocks of 1152, hooked at 8/16/24), and every size
    /// projects to its own decoder width.
    public static func configuration(fromHuggingFace url: URL) throws -> NFKMLXQwen3VLVisionConfiguration {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) is not a JSON object")
        }
        return try configuration(fromJSON: json)
    }

    static func configuration(fromJSON json: [String: Any]) throws -> NFKMLXQwen3VLVisionConfiguration {
        guard let vision = json["vision_config"] as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("the config carries no vision_config")
        }
        // Qwen3.5's tower (`qwen3_5_vision`) is Qwen3-VL's without the deepstack mergers, which its empty
        // `deepstack_visual_indexes` leaves out.
        let kind = (vision["model_type"] as? String) ?? ""
        guard ["qwen3_vl", "qwen3_vl_moe", "qwen3_5_vision"].contains(kind) else {
            throw NFKMLXError.unsupportedConfiguration("this reads a Qwen3-VL vision tower, not \(kind)")
        }
        func integer(_ key: String, _ fallback: Int) -> Int { (vision[key] as? NSNumber)?.intValue ?? fallback }
        let positions = integer("num_position_embeddings", 2304)
        let side = Int(Double(positions).squareRoot().rounded())
        guard side * side == positions else {
            throw NFKMLXError.unsupportedConfiguration("num_position_embeddings \(positions) is not a square grid")
        }
        let deepstack = (vision["deepstack_visual_indexes"] as? [NSNumber])?.map(\.intValue) ?? [5, 11, 17]
        var configuration = NFKMLXQwen3VLVisionConfiguration(
            hiddenSize: integer("hidden_size", 1024), depth: integer("depth", 24),
            headCount: integer("num_heads", 16), intermediateSize: integer("intermediate_size", 4096),
            patchSize: integer("patch_size", 16), temporalPatchSize: integer("temporal_patch_size", 2),
            spatialMergeSize: integer("spatial_merge_size", 2), outHiddenSize: integer("out_hidden_size", 2048),
            positionGridSide: side, deepstackLayers: deepstack)
        configuration.interpolatesPositionsInFloat32 = kind == "qwen3_5_vision"
        configuration.attendsThroughFlashKernel = kind == "qwen3_5_vision"
        return configuration
    }

    var headDimensions: Int { hiddenSize / headCount }
    var patchInputSize: Int { 3 * temporalPatchSize * patchSize * patchSize }
    var mergedSize: Int { hiddenSize * spatialMergeSize * spatialMergeSize }
}

/// The patch embedding. The reference convolves each `[temporal, patch, patch]` patch with a full-size
/// kernel, which for a kernel equal to the patch is one linear projection over the flattened patch.
final class NFKQwen3VLPatchEmbed: Module {
    @ModuleInfo(key: "proj") var proj: Linear

    init(_ c: NFKMLXQwen3VLVisionConfiguration) {
        _proj.wrappedValue = NFKTrainingLinear(c.patchInputSize, c.hiddenSize, bias: true)
        super.init()
    }

    func callAsFunction(_ pixelValues: MLXArray) -> MLXArray { proj(pixelValues) }
}

/// Qwen3-VL vision attention: one fused QKV projection with a bias, 2D rotary on the queries and keys,
/// and full attention over an image's patches.
final class NFKQwen3VLVisionAttention: Module {
    @ModuleInfo(key: "qkv") var qkv: Linear
    @ModuleInfo(key: "proj") var proj: Linear

    let heads: Int
    let headDimensions: Int
    let scale: Float
    let flash: Bool

    init(_ c: NFKMLXQwen3VLVisionConfiguration) {
        flash = c.attendsThroughFlashKernel
        heads = c.headCount
        headDimensions = c.headDimensions
        scale = 1 / sqrt(Float(c.headDimensions))
        _qkv.wrappedValue = NFKTrainingLinear(c.hiddenSize, 3 * c.hiddenSize, bias: true)
        _proj.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.hiddenSize, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let length = x.dim(0)
        let projected = qkv(x).reshaped([length, 3, heads, headDimensions])
        var queries = projected[0..., 0].transposed(1, 0, 2)         // [heads, length, headDim]
        var keys = projected[0..., 1].transposed(1, 0, 2)
        let values = projected[0..., 2].transposed(1, 0, 2)

        queries = applyRotary(queries, cos: cos, sin: sin)
        keys = applyRotary(keys, cos: cos, sin: sin)

        let (q, k, v) = (queries.expandedDimensions(axis: 0), keys.expandedDimensions(axis: 0),
                         values.expandedDimensions(axis: 0))
        let attention = (flash
            ? NFKReferenceRounding.flashAttention(queries: q, keys: k, values: v, scale: scale, mask: nil)
            : NFKReferenceRounding.attention(queries: q, keys: k, values: v, scale: scale, mask: nil))[0]
        return proj(attention.transposed(1, 0, 2).reshaped([length, heads * headDimensions]))
    }

    /// The 2D rotary embedding: `x·cos + rotateHalf(x)·sin`, `cos`/`sin` shared across heads. The
    /// reference rotates in float32 and rounds once to the input's type.
    private func applyRotary(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let wide = x.asType(.float32)
        let half = x.dim(2) / 2
        let rotated = concatenated([-wide[0..., 0..., half...], wide[0..., 0..., 0 ..< half]], axis: -1)
        return (wide * cos + rotated * sin).asType(x.dtype)
    }
}

/// Qwen3-VL vision feed-forward: a projection up, the tanh-approximate GELU, a projection back.
final class NFKQwen3VLVisionMLP: Module {
    @ModuleInfo(key: "linear_fc1") var fc1: Linear
    @ModuleInfo(key: "linear_fc2") var fc2: Linear

    init(_ c: NFKMLXQwen3VLVisionConfiguration) {
        _fc1.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.intermediateSize, bias: true)
        _fc2.wrappedValue = NFKTrainingLinear(c.intermediateSize, c.hiddenSize, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(NFKReferenceRounding.geluTanh(fc1(x))) }
}

/// One Qwen3-VL vision block: pre-normalized attention and feed-forward, each added back.
final class NFKQwen3VLVisionBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: LayerNorm
    @ModuleInfo(key: "attn") var attention: NFKQwen3VLVisionAttention
    @ModuleInfo(key: "norm2") var norm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: NFKQwen3VLVisionMLP

    init(_ c: NFKMLXQwen3VLVisionConfiguration) {
        _norm1.wrappedValue = NFKLayerNorm(dimensions: c.hiddenSize, eps: c.layerNormEpsilon)
        _attention.wrappedValue = NFKQwen3VLVisionAttention(c)
        _norm2.wrappedValue = NFKLayerNorm(dimensions: c.hiddenSize, eps: c.layerNormEpsilon)
        _mlp.wrappedValue = NFKQwen3VLVisionMLP(c)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let attended = x + attention(norm1(x), cos: cos, sin: sin)
        return attended + mlp(norm2(attended))
    }
}

/// The patch merger: a normalization, then a 2×2 block folded to `spatialMergeSize²` times the channels
/// and projected to the decoder width. The main merger normalizes before folding; a deepstack merger
/// normalizes after (the `postShuffle` flag).
final class NFKQwen3VLMerger: Module {
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "linear_fc1") var fc1: Linear
    @ModuleInfo(key: "linear_fc2") var fc2: Linear

    let mergedSize: Int
    let postShuffle: Bool

    init(_ c: NFKMLXQwen3VLVisionConfiguration, postShuffle: Bool) {
        mergedSize = c.mergedSize
        self.postShuffle = postShuffle
        _norm.wrappedValue = NFKLayerNorm(dimensions: postShuffle ? c.mergedSize : c.hiddenSize,
                                          eps: c.layerNormEpsilon)
        _fc1.wrappedValue = NFKTrainingLinear(c.mergedSize, c.mergedSize, bias: true)
        _fc2.wrappedValue = NFKTrainingLinear(c.mergedSize, c.outHiddenSize, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let folded = postShuffle ? norm(x.reshaped([-1, mergedSize])) : norm(x).reshaped([-1, mergedSize])
        return fc2(NFKReferenceRounding.gelu(fc1(folded)))
    }
}

/// The Qwen3-VL vision encoder. It returns the merged image features and the three deepstack feature
/// maps the decoder injects at its first layers.
public final class NFKMLXQwen3VLVisionNet: Module {
    @ModuleInfo(key: "patch_embed") var patchEmbed: NFKQwen3VLPatchEmbed
    @ModuleInfo(key: "pos_embed") var positionEmbedding: Embedding
    @ModuleInfo(key: "blocks") var blocks: [NFKQwen3VLVisionBlock]
    @ModuleInfo(key: "merger") var merger: NFKQwen3VLMerger
    @ModuleInfo(key: "deepstack_merger_list") var deepstackMergers: [NFKQwen3VLMerger]

    let configuration: NFKMLXQwen3VLVisionConfiguration

    init(_ c: NFKMLXQwen3VLVisionConfiguration) {
        configuration = c
        _patchEmbed.wrappedValue = NFKQwen3VLPatchEmbed(c)
        _positionEmbedding.wrappedValue = Embedding(embeddingCount: c.positionGridSide * c.positionGridSide,
                                                    dimensions: c.hiddenSize)
        _blocks.wrappedValue = (0 ..< c.depth).map { _ in NFKQwen3VLVisionBlock(c) }
        _merger.wrappedValue = NFKQwen3VLMerger(c, postShuffle: false)
        _deepstackMergers.wrappedValue = c.deepstackLayers.map { _ in NFKQwen3VLMerger(c, postShuffle: true) }
        super.init()
    }

    /// `pixelValues` is `[patches, patchInputSize]` in the processor's 2×2-merge-block order, `grid` a
    /// `[temporal, height, width]` patch grid. Returns the merged features `[patches / 4, outHidden]` and
    /// the three deepstack feature maps. The pixels take the tower's parameter type, as the reference's
    /// `get_image_features` casts them, so a bfloat16 load computes the image path in bfloat16.
    public func callAsFunction(_ pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int))
        -> (output: MLXArray, deepstack: [MLXArray]) {
        let (hidden, deepstack) = unmerged(pixelValues, grid: grid)
        return (merger(hidden), deepstack)
    }

    /// The last block's states `[patches, hidden]`, which ``merger`` folds into the image features, and the
    /// deepstack feature maps.
    func unmerged(_ pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int)) -> (hidden: MLXArray, deepstack: [MLXArray]) {
        let pixels = pixelValues.asType(NFKReferenceRounding.parameterType(of: patchEmbed))
        var hidden = patchEmbed(pixels) + interpolatedPositionEmbedding(grid: grid)
        let (cos, sin) = rotaryEmbedding(grid: grid)

        var deepstack = [MLXArray]()
        for (index, block) in blocks.enumerated() {
            hidden = block(hidden, cos: cos, sin: sin)
            if let stack = configuration.deepstackLayers.firstIndex(of: index) {
                deepstack.append(deepstackMergers[stack](hidden))
            }
        }
        return (hidden, deepstack)
    }

    /// The learned 48×48 position embedding bilinearly interpolated to the image's grid, then reordered
    /// into 2×2 merge-block order to line up with the patches.
    func interpolatedPositionEmbedding(grid: (t: Int, h: Int, w: Int)) -> MLXArray {
        let side = configuration.positionGridSide
        let (h, w) = (grid.h, grid.w)
        // Qwen3.5's path forms each tap's weight as one less the tap's distance, as transformers'
        // `_interpolation_axis_taps_weights` does: the far tap's `1 - |fraction - 1|` can differ from `fraction` by
        // an ulp. Qwen3-VL's `fast_pos_embed_interpolate` takes `1 - fraction` and `fraction`.
        let distanceWeights = configuration.interpolatesPositionsInFloat32
        func samples(_ count: Int) -> (floor: [Int], ceil: [Int], near: [Float], far: [Float]) {
            var floors = [Int](), ceils = [Int](), nears = [Float](), fars = [Float]()
            for index in 0 ..< count {
                let coordinate = count == 1 ? 0 : Float(index) * Float(side - 1) / Float(count - 1)
                let floor = coordinate.rounded(.down)
                floors.append(Int(floor))
                ceils.append(Swift.min(Int(floor) + 1, side - 1))
                let fraction = coordinate - floor
                nears.append(distanceWeights ? Swift.max(1 - abs(fraction), 0) : 1 - fraction)
                fars.append(distanceWeights ? Swift.max(1 - abs(coordinate - floor - 1), 0) : fraction)
            }
            return (floors, ceils, nears, fars)
        }
        let rows = samples(h), columns = samples(w)

        var indices = [[Int32]](repeating: [], count: 4)
        var weights = [[Float]](repeating: [], count: 4)
        let merge = configuration.spatialMergeSize
        for blockRow in 0 ..< (h / merge) {
            for blockColumn in 0 ..< (w / merge) {
                for intraRow in 0 ..< merge {
                    for intraColumn in 0 ..< merge {
                        let i = blockRow * merge + intraRow, j = blockColumn * merge + intraColumn
                        let corners = [(rows.floor[i], columns.floor[j], rows.near[i] * columns.near[j]),
                                       (rows.floor[i], columns.ceil[j], rows.near[i] * columns.far[j]),
                                       (rows.ceil[i], columns.floor[j], rows.far[i] * columns.near[j]),
                                       (rows.ceil[i], columns.ceil[j], rows.far[i] * columns.far[j])]
                        for (corner, value) in corners.enumerated() {
                            indices[corner].append(Int32(value.0 * side + value.1))
                            weights[corner].append(value.2)
                        }
                    }
                }
            }
        }
        // The corner weights take the table's type and each corner rounds as it adds, as the reference's do.
        let count = h * w
        let type = NFKReferenceRounding.parameterType(of: positionEmbedding)
        let sumType = configuration.interpolatesPositionsInFloat32 ? DType.float32 : type
        var result = MLXArray.zeros([count, configuration.hiddenSize]).asType(sumType)
        for corner in 0 ..< 4 {
            let gathered = positionEmbedding(MLXArray(indices[corner])).asType(sumType)
            result = result + gathered * MLXArray(weights[corner]).asType(sumType).reshaped([count, 1])
        }
        result = result.asType(type)
        return grid.t == 1 ? result : concatenated(Array(repeating: result, count: grid.t), axis: 0)
    }

    /// The 2D rotary cosine and sine tables for the patch grid, in merge-block order.
    func rotaryEmbedding(grid: (t: Int, h: Int, w: Int)) -> (cos: MLXArray, sin: MLXArray) {
        let rotaryDimensions = configuration.headDimensions / 2                 // 32
        let frequencies = (0 ..< rotaryDimensions / 2).map {
            1 / pow(Float(10_000), Float(2 * $0) / Float(rotaryDimensions))
        }
        let merge = configuration.spatialMergeSize
        var table = [Float]()
        for _ in 0 ..< grid.t {
            for blockRow in 0 ..< (grid.h / merge) {
                for blockColumn in 0 ..< (grid.w / merge) {
                    for intraRow in 0 ..< merge {
                        for intraColumn in 0 ..< merge {
                            let row = Float(blockRow * merge + intraRow)
                            let column = Float(blockColumn * merge + intraColumn)
                            table.append(contentsOf: frequencies.map { row * $0 })
                            table.append(contentsOf: frequencies.map { column * $0 })
                        }
                    }
                }
            }
        }
        let count = grid.t * grid.h * grid.w
        let rotary = MLXArray(table).reshaped([count, rotaryDimensions])
        let doubled = concatenated([rotary, rotary], axis: -1)                  // [count, headDim]
        return (cos(doubled).expandedDimensions(axis: 0), sin(doubled).expandedDimensions(axis: 0))
    }
}

/// Building and loading Qwen3-VL.
///
/// `NFKMLXQwen3VL` is the released `Qwen/Qwen3-VL-2B-Instruct`. The vision tower is ``NFKMLXQwen3VLVisionNet``;
/// the decoder is the Qwen3 dense stack `NFKMLXLanguage` already runs, loaded from the checkpoint's
/// `model.language_model.` subtree.
@objc(NFKMLXQwen3VL)
public final class NFKMLXQwen3VL: NSObject {

    /// A name for the model the factories produce.
    @objc public static let modelName = "qwen3-vl-2b"
    static let requiredFiles = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    static let optionalFiles = ["preprocessor_config.json", "vocab.json", "merges.txt", "added_tokens.json"]
    static let weightFiles = ["model.safetensors", "model.safetensors.index.json"]

    let visionNet: NFKMLXQwen3VLVisionNet
    let textDecoder: NFKMLXLanguageNet
    /// The strengths the held adapters were loaded at, in load order; empty for a model that holds none.
    var adapterStrengths: [Float] = []
    private let tokenizer: NFKTokenizer
    let processor: NFKMLXQwen3VLImageProcessor
    private let endTokens: Set<Int>
    /// The release directory the model loaded from, or nil for a model built in memory.
    var releaseDirectoryURL: URL?
    /// The release's chat template, which a conversation renders through.
    var releaseTemplate: NFKMLXVisionTemplate?

    init(visionNet: NFKMLXQwen3VLVisionNet, decoder: NFKMLXLanguageNet, tokenizer: NFKTokenizer,
         endTokens: Set<Int>, processor: NFKMLXQwen3VLImageProcessor = NFKMLXQwen3VLImageProcessor()) {
        self.visionNet = visionNet
        self.textDecoder = decoder
        self.tokenizer = tokenizer
        self.endTokens = endTokens
        self.processor = processor
        super.init()
    }

    /// Loads the whole model — the vision tower, the text decoder, and the release tokenizer — from a
    /// downloaded release directory, ready to answer a question about an image.
    @objc(modelWithDirectoryURL:error:)
    public static func model(directoryURL: URL) throws -> NFKMLXQwen3VL {
        try model(directoryURL: directoryURL, loadOptions: NFKMLXLoadOptions())
    }

    /// ``model(directoryURL:)`` with the decoder at `precision` and held as `residency` says (see
    /// ``decoder(directoryURL:precision:residency:)``): a dense release that does not fit whole streams
    /// the decoder layers it cannot hold. Introduced in InferKit 0.4.0.
    @objc(modelWithDirectoryURL:precision:residency:error:)
    public static func model(directoryURL: URL, precision: NFKMLXWeightPrecision,
                             residency: NFKMLXResidency) throws -> NFKMLXQwen3VL {
        try model(directoryURL: directoryURL, loadOptions: NFKMLXLoadOptions([
            NFKModelLoadOptionPrecision: precision == .float32 ? NFKModelPrecisionFloat32 : NFKModelPrecisionCheckpoint,
            NFKModelLoadOptionResidency: residency.optionValue,
        ]))
    }

    /// How many decoder layers a streamed load leaves in the release, read in their turn on every pass;
    /// 0 where every layer is held. Introduced in InferKit 0.4.0.
    @objc public var streamedLayerCount: Int { textDecoder.layerStream?.layers.count ?? 0 }

    /// ``model(directoryURL:)`` with the decoder loaded as `loadOptions` say: at its precision (float32
    /// when it names none), held as its residency plans the decoder's routed experts, and quantized to its
    /// quantization bits. Introduced in InferKit 0.4.0.
    static func model(directoryURL: URL, loadOptions: NFKMLXLoadOptions) throws -> NFKMLXQwen3VL {
        let vision = try visionNet(directoryURL: directoryURL)
        let decoder = try decoder(directoryURL: directoryURL, precision: loadOptions.precision ?? .float32,
                                  residency: loadOptions.residency, streams: true,
                                  besides: NFKMLXLanguage.heldBytes(of: vision),
                                  quantization: loadOptions.readQuantization)
        if loadOptions.quantizationBits != nil {
            try decoder.requireHeldLayers(for: "quantize at load")
        }
        try loadOptions.applyWeightQuantization(to: decoder)
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: directoryURL) else {
            throw NFKMLXError.weightsMismatch("the release carries no tokenizer files")
        }
        // Stop at the end of the assistant turn or the end of text.
        let (specials, endToken) = NFKMLXLanguage.specialTokens(inDirectory: directoryURL)
        var stops = Set([specials["<|im_end|>"], endToken].compactMap { $0 })
        if stops.isEmpty { stops = [151_645] }
        let model = NFKMLXQwen3VL(visionNet: vision, decoder: decoder, tokenizer: tokenizer, endTokens: stops,
                                  processor: NFKMLXQwen3VLImageProcessor.processor(inDirectory: directoryURL))
        model.releaseDirectoryURL = directoryURL
        model.releaseTemplate = NFKMLXVisionTemplate(directoryURL: directoryURL)
        return model
    }

    /// Downloads a release into the hub cache and loads the whole model.
    ///
    /// @discussion The download fetches `config.json`, `tokenizer.json`, `tokenizer_config.json`, the
    /// `preprocessor_config.json`, `vocab.json`, `merges.txt`, and `added_tokens.json` the repo serves,
    /// and the weights, single-file or sharded. A file the cache already holds is not fetched again.
    /// The call blocks on the network; call it off the render thread. The public releases are
    /// `Qwen/Qwen3-VL-2B-Instruct`, `Qwen/Qwen3-VL-4B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct`,
    /// `Qwen/Qwen3-VL-32B-Instruct`, and `Qwen/Qwen3-VL-30B-A3B-Instruct`; none is gated.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(modelWithRepo:revision:cacheDirectoryURL:error:)
    public static func model(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> NFKMLXQwen3VL {
        try NFKMLXBuildHolds.keeping {
            try model(directoryURL: try NFKMLXReleaseDownload.directory(
                repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                required: requiredFiles, optional: optionalFiles, weights: weightFiles))
        }
    }

    /// The asynchronous form of ``model(repo:revision:cacheDirectoryURL:)``. The download and the build
    /// run at user-initiated quality of service off the calling thread.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(modelWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func model(repo: String, revision: String?, cacheDirectoryURL: URL?,
                             completionHandler: @escaping (NFKMLXQwen3VL?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try model(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Answers `question` about `image`: the image processor tiles the image, the vision tower and its
    /// deepstack encode it, the tokens splice into the prompt, and the decoder generates a reply with
    /// the cached M-RoPE. The CoreGraphics resize differs from the reference's, so the answer is a close
    /// approximation of the reference pipeline's rather than token-identical. A streamed decoder's
    /// failed read is thrown, since the reply it leaves means nothing.
    @objc(answerForImage:question:maxTokens:error:)
    public func answer(image: CGImage, question: String, maxTokens: Int) throws -> String {
        let (pixelValues, grid) = processor.process(image)
        let (visionOutput, deepstack) = visionNet(pixelValues, grid: grid)
        let merged = (grid.h / processor.mergeSize) * (grid.w / processor.mergeSize)
        let prompt = "<|im_start|>user\n<|vision_start|>"
            + String(repeating: "<|image_pad|>", count: merged)
            + "<|vision_end|>" + question + "<|im_end|>\n<|im_start|>assistant\n"
        let inputIds = tokenizer.encode(prompt).map(\.intValue)
        let limit = try NFKMLXContextRoom.bounded(maxTokens, promptTokens: inputIds.count,
                                                  contextLength: textDecoder.configuration.contextLength,
                                                  source: "Qwen3-VL")
        let generated = NFKMLXQwen3VL.generate(
            decoder: textDecoder, inputIds: inputIds, visionFeatures: visionOutput, deepstack: deepstack,
            gridT: grid.t, gridH: grid.h, gridW: grid.w, maxTokens: limit, endTokens: endTokens)
        try textDecoder.verifyStream()
        return tokenizer.decode(generated.map { NSNumber(value: $0) })
    }

    /// Builds the vision tower from a downloaded release directory, at the geometry its `config.json`
    /// describes.
    public static func visionNet(directoryURL: URL) throws -> NFKMLXQwen3VLVisionNet {
        let configuration = try NFKMLXQwen3VLVisionConfiguration.configuration(
            fromHuggingFace: directoryURL.appendingPathComponent("config.json"))
        let net = NFKMLXQwen3VLVisionNet(configuration)
        try loadVisionWeights(into: net, directoryURL: directoryURL)
        return net
    }

    /// Loads the `model.visual.` subtree, single-file or sharded. The patch-embedding convolution weight
    /// is stored 5-D (`[out, channels, temporal, patch, patch]`) and flattens to a linear weight
    /// `[out, patchInput]`.
    /// `outerPrefix` is the path a model that wraps Qwen3-VL nests it under (Sa2VA's `model.`).
    static func loadVisionWeights(into net: NFKMLXQwen3VLVisionNet, directoryURL: URL, outerPrefix: String = "",
                                  dtype: DType? = nil) throws {
        let prefix = outerPrefix + "model.visual."
        let remap = { (key: String) in key.hasPrefix(prefix) ? String(key.dropFirst(prefix.count)) : nil }
        let arrays = try dtype.map { try NFKMLXReleaseWeights.arrays(inDirectory: directoryURL, converting: $0, remap: remap) }
            ?? NFKMLXReleaseWeights.materializedArrays(inDirectory: directoryURL, remap: remap)
        let mapped = arrays.map { key, value -> (String, MLXArray) in
            key == "patch_embed.proj.weight" && value.ndim == 5 ? (key, value.reshaped([value.dim(0), -1])) : (key, value)
        }
        try NFKMLXWeights.apply(mapped, to: net, verifyShapes: true)
    }

    /// The decoder configuration a release's `config.json` describes: its `text_config` read through the
    /// dense reader (`qwen3_vl_text`, or `qwen3_vl_moe_text` for the 30B-A3B, whose routed experts the
    /// same stack runs). Whether the head is tied is settled by the weights rather than the config,
    /// which the 8B and 32B leave unstated: a release that ships `lm_head.weight` is untied.
    public static func decoderConfiguration(directoryURL: URL) throws -> NFKMLXLanguageConfiguration {
        try decoderConfiguration(directoryURL: directoryURL, outerPrefix: "")
    }

    /// The decoder configuration of a release that nests Qwen3-VL under `outerPrefix` (Sa2VA's
    /// `model.`); its `text_config` sits in the same `config.json`. `shipsHead` states whether the
    /// weights carry an untied head; nil reads it from the release's weight files.
    static func decoderConfiguration(directoryURL: URL, outerPrefix: String,
                                     shipsHead: Bool? = nil) throws -> NFKMLXLanguageConfiguration {
        let data = try Data(contentsOf: directoryURL.appendingPathComponent("config.json"))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              var text = json["text_config"] as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("the config carries no text_config")
        }
        // transformers 4.56 writes the wrapper's name into `text_config.architectures`
        // (`Qwen2_5_VLForConditionalGeneration`); the text config states the decoder regardless.
        text["architectures"] = nil
        var configuration = try NFKMLXLanguage.configuration(fromJSON: text)
        configuration.tiesWordEmbeddings = !(try shipsHead ?? releaseShipsHead(directoryURL: directoryURL, outerPrefix: outerPrefix))
        return configuration
    }

    /// Whether the release's weight files carry `lm_head.weight`, read from the shard index or the
    /// single file's header without materializing anything.
    static func releaseShipsHead(directoryURL: URL, outerPrefix: String = "") throws -> Bool {
        let head = outerPrefix + "lm_head.weight"
        let index = directoryURL.appendingPathComponent("model.safetensors.index.json")
        if let data = try? Data(contentsOf: index),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let map = json["weight_map"] as? [String: String] {
            return map[head] != nil
        }
        let checkpoint = try NFKMLXWeights.loadCheckpoint(url: directoryURL.appendingPathComponent("model.safetensors"))
        return checkpoint.arrays[head] != nil
    }

    // The token ids and geometry the decoder integration needs. The text decoder is the Qwen3 1.7B
    // dense stack at the release's rotary base.
    static let imageTokenId = 151_655
    static let spatialMergeSize = 2
    /// The interleaved M-RoPE section widths (`mrope_section`): 24 temporal, 20 height, 20 width
    /// channels of the 64 rotary frequency pairs.
    static let mropeSection = [24, 20, 20]
    static let deepstackLayerCount = 3

    /// The text decoder configuration: the Qwen3 1.7B geometry the release's `text_config` uses, at its
    /// own rotary base (5e6 rather than the dense 1.7B's 1e6).
    public static let decoderConfiguration: NFKMLXLanguageConfiguration = {
        var configuration = NFKMLXLanguageConfiguration.qwen3_1_7B
        configuration.ropeTheta = 5_000_000
        configuration.modelType = "qwen3_vl_text"
        configuration.maximumPositions = 262_144
        return configuration
    }()

    /// Builds the text decoder at the release's own geometry and loads the `model.language_model.`
    /// subtree, which is the Qwen3 dense stack under a different prefix — single-file or sharded, plus
    /// the top-level `lm_head.weight` an untied release ships.
    ///
    /// The 30B-A3B stores each layer's experts FUSED, as the `x @ W` layouts `gate_up_proj`
    /// `[experts, hidden, 2·width]` (the gate half first, then the up half) and `down_proj`
    /// `[experts, width, hidden]`; those split and transpose into the stacked `[experts, out, in]`
    /// projections the routed feed-forward holds.
    /// `precision` `.checkpoint` keeps the release's own element type, which is how an 8B encoder fits
    /// beside another model; `.float32` upcasts it.
    ///
    /// `residency` ``NFKMLXResidency/paged`` leaves the 30B-A3B's routed experts in the release and
    /// reads each as the router reaches it; ``NFKMLXResidency/automatic`` pages only where the release
    /// is known not to fit whole. A dense size streams the decoder layers it cannot hold under
    /// ``NFKMLXResidency/streamed``, and under ``NFKMLXResidency/automatic`` where the release does not
    /// fit whole (``NFKMLXLanguageNet/layerStream``); the release directory then stays in place for the
    /// decoder's life.
    public static func decoder(directoryURL: URL,
                               precision: NFKMLXWeightPrecision = .float32,
                               residency: NFKMLXResidency = .automatic) throws -> NFKMLXLanguageNet {
        try decoder(directoryURL: directoryURL, precision: precision, residency: residency, streams: true)
    }

    /// ``decoder(directoryURL:precision:residency:)`` with streaming as `streams` says: a caller that
    /// never checks the stream after a pass (an embedder, a text encoder) passes false and holds the
    /// decoder whole. `besides` is what the caller holds beside the decoder from the same release, which
    /// a stream's plan counts.
    static func decoder(directoryURL: URL, precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                        streams: Bool, besides: Int = 0,
                        quantization: (bits: Int, groupSize: Int)? = nil) throws -> NFKMLXLanguageNet {
        let net = NFKMLXLanguageNet(try decoderConfiguration(directoryURL: directoryURL))
        try loadDecoderWeights(into: net, fromDirectory: directoryURL, precision: precision, residency: residency,
                               streams: streams, besides: besides, quantization: quantization)
        return net
    }

    /// The decoder's module key for a release tensor: `<outerPrefix>model.language_model.*` → `model.*`, and
    /// `<outerPrefix>lm_head.weight` for an untied decoder. Nil for a tensor the decoder does not take.
    static func decoderModuleKey(outerPrefix: String, tied: Bool) -> (String) -> String? {
        let prefix = outerPrefix + "model.language_model."
        let head = outerPrefix + "lm_head.weight"
        return { key in
            if key.hasPrefix(prefix) { return "model." + String(key.dropFirst(prefix.count)) }
            return key == head && !tied ? "lm_head.weight" : nil
        }
    }

    /// Loads the decoder's tensors into `net`, its routed experts held as `residency` plans them and a
    /// dense decoder's layers streamed where it plans a stream. `dtype` converts each tensor as it is
    /// read, so the release's element type is never held whole beside it. `streams` lets a dense decoder
    /// stream, for a caller that checks the stream after each pass; without it the decoder's layers are
    /// held under every residency. `besides` is what the caller holds beside the decoder from the same
    /// release, which a stream's plan counts. `quantization` holds every layer, and a dense decoder read
    /// without `dtype` packs its layers as they are read (``NFKMLXReadQuantization``).
    static func loadDecoderWeights(into net: NFKMLXLanguageNet, fromDirectory directory: URL,
                                   precision: NFKMLXWeightPrecision, residency: NFKMLXResidency,
                                   outerPrefix: String = "", dtype: DType? = nil, streams: Bool = false,
                                   besides: Int = 0, budget: Int = NFKMLXResidencyBudget.current(),
                                   quantization: (bits: Int, groupSize: Int)? = nil) throws {
        if quantization != nil && residency == .streamed {
            throw NFKMLXError.unsupportedConfiguration(
                "a streamed decoder does not quantize at load; load it with a residency that holds every layer")
        }
        let prefix = outerPrefix + "model.language_model."
        let moduleKey = decoderModuleKey(outerPrefix: outerPrefix, tied: net.configuration.tiesWordEmbeddings)
        let dense = try (streams || quantization != nil)
            && NFKMLXExpertInventory.planning(inDirectory: directory, precision: precision, classify: { key, entry in
                moduleKey(key).map { expertSlices(forModuleKey: $0, entry: entry) } ?? []
            }).experts.isEmpty
        let streamed = dense && streams && quantization == nil
            ? try NFKMLXLanguage.streamedLayers(directory: directory, precision: precision, residency: residency,
                                                budget: budget, besides: besides, moduleKey: moduleKey)
            : []
        guard streamed.isEmpty else {
            try NFKMLXLanguage.loadStreamedWeights(into: net, fromDirectory: directory, precision: precision,
                                                   streamed: streamed, converting: dtype, moduleKey: moduleKey)
            return
        }
        let packing = try quantization.flatMap { quantization in
            dense && dtype == nil
                ? try NFKMLXReadQuantization.prepare(net, bits: quantization.bits, groupSize: quantization.groupSize)
                : nil
        }
        net.expertStore = try NFKMLXExpertInventory.load(
            directory: directory, precision: precision, residency: residency,
            classify: { key, entry in
                guard key.hasPrefix(prefix) else { return [] }
                return expertSlices(forModuleKey: "model." + String(key.dropFirst(prefix.count)), entry: entry)
            },
            install: { store in
                try NFKMLXLanguage.installPagedExperts(into: net, store: store, quantization: { _ in nil },
                                                       inputMajor: { _ in true })
            },
            load: { skipped in
                func remap(_ key: String) -> String? {
                    skipped(key) ? nil : moduleKey(key)
                }
                // A converted load reads in evaluated groups, so the release's tensors never sit whole
                // beside their conversions.
                let arrays = try dtype.map { try NFKMLXReleaseWeights.arrays(inDirectory: directory, converting: $0, remap: remap) }
                    ?? NFKMLXReleaseWeights.materializedArrays(
                        inDirectory: directory, precision: precision, remap: remap,
                        expand: { name, value in packing?.expand(name, value) ?? [(name, value)] })
                try NFKMLXWeights.apply(releaseExperts(arrays), to: net)
            })
    }

    /// The expert slices a fused 30B-A3B tensor feeds on a paged load, keyed by its module path.
    ///
    /// @discussion `gate_up_proj` `[experts, hidden, 2·width]` feeds two layers, the gate from its first
    /// half of columns and the lift from its second; `down_proj` `[experts, width, hidden]` feeds one.
    /// Each slice stays `[in, out]`, the layout the resident split multiplies.
    static func expertSlices(forModuleKey name: String, entry: NFKMLXSafetensorsEntry) -> [NFKMLXExpertSlice] {
        guard entry.shape.count == 3 else { return [] }
        let fused = ".mlp.experts.gate_up_proj", down = ".mlp.experts.down_proj"
        if name.hasSuffix(fused) {
            let base = String(name.dropLast("gate_up_proj".count))
            let width = entry.shape[2] / 2
            var gate = NFKMLXExpertSlice(group: base + "gate_proj", part: "weight", expert: nil,
                                         transform: { $0[0..., 0 ..< width] })
            var up = NFKMLXExpertSlice(group: base + "up_proj", part: "weight", expert: nil,
                                       transform: { $0[0..., width...] })
            gate.inputMajor = true
            up.inputMajor = true
            return [gate, up]
        }
        guard name.hasSuffix(down) else { return [] }
        var slice = NFKMLXExpertSlice(group: name, part: "weight", expert: nil)
        slice.inputMajor = true
        return [slice]
    }

    /// Splits fused expert tensors into the module's stacked projections; every other pair passes through.
    static func releaseExperts(_ pairs: [(String, MLXArray)]) -> [(String, MLXArray)] {
        var mapped = [(String, MLXArray)]()
        mapped.reserveCapacity(pairs.count)
        for (key, value) in pairs {
            if key.hasSuffix(".mlp.experts.gate_up_proj"), value.ndim == 3 {
                let base = String(key.dropLast("gate_up_proj".count))
                let width = value.dim(2) / 2
                mapped.append((base + "gate_proj.weight", value[0..., 0..., 0 ..< width].swappedAxes(1, 2)))
                mapped.append((base + "up_proj.weight", value[0..., 0..., width...].swappedAxes(1, 2)))
            } else if key.hasSuffix(".mlp.experts.down_proj"), value.ndim == 3 {
                mapped.append((key + ".weight", value.swappedAxes(1, 2)))
            } else {
                mapped.append((key, value))
            }
        }
        return mapped
    }

    /// The 3-D M-RoPE positions `[3][sequence]` (temporal, height, width), the reference's
    /// `get_rope_index` for the single-image case: a text run advances all three axes together, and an
    /// image block holds the temporal axis constant while the height and width axes range over the
    /// merged patch grid, both offset past the text that precedes it.
    static func ropePositionIds(inputIds: [Int], gridT: Int, gridH: Int, gridW: Int) -> [[Int]] {
        ropePositionIds(inputIds: inputIds) { _ in (gridT, gridH, gridW) }
    }

    /// ``ropePositionIds(inputIds:gridT:gridH:gridW:)`` over several images, the `n`th image block taking
    /// `grid(n)`, the reference's `get_rope_index` over a prompt with several images. `imageTokenId` and
    /// `spatialMergeSize` are the release's; Qwen3.5 shares the rule under its own image token.
    static func ropePositionIds(inputIds: [Int], imageTokenId: Int = NFKMLXQwen3VL.imageTokenId,
                                spatialMergeSize: Int = NFKMLXQwen3VL.spatialMergeSize,
                                grid: (Int) -> (t: Int, h: Int, w: Int)) -> [[Int]] {
        let sequence = inputIds.count
        var temporal = [Int](), height = [Int](), width = [Int]()
        var start = 0, nextStart = 0, image = 0
        while start < sequence {
            let imageStart = inputIds[start...].firstIndex(of: imageTokenId)
            let end = imageStart ?? sequence
            let textLength = end - start
            for i in 0 ..< textLength {
                temporal.append(nextStart + i); height.append(nextStart + i); width.append(nextStart + i)
            }
            if imageStart == nil {
                nextStart += textLength
                start = sequence
                continue
            }
            // The image block's positions start past the text, the reference's `text_len + st_idx`.
            let (gridT, gridH, gridW) = grid(image)
            image += 1
            let llmH = gridH / spatialMergeSize, llmW = gridW / spatialMergeSize
            let base = textLength + nextStart
            for t in 0 ..< gridT {
                for h in 0 ..< llmH {
                    for w in 0 ..< llmW {
                        temporal.append(base + t); height.append(base + h); width.append(base + w)
                    }
                }
            }
            nextStart = base + Swift.max(gridT - 1, Swift.max(llmH - 1, llmW - 1)) + 1
            start = end + gridT * llmH * llmW
        }
        return [temporal, height, width]
    }

    /// The interleaved M-RoPE cosine and sine tables `[1, sequence, headDim]`. The 64 frequency pairs
    /// are assigned to the three axes in an interleaved layout — channel `c` takes height when
    /// `c % 3 == 1`, width when `c % 3 == 2`, and temporal otherwise — matching the reference's
    /// `apply_interleaved_mrope`, and the rotation is the ordinary rotate-half over the doubled table.
    ///
    /// `layout` ``NFKMLXMRoPELayout/chunked(_:)`` is Qwen2-VL's and Qwen2.5-VL's older assignment instead:
    /// the frequency pairs split into contiguous temporal, height, and width runs of the section widths.
    /// `section` is the interleaved layout's `mrope_section`, Qwen3-VL's `[24, 20, 20]` by default.
    static func mropeCosSin(positionIds: [[Int]], headDimensions: Int, theta: Float,
                            layout: NFKMLXMRoPELayout = .interleaved,
                            section: [Int] = NFKMLXQwen3VL.mropeSection) -> (cos: MLXArray, sin: MLXArray) {
        let half = headDimensions / 2
        let sequence = positionIds[0].count
        let inverseFrequencies = (0 ..< half).map { 1 / powf(theta, Float(2 * $0) / Float(headDimensions)) }
        let lengthHeight = section[1] * 3, lengthWidth = section[2] * 3
        var frequencies = [Float](repeating: 0, count: sequence * half)
        for position in 0 ..< sequence {
            for channel in 0 ..< half {
                let axis: Int
                if case .chunked(let sections) = layout {
                    axis = channel < sections[0] ? 0 : channel < sections[0] + sections[1] ? 1 : 2
                } else if channel < lengthHeight && channel % 3 == 1 {
                    axis = 1
                } else if channel < lengthWidth && channel % 3 == 2 {
                    axis = 2
                } else {
                    axis = 0
                }
                frequencies[position * half + channel] =
                    Float(positionIds[axis][position]) * inverseFrequencies[channel]
            }
        }
        let table = MLXArray(frequencies).reshaped([sequence, half])
        let doubled = concatenated([table, table], axis: -1)     // [sequence, headDim]
        return (cos(doubled).reshaped([1, sequence, headDimensions]),
                sin(doubled).reshaped([1, sequence, headDimensions]))
    }

    /// The decoder logits over a fused image-and-text sequence, `[1, sequence, vocabulary]`. The vision
    /// tokens splice into the decoder's input embeddings at the image-token positions, the M-RoPE
    /// positions drive the rotary, and the deepstack features add to the first three layers.
    public static func logits(decoder: NFKMLXLanguageNet, inputIds: [Int], visionFeatures: MLXArray,
                              deepstack: [MLXArray], gridT: Int, gridH: Int, gridW: Int) -> MLXArray {
        let hidden = hiddenStates(decoder: decoder, inputIds: inputIds, visionFeatures: visionFeatures,
                                  deepstack: deepstack, gridT: gridT, gridH: gridH, gridW: gridW)
        return decoder.logits(fromHidden: hidden)
    }

    /// The decoder hidden states over a fused image-and-text sequence, `[1, sequence, hidden]`, read
    /// after the final norm and before the output projection. The retrieval models pool these; the
    /// generative path projects them.
    ///
    /// @discussion A nil `visionFeatures` is a text-only sequence: nothing splices into the input
    /// embeddings, the deepstack has nothing to add to, and the M-RoPE axes advance together, which is
    /// the ordinary 1-D rotary.
    public static func hiddenStates(decoder: NFKMLXLanguageNet, inputIds: [Int], visionFeatures: MLXArray?,
                                    deepstack: [MLXArray], gridT: Int, gridH: Int, gridW: Int,
                                    applyFinalNorm: Bool = true,
                                    layout: NFKMLXMRoPELayout = .interleaved) -> MLXArray {
        let input = decoderInput(decoder: decoder, inputIds: inputIds, visionFeatures: visionFeatures,
                                 deepstack: deepstack, gridT: gridT, gridH: gridH, gridW: gridW, layout: layout)
        return decoder.hiddenStates(fromEmbeddings: input.embeddings, multimodal: input.multimodal,
                                    applyFinalNorm: applyFinalNorm)
    }

    /// ``hiddenStates(decoder:inputIds:visionFeatures:deepstack:gridT:gridH:gridW:applyFinalNorm:layout:)``
    /// over a prompt with several images: `visionFeatures` and each deepstack level hold the images'
    /// tokens in prompt order, and the `n`th image block takes its positions from `grids[n]`.
    static func hiddenStates(decoder: NFKMLXLanguageNet, inputIds: [Int], visionFeatures: MLXArray?,
                             deepstack: [MLXArray], grids: [(t: Int, h: Int, w: Int)],
                             applyFinalNorm: Bool = true,
                             layout: NFKMLXMRoPELayout = .interleaved) -> MLXArray {
        let input = decoderInput(decoder: decoder, inputIds: inputIds, visionFeatures: visionFeatures,
                                 deepstack: deepstack, layout: layout) { index in
            grids.isEmpty ? (t: 1, h: 1, w: 1) : grids[Swift.min(index, grids.count - 1)]
        }
        return decoder.hiddenStates(fromEmbeddings: input.embeddings, multimodal: input.multimodal,
                                    applyFinalNorm: applyFinalNorm)
    }

    /// The decoder's fused input embeddings `[1, sequence, hidden]`, in the decoder's type, and the M-RoPE
    /// tables and deepstack the decoder reads beside them.
    static func decoderInput(decoder: NFKMLXLanguageNet, inputIds: [Int], visionFeatures: MLXArray?,
                             deepstack: [MLXArray], gridT: Int, gridH: Int, gridW: Int,
                             layout: NFKMLXMRoPELayout) -> (embeddings: MLXArray, multimodal: NFKLMMultimodal) {
        decoderInput(decoder: decoder, inputIds: inputIds, visionFeatures: visionFeatures, deepstack: deepstack,
                     layout: layout) { _ in (gridT, gridH, gridW) }
    }

    /// ``decoderInput(decoder:inputIds:visionFeatures:deepstack:gridT:gridH:gridW:layout:)`` with the
    /// `n`th image block's positions taken from `grid(n)`.
    static func decoderInput(decoder: NFKMLXLanguageNet, inputIds: [Int], visionFeatures: MLXArray?,
                             deepstack: [MLXArray], layout: NFKMLXMRoPELayout,
                             grid: (Int) -> (t: Int, h: Int, w: Int))
        -> (embeddings: MLXArray, multimodal: NFKLMMultimodal) {
        let sequence = inputIds.count
        let width = decoder.configuration.hiddenSize
        var embeddings = decoder.embed(MLXArray(inputIds.map(Int32.init)).reshaped([1, sequence]))[0]

        var featureIndex = [Int32](repeating: 0, count: sequence)
        var isImage = [Float](repeating: 0, count: sequence)
        var counter: Int32 = 0
        for position in 0 ..< sequence where inputIds[position] == imageTokenId {
            featureIndex[position] = counter
            counter += 1
            isImage[position] = 1
        }
        let indexArray = MLXArray(featureIndex)
        let flatMask = MLXArray(isImage).reshaped([sequence, 1]) .> 0
        if let visionFeatures, counter > 0 {
            let gathered = visionFeatures.reshaped([-1, width]).take(indexArray, axis: 0).asType(embeddings.dtype)
            embeddings = MLX.where(flatMask, gathered, embeddings)
        }

        let positions = ropePositionIds(inputIds: inputIds, grid: grid)
        let rope = mropeCosSin(positionIds: positions,
                               headDimensions: decoder.configuration.headDimensions,
                               theta: decoder.configuration.ropeTheta, layout: layout)
        let multimodal = NFKLMMultimodal(rope: rope, features: counter > 0 ? deepstack : [],
                                         featureIndex: indexArray,
                                         mask: flatMask.reshaped([1, sequence, 1]))
        return (embeddings.reshaped([1, sequence, width]), multimodal)
    }

    /// Greedy continuation from a fused image-and-text prompt, cached: an M-RoPE prefill with the
    /// deepstack, then one token at a time. A generated text token advances all three M-RoPE axes
    /// together, so its rotary reduces to the ordinary 1-D one at the continuing position — the
    /// deepstack applies only to the image tokens of the prompt.
    public static func generate(decoder: NFKMLXLanguageNet, inputIds: [Int], visionFeatures: MLXArray,
                                deepstack: [MLXArray], gridT: Int, gridH: Int, gridW: Int,
                                maxTokens: Int, endTokens: Set<Int>,
                                layout: NFKMLXMRoPELayout = .interleaved) -> [Int] {
        generateToEnd(decoder: decoder, inputIds: inputIds, visionFeatures: visionFeatures, deepstack: deepstack,
                      gridT: gridT, gridH: gridH, gridW: gridW, maxTokens: maxTokens, endTokens: endTokens,
                      layout: layout).tokens
    }

    /// ``generate(decoder:inputIds:visionFeatures:deepstack:gridT:gridH:gridW:maxTokens:endTokens:layout:)``,
    /// also reporting the end token generation stopped on, or nil when it ran to `maxTokens`.
    static func generateToEnd(decoder: NFKMLXLanguageNet, inputIds: [Int], visionFeatures: MLXArray,
                              deepstack: [MLXArray], gridT: Int, gridH: Int, gridW: Int,
                              maxTokens: Int, endTokens: Set<Int>,
                              layout: NFKMLXMRoPELayout) -> (tokens: [Int], ending: Int?) {
        let sequence = inputIds.count
        let width = decoder.configuration.hiddenSize
        let headDimensions = decoder.configuration.headDimensions
        let theta = decoder.configuration.ropeTheta

        var embeddings = decoder.embed(MLXArray(inputIds.map(Int32.init)).reshaped([1, sequence]))[0]
        var featureIndex = [Int32](repeating: 0, count: sequence)
        var isImage = [Float](repeating: 0, count: sequence)
        var counter: Int32 = 0
        for position in 0 ..< sequence where inputIds[position] == imageTokenId {
            featureIndex[position] = counter
            counter += 1
            isImage[position] = 1
        }
        let indexArray = MLXArray(featureIndex)
        let flatMask = MLXArray(isImage).reshaped([sequence, 1]) .> 0
        let gathered = visionFeatures.reshaped([-1, width]).take(indexArray, axis: 0).asType(embeddings.dtype)
        embeddings = MLX.where(flatMask, gathered, embeddings).reshaped([1, sequence, width])

        let positions = ropePositionIds(inputIds: inputIds, gridT: gridT, gridH: gridH, gridW: gridW)
        var nextPosition = (positions.flatMap { $0 }.max() ?? (sequence - 1)) + 1
        let prefillRope = mropeCosSin(positionIds: positions, headDimensions: headDimensions, theta: theta,
                                      layout: layout)
        let multimodal = NFKLMMultimodal(rope: prefillRope, features: deepstack, featureIndex: indexArray,
                                         mask: flatMask.reshaped([1, sequence, 1]))

        let cache = NFKMLXKeyValueCache(layerCount: decoder.configuration.layerCount)
        var hidden = decoder.hiddenStates(fromEmbeddings: embeddings, cache: cache, multimodal: multimodal)

        let dummyIndex = MLXArray([Int32(0)])
        let dummyMask = MLXArray([Float(0)]).reshaped([1, 1, 1]) .> 0
        var produced = [Int]()
        for _ in 0 ..< maxTokens {
            let lastHidden = hidden[0..., (hidden.dim(1) - 1)...]
            let next = decoder.logits(fromHidden: lastHidden).reshaped([-1]).argMax().item(Int.self)
            if endTokens.contains(next) { return (produced, next) }
            if decoder.streamFailed { return (produced, nil) }
            produced.append(next)
            guard NFKMLXRunScope.continues(after: produced.count, of: maxTokens) else { return (produced, nil) }
            let rope = mropeCosSin(positionIds: [[nextPosition], [nextPosition], [nextPosition]],
                                   headDimensions: headDimensions, theta: theta, layout: layout)
            nextPosition += 1
            let decodeMultimodal = NFKLMMultimodal(rope: rope, features: [], featureIndex: dummyIndex,
                                                   mask: dummyMask)
            hidden = decoder.hiddenStates(
                fromEmbeddings: decoder.embed(MLXArray([Int32(next)]).reshaped([1, 1])),
                cache: cache, multimodal: decodeMultimodal)
        }
        return (produced, nil)
    }
}

extension NFKMLXQwen3VL: NFKMLXVisionChatModel {
    var chatDecoder: NFKMLXLanguageNet { textDecoder }
    var chatTokenizer: NFKTokenizer { tokenizer }
    var chatEndTokens: Set<Int> { endTokens }
    var chatImageTokenId: Int { Self.imageTokenId }
    var chatTemplate: NFKMLXVisionTemplate? { releaseTemplate }
    var chatImageMarker: String { "<|image_pad|>" }
    var chatModules: [Module] { [visionNet, textDecoder] }
    var chatReleaseDirectoryURL: URL? { releaseDirectoryURL }
    var chatAdapterStrengths: [Float] { adapterStrengths }

    func prepareChatImage(_ image: CGImage) -> NFKMLXVisionImage {
        prepareChatImage(image, processor: processor)
    }

    func prepareChatImage(_ image: CGImage, processor: NFKMLXQwen3VLImageProcessor) -> NFKMLXVisionImage {
        let (pixelValues, grid) = processor.process(image)
        let merged = grid.t * (grid.h / processor.mergeSize) * (grid.w / processor.mergeSize)
        return NFKMLXVisionImage(pixels: pixelValues, expansion: String(repeating: "<|image_pad|>", count: merged),
                                 tokenCount: merged, grid: grid)
    }

    func singleTurnPrompt(question: String, images: [NFKMLXVisionImage]) -> String {
        "<|im_start|>user\n" + images.map { "<|vision_start|>" + $0.expansion + "<|vision_end|>" }.joined()
            + question + "<|im_end|>\n<|im_start|>assistant\n"
    }

    func encodeChatImage(_ image: NFKMLXVisionImage) -> (features: MLXArray, deepstack: [MLXArray]) {
        let (output, deepstack) = visionNet(image.pixels, grid: image.grid)
        return (output, deepstack)
    }

    func chatPositions(inputIds: [Int], images: [NFKMLXVisionImage]) -> [[Int]]? {
        Self.ropePositionIds(inputIds: inputIds) { images[$0].grid }
    }

    func chatRope(_ positions: [[Int]]) -> (cos: MLXArray, sin: MLXArray) {
        Self.mropeCosSin(positionIds: positions, headDimensions: textDecoder.configuration.headDimensions,
                         theta: textDecoder.configuration.ropeTheta)
    }
}
