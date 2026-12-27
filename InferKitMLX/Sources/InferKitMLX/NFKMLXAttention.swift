//
//  NFKMLXAttention.swift
//  InferKitMLX
//
//  Scaled dot-product attention for every model in the package: MLX's fused kernel at inference, and the separate
//  operations while MLX records a gradient.
//
//  Introduced in InferKit 0.4.0.
//

internal import InferKitMLXSupport
import MLX

/// MLX's `scaledDotProductAttention`, with a backward that does not go through MLX's fused one.
///
/// @discussion From mlx core 0.32.4 MLX differentiates its fused attention with a kernel of its own. In core 0.32.5:
/// - a forward of 8 or fewer query rows with no array mask raises, and the process ends (mlx#5188);
/// - an input that is a view at an offset into its buffer gets the gradient of other memory, with no error (mlx#5223);
/// - float16 gradients lose accuracy where the cotangent is small (mlx#5012);
/// - the score gradient takes its weights and its row term from two roundings of one softmax, and loses accuracy
///   where the attention is peaked.
///
/// MLX picks the fused forward from its own record of open gradient traces, so a custom backward does not avoid the
/// first of these. This reads the same record and leaves the fused kernel out of a gradient altogether. The separate
/// operations are the ones core 0.32.2 took under a gradient, in its order.
enum NFKMLXAttention {

    static func scaledDotProductAttention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                                          mask: MLXArray?) -> MLXArray {
        guard NFKMLXIsTracingGradient() else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        return separateOperations(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
    }

    static func scaledDotProductAttention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                                          mask: MLXFast.ScaledDotProductAttentionMaskMode) -> MLXArray {
        guard NFKMLXIsTracingGradient() else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        if case .causal = mask {
            return separateOperations(queries: queries, keys: keys, values: values, scale: scale,
                                      mask: causalMask(queries: queries.dim(-2), keys: keys.dim(-2)))
        }
        return separateOperations(queries: queries, keys: keys, values: values, scale: scale, mask: mask.mask)
    }

    /// The attention from separate operations. `keys` and `values` may hold fewer heads than `queries`, each serving
    /// a run of query heads; a boolean `mask` keeps the scores it is true for, and any other is added to them.
    static func separateOperations(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                                   mask: MLXArray?) -> MLXArray {
        let type = [keys, values].reduce(queries.dtype) { promoted($0, $1.dtype) }
        let heads = keys.dim(1), queriesPerHead = queries.dim(1) / heads
        var (q, k, v) = (queries.asType(type) * MLXArray(scale).asType(type), keys.asType(type), values.asType(type))
        if queriesPerHead > 1 {
            q = q.reshaped([q.dim(0), heads, queriesPerHead, q.dim(-2), q.dim(-1)])
            k = k.expandedDimensions(axis: 2)
            v = v.expandedDimensions(axis: 2)
        }
        var scores = matmul(q, k.swappedAxes(-1, -2))
        if var mask {
            if queriesPerHead > 1, mask.ndim >= 3 {
                mask = mask.dim(-3) == 1 ? mask.expandedDimensions(axis: -3)
                    : mask.reshaped(mask.shape.dropLast(3) + [heads, queriesPerHead, mask.dim(-2), mask.dim(-1)])
            }
            scores = mask.dtype == .bool ? MLX.where(mask, scores, -type.greatestFiniteMagnitudeArray) : scores + mask.asType(type)
        }
        let attended = matmul(softmax(scores, axis: -1, precise: true), v)
        return queriesPerHead > 1 ? attended.flattened(start: 1, end: 2) : attended
    }

    private static func promoted(_ a: DType, _ b: DType) -> DType {
        a == b ? a : (MLXArray.zeros([], dtype: a) + MLXArray.zeros([], dtype: b)).dtype
    }

    /// True where a query may attend: the queries are the last of the keys' positions.
    private static func causalMask(queries: Int, keys: Int) -> MLXArray {
        MLXArray(Int32(keys - queries) ..< Int32(keys)).expandedDimensions(axis: 1)
            .>= MLXArray(Int32(0) ..< Int32(keys)).expandedDimensions(axis: 0)
    }
}
