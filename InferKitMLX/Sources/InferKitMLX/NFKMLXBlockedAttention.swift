import MLX
import MLXFast

/// Attention whose forward and backward each hold one block of queries' scores at a time.
///
/// Under a gradient, ``NFKMLXAttention`` runs separate operations in both directions, so a
/// training step holds whole `[B, H, N, N]` score matrices: 2.9 GB each at float32 for Wan 2.1 1.3B's
/// 7,800 tokens of a 17-frame 480 × 832 clip. This function is a custom function with the same value:
/// its forward attends one query block at a time, and its backward recomputes each block's softmax over
/// the full key row and forms that block's query, key, and value gradients from it, so no step holds more
/// than one `[B, H, queryBlock, N]` block.
enum NFKMLXBlockedAttention {

    /// The queries a block holds: a `[1, 12, 512, 7800]` float32 block of Wan 2.1 1.3B's scores is 192 MB.
    static let queryBlock = 512

    /// Whether the float32 attentions ``NFKReferenceRounding/flashAttention(queries:keys:values:scale:mask:keyBlock:queryBlock:)``
    /// runs, and the ones a model routes here itself, take this function when they are longer than two
    /// blocks. A training recipe sets it for its run with ``training(_:)``; it is scoped to the task, so an
    /// inference on another task keeps MLX's attention.
    @TaskLocal static var isTraining = false

    /// Runs `body` with ``isTraining`` set.
    static func training<T>(_ body: () throws -> T) rethrows -> T {
        try $isTraining.withValue(true, operation: body)
    }

    /// Whether a call over `queries` takes this function: training, float32, and longer than two blocks.
    /// Over two blocks the split costs more than it saves: Stable Audio's 1,024 tokens at 24 heads peak at
    /// 0.45 GB blocked against MLX's 0.32 GB.
    static func applies(to queries: MLXArray, mask: MLXArray?) -> Bool {
        queries.dtype == .float32 && spans(queries, mask: mask)
    }

    /// Whether a training run attends `queries` over more than two blocks under a mask this function takes,
    /// whatever their type.
    static func spans(_ queries: MLXArray, mask: MLXArray?) -> Bool {
        isTraining && queries.dim(-2) > 2 * queryBlock && mask?.dtype != .bool
    }

    /// The queries each partial product of the key gradient sums over.
    static let keyProductChunk = 64

    /// The key gradient's share from one query block, `scoreGradientᵀ · queries` `[B, H, M, D]`, summed over
    /// ``keyProductChunk`` queries at a time and the chunks added in order.
    ///
    /// One matrix product over the block's 512 queries adds its terms in order into float32, and the key
    /// gradient, a sum of terms that largely cancel, carries that rounding: TripoSG's cross-attention key gradient
    /// lands 2.2 times as far from float64 as torch's. Summed over 64-query chunks it lands at 0.28 times.
    static func keyProduct(_ scoreGradient: MLXArray, _ queries: MLXArray) -> MLXArray {
        let count = queries.dim(-2)
        var sum: MLXArray?
        for start in stride(from: 0, to: count, by: keyProductChunk) {
            let chunk = start ..< min(start + keyProductChunk, count)
            let part = matmul(scoreGradient[.ellipsis, chunk, 0...].swappedAxes(-1, -2), queries[.ellipsis, chunk, 0...])
            sum = sum.map { $0 + part } ?? part
        }
        return sum ?? MLXArray.zeros([queries.dim(0), queries.dim(1), scoreGradient.dim(-1), queries.dim(-1)], dtype: .float32)
    }

    /// `queries` `[B, H, N, D]`, `keys` and `values` `[B, H, M, D]` → `[B, H, N, D]`, softmax attention at
    /// `scale` in blocks of `queryBlock` queries. `mask`, additive and broadcast against `[B, H, N, M]`,
    /// enters as a constant: it takes no gradient.
    ///
    /// `attend` forms one block's forward from its queries, the keys, the values, and its rows of the mask; nil
    /// takes MLX's fused attention. The backward is the float32 softmax gradient either way.
    static func attention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                          mask: MLXArray? = nil, queryBlock: Int = queryBlock,
                          attend: ((MLXArray, MLXArray, MLXArray, MLXArray?) -> MLXArray)? = nil) -> MLXArray {
        let rows = queries.dim(-2)
        let blocks = stride(from: 0, to: rows, by: queryBlock).map { $0 ..< min($0 + queryBlock, rows) }
        // MLX runs a custom function's closures on the thread that applies the transform.
        nonisolated(unsafe) let mask = mask
        @Sendable func blockMask(_ block: Range<Int>) -> MLXArray? {
            guard let mask else { return nil }
            return mask.ndim >= 2 && mask.dim(-2) == rows ? mask[.ellipsis, block, 0...] : mask
        }
        let function = NFKMLXCustomFunction.make {
            Forward { arrays in
                let (q, k, v) = (arrays[0], arrays[1], arrays[2])
                var attended = [MLXArray]()
                for block in blocks {
                    // Under a gradient the attention is unfused; each block waits on the one before it, so only one
                    // block's scores exist at a time.
                    let queries = attended.last.map { depends(inputs: [q[.ellipsis, block, 0...]], dependencies: [$0])[0] }
                        ?? q[.ellipsis, block, 0...]
                    attended.append(attend?(queries, k, v, blockMask(block))
                                    ?? NFKMLXAttention.scaledDotProductAttention(queries: queries, keys: k, values: v,
                                                                         scale: scale, mask: blockMask(block)))
                }
                return [blocks.count == 1 ? attended[0] : concatenated(attended, axis: -2)]
            }
            VJP { primals, cotangents in
                let (q, k, v, upstream) = (primals[0], primals[1], primals[2], cotangents[0])
                let wideKeys = k.asType(.float32), wideValues = v.asType(.float32)
                var queryGradients = [MLXArray]()
                var keyGradient = MLXArray.zeros(k.shape, dtype: .float32)
                var valueGradient = MLXArray.zeros(v.shape, dtype: .float32)
                for block in blocks {
                    // Each block waits on the one before it, its key and value sums and its query gradient, so
                    // MLX forms one block's probabilities and score gradients at a time and frees them with it.
                    let ordered = depends(inputs: [q[.ellipsis, block, 0...], upstream[.ellipsis, block, 0...]],
                                          dependencies: [keyGradient, valueGradient] + queryGradients.suffix(1))
                    let blockQueries = ordered[0].asType(.float32)
                    let blockUpstream = ordered[1].asType(.float32)
                    var scores = matmul(blockQueries, wideKeys.swappedAxes(-1, -2)) * scale
                    if let added = blockMask(block) {
                        scores = scores + added.asType(.float32)
                    }
                    let probabilities = softmax(scores, axis: -1, precise: true)
                    let probabilityGradient = matmul(blockUpstream, wideValues.swappedAxes(-1, -2))
                    let rowTerm = (probabilityGradient * probabilities).sum(axis: -1, keepDims: true)
                    let scoreGradient = probabilities * (probabilityGradient - rowTerm) * scale
                    queryGradients.append(matmul(scoreGradient, wideKeys).asType(q.dtype))
                    keyGradient = keyGradient + keyProduct(scoreGradient, blockQueries)
                    valueGradient = valueGradient + matmul(probabilities.swappedAxes(-1, -2), blockUpstream)
                }
                return [blocks.count == 1 ? queryGradients[0] : concatenated(queryGradients, axis: -2),
                        keyGradient.asType(k.dtype), valueGradient.asType(v.dtype)]
            }
        }
        return function([queries, keys, values])[0]
    }
}
