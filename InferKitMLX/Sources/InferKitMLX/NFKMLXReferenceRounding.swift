//
//  NFKMLXReferenceRounding.swift
//  InferKitMLX
//

import Foundation
import MLX
import MLXFast
import MLXNN

// The arithmetic of a PyTorch reference that runs in half precision, with its roundings where the
// reference places them. In float32 the placement of a rounding is invisible, so MLX's fused kernels
// (which widen internally and round once) and a chain of elementwise ops agree to the last bit with the
// reference. In bf16 they do not: a fused RMS norm rounds once where transformers' Gemma norm also
// rounds once but a bf16 elementwise chain rounds at every op, and the fused attention keeps its
// softmax in float32 where eager torch rounds the scores and the probabilities to bf16. Each difference
// moves roundings on most elements of a hidden state.
//
// Every function here takes the fused or plain path when its input is float32, so a float32 forward is
// byte-identical to the code it replaces, and the reference's own placement otherwise.

enum NFKReferenceRounding {

    /// Whether `x` is a reduced-precision tensor the reference's rounding placement applies to.
    static func isReduced(_ x: MLXArray) -> Bool { x.dtype == .bfloat16 || x.dtype == .float16 }

    /// `x · factor` as torch multiplies a tensor by a Python float: the factor stays float32 and the
    /// product rounds once. MLX would round a `Float` literal to `x`'s type first, which changes the
    /// product whenever the factor is not exact in bf16 (`1536^-0.5`, `2^-0.5`, `144^-0.5`).
    static func scaled(_ x: MLXArray, by factor: Float) -> MLXArray {
        guard isReduced(x) else { return x * factor }
        return (x.asType(.float32) * factor).asType(x.dtype)
    }

    /// `x / divisor` as torch divides a tensor by a Python float: in float32, rounded once.
    static func divided(_ x: MLXArray, by divisor: Float) -> MLXArray {
        guard isReduced(x) else { return x / divisor }
        return (x.asType(.float32) / divisor).asType(x.dtype)
    }

    /// Classifier-free guidance as a diffusers pipeline combines two predictions with a Python-float scale:
    /// `unconditional + scale · (conditional − unconditional)`, the difference rounded to the predictions'
    /// type, the product formed in float32 and rounded once, and the sum rounded.
    static func guided(_ unconditional: MLXArray, _ conditional: MLXArray, scale: Float) -> MLXArray {
        unconditional + scaled(conditional - unconditional, by: scale)
    }

    /// `x + offset` as torch adds a Python float to a tensor. torch's CPU kernels round the offset to a
    /// half-precision tensor's type before an add or a subtraction (a multiply or a divide keeps it float32),
    /// which MLX's own `x + offset` does.
    static func shifted(_ x: MLXArray, by offset: Float) -> MLXArray {
        x + offset
    }

    /// transformers' Gemma RMS norm: `x · rsqrt(mean(x²) + eps) · (1 + w)` in float32 throughout,
    /// rounded once to `x`'s type.
    static func gemmaNorm(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        guard isReduced(x) else {
            return x * rsqrt((x * x).mean(axis: -1, keepDims: true) + eps) * (1 + weight)
        }
        let wide = x.asType(.float32)
        let normalized = wide * rsqrt((wide * wide).mean(axis: -1, keepDims: true) + eps)
        return (normalized * (1 + weight.asType(.float32))).asType(x.dtype)
    }

    /// transformers' Gemma 3n / Gemma 4 RMS norm: `x · (mean(x²) + eps)^-0.5 · w` (no weight when
    /// `weight` is nil) in float32 throughout, rounded once to `x`'s type. The reference raises to the
    /// power `-0.5` rather than taking `rsqrt`, which differs in the last float32 bit.
    static func scaledNorm(_ x: MLXArray, weight: MLXArray?, eps: Float) -> MLXArray {
        guard isReduced(x) else {
            let normalized = x * rsqrt((x * x).mean(axis: -1, keepDims: true) + eps)
            return weight.map { normalized * $0 } ?? normalized
        }
        let wide = x.asType(.float32)
        let normalized = wide * pow((wide * wide).mean(axis: -1, keepDims: true) + eps, Float(-0.5))
        return (weight.map { normalized * $0.asType(.float32) } ?? normalized).asType(x.dtype)
    }

    /// torch's exact `gelu`, `x · 0.5 · (1 + erf(x · √½))`, with the error function torch's CPU kernels compute.
    /// A half-precision input takes ``torchGELU(_:)``, formed in float32 and rounded once. A float32 input takes
    /// ``torchTrainableGELU(_:)``, whose gradient is torch's `GeluBackward`. MLX's GPU error function reads high
    /// for arguments from 0.93 to 2, so MLXNN's `gelu` lands 2.0e-7 from float64 where torch's lands 8.8e-8, and
    /// at float16 its GELU rounds apart from torch's.
    static func gelu(_ x: MLXArray) -> MLXArray {
        guard isReduced(x) else { return torchTrainableGELU(x) }
        return torchGELU(x)
    }

    /// torch's `gelu(approximate="tanh")`, which widens a half-precision input and rounds its result once.
    static func geluTanh(_ x: MLXArray) -> MLXArray {
        guard isReduced(x) else { return geluApproximate(x) }
        return geluApproximate(x.asType(.float32)).asType(x.dtype)
    }

    /// transformers' `gelu_new`, `0.5 · x · (1 + tanh(√(2/π) · (x + 0.044715 · x³)))`, written as separate
    /// torch operations. On a half-precision input each operation forms in float32 against float32
    /// constants and rounds to the input's type, and `pow(x, 3)` rounds `x²` before multiplying by `x`.
    /// MLX's `geluApproximate` rounds its constants to the input's type first.
    static func geluNew(_ x: MLXArray) -> MLXArray {
        guard isReduced(x) else { return geluApproximate(x) }
        let type = x.dtype
        func rounded(_ value: MLXArray) -> MLXArray { value.asType(type).asType(.float32) }
        let wide = x.asType(.float32)
        let cube = rounded(rounded(wide * wide) * wide)
        let inner = rounded(wide + rounded(cube * Float(0.044715)))
        let gate = rounded(1 + rounded(tanh(rounded(inner * Float((2 / Double.pi).squareRoot())))))
        return (rounded(wide * 0.5) * gate).asType(type)
    }

    /// torch's `silu`, which widens a half-precision input and rounds `x / (1 + exp(−x))` once, with Sleef's
    /// exponential (``torchSiLU(_:)``). MLX's composed `silu` rounds the sigmoid and then the product.
    static func silu(_ x: MLXArray) -> MLXArray {
        guard isReduced(x) else { return MLXNN.silu(x) }
        return torchSiLU(x)
    }

    /// A reduction mean as torch takes it over a half-precision tensor: accumulated in float32, rounded
    /// once. MLX's half-precision reductions do not accumulate the same way.
    static func mean(_ x: MLXArray, axis: Int, keepDims: Bool = true) -> MLXArray {
        guard isReduced(x) else { return x.mean(axis: axis, keepDims: keepDims) }
        return x.asType(.float32).mean(axis: axis, keepDims: keepDims).asType(x.dtype)
    }

    /// An elementwise function applied as torch applies it to a half-precision input: widened,
    /// computed, rounded once. MLX's half-precision transcendentals do not round the same way.
    static func wide(_ x: MLXArray, _ function: (MLXArray) -> MLXArray) -> MLXArray {
        guard isReduced(x) else { return function(x) }
        return function(x.asType(.float32)).asType(x.dtype)
    }

    /// torch's `rsqrt` on a half-precision input, which is not correctly rounded: it rounds the square
    /// root to the input's type and then rounds its reciprocal, `1 / round(sqrt(x))`.
    static func rsqrt(_ x: MLXArray) -> MLXArray {
        guard isReduced(x) else { return MLX.rsqrt(x) }
        let root = MLX.sqrt(x.asType(.float32)).asType(x.dtype).asType(.float32)
        return (1 / root).asType(x.dtype)
    }

    /// torch's `sigmoid` on a half-precision input: computed wide, rounded once.
    static func sigmoid(_ x: MLXArray) -> MLXArray {
        guard isReduced(x) else { return MLX.sigmoid(x) }
        return MLX.sigmoid(x.asType(.float32)).asType(x.dtype)
    }

    /// The floating type a module's parameters carry. A diffusers pipeline casts its latents and its
    /// conditioning to the transformer's type, so a pipeline reads it here.
    static func parameterType(of module: Module) -> DType {
        module.parameters().flattened().first { $0.1.dtype.isFloatingPoint }?.1.dtype ?? .float32
    }

    /// A flow-matching timestep on the schedule's thousand scale as the fraction diffusers passes the
    /// transformer: the timestep in the latents' type, divided by 1000 there. In float32 it is the
    /// plain quotient.
    static func flowFraction(_ timestep: Float, dtype: DType) -> MLXArray {
        guard dtype == .bfloat16 || dtype == .float16 else { return MLXArray([timestep / 1000]) }
        return MLXArray([timestep]).asType(dtype) / 1000
    }

    /// One Euler step of the flow, `sample + dt · velocity`, as diffusers' flow-matching scheduler takes
    /// it on a half-precision velocity: the product rounds to the velocity's type, the sum forms in
    /// float32, and the result rounds back to the velocity's type.
    static func eulerStep(_ sample: MLXArray, velocity: MLXArray, dt: Float) -> MLXArray {
        guard isReduced(velocity) else { return sample + dt * velocity }
        let increment = scaled(velocity, by: dt)
        return (sample.asType(.float32) + increment.asType(.float32)).asType(velocity.dtype)
    }

    /// A Swish module written as `x * torch.sigmoid(x)`, which in half precision rounds the sigmoid and
    /// then the product; torch's fused `silu` rounds once.
    static func swish(_ x: MLXArray) -> MLXArray {
        guard isReduced(x) else { return MLXNN.silu(x) }
        return x * sigmoid(x)
    }

    /// torch's `softplus`. A half-precision input takes ``torchSoftplus(_:)`` in either arithmetic, which runs
    /// faster than MLX's `softplus` in float32. A float32 input takes it in ``NFKMLXArithmetic/reference`` and
    /// MLX's `softplus` otherwise.
    static func softplus(_ x: MLXArray) -> MLXArray {
        guard isReduced(x) || NFKMLXHalfPrecision.arithmetic == .reference else { return MLXNN.softplus(x) }
        return torchSoftplus(x)
    }

    /// torch's MATH `scaled_dot_product_attention` on half-precision operands: widened to float32, the
    /// scale split as its square root on the queries and on the keys, the additive `mask` (already in
    /// the operands' type) added, the softmax as ``softmaxProbabilities(_:)`` takes it, and only the output
    /// rounded. A float32 input takes the explicit float32 form it names.
    static func mathAttention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                              mask: MLXArray?) -> MLXArray {
        guard isReduced(queries) else {
            var scores = matmul(queries, keys.swappedAxes(-1, -2)) * scale
            if let mask { scores = scores + mask }
            return matmul(softmax(scores, axis: -1, precise: true), values)
        }
        let root = scale.squareRoot()
        var scores = matmul(queries.asType(.float32) * root, (keys.asType(.float32) * root).swappedAxes(-1, -2))
        if let mask { scores = scores + mask.asType(.float32) }
        return matmul(softmaxProbabilities(scores), values.asType(.float32)).asType(queries.dtype)
    }

    /// torch's CPU flash `scaled_dot_product_attention` on half-precision operands, which walks the keys
    /// in blocks of `keyBlock` (512): each block's scores formed and scaled in float32 with the mask
    /// added, the running row max and the float32 sum of the exponentials updated, the exponentials
    /// rounded to the operands' type for the product with the values, and the float32 accumulator
    /// rescaled when the max moves, each exponential as ``softmaxExponential(_:)`` takes it; the output
    /// divides by the sum and rounds once. At float16 the kernel's matrix products round as well: each
    /// block's raw scores, before the scale, and each block's product with the values, before it joins the
    /// accumulator. A float32 input takes the fused kernel. Under ``NFKMLXBlockedAttention/isTraining`` and
    /// past two query blocks, either type takes ``NFKMLXBlockedAttention/attention(queries:keys:values:scale:mask:queryBlock:attend:)``,
    /// whose backward holds one query block's float32 scores at a time; a half-precision input keeps this
    /// forward for each block. Differentiated directly, this forward holds every key block's float32 scores
    /// for the backward: a 4-bit FLUX 3 Image Klein step over 4,256 tokens outgrows 32 GB.
    /// `queryBlock` attends that many query rows at a time, each row computed as before, and evaluates each
    /// block before the next: MLX schedules one lazy graph as a whole and holds every block's float32
    /// scores at once, which over a long sequence is the whole score matrix. Without a `queryBlock`, a call
    /// whose float32 scores pass 1 GiB attends ``automaticQueryBlock(queryShape:keyLength:)`` rows at a time.
    static func flashAttention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                               mask: MLXArray?, keyBlock: Int = 512, queryBlock: Int? = nil) -> MLXArray {
        guard isReduced(queries) else {
            if NFKMLXBlockedAttention.applies(to: queries, mask: mask) {
                return NFKMLXBlockedAttention.attention(queries: queries, keys: keys, values: values, scale: scale,
                                                        mask: mask)
            }
            return unfusedBlockedAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        if NFKMLXBlockedAttention.spans(queries, mask: mask) {
            return NFKMLXBlockedAttention.attention(queries: queries, keys: keys, values: values, scale: scale,
                                                    mask: mask) { q, k, v, blockMask in
                reducedFlashAttention(queries: q, keys: k, values: v, scale: scale, mask: blockMask,
                                      keyBlock: keyBlock, queryBlock: q.dim(-2))
            }
        }
        return reducedFlashAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask,
                                     keyBlock: keyBlock, queryBlock: queryBlock)
    }

    /// ``flashAttention(queries:keys:values:scale:mask:keyBlock:queryBlock:)`` over half-precision operands,
    /// differentiated as written.
    private static func reducedFlashAttention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                                              mask: MLXArray?, keyBlock: Int, queryBlock: Int?) -> MLXArray {
        let rows = queries.dim(-2)
        let queryBlock = queryBlock ?? automaticQueryBlock(queryShape: queries.shape, keyLength: keys.dim(-2))
        if let queryBlock, rows > queryBlock {
            let chunks = stride(from: 0, to: rows, by: queryBlock).map { start -> MLXArray in
                let block = start ..< min(start + queryBlock, rows)
                let blockMask = mask.map { $0.ndim >= 2 && $0.dim(-2) == rows ? $0[.ellipsis, block, 0...] : $0 }
                let attended = reducedFlashAttention(queries: queries[.ellipsis, block, 0...], keys: keys,
                                                     values: values, scale: scale, mask: blockMask,
                                                     keyBlock: keyBlock, queryBlock: nil)
                eval(attended)
                return attended
            }
            return concatenated(chunks, axis: -2)
        }
        return torchFlashBlocks(queries: queries, keys: keys, values: values, scale: scale, mask: mask, keyBlock: keyBlock)
    }

    /// torch's CPU flash `scaled_dot_product_attention` on float32 operands, walked as
    /// ``flashAttention(queries:keys:values:scale:mask:keyBlock:queryBlock:)`` walks half-precision ones: blocks of
    /// `keyBlock` keys, each block's scores scaled with the mask added, the running maximum and the sum of the
    /// exponentials updated, each exponential torch's (``torchExp(_:)``), and the accumulator rescaled when the
    /// maximum moves. With ``NFKMLXHalfPrecision/arithmetic`` set to `fast` it takes MLX's fused kernel.
    static func float32FlashAttention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                                      mask: MLXArray?, keyBlock: Int = 512) -> MLXArray {
        guard NFKMLXHalfPrecision.arithmetic == .reference else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: mask)
        }
        return torchFlashBlocks(queries: queries, keys: keys, values: values, scale: scale, mask: mask, keyBlock: keyBlock)
    }

    private static func torchFlashBlocks(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                                         mask: MLXArray?, keyBlock: Int) -> MLXArray {
        let wideQueries = queries.asType(.float32)
        let wideKeys = keys.asType(.float32), wideValues = values.asType(.float32)
        let wideMask = mask?.asType(.float32)
        let length = keys.dim(-2)
        var maximum: MLXArray?, total: MLXArray?, accumulated: MLXArray?
        for start in stride(from: 0, to: length, by: keyBlock) {
            let block = start ..< min(start + keyBlock, length)
            var raw = matmul(wideQueries, wideKeys[.ellipsis, block, 0...].swappedAxes(-1, -2))
            if queries.dtype == .float16 { raw = raw.asType(.float16).asType(.float32) }
            var scores = raw * scale
            if let wideMask {
                scores = scores + (wideMask.dim(-1) == length ? wideMask[.ellipsis, block] : wideMask)
            }
            let blockMaximum = scores.max(axis: -1, keepDims: true)
            let updated = maximum.map { MLX.maximum($0, blockMaximum) } ?? blockMaximum
            let exponentials = softmaxExponential(scores - updated)
            var product = matmul(exponentials.asType(queries.dtype).asType(.float32), wideValues[.ellipsis, block, 0...])
            if queries.dtype == .float16 { product = product.asType(.float16).asType(.float32) }
            if let previous = maximum, let sum = total, let running = accumulated {
                let correction = softmaxExponential(previous - updated)
                total = sum * correction + exponentials.sum(axis: -1, keepDims: true)
                accumulated = running * correction + product
            } else {
                total = exponentials.sum(axis: -1, keepDims: true)
                accumulated = product
            }
            maximum = updated
        }
        return (accumulated! / total!).asType(queries.dtype)
    }

    /// flash-attn 2's forward kernel on half-precision `[batch, heads, length, headDim]` operands, as a reference
    /// that has no CUDA emulates it on the CPU: the keys in tiles of `tile` (64 on sm80 for head widths up to
    /// 128), an online softmax whose running maximum and row sum stay in float32, and each tile's probabilities
    /// rounded to the operands' type before they multiply the values (``flashAttention(queries:keys:values:scale:mask:keyBlock:queryBlock:)``).
    /// Grouped keys and values are spread to the query heads. The kernel's default scale is the head width's
    /// `-0.5` power taken in double precision, which for a width of 72 is one float32 step from `1 / sqrt(72)`
    /// in float32.
    static func flashAttention2(queries: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray?,
                                tile: Int = 64) -> MLXArray {
        let groups = queries.dim(1) / keys.dim(1)
        func spread(_ x: MLXArray) -> MLXArray {
            guard groups > 1 else { return x }
            let (batch, heads, count, width) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
            return broadcast(x.expandedDimensions(axis: 2), to: [batch, heads, groups, count, width])
                .reshaped([batch, heads * groups, count, width])
        }
        return flashAttention(queries: queries, keys: spread(keys), values: spread(values),
                              scale: Float(pow(Double(queries.dim(-1)), -0.5)), mask: mask, keyBlock: tile)
    }

    /// The head widths MLX's fused attention kernel runs over a query longer than 8 rows. MLX attends
    /// every other width, and 192 and 256 by choice, with its unfused fallback, which holds the whole
    /// float32 score matrix.
    static let fusedAttentionHeadWidths: Set<Int> = [64, 72, 80, 96, 128]

    /// MLX's `scaledDotProductAttention` over float32 operands. Where MLX takes its unfused fallback and the
    /// scores pass ``NFKMLXOrderedBlocks/pieceBytes``, the fallback runs over blocks of query rows, each
    /// ordered after the one before it. Each row's scores, softmax, and product are the fallback's own.
    static func unfusedBlockedAttention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                                        mask: MLXArray?) -> MLXArray {
        let rows = queries.dim(-2), width = queries.dim(-1)
        let fused = rows <= 8 || (width == values.dim(-1) && fusedAttentionHeadWidths.contains(width))
        let rowBytes = queries.shape.dropLast(2).reduce(1, *) * keys.dim(-2) * MemoryLayout<Float>.size
        guard !fused, rows * rowBytes > NFKMLXOrderedBlocks.pieceBytes else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values,
                                                     scale: scale, mask: mask)
        }
        let batch = queries.shape.dropLast(2).reduce(1, *)
        let pieces = NFKMLXOrderedBlocks.ranges(count: rows, bytesPerItem: rowBytes,
                                                outputsPerItem: batch * keys.dim(-2), batch * values.dim(-1))
        return NFKMLXOrderedBlocks.concatenating(pieces, axis: queries.ndim - 2) { block, ordered in
            let blockMask = mask.map { $0.ndim >= 2 && $0.dim(-2) == rows ? $0[.ellipsis, block, 0...] : $0 }
            return MLXFast.scaledDotProductAttention(queries: ordered(queries[.ellipsis, block, 0...]), keys: keys,
                                                     values: values, scale: scale, mask: blockMask)
        }
    }

    /// The query rows a half-precision flash attention over `queryShape` (`[..., rows, width]`) and
    /// `keyLength` keys attends at a time so that one block's float32 scores stay within 1 GiB, or nil when
    /// every row's fit.
    static func automaticQueryBlock(queryShape: [Int], keyLength: Int) -> Int? {
        let rowBytes = queryShape.dropLast(2).reduce(1, *) * keyLength * MemoryLayout<Float>.size
        let rows = (1 << 30) / max(rowBytes, 1)
        return rows < queryShape[queryShape.count - 2] ? max(rows, 1) : nil
    }

    /// diffusers' classic attention under `upcast_attention`: the queries and keys widened to float32, the
    /// scores scaled and softmaxed in float32 (``softmaxProbabilities(_:)``) and rounded to the operands'
    /// type, then the product with the values at that type. A float32 input takes the fused kernel.
    static func upcastAttention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float) -> MLXArray {
        guard isReduced(queries) else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: scale, mask: nil)
        }
        let scores = matmul(queries.asType(.float32), keys.asType(.float32).swappedAxes(-1, -2)) * scale
        return matmul(softmaxProbabilities(scores).asType(queries.dtype), values)
    }

    /// torch's half-precision `linear` on a strided input: the product rounded, then the bias added and rounded.
    /// On a contiguous input it rounds once, as MLX's `Linear` does.
    static func stridedLinear(_ linear: Linear, _ x: MLXArray) -> MLXArray {
        guard isReduced(x), let bias = linear.bias else { return linear(x) }
        return matmul(x, linear.weight.T) + bias
    }

    /// The `active` experts a router keeps from `scores` `[..., experts]`: the given `forced` choice
    /// (`[tokens][active]`, the tokens flattened), or else the top `active` scores. A parity test forces
    /// the reference's recorded choice, because `torch.topk` breaks a tie at the `active`-th score
    /// without a fixed rule.
    static func chosen(_ scores: MLXArray, active: Int, forced: [[Int32]]?) -> MLXArray {
        guard let forced else {
            return argPartition(-scores, kth: active - 1, axis: -1)[.ellipsis, 0 ..< active]
        }
        return MLXArray(forced.flatMap { $0 }, [forced.count, active]).asType(.uint32)
            .reshaped(Array(scores.shape.dropLast()) + [active])
    }

    /// A top-k router as transformers runs it: the softmax over every expert in float32 (half-precision
    /// logits as ``softmaxProbabilities(_:)`` takes it), the kept weights renormalized in float32 when
    /// `normalize` (half-precision ones by ``routingSum(_:)``), then rounded to the logits' type. Returns the
    /// weights and the chosen expert indices, `[..., active]` each; `forced` is as ``chosen(_:active:forced:)``.
    static func routed(_ logits: MLXArray, active: Int, normalize: Bool,
                       forced: [[Int32]]? = nil) -> (weights: MLXArray, chosen: MLXArray) {
        let scores = isReduced(logits) ? softmaxProbabilities(logits.asType(.float32))
                                       : softmax(logits.asType(.float32), axis: -1, precise: true)
        let chosen = chosen(scores, active: active, forced: forced)
        var weights = takeAlong(scores, chosen, axis: -1)
        if normalize {
            weights = weights / (isReduced(logits) ? routingSum(weights) : weights.sum(axis: -1, keepDims: true))
        }
        return (weights.asType(logits.dtype), chosen)
    }

    /// The routed experts' outputs `[..., active, hidden]` combined by their weights `[..., active]`.
    /// In half precision it is transformers' loop: each expert's output times its weight, added into a
    /// zeroed buffer in ascending expert order, every product and every add rounding.
    static func combined(_ outputs: MLXArray, weights: MLXArray, chosen: MLXArray) -> MLXArray {
        guard isReduced(outputs) else { return (outputs * weights.expandedDimensions(axis: -1)).sum(axis: -2) }
        // Each output times its weight rounds once, in whatever type the weights carry.
        let scaled = (outputs.asType(.float32) * weights.expandedDimensions(axis: -1).asType(.float32))
            .asType(outputs.dtype)
        let order = argSort(chosen, axis: -1)
        let ordered = takeAlong(scaled, order.expandedDimensions(axis: -1), axis: -2)
        var total = ordered[.ellipsis, 0, 0...]
        for slot in 1 ..< ordered.dim(-2) {
            total = total + ordered[.ellipsis, slot, 0...]
        }
        return total
    }

    /// The routed experts' outputs `[..., active, hidden]` combined by their weights `[..., active]` as
    /// transformers' `grouped_mm` experts implementation does in half precision: each output times its
    /// weight in float32, the products summed in float32 in the routing's order, and rounded once.
    static func groupedCombined(_ outputs: MLXArray, weights: MLXArray) -> MLXArray {
        guard isReduced(outputs) else { return (outputs * weights.expandedDimensions(axis: -1)).sum(axis: -2) }
        let scaled = outputs.asType(.float32) * weights.expandedDimensions(axis: -1).asType(.float32)
        var total = scaled[.ellipsis, 0, 0...]
        for slot in 1 ..< scaled.dim(-2) {
            total = total + scaled[.ellipsis, slot, 0...]
        }
        return total.asType(outputs.dtype)
    }

    /// The rotate-half rotary over `[batch, heads, length, headDim]`, as transformers applies it: the
    /// cosine and sine tables are built in float32 and rounded to the input's type, and
    /// `x · cos + rotate_half(x) · sin` then rounds at each op. `scale` multiplies the positions (a
    /// linearly scaled rotary is `1 / factor`).
    static func rotary(_ x: MLXArray, dimensions: Int, base: Float, scale: Float = 1, offset: Int) -> MLXArray {
        guard isReduced(x) else {
            return MLXFast.RoPE(x, dimensions: dimensions, traditional: false, base: base, scale: scale, offset: offset)
        }
        let exponents = MLXArray(stride(from: 0, to: dimensions, by: 2).map { Float($0) / Float(dimensions) })
        return rotary(x, inverseFrequencies: 1 / pow(MLXArray(base), exponents) * scale, offset: offset)
    }

    /// The rotate-half rotary at explicit float32 inverse frequencies `[dimensions / 2]` over the
    /// leading `dimensions` channels, the tables rounded to `x`'s type as transformers rounds them. A
    /// zero frequency is the identity rotation, which is how a proportional rotary leaves a pair unturned.
    /// `factor` is the attention scaling a YaRN or LongRoPE rotary multiplies the float32 tables by.
    static func rotary(_ x: MLXArray, inverseFrequencies inverse: MLXArray, offset: Int,
                       factor: Float = 1) -> MLXArray {
        let dimensions = inverse.dim(0) * 2
        let length = x.dim(-2)
        let positions = MLXArray((offset ..< offset + length).map(Float.init))
        let angles = positions.expandedDimensions(axis: 1) * inverse.expandedDimensions(axis: 0)
        let table = concatenated([angles, angles], axis: -1)
        let cos = (MLX.cos(table) * factor).asType(x.dtype), sin = (MLX.sin(table) * factor).asType(x.dtype)
        let rotated = x[.ellipsis, 0 ..< dimensions]
        let half = dimensions / 2
        let turned = concatenated([-rotated[.ellipsis, half...], rotated[.ellipsis, 0 ..< half]], axis: -1)
        let result = rotated * cos + turned * sin
        guard dimensions < x.dim(-1) else { return result }
        return concatenated([result, x[.ellipsis, dimensions...]], axis: -1)
    }

    /// Scaled dot-product attention over `[batch, heads, length, headDim]` queries and grouped keys and
    /// values. In half precision it is transformers' eager path: the scores round to the input's type,
    /// scale and mask round again, the softmax runs in float32 and rounds (``softmaxProbabilities(_:)``),
    /// and the weighted sum rounds. `halfSoftmax` marks a reference that softmaxes the half-precision scores
    /// without widening them (``halfSoftmax(_:fast:)``).
    static func attention(queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
                          mask: MLXArray?, softcap: Float = 0, halfSoftmax: Bool = false) -> MLXArray {
        guard isReduced(queries) || softcap > 0 else {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values,
                                                     scale: scale, mask: mask)
        }
        let groups = queries.dim(1) / keys.dim(1)
        func spread(_ x: MLXArray) -> MLXArray {
            guard groups > 1 else { return x }
            let (batch, heads, count, width) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
            return broadcast(x.expandedDimensions(axis: 2), to: [batch, heads, groups, count, width])
                .reshaped([batch, heads * groups, count, width])
        }
        var scores = scaled(matmul(queries, spread(keys).transposed(0, 1, 3, 2)), by: scale)
        if softcap > 0 {
            let cap = MLXArray(softcap).asType(queries.dtype)
            scores = wide(scores / cap) { tanh($0) } * cap
        }
        if let mask { scores = scores + mask.asType(scores.dtype) }
        let probabilities = !isReduced(queries) ? softmax(scores, axis: -1, precise: true)
            : halfSoftmax ? self.halfSoftmax(scores, fast: softmaxProbabilities(scores)) : softmaxProbabilities(scores)
        return matmul(probabilities, spread(values))
    }
}

/// MLXNN's `LayerNorm`, rounding as torch's `layer_norm` does in half precision: normalized and
/// scaled in float32, rounded once, by the arithmetic ``NFKMLXHalfPrecision/arithmetic`` selects
/// (``NFKReferenceRounding/layerNorm(_:weight:bias:eps:moments:)``). MLX's fused kernel rounds a half-precision
/// input differently. A float32 input takes the fused kernel unchanged.
final class NFKLayerNorm: LayerNorm {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard NFKReferenceRounding.isReduced(x) else { return super.callAsFunction(x) }
        return NFKReferenceRounding.layerNorm(x, weight: weight, bias: bias, eps: eps)
    }
}

/// MLXNN's `GroupNorm`, computed in float32 and rounded once on a half-precision input, as torch's
/// `group_norm` is.
final class NFKGroupNorm: GroupNorm {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard NFKReferenceRounding.isReduced(x) else { return super.callAsFunction(x) }
        return super.callAsFunction(x.asType(.float32)).asType(x.dtype)
    }
}

/// MLXNN's PyTorch-compatible `GroupNorm`, taking torch's float32 group norm
/// (``NFKReferenceRounding/torchGroupNorm(_:groups:weight:bias:eps:)``) on a float32 input when
/// ``NFKMLXHalfPrecision/arithmetic`` is `reference`.
final class NFKReferenceGroupNorm: GroupNorm {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard x.dtype == .float32, pytorchCompatible, NFKMLXHalfPrecision.arithmetic == .reference else {
            return super.callAsFunction(x)
        }
        return NFKReferenceRounding.torchGroupNorm(x, groups: groupCount, weight: weight, bias: bias, eps: eps)
    }
}

/// MLXNN's `BatchNorm` in inference, rounding as torch's `batch_norm` does in half precision: the
/// per-channel scale `weight / sqrt(running_var + eps)` and shift `bias - running_mean · scale` are
/// formed in float32 from the stored statistics, applied in float32, and rounded once. MLXNN adds `eps`
/// to the half-precision variance and takes its `rsqrt` in that precision, which widening the input
/// alone does not reach. Training and a float32 input take MLXNN's path unchanged.
final class NFKBatchNorm: BatchNorm {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let statistics = parameters()
        guard NFKReferenceRounding.isReduced(x), !training,
              case .value(let mean)? = statistics["running_mean"],
              case .value(let variance)? = statistics["running_var"]
        else { return super.callAsFunction(x) }
        let scale = (weight?.asType(.float32) ?? MLXArray(Float(1))) / sqrt(variance.asType(.float32) + eps)
        let shift = (bias?.asType(.float32) ?? MLXArray(Float(0))) - mean.asType(.float32) * scale
        return (x.asType(.float32) * scale + shift).asType(x.dtype)
    }
}

/// MLXNN's `Conv1d`, which on a half-precision input rounds the convolution and then the bias; torch's
/// `conv1d` accumulates both in float32 and rounds once.
final class NFKConv1d: Conv1d {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard NFKReferenceRounding.isReduced(x) else { return super.callAsFunction(x) }
        var y = conv1d(x.asType(.float32), weight.asType(.float32), stride: stride, padding: padding,
                       dilation: dilation, groups: groups)
        if let bias { y = y + bias.asType(.float32) }
        return y.asType(x.dtype)
    }
}

/// MLXNN's `Linear` as the models build it: while a model trains, a float32 product sums in
/// ``NFKMLXChunkedProducts``' chunks. Every other input takes MLXNN's path unchanged.
class NFKTrainingLinear: Linear {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        NFKMLXChunkedProducts.linear(x, weight: weight, bias: bias) ?? super.callAsFunction(x)
    }
}

/// A biased linear layer rounding once on a half-precision single row, as torch's `linear` does.
/// MLX's `addmm` on one row takes a matrix-vector kernel that rounds the product and then the bias;
/// from two rows it rounds once. A single row is doubled and the first copy kept, which reads the
/// weight once. A layer of a language decoder (``takesRowKernel``) instead takes ``rowProduct(_:weight:bias:)``
/// on a single GPU row, a matrix-vector kernel that rounds once and reads the weight at the matrix-vector
/// kernel's bandwidth, which is what a decode step reads. Every other input takes `NFKTrainingLinear`'s path.
/// ``NFKMLXWeights/apply(_:to:strict:verifyShapes:)`` puts this in place of every plain biased `Linear` and
/// `NFKTrainingLinear` it loads.
final class NFKLinear: NFKTrainingLinear {
    /// Whether a single row this layer accepts takes ``rowProduct(_:weight:bias:)``. The kernel sums in
    /// another order than the doubled row's matrix-matrix kernel, so it moves a sum across a rounding boundary
    /// in about one output of a hundred; only a language decoder's layers take it.
    var takesRowKernel = false

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let bias, NFKReferenceRounding.isReduced(x), x.ndim >= 1, x.size == x.dim(-1) else {
            return super.callAsFunction(x)
        }
        let row = x.reshaped([1, -1])
        let shape = Array(x.shape.dropLast()) + [weight.dim(0)]
        if takesRowKernel, Self.rowKernelAccepts(row, weight: weight, bias: bias) {
            return Self.rowProduct(row, weight: weight, bias: bias).reshaped(shape)
        }
        let doubled = addMM(bias, concatenated([row, row], axis: 0), weight.T)
        return doubled[0 ..< 1].reshaped(shape)
    }

    /// `module` with each plain biased `Linear` or `NFKTrainingLinear` under it replaced by one of these on
    /// the same arrays, keeping its training mode and its frozen parameters frozen. Each is placed through the
    /// module that owns it, since MLX rebuilds a mixed module array wrongly from a whole-tree update. A layer
    /// reached by two paths gets one replacement, so a shared layer stays shared. Each layer under a
    /// language decoder takes the row kernel (``takesRowKernel``).
    static func adopt(in module: Module) {
        let decoders = module.namedModules().filter { isDecoderModule($0.1) }.map(\.0)
        let inDecoder: (String) -> Bool = { path in
            decoders.contains { $0.isEmpty || path == $0 || path.hasPrefix($0 + ".") }
        }
        var replaced = [ObjectIdentifier: NFKLinear]()
        for (path, child) in module.leafModules().flattened() {
            if let adopted = child as? NFKLinear {
                adopted.takesRowKernel = adopted.takesRowKernel || inDecoder(path)
                continue
            }
            guard type(of: child) == Linear.self || type(of: child) == NFKTrainingLinear.self,
                  let linear = child as? Linear, linear.bias != nil else { continue }
            let replacement = replaced[ObjectIdentifier(linear)] ?? {
                let made = NFKLinear(weight: linear.weight, bias: linear.bias)
                made.train(linear.training)
                let trainable = Set(linear.trainableParameters().flattened().map(\.0))
                let frozen = linear.parameters().flattened().map(\.0).filter { !trainable.contains($0) }
                if !frozen.isEmpty { made.freeze(recursive: false, keys: frozen) }
                return made
            }()
            replacement.takesRowKernel = replacement.takesRowKernel || inDecoder(path)
            replaced[ObjectIdentifier(linear)] = replacement
            // A layer inside an array nested in another cannot be placed; it keeps MLXNN's rounding.
            try? NFKMLXModuleReplacement.place(replacement, at: path, in: module)
        }
    }

    /// Whether `module` is a language decoder or one of its parts.
    private static func isDecoderModule(_ module: Module) -> Bool {
        module is NFKMLXLanguageNet || module is NFKLMCore || module is NFKLMBlock || module is NFKLMAttention
            || module is NFKLMMLP || module is NFKLMExperts
    }
}

/// A channel layer norm written out as the detectron2 `LayerNorm2d` SAM uses: mean, centered square,
/// mean, `sqrt(s + eps)`, divide, scale, shift, each a separate torch operation that rounds on a
/// half-precision input. Channels are last here. A float32 input takes MLXNN's fused norm.
final class NFKLayerNorm2d: LayerNorm {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard NFKReferenceRounding.isReduced(x) else { return super.callAsFunction(x) }
        let type = x.dtype
        let centered = x - NFKReferenceRounding.mean(x, axis: -1)
        let variance = NFKReferenceRounding.mean(centered * centered, axis: -1)
        let deviation = NFKReferenceRounding.wide((variance.asType(.float32) + eps).asType(type)) { sqrt($0) }
        let normalized = centered / deviation
        guard let weight, let bias else { return normalized }
        return weight.asType(type) * normalized + bias.asType(type)
    }
}

/// MLXNN's `Conv2d`, rounded once on a half-precision input as torch's `conv2d` is.
final class NFKConv2d: Conv2d {
    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard NFKReferenceRounding.isReduced(x) else { return super.callAsFunction(x) }
        var y = conv2d(x.asType(.float32), weight.asType(.float32), stride: .init(stride), padding: .init(padding),
                       dilation: .init(dilation), groups: groups)
        if let bias { y = y + bias.asType(.float32) }
        return y.asType(x.dtype)
    }
}
