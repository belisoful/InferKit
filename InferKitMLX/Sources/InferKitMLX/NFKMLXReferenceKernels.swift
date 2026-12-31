//
//  NFKMLXReferenceKernels.swift
//  InferKitMLX
//

import Foundation
import MLX
import MLXFast
import MLXNN

// PyTorch's CPU arithmetic for the operations ``NFKMLXArithmetic/reference`` selects, as Metal kernels that
// match torch bit for bit: each computes its operation in torch's order, with a fused multiply-add where
// torch's compiled code fuses one and a separate rounding where it does not. A row-wise kernel gives a row a
// threadgroup of 32 threads: 4 carry torch's 4 vector lanes, which stay independent until torch joins them,
// and all 32 write the outputs. A Metal kernel cannot dispatch on the CPU stream, so the CPU stream takes MLX
// operations. A kernel's gradient is the gradient of the MLX operations it stands for.

/// The arithmetic of torch's CPU row moments (`RowwiseMoments`), the mean and variance its layer norm reads.
/// Introduced in InferKit 0.4.0.
enum NFKTorchMoments {
    /// torch 2.9 and earlier: each step of the Welford update and of a merge of partial moments rounds.
    case rounded
    /// torch 2.13 and later: the Welford update fuses both multiply-adds, and a merge fuses its second moment's
    /// spread into the sum of the two second moments.
    case fused
}

extension NFKReferenceRounding {

    /// The float32 exponentials of a half-precision attention's softmax, as ``NFKMLXHalfPrecision/arithmetic``
    /// selects: torch's (``torchExp(_:)``) or MLX's `exp`.
    static func softmaxExponential(_ x: MLXArray) -> MLXArray {
        NFKMLXHalfPrecision.arithmetic == .reference ? torchExp(x) : exp(x)
    }

    /// The softmax over the last axis of `scores`, computed in float32 and returned in `scores`' type, as
    /// ``NFKMLXHalfPrecision/arithmetic`` selects: torch's (``torchSoftmax(_:)``) or MLX's.
    static func softmaxProbabilities(_ scores: MLXArray) -> MLXArray {
        guard NFKMLXHalfPrecision.arithmetic == .reference else { return softmax(scores, axis: -1, precise: true) }
        return torchSoftmax(scores.asType(.float32)).asType(scores.dtype)
    }

    /// The softmax over the last axis of half-precision `scores` that the reference takes without widening them, as
    /// ``NFKMLXHalfPrecision/arithmetic`` selects: torch's reduced-type kernel (``torchHalfSoftmax(_:)``) or `fast`.
    /// A float32 `scores` takes `fast`.
    static func halfSoftmax(_ scores: MLXArray, fast: @autoclosure () -> MLXArray) -> MLXArray {
        guard isReduced(scores), NFKMLXHalfPrecision.arithmetic == .reference else { return fast() }
        return torchHalfSoftmax(scores)
    }

    /// The float32 sum over the last axis of a router's kept weights, kept as one value per row, as
    /// ``NFKMLXHalfPrecision/arithmetic`` selects: torch's order (``torchRowSum(_:)``) or MLX's sum.
    static func routingSum(_ weights: MLXArray) -> MLXArray {
        NFKMLXHalfPrecision.arithmetic == .reference ? torchRowSum(weights) : weights.sum(axis: -1, keepDims: true)
    }

    /// torch's CPU float32 `sum` over the last axis of a row of up to 19 values, kept as one value per row:
    /// whole 4-lane vectors added lane by lane, the values past them summed in order and added into the first
    /// lane, then the lanes summed in order. A longer row takes MLX's sum.
    static func torchRowSum(_ x: MLXArray) -> MLXArray {
        let width = x.dim(-1)
        guard width <= 19 else { return x.sum(axis: -1, keepDims: true) }
        func column(_ index: Int) -> MLXArray { x[.ellipsis, index ..< index + 1] }
        func ordered(_ range: Range<Int>) -> MLXArray { range.dropFirst().reduce(column(range.lowerBound)) { $0 + column($1) } }
        guard width >= 4 else { return ordered(0 ..< width) }
        var lanes = x[.ellipsis, 0 ..< 4]
        var start = 4
        while start + 4 <= width {
            lanes = lanes + x[.ellipsis, start ..< start + 4]
            start += 4
        }
        var first = lanes[.ellipsis, 0 ..< 1]
        if start < width { first = first + ordered(start ..< width) }
        return ((first + lanes[.ellipsis, 1 ..< 2]) + lanes[.ellipsis, 2 ..< 3]) + lanes[.ellipsis, 3 ..< 4]
    }

    /// torch's `layer_norm` over the last axis of a half-precision or float32 `x`, rounded to `x`'s type, as
    /// ``NFKMLXHalfPrecision/arithmetic`` selects: torch's arithmetic (``torchLayerNorm(_:weight:bias:eps:moments:)``)
    /// or MLX's fused kernel in float32, rounded once. `moments` is the torch release's moment arithmetic.
    static func layerNorm(_ x: MLXArray, weight: MLXArray?, bias: MLXArray?, eps: Float,
                          moments: NFKTorchMoments = .rounded) -> MLXArray {
        if NFKMLXHalfPrecision.arithmetic == .reference {
            return torchLayerNorm(x, weight: weight, bias: bias, eps: eps, moments: moments)
        }
        return MLXFast.layerNorm(x.asType(.float32), weight: weight?.asType(.float32),
                                 bias: bias?.asType(.float32), eps: eps).asType(x.dtype)
    }

    /// Sleef's `expf` (`Sleef_expf4_u10`), the float32 exponential of torch's vectorized CPU kernels, of `x`
    /// widened to float32. `x` is reduced by `n = rint(x / ln 2)` in two parts, a polynomial in the remainder
    /// forms the mantissa with fused multiply-adds, and `2ⁿ` applies in two halves. An argument below −104
    /// gives 0 and one above 88.72 gives infinity. On the CPU stream MLX operations round each multiply-add,
    /// and 1.1% of results sit one unit from torch's.
    static func torchExp(_ x: MLXArray) -> MLXArray {
        let wide = x.asType(.float32)
        guard NFKMLXDevice.currentType == .gpu, wide.size > 0 else { return torchExpOperations(wide) }
        return torchExpFunction([wide])[0]
    }

    /// torch's `expm1` of `x` in `x`'s type: Sleef's `expm1f` (`Sleef_expm1f4_u10`), formed in float32 and
    /// rounded once. `exp(x)` is evaluated in double-float arithmetic with `x` reduced by both parts of `ln 2`,
    /// and the 1 comes off in double-float before the one rounding. A subnormal `x` gives 0, where torch keeps
    /// `x`. MLX's GPU `expm1` reduces by the high part of `ln 2` alone and reads up to 336 units high. On the CPU
    /// stream it takes MLX's `expm1`.
    static func torchExpm1(_ x: MLXArray) -> MLXArray {
        guard NFKMLXDevice.currentType == .gpu, x.size > 0 else { return expm1(x) }
        return torchExpm1Function([x])[0]
    }

    /// torch's float32 `sin` (`sine: true`) or `cos` of `x`: Sleef's `sinf` and `cosf` (`Sleef_sinf4_u10`,
    /// `Sleef_cosf4_u10`). The argument is reduced by the nearest multiple of π (sine) or odd multiple of π/2
    /// (cosine) in three parts carried in double-float arithmetic, then a degree-9 odd polynomial whose last two
    /// terms carry double-float is rounded once. torch matches this exactly below 125 in magnitude. From 125 on,
    /// Sleef reduces by a table of 2/π's bits and this kernel keeps the three-part reduction. On the CPU stream it
    /// takes MLX's `sin` and `cos`.
    static func torchSinusoid(_ x: MLXArray, sine: Bool) -> MLXArray {
        let wide = x.asType(.float32)
        guard NFKMLXDevice.currentType == .gpu, wide.size > 0 else { return sine ? MLX.sin(wide) : MLX.cos(wide) }
        return (sine ? torchSineFunction : torchCosineFunction)([wide])[0]
    }

    /// torch's float32 `sigmoid` of `x`, `1 / (1 + exp(0 − x))` with Sleef's `expf` (``torchExp(_:)``), each step
    /// rounded. torch takes the C library's exponential for the elements past a tensor's last whole 8, which this
    /// kernel does not follow. On the CPU stream it takes MLX's `sigmoid`.
    static func torchSigmoid(_ x: MLXArray) -> MLXArray {
        let wide = x.asType(.float32)
        guard NFKMLXDevice.currentType == .gpu, wide.size > 0 else { return MLX.sigmoid(wide) }
        return torchSigmoidFunction([wide])[0]
    }

    /// torch's float32 `log` of `x`: Sleef's `logf` (`Sleef_logf4_u10`). The exponent splits off against 0.75,
    /// `(m − 1) / (m + 1)` forms in double-float arithmetic, and an odd series in it adds to `e · ln 2` with its
    /// leading terms in double-float before one rounding. torch takes the C library's logarithm for the elements past
    /// a tensor's last whole 8, which this kernel does not follow. On the CPU stream it takes MLX's `log`.
    static func torchLog(_ x: MLXArray) -> MLXArray {
        let wide = x.asType(.float32)
        guard NFKMLXDevice.currentType == .gpu, wide.size > 0 else { return MLX.log(wide) }
        return torchLogFunction([wide])[0]
    }

    /// torch's float32 `pow` of a positive `base` (Sleef's `powf`, `Sleef_powf4_u10`), on the host:
    /// `exp(y · log(base))` with the logarithm and the exponential in double-float arithmetic and one rounding.
    /// The logarithm splits off the base's power of two against 0.75 and sums the mantissa's `atanh` series, its
    /// last terms in double-float. The exponential reduces by both parts of ln 2. For a constant table such as a
    /// sine embedding's frequencies, which torch raises in float32.
    static func torchPower(_ base: Float, _ exponent: Float) -> Float {
        typealias Pair = (hi: Float, lo: Float)
        func add2(_ x: Float, _ y: Float) -> Pair {
            let s = x + y, v = s - x
            return (s, (x - (s - v)) + (y - v))
        }
        func add2(_ x: Pair, _ y: Float) -> Pair {
            let s = x.hi + y, v = s - x.hi
            return (s, ((x.hi - (s - v)) + (y - v)) + x.lo)
        }
        func add2(_ x: Pair, _ y: Pair) -> Pair {
            let s = x.hi + y.hi, v = s - x.hi
            return (s, ((x.hi - (s - v)) + (y.hi - v)) + (x.lo + y.lo))
        }
        func add(_ x: Pair, _ y: Pair) -> Pair {
            let s = x.hi + y.hi
            return (s, (((x.hi - s) + y.hi) + x.lo) + y.lo)
        }
        func add(_ x: Float, _ y: Pair) -> Pair {
            let s = x + y.hi
            return (s, ((x - s) + y.hi) + y.lo)
        }
        func multiply(_ x: Pair, _ y: Float) -> Pair {
            let s = x.hi * y
            return (s, (-s).addingProduct(x.hi, y).addingProduct(x.lo, y))
        }
        func multiply(_ x: Pair, _ y: Pair) -> Pair {
            let s = x.hi * y.hi
            return (s, (-s).addingProduct(x.hi, y.hi).addingProduct(x.lo, y.hi).addingProduct(x.hi, y.lo))
        }
        func square(_ x: Pair) -> Pair {
            let s = x.hi * x.hi
            return (s, (-s).addingProduct(x.hi, x.hi).addingProduct(x.hi + x.hi, x.lo))
        }
        func divide(_ n: Pair, _ d: Pair) -> Pair {
            let t = 1 / d.hi
            let s = n.hi * t
            let u = (-s).addingProduct(t, n.hi)
            let v = Float(1).addingProduct(-d.hi, t).addingProduct(-d.lo, t)
            return (s, u.addingProduct(n.lo, t).addingProduct(s, v))
        }
        func exponentOf(_ d: Float) -> Int { Int((d.bitPattern >> 23) & 0xff) - 0x7f }

        let magnitude = abs(base)
        let e = exponentOf(magnitude * Float(1 / 0.75))
        let m = magnitude * Float(sign: .plus, exponent: -e, significand: 1)
        var logarithm = multiply((0.69314718246459960938, -1.904654323148236017e-09), Float(e))
        let x = divide(add2(-1, m), add2(1, m))
        let x2 = square(x)
        var t: Float = 0.240320354700088500976562
        t = Float(0.285112679004669189453125).addingProduct(t, x2.hi)
        t = Float(0.400007992982864379882812).addingProduct(t, x2.hi)
        logarithm = add(logarithm, (x.hi * 2, x.lo * 2))
        logarithm = add(logarithm, multiply(multiply(x2, x), add2(multiply(x2, t),
                                                                  (0.66666662693023681640625, 3.69183861259614332084311e-09))))

        let d = multiply(logarithm, exponent)
        let n = ((d.hi + d.lo) * Float(1.442695040888963407359924681001892137426645954152985934135449406931))
            .rounded(.toNearestOrEven)
        var r = add2(d, n * -0.693145751953125)
        r = add2(r, n * -1.428606765330187045e-06)
        let normalized = r.hi + r.lo
        r = (normalized, (r.hi - normalized) + r.lo)
        var u: Float = 0.00136324646882712841033936
        for c: Float in [0.00836596917361021041870117, 0.0416710823774337768554688, 0.166665524244308471679688,
                         0.499999850988388061523438] {
            u = c.addingProduct(u, r.hi)
        }
        let series = add(1, add(r, multiply(square(r), u)))
        return (series.hi + series.lo) * Float(sign: .plus, exponent: Int(n), significand: 1)
    }

    /// `exp(x)` in `x`'s type, as ``NFKMLXHalfPrecision/arithmetic`` selects: torch's vectorized exponential
    /// (``torchExp(_:)``, rounded once to `x`'s type) or MLX's `exp`.
    static func exponential(_ x: MLXArray) -> MLXArray {
        NFKMLXHalfPrecision.arithmetic == .reference ? torchExp(x).asType(x.dtype) : MLX.exp(x)
    }

    /// torch's exact `gelu` of a bfloat16 or float16 `x`, `x · 0.5 · (1 + erf(x · √½))` formed in float32 and
    /// rounded once, with the error function of torch's vectorized kernels: the Abramowitz–Stegun 7.1.26
    /// polynomial with its multiply-adds fused and torch 2.13's exponential (`exp_u20`, Sleef's `expf` for a
    /// 4-lane group holding an argument beyond 87.34). Its gradient is torch's `GeluBackward`,
    /// formed in float32 and rounded once to `x`'s type. On the CPU stream it takes MLX operations, which round
    /// each multiply-add.
    static func torchGELU(_ x: MLXArray) -> MLXArray {
        guard NFKMLXDevice.currentType == .gpu, x.size > 0 else { return geluOperations([x])[0] }
        return torchGELUFunction([x])[0]
    }

    /// torch's `gelu` of a float32 `x` with torch's own gradient: the forward of ``torchGELU(_:)`` and the
    /// backward of torch's vectorized `GeluBackward`, `dy · (x · φ(x) + Φ(x))`, with `Φ` from the same error
    /// function and `φ` from Sleef's exponential. MLX's GPU error function reads up to 13 units high for
    /// arguments from 0.93 to 2, where its `expm1f` reduces by the high part of `ln 2` alone; the bias adds up
    /// in a gradient summed over many positions. On the CPU stream it takes MLXNN's `gelu`, whose error
    /// function is torch's polynomial.
    static func torchTrainableGELU(_ x: MLXArray) -> MLXArray {
        guard NFKMLXDevice.currentType == .gpu, x.size > 0 else { return MLXNN.gelu(x) }
        return torchGELUFunction([x])[0]
    }

    /// torch's `silu` of a bfloat16 or float16 `x`, `x / (1 + exp(−x))` formed in float32 with Sleef's
    /// exponential and rounded once, in one kernel that keeps no float32 copy of `x`. On the CPU stream it
    /// takes MLX operations.
    static func torchSiLU(_ x: MLXArray) -> MLXArray {
        guard NFKMLXDevice.currentType == .gpu, x.size > 0 else { return siluOperations([x])[0] }
        return torchSiLUFunction([x])[0]
    }

    /// torch's CPU float32 `softmax` over the last axis of a float32 `x`: the row's maximum, each
    /// `exp(x − maximum)` by Sleef's `expf`, their sum over 4 vector lanes (each lane's elements in order, the
    /// lanes joined as `(a₀ + a₂) + (a₁ + a₃)`, a row shorter than 4 in order), and each exponential times
    /// `1 / sum`. On the CPU stream it takes MLX's softmax.
    static func torchSoftmax(_ x: MLXArray) -> MLXArray {
        guard NFKMLXDevice.currentType == .gpu, x.size > 0 else { return softmax(x, axis: -1, precise: true) }
        return torchSoftmaxFunction([x])[0]
    }

    /// torch's CPU `softmax` over the last axis of a bfloat16 or float16 `x`, in `x`'s type: the row widened to
    /// float32, its maximum, Sleef's `expf` of each `x − maximum`, the exponentials of whole 4-value vectors summed
    /// over 4 lanes and the lanes joined as `(a₀ + a₂) + (a₁ + a₃)`, the remaining exponentials added in order, and
    /// each exponential times `1 / sum`, rounded once. torch takes the remaining exponentials from the C library's
    /// `expf`, which Sleef's stands in for: 0 to 3 outputs in a million round apart. On the CPU stream it takes
    /// MLX's softmax in float32, rounded once.
    static func torchHalfSoftmax(_ x: MLXArray) -> MLXArray {
        guard NFKMLXDevice.currentType == .gpu, x.size > 0 else {
            return softmax(x.asType(.float32), axis: -1, precise: true).asType(x.dtype)
        }
        return torchHalfSoftmaxFunction([x])[0]
    }

    /// torch's `softplus` of `x` with its default β of 1 and threshold of 20, in `x`'s type: `x` above 20, and
    /// otherwise `log1p(exp(x))` with Sleef's `expf` and `log1pf`, formed in float32 and rounded once. A result
    /// below the least normal float32 is 0, where torch keeps the subnormal. On the CPU stream it takes MLX
    /// operations.
    static func torchSoftplus(_ x: MLXArray) -> MLXArray {
        guard NFKMLXDevice.currentType == .gpu, x.size > 0 else { return softplusOperations([x])[0] }
        return torchSoftplusFunction([x])[0]
    }

    /// torch's `log1p` of `x` from 0 to 10³⁸, in `x`'s type: Sleef's `log1pf`, formed in float32 and rounded once.
    /// MLX's GPU `log1p` bounds only its absolute error, so it reads a small `x` up to 39% apart. On the CPU stream
    /// it takes MLX's `log1p`.
    static func torchLog1p(_ x: MLXArray) -> MLXArray {
        guard NFKMLXDevice.currentType == .gpu, x.size > 0 else { return log1p(x) }
        return torchLog1pFunction([x])[0]
    }

    /// `(values · softmax(scores)).sum()` over the second-to-last axis of float32 `values` and `scores`, as torch
    /// computes it along a non-trailing axis: per column of the trailing axis, the maximum, Sleef's `expf` of each
    /// `score − maximum`, their sum in order, each exponential divided by the sum, each product with its value,
    /// and the products summed by torch's cascade (blocks of up to 16 rows summed in order and the block sums
    /// joined in order). The trailing axis is a whole number of 4-value vectors, which torch vectorizes. On the
    /// CPU stream it takes MLX operations.
    static func torchWindowPool(values: MLXArray, scores: MLXArray) -> MLXArray {
        let (values, scores) = (values.asType(.float32), scores.asType(.float32))
        guard NFKMLXDevice.currentType == .gpu, values.size > 0 else { return windowPoolOperations([values, scores])[0] }
        return torchWindowPoolFunction([values, scores])[0]
    }

    /// The probabilities of torch's float32 `softmax` over one query frame's row of a packed key buffer that holds
    /// only part of its keys, as eager flex attention computes them over Wan Animate's generation buffer.
    /// `generationScores` `[rows, frames · area]` are the chunk's keys, which sit at `f · videoArea + i` of the
    /// buffer's first `generationLimit` positions; `referenceScores` `[rows, referenceCount]` sit from
    /// `referenceStart` within the `referenceLength` positions the query's reference slot spans. Every other
    /// position of those spans is a zero key that scores 0, and the rest of the buffer is masked. Each row's
    /// exponentials sum over 4 lanes by their position in the buffer, as ``torchSoftmax(_:)`` sums a row.
    /// The result is `[rows, frames · area + referenceCount]`. On the CPU stream it takes MLX operations, which sum
    /// in MLX's order.
    static func torchPackedSoftmax(generationScores: MLXArray, referenceScores: MLXArray?, area: Int, frames: Int,
                                   videoArea: Int, generationLimit: Int, referenceStart: Int,
                                   referenceLength: Int) -> MLXArray {
        let rows = generationScores.dim(0), generation = generationScores.dim(1)
        let referenceCount = referenceScores?.dim(1) ?? 0
        precondition(generation == frames * area && area <= videoArea
                     && referenceCount <= referenceLength && generation <= generationLimit,
                     "the scores do not fit the packed buffer the layout describes")
        let zeroKeys = (generationLimit - generation) + (referenceLength - referenceCount)
        guard NFKMLXDevice.currentType == .gpu, generationScores.size > 0 else {
            var scores = generationScores
            if let referenceScores { scores = concatenated([scores, referenceScores], axis: -1) }
            var peak = scores.max(axis: -1, keepDims: true)
            if zeroKeys > 0 { peak = maximum(peak, MLXArray(Float(0))) }
            let exponentials = exp(scores - peak)
            var total = exponentials.sum(axis: -1, keepDims: true)
            if zeroKeys > 0 { total = total + Float(zeroKeys) * exp(-peak) }
            return exponentials / total
        }
        let layout = MLXArray([rows, generation, referenceCount, videoArea, area, frames, generationLimit,
                               referenceStart, referenceLength].map(Int32.init))
        return torchPackedSoftmaxKernel(
            [generationScores, referenceScores ?? MLXArray.zeros([8]), layout],
            grid: (rows * 32, 1, 1), threadGroup: (32, 1, 1),
            outputShapes: [[rows, generation + referenceCount]], outputDTypes: [.float32])[0]
    }

    /// torch's CPU `layer_norm` of a bfloat16, float16, or float32 `x` over its last axis, rounded to `x`'s
    /// type. A missing `weight` is 1 and a missing `bias` 0.
    ///
    /// @discussion torch reads a half-precision row in vectors of 8 values, each widened to two float32
    /// vectors of 4 lanes, and a float32 row in vectors of 4. It sums the moments by Welford's update over
    /// chunks of 16 vectors, combines the chunks in a binary cascade, takes the elements past the last whole
    /// vector one at a time, and joins the 4 lanes. `rstd = 1 / sqrt(max(variance, 0) + eps)`. A
    /// half-precision row's output is `(x · rstd + (−rstd · mean)) · weight + bias`, and a float32 row's
    /// `((x − mean) · rstd) · weight + bias`. The vector steps round each operation, and the scalar steps (the
    /// lanes' join, each remaining element's second moment, and a half-precision row narrower than 8) fuse
    /// their multiply-adds. The kernel computes a row's chunks in parallel and replays torch's cascade over
    /// them, for rows of up to 32 chunks (4,096 half-precision values, 2,048 float32 ones); a wider row's lanes
    /// compute their chunks in order. `moments` selects the release's moment arithmetic: torch 2.13 fuses the
    /// Welford update's multiply-adds and a merge's second moment (``NFKTorchMoments``). On the CPU stream it
    /// takes MLX's fused kernel in float32, rounded once.
    static func torchLayerNorm(_ x: MLXArray, weight: MLXArray?, bias: MLXArray?, eps: Float,
                               moments: NFKTorchMoments = .rounded) -> MLXArray {
        guard NFKMLXDevice.currentType == .gpu, x.size > 0 else {
            return MLXFast.layerNorm(x.asType(.float32), weight: weight?.asType(.float32),
                                     bias: bias?.asType(.float32), eps: eps).asType(x.dtype)
        }
        let width = x.dim(-1)
        let function = moments == .fused ? torchFusedLayerNormFunction : torchLayerNormFunction
        return function([x, weight ?? MLXArray.ones([width], dtype: x.dtype),
                         bias ?? MLXArray.zeros([width], dtype: x.dtype), MLXArray([eps])])[0]
    }

    /// torch's CPU `group_norm` of a float32 channels-last `x` `[batch, …, channels]` in `groups` groups, a missing
    /// `weight` 1 and a missing `bias` 0.
    ///
    /// @discussion torch reads each group's channels of a contiguous `[batch, channels, …]` tensor as one row and
    /// sums its moments as ``torchLayerNorm(_:weight:bias:eps:moments:)`` sums a float32 row with `.fused` moments
    /// (torch 2.13). `rstd = 1 / sqrt(max(variance, 0) + eps)` is formed in float64 with the module's float64 `eps`
    /// and rounded once, on the CPU stream. Each channel takes `scale = rstd · weight` and
    /// `bias = fma(−scale, mean, bias)`, and its values `fma(x, scale, bias)`. On the CPU stream it
    /// takes MLX operations in float32.
    static func torchGroupNorm(_ x: MLXArray, groups: Int, weight: MLXArray?, bias: MLXArray?, eps: Float) -> MLXArray {
        let batch = x.dim(0), channels = x.dim(-1)
        let area = x.size / (batch * channels)
        let planar = x.reshaped([batch, area, channels]).transposed(0, 2, 1).reshaped([batch * groups, -1])
        let grouped = [groups, channels / groups]
        let inputs = [planar.asType(.float32), (weight ?? MLXArray.ones([channels])).asType(.float32).reshaped(grouped),
                      (bias ?? MLXArray.zeros([channels])).asType(.float32).reshaped(grouped), MLXArray(floatParts(eps)),
                      MLXArray([Int32(batch * groups), Int32(planar.dim(1)), Int32(groups), Int32(area)])]
        let normalized = NFKMLXDevice.currentType == .gpu && x.size > 0
            ? torchGroupNormFunction(inputs)[0] : groupNormOperations(inputs)[0]
        return normalized.reshaped([batch, channels, area]).transposed(0, 2, 1).reshaped(x.shape)
    }

    /// The three float32 parts, largest first, whose float64 sum is exactly the float64 nearest the decimal `eps`
    /// prints as: the `double` a torch module's `eps` holds.
    private static func floatParts(_ eps: Float) -> [Float] {
        let wide = Double("\(eps)") ?? Double(eps)
        let high = Float(wide)
        let middle = Float(wide - Double(high))
        return [high, middle, Float(wide - Double(high) - Double(middle))]
    }

    /// Sleef's `expf` from MLX operations, each rounding.
    static func torchExpOperations(_ x: MLXArray) -> MLXArray {
        let overflow = Float(88.72283935546875), underflow = Float(-104)
        let bounded = clip(x, min: underflow, max: overflow)
        let n = stopGradient(round(bounded * Float(1.442695040888963407359924681001892137426645954152985934135449406931)))
        var s = n * Float(-0.693145751953125) + bounded
        s = n * Float(-1.428606765330187045e-06) + s
        var u = MLXArray(Float(0.000198527617612853646278381))
        for coefficient: Float in [0.00139304355252534151077271, 0.00833336077630519866943359,
                                   0.0416664853692054748535156, 0.166666671633720397949219, 0.5] {
            u = u * s + coefficient
        }
        u = 1 + ((s * s) * u + s)
        let exponent = n.asType(.int32)
        let half = exponent >> Int32(1)
        func power(_ e: MLXArray) -> MLXArray { stopGradient(((e + Int32(127)) << Int32(23)).view(dtype: .float32)) }
        u = u * power(half) * power(exponent - half)
        u = which(x .> overflow, MLXArray(Float.infinity), u)
        return which(x .< underflow, MLXArray(Float(0)), u)
    }

    /// torch's exact `gelu` of `[x]` from MLX operations: ``torchGELU(_:)`` on the CPU stream.
    private static func geluOperations(_ inputs: [MLXArray]) -> [MLXArray] {
        let wide = inputs[0].asType(.float32)
        let y = wide * Float(0.5.squareRoot())
        let t = 1 / (Float(0.3275911) * abs(y) + 1)
        let polynomial = (((Float(1.061405429) * t - Float(1.453152027)) * t + Float(1.421413741)) * t
                          - Float(0.284496736)) * t + Float(0.254829592)
        let magnitude = (t * -torchExpOperations(-(y * y))) * polynomial + 1
        return [(wide * 0.5 * (1 + which(y .< 0, -magnitude, magnitude))).asType(inputs[0].dtype)]
    }

    /// torch's `silu` of `[x]` from MLX operations: the gradient of the SiLU kernel.
    private static func siluOperations(_ inputs: [MLXArray]) -> [MLXArray] {
        let wide = inputs[0].asType(.float32)
        return [(wide / (1 + torchExpOperations(-wide))).asType(inputs[0].dtype)]
    }

    /// torch's `softplus` of `[x]` from MLX operations, formed in float32 and rounded once: the gradient of the
    /// softplus kernel. The bound keeps the unselected branch's gradient finite.
    private static func softplusOperations(_ inputs: [MLXArray]) -> [MLXArray] {
        let wide = inputs[0].asType(.float32)
        return [which(wide .> 20, wide, log1p(exp(minimum(wide, 20)))).asType(inputs[0].dtype)]
    }

    /// The window pool of `[values, scores]` from MLX operations: the gradient of the window-pool kernel.
    private static func windowPoolOperations(_ inputs: [MLXArray]) -> [MLXArray] {
        [(inputs[0] * softmax(inputs[1], axis: -2, precise: true)).sum(axis: -2)]
    }

    /// The layer norm of `[x, weight, bias, eps]` from MLX operations in float32, rounded to `x`'s type: the
    /// gradient of the layer-norm kernel.
    private static func layerNormOperations(_ inputs: [MLXArray]) -> [MLXArray] {
        let x = inputs[0].asType(.float32)
        let mean = x.mean(axis: -1, keepDims: true)
        let centered = x - mean
        let normalized = centered * rsqrt(centered.square().mean(axis: -1, keepDims: true) + inputs[3])
        return [(normalized * inputs[1].asType(.float32) + inputs[2].asType(.float32)).asType(inputs[0].dtype)]
    }

    private static let torchExpFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchExpKernel([inputs[0]], grid: (inputs[0].size, 1, 1), threadGroup: (256, 1, 1),
                           outputShapes: [inputs[0].shape], outputDTypes: [.float32])
        }
        VJP { primals, cotangents in [cotangents[0] * exp(primals[0])] }
    }

    private static let torchGELUFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchGELUKernel([inputs[0]], template: [("T", inputs[0].dtype)], grid: (inputs[0].size, 1, 1),
                            threadGroup: (256, 1, 1), outputShapes: [inputs[0].shape], outputDTypes: [inputs[0].dtype])
        }
        VJP { primals, cotangents in
            torchGELUBackwardKernel([primals[0], cotangents[0]], template: [("T", primals[0].dtype)],
                                    grid: (primals[0].size, 1, 1), threadGroup: (256, 1, 1),
                                    outputShapes: [primals[0].shape], outputDTypes: [primals[0].dtype])
        }
    }

    private static let torchExpm1Function = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchExpm1Kernel([inputs[0]], template: [("T", inputs[0].dtype)], grid: (inputs[0].size, 1, 1),
                             threadGroup: (256, 1, 1), outputShapes: [inputs[0].shape], outputDTypes: [inputs[0].dtype])
        }
        VJP { primals, cotangents in [cotangents[0] * exp(primals[0])] }
    }

    private static let torchSigmoidFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchSigmoidKernel([inputs[0]], grid: (inputs[0].size, 1, 1), threadGroup: (256, 1, 1),
                               outputShapes: [inputs[0].shape], outputDTypes: [.float32])
        }
        VJP { primals, cotangents in
            let y = MLX.sigmoid(primals[0])
            return [cotangents[0] * y * (1 - y)]
        }
    }

    private static let torchLogFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchLogKernel([inputs[0]], grid: (inputs[0].size, 1, 1), threadGroup: (256, 1, 1),
                           outputShapes: [inputs[0].shape], outputDTypes: [.float32])
        }
        VJP { primals, cotangents in [cotangents[0] / primals[0]] }
    }

    private static let torchSineFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchSinusoidKernel([inputs[0]], template: [("SINE", true)], grid: (inputs[0].size, 1, 1),
                                threadGroup: (256, 1, 1), outputShapes: [inputs[0].shape], outputDTypes: [.float32])
        }
        VJP { primals, cotangents in [cotangents[0] * MLX.cos(primals[0])] }
    }

    private static let torchCosineFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchSinusoidKernel([inputs[0]], template: [("SINE", false)], grid: (inputs[0].size, 1, 1),
                                threadGroup: (256, 1, 1), outputShapes: [inputs[0].shape], outputDTypes: [.float32])
        }
        VJP { primals, cotangents in [-cotangents[0] * MLX.sin(primals[0])] }
    }

    private static let torchSiLUFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchSiLUKernel([inputs[0]], template: [("T", inputs[0].dtype)], grid: (inputs[0].size, 1, 1),
                            threadGroup: (256, 1, 1), outputShapes: [inputs[0].shape], outputDTypes: [inputs[0].dtype])
        }
        VJP { primals, cotangents in vjp(siluOperations, primals: primals, cotangents: cotangents).1 }
    }

    private static let torchSoftmaxFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            let x = inputs[0]
            let size = x.dim(-1), rows = x.size / size
            let probabilities = torchSoftmaxKernel(
                [x.reshaped([rows, size]), MLXArray([Int32(rows), Int32(size)])],
                grid: (rows * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, size]], outputDTypes: [.float32])[0]
            return [probabilities.reshaped(x.shape)]
        }
        VJP { primals, cotangents in
            vjp({ [softmax($0[0], axis: -1, precise: true)] }, primals: primals, cotangents: cotangents).1
        }
    }

    private static let torchHalfSoftmaxFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            let x = inputs[0]
            let size = x.dim(-1), rows = x.size / size
            let probabilities = torchHalfSoftmaxKernel(
                [x.reshaped([rows, size]), MLXArray([Int32(rows), Int32(size)])],
                template: [("T", x.dtype)], grid: (rows * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, size]], outputDTypes: [x.dtype])[0]
            return [probabilities.reshaped(x.shape)]
        }
        VJP { primals, cotangents in
            vjp({ [softmax($0[0].asType(.float32), axis: -1, precise: true).asType($0[0].dtype)] },
                primals: primals, cotangents: cotangents).1
        }
    }

    private static let torchSoftplusFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchSoftplusKernel([inputs[0]], template: [("T", inputs[0].dtype)], grid: (inputs[0].size, 1, 1),
                                threadGroup: (256, 1, 1), outputShapes: [inputs[0].shape],
                                outputDTypes: [inputs[0].dtype])
        }
        VJP { primals, cotangents in vjp(softplusOperations, primals: primals, cotangents: cotangents).1 }
    }

    private static let torchLog1pFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            torchLog1pKernel([inputs[0]], template: [("T", inputs[0].dtype)], grid: (inputs[0].size, 1, 1),
                             threadGroup: (256, 1, 1), outputShapes: [inputs[0].shape], outputDTypes: [inputs[0].dtype])
        }
        VJP { primals, cotangents in [cotangents[0] / (1 + primals[0])] }
    }

    private static let torchWindowPoolFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            let shape = inputs[0].shape
            let window = shape[shape.count - 2], width = shape[shape.count - 1]
            let outer = inputs[0].size / max(window * width, 1)
            let pooled = torchWindowPoolKernel(
                [inputs[0].reshaped([outer, window, width]), inputs[1].reshaped([outer, window, width]),
                 MLXArray([Int32(outer), Int32(window), Int32(width)])],
                grid: (outer * width, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[outer, width]], outputDTypes: [.float32])[0]
            return [pooled.reshaped(Array(shape.dropLast(2)) + [width])]
        }
        VJP { primals, cotangents in vjp(windowPoolOperations, primals: primals, cotangents: cotangents).1 }
    }

    private static let torchGroupNormFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            let x = inputs[0]
            let rows = x.dim(0)
            let template: [(String, any KernelTemplateArg)] = [("T", DType.float32), ("H", 1), ("F", 1)]
            let moments = torchRowMomentsKernel(
                [x, inputs[3], inputs[4]], template: template, grid: (rows * 32, 1, 1), threadGroup: (32, 1, 1),
                outputShapes: [[rows, 2]], outputDTypes: [.float32])[0]
            let epsilon = inputs[3].asType(.float64, stream: .cpu).sum(stream: .cpu)
            let variance = maximum(moments[0..., 1].asType(.float64, stream: .cpu), MLXArray(Double(0)), stream: .cpu)
            let rstd = MLX.divide(MLXArray(Double(1)), sqrt(MLX.add(variance, epsilon, stream: .cpu), stream: .cpu),
                                  stream: .cpu).asType(.float32, stream: .cpu)
            return torchGroupNormKernel(
                [x, moments[0..., 0], rstd, inputs[1], inputs[2], inputs[4]], grid: (x.size, 1, 1),
                threadGroup: (256, 1, 1), outputShapes: [x.shape], outputDTypes: [.float32])
        }
        VJP { primals, cotangents in vjp(groupNormOperations, primals: primals, cotangents: cotangents).1 }
    }

    /// torch's group norm of `[x, weight, bias, epsilon, shape]` from MLX operations: the gradient of the
    /// group-norm kernels. `x` is `[batch · groups, channels / groups · area]`, `weight` and `bias`
    /// `[groups, channels / groups]`, and `epsilon` the three float32 parts of torch's float64 `eps`.
    private static func groupNormOperations(_ inputs: [MLXArray]) -> [MLXArray] {
        let x = inputs[0]
        let (groups, perGroup) = (inputs[1].dim(0), inputs[1].dim(1))
        let rows = x.dim(0), area = x.dim(1) / perGroup
        let mean = x.mean(axis: -1, keepDims: true)
        let centered = x - mean
        let normalized = (centered * rsqrt(centered.square().mean(axis: -1, keepDims: true) + inputs[3].sum()))
            .reshaped([rows / groups, groups, perGroup, area])
        let weight = inputs[1].reshaped([1, groups, perGroup, 1]), bias = inputs[2].reshaped([1, groups, perGroup, 1])
        return [(normalized * weight + bias).reshaped([rows, -1])]
    }

    private static let torchLayerNormFunction = layerNormFunction(fused: 0)
    private static let torchFusedLayerNormFunction = layerNormFunction(fused: 1)

    private static func layerNormFunction(fused: Int) -> ([MLXArray]) -> [MLXArray] {
        NFKMLXCustomFunction.make {
            Forward { inputs in
                let x = inputs[0]
                let width = x.dim(-1), rows = x.size / width
                let shape = MLXArray([Int32(rows), Int32(width)])
                let template: [(String, any KernelTemplateArg)] = [("T", x.dtype), ("H", x.dtype == .float32 ? 1 : 2),
                                                                   ("F", fused)]
                let normalized = torchLayerNormKernel(
                    [x.reshaped([rows, width]), inputs[1], inputs[2], inputs[3], shape], template: template,
                    grid: (rows * 32, 1, 1), threadGroup: (32, 1, 1), outputShapes: [[rows, width]],
                    outputDTypes: [x.dtype])[0]
                return [normalized.reshaped(x.shape)]
            }
            VJP { primals, cotangents in vjp(layerNormOperations, primals: primals, cotangents: cotangents).1 }
        }
    }

    /// Turns off Metal's fusing of a multiply and an add written in one expression. Each reference kernel rounds
    /// every step torch's vector code rounds and fuses only through `fma`; a fused `x · pdf + cdf` in GELU's
    /// gradient rounds 966 of 8,192 values apart from torch's.
    static let metalContractOff = "#pragma METAL fp contract(off)\n"

    /// Sleef's `expf` in Metal, shared by the kernels that exponentiate.
    private static let torchExpHeader = metalContractOff + """
        inline float nfk_torch_expf(const float value) {
            const float n = rint(value * 1.442695040888963407359924681001892137426645954152985934135449406931f);
            float s = fma(n, -0.693145751953125f, value);
            s = fma(n, -1.428606765330187045e-06f, s);
            float u = 0.000198527617612853646278381f;
            u = fma(u, s, 0.00139304355252534151077271f);
            u = fma(u, s, 0.00833336077630519866943359f);
            u = fma(u, s, 0.0416664853692054748535156f);
            u = fma(u, s, 0.166666671633720397949219f);
            u = fma(u, s, 0.5f);
            const float square = s * s;
            u = 1.0f + fma(square, u, s);
            const int exponent = int(clamp(n, -150.0f, 150.0f));
            const int half_exponent = exponent >> 1;
            u = u * as_type<float>((half_exponent + 127) << 23);
            u = u * as_type<float>((exponent - half_exponent + 127) << 23);
            if (value > 88.72283935546875f) { u = INFINITY; }
            if (value < -104.0f) { u = 0.0f; }
            return u;
        }
        """

    /// torch's `Vectorized<float>::exp_u20` on NEON, the exponential inside its float32 error function from
    /// torch 2.13 on: `n = round(x / ln 2)` half away from zero, the remainder reduced by both parts of `ln 2`, a
    /// degree-5 polynomial in two fused halves, and `2ⁿ · (1 + p)` as one fused multiply-add. torch takes Sleef's
    /// `expf` for a whole 4-lane vector when any lane's magnitude exceeds 87.34, so a kernel passes whether its
    /// aligned group of four holds such an argument.
    private static let torchErfExpHeader = """
        inline float nfk_torch_exp_u20(const float value, const bool special_group) {
            if (special_group) { return nfk_torch_expf(value); }
            const float n = metal::round(value * 1.4426950216293335f);
            float r = fma(-n, 0.693145751953125f, value);
            r = fma(-n, 1.428606765330187e-06f, r);
            const float scale = as_type<float>((int(n) << 23) + 0x3f800000);
            const float r2 = r * r;
            float p = fma(r, 0.008247390389442444f, 0.04189976677298546f);
            float q = fma(r, 0.16668395698070526f, 0.4999912679195404f);
            q = fma(p, r2, q);
            p = 0.9999994039535522f * r;
            const float poly = fma(q, r2, p);
            return fma(poly, scale, scale);
        }
        // MLX binds an input of fewer than eight values in the constant address space, so a pointer into an input
        // takes its address space from the input.
        template <typename P>
        inline bool nfk_torch_erf_group_special(P x, const uint index, const uint count) {
            const uint first = index & ~3u;
            const uint last = metal::min(first + 4u, count);
            bool special = false;
            for (uint lane = first; lane < last; lane++) {
                const float y = float(x[lane]) * 0.70710678118654752440f;
                const float square = y * y;
                special = special || metal::abs(-square) > 87.34195709228516f;
            }
            return special;
        }
        """

    /// Sleef's `log1pf` in Metal over `d ≥ 0`, softplus's `exp(x)` among them: `1 + d` scaled by a power of two `2ᵉ`
    /// into [0.75, 1.5), the logarithm of the scaled value formed from `m / (2 + m)` in double-float arithmetic with
    /// a short odd polynomial, and `e · ln 2` added in two parts. It matches torch's `log1p` from 0 to 10³⁸; softplus
    /// reads it up to `exp(20)`. Sleef's cases for `1 + d` below the least normal value, for `d ≤ −1`, and for −0 are
    /// unreachable from `d ≥ 0` and left out.
    private static let torchLog1pHeader = """
        inline float nfk_torch_log1pf(const float d) {
            const float dp1 = d + 1.0f;
            const float scaled = dp1 * (1.0f / 0.75f);
            const int e = ((as_type<int>(scaled) >> 23) & 0xff) - 0x7f;
            const float t = as_type<float>(as_type<int>(1.0f) + ((-e) << 23));
            const float m = fma(d, t, t - 1.0f);
            const float fe = float(e);
            const float sh = 0.69314718246459960938f * fe;
            const float sl = fma(-1.904654323148236017e-09f, fe, fma(0.69314718246459960938f, fe, -sh));
            const float ah = 2.0f + m;
            const float al = (2.0f - ah) + m;
            const float rt = 1.0f / ah;
            const float qs = m * rt;
            const float qu = fma(rt, m, -qs);
            const float qv = -fma(al, rt, fma(ah, rt, -1.0f));
            const float xl = fma(qs, qv, qu);
            const float x2 = qs * qs;
            float p = 0.3027294874f;
            p = fma(p, x2, 0.3996108174f);
            p = fma(p, x2, 0.6666694880f);
            const float yh = qs * 2.0f;
            const float yl = xl * 2.0f;
            const float s1 = sh + yh;
            const float s1l = (((sh - s1) + yh) + sl) + yl;
            const float w = (x2 * qs) * p;
            const float s2 = s1 + w;
            const float s2l = ((s1 - s2) + w) + s1l;
            return s2 + s2l;
        }
        """

    /// Sleef's `expm1f` in Metal: `exp(a)` in double-float arithmetic (`expk2f`), `a` reduced by
    /// `q = rint(a / ln 2)` in two parts, a polynomial whose last three terms carry double-float, `2^q` applied to
    /// both halves, then the 1 subtracted in double-float and the halves added.
    private static let torchExpm1Header = metalContractOff + """
        inline float2 nfk_df_add2(const float2 x, const float y) {
            const float s = x.x + y;
            const float v = s - x.x;
            return float2(s, ((x.x - (s - v)) + (y - v)) + x.y);
        }
        inline float2 nfk_df_add2(const float2 x, const float2 y) {
            const float s = x.x + y.x;
            const float v = s - x.x;
            return float2(s, ((x.x - (s - v)) + (y.x - v)) + (x.y + y.y));
        }
        inline float2 nfk_df_add(const float x, const float2 y) {
            const float s = x + y.x;
            return float2(s, ((x - s) + y.x) + y.y);
        }
        inline float2 nfk_df_mul(const float2 x, const float y) {
            const float s = x.x * y;
            return float2(s, fma(x.y, y, fma(x.x, y, -s)));
        }
        inline float2 nfk_df_mul(const float2 x, const float2 y) {
            const float s = x.x * y.x;
            return float2(s, fma(x.x, y.y, fma(x.y, y.x, fma(x.x, y.x, -s))));
        }
        inline float2 nfk_df_square(const float2 x) {
            const float s = x.x * x.x;
            return float2(s, fma(x.x + x.x, x.y, fma(x.x, x.x, -s)));
        }
        inline float nfk_ldexp2(const float d, const int e) {
            return d * as_type<float>(((e >> 1) + 127) << 23) * as_type<float>(((e - (e >> 1)) + 127) << 23);
        }
        inline float nfk_torch_expm1f(const float a) {
            const int q = int(rint(a * 1.442695040888963407359924681001892137426645954152985934135449406931f));
            float2 s = nfk_df_add2(float2(a, 0.0f), float(q) * -0.693145751953125f);
            s = nfk_df_add2(s, float(q) * -1.428606765330187045e-06f);
            float u = 0.1980960224e-3f;
            u = fma(u, s.x, 0.1394256484e-2f);
            u = fma(u, s.x, 0.8333456703e-2f);
            u = fma(u, s.x, 0.4166637361e-1f);
            float2 t = nfk_df_add2(nfk_df_mul(s, u), 0.166666659414234244790680580464e+0f);
            t = nfk_df_add2(nfk_df_mul(s, t), 0.5f);
            t = nfk_df_add2(s, nfk_df_mul(nfk_df_square(s), t));
            t = nfk_df_add(1.0f, t);
            t = float2(nfk_ldexp2(t.x, q), nfk_ldexp2(t.y, q));
            if (a < -104.0f) { t = float2(0.0f); }
            const float2 d = nfk_df_add2(t, -1.0f);
            float r = d.x + d.y;
            if (a > 88.72283172607421875f) { r = INFINITY; }
            if (a < -16.635532333438687426013570f) { r = -1.0f; }
            if (as_type<uint>(a) == 0x80000000u) { r = -0.0f; }
            return r;
        }
        """

    /// Sleef's `sinf` and `cosf` in Metal over the double-float helpers of ``torchExpm1Header``. The reduction
    /// constants are π's high, middle, and low float parts (halved for the cosine's π/2 steps).
    private static let torchSinusoidHeader = torchExpm1Header + """
        inline float2 nfk_df_add_ff(const float x, const float y) {
            const float s = x + y;
            return float2(s, (x - s) + y);
        }
        inline float2 nfk_df_add_df_f(const float2 x, const float y) {
            const float s = x.x + y;
            return float2(s, ((x.x - s) + y) + x.y);
        }
        inline float nfk_df_mul_to_float(const float2 x, const float2 y) {
            return fma(x.x, y.x, fma(x.y, y.x, x.x * y.y));
        }
        constant float nfk_pi_a = 3.1414794921875f;
        constant float nfk_pi_b = 0.00011315941810607910156f;
        constant float nfk_pi_c = 1.9841872589410058936e-09f;
        inline float nfk_sinusoid_polynomial(const float2 t) {
            const float2 s = nfk_df_square(t);
            float u = 2.6083159809786593541503e-06f;
            u = fma(u, s.x, -0.0001981069071916863322258f);
            u = fma(u, s.x, 0.00833307858556509017944336f);
            const float2 x = nfk_df_add(1.0f, nfk_df_mul(nfk_df_add_ff(-0.166666597127914428710938f, u * s.x), s));
            return nfk_df_mul_to_float(t, x);
        }
        inline float nfk_torch_sinf(const float d) {
            const float u = rint(d * 0.318309886183790671537767526745028724f);
            const int q = int(u);
            const float v = fma(u, -nfk_pi_a, d);
            float2 s = float2(v, 0.0f);
            s = nfk_df_add2(s, u * -nfk_pi_b);
            s = nfk_df_add_df_f(s, u * -nfk_pi_c);
            float r = nfk_sinusoid_polynomial(s);
            if ((q & 1) != 0) { r = -r; }
            if (as_type<uint>(d) == 0x80000000u) { r = d; }
            return r;
        }
        inline float nfk_torch_cosf(const float d) {
            const float dq = fma(rint(fma(d, 0.318309886183790671537767526745028724f, -0.5f)), 2.0f, 1.0f);
            const int q = int(rint(dq));
            float2 s = nfk_df_add2(float2(d, 0.0f), dq * (-nfk_pi_a * 0.5f));
            s = nfk_df_add2(s, dq * (-nfk_pi_b * 0.5f));
            s = nfk_df_add2(s, dq * (-nfk_pi_c * 0.5f));
            float r = nfk_sinusoid_polynomial(s);
            if ((q & 2) == 0) { r = -r; }
            return r;
        }
        """

    /// Sleef's `logf` in Metal over the double-float helpers of ``torchSinusoidHeader``.
    private static let torchLogHeader = torchSinusoidHeader + """
        inline float2 nfk_df_add_dd(const float2 x, const float2 y) {
            const float s = x.x + y.x;
            return float2(s, (((x.x - s) + y.x) + x.y) + y.y);
        }
        inline float2 nfk_df_div(const float2 n, const float2 d) {
            const float t = 1.0f / d.x;
            const float s = n.x * t;
            const float u = fma(t, n.x, -s);
            const float v = fma(-d.y, t, fma(-d.x, t, 1.0f));
            return float2(s, fma(s, v, fma(n.y, t, u)));
        }
        inline float nfk_torch_logf(const float value) {
            // The GPU flushes subnormal arithmetic to zero, so a subnormal argument's 2^64 scaling is built from
            // its fraction bits: fraction · 2^-149 · 2^64 is the float fraction · 2^-85, exact and normal.
            const uint bits = as_type<uint>(value);
            const uint magnitude = bits & 0x7fffffffu;
            const bool tiny = (bits & 0x7f800000u) == 0u;
            const float d = tiny ? float(bits & 0x007fffffu) * as_type<float>(0x15000000u) : value;
            int e = int((as_type<uint>(d * 1.33333337306976318359375f) >> 23) & 0xffu) - 0x7f;
            const float m = as_type<float>(as_type<int>(d) - (e << 23));
            if (tiny) { e -= 64; }
            float2 s = nfk_df_mul(float2(0.69314718246459960938f, -1.904654323148236017e-09f), float(e));
            const float2 x = nfk_df_div(nfk_df_add2(float2(-1.0f, 0.0f), m), nfk_df_add2(float2(1.0f, 0.0f), m));
            const float x2 = x.x * x.x;
            float t = 0.3027294874f;
            t = fma(t, x2, 0.3996108174f);
            t = fma(t, x2, 0.6666694880f);
            s = nfk_df_add_dd(s, float2(x.x * 2.0f, x.y * 2.0f));
            s = nfk_df_add_df_f(s, (x2 * x.x) * t);
            float r = s.x + s.y;
            if (magnitude == 0x7f800000u) { r = INFINITY; }
            if ((bits >> 31) != 0u || magnitude > 0x7f800000u) { r = NAN; }
            if (magnitude == 0u) { r = -INFINITY; }
            return r;
        }
        """

    private static let torchLogKernel = MLXFast.metalKernel(
        name: "nfk_torch_log",
        inputNames: ["x"],
        outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            y[index] = nfk_torch_logf(x[index]);
        """,
        header: torchLogHeader)

    private static let torchSigmoidKernel = MLXFast.metalKernel(
        name: "nfk_torch_sigmoid",
        inputNames: ["x"],
        outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            y[index] = 1.0f / (1.0f + nfk_torch_expf(0.0f - x[index]));
        """,
        header: torchExpHeader)

    private static let torchSinusoidKernel = MLXFast.metalKernel(
        name: "nfk_torch_sinusoid",
        inputNames: ["x"],
        outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            y[index] = SINE ? nfk_torch_sinf(x[index]) : nfk_torch_cosf(x[index]);
        """,
        header: torchSinusoidHeader)

    private static let torchExpm1Kernel = MLXFast.metalKernel(
        name: "nfk_torch_expm1",
        inputNames: ["x"],
        outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            y[index] = T(nfk_torch_expm1f(float(x[index])));
        """,
        header: torchExpm1Header)

    private static let torchExpKernel = MLXFast.metalKernel(
        name: "nfk_torch_exp",
        inputNames: ["x"],
        outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            y[index] = nfk_torch_expf(x[index]);
        """,
        header: torchExpHeader)

    // torch's `Vectorized<float>::erf` on NEON: `fmadd` is a fused multiply-add, every other step rounds, and the
    // exponential is `exp_u20` over 4-lane groups.
    private static let torchGELUKernel = MLXFast.metalKernel(
        name: "nfk_torch_gelu",
        inputNames: ["x"],
        outputNames: ["out"],
        source: """
            uint index = thread_position_in_grid.x;
            const bool special_group = nfk_torch_erf_group_special(x, index, threads_per_grid.x);
            const float value = float(x[index]);
            const float y = value * 0.70710678118654752440f;
            const float magnitude_y = metal::abs(y);
            const float t = metal::precise::divide(1.0f, fma(0.3275911f, magnitude_y, 1.0f));
            float r = fma(1.061405429f, t, -1.453152027f);
            r = fma(r, t, 1.421413741f);
            r = fma(r, t, -0.284496736f);
            r = fma(r, t, 0.254829592f);
            const float square = y * y;
            const float decay = -nfk_torch_exp_u20(-square, special_group);
            const float scaled = t * decay;
            const float magnitude = fma(scaled, r, 1.0f);
            const float erf_value = as_type<float>(as_type<uint>(magnitude) ^ (as_type<uint>(y) & 0x80000000u));
            const float half_value = value * 0.5f;
            const float sum = 1.0f + erf_value;
            out[index] = T(half_value * sum);
        """,
        header: torchExpHeader + torchErfExpHeader)

    // torch's vectorized `GeluBackward`: the forward's error function, then `0.5 · (1 + erf)` and
    // `(1/√(2π)) · exp(x · x · −0.5)`, each step rounding.
    private static let torchGELUBackwardKernel = MLXFast.metalKernel(
        name: "nfk_torch_gelu_backward",
        inputNames: ["x", "dy"],
        outputNames: ["dx"],
        source: """
            uint index = thread_position_in_grid.x;
            const bool special_group = nfk_torch_erf_group_special(x, index, threads_per_grid.x);
            const float value = float(x[index]);
            const float y = value * 0.70710678118654752440f;
            const float magnitude_y = metal::abs(y);
            const float t = metal::precise::divide(1.0f, fma(0.3275911f, magnitude_y, 1.0f));
            float r = fma(1.061405429f, t, -1.453152027f);
            r = fma(r, t, 1.421413741f);
            r = fma(r, t, -0.284496736f);
            r = fma(r, t, 0.254829592f);
            const float square_y = y * y;
            const float decay = -nfk_torch_exp_u20(-square_y, special_group);
            const float scaled = t * decay;
            const float magnitude = fma(scaled, r, 1.0f);
            const float erf_value = as_type<float>(as_type<uint>(magnitude) ^ (as_type<uint>(y) & 0x80000000u));
            const float sum = 1.0f + erf_value;
            const float cdf = 0.5f * sum;
            const float square = value * value;
            const float exponent = square * -0.5f;
            const float pdf = 0.39894228040143267794f * nfk_torch_expf(exponent);
            const float tangent = value * pdf;
            const float slope = tangent + cdf;
            dx[index] = T(float(dy[index]) * slope);
        """,
        header: torchExpHeader + torchErfExpHeader)

    private static let torchSiLUKernel = MLXFast.metalKernel(
        name: "nfk_torch_silu",
        inputNames: ["x"],
        outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            const float value = float(x[index]);
            const float denominator = 1.0f + nfk_torch_expf(-value);
            y[index] = T(metal::precise::divide(value, denominator));
        """,
        header: torchExpHeader)

    private static let torchSoftmaxKernel = MLXFast.metalKernel(
        name: "nfk_torch_softmax",
        inputNames: ["x", "shape"],
        outputNames: ["y"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint t = thread_position_in_threadgroup.x;
            const int rows = shape[0];
            const int size = shape[1];
            if (int(row) >= rows) { return; }
            auto X = x + ulong(row) * ulong(size);
            device float* Y = y + ulong(row) * ulong(size);
            threadgroup float lanes[4];
            threadgroup float shared[2];
            float peak = -INFINITY;
            for (int k = int(t); k < size; k += 32) { peak = max(peak, X[k]); }
            peak = simd_max(peak);
            for (int k = int(t); k < size; k += 32) { Y[k] = nfk_torch_expf(X[k] - peak); }
            threadgroup_barrier(mem_flags::mem_device);
            if (size < 4) {
                if (t == 0) {
                    float total = Y[0];
                    for (int k = 1; k < size; ++k) { total = total + Y[k]; }
                    shared[0] = metal::precise::divide(1.0f, total);
                }
            } else {
                if (t < 4) {
                    float total = Y[t];
                    int d = 4;
                    const int whole = size - size % 4;
                    for (; d < whole; d += 4) { total = total + Y[d + int(t)]; }
                    if (int(t) < size - d) { total = total + Y[d + int(t)]; }
                    lanes[t] = total;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t == 0) {
                    const float first = lanes[0] + lanes[2];
                    const float second = lanes[1] + lanes[3];
                    shared[0] = metal::precise::divide(1.0f, first + second);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float reciprocal = shared[0];
            for (int k = int(t); k < size; k += 32) { Y[k] = Y[k] * reciprocal; }
        """,
        header: torchExpHeader)

    private static let torchSoftplusKernel = MLXFast.metalKernel(
        name: "nfk_torch_softplus",
        inputNames: ["x"],
        outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            const float value = float(x[index]);
            y[index] = T(value > 20.0f ? value : nfk_torch_log1pf(nfk_torch_expf(value)));
        """,
        header: torchExpHeader + torchLog1pHeader)

    private static let torchLog1pKernel = MLXFast.metalKernel(
        name: "nfk_torch_log1p",
        inputNames: ["x"],
        outputNames: ["y"],
        source: """
            uint index = thread_position_in_grid.x;
            y[index] = T(nfk_torch_log1pf(float(x[index])));
        """,
        header: torchLog1pHeader)

    // Lanes 0 to 3 sum the exponentials of whole 4-value vectors, and the first thread adds the rest in order.
    private static let torchHalfSoftmaxKernel = MLXFast.metalKernel(
        name: "nfk_torch_half_softmax",
        inputNames: ["x", "shape"],
        outputNames: ["y"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint t = thread_position_in_threadgroup.x;
            const int rows = shape[0];
            const int size = shape[1];
            if (int(row) >= rows) { return; }
            auto X = x + ulong(row) * ulong(size);
            device T* Y = y + ulong(row) * ulong(size);
            threadgroup float lanes[4];
            threadgroup float shared[1];
            float peak = -INFINITY;
            for (int k = int(t); k < size; k += 32) { peak = max(peak, float(X[k])); }
            peak = simd_max(peak);
            const int whole = size - size % 4;
            if (t < 4) {
                float total = 0.0f;
                for (int k = int(t); k < whole; k += 4) { total = total + nfk_torch_expf(float(X[k]) - peak); }
                lanes[t] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                float total = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
                for (int k = whole; k < size; ++k) { total = total + nfk_torch_expf(float(X[k]) - peak); }
                shared[0] = metal::precise::divide(1.0f, total);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float reciprocal = shared[0];
            for (int k = int(t); k < size; k += 32) { Y[k] = T(nfk_torch_expf(float(X[k]) - peak) * reciprocal); }
        """,
        header: torchExpHeader)

    // A thread per column. torch's cascade sums up to 4 levels, each level's step 2^max(4, ⌈log₂ window⌉ / 4) rows.
    private static let torchWindowPoolKernel = MLXFast.metalKernel(
        name: "nfk_torch_window_pool",
        inputNames: ["v", "s", "shape"],
        outputNames: ["y"],
        source: """
            const uint index = thread_position_in_grid.x;
            const int outer = shape[0];
            const int window = shape[1];
            const int width = shape[2];
            if (ulong(index) >= ulong(outer) * ulong(width)) { return; }
            const int o = int(index / uint(width));
            const int c = int(index % uint(width));
            auto S = s + ulong(o) * ulong(window) * ulong(width) + ulong(c);
            auto V = v + ulong(o) * ulong(window) * ulong(width) + ulong(c);
            float peak = S[0];
            for (int k = 1; k < window; ++k) { peak = max(peak, S[k * width]); }
            float total = nfk_torch_expf(S[0] - peak);
            for (int k = 1; k < window; ++k) { total = total + nfk_torch_expf(S[k * width] - peak); }
            int bits = 0;
            while ((1 << bits) < window) { ++bits; }
            const int power = max(4, bits / 4);
            const int step = 1 << power;
            const int mask = step - 1;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int i = 0;
            while (i + step <= window) {
                for (int j = 0; j < step; ++j, ++i) {
                    const float weight = metal::precise::divide(nfk_torch_expf(S[i * width] - peak), total);
                    const float product = V[i * width] * weight;
                    acc[0] = acc[0] + product;
                }
                for (int j = 1; j < 4; ++j) {
                    acc[j] = acc[j] + acc[j - 1];
                    acc[j - 1] = 0.0f;
                    if ((i & (mask << (j * power))) != 0) { break; }
                }
            }
            for (; i < window; ++i) {
                const float weight = metal::precise::divide(nfk_torch_expf(S[i * width] - peak), total);
                const float product = V[i * width] * weight;
                acc[0] = acc[0] + product;
            }
            for (int j = 1; j < 4; ++j) { acc[0] = acc[0] + acc[j]; }
            y[index] = acc[0];
        """,
        header: torchExpHeader)

    // Lanes 0 to 3 walk the buffer positions of their lane in order: the generation span, then the reference slot.
    // A masked position's exponential is 0 and leaves a lane's sum unchanged, so the walk skips it.
    private static let torchPackedSoftmaxKernel = MLXFast.metalKernel(
        name: "nfk_torch_packed_softmax",
        inputNames: ["generation", "reference", "layout"],
        outputNames: ["probabilities"],
        source: """
            const uint row = threadgroup_position_in_grid.x;
            const uint t = thread_position_in_threadgroup.x;
            const int rows = layout[0];
            const int count = layout[1];
            const int reference_count = layout[2];
            const int video_area = layout[3];
            const int area = layout[4];
            const int frames = layout[5];
            const int generation_limit = layout[6];
            const int reference_start = layout[7];
            const int reference_length = layout[8];
            if (int(row) >= rows) { return; }
            const auto G = generation + ulong(row) * ulong(count);
            const auto R = reference + ulong(row) * ulong(reference_count);
            device float* P = probabilities + ulong(row) * ulong(count + reference_count);
            threadgroup float lanes[4];
            threadgroup float shared[1];
            float peak = -INFINITY;
            for (int k = int(t); k < count; k += 32) { peak = max(peak, G[k]); }
            for (int k = int(t); k < reference_count; k += 32) { peak = max(peak, R[k]); }
            peak = simd_max(peak);
            if (generation_limit > count || reference_length > reference_count) { peak = max(peak, 0.0f); }
            if (t < 4) {
                float total = 0.0f;
                for (int p = int(t); p < generation_limit; p += 4) {
                    const int f = p / video_area;
                    const int i = p % video_area;
                    const float score = (f < frames && i < area) ? G[f * area + i] : 0.0f;
                    total = total + nfk_torch_expf(score - peak);
                }
                if (reference_length > 0) {
                    int p = reference_start + (int(t) - reference_start % 4 + 4) % 4;
                    for (; p < reference_start + reference_length; p += 4) {
                        const int i = p - reference_start;
                        const float score = i < reference_count ? R[i] : 0.0f;
                        total = total + nfk_torch_expf(score - peak);
                    }
                }
                lanes[t] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                const float first = lanes[0] + lanes[2];
                const float second = lanes[1] + lanes[3];
                shared[0] = metal::precise::divide(1.0f, first + second);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float reciprocal = shared[0];
            for (int k = int(t); k < count; k += 32) { P[k] = nfk_torch_expf(G[k] - peak) * reciprocal; }
            for (int k = int(t); k < reference_count; k += 32) {
                P[count + k] = nfk_torch_expf(R[k] - peak) * reciprocal;
            }
        """,
        header: torchExpHeader)

    // Each vector step is its own statement, so the compiler fuses no multiply-add torch's vector code
    // rounds; `fma` marks each one torch's scalar code fuses.
    /// The Welford update and the merge of two partial moments torch's `RowwiseMoments` vector code takes, every
    /// step rounded (`F` 0, torch 2.9 and earlier) or with torch 2.13's fused multiply-adds (`F` 1).
    private static let torchMomentsHeader = metalContractOff + """
        template <int F>
        inline void nfk_welford(thread float& m1, thread float& m2, float value, float c) {
            const float delta = value - m1;
            if (F) {
                m1 = fma(c, delta, m1);
                const float residual = value - m1;
                m2 = fma(delta, residual, m2);
            } else {
                const float step = delta * c;
                m1 = m1 + step;
                const float residual = value - m1;
                const float product = delta * residual;
                m2 = m2 + product;
            }
        }

        template <int F>
        inline void nfk_merge(thread float& m1, thread float& m2, thread int& count, float m1_add, float m2_add,
                              int count_add) {
            const int total = count + count_add;
            const float weight = total == 0 ? 0.0f : metal::precise::divide(float(count_add), float(total));
            const float delta = m1_add - m1;
            const float step = weight * delta;
            if (F) {
                const float base = m2 + m2_add;
                const float shifted = delta * float(count);
                m1 = m1 + step;
                m2 = fma(shifted, step, base);
            } else {
                m1 = m1 + step;
                const float square = delta * delta;
                const float scaled = square * weight;
                const float spread = scaled * float(count);
                const float inner = m2_add + spread;
                m2 = m2 + inner;
            }
            count = total;
        }

        """

    /// The start of a row-per-threadgroup kernel over `x` `[rows, N]` (`shape` `[rows, N, …]`, 32 threads): torch's
    /// `RowwiseMoments` of row `row`, leaving `stats` `[rstd, −rstd · mean, mean, variance]` for every thread.
    private static let torchRowMomentsSource = """
            const uint row = threadgroup_position_in_grid.x;
            const uint t = thread_position_in_threadgroup.x;
            const int rows = shape[0];
            const int N = shape[1];
            if (int(row) >= rows) { return; }
            auto X = x + ulong(row) * ulong(N);
            const int n = N / (4 * H);
            const int m = (n + 15) / 16;
            const bool stored = m <= 32;
            threadgroup float chunk_m1[32][2][4];
            threadgroup float chunk_m2[32][2][4];
            threadgroup float lane_m1[4];
            threadgroup float lane_m2[4];
            threadgroup float stats[4];
            float c[16];
            for (int j = 0; j < 16; ++j) { c[j] = metal::precise::divide(1.0f, float(j + 1)); }
            const int lane = int(t) % 4;
            if (stored) {
                for (int i = int(t) / 4; i < m; i += 8) {
                    const int m0 = min(16, n - i * 16);
                    for (int half_index = 0; half_index < H; ++half_index) {
                        float m1v = 0.0f;
                        float m2v = 0.0f;
                        for (int j = 0; j < m0; ++j) {
                            const float value = float(X[(i * 16 + j) * 4 * H + half_index * 4 + lane]);
                            nfk_welford<F>(m1v, m2v, value, c[j]);
                        }
                        chunk_m1[i][half_index][lane] = m1v;
                        chunk_m2[i][half_index][lane] = m2v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < 4) {
                const int depth = m <= 2 ? 1 : 32 - clz(uint(m - 1));
                int m0s[32];
                float m1s[32];
                float m2s[32];
                for (int d = 0; d < 32; ++d) { m0s[d] = 0; m1s[d] = 0.0f; m2s[d] = 0.0f; }
                for (int i = 0; i < m; ++i) {
                    const int m0 = min(16, n - i * 16);
                    for (int half_index = 0; half_index < H; ++half_index) {
                        float m1v = 0.0f;
                        float m2v = 0.0f;
                        if (stored) {
                            m1v = chunk_m1[i][half_index][lane];
                            m2v = chunk_m2[i][half_index][lane];
                        } else {
                            for (int j = 0; j < m0; ++j) {
                                const float value = float(X[(i * 16 + j) * 4 * H + half_index * 4 + lane]);
                                nfk_welford<F>(m1v, m2v, value, c[j]);
                            }
                        }
                        nfk_merge<F>(m1s[0], m2s[0], m0s[0], m1v, m2v, m0);
                    }
                    int mask = i + 1;
                    for (int j = 1; j < depth && (mask & 1) == 0; ++j) {
                        nfk_merge<F>(m1s[j], m2s[j], m0s[j], m1s[j - 1], m2s[j - 1], m0s[j - 1]);
                        m1s[j - 1] = 0.0f;
                        m2s[j - 1] = 0.0f;
                        m0s[j - 1] = 0;
                        mask >>= 1;
                    }
                }
                for (int d = 1; d < depth; ++d) {
                    nfk_merge<F>(m1s[0], m2s[0], m0s[0], m1s[d], m2s[d], m0s[d]);
                }
                lane_m1[t] = m1s[0];
                lane_m2[t] = m2s[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                int count = 0;
                float mean = 0.0f;
                float m2 = 0.0f;
                for (int k = n * 4 * H; k < N; ++k) {
                    const float value = float(X[k]);
                    const float delta = value - mean;
                    count += 1;
                    mean = mean + metal::precise::divide(delta, float(count));
                    const float residual = value - mean;
                    m2 = fma(delta, residual, m2);
                }
                const int lane_count = n * H;
                for (int l = 0; l < 4; ++l) {
                    const int total = count + lane_count;
                    const float weight = total == 0 ? 0.0f : metal::precise::divide(float(lane_count), float(total));
                    const float delta = lane_m1[l] - mean;
                    mean = fma(weight, delta, mean);
                    const float square = delta * delta;
                    const float scaled = square * weight;
                    const float inner = fma(scaled, float(count), lane_m2[l]);
                    m2 = m2 + inner;
                    count = total;
                }
                const float variance = metal::precise::divide(m2, float(N));
                const float rstd = metal::precise::divide(1.0f, metal::precise::sqrt(max(variance, 0.0f) + epsilon[0]));
                stats[0] = rstd;
                stats[1] = -rstd * mean;
                stats[2] = mean;
                stats[3] = variance;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

        """

    private static let torchLayerNormKernel = MLXFast.metalKernel(
        name: "nfk_torch_layer_norm",
        inputNames: ["x", "gamma", "beta", "epsilon", "shape"],
        outputNames: ["y"],
        source: torchRowMomentsSource + """
            const float rstd = stats[0];
            const float shift = stats[1];
            const float mean = stats[2];
            device T* Y = y + ulong(row) * ulong(N);
            for (int k = int(t); k < N; k += 32) {
                float value;
                if (H == 1) {
                    const float centered = float(X[k]) - mean;
                    const float scaled = centered * rstd;
                    const float weighted = scaled * float(gamma[k]);
                    value = weighted + float(beta[k]);
                } else if (N < 8) {
                    value = fma(fma(float(X[k]), rstd, shift), float(gamma[k]), float(beta[k]));
                } else {
                    const float scaled = float(X[k]) * rstd;
                    const float shifted = scaled + shift;
                    const float weighted = shifted * float(gamma[k]);
                    value = weighted + float(beta[k]);
                }
                Y[k] = T(value);
            }
        """,
        header: torchMomentsHeader)

    private static let torchRowMomentsKernel = MLXFast.metalKernel(
        name: "nfk_torch_row_moments",
        inputNames: ["x", "epsilon", "shape"],
        outputNames: ["moments"],
        source: torchRowMomentsSource + """
            if (t == 0) {
                moments[2 * row] = stats[2];
                moments[2 * row + 1] = stats[3];
            }
        """,
        header: torchMomentsHeader)

    // `shape` is `[rows, N, groups, area]`; each row is one group's `N / area` channels of `area` values each.
    private static let torchGroupNormKernel = MLXFast.metalKernel(
        name: "nfk_torch_group_norm",
        inputNames: ["x", "mean", "rstd", "gamma", "beta", "shape"],
        outputNames: ["y"],
        source: """
            const uint index = thread_position_in_grid.x;
            const int N = shape[1];
            if (index >= uint(shape[0]) * uint(N)) { return; }
            const int row = int(index / uint(N));
            const int k = int(index % uint(N));
            const int area = shape[3];
            const int channel = (row % shape[2]) * (N / area) + k / area;
            const float scale = rstd[row] * gamma[channel];
            const float bias = fma(-scale, mean[row], beta[channel]);
            y[index] = fma(x[index], scale, bias);
        """,
        header: metalContractOff)
}
