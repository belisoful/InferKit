//
//  NFKMLXStagedBatchNorm.swift
//  InferKitMLX
//

import Foundation
import MLX
import MLXNN

/// Reductions over leading axes taken one axis at a time.
///
/// MLX's CPU backend adds the terms of a reduction over leading axes in order into one float32
/// accumulator, so a sum over `B·H·W` values loses digits in proportion to that count. Summing one axis
/// per stage bounds each run at that axis's length. A broadcast taken one axis at a time stages the
/// backward's reductions, which are the broadcasts' gradients, the same way. MLX's GPU reductions over
/// these layouts lose digits too: on FRCRN's released weights the staged form moves the first UNet's GPU
/// gradients from 4.3% to 0.27% of float64.
enum NFKMLXStagedReduction {

    /// Sums `x` over `axes`, last axis first, keeping every dimension. A half-precision sum accumulates and answers in
    /// float32: MLX's GPU accumulates in the input's own type, and a 512-pixel picture's squares sum past float16's 65,504.
    static func sum(_ x: MLXArray, axes: [Int]) -> MLXArray {
        axes.sorted().reversed().reduce(NFKReferenceRounding.isReduced(x) ? x.asType(.float32) : x) {
            $0.sum(axis: $1, keepDims: true)
        }
    }

    /// The mean over `axes`, without them.
    static func mean(_ x: MLXArray, axes: [Int]) -> MLXArray {
        let count = axes.reduce(1) { $0 * x.dim($1) }
        return (sum(x, axes: axes).squeezed(axes: axes) / Float(count)).asType(x.dtype)
    }

    /// The batch statistics of `x` over every axis but the last, and `x` normalized by them without an
    /// affine, in the corrected two-pass form: the mean is refined by the mean of the deviations from it,
    /// and the variance subtracts that refinement's square. A channel whose values vary far less than
    /// their mean keeps its variance's digits that way. `mean` and `variance` are `[C]`, in float32 for a half-precision
    /// `x`, which is normalized in its own type.
    static func normalized(_ x: MLXArray, eps: Float) -> (normalized: MLXArray, mean: MLXArray, variance: MLXArray) {
        let axes = Array(0 ..< x.ndim - 1)
        let count = Float(x.size / x.dim(-1))
        let estimate = (sum(x, axes: axes) / count).asType(x.dtype)
        let deviation = x - broadcast(estimate, like: x)
        let shift = sum(deviation, axes: axes) / count
        let variance = sum(square(deviation), axes: axes) / count - square(shift)
        let normalized = (deviation - broadcast(shift.asType(x.dtype), like: x))
            * broadcast(rsqrt(variance + eps).asType(x.dtype), like: x)
        return (normalized, (estimate + shift).flattened(), variance.flattened())
    }

    /// `weight · x + bias` for per-channel `[C]` parameters, broadcast one axis at a time.
    static func affine(_ x: MLXArray, weight: MLXArray, bias: MLXArray) -> MLXArray {
        let shape = Array(repeating: 1, count: x.ndim - 1) + [x.dim(-1)]
        return broadcast(weight.reshaped(shape), like: x) * x + broadcast(bias.reshaped(shape), like: x)
    }

    /// A 1×1 convolution of NHWC `x` whose weight gradient sums each image row, then sums the rows.
    ///
    /// MLX computes a 1×1 convolution's weight gradient as one matrix product over all `B·H·W` positions,
    /// and that product's split-K slices add their terms in order into float32. On Depth Anything's
    /// 518-pixel map (536,648 positions) its gradient lands 3.6 times as far from float64 as torch's. Summed
    /// row by row it lands at a fifth of torch's distance. The value and the input gradient are MLX's own.
    static func pointwiseConvolution(_ convolution: Conv2d, _ x: MLXArray) -> MLXArray {
        precondition(convolution.weight.dim(1) == 1 && convolution.weight.dim(2) == 1 && convolution.groups == 1
                     && convolution.stride == (1, 1) && convolution.padding == (0, 0),
                     "a pointwise convolution has a 1×1 kernel, unit stride, no padding, and one group")
        let function = NFKMLXCustomFunction.make {
            Forward { inputs in [conv2d(inputs[0], inputs[1])] }
            VJP { primals, cotangents in
                let (x, weight, cotangent) = (primals[0], primals[1], cotangents[0])
                let rows = x.dim(0) * x.dim(1)
                let inputGradient = vjp({ [conv2d($0[0], weight)] }, primals: [x], cotangents: [cotangent]).1[0]
                let weightGradient = matmul(cotangent.reshaped([rows, x.dim(2), -1]).swappedAxes(1, 2),
                                            x.reshaped([rows, x.dim(2), -1])).sum(axis: 0)
                return [inputGradient, weightGradient.reshaped(weight.shape)]
            }
        }
        let y = function([x, convolution.weight])[0]
        return convolution.bias.map { y + $0 } ?? y
    }

    /// Broadcasts `statistic` (`[1, …, 1, C]`) across every axis of `x` but the last two, first axis first.
    /// The arithmetic that consumes the result broadcasts the remaining axis.
    static func broadcast(_ statistic: MLXArray, like x: MLXArray) -> MLXArray {
        var shape = statistic.shape
        var result = statistic
        for axis in 0 ..< max(x.ndim - 2, 0) {
            shape[axis] = x.dim(axis)
            result = MLX.broadcast(result, to: shape)
        }
        return result
    }
}
