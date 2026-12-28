//
//  NFKMLXFloat64.swift
//  InferKitMLX
//
//  The layers whose MLX forms leave float64: a training step checked against a float64 reference runs through these on
//  MLX's CPU. Every other type takes the layer it always took.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN

/// Layers a float64 step computes in float64.
///
/// @discussion MLX's CPU `exp` rounds a float64 input to float32, so its `sigmoid` does too; its `erf` is a polynomial
/// good to 1.5e-7; its layer normalization casts to float32; and its softmax takes its gradient on the default GPU, which
/// has no float64. `pow`, `tanh`, and `log` compute in float64, and these forms are made of them.
enum NFKFloat64Layers {

    /// `x` as an objective reads it: float64 stays, and every other type is widened to float32.
    static func full(_ x: MLXArray) -> MLXArray {
        x.dtype == .float64 ? x : x.asType(.float32)
    }

    static func exponential(_ x: MLXArray) -> MLXArray {
        guard x.dtype == .float64 else { return exp(x) }
        return pow(MLXArray(float64: M_E), x)
    }

    static func sigmoid(_ x: MLXArray) -> MLXArray {
        guard x.dtype == .float64 else { return MLX.sigmoid(x) }
        return (tanh(x * 0.5) + 1) * 0.5
    }

    /// The softmax over the last axis.
    static func softmax(_ x: MLXArray) -> MLXArray {
        guard x.dtype == .float64 else { return MLX.softmax(x, axis: -1) }
        let weights = exponential(x - stopGradient(x.max(axis: -1, keepDims: true)))
        return weights / weights.sum(axis: -1, keepDims: true)
    }

    /// The exact GELU.
    static func gelu(_ x: MLXArray) -> MLXArray {
        guard x.dtype == .float64 else { return NFKReferenceRounding.gelu(x) }
        return x * 0.5 * (1 + errorFunction(x * MLXArray(float64: 0.5.squareRoot())))
    }

    static func layerNorm(_ norm: LayerNorm, _ x: MLXArray) -> MLXArray {
        guard x.dtype == .float64 else { return norm(x) }
        let centered = x - x.mean(axis: -1, keepDims: true)
        let normalized = centered / sqrt(centered.square().mean(axis: -1, keepDims: true) + norm.eps)
        let scaled = norm.weight.map { normalized * $0 } ?? normalized
        return norm.bias.map { scaled + $0 } ?? scaled
    }

    /// `erf` of a float64 `x`: `2/√π · x · e^(−x²) · Σ (2x²)ⁿ / (2n + 1)!!`, whose terms all have one sign. Past 6 it is
    /// one to the last digit.
    private static func errorFunction(_ x: MLXArray) -> MLXArray {
        let bounded = stopGradient(clip(x, min: -6, max: 6))
        let doubled = bounded.square() * 2
        var series = MLXArray(float64: 1)
        for term in stride(from: 110, through: 1, by: -1) {
            series = 1 + series * doubled * MLXArray(float64: 1 / Double(2 * term + 1))
        }
        let slope = exponential(-bounded.square()) * MLXArray(float64: 2 / Double.pi.squareRoot())
        return stopGradient(bounded * slope * series) + stopGradient(slope) * (x - stopGradient(x))
    }
}
