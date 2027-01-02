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

/// The side of zero each unit of a pass's rectifiers falls on, recorded in one pass and taken again in another.
///
/// @discussion A rectifier passes a unit's whole gradient or none of it. A unit within rounding of zero lands on either side
/// at float32, and one in a network's last stage moves every gradient below it by percents. A float32 step that takes the
/// float64 step's sides is comparable to it everywhere.
final class NFKRectifierSides: @unchecked Sendable {
    /// The passes read this one; with none, a rectifier is MLX's own.
    @TaskLocal static var current: NFKRectifierSides?

    private var recorded: [MLXArray]?
    /// What the last pass's rectifiers read, in order.
    private(set) var inputs = [MLXArray]()

    /// Runs `body` with every rectifier recording what it reads, kept in float32 so that a pass on the GPU can read it.
    func recording<Result>(_ body: () throws -> Result) rethrows -> Result {
        (recorded, inputs) = (nil, [])
        let result = try Self.$current.withValue(self, operation: body)
        inputs = inputs.map { $0.asType(.float32) }
        eval(inputs)
        return result
    }

    /// Runs `body` with every rectifier on the side the recorded pass's took.
    func taking<Result>(_ body: () throws -> Result) rethrows -> Result {
        (recorded, inputs) = (recorded ?? inputs.map { $0 .> 0 }, [])
        return try Self.$current.withValue(self, operation: body)
    }

    static func relu(_ x: MLXArray) -> MLXArray {
        guard let current else { return MLXNN.relu(x) }
        current.inputs.append(stopGradient(x))
        guard let recorded = current.recorded else { return MLXNN.relu(x) }
        return x * recorded[current.inputs.count - 1].asType(x.dtype)
    }
}
