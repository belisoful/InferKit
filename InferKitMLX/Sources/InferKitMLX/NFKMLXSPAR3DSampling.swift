//
//  NFKMLXSPAR3DSampling.swift
//  InferKitMLX
//

import Foundation
import MLX

/// SPAR3D's spaced diffusion schedule: the release's sigmoid schedule over 1024 steps, kept at every 32nd
/// step for DDIM, in float64 as the reference's `SpacedDiffusion` builds it. Introduced in InferKit 0.4.0.
public struct NFKMLXSPAR3DSchedule: Sendable {
    /// The original process's step each sampling step reads (`timestep_map`).
    public let timesteps: [Int]
    public let alphasCumprod: [Double]
    public let alphasCumprodPrevious: [Double]
    public let sqrtRecipAlphasCumprod: [Double]
    public let sqrtRecipm1AlphasCumprod: [Double]

    /// The schedule of `trainingSteps` spaced to `samplingSteps` by the DDIM stride (`space_timesteps` with
    /// `ddimN`): `betas_for_alpha_bar` over the sigmoid schedule (start −3, end 3, τ 0.6, clipped at 1e-9, each
    /// beta at most 0.999), the betas rebuilt from the cumulative product at the kept steps, and the
    /// cumulative product taken again.
    public init(trainingSteps: Int = 1024, samplingSteps: Int = 32) {
        func sigmoid(_ x: Double) -> Double { 1 / (1 + Foundation.exp(-x)) }
        let (start, end, tau) = (-3.0, 3.0, 0.6)
        let first = sigmoid(start / tau), last = sigmoid(end / tau)
        func alphaBar(_ t: Double) -> Double {
            let value = (last - sigmoid((t * (end - start) + start) / tau)) / (last - first)
            return min(max(value, 1e-9), 1)
        }
        var cumulative = [Double](), product = 1.0
        for step in 0 ..< trainingSteps {
            let beta = min(1 - alphaBar(Double(step + 1) / Double(trainingSteps)) / alphaBar(Double(step) / Double(trainingSteps)), 0.999)
            product *= 1 - beta
            cumulative.append(product)
        }
        let stride = (1 ..< trainingSteps).first { stride in (0 ..< trainingSteps).filter { $0 % stride == 0 }.count == samplingSteps }
            ?? 1
        let kept = (0 ..< trainingSteps).filter { $0 % stride == 0 }
        var previous = 1.0, spaced = [Double](), respaced = 1.0
        for step in kept {
            let beta = 1 - cumulative[step] / previous
            previous = cumulative[step]
            respaced *= 1 - beta
            spaced.append(respaced)
        }
        timesteps = kept
        alphasCumprod = spaced
        alphasCumprodPrevious = [1] + spaced.dropLast()
        sqrtRecipAlphasCumprod = spaced.map { (1 / $0).squareRoot() }
        sqrtRecipm1AlphasCumprod = spaced.map { (1 / $0 - 1).squareRoot() }
    }
}

/// One DDIM step's values, unscaled to the points' own space where the name says so.
public struct NFKMLXSPAR3DStep {
    /// The sampling step, counting down from `samplingSteps − 1` to 0.
    public let index: Int
    /// The denoiser's guided batch: the points twice `[2N, count, channels]`, in the diffusion space.
    public let input: MLXArray
    /// The denoiser's output for the guided batch, conditioned then unconditioned.
    public let output: MLXArray
    /// The predicted clean points, unscaled, `[N, count, channels]`.
    public let start: [Float]
    /// The next step's points, unscaled.
    public let previous: [Float]
}

extension NFKMLXSPAR3D {

    /// The guided DDIM sampler (η 0) of the point diffusion model, from noise `[N, count, channels]` in the
    /// diffusion space: each step doubles the points, denoises them conditioned on `condition` and on zeros,
    /// mixes the two predictions at `guidanceScale`, predicts the clean points clamped to the data's range,
    /// and steps. The predicted clean points of the last step, unscaled, `[N · count · channels]`, are the
    /// sample.
    ///
    /// The step's arithmetic runs on the CPU in float32, each coefficient the float64 schedule's rounded, as
    /// the reference's CPU run reads them.
    static func samplePoints(net: NFKMLXSPAR3DPointDiffusionNet, condition: MLXArray, noise: MLXArray,
                             schedule: NFKMLXSPAR3DSchedule, guidanceScale: Float,
                             observe: ((NFKMLXSPAR3DStep) -> Void)? = nil) throws -> [Float] {
        let configuration = net.configuration
        let (batch, count, channels) = (noise.dim(0), noise.dim(1), noise.dim(2))
        let pair = concatenated([condition, zeros(like: condition)], axis: 0)
        var x = noise.asType(.float32).reshaped([-1]).asArray(Float.self)
        let scales = configuration.channelScales, biases = configuration.channelBiases
        // `process_xstart`'s bounds, Python floats the clamp rounds to float32.
        let bound = Float(Double(scales[0]) * 0.67)
        let colorBound = Float(Double(scales[3]) * 0.5)
        func unscaled(_ values: [Float]) -> [Float] {
            var out = [Float](repeating: 0, count: values.count)
            for index in values.indices {
                let channel: Int = index % channels
                out[index] = (values[index] - biases[channel]) / scales[channel]
            }
            return out
        }
        var start = [Float]()
        let total = schedule.timesteps.count
        for index in stride(from: total - 1, through: 0, by: -1) {
            let points = MLXArray(x).reshaped([batch, count, channels])
            let input = concatenated([points, points], axis: 0)
            let time = Float(schedule.timesteps[index])
            let output = net.denoise(input, timesteps: [Float](repeating: time, count: 2 * batch), condition: pair)
            eval(output)
            let predicted = output.asArray(Float.self)
            let half = batch * count * channels
            let recip = Float(schedule.sqrtRecipAlphasCumprod[index]), recipm1 = Float(schedule.sqrtRecipm1AlphasCumprod[index])
            let previousAlpha = Float(schedule.alphasCumprodPrevious[index])
            let (startWeight, noiseWeight) = (previousAlpha.squareRoot(), (1 - previousAlpha - 0).squareRoot())
            var next = [Float](repeating: 0, count: half)
            start = [Float](repeating: 0, count: half)
            for at in 0 ..< half {
                let conditioned = predicted[at], unconditioned = predicted[half + at]
                let guided = unconditioned + guidanceScale * (conditioned - unconditioned)
                var clean = recip * x[at] - recipm1 * guided
                clean = min(max(clean, -bound), bound)
                if at % channels >= 3 {
                    clean = min(max(clean, -colorBound), colorBound)
                }
                let epsilon = (recip * x[at] - clean) / recipm1
                start[at] = clean
                next[at] = clean * startWeight + noiseWeight * epsilon
            }
            if let observe {
                observe(NFKMLXSPAR3DStep(index: index, input: input, output: output, start: unscaled(start), previous: unscaled(next)))
            }
            x = next
            try NFKMLXRunScope.finished(total - index, of: total)
        }
        return unscaled(start)
    }

    /// `normalize_pc_bbox`: each sample's positions centered on their box and divided by its longest side,
    /// in float32; the colors kept. `points` holds `[N, count, channels]` values.
    static func normalizedBox(_ points: [Float], count: Int, channels: Int) -> [Float] {
        var out = points
        for sample in 0 ..< points.count / (count * channels) {
            let base = sample * count * channels
            var low = [Float](repeating: .infinity, count: 3), high = [Float](repeating: -.infinity, count: 3)
            for point in 0 ..< count {
                for axis in 0 ..< 3 {
                    let value = points[base + point * channels + axis]
                    low[axis] = min(low[axis], value)
                    high[axis] = max(high[axis], value)
                }
            }
            var center = low, extents = low
            for axis in 0 ..< 3 {
                center[axis] = (high[axis] + low[axis]) / 2
                extents[axis] = high[axis] - low[axis]
            }
            let scale = extents.max()!
            for point in 0 ..< count {
                for axis in 0 ..< 3 {
                    let at = base + point * channels + axis
                    out[at] = (points[at] - center[axis]) / scale
                }
            }
        }
        return out
    }

    /// Point-E's `timestep_embedding` `[N, width]`: the cosines then the sines of each timestep times
    /// `exp(−ln(10000) · i / (width / 2))`, the frequencies and their products in float32 as torch forms them.
    static func timestepEmbedding(_ timesteps: [Float], width: Int) -> MLXArray {
        let half = width / 2
        let rate = Float(-Foundation.log(10000.0))
        let frequencies: [Float] = (0 ..< half).map { (index: Int) -> Float in
            let exponent: Float = rate * Float(index) / Float(half)
            return Float(Foundation.exp(Double(exponent)))
        }
        var values = [Float]()
        values.reserveCapacity(timesteps.count * width)
        for time in timesteps {
            let arguments = frequencies.map { time * $0 }
            values += arguments.map { Float(Foundation.cos(Double($0))) }
            values += arguments.map { Float(Foundation.sin(Double($0))) }
        }
        return MLXArray(values).reshaped([timesteps.count, width])
    }

    /// RENI++'s `NeRFEncoding` at frequencies 1 and 4 with the input appended: each input times each
    /// frequency (input-major), their sines, the sines a quarter turn on, then the input. The sines run on
    /// the CPU, each the float32 argument's sine rounded, so the encoding does not ride on the GPU's
    /// approximate sine.
    static func nerfEncoding(_ x: MLXArray) -> MLXArray {
        let width = x.dim(-1)
        let values = x.asType(.float32).reshaped([-1]).asArray(Float.self)
        let quarter = Float(Double.pi / 2)
        let frequencies: [Float] = [1, 4]
        var out = [Float]()
        out.reserveCapacity(values.count / width * width * 5)
        var row = 0
        while row < values.count / width {
            let input = values[(row * width) ..< ((row + 1) * width)]
            var scaled = [Float]()
            scaled.reserveCapacity(width * 2)
            for value in input {
                for frequency in frequencies {
                    scaled.append(value * frequency)
                }
            }
            out += scaled.map { Float(Foundation.sin(Double($0))) }
            out += scaled.map { Float(Foundation.sin(Double($0 + quarter))) }
            out += input
            row += 1
        }
        return MLXArray(out).reshaped(x.shape.dropLast() + [width * 5])
    }

    /// RENI++'s sample directions `[resolution · 2 · resolution · 3]`: at the center of each texel of an
    /// equirectangular grid, θ = 2π u − π and φ = π v give the y-up direction `(sin θ sin φ, cos φ, −cos θ sin φ)`,
    /// turned to z up as `(x, −z, y)`. The release stores these; the computation seeds a network built without it.
    static func sampleDirections(resolution: Int) -> [Float] {
        let (height, width) = (resolution, resolution * 2)
        var out = [Float]()
        out.reserveCapacity(height * width * 3)
        for row in 0 ..< height {
            let v = (Double(row) + 0.5) / Double(height)
            for column in 0 ..< width {
                let u = (Double(column) + 0.5) / Double(width)
                let theta = 2 * Double.pi * u - Double.pi, phi = Double.pi * v
                let direction = (Foundation.sin(theta) * Foundation.sin(phi), Foundation.cos(phi), -Foundation.cos(theta) * Foundation.sin(phi))
                out += [Float(direction.0), Float(-direction.2), Float(direction.1)]
            }
        }
        return out
    }

    /// `rotation_6d_to_matrix`: the first three values normalized, the last three less their projection on
    /// it and normalized, and their cross product, as the columns of `[N, 3, 3]` from `[N, 6]`.
    static func rotationFrom6D(_ d6: MLXArray) -> MLXArray {
        func normalized(_ v: MLXArray) -> MLXArray {
            v / maximum(sqrt((v * v).sum(axis: -1, keepDims: true)), Float(1e-12))
        }
        let first = d6[0..., 0 ..< 3], second = d6[0..., 3 ..< 6]
        let x = normalized(first)
        let inner = (x * second).sum(axis: -1, keepDims: true)
        let length = maximum((x * x).sum(axis: -1, keepDims: true), Float(1e-8))
        let y = normalized(second - inner / (length + Float(1e-10)) * x)
        let z = stacked([x[0..., 1] * y[0..., 2] - x[0..., 2] * y[0..., 1],
                         x[0..., 2] * y[0..., 0] - x[0..., 0] * y[0..., 2],
                         x[0..., 0] * y[0..., 1] - x[0..., 1] * y[0..., 0]], axis: -1)
        return stacked([x, y, z], axis: -1)
    }

    /// `generate_mesh`'s output rotation, −90° about x then 90° about y, as trimesh's `rotation_matrix`
    /// builds each in float64, rounded to float32 `[3, 3]`.
    static func outputRotation() -> MLXArray {
        let matrix = matrixProduct(axisRotation(.pi / 2, axis: 1), axisRotation(-.pi / 2, axis: 0))
        return MLXArray(matrix.map(Float.init)).reshaped([3, 3])
    }

    /// trimesh's `rotation_matrix` about a unit axis: `cos · I + (1 − cos) · d dᵀ + sin · [d]×`.
    private static func axisRotation(_ angle: Double, axis: Int) -> [Double] {
        let (c, s) = (Foundation.cos(angle), Foundation.sin(angle))
        var direction = [0.0, 0.0, 0.0]
        direction[axis] = 1
        var matrix = [Double](repeating: 0, count: 9)
        for row in 0 ..< 3 {
            for column in 0 ..< 3 {
                let diagonal: Double = row == column ? c : 0
                let outer: Double = direction[row] * direction[column] * (1 - c)
                matrix[row * 3 + column] = diagonal + outer
            }
        }
        let (x, y, z) = (direction[0] * s, direction[1] * s, direction[2] * s)
        let cross: [Double] = [0, -z, y, z, 0, -x, -y, x, 0]
        return zip(matrix, cross).map { (pair: (Double, Double)) -> Double in pair.0 + pair.1 }
    }

    private static func matrixProduct(_ a: [Double], _ b: [Double]) -> [Double] {
        var product = [Double](repeating: 0, count: 9)
        for row in 0 ..< 3 {
            for column in 0 ..< 3 {
                var sum = 0.0
                for inner in 0 ..< 3 {
                    sum += a[row * 3 + inner] * b[inner * 3 + column]
                }
                product[row * 3 + column] = sum
            }
        }
        return product
    }
}
