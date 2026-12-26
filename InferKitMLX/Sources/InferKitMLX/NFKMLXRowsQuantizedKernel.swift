//
//  NFKMLXRowsQuantizedKernel.swift
//  InferKitMLX
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXFast
import MLXNN

// A few rows through an affine-quantized linear layer, reading each packed weight once for every row. On a GPU
// before Apple's family 15 (M1 and M2), MLX's quantized product runs a separate matrix-vector pass per row for two
// to five rows, and a matrix-matrix kernel from six. On Qwen3-14B at 8 bits each added row then costs about 0.4 of a
// decode step, and six rows cost 3.7 steps. A speculative round verifies two to eight tokens, so a language
// decoder's layers take this kernel for those rows.

extension Linear {

    /// This layer applied to `x` inside a language decoder: a plain affine `QuantizedLinear` on 2 to
    /// ``NFKMLXRowsQuantizedProduct/maximumRows`` rows takes ``NFKMLXRowsQuantizedProduct``'s kernel where it helps,
    /// and every other input takes the layer itself.
    func decoderProduct(_ x: MLXArray) -> MLXArray {
        guard let quantized = self as? QuantizedLinear, NFKMLXRowsQuantizedProduct.accepts(x, layer: quantized) else {
            return self(x)
        }
        let rows = x.reshaped([-1, x.dim(-1)])
        var product = NFKMLXRowsQuantizedProduct.product(rows, layer: quantized)
        if let bias = quantized.bias {
            product = product + bias
        }
        return product.reshaped(Array(x.shape.dropLast()) + [product.dim(-1)])
    }
}

/// The product of a few rows and an affine-quantized weight, with each packed weight word read once.
enum NFKMLXRowsQuantizedProduct {

    /// The most rows one product takes; each row holds a float32 sum per output in every lane.
    static let maximumRows = 8

    /// The outputs each SIMD group computes, sharing one read of each row's values.
    static let outputsPerSIMDGroup = 4

    /// The values a lane reads from each output's weight row in a step, inside one quantization group.
    static let valuesPerStep = 8

    /// Whether this GPU's own quantized product re-reads the weights for each of a few rows: an Apple GPU of a
    /// family before 15. The family is the number after `applegpu_g` in Metal's architecture name; an unknown
    /// name reads as a later family.
    static let gpuRereadsWeightsPerRow: Bool =
        family(ofArchitecture: NFKMLXGPU.deviceArchitecture).map { $0 < 15 } ?? false

    /// The GPU family in a Metal architecture name such as `applegpu_g13s`, or nil.
    static func family(ofArchitecture name: String) -> Int? {
        guard let marker = name.range(of: "applegpu_g") else { return nil }
        return Int(name[marker.upperBound...].prefix { $0.isNumber })
    }

    /// Whether `x` through `layer` takes the kernel: `gpuRereadsWeightsPerRow` (or `kernelOverride`), a plain
    /// `QuantizedLinear` (no subclass, which may add to the product) in affine mode at 3, 4, or 8 bits with zero points
    /// and no global scale, 2 to `maximumRows` rows on the GPU stream, and rows of the scales' half-precision or
    /// float32 type.
    static func accepts(_ x: MLXArray, layer: QuantizedLinear) -> Bool {
        guard kernelOverride ?? gpuRereadsWeightsPerRow else { return false }
        let rows = x.size / Swift.max(x.dim(-1), 1)
        return type(of: layer) == QuantizedLinear.self && layer.mode == .affine && layer.globalScale == nil
            && layer.biases != nil && [3, 4, 8].contains(layer.bits)
            && layer.groupSize % valuesPerStep == 0
            && (2 ... maximumRows).contains(rows) && x.dim(-1) == layer.weight.dim(1) * 32 / layer.bits
            && [DType.bfloat16, .float16, .float32].contains(x.dtype) && layer.scales.dtype == x.dtype
            && NFKMLXDevice.currentType == .gpu
    }

    /// Whether the kernel runs regardless of the GPU, set by a test; nil leaves it to `gpuRereadsWeightsPerRow`.
    nonisolated(unsafe) static var kernelOverride: Bool?

    /// `rows · dequantized(weight)ᵀ` for `rows` `[M, K]`, in the rows' type. The rows' gradient is the cotangent
    /// through the dequantized weight; the packed weight, its scales, and its zero points take none, as a
    /// `QuantizedLinear` keeps them frozen.
    static func product(_ rows: MLXArray, layer: QuantizedLinear) -> MLXArray {
        guard let biases = layer.biases else { return layer(rows) }
        return function(bits: layer.bits, groupSize: layer.groupSize)([rows, layer.weight, layer.scales, biases])[0]
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var functions = [[Int]: ([MLXArray]) -> [MLXArray]]()

    private static func function(bits: Int, groupSize: Int) -> ([MLXArray]) -> [MLXArray] {
        let key = [bits, groupSize]
        return lock.withLock {
            if let made = functions[key] {
                return made
            }
            let made = NFKMLXCustomFunction.make {
                Forward { inputs in
                    let rows = inputs[0].dim(0)
                    let outputs = inputs[1].dim(0)
                    let groups = (outputs + outputsPerSIMDGroup - 1) / outputsPerSIMDGroup
                    return kernel(
                        inputs,
                        template: [("T", inputs[0].dtype), ("BITS", bits), ("GROUP", groupSize), ("ROWS", rows),
                                   ("OUTS", outputsPerSIMDGroup), ("VALUES", valuesPerStep)],
                        grid: (groups * 32, 1, 1), threadGroup: (256, 1, 1),
                        outputShapes: [[rows, outputs]], outputDTypes: [inputs[0].dtype])
                }
                VJP { primals, cotangents in
                    [quantizedMM(cotangents[0], primals[1], scales: primals[2], biases: primals[3], transpose: false,
                                 groupSize: groupSize, bits: bits, mode: .affine)]
                        + primals.dropFirst().map { zeros(like: $0) }
                }
            }
            functions[key] = made
            return made
        }
    }

    // Each SIMD group computes OUTS outputs for every row. In a step a lane unpacks VALUES weights of each of its
    // outputs, all inside one quantization group, so a SIMD group reads 32 · VALUES contiguous weights of an output
    // row. At 3 bits MLX packs eight values into three bytes, low bits first, so a step reads those bytes. It then reads each row's VALUES inputs once and adds scale · Σx·q + bias · Σx to every output's sum,
    // which is the dequantized product. Every loop has a constant trip count and unrolls, so the arrays stay in
    // registers. The lanes' float32 sums join through `simd_sum`.
    private static let kernel = MLXFast.metalKernel(
        name: "nfk_rows_quantized_linear",
        inputNames: ["x", "w", "scales", "biases"],
        outputNames: ["out"],
        source: """
            constexpr uint WORDS = VALUES * BITS / 32;
            constexpr uint PER_WORD = 32 / BITS;
            constexpr uint MASK = (1u << BITS) - 1u;
            const uint lane = thread_index_in_simdgroup;
            const uint first = (thread_position_in_grid.x / 32) * OUTS;
            const uint outputs = w_shape[0];
            const uint width = x_shape[1];
            const uint words = w_shape[1];
            const uint groups = scales_shape[1];
            const uint steps = width / VALUES;
            float sums[OUTS][ROWS];
            #pragma clang loop unroll(full)
            for (uint o = 0; o < OUTS; ++o) {
                #pragma clang loop unroll(full)
                for (uint r = 0; r < ROWS; ++r) {
                    sums[o][r] = 0.0f;
                }
            }
            for (uint step = lane; step < steps; step += 32) {
                const uint start = step * VALUES;
                float q[OUTS][VALUES];
                float scale[OUTS];
                float bias[OUTS];
                #pragma clang loop unroll(full)
                for (uint o = 0; o < OUTS; ++o) {
                    const uint output = min(first + o, outputs - 1);
                    if (BITS == 3) {
                        const device uint8_t* bytes = (const device uint8_t*)w + output * words * 4 + step * 3;
                        const uint packed = uint(bytes[0]) | (uint(bytes[1]) << 8) | (uint(bytes[2]) << 16);
                        #pragma clang loop unroll(full)
                        for (uint p = 0; p < VALUES; ++p) {
                            q[o][p] = float((packed >> (p * 3)) & MASK);
                        }
                    } else {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < WORDS; ++j) {
                            const uint word = w[output * words + step * WORDS + j];
                            #pragma clang loop unroll(full)
                            for (uint p = 0; p < PER_WORD; ++p) {
                                q[o][j * PER_WORD + p] = float((word >> (p * BITS)) & MASK);
                            }
                        }
                    }
                    const uint group = output * groups + start / GROUP;
                    scale[o] = float(scales[group]);
                    bias[o] = float(biases[group]);
                }
                #pragma clang loop unroll(full)
                for (uint r = 0; r < ROWS; ++r) {
                    float values[VALUES];
                    float total = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < VALUES; ++i) {
                        values[i] = float(x[r * width + start + i]);
                        total += values[i];
                    }
                    #pragma clang loop unroll(full)
                    for (uint o = 0; o < OUTS; ++o) {
                        float dot = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < VALUES; ++i) {
                            dot = fma(values[i], q[o][i], dot);
                        }
                        sums[o][r] += fma(scale[o], dot, bias[o] * total);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint o = 0; o < OUTS; ++o) {
                const uint output = first + o;
                #pragma clang loop unroll(full)
                for (uint r = 0; r < ROWS; ++r) {
                    const float total = simd_sum(sums[o][r]);
                    if (lane == 0 && output < outputs) {
                        out[r * outputs + output] = T(total);
                    }
                }
            }
        """)
}
