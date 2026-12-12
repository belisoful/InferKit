//
//  NFKMLXRowLinearKernel.swift
//  InferKitMLX
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXFast

// A biased linear layer on one half-precision row, rounded once as torch's `linear` rounds it. MLX's matrix-vector
// kernel rounds the product to the row's type before it adds the bias, and MLX's matrix-matrix kernel, which rounds
// once, reads the weight at less than half the bandwidth on a single row. This kernel reads the weight as the
// matrix-vector kernel does, accumulates in float32, adds the bias in float32, and rounds once.

extension NFKLinear {

    /// The rows each SIMD group computes, sharing one read of the input.
    static let rowsPerSIMDGroup = 4

    /// Whether ``rowProduct(_:weight:bias:)`` accepts `row`: a bfloat16 or float16 row on the GPU stream, a weight
    /// and a bias of the row's type, a width that is a multiple of 8 (the values one 16-byte read loads), and at
    /// least 8 outputs. Every other row keeps the doubled row.
    static func rowKernelAccepts(_ row: MLXArray, weight: MLXArray, bias: MLXArray) -> Bool {
        (row.dtype == .bfloat16 || row.dtype == .float16) && weight.dtype == row.dtype && bias.dtype == row.dtype
            && NFKMLXDevice.currentType == .gpu && row.dim(-1) >= 8 && row.dim(-1) % 8 == 0 && weight.dim(0) >= 8
    }

    /// `row · weightᵀ + bias` for a `[1, K]` half-precision row and a `[N, K]` weight, rounded once to the row's
    /// type. Its gradient is the gradient of `addmm`.
    static func rowProduct(_ row: MLXArray, weight: MLXArray, bias: MLXArray) -> MLXArray {
        rowProductFunction([row, weight, bias])[0]
    }

    private static func rowProductOperations(_ inputs: [MLXArray]) -> [MLXArray] {
        [addMM(inputs[2], inputs[0], inputs[1].T)]
    }

    private static let rowProductFunction = NFKMLXCustomFunction.make {
        Forward { inputs in
            let outputs = inputs[1].dim(0)
            let groups = (outputs + rowsPerSIMDGroup - 1) / rowsPerSIMDGroup
            return rowProductKernel(
                [inputs[0], inputs[1], inputs[2]],
                template: [("T", inputs[0].dtype), ("HALF", inputs[0].dtype == .float16 ? 1 : 0),
                           ("ROWS", rowsPerSIMDGroup)],
                grid: (groups * 32, 1, 1), threadGroup: (256, 1, 1),
                outputShapes: [[1, outputs]], outputDTypes: [inputs[0].dtype])
        }
        VJP { primals, cotangents in vjp(rowProductOperations, primals: primals, cotangents: cotangents).1 }
    }

    // Each SIMD group computes ROWS outputs. Its 32 lanes read consecutive 16-byte groups of 8 values, so a SIMD
    // group reads 512 contiguous bytes of a weight row at a time; the lanes' float32 sums join through `simd_sum`.
    private static let rowProductKernel = MLXFast.metalKernel(
        name: "nfk_row_linear",
        inputNames: ["x", "w", "b"],
        outputNames: ["out"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint first = (thread_position_in_grid.x / 32) * ROWS;
            const uint outputs = w_shape[0];
            const uint groups = x_shape[1] / 8;
            const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
            const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
            float sums[ROWS];
            for (int r = 0; r < ROWS; ++r) {
                sums[r] = 0.0f;
            }
            for (uint g = lane; g < groups; g += 32) {
                float v[8];
                nfk_row_unpack(x4[g], v, HALF);
                for (int r = 0; r < ROWS; ++r) {
                    const uint row = min(first + r, outputs - 1);
                    float m[8];
                    nfk_row_unpack(w4[row * groups + g], m, HALF);
                    float s = sums[r];
                    for (int i = 0; i < 8; ++i) {
                        s = fma(v[i], m[i], s);
                    }
                    sums[r] = s;
                }
            }
            for (int r = 0; r < ROWS; ++r) {
                const float total = simd_sum(sums[r]);
                const uint row = first + r;
                if (lane == 0 && row < outputs) {
                    out[row] = T(total + float(b[row]));
                }
            }
        """,
        header: """
            inline void nfk_row_unpack(uint4 packed, thread float* values, int half_values) {
                const uint words[4] = {packed.x, packed.y, packed.z, packed.w};
                for (int i = 0; i < 4; ++i) {
                    if (half_values) {
                        const half2 pair = as_type<half2>(words[i]);
                        values[2 * i] = float(pair.x);
                        values[2 * i + 1] = float(pair.y);
                    } else {
                        values[2 * i] = as_type<float>(words[i] << 16);
                        values[2 * i + 1] = as_type<float>(words[i] & 0xFFFF0000u);
                    }
                }
            }
        """)
}
