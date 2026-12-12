//
//  NFKMLXRowLinearKernelTests.swift
//  InferKitMLXTests
//

import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXRowLinearKernelTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func decoderLinear(weight: MLXArray, bias: MLXArray) -> NFKLinear {
        let linear = NFKLinear(weight: weight, bias: bias)
        linear.takesRowKernel = true
        return linear
    }

    // Loading marks the biased layers under a language decoder and leaves every other one on the doubled row,
    // whose summation order the other models' parity figures were measured with.
    func testOnlyALanguageDecodersLayersTakeTheKernel() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXLanguageConfiguration.tiny
        configuration.attentionBias = true
        final class Holder: Module {
            @ModuleInfo var decoder: NFKMLXLanguageNet
            @ModuleInfo var head: Linear
            init(_ configuration: NFKMLXLanguageConfiguration) {
                _decoder.wrappedValue = NFKMLXLanguageNet(configuration)
                _head.wrappedValue = Linear(configuration.hiddenSize, 8, bias: true)
            }
        }
        for root in [Holder(configuration) as Module, NFKMLXLanguageNet(configuration)] {
            try NFKMLXWeights.apply(root.parameters().flattened(), to: root)
            let linears = root.leafModules().flattened().compactMap { path, module in
                (module as? NFKLinear).map { (path, $0) }
            }
            XCTAssertFalse(linears.filter { $0.0.contains("q_proj") }.isEmpty, "the decoder's attention is biased")
            for (path, linear) in linears {
                XCTAssertEqual(linear.takesRowKernel, path != "head", path)
            }
        }
    }

    // Every product is exact in float32, and each row's sum is 257: one rounding of 257 + 0.75 gives 258 in bfloat16,
    // while rounding the product first gives 256, and 256 + 0.75 rounds to 256. Rows 9 and 10 are the last group's
    // tail past a multiple of 4.
    func testTheKernelRoundsTheProductAndTheBiasOnce() throws {
        try requireMLXRuntime()
        let width = 16, outputs = 10
        var weights = [Float](repeating: 0, count: outputs * width)
        for row in 0 ..< outputs {
            weights[row * width] = 256
            weights[row * width + 1 + row % 8] = 1
        }
        let w = MLXArray(weights, [outputs, width]).asType(.bfloat16)
        let x = MLXArray([Float](repeating: 1, count: width), [1, width]).asType(.bfloat16)
        let b = MLXArray([Float](repeating: 0.75, count: outputs)).asType(.bfloat16)
        XCTAssertTrue(NFKLinear.rowKernelAccepts(x, weight: w, bias: b))
        let y = decoderLinear(weight: w, bias: b)(x).asType(.float32)
        let twice = (matmul(x, w.T) + b).asType(.float32)
        eval(y, twice)
        XCTAssertEqual(y.asArray(Float.self), [Float](repeating: 258, count: outputs))
        XCTAssertEqual(twice.asArray(Float.self), [Float](repeating: 256, count: outputs),
                       "the control rounds twice, so the case discriminates")
    }

    func testAFloat16RowRoundsOnce() throws {
        try requireMLXRuntime()
        MLXRandom.seed(5)
        let w = (MLXRandom.normal([96, 64]) * 0.05).asType(.float16)
        let b = (MLXRandom.normal([96]) * 0.1).asType(.float16)
        let x = MLXRandom.normal([1, 64]).asType(.float16)
        XCTAssertTrue(NFKLinear.rowKernelAccepts(x, weight: w, bias: b))
        let once = (matmul(x.asType(.float32), w.asType(.float32).T) + b.asType(.float32)).asType(.float16)
        let mine = decoderLinear(weight: w, bias: b)(x)
        eval(once, mine)
        XCTAssertEqual((mine .!= once).sum().item(Int.self), 0)
    }

    // A width that is no multiple of 8, a float32 bias beside a bfloat16 row, and fewer than 8 outputs keep the
    // doubled row, which rounds once as well.
    func testARowTheKernelDoesNotTakeStillRoundsOnce() throws {
        try requireMLXRuntime()
        MLXRandom.seed(6)
        let cases: [(width: Int, outputs: Int, biasType: DType)] = [(60, 32, .bfloat16), (64, 32, .float32), (64, 4, .bfloat16)]
        for item in cases {
            let w = (MLXRandom.normal([item.outputs, item.width]) * 0.05).asType(.bfloat16)
            let b = (MLXRandom.normal([item.outputs]) * 0.1).asType(item.biasType)
            let x = MLXRandom.normal([1, item.width]).asType(.bfloat16)
            XCTAssertFalse(NFKLinear.rowKernelAccepts(x, weight: w, bias: b), "\(item)")
            let once = (matmul(x.asType(.float32), w.asType(.float32).T) + b.asType(.float32)).asType(.bfloat16)
            let mine = decoderLinear(weight: w, bias: b)(x)
            eval(once, mine)
            if item.biasType == .bfloat16 {
                XCTAssertEqual((mine .!= once.asType(mine.dtype)).sum().item(Int.self), 0, "\(item)")
            }
            XCTAssertEqual(mine.shape, [1, item.outputs], "\(item)")
        }
    }

    // gpt-oss-20b's query projection: 2880 in, 4096 out. Against one float32 rounding the kernel differs only where
    // the summation order moves a sum across a rounding boundary, by one unit in the last place.
    func testAModelSizedRowStaysWithinOneUnitOfOneRounding() throws {
        try requireMLXRuntime()
        MLXRandom.seed(7)
        let w = (MLXRandom.normal([4096, 2880]) * 0.02).asType(.bfloat16)
        let b = (MLXRandom.normal([4096]) * 0.1).asType(.bfloat16)
        let x = MLXRandom.normal([1, 2880]).asType(.bfloat16)
        let once = (matmul(x.asType(.float32), w.asType(.float32).T) + b.asType(.float32)).asType(.bfloat16)
        let mine = decoderLinear(weight: w, bias: b)(x)
        eval(once, mine)
        let units = abs(mine.view(dtype: .int16).asType(.int32) - once.view(dtype: .int16).asType(.int32))
        let differing = (units .> 0).sum().item(Int.self)
        print("VALIDATION bf16 primitives: one-row kernel 2880→4096 differs from one rounding in \(differing) of 4096")
        XCTAssertLessThanOrEqual(units.max().item(Int32.self), 1)
        XCTAssertLessThan(differing, 41, "fewer than 1% sit on a rounding boundary")
    }

    func testTheGradientIsTheGradientOfAddmm() throws {
        try requireMLXRuntime()
        MLXRandom.seed(8)
        let w = (MLXRandom.normal([32, 64]) * 0.05).asType(.bfloat16)
        let b = (MLXRandom.normal([32]) * 0.1).asType(.bfloat16)
        let x = MLXRandom.normal([1, 64]).asType(.bfloat16)
        let cotangent = MLXRandom.normal([1, 32]).asType(.bfloat16)
        let mine = vjp({ [NFKLinear.rowProduct($0[0], weight: $0[1], bias: $0[2])] },
                       primals: [x, w, b], cotangents: [cotangent]).1
        let expected = vjp({ [addMM($0[2], $0[0], $0[1].T)] }, primals: [x, w, b], cotangents: [cotangent]).1
        for (index, pair) in zip(mine, expected).enumerated() {
            eval(pair.0, pair.1)
            XCTAssertEqual(pair.0.shape, pair.1.shape, "input \(index)")
            XCTAssertTrue(allClose(pair.0.asType(.float32), pair.1.asType(.float32)).item(Bool.self), "input \(index)")
        }
    }
}
