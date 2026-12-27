//
//  NFKMLXAttentionTests.swift
//  InferKitMLXTests
//
//  The attention every model calls: MLX's fused kernel at inference, separate operations under a gradient, where
//  mlx core 0.32.5's fused backward raises, reads other memory, or loses accuracy.
//

import Foundation
import InferKit
import InferKitMLXSupport
import MLX
import XCTest
@testable import InferKitMLX

final class NFKMLXAttentionTests: XCTestCase {

    private typealias Attention = (MLXArray, MLXArray, MLXArray) -> MLXArray
    private let scale: Float = 0.125

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        NFKMLXGPU.clearCache()
        super.tearDown()
    }

    private func normal(_ shape: [Int], _ seed: UInt64) -> MLXArray {
        MLXRandom.normal(shape, key: MLXRandom.key(seed))
    }

    /// The output, and the gradients of the queries, keys, and values.
    private func differentiated(_ attention: @escaping Attention, _ inputs: [MLXArray], _ cotangent: MLXArray) -> [MLXArray] {
        let (output, gradients) = vjp({ [attention($0[0], $0[1], $0[2])] }, primals: inputs, cotangents: [cotangent])
        eval(output + gradients)
        return output + gradients
    }

    /// The same, in float64 on the CPU, from operations written out here.
    private func truth(_ inputs: [MLXArray], _ cotangent: MLXArray, mask: MLXArray? = nil) -> [MLXArray] {
        Device.withDefaultDevice(.cpu) {
            let repeats = inputs[0].dim(1) / inputs[1].dim(1), scale = Double(self.scale)
            return differentiated({ q, k, v in
                let keys = repeated(k, count: repeats, axis: 1), values = repeated(v, count: repeats, axis: 1)
                var scores = matmul(q, keys.swappedAxes(-1, -2)) * MLXArray(scale, dtype: .float64)
                if let mask {
                    scores = MLX.where(mask, scores, MLXArray(-1e300, dtype: .float64))
                }
                return matmul(softmax(scores, axis: -1), values)
            }, inputs.map { $0.asType(.float64) }, cotangent.asType(.float64))
        }
    }

    private func distance(_ value: MLXArray, _ truth: MLXArray) -> Double {
        Device.withDefaultDevice(.cpu) {
            let difference = value.asType(.float64) - truth.asType(.float64)
            return (sqrt((difference * difference).sum()) / sqrt((truth * truth).sum())).item(Double.self)
        }
    }

    private func assertClose(_ measured: [MLXArray], _ truth: [MLXArray], _ what: String,
                             file: StaticString = #filePath, line: UInt = #line) {
        for (name, pair) in zip(["output", "queries", "keys", "values"], zip(measured, truth)) {
            XCTAssertLessThan(distance(pair.0, pair.1), 1e-5, "\(what): \(name)", file: file, line: line)
        }
    }

    func testAGradientTraceIsReportedWhileItIsOpen() throws {
        try requireMLXRuntime()
        XCTAssertFalse(NFKMLXIsTracingGradient())
        nonisolated(unsafe) var during = [Bool]()
        nonisolated(unsafe) var elsewhere = [Bool]()
        _ = vjp({ arrays in
            during.append(NFKMLXIsTracingGradient())
            let other = Thread { elsewhere.append(NFKMLXIsTracingGradient()) }
            other.start()
            while !other.isFinished { usleep(100) }
            return [grad { (x: MLXArray) in during.append(NFKMLXIsTracingGradient()); return x * x }(arrays[0])]
        }, primals: [MLXArray(2 as Float)], cotangents: [MLXArray(1 as Float)])
        XCTAssertEqual(during, [true, true])
        XCTAssertEqual(elsewhere, [false], "the record belongs to a thread")
        XCTAssertFalse(NFKMLXIsTracingGradient())
        let compiled = compile { (x: MLXArray) in
            during.append(NFKMLXIsTracingGradient())
            return x + 1
        }
        eval(compiled(MLXArray(1 as Float)))
        XCTAssertEqual(during.last, false, "a compiled function's own trace records no gradient")
    }

    /// Core 0.32.5's vector kernels give no logsumexp, and its fused backward ends the process asking for one.
    func testAGradientOfAFewQueriesIsRight() throws {
        try requireMLXRuntime()
        for (queries, keyHeads) in [(1, 12), (4, 12), (8, 12), (1, 3), (8, 3)] {
            let inputs = [normal([2, 12, queries, 64], 1), normal([2, keyHeads, 24, 64], 2), normal([2, keyHeads, 24, 64], 3)]
            let cotangent = normal([2, 12, queries, 64], 4)
            let what = "\(queries) queries, \(keyHeads) key heads"
            assertClose(differentiated({ NFKMLXAttention.scaledDotProductAttention(
                queries: $0, keys: $1, values: $2, scale: self.scale, mask: nil) }, inputs, cotangent),
                        truth(inputs, cotangent), what)
            let causal = MLXArray(Int32(24 - queries) ..< 24).expandedDimensions(axis: 1) .>= MLXArray(Int32(0) ..< 24)
            assertClose(differentiated({ NFKMLXAttention.scaledDotProductAttention(
                queries: $0, keys: $1, values: $2, scale: self.scale, mask: .causal) }, inputs, cotangent),
                        truth(inputs, cotangent, mask: causal), what + ", causal")
        }
    }

    /// Core 0.32.5 applies a view's offset twice in its fused backward: batch 1 of 4 then gets batch 2's gradient.
    func testAViewsGradientIsItsOwn() throws {
        try requireMLXRuntime()
        let views = (1 ... 4).map { normal([4, 12, 32, 64], $0)[1 ..< 2] }
        eval(views)
        let copies = views.map { MLXArray($0.asArray(Float.self), $0.shape) }
        let attention: Attention = {
            NFKMLXAttention.scaledDotProductAttention(queries: $0, keys: $1, values: $2, scale: self.scale, mask: nil)
        }
        assertClose(differentiated(attention, Array(views[0 ..< 3]), views[3]),
                    truth(Array(copies[0 ..< 3]), copies[3]), "a view")
    }

    /// Every mask a model passes gives the fused kernel's output under a gradient, and the kernel itself outside one.
    func testTheTwoFormsAgreeUnderEveryMask() throws {
        try requireMLXRuntime()
        for keyHeads in [8, 2] {
            let q = normal([2, 8, 16, 64], 1), k = normal([2, keyHeads, 20, 64], 2), v = normal([2, keyHeads, 20, 64], 3)
            let kept = MLXRandom.uniform(low: 0, high: 1, [2, 1, 16, 20], key: MLXRandom.key(5)) .> 0.3
            let perHead = MLXRandom.uniform(low: 0, high: 1, [2, 8, 16, 20], key: MLXRandom.key(6)) .> 0.3
            let modes: [(String, MLXFast.ScaledDotProductAttentionMaskMode)] = [
                ("none", .none), ("causal", .causal), ("boolean", .array(kept)), ("a boolean a head", .array(perHead)),
                ("added", .array(normal([2, 1, 16, 20], 7))), ("added, two axes", .array(normal([16, 20], 8))),
            ]
            for (name, mode) in modes {
                let fused = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mode)
                let inference = NFKMLXAttention.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: mode)
                XCTAssertTrue(arrayEqual(inference, fused).item(Bool.self), "\(name), \(keyHeads) key heads: inference")
                let training = differentiated({ NFKMLXAttention.scaledDotProductAttention(
                    queries: $0, keys: $1, values: $2, scale: self.scale, mask: mode) }, [q, k, v], MLXArray.ones(q.shape))[0]
                XCTAssertFalse(arrayEqual(training, fused).item(Bool.self), "\(name), \(keyHeads) key heads: separate operations")
                XCTAssertLessThan(distance(training, fused), 1e-5, "\(name), \(keyHeads) key heads: training")
            }
        }
    }

    func testMixedPrecisionsPromoteAsTheFusedKernelDoes() throws {
        try requireMLXRuntime()
        let q = normal([1, 4, 16, 64], 1).asType(.bfloat16), k = normal([1, 4, 16, 64], 2).asType(.bfloat16)
        for type in [DType.bfloat16, .float32] {
            let v = normal([1, 4, 16, 64], 3).asType(type)
            let fused = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: .none)
            let separate = NFKMLXAttention.separateOperations(queries: q, keys: k, values: v, scale: scale, mask: nil)
            XCTAssertEqual(separate.dtype, fused.dtype)
        }
    }

    /// A model that calls MLX's attention directly brings its backward back.
    func testEveryModelAttendsThroughThePackagesAttention() throws {
        let sources = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appendingPathComponent("Sources/InferKitMLX")
        let files = try XCTUnwrap(FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil))
            .compactMap { $0 as? URL }.filter { $0.pathExtension == "swift" }
        XCTAssertGreaterThan(files.count, 100)
        for file in files where file.lastPathComponent != "NFKMLXAttention.swift" {
            for (index, line) in try String(contentsOf: file, encoding: .utf8).components(separatedBy: "\n").enumerated()
            where !line.trimmingCharacters(in: .whitespaces).hasPrefix("//") {
                XCTAssertFalse(line.contains("MLXFast.scaledDotProductAttention(") || line.contains("MultiHeadAttention("),
                               "\(file.lastPathComponent):\(index + 1) calls MLX's attention; call NFKMLXAttention")
            }
        }
    }
}
