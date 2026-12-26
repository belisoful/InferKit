//
//  NFKMLXRowsQuantizedKernelTests.swift
//  InferKitMLXTests
//

import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXRowsQuantizedKernelTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        NFKMLXRowsQuantizedProduct.kernelOverride = true
    }

    override func tearDown() {
        NFKMLXRowsQuantizedProduct.kernelOverride = nil
        super.tearDown()
    }

    /// A layer whose weight packs `values[n][k]` (each below 2^bits) with the given scales and zero points: value k
    /// of a row at bits k · bits of the row's little-endian bit stream, the order MLX writes at every width.
    private func layer(values: [[UInt32]], bits: Int, groupSize: Int, scales: MLXArray, biases: MLXArray)
        -> QuantizedLinear {
        let packed = values.map { row in
            var words = [UInt32](repeating: 0, count: row.count * bits / 32)
            for (k, value) in row.enumerated() {
                for b in 0 ..< bits where (value >> UInt32(b)) & 1 == 1 {
                    let position = k * bits + b
                    words[position / 32] |= UInt32(1) << UInt32(position % 32)
                }
            }
            return words
        }
        let weight = MLXArray(packed.flatMap { $0 }).reshaped([values.count, packed[0].count])
        return QuantizedLinear(weight: weight, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
    }

    private func mlxProduct(_ x: MLXArray, _ layer: QuantizedLinear) -> MLXArray {
        quantizedMM(x, layer.weight, scales: layer.scales, biases: layer.biases, transpose: true,
                    groupSize: layer.groupSize, bits: layer.bits, mode: .affine)
    }

    func testTheGPUFamilyReadsFromTheArchitectureName() {
        XCTAssertEqual(NFKMLXRowsQuantizedProduct.family(ofArchitecture: "applegpu_g13s"), 13)
        XCTAssertEqual(NFKMLXRowsQuantizedProduct.family(ofArchitecture: "applegpu_g15p"), 15)
        XCTAssertEqual(NFKMLXRowsQuantizedProduct.family(ofArchitecture: "applegpu_g17d"), 17)
        XCTAssertNil(NFKMLXRowsQuantizedProduct.family(ofArchitecture: "Apple M1 Max"))
    }

    // Small integer weights, scales, and zero points, and rows with one nonzero value in sixteen, keep every product
    // and partial sum an integer below 256, exact in float32 and both half-precision types. The kernel and MLX's own
    // product then agree to the bit wherever the kernel reads each packed value from the place MLX writes it.
    func testTheKernelReadsThePackedWeightsWhereMLXWritesThem() throws {
        try requireMLXRuntime()
        let width = 256, outputs = 10
        for bits in [3, 4, 8] {
            for groupSize in [32, 64, 128] {
                let values = (0 ..< outputs).map { n in (0 ..< width).map { k in UInt32((n * 7 + k * 3) % (1 << bits)) % 5 } }
                let groups = width / groupSize
                let scales = MLXArray((0 ..< outputs * groups).map { Float(1 + $0 % 2) }).reshaped([outputs, groups])
                let biases = MLXArray((0 ..< outputs * groups).map { Float($0 % 3) - 1 }).reshaped([outputs, groups])
                for dtype in [DType.float32, .bfloat16, .float16] {
                    let quantized = layer(values: values, bits: bits, groupSize: groupSize,
                                          scales: scales.asType(dtype), biases: biases.asType(dtype))
                    for rows in 2 ... NFKMLXRowsQuantizedProduct.maximumRows {
                        let x = MLXArray((0 ..< rows * width).map { index -> Float in
                            let (row, column) = (index / width, index % width)
                            return column % 16 == row ? (row % 2 == 0 ? 1 : -1) : 0
                        }).reshaped([rows, width])
                            .asType(dtype)
                        XCTAssertTrue(NFKMLXRowsQuantizedProduct.accepts(x, layer: quantized))
                        let kernel = NFKMLXRowsQuantizedProduct.product(x, layer: quantized)
                        let expected = mlxProduct(x, quantized)
                        XCTAssertEqual(kernel.dtype, dtype)
                        XCTAssertEqual(kernel.shape, [rows, outputs])
                        XCTAssertEqual(kernel.asType(.float32).asArray(Float.self), expected.asType(.float32).asArray(Float.self),
                                       "\(bits)-bit, group \(groupSize), \(dtype), \(rows) rows")
                    }
                }
            }
        }
    }

    // On a quantized random layer the two products sum in different orders, so they agree to float32's rounding.
    func testTheKernelTracksMLXsProductOnARandomLayer() throws {
        try requireMLXRuntime()
        MLXRandom.seed(3)
        for bits in [3, 4, 8] {
            let dense = Linear(512, 72, bias: true)
            let quantized = QuantizedLinear(dense, groupSize: 64, bits: bits)
            let x = MLXRandom.normal([1, 5, 512])
            let product = quantized.decoderProduct(x)
            let expected = quantized(x)
            XCTAssertEqual(product.shape, [1, 5, 72])
            let difference = abs(product - expected).max().item(Float.self)
            let scale = abs(expected).max().item(Float.self)
            XCTAssertLessThan(difference / scale, 1e-5, "\(bits)-bit")
        }
    }

    func testTheRowsGradientIsTheProductThroughTheDequantizedWeight() throws {
        try requireMLXRuntime()
        MLXRandom.seed(4)
        let quantized = QuantizedLinear(Linear(128, 40, bias: false), groupSize: 64, bits: 8)
        let x = MLXRandom.normal([3, 128])
        let cotangent = MLXRandom.normal([3, 40])
        let throughKernel = vjp({ [NFKMLXRowsQuantizedProduct.product($0[0], layer: quantized)] },
                                primals: [x], cotangents: [cotangent]).1[0]
        let throughMLX = vjp({ [quantized($0[0])] }, primals: [x], cotangents: [cotangent]).1[0]
        let difference = abs(throughKernel - throughMLX).max().item(Float.self)
        XCTAssertLessThan(difference / abs(throughMLX).max().item(Float.self), 1e-5)
    }

    func testOnlyAPlainAffineLayerOnTwoToEightRowsTakesTheKernel() throws {
        try requireMLXRuntime()
        let quantized = QuantizedLinear(Linear(128, 16, bias: false), groupSize: 64, bits: 8)
        func rows(_ count: Int, _ dtype: DType = .float32) -> MLXArray { MLXArray.zeros([count, 128], dtype: dtype) }
        XCTAssertFalse(NFKMLXRowsQuantizedProduct.accepts(rows(1), layer: quantized), "a single row keeps MLX's product")
        XCTAssertTrue(NFKMLXRowsQuantizedProduct.accepts(rows(2), layer: quantized))
        XCTAssertTrue(NFKMLXRowsQuantizedProduct.accepts(MLXArray.zeros([1, 8, 128]), layer: quantized))
        XCTAssertFalse(NFKMLXRowsQuantizedProduct.accepts(rows(9), layer: quantized), "a prefill keeps MLX's product")
        XCTAssertFalse(NFKMLXRowsQuantizedProduct.accepts(rows(4, .bfloat16), layer: quantized),
                       "rows of another type than the scales")
        XCTAssertFalse(NFKMLXRowsQuantizedProduct.accepts(rows(4), layer: NFKMLXAdaptedQuantizedLinear(base: quantized)),
                       "a subclass adds to the product")
        let sixBit = QuantizedLinear(Linear(128, 16, bias: false), groupSize: 64, bits: 6)
        XCTAssertFalse(NFKMLXRowsQuantizedProduct.accepts(rows(4), layer: sixBit))
        Device.withDefaultDevice(.cpu) {
            XCTAssertFalse(NFKMLXRowsQuantizedProduct.accepts(rows(4), layer: quantized), "the CPU stream")
        }
        NFKMLXRowsQuantizedProduct.kernelOverride = false
        XCTAssertFalse(NFKMLXRowsQuantizedProduct.accepts(rows(4), layer: quantized))
        NFKMLXRowsQuantizedProduct.kernelOverride = nil
        XCTAssertEqual(NFKMLXRowsQuantizedProduct.accepts(rows(4), layer: quantized),
                       NFKMLXRowsQuantizedProduct.gpuRereadsWeightsPerRow)
    }

    // A quantized decoder's verification-sized pass reaches the kernel through its attention, feed-forward, and
    // logit head, and its logits track the pass through MLX's own product.
    func testAQuantizedDecodersFewRowPassTracksMLXsOwn() throws {
        try requireMLXRuntime()
        MLXRandom.seed(5)
        let net = NFKMLXLanguage.makeNet(NFKMLXLanguageConfiguration(
            hiddenSize: 128, layerCount: 2, headCount: 2, keyValueHeadCount: 1, headDimensions: 64,
            intermediateSize: 128, vocabularySize: 512, ropeTheta: 10_000))
        try NFKMLXQuantization.quantize(module: net, bits: 8, groupSize: 64)
        eval(net)
        let tokens = MLXArray([Int32(3), 17, 42, 8, 91]).reshaped([1, 5])
        let throughKernel = net(tokens)
        NFKMLXRowsQuantizedProduct.kernelOverride = false
        let throughMLX = net(tokens)
        let difference = abs(throughKernel - throughMLX).max().item(Float.self)
        XCTAssertGreaterThan(difference, 0, "the kernel ran")
        XCTAssertLessThan(difference / abs(throughMLX).max().item(Float.self), 1e-4)
        XCTAssertEqual(throughKernel.argMax(axis: -1).asArray(Int32.self), throughMLX.argMax(axis: -1).asArray(Int32.self))
    }
}
