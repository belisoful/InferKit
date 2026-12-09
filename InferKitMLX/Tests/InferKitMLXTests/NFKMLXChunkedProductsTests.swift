//
//  NFKMLXChunkedProductsTests.swift
//  InferKitMLXTests
//
//  The chunked float32 products of the linear layers while a model trains.
//

import XCTest
import MLX
import MLXNN
import MLXOptimizers
@testable import InferKitMLX

final class NFKMLXChunkedProductsTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        NFKMLXChunkedProducts.isEnabled = false
        super.tearDown()
    }

    private func largest(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    /// The relative distance of `x` from `exact`, in float64 on the CPU: the GPU has no float64.
    private func relativeError(_ x: MLXArray, _ exact: MLXArray) -> Double {
        let difference = subtract(x.asType(.float64, stream: .cpu), exact, stream: .cpu)
        let distance = square(difference, stream: .cpu).sum(stream: .cpu).item(Double.self)
        let size = square(exact, stream: .cpu).sum(stream: .cpu).item(Double.self)
        return (distance / size).squareRoot()
    }

    func testTheProductAndItsGradientsMatchMLXsProduct() throws {
        try requireMLXRuntime()
        let a = MLXRandom.normal([2, 130, 200], key: MLXRandom.key(3)), b = MLXRandom.normal([200, 70], key: MLXRandom.key(4))
        let upstream = MLXRandom.normal([2, 130, 70], key: MLXRandom.key(5))
        let plain = grad { (arrays: [MLXArray]) in (matmul(arrays[0], arrays[1]) * upstream).sum() }([a, b])
        let chunked = grad { (arrays: [MLXArray]) in
            (NFKMLXChunkedProducts.product(arrays[0], arrays[1]) * upstream).sum()
        }([a, b])
        XCTAssertLessThan(largest(NFKMLXChunkedProducts.product(a, b), matmul(a, b)), 1e-4)
        XCTAssertLessThan(largest(chunked[0], plain[0]), 1e-4)
        XCTAssertLessThan(largest(chunked[1], plain[1]), 1e-4)
    }

    func testALongContractionLandsNearerFloat64() throws {
        try requireMLXRuntime()
        let a = MLXRandom.normal([256, 8192], key: MLXRandom.key(6)), b = MLXRandom.normal([8192, 256], key: MLXRandom.key(7))
        let exact = matmul(a.asType(.float64, stream: .cpu), b.asType(.float64, stream: .cpu), stream: .cpu)
        let plain = relativeError(matmul(a, b), exact)
        let chunked = relativeError(NFKMLXChunkedProducts.product(a, b), exact)
        print("chunked products: relative error \(chunked) against MLX's \(plain)")
        XCTAssertLessThan(chunked, plain)
    }

    func testTheProductsKeepMLXsOrderByDefault() throws {
        try requireMLXRuntime()
        XCTAssertFalse(NFKMLXChunkedProducts.isEnabled)
        NFKMLXChunkedProducts.training {
            XCTAssertFalse(NFKMLXChunkedProducts.applies(MLXArray.zeros([3, 300]), MLXArray.zeros([300, 4])))
        }
    }

    func testTheLinearLayersChunkOnlyWhileTraining() throws {
        try requireMLXRuntime()
        NFKMLXChunkedProducts.isEnabled = true
        let weight = MLXRandom.normal([48, 300], key: MLXRandom.key(10)), bias = MLXRandom.normal([48], key: MLXRandom.key(11))
        let x = MLXRandom.normal([3, 5, 300], key: MLXRandom.key(12))
        let layer = NFKTrainingLinear(weight: weight, bias: bias)
        let chunked = NFKMLXChunkedProducts.product(x, weight.T) + bias
        XCTAssertEqual(largest(layer(x), Linear(weight: weight, bias: bias)(x)), 0)
        NFKMLXChunkedProducts.training {
            XCTAssertEqual(largest(layer(x), chunked), 0)
            XCTAssertEqual(largest(NFKTrainingLinear(weight: weight)(x), NFKMLXChunkedProducts.product(x, weight.T)), 0)
            XCTAssertNil(NFKMLXChunkedProducts.linear(x.asType(.float16), weight: weight.asType(.float16), bias: nil),
                         "a half-precision product keeps MLX's")
            XCTAssertNil(NFKMLXChunkedProducts.linear(x[.ellipsis, 0 ..< 64], weight: weight[0..., 0 ..< 64], bias: nil),
                         "a product whose contractions are all one chunk keeps MLX's")
            XCTAssertTrue(NFKMLXChunkedProducts.applies(MLXArray.zeros([3, 4]), MLXArray.zeros([4, 300])),
                          "a short forward with a long input gradient chunks")
            XCTAssertTrue(NFKMLXChunkedProducts.applies(MLXArray.zeros([2, 100, 4]), MLXArray.zeros([4, 8])),
                          "a short forward with a long weight gradient chunks")
            NFKMLXChunkedProducts.isEnabled = false
            XCTAssertEqual(largest(layer(x), Linear(weight: weight, bias: bias)(x)), 0)
        }
    }

    func testALoRALayerChunksItsBaseAndItsDownProjection() throws {
        try requireMLXRuntime()
        NFKMLXChunkedProducts.isEnabled = true
        let base = NFKTrainingLinear(weight: MLXRandom.normal([40, 200], key: MLXRandom.key(13)))
        let lora = NFKMLXLoRALinear(base: base, rank: 4, alpha: 8)
        _ = lora.update(parameters: ModuleParameters.unflattened(["lora_b": MLXRandom.normal([4, 40], key: MLXRandom.key(14))]))
        let x = MLXRandom.normal([2, 9, 200], key: MLXRandom.key(15))
        NFKMLXChunkedProducts.training {
            let expected = NFKMLXChunkedProducts.product(x, base.weight.T)
                + NFKMLXChunkedProducts.matmul(NFKMLXChunkedProducts.product(x, lora.loraA), lora.loraB) * lora.scale
            XCTAssertEqual(largest(lora(x), expected), 0)
        }
    }

    func testTheTrainerRunsInTheTrainingScope() throws {
        try requireMLXRuntime()
        let model = NFKTrainingLinear(weight: MLXRandom.normal([2, 3], key: MLXRandom.key(16)))
        var scoped = [Bool]()
        try NFKMLXTrainer.train(model, optimizer: SGD(learningRate: 0.01), steps: 2,
                                arrays: { _ in [MLXRandom.normal([4, 3], key: MLXRandom.key(17))] },
                                loss: { model, arrays in
                                    scoped.append(NFKMLXChunkedProducts.isTraining)
                                    return square(model(arrays[0])).mean()
                                })
        XCTAssertFalse(scoped.isEmpty)
        XCTAssertTrue(scoped.allSatisfy { $0 })
        XCTAssertFalse(NFKMLXChunkedProducts.isTraining)
    }
}
