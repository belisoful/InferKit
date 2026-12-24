//
//  NFKMLXSAMTests.swift
//  InferKitMLXTests
//
//  ViT encoder + prompt encoder + two-way-transformer mask decoder. A tiny configuration keeps it
//  fast. These evaluate MLX arrays, so they skip without a Metal library for MLX (see
//  Tools/mlx-metallib.sh).
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXSAMTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func tinyConfiguration() -> NFKMLXSAMConfiguration {
        var configuration = NFKMLXSAMConfiguration()
        configuration.imageSize = 64                            // grid 4
        configuration.encoderEmbed = 32
        configuration.encoderDepth = 1
        configuration.encoderHeads = 2
        configuration.embedDim = 32
        configuration.decoderDepth = 2
        configuration.decoderHeads = 2
        configuration.encoderDepth = 2
        configuration.windowSize = 2                            // grid 4 → 2×2 windows
        configuration.globalAttnIndexes = [1]                  // block 0 windowed, block 1 global
        return configuration
    }

    func testSegmentProducesAProbabilityMaskAtQuarterResolution() throws {
        try requireMLXRuntime()
        let net = NFKMLXSAM.makeNet(tinyConfiguration())
        let mask = net.segment(Self.image(64), pointX: 0.5, pointY: 0.5)
        eval(mask)
        XCTAssertEqual(mask.shape, [1, 16, 16, 1], "4× the 4×4 token grid")
        let values = mask.asArray(Float.self)
        XCTAssertGreaterThanOrEqual(try XCTUnwrap(values.min()), 0)
        XCTAssertLessThanOrEqual(try XCTUnwrap(values.max()), 1)
    }

    func testACheckpointRoundTripReproducesTheMask() throws {
        try requireMLXRuntime()
        let trained = NFKMLXSAM.makeNet(tinyConfiguration())
        // Mirror how a released checkpoint actually stores each tensor: convolutions in PyTorch's
        // `[out, in, kH, kW]`, transposed convolutions in `[in, out, kH, kW]`, and `pos_embed` already
        // channels-last (SAM's ViT is NHWC), so the loader's per-kind handling round-trips.
        let pytorchLayout = Dictionary(uniqueKeysWithValues: trained.parameters().flattened().map { key, value in
            guard value.ndim == 4, !key.hasSuffix("pos_embed") else { return (key, value) }
            if key.hasSuffix("up1.weight") || key.hasSuffix("up2.weight") {
                return (key, value.transposed(3, 0, 1, 2))
            }
            return (key, value.transposed(0, 3, 1, 2))
        })
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("sam-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try save(arrays: pytorchLayout, url: url)

        let loaded = NFKMLXSAM.makeNet(tinyConfiguration())
        try NFKMLXSAM.loadWeights(into: loaded, from: url)

        let image = Self.image(64)
        let expected = trained.segment(image, pointX: 0.3, pointY: 0.7)
        let actual = loaded.segment(image, pointX: 0.3, pointY: 0.7)
        eval(expected, actual)
        XCTAssertEqual(expected.asArray(Float.self), actual.asArray(Float.self))
    }

    // MARK: The click

    private func click(_ parameters: [String: Any]) throws -> [Float] {
        let request = NFKInferenceRequest(inputs: [:], parameters: parameters)
        let point = try NFKMLXSAMParameterKey.normalizedPoint(request, width: 200, height: 100)
        return [point.x, point.y]
    }

    func testTheClickIsReadInPixelsAndClampedToThePlate() throws {
        XCTAssertEqual(NFKMLXSAMParameterKey.point, NFKSAMPointKey)
        XCTAssertEqual(try click([:]), [0.5, 0.5], "no click takes the center")
        XCTAssertEqual(try click([NFKMLXSAMParameterKey.point: [50, 25]]), [0.25, 0.25])
        XCTAssertEqual(try click([NFKMLXSAMParameterKey.point: [500, -3]]), [1, 0])
    }

    func testAClickOfAnotherFormIsRefusedByItsKey() {
        let clicks: [Any] = [NSValue(range: NSRange(location: 50, length: 25)), [50], [50, Double.nan], [Double.infinity, 25],
                             ["50", "25"], "50,25"]
        for value in clicks {
            XCTAssertThrowsError(try click([NFKSAMPointKey: value]), "\(value)") { error in
                XCTAssertTrue(error.localizedDescription.contains(NFKSAMPointKey), error.localizedDescription)
            }
        }
    }

    func testTheBackendSegmentsAtTheClick() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(41)
        let net = NFKMLXSAM.makeNet(tinyConfiguration())
        // A checkpoint supplies the positional matrix. The zeros a new network holds encode every click alike.
        let matrix: [String: MLXArray] = ["prompt_encoder.position_encoding.gaussian": MLXRandom.normal([2, 16])]
        try net.update(parameters: ModuleParameters.unflattened(matrix), verify: .none)
        let backend = NFKMLXSAM.backend(net: net)
        XCTAssertEqual(backend.supportedInputKeys, [NFKInputImage], "SAM reads no hint")
        let (width, height) = (48, 32)
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for pixel in 0 ..< width * height {
            rgba[pixel * 4] = UInt8(pixel % width * 5)
            rgba[pixel * 4 + 1] = UInt8(pixel / width * 7)
        }
        let image = try NFKMLXImageBridge.cgImage(rgba: rgba, width: width, height: height, options: NFKMLXImageOptions())
        let plate = NFKMLXImageBridge.tensor(rgba: rgba, width: width, height: height, channels: 3)

        func expected(_ x: Float, _ y: Float) -> [Float] {
            NFKMLXSAMHolder(net).segment(plate, point: (x, y))[0..., 0..., 3].asArray(Float.self)
        }
        let corner = expected(6 / 48, 4 / 32), center = expected(0.5, 0.5)
        XCTAssertNotEqual(corner, center, "the click changes the mask")

        let runs: [(parameters: [String: Any], mask: [Float])] = [([NFKMLXSAMParameterKey.point: [6, 4]], corner), ([:], center)]
        for (parameters, wanted) in runs {
            let request = NFKInferenceRequest(inputs: [NFKInputImage: image], parameters: parameters)
            let mask = try NFKMLXMattingBackendTests.cgImage(backend.runInference(for: request).output(forKey: NFKOutputMask))
            let pixels = NFKMLXMattingBackendTests.straightPixels(of: mask)
            XCTAssertEqual(pixels.count, wanted.count * 4)
            let gaps = wanted.indices.map { (index: Int) -> Float in
                let level = Float(pixels[index * 4])
                return abs(level - wanted[index] * 255)
            }
            XCTAssertLessThanOrEqual(try XCTUnwrap(gaps.max()), 1, "\(parameters)")
        }
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: image], parameters: [NFKSAMPointKey: [6]])), "a malformed click fails the run")
    }

    static func image(_ size: Int) -> MLXArray {
        var values = [Float](repeating: 0, count: size * size * 3)
        for y in 0 ..< size {
            for x in 0 ..< size {
                let base = (y * size + x) * 3
                values[base] = Float(x) / Float(size)
                values[base + 1] = Float(y) / Float(size)
                values[base + 2] = 0.5
            }
        }
        return values.withUnsafeBufferPointer { MLXArray($0, [1, size, size, 3]) }
    }
}
