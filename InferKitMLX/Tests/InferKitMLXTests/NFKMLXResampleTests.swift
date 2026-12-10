//
//  NFKMLXResampleTests.swift
//  InferKitMLXTests
//
//  The shared resampling and pooling helpers. They evaluate MLX arrays, so these tests skip without
//  a Metal library for MLX (see Tools/mlx-metallib.sh).
//

import XCTest
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXResampleTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func ramp(_ height: Int, _ width: Int, channels: Int = 1) -> MLXArray {
        repeated(MLXArray((0 ..< height * width).map { Float($0) }).reshaped([1, height, width, 1]),
                 count: channels, axis: 3)
    }

    private func values(_ x: MLXArray) -> [Float] {
        eval(x)
        return x.asArray(Float.self)
    }

    // MARK: The antialiased resize

    private static func noise(height: Int, width: Int) -> [UInt8] {
        var state: UInt32 = 99
        return (0 ..< height * width * 3).map { _ in
            state = state &* 1664525 &+ 1013904223
            return UInt8(truncatingIfNeeded: state >> 16)
        }
    }

    private func largestLevelDifference(_ bytes: [UInt8], height: Int, width: Int, toHeight: Int, toWidth: Int,
                                        filter: NFKMLXPILResample.Filter) -> Float {
        let source = MLXArray(bytes.map { Float($0) / 255 }, [1, height, width, 3])
        let resized = NFKMLXResample.resizeAntialiased(source, height: toHeight, width: toWidth, filter: filter)
        XCTAssertEqual(resized.shape, [1, toHeight, toWidth, 3])
        let pillow = NFKMLXPILResample.resampled(bytes, width: width, height: height, toWidth: toWidth,
                                                 toHeight: toHeight, filter: filter)
        let reference = MLXArray(pillow.map { Float($0) }, [1, toHeight, toWidth, 3])
        return abs(resized * 255 - reference).max().item(Float.self)
    }

    func testTheAntialiasedResizeIsPillowsWithinItsRounding() throws {
        try requireMLXRuntime()
        let bytes = Self.noise(height: 37, width: 53)
        // Pillow rounds each pass to 8 bits: half a level from the second pass, and the first pass's half
        // level carried through the second's weights, whose magnitudes sum to 1 for the triangle and to at
        // most 1.5 for the cubic.
        XCTAssertLessThanOrEqual(largestLevelDifference(bytes, height: 37, width: 53, toHeight: 11, toWidth: 20,
                                                        filter: .bilinear), 1.01, "a bilinear reduction")
        XCTAssertLessThanOrEqual(largestLevelDifference(bytes, height: 37, width: 53, toHeight: 80, toWidth: 90,
                                                        filter: .bilinear), 1.01, "a bilinear enlargement")
        XCTAssertLessThanOrEqual(largestLevelDifference(bytes, height: 37, width: 53, toHeight: 37, toWidth: 16,
                                                        filter: .bilinear), 0.51, "one axis, one pass")
        XCTAssertLessThanOrEqual(largestLevelDifference(bytes, height: 37, width: 53, toHeight: 12, toWidth: 12,
                                                        filter: .bicubic), 1.26, "a bicubic reduction")
    }

    func testAReductionAveragesThePixelsTheTwoTapSamplerSkips() throws {
        try requireMLXRuntime()
        var pixels = [Float](repeating: 0, count: 8 * 8)
        pixels[0] = 1
        let source = MLXArray(pixels, [1, 8, 8, 1])
        let antialiased = values(NFKMLXResample.resizeAntialiased(source, height: 2, width: 2))
        let sampled = values(NFKMLXResample.resizeBilinear(source, height: 2, width: 2))
        XCTAssertEqual(sampled[0], 0, "the 2-tap sampler reads rows and columns 1 and 2 only")
        XCTAssertGreaterThan(antialiased[0], 0.01, "the corner pixel reaches the cell that covers it")
        XCTAssertEqual(antialiased[3], 0, "and no other cell")
    }

    func testTheAntialiasedResizeLeavesAnImageAtItsSizeAlone() throws {
        try requireMLXRuntime()
        let source = ramp(5, 7, channels: 3) / 34
        let same = NFKMLXResample.resizeAntialiased(source, height: 5, width: 7, filter: .bicubic)
        XCTAssertEqual(values(same), values(source))
    }

    func testEachAntialiasedSampleWeighsItsSourcesToOne() throws {
        try requireMLXRuntime()
        for (from, to) in [(53, 20), (20, 53), (640, 97)] {
            for filter in [NFKMLXPILResample.Filter.bilinear, .bicubic] {
                let rows = values(NFKMLXResample.antialiasWeights(from: from, to: to, filter: filter).sum(axis: 1))
                XCTAssertEqual(rows.count, to)
                for row in rows {
                    XCTAssertEqual(row, 1, accuracy: 1e-5, "\(from) to \(to)")
                }
            }
        }
    }

    // The values a `MaxPool2d(3, stride: 2, padding: 1)` produces, spelled out, so the helper stays
    // proven the day mlx-swift repairs its own padding and the layer could be called directly.
    func testMaxPoolingWithABorderMatchesTheReferenceWindows() throws {
        try requireMLXRuntime()
        let pooled = NFKMLXResample.maxPooled(ramp(4, 4), kernel: 3, stride: 2, padding: 1)
        XCTAssertEqual(pooled.shape, [1, 2, 2, 1])
        XCTAssertEqual(values(pooled), [5, 7, 13, 15])
    }

    // The signature of the framework's pad-width bug is a pooled channel axis, so a tensor whose
    // channel count differs from its width shows it.
    func testMaxPoolingWithABorderLeavesBatchAndChannelsAlone() throws {
        try requireMLXRuntime()
        let pooled = NFKMLXResample.maxPooled(ramp(8, 8, channels: 3), kernel: 3, stride: 2, padding: 1)
        XCTAssertEqual(pooled.shape, [1, 4, 4, 3])
    }

    func testMaxPoolingWithoutABorderWindowsTheInputUnchanged() throws {
        try requireMLXRuntime()
        let pooled = NFKMLXResample.maxPooled(ramp(4, 4), kernel: 2, stride: 2)
        XCTAssertEqual(pooled.shape, [1, 2, 2, 1])
        XCTAssertEqual(values(pooled), [5, 7, 13, 15])
    }

    // The zero border counts toward the mean, as `count_include_pad` does, so the corners read low.
    func testAveragePoolingCountsTheBorderTowardEachWindow() throws {
        try requireMLXRuntime()
        let pooled = NFKMLXResample.averagePooled(MLXArray.ones([1, 4, 4, 1]), kernel: 2, stride: 2, padding: 1)
        XCTAssertEqual(pooled.shape, [1, 3, 3, 1])
        XCTAssertEqual(values(pooled), [0.25, 0.5, 0.25,
                                        0.5, 1.0, 0.5,
                                        0.25, 0.5, 0.25])
    }

    func testSpatialPaddingBordersHeightAndWidthOnly() throws {
        try requireMLXRuntime()
        let padded = NFKMLXResample.spatiallyPadded(MLXArray.ones([1, 4, 6, 3]), 2, value: 0)
        XCTAssertEqual(padded.shape, [1, 8, 10, 3])
    }

    func testReflectionPaddingMirrorsWithoutRepeatingTheEdge() throws {
        try requireMLXRuntime()
        let padded = NFKMLXResample.reflectPadded(ramp(3, 3), 1)
        XCTAssertEqual(padded.shape, [1, 5, 5, 1])
        XCTAssertEqual(values(padded), [4, 3, 4, 5, 4,
                                        1, 0, 1, 2, 1,
                                        4, 3, 4, 5, 4,
                                        7, 6, 7, 8, 7,
                                        4, 3, 4, 5, 4])
    }
}
