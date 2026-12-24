//
//  NFKMLXGroundedSegmentationTests.swift
//  InferKitMLXTests
//
//  The grounded segmentation's CPU stages: the polygon refinement against OpenCV's own output on generated masks
//  (IK_PARITY_GROUNDED_SAM_POLYGONS, `run_reference.py grounded_sam_polygons`), and the mask resize against
//  PyTorch's CPU kernel (IK_PARITY_GROUNDED_SAM_BILINEAR, `torch_bilinear_masks.py`), both held to the bit. The
//  record tests skip without their keys.
//

import XCTest
import MLX
@testable import InferKitMLX

final class NFKMLXGroundedSegmentationTests: XCTestCase {

    private typealias Point = NFKMLXMaskPolygon.Point

    private func record(_ key: String) throws -> [String: MLXArray] {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key)")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func ints(_ a: MLXArray) -> [Int] {
        a.asType(.int32).reshaped([-1]).asArray(Int32.self).map(Int.init)
    }

    private func points(_ a: MLXArray) -> [Point] {
        let values = ints(a)
        return Swift.stride(from: 0, to: values.count, by: 2).map { Point(x: values[$0], y: values[$0 + 1]) }
    }

    // MARK: - Polygon refinement

    func testARingFillsItsHole() {
        let side = 9
        var mask = [UInt8](repeating: 0, count: side * side)
        for y in 1 ..< 8 {
            for x in 1 ..< 8 where !(3 ... 5).contains(x) || !(3 ... 5).contains(y) {
                mask[y * side + x] = 1
            }
        }
        let filled = NFKMLXMaskPolygon.refined(mask, width: side, height: side)
        let expected = (0 ..< side * side).map { (1 ..< 8).contains($0 / side) && (1 ..< 8).contains($0 % side) ? UInt8(255) : 0 }
        XCTAssertEqual(filled, expected)
    }

    func testTheLargerComponentWinsAndTheOtherIsDropped() {
        let (width, height) = (12, 6)
        var mask = [UInt8](repeating: 0, count: width * height)
        for y in 1 ..< 3 {
            for x in 1 ..< 3 {
                mask[y * width + x] = 1
            }
        }
        for y in 1 ..< 5 {
            for x in 6 ..< 11 {
                mask[y * width + x] = 1
            }
        }
        let borders = NFKMLXMaskPolygon.externalBorders(mask, width: width, height: height)
        XCTAssertEqual(borders.count, 2)
        XCTAssertEqual(borders.last, [Point(x: 1, y: 1), Point(x: 1, y: 2), Point(x: 2, y: 2), Point(x: 2, y: 1)])
        let filled = NFKMLXMaskPolygon.refined(mask, width: width, height: height)!
        XCTAssertEqual(filled.filter { $0 == 255 }.count, 20)
        XCTAssertEqual(filled[1 * width + 1], 0)
    }

    func testAnIslandInsideAHoleIsNotAnExternalBorder() {
        let side = 11
        var mask = [UInt8](repeating: 0, count: side * side)
        for y in 0 ..< side {
            for x in 0 ..< side where y == 0 || x == 0 || y == side - 1 || x == side - 1 || (y == 5 && x == 5) {
                mask[y * side + x] = 1
            }
        }
        XCTAssertEqual(NFKMLXMaskPolygon.externalBorders(mask, width: side, height: side).count, 1)
    }

    func testAMaskWithNoSetPixelHasNoRefinement() {
        XCTAssertNil(NFKMLXMaskPolygon.refined([0, 0, 0, 0], width: 2, height: 2))
        XCTAssertEqual(NFKMLXMaskPolygon.refined([0, 1, 0, 0], width: 2, height: 2), [0, 255, 0, 0])
    }

    func testTheRefinementMatchesOpenCV() throws {
        let reference = try record("IK_PARITY_GROUNDED_SAM_POLYGONS")
        let cases = ints(reference["cases"]!)[0]
        var bordersDiffer = [Int](), polygonsDiffer = [Int](), fillsDiffer = [Int]()
        for index in 0 ..< cases {
            let mask = reference["case\(index).mask"]!
            let (height, width) = (mask.dim(0), mask.dim(1))
            let bytes = mask.asType(.uint8).reshaped([-1]).asArray(UInt8.self)
            let borders = NFKMLXMaskPolygon.externalBorders(bytes, width: width, height: height)
            let lengths = ints(reference["case\(index).lengths"]!)
            let recorded = points(reference["case\(index).contours"]!)
            var offset = 0
            let expected = lengths.map { length -> [Point] in
                defer { offset += length }
                return Array(recorded[offset ..< offset + length])
            }
            if borders != expected {
                bordersDiffer.append(index)
            }
            if reference["case\(index).empty"] != nil {
                XCTAssertNil(NFKMLXMaskPolygon.refined(bytes, width: width, height: height), "case \(index) is empty")
                continue
            }
            let polygon = NFKMLXMaskPolygon.largest(borders)
            if polygon != points(reference["case\(index).polygon"]!) {
                polygonsDiffer.append(index)
            }
            let filled = reference["case\(index).filled"]!.asType(.uint8).reshaped([-1]).asArray(UInt8.self)
            if let polygon, NFKMLXMaskPolygon.filled(polygon, width: width, height: height) != filled {
                fillsDiffer.append(index)
            }
        }
        print("grounded segmentation polygons: \(cases) cases; borders differ in \(bordersDiffer.count) \(bordersDiffer.prefix(12)), "
              + "largest in \(polygonsDiffer.count) \(polygonsDiffer.prefix(12)), fill in \(fillsDiffer.count) \(fillsDiffer.prefix(12))")
        XCTAssertEqual(bordersDiffer, [], "external borders")
        XCTAssertEqual(polygonsDiffer, [], "largest border")
        XCTAssertEqual(fillsDiffer, [], "filled polygon")
    }

    // MARK: - Mask resize

    func testAnUnchangedSizeCopies() {
        let values: [Float] = [1, -2, 3, 0.5]
        XCTAssertEqual(NFKMLXTorchBilinear.reference.resized(values, planes: 1, height: 2, width: 2, toHeight: 2, toWidth: 2), values)
    }

    func testTheResizeMatchesPyTorch() throws {
        let reference = try record("IK_PARITY_GROUNDED_SAM_BILINEAR")
        let cases = ints(reference["cases"]!)[0]
        let shipped = NFKMLXTorchBilinear.reference
        func differing(_ ours: [Float], _ theirs: [Float]) -> Int {
            zip(ours, theirs).filter { $0.bitPattern != $1.bitPattern }.count
        }
        var shippedDiffers = 0
        for index in 0 ..< cases {
            let input = reference["case\(index).input"]!
            let sizes = ints(reference["case\(index).sizes"]!)
            let planes = input.dim(1)
            let logits = input.reshaped([-1]).asArray(Float.self)
            let padded = reference["case\(index).padded"]!.reshaped([-1]).asArray(Float.self)
            let cropped = reference["case\(index).cropped"]!.reshaped([-1]).asArray(Float.self)
            let output = reference["case\(index).output"]!.reshaped([-1]).asArray(Float.self)
            let up = differing(shipped.resized(logits, planes: planes, height: 256, width: 256, toHeight: 1024, toWidth: 1024), padded)
            let down = differing(shipped.resized(cropped, planes: planes, height: sizes[0], width: sizes[1],
                                                 toHeight: sizes[2], toWidth: sizes[3]), output)
            print("grounded segmentation resize case \(index): upscale \(up) of \(padded.count) differ, resize \(down) of \(output.count) differ")
            shippedDiffers += up + down
        }
        XCTAssertEqual(shippedDiffers, 0, "values that differ from PyTorch's in the shipped arithmetic")

        let control = NFKMLXTorchBilinear(fusedPosition: true, order: .widthFirst, sum: .fusedSecond, cornerSum: .fusedFirst)
        let last = cases - 1
        let input = reference["case\(last).input"]!
        let controlDiffers = differing(control.resized(input.reshaped([-1]).asArray(Float.self), planes: input.dim(1), height: 256,
                                                       width: 256, toHeight: 1024, toWidth: 1024),
                                       reference["case\(last).padded"]!.reshaped([-1]).asArray(Float.self))
        print("grounded segmentation resize control (the second product fused), case \(last) upscale: \(controlDiffers) differ")
        XCTAssertGreaterThan(controlDiffers, 0, "the record tells the second product's fusion from the first's")
    }
}
