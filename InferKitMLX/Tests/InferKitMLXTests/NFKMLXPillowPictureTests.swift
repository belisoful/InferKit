//
//  NFKMLXPillowPictureTests.swift
//  InferKitMLXTests
//
//  The 8-bit picture changes a training example draws, level for level against Pillow and torchvision
//  (`run_reference.py pillow_changes`, IK_PARITY_PILLOW_CHANGES).
//

import InferKit
import MLX
import XCTest
@testable import InferKitMLX

final class NFKMLXPillowPictureTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_PILLOW_CHANGES"] else {
            throw XCTSkip("set IK_PARITY_PILLOW_CHANGES to `run_reference.py pillow_changes`'s record")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    /// Counts the values that differ from the reference's.
    private func compare(_ results: [NFKPillowPicture], _ expected: MLXArray?, _ name: String,
                         file: StaticString = #filePath, line: UInt = #line) throws {
        let expected = try XCTUnwrap(expected, name).asArray(UInt8.self), ours = results.flatMap(\.pixels)
        XCTAssertEqual(ours.count, expected.count, name, file: file, line: line)
        let apart = zip(ours, expected).map { abs(Int($0) - Int($1)) }
        XCTAssertEqual(apart.max() ?? 0, 0, "\(name): \(apart.filter { $0 > 0 }.count) of \(apart.count) values differ",
                       file: file, line: line)
    }

    func testTheChangesMatchPillow() throws {
        try requireMLXRuntime()
        let record = try record()
        // The record holds the doubles Pillow received, since a float32 one can move a level. They are bit patterns, since MLX
        // reads no float64 file.
        func values(_ name: String) throws -> [Double] {
            try XCTUnwrap(record[name].flatMap { $0.dtype == .int64 ? $0 : nil }, "\(name) as bit patterns").asArray(Int64.self)
                .map { Double(bitPattern: UInt64(bitPattern: $0)) }
        }
        let stored = try XCTUnwrap(record["picture"])
        let picture = NFKPillowPicture(pixels: stored.asArray(UInt8.self), width: stored.dim(1), height: stored.dim(0), channels: 3)
        let gray = NFKPillowPicture(pixels: picture.lightness, width: picture.width, height: picture.height, channels: 1)
        try compare([gray], record["gray"], "gray")
        let factors = try values("factors")
        try compare(factors.map(picture.brightness), record["brightness"], "brightness")
        try compare(factors.map(picture.contrast), record["contrast"], "contrast")
        try compare(factors.map(picture.saturation), record["saturation"], "saturation")
        try compare(factors.map(picture.sharpness), record["sharpness"], "sharpness")
        try compare(try values("turns").map(picture.hue), record["hue"], "hue")
        let moves = try values("moves")
        for (suffix, source) in [("", picture), (".gray", gray)] {
            try compare(try values("degrees").map { source.rotated(degrees: $0) }, record["rotated" + suffix], "rotated" + suffix)
            let moved = stride(from: 0, to: moves.count, by: 6).map { row in
                source.moved(degrees: moves[row], shift: (moves[row + 1], moves[row + 2]), scale: moves[row + 3],
                             shear: (moves[row + 4], moves[row + 5]))
            }
            try compare(moved, record["moved" + suffix], "moved" + suffix)
        }
    }

    /// A picture whose every pixel differs.
    private var ramp: NFKPillowPicture {
        let count = 9 * 7 * 3
        var pixels = [UInt8]()
        for index in 0 ..< count {
            pixels.append(UInt8(index * 37 % 256))
        }
        return NFKPillowPicture(pixels: pixels, width: 9, height: 7, channels: 3)
    }

    func testAChangeOfNothingKeepsThePicture() {
        let picture = ramp
        var kept: [NFKPillowPicture] = [picture.brightness(1), picture.contrast(1), picture.saturation(1), picture.sharpness(1)]
        kept.append(picture.rotated(degrees: 0))
        kept.append(picture.mirrored().mirrored())
        kept.append(picture.moved(degrees: 0, shift: (0, 0), scale: 1, shear: (0, 0)))
        for (index, same) in kept.enumerated() {
            XCTAssertEqual(same, picture, "\(index)")
        }
        // The hue passes through 8-bit HSV, which only a gray picture survives unchanged.
        let gray = picture.saturation(0)
        XCTAssertEqual(gray.hue(0.3), gray)
        XCTAssertEqual(picture.brightness(0).pixels.max(), 0)
        XCTAssertNotEqual(picture.mirrored(), picture)
    }

    func testAShiftMovesWholePixels() {
        let picture = ramp, moved = picture.moved(degrees: 0, shift: (2, 1), scale: 1, shear: (0, 0))
        for y in 0 ..< 7 {
            for x in 0 ..< 9 {
                let value = moved.pixels[(y * 9 + x) * 3]
                XCTAssertEqual(value, x < 2 || y < 1 ? 0 : picture.pixels[((y - 1) * 9 + x - 2) * 3], "\(x), \(y)")
            }
        }
    }

    func testATensorRoundTrips() throws {
        try requireMLXRuntime()
        XCTAssertEqual(NFKPillowPicture(ramp.tensor), ramp)
    }

    func testAJitterDrawsEveryChangeOnceInAnOrderOfItsOwn() {
        var orders = Set<String>()
        for seed in 0 ..< 40 as Range<UInt64> {
            var generator = NFKMLXSplitMix64(seed: seed)
            let jitter = NFKColorJitter(strength: 0.4, hue: 0.1, using: &generator)
            XCTAssertEqual(Set(jitter.changes.map { "\($0.change)" }).count, 4)
            for (change, amount) in jitter.changes {
                XCTAssertTrue((change == .hue ? -0.1 ... 0.1 : 0.6 ... 1.4).contains(amount), "\(change) \(amount)")
            }
            orders.insert(jitter.changes.map { "\($0.change)" }.joined(separator: " "))
        }
        XCTAssertGreaterThan(orders.count, 10)
    }
}
