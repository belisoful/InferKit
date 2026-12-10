//
//  NFKMLXVideoFileTests.swift
//  InferKitMLXTests
//
//  The clip read every video backend shares: frames come back as a player shows them, a clip past the
//  frame limit is refused unless the caller reads a prefix, and the rate falls back to the frames' own
//  timing. The expected orientation is AVFoundation's own rendering of the same file. No test here
//  reaches MLX.
//

import AVFoundation
import CoreGraphics
import XCTest
@testable import InferKitMLX

final class NFKMLXVideoFileTests: XCTestCase {

    /// A 32×16 frame whose top-left quadrant is bright, so a turn or a mirror is observable.
    private func cornerFrame() -> CGImage {
        let (width, height) = (32, 16)
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let level: UInt8 = x < width / 2 && y < height / 2 ? 230 : 25
                for channel in 0 ..< 3 { bytes[(y * width + x) * 4 + channel] = level }
            }
        }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: CGDataProvider(data: Data(bytes) as CFData)!, decode: nil, shouldInterpolate: false,
                       intent: .defaultIntent)!
    }

    private func writeClip(_ count: Int, transform: CGAffineTransform = .identity) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).mov")
        try NFKMLXVideoFile.write([CGImage](repeating: cornerFrame(), count: count), framesPerSecond: 30, to: url)
        guard !transform.isIdentity else { return url }
        try NFKMLXVideoFile.blocking {
            let movie = AVMutableMovie(url: url)
            let track = try await movie.loadTracks(withMediaType: .video)[0]
            track.preferredTransform = transform
            try movie.writeHeader(to: url, fileType: .mov, options: .addMovieHeaderToDestination)
        }
        return url
    }

    /// The mean gray level of each quadrant: top-left, top-right, bottom-left, bottom-right.
    private func quadrants(_ image: CGImage) -> [Double] {
        let (width, height) = (image.width, image.height)
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let context = CGContext(data: &bytes, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        var sums = [Double](repeating: 0, count: 4)
        for y in 0 ..< height {
            for x in 0 ..< width {
                sums[(y < height / 2 ? 0 : 2) + (x < width / 2 ? 0 : 1)] += Double(bytes[(y * width + x) * 4])
            }
        }
        return sums.map { $0 / Double(width * height / 4) }
    }

    private func brightQuadrant(_ image: CGImage) -> Int {
        let levels = quadrants(image)
        return levels.firstIndex(of: levels.max()!)!
    }

    /// The frame a player shows first, rendered by AVFoundation with the track's transform applied.
    private func shown(_ url: URL) throws -> CGImage {
        final class Box: @unchecked Sendable { var image: CGImage? }
        let box = Box()
        try NFKMLXVideoFile.blocking {
            let generator = AVAssetImageGenerator(asset: AVURLAsset(url: url))
            generator.appliesPreferredTrackTransform = true
            box.image = try await generator.image(at: .zero).image
        }
        return try XCTUnwrap(box.image)
    }

    // MARK: Orientation

    func testAnUprightClipReadsAsStored() throws {
        let url = try writeClip(3)
        defer { try? FileManager.default.removeItem(at: url) }
        let clip = try NFKMLXVideoFile.read(url)
        XCTAssertEqual(clip.size, CGSize(width: 32, height: 16))
        XCTAssertEqual(brightQuadrant(clip.frames[0]), 0)
    }

    func testARotatedClipReadsAsAPlayerShowsIt() throws {
        let turns: [(String, CGAffineTransform, CGSize)] = [
            ("a quarter turn clockwise", CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: 16, ty: 0), CGSize(width: 16, height: 32)),
            ("a half turn", CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: 32, ty: 16), CGSize(width: 32, height: 16)),
            ("a quarter turn counterclockwise", CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: 32), CGSize(width: 16, height: 32)),
            ("a mirror", CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: 32, ty: 0), CGSize(width: 32, height: 16)),
        ]
        for (name, transform, size) in turns {
            let url = try writeClip(3, transform: transform)
            defer { try? FileManager.default.removeItem(at: url) }
            let clip = try NFKMLXVideoFile.read(url)
            let reference = try shown(url)
            XCTAssertEqual(clip.frames.count, 3, name)
            XCTAssertEqual(clip.size, size, name)
            XCTAssertEqual(CGSize(width: reference.width, height: reference.height), size, name)
            XCTAssertEqual(brightQuadrant(clip.frames[0]), brightQuadrant(reference), name)
            XCTAssertEqual(brightQuadrant(clip.frames[2]), brightQuadrant(reference), "\(name), every frame")
            let levels = quadrants(clip.frames[0]).sorted()
            XCTAssertGreaterThan(levels[3] - levels[2], 150, "\(name) keeps the quadrant's edges on the pixel grid")
        }
    }

    // MARK: Length and rate

    func testAClipPastTheFrameLimitIsRefusedUnlessTruncating() throws {
        let url = try writeClip(6)
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertEqual(try NFKMLXVideoFile.read(url, frameLimit: 6).frames.count, 6)
        XCTAssertThrowsError(try NFKMLXVideoFile.read(url, frameLimit: 5)) { error in
            guard case NFKMLXError.unsupportedConfiguration(let detail) = error else {
                return XCTFail("a clip past the limit throws \(error)")
            }
            XCTAssertTrue(detail.contains("more than 5 frames"), detail)
        }
        XCTAssertEqual(try NFKMLXVideoFile.read(url, frameLimit: 4, truncating: true).frames.count, 4)
    }

    /// A `size` × `size` frame of one RGB color.
    private func solidFrame(_ rgb: (UInt8, UInt8, UInt8), size: Int = 64) -> CGImage {
        var bytes = [UInt8](repeating: 255, count: size * size * 4)
        for pixel in 0 ..< size * size {
            (bytes[pixel * 4], bytes[pixel * 4 + 1], bytes[pixel * 4 + 2]) = rgb
        }
        return CGImage(width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: size * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: CGDataProvider(data: Data(bytes) as CFData)!, decode: nil, shouldInterpolate: false,
                       intent: .defaultIntent)!
    }

    /// The RGB of a frame's center pixel, drawn into sRGB.
    private func centerColor(_ image: CGImage) -> [Int] {
        let (width, height) = (image.width, image.height)
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        let context = CGContext(data: &bytes, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        let offset = ((height / 2) * width + width / 2) * 4
        return (0 ..< 3).map { Int(bytes[offset + $0]) }
    }

    /// Frames whose gray level names their index: frame `i` is `20 + 30 · i`.
    private func countingFrames(_ count: Int) -> [CGImage] {
        (0 ..< count).map { index in
            let level = UInt8(20 + 30 * index)
            return solidFrame((level, level, level), size: 32)
        }
    }

    /// The index ``countingFrames(_:)`` gave a frame, from its gray level.
    private func frameIndex(_ image: CGImage) -> Int {
        Int(((Double(centerColor(image)[0]) - 20) / 30).rounded())
    }

    private func temporaryMovie() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).mov")
    }

    // MARK: Color

    func testSaturatedColorsSurviveAWriteAndReadBelowHighDefinition() throws {
        for color: (UInt8, UInt8, UInt8) in [(255, 0, 0), (30, 180, 159), (0, 0, 255)] {
            let url = temporaryMovie()
            defer { try? FileManager.default.removeItem(at: url) }
            try NFKMLXVideoFile.write([solidFrame(color), solidFrame(color)], framesPerSecond: 30, to: url)
            let read = centerColor(try NFKMLXVideoFile.read(url).frames[0])
            let expected = [Int(color.0), Int(color.1), Int(color.2)]
            for channel in 0 ..< 3 {
                XCTAssertLessThanOrEqual(abs(read[channel] - expected[channel]), 6,
                                         "\(expected) read back as \(read): the track's BT.709 tags hold the decode to the encode")
            }
        }
    }

    // MARK: Partial reads

    func testASubsetReadReturnsTheNamedFramesInOrderWithTheirTimes() throws {
        let url = temporaryMovie()
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXVideoFile.write(countingFrames(6), framesPerSecond: 10, to: url)
        let clip = try NFKMLXVideoFile.read(url, frames: [4, 1, 1])
        XCTAssertEqual(clip.frames.count, 3)
        XCTAssertEqual(clip.frames.map(frameIndex), [4, 1, 1], "frames 4, 1, 1 by their gray levels")
        assertTimes(clip.presentationTimes, [0.4, 0.1, 0.1], accuracy: 1e-3)
        XCTAssertEqual(clip.framesPerSecond, 10, accuracy: 1e-6)
        XCTAssertThrowsError(try NFKMLXVideoFile.read(url, frames: [2, 6]), "frame 6 is past the end")
    }

    func testATailReadReturnsTheLastFrames() throws {
        let url = temporaryMovie()
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXVideoFile.write(countingFrames(6), framesPerSecond: 10, to: url)
        let tail = try NFKMLXVideoFile.read(url, last: 2)
        XCTAssertEqual(tail.frames.map(frameIndex), [4, 5])
        XCTAssertEqual(try NFKMLXVideoFile.read(url, last: 9).frames.count, 6, "a shorter clip reads whole")
        XCTAssertEqual(try NFKMLXVideoFile.timing(of: url).frameCount, 6)
    }

    func testTheFrameVisitStopsWhenAsked() throws {
        let url = temporaryMovie()
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXVideoFile.write(countingFrames(6), framesPerSecond: 10, to: url)
        var visited = [Int]()
        try NFKMLXVideoFile.forEachFrame(of: url) { index, _, _ in
            visited.append(index)
            return index < 2
        }
        XCTAssertEqual(visited, [0, 1, 2])
    }

    // MARK: Variable frame rate

    func testAnUnevenlyTimedClipKeepsItsFrameTimes() throws {
        let url = temporaryMovie()
        defer { try? FileManager.default.removeItem(at: url) }
        let times = [0, 0.1, 0.15, 0.4, 0.45, 1.0]
        try NFKMLXVideoFile.write(countingFrames(6), presentationTimes: times, duration: 1.25, to: url)
        let clip = try NFKMLXVideoFile.read(url)
        XCTAssertTrue(clip.hasUnevenTiming)
        assertTimes(clip.presentationTimes, times, accuracy: 1e-3)
        XCTAssertEqual(clip.duration, 1.25, accuracy: 1e-3)

        let copy = temporaryMovie()
        defer { try? FileManager.default.removeItem(at: copy) }
        XCTAssertEqual(try NFKMLXVideoFile.write(clip.frames, timedAs: clip, to: copy), 1.25, accuracy: 1e-3)
        let rewritten = try NFKMLXVideoFile.read(copy)
        assertTimes(rewritten.presentationTimes, times, accuracy: 1e-3, "a per-frame rewrite keeps the source's times")
    }

    func testAnEvenlyTimedClipIsNotUneven() throws {
        let url = temporaryMovie()
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXVideoFile.write(countingFrames(4), framesPerSecond: 25, to: url)
        let clip = try NFKMLXVideoFile.read(url)
        XCTAssertFalse(clip.hasUnevenTiming)
        XCTAssertEqual(clip.duration, 4.0 / 25, accuracy: 1e-3)
    }

    func testTheMeanRateSpansTheDecodedFrames() {
        XCTAssertEqual(NFKMLXVideoFile.meanRate([0, 0.5, 1, 1.5]) ?? 0, 2, accuracy: 1e-9)
        XCTAssertEqual(NFKMLXVideoFile.meanRate([1.5, 0, 0.5, 1]) ?? 0, 2, accuracy: 1e-9, "decode order is not presentation order")
        XCTAssertNil(NFKMLXVideoFile.meanRate([0.25]))
        XCTAssertNil(NFKMLXVideoFile.meanRate([]))
    }
}

private func assertTimes(_ actual: [Double], _ expected: [Double], accuracy: Double, _ message: String = "",
                            file: StaticString = #filePath, line: UInt = #line) {
    XCTAssertEqual(actual.count, expected.count, message, file: file, line: line)
    for (a, e) in zip(actual, expected) {
        XCTAssertEqual(a, e, accuracy: accuracy, message, file: file, line: line)
    }
}
