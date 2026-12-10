//
//  NFKMLXAudioSTFTTests.swift
//  InferKitMLXTests
//
//  The shared complex STFT on clips shorter than its padding. The transforms evaluate MLX arrays, so the
//  tests skip without a Metal library for MLX (see Tools/mlx-metallib.sh).
//

import XCTest
import MLX
@testable import InferKitMLX

final class NFKMLXAudioSTFTTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private static func signal(_ count: Int) -> [Float] {
        (0 ..< count).map { 0.5 * sinf(Float($0) * 0.9) + 0.1 }
    }

    private static func array(_ samples: [Float]) -> MLXArray {
        MLXArray(samples, [1, samples.count])
    }

    private static func worst(_ a: MLXArray, _ b: MLXArray) -> Float {
        guard a.shape == b.shape else { return .infinity }
        return abs(a - b).max().item(Float.self)
    }

    // `torch.stft` refuses a clip no longer than its reflection padding. A clip of 0 through nFFT / 2
    // samples transforms as the clip extended with zeros to nFFT / 2 + 1 samples, the shortest the
    // reflection is defined for.
    func testAClipShorterThanTheReflectionTransformsAsTheClipFollowedBySilence() throws {
        try requireMLXRuntime()
        let stft = NFKMLXComplexSTFT(nFFT: 16, hop: 4)
        XCTAssertEqual(stft.minimumLength, 9)
        for count in [0, 1, 5, 8] {
            let clip = Self.signal(count)
            let extended = clip + [Float](repeating: 0, count: 9 - count)
            let short = stft.transformComplex(Self.array(clip))
            let whole = stft.transformComplex(Self.array(extended))
            XCTAssertEqual(short.real.shape, [1, 9, 3], "\(count) samples")
            XCTAssertLessThan(Self.worst(short.real, whole.real), 1e-6, "\(count) samples, real")
            XCTAssertLessThan(Self.worst(short.imaginary, whole.imaginary), 1e-6, "\(count) samples, imaginary")
            let polar = stft.transform(Self.array(clip))
            XCTAssertLessThan(Self.worst(polar.magnitude, stft.transform(Self.array(extended)).magnitude), 1e-6)
            XCTAssertFalse(polar.phase.asArray(Float.self).contains { !$0.isFinite })
        }
    }

    // The inverse at the clip's length returns the clip's own samples, not the zeros it was extended with.
    func testTheInverseReturnsAShortClipsOwnSamples() throws {
        try requireMLXRuntime()
        let stft = NFKMLXComplexSTFT(nFFT: 16, hop: 4)
        for count in [1, 5, 8] {
            let clip = Self.signal(count)
            let (real, imaginary) = stft.transformComplex(Self.array(clip))
            let back = stft.inverseComplex(real: real, imaginary: imaginary, length: count)
            XCTAssertEqual(back.shape, [1, count])
            XCTAssertLessThan(Self.worst(back, Self.array(clip)), 1e-5, "\(count) samples")
        }
    }

    // A clip at or past the shortest length is transformed as before.
    func testAClipAtTheShortestLengthIsNotExtended() throws {
        try requireMLXRuntime()
        let stft = NFKMLXComplexSTFT(nFFT: 16, hop: 4)
        let clip = Self.signal(9)
        // Reflection of 8 on each side of 9 samples: indices 8…1, 0…8, 7…0.
        let reflected = (1 ... 8).reversed().map { clip[$0] } + clip + (0 ... 7).reversed().map { clip[$0] }
        let unpadded = NFKMLXComplexSTFT(nFFT: 16, hop: 4, centered: false)
        let expected = unpadded.transformComplex(Self.array(reflected))
        let actual = stft.transformComplex(Self.array(clip))
        XCTAssertLessThan(Self.worst(actual.real, expected.real), 1e-6)
        XCTAssertLessThan(Self.worst(actual.imaginary, expected.imaginary), 1e-6)
    }

    // Without centering a frame needs a whole window, and with zero padding an empty clip still frames.
    func testTheUncenteredAndZeroPaddedTransformsFrameAShortClip() throws {
        try requireMLXRuntime()
        let uncentered = NFKMLXComplexSTFT(nFFT: 16, hop: 4, centered: false)
        XCTAssertEqual(uncentered.minimumLength, 16)
        let clip = Self.signal(13)
        let short = uncentered.transformComplex(Self.array(clip))
        let whole = uncentered.transformComplex(Self.array(clip + [0, 0, 0]))
        XCTAssertEqual(short.real.shape, [1, 9, 1])
        XCTAssertLessThan(Self.worst(short.real, whole.real), 1e-6)

        let zeroPadded = NFKMLXComplexSTFT(nFFT: 16, hop: 4, zeroPadded: true)
        let empty = zeroPadded.transform(Self.array([]))
        XCTAssertEqual(empty.magnitude.shape, [1, 9, 1])
        XCTAssertEqual(empty.magnitude.max().item(Float.self), 0)
    }
}
