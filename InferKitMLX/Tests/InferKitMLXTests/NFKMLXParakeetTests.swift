//
//  NFKMLXParakeetTests.swift
//  InferKitMLXTests
//
//  Parakeet's token texts and its backend on short clips, over small random weights. The released model is
//  measured in NFKMLXReferenceParityTests.
//

import XCTest
import InferKit
import MLX
import MLXRandom
@testable import InferKitMLX

final class NFKMLXParakeetTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private static let vocabulary = NFKMLXParakeetVocabulary(
        text: ["<unk>", "\u{2581}the", "\u{2581}c", "at", "\u{2581}", "s", ".", "\u{2581}on", "a", "b", "c", "d"]
            .map { $0 + "\t0" }.joined(separator: "\n"))

    func testTheTokensTextsJoinIntoTheTranscript() {
        let vocabulary = Self.vocabulary
        XCTAssertEqual(vocabulary.texts(for: [1, 2, 3, 5, 7, 6]), ["the", " c", "at", "s", " on", "."])
        for ids in [[1, 2, 3], [3, 1], [4, 4, 1], [99, 1, 2], [], [99], [4]] {
            XCTAssertEqual(vocabulary.texts(for: ids).joined(), vocabulary.text(for: ids), "\(ids)")
            XCTAssertEqual(vocabulary.texts(for: ids).count, ids.count, "\(ids)")
        }
    }

    func testTheBackendsSegmentsJoinIntoItsText() throws {
        try requireMLXRuntime()
        MLXRandom.seed(5)
        let net = NFKMLXParakeetNet(.tiny)
        net.train(false)
        let backend = NFKMLXParakeetBackend(net: net, vocabulary: Self.vocabulary, identifier: "parakeet-test")
        let clip = NFKMLXWaveFile.data(samples: (0 ..< 16000).map { 0.3 * sinf(Float($0) * 0.05) }, sampleRate: 16000)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: clip]))
        let segments = try XCTUnwrap(result.segments)
        XCTAssertEqual(segments.map { $0.label ?? "" }.joined(), result.text)
        for (earlier, later) in zip(segments, segments.dropFirst()) {
            XCTAssertLessThanOrEqual(earlier.startSeconds, later.startSeconds)
        }
    }

    func testAClipShorterThanOneFrameIsRefusedByLength() throws {
        try requireMLXRuntime()
        let backend = NFKMLXParakeet.backend(configuration: .tiny)
        func run(_ samples: Int) throws -> NFKInferenceResult {
            let clip = NFKMLXWaveFile.data(samples: [Float](repeating: 0.1, count: samples), sampleRate: 16000)
            return try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: clip]))
        }
        XCTAssertThrowsError(try run(159)) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceUnsupported.rawValue)
            XCTAssertTrue(error.localizedDescription.contains("at least 160 "), error.localizedDescription)
        }
        XCTAssertNotNil(try run(160).text)
    }
}
