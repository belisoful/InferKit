//
//  NFKMLXKokoroChunkingTests.swift
//  InferKitMLXTests
//
//  How Kokoro speaks a phoneme string longer than its position table: the reference `KModel` refuses
//  past 510 phonemes, and its `KPipeline.waterfall_last` cuts after a sentence mark, then a clause mark,
//  then a phrase mark, keeping a closing bracket or quote with the mark.
//

import InferKit
import MLX
import XCTest
@testable import InferKitMLX

final class NFKMLXKokoroChunkingTests: XCTestCase {

    func testTheReleaseReadsFiveHundredTenPhonemes() {
        XCTAssertEqual(NFKMLXKokoro.phonemeLimit(positions: NFKMLXKokoroConfiguration.v1.maxPositions), 510)
    }

    func testAStringWithinTheLimitIsOnePiece() {
        XCTAssertEqual(NFKMLXKokoro.phonemeChunks(" hˈɛlO wˈɜɹld. ", limit: 510), ["hˈɛlO wˈɜɹld."])
    }

    func testTheCutPrefersASentenceThenAClauseThenAPhrase() {
        XCTAssertEqual(NFKMLXKokoro.phonemeChunks("ab cd. ef gh ij kl mn op qr", limit: 20),
                       ["ab cd.", "ef gh ij kl mn op qr"])
        XCTAssertEqual(NFKMLXKokoro.phonemeChunks("a; b, c d e f g h i j k l", limit: 12),
                       ["a;", "b,", "c d e f g h", "i j k l"])
    }

    func testAClosingQuoteStaysWithItsMark() {
        XCTAssertEqual(NFKMLXKokoro.phonemeChunks("ab.” cd ef gh", limit: 8), ["ab.”", "cd ef gh"])
    }

    func testAStringWithoutSpacesIsCutAtTheLimit() {
        XCTAssertEqual(NFKMLXKokoro.phonemeChunks("abcdefghij", limit: 4), ["abcd", "efgh", "ij"])
    }

    func testEveryPieceOfALongStringFitsAndTheyRejoinIntoIt() {
        let sentence = "ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˈOvəɹ ðə lˈAzi dˈɔɡ, ænd ðˈɛn ɪt slˈips"
        let text = (0 ..< 20).map { _ in sentence }.joined(separator: ". ") + "."
        XCTAssertGreaterThan(text.unicodeScalars.count, 1000)
        let pieces = NFKMLXKokoro.phonemeChunks(text, limit: 510)
        XCTAssertGreaterThan(pieces.count, 2)
        for piece in pieces {
            XCTAssertLessThanOrEqual(piece.unicodeScalars.count, 510)
            XCTAssertTrue(piece.hasSuffix("."), "each piece ends a sentence: \(piece.suffix(12))")
        }
        XCTAssertEqual(pieces.joined(separator: " "), text)
    }

    // MARK: Symbols outside the vocabulary

    private static let vocabulary = ["a": 1, "b": 2, " ": 3]

    /// A backend over ``vocabulary`` whose speech is as many samples as the text has scalars.
    private func backend() -> NFKMLXSpeechBackend {
        NFKMLXKokoro.speechBackend(vocab: Self.vocabulary, limit: 510) { phonemes, _, _ in
            MLXArray.zeros([phonemes.unicodeScalars.count])
        }
    }

    private func speak(_ text: String) throws -> NFKInferenceResult {
        let result = try backend().runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: text]))
        let url = try XCTUnwrap((result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)?.fileURL)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return result
    }

    func testTextWithoutAPhonemeIsRefused() {
        for text in ["xyz", "7", " 7 "] {
            let request = NFKInferenceRequest(inputs: [NFKInputPrompt: text])
            XCTAssertThrowsError(try backend().runInference(for: request), text) { error in
                XCTAssertTrue(error.localizedDescription.contains("no symbol of the text is a phoneme"), error.localizedDescription)
            }
        }
    }

    func testTheResultNamesEachDroppedSymbolOnceInOrder() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let dropped = try speak("za yb zy").output(forKey: NFKMLXKokoroOutputKey.droppedSymbols)
        XCTAssertEqual(dropped as? [String], ["z", "y"])
        XCTAssertTrue(backend().supportedOutputKeys.contains(NFKMLXKokoroOutputKey.droppedSymbols))
    }

    func testTextOfPhonemesNamesNoDroppedSymbols() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        XCTAssertNil(try speak("ab ba").output(forKey: NFKMLXKokoroOutputKey.droppedSymbols))
    }

    func testTheDroppedSymbolsOfALongTextAreThoseOfEveryPiece() throws {
        XCTAssertEqual(try NFKMLXKokoro.droppedSymbols(in: "ab xa ab yx", vocab: Self.vocabulary, limit: 5), ["x", "y"])
    }
}
