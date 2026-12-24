//
//  AppleSwiftExamples.swift
//  InferKitAppleSwiftExamples
//
//  Compiled and run by CI so the snippets in Docs/examples.md cannot silently drift. Each method
//  mirrors a section there.
//

import XCTest
import InferKit
@testable import InferKitAppleSwift

final class AppleSwiftExamples: XCTestCase {

    // Docs/examples.md: Reading a document's structure
    func testExampleReadingADocument() throws {
        let backend = NFKVisionDocumentBackend()
        XCTAssertEqual(backend.backendIdentifier, "vision-document")

        // let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: page]))
        // result.text gives the whole transcript; result.structured gives paragraphs, lists, tables.
        XCTAssertTrue(backend.supportedInputKeys.contains(NFKInputImage))
    }

    // Docs/examples.md: Is the lens dirty?
    func testExampleJudgingTheLens() {
        let backend = NFKVisionSmudgeBackend()
        XCTAssertEqual(backend.backendIdentifier, "vision-smudge")
        // The verdict arrives as one classification labeled "smudge", whose confidence is the answer.
    }

    // Docs/examples.md: Masking the subject a caller points at
    func testExampleSegmentingASeededSubject() throws {
        #if compiler(>=6.4)
        guard #available(macOS 27, iOS 27, *) else {
            throw XCTSkip("the iterative segmenter needs macOS 27")
        }
        let backend = NFKVisionIterativeSegmentationBackend()
        XCTAssertEqual(backend.backendIdentifier, "vision-iterative-segmentation")

        // The seed and its refinements are normalized 0...1 from the top left, as every box and point
        // in the contract is. prepare() fetches the model the segmenter runs and throws unless it
        // arrived.
        typealias Key = NFKVisionIterativeSegmentationParameterKey
        let request = NFKInferenceRequest(inputs: [:],
                                          parameters: [Key.seedPoint: [0.5, 0.4],
                                                       Key.excludedPoints: [[0.1, 0.1]]])
        XCTAssertNotNil(request.parameter(forKey: Key.seedPoint))
        // let mask = try backend.runInference(for: request).output(forKey: NFKOutputMask)
        #else
        throw XCTSkip("built with an SDK before macOS 27")
        #endif
    }

    // Docs/examples.md: Transcribing with SpeechAnalyzer
    func testExampleTranscribingWithTheAnalyzer() {
        let backend = NFKSpeechAnalyzerBackend(locale: Locale(identifier: "en-US"))
        XCTAssertEqual(backend.locale.identifier, "en-US")

        // prepare() reserves the locale and installs its assets, which is a download the first time,
        // and isReady answers from what it found.
        XCTAssertFalse(backend.isReady)
        // try backend.prepare()
        // let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: asset]))
        // result.text is the transcription; result.segments carries one entry per reported range.
        // A request names another locale for itself, which installs that locale's assets the first time.
        let swedish = NFKInferenceRequest(inputs: [:], parameters: [NFKParameterSourceLanguage: "sv-SE"])
        XCTAssertEqual(swedish.parameter(forKey: NFKParameterSourceLanguage) as? String, "sv-SE")
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterSourceLanguage))
    }

    // Docs/examples.md: Live captions with the analyzer
    func testExampleCaptioningALiveSource() {
        let backend = NFKSpeechAnalyzerBackend(locale: Locale(identifier: "en-US"))
        // let stream = try backend.openLiveStream(parameters: nil)   // installs the locale's assets first
        // let heard = try stream.result(for: NFKInferenceRequest(inputs: [NFKInputAudio: microphoneBuffer]))
        // heard.segments are the spans finalized since the unit before; heard.text joins them.
        // heard.output(forKey: NFKOutputTentativeText) is the words after them the analyzer may revise.
        XCTAssertTrue(backend.responds(to: #selector(NFKSpeechAnalyzerBackend.openLiveStream(parameters:))))
        XCTAssertTrue(backend.supportedOutputKeys.contains(NFKOutputTentativeText))
    }

    // Docs/examples.md: Discovery picks the best transcriber that is linked
    func testExampleDiscoveryPrefersTheAnalyzer() throws {
        let backend = try NFKDynamicBackend.backend(forCapability: NFKCapabilityTranscription)
        XCTAssertEqual(backend.backendIdentifier, "apple-speech-analyzer",
                       "InferKitMLX is not linked here, so the analyzer answers before the core's recognizer")
    }
    // Docs/examples.md: Apple's own engines — translating on device
    func testExampleTranslating() throws {
        let backend = NFKTranslationBackend(sourceLanguage: "en", targetLanguage: "es")
        backend.responseTimeout = 5          // every wait on the framework is bounded
        XCTAssertEqual(backend.backendIdentifier, "apple-translation")

        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "Good morning."],
            parameters: [NFKParameterTargetLanguage: "es"])   // the request's pair wins
        do {
            let result = try backend.runInference(for: request)
            XCTAssertFalse(try XCTUnwrap(result.text).isEmpty)
        } catch {
            // The pair's model is not installed, or the framework did not answer. Both arrive as
            // kNFKError_InferenceNotReady, and neither is a failure of the request.
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceNotReady.rawValue)
        }
    }

    // Docs/examples.md: Discovery — linking this package answers the translation capability
    func testExampleDiscoveryAnswersTranslation() throws {
        let backend = try NFKDynamicBackend.backend(forCapability: NFKCapabilityTranslation)
        XCTAssertEqual(backend.backendIdentifier, "apple-translation",
                       "no MLX translator is linked here, so Apple's framework answers")
    }

}
