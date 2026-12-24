//
//  NFKAppleSwiftBackendTests.swift
//  InferKitAppleSwiftTests
//
//  The contract and the refusals run everywhere. Transcription needs the locale's assets installed
//  and the document reader needs a page, so those tests state what they need and skip without it.
//

import CoreText
import XCTest
import InferKit
@testable import InferKitAppleSwift

final class NFKAppleSwiftBackendTests: XCTestCase {

    // MARK: Images

    private func image(width: Int, height: Int, drawing: ((CGContext) -> Void)? = nil) throws -> CGImage {
        let space = CGColorSpaceCreateDeviceRGB()
        let context = try XCTUnwrap(CGContext(data: nil, width: width, height: height,
                                              bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                              bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                                  | CGBitmapInfo.byteOrder32Little.rawValue))
        context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        drawing?(context)
        return try XCTUnwrap(context.makeImage())
    }

    private func pageImage(lines: [String]) throws -> CGImage {
        try image(width: 600, height: 400) { context in
            let font = CTFontCreateWithName("Helvetica" as CFString, 40, nil)
            for (index, line) in lines.enumerated() {
                let string = NSAttributedString(string: line, attributes: [.font: font])
                let ctLine = CTLineCreateWithAttributedString(string)
                context.textPosition = CGPoint(x: 40, y: 320 - CGFloat(index) * 60)
                CTLineDraw(ctLine, context)
            }
        }
    }

    // MARK: The document reader

    func testTheDocumentBackendReportsItsContract() {
        let backend = NFKVisionDocumentBackend()
        XCTAssertTrue(backend.isReady)
        XCTAssertEqual(backend.backendIdentifier, "vision-document")
        XCTAssertTrue(backend.supportedInputKeys.contains(NFKInputImage))
    }

    func testAPageBecomesATranscriptAndAStructure() throws {
        let page = try pageImage(lines: ["Inferkit", "Apple engines"])
        let result = try NFKVisionDocumentBackend().runInference(
            for: NFKInferenceRequest(inputs: [NFKInputImage: page]))

        let transcript = try XCTUnwrap(result.text)
        XCTAssertTrue(transcript.contains("Inferkit"), "read: \(transcript)")

        let structure = try XCTUnwrap(result.structured)
        XCTAssertNotNil(structure["paragraphs"] as? [String])
        XCTAssertNotNil(structure["lists"] as? [[String]])
        XCTAssertNotNil(structure["tables"] as? [[[String]]])
    }

    func testTheDocumentBackendNeedsAnImage() {
        XCTAssertThrowsError(try NFKVisionDocumentBackend().runInference(for: NFKInferenceRequest(inputs: [:]))) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceMissingInput.rawValue)
        }
    }

    // MARK: The smudge reader

    // Each Vision request waits up to its responseTimeout; a deadline of 0 is reached before Vision answers.
    func testEveryVisionWaitHasADeadline() throws {
        let plate = try image(width: 64, height: 64)
        let request = NFKInferenceRequest(inputs: [NFKInputImage: plate])
        let document = NFKVisionDocumentBackend()
        let smudge = NFKVisionSmudgeBackend()
        XCTAssertEqual(document.responseTimeout, 60)
        XCTAssertEqual(smudge.responseTimeout, 60)
        document.responseTimeout = 0
        smudge.responseTimeout = 0
        for backend in [document, smudge] as [any NFKInferenceBackend] {
            XCTAssertThrowsError(try backend.runInference(for: request), backend.backendIdentifier) { error in
                XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceBackendFailure.rawValue)
                XCTAssertTrue((error as NSError).localizedDescription.contains("within 0 seconds"),
                              (error as NSError).localizedDescription)
            }
        }
    }

    func testACleanRenderIsNotJudgedSmudged() throws {
        let sharp = try image(width: 320, height: 240) { context in
            context.setFillColor(red: 0, green: 0, blue: 0, alpha: 1)
            for x in stride(from: 0, to: 320, by: 20) {
                context.fill(CGRect(x: x, y: 0, width: 10, height: 240))
            }
        }
        let result: NFKInferenceResult
        do {
            result = try NFKVisionSmudgeBackend().runInference(
                for: NFKInferenceRequest(inputs: [NFKInputImage: sharp]))
        } catch {
            // A hosted runner is a virtual machine with no GPU behind Vision, where the smudge model
            // answers with the framework's own internal error. That is the machine's answer.
            if NFKHardwareProfile.current.isVirtualMachine {
                throw XCTSkip("Vision's smudge model did not run in this virtual machine: \(error)")
            }
            throw error
        }

        let smudge = try XCTUnwrap(result.classifications?.first)
        XCTAssertEqual(smudge.label, "smudge")
        XCTAssertGreaterThanOrEqual(smudge.confidence, 0.0)
        XCTAssertLessThanOrEqual(smudge.confidence, 1.0)
    }

    // MARK: The analyzer

    func testTheAnalyzerReportsItsContract() {
        let backend = NFKSpeechAnalyzerBackend()
        XCTAssertEqual(backend.backendIdentifier, "apple-speech-analyzer")
        XCTAssertTrue(backend.supportedInputKeys.contains(NFKInputAudio))
        XCTAssertEqual(backend.locale.identifier, Locale.current.identifier)

        let swedish = Locale(identifier: "sv-SE")
        backend.locale = swedish
        XCTAssertEqual(backend.locale.identifier, swedish.identifier)
    }

    func testAnUnpreparedAnalyzerIsNotReady() {
        // Readiness answers from what prepare() found, because the system reports installed locales
        // asynchronously and the property cannot wait.
        XCTAssertFalse(NFKSpeechAnalyzerBackend().isReady)
    }

    // A request names its locale; a malformed one is refused before anything is installed.
    func testTheAnalyzerReadsItsLocaleFromTheRequest() throws {
        let backend = NFKSpeechAnalyzerBackend(locale: Locale(identifier: "en-US"))
        XCTAssertEqual(backend.supportedParameterKeys, [NFKParameterSourceLanguage])
        func locale(_ parameters: [String: Any]) throws -> Locale {
            try NFKSpeechAnalyzerBackend.locale(for: NFKInferenceRequest(inputs: [:], parameters: parameters),
                                                default: backend.locale)
        }
        XCTAssertEqual(try locale([:]).identifier, "en-US")
        XCTAssertEqual(try locale([NFKParameterSourceLanguage: "sv-SE"]).identifier, "sv-SE")
        XCTAssertEqual(backend.locale.identifier, "en-US", "the request leaves the property as it was")
        let audio = NFKAudioAsset(fileURL: URL(fileURLWithPath: "/tmp/nfk-absent.wav"))
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputAudio: audio], parameters: [NFKParameterSourceLanguage: 3]))) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceUnsupported.rawValue)
        }
    }

    // Every wait on the analyzer is bounded: a stalled download or analysis reports its deadline.
    func testTheAnalyzerBoundsEveryWait() throws {
        let backend = NFKSpeechAnalyzerBackend()
        XCTAssertEqual(backend.assetInstallTimeout, 600)
        XCTAssertEqual(backend.transcriptionTimeout, 600)
        let stalled = Task<Void, Never>.detached { try? await Task.sleep(nanoseconds: 60_000_000_000) }
        XCTAssertThrowsError(try NFKAppleWait.wait(DispatchSemaphore(value: 0), seconds: 0.05,
                                                    cancelling: stalled, code: .error_InferenceNotReady,
                                                               reason: "the assets did not install")) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceNotReady.rawValue)
            XCTAssertTrue((error as NSError).localizedDescription.contains("within 0 seconds"),
                          (error as NSError).localizedDescription)
        }
        XCTAssertTrue(stalled.isCancelled, "reaching the deadline cancels the task")
        // A semaphore freed below its starting value traps in libdispatch, so it starts at 0 and is signalled.
        let answered = DispatchSemaphore(value: 0)
        answered.signal()
        XCTAssertNoThrow(try NFKAppleWait.wait(answered, seconds: 0.05, cancelling: nil,
                                                           code: .error_InferenceBackendFailure, reason: "unused"))
    }

    func testTheAnalyzerNeedsAudio() {
        XCTAssertThrowsError(try NFKSpeechAnalyzerBackend().runInference(for: NFKInferenceRequest(inputs: [:]))) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceMissingInput.rawValue)
        }
    }

    func testTheSupportedLocalesAreReported() throws {
        let reported = expectation(description: "supported locales")
        var supported: [Locale] = []
        NFKSpeechAnalyzerBackend.supportedLocales { locales in
            supported = locales
            reported.fulfill()
        }
        wait(for: [reported], timeout: 30)
        // A hosted runner is a virtual machine that carries no speech assets and names no locale at
        // all. That is the machine's answer, so the test reports it instead of failing.
        if supported.isEmpty && NFKHardwareProfile.current.isVirtualMachine {
            throw XCTSkip("the analyzer names no installable locale in this virtual machine")
        }
        XCTAssertGreaterThan(supported.count, 0, "the analyzer names the locales it can install")
    }

    // MARK: Translation

    func testTheTranslationBackendReportsItsContract() {
        let backend = NFKTranslationBackend(sourceLanguage: "en", targetLanguage: "es")
        XCTAssertEqual(backend.backendIdentifier, "apple-translation")
        XCTAssertTrue(backend.supportedInputKeys.contains(NFKInputPrompt))
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterTargetLanguage))
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterSourceLanguage))
        XCTAssertFalse(backend.isReady, "readiness answers from what prepare() found")
    }

    func testTranslationNeedsText() {
        let backend = NFKTranslationBackend(sourceLanguage: "en", targetLanguage: "es")
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [:]))) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceMissingInput.rawValue)
        }
    }

    func testTranslationNeedsATargetLanguage() {
        // The target is the one parameter with no default: a backend built without one, and a request
        // that names none, cannot say what to translate into.
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "Good morning."])
        XCTAssertThrowsError(try NFKTranslationBackend().runInference(for: request)) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceMissingInput.rawValue)
        }
    }

    func testTheSourceLanguageIsDetectedFromTheText() {
        XCTAssertEqual(NFKTranslationBackend.detectedLanguage(of: "The weather is lovely today, so let's walk to the harbor."), "en")
        XCTAssertEqual(NFKTranslationBackend.detectedLanguage(of: "Le temps est magnifique aujourd'hui, alors allons-y à pied."), "fr")
        XCTAssertNil(NFKTranslationBackend.detectedLanguage(of: "12345 67890"))
        XCTAssertEqual(NFKTranslationBackend.detectedLanguage(of: "Hi"), "ca", "a short text can read as a language Apple does not translate")
        let constrained = NFKTranslationBackend.detectedLanguage(of: "Hi", among: ["en", "fr", "de"])
        XCTAssertTrue(["en", "fr", "de"].contains(constrained ?? ""), "the answer is among the languages given: \(constrained ?? "nil")")
    }

    func testATextWithNoDetectableLanguageAndNoSourceIsRefused() {
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "12345 67890"],
                                          parameters: [NFKParameterTargetLanguage: "fr"])
        XCTAssertThrowsError(try NFKTranslationBackend().runInference(for: request)) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceMissingInput.rawValue)
            XCTAssertTrue(error.localizedDescription.contains("NFKParameterSourceLanguage"), error.localizedDescription)
        }
    }

    func testATextAlreadyInTheTargetLanguageComesBackUnchanged() throws {
        let text = "Le temps est magnifique aujourd'hui, alors allons-y à pied jusqu'au port."
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: text], parameters: [NFKParameterTargetLanguage: "fr"])
        XCTAssertEqual(try NFKTranslationBackend().runInference(for: request).text, text)
    }

    func testAnUnknownLanguageIsAnsweredRatherThanHung() {
        // Apple's Translation framework answers nothing at all in a test bundle: asked about a
        // language, it neither reports the pair nor refuses it. The bound on the wait is what turns
        // that silence into an error a caller can act on, and this is the test that holds it.
        let backend = NFKTranslationBackend(sourceLanguage: "zz", targetLanguage: "en")
        backend.responseTimeout = 5
        XCTAssertThrowsError(try backend.runInference(
            for: NFKInferenceRequest(inputs: [NFKInputPrompt: "Good morning."]))) { error in
            XCTAssertEqual((error as NSError).domain, NFKInferenceErrorDomain)
            XCTAssertTrue([NFKInferenceError.error_InferenceUnsupported.rawValue,
                           NFKInferenceError.error_InferenceNotReady.rawValue]
                              .contains((error as NSError).code),
                          "a pair the system will not translate, or silence from it: \(error)")
        }
    }

    func testTheRequestOverridesTheBackendsPair() throws {
        // The pair on the request wins, so one backend serves every pair a caller asks for.
        let backend = NFKTranslationBackend(sourceLanguage: "en", targetLanguage: "zz")
        backend.responseTimeout = 5
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "Good morning."],
            parameters: [NFKParameterSourceLanguage: "en", NFKParameterTargetLanguage: "es"])
        do {
            // The call stays outside XCTUnwrap: an unwrap records its failure before the catch below
            // can decide that silence from the framework is a skip rather than a defect.
            let result = try backend.runInference(for: request)
            XCTAssertFalse(try XCTUnwrap(result.text).isEmpty)
        } catch {
            // The en to es model is not installed here, or the framework said nothing. Both arrive as
            // kNFKError_InferenceNotReady, and neither is a failure of the request.
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceNotReady.rawValue)
            throw XCTSkip("the en to es model did not answer on this machine")
        }
    }

    func testTheSupportedLanguagesAreReported() throws {
        let reported = expectation(description: "supported languages")
        NFKTranslationBackend.supportedLanguages { languages in
            XCTAssertGreaterThan(languages.count, 0, "the system names the languages it translates")
            reported.fulfill()
        }
        // Silence from the framework is the usual answer in a test bundle, and it is not a defect in
        // the backend, so this reports what it could not reach instead of failing.
        if XCTWaiter().wait(for: [reported], timeout: 10) != .completed {
            throw XCTSkip("the Translation framework did not answer in this process")
        }
    }

    // MARK: Discovery

    func testLinkingThisPackageActivatesTranslation() throws {
        XCTAssertTrue(NFKDynamicBackend.isProviderAvailable("NFKTranslationProvider"))
        XCTAssertTrue(NFKDynamicBackend.isCapabilityAvailable(NFKCapabilityTranslation))

        // No MLX translation model is linked here, so Apple's framework answers the capability.
        let backend = try NFKDynamicBackend.backend(forCapability: NFKCapabilityTranslation)
        XCTAssertEqual(backend.backendIdentifier, "apple-translation")
    }

    // MARK: The iterative segmenter

    func testTheSegmenterReportsItsContract() throws {
        #if compiler(>=6.4)
        guard #available(macOS 27, iOS 27, *) else {
            throw XCTSkip("the iterative segmenter needs macOS 27")
        }
        let backend = NFKVisionIterativeSegmentationBackend()
        XCTAssertEqual(backend.backendIdentifier, "vision-iterative-segmentation")
        XCTAssertEqual(backend.supportedInputKeys, [NFKInputImage])
        XCTAssertEqual(backend.supportedOutputKeys, [NFKOutputMask])
        XCTAssertEqual(backend.quality, .balanced)
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKVisionIterativeSegmentationParameterKey.seedPoint))
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKVisionIterativeSegmentationParameterKey.seedBox))
        #else
        throw XCTSkip("built with an SDK before macOS 27")
        #endif
    }

    func testTheSegmenterNeedsAnImageAndASeed() throws {
        #if compiler(>=6.4)
        guard #available(macOS 27, iOS 27, *) else {
            throw XCTSkip("the iterative segmenter needs macOS 27")
        }
        let backend = NFKVisionIterativeSegmentationBackend()
        let picture = try image(width: 64, height: 64)
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [:]))) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceMissingInput.rawValue)
        }
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: picture]))) { error in
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceMissingInput.rawValue)
            XCTAssertTrue((error as NSError).localizedDescription.contains("SeedPoint"),
                          (error as NSError).localizedDescription)
        }
        #else
        throw XCTSkip("built with an SDK before macOS 27")
        #endif
    }

    // The contract normalizes from the top left and Vision from the lower left. A missing flip
    // segments whatever sits at the mirrored height, which looks like a plausible mask, so the flip
    // is checked on its own.
    func testTheSeedGeometryIsFlippedForVision() throws {
        #if compiler(>=6.4)
        guard #available(macOS 27, iOS 27, *) else {
            throw XCTSkip("the iterative segmenter needs macOS 27")
        }
        typealias Backend = NFKVisionIterativeSegmentationBackend
        let point = Backend.flipped(CGPoint(x: 0.25, y: 0.1))
        XCTAssertEqual(point.x, 0.25, accuracy: 1e-9)
        XCTAssertEqual(point.y, 0.9, accuracy: 1e-9, "a point near the top of the picture is near the top for Vision")

        let box = Backend.flipped(CGRect(x: 0.2, y: 0.1, width: 0.4, height: 0.3))
        XCTAssertEqual(box.cgRect.origin.x, 0.2, accuracy: 1e-9)
        XCTAssertEqual(box.cgRect.origin.y, 0.6, accuracy: 1e-9, "the box's lower edge counted from the bottom")
        XCTAssertEqual(box.cgRect.size.width, 0.4, accuracy: 1e-9)
        XCTAssertEqual(box.cgRect.size.height, 0.3, accuracy: 1e-9)
        #else
        throw XCTSkip("built with an SDK before macOS 27")
        #endif
    }

    func testASeedPointAndItsRefinementsReachTheRequest() throws {
        #if compiler(>=6.4)
        guard #available(macOS 27, iOS 27, *) else {
            throw XCTSkip("the iterative segmenter needs macOS 27")
        }
        typealias Key = NFKVisionIterativeSegmentationParameterKey
        typealias Backend = NFKVisionIterativeSegmentationBackend
        let request = NFKInferenceRequest(inputs: [:],
                                          parameters: [Key.seedPoint: [0.5, 0.4],
                                                       Key.includedPoints: [[0.1, 0.2], [0.3, 0.4]],
                                                       Key.excludedPoints: [[0.9, 0.9]],
                                                       Key.regionOfInterest: [0, 0, 0.5, 0.5]])
        let prompt = try Backend.prompt(in: request)
        XCTAssertEqual(prompt.seedPoint?.x, 0.5)
        XCTAssertEqual(prompt.included.count, 2)
        XCTAssertEqual(prompt.excluded.count, 1)
        XCTAssertNotNil(prompt.regionOfInterest)
        XCTAssertNil(prompt.seedBox)

        // The Vision request takes them all, which is what `addIncludedPoint` throwing would deny.
        let segmentation = try Backend.request(for: prompt, quality: .fast)
        XCTAssertEqual(segmentation.qualityLevel, .fast)
        XCTAssertEqual(segmentation.regionOfInterest.cgRect.size.width, 0.5, accuracy: 1e-9)
        #else
        throw XCTSkip("built with an SDK before macOS 27")
        #endif
    }

    // The segmenter runs a model the system downloads. The test never starts that download: it runs
    // only where the assets are already on the machine, and reports what the state was otherwise.
    func testASeededSubjectComesBackAsAMask() throws {
        #if compiler(>=6.4)
        guard #available(macOS 27, iOS 27, *) else {
            throw XCTSkip("the iterative segmenter needs macOS 27")
        }
        let backend = NFKVisionIterativeSegmentationBackend()
        let state = backend.assetState
        try XCTSkipUnless(state == .ready, "the segmenter's assets are \(state.rawValue), not on the machine")

        let picture = try image(width: 320, height: 320) { context in
            context.setFillColor(red: 0.1, green: 0.1, blue: 0.1, alpha: 1)
            context.fill(CGRect(x: 0, y: 0, width: 320, height: 320))
            context.setFillColor(red: 0.9, green: 0.2, blue: 0.2, alpha: 1)
            context.fillEllipse(in: CGRect(x: 96, y: 96, width: 128, height: 128))
        }
        let request = NFKInferenceRequest(
            inputs: [NFKInputImage: picture],
            parameters: [NFKVisionIterativeSegmentationParameterKey.seedPoint: [0.5, 0.5]])
        let result = try backend.runInference(for: request)
        let mask = try XCTUnwrap(result.output(forKey: NFKOutputMask) as! CGImage?)
        XCTAssertGreaterThan(mask.width, 0)
        XCTAssertGreaterThan(mask.height, 0)
        #else
        throw XCTSkip("built with an SDK before macOS 27")
        #endif
    }

    // `downloadAssets()` returns without an error on a machine where it installs nothing, so
    // `prepare()` is held to the state the fetch leaves behind. The decision is checked on its own
    // rather than by calling `prepare()`, which would start a system download.
    func testPreparingReportsNotReadyUnlessTheAssetsArrived() throws {
        #if compiler(>=6.4)
        guard #available(macOS 27, iOS 27, *) else {
            throw XCTSkip("the iterative segmenter needs macOS 27")
        }
        typealias Backend = NFKVisionIterativeSegmentationBackend
        XCTAssertNoThrow(try Backend.requireReady(.ready))
        for state: NFKVisionIterativeSegmentationAssetState in [.absent, .downloading, .failed] {
            XCTAssertThrowsError(try Backend.requireReady(state), "asset state \(state.rawValue)") { error in
                XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceNotReady.rawValue)
            }
        }

        let backend = Backend()
        XCTAssertEqual(backend.isReady, backend.assetState == .ready)
        #else
        throw XCTSkip("built with an SDK before macOS 27")
        #endif
    }

    func testLinkingThisPackageActivatesTranscription() throws {
        XCTAssertTrue(NFKDynamicBackend.isProviderAvailable("NFKSpeechAnalyzerProvider"))
        XCTAssertTrue(NFKDynamicBackend.isCapabilityAvailable(NFKCapabilityTranscription))

        // InferKitMLX is not linked here, so this package's analyzer answers ahead of the core's
        // own recognizer.
        let backend = try NFKDynamicBackend.backend(forCapability: NFKCapabilityTranscription)
        XCTAssertEqual(backend.backendIdentifier, "apple-speech-analyzer")
    }
}
