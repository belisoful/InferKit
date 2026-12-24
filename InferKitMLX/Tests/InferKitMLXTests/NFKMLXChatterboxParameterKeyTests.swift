//
//  NFKMLXChatterboxParameterKeyTests.swift
//  InferKitMLXTests
//
//  The Chatterbox options a request sets: the exaggeration key replaces the voice's for that request
//  only, the core sampling keys reach T3's options, and the speech backend hands its closure the request
//  and declares the keys the closure reads.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXChatterboxParameterKeyTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func voice(exaggeration: Float) -> NFKMLXChatterboxConditionals {
        NFKMLXChatterboxConditionals(
            t3: NFKMLXT3Condition(speakerEmbedding: MLXArray.zeros([4]), promptTokens: [1, 2, 3],
                                  exaggeration: exaggeration),
            s3gen: NFKMLXS3GenPrompt(tokens: [4, 5], mel: MLXArray.zeros([2, 3]), xVector: MLXArray.zeros([4])))
    }

    func testTheExaggerationKeyReplacesTheVoicesForTheRequest() throws {
        try requireMLXRuntime()
        let base = voice(exaggeration: 0.5)
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                          parameters: [NFKMLXChatterboxParameterKey.exaggeration: 0.9])
        let adjusted = NFKMLXChatterbox.conditionals(base, for: request)
        XCTAssertEqual(adjusted.t3.exaggeration, 0.9, accuracy: 1e-6)
        XCTAssertEqual(adjusted.t3.promptTokens, [1, 2, 3])
        XCTAssertEqual(base.t3.exaggeration, 0.5, "the backend's voice keeps its own value")

        let plain = NFKMLXChatterbox.conditionals(base, for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"]))
        XCTAssertEqual(plain.t3.exaggeration, 0.5)
    }

    func testTheLanguageKeyTagsTheTextOfAMultilingualBuild() throws {
        func request(_ language: Any?) -> NFKInferenceRequest {
            NFKInferenceRequest(inputs: [NFKInputPrompt: "bonjour"],
                                parameters: language.map { [NFKMLXChatterboxParameterKey.language: $0] } ?? [:])
        }
        XCTAssertEqual(try NFKMLXChatterbox.language(for: request("FR"), multilingual: true), "fr")
        XCTAssertEqual(try NFKMLXChatterbox.language(for: request(nil), multilingual: true), "en",
                       "the multilingual model reads a tag on every text")
        XCTAssertThrowsError(try NFKMLXChatterbox.language(for: request("xx"), multilingual: true))
        XCTAssertThrowsError(try NFKMLXChatterbox.language(for: request(7), multilingual: true))

        XCTAssertNil(try NFKMLXChatterbox.language(for: request(nil), multilingual: false),
                     "the English release reads its text untagged")
        XCTAssertNil(try NFKMLXChatterbox.language(for: request("en"), multilingual: false))
        XCTAssertThrowsError(try NFKMLXChatterbox.language(for: request("fr"), multilingual: false)) { error in
            XCTAssertTrue("\(error)".contains("multilingual"), "\(error)")
        }

        let key = NFKMLXChatterboxParameterKey.language
        XCTAssertTrue(NFKMLXChatterbox.requestParameterKeys(multilingual: true).contains(key))
        XCTAssertEqual(NFKMLXChatterbox.requestParameterKeys(multilingual: false), NFKMLXChatterbox.requestParameterKeys)
    }

    /// The tag a request's language selects opens the multilingual text, after the start token.
    func testALanguageTagOpensTheMultilingualText() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("chatterbox-text-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let vocabulary = ["[STOP]": 0, "[UNK]": 1, "[SPACE]": 2, "a": 3, "b": 4, "[fr]": 5, "[en]": 6, "[START]": 7]
        let added = ["[STOP]", "[UNK]", "[SPACE]", "[fr]", "[en]", "[START]"].map { ["content": $0, "id": vocabulary[$0] ?? 1] }
        let root: [String: Any] = ["model": ["vocab": vocabulary, "merges": [String](), "unk_token": "[UNK]"],
                                   "added_tokens": added]
        let url = directory.appendingPathComponent("grapheme_mtl_merged_expanded_v1.json")
        try JSONSerialization.data(withJSONObject: root).write(to: url)
        let tokenizer = try NFKMLXChatterboxTextTokenizer(url: url)

        let french = try NFKMLXChatterbox.language(
            for: NFKInferenceRequest(inputs: [NFKInputPrompt: "AB a"], parameters: [NFKMLXChatterboxParameterKey.language: "fr"]),
            multilingual: true)
        XCTAssertEqual(tokenizer.encodeForSynthesis("AB a", language: french), [7, 5, 3, 4, 2, 3, 0],
                       "start, [fr], the lowercased text, stop")
        XCTAssertEqual(tokenizer.encodeForSynthesis("ab a"), [7, 3, 4, 2, 3, 0], "the English path carries no tag")
    }

    func testTheCoreSamplingKeysReachT3() {
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                          parameters: [NFKParameterTemperature: 0, NFKParameterGuidanceScale: 0.3,
                                                       NFKParameterSeed: 7])
        let options = NFKMLXChatterbox.samplingOptions(for: request)
        XCTAssertEqual(options.temperature, 0)
        XCTAssertEqual(options.guidance, 0.3, accuracy: 1e-6)
        XCTAssertEqual(options.seed, 7)

        let defaults = NFKMLXChatterbox.samplingOptions(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"]))
        let reference = NFKMLXT3SamplingOptions()
        XCTAssertEqual(defaults.temperature, reference.temperature)
        XCTAssertEqual(defaults.guidance, reference.guidance)
        XCTAssertEqual(defaults.seed, reference.seed)
    }

    // With a head of zeros every speech token scores alike, so greedy sampling draws token 0 at each step.
    func testT3ReportsWhetherItReachedItsTokenLimit() throws {
        try requireMLXRuntime()
        func run(stopToken: Int, limit: Int, shouldContinue: () -> Bool = { true }) -> (codes: [Int], reachedLimit: Bool) {
            var configuration = NFKMLXT3Configuration.tiny
            configuration.stopSpeechToken = stopToken
            let net = NFKMLXT3Net(configuration)
            let head = MLXArray.zeros([configuration.speechVocabulary, configuration.hiddenSize])
            net.update(parameters: ModuleParameters.unflattened([("speech_head.weight", head)]))
            let condition = NFKMLXT3Condition(speakerEmbedding: MLXArray.zeros([configuration.speakerEmbeddingSize]),
                                              promptTokens: [1, 2, 3])
            var options = NFKMLXT3SamplingOptions()
            options.temperature = 0
            options.maximumTokens = limit
            return net.speechCodes(condition: condition, textTokens: [255, 3, 4, 0], options: options,
                                   shouldContinue: shouldContinue)
        }
        let cut = run(stopToken: 6562, limit: 3)
        XCTAssertEqual(cut.codes, [0, 0, 0])
        XCTAssertTrue(cut.reachedLimit)

        let ended = run(stopToken: 0, limit: 3)
        XCTAssertEqual(ended.codes, [])
        XCTAssertFalse(ended.reachedLimit)
        XCTAssertFalse(run(stopToken: 0, limit: 1).reachedLimit, "a stop token on the last step ends the speech")

        XCTAssertFalse(run(stopToken: 6562, limit: 3, shouldContinue: { false }).reachedLimit,
                       "a caller that stops the run has not reached the limit")
    }

    func testTheSpeechBackendHandsItsClosureTheRequest() throws {
        try requireMLXRuntime()
        let key = NFKMLXChatterboxParameterKey.exaggeration
        let backend = NFKMLXSpeechBackend(identifier: "request-speech",
                                          configuration: NFKMLXSpeechConfiguration(sampleRate: 1000),
                                          parameterKeys: [key]) { _, sampleRate, request in
            let tenths = (request.parameter(forKey: key) as? NSNumber)?.intValue ?? 1
            return MLXArray.zeros([sampleRate * tenths / 10])
        }
        XCTAssertEqual(backend.supportedParameterKeys, [key, NFKParameterSampleRate])
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                                                       parameters: [key: 3]))
        let audio = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        let url = try XCTUnwrap(audio.fileURL)
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertEqual(audio.durationSeconds, 0.3, accuracy: 1e-6)
    }

    func testAPlainSpeechBackendDeclaresOnlyTheSampleRate() throws {
        let backend = NFKMLXSpeechBackend(identifier: "plain-speech") { _, sampleRate in MLXArray.zeros([sampleRate]) }
        XCTAssertEqual(backend.supportedParameterKeys, [NFKParameterSampleRate])
        XCTAssertEqual(backend.supportedInputKeys, [NFKInputPrompt, NFKInputMessages])
    }

    func testTheSpeechBackendDeclaresTheInputsItsClosureReads() {
        let backend = NFKMLXSpeechBackend(identifier: "cloning-speech", parameterKeys: [],
                                          inputKeys: [NFKInputVoiceReference]) { _, sampleRate, _ in
            MLXArray.zeros([sampleRate])
        }
        XCTAssertEqual(backend.supportedInputKeys, [NFKInputPrompt, NFKInputMessages, NFKInputVoiceReference])
    }

    func testTheReferenceClipIsReadFromAnAssetOrItsData() throws {
        let clip = Data("RIFF-clip".utf8)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("clip-\(UUID().uuidString).wav")
        try clip.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let asset = NFKAudioAsset(fileURL: url, durationSeconds: 1, sampleRate: 16000, channelCount: 1)
        func request(_ value: Any?) -> NFKInferenceRequest {
            var inputs: [String: Any] = [NFKInputPrompt: "hello"]
            inputs[NFKInputVoiceReference] = value
            return NFKInferenceRequest(inputs: inputs)
        }
        XCTAssertEqual(try NFKMLXChatterbox.referenceClip(of: request(asset)), clip)
        XCTAssertEqual(try NFKMLXChatterbox.referenceClip(of: request(clip)), clip)
        XCTAssertNil(try NFKMLXChatterbox.referenceClip(of: request(nil)))
        XCTAssertThrowsError(try NFKMLXChatterbox.referenceClip(of: request("clip.wav")))
    }
}
