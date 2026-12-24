//
//  NFKMLXLanguageRequestTests.swift
//  InferKitMLXTests
//
//  What the language backends take from a request and what they refuse, one set of cases over every backend a
//  tiny random network can stand in for: the token limit, top-p, message content parts, an empty prompt, the
//  option names, and a constrained reply after a template that opens a reasoning chain. Runs where MLX has a
//  Metal library.
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

/// The optional token count of `NFKInferenceBackend`, sent as a message. The Swift 6.4 compiler crashes
/// generating the call through the protocol's optional requirement.
@objc private protocol NFKMLXRequestTestTokenCounting {
    @objc(tokenCountForRequest:error:)
    func tokenCount(for request: NFKInferenceRequest) throws -> NSNumber
}

final class NFKMLXLanguageRequestTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: The backends

    private func phi(_ tokenizer: NFKTokenizer) -> NFKMLXPhi4MMBackend {
        let vision = NFKMLXSigLIPConfiguration(hiddenSize: 32, layerCount: 1, headCount: 2, intermediateSize: 64,
                                               patchSize: 16, imageSize: 64)
        let model = NFKMLXPhi4MMModel(decoder: NFKMLXLanguage.makeNet(.tiny),
                                      imageNet: NFKMLXPhi4MMImageNet(vision, decoderHidden: 64),
                                      audioNet: NFKMLXPhi4MMAudioNet(.tiny), tokenizer: tokenizer)
        return NFKMLXPhi4MMBackend(model: model, identifier: "phi")
    }

    private func deepSeek(_ tokenizer: NFKTokenizer) throws -> NFKMLXDeepSeekBackend {
        let configuration = NFKMLXDeepSeekConfiguration(hiddenSize: 64, layerCount: 4, vocabularySize: 512,
                                                        headCount: 4, headDimensions: 16, ropeHeadDimensions: 4,
                                                        queryLoRARank: 16, outputLoRARank: 16, outputGroups: 2,
                                                        slidingWindow: 8, routedExpertCount: 8, activatedExpertCount: 2,
                                                        expertIntermediateSize: 32, hashLayerCount: 1)
        return NFKMLXDeepSeekBackend(net: try NFKMLXDeepSeek.makeNet(configuration), tokenizer: tokenizer,
                                     identifier: "deepseek")
    }

    private func backends() throws -> [(name: String, backend: NFKInferenceBackend)] {
        NFKMLXRandom.seed(71)
        let tokenizer = try NFKMLXBackendTestSupport.tokenizer()
        let net = NFKMLXLanguage.makeNet(.tiny)
        return [
            ("language", NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "language")),
            ("decoder", NFKMLXDecoderBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "decoder",
                                             chatTemplate: nil, stopTokens: [])),
            ("granite", NFKMLXGraniteBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "granite")),
            ("nemotron", NFKMLXNemotronBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "nemotron")),
            ("deepseek", try deepSeek(tokenizer)),
            ("phi", phi(tokenizer)),
        ]
    }

    private func prompt(_ text: String = "Hi", _ parameters: [String: Any] = [:]) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: [NFKInputPrompt: text], parameters: parameters)
    }

    private func messages(_ content: Any, _ parameters: [String: Any] = [:]) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": content]]], parameters: parameters)
    }

    private func tokenCount(_ backend: NFKInferenceBackend, _ request: NFKInferenceRequest) throws -> Int {
        XCTAssertTrue(backend.responds(to: NSSelectorFromString("tokenCountForRequest:error:")), "the backend counts tokens")
        return try unsafeBitCast(backend, to: NFKMLXRequestTestTokenCounting.self).tokenCount(for: request).intValue
    }

    // MARK: Values

    func testALimitBelowZeroAndATopPOutsideItsRangeAreRefusedByName() throws {
        try requireMLXRuntime()
        let refused: [(key: String, value: Any)] = [(NFKParameterMaxTokens, -1), (NFKParameterTopP, 0),
                                                    (NFKParameterTopP, -0.5), (NFKParameterTopP, 1.5)]
        for (name, backend) in try backends() {
            for (key, value) in refused {
                XCTAssertThrowsError(try backend.runInference(for: prompt("Hi", [key: value])), "\(name) \(key) \(value)") { error in
                    XCTAssertTrue(error.localizedDescription.contains(key), "\(name): \(error.localizedDescription)")
                }
            }
        }
    }

    func testALimitOfZeroAnswersWithNoToken() throws {
        try requireMLXRuntime()
        for (name, backend) in try backends() {
            let result = try backend.runInference(for: prompt("Hi", [NFKParameterMaxTokens: 0]))
            XCTAssertEqual(result.text, "", name)
            XCTAssertEqual((result.output(forKey: NFKOutputUsage) as? [String: Int])?[NFKUsageOutputTokens], 0, name)
        }
    }

    func testAPromptWithoutATokenIsRefused() throws {
        try requireMLXRuntime()
        for (name, backend) in try backends() {
            XCTAssertThrowsError(try backend.runInference(for: prompt("", [NFKParameterMaxTokens: 1])), name)
        }
    }

    // MARK: Message content

    func testTextPartsAreTheTurnsTextAndAnyOtherPartIsRefused() throws {
        try requireMLXRuntime()
        let parts: [[String: Any]] = [["type": "text", "text": "Hello"], ["type": "text", "text": "there"]]
        let mixed: [[String: Any]] = [["type": "text", "text": "Hello"], ["type": "image_url", "image_url": ["url": "x"]]]
        for (name, backend) in try backends() {
            XCTAssertEqual(try tokenCount(backend, messages(parts)), try tokenCount(backend, messages("Hello\nthere")), name)
            XCTAssertThrowsError(try backend.runInference(for: messages(mixed, [NFKParameterMaxTokens: 1])), name) { error in
                XCTAssertTrue(error.localizedDescription.contains("image_url"), "\(name): \(error.localizedDescription)")
            }
        }
    }

    func testFlatteningKeepsEveryMessageButItsTextParts() throws {
        let conversation: [[String: Any]] = [
            ["role": "system", "content": "s"],
            ["role": "user", "content": [["type": "text", "text": "a"], ["text": "b"]]],
            ["role": "assistant", "tool_calls": [["id": "c1"]]],
            ["role": "assistant", "content": NSNull()],
            ["role": "tool", "tool_call_id": "c1", "content": [["type": "text", "text": "cold"]]],
        ]
        let flattened = try NFKMLXMessageContent.flattened(conversation)
        XCTAssertEqual(flattened.count, 5)
        XCTAssertEqual(flattened[0]["content"] as? String, "s")
        XCTAssertEqual(flattened[1]["content"] as? String, "a\nb")
        XCTAssertEqual(flattened[1]["role"] as? String, "user")
        XCTAssertNil(flattened[2]["content"])
        XCTAssertTrue(flattened[3]["content"] is NSNull)
        XCTAssertEqual((flattened[4]["content"] as? [Any])?.count, 1, "a tool answer keeps its blocks")

        let refused: [Any] = [7, ["type": "text", "text": "a"], [["type": "text"]], [["type": "input_audio"]], ["a"]]
        for content in refused {
            XCTAssertThrowsError(try NFKMLXMessageContent.flattened([["role": "user", "content": content]]), "\(content)")
        }
    }

    // MARK: Options

    func testAnOptionNameABackendDoesNotKnowIsRefused() throws {
        try requireMLXRuntime()
        let toolFormat = NFKMLXGenerationParameterKey.toolCallFormat
        let reasoningFormat = NFKMLXGenerationParameterKey.reasoningFormat
        let refused: [String: [(key: String, value: Any)]] = [
            "language": [(toolFormat, "hermess"), (reasoningFormat, "thinking"), (NFKParameterOutputFormat, "yaml"),
                         (NFKParameterChoices, [String]())],
            "decoder": [(toolFormat, "hermess")],
            "deepseek": [(toolFormat, "hermess"), (reasoningFormat, "thinking")],
            "phi": [(toolFormat, "hermess")],
        ]
        for (name, backend) in try backends() {
            for (key, value) in refused[name] ?? [] {
                XCTAssertThrowsError(try backend.runInference(for: prompt("Hi", [key: value, NFKParameterMaxTokens: 1])),
                                     "\(name) \(key)")
            }
        }
    }

    func testABackendThatReadsThePromptCacheSwitchDeclaresIt() throws {
        try requireMLXRuntime()
        for (name, backend) in try backends() where ["language", "granite", "deepseek", "phi"].contains(name) {
            XCTAssertEqual(backend.supportedParameterKeys?.contains(NFKMLXGenerationParameterKey.reusesPromptCache), true, name)
        }
    }

    // MARK: Phi-4-multimodal

    func testPhiSamplesFromTheRequestsTopK() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(73)
        let backend = phi(try NFKMLXBackendTestSupport.tokenizer())
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterTopK))
        func reply(_ parameters: [String: Any]) throws -> String? {
            let fixed: [String: Any] = [NFKParameterMaxTokens: 6, NFKMLXGenerationParameterKey.reusesPromptCache: false]
            return try backend.runInference(for: prompt("Hi", parameters.merging(fixed) { $1 })).text
        }
        let greedy = try reply([NFKParameterTemperature: 0])
        for seed in 0 ..< 3 {
            XCTAssertEqual(try reply([NFKParameterTemperature: 50, NFKParameterTopK: 1, NFKParameterSeed: seed]), greedy,
                           "top-k 1 keeps the most probable token, seed \(seed)")
        }
    }

    // MARK: A constraint after an opened chain

    // The template ends by opening the chain, as a thinking release's does, and the constraint holds from the
    // first token, so the reply is the constrained text and no reasoning.
    func testAConstrainedReplyIsTheAnswerWhereTheTemplateOpensAChain() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(79)
        let backend = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny), tokenizer: try NFKMLXBackendTestSupport.tokenizer(),
                                            identifier: "thinking")
        let template = "{% for message in messages %}{{ message.content }}{% endfor %}<think>"
        func result(_ parameters: [String: Any]) throws -> NFKInferenceResult {
            let base: [String: Any] = [NFKMLXGenerationParameterKey.chatTemplate: template, NFKParameterMaxTokens: 1,
                                       NFKParameterTemperature: 0]
            return try backend.runInference(for: messages("Hi", base.merging(parameters) { $1 }))
        }
        let chosen = try result([NFKParameterChoices: ["a", "b"]])
        XCTAssertTrue(["a", "b"].contains(chosen.text ?? ""), String(describing: chosen.text))
        XCTAssertNil(chosen.output(forKey: NFKOutputReasoning))

        let object = try result([NFKParameterOutputFormat: "json-object"])
        XCTAssertFalse(object.text?.isEmpty ?? true)
        XCTAssertNil(object.output(forKey: NFKOutputReasoning))

        let free = try result([:])
        XCTAssertEqual(free.text, "", "an unconstrained reply still opens in the chain")
    }
}
