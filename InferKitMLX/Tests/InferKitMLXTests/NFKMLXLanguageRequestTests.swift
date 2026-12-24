//
//  NFKMLXLanguageRequestTests.swift
//  InferKitMLXTests
//
//  What the language backends take from a request and what they refuse, one set of cases over every backend a
//  tiny random network can stand in for: the token limit, top-p, message content parts, an empty prompt, the
//  option names, the stop sequences, the repetition penalty, and a constrained reply after a template that opens
//  a reasoning chain. Runs where MLX has a Metal library.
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

    private func backends(_ vocabulary: NFKTokenizer? = nil) throws -> [(name: String, backend: NFKInferenceBackend)] {
        NFKMLXRandom.seed(71)
        let tokenizer = try vocabulary ?? NFKMLXBackendTestSupport.tokenizer()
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

    // MARK: Stop sequences

    func testAStopSequenceEndsTheReplyBeforeItsFirstMatch() throws {
        try requireMLXRuntime()
        let tokenizer = try NFKMLXBackendTestSupport.tokenizer(size: 512)
        for (name, backend) in try backends(tokenizer) {
            try NFKMLXReplyControlTestSupport.checkStopSequences(name, backend, [NFKInputPrompt: "Hi"])
        }
    }

    func testEveryPartialReplyBeginsTheStoppedReply() throws {
        try requireMLXRuntime()
        let tokenizer = try NFKMLXBackendTestSupport.tokenizer(size: 512)
        let streaming: Set<String> = ["language", "decoder", "phi"]
        for (name, backend) in try backends(tokenizer) where streaming.contains(name) {
            (backend as? NFKMLXLanguageBackend)?.partialResultInterval = 0
            (backend as? NFKMLXDecoderBackend)?.partialResultInterval = 0
            let inputs: [String: Any] = [NFKInputPrompt: "Hi"]
            var (parameters, whole, _) = try NFKMLXReplyControlTestSupport.variedRun(name, backend, inputs, [:], length: 24)
            // The last four characters stop the run, so the partial replies cover most of it.
            let stop = String(whole.text.suffix(4))
            let match = try XCTUnwrap(whole.text.range(of: stop), name)
            let expected = String(whole.text[..<match.lowerBound])
            parameters[NFKParameterStopSequences] = [stop]
            if backend.supportedParameterKeys?.contains(NFKMLXGenerationParameterKey.reusesPromptCache) == true {
                parameters[NFKMLXGenerationParameterKey.reusesPromptCache] = false
            }
            let finished = expectation(description: name)
            let partials = NFKMLXPartialTexts()
            let job = try XCTUnwrap(backend.submitInferenceJob?(for: NFKInferenceRequest(inputs: inputs, parameters: parameters)))
            job.progressHandler = { partials.add($0.partialResult?.text) }
            job.completionHandler = { _ in finished.fulfill() }
            wait(for: [finished], timeout: 60)
            XCTAssertEqual(job.result?.text, expected, name)
            for partial in partials.all {
                XCTAssertTrue(expected.hasPrefix(partial), "\(name): \(partial) does not begin \(expected)")
            }
        }
    }

    // MARK: Jobs

    // The language, decoder, and Phi-4 backends hold on to the positions a cancelled run wrote, and the others drop them.
    func testAJobReportsTheReplyAndACancelledOneLeavesTheConversationAnswering() throws {
        try requireMLXRuntime()
        let tokenizer = try NFKMLXBackendTestSupport.tokenizer(size: 512)
        let keeping: Set<String> = ["language", "decoder", "phi"]
        let opening: [String: Any] = [NFKInputPrompt: "Hi"]
        let inputs: [String: Any] = [NFKInputPrompt: "Hi there"]
        for (name, backend) in try backends(tokenizer) {
            let parameters = try NFKMLXReplyControlTestSupport.steadyRun(name, backend, inputs)
            try NFKMLXReplyControlTestSupport.checkJob(name, backend, inputs, parameters)
            let continues = backend.supportedParameterKeys?.contains(NFKParameterConversationKey) == true
            try NFKMLXReplyControlTestSupport.checkCancellation(name, backend, opening: continues ? opening : nil, inputs,
                                                                parameters, keepsConversation: keeping.contains(name))
        }
    }

    // The scripted decoder writes one token a forward and never ends its reply, so the forwards are the tokens a
    // run took.
    func testACancelledJobRunsNoFurtherForwardAndOneCancelledBeforeItStartsRunsNone() throws {
        try requireMLXRuntime()
        let size = 16
        let tokenizer = try NFKMLXReplyControlTestSupport.numberedTokenizer(size: size)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("NFKMLXJob-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let gemma = try NFKMLXGemmaConversationTests.tokenizer(["<pad>": 0, "<eos>": 1, "<bos>": 2], in: directory)
        let forwards = NFKMLXReportCounter()
        let logits: (MLXArray) -> MLXArray = { input in
            forwards.increment()
            let row = (0 ..< 32).map { (id: Int) -> Float in id == 7 ? 1 : 0 }
            return broadcast(MLXArray(row).reshaped([1, 1, 32]), to: [1, input.dim(1), 32])
        }
        let scripted: [(name: String, backend: NFKInferenceBackend)] = [
            ("granite", NFKMLXGraniteBackend(logits: logits, tokenizer: tokenizer, identifier: "granite")),
            ("nemotron", NFKMLXNemotronBackend(logits: logits, tokenizer: tokenizer, identifier: "nemotron")),
            ("mamba", NFKMLXMambaBackend(logits: logits, tokenizer: try NFKMLXRecurrentConversationTests.mistralTokenizer(),
                                         identifier: "mamba")),
            ("gemma", NFKMLXGemmaBackend(logits: logits, tokenizer: gemma, identifier: "gemma")),
        ]
        let parameters: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 50]
        for (name, backend) in scripted {
            let start = forwards.value
            let reports = NFKMLXReportCounter()
            let job = try NFKMLXReplyControlTestSupport.submitted(name, backend, [NFKInputPrompt: "hello"], parameters) { job in
                if reports.increment() == 3 { job.cancel() }
            }
            XCTAssertEqual(job.status, .cancelled, name)
            XCTAssertEqual(forwards.value - start, 3, "\(name) ends at the token that saw the cancel")

            let before = forwards.value
            let unstarted = try NFKMLXReplyControlTestSupport.submitted(name, backend, [NFKInputPrompt: "hello"], parameters,
                                                                        cancelled: true) { _ in XCTFail("\(name) reports") }
            XCTAssertEqual(unstarted.status, .cancelled, name)
            XCTAssertEqual(forwards.value, before, "\(name) runs nothing")
        }
    }

    // MARK: The repetition penalty

    func testARepetitionPenaltyOfOneSamplesAsNoneAndOthersAreRefusedByName() throws {
        try requireMLXRuntime()
        for (name, backend) in try backends() {
            try NFKMLXReplyControlTestSupport.checkRepetitionPenaltyValues(name, backend, [NFKInputPrompt: "Hi"])
        }
    }

    // A penalty of a million takes a positive score to nearly 0 and a negative one far below every other, so a
    // greedy run takes a held token only where no other token scores above 0.
    func testALargeRepetitionPenaltyKeepsAGreedyRunFromRepeatingAToken() throws {
        try requireMLXRuntime()
        for (name, backend) in try backends(try NFKMLXReplyControlTestSupport.numberedTokenizer()) {
            let reply = try NFKMLXReplyControlTestSupport.reply(
                backend, [NFKInputPrompt: "hello"],
                [NFKParameterTemperature: 0, NFKParameterMaxTokens: 24, NFKParameterRepetitionPenalty: 1_000_000])
            let pieces = NFKMLXReplyControlTestSupport.pieces(reply.text)
            XCTAssertEqual(pieces.count, reply.tokens, "\(name): every token is one piece of \(reply.text)")
            XCTAssertGreaterThan(pieces.count, 1, name)
            XCTAssertEqual(Set(pieces).count, pieces.count, "\(name) repeats a token in \(reply.text)")
            XCTAssertTrue(Set(pieces).isDisjoint(with: ["h", "e", "l", "o"]), "\(name) writes a token of the prompt")
        }
    }

    // Each token scores a little less than the one before it at every step, so a run without a penalty repeats
    // the first and a penalized one takes them in order, past the prompt's own.
    func testThePenaltyCoversThePromptAndTheReplyOnBothSidesOfZero() throws {
        try requireMLXRuntime()
        let size = 16
        let tokenizer = try NFKMLXReplyControlTestSupport.numberedTokenizer(size: size)
        for sign in [Float(1), -1] {
            let row = (0 ..< size).map { (id: Int) -> Float in
                let step = Float(id) / Float(size)
                return sign > 0 ? 2 - step : -1 - step
            }
            let logits: (MLXArray) -> MLXArray = { input in
                broadcast(MLXArray(row).reshaped([1, 1, size]), to: [1, input.dim(1), size])
            }
            let scripted: [(name: String, backend: NFKInferenceBackend)] = [
                ("decoder", NFKMLXDecoderBackend(logits: logits, tokenizer: tokenizer, identifier: "decoder",
                                                 chatTemplate: nil, stopTokens: [])),
                ("granite", NFKMLXGraniteBackend(logits: logits, tokenizer: tokenizer, identifier: "granite")),
                ("nemotron", NFKMLXNemotronBackend(logits: logits, tokenizer: tokenizer, identifier: "nemotron")),
            ]
            for (name, backend) in scripted {
                var parameters: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 5]
                let inputs: [String: Any] = [NFKInputPrompt: "eo"]
                XCTAssertEqual(try NFKMLXReplyControlTestSupport.reply(backend, inputs, parameters).text, "hhhhh", name)
                parameters[NFKParameterRepetitionPenalty] = 3
                XCTAssertEqual(try NFKMLXReplyControlTestSupport.reply(backend, inputs, parameters).text, "hl[4][5][6]",
                               "\(name) at sign \(sign)")
            }
        }
    }

    // The grammar's mask comes first, so the penalty never lets a token the constraint refuses through. The
    // tokenizer names no end token, so a finished choice ends the run because nothing can follow it.
    func testAPenalizedConstrainedReplyStaysAChoice() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(83)
        let tokenizer = try NFKMLXBackendTestSupport.tokenizer()
        XCTAssertLessThan(tokenizer.eosTokenId, 0)
        let backend = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny), tokenizer: tokenizer, identifier: "constrained")
        let deepSeek = try deepSeek(tokenizer)
        let choices = ["Hi", "Ho"]
        let schema: [String: Any] = ["enum": choices]
        let penalties: [Double?] = [nil, 0.01, 1_000_000]
        for penalty in penalties {
            let label = penalty.map { "penalty \($0)" } ?? "no penalty"
            var parameters: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 24]
            parameters[NFKParameterRepetitionPenalty] = penalty
            let inputs: [String: Any] = [NFKInputPrompt: "Hi"]
            let choice = try NFKMLXReplyControlTestSupport.reply(
                backend, inputs, parameters.merging([NFKParameterChoices: choices]) { $1 })
            XCTAssertTrue(choices.contains(choice.text), "\(label): \(choice.text)")
            XCTAssertEqual(choice.tokens, 2, label)
            XCTAssertEqual(choice.finish, NFKFinishReasonStop, label)

            // The grammar admits whitespace around the value.
            let value = try NFKMLXReplyControlTestSupport.reply(
                deepSeek, inputs, parameters.merging([NFKParameterJSONSchema: schema]) { $1 })
            let written = value.text.trimmingCharacters(in: .whitespacesAndNewlines)
            XCTAssertTrue(["\"Hi\"", "\"Ho\""].contains(written), "DeepSeek, \(label): \(value.text)")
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
