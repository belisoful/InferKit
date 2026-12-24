//
//  NFKMLXLanguagePromptTests.swift
//  InferKitMLXTests
//
//  How the language decoders turn a request into prompt ids and a reply into reasoning and answer:
//  the markers a chat template reads, a template that does not render or is not named correctly, the
//  begin marker a raw prompt follows, Codestral-Mamba's instruct format, Nemotron's template, Gemma's
//  stops, a GGUF's rotary factors, and a chain the prompt opened. Weight-free; the tests that build a
//  network run where MLX has a Metal library.
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXLanguagePromptTests: XCTestCase {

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

    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NFKMLXLanguagePromptTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }

    /// A byte-level vocabulary over the letters of "hello", with their merges, reporting `bosTokenId`.
    private func byteLevelTokenizer(bosTokenId: Int? = nil) throws -> NFKTokenizer {
        let directory = try temporaryDirectory()
        let vocabulary: [String: Int] = ["h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hello": 6, "Ġ": 7]
        try JSONSerialization.data(withJSONObject: vocabulary).write(to: directory.appendingPathComponent("vocab.json"))
        try "#version: 0.2\nh e\nl l\nhe ll\nhell o\n".write(
            to: directory.appendingPathComponent("merges.txt"), atomically: true, encoding: .utf8)
        var manifest: [String: Any] = ["tokenizer": ["type": "bpe-bytelevel"]]
        manifest["bosTokenId"] = bosTokenId
        return try NFKTokenizer(forManifest: manifest, directory: directory)
    }

    /// A release directory whose `tokenizer_config.json` names `bos` and `eos`.
    private func release(bos: String, eos: String, template: String? = nil) throws -> URL {
        let directory = try temporaryDirectory()
        try JSONSerialization.data(withJSONObject: ["bos_token": bos, "eos_token": ["content": eos]])
            .write(to: directory.appendingPathComponent("tokenizer_config.json"))
        if let template {
            try template.write(to: directory.appendingPathComponent("chat_template.jinja"), atomically: true, encoding: .utf8)
        }
        return directory
    }

    private static let markerTemplate = "{{ bos_token }}{% for message in messages %}{{ message.content }}{{ eos_token }}{% endfor %}"

    private func chat(_ content: String = "ll", parameters: [String: Any] = [:]) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": content]]], parameters: parameters)
    }

    // MARK: Chat templates

    func testATemplateARequestNamesRendersWithTheReleaseMarkers() throws {
        try requireMLXRuntime()
        let tokenizer = try byteLevelTokenizer()
        let backend = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny), tokenizer: tokenizer, identifier: "tiny",
                                            releaseURL: try release(bos: "hello", eos: "he"))
        let request = chat(parameters: [NFKMLXGenerationParameterKey.chatTemplate: Self.markerTemplate])
        XCTAssertEqual(try backend.tokenCount(for: request).intValue, tokenizer.encode("helloll" + "he").count,
                       "the template writes the release's bos_token and eos_token")
    }

    func testTheDeepSeekBackendRendersARequestTemplateWithTheReleaseMarkers() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXDeepSeekConfiguration(hiddenSize: 64, layerCount: 4, vocabularySize: 128,
                                                        headCount: 4, headDimensions: 16, ropeHeadDimensions: 4,
                                                        queryLoRARank: 16, outputLoRARank: 16, outputGroups: 2,
                                                        slidingWindow: 8, routedExpertCount: 8, activatedExpertCount: 2,
                                                        expertIntermediateSize: 32, hashLayerCount: 1)
        let tokenizer = try byteLevelTokenizer()
        let backend = NFKMLXDeepSeekBackend(net: try NFKMLXDeepSeek.makeNet(configuration), tokenizer: tokenizer,
                                            identifier: "deepseek-small",
                                            releaseDirectoryURL: try release(bos: "hello", eos: "he"))
        let request = chat(parameters: [NFKMLXGenerationParameterKey.chatTemplate: Self.markerTemplate])
        XCTAssertEqual(try backend.tokenCount(for: request).intValue, tokenizer.encode("helloll" + "he").count)
    }

    // V4.1's template reads `enable_thinking` and `reasoning_effort`, so the backend binds them the way the
    // language backend does rather than refusing the effort.
    func testTheDeepSeekBackendBindsTheReasoningEffortItsTemplateReads() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXDeepSeekConfiguration(hiddenSize: 64, layerCount: 4, vocabularySize: 128,
                                                        headCount: 4, headDimensions: 16, ropeHeadDimensions: 4,
                                                        queryLoRARank: 16, outputLoRARank: 16, outputGroups: 2,
                                                        slidingWindow: 8, routedExpertCount: 8, activatedExpertCount: 2,
                                                        expertIntermediateSize: 32, hashLayerCount: 1)
        let tokenizer = try byteLevelTokenizer()
        let backend = NFKMLXDeepSeekBackend(net: try NFKMLXDeepSeek.makeNet(configuration), tokenizer: tokenizer,
                                            identifier: "deepseek-small")
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterReasoningEffort))
        let template = "{{ 'hello' if enable_thinking else 'he' }}{{ 'll' if reasoning_effort == 'high' else 'o' }}"
        func count(_ effort: String) throws -> Int {
            try backend.tokenCount(for: chat(parameters: [NFKMLXGenerationParameterKey.chatTemplate: template,
                                                          NFKParameterReasoningEffort: effort])).intValue
        }
        XCTAssertEqual(try count(NFKReasoningEffortDeep), tokenizer.encode("helloll").count)
        XCTAssertEqual(try count(NFKReasoningEffortLight), tokenizer.encode("heo").count)
    }

    func testTheDecoderBackendRendersItsTemplateWithTheReleaseMarkers() throws {
        try requireMLXRuntime()
        let net = NFKMLXLanguage.makeNet(.tiny)
        let tokenizer = try byteLevelTokenizer()
        let backend = NFKMLXDecoderBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "decoder",
                                           chatTemplate: Self.markerTemplate, stopTokens: [],
                                           releaseDirectoryURL: try release(bos: "hello", eos: "he"))
        XCTAssertEqual(try backend.tokenCount(for: chat()).intValue, tokenizer.encode("helloll" + "he").count)
    }

    func testATemplateThatDoesNotRenderIsRefused() {
        let request = chat()
        XCTAssertThrowsError(try NFKMLXLanguageBackend.prompt(from: request, template: .jinja(template: "{% for %}")),
                             "a broken template fails the request rather than prompting in another family's format")
    }

    func testAChatTemplateNameOutsideTheKnownOnesIsRefused() throws {
        func named(_ value: String) throws -> NFKMLXChatTemplate? {
            try NFKMLXLanguageBackend.requestedChatTemplate(in: chat(parameters: [NFKMLXGenerationParameterKey.chatTemplate: value]))
        }
        XCTAssertThrowsError(try named("chat-ml"))
        guard case .chatML? = try named("ChatML") else { return XCTFail("chatml names the ChatML template") }
        guard case NFKMLXChatTemplate.none? = try named("none") else { return XCTFail("none flattens the messages") }
        guard case .jinja? = try named(Self.markerTemplate) else { return XCTFail("Jinja delimiters name a template") }
        XCTAssertNil(try NFKMLXLanguageBackend.requestedChatTemplate(in: chat()))
    }

    func testTheLanguageBackendRefusesAMisspelledTemplateName() throws {
        try requireMLXRuntime()
        let backend = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny), tokenizer: try byteLevelTokenizer(),
                                            identifier: "tiny")
        XCTAssertThrowsError(try backend.tokenCount(for: chat(parameters: [NFKMLXGenerationParameterKey.chatTemplate: "chat-ml"])))
    }

    // MARK: The begin marker

    func testTheSequenceOpeningTokenIsReadFromThePostProcessor() {
        let single: [String: Any] = [
            "type": "TemplateProcessing",
            "single": [["SpecialToken": ["id": "<s>", "type_id": 0]], ["Sequence": ["id": "A", "type_id": 0]]],
            "special_tokens": ["<s>": ["id": "<s>", "ids": [1], "tokens": ["<s>"]]],
        ]
        XCTAssertEqual(NFKMLXLanguage.sequenceOpeningToken(tokenizerJSON: ["post_processor": single]), 1)
        let sequence: [String: Any] = ["type": "Sequence", "processors": [["type": "ByteLevel"], single]]
        XCTAssertEqual(NFKMLXLanguage.sequenceOpeningToken(tokenizerJSON: ["post_processor": sequence]), 1)
        XCTAssertNil(NFKMLXLanguage.sequenceOpeningToken(tokenizerJSON: ["post_processor": ["type": "ByteLevel"]]))
        XCTAssertNil(NFKMLXLanguage.sequenceOpeningToken(tokenizerJSON: [:]))
    }

    func testAPlainPromptFollowsTheBeginMarkerOnce() throws {
        let opening = try byteLevelTokenizer(bosTokenId: 6)
        XCTAssertEqual(NFKMLXLanguage.plainPromptTokens("ll", tokenizer: opening), [6, 5])
        XCTAssertEqual(NFKMLXLanguage.plainPromptTokens("helloll", tokenizer: opening), [6, 5],
                       "a prompt that already begins with the marker keeps its one")
        XCTAssertEqual(NFKMLXLanguage.plainPromptTokens("ll", tokenizer: try byteLevelTokenizer()), [5])
    }

    func testTheLanguageBackendOpensARawPromptAsTheReleaseTokenizerDoes() throws {
        try requireMLXRuntime()
        let backend = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny), tokenizer: try byteLevelTokenizer(bosTokenId: 6),
                                            identifier: "tiny")
        XCTAssertEqual(try backend.tokenCount(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "ll"])).intValue, 2)
        XCTAssertEqual(try backend.tokenCount(for: chat()).intValue, 2, "a flattened chat is a plain prompt")
    }

    // MARK: Nemotron

    func testNemotronRendersAChatThroughItsTemplateAndOpensARawPrompt() throws {
        try requireMLXRuntime()
        let net = NFKMLXLanguage.makeNet(.tiny)
        let tokenizer = try byteLevelTokenizer(bosTokenId: 6)
        // The `<think>` the template carries names the reasoning format; this vocabulary cannot spell it.
        let template = "{% for message in messages %}{{ message.content }}{% endfor %}{{ eos_token }}"
            + "{% if false %}<think>{% endif %}"
        let nemotron = NFKMLXNemotronBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "nemotron",
                                             releaseDirectoryURL: try release(bos: "hello", eos: "he", template: template))
        let rendered = try nemotron.prompt(for: chat())
        XCTAssertEqual(rendered.tokens, tokenizer.encode("llhe").map(\.intValue),
                       "a plain chat renders through the release's template, with its markers")
        XCTAssertTrue(rendered.reasoning === NFKMLXReasoningFormat.thinkTags, "the template opens a chain")
        XCTAssertEqual(try nemotron.prompt(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "ll"])).tokens, [6, 5],
                       "a raw prompt follows the begin marker the tokenizer writes")
    }

    // MARK: Codestral-Mamba

    func testCodestralMambaReadsTextPartsAndRefusesValuesItCannotRun() throws {
        try requireMLXRuntime()
        let net = NFKMLXLanguage.makeNet(.tiny)
        let backend = NFKMLXMambaBackend(logits: { net($0) }, tokenizer: try mistralTokenizer(), identifier: "mamba")
        func messages(_ content: Any) -> NFKInferenceRequest {
            NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": content]]], parameters: [:])
        }
        let parts: [[String: Any]] = [["type": "text", "text": "hello"], ["type": "text", "text": "there"]]
        XCTAssertEqual(try backend.tokens(for: messages(parts)), try backend.tokens(for: messages("hello\nthere")))
        XCTAssertThrowsError(try backend.tokens(for: messages([["type": "image_url"]])))
        for (key, value) in [(NFKParameterMaxTokens, -1), (NFKParameterTopP, 0)] {
            XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                                                                   parameters: [key: value])), key)
        }
    }

    /// A byte-fallback vocabulary with Mistral's control tokens.
    private func mistralTokenizer() throws -> NFKMLXMistralTokenizer {
        var vocabulary: [String: Int] = ["<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4, "\u{2581}": 5]
        for (index, letter) in "abcdefghijklmnopqrstuvwxyz".enumerated() {
            vocabulary[String(letter)] = 6 + index
        }
        for byte in 0 ..< 256 {
            vocabulary[String(format: "<0x%02X>", byte)] = 32 + byte
        }
        let json: [String: Any] = [
            "model": ["type": "BPE", "byte_fallback": true, "merges": [String](), "vocab": vocabulary],
            "added_tokens": [["content": "[INST]", "id": 3, "special": true], ["content": "[/INST]", "id": 4, "special": true]],
        ]
        return try XCTUnwrap(NFKMLXMistralTokenizer(tokenizerJSON: json))
    }

    func testCodestralMambaWritesAChatInItsInstructFormat() throws {
        try requireMLXRuntime()
        let tokenizer = try mistralTokenizer()
        let backend = NFKMLXMambaBackend(logits: { $0 }, tokenizer: tokenizer, identifier: "codestral-mamba")
        let request = NFKInferenceRequest(inputs: [NFKInputMessages: [
            ["role": "system", "content": "be"],
            ["role": "user", "content": "hi"],
            ["role": "assistant", "content": "ok"],
            ["role": "user", "content": "go"],
            ["role": "user", "content": "on"],
        ]])
        let expected = [1, 3] + tokenizer.encode("hi") + [4] + tokenizer.encode("ok") + [2]
            + [3] + tokenizer.encode("be\n\ngo\n\non") + [4]
        XCTAssertEqual(try backend.tokens(for: request), expected,
                       "mistral-common's v3 format: the system text leads the last user turn")
        let tool = NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "tool", "content": "x"]]])
        XCTAssertThrowsError(try backend.tokens(for: tool))
    }

    // MARK: Gemma

    func testGemmaEndsARawPromptOnTheTurnMarker() throws {
        try requireMLXRuntime()
        let turnEnd = 106
        var vocabulary: [String: Int] = ["<eos>": 1, "<bos>": 2, "<unk>": 3, "\u{2581}": 4, "<|turn>": 105, "<turn|>": turnEnd]
        for (index, letter) in "abcdefghijklmnopqrstuvwxyz".enumerated() {
            vocabulary[String(letter)] = 5 + index
        }
        let json: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocabulary, "merges": [] as [Any], "unk_token": "<unk>"],
            "added_tokens": [["content": "<eos>", "id": 1, "special": true], ["content": "<bos>", "id": 2, "special": true],
                             ["content": "<|turn>", "id": 105, "special": true],
                             ["content": "<turn|>", "id": turnEnd, "special": true]],
        ]
        let url = try temporaryDirectory().appendingPathComponent("tokenizer.json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        let tokenizer = try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
        let alwaysEndsTheTurn: (MLXArray) -> MLXArray = { ids in
            let logits = MLX.where(MLXArray(0 ..< 128) .== MLXArray(Int32(turnEnd)), MLXArray(Float(10)), MLXArray(Float(0)))
            return broadcast(logits.reshaped([1, 1, 128]), to: [1, ids.dim(1), 128])
        }
        let backend = NFKMLXGemmaBackend(logits: alwaysEndsTheTurn, tokenizer: tokenizer, identifier: "gemma4")
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "abc"],
                                                                       parameters: [NFKParameterTemperature: 0,
                                                                                    NFKParameterMaxTokens: 4]))
        let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Any])
        XCTAssertEqual((usage[NFKUsageOutputTokens] as? NSNumber)?.intValue, 0,
                       "generation ends on <turn|> for a raw prompt, as the reference's generation config ends it")
    }

    // MARK: Reasoning

    func testAChainThePromptOpenedIsReasoningUntilItCloses() {
        let format = NFKMLXReasoningFormat.thinkTags
        let unclosed = NFKMLXUsage.split("weighing it", format: format, opensChain: true, produced: [1, 2],
                                         decode: { _ in "weighing it" })
        XCTAssertEqual(unclosed.reasoning, "weighing it")
        XCTAssertEqual(unclosed.answer, "", "a reply cut before </think> holds no answer")
        let closed = NFKMLXUsage.split("weighing it</think>yes", format: format, opensChain: true, produced: [1, 2, 3],
                                       decode: { _ in "" })
        XCTAssertEqual(closed.reasoning, "weighing it")
        XCTAssertEqual(closed.answer, "yes")
        let plain = NFKMLXUsage.split("yes", format: format, produced: [1], decode: { _ in "yes" })
        XCTAssertEqual(plain.answer, "yes", "a prompt that opened no chain leaves the reply the answer")
    }

    // MARK: GGUF rotary factors

    /// A GGUF holding only the metadata and the `rope_freqs.weight` tensor the rotary reader reads.
    private func gguf(factors: [Float], scalingType: String? = nil) throws -> NFKMLXGGUF {
        var bytes = [UInt8]()
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { bytes.append(contentsOf: $0) } }
        func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { bytes.append(contentsOf: $0) } }
        func str(_ s: String) { let b = Array(s.utf8); u64(UInt64(b.count)); bytes.append(contentsOf: b) }
        u32(0x4655_4747)
        u32(3)
        u64(1)
        u64(scalingType == nil ? 1 : 2)
        str("general.architecture"); u32(8); str("llama")
        if let scalingType {
            str("llama.rope.scaling.type"); u32(8); str(scalingType)
        }
        str("rope_freqs.weight"); u32(1); u64(UInt64(factors.count)); u32(0); u64(0)
        while bytes.count % 32 != 0 { bytes.append(0) }
        for factor in factors {
            withUnsafeBytes(of: factor.bitPattern.littleEndian) { bytes.append(contentsOf: $0) }
        }
        let url = try temporaryDirectory().appendingPathComponent("rope.gguf")
        try Data(bytes).write(to: url)
        return try NFKMLXGGUF.gguf(contentsOf: url)
    }

    func testAGGUFsRotaryFactorsScaleEachPairsPeriod() throws {
        try requireMLXRuntime()
        let factors: [Float] = [1, 1, 4, 8]
        let scaling = try XCTUnwrap(try NFKMLXLanguage.ropeScaling(fromGGUF: try gguf(factors: factors),
                                                                   architecture: "llama", pairs: 4))
        XCTAssertEqual(scaling.shortFactor, factors)
        XCTAssertEqual(scaling.longFactor, factors)
        XCTAssertEqual(scaling.attentionFactor, 1, "llama.cpp scales no attention")
        let base: Float = 10000
        let periods = scaling.rotaryPeriods(dimensions: 8, base: base)
        for (pair, factor) in factors.enumerated() {
            XCTAssertEqual(periods[pair], factor * powf(base, Float(2 * pair) / 8), accuracy: 1e-3 * periods[pair])
        }
    }

    func testAGGUFWhoseRotaryCannotBeReproducedIsRefused() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXLanguage.ropeScaling(fromGGUF: try gguf(factors: [1, 2]), architecture: "llama", pairs: 4),
                             "a factor table of the wrong length")
        XCTAssertThrowsError(try NFKMLXLanguage.ropeScaling(fromGGUF: try gguf(factors: [1, 1, 1, 1], scalingType: "yarn"),
                                                            architecture: "llama", pairs: 4))
    }
}
