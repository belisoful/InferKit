//
//  NFKMLXGemma4MultimodalBackendTests.swift
//  InferKitMLXTests
//
//  Gemma 4 with pictures in the prompt behind the InferKit contract, at a tiny random geometry: each
//  image becomes one placeholder per real soft token inside Gemma 4's turn format at the budget the
//  request sets, the reply comes back as text, and a clip for a release without an audio tower is refused.
//

import XCTest
import CoreGraphics
import InferKit
import MLX
import MLXOptimizers
import MLXRandom
@testable import InferKitMLX

final class NFKMLXGemma4MultimodalBackendTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private static let imageToken = 100
    private static let videoToken = 156

    /// A Gemma tokenizer over the lowercase letters and Gemma 4's turn, channel, and media markers.
    private func tokenizer() throws -> NFKMLXGemmaTokenizer {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("gemma4mm-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let added: [String: Int] = ["<pad>": 0, "<eos>": 1, "<bos>": 2, "<|turn>": 105, "<turn|>": 106,
                                    "<|image|>": Self.imageToken, "<|audio|>": 101, "<|image>": 150,
                                    "<image|>": 151, "<|audio>": 152, "<audio|>": 153, "<|channel>": 154,
                                    "<channel|>": 155, "<|video|>": Self.videoToken]
        var vocabulary = added
        vocabulary["<unk>"] = 3
        vocabulary["\u{2581}"] = 4
        for (index, letter) in "abcdefghijklmnopqrstuvwxyz".enumerated() {
            vocabulary[String(letter)] = 5 + index
        }
        let json: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocabulary, "merges": [] as [Any], "unk_token": "<unk>"],
            "added_tokens": added.map { ["content": $0.key, "id": $0.value, "special": true] as [String: Any] },
        ]
        let url = directory.appendingPathComponent("tokenizer.json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        return try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
    }

    /// The tiny decoder of `layers` sliding layers and a vision tower whose pooling is 1, so an 8×8 image is four
    /// soft tokens; with `audio`, an audio tower over the release's 128 mel bins.
    private func model(audio: Bool = false, layers: Int = 2) throws -> NFKGemma4MultimodalModel {
        MLXRandom.seed(59)
        let vision = NFKMLXGemmaLanguage.makeVisionNet(
            NFKMLXGemma4VisionConfiguration(hiddenSize: 32, layerCount: 1, headCount: 4, keyValueHeadCount: 4,
                                            headDimensions: 8, intermediateSize: 48, patchSize: 4,
                                            positionEmbeddingSize: 16, poolingKernelSize: 1))
        let decoder = NFKMLXGemmaLanguage.makeNet(
            NFKMLXGemmaConfiguration(hiddenSize: 16, layerCount: layers, intermediateSize: 32, vocabularySize: 200,
                                     headCount: 2, keyValueHeadCount: 1, headDimensions: 8,
                                     globalHeadDimensions: 8, slidingWindow: 16, perLayerInputSize: 8,
                                     sharedKeyValueLayers: 0, finalLogitSoftcap: 0,
                                     layerTypes: Array(repeating: .sliding, count: layers), perLayerVocabularySize: 200))
        let audioTower = audio ? NFKMLXGemmaLanguage.makeAudioNet(
            NFKMLXGemma4AudioConfiguration(hiddenSize: 16, layerCount: 1, headCount: 2, convKernelSize: 3, chunkSize: 4,
                                           contextLeft: 3, contextRight: 0, rmsEpsilon: 1e-6,
                                           subsampleChannels: [128, 8], outputProjDims: 24)) : nil
        return NFKGemma4MultimodalModel(
            decoder: decoder, vision: (vision, NFKMLXGemma4MultimodalEmbedder(multimodalHidden: 32, textHidden: 16)),
            audio: audioTower.map { ($0, NFKMLXGemma4MultimodalEmbedder(multimodalHidden: 24, textHidden: 16)) },
            imageProcessor: NFKMLXGemma4ImageProcessor(patchSize: 4, poolingKernelSize: 1, maxSoftTokens: 8),
            tokenizer: try tokenizer(), imageTokenId: Self.imageToken, audioTokenId: 101, videoTokenId: Self.videoToken)
    }

    func testAnImageTakesOnePlaceholderPerRealSoftToken() throws {
        try requireMLXRuntime()
        let model = try model()
        let image = NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)
        let soft = try model.visionSoftTokens(image)
        XCTAssertEqual(soft.shape, [4, 16], "the budget's padding cells are dropped")
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "what is it"], parameters: [:])
        let text = try model.promptText(request, imageTokens: [soft.dim(0)], audioTokens: nil)
        XCTAssertTrue(text.hasPrefix("<bos><|turn>user\n<|image>"))
        XCTAssertTrue(text.hasSuffix("<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"),
                      "the release's generation prompt opens an empty thinking channel")
        XCTAssertEqual(model.tokenizer.encode(text).filter { $0 == Self.imageToken }.count, 4)
    }

    func testTheClipFollowsTheFirstUserTurnsTextAndTheImagesOpenIt() throws {
        try requireMLXRuntime()
        let model = try model()
        let request = NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": " what is it "],
                                                                      ["role": "assistant", "content": "a"],
                                                                      ["role": "user", "content": "and"]]],
                                          parameters: [:])
        let text = try model.promptText(request, imageTokens: [2], audioTokens: 3)
        XCTAssertTrue(text.hasPrefix("<bos><|turn>user\n<|image><|image|><|image|><image|>what is it"
                                     + "<|audio><|audio|><|audio|><|audio|><audio|><turn|>\n"), text)
        XCTAssertTrue(text.contains("<|turn>user\nand<turn|>"), "the later turn carries no media")

        func content(_ parts: Any) -> NFKInferenceRequest {
            NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": parts]]], parameters: [:])
        }
        let typed: [[String: Any]] = [["type": "text", "text": "what"], ["type": "text", "text": "is it"]]
        XCTAssertEqual(try model.promptText(content(typed), imageTokens: [2], audioTokens: nil),
                       try model.promptText(content("what\nis it"), imageTokens: [2], audioTokens: nil))
        XCTAssertThrowsError(try model.promptText(content([["type": "image_url"]]), imageTokens: [2], audioTokens: nil))
    }

    func testAPromptAndAnImageBecomeAReply() throws {
        try requireMLXRuntime()
        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model())
        XCTAssertEqual(backend.backendIdentifier, NFKMLXGemmaLanguage.gemmaMultimodalModelName)
        XCTAssertEqual(backend.supportedInputKeys,
                       [NFKInputPrompt, NFKInputMessages, NFKInputImage, NFKInputImages, NFKInputAudio, NFKInputVideo])
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKMLXGenerationParameterKey.imageTokenBudget))
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKMLXGenerationParameterKey.reusesPromptCache))
        XCTAssertTrue(backend.supportedParameterKeys.isSuperset(of: NFKMLXLoopedDepth.parameterKeys))
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "what is it", NFKInputImage: NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)],
            parameters: [NFKParameterMaxTokens: 3])
        let result = try backend.runInference(for: request)
        XCTAssertNotNil(result.output(forKey: NFKOutputText) as? String)
        XCTAssertNotNil(result.output(forKey: NFKOutputUsage))
    }

    func testAReplyAboutAnImageTakesStopSequencesAndARepetitionPenalty() throws {
        try requireMLXRuntime()
        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model())
        let inputs: [String: Any] = [NFKInputPrompt: "what is it",
                                     NFKInputImage: NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)]
        try NFKMLXReplyControlTestSupport.checkStopSequences("gemma 4", backend, inputs, length: 48)
        try NFKMLXReplyControlTestSupport.checkRepetitionPenaltyValues("gemma 4", backend, inputs)
    }

    func testAJobAboutAnImageReportsTheReplyAndDropsAConversationACancelledRunWrote() throws {
        try requireMLXRuntime()
        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model())
        let image = NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)
        let opening: [String: Any] = [NFKInputPrompt: "what is it", NFKInputImage: image]
        let inputs: [String: Any] = [NFKInputPrompt: "what is it now", NFKInputImage: image]
        let parameters = try NFKMLXReplyControlTestSupport.steadyRun("gemma 4", backend, inputs, length: 48)
        try NFKMLXReplyControlTestSupport.checkJob("gemma 4", backend, inputs, parameters)
        try NFKMLXReplyControlTestSupport.checkCancellation("gemma 4", backend, opening: opening, inputs, parameters)
    }

    // The partial reply after every token of a scripted one: the channel's thinking first, then the answer, which
    // leaves out the special token inside it and ends before a stop sequence.
    func testEveryPartialReplySplitsTheChannelAndStopsAsTheFinishedOneDoes() throws {
        let tokenizer = try tokenizer()
        let produced = tokenizer.encode("<|channel>thought hmm<channel|>yes<pad>it is")
        XCTAssertTrue([154, 155, 0].allSatisfy(produced.contains))
        let stops = try XCTUnwrap(NFKMLXStopSequences(["it"], callMarkers: []))
        for stopping in [nil, stops] {
            var last: [String: Any] = [:]
            for count in 1 ... produced.count {
                let partial = NFKMLXGemma4MultimodalBackend.partialReply(
                    Array(produced[..<count]), tokenizer: tokenizer, keepsSpecialTokens: false, callMarkers: [],
                    stops: stopping, answerStops: stopping)
                for key in [NFKOutputText, NFKOutputReasoning] {
                    let text = partial[key] as? String ?? "", before = last[key] as? String ?? ""
                    XCTAssertTrue(text.hasPrefix(before), "\(key) after \(count) tokens: \(before) does not begin \(text)")
                }
                last = partial
            }
            let (_, whole, _) = NFKMLXGemma4MultimodalBackend.reply(produced, tokenizer: tokenizer)
            let answer = try XCTUnwrap(last[NFKOutputText] as? String)
            XCTAssertFalse(answer.contains("<"), answer)
            if stopping == nil {
                XCTAssertEqual(answer, whole)
            } else {
                XCTAssertTrue(whole.hasPrefix(answer) && !answer.contains("it"), answer)
            }
        }
    }

    // The answer leaves its special tokens out, so a match spans the one between its two halves, and the letters of
    // a special token's name match nothing. A chain is not searched, and a reply that keeps its special tokens is
    // read with them.
    func testARunEndsWhereTheAnswerWithoutItsSpecialTokensReachesAStop() throws {
        let tokenizer = try tokenizer()
        func tokensRun(_ text: String, _ stop: String, keepsSpecialTokens: Bool = false) throws -> Int? {
            let stops = NFKMLXStopSequences([stop], format: .gemmaChannels)
            let proceeds = try XCTUnwrap(NFKMLXGemma4MultimodalBackend.watching(
                stops, answerStops: NFKMLXStopSequences([stop]), tokenizer: tokenizer, keepsSpecialTokens: keepsSpecialTokens))
            let end = tokenizer.encode(text).firstIndex { !proceeds($0) }
            return end.map { $0 + 1 }
        }
        XCTAssertEqual(tokenizer.encode("yes<pad>it is").count, 9)
        XCTAssertEqual(try tokensRun("yes<pad>it is", "si"), 5, "the match spans the special token")
        XCTAssertEqual(try tokensRun("yes<pad>it is", "it"), 6)
        XCTAssertNil(try tokensRun("yes<pad>it is", "ad"), "the name of a special token is no part of the answer")
        XCTAssertNil(try tokensRun("yes<pad>it is", "si", keepsSpecialTokens: true))

        let chain = "<|channel>thought it<channel|>"
        let length = tokenizer.encode(chain).count
        XCTAssertNil(try tokensRun(chain + "yes", "it"), "a chain is not searched")
        XCTAssertNil(try tokensRun(chain + "yes", "th"), "nor is the marker that opens it")
        XCTAssertEqual(try tokensRun(chain + "yes it", "it"), length + 6)
        XCTAssertEqual(try tokensRun(chain + "yes<pad>it", "si"), length + 5)
    }

    // The effort opens the system turn with the thinking marker and leaves the generation prompt at the model's
    // turn, and a reply's thinking channel comes back apart from its answer.
    func testAReasoningEffortTurnsThinkingOnAndTheChannelComesBackApart() throws {
        try requireMLXRuntime()
        let model = try model()
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "what is it", NFKInputImage: NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)],
            parameters: [NFKParameterMaxTokens: 3, NFKParameterReasoningEffort: NFKReasoningEffortDeep])
        XCTAssertEqual(try model.promptText(request, imageTokens: [2], audioTokens: nil, thinking: true),
                       "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n<|image><|image|><|image|><image|>what is it<turn|>\n"
                           + "<|turn>model\n")
        XCTAssertTrue(try model.promptText(request, imageTokens: [2], audioTokens: nil).hasSuffix("<|turn>model\n<|channel>thought\n<channel|>"))

        let backend = NFKMLXGemmaLanguage.multimodalBackend(model)
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterReasoningEffort))
        XCTAssertTrue(backend.supportedOutputKeys.contains(NFKOutputReasoning))
        XCTAssertNotNil(try backend.runInference(for: request).output(forKey: NFKOutputText) as? String)
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "what is it"], parameters: [NFKParameterReasoningEffort: 2])), "an effort is a level name")

        let tokenizer = model.tokenizer
        let channel = [154] + tokenizer.encode("thought") + tokenizer.encode("mm") + [155]
        let thought = NFKMLXGemma4MultimodalBackend.reply(channel + tokenizer.encode("yo"), tokenizer: tokenizer)
        XCTAssertEqual(thought.reasoning, "mm")
        XCTAssertEqual(thought.answer, "yo")
        XCTAssertEqual(thought.reasoningTokens, channel.count)
        let plain = NFKMLXGemma4MultimodalBackend.reply(tokenizer.encode("yo"), tokenizer: tokenizer)
        XCTAssertEqual(plain.reasoning, "")
        XCTAssertEqual(plain.answer, "yo")
        XCTAssertEqual(plain.reasoningTokens, 0)
        let unfinished = NFKMLXGemma4MultimodalBackend.reply([154] + tokenizer.encode("thoughtmm"), tokenizer: tokenizer)
        XCTAssertEqual(unfinished.answer, "", "a reply cut off inside its channel has no answer")
        XCTAssertEqual(unfinished.reasoning, "mm")
    }

    // A request that offers tools renders them through the release's template as the text backend does, the
    // image still opening its turn; a reply to it keeps the special tokens Gemma 4's call markers are.
    func testToolsRenderThroughTheReleaseTemplateBesideTheMedia() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let template = ["IK_VAL_MEDGEMMA2_E4B", "IK_VAL_GEMMA4_26B_CUT6", "IK_VAL_GEMMA4_12B_CUT6"]
            .compactMap({ environment[$0] })
            .compactMap({ try? String(contentsOf: URL(fileURLWithPath: $0).appendingPathComponent("chat_template.jinja"),
                                      encoding: .utf8) })
            .first else {
            throw XCTSkip("set IK_VAL_MEDGEMMA2_E4B, IK_VAL_GEMMA4_26B_CUT6, or IK_VAL_GEMMA4_12B_CUT6 (a release with chat_template.jinja)")
        }
        let base = try model()
        let model = NFKGemma4MultimodalModel(
            splicing: base.decoder, visionPath: nil, audioPath: nil,
            imageProcessor: NFKMLXGemma4ImageProcessor(patchSize: 4, poolingKernelSize: 1, maxSoftTokens: 8),
            tokenizer: base.tokenizer, imageTokenId: Self.imageToken, audioTokenId: 101, chatTemplate: template)
        let tools: [[String: Any]] = [["name": "get_weather", "description": "Current weather.",
                                       "parameters": ["type": "object",
                                                      "properties": ["city": ["type": "string"]]] as [String: Any]]]
        let messages: [[String: Any]] = [["role": "user", "content": "weather in paris"]]
        let request = NFKInferenceRequest(inputs: [NFKInputMessages: messages], parameters: [NFKParameterTools: tools])
        let reference = try XCTUnwrap(try NFKMLXToolCalling.toolPrompt(for: request, template: template, source: "gemma4",
                                                                        bosToken: "<bos>", eosToken: "<eos>"))
        XCTAssertEqual(reference.format, .gemma)
        XCTAssertTrue(reference.text.contains("<|tool>"), "the declarations are in the system turn")
        XCTAssertEqual(try model.promptText(request, imageTokens: [], audioTokens: nil), reference.text)
        let withImage = try model.promptText(request, imageTokens: [1], audioTokens: nil)
        XCTAssertEqual(withImage, reference.text.replacingOccurrences(
            of: "<|turn>user\nweather", with: "<|turn>user\n<|image><|image|><image|>weather"))

        let backend = NFKMLXGemmaLanguage.multimodalBackend(model)
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterTools))
        XCTAssertTrue(backend.supportedOutputKeys.contains(NFKOutputToolCalls))
        let untemplated = NFKMLXGemmaLanguage.multimodalBackend(base)
        XCTAssertThrowsError(try untemplated.runInference(for: request), "tools need the release's template")

        let tokenizer = base.tokenizer
        let marked = [150] + tokenizer.encode("yo")
        XCTAssertEqual(NFKMLXGemma4MultimodalBackend.reply(marked, tokenizer: tokenizer, keepsSpecialTokens: true).answer,
                       "<|image>yo")
        XCTAssertEqual(NFKMLXGemma4MultimodalBackend.reply(marked, tokenizer: tokenizer).answer, "yo")
    }

    // The soft-token count a prepared image states before the tower runs is the count the tower yields.
    func testAPreparedImageKnowsItsSoftTokenCountBeforeTheTower() throws {
        try requireMLXRuntime()
        let model = try model()
        for (width, height) in [(8, 8), (12, 8), (8, 16)] {
            let image = NFKMLXFluxControlNetBackendTests.plate(width: width, height: height)
            let prepared = try model.preparedImage(image)
            XCTAssertEqual(prepared.count, try model.visionSoftTokens(image).dim(0), "\(width) × \(height)")
        }
    }

    // A follow-up about the same image continues the kept conversation, keyed or not, and answers as a run that
    // keeps nothing; another image continues nothing past its first position.
    func testAFollowUpAboutTheSameImageContinuesTheConversation() throws {
        try requireMLXRuntime()
        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model())
        let picture = NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)
        func run(_ messages: [[String: Any]], image: CGImage, _ parameters: [String: Any] = [:]) throws -> (text: String, cached: Int) {
            var all: [String: Any] = [NFKParameterMaxTokens: 3, NFKParameterTemperature: 0]
            all.merge(parameters) { $1 }
            let result = try backend.runInference(for: NFKInferenceRequest(
                inputs: [NFKInputMessages: messages, NFKInputImage: image], parameters: all))
            let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
            return (result.output(forKey: NFKOutputText) as? String ?? "", usage[NFKUsageCachedTokens] ?? -1)
        }
        let opening: [[String: Any]] = [["role": "user", "content": "what is it"]]
        for key in ["a", nil] as [String?] {
            let parameters: [String: Any] = key.map { [NFKParameterConversationKey: $0] } ?? [:]
            let first = try run(opening, image: picture, parameters)
            let followUp = opening + [["role": "assistant", "content": first.text], ["role": "user", "content": "and the colour"]]
            let continued = try run(followUp, image: picture, parameters)
            XCTAssertGreaterThan(continued.cached, 4, "\(key ?? "keyless") keeps the image's positions")
            XCTAssertEqual(continued.text, try run(followUp, image: picture,
                                                   [NFKMLXGenerationParameterKey.reusesPromptCache: false]).text)
        }
        let other = try run(opening + [["role": "assistant", "content": "x"], ["role": "user", "content": "and the colour"]],
                            image: NFKMLXFluxControlNetBackendTests.plate(width: 12, height: 8), [NFKParameterConversationKey: "a"])
        XCTAssertLessThan(other.cached, 8, "another image parts at its first position")
    }

    func testALoopedConversationKeepsItsDepth() throws {
        try requireMLXRuntime()
        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model(layers: 3))
        let picture = NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)
        typealias Key = NFKMLXGenerationParameterKey
        let looped: [String: Any] = [Key.loopCount: 2, Key.loopCore: "1-2", NFKParameterConversationKey: "a"]
        func run(_ messages: [[String: Any]], _ parameters: [String: Any]) throws -> Int {
            var all: [String: Any] = [NFKParameterMaxTokens: 3, NFKParameterTemperature: 0]
            all.merge(parameters) { $1 }
            let result = try backend.runInference(for: NFKInferenceRequest(
                inputs: [NFKInputMessages: messages, NFKInputImage: picture], parameters: all))
            let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
            return usage[NFKUsageCachedTokens] ?? -1
        }
        let opening: [[String: Any]] = [["role": "user", "content": "what is it"]]
        let followUp = opening + [["role": "assistant", "content": "x"], ["role": "user", "content": "and the colour"]]
        XCTAssertEqual(try run(opening, looped), 0)
        XCTAssertGreaterThan(try run(followUp, looped), 4, "the looped conversation keeps the image's positions")
        XCTAssertEqual(try run(followUp, [NFKParameterConversationKey: "a"]), 0, "the stock stack starts over")
        XCTAssertThrowsError(try run(opening, [Key.loopCount: 2, Key.loopCore: "0-3"]), "a core past the stack")
    }

    // The budget sets each image's soft tokens the way the released processor's `max_soft_tokens` does, and a
    // budget it does not accept is refused.
    func testTheImageTokenBudgetSetsEachImagesSoftTokens() throws {
        try requireMLXRuntime()
        let model = try model()
        let image = NFKMLXFluxControlNetBackendTests.plate(width: 64, height: 64)
        XCTAssertEqual(try model.preparedImage(image).count, 4, "the release's budget of 8 holds a 2 × 2 grid")
        XCTAssertEqual(try model.preparedImage(image, softTokenBudget: 70).count, 64)
        XCTAssertEqual(try model.preparedImage(image, softTokenBudget: 140).count, 121)
        XCTAssertEqual(try model.preparedImage(image, softTokenBudget: 70).pixels.dim(0), 70, "padded to the budget")
        XCTAssertThrowsError(try model.preparedImage(image, softTokenBudget: 100))

        let backend = NFKMLXGemmaLanguage.multimodalBackend(model)
        func promptTokens(_ parameters: [String: Any]) throws -> Int {
            var all: [String: Any] = [NFKParameterMaxTokens: 1, NFKParameterTemperature: 0,
                                      NFKMLXGenerationParameterKey.reusesPromptCache: false]
            all.merge(parameters) { $1 }
            let result = try backend.runInference(for: NFKInferenceRequest(
                inputs: [NFKInputPrompt: "what is it", NFKInputImage: image], parameters: all))
            return try XCTUnwrap((result.output(forKey: NFKOutputUsage) as? [String: Int])?[NFKUsageInputTokens])
        }
        XCTAssertEqual(try promptTokens([NFKMLXGenerationParameterKey.imageTokenBudget: 70]) - promptTokens([:]), 60)
        XCTAssertThrowsError(try promptTokens([NFKMLXGenerationParameterKey.imageTokenBudget: 64]))
    }

    // The released processor's resized sizes at every budget it accepts, from transformers 5.16's
    // `get_aspect_ratio_preserving_size` (16-pixel patches, 3 × 3 pooling): `(width, height) → (height, width)`.
    func testEveryBudgetResizesAsTheReleasedProcessorDoes() throws {
        let reference: [Int: [(Int, Int, Int, Int)]] = [
            70: [(200, 100, 240, 528), (512, 512, 384, 384), (1024, 768, 336, 432), (100, 3000, 2160, 48)],
            140: [(200, 100, 384, 768), (512, 512, 528, 528), (1024, 768, 480, 624), (100, 3000, 3072, 96)],
            280: [(200, 100, 528, 1104), (512, 512, 768, 768), (1024, 768, 672, 912), (100, 3000, 4368, 144)],
            560: [(200, 100, 768, 1584), (512, 512, 1104, 1104), (1024, 768, 960, 1296), (100, 3000, 6192, 192)],
            1120: [(200, 100, 1104, 2256), (512, 512, 1584, 1584), (1024, 768, 1344, 1824), (100, 3000, 8784, 288)],
        ]
        XCTAssertEqual(NFKMLXGemma4ImageProcessor.supportedSoftTokenBudgets, reference.keys.sorted())
        for (budget, cases) in reference {
            let processor = try NFKMLXGemma4ImageProcessor().budgeted(budget)
            for (width, height, resizedHeight, resizedWidth) in cases {
                let size = processor.resizedSize(width: width, height: height)
                XCTAssertEqual(size.height, resizedHeight, "\(budget): \(width) × \(height)")
                XCTAssertEqual(size.width, resizedWidth, "\(budget): \(width) × \(height)")
            }
        }
    }

    // Each image opens the user turn its message's `imageCount` names, in request order, and without a count
    // they all open the first user turn.
    func testSeveralImagesOpenTheTurnsThatCarryThem() throws {
        try requireMLXRuntime()
        let model = try model()
        let open = "<|image>" + String(repeating: "<|image|>", count: 4) + "<image|>"
        let wide = "<|image>" + String(repeating: "<|image|>", count: 6) + "<image|>"
        let messages: [[String: Any]] = [
            ["role": "user", "content": "this one", NFKMessageMetadataKey: ["imageCount": 1]],
            ["role": "assistant", "content": "ok"],
            ["role": "user", "content": "and these", NFKMessageMetadataKey: ["imageCount": 2]],
        ]
        let text = try model.promptText(NFKInferenceRequest(inputs: [NFKInputMessages: messages], parameters: [:]),
                                        imageTokens: [4, 6, 4], audioTokens: nil)
        XCTAssertTrue(text.contains("<|turn>user\n" + open + "this one<turn|>"))
        XCTAssertTrue(text.contains("<|turn>user\n" + wide + open + "and these<turn|>"))

        let unstated = try model.promptText(NFKInferenceRequest(inputs: [NFKInputPrompt: "both"], parameters: [:]),
                                            imageTokens: [4, 6], audioTokens: nil)
        XCTAssertTrue(unstated.contains("<|turn>user\n" + open + wide + "both<turn|>"))
        XCTAssertThrowsError(try model.promptText(NFKInferenceRequest(inputs: [NFKInputMessages: messages], parameters: [:]),
                                                  imageTokens: [4, 6], audioTokens: nil), "the counts state three images")
    }

    // Two images in one request answer as the chain fed both images' soft tokens in order, and a follow-up about
    // the same two images continues the conversation past both.
    func testTwoImagesAnswerAsTheirSoftTokensInOrder() throws {
        try requireMLXRuntime()
        let model = try model()
        let backend = NFKMLXGemmaLanguage.multimodalBackend(model)
        let first = NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)
        let second = NFKMLXFluxControlNetBackendTests.plate(width: 12, height: 8)
        func run(_ messages: [[String: Any]], reuse: Bool = true) throws -> (text: String, cached: Int, input: Int) {
            let result = try backend.runInference(for: NFKInferenceRequest(
                inputs: [NFKInputMessages: messages, NFKInputImage: first, NFKInputImages: [second]],
                parameters: [NFKParameterMaxTokens: 3, NFKParameterTemperature: 0, NFKParameterConversationKey: "two",
                             NFKMLXGenerationParameterKey.reusesPromptCache: reuse]))
            let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
            return (result.output(forKey: NFKOutputText) as? String ?? "", usage[NFKUsageCachedTokens] ?? -1,
                    usage[NFKUsageInputTokens] ?? -1)
        }
        let opening: [[String: Any]] = [["role": "user", "content": "what are they"]]
        let answered = try run(opening, reuse: false)

        let soft = concatenated([try model.visionSoftTokens(first), try model.visionSoftTokens(second)], axis: 0)
        let text = try model.promptText(NFKInferenceRequest(inputs: [NFKInputMessages: opening], parameters: [:]),
                                        imageTokens: [4, 6], audioTokens: nil)
        let tokens = model.tokenizer.encode(text)
        XCTAssertEqual(tokens.count, answered.input)
        var sequence = tokens
        for _ in 0 ..< 3 {
            let (embeddings, ids) = model.chain.fusedEmbeddings(tokens: sequence, visionSoftTokens: soft, audioSoftTokens: nil)
            let logits = model.decoder.logits(fromEmbeddings: embeddings, tokens: ids)
            let next = logits[0, -1].argMax().item(Int.self)
            if next == model.tokenizer.id(forToken: "<turn|>") || next == model.tokenizer.id(forToken: "<eos>") {
                break
            }
            sequence.append(next)
        }
        XCTAssertEqual(answered.text, model.tokenizer.decode(Array(sequence[tokens.count...]), skipSpecial: true))

        _ = try run(opening)
        let followUp = opening + [["role": "assistant", "content": answered.text], ["role": "user", "content": "and now"]]
        let continued = try run(followUp)
        XCTAssertGreaterThan(continued.cached, 10, "the follow-up keeps both images' positions")
        XCTAssertEqual(continued.text, try run(followUp, reuse: false).text)
    }

    // The soft tokens past a held prefix run the tower only from the image the prefix ends in.
    func testTheSoftTokensPastAHeldPrefixStartInTheImageItEndsIn() throws {
        try requireMLXRuntime()
        let model = try model()
        let images = try [(8, 8), (12, 8), (8, 16)].map {
            try model.preparedImage(NFKMLXFluxControlNetBackendTests.plate(width: $0.0, height: $0.1))
        }
        XCTAssertEqual(images.map(\.count), [4, 6, 8])
        var towered = [Int]()
        let whole = try XCTUnwrap(NFKMLXGemma4MultimodalBackend.softTokens(of: images, after: 0) {
            towered.append($0.count); return model.chain.visionSoftTokens(prepared: $0)
        })
        XCTAssertEqual(whole.dim(0), 18)
        towered = []
        let tail = try XCTUnwrap(NFKMLXGemma4MultimodalBackend.softTokens(of: images, after: 7) {
            towered.append($0.count); return model.chain.visionSoftTokens(prepared: $0)
        })
        XCTAssertEqual(towered, [6, 8], "the first image is held whole")
        XCTAssertEqual(tail.dim(0), 11)
        XCTAssertEqual(abs(tail - whole[7...]).max().item(Float.self), 0)
        XCTAssertNil(NFKMLXGemma4MultimodalBackend.softTokens(of: images, after: 18) { _ in XCTFail(); return nil })
    }

    func testAClipForAReleaseWithoutAnAudioTowerIsRefused() throws {
        try requireMLXRuntime()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemma4mm-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXWaveFile.write(samples: [Float](repeating: 0.1, count: 1600), sampleRate: 16_000, to: url)
        let clip = NFKAudioAsset(fileURL: url, durationSeconds: 0.1, sampleRate: 16_000, channelCount: 1)
        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model())
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "what is it", NFKInputAudio: clip], parameters: [NFKParameterMaxTokens: 1])))
    }

    func testARequestWithoutAPromptIsRefused() throws {
        try requireMLXRuntime()
        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model())
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)], parameters: [:])))
    }

    func testAVideoSamplesTheReleasedProcessorsFrames() {
        XCTAssertEqual(NFKMLXGemma4Video.frameIndices(total: 40, count: 32),
                       [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18,
                        20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37, 38])
        XCTAssertEqual(NFKMLXGemma4Video.frameIndices(total: 32, count: 32), Array(0 ..< 32))
        XCTAssertEqual(NFKMLXGemma4Video.frameIndices(total: 3, count: 32), [0, 1, 2], "a short video gives every frame")
        XCTAssertEqual(NFKMLXGemma4Video.frameIndices(total: 3999, count: 32).count, 32)
    }

    func testAFramesTimestampIsFlooredToTheSecond() {
        XCTAssertEqual(NFKMLXGemma4Video.timestamp(frame: 0, framesPerSecond: 4), "00:00")
        XCTAssertEqual(NFKMLXGemma4Video.timestamp(frame: 7, framesPerSecond: 4), "00:01")
        XCTAssertEqual(NFKMLXGemma4Video.timestamp(frame: 95, framesPerSecond: nil), "00:03", "24 frames a second by default")
        XCTAssertEqual(NFKMLXGemma4Video.timestamp(frame: 3_659, framesPerSecond: 1), "60:59")
    }

    func testAVideoFramesBytesAreDividedBy255() throws {
        try requireMLXRuntime()
        var processor = NFKMLXGemma4ImageProcessor(patchSize: 4, poolingKernelSize: 1, maxSoftTokens: 4)
        let image = NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)
        let multiplied = processor.process(image).pixelValues
        processor.dividesBytes = true
        let divided = processor.process(image).pixelValues
        let bytes = (multiplied * 255).round()
        XCTAssertEqual(abs(divided - bytes / 255).max().item(Float.self), 0)
        XCTAssertEqual(abs(multiplied - bytes * NFKMLXGemma4ImageProcessor.rescale).max().item(Float.self), 0)
    }

    func testAVideosFramesFollowTheFirstUserTurnsImagesBehindTheirTimestamps() throws {
        try requireMLXRuntime()
        let model = try model()
        let plate = NFKMLXFluxControlNetBackendTests.plate(width: 8, height: 8)
        let video = try model.preparedVideo(NFKGemma4Clip(frames: [plate, plate], indices: [0, 30], framesPerSecond: nil))
        XCTAssertEqual(video.timestamps, ["00:00", "00:01"])
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "what is it"], parameters: [:])
        let text = try model.promptText(request, imageTokens: [4], audioTokens: nil, video: video)
        let frame = "<|image>" + String(repeating: "<|video|>", count: video.frames[0].count) + "<image|>"
        let image = "<|image>" + String(repeating: "<|image|>", count: 4) + "<image|>"
        XCTAssertTrue(text.hasPrefix("<bos><|turn>user\n" + image + "00:00 " + frame + " 00:01 " + frame + "what is it"), text)
        let tokens = model.tokenizer.encode(text)
        XCTAssertEqual(tokens.filter { $0 == Self.videoToken }.count, 2 * video.frames[0].count)
        XCTAssertNil(model.chain.mediaBlocks(of: tokens), "the tiny decoder attends causally")
    }

    func testAVideoFileBecomesAReply() throws {
        try requireMLXRuntime()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemma4video-\(UUID().uuidString).mp4")
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        let frames = (0 ..< 10).map { _ in NFKMLXFluxControlNetBackendTests.plate(width: 64, height: 64) }
        try NFKMLXVideoFile.write(frames, framesPerSecond: 5, to: url)
        let clip = try NFKMLXGemma4Video.frames(of: url) { NFKMLXGemma4Video.frameIndices(total: $0, count: 4) }
        XCTAssertEqual(clip.indices, [0, 2, 5, 7])
        XCTAssertEqual(clip.frames.count, 4)
        XCTAssertEqual(clip.framesPerSecond ?? 0, 5, accuracy: 0.01)

        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model())
        let result = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "what is it", NFKInputVideo: NFKVideoAsset(fileURL: url)],
            parameters: [NFKParameterMaxTokens: 2, NFKParameterVideoFrameCount: 4]))
        let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
        XCTAssertGreaterThan(usage[NFKUsageInputTokens] ?? 0, 4 * 4, "four frames of placeholders")
    }

    // The probe reads each input's soft tokens averaged and normalized, so pictures that differ embed apart.
    func testAPictureProbeTrainsOverThePooledSoftTokensAndAnswersThroughABackend() throws {
        try requireMLXRuntime()
        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model())
        let images = (0 ..< 6).map { NFKMLXCLIPProbeTests.patterned(32, seed: $0, vertical: $0 % 2 == 0) }
        let cached = try backend.imageEmbeddings(for: images)
        XCTAssertEqual(cached.shape, [6, backend.embeddingDimensions])
        for norm in sqrt((cached * cached).sum(axis: -1)).asArray(Float.self) {
            XCTAssertEqual(norm, 1, accuracy: 1e-5)
        }
        XCTAssertGreaterThan(abs(cached[0] - cached[1]).max().item(Float.self), 1e-4, "two pictures embed apart")

        let probe = NFKMLXEmbeddingProbe(embedDimensions: backend.embeddingDimensions, classCount: 2)
        let labels = MLXArray((0 ..< 6).map { Int32($0 % 2) })
        let history = try NFKMLXEmbeddingProbe.train(probe, embeddings: cached, labels: labels,
                                                     optimizer: AdamW(learningRate: 5e-2), steps: 100)
        XCTAssertLessThan(history.last!, history.first!)

        let classifier = try backend.imageProbeBackend(probe: probe, labels: ["vertical", "horizontal"])
        XCTAssertEqual(classifier.supportedInputKeys, [NFKInputImage])
        let ranked = try XCTUnwrap(try classifier.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: images[0]]))
            .classifications)
        let expected = softmax(probe(cached[0 ..< 1]), axis: -1).asArray(Float.self)
        XCTAssertEqual(ranked.first { $0.classIndex == 0 }?.confidence ?? -1, Double(expected[0]), accuracy: 1e-5)
        XCTAssertThrowsError(try backend.imageProbeBackend(
            probe: NFKMLXEmbeddingProbe(embedDimensions: backend.embeddingDimensions + 1, classCount: 2)))
    }

    func testARecordingProbeSavedAndReloadedAnswersThroughTheBackendsFactory() throws {
        try requireMLXRuntime()
        let backend = NFKMLXGemmaLanguage.multimodalBackend(try model(audio: true))
        let tones = [220, 330, 440, 660].map { frequency in
            (0 ..< 8_000).map { Float(0.3 * sin(2 * Double.pi * Double(frequency) * Double($0) / 16_000)) }
        }
        let cached = try backend.audioEmbeddings(for: tones)
        XCTAssertEqual(cached.shape, [4, backend.embeddingDimensions])
        XCTAssertGreaterThan(abs(cached[0] - cached[3]).max().item(Float.self), 1e-4, "two recordings embed apart")
        let probe = NFKMLXEmbeddingProbe(embedDimensions: backend.embeddingDimensions, classCount: 2)
        try NFKMLXEmbeddingProbe.train(probe, embeddings: cached, labels: MLXArray([Int32(0), 0, 1, 1]),
                                       optimizer: AdamW(learningRate: 5e-2), steps: 50)

        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemma4-probe-\(UUID().uuidString).safetensors")
        let wave = FileManager.default.temporaryDirectory.appendingPathComponent("gemma4-probe-\(UUID().uuidString).wav")
        defer {
            try? FileManager.default.removeItem(at: url)
            try? FileManager.default.removeItem(at: wave)
        }
        try NFKMLXWeights.save(probe, to: url)
        try NFKMLXWaveFile.write(samples: tones[2], sampleRate: 16_000, to: wave)
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: NFKAudioAsset(fileURL: wave, durationSeconds: 0.5,
                                                                                sampleRate: 16_000, channelCount: 1)])
        let reloaded = try backend.audioProbeBackend(probeURL: url, labels: ["low", "high"])
        XCTAssertEqual(reloaded.supportedInputKeys, [NFKInputAudio])
        let actual = try XCTUnwrap(try reloaded.runInference(for: request).classifications)
        let expected = try XCTUnwrap(try backend.audioProbeBackend(probe: probe).runInference(for: request).classifications)
        XCTAssertEqual(actual.map(\.classIndex), expected.map(\.classIndex))
        for (a, e) in zip(actual, expected) {
            XCTAssertEqual(a.confidence, e.confidence, accuracy: 1e-6)
        }
        XCTAssertThrowsError(try backend.audioProbeBackend(probe: probe).runInference(
            for: NFKInferenceRequest(inputs: [NFKInputAudio: Data([1, 2, 3])])), "bytes that are no WAV file")
    }
}
