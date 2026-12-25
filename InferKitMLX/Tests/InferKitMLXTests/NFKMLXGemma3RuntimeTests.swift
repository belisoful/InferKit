//
//  NFKMLXGemma3RuntimeTests.swift
//  InferKitMLXTests
//
//  Weight-free tests for what the Gemma 3 backend takes from the shared runtime: several images and their
//  pan-and-scan crops, the chunked prefill, the quantized cache, the output constraints, the tool syntaxes and
//  the built-in tool template, and the looped depth.
//

import CoreGraphics
import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXGemma3RuntimeTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        // Clearing the cache reaches MLX's runtime, which needs a Metal library it can find.
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: Fixtures

    private func tokenizer(extra: [String: Int] = [:]) throws -> NFKMLXGemmaTokenizer {
        var vocabulary: [String: Int] = ["<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3]
        for (index, piece) in ["\u{2581}", "H", "i", "\n", "u", "s", "e", "r", "m", "o", "d", "l", "\n\n"].enumerated() {
            vocabulary[piece] = 10 + index
        }
        vocabulary.merge(extra) { $1 }
        let added: [[String: Any]] = [
            ["id": 2, "content": "<bos>", "special": true],
            ["id": 105, "content": "<start_of_turn>", "special": true],
            ["id": 106, "content": "<end_of_turn>", "special": true],
            ["id": 255_999, "content": "<start_of_image>", "special": true],
            ["id": 256_000, "content": "<end_of_image>", "special": true],
            ["id": 262_144, "content": "<image_soft_token>", "special": true],
        ]
        let json: [String: Any] = ["model": ["vocab": vocabulary, "merges": [["\n", "\n"]], "unk_token": "<unk>"],
                                   "added_tokens": added]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemma3-rt-tok-\(UUID().uuidString).json")
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        return try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
    }

    private func textModel(_ configuration: NFKMLXGemma3Configuration = .tiny) throws -> NFKMLXGemma3Model {
        try requireMLXRuntime()
        return NFKMLXGemma3Model(decoder: NFKMLXGemma3Net(configuration), vision: nil, projector: nil,
                                 tokenizer: try tokenizer(), tokens: NFKMLXGemma3Tokens(tokensPerImage: 3), chatTemplate: nil)
    }

    /// The tiny decoder with a vision tower and a random projector: a 64-pixel image is a 4 × 4 patch grid
    /// pooled to four soft tokens.
    private func visionModel() throws -> NFKMLXGemma3Model {
        try requireMLXRuntime()
        MLXRandom.seed(13)
        let projector = NFKMLXGemma3MultimodalProjector(visionHidden: 32, textHidden: 64, patchesPerSide: 4, tokensPerImage: 4)
        projector.update(parameters: ModuleParameters.unflattened([("mm_input_projection_weight",
                                                                    MLXRandom.normal([32, 64]) * 0.2)]))
        return NFKMLXGemma3Model(decoder: NFKMLXGemma3Net(.tiny), vision: NFKMLXGemma3VisionNet(.tiny), projector: projector,
                                 tokenizer: try tokenizer(), tokens: NFKMLXGemma3Tokens(tokensPerImage: 4),
                                 chatTemplate: nil)
    }

    /// A `width` × `height` image whose pixels follow `seed`.
    private func picture(seed: Int, width: Int = 64, height: Int = 64) -> CGImage {
        var bytes = (0 ..< width * height * 4).map { UInt8(truncatingIfNeeded: ($0 * 31 + seed * 97) % 253) }
        for pixel in 0 ..< width * height { bytes[pixel * 4 + 3] = 255 }
        let context = CGContext(data: &bytes, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        return context.makeImage()!
    }

    private var greedy: NFKMLXGenerationOptions {
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = 4
        options.stopTokens = [-1]
        return options
    }

    /// One reply token by default: the tiny window is 4, so the next turn may roll back one position and keep
    /// its cache; two would leave the window short and start over
    /// (`testARollbackThatWouldLeaveTheWindowShortStartsOver`).
    private func run(_ backend: NFKMLXGemma3Backend, _ inputs: [String: Any],
                     _ parameters: [String: Any] = [:]) throws -> NFKInferenceResult {
        var all: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 1]
        all.merge(parameters) { $1 }
        return try backend.runInference(for: NFKInferenceRequest(inputs: inputs, parameters: all))
    }

    private func cachedTokens(_ result: NFKInferenceResult) throws -> Int {
        try XCTUnwrap((result.output(forKey: NFKOutputUsage) as? [String: Int])?[NFKUsageCachedTokens])
    }

    // MARK: Pan and scan

    func testPanAndScanCutsAsTheReferenceProcessorDoes() {
        let pas = NFKMLXGemma3PanAndScan()
        func cuts(_ width: Int, _ height: Int) -> [[Int]] {
            pas.crops(width: width, height: height).map { [$0.x, $0.y, $0.width, $0.height] }
        }
        XCTAssertEqual(cuts(800, 300), [[0, 0, 267, 300], [267, 0, 267, 300], [534, 0, 266, 300]],
                       "the ratio rounded half up, each crop the width over the count rounded up")
        XCTAssertEqual(cuts(1000, 400), [[0, 0, 334, 400], [334, 0, 334, 400], [668, 0, 332, 400]])
        XCTAssertEqual(cuts(400, 1100), [[0, 0, 400, 367], [0, 367, 400, 367], [0, 734, 400, 366]], "a portrait cuts down")
        XCTAssertEqual(cuts(2000, 300).count, 4, "seven by the ratio, held to four")
        XCTAssertEqual(cuts(500, 500), [], "a square stays whole")
        XCTAssertEqual(cuts(590, 500), [], "a ratio under 1.2 stays whole")
        XCTAssertEqual(cuts(300, 200), [], "crops under 256 pixels leave the image whole")
    }

    func testPanAndScanSpellsEachCropAsTheProcessorDoes() throws {
        let model = try textModel()
        let sequence = model.imageSequenceText
        XCTAssertEqual(model.imageText(crops: 0), sequence)
        XCTAssertEqual(model.imageText(crops: 2),
                       "Here is the original image \(sequence) and here are some crops to help you see better "
                       + sequence + " " + sequence)
        let ids = model.promptTokens("Hi", imageCount: 2, crops: [2, 0])
        XCTAssertEqual(ids.filter { $0 == model.tokens.imageSoftToken }.count, 4 * model.tokens.tokensPerImage,
                       "the first image and its two crops, then the second image")
        XCTAssertEqual(Set(try XCTUnwrap(model.blockIds(for: ids))), [-1, 0, 1, 2, 3], "every run its own block")
    }

    func testAPanAndScanRequestReadsTheCrops() throws {
        let backend = NFKMLXGemma3Backend(model: try visionModel(), identifier: "tiny")
        let wide = picture(seed: 4, width: 800, height: 300)
        func count(_ parameters: [String: Any]) throws -> Int {
            try backend.tokenCount(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "Hi", NFKInputImage: wide],
                                                            parameters: parameters)).intValue
        }
        let whole = try count([:])
        XCTAssertGreaterThan(try count([NFKMLXGenerationParameterKey.panAndScan: true]), whole + 3 * 4,
                             "three crops of four soft tokens, and the words introducing them")
        XCTAssertNoThrow(try run(backend, [NFKInputPrompt: "Hi", NFKInputImage: wide],
                                 [NFKMLXGenerationParameterKey.panAndScan: true]))
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKMLXGenerationParameterKey.panAndScan))
        let text = NFKMLXGemma3Backend(model: try textModel(), identifier: "text")
        XCTAssertFalse(text.supportedParameterKeys.contains(NFKMLXGenerationParameterKey.panAndScan))
        XCTAssertFalse(text.supportedInputKeys.contains(NFKInputImages))
    }

    // MARK: Several images

    func testEachMessageTakesTheImagesItCarries() throws {
        let model = try textModel()
        let messages: [[String: Any]] = [
            ["role": "user", "content": "Hi"],
            ["role": "assistant", "content": "use"],
            ["role": "user", "content": "Hi"],
        ]
        let ids = try model.chatTokens(messages: messages, imageCounts: [1, 0, 2])
        let soft = model.tokens.imageSoftToken
        let runs = try XCTUnwrap(model.blockIds(for: ids))
        XCTAssertEqual(Set(runs), [-1, 0, 1, 2])
        let firstImage = try XCTUnwrap(ids.firstIndex(of: soft))
        let modelTurn = try XCTUnwrap(ids.firstIndex(of: 18)) // "m", opening the model turn's role
        XCTAssertLessThan(firstImage, modelTurn, "the first turn's image")
        XCTAssertGreaterThan(try XCTUnwrap(runs.firstIndex(of: 1)), modelTurn, "the last turn's two images")
        XCTAssertEqual(try NFKMLXGemma3Backend.imageCounts(of: messages, total: 2), [0, 0, 2],
                       "where no message states a count, every image belongs to the last user turn")
        let stated = messages.enumerated().map { index, message -> [String: Any] in
            var message = message
            message[NFKMessageMetadataKey] = ["imageCount": index == 0 ? 1 : (index == 2 ? 1 : 0)]
            return message
        }
        XCTAssertEqual(try NFKMLXGemma3Backend.imageCounts(of: stated, total: 2), [1, 0, 1])
    }

    func testSeveralImagesKeepTheirPositionsUnderEachDigest() throws {
        let backend = NFKMLXGemma3Backend(model: try visionModel(), identifier: "tiny")
        func reply(_ prompt: String, _ seeds: [Int]) throws -> Int {
            try cachedTokens(try run(backend, [NFKInputPrompt: prompt, NFKInputImage: picture(seed: seeds[0]),
                                               NFKInputImages: seeds.dropFirst().map { picture(seed: $0) }]))
        }
        XCTAssertEqual(try backend.tokenCount(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "Hi", NFKInputImage: picture(seed: 1), NFKInputImages: [picture(seed: 2)]],
            parameters: [:])).intValue, 1 + 2 * (4 + 4) + 2, "BOS, two image sequences, then the text")
        XCTAssertEqual(try reply("Hi", [1, 2]), 0)
        let continued = try reply("Hi Hi", [1, 2])
        XCTAssertGreaterThan(continued, 2 * 4, "both images' positions continue")
        XCTAssertLessThan(try reply("Hi Hi", [1, 3]), continued, "another second image parts at its first position")
    }

    // MARK: Chunked prefill and the quantized cache

    func testAChunkedPrefillAnswersAsOnePassAndKeepsAnImageWhole() throws {
        let model = try visionModel()
        let images = try model.preparedImages([picture(seed: 1), picture(seed: 2)], panAndScan: nil).images
        let ids = model.promptTokens("Hi Hi", imageCount: 2)
        let whole = try model.generate(tokens: ids, images: images, options: greedy, promptCache: nil) { _ in true }
        for chunk in [1, 2, 3, 5] {
            var options = greedy
            options.prefillChunkSize = chunk
            XCTAssertEqual(try model.generate(tokens: ids, images: images, options: options, promptCache: nil) { _ in true },
                           whole, "chunks of \(chunk), none ending inside an image")
        }
    }

    func testAQuantizedCacheServesOnlyRequestsThatQuantize() throws {
        // MLX quantizes in groups of 32, 64, or 128, so the head is widened to hold one group.
        var configuration = NFKMLXGemma3Configuration.tiny
        configuration.headDimensions = 32
        let backend = NFKMLXGemma3Backend(model: try textModel(configuration), identifier: "tiny")
        let quantized: [String: Any] = [NFKMLXGenerationParameterKey.cacheQuantizationBits: 8,
                                        NFKMLXGenerationParameterKey.cacheQuantizationGroupSize: 32,
                                        NFKParameterConversationKey: "a"]
        XCTAssertEqual(try cachedTokens(try run(backend, [NFKInputPrompt: "Hi"], [NFKParameterConversationKey: "a"])), 0)
        XCTAssertEqual(try cachedTokens(try run(backend, [NFKInputPrompt: "Hi Hi"], quantized)), 0,
                       "a full-precision cache does not serve a quantized run")
        XCTAssertGreaterThanOrEqual(try cachedTokens(try run(backend, [NFKInputPrompt: "Hi Hi Hi"], quantized)), 3)
        for (bits, groupSize) in [(8, 64), (8, 16), (7, 32)] {
            XCTAssertThrowsError(try run(backend, [NFKInputPrompt: "Hi"],
                                         [NFKMLXGenerationParameterKey.cacheQuantizationBits: bits,
                                          NFKMLXGenerationParameterKey.cacheQuantizationGroupSize: groupSize]),
                                 "\(bits)-bit groups of \(groupSize) over a head dimension of 32 fail the request")
        }
        for key in [NFKMLXGenerationParameterKey.cacheQuantizationBits, NFKMLXGenerationParameterKey.prefillChunkSize,
                    NFKMLXGenerationParameterKey.contextWindow, NFKMLXGenerationParameterKey.chatTemplate,
                    NFKParameterJSONSchema, NFKParameterChoices, NFKParameterTools] {
            XCTAssertTrue(backend.supportedParameterKeys.contains(key), key)
        }
    }

    // MARK: Output constraints

    func testTheChoicesHoldTheReply() throws {
        let backend = NFKMLXGemma3Backend(model: try textModel(), identifier: "tiny")
        for seed in 0 ..< 3 {
            let result = try run(backend, [NFKInputPrompt: "Hi"],
                                 [NFKParameterChoices: ["Hi", "use"], NFKParameterTemperature: 1, NFKParameterSeed: seed,
                                  NFKParameterMaxTokens: 8])
            XCTAssertTrue(["Hi", "use"].contains(result.output(forKey: NFKOutputText) as? String ?? ""),
                          "seed \(seed): \(String(describing: result.output(forKey: NFKOutputText)))")
        }
        XCTAssertThrowsError(try run(backend, [NFKInputPrompt: "Hi"], [NFKParameterJSONSchema: "not an object"]))
    }

    func testTheBackendTakesStopSequencesAndARepetitionPenalty() throws {
        try requireMLXRuntime()
        let extra = Dictionary(uniqueKeysWithValues: "abcfghjknpqtvwxyz".enumerated().map { (String($1), 40 + $0) })
        MLXRandom.seed(17)
        let model = NFKMLXGemma3Model(decoder: try textModel().decoder, vision: nil, projector: nil,
                                      tokenizer: try tokenizer(extra: extra), tokens: NFKMLXGemma3Tokens(tokensPerImage: 3),
                                      chatTemplate: nil)
        let backend = NFKMLXGemma3Backend(model: model, identifier: "tiny")
        let inputs: [String: Any] = [NFKInputPrompt: "Hi"]
        try NFKMLXReplyControlTestSupport.checkStopSequences("gemma 3", backend, inputs, length: 48)
        try NFKMLXReplyControlTestSupport.checkRepetitionPenaltyValues("gemma 3", backend, inputs)
    }

    // The choice is one character of two byte-fallback tokens, so the first token leaves it unfinished.
    func testAPartialReplyHoldsBackACharacterWhoseBytesAreStillArriving() throws {
        try requireMLXRuntime()
        let model = NFKMLXGemma3Model(decoder: NFKMLXGemma3Net(.tiny), vision: nil, projector: nil,
                                      tokenizer: try tokenizer(extra: ["<0xC3>": 40, "<0xA9>": 41]),
                                      tokens: NFKMLXGemma3Tokens(tokensPerImage: 3), chatTemplate: nil)
        let backend = NFKMLXGemma3Backend(model: model, identifier: "tiny")
        let finished = expectation(description: "finished")
        let partials = NFKMLXPartialTexts()
        let job = backend.submitInferenceJob(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "Hi"],
            parameters: [NFKParameterChoices: ["\u{E9}"], NFKParameterTemperature: 0, NFKParameterMaxTokens: 4]))
        job.progressHandler = { partials.add($0.partialResult?.text) }
        job.completionHandler = { _ in finished.fulfill() }
        wait(for: [finished], timeout: 60)
        XCTAssertEqual(job.result?.text, "\u{E9}")
        XCTAssertFalse(partials.all.contains { $0.contains("\u{FFFD}") }, "\(partials.all)")
    }

    // MARK: Requests a run cannot take

    func testAReleaseTemplateThatDoesNotRenderFailsTheRequest() throws {
        try requireMLXRuntime()
        let model = NFKMLXGemma3Model(decoder: NFKMLXGemma3Net(.tiny), vision: nil, projector: nil, tokenizer: try tokenizer(),
                                      tokens: NFKMLXGemma3Tokens(tokensPerImage: 3), chatTemplate: "{% for %}")
        let backend = NFKMLXGemma3Backend(model: model, identifier: "tiny")
        let messages: [[String: Any]] = [["role": "user", "content": "Hi"]]
        XCTAssertThrowsError(try run(backend, [NFKInputMessages: messages]),
                             "a broken template fails the request rather than prompting in turns built by hand")
        XCTAssertEqual(model.chatTokens(messages: messages), [])
        XCTAssertNoThrow(try run(backend, [NFKInputPrompt: "Hi"]))
    }

    func testTheRequestsValuesAreCheckedBeforeTheRun() throws {
        let backend = NFKMLXGemma3Backend(model: try textModel(), identifier: "tiny")
        let empty = try run(backend, [NFKInputPrompt: "Hi"], [NFKParameterMaxTokens: 0])
        XCTAssertEqual((empty.output(forKey: NFKOutputUsage) as? [String: Int])?[NFKUsageOutputTokens], 0)
        let refused: [(key: String, value: Any)] = [
            (NFKParameterMaxTokens, -1), (NFKParameterTopP, 0), (NFKParameterOutputFormat, "yaml"),
            (NFKMLXGenerationParameterKey.toolCallFormat, "gemma-3"),
        ]
        for (key, value) in refused {
            XCTAssertThrowsError(try run(backend, [NFKInputPrompt: "Hi"], [key: value]), key)
        }
        func count(_ content: Any) throws -> Int {
            let messages: [[String: Any]] = [["role": "user", "content": content]]
            return try backend.tokenCount(for: NFKInferenceRequest(inputs: [NFKInputMessages: messages], parameters: [:])).intValue
        }
        let parts: [[String: Any]] = [["type": "text", "text": "Hi"], ["type": "text", "text": "user"]]
        XCTAssertEqual(try count(parts), try count("Hi\nuser"))
        XCTAssertThrowsError(try count([["type": "image_url"]]))
    }

    // MARK: Tools

    func testThePythonicReaderReadsCallsAndLiterals() throws {
        let reply = #"Sure.\#n[get_weather(city="Paris", days=2), log(on=True, note=None, tags=['a', "b\"c"], extra={"k": 1.5})]"#
        let read = NFKMLXToolCallFormat.pythonic.read(reply, tools: [])
        XCTAssertEqual(read.content, "Sure.")
        XCTAssertEqual(read.calls.map(\.name), ["get_weather", "log"])
        let weather = Dictionary(uniqueKeysWithValues: read.calls[0].arguments.pairs)
        XCTAssertEqual(weather["city"] as? String, "Paris")
        XCTAssertEqual((weather["days"] as? NSNumber)?.intValue, 2)
        XCTAssertEqual(read.calls[1].arguments.pairs.map(\.0), ["on", "note", "tags", "extra"], "in the order written")
        let log = Dictionary(uniqueKeysWithValues: read.calls[1].arguments.pairs)
        XCTAssertEqual((log["on"] as? NSNumber)?.boolValue, true)
        XCTAssertTrue(log["note"] is NSNull)
        XCTAssertEqual(log["tags"] as? [String], ["a", "b\"c"])
        XCTAssertEqual(((log["extra"] as? NFKJinjaOrderedObject)?.pairs.first?.1 as? NSNumber)?.doubleValue, 1.5)

        XCTAssertEqual(NFKMLXToolCallFormat.pythonic.read("[ping()]", tools: []).calls.map(\.name), ["ping"])
        let plain = NFKMLXToolCallFormat.pythonic.read("The list [1, 2] holds numbers.", tools: [])
        XCTAssertEqual(plain.calls.count, 0, "a list of values is not a call")
        XCTAssertEqual(plain.content, "The list [1, 2] holds numbers.")
        XCTAssertNil(NFKMLXToolCallFormat.detected(inChatTemplate: NFKMLXGemma3Model.toolTemplate),
                     "no template is read as pythonic, so the backend names it")
    }

    func testFunctionGemmaCallsReadLikeGemma4sWithItsOwnMarkers() throws {
        let reply = "<start_function_call>call:get_current_weather{location:<escape>Tokyo, Japan<escape>,days:3}"
            + "<end_function_call><start_function_call>call:ping{}<end_function_call>"
        let read = NFKMLXToolCallFormat.functionGemma.read(reply, tools: [])
        XCTAssertEqual(read.calls.map(\.name), ["get_current_weather", "ping"], "parallel calls")
        let arguments = Dictionary(uniqueKeysWithValues: read.calls[0].arguments.pairs)
        XCTAssertEqual(arguments["location"] as? String, "Tokyo, Japan", "the comma inside the escapes is text")
        XCTAssertEqual((arguments["days"] as? NSNumber)?.intValue, 3)
        XCTAssertEqual(NFKMLXToolCallFormat.detected(inChatTemplate: "{{ '<start_function_call>call:' }}"), .functionGemma)
        XCTAssertEqual(NFKMLXToolCallFormat.named("function-gemma") ?? nil, .functionGemma)
        XCTAssertEqual(NFKMLXToolCallFormat.named("pythonic") ?? nil, .pythonic)
    }

    func testTheGemma3ToolTemplateRendersAToolConversation() throws {
        let tools: [[String: Any]] = [["type": "function", "function": ["name": "get_weather"]]]
        let messages: [[String: Any]] = [
            ["role": "system", "content": "Be brief."],
            ["role": "user", "content": "Weather in Paris?"],
            ["role": "assistant", "content": "", "tool_calls": [[
                "id": "c1", "type": "function",
                "function": ["name": "get_weather",
                             "arguments": NFKJinjaOrderedObject(pairs: [("city", "Paris"), ("days", NSNumber(value: 2))])],
            ] as [String: Any]]],
            ["role": "tool", "tool_call_id": "c1", "name": "get_weather", "content": "18 C"],
            ["role": "tool", "tool_call_id": "c2", "name": "get_time", "content": "noon"],
        ]
        let text = try NFKMLXChatTemplateRenderer.render(NFKMLXGemma3Model.toolTemplate, messages: messages,
                                                         addGenerationPrompt: true, bosToken: "<bos>", eosToken: "<eos>",
                                                         tools: tools)
        let instruction = "You can call the functions declared below. To call one or more of them, reply with only a "
            + "Python list of calls, such as [function_name(argument=\"value\"), other_function(count=2)], and write nothing else "
            + "in that reply. When no call is needed, answer normally.\n\nFunctions:\n{\"name\": \"get_weather\"}\n\n"
        XCTAssertEqual(text, "<bos><start_of_turn>user\nBe brief.\n\n" + instruction + "Weather in Paris?<end_of_turn>\n"
                       + "<start_of_turn>model\n[get_weather(city=\"Paris\", days=2)]<end_of_turn>\n"
                       + "<start_of_turn>user\nResult of get_weather: 18 C\nResult of get_time: noon\n<end_of_turn>\n"
                       + "<start_of_turn>model\n")
        let call = NFKMLXToolCallFormat.pythonic.read("[get_weather(city=\"Paris\", days=2)]", tools: []).calls
        XCTAssertEqual(call.first?.arguments.pairs.map(\.0), ["city", "days"], "the template's spelling reads back")
    }

    func testTheBackendOffersToolsThroughTheBuiltInTemplate() throws {
        let backend = NFKMLXGemma3Backend(model: try textModel(), identifier: "tiny")
        let tools: [[String: Any]] = [["name": "ping", "description": "Checks the line.",
                                       "parameters": ["type": "object", "properties": [String: Any]()]]]
        let messages: [[String: Any]] = [["role": "user", "content": "Hi"]]
        let plain = try backend.tokenCount(for: NFKInferenceRequest(inputs: [NFKInputMessages: messages], parameters: [:]))
        let offered = try backend.tokenCount(for: NFKInferenceRequest(inputs: [NFKInputMessages: messages],
                                                                      parameters: [NFKParameterTools: tools]))
        XCTAssertGreaterThan(offered.intValue, plain.intValue, "the declarations join the first user turn")
        let result = try run(backend, [NFKInputMessages: messages], [NFKParameterTools: tools])
        XCTAssertNotNil(result.output(forKey: NFKOutputText))
        XCTAssertTrue(backend.supportedOutputKeys.isSuperset(of: [NFKOutputToolCalls, NFKOutputAssistantMessage]))
    }

    // MARK: Looped depth

    /// Nine layers in three periods of two sliding layers and one full, with a window of 4.
    private var nineLayers: NFKMLXGemma3Configuration {
        NFKMLXGemma3Configuration(hiddenSize: 64, layerCount: 9, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
                                  intermediateSize: 96, vocabularySize: 131, slidingWindow: 4, slidingWindowPattern: 3,
                                  queryPreAttnScalar: 16)
    }

    private let sequence: [Int32] = [3, 17, 41, 9, 60, 22, 5, 33, 48, 12, 7, 29, 51, 2]

    private func largestDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    func testTheLoopedCoreLiesOnWholePeriods() throws {
        try requireMLXRuntime()
        XCTAssertEqual(NFKMLXGemma3Configuration.gemma3_1B.layerPatternPeriod, 6)
        XCTAssertEqual(nineLayers.layerPatternPeriod, 3)
        let net = NFKMLXGemma3Net(nineLayers)
        XCTAssertNoThrow(try net.setLoopedDepth(NFKMLXLoopedDepth(core: 3 ..< 6, passes: 2)))
        XCTAssertThrowsError(try net.setLoopedDepth(NFKMLXLoopedDepth(core: 1 ..< 4, passes: 2)), "off the layer pattern")
        XCTAssertThrowsError(try net.setLoopedDepth(NFKMLXLoopedDepth(core: 0 ..< 3, passes: 2)), "no prelude")
        XCTAssertEqual(net.loopedDepth, NFKMLXLoopedDepth(core: 3 ..< 6, passes: 2), "a refused depth leaves the set one")
        XCTAssertEqual(nineLayers.slotKinds(NFKMLXLoopedDepth(core: 3 ..< 6, passes: 2, cacheMode: .perLoop)).count, 12)
    }

    func testOnePassRunsTheStockStackAndASecondMovesIt() throws {
        try requireMLXRuntime()
        MLXRandom.seed(7)
        let net = NFKMLXGemma3Net(nineLayers)
        eval(net)
        let tokens = MLXArray(sequence).reshaped([1, sequence.count])
        let stock = net(tokens)
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 3 ..< 6, passes: 1))
        XCTAssertTrue(arrayEqual(net(tokens), stock).item(Bool.self), "every logit, bit for bit")
        XCTAssertNil(net.makeCache().loopedDepth)
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 3 ..< 6, passes: 2))
        XCTAssertGreaterThan(largestDifference(net(tokens), stock), 1e-3)
    }

    func testCachedStepsAtALoopedDepthReadTheWholePass() throws {
        try requireMLXRuntime()
        MLXRandom.seed(11)
        let net = NFKMLXGemma3Net(nineLayers)
        eval(net)
        for mode in [NFKMLXLoopCacheMode.perLoop, .lastLoop] {
            try net.setLoopedDepth(NFKMLXLoopedDepth(core: 3 ..< 6, passes: 3, cacheMode: mode))
            let whole = net(MLXArray(sequence).reshaped([1, sequence.count]))
            let cache = net.makeCache()
            XCTAssertNotNil(cache.loopedDepth)
            var stepped = net(MLXArray(Array(sequence.prefix(6))).reshaped([1, 6]), cache: cache)[0..., 5]
            for position in 6 ..< sequence.count {
                if mode == .perLoop {
                    XCTAssertLessThan(largestDifference(stepped, whole[0..., position - 1]), 1e-4,
                                      "\(mode) step at \(position - 1)")
                }
                stepped = net(MLXArray([sequence[position]]).reshaped([1, 1]), cache: cache)[0..., 0]
            }
            XCTAssertEqual(cache.offset, sequence.count)
            if mode == .lastLoop {
                let fresh = net.makeCache()
                let prefill = net(MLXArray(sequence).reshaped([1, sequence.count]), cache: fresh)
                XCTAssertLessThan(largestDifference(prefill[0..., sequence.count - 1], whole[0..., sequence.count - 1]), 1e-4,
                                  "a last-loop prefill from an empty cache is the uncached pass")
            }
        }
    }

    func testTheBackendRunsTheLoopKeysAndKeepsTheirConversationsApart() throws {
        try requireMLXRuntime()
        MLXRandom.seed(19)
        let backend = NFKMLXGemma3Backend(model: try textModel(nineLayers), identifier: "tiny")
        XCTAssertTrue(backend.supportedParameterKeys.isSuperset(of: NFKMLXLoopedDepth.parameterKeys))
        let looped: [String: Any] = [NFKMLXGenerationParameterKey.loopCount: 2, NFKMLXGenerationParameterKey.loopCore: "3-6",
                                     NFKMLXGenerationParameterKey.loopCacheMode: "per-loop", NFKParameterConversationKey: "a"]
        XCTAssertEqual(try cachedTokens(try run(backend, [NFKInputPrompt: "Hi"], looped)), 0)
        XCTAssertGreaterThanOrEqual(try cachedTokens(try run(backend, [NFKInputPrompt: "Hi Hi"], looped)), 3)
        XCTAssertEqual(try cachedTokens(try run(backend, [NFKInputPrompt: "Hi Hi"], [NFKParameterConversationKey: "a"])), 0,
                       "the stock stack does not continue a looped conversation")
        var offPattern = looped
        offPattern[NFKMLXGenerationParameterKey.loopCore] = "1-4"
        XCTAssertThrowsError(try run(backend, [NFKInputPrompt: "Hi"], offPattern))
        var noCore = looped
        noCore[NFKMLXGenerationParameterKey.loopCore] = nil
        XCTAssertThrowsError(try run(backend, [NFKInputPrompt: "Hi"], noCore), "Gemma 3 has no core of its own")
    }
}
