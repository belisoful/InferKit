//
//  NFKMLXToolCallingLiveTests.swift
//  InferKitMLXTests
//
//  Released models calling a tool through NFKToolLoop, one per call syntax the shipped templates
//  write: Qwen3 (Hermes JSON), Qwen3.5 (XML parameters), gpt-oss (harmony), Qwen3-VL (Hermes JSON)
//  through the vision chat backend, Phi-4-multimodal (Phi-4-mini's JSON list), Mistral Small 3
//  (`[TOOL_CALLS]` and a JSON list, through the built-in v7 tool template), and Pixtral 12B (the same
//  syntax through the built-in v3 tool template and the vision chat backend), Gemma 3 4B (a pythonic list,
//  through the built-in Gemma 3 tool template, with the 1B held to its choice of tool), and FunctionGemma (its call
//  tokens). Each test is gated on its
//  release's key in ~/.inferkit-validation.json and skips without it.
//

import XCTest
import InferKit
@testable import InferKitMLX

final class NFKMLXToolCallingLiveTests: XCTestCase {

    override func setUpWithError() throws {
        try super.setUpWithError()
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private lazy var config: [String: String] = {
        var merged = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { merged[$0.key] = $0.value }
        }
        return merged
    }()

    private func release(_ key: String) throws -> URL {
        guard let path = config[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key) to the release directory")
        }
        return URL(fileURLWithPath: path)
    }

    /// Runs one weather question through a loop over `model` and returns the result, the arguments each call
    /// passed, and the invocations.
    private func runTheWeatherQuestion(_ model: any NFKInferenceBackend, name: String, parameters: [String: Any])
        throws -> (result: NFKInferenceResult, calls: [[String: Any]], invocations: [NFKToolInvocation]) {
        var calls: [[String: Any]] = []
        let weather = NFKInferenceTool(name: "get_weather",
                                       description: "Current weather in a city. Use it when the user asks about the weather now. Returns the temperature and the sky.",
                                       parameters: ["type": "object",
                                                    "properties": ["city": ["type": "string", "description": "The city name."]],
                                                    "required": ["city"]],
                                       handler: { arguments, _ in
            calls.append(arguments)
            return NFKToolResult(text: "18 C and clear skies")
        })
        let loop = NFKToolLoop(backend: model, tools: [weather])
        loop.maximumTurns = 3
        let request = NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": "What is the weather in Paris right now?"]]],
                                          parameters: parameters, outputModality: .text)
        let started = Date()
        let result = try loop.runInference(for: request)
        let invocations = result.output(forKey: NFKOutputToolInvocations) as? [NFKToolInvocation] ?? []
        print(String(format: "VALIDATION tool loop %@: %d calls %@ in %.1f s; answer: %@", name, invocations.count,
                     calls.description, Date().timeIntervalSince(started), result.text ?? "<none>"))
        return (result, calls, invocations)
    }

    /// Runs one weather question through a loop over `model`, then checks the call and the answer.
    private func assertTheModelCallsTheWeatherTool(_ model: any NFKInferenceBackend, name: String,
                                                   parameters: [String: Any]) throws {
        let (result, calls, invocations) = try runTheWeatherQuestion(model, name: name, parameters: parameters)
        XCTAssertEqual(invocations.first?.toolName, "get_weather", "\(name) called the tool")
        XCTAssertTrue((calls.first?["city"] as? String)?.lowercased().contains("paris") ?? false, "\(name) asked about Paris: \(calls)")
        XCTAssertFalse(invocations.first?.result.isError ?? true, "\(name)'s arguments met the schema")
        XCTAssertTrue(result.text?.contains("18") ?? false, "\(name) answered from the tool's result: \(result.text ?? "")")
        XCTAssertNil(result.output(forKey: NFKOutputToolTurnLimitReached))
    }

    func testQwen3CallsAToolInHermesJSON() throws {
        let model = try NFKMLXLanguage.backend(directoryURL: try release("IK_VAL_QWEN3_1_7B"))
        try assertTheModelCallsTheWeatherTool(model, name: "qwen3-1.7B",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 256,
                                                           NFKParameterReasoningEffort: NFKReasoningEffortLight])
    }

    func testQwen35CallsAToolInXMLParameters() throws {
        let model = try NFKMLXHybridLanguage.backend(directoryURL: try release("IK_VAL_QWEN3_5_2B"))
        try assertTheModelCallsTheWeatherTool(model, name: "qwen3.5-2B",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 160])
    }

    func testQwen3VLCallsAToolInHermesJSON() throws {
        let model = try NFKMLXQwen3VL.backend(directoryURL: try release("IK_VAL_QWEN3_VL"))
        try assertTheModelCallsTheWeatherTool(model, name: "qwen3-vl-2B",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 128])
    }

    // The released bfloat16 model, about 9.4 GB resident, through its `<|tool_call|>` list and the answer's
    // `<|tool_response|>` turn.
    func testPhi4MultimodalCallsAToolInItsJSONList() throws {
        let model = try NFKMLXPhi4MM.backend(directoryURL: try release("IK_VAL_PHI4MM"))
        try assertTheModelCallsTheWeatherTool(model, name: "phi-4-multimodal",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 128])
    }

    /// The release is 47 GB at bfloat16, so the test quantizes its layers to 4 bits as it loads.
    func testMistralSmall3CallsAToolInItsJSONList() throws {
        let model = try NFKMLXLanguage.backend(directoryURL: try release("IK_VAL_MISTRAL_SMALL"),
                                               loadOptions: NFKMLXLoadOptions([NFKModelLoadOptionQuantizationBits: 4]))
        try assertTheModelCallsTheWeatherTool(model, name: "mistral-small-24b-instruct-2501",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 128])
    }

    /// The release is 25 GB at bfloat16, so the test packs the decoder to 8 bits as it reads it. The release's
    /// template renders no tools, so the request renders through the built-in Mistral v3 template.
    func testPixtralCallsAToolInItsJSONList() throws {
        let directory = try release("IK_VAL_PIXTRAL")
        let decoder = NFKMLXLanguageNet(try NFKMLXPixtral.decoderConfiguration(directoryURL: directory))
        let packing = try NFKMLXReadQuantization.prepare(decoder, bits: 8, groupSize: 64)
        try NFKMLXWeights.apply(NFKMLXReleaseWeights.materializedArrays(
            inDirectory: directory, precision: .checkpoint,
            remap: { $0.hasPrefix("language_model.") ? String($0.dropFirst("language_model.".count)) : nil },
            expand: { packing.expand($0, $1) }), to: decoder)
        let model = NFKMLXPixtral(visionNet: try NFKMLXPixtral.visionNet(directoryURL: directory),
                                  connector: try NFKMLXPixtral.connector(directoryURL: directory), decoder: decoder,
                                  tokenizer: try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: directory)),
                                  endTokens: [2], processor: NFKMLXPixtralImageProcessor())
        model.releaseDirectoryURL = directory
        model.releaseTemplate = NFKMLXVisionTemplate(directoryURL: directory)
        try assertTheModelCallsTheWeatherTool(model.inferenceBackend(), name: "pixtral-12b",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 128])
    }

    /// Gemma 3's templates render no tools, so the request renders through the built-in pythonic tool template.
    ///
    /// @discussion The 1B model chooses the tool and the city but does not always write a list the pythonic reader
    /// takes: greedy, it writes `["get_weather(city="Paris")]`, a stray quote before the call's name. The test holds
    /// it to the choice, a read call of `get_weather` for Paris or that call's name and city in the reply. The 4B
    /// and FunctionGemma tests hold the full loop.
    func testGemma3_1BChoosesTheToolInAPythonicList() throws {
        let model = try NFKMLXGemma3.backend(directoryURL: try release("IK_VAL_GEMMA3_1B"))
        let (result, calls, invocations) = try runTheWeatherQuestion(model, name: "gemma-3-1b-it",
                                                                     parameters: [NFKParameterTemperature: 0,
                                                                                  NFKParameterMaxTokens: 96])
        if let invocation = invocations.first {
            XCTAssertEqual(invocation.toolName, "get_weather")
            XCTAssertTrue((calls.first?["city"] as? String)?.lowercased().contains("paris") ?? false, "\(calls)")
        } else {
            let reply = result.text ?? ""
            XCTAssertTrue(reply.contains("get_weather("), "gemma-3-1b-it chose the tool: \(reply)")
            XCTAssertTrue(reply.lowercased().contains("paris"), "gemma-3-1b-it asked about Paris: \(reply)")
        }
    }

    /// The multimodal release at its released bfloat16, about 8.6 GB resident.
    func testGemma3_4BCallsAToolInAPythonicList() throws {
        let model = try NFKMLXGemma3.backend(directoryURL: try release("IK_VAL_GEMMA3_4B"), precision: .checkpoint)
        try assertTheModelCallsTheWeatherTool(model, name: "gemma-3-4b-it",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 96])
    }

    /// FunctionGemma's own template declares the tool in a developer turn, and the model answers in its call tokens.
    func testFunctionGemmaCallsAToolInItsCallTokens() throws {
        let model = try NFKMLXGemma3.backend(directoryURL: try release("IK_VAL_FUNCTIONGEMMA_270M"))
        try assertTheModelCallsTheWeatherTool(model, name: "functiongemma-270m-it",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 96])
    }

    func testGptOssCallsAToolInHarmony() throws {
        let model = try NFKMLXLanguage.backend(directoryURL: try release("IK_VAL_GPT_OSS"))
        try assertTheModelCallsTheWeatherTool(model, name: "gpt-oss-20b",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 384,
                                                           NFKParameterReasoningEffort: NFKReasoningEffortLight])
    }
}
