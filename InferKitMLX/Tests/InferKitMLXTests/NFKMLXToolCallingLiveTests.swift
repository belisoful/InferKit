//
//  NFKMLXToolCallingLiveTests.swift
//  InferKitMLXTests
//
//  Released models calling a tool through NFKToolLoop, one per call syntax the shipped templates
//  write: Qwen3 (Hermes JSON), Qwen3.5 (XML parameters), gpt-oss (harmony), Qwen3-VL (Hermes JSON)
//  through the vision chat backend, Phi-4-multimodal (Phi-4-mini's JSON list), and Mistral Small 3
//  (`[TOOL_CALLS]` and a JSON list, through the built-in v7 tool template). Each test is gated on its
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

    /// Runs one weather question through a loop over `model`, then checks the call and the answer.
    private func assertTheModelCallsTheWeatherTool(_ model: any NFKInferenceBackend, name: String,
                                                   parameters: [String: Any]) throws {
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

    func testGptOssCallsAToolInHarmony() throws {
        let model = try NFKMLXLanguage.backend(directoryURL: try release("IK_VAL_GPT_OSS"))
        try assertTheModelCallsTheWeatherTool(model, name: "gpt-oss-20b",
                                              parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 384,
                                                           NFKParameterReasoningEffort: NFKReasoningEffortLight])
    }
}
