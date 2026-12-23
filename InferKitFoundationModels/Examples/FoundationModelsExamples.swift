//
//  FoundationModelsExamples.swift
//  InferKitFoundationModelsExamples
//
//  Compiled and run by CI so the Foundation Models snippets in Docs/examples.md cannot silently
//  drift. Each method mirrors a section there — change an example here and update the matching
//  snippet, and vice versa. These construct the backend and set up tools / schema / messages without
//  invoking the model, so they run without Apple Intelligence; live generation is covered by
//  NFKFoundationModelsBackendTests (which skips where the model is unavailable).
//

import XCTest
import FoundationModels
import InferKit
@testable import InferKitFoundationModels

final class FoundationModelsExamples: XCTestCase {

    // Docs/examples.md: Text → text (Apple on-device)
    func testExampleBackendConstructs() {
        let backend = NFKFoundationModelsBackend()
        XCTAssertEqual(backend.backendIdentifier, "foundation-models")
    }

    // Docs/examples.md: Dynamic backend discovery — linking this package activates on-device LLM in the
    // core's text-generation capability, with no build dependency on it.
    func testExampleDynamicTextGenerationCapability() throws {
        XCTAssertTrue(NFKDynamicBackend.isCapabilityAvailable(NFKCapabilityTextGeneration),
                      "NFKFoundationModelsProvider ships here, so the capability resolves")
        let backend = try NFKDynamicBackend.backend(forCapability: NFKCapabilityTextGeneration)
        XCTAssertEqual(backend.backendIdentifier, "foundation-models")
    }

    // Docs/examples.md: Multi-turn conversation
    func testExampleMultiTurnPlan() {
        let request = NFKInferenceRequest(
            inputs: [NFKInputMessages: [["role": "system", "content": "Be terse."],
                                        ["role": "user", "content": "Name one color."]]],
            parameters: nil)
        let plan = NFKFoundationModelsBackend.plan(for: request)
        XCTAssertEqual(plan.instructions, "Be terse.")
        XCTAssertEqual(plan.prompt, "Name one color.")
    }

    // Docs/examples.md: Choosing the model — on-device by default; Private Cloud Compute on macOS 27 /
    // iOS 27, with the quota read before switching to it.
    func testExampleChooseTheModel() {
        let backend = NFKFoundationModelsBackend()
        backend.useCase = .contentTagging                    // the on-device tagging specialization
        backend.guardrails = .permissiveContentTransformations
        if #available(macOS 27, iOS 27, *) {
            if let quota = backend.privateCloudComputeQuota, !quota.isLimitReached {
                backend.model = .privateCloudCompute         // Apple's larger model; leaves the device
            }
        }
        XCTAssertEqual(backend.useCase, .contentTagging)
        if #available(macOS 27, iOS 27, *) {} else {
            XCTAssertEqual(backend.model, .onDevice)
        }
    }

    // Docs/examples.md: Sampling — the core keys choose Apple's sampling mode.
    func testExampleSamplingKeys() throws {
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "Name one color."],
            parameters: [NFKParameterTopK: 40, NFKParameterSeed: 7, NFKParameterMaxTokens: 16])
        let options = try NFKFoundationModelsBackend.generationOptions(for: request)
        XCTAssertEqual(NFKFoundationModelsBackend.samplingMode(of: options), .random(top: 40, seed: 7))
    }

    // Docs/examples.md: Tool calling — a registered tool carries its handler; the declaration is the
    // same {name, description, parameters} dictionary a remote backend takes under NFKParameterTools.
    func testExampleRegisterATool() {
        let backend = NFKFoundationModelsBackend()
        backend.tools = [
            NFKFoundationTool(
                name: "get_temperature",
                description: "Get the current temperature for a city.",
                parameters: ["type": "object",
                             "properties": ["city": ["type": "string", "description": "the city"]],
                             "required": ["city"]],
                handler: { arguments in "It is 21°C in \(arguments["city"] as? String ?? "")" })
        ]
        XCTAssertEqual(backend.tools.count, 1)
        XCTAssertEqual(backend.tools[0].declaration["name"] as? String, "get_temperature")
    }

    // Docs/examples.md: Structured output — the core's JSON Schema key, as for a remote or MLX backend.
    // Docs/examples.md: Apple's tools, both ways. A core tool on Apple's model, and an app's own
    // Apple Tool reaching every other model as an NFKInferenceTool.
    struct ForecastTool: Tool {
        let name = "get_forecast"
        let description = "Returns tomorrow's forecast for a city."
        @Generable struct Arguments {
            @Guide(description: "The city to forecast.") var city: String
        }
        func call(arguments: Arguments) async throws -> String { "Rain in \(arguments.city) tomorrow." }
    }

    func testExampleApplesToolsBothWays() throws {
        let speech = NFKPassthroughBackend()                 // a speech backend, such as Kokoro
        let speak = NFKBackendTool(backend: speech, name: "speak", outputModality: .audio,
                                   purpose: "the user asks to hear the answer")
        let backend = NFKFoundationModelsBackend()
        backend.tools = [NFKFoundationTool(tool: speak)]      // Apple's model calls the core tool
        XCTAssertEqual(backend.tools.first?.name, "speak")

        let forecast = try NFKFoundationTool(appleTool: ForecastTool())
        let shared = forecast.inferenceTool                   // for NFKToolLoop and NFKInferenceServer.addTool:
        XCTAssertEqual(shared.invoke(withArguments: ["city": "Bergen"]).text, "Rain in Bergen tomorrow.")
    }

    func testExampleStructuredOutputSchema() throws {
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "Invent a fictional character."],
            parameters: [NFKParameterJSONSchema: [
                "type": "object",
                "properties": ["name": ["type": "string", "description": "the character's full name"],
                               "age": ["type": "integer", "description": "the character's age in years"]],
                "required": ["name", "age"],
            ]])
        let format = try NFKFoundationModelsBackend.outputFormat(for: request)
        guard case .schema = format else { return XCTFail("expected the schema path") }
    }

    // Docs/examples.md: Reasoning and what the turn cost — the core keys on Apple's model.
    func testExampleReasoningAndUsage() throws {
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "Why is the sky blue?"],
            parameters: [NFKParameterReasoningEffort: NFKReasoningEffortDeep])
        let backend = NFKFoundationModelsBackend()
        guard backend.supportedParameterKeys.contains(NFKParameterReasoningEffort) else {
            // The level is the model's to offer, not the OS's. Below macOS 27 / iOS 27 there is no
            // level at all, and on 27 the on-device model reports no reasoning capability. Either way
            // the backend leaves the key out of what it declares and refuses a request asking for one.
            XCTAssertThrowsError(try backend.runInference(for: request)) { error in
                XCTAssertEqual((error as NSError).code,
                               backend.isReady ? NFKInferenceError.error_InferenceUnsupported.rawValue
                                               : NFKInferenceError.error_InferenceNotReady.rawValue)
            }
            throw XCTSkip("this model reports no reasoning capability")
        }
        XCTAssertEqual(try NFKFoundationModelsBackend.reasoningEffort(for: request), "deep")

        // What the model showed comes back under NFKOutputReasoning, and what the turn cost under
        // NFKOutputUsage, the same keys a remote backend fills.
        try XCTSkipUnless(backend.isReady, "system language model unavailable on this host")
        let answered = try backend.runInference(for: request)
        XCTAssertNotNil(answered.output(forKey: NFKOutputUsage))
    }

    // Docs/examples.md: The provider bridge — an InferKit backend run through LanguageModelSession.
    func testExampleProviderBridge() throws {
        #if compiler(>=6.4)
        guard #available(macOS 27, iOS 27, *) else {
            throw XCTSkip("the provider protocols need macOS 27 / iOS 27")
        }
        let backend = NFKRemoteBackend(endpointURL: URL(string: "http://localhost:11434/v1/chat/completions"))
        backend.modelName = "qwen3:8b"
        let model = NFKInferKitLanguageModel(backend: backend)
        XCTAssertTrue(model.capabilities.contains(.toolCalling), "the remote backend declares the tools key")

        // `session.respond(to:)` from here on reaches the endpoint, so the example stops at the
        // session, which needs no server.
        let session = LanguageModelSession(model: model)
        XCTAssertTrue(session.transcript.isEmpty)
        #else
        throw XCTSkip("built with an SDK before macOS 27")
        #endif
    }

    // Docs/examples.md: What a failure means — the code says what to do about it.
    func testExampleReadingAFailure() {
        let refusal = LanguageModelSession.GenerationError.guardrailViolation(.init(debugDescription: "blocked"))
        let error = NFKFoundationModelsFailure.coreError(for: refusal)

        switch NFKInferenceError(rawValue: error.code) {
        case .error_InferenceRefused:
            break                                    // change the request; retrying gives the same answer
        case .error_InferenceRateLimited:
            _ = error.userInfo[NFKFoundationModelsErrorKey.resetDate] as? Date   // back off until then
        case .error_InferenceNotReady:
            break                                    // the model is unavailable; prepare() says why
        default:
            break
        }
        XCTAssertEqual(error.code, NFKInferenceError.error_InferenceRefused.rawValue)
        XCTAssertEqual(error.domain, NFKInferenceErrorDomain)
    }
}
