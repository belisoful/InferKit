//
//  NFKMLXMistralToolPromptTests.swift
//  InferKitMLXTests
//
//  Mistral Small 3's tool prompt, held to `mistral_common`'s v7 encoding: the text the built-in tool
//  template renders, the ids the release's tokenizer reads it as, and the backend taking the template
//  where the release's own renders no tools. The expected text and ids are what
//  Tools/reference-parity/generate_mistral_tool_prompts.py records from the release's `tekken.json`.
//

import XCTest
import InferKit
@testable import InferKitMLX

final class NFKMLXMistralToolPromptTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private let tools: [[String: Any]] = [
        ["name": "get_weather", "description": "Current weather in a city.",
         "parameters": ["type": "object",
                        "properties": ["city": ["type": "string", "description": "The city name."],
                                       "unit": ["type": "string", "description": "celsius or fahrenheit.",
                                                "enum": ["celsius", "fahrenheit"]]],
                        "required": ["city"]]],
        ["name": "speak", "description": "Speaks text aloud.",
         "parameters": ["type": "object", "properties": ["prompt": ["type": "string"]], "required": ["prompt"]]],
    ]

    private let declarations = #"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city name."}, "unit": {"type": "string", "description": "celsius or fahrenheit.", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "speak", "description": "Speaks text aloud.", "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}}}][/AVAILABLE_TOOLS]"#

    private let weatherID = "call_4be1f07a9c3d52e8"
    private let speakID = "call_0d9e7b6a5c4f3e21"

    /// The release's v7 template as Mistral Small 3 (2501) ships it, cut to the lines the tests read.
    private let releaseTemplate = """
        {{- bos_token }}{%- for message in messages %}{%- if message['role'] == 'user' %}{{- '[INST]' + message['content'] + '[/INST]' }}\
        {%- elif message['role'] == 'system' %}{{- '[SYSTEM_PROMPT]' + message['content'] + '[/SYSTEM_PROMPT]' }}\
        {%- elif message['role'] == 'assistant' %}{{- message['content'] + eos_token }}{%- endif %}{%- endfor %}
        """

    private func assistant(_ text: String?, calls: [(id: String, name: String, arguments: String)]) -> [String: Any] {
        NFKToolMessages.assistantMessage(withText: text, toolCalls: calls.map { ["id": $0.id, "name": $0.name, "argumentsJSON": $0.arguments] },
                                         record: nil, format: nil, source: nil)
    }

    private func request(_ messages: [[String: Any]]) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: [NFKInputMessages: messages], parameters: [NFKParameterTools: tools])
    }

    private func rendered(_ messages: [[String: Any]]) throws -> String {
        try XCTUnwrap(NFKMLXLanguageBackend.prompt(from: request(messages),
                                                   template: .jinja(template: NFKMLXToolCalling.mistralToolTemplate,
                                                                    bosToken: "<s>", eosToken: "</s>"),
                                                   source: "mistral", toolCallFormat: .mistral))
    }

    private var toolConversation: [[String: Any]] {
        [["role": "system", "content": "Answer briefly."],
         ["role": "user", "content": "What is the weather in Paris, and say it aloud?"],
         assistant("", calls: [(weatherID, "get_weather", #"{"unit": "celsius", "city": "Paris"}"#),
                               (speakID, "speak", #"{"prompt": "It is 18 degrees."}"#)]),
         ["role": "tool", "tool_call_id": weatherID, "content": "18 C and clear"],
         ["role": "tool", "tool_call_id": speakID, "content": "spoken"]]
    }

    // MARK: The template

    func testTheToolTemplateRendersWhatMistralCommonEncodes() throws {
        XCTAssertEqual(try rendered([["role": "user", "content": "What is the weather in Paris?"]]),
                       "<s>" + declarations + "[INST]What is the weather in Paris?[/INST]")
        XCTAssertEqual(try rendered([["role": "system", "content": "Answer briefly."], ["role": "user", "content": "Hi"],
                                     ["role": "assistant", "content": "Hello."], ["role": "user", "content": "Weather in Paris?"],
                                     ["role": "user", "content": "In celsius."]]),
                       "<s>[SYSTEM_PROMPT]Answer briefly.[/SYSTEM_PROMPT][INST]Hi[/INST]Hello.</s>" + declarations
                       + "[INST]Weather in Paris?\n\nIn celsius.[/INST]",
                       "the declarations precede the last run of user turns, which one [INST] joins")
        XCTAssertEqual(try rendered(toolConversation),
                       "<s>[SYSTEM_PROMPT]Answer briefly.[/SYSTEM_PROMPT]" + declarations
                       + "[INST]What is the weather in Paris, and say it aloud?[/INST]"
                       + #"[TOOL_CALLS][{"name": "get_weather", "arguments": {"unit": "celsius", "city": "Paris"}, "id": "a9c3d52e8"}, "#
                       + #"{"name": "speak", "arguments": {"prompt": "It is 18 degrees."}, "id": "a5c4f3e21"}]</s>"#
                       + "[TOOL_RESULTS]a9c3d52e8[TOOL_CONTENT]18 C and clear[/TOOL_RESULTS]"
                       + "[TOOL_RESULTS]a5c4f3e21[TOOL_CONTENT]spoken[/TOOL_RESULTS]")
        XCTAssertEqual(try rendered([["role": "user", "content": "Weather in Paris?"],
                                     assistant("Checking.", calls: [(weatherID, "get_weather", #"{"city": "Paris"}"#)]),
                                     ["role": "tool", "tool_call_id": weatherID, "content": "18 C"],
                                     ["role": "assistant", "content": "It is 18 C in Paris."],
                                     ["role": "user", "content": "And Rome?"]]),
                       #"<s>[INST]Weather in Paris?[/INST]Checking.[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}, "id": "a9c3d52e8"}]</s>"#
                       + "[TOOL_RESULTS]a9c3d52e8[TOOL_CONTENT]18 C[/TOOL_RESULTS]It is 18 C in Paris.</s>" + declarations
                       + "[INST]And Rome?[/INST]")
    }

    func testACallIdentifierIsTheLastNineLettersAndDigits() {
        XCTAssertEqual(NFKMLXToolCalling.mistralCallIdentifier("call_4be1f07a9c3d52e8"), "a9c3d52e8")
        XCTAssertEqual(NFKMLXToolCalling.mistralCallIdentifier("abc123DEF"), "abc123DEF")
        XCTAssertEqual(NFKMLXToolCalling.mistralCallIdentifier("x-1"), "0000000x1")
        let prepared = NFKMLXToolCalling.templateMessages(toolConversation, format: .mistral, source: "mistral")
        XCTAssertEqual((prepared[2]["tool_calls"] as? [[String: Any]])?.compactMap { $0["id"] as? String }, ["a9c3d52e8", "a5c4f3e21"])
        XCTAssertEqual(prepared[3]["tool_call_id"] as? String, "a9c3d52e8")
        let hermes = NFKMLXToolCalling.templateMessages(toolConversation, format: .hermes, source: "mistral")
        XCTAssertEqual(hermes[3]["tool_call_id"] as? String, weatherID, "only the Mistral format maps the ids")
    }

    func testTheToolTemplateReadsItsCallsInTheMistralFormat() {
        XCTAssertEqual(NFKMLXToolCallFormat.detected(inChatTemplate: NFKMLXToolCalling.mistralToolTemplate), .mistral)
    }

    func testOnlyAToolRequestOnAV7ReleaseTakesTheToolTemplate() {
        let specials = ["[AVAILABLE_TOOLS]": 5, "[TOOL_RESULTS]": 7]
        XCTAssertTrue(NFKMLXToolCalling.takesMistralToolTemplate(releaseTemplate, specialTokens: specials))
        XCTAssertFalse(NFKMLXToolCalling.takesMistralToolTemplate(releaseTemplate, specialTokens: [:]),
                       "a vocabulary without the v7 tool tokens keeps its template")
        XCTAssertFalse(NFKMLXToolCalling.takesMistralToolTemplate("{{ bos_token }}{% for m in messages %} [INST] {{ m.content }} [/INST]{% endfor %}",
                                                                  specialTokens: specials), "Mixtral's v1 template is not v7")
        XCTAssertFalse(NFKMLXToolCalling.takesMistralToolTemplate(releaseTemplate + "[TOOL_CALLS]", specialTokens: specials),
                       "a template that writes calls keeps itself")

        let chosen = NFKMLXChatTemplate.jinja(template: releaseTemplate, bosToken: "<s>", eosToken: "</s>")
        guard case .jinja(let tooled, let bos, let eos) = NFKMLXToolCalling.mistralToolTemplate(
            replacing: chosen, for: request([["role": "user", "content": "Hi"]]), specialTokens: specials) else {
            return XCTFail("a tool request renders through a template")
        }
        XCTAssertEqual(tooled, NFKMLXToolCalling.mistralToolTemplate)
        XCTAssertEqual(bos, "<s>")
        XCTAssertEqual(eos, "</s>")
        let plain = NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": "Hi"]]])
        guard case .jinja(let untouched, _, _) = NFKMLXToolCalling.mistralToolTemplate(replacing: chosen, for: plain,
                                                                                        specialTokens: specials) else {
            return XCTFail("a plain chat keeps its template")
        }
        XCTAssertEqual(untouched, releaseTemplate)
    }

    // MARK: The declared keys

    private func releaseDirectory(template: String, specials: [String: Int]) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        try JSONSerialization.data(withJSONObject: ["chat_template": template, "bos_token": "<s>", "eos_token": "</s>"])
            .write(to: directory.appendingPathComponent("tokenizer_config.json"))
        let added = specials.map { ["id": $0.value, "content": $0.key, "special": true] as [String: Any] }
        try JSONSerialization.data(withJSONObject: ["added_tokens": added])
            .write(to: directory.appendingPathComponent("tokenizer.json"))
        return directory
    }

    func testABackendDeclaresToolsOnlyWhereItsReleaseRendersThem() throws {
        try requireMLXRuntime()
        let mistral = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny), tokenizer: nil, identifier: "mistral",
                                            releaseURL: try releaseDirectory(template: releaseTemplate,
                                                                             specials: ["[AVAILABLE_TOOLS]": 5, "[TOOL_RESULTS]": 7]))
        XCTAssertEqual(mistral.supportedParameterKeys, NFKMLXLanguageBackend.parameterKeys(holdsAdapters: false, callsTools: true))
        XCTAssertEqual(mistral.supportedOutputKeys, NFKMLXLanguageBackend.outputKeys(callsTools: true))

        let mixtral = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny), tokenizer: nil, identifier: "mixtral",
                                            releaseURL: try releaseDirectory(
                                                template: "{{ bos_token }}{% for m in messages %} [INST] {{ m.content }} [/INST]{% endfor %}",
                                                specials: [:]))
        XCTAssertEqual(mixtral.supportedParameterKeys, NFKMLXLanguageBackend.parameterKeys(holdsAdapters: false, callsTools: false))
        XCTAssertFalse(mixtral.supportedParameterKeys.contains(NFKParameterTools))
        XCTAssertEqual(mixtral.supportedOutputKeys, NFKMLXLanguageBackend.outputKeys(callsTools: false))

        // A backend without a release template renders through the template a request names.
        let unbound = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny), tokenizer: nil, identifier: "tiny")
        XCTAssertEqual(unbound.supportedParameterKeys, NFKMLXLanguageBackend.parameterKeys(holdsAdapters: false, callsTools: true))
        XCTAssertEqual(unbound.supportedOutputKeys, NFKMLXLanguageBackend.outputKeys(callsTools: true))

        let adapted = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny), tokenizer: nil, identifier: "adapted",
                                            adapterStrengths: [1])
        XCTAssertEqual(adapted.supportedParameterKeys, NFKMLXLanguageBackend.parameterKeys(holdsAdapters: true, callsTools: true))
    }

    // MARK: The release's tokenizer

    /// The ids `mistral_common` encodes the tool conversation as, from the release's `tekken.json`.
    private let toolConversationIDs = [
        1, 17, 31106, 27457, 1046, 18, 5, 1091, 19227, 4994, 2811, 1429, 5165, 1897, 1429, 5165, 2811, 16753, 2391, 2811,
        1429, 1689, 1095, 45629, 1897, 1429, 14653, 2811, 1429, 12068, 17253, 1294, 1261, 5970, 39249, 1429, 26204, 2811, 16753, 4994,
        2811, 1429, 6371, 1897, 1429, 48649, 2811, 16753, 29363, 2811, 16753, 4994, 2811, 1429, 3607, 1897, 1429, 14653, 2811, 1429,
        1784, 5970, 2564, 2613, 4179, 1429, 8979, 2811, 16753, 4994, 2811, 1429, 3607, 1897, 1429, 14653, 2811, 1429, 1099, 79092,
        1505, 91079, 10432, 39249, 1429, 31222, 2811, 12161, 1099, 79092, 1897, 1429, 38600, 10432, 4964, 47579, 1429, 15760, 2811, 12161,
        29363, 4964, 2821, 4179, 16753, 4994, 2811, 1429, 5165, 1897, 1429, 5165, 2811, 16753, 2391, 2811, 1429, 51915, 1489, 1897,
        1429, 14653, 2811, 1429, 45104, 8571, 3403, 90451, 39249, 1429, 26204, 2811, 16753, 4994, 2811, 1429, 6371, 1897, 1429, 48649,
        2811, 16753, 112108, 2811, 16753, 4994, 2811, 1429, 3607, 1034, 47579, 1429, 15760, 2811, 12161, 112108, 4964, 2821, 27028, 6,
        3, 7493, 1395, 1278, 17253, 1294, 6993, 1044, 1321, 4150, 1494, 90451, 1063, 4, 9, 1091, 19227, 2391, 2811, 1429,
        1689, 1095, 45629, 1897, 1429, 61906, 2811, 16753, 8979, 2811, 1429, 1099, 79092, 1897, 1429, 29363, 2811, 1429, 42572, 50666,
        1429, 1327, 2811, 1429, 1097, 1057, 1099, 1051, 1100, 1053, 1050, 1101, 1056, 50666, 16753, 2391, 2811, 1429, 51915, 1489,
        1897, 1429, 61906, 2811, 16753, 112108, 2811, 1429, 2757, 1395, 1032, 1049, 1056, 17633, 2613, 4179, 1429, 1327, 2811, 1429,
        1097, 1053, 1099, 1052, 1102, 1051, 1101, 1050, 1049, 1034, 27028, 2, 7, 1097, 1057, 1099, 1051, 1100, 1053, 1050,
        1101, 1056, 19, 1049, 1056, 1359, 1321, 6133, 8, 7, 1097, 1053, 1099, 1052, 1102, 1051, 1101, 1050, 1049, 19,
        111395, 8,
    ]

    private func mistralSmallDirectory() throws -> URL {
        var config = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url), let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { config[$0.key] = $0.value }
        }
        guard let path = config["IK_VAL_MISTRAL_SMALL_CUT4"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_MISTRAL_SMALL_CUT4 to a Mistral Small 3 (2501) directory")
        }
        return URL(fileURLWithPath: path)
    }

    func testTheReleaseTokenizerReadsTheToolConversationAsMistralCommonDoes() throws {
        let directory = try mistralSmallDirectory()
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: directory))
        XCTAssertEqual(tokenizer.encode(try rendered(toolConversation)).map(\.intValue), toolConversationIDs)
    }

    func testTheMistralSmallBackendRendersAToolRequestThroughTheToolTemplate() throws {
        try requireMLXRuntime()
        let directory = try mistralSmallDirectory()
        let backend = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(.tiny),
                                            tokenizer: NFKMLXLanguage.releaseTokenizer(inDirectory: directory),
                                            identifier: "mistral-small", releaseURL: directory)
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterTools))
        XCTAssertEqual(try backend.tokenCount(for: request(toolConversation)).intValue, toolConversationIDs.count)
    }
}
