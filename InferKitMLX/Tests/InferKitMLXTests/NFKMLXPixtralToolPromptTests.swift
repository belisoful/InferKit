//
//  NFKMLXPixtralToolPromptTests.swift
//  InferKitMLXTests
//
//  Pixtral 12B's tool prompt, held to `mistral_common`'s v3 encoding: the text the built-in v3 tool
//  template renders, the ids the release's tokenizer reads it as, and the vision chat backend taking the
//  template where the release's own renders no tools. The expected text and ids are what
//  Tools/reference-parity/generate_mistral_v3_tool_prompts.py records from Pixtral-12B-2409's `tekken.json`.
//

import XCTest
import InferKit
@testable import InferKitMLX

final class NFKMLXPixtralToolPromptTests: XCTestCase {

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

    /// The template Pixtral 12B (mistral-experimental/pixtral-12b) ships, which renders no tools.
    private let releaseTemplate = #"""
        {%- if messages[0]["role"] == "system" %}{%- set system_message = messages[0]["content"] %}{%- set loop_messages = messages[1:] %}
        {%- else %}{%- set loop_messages = messages %}{%- endif %}{{- bos_token }}{%- for message in loop_messages %}{%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{- raise_exception('After the optional system message, conversation roles must alternate user/assistant/user/assistant/...') }}{%- endif %}{%- if message["role"] == "user" %}{%- if loop.last and system_message is defined %}{{- "[INST]" + system_message + "

        " }}{%- else %}{{ "[INST]" }}{%- endif %}{%- endif %}{%- if message["content"] is not string %}{%- for chunk in message["content"] %}{%- if chunk["type"] == "text" %}{%- if "content" in chunk %}{{- chunk["content"] }}{%- elif "text" in chunk %}{{- chunk["text"] }}{%- endif %}{%- elif chunk["type"] == "image" %}{{- "[IMG]" }}{%- else %}{{- raise_exception("Unrecognized content type!") }}{%- endif %}{%- endfor %}{%- else %}{{- message["content"] }}{%- endif %}{%- if message["role"] == "user" %}{{- "[/INST]" }}{%- elif message["role"] == "assistant" %}{{- eos_token}}{%- else %}{{- raise_exception("Only user and assistant roles are supported, with the exception of an initial optional system message!") }}{%- endif %}{%- endfor %}
        """#

    private func assistant(_ text: String?, calls: [(id: String, name: String, arguments: String)]) -> [String: Any] {
        NFKToolMessages.assistantMessage(withText: text, toolCalls: calls.map { ["id": $0.id, "name": $0.name, "argumentsJSON": $0.arguments] },
                                         record: nil, format: nil, source: nil)
    }

    private func request(_ messages: [[String: Any]], offeringTools: Bool = true) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: [NFKInputMessages: messages], parameters: offeringTools ? [NFKParameterTools: tools] : [:])
    }

    /// `messages` through the v3 template, prepared as the vision prompt prepares them; `pictures` gives the
    /// messages whose content is an image part before the text.
    private func rendered(_ messages: [[String: Any]], offeringTools: Bool = true, pictures: Set<Int> = []) throws -> String {
        let prepared = NFKMLXToolCalling.templateMessages(messages, format: .mistral, source: "pixtral").enumerated().map { index, message in
            guard pictures.contains(index) else { return message }
            var parted = message
            parted["content"] = [["type": "image"], ["type": "text", "text": message["content"] as? String ?? ""]]
            return parted
        }
        return try NFKMLXChatTemplateRenderer.render(NFKMLXToolCalling.mistralV3ToolTemplate, messages: prepared,
                                                     bosToken: "<s>", eosToken: "</s>",
                                                     tools: NFKMLXToolCalling.templateTools(for: request(messages, offeringTools: offeringTools)))
    }

    private var toolConversation: [[String: Any]] {
        [["role": "system", "content": "Answer briefly."],
         ["role": "user", "content": "What is the weather in Paris, and say it aloud?"],
         assistant("", calls: [(weatherID, "get_weather", #"{"unit": "celsius", "city": "Paris"}"#),
                               (speakID, "speak", #"{"prompt": "It is 18 degrees."}"#)]),
         ["role": "tool", "tool_call_id": weatherID, "content": "18 C and clear"],
         ["role": "tool", "tool_call_id": speakID, "content": #"{"spoken": true, "seconds": 2}"#]]
    }

    // MARK: The template

    func testTheV3ToolTemplateRendersWhatMistralCommonEncodes() throws {
        XCTAssertEqual(try rendered([["role": "user", "content": "What is the weather in Paris?"]]),
                       "<s>" + declarations + "[INST]What is the weather in Paris?[/INST]")
        XCTAssertEqual(try rendered([["role": "system", "content": "Answer briefly."], ["role": "user", "content": "Hi"],
                                     ["role": "assistant", "content": "Hello.  "], ["role": "user", "content": "Weather in Paris?"],
                                     ["role": "user", "content": "In celsius."]]),
                       "<s>[INST]Hi[/INST]Hello.</s>" + declarations + "[INST]Answer briefly.\n\nWeather in Paris?\n\nIn celsius.[/INST]",
                       "the system turn precedes the text of the last run of user turns, after the declarations")
        XCTAssertEqual(try rendered(toolConversation),
                       "<s>" + declarations + "[INST]Answer briefly.\n\nWhat is the weather in Paris, and say it aloud?[/INST][TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"unit\": \"celsius\", \"city\": \"Paris\"}, \"id\": \"a9c3d52e8\"}, {\"name\": \"speak\", \"arguments\": {\"prompt\": \"It is 18 degrees.\"}, \"id\": \"a5c4f3e21\"}]</s>[TOOL_RESULTS]{\"content\": \"18 C and clear\", \"call_id\": \"a9c3d52e8\"}[/TOOL_RESULTS][TOOL_RESULTS]{\"content\": {\"spoken\": true, \"seconds\": 2}, \"call_id\": \"a5c4f3e21\"}[/TOOL_RESULTS]",
                       "each answer is a JSON object of its content, read as JSON where it is, and its call's id")
        XCTAssertEqual(try rendered([["role": "user", "content": "Weather in Paris?"],
                                     assistant("", calls: [(weatherID, "get_weather", #"{"city": "Paris"}"#)]),
                                     ["role": "tool", "tool_call_id": weatherID, "content": "18 C"],
                                     ["role": "assistant", "content": "It is 18 C in Paris."],
                                     ["role": "user", "content": "Thanks."],
                                     ["role": "system", "content": "Answer in one word."],
                                     ["role": "user", "content": "And Rome?"]]),
                       "<s>[INST]Weather in Paris?[/INST][TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}, \"id\": \"a9c3d52e8\"}]</s>[TOOL_RESULTS]{\"content\": \"18 C\", \"call_id\": \"a9c3d52e8\"}[/TOOL_RESULTS]It is 18 C in Paris.</s>[INST]Thanks.[/INST]" + declarations + "[INST]Answer in one word.\n\nAnd Rome?[/INST]",
                       "a system turn between two user turns keeps them apart")
        XCTAssertEqual(try rendered([["role": "assistant", "content": "Welcome."], ["role": "user", "content": "Weather in Paris?"]]),
                       "<s>[INST][/INST]Welcome.</s>" + declarations + "[INST]Weather in Paris?[/INST]",
                       "a conversation that opens on the assistant takes an empty user turn first")
        XCTAssertEqual(try rendered([["role": "system", "content": "Answer briefly."],
                                     ["role": "user", "content": "Is it sunny here, and in Paris?"]], pictures: [1]),
                       "<s>" + declarations + "[INST]Answer briefly.\n\n[IMG]Is it sunny here, and in Paris?[/INST]",
                       "a picture's marker follows the system turn and precedes its turn's text")
        XCTAssertEqual(try rendered([["role": "system", "content": "Answer briefly."], ["role": "user", "content": "Hi"],
                                     ["role": "assistant", "content": "Hello."], ["role": "user", "content": "How are you?"]],
                                    offeringTools: false),
                       "<s>[INST]Hi[/INST]Hello.</s>[INST]Answer briefly.\n\nHow are you?[/INST]")
    }

    func testOnlyAV3ReleaseWithTheToolTokensTakesTheV3ToolTemplate() {
        let specials = ["[AVAILABLE_TOOLS]": 5, "[TOOL_RESULTS]": 7, "[TOOL_CALLS]": 9]
        XCTAssertTrue(NFKMLXToolCalling.takesMistralV3ToolTemplate(releaseTemplate, specialTokens: specials))
        XCTAssertFalse(NFKMLXToolCalling.takesMistralToolTemplate(releaseTemplate, specialTokens: specials),
                       "Pixtral's template is not v7")
        XCTAssertFalse(NFKMLXToolCalling.takesMistralV3ToolTemplate(releaseTemplate, specialTokens: [:]),
                       "a vocabulary without the tool tokens keeps its template (Mixtral 8x7B's)")
        XCTAssertFalse(NFKMLXToolCalling.takesMistralV3ToolTemplate("[SYSTEM_PROMPT]" + releaseTemplate, specialTokens: specials),
                       "a v7 template takes the v7 tool template")
        XCTAssertFalse(NFKMLXToolCalling.takesMistralV3ToolTemplate(releaseTemplate + "[TOOL_CALLS]", specialTokens: specials),
                       "a template that writes calls keeps itself")
    }

    func testACallTheModelWritesWithoutAnIdentifierIsRead() {
        let read = NFKMLXToolCallFormat.mistral.read(#"[TOOL_CALLS][{"name": "get_weather", "arguments": {"city": "Paris"}}]"#,
                                                     tools: NFKMLXToolCalling.templateTools(for: request([]))!)
        XCTAssertEqual(read.calls.map(\.name), ["get_weather"])
        XCTAssertEqual(read.content, "")
    }

    // MARK: The release

    private let toolConversationIDs = [
        1, 5, 1091, 19227, 4994, 2811, 1429, 5165, 1897, 1429, 5165, 2811, 16753, 2391, 2811, 1429, 1689, 1095, 45629, 1897,
        1429, 14653, 2811, 1429, 12068, 17253, 1294, 1261, 5970, 39249, 1429, 26204, 2811, 16753, 4994, 2811, 1429, 6371, 1897, 1429,
        48649, 2811, 16753, 29363, 2811, 16753, 4994, 2811, 1429, 3607, 1897, 1429, 14653, 2811, 1429, 1784, 5970, 2564, 2613, 4179,
        1429, 8979, 2811, 16753, 4994, 2811, 1429, 3607, 1897, 1429, 14653, 2811, 1429, 1099, 79092, 1505, 91079, 10432, 39249, 1429,
        31222, 2811, 12161, 1099, 79092, 1897, 1429, 38600, 10432, 4964, 47579, 1429, 15760, 2811, 12161, 29363, 4964, 2821, 4179, 16753,
        4994, 2811, 1429, 5165, 1897, 1429, 5165, 2811, 16753, 2391, 2811, 1429, 51915, 1489, 1897, 1429, 14653, 2811, 1429, 45104,
        8571, 3403, 90451, 39249, 1429, 26204, 2811, 16753, 4994, 2811, 1429, 6371, 1897, 1429, 48649, 2811, 16753, 112108, 2811, 16753,
        4994, 2811, 1429, 3607, 1034, 47579, 1429, 15760, 2811, 12161, 112108, 4964, 2821, 27028, 6, 3, 31106, 27457, 1338, 7493,
        1395, 1278, 17253, 1294, 6993, 1044, 1321, 4150, 1494, 90451, 1063, 4, 9, 1091, 19227, 2391, 2811, 1429, 1689, 1095,
        45629, 1897, 1429, 61906, 2811, 16753, 8979, 2811, 1429, 1099, 79092, 1897, 1429, 29363, 2811, 1429, 42572, 50666, 1429, 1327,
        2811, 1429, 1097, 1057, 1099, 1051, 1100, 1053, 1050, 1101, 1056, 50666, 16753, 2391, 2811, 1429, 51915, 1489, 1897, 1429,
        61906, 2811, 16753, 112108, 2811, 1429, 2757, 1395, 1032, 1049, 1056, 17633, 2613, 4179, 1429, 1327, 2811, 1429, 1097, 1053,
        1099, 1052, 1102, 1051, 1101, 1050, 1049, 1034, 27028, 2, 7, 19227, 5431, 2811, 1429, 1049, 1056, 1359, 1321, 6133,
        1897, 1429, 19881, 3384, 2811, 1429, 1097, 1057, 1099, 1051, 1100, 1053, 1050, 1101, 1056, 46005, 8, 7, 19227, 5431,
        2811, 16753, 111395, 2811, 2925, 1044, 1429, 40665, 2811, 1032, 1050, 4179, 1429, 19881, 3384, 2811, 1429, 1097, 1053, 1099,
        1052, 1102, 1051, 1101, 1050, 1049, 46005, 8]

    private func pixtralDirectory() throws -> URL {
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_PIXTRAL"] else {
            throw XCTSkip("set IK_VAL_PIXTRAL to the Pixtral 12B release directory")
        }
        return URL(fileURLWithPath: path)
    }

    func testTheReleaseTokenizerReadsTheV3ToolConversationAsMistralCommonDoes() throws {
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: try pixtralDirectory()))
        XCTAssertEqual(tokenizer.encode(try rendered(toolConversation)).map(\.intValue), toolConversationIDs)
    }

    /// A tiny Pixtral over the release's tokenizer, template, and special tokens, which reads none of its weights.
    private func tinyPixtral(_ directory: URL) throws -> NFKMLXVisionChatBackend {
        let vision = NFKMLXPixtralVisionConfiguration(hiddenSize: 32, depth: 2, headCount: 2, intermediateSize: 64,
                                                      patchSize: 2, imageSize: 16)
        let model = NFKMLXPixtral(visionNet: NFKMLXPixtralVisionNet(vision),
                                  connector: NFKMLXPixtralConnector(visionSize: 32, textSize: 64),
                                  decoder: try NFKMLXBackendTestSupport.constantDecoder(.tiny),
                                  tokenizer: try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: directory)),
                                  endTokens: [2], processor: NFKMLXPixtralImageProcessor(patchSize: 2, longestEdge: 8))
        model.releaseDirectoryURL = directory
        model.releaseTemplate = NFKMLXVisionTemplate(directoryURL: directory)
        return try XCTUnwrap(model.inferenceBackend() as? NFKMLXVisionChatBackend)
    }

    func testThePixtralBackendRendersAToolRequestThroughTheV3ToolTemplate() throws {
        try requireMLXRuntime()
        let backend = try tinyPixtral(try pixtralDirectory())
        XCTAssertTrue(backend.supportedParameterKeys.isSuperset(of: [NFKParameterTools, NFKMLXGenerationParameterKey.toolCallFormat]))
        XCTAssertTrue(backend.supportedOutputKeys.isSuperset(of: NFKMLXToolCalling.outputKeys))
        XCTAssertEqual(try backend.tokenCount(for: request(toolConversation)).intValue, toolConversationIDs.count)
        XCTAssertEqual(try backend.tokenCount(for: request([["role": "system", "content": "Answer briefly."], ["role": "user", "content": "Hi"],
                                                            ["role": "assistant", "content": "Hello."], ["role": "user", "content": "How are you?"]],
                                                           offeringTools: false)).intValue,
                       16, "a plain chat renders through the release's template, each reply ending on its end marker")
    }
}
