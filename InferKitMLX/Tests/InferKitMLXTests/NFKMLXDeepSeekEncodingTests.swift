//
//  NFKMLXDeepSeekEncodingTests.swift
//  InferKitMLXTests
//
//  The DeepSeek V4.1 Flash prompt format held to each snapshot's own `encoding.py`, from the record
//  `Tools/reference-parity/generate_deepseek_v41_encoding.py` writes: the prompt the backend renders
//  through the release's template, the ids it tokenizes that prompt to, and the reasoning, answer, and
//  DSML calls it reads from a completion. Weight-free.
//

import XCTest
import InferKit
@testable import InferKitMLX

final class NFKMLXDeepSeekEncodingTests: XCTestCase {

    private struct Store {
        let record: [String: Any]
        let tokenizerJSON: URL
    }

    private func store() throws -> Store {
        var config = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url), let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { config[$0.key] = $0.value }
        }
        guard let path = config["IK_ENCODING_DEEPSEEK_V41_REF"], let data = FileManager.default.contents(atPath: path),
              let record = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw XCTSkip("set IK_ENCODING_DEEPSEEK_V41_REF to the JSON from Tools/reference-parity/generate_deepseek_v41_encoding.py")
        }
        guard let directory = config["IK_ENCODING_DEEPSEEK_V41_1214"] else {
            throw XCTSkip("set IK_ENCODING_DEEPSEEK_V41_1214 to the DeepSeek V4.1 Flash 1214 release files")
        }
        return Store(record: record, tokenizerJSON: URL(fileURLWithPath: directory).appendingPathComponent("tokenizer.json"))
    }

    private func releases(_ record: [String: Any]) throws -> [(String, [String: Any])] {
        let releases = try XCTUnwrap(record["releases"] as? [String: [String: Any]])
        XCTAssertEqual(Set(releases.keys), ["base", "1017", "1214"], "the record holds every V4.1 Flash snapshot")
        return releases.sorted { $0.key < $1.key }
    }

    /// A recorded message in the shape a caller sends it, an assistant's calls built as the core builds them.
    private func message(_ recorded: [String: Any]) -> [String: Any] {
        guard let calls = recorded["tool_calls"] as? [[String: Any]] else { return recorded }
        return NFKToolMessages.assistantMessage(withText: recorded["content"] as? String, toolCalls: calls,
                                                record: nil, format: nil, source: nil)
    }

    private func request(_ recorded: [String: Any], tools: [[String: Any]]) -> NFKInferenceRequest {
        let messages = (recorded["messages"] as? [[String: Any]] ?? []).map(message)
        var parameters: [String: Any] = [:]
        if recorded["tools"] as? Bool == true {
            parameters[NFKParameterTools] = tools
        }
        switch recorded["effort"] as? String {
        case "light"?: parameters[NFKParameterReasoningEffort] = NFKReasoningEffortLight
        case "deep"?: parameters[NFKParameterReasoningEffort] = NFKReasoningEffortDeep
        case let level?: parameters[NFKParameterReasoningEffort] = level
        case nil: break
        }
        return NFKInferenceRequest(inputs: [NFKInputMessages: messages], parameters: parameters)
    }

    func testEachSnapshotsTemplateRendersAndTokenizesWhatItsEncoderWrites() throws {
        let store = try store()
        let control = try XCTUnwrap(NFKMLXDeepSeek.controlText(fromTokenizerJSON: store.tokenizerJSON))
        let tools = try XCTUnwrap(store.record["tools"] as? [[String: Any]])
        var tokenized = 0
        for (name, release) in try releases(store.record) {
            let template = NFKMLXChatTemplate.jinja(template: try XCTUnwrap(release["template"] as? String))
            let cases = try XCTUnwrap(release["cases"] as? [String: [String: Any]])
            for (label, recorded) in cases.sorted(by: { $0.key < $1.key }) {
                let request = request(recorded, tools: tools)
                let variables = try NFKMLXLanguageBackend.templateVariables(for: request, template: template)
                let rendered = try XCTUnwrap(NFKMLXLanguageBackend.prompt(from: request, template: template,
                                                                          variables: variables, source: "deepseek",
                                                                          toolCallFormat: .dsml, masking: control))
                let expected = recorded["template_prompt"] as? String ?? recorded["prompt"] as? String
                XCTAssertEqual(NFKMLXDeepSeekControlText.unmasked(rendered), expected, "\(name) \(label)")
                if let tokens = recorded["tokens"] as? [Int] {
                    XCTAssertEqual(control.tokens(of: rendered), tokens, "\(name) \(label): tokenize_prompt")
                    tokenized += 1
                }
                // The declared tools' text holds a control spelling too, so only the conversations without
                // tools hold none.
                if recorded["template_agrees"] as? Bool == true, label.hasPrefix("plain/") || label.hasPrefix("turns/") {
                    XCTAssertEqual(control.tokens(of: rendered), recorded["whole_string_tokens"] as? [Int],
                                   "\(name) \(label): a prompt with no control spelling in its text is the whole string's ids")
                }
            }
        }
        XCTAssertGreaterThan(tokenized, 0, "1214's encoder tokenizes")
    }

    func testEachSnapshotsCompletionsReadAsItsParserReadsThem() throws {
        let store = try store()
        for (name, release) in try releases(store.record) {
            for completion in try XCTUnwrap(release["completions"] as? [[String: Any]]) {
                let text = try XCTUnwrap(completion["text"] as? String)
                let parsed = try XCTUnwrap(completion["message"] as? [String: Any])
                let thinking = completion["thinking_mode"] as? String == "thinking"
                let (reasoning, answer) = NFKMLXReasoningFormat.thinkTags.split(text, opensChain: thinking)
                XCTAssertEqual(reasoning, parsed["reasoning_content"] as? String, "\(name): \(text)")
                let (content, calls) = NFKMLXToolCallFormat.dsml.read(answer, tools: [])
                XCTAssertEqual(content, (parsed["content"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
                               "\(name): \(text)")
                let expected = parsed["tool_calls"] as? [[String: Any]] ?? []
                XCTAssertEqual(calls.map(\.name), expected.compactMap { ($0["function"] as? [String: Any])?["name"] as? String },
                               "\(name): \(text)")
                for (call, reference) in zip(calls, expected) {
                    let function = try XCTUnwrap(reference["function"] as? [String: Any])
                    let arguments = try XCTUnwrap((function["arguments"] as? String)?.data(using: .utf8))
                    let referenceArguments = try XCTUnwrap(JSONSerialization.jsonObject(with: arguments) as? NSDictionary)
                    let read = try XCTUnwrap(NFKMLXToolCalling.foundation(call.arguments) as? NSDictionary)
                    XCTAssertEqual(read, referenceArguments, "\(name): \(call.name)")
                }
            }
        }
    }
}
