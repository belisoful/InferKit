//
//  NFKMLXDeepSeekEncodingTests.swift
//  InferKitMLXTests
//
//  The DeepSeek V4.1 Flash prompt format held to each snapshot's own `encoding.py`, from the record
//  `Tools/reference-parity/generate_deepseek_v41_encoding.py` writes: the prompt the backend renders
//  through the release's template, the ids it tokenizes that prompt to, and the reasoning, answer, and
//  DSML calls it reads from a completion. A second record holds the constructs the conversations leave
//  out: namespaced tools, task tokens, a tool result's content blocks, and the `none` and integer efforts.
//  Weight-free.
//

import XCTest
import InferKit
@testable import InferKitMLX

final class NFKMLXDeepSeekEncodingTests: XCTestCase {

    private struct Store {
        let record: [String: Any]
        let tokenizerJSON: URL
    }

    private func store(recordKey: String = "IK_ENCODING_DEEPSEEK_V41_REF", flag: String = "") throws -> Store {
        var config = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url), let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { config[$0.key] = $0.value }
        }
        guard let path = config[recordKey], let data = FileManager.default.contents(atPath: path),
              let record = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw XCTSkip("set \(recordKey) to the JSON from Tools/reference-parity/generate_deepseek_v41_encoding.py\(flag)")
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

    private func request(_ recorded: [String: Any], tools: [[String: Any]]?) -> NFKInferenceRequest {
        let messages = (recorded["messages"] as? [[String: Any]] ?? []).map(message)
        var parameters: [String: Any] = [:]
        if let tools, recorded["tools"] as? Bool ?? true {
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

    func testEachSnapshotsTemplateRendersTheReleaseConstructs() throws {
        let store = try store(recordKey: "IK_ENCODING_DEEPSEEK_V41_CONSTRUCTS_REF", flag: " --constructs")
        let control = try XCTUnwrap(NFKMLXDeepSeek.controlText(fromTokenizerJSON: store.tokenizerJSON))
        var blockBranches = 0
        for (name, release) in try releases(store.record) {
            let source = try XCTUnwrap(release["template"] as? String)
            let template = NFKMLXChatTemplate.jinja(template: source)
            let cases = try XCTUnwrap(release["cases"] as? [String: [String: Any]])
            for (label, recorded) in cases.sorted(by: { $0.key < $1.key }) {
                let request = request(recorded, tools: recorded["tools"] as? [[String: Any]])
                var variables = try NFKMLXLanguageBackend.templateVariables(for: request, template: template)
                (recorded["variables"] as? [String: Any])?.forEach { variables[$0.key] = $0.value }
                let render = {
                    try NFKMLXLanguageBackend.prompt(from: request, template: template, variables: variables,
                                                     source: "deepseek", toolCallFormat: .dsml, masking: control)
                }
                if recorded["template_error"] != nil {
                    XCTAssertThrowsError(try render(), "\(name) \(label): the release template refuses it")
                    continue
                }
                let rendered = try XCTUnwrap(try render(), "\(name) \(label)")
                let expected = recorded["template_prompt"] as? String ?? recorded["prompt"] as? String
                XCTAssertEqual(NFKMLXDeepSeekControlText.unmasked(rendered), expected, "\(name) \(label)")
                if let tokens = recorded["tokens"] as? [Int] {
                    XCTAssertEqual(control.tokens(of: rendered), tokens, "\(name) \(label): tokenize_prompt")
                }
                if try rendersTheToolBlockBranch(source, request: request, variables: variables, expected: expected) {
                    blockBranches += 1
                }
            }
        }
        XCTAssertEqual(blockBranches, 2, "the 1017 and 1214 templates read a tool result's content_blocks")
    }

    /// Renders a case whose tool result is a block list with the blocks under `content_blocks` and no
    /// `content`, the shape the 1017 and 1214 templates read on their own branch, and holds it to the
    /// same prompt. Answers false where the template has no such branch or the case no such result.
    private func rendersTheToolBlockBranch(_ source: String, request: NFKInferenceRequest, variables: [String: Any],
                                           expected: String?) throws -> Bool {
        guard source.contains("msg.role == \"tool\" and msg.get(\"content_blocks\")"),
              let messages = request.messages else { return false }
        var moved = false
        let prepared = NFKMLXToolCalling.templateMessages(messages, format: .dsml, source: "deepseek").map { message in
            guard message["role"] as? String == "tool", let blocks = message["content"] as? [[String: Any]] else {
                return message
            }
            moved = true
            var shaped = message
            shaped["content"] = nil
            shaped["content_blocks"] = blocks
            return shaped
        }
        guard moved else { return false }
        let rendered = try NFKMLXChatTemplateRenderer.render(source, messages: prepared, addGenerationPrompt: true,
                                                             tools: NFKMLXToolCalling.templateTools(for: request),
                                                             variables: variables)
        XCTAssertEqual(rendered, expected, "a tool result's content_blocks render as its content list does")
        return true
    }

    func testEachSnapshotReadsANamespacedCall() throws {
        let store = try store(recordKey: "IK_ENCODING_DEEPSEEK_V41_CONSTRUCTS_REF", flag: " --constructs")
        for (name, release) in try releases(store.record) {
            for completion in try XCTUnwrap(release["completions"] as? [[String: Any]]) {
                let text = try XCTUnwrap(completion["text"] as? String)
                let parsed = try XCTUnwrap(completion["message"] as? [String: Any])
                let (reasoning, answer) = NFKMLXReasoningFormat.thinkTags.split(
                    text, opensChain: completion["thinking_mode"] as? String == "thinking")
                XCTAssertEqual(reasoning, parsed["reasoning_content"] as? String, "\(name): \(text)")
                let (_, calls) = NFKMLXToolCallFormat.dsml.read(answer, tools: [])
                let expected = try XCTUnwrap(parsed["tool_calls"] as? [[String: Any]])
                // The release's parser splits `ns::name`; a call reads back under the qualified name it was declared with.
                let qualified = expected.map { call -> String in
                    let bare = (call["function"] as? [String: Any])?["name"] as? String ?? ""
                    return (call["namespace"] as? String).map { $0 + "::" + bare } ?? bare
                }
                XCTAssertEqual(calls.map(\.name), qualified, "\(name): \(text)")
                for (call, reference) in zip(calls, expected) {
                    let function = try XCTUnwrap(reference["function"] as? [String: Any])
                    let arguments = try XCTUnwrap((function["arguments"] as? String)?.data(using: .utf8))
                    let referenceArguments = try XCTUnwrap(JSONSerialization.jsonObject(with: arguments) as? NSDictionary)
                    XCTAssertEqual(try XCTUnwrap(NFKMLXToolCalling.foundation(call.arguments) as? NSDictionary),
                                   referenceArguments, "\(name): \(call.name)")
                }
            }
        }
    }
}
