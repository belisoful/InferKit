//
//  NFKMLXDeepSeekControlTextTests.swift
//  InferKitMLXTests
//
//  DeepSeek V4.1's prompt tokenization: a control token is one only where the chat template wrote it,
//  and a control token's spelling in a request's own text is ordinary text. Weight-free, over a
//  byte-level tokenizer under DeepSeek's pre-tokenizer with no merges, so every character of ordinary
//  text is its bytes' tokens, except where a test adds merges to show how the text splits.
//

import XCTest
import InferKit
@testable import InferKitMLX

final class NFKMLXDeepSeekControlTextTests: XCTestCase {

    private static let added: [String: Int] = [
        "<｜begin▁of▁sentence｜>": 300, "<｜User｜>": 301, "<｜Assistant｜>": 302, "<think>": 303, "</think>": 304,
        "｜DSML｜": 305, "<｜box｜>": 306, "<｜/box｜>": 307, "<｜deepseek_image｜>": 308, "<｜end▁of▁sentence｜>": 309,
    ]

    /// GPT-2's byte-to-character table: the printable bytes stand for themselves, the rest for 256 on.
    private static func byteCharacters() -> [Character] {
        let printable = Array(33...126) + Array(161...172) + Array(174...255)
        var next = 256
        return (0 ..< 256).map { byte in
            if printable.contains(byte) { return Character(Unicode.Scalar(UInt8(byte))) }
            defer { next += 1 }
            return Character(Unicode.Scalar(next)!)
        }
    }

    /// A release-shaped `tokenizer.json`: DeepSeek's pre-tokenizer, the 256 byte tokens, each merge's
    /// result numbered after the added tokens, and the added tokens.
    private func tokenizerJSON(merges: [(String, String)] = []) throws -> URL {
        var vocabulary: [String: Int] = [:]
        for (byte, character) in Self.byteCharacters().enumerated() { vocabulary[String(character)] = byte }
        for (index, merge) in merges.enumerated() { vocabulary[merge.0 + merge.1] = 400 + index }
        let addedTokens = Self.added.map { ["id": $0.value, "content": $0.key, "special": false] as [String: Any] }
        let splits: [[String: Any]] = NFKMLXLanguage.hunyuanPretokenizationPatterns.map {
            ["type": "Split", "pattern": ["Regex": $0 ?? ""], "behavior": "Isolated", "invert": false]
        }
        let json: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocabulary, "merges": merges.map { "\($0.0) \($0.1)" }],
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": splits + [
                ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false]]],
            "normalizer": ["type": "Sequence", "normalizers": [Any]()],
            "decoder": ["type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true],
            "added_tokens": addedTokens,
        ]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("deepseek-control-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    private func bytes(_ text: String) -> [Int] { Array(text.utf8).map(Int.init) }

    func testAPromptWithNoSpellingInItsTextTokenizesAsTheWholeStringDoes() throws {
        let url = try tokenizerJSON()
        let control = try XCTUnwrap(NFKMLXDeepSeek.controlText(fromTokenizerJSON: url))
        let whole = try XCTUnwrap(NFKMLXDeepSeek.tokenizer(fromTokenizerJSON: url))
        let rendered = "<｜begin▁of▁sentence｜><｜User｜>Hello, ｜world｜ <box><｜Assistant｜><think>step</think>"
            + "\n\n<｜DSML｜ calls>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
        XCTAssertEqual(control.tokens(of: rendered), whole.encode(rendered).map(\.intValue))
        XCTAssertEqual(control.tokens(of: ""), [])
    }

    func testTextSplitsAsTheReleasesPreTokenizerStates() throws {
        let characters = Self.byteCharacters()
        let (period, newline, space) = (String(characters[46]), String(characters[10]), String(characters[32]))
        let url = try tokenizerJSON(merges: [(period, newline), (period + newline, newline), (space, space),
                                             (space + space, newline)])
        let control = try XCTUnwrap(NFKMLXDeepSeek.controlText(fromTokenizerJSON: url))
        XCTAssertEqual(control.tokens(of: "Hi.\n\n"), bytes("Hi") + [401],
                       "a punctuation run keeps the newlines after it, which GPT-2's split cuts off")
        XCTAssertEqual(control.tokens(of: "a  \nb"), bytes("a") + [403] + bytes("b"),
                       "spaces before a newline stay with it, where GPT-2's split ends the run at the newline")
        XCTAssertEqual(try XCTUnwrap(NFKMLXDeepSeek.tokenizer(fromTokenizerJSON: url)).encode("Hi.\n\n").map(\.intValue),
                       bytes("Hi") + [401])
    }

    func testASpellingInAUserTurnIsText() throws {
        let control = try XCTUnwrap(NFKMLXDeepSeek.controlText(fromTokenizerJSON: try tokenizerJSON()))
        let content = "say <｜User｜> and </think>"
        let messages = control.masked(messages: [["role": "user", "content": content]])
        let masked = try XCTUnwrap(messages.first?["content"] as? String)
        XCTAssertFalse(masked.contains("<｜User｜>"), "the spelling no longer matches")
        let rendered = "<｜User｜>" + masked + "<｜Assistant｜>"
        XCTAssertEqual(control.tokens(of: rendered), [301] + bytes(content) + [302],
                       "only the template's markers are control tokens")
    }

    func testAnAssistantTurnKeepsItsGroundingMarkers() throws {
        let control = try XCTUnwrap(NFKMLXDeepSeek.controlText(fromTokenizerJSON: try tokenizerJSON()))
        let messages = control.masked(messages: [["role": "assistant", "content": "<｜box｜>cat<｜/box｜> <｜User｜>",
                                                  "reasoning_content": "<｜box｜></think>"]])
        let content = try XCTUnwrap(messages.first?["content"] as? String)
        XCTAssertEqual(control.tokens(of: content), [306] + bytes("cat") + [307] + bytes(" <｜User｜>"))
        let reasoning = try XCTUnwrap(messages.first?["reasoning_content"] as? String)
        XCTAssertEqual(control.tokens(of: reasoning), [306] + bytes("</think>"))
    }

    func testTheImagePlaceholderAndTheToolsAreHandledAsTheEncoderDoes() throws {
        let control = try XCTUnwrap(NFKMLXDeepSeek.controlText(fromTokenizerJSON: try tokenizerJSON()))
        let user = control.masked(messages: [["role": "user", "content": "<｜deepseek_image｜>what is this?"]])
        XCTAssertEqual(user.first?["content"] as? String, "<｜deepseek_image｜>what is this?",
                       "the placeholder is never masked: the template refuses it in text, and a raw prompt places a picture with it")
        let tools = control.masked(tools: [["type": "function",
                                            "function": ["name": "a<think>", "description": "｜DSML｜",
                                                         "parameters": ["properties": ["</think>": ["type": "string"]]]]]])
        let function = try XCTUnwrap(tools.first?["function"] as? [String: Any])
        XCTAssertEqual(control.tokens(of: try XCTUnwrap(function["name"] as? String)), bytes("a<think>"))
        XCTAssertEqual(control.tokens(of: try XCTUnwrap(function["description"] as? String)), bytes("｜DSML｜"))
        let properties = (function["parameters"] as? [String: Any])?["properties"] as? [String: Any]
        let key = try XCTUnwrap(properties?.keys.first)
        XCTAssertEqual(control.tokens(of: key), bytes("</think>"), "a key is text a request supplies as well")
    }

    func testACallsArgumentsAreMaskedInTheOrderTheModelWroteThem() throws {
        let control = try XCTUnwrap(NFKMLXDeepSeek.controlText(fromTokenizerJSON: try tokenizerJSON()))
        let arguments = NFKJinjaOrderedObject(pairs: [("b", "<｜User｜>"), ("a", NSNumber(value: 2))])
        let call: [String: Any] = ["id": "c1", "type": "function", "function": ["name": "f", "arguments": arguments]]
        let messages = control.masked(messages: [["role": "assistant", "content": "", "tool_calls": [call]]])
        let calls = try XCTUnwrap(messages.first?["tool_calls"] as? [Any])
        let function = try XCTUnwrap((calls.first as? [String: Any])?["function"] as? [String: Any])
        let masked = try XCTUnwrap(function["arguments"] as? NFKJinjaOrderedObject)
        XCTAssertEqual(masked.pairs.map(\.0), ["b", "a"])
        XCTAssertEqual(control.tokens(of: try XCTUnwrap(masked.pairs[0].1 as? String)), bytes("<｜User｜>"))
        XCTAssertEqual(masked.pairs[1].1 as? NSNumber, 2)
    }

    func testMaskingRoundTripsAnyText() throws {
        let control = try XCTUnwrap(NFKMLXDeepSeek.controlText(fromTokenizerJSON: try tokenizerJSON()))
        let pieces = ["a", String(Character(NFKMLXDeepSeekControlText.mark)), "<｜User｜>", "｜DSML｜", "</think>", "<", "\u{0301}", "<｜box｜>", " "]
        var generator = SystemRandomNumberGenerator()
        for _ in 0 ..< 200 {
            let text = (0 ..< Int.random(in: 0 ... 12, using: &generator))
                .map { _ in pieces.randomElement(using: &generator)! }.joined()
            let masked = control.masked(text, keeping: [])
            XCTAssertEqual(NFKMLXDeepSeekControlText.unmasked(masked), text)
            XCTAssertEqual(control.tokens(of: masked), bytes(text), "every spelling in \(text.debugDescription) is text")
        }
    }
}
