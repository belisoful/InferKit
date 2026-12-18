//
//  NFKMLXDeepSeekControlText.swift
//  InferKitMLX
//
//  A DeepSeek V4.1 prompt tokenized so that only the chat template's own control tokens become
//  control tokens: a control token's spelling in text a request supplies is ordinary text.
//

import Foundation
import InferKit

/// Text a request supplies, rewritten before a chat template renders it.
protocol NFKMLXPromptTextMasking {
    /// The messages with their text rewritten.
    func masked(messages: [[String: Any]]) -> [[String: Any]]
    /// The tool declarations with their text rewritten.
    func masked(tools: [[String: Any]]) -> [[String: Any]]
}

/// A release's control tokens and its tokenizer without them, which together tokenize a rendered
/// prompt the way DeepSeek V4.1's `encoding.tokenize_prompt` does.
///
/// @discussion Every added token of the release is a control token here, special or not, as the
/// release's encoder treats it. Before the template renders, every control-token spelling in the
/// request's own text is masked: a mark (U+FDD0, a noncharacter) goes between its characters, so
/// the spelling no longer matches, and a mark the text already holds is doubled. After rendering,
/// every spelling that still matches came from the template and becomes its id; the text between
/// two of them has its marks undone and is encoded with no added token matched. An assistant turn
/// keeps the eight grounding markers (`<｜box｜>`, `<｜ref｜>`, and the rest), which the model writes and
/// reads back as control tokens. The image placeholder is never masked: a release template refuses
/// it in message text, and a placeholder the caller wrote places the request's picture.
///
/// A prompt whose text holds no control-token spelling tokenizes exactly as the release's
/// tokenizer encodes the whole rendered string, because both split it at the same matches and
/// encode the same pieces between them.
struct NFKMLXDeepSeekControlText: NFKMLXPromptTextMasking {

    /// The release's added tokens: each spelling's id.
    let identifiers: [String: Int]
    /// The release's tokenizer with no added token registered, which encodes every spelling as text.
    let plain: NFKTokenizer
    /// Every added token's spelling, longest first, which is how the core tokenizer matches them.
    private let pattern: NSRegularExpression

    /// The markers an assistant turn writes around the regions it grounds in a picture.
    static let groundingMarkers: Set<String> = ["<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>",
                                               "<｜/box｜>", "<｜box｜>", "<｜/ref｜>", "<｜ref｜>"]
    /// The placeholder an image's span replaces.
    static let imagePlaceholder = "<｜deepseek_image｜>"
    // Swift refuses a noncharacter in a literal, so the scalar is built from its value.
    static let mark = Unicode.Scalar(0xFDD0 as UInt32)!

    init?(identifiers: [String: Int], plain: NFKTokenizer) {
        guard !identifiers.isEmpty else { return nil }
        let alternatives = identifiers.keys.sorted { ($0 as NSString).length > ($1 as NSString).length }
            .map(NSRegularExpression.escapedPattern(for:))
        guard let pattern = try? NSRegularExpression(pattern: alternatives.joined(separator: "|")) else { return nil }
        self.identifiers = identifiers
        self.plain = plain
        self.pattern = pattern
    }

    func masked(messages: [[String: Any]]) -> [[String: Any]] {
        messages.map { message in
            let kept = message["role"] as? String == "assistant"
                ? Self.groundingMarkers.union([Self.imagePlaceholder]) : [Self.imagePlaceholder]
            return masked(message, keeping: kept) as? [String: Any] ?? message
        }
    }

    func masked(tools: [[String: Any]]) -> [[String: Any]] {
        tools.map { masked($0, keeping: [Self.imagePlaceholder]) as? [String: Any] ?? $0 }
    }

    /// The token ids of a prompt rendered from masked text.
    func tokens(of rendered: String) -> [Int] {
        var ids: [Int] = []
        var cursor = 0
        let text = rendered as NSString
        for match in pattern.matches(in: rendered, range: NSRange(location: 0, length: text.length)) {
            appendText(text.substring(with: NSRange(location: cursor, length: match.range.location - cursor)), to: &ids)
            ids.append(identifiers[text.substring(with: match.range)] ?? 0)
            cursor = match.range.location + match.range.length
        }
        appendText(text.substring(from: cursor), to: &ids)
        return ids
    }

    private func appendText(_ text: String, to ids: inout [Int]) {
        guard !text.isEmpty else { return }
        ids += plain.encode(Self.unmasked(text)).map(\.intValue)
    }

    private func masked(_ value: Any, keeping kept: Set<String>) -> Any {
        switch value {
        case let text as String:
            return masked(text, keeping: kept)
        case let object as NFKJinjaOrderedObject:
            return NFKJinjaOrderedObject(pairs: object.pairs.map { (masked($0.0, keeping: kept), masked($0.1, keeping: kept)) })
        case let dictionary as [String: Any]:
            var rewritten: [String: Any] = [:]
            for (key, member) in dictionary { rewritten[masked(key, keeping: kept)] = masked(member, keeping: kept) }
            return rewritten
        case let array as [Any]:
            return array.map { masked($0, keeping: kept) }
        default:
            return value
        }
    }

    /// `text` with each control-token spelling outside `kept` broken by marks.
    func masked(_ text: String, keeping kept: Set<String>) -> String {
        let source = text as NSString
        var scalars = String.UnicodeScalarView()
        var cursor = 0
        func escape(_ piece: String) {
            for scalar in piece.unicodeScalars {
                scalars.append(scalar)
                if scalar == Self.mark { scalars.append(scalar) }
            }
        }
        for match in pattern.matches(in: text, range: NSRange(location: 0, length: source.length)) {
            escape(source.substring(with: NSRange(location: cursor, length: match.range.location - cursor)))
            let spelling = source.substring(with: match.range)
            if kept.contains(spelling) {
                scalars.append(contentsOf: spelling.unicodeScalars)
            } else {
                for (index, scalar) in spelling.unicodeScalars.enumerated() {
                    if index > 0 { scalars.append(Self.mark) }
                    scalars.append(scalar)
                }
            }
            cursor = match.range.location + match.range.length
        }
        escape(source.substring(from: cursor))
        return String(scalars)
    }

    /// Masked text restored: a doubled mark is one mark the text held, and a single mark is dropped.
    static func unmasked(_ text: String) -> String {
        guard text.unicodeScalars.contains(mark) else { return text }
        var scalars = String.UnicodeScalarView()
        var pending = false
        for scalar in text.unicodeScalars {
            if scalar == mark {
                if pending { scalars.append(mark) }
                pending.toggle()
            } else {
                pending = false
                scalars.append(scalar)
            }
        }
        return String(scalars)
    }
}

extension NFKMLXDeepSeek {

    /// The control text of a release's `tokenizer.json`: its added tokens and its tokenizer without
    /// them. Nil when the file does not read or registers no added token.
    static func controlText(fromTokenizerJSON url: URL) -> NFKMLXDeepSeekControlText? {
        guard let data = try? Data(contentsOf: url),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let plain = tokenizer(fromTokenizerJSON: url, json: json, registersAddedTokens: false) else { return nil }
        return NFKMLXDeepSeekControlText(identifiers: addedTokens(json), plain: plain)
    }
}
