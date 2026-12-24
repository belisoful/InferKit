//
//  NFKMLXStopSequences.swift
//  InferKitMLX
//
//  The strings that end a reply: read from a request, looked for in the reply as it grows, and cut from the
//  finished one.
//

import Foundation
import InferKit

/// The strings that end a run's reply, and where in the reply they count.
///
/// @discussion A reply ends before the first match of a stop sequence, which the reply does not hold. The run
/// ends at the token that completes the match, and its usage counts every token generated.
/// - The first match is the one that ends earliest. Of two that end together, the one listed first counts.
/// - Only the answer is searched. A stop sequence inside a reasoning chain neither ends the run nor cuts the
///   chain.
/// - A tool call is never cut. Where the request offers tools, the search ends at the first marker of the call
///   syntax. A syntax with no marker, such as a bare JSON call, reads as answer text.
/// - The end of a growing reply that may still turn into one of those markers waits for the next token.
/// - The strings compare as UTF-8, so a match is the same however the tokens divide it.
struct NFKMLXStopSequences: Sendable {
    let strings: [String]
    private let needles: [[UInt8]]
    private let format: NFKMLXReasoningFormat?
    private let opensChain: Bool
    private let callMarkers: [[UInt8]]
    private let markers: [[UInt8]]

    /// `strings` without the empty ones, or nil where none is left. `format`, `opensChain`, and `callMarkers`
    /// are what the reply is split at.
    init?(_ strings: [String], format: NFKMLXReasoningFormat? = nil, opensChain: Bool = false,
          callMarkers: [String] = []) {
        let kept = strings.filter { !$0.isEmpty }
        guard !kept.isEmpty else { return nil }
        self.strings = kept
        needles = kept.map { Array($0.utf8) }
        self.format = format
        self.opensChain = opensChain
        self.callMarkers = callMarkers.filter { !$0.isEmpty }.map { Array($0.utf8) }
        let reasoning: [String] = format.map { [$0.opening, $0.closing] + $0.answerPrefixForms } ?? []
        markers = (reasoning + callMarkers).filter { !$0.isEmpty }.map { Array($0.utf8) }
    }

    /// The request's `NFKParameterStopSequences`, or nil where it sets none or only empty strings.
    init?(request: NFKInferenceRequest, format: NFKMLXReasoningFormat? = nil, opensChain: Bool = false,
          callMarkers: [String] = []) throws {
        self.init(try Self.strings(from: request), format: format, opensChain: opensChain, callMarkers: callMarkers)
    }

    /// The request's `NFKParameterStopSequences`: an array of strings, or a lone string as a list of one. An
    /// empty string stops nothing.
    ///
    /// - Throws: ``NFKMLXError/unsupportedConfiguration(_:)`` for another value, or an array holding one.
    static func strings(from request: NFKInferenceRequest) throws -> [String] {
        guard let value = request.parameter(forKey: NFKParameterStopSequences) else { return [] }
        if let string = value as? String { return [string] }
        guard let list = value as? [Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(NFKParameterStopSequences) is \(value); it takes a string or an "
                                                       + "array of strings")
        }
        return try list.enumerated().map { index, element in
            guard let string = element as? String else {
                throw NFKMLXError.unsupportedConfiguration("\(NFKParameterStopSequences) holds \(element) at index \(index); "
                                                           + "it takes a string or an array of strings")
            }
            return string
        }
    }

    // MARK: Matching

    /// `text`, a finished reply, up to its first match, and whether it holds one.
    func cut(_ text: String) -> (text: String, stopped: Bool) {
        let bytes = Array(text.utf8)
        guard let region = region(of: bytes, finished: true), let match = firstMatch(in: bytes, region: region) else {
            return (text, false)
        }
        return (String(decoding: bytes[..<match.lowerBound], as: UTF8.self), true)
    }

    /// ``cut(_:)`` where the run has stop sequences, and `text` as it is otherwise.
    static func cut(_ text: String, at stops: NFKMLXStopSequences?) -> (text: String, stopped: Bool) {
        stops?.cut(text) ?? (text, false)
    }

    /// Whether `text`, a reply still growing, holds a match that no further token can undo.
    func reached(in text: String) -> Bool {
        let bytes = Self.settledBytes(of: text)
        guard let region = region(of: bytes, finished: false), let match = firstMatch(in: bytes, region: region) else {
            return false
        }
        return match.upperBound <= bytes.count - Self.pendingLength(of: markers, in: bytes[...])
    }

    /// Whether `text`, a reply still growing, stands in its answer: outside a reasoning chain, and not at the end
    /// of a piece that may still become a marker.
    func standsInAnswer(_ text: String) -> Bool {
        let bytes = Self.settledBytes(of: text)
        return region(of: bytes, finished: false) != nil && Self.pendingLength(of: markers, in: bytes[...]) == 0
    }

    /// `text`, a reply still growing, without its first match or the trailing piece that may become one, so
    /// each partial reply begins the finished one.
    func settled(_ text: String) -> String {
        let bytes = Self.settledBytes(of: text)
        guard let region = region(of: bytes, finished: true) else { return text }
        let end: Int
        if let match = firstMatch(in: bytes, region: region) {
            end = match.lowerBound
        } else if region.upperBound == bytes.count {
            end = bytes.count - Self.pendingLength(of: needles, in: bytes[region])
        } else {
            end = bytes.count
        }
        return String(decoding: bytes[..<end], as: UTF8.self)
    }

    /// `onToken` for a run that also ends where the reply reaches one of `stops`, or `onToken` itself where
    /// there are none.
    ///
    /// @discussion Each token decodes only the end of the reply. The whole reply is read where that end holds a
    /// stop sequence, or is too short to hold any stop sequence with a marker and the token after it, as where
    /// tokens decode to nothing. `reached` reads the whole reply for a backend whose finished text differs from
    /// `decode`'s; nil applies ``reached(in:)`` to `decode`'s.
    static func watching(_ stops: NFKMLXStopSequences?, decode: @escaping ([Int]) -> String,
                         onToken: ((Int) -> Bool)? = nil, reached: (([Int]) -> Bool)? = nil) -> ((Int) -> Bool)? {
        guard let stops else { return onToken }
        var produced = [Int]()
        let longestStop = stops.needles.map(\.count).max() ?? 0
        let longestMarker = stops.markers.map(\.count).max() ?? 0
        let reach = longestStop + longestMarker
        let span = reach + 16
        return { token in
            produced.append(token)
            if let onToken, !onToken(token) { return false }
            if produced.count > span {
                let end = Array(decode(Array(produced.suffix(span))).utf8)
                let holdsStop = stops.needles.contains { range(of: $0, in: end, from: 0) != nil }
                if !holdsStop, end.count - decode([token]).utf8.count >= reach { return true }
            }
            return !(reached?(produced) ?? stops.reached(in: decode(produced)))
        }
    }

    /// The bytes of the reply that stop sequences are looked for in, or nil inside a reasoning chain. In a
    /// growing reply it is nil too while the text may still open a chain or the answer's header.
    private func region(of bytes: [UInt8], finished: Bool) -> Range<Int>? {
        var start = 0
        if let format {
            if let closing = Self.range(of: Array(format.closing.utf8), in: bytes, from: 0) {
                start = Self.pastWhitespace(bytes, from: closing.upperBound)
                if let prefix = Self.range(of: Array(format.answerPrefix.utf8), in: bytes, from: closing.upperBound) {
                    start = Self.pastWhitespace(bytes, from: prefix.upperBound)
                } else if !format.answerPrefix.isEmpty, !finished, headerEnd(in: bytes, from: start) == nil {
                    return nil
                }
            } else if opensChain || Self.range(of: Array(format.opening.utf8), in: bytes, from: 0) != nil {
                return nil
            } else if !finished, Self.pastWhitespace(bytes, from: 0) == bytes.count {
                return nil
            }
            start = headerEnd(in: bytes, from: start) ?? start
        }
        let calls = callMarkers.compactMap { Self.range(of: $0, in: bytes, from: start)?.lowerBound }
        return start ..< (calls.min() ?? bytes.count)
    }

    /// Where the answer's header ends, for a header that opens the text at `start`.
    private func headerEnd(in bytes: [UInt8], from start: Int) -> Int? {
        let lead = Self.pastWhitespace(bytes, from: start)
        for form in format?.answerPrefixForms ?? [] where bytes[lead...].starts(with: form.utf8) {
            return lead + form.utf8.count
        }
        return nil
    }

    /// The match in `region` that ends earliest, the one listed first of those that end together.
    private func firstMatch(in bytes: [UInt8], region: Range<Int>) -> Range<Int>? {
        var first: Range<Int>?
        for needle in needles {
            guard let match = Self.range(of: needle, in: bytes, from: region.lowerBound),
                  match.upperBound <= region.upperBound else { continue }
            if let earlier = first, earlier.upperBound <= match.upperBound { continue }
            first = match
        }
        return first
    }

    // MARK: Bytes

    /// `text` without a trailing replacement character, which a character split across tokens decodes to until
    /// its last byte arrives.
    private static func settledBytes(of text: String) -> [UInt8] {
        var bytes = Array(text.utf8)
        let replacement: [UInt8] = [0xEF, 0xBF, 0xBD]
        while bytes.count >= replacement.count, bytes.suffix(replacement.count).elementsEqual(replacement) {
            bytes.removeLast(replacement.count)
        }
        return bytes
    }

    /// The length of the longest end of `bytes` that begins, and does not complete, one of `needles`.
    private static func pendingLength(of needles: [[UInt8]], in bytes: ArraySlice<UInt8>) -> Int {
        var longest = 0
        for needle in needles {
            var length = Swift.min(needle.count - 1, bytes.count)
            while length > longest {
                if bytes.suffix(length).elementsEqual(needle.prefix(length)) {
                    longest = length
                }
                length -= 1
            }
        }
        return longest
    }

    private static func range(of needle: [UInt8], in bytes: [UInt8], from start: Int) -> Range<Int>? {
        guard let head = needle.first, start >= 0, bytes.count - start >= needle.count else { return nil }
        for position in start ... (bytes.count - needle.count) where bytes[position] == head {
            if bytes[position ..< position + needle.count].elementsEqual(needle) {
                return position ..< position + needle.count
            }
        }
        return nil
    }

    private static func pastWhitespace(_ bytes: [UInt8], from start: Int) -> Int {
        var position = start
        while position < bytes.count, bytes[position] == 0x20 || (0x09 ... 0x0D).contains(bytes[position]) {
            position += 1
        }
        return position
    }
}
