//
//  NFKMLXReplyControlTestSupport.swift
//  InferKitMLXTests
//
//  The checks every backend that writes text answers alike: where a stop sequence ends its reply, and what it
//  does with a repetition penalty. Each takes the backend, the inputs of one request, and the parameters that
//  request needs.
//

import Foundation
import InferKit
import XCTest
@testable import InferKitMLX

enum NFKMLXReplyControlTestSupport {

    /// A string no test vocabulary writes.
    static let absent = "\u{1F9EA}"

    struct Reply {
        var text: String
        /// Nil for a backend that reports no usage.
        var tokens: Int?
        var finish: String?
    }

    static func reply(_ backend: NFKInferenceBackend, _ inputs: [String: Any], _ parameters: [String: Any]) throws -> Reply {
        var all = parameters
        // Each run prefills its whole prompt, so runs of one request compute the same logits.
        if backend.supportedParameterKeys?.contains(NFKMLXGenerationParameterKey.reusesPromptCache) == true {
            all[NFKMLXGenerationParameterKey.reusesPromptCache] = false
        }
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: inputs, parameters: all))
        let usage = result.output(forKey: NFKOutputUsage) as? [String: Int]
        return Reply(text: result.output(forKey: NFKOutputText) as? String ?? "", tokens: usage?[NFKUsageOutputTokens],
                     finish: result.output(forKey: NFKOutputFinishReason) as? String)
    }

    /// Two adjacent characters inside `text`, past its first and before its last.
    static func innerPair(_ text: String) -> String? {
        let characters = Array(text)
        guard characters.count >= 4 else { return nil }
        let plain = { (character: Character) -> Bool in
            (character.asciiValue.map { (0x21 ... 0x7E).contains($0) } ?? false) && character != "<"
        }
        for index in 1 ..< characters.count - 2 where plain(characters[index]) && plain(characters[index + 1]) {
            let pair = String(characters[index ... index + 1])
            guard let match = text.range(of: pair, options: .literal) else { continue }
            let before = text[..<match.lowerBound].last
            let after = text[match.upperBound...]
            if before.map(plain) ?? true, after.contains(where: plain) { return pair }
        }
        return nil
    }

    /// A seeded sampled run whose reply holds an inner pair of characters: random weights sample varied tokens,
    /// where greedy decoding settles on one, and a temperature of 4 flattens a peaked row. `length` is the token limit.
    static func variedRun(_ name: String, _ backend: NFKInferenceBackend, _ inputs: [String: Any],
                          _ parameters: [String: Any], length: Int) throws
        -> (parameters: [String: Any], whole: Reply, stop: String) {
        for seed in 1 ... 40 {
            var all = parameters
            all[NFKParameterTemperature] = 4
            all[NFKParameterSeed] = seed
            all[NFKParameterMaxTokens] = length
            let whole = try reply(backend, inputs, all)
            if let stop = innerPair(whole.text) {
                return (all, whole, stop)
            }
        }
        return try XCTUnwrap(nil, "\(name): no seed from 1 to 40 writes four characters")
    }

    /// A stop sequence ends the reply before its first match, at the token that completes it; one the reply
    /// never reaches changes nothing; and a value that is no string is refused by name.
    ///
    /// - Returns: The parameters of the stopped run and its reply.
    @discardableResult
    static func checkStopSequences(_ name: String, _ backend: NFKInferenceBackend, _ inputs: [String: Any],
                                   _ parameters: [String: Any] = [:], length: Int = 12) throws
        -> (parameters: [String: Any], text: String) {
        XCTAssertEqual(backend.supportedParameterKeys?.contains(NFKParameterStopSequences), true, "\(name) declares the key")
        let (base, whole, stop) = try variedRun(name, backend, inputs, parameters, length: length)
        func run(_ stops: Any, limit: Int? = nil) throws -> Reply {
            var all = base
            all[NFKParameterStopSequences] = stops
            all[NFKParameterMaxTokens] = limit ?? length
            return try reply(backend, inputs, all)
        }
        let match = try XCTUnwrap(whole.text.range(of: stop, options: .literal))
        let expected = String(whole.text[..<match.lowerBound])
        let stopped = try run([stop])
        XCTAssertEqual(stopped.text, expected, "\(name) stops before \(stop) in \(whole.text)")
        if let tokens = stopped.tokens {
            XCTAssertLessThan(tokens, try XCTUnwrap(whole.tokens), "\(name) generates no token past the stop")
            XCTAssertEqual(stopped.finish, NFKFinishReasonStop, name)
            XCTAssertTrue(try run([absent], limit: tokens).text.range(of: stop, options: .literal) != nil, "\(name): the last token completes the stop")
            XCTAssertFalse(try run([absent], limit: tokens - 1).text.range(of: stop, options: .literal) != nil, "\(name): the run ends at that token")
            XCTAssertEqual(try run([stop], limit: tokens).finish, NFKFinishReasonStop,
                           "\(name): a stop reached at the token limit is a stop")
        }
        XCTAssertEqual(try run(stop).text, expected, "\(name) takes a lone string")
        XCTAssertEqual(try run(["", absent, stop]).text, expected, "\(name) skips an empty string")

        for harmless in [[absent], [""], [String]()] {
            let unchanged = try run(harmless)
            XCTAssertEqual(unchanged.text, whole.text, "\(name) \(harmless)")
            XCTAssertEqual(unchanged.tokens, whole.tokens, "\(name) \(harmless)")
            XCTAssertEqual(unchanged.finish, whole.finish, "\(name) \(harmless)")
        }
        let refused: [Any] = [[stop, 7] as [Any], 7, ["stop": stop]]
        for value in refused {
            XCTAssertThrowsError(try run(value), "\(name) \(value)") { error in
                XCTAssertTrue(error.localizedDescription.contains(NFKParameterStopSequences),
                              "\(name): \(error.localizedDescription)")
            }
        }
        var stopping = base
        stopping[NFKParameterStopSequences] = [stop]
        return (stopping, expected)
    }

    /// A penalty of 1 samples as no penalty does, and a value outside the range is refused by name.
    static func checkRepetitionPenaltyValues(_ name: String, _ backend: NFKInferenceBackend, _ inputs: [String: Any],
                                             _ parameters: [String: Any] = [:]) throws {
        XCTAssertEqual(backend.supportedParameterKeys?.contains(NFKParameterRepetitionPenalty), true, "\(name) declares the key")
        for temperature in [0, 1] {
            var all = parameters
            all[NFKParameterTemperature] = temperature
            all[NFKParameterSeed] = 3
            all[NFKParameterMaxTokens] = 8
            let plain = try reply(backend, inputs, all)
            all[NFKParameterRepetitionPenalty] = 1
            XCTAssertEqual(try reply(backend, inputs, all).text, plain.text, "\(name) at temperature \(temperature)")
        }
        let refused: [Any] = [0, -1.5, Double.nan, Double.infinity, "1.1"]
        for value in refused {
            var all = parameters
            all[NFKParameterMaxTokens] = 1
            all[NFKParameterRepetitionPenalty] = value
            XCTAssertThrowsError(try reply(backend, inputs, all), "\(name) \(value)") { error in
                XCTAssertTrue(error.localizedDescription.contains(NFKParameterRepetitionPenalty),
                              "\(name): \(error.localizedDescription)")
            }
        }
    }

    // MARK: Tokenizers and scripts

    /// A byte-level tokenizer whose ids 0 … 3 are the letters of "hello" and every other id its own bracketed
    /// number, so a reply's text names its tokens.
    static func numberedTokenizer(size: Int = 512) throws -> NFKTokenizer {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NFKMLXReplyControl-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var vocabulary: [String: Int] = ["h": 0, "e": 1, "l": 2, "o": 3]
        for id in 4 ..< size {
            vocabulary["[\(id)]"] = id
        }
        try JSONSerialization.data(withJSONObject: vocabulary).write(to: directory.appendingPathComponent("vocab.json"))
        try "#version: 0.2\n".write(to: directory.appendingPathComponent("merges.txt"), atomically: true, encoding: .utf8)
        return try NFKTokenizer(forManifest: ["tokenizer": ["type": "bpe-bytelevel"]], directory: directory)
    }

    /// The tokens a reply under ``numberedTokenizer(size:)`` names, each as its own piece of text.
    static func pieces(_ text: String) -> [String] {
        var pieces = [String]()
        var open = ""
        for character in text {
            if character == "[" || !open.isEmpty {
                open.append(character)
                if character == "]" {
                    pieces.append(open)
                    open = ""
                }
            } else {
                pieces.append(String(character))
            }
        }
        return open.isEmpty ? pieces : pieces + [open]
    }
}
