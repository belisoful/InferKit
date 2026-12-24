//
//  NFKMLXReplyControlTestSupport.swift
//  InferKitMLXTests
//
//  The checks every backend that writes text answers alike: where a stop sequence ends its reply, and what it
//  does with a repetition penalty; and what each answers alike as a job: the reply it reports as it generates,
//  and the backend a cancelled run leaves. Each takes the backend, the inputs of one request, and the parameters
//  that request needs.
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
        var reasoning: String?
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
                     finish: result.output(forKey: NFKOutputFinishReason) as? String,
                     reasoning: result.output(forKey: NFKOutputReasoning) as? String)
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

    /// A seeded sampled run whose reply is all answer and holds an inner pair of characters: random weights sample varied tokens,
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
            if whole.reasoning == nil, let stop = innerPair(whole.text) {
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

    // MARK: Jobs

    /// The parameters of a seeded sampled run whose reply is at least four tokens and four characters of answer,
    /// so a job over them reports text and can be cancelled at its third token under any longer limit.
    static func steadyRun(_ name: String, _ backend: NFKInferenceBackend, _ inputs: [String: Any],
                          _ parameters: [String: Any] = [:], length: Int = 12) throws -> [String: Any] {
        for seed in 1 ... 40 {
            var all = parameters
            all[NFKParameterTemperature] = 4
            all[NFKParameterSeed] = seed
            all[NFKParameterMaxTokens] = length
            let outputs = try uncached(backend, inputs, all).outputs
            let tokens = (outputs[NFKOutputUsage] as? [String: Int])?[NFKUsageOutputTokens] ?? 0
            let characters = (outputs[NFKOutputText] as? String)?.count ?? 0
            if tokens >= 4, characters >= 4, outputs[NFKOutputReasoning] == nil {
                return all
            }
        }
        return try XCTUnwrap(nil, "\(name): no seed from 1 to 40 writes four tokens")
    }

    /// The result of a run that continues no conversation and keeps none.
    private static func uncached(_ backend: NFKInferenceBackend, _ inputs: [String: Any],
                                 _ parameters: [String: Any]) throws -> NFKInferenceResult {
        try backend.runInference(for: NFKInferenceRequest(inputs: inputs, parameters: withoutReuse(backend, parameters)))
    }

    private static func withoutReuse(_ backend: NFKInferenceBackend, _ parameters: [String: Any]) -> [String: Any] {
        var all = parameters
        if backend.supportedParameterKeys?.contains(NFKMLXGenerationParameterKey.reusesPromptCache) == true {
            all[NFKMLXGenerationParameterKey.reusesPromptCache] = false
        }
        return all
    }

    /// Submits a request and waits until its run has ended, which for a cancelled job is after the job finished.
    /// The run cannot read the request before `report` is the job's progress handler, so `report` sees every
    /// report. `cancelled` cancels the job before the run can read the request.
    @discardableResult
    static func submitted(_ name: String, _ backend: NFKInferenceBackend, _ inputs: [String: Any], _ parameters: [String: Any],
                          cancelled: Bool = false, report: @escaping (NFKInferenceJob) -> Void) throws -> NFKInferenceJob {
        let ended = XCTestExpectation(description: "\(name) ended")
        let job = try autoreleasepool { () -> NFKInferenceJob in
            let request = NFKMLXHeldRequest(inputs: inputs, parameters: parameters)
            request.onRelease = { ended.fulfill() }
            let job = try XCTUnwrap(backend.submitInferenceJob?(for: request), name)
            job.progressHandler = report
            if cancelled { job.cancel() }
            request.open()
            return job
        }
        XCTAssertEqual(XCTWaiter().wait(for: [ended], timeout: 60), .completed, "\(name): the run ends")
        return job
    }

    /// A job's partial replies each begin the next and the final one, and its result is the synchronous run's,
    /// with and without a stop sequence where the backend takes one.
    static func checkJob(_ name: String, _ backend: NFKInferenceBackend, _ inputs: [String: Any],
                         _ parameters: [String: Any]) throws {
        (backend as? NFKMLXPartialReporting)?.partialResultInterval = 0
        let first = try uncached(backend, inputs, parameters)
        let whole = first.text ?? ""
        var requests: [(parameters: [String: Any], expected: NFKInferenceResult)] = [(parameters, first)]
        if backend.supportedParameterKeys?.contains(NFKParameterStopSequences) == true, !whole.isEmpty {
            var stopping = parameters
            stopping[NFKParameterStopSequences] = [String(whole.suffix(3))]
            requests.append((stopping, try uncached(backend, inputs, stopping)))
        }
        for (request, expected) in requests {
            let partials = NFKMLXPartialTexts()
            let job = try submitted(name, backend, inputs, withoutReuse(backend, request)) {
                partials.add($0.partialResult?.text)
            }
            XCTAssertEqual(job.status, .succeeded, "\(name): \(String(describing: job.error))")
            let result = try XCTUnwrap(job.result, name)
            XCTAssertEqual(NSDictionary(dictionary: result.outputs), NSDictionary(dictionary: expected.outputs), name)
            let texts = partials.all
            XCTAssertFalse(texts.isEmpty, "\(name) reports the reply as it generates")
            // Compared as bytes: a character may still take a combining mark from the next token.
            let following = texts.dropFirst() + [expected.text ?? ""]
            for (partial, next) in zip(texts, following) {
                XCTAssertTrue(next.utf8.starts(with: partial.utf8), "\(name): \(partial.debugDescription) does not begin \(next.debugDescription)")
            }
        }
    }

    /// A job cancelled at its third token ends there, reports nothing after it, and leaves the backend answering
    /// as one that never ran it: the conversation it continued is gone, and the same turn asked again computes
    /// the reply a run that keeps nothing computes. `opening` is a turn of that conversation run to its end first.
    /// `keepsConversation` names a backend that holds on to the positions a cancelled run wrote.
    static func checkCancellation(_ name: String, _ backend: NFKInferenceBackend, opening: [String: Any]? = nil,
                                  _ inputs: [String: Any], _ parameters: [String: Any],
                                  keepsConversation: Bool = false) throws {
        let expected = try reply(backend, inputs, parameters)
        var kept = parameters
        if let opening {
            kept[NFKParameterConversationKey] = "cancelled"
            _ = try backend.runInference(for: NFKInferenceRequest(inputs: opening, parameters: kept))
        }
        var long = kept
        long[NFKParameterMaxTokens] = 200
        let reports = NFKMLXReportCounter()
        let job = try submitted(name, backend, inputs, long) { job in
            if reports.increment() == 3 { job.cancel() }
        }
        XCTAssertEqual(job.status, .cancelled, name)
        XCTAssertNil(job.result, name)
        XCTAssertEqual(reports.value, 3, "\(name) reports no token past the cancel")
        XCTAssertLessThan(job.progress, 0.99, name)
        let count = NSSelectorFromString("conversationCacheCount")
        if !keepsConversation, backend.responds(to: count) {
            XCTAssertEqual((backend as? NSObject)?.value(forKey: "conversationCacheCount") as? Int, 0,
                           "\(name) keeps no conversation a cancelled run wrote")
        }
        let next = try backend.runInference(for: NFKInferenceRequest(inputs: inputs, parameters: kept))
        XCTAssertEqual(next.text, expected.text, "\(name) answers the turn asked again")
        XCTAssertEqual((next.output(forKey: NFKOutputUsage) as? [String: Int])?[NFKUsageOutputTokens], expected.tokens, name)
    }

    /// A job that reports progress and no text: its result is the synchronous run's, and cancelling it at its first
    /// report ends it there and leaves the backend answering as before.
    static func checkProgressJob(_ name: String, _ backend: NFKInferenceBackend, _ inputs: [String: Any],
                                 _ parameters: [String: Any] = [:]) throws {
        let request = NFKInferenceRequest(inputs: inputs, parameters: parameters)
        let expected = try backend.runInference(for: request).text
        let partials = NFKMLXPartialTexts()
        let reports = NFKMLXReportCounter()
        let whole = try submitted(name, backend, inputs, parameters) {
            reports.increment()
            partials.add($0.partialResult?.text)
        }
        XCTAssertEqual(whole.status, .succeeded, "\(name): \(String(describing: whole.error))")
        XCTAssertEqual(whole.result?.text, expected, name)
        XCTAssertGreaterThan(reports.value, 0, "\(name) reports its progress")
        XCTAssertEqual(partials.all, [], "\(name) reports no text")

        let ended = NFKMLXReportCounter()
        let job = try submitted(name, backend, inputs, parameters) { job in
            if ended.increment() == 1 { job.cancel() }
        }
        XCTAssertEqual(job.status, .cancelled, name)
        XCTAssertNil(job.result, name)
        XCTAssertEqual(ended.value, 1, name)
        XCTAssertEqual(try backend.runInference(for: request).text, expected, "\(name) answers after a cancelled run")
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

/// A request a background run cannot read until ``open()``, which tells when the last run holding it has ended.
final class NFKMLXHeldRequest: NFKInferenceRequest, @unchecked Sendable {
    private let gate = NSCondition()
    private var isOpen = false
    private let owner = Thread.current
    /// Runs as the request is released.
    var onRelease: (() -> Void)?

    func open() {
        gate.withLock {
            isOpen = true
            gate.broadcast()
        }
    }

    private func awaitOpen() {
        guard Thread.current !== owner else { return }
        let deadline = Date(timeIntervalSinceNow: 60)
        gate.withLock {
            while !isOpen, gate.wait(until: deadline) {}
        }
    }

    override var inputs: [String: Any] { awaitOpen(); return super.inputs }
    override var parameters: [String: Any] { awaitOpen(); return super.parameters }
    override var prompt: String? { awaitOpen(); return super.prompt }
    override var messages: [[String: Any]]? { awaitOpen(); return super.messages }
    override func input(forKey key: String) -> Any? { awaitOpen(); return super.input(forKey: key) }
    override func parameter(forKey key: String) -> Any? { awaitOpen(); return super.parameter(forKey: key) }

    deinit { onRelease?() }
}

final class NFKMLXReportCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var value: Int { lock.withLock { count } }

    @discardableResult
    func increment() -> Int {
        lock.withLock {
            count += 1
            return count
        }
    }
}

/// A backend whose job reports partial replies, with the shortest time between two.
protocol NFKMLXPartialReporting: AnyObject {
    var partialResultInterval: TimeInterval { get set }
}

extension NFKMLXLanguageBackend: NFKMLXPartialReporting {}
extension NFKMLXDecoderBackend: NFKMLXPartialReporting {}
extension NFKMLXGemmaBackend: NFKMLXPartialReporting {}
extension NFKMLXGemma4MultimodalBackend: NFKMLXPartialReporting {}
extension NFKMLXMambaBackend: NFKMLXPartialReporting {}
extension NFKMLXNemotronBackend: NFKMLXPartialReporting {}
extension NFKMLXGraniteBackend: NFKMLXPartialReporting {}
extension NFKMLXDeepSeekBackend: NFKMLXPartialReporting {}
extension NFKMLXVisionChatBackend: NFKMLXPartialReporting {}
extension NFKMLXT5Gemma2Backend: NFKMLXPartialReporting {}
extension NFKMLXVoxtralBackend: NFKMLXPartialReporting {}
extension NFKMLXGraniteSpeechBackend: NFKMLXPartialReporting {}
