//
//  NFKMLXStopSequenceTests.swift
//  InferKitMLXTests
//
//  The stop matcher on its own, over replies written out by hand, and the repetition penalty's arithmetic over
//  rows of logits. The matcher runs everywhere; the arithmetic runs where MLX has a Metal library.
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXStopSequenceTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func stops(_ strings: [String], format: NFKMLXReasoningFormat? = nil, opensChain: Bool = false,
                       callMarkers: [String] = []) throws -> NFKMLXStopSequences {
        try XCTUnwrap(NFKMLXStopSequences(strings, format: format, opensChain: opensChain, callMarkers: callMarkers))
    }

    private func request(_ key: String, _ value: Any) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"], parameters: [key: value])
    }

    // MARK: Reading the request

    func testTheRequestGivesAListALoneStringOrNothing() throws {
        let key = NFKParameterStopSequences
        XCTAssertEqual(try NFKMLXStopSequences(request: request(key, ["a", "b"]))?.strings, ["a", "b"])
        XCTAssertEqual(try NFKMLXStopSequences(request: request(key, "end"))?.strings, ["end"])
        XCTAssertEqual(try NFKMLXStopSequences(request: request(key, ["", "b"]))?.strings, ["b"])
        XCTAssertNil(try NFKMLXStopSequences(request: request(key, "")))
        XCTAssertNil(try NFKMLXStopSequences(request: request(key, [String]())))
        XCTAssertNil(try NFKMLXStopSequences(request: NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"])))
        XCTAssertThrowsError(try NFKMLXStopSequences(request: request(key, ["a", 7] as [Any]))) { error in
            XCTAssertTrue(error.localizedDescription.contains("\(key) holds 7 at index 1"), error.localizedDescription)
        }
        XCTAssertThrowsError(try NFKMLXStopSequences(request: request(key, 7)))
    }

    // MARK: Matching

    func testTheReplyEndsBeforeTheMatchThatCompletesFirst() throws {
        let overlapping = try stops(["bcde", "cd"])
        XCTAssertEqual(overlapping.cut("abcdef").text, "ab", "cd completes before bcde")
        XCTAssertTrue(overlapping.cut("abcdef").stopped)
        XCTAssertEqual(try stops(["d", "bcd"]).cut("abcd").text, "abc", "of two that end together the first listed counts")
        XCTAssertEqual(try stops(["bcd", "d"]).cut("abcd").text, "a")
        XCTAssertEqual(try stops(["ab"]).cut("abab").text, "", "the first match counts")
        let untouched = try stops(["xyz"]).cut("abxy")
        XCTAssertEqual(untouched.text, "abxy", "a finished reply keeps a piece of a stop sequence")
        XCTAssertFalse(untouched.stopped)
    }

    func testAGrowingReplyHoldsBackWhatMayBecomeAMatch() throws {
        let single = try stops(["END"])
        XCTAssertEqual(single.settled("hello E"), "hello ")
        XCTAssertFalse(single.reached(in: "hello E"))
        XCTAssertEqual(single.settled("hello EN"), "hello ")
        XCTAssertEqual(single.settled("hello EX"), "hello EX", "the piece is text once it cannot match")
        XCTAssertEqual(single.settled("hello END of"), "hello ")
        XCTAssertTrue(single.reached(in: "hello END"))
        XCTAssertEqual(try stops(["aab"]).settled("xaaa"), "xa", "the longest end that begins a stop sequence is held")
        XCTAssertEqual(try stops(["\n\n", "\nUser:"]).settled("hi\nUse"), "hi")
    }

    // Every character of a reply arrives on its own, so each match spans several chunks, and no partial reply
    // holds text the finished one lacks.
    func testEveryPartialReplyBeginsTheFinishedOne() throws {
        let reply = "one two\nthree caf\u{E9} END four"
        for list in [["END"], ["two\nth", "END"], ["\u{E9} E"], ["absent"], ["e", "one"], ["four"]] {
            let stops = try stops(list)
            let finished = stops.cut(reply)
            var growing = ""
            var ended = false
            for character in reply {
                growing.append(character)
                XCTAssertTrue(finished.text.hasPrefix(stops.settled(growing)), "\(list): \(stops.settled(growing))")
                if stops.reached(in: growing) {
                    ended = true
                    XCTAssertEqual(stops.cut(growing).text, finished.text, "\(list) ends the reply at its match")
                    break
                }
            }
            XCTAssertEqual(ended, finished.stopped, "\(list)")
        }
    }

    func testACharacterWhoseBytesAreStillArrivingNeitherMatchesNorShows() throws {
        let accented = try stops(["\u{E9}"])
        XCTAssertFalse(accented.reached(in: "caf\u{FFFD}"))
        XCTAssertEqual(accented.settled("caf\u{FFFD}"), "caf")
        XCTAssertTrue(accented.reached(in: "caf\u{E9}"))
        XCTAssertEqual(accented.cut("caf\u{E9}s").text, "caf")
        XCTAssertEqual(try stops(["f\u{E9}"]).settled("caf\u{FFFD}"), "ca", "the held piece stands before the missing character")
        XCTAssertEqual(try stops(["e\u{301}"]).cut("caf\u{E9}").text, "caf\u{E9}", "strings compare by their bytes")
    }

    // The bytes of a two-token character arrive one at a time, as a byte-fallback vocabulary writes them.
    func testARunEndsAtTheTokenThatCompletesTheMatch() throws {
        let bytes = Array("a caf\u{E9} END and more".utf8)
        let decode: ([Int]) -> String = { ids in String(decoding: ids.map { UInt8($0) }, as: UTF8.self) }
        func tokensRun(_ list: [String], onToken: ((Int) -> Bool)? = nil) throws -> Int {
            let proceeds = try XCTUnwrap(NFKMLXStopSequences.watching(try stops(list), decode: decode, onToken: onToken))
            for (index, byte) in bytes.enumerated() where !proceeds(Int(byte)) {
                return index + 1
            }
            return bytes.count
        }
        XCTAssertEqual(try tokensRun(["\u{E9}"]), "a caf\u{E9}".utf8.count)
        XCTAssertEqual(try tokensRun(["END"]), "a caf\u{E9} END".utf8.count)
        XCTAssertEqual(try tokensRun(["absent"]), bytes.count)
        var seen = 0
        XCTAssertEqual(try tokensRun(["END"]) { _ in
            seen += 1
            return seen < 3
        }, 3, "the run's own handler still ends it")
        XCTAssertNil(NFKMLXStopSequences.watching(nil, decode: decode), "a run without stop sequences decodes nothing")
    }

    // A match far into a long reply is found though each token decodes only the reply's end.
    func testALongRunFindsAMatchPastTheDecodedEnd() throws {
        let text = String(repeating: "word ", count: 60) + "STOP here"
        let bytes = Array(text.utf8)
        let decode: ([Int]) -> String = { ids in String(decoding: ids.map { UInt8($0) }, as: UTF8.self) }
        let proceeds = try XCTUnwrap(NFKMLXStopSequences.watching(try stops(["STOP"]), decode: decode))
        let ended = bytes.firstIndex { !proceeds(Int($0)) }
        XCTAssertEqual(ended, 60 * 5 + 3)
    }

    // A vocabulary's ids may write nothing, so the last tokens of a reply can hold only the end of a match.
    func testAMatchSpreadOverTokensThatWriteNothingEndsTheRun() throws {
        let decode: ([Int]) -> String = { ids in String(decoding: ids.filter { $0 > 0 }.map { UInt8($0) }, as: UTF8.self) }
        let tokens = Array("some words S".utf8).map(Int.init) + Array(repeating: 0, count: 200) + Array("TOP it".utf8).map(Int.init)
        let proceeds = try XCTUnwrap(NFKMLXStopSequences.watching(try stops(["STOP"]), decode: decode))
        XCTAssertEqual(tokens.firstIndex { !proceeds($0) }, 12 + 200 + 2)
    }

    // MARK: Reasoning and tool calls

    private var thinking: NFKMLXReasoningFormat {
        NFKMLXReasoningFormat(opening: "<think>", closing: "</think>")
    }

    func testAChainIsNeitherSearchedNorCut() throws {
        let stops = try stops(["four"], format: thinking)
        XCTAssertFalse(stops.reached(in: "<think>two and two is four"))
        XCTAssertFalse(stops.reached(in: "<think>it is four</think>The sum"))
        let reply = "<think>it is four</think>The sum is four, so"
        XCTAssertTrue(stops.reached(in: reply))
        XCTAssertEqual(stops.cut(reply).text, "<think>it is four</think>The sum is ")
        XCTAssertEqual(stops.cut("<think>two and two is four").text, "<think>two and two is four")

        let opened = try self.stops(["four"], format: thinking, opensChain: true)
        XCTAssertFalse(opened.reached(in: "two and two is four"), "the prompt opened the chain")
        XCTAssertTrue(opened.reached(in: "four</think>four"))
        XCTAssertEqual(opened.cut("four</think>four").text, "four</think>")
    }

    func testAMatchThatMayTurnIntoAMarkerWaitsForTheNextToken() throws {
        let stops = try stops(["<"], format: thinking)
        XCTAssertFalse(stops.reached(in: "<"), "the text may open a chain")
        XCTAssertTrue(stops.reached(in: "<b"))
        XCTAssertFalse(stops.reached(in: "<think>"))
    }

    func testAToolCallIsNeitherSearchedNorCut() throws {
        let call = "<tool_call>{\"name\": \"end\"}</tool_call>"
        let offered = try stops(["end"], callMarkers: ["<tool_call>"])
        XCTAssertFalse(offered.reached(in: "Looking. " + call))
        XCTAssertEqual(offered.cut("Looking. " + call).text, "Looking. " + call)
        XCTAssertEqual(offered.cut("The end. " + call).text, "The ", "a match before the call ends the reply")
        XCTAssertTrue(try stops(["end"]).reached(in: call), "a reply offered no tools is text throughout")
    }

    func testAStopAtTheTokenLimitFinishesAsAStop() {
        XCTAssertEqual(NFKMLXContextRoom.finishReason(produced: 4, limit: 4), NFKFinishReasonLength)
        XCTAssertEqual(NFKMLXContextRoom.finishReason(produced: 4, limit: 4, stopped: true), NFKFinishReasonStop)
        XCTAssertEqual(NFKMLXContextRoom.finishReason(produced: 2, limit: 4), NFKFinishReasonStop)
        let calls: [String: Any] = [NFKOutputToolCalls: [["name": "f"]]]
        XCTAssertEqual(NFKMLXContextRoom.finishReason(produced: 2, limit: 4, outputs: calls, stopped: true),
                       NFKFinishReasonToolCalls)
    }

    // MARK: The repetition penalty

    func testThePenaltyReadsTheRequestAndRefusesWhatItCannotApply() throws {
        let key = NFKParameterRepetitionPenalty
        XCTAssertNil(try NFKMLXRepetitionPenalty.value(from: NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"])))
        XCTAssertEqual(try NFKMLXRepetitionPenalty.value(from: request(key, 1.5)), 1.5)
        XCTAssertNil(NFKMLXRepetitionPenalty(1, prompt: [1, 2]), "a penalty of 1 leaves the graph alone")
        let refused: [Any] = [0, -1, Double.nan, Double.infinity, -Double.infinity, "1.1"]
        for value in refused {
            XCTAssertThrowsError(try NFKMLXRepetitionPenalty.value(from: request(key, value)), "\(value)") { error in
                XCTAssertTrue(error.localizedDescription.contains(key), error.localizedDescription)
            }
        }
    }

    private func values(_ array: MLXArray) -> [Float] {
        array.asType(.float32).asArray(Float.self)
    }

    func testAPositiveScoreIsDividedAndANegativeOneMultiplied() throws {
        try requireMLXRuntime()
        let logits = MLXArray([4, -4, 0, 4, -4, 2] as [Float])
        // Ids past the vocabulary, as media placeholders are, have no logit.
        let penalty = try XCTUnwrap(NFKMLXRepetitionPenalty(2, prompt: [0, 1, 2, 1, 900, -1]))
        XCTAssertEqual(values(penalty.penalized(logits)), [2, -8, 0, 4, -4, 2])
        penalty.append(3)
        XCTAssertEqual(values(penalty.penalized(logits)), [2, -8, 0, 2, -4, 2], "a kept token joins the prompt's")
        penalty.append(MLXArray(Int32(4)))
        XCTAssertEqual(values(penalty.penalized(logits)), [2, -8, 0, 2, -8, 2], "so does one not read yet")
        XCTAssertEqual(values(penalty.penalized(logits, after: [5])), [2, -8, 0, 2, -8, 1])
        XCTAssertEqual(values(penalty.penalized(logits)), [2, -8, 0, 2, -8, 2], "a proposal is not kept")
        let masked = MLXArray([-Float.infinity, 1, -Float.infinity] as [Float])
        let constrained = try XCTUnwrap(NFKMLXRepetitionPenalty(2, prompt: [0, 1]))
        XCTAssertEqual(values(constrained.penalized(masked)), [-.infinity, 0.5, -.infinity], "a masked token stays out")
    }

    func testEachVerifyingRowSeesTheProposalsBeforeIt() throws {
        try requireMLXRuntime()
        let penalty = try XCTUnwrap(NFKMLXRepetitionPenalty(2, prompt: [0]))
        let row: [Float] = [4, 4, 4, 4]
        let rows = MLXArray(row + row + row).reshaped([3, 4])
        XCTAssertEqual(values(penalty.penalized(rows: rows, proposals: [2, 3])),
                       [2, 4, 4, 4, 2, 4, 2, 4, 2, 4, 2, 2])
    }

    func testAStepAppliesThePenaltyBeforeItPicks() throws {
        try requireMLXRuntime()
        var sampling = NFKMLXStepSampling(release: nil)
        sampling.temperature = 0
        try sampling.readRepetitionPenalty(request(NFKParameterRepetitionPenalty, 4), prompt: [1])
        let logits = MLXArray([3, 5, 4, 1] as [Float])
        XCTAssertEqual((0 ..< 3).map { sampling.next(logits, seed: nil, step: $0) }, [2, 0, 1],
                       "5, 4, and 3 fall to a quarter as each is taken, and 1.25 then beats 1 and 1")
        XCTAssertEqual(sampling.generationOptions.repetitionPenalty, 4)
        try sampling.readRepetitionPenalty(request(NFKParameterRepetitionPenalty, 1), prompt: [1])
        XCTAssertNil(sampling.repetition)
        XCTAssertEqual(sampling.next(logits, seed: nil, step: 0), 1)
    }
}
