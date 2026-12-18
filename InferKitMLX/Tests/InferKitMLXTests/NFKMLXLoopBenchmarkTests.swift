//
//  NFKMLXLoopBenchmarkTests.swift
//  InferKitMLXTests
//
//  A loop-count benchmark of the published Qwen3.8-27B bridge on GSM8K: one pass, the one-pass control, and two
//  and three passes, each sampled three times per problem under a forced thinking budget, with paired sign tests.
//

import XCTest
import InferKit
import MLX
import MLXRandom
@testable import InferKitMLX

final class NFKMLXLoopBenchmarkTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    /// One arm of the benchmark: a pass count, and whether the one-pass control runs the adapters.
    private struct Arm {
        let name: String
        let passes: Int
        let control: Bool
    }

    private let arms = [Arm(name: "t1", passes: 1, control: false), Arm(name: "control", passes: 1, control: true),
                        Arm(name: "t2", passes: 2, control: false), Arm(name: "t3", passes: 3, control: false)]
    private let seeds = 3
    private let thinkingBudget = 2048
    private let answerBudget = 512

    /// One sampled reply's record.
    private struct Sample: Codable {
        let correct: Bool
        let thinking: Int
        let answer: Int
        let capped: Bool
        let extracted: String
    }

    /// One problem under one arm.
    private struct Record: Codable {
        let item: Int
        let arm: String
        let samples: [Sample]
        let seconds: Double
    }

    // Runs where `IK_BENCH_LOOP_QWEN3_8_27B` names a range of GSM8K test problems ("0-10", end excluded) and
    // `IK_BENCH_LOOP_RESULTS` a JSON-lines file, with `IK_VAL_QWEN3_8_27B`, `IK_VAL_LOOPED_QWEN3_8_27B`, and
    // `IK_VAL_GSM8K_TEST` set. A problem and arm already in the file is skipped, so a run resumes. Each run ends by
    // printing the summary of every record in the file.
    func testTheLoopCountBenchmarkOnGSM8K() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let range = environment["IK_BENCH_LOOP_QWEN3_8_27B"], let resultsPath = environment["IK_BENCH_LOOP_RESULTS"],
              let release = environment["IK_VAL_QWEN3_8_27B"], let bridgePath = environment["IK_VAL_LOOPED_QWEN3_8_27B"],
              let problemsPath = environment["IK_VAL_GSM8K_TEST"] else {
            throw XCTSkip("set IK_BENCH_LOOP_QWEN3_8_27B, IK_BENCH_LOOP_RESULTS, IK_VAL_QWEN3_8_27B, "
                          + "IK_VAL_LOOPED_QWEN3_8_27B, and IK_VAL_GSM8K_TEST to run the loop-count benchmark")
        }
        let bounds = range.split(separator: "-").compactMap { Int($0) }
        let items = try XCTUnwrap(bounds.count == 2 && bounds[0] < bounds[1] ? bounds[0] ..< bounds[1] : nil, range)
        let problems = try String(contentsOfFile: problemsPath, encoding: .utf8).split(separator: "\n").map { line in
            try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: String])
        }
        XCTAssertEqual(problems.count, 1319, "the GSM8K test split")
        let resultsURL = URL(fileURLWithPath: resultsPath)
        let done = Set(try records(at: resultsURL).map { "\($0.item) \($0.arm)" })

        NFKMLXGPU.applyStandingLimits()
        let directory = URL(fileURLWithPath: release)
        let net = NFKMLXHybridLanguage.makeNet(
            try NFKMLXHybridLanguage.configuration(fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXHybridLanguage.loadQuantizedWeights(into: net, fromDirectory: directory, bits: 4, includeEmbeddings: true)
        try NFKMLXQuantization.quantize(module: net, bits: 4, groupSize: 64)
        eval(net)
        let bridge = try NFKMLXGatedWorkspaceBridge.attach(contentsOf: URL(fileURLWithPath: bridgePath), to: net)
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: directory))
        func single(_ text: String) throws -> Int {
            let ids = tokenizer.encode(text)
            XCTAssertEqual(ids.count, 1, text)
            return try XCTUnwrap(ids.first).intValue
        }
        let stops: Set<Int> = [try single("<|im_end|>"), try single("<|endoftext|>")]
        let thinkEnd = try single("</think>")
        let forcedEnd = tokenizer.encode("\n</think>\n\n").map(\.intValue)
        XCTAssertTrue(forcedEnd.contains(thinkEnd))

        for item in items {
            let problem = problems[item]
            let question = try XCTUnwrap(problem["question"])
            let gold = try XCTUnwrap(problem["answer"]?.components(separatedBy: "####").last.flatMap(Self.number))
            let prompt = "<|im_start|>user\n\(question)\nPlease reason step by step, and put your final answer within "
                + "\\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n"
            let tokens = tokenizer.encode(prompt).map(\.intValue)
            for arm in arms where !done.contains("\(item) \(arm.name)") {
                try net.setLoopedDepth(NFKMLXLoopedDepth(core: bridge.sidecar.core, passes: arm.passes, cacheMode: .perLoop))
                bridge.onePassControl = arm.control
                let started = Date()
                let replies = try sampled(net, prompt: tokens, item: item, stops: stops, thinkEnd: thinkEnd,
                                          forcedEnd: forcedEnd)
                let samples = replies.map { reply -> Sample in
                    let text = tokenizer.decode(reply.answer.map { NSNumber(value: $0) })
                    let extracted = Self.finalAnswer(in: text)
                    let correct = extracted.flatMap(Self.number).map { abs($0 - gold) < 1e-6 } ?? false
                    return Sample(correct: correct, thinking: reply.thinking, answer: reply.answer.count,
                                  capped: reply.capped, extracted: extracted ?? "")
                }
                let record = Record(item: item, arm: arm.name, samples: samples,
                                    seconds: Date().timeIntervalSince(started))
                try append(record, to: resultsURL)
                print("VALIDATION LOOPBENCH item \(item) \(arm.name): correct "
                      + "\(samples.filter(\.correct).count)/\(seeds), thinking \(samples.map(\.thinking)), "
                      + String(format: "%.0f s", record.seconds))
                MLX.Memory.clearCache()
            }
        }
        bridge.onePassControl = false
        summarize(try records(at: resultsURL))
    }

    /// A reply's thinking-token count, its answer tokens, and whether the thinking budget ended it.
    private struct Reply {
        var thinking = 0
        var answer = [Int]()
        var capped = false
        var thinks = true
        var done = false
        var forced = [Int]()
    }

    /// Samples `seeds` replies to one prompt as one batch at temperature 1, top-k 20, top-p 0.95. Step s of problem
    /// `item` draws with the same key under every arm, so the arms are paired per problem and seed. A reply that
    /// reaches the thinking budget is given `forcedEnd` and answers within the answer budget.
    private func sampled(_ net: NFKMLXHybridLanguageNet, prompt: [Int], item: Int, stops: Set<Int>, thinkEnd: Int,
                         forcedEnd: [Int]) throws -> [Reply] {
        let cache = NFKMLXHybridCache(configuration: net.configuration, loopedDepth: net.activeLoopedDepth)
        let batch = broadcast(MLXArray(prompt.map(Int32.init)).reshaped([1, prompt.count]), to: [seeds, prompt.count])
        var logits = net.lastLogits(batch, cache: cache)
        var replies = [Reply](repeating: Reply(), count: seeds)
        var step = 0
        while replies.contains(where: { !$0.done }) {
            let drawn = Self.draw(logits, key: MLXRandom.key(UInt64(item * 100_000 + step))).asArray(Int32.self)
            var next = [Int32]()
            for row in 0 ..< seeds {
                var reply = replies[row]
                if reply.done {
                    next.append(Int32(stops.first!))
                    continue
                }
                let token = reply.forced.isEmpty ? Int(drawn[row]) : reply.forced.removeFirst()
                if reply.thinks {
                    if token == thinkEnd {
                        reply.thinks = false
                    } else if reply.forced.isEmpty && !reply.capped {
                        reply.thinking += 1
                        if reply.thinking == thinkingBudget {
                            reply.capped = true
                            reply.forced = forcedEnd
                        }
                    }
                } else if stops.contains(token) || reply.answer.count == answerBudget {
                    reply.done = true
                } else {
                    reply.answer.append(token)
                }
                replies[row] = reply
                next.append(Int32(token))
            }
            logits = net.lastLogits(MLXArray(next).reshaped([seeds, 1]), cache: cache)
            step += 1
        }
        return replies
    }

    /// One token per row of `logits` `[rows, vocabulary]`: the 20 most likely, cut to the smallest set holding
    /// 0.95 of their probability, drawn at temperature 1.
    private static func draw(_ logits: MLXArray, key: MLXArray) -> MLXArray {
        let scores = logits.asType(.float32)
        let candidates = argPartition(-scores, kth: 19, axis: -1)[0..., ..<20]
        let candidateScores = takeAlong(scores, candidates, axis: -1)
        let order = argSort(-candidateScores, axis: -1)
        let ranked = takeAlong(candidates, order, axis: -1)
        let rankedScores = takeAlong(candidateScores, order, axis: -1)
        let probabilities = softmax(rankedScores, axis: -1)
        let before = cumsum(probabilities, axis: -1) - probabilities
        let kept = which(before .< 0.95, rankedScores, MLXArray(-Float.infinity))
        let choice = MLXRandom.categorical(kept, axis: -1, key: key)
        return takeAlong(ranked, choice.expandedDimensions(axis: -1), axis: -1).squeezed(axis: -1)
    }

    /// The content of the last `\boxed{…}` in `text`, else its last number.
    static func finalAnswer(in text: String) -> String? {
        if let start = text.range(of: "\\boxed{", options: .backwards) {
            var depth = 1
            var index = start.upperBound
            while index < text.endIndex {
                if text[index] == "{" {
                    depth += 1
                } else if text[index] == "}" {
                    depth -= 1
                    if depth == 0 {
                        return String(text[start.upperBound ..< index])
                    }
                }
                index = text.index(after: index)
            }
        }
        let pattern = try! NSRegularExpression(pattern: "-?[0-9][0-9,]*(\\.[0-9]+)?")
        let matches = pattern.matches(in: text, range: NSRange(text.startIndex..., in: text))
        return matches.last.flatMap { Range($0.range, in: text) }.map { String(text[$0]) }
    }

    /// The number an answer states, without thousands separators, currency, units, or LaTeX spacing.
    static func number(_ text: String) -> Double? {
        let cleaned = text.replacingOccurrences(of: ",", with: "").replacingOccurrences(of: "\\$", with: "")
            .replacingOccurrences(of: "$", with: "").replacingOccurrences(of: "\\!", with: "")
            .replacingOccurrences(of: "\\%", with: "").replacingOccurrences(of: "%", with: "")
        let pattern = try! NSRegularExpression(pattern: "-?[0-9]+(\\.[0-9]+)?")
        guard let match = pattern.firstMatch(in: cleaned, range: NSRange(cleaned.startIndex..., in: cleaned)),
              let range = Range(match.range, in: cleaned) else {
            return nil
        }
        return Double(cleaned[range])
    }

    func testTheAnswerReaderTakesTheLastBoxOrTheLastNumber() {
        XCTAssertEqual(Self.finalAnswer(in: "so \\boxed{12} then \\boxed{\\$1,250}."), "\\$1,250")
        XCTAssertEqual(Self.finalAnswer(in: "The total is 18 dollars, or 1,800 cents."), "1,800")
        XCTAssertNil(Self.finalAnswer(in: "no number here"))
        XCTAssertEqual(Self.number("\\$1,250"), 1250)
        XCTAssertEqual(Self.number("\\text{18 dollars}"), 18)
        XCTAssertEqual(Self.number(" 72 "), 72)
        XCTAssertEqual(Self.number("2.5\\%"), 2.5)
        XCTAssertNil(Self.number("none"))
    }

    func testTheSignTestIsTheTwoSidedBinomialTail() {
        XCTAssertEqual(Self.signTest(wins: 0, losses: 0), 1)
        XCTAssertEqual(Self.signTest(wins: 5, losses: 5), 1)
        XCTAssertEqual(Self.signTest(wins: 6, losses: 0), 2.0 / 64, accuracy: 1e-12)
        XCTAssertEqual(Self.signTest(wins: 2, losses: 8), 112.0 / 1024, accuracy: 1e-12)
    }

    /// The exact two-sided sign test of `wins` against `losses`, ties dropped.
    static func signTest(wins: Int, losses: Int) -> Double {
        let n = wins + losses
        guard n > 0 else { return 1 }
        var coefficient = 1.0
        var tail = 0.0
        for k in 0 ... min(wins, losses) {
            if k > 0 {
                coefficient *= Double(n - k + 1) / Double(k)
            }
            tail += coefficient
        }
        return min(1, 2 * tail / pow(2, Double(n)))
    }

    private func records(at url: URL) throws -> [Record] {
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        return try String(contentsOf: url, encoding: .utf8).split(separator: "\n").map {
            try JSONDecoder().decode(Record.self, from: Data($0.utf8))
        }
    }

    private func append(_ record: Record, to url: URL) throws {
        var line = try JSONEncoder().encode(record)
        line.append(UInt8(ascii: "\n"))
        if !FileManager.default.fileExists(atPath: url.path) {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: url.path, contents: nil)
        }
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        try handle.seekToEnd()
        try handle.write(contentsOf: line)
    }

    /// Prints each arm's accuracy and thinking tokens, then each looped arm and the control against one pass and
    /// each looped arm against the control: correctness and fewer thinking tokens, by paired problem and seed.
    private func summarize(_ records: [Record]) {
        var byArm = [String: [Int: [Sample]]]()
        for record in records {
            byArm[record.arm, default: [:]][record.item] = record.samples
        }
        for arm in arms {
            let samples = (byArm[arm.name] ?? [:]).values.flatMap { $0 }
            guard !samples.isEmpty else { continue }
            let count = Double(samples.count)
            print(String(format: "VALIDATION LOOPBENCH %@: %d problems, %d samples, accuracy %.4f, mean thinking %.1f, "
                         + "capped %.4f", arm.name, byArm[arm.name]!.count, samples.count,
                         Double(samples.filter(\.correct).count) / count,
                         Double(samples.map(\.thinking).reduce(0, +)) / count,
                         Double(samples.filter(\.capped).count) / count))
        }
        let pairs = [("control", "t1"), ("t2", "t1"), ("t3", "t1"), ("t2", "control"), ("t3", "control")]
        for (arm, baseline) in pairs {
            guard let candidate = byArm[arm], let base = byArm[baseline] else { continue }
            var right = (wins: 0, losses: 0), shorter = (wins: 0, losses: 0)
            var thinking = (arm: 0, base: 0)
            for (item, samples) in candidate {
                guard let baseSamples = base[item] else { continue }
                for (a, b) in zip(samples, baseSamples) {
                    if a.correct && !b.correct {
                        right.wins += 1
                    } else if b.correct && !a.correct {
                        right.losses += 1
                    }
                    if a.thinking < b.thinking {
                        shorter.wins += 1
                    } else if a.thinking > b.thinking {
                        shorter.losses += 1
                    }
                    thinking.arm += a.thinking
                    thinking.base += b.thinking
                }
            }
            print(String(format: "VALIDATION LOOPBENCH %@ against %@: correct %d better, %d worse (p %.4f); "
                         + "thinking %d shorter, %d longer (p %.4f), total ratio %.4f", arm, baseline,
                         right.wins, right.losses, Self.signTest(wins: right.wins, losses: right.losses),
                         shorter.wins, shorter.losses, Self.signTest(wins: shorter.wins, losses: shorter.losses),
                         thinking.base > 0 ? Double(thinking.arm) / Double(thinking.base) : 0))
        }
    }
}
