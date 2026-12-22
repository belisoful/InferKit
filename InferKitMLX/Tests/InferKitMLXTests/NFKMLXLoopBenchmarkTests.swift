//
//  NFKMLXLoopBenchmarkTests.swift
//  InferKitMLXTests
//
//  A loop-count benchmark of the published Qwen3.8-27B bridge on GSM8K and AIME 2026: one pass, the one-pass
//  control, and two and three passes, each sampled three times per problem under a forced thinking budget, with
//  sign tests paired by problem.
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
    private let answerBudget = 512

    /// A problem and the number its answer states.
    private struct Problem {
        let question: String
        let gold: Double
    }

    /// A problem set, the thinking budget its replies run under, and the smaller budgets an answer is read at on
    /// the way there.
    private struct Suite {
        let problems: [Problem]
        let thinkingBudget: Int
        let probes: [Int]
    }

    /// The answer a reply gives when its thinking is cut at `budget`.
    struct Probe: Codable {
        let budget: Int
        let correct: Bool
        let extracted: String
    }

    /// One sampled reply's record.
    struct Sample: Codable {
        let correct: Bool
        let thinking: Int
        let answer: Int
        let capped: Bool
        let extracted: String
        var probes: [Probe]?
    }

    /// One problem under one arm. `seconds` and `steps` cover the replies and leave the probes out.
    private struct Record: Codable {
        let item: Int
        let arm: String
        let samples: [Sample]
        let seconds: Double
        var steps: Int?
    }

    // Runs where `IK_BENCH_LOOP_QWEN3_8_27B` names GSM8K test problems ("0-10", end excluded, or "3,8") and
    // `IK_BENCH_LOOP_RESULTS` a JSON-lines file, with `IK_VAL_QWEN3_8_27B`, `IK_VAL_LOOPED_QWEN3_8_27B`, and
    // `IK_VAL_GSM8K_TEST` set. `IK_BENCH_LOOP_ARMS` ("t1,t3") picks arms. A problem and arm already in the file is
    // skipped, so a run resumes. Each run ends by printing the summary of every record in the file.
    func testTheLoopCountBenchmarkOnGSM8K() throws {
        try requireMLXRuntime()
        try runBenchmark(itemsKey: "IK_BENCH_LOOP_QWEN3_8_27B", problemsKey: "IK_VAL_GSM8K_TEST") { rows in
            XCTAssertEqual(rows.count, 1319, "the GSM8K test split")
            let problems = try rows.map { row -> Problem in
                let answer = try XCTUnwrap(row["answer"] as? String)
                return Problem(question: try XCTUnwrap(row["question"] as? String),
                               gold: try XCTUnwrap(answer.components(separatedBy: "####").last.flatMap(Self.number)))
            }
            return Suite(problems: problems, thinkingBudget: 2048, probes: [])
        }
    }

    // As the GSM8K run, where `IK_BENCH_LOOP_AIME_2026` names problems of `IK_VAL_AIME_2026`. The probes double, so
    // three passes at one budget and one pass at the next take about the same time.
    func testTheLoopCountBenchmarkOnAIME2026() throws {
        try requireMLXRuntime()
        try runBenchmark(itemsKey: "IK_BENCH_LOOP_AIME_2026", problemsKey: "IK_VAL_AIME_2026") { rows in
            XCTAssertEqual(rows.count, 30, "AIME I and II")
            let problems = try rows.map { row in
                Problem(question: try XCTUnwrap(row["problem"] as? String),
                        gold: Double(try XCTUnwrap(row["answer"] as? Int, "an AIME answer is an integer")))
            }
            return Suite(problems: problems, thinkingBudget: 8192, probes: [1024, 2048, 4096])
        }
    }

    private func runBenchmark(itemsKey: String, problemsKey: String,
                              suite read: ([[String: Any]]) throws -> Suite) throws {
        let environment = NFKMLXValidationConfig.environment
        guard let list = environment[itemsKey], let resultsPath = environment["IK_BENCH_LOOP_RESULTS"],
              let release = environment["IK_VAL_QWEN3_8_27B"], let bridgePath = environment["IK_VAL_LOOPED_QWEN3_8_27B"],
              let problemsPath = environment[problemsKey] else {
            throw XCTSkip("set \(itemsKey), IK_BENCH_LOOP_RESULTS, IK_VAL_QWEN3_8_27B, IK_VAL_LOOPED_QWEN3_8_27B, "
                          + "and \(problemsKey) to run the loop-count benchmark")
        }
        let rows = try String(contentsOfFile: problemsPath, encoding: .utf8).split(separator: "\n").map { line in
            try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any])
        }
        let suite = try read(rows)
        let items = try XCTUnwrap(Self.items(list), list)
        XCTAssertTrue(items.allSatisfy(suite.problems.indices.contains), list)
        let names = environment["IK_BENCH_LOOP_ARMS"]?.split(separator: ",").map(String.init) ?? arms.map(\.name)
        let chosen = arms.filter { names.contains($0.name) }
        XCTAssertEqual(chosen.count, names.count, "IK_BENCH_LOOP_ARMS names arms of this benchmark")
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

        let opening = tokenizer.encode("\n</think>\n\nThe final answer is \\boxed{").map(\.intValue)
        func decoded(_ ids: [Int]) -> String { tokenizer.decode(ids.map { NSNumber(value: $0) }) }

        for item in items {
            let problem = suite.problems[item]
            func isCorrect(_ text: String?) -> Bool {
                text.flatMap(Self.number).map { abs($0 - problem.gold) < 1e-6 } ?? false
            }
            let prompt = "<|im_start|>user\n\(problem.question)\nPlease reason step by step, and put your final answer "
                + "within \\boxed{}.<|im_end|>\n<|im_start|>assistant\n<think>\n"
            let tokens = tokenizer.encode(prompt).map(\.intValue)
            for arm in chosen where !done.contains("\(item) \(arm.name)") {
                try net.setLoopedDepth(NFKMLXLoopedDepth(core: bridge.sidecar.core, passes: arm.passes, cacheMode: .perLoop))
                bridge.onePassControl = arm.control
                let run = try sampled(net, prompt: tokens, item: item, suite: suite, stops: stops, thinkEnd: thinkEnd,
                                      forcedEnd: forcedEnd, opening: opening)
                let samples = run.replies.map { reply -> Sample in
                    let extracted = Self.finalAnswer(in: decoded(reply.answer))
                    let probes = reply.probes.map { probe -> Probe in
                        let text = String(decoded(probe.tokens).prefix { $0 != "}" })
                        return Probe(budget: probe.budget, correct: isCorrect(text), extracted: text)
                    }
                    return Sample(correct: isCorrect(extracted), thinking: reply.thinking, answer: reply.answer.count,
                                  capped: reply.capped, extracted: extracted ?? "",
                                  probes: suite.probes.isEmpty ? nil : probes)
                }
                let record = Record(item: item, arm: arm.name, samples: samples, seconds: run.seconds, steps: run.steps)
                try append(record, to: resultsURL)
                print("VALIDATION LOOPBENCH item \(item) \(arm.name): correct "
                      + "\(samples.filter(\.correct).count)/\(seeds), thinking \(samples.map(\.thinking)), "
                      + String(format: "%.0f s", record.seconds))
                MLX.Memory.clearCache()
            }
        }
        bridge.onePassControl = false
        summarize(try records(at: resultsURL), budgets: suite.probes + [suite.thinkingBudget])
    }

    /// The problems a list names: "a-b" with b excluded, or indices separated by commas.
    static func items(_ list: String) -> [Int]? {
        let bounds = list.split(separator: "-").compactMap { Int($0) }
        if bounds.count == 2 {
            return bounds[0] < bounds[1] ? Array(bounds[0] ..< bounds[1]) : nil
        }
        let parts = list.split(separator: ",")
        let indices = parts.compactMap { Int($0) }
        return indices.isEmpty || indices.count != parts.count ? nil : indices
    }

    /// A reply's thinking-token count, its answer tokens, whether the thinking budget ended it, and the tokens each
    /// probe answered with.
    private struct Reply {
        var probes = [(budget: Int, tokens: [Int])]()
        var thinking = 0
        var answer = [Int]()
        var capped = false
        var thinks = true
        var done = false
        var forced = [Int]()
    }

    /// Samples `seeds` replies to one prompt as one batch at temperature 1, top-k 20, top-p 0.95. Step s of problem
    /// `item` draws with the same key under every arm, so the arms are paired per problem and seed. A reply that
    /// reaches the thinking budget is given `forcedEnd` and answers within the answer budget. A reply still thinking
    /// at one of the suite's probes answers after `opening` there and then thinks on as if it had not.
    private func sampled(_ net: NFKMLXHybridLanguageNet, prompt: [Int], item: Int, suite: Suite, stops: Set<Int>,
                         thinkEnd: Int, forcedEnd: [Int], opening: [Int]) throws
        -> (replies: [Reply], seconds: Double, steps: Int) {
        let started = Date()
        var probing = 0.0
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
                        if reply.thinking == suite.thinkingBudget {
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
            let due = replies.indices.filter { replies[$0].thinks && suite.probes.contains(replies[$0].thinking) }
            if !due.isEmpty {
                eval(logits)
                let paused = Date()
                let answers = Self.probe(net, cache: cache, rows: seeds, opening: opening, length: 8)
                for row in due {
                    replies[row].probes.append((replies[row].thinking, answers[row]))
                }
                probing += Date().timeIntervalSince(paused)
            }
        }
        return (replies, Date().timeIntervalSince(started) - probing, step)
    }

    /// The `length` most likely tokens each row continues `opening` with, leaving `cache` as it was: the
    /// full-attention slots roll back, and the linear-attention slots take back the arrays they held, which a pass
    /// replaces and never writes into.
    static func probe(_ net: NFKMLXHybridLanguageNet, cache: NFKMLXHybridCache, rows: Int, opening: [Int],
                      length: Int) -> [[Int]] {
        let held = cache.linear.map { $0?.scratch() }
        let attentionSlots = cache.linear.indices.filter { cache.linear[$0] == nil }
        let start = cache.offset
        let batch = broadcast(MLXArray(opening.map(Int32.init)).reshaped([1, opening.count]), to: [rows, opening.count])
        var logits = net.lastLogits(batch, cache: cache)
        var answers = [[Int]](repeating: [], count: rows)
        for index in 0 ..< length {
            let next = argMax(logits, axis: -1).asType(.int32)
            for (row, token) in next.asArray(Int32.self).enumerated() {
                answers[row].append(Int(token))
            }
            if index + 1 < length {
                logits = net.lastLogits(next.reshaped([rows, 1]), cache: cache)
            }
        }
        let rolledBack = cache.attention.rollback(by: cache.offset - start, layers: attentionSlots)
        precondition(rolledBack, "an unwindowed cache rolls back a probe")
        for (slot, saved) in zip(cache.linear, held) {
            slot?.convolutionInputs = saved?.convolutionInputs
            slot?.state = saved?.state
        }
        return answers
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

    /// One arm against a baseline, each problem counted once: the problems it answers right more and less often,
    /// those it thinks shorter and longer on, and the geometric mean over problems of its thinking ratio.
    struct Comparison: Equatable {
        var better = 0, worse = 0, shorter = 0, longer = 0
        var ratio = 1.0
    }

    /// The samples of one problem share a prompt, so their totals pair by problem and the samples do not count as
    /// independent trials.
    static func compare(_ arm: [Int: [Sample]], with baseline: [Int: [Sample]]) -> Comparison {
        var result = Comparison()
        var logarithms = 0.0
        var count = 0
        for (item, samples) in arm {
            guard let base = baseline[item] else { continue }
            let right = samples.filter(\.correct).count, baseRight = base.filter(\.correct).count
            let thinking = samples.map(\.thinking).reduce(0, +), baseThinking = base.map(\.thinking).reduce(0, +)
            result.better += right > baseRight ? 1 : 0
            result.worse += right < baseRight ? 1 : 0
            result.shorter += thinking < baseThinking ? 1 : 0
            result.longer += thinking > baseThinking ? 1 : 0
            logarithms += log(Double(max(thinking, 1)) / Double(max(baseThinking, 1)))
            count += 1
        }
        result.ratio = count > 0 ? exp(logarithms / Double(count)) : 1
        return result
    }

    /// Whether a reply cut at `budget` thinking tokens is right: its probe's answer there, else the answer it had
    /// already given.
    static func isCorrect(_ sample: Sample, at budget: Int) -> Bool {
        sample.probes?.first { $0.budget == budget }?.correct ?? sample.correct
    }

    /// Prints each arm's accuracy, thinking tokens, and rate, its accuracy at each of `budgets` where there are
    /// several, then each looped arm and the control against one pass and each looped arm against the control.
    private func summarize(_ records: [Record], budgets: [Int]) {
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
            let timed = records.filter { $0.arm == arm.name && $0.steps != nil }
            if !timed.isEmpty {
                let steps = timed.compactMap(\.steps).reduce(0, +), seconds = timed.map(\.seconds).reduce(0, +)
                print(String(format: "VALIDATION LOOPBENCH %@: %.3f steps/s", arm.name, Double(steps) / seconds))
            }
            for budget in budgets where budgets.count > 1 {
                let right = samples.filter { Self.isCorrect($0, at: budget) }.count
                print("VALIDATION LOOPBENCH \(arm.name) at \(budget) thinking tokens: \(right)/\(samples.count) correct")
            }
        }
        let pairs = [("control", "t1"), ("t2", "t1"), ("t3", "t1"), ("t2", "control"), ("t3", "control")]
        for (arm, baseline) in pairs {
            guard let candidate = byArm[arm], let base = byArm[baseline] else { continue }
            let c = Self.compare(candidate, with: base)
            print(String(format: "VALIDATION LOOPBENCH %@ against %@ by problem: correct %d better, %d worse (p %.4f); "
                         + "thinking %d shorter, %d longer (p %.4f), geometric ratio %.4f", arm, baseline,
                         c.better, c.worse, Self.signTest(wins: c.better, losses: c.worse),
                         c.shorter, c.longer, Self.signTest(wins: c.shorter, losses: c.longer), c.ratio))
        }
    }

    func testAComparisonCountsEachProblemOnce() {
        func sample(_ correct: Bool, _ thinking: Int, probes: [Probe]? = nil) -> Sample {
            Sample(correct: correct, thinking: thinking, answer: 1, capped: false, extracted: "", probes: probes)
        }
        let base = [0: [sample(false, 100), sample(false, 100)], 1: [sample(true, 100), sample(true, 100)],
                    2: [sample(true, 50), sample(true, 50)]]
        let arm = [0: [sample(true, 200), sample(true, 200)], 1: [sample(true, 50), sample(true, 50)]]
        let result = Self.compare(arm, with: base)
        XCTAssertEqual([result.better, result.worse, result.shorter, result.longer], [1, 0, 1, 1])
        XCTAssertEqual(result.ratio, 1, accuracy: 1e-12)

        let probed = sample(true, 3000, probes: [Probe(budget: 1024, correct: false, extracted: "7")])
        XCTAssertFalse(Self.isCorrect(probed, at: 1024))
        XCTAssertTrue(Self.isCorrect(probed, at: 4096), "a reply that had finished keeps its answer")
    }

    func testTheProblemListIsARangeOrIndices() {
        XCTAssertEqual(Self.items("5-8"), [5, 6, 7])
        XCTAssertEqual(Self.items("2,7,12"), [2, 7, 12])
        XCTAssertEqual(Self.items("4"), [4])
        XCTAssertNil(Self.items("8-5"))
        XCTAssertNil(Self.items("2,x"))
    }
}
