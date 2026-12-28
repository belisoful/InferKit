//
//  NFKMLXChronosTrainingTests.swift
//  InferKitMLXTests
//
//  Chronos-Bolt's fine-tune: the loss, the gradients, and two updates on the reference's own model class over the released
//  weights (`run_reference.py chronos_loss`, IK_PARITY_CHRONOS_LOSS), the window reader, the dropout, and train, save, reload
//  round trips.
//

import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXChronosTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_222)
    }

    override func tearDown() {
        for directory in directories {
            try? FileManager.default.removeItem(at: directory)
        }
        directories = []
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: - Fixtures

    private func scratchFile() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("chronos-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory.appendingPathComponent("tuned.safetensors")
    }

    /// A sawtooth with a period no calendar has.
    private func sawtooth(_ count: Int, offset: Int = 0) -> [Float] {
        (0 ..< count).map { Float(($0 + offset) % 17) * 3 + 20 }
    }

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        let y = b.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        guard x.count == y.count else { return 0 }
        var dot = 0.0, nx = 0.0, ny = 0.0
        for index in x.indices {
            dot += x[index] * y[index]
            nx += x[index] * x[index]
            ny += y[index] * y[index]
        }
        return nx > 0 && ny > 0 ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_CHRONOS_LOSS"] else {
            throw XCTSkip("set IK_PARITY_CHRONOS_LOSS to the record of run_reference.py chronos_loss")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func releaseURL() throws -> URL {
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_CHRONOS"] else { throw XCTSkip("set IK_VAL_CHRONOS") }
        return URL(fileURLWithPath: path)
    }

    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
        })
    }

    private func rows(_ value: MLXArray) -> [[Float]] {
        (0 ..< value.dim(0)).map { value[$0].asType(.float32).asArray(Float.self) }
    }

    // MARK: - The objective

    func testTheTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try NFKMLXChronos.network(weightsURL: try releaseURL())
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key).asType(.float32) }
        let arrays = try [array("context"), array("target")]
        let forecast = try array("forecast"), drift = largest((net(arrays[0]) - forecast) / (abs(forecast) + 1))
        XCTAssertLessThan(drift, 1e-4)
        net.unfreeze()
        let (results, nested) = valueAndGrad(model: net) { net, arrays in
            let (forecast, loc, scale) = net.normalizedForecast(arrays[0])
            return [NFKMLXChronosObjective.loss(forecast: forecast, target: (arrays[1] - loc) / scale,
                                                quantiles: net.config.quantiles)]
        }(net, arrays)
        let gradients = Dictionary(uniqueKeysWithValues: nested.flattened())
        eval(results + Array(gradients.values))
        let loss = results[0].item(Float.self), expected = try array("loss").item(Float.self)
        XCTAssertEqual(loss, expected, accuracy: 1e-4 * expected)
        let norms = part(record, "n::")
        XCTAssertEqual(Set(gradients.keys), Set(norms.keys))
        var worst: Float = 0, floor = 1.0
        for (key, norm) in norms {
            let value = sqrt(try XCTUnwrap(gradients[key], key).square().sum()).item(Float.self), wanted = norm.item(Float.self)
            worst = max(worst, abs(value - wanted) / max(wanted, 1e-6))
            XCTAssertEqual(value, wanted, accuracy: 0.01 * wanted + 1e-6, key)
        }
        for (key, reference) in part(record, "g::") where largest(reference) > 1e-7 {
            let agreement = cosine(try XCTUnwrap(gradients[key], key), reference)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.9999, key)
        }
        print("chronos loss \(loss) against \(expected), forecast within \(drift), gradient cosine \(floor), norm within \(worst)")
    }

    // The recipe's own optimizer, schedule, and clipping, over windows whose lengths and gaps differ.
    func testTwoUpdatesMoveTheWeightsAsTheReferenceMovesThem() throws {
        try requireMLXRuntime()
        let record = try record(), net = try NFKMLXChronos.network(weightsURL: try releaseURL())
        // torch's AdamW with the trainer's defaults: no decay, and a gradient norm of one.
        XCTAssertEqual(try XCTUnwrap(record["settings"]).asType(.float32).asArray(Float.self), [0.9, 0.999, 1e-8, 0, 1])
        let expected = part(record, "trained::")
        XCTAssertEqual(expected.count, 6)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().filter { expected[$0.0] != nil }
            .map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        let contexts = rows(try XCTUnwrap(record["context"])), targets = rows(try XCTUnwrap(record["target"]))
        let windows = zip(contexts, targets).map { (context: Array($0.drop(while: \.isNaN)), target: $1) }
        XCTAssertEqual(windows[1].context.count, 110)
        try NFKMLXChronos.fineTune(net, windows: { _ in windows }, steps: 2)
        for (key, value) in net.parameters().flattened() {
            guard let wanted = expected[key] else { continue }
            let change = value - (try XCTUnwrap(before[key], key)), agreement = cosine(change, wanted)
            print("chronos update \(key) cosine \(agreement)")
            XCTAssertGreaterThan(agreement, 0.99, key)
            XCTAssertEqual(largest(change), largest(wanted), accuracy: 0.05 * largest(wanted), key)
        }
    }

    func testAMissingValueScoresNothingAndAShortTargetWeighsLess() throws {
        try requireMLXRuntime()
        let forecast = MLXArray([1, 1, 1, 1, 3, 3, 3, 3] as [Float], [1, 2, 4])
        let whole = NFKMLXChronosObjective.loss(forecast: forecast, target: MLXArray([2, 2, 2, 2] as [Float], [1, 4]),
                                                quantiles: [0.25, 0.75])
        // One below at 0.25 costs 2 · 0.25, and one above at 0.75 costs 2 · 0.25: 0.5 a step over the levels, four steps.
        XCTAssertEqual(whole.item(Float.self), 2, accuracy: 1e-6)
        let gap = NFKMLXChronosObjective.loss(forecast: forecast, target: MLXArray([2, .nan, 2, 2] as [Float], [1, 4]),
                                              quantiles: [0.25, 0.75])
        XCTAssertEqual(gap.item(Float.self), 1.5, accuracy: 1e-6)
        let short = NFKMLXChronosObjective.loss(forecast: forecast, target: MLXArray([2, 2] as [Float], [1, 2]),
                                                quantiles: [0.25, 0.75])
        XCTAssertEqual(short.item(Float.self), 1, accuracy: 1e-6)
    }

    // MARK: - Reading windows

    func testAWindowEndsWithTheSeriesOrFallsWhereTheSeedSays() throws {
        let series = (0 ..< 50).map(Float.init)
        let last = try NFKMLXChronos.trainingWindow(series, horizon: 8, contextLength: 20)
        XCTAssertEqual(last.context, (22 ..< 42).map(Float.init))
        XCTAssertEqual(last.target, (42 ..< 50).map(Float.init))
        var cuts = Set<Float>()
        for seed in 0 ..< 200 as Range<UInt64> {
            let window = try NFKMLXChronos.trainingWindow(series, horizon: 8, contextLength: 20, seed: seed)
            XCTAssertEqual(window.target.count, 8)
            XCTAssertEqual(try XCTUnwrap(window.context.last) + 1, window.target[0])
            XCTAssertEqual(window.context.count, min(Int(window.target[0]), 20))
            cuts.insert(window.target[0])
        }
        XCTAssertEqual(cuts.min(), 1)
        XCTAssertEqual(cuts.max(), 42)
        XCTAssertThrowsError(try NFKMLXChronos.trainingWindow(series, horizon: 50))
    }

    // MARK: - The network

    func testAShorterSeriesForecastsTheSameInABatch() throws {
        try requireMLXRuntime()
        let net = NFKMLXChronosNet(.tiny), series = [sawtooth(70), sawtooth(25, offset: 4)]
        let batch = net(NFKMLXChronos.padded(series, front: true))
        for (index, one) in series.enumerated() {
            let alone = net(MLXArray(one, [1, one.count]))
            XCTAssertLessThan(largest(batch[index] - alone[0]), 1e-3 * max(largest(alone), 1))
        }
    }

    func testDropoutActsOnlyWhileTheNetworkTrains() throws {
        try requireMLXRuntime()
        let net = NFKMLXChronosNet(.tiny), series = MLXArray(sawtooth(64), [1, 64])
        let plain = net(series)
        XCTAssertFalse(net.training)
        net.dropout = NFKMLXSeq2SeqDropout(dropout: 0.1, attentionDropout: 0.1, activationDropout: 0.1)
        XCTAssertEqual(largest(net(series) - plain), 0)
        net.train(true)
        let first = net(series), second = net(series)
        XCTAssertGreaterThan(largest(first - second), 0)
        net.dropout = .none
        XCTAssertEqual(largest(net(series) - plain), 0)
    }

    // MARK: - The recipe

    func testASeededRunRepeatsItsDropout() throws {
        try requireMLXRuntime()
        let net = NFKMLXChronosNet(.tiny)
        net.dropout = NFKMLXSeq2SeqDropout(dropout: 0.3, attentionDropout: 0.3, activationDropout: 0.3)
        let start = net.parameters().mapValues { $0 * 1 }
        eval(start)
        let window = try NFKMLXChronos.trainingWindow(sawtooth(80), horizon: 8)
        func losses(_ seed: UInt64) throws -> [Float] {
            net.update(parameters: start)
            return try NFKMLXChronos.fineTune(net, windows: { _ in [window] }, steps: 3, seed: seed)
        }
        let first = try losses(5)
        XCTAssertEqual(try losses(5)[0], first[0], accuracy: abs(first[0]) * 1e-5)
        XCTAssertGreaterThan(abs(try losses(6)[0] - first[0]), abs(first[0]) * 1e-3)
    }

    func testARunOverTheHeadLeavesTheRestAlone() throws {
        try requireMLXRuntime()
        let net = NFKMLXChronosNet(.tiny), series = sawtooth(80)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        try NFKMLXChronos.fineTune(net, windows: { _ in [try NFKMLXChronos.trainingWindow(series, horizon: 8)] },
                                   trainable: .head, steps: 2)
        for (name, value) in net.parameters().flattened() {
            let moved = !arrayEqual(value, try XCTUnwrap(before[name])).item(Bool.self)
            XCTAssertEqual(moved, name.hasPrefix("output_patch_embedding."), name)
        }
    }

    func testARunLowersTheLossAndReloads() throws {
        try requireMLXRuntime()
        let net = NFKMLXChronosNet(.tiny), series = sawtooth(200)
        let losses = try NFKMLXChronos.fineTune(
            net, windows: { step in
                try (0 ..< 8).map { try NFKMLXChronos.trainingWindow(series, horizon: 8, seed: UInt64(step * 8 + $0)) }
            },
            learningRate: 2e-3, steps: 80)
        XCTAssertEqual(losses.count, 80)
        XCTAssertLessThan(losses.suffix(5).reduce(0, +), 0.7 * losses.prefix(5).reduce(0, +))
        let file = try scratchFile()
        try NFKMLXWeights.save(net, to: file)
        let reloaded = NFKMLXChronosNet(.tiny)
        try reloaded.loadWeights(from: file)
        let tuned = NFKMLXChronos(net: net).forecast(context: series, horizon: 8)
        XCTAssertEqual(NFKMLXChronos(net: reloaded).forecast(context: series, horizon: 8), tuned)
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = NFKMLXChronosNet(.tiny), good = (context: sawtooth(40), target: sawtooth(8))
        XCTAssertThrowsError(try NFKMLXChronos.fineTune(net, windows: { _ in [] }, steps: 1))
        XCTAssertThrowsError(try NFKMLXChronos.fineTune(net, windows: { _ in [(context: [.nan], target: [1])] }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXChronos.fineTune(net, windows: { [self] step in
            step < 1 ? [good] : [(context: sawtooth(40), target: sawtooth(9))]
        }, steps: 4, observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("got 9"), "\(error)")
        }
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // MARK: - The release

    // The released network learns a period no calendar has, from Objective-C's entry.
    func testTheReleaseTrainsAndReloads() throws {
        try requireMLXRuntime()
        let release = try releaseURL(), file = try scratchFile()
        let series = (0 ..< 3).map { sawtooth(300, offset: $0 * 5) }
        let options = NFKMLXChronosFineTuneOptions()
        options.steps = 20
        options.batchSize = 6
        options.contextLength = 256
        options.learningRate = 5e-5
        NFKMLXGPU.resetPeakMemory()
        let losses = try NFKMLXChronos.fineTune(weightsURL: release, series: series.map { $0.map { NSNumber(value: $0) } },
                                                options: options, outputURL: file)
        XCTAssertEqual(losses.count, 20)
        let peak = NFKMLXGPU.peakMemory >> 20
        func error(_ weights: URL) throws -> Float {
            let window = try NFKMLXChronos.trainingWindow(sawtooth(300, offset: 8), contextLength: 100)
            let median = try NFKMLXChronos.chronos(weightsURL: weights).forecast(context: window.context, horizon: 64)[4]
            return zip(median, window.target).map { abs($0 - $1) }.reduce(0, +) / 64
        }
        let before = try error(release), after = try error(file)
        print("chronos release: losses \(losses), median error \(before) then \(after), peak \(peak) MiB")
        XCTAssertLessThan(after, before)
        let request = NFKInferenceRequest(inputs: [NFKMLXForecastKey.series: series[0].map { NSNumber(value: $0) }])
        XCTAssertNotNil(try NFKMLXChronos.backend(weightsURL: file).runInference(for: request).output(forKey: NFKOutputStructured))
    }
}
