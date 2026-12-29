//
//  NFKMLXTrainingEngineTests.swift
//  InferKitMLXTests
//
//  The training engine over a network of a few parameters, so the run, its checkpoints, and its resume are
//  tested without a release.
//

import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
import XCTest
@testable import InferKitMLX

/// A small network with dropout, whose masks draw from the run's random state.
private final class TinyNet: Module {
    @ModuleInfo var first = Linear(4, 8)
    @ModuleInfo var second = Linear(8, 2)
    @ModuleInfo var dropout = Dropout(p: 0.25)

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        second(dropout(relu(first(x))))
    }
}

/// Trains a ``TinyNet`` on items of four and two numbers.
private struct TinyRunner: NFKMLXTrainingRunner {
    var learningRate: Float = 1e-2
    var onStep: (@Sendable (Int) -> Void)?

    let recipe: NFKTrainingRecipe = {
        func setting(_ key: String, _ value: Any, _ kind: String) -> NFKModelOption {
            NFKModelOption(key: key, kind: kind, title: nil, help: nil, defaultValue: value, minimum: nil, maximum: nil,
                           step: nil, choices: nil, stage: nil, group: nil, extensions: nil)
        }
        return NFKTrainingRecipe(
            identifier: "tiny/full", modelIdentifier: "tiny", displayName: "Tiny", summary: nil, level: NFKTrainingLevelFull,
            inputPorts: [NFKModelPort(key: "x", required: true)],
            outputPorts: [NFKModelPort(key: "y", required: true)],
            settings: [setting(NFKTrainingSettingSteps, 12, NFKModelOptionKindInteger),
                       setting(NFKTrainingSettingSeed, 7, NFKModelOptionKindInteger),
                       setting(NFKTrainingSettingBatchSize, 2, NFKModelOptionKindInteger)],
            outputKind: NFKTrainingOutputKindWeights, adapterBase: nil, canExtendSteps: true, problem: nil)
    }()

    func memoryEstimate(for request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> NFKTrainingMemoryEstimate {
        NFKTrainingMemoryEstimate(peakByteCount: settings.steps, basis: NFKTrainingMemoryBasisMeasured)
    }

    func run(_ run: NFKMLXTrainingRun) throws {
        let store = try run.prepareItems { item, _ in
            guard let x = item.inputs["x"] as? [NSNumber], let y = item.outputs["y"] as? [NSNumber] else {
                throw NSError(domain: "tiny", code: 1, userInfo: [NSLocalizedDescriptionKey: "The numbers are missing."])
            }
            return ["x": MLXArray(x.map(\.floatValue)), "y": MLXArray(y.map(\.floatValue))]
        }
        let net = try run.load { withRandomState(MLXRandom.RandomState(seed: 1)) { TinyNet() } }
        var order = NFKMLXTrainingOrder(count: store.count, batchSize: run.settings.integer(NFKTrainingSettingBatchSize),
                                        seed: run.settings.seed)
        try run.train(net, save: { try NFKMLXWeights.save($0, to: $1) }) { checkpoint, observer in
            try NFKMLXFineTune.run(
                net, freezing: {}, optimizer: nil, reference: { NFKMLXAdam(learningRate: learningRate) },
                referenceSchedule: { .constant }, steps: run.settings.steps,
                arrays: { step in
                    let batch = try order.batch(at: step).map { try store.arrays(at: $0) }
                    return [stacked(batch.compactMap { $0["x"] }), stacked(batch.compactMap { $0["y"] })]
                },
                loss: { net, arrays in (net(arrays[0]) - arrays[1]).square().mean() },
                clipGradientNorm: 1, checkpoint: checkpoint, seed: run.settings.seed,
                observer: { step in
                    onStep?(step.index)
                    return observer(step)
                })
        }
    }
}

final class NFKMLXTrainingEngineTests: XCTestCase {
    private var directory: URL!

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: directory)
    }

    // MARK: Fixtures

    private func request(steps: Int = 12, output: String = "out.safetensors", poisoned: Bool = false) -> NFKTrainingRequest {
        let items = (0 ..< 5).map { index -> NFKTrainingItem in
            let base = Double(index)
            let y: [Double] = poisoned && index == 3 ? [.nan, 0] : [base * 0.1, 1 - base * 0.2]
            return NFKTrainingItem(inputs: ["x": [base, 1, -base, 0.5]], outputs: ["y": y])
        }
        let request = NFKTrainingRequest(recipeIdentifier: "tiny/full", modelURL: directory,
                                         items: NFKTrainingItemList(items: items),
                                         outputURL: directory.appendingPathComponent(output))
        request.settings = [NFKTrainingSettingSteps: steps]
        return request
    }

    private var checkpointsURL: URL { directory.appendingPathComponent("checkpoints") }

    @discardableResult
    private func finish(_ job: NFKTrainingJob) -> NFKTrainingJob {
        let ended = expectation(description: "ended")
        job.completionHandler = { _ in ended.fulfill() }
        wait(for: [ended], timeout: 120)
        return job
    }

    private func weights(_ url: URL) throws -> [String: [Float]] {
        try loadArrays(url: url).mapValues { $0.asArray(Float.self) }
    }

    // MARK: Runs

    func testWorkWithoutTheBufferCacheLeavesNothingInItAndRestoresTheLimit() throws {
        try requireMLXRuntime()
        NFKMLXGPU.synchronize()
        let limit = NFKMLXGPU.cacheLimit
        NFKMLXGPU.clearCache()
        XCTAssertThrowsError(try NFKMLXTrainingEngine.withoutBufferCache {
            eval(MLXArray.ones([1 << 20]) * 2)
            XCTAssertEqual(NFKMLXGPU.cacheLimit, 0)
            XCTAssertEqual(NFKMLXGPU.cacheMemory, 0)
            throw NFKMLXError.unsupportedConfiguration("the body's own error")
        })
        XCTAssertEqual(NFKMLXGPU.cacheLimit, limit)
    }

    func testARunReportsItsPhasesStepsAndOutput() throws {
        try requireMLXRuntime()
        let job = try NFKMLXTrainingEngine(runners: [TinyRunner()]).startTraining(request())
        finish(job)
        XCTAssertNil(job.error)
        let result = try XCTUnwrap(job.result)
        XCTAssertEqual(result.completedSteps, 12)
        XCTAssertFalse(result.stoppedEarly)
        XCTAssertNil(result.finalCheckpoint, "the request names no checkpoint directory")
        XCTAssertEqual(job.phase, .saving)
        XCTAssertGreaterThan(job.preparedItemsByteCount, 0)
        XCTAssertEqual(job.stepReports.map(\.index), Array(0 ..< 12))
        for step in job.stepReports {
            XCTAssertEqual(step.learningRate?.floatValue, 1e-2)
            XCTAssertGreaterThan(try XCTUnwrap(step.gradientNorm).floatValue, 0)
            XCTAssertGreaterThan(step.duration, 0)
        }
        let net = TinyNet()
        try NFKMLXWeights.apply(Array(NFKMLXWeights.loadCheckpoint(url: result.outputURL).arrays), to: net)
    }

    /// The dropout masks, the item order, and Adam's moments all have to continue for this to hold.
    func testAStoppedAndResumedRunEqualsAnUninterruptedOne() throws {
        try requireMLXRuntime()
        let whole = try NFKMLXTrainingEngine(runners: [TinyRunner()]).startTraining(request(output: "whole.safetensors"))
        finish(whole)

        let first = request(output: "first.safetensors")
        first.checkpointDirectoryURL = checkpointsURL
        let holder = JobHolder()
        let engine = NFKMLXTrainingEngine(runners: [TinyRunner(onStep: { if $0 == 4 { holder.stop() } })])
        let stopped = try engine.startTraining(first)
        holder.hold(stopped)
        finish(stopped)
        let pause = try XCTUnwrap(stopped.result)
        XCTAssertTrue(pause.stoppedEarly)
        XCTAssertEqual(pause.completedSteps, 5)
        let checkpoint = try XCTUnwrap(pause.finalCheckpoint)
        XCTAssertEqual(try weights(checkpoint.outputURL), try weights(pause.outputURL))

        let rest = request(output: "rest.safetensors")
        rest.resumeCheckpointURL = checkpoint.directoryURL
        let resumed = try NFKMLXTrainingEngine(runners: [TinyRunner()]).startTraining(rest)
        finish(resumed)
        XCTAssertNil(resumed.error)
        XCTAssertEqual(resumed.stepReports.map(\.index), Array(5 ..< 12), "the step index continues")
        XCTAssertEqual(stopped.stepReports.map(\.loss) + resumed.stepReports.map(\.loss), whole.stepReports.map(\.loss))
        XCTAssertEqual(try weights(rest.outputURL), try weights(directory.appendingPathComponent("whole.safetensors")))
    }

    func testTheBufferCacheIsOffFromTheFirstItemAndBackAfterTheRun() throws {
        try requireMLXRuntime()
        NFKMLXGPU.synchronize()
        let limit = NFKMLXGPU.cacheLimit
        try XCTSkipIf(limit == 0, "the process already runs without a buffer cache")
        let request = request(steps: 2)
        let source = CacheReadingSource(request.items)
        request.items = source
        XCTAssertNil(finish(try NFKMLXTrainingEngine(runners: [TinyRunner()]).startTraining(request)).error)
        XCTAssertEqual(source.limits, [0, 0, 0, 0, 0])
        XCTAssertEqual(NFKMLXGPU.cacheLimit, limit)
    }

    func testAFinishedRunExtendsToWhatALongerRunGives() throws {
        try requireMLXRuntime()
        let engine = NFKMLXTrainingEngine(runners: [TinyRunner()])
        finish(try engine.startTraining(request(steps: 9, output: "whole.safetensors")))
        let short = request(steps: 6, output: "short.safetensors")
        short.checkpointDirectoryURL = checkpointsURL
        let ended = finish(try engine.startTraining(short))
        let longer = request(steps: 9, output: "longer.safetensors")
        longer.resumeCheckpointURL = try XCTUnwrap(ended.result?.finalCheckpoint).directoryURL
        finish(try engine.startTraining(longer))
        XCTAssertEqual(try weights(longer.outputURL), try weights(directory.appendingPathComponent("whole.safetensors")))
    }

    func testCheckpointsFollowTheIntervalAndOnlyTheNewestStay() throws {
        try requireMLXRuntime()
        let request = request()
        request.checkpointDirectoryURL = checkpointsURL
        request.checkpointInterval = 5
        request.checkpointsToKeep = 2
        let job = finish(try NFKMLXTrainingEngine(runners: [TinyRunner()]).startTraining(request))
        XCTAssertEqual(job.checkpoints.map(\.completedSteps), [5, 10, 12])
        XCTAssertEqual(NFKTrainingCheckpoint.checkpoints(inDirectoryURL: checkpointsURL).map(\.completedSteps), [10, 12])
    }

    func testACancelledRunWritesNoOutput() throws {
        try requireMLXRuntime()
        let request = request()
        request.checkpointDirectoryURL = checkpointsURL
        request.checkpointInterval = 2
        let holder = JobHolder(cancels: true)
        let job = try NFKMLXTrainingEngine(runners: [TinyRunner(onStep: { if $0 == 3 { holder.stop() } })])
            .startTraining(request)
        holder.hold(job)
        finish(job)
        XCTAssertEqual(job.status, .cancelled)
        XCTAssertNil(job.error)
        XCTAssertFalse(FileManager.default.fileExists(atPath: request.outputURL.path))
        XCTAssertEqual(NFKTrainingCheckpoint.checkpoints(inDirectoryURL: checkpointsURL).map(\.completedSteps), [2],
                       "the checkpoint written before the cancel stays, and the step it ended on writes none")
    }

    func testALossThatIsNoNumberFailsTheRunAndKeepsTheCheckpoints() throws {
        try requireMLXRuntime()
        let request = request(poisoned: true)
        request.checkpointDirectoryURL = checkpointsURL
        request.checkpointInterval = 1
        let job = finish(try NFKMLXTrainingEngine(runners: [TinyRunner()]).startTraining(request))
        let error = try XCTUnwrap(job.error) as NSError
        XCTAssertEqual(error.domain, NFKTrainingErrorDomain)
        XCTAssertEqual(error.code, NFKTrainingError.diverged.rawValue)
        XCTAssertFalse(FileManager.default.fileExists(atPath: request.outputURL.path))
        XCTAssertEqual(NFKTrainingCheckpoint.checkpoints(inDirectoryURL: checkpointsURL).count, job.stepReports.count)
    }

    func testAnItemThatCannotBeUsedEndsTheRunWithItsIndex() throws {
        try requireMLXRuntime()
        let request = request()
        let good = NFKTrainingItem(inputs: ["x": [0, 0, 0, 0]], outputs: ["y": [0, 0]])
        let bad = NFKTrainingItem(inputs: ["x": "text"], outputs: ["y": [0, 0]])
        request.items = NFKTrainingItemList(items: [good, bad])
        let job = finish(try NFKMLXTrainingEngine(runners: [TinyRunner()]).startTraining(request))
        let error = try XCTUnwrap(job.error) as NSError
        XCTAssertEqual(error.code, NFKTrainingError.unusableItem.rawValue)
        XCTAssertEqual((error.userInfo[NFKTrainingProblemsKey] as? [NFKTrainingProblem])?.first?.itemIndex, 1)
        XCTAssertEqual(job.phaseCompletedCount, 1)
    }

    // MARK: Without a run

    func testARequestWithProblemsDoesNotStart() {
        let engine = NFKMLXTrainingEngine(runners: [TinyRunner()])
        let request = request()
        request.recipeIdentifier = "other"
        XCTAssertEqual(engine.problems(with: request).map(\.code), [NFKTrainingProblemUnknownRecipe])
        XCTAssertThrowsError(try engine.startTraining(request)) {
            XCTAssertEqual(($0 as NSError).code, NFKTrainingError.invalidRequest.rawValue)
            XCTAssertNotNil(($0 as NSError).userInfo[NFKTrainingProblemsKey])
        }
        XCTAssertNil(engine.memoryEstimate(for: request).peakByteCount)
    }

    func testRecipesAreFoundByModelAndIdentifier() {
        let engine = NFKMLXTrainingEngine(runners: [TinyRunner()])
        XCTAssertEqual(engine.recipes(forModelIdentifier: "tiny").map(\.identifier), ["tiny/full"])
        XCTAssertEqual(engine.recipes(forModelIdentifier: "other"), [])
        XCTAssertNotNil(engine.recipe(withIdentifier: "tiny/full"))
        XCTAssertEqual(engine.memoryEstimate(for: request(steps: 3)).peakByteCount, 3)
    }

    func testAnEpochReadsEveryItemOnceAndTheOrderDependsOnTheIndexAlone() {
        var order = NFKMLXTrainingOrder(count: 5, batchSize: 2, seed: 3)
        let batches = (0 ..< 10).map { order.batch(at: $0) }
        let items = batches.flatMap { $0 }
        for epoch in 0 ..< 4 {
            XCTAssertEqual(items[epoch * 5 ..< epoch * 5 + 5].sorted(), Array(0 ..< 5))
        }
        XCTAssertGreaterThan(Set((0 ..< 4).map { Array(items[$0 * 5 ..< $0 * 5 + 5]) }).count, 1, "epochs are shuffled apart")
        var late = NFKMLXTrainingOrder(count: 5, batchSize: 2, seed: 3)
        XCTAssertEqual(late.batch(at: 7), batches[7])
    }

    func testStepKeysAreTheSameReachedInOrderOrDirectly() throws {
        try requireMLXRuntime()
        var serial = NFKMLXStepKeys(seed: 11, count: 3)
        let keys = (0 ..< 6).map { serial.keys(at: $0).map { $0.asArray(UInt32.self) } }
        var direct = NFKMLXStepKeys(seed: 11, count: 3)
        XCTAssertEqual(direct.keys(at: 4).map { $0.asArray(UInt32.self) }, keys[4])
        XCTAssertEqual(direct.keys(at: 1).map { $0.asArray(UInt32.self) }, keys[1])
    }
}

/// Records MLX's buffer-cache limit as a run reads each item, on the run's own thread.
private final class CacheReadingSource: NSObject, NFKTrainingItemSource, @unchecked Sendable {
    private let items: NFKTrainingItemSource
    private(set) var limits = [Int]()

    init(_ items: NFKTrainingItemSource) { self.items = items }

    var trainingItemCount: UInt { items.trainingItemCount }

    func trainingItem(at index: UInt) throws -> NFKTrainingItem {
        limits.append(NFKMLXGPU.cacheLimit)
        return try items.trainingItem(at: index)
    }
}

/// Stops a job from its run's own thread, which can reach the step before the test holds the job.
private final class JobHolder: @unchecked Sendable {
    private let condition = NSCondition()
    private var job: NFKTrainingJob?
    private let cancels: Bool

    init(cancels: Bool = false) { self.cancels = cancels }

    func hold(_ job: NFKTrainingJob) {
        condition.lock()
        self.job = job
        condition.signal()
        condition.unlock()
    }

    func stop() {
        condition.lock()
        while job == nil { condition.wait() }
        let job = job
        condition.unlock()
        if cancels { job?.cancel() } else { job?.stopAndSave() }
    }
}
