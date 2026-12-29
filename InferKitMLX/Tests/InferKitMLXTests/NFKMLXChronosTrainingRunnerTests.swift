//
//  NFKMLXChronosTrainingRunnerTests.swift
//  InferKitMLXTests
//
//  Chronos-Bolt's recipe under the training engine: a tiny network trained, stopped, and resumed, and the
//  release trained for a few steps.
//

import InferKit
import MLX
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXChronosTrainingRunnerTests: XCTestCase {
    private var directory: URL!
    private static let recipeName = "chronos-bolt-base/full"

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
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
    }

    // MARK: Fixtures

    /// The recipe over a tiny network that has the same weights on every call.
    private func tinyEngine() -> NFKMLXTrainingEngine {
        NFKMLXTrainingEngine(runners: [NFKMLXChronosTrainingRunner(configuration: .tiny, network: { _ in Self.tinyNetwork() })])
    }

    private static func tinyNetwork() -> NFKMLXChronosNet {
        withRandomState(MLXRandom.RandomState(seed: 3)) { NFKMLXChronosNet(.tiny) }
    }

    /// Sawtooths with a period no calendar has, each of another length.
    private func series() -> [[NSNumber]] {
        (0 ..< 5).map { sawtooth(60 + $0 * 7, offset: $0 * 3) }
    }

    private func sawtooth(_ count: Int, offset: Int) -> [NSNumber] {
        (0 ..< count).map { index -> NSNumber in
            let tooth: Int = (index + offset) % 17
            return NSNumber(value: tooth * 3 + 20)
        }
    }

    private func request(output: String, series: [[NSNumber]]? = nil, model: URL? = nil) throws -> NFKTrainingRequest {
        // The recipe looks for the file before it asks for the network.
        let weights = directory.appendingPathComponent(NFKMLXChronosTrainingRunner.weightsName)
        try Data().write(to: weights)
        let items = (series ?? self.series()).map { NFKTrainingItem(inputs: [NFKMLXForecastKey.series: $0], outputs: [:]) }
        let request = NFKTrainingRequest(recipeIdentifier: Self.recipeName, modelURL: model ?? directory,
                                         items: NFKTrainingItemList(items: items),
                                         outputURL: directory.appendingPathComponent(output))
        request.settings = [NFKTrainingSettingSteps: 6, NFKTrainingSettingBatchSize: 3, NFKTrainingSettingLearningRate: 1e-3,
                            NFKTrainingSettingSeed: 5]
        return request
    }

    @discardableResult
    private func finish(_ job: NFKTrainingJob, within seconds: TimeInterval = 120) -> NFKTrainingJob {
        let ended = expectation(description: "ended")
        job.completionHandler = { _ in ended.fulfill() }
        wait(for: [ended], timeout: seconds)
        return job
    }

    private func weights(_ url: URL) throws -> [String: [Float]] {
        try loadArrays(url: url).mapValues { $0.asArray(Float.self) }
    }

    // MARK: The recipe

    func testTheEngineListsTheRecipeForTheCatalogsModel() throws {
        let engine = NFKMLXTrainingEngine.shared
        let recipe = try XCTUnwrap(engine.recipes(forModelIdentifier: NFKMLXChronos.modelName).first)
        XCTAssertEqual(recipe.identifier, Self.recipeName)
        XCTAssertEqual(recipe.outputKind, NFKTrainingOutputKindWeights)
        XCTAssertEqual(recipe.setting(withKey: NFKMLXForecastKey.horizon)?.maximum, 64)
        XCTAssertFalse(recipe.canExtendSteps)
        XCTAssertNotNil(NFKModelCatalog.shared.descriptor(withIdentifier: recipe.modelIdentifier))
    }

    func testTheMemoryIsRecordedAtTheDefaultsAndBoundsASmallerRun() throws {
        let request = try request(output: "out.safetensors")
        func estimate(_ settings: [String: Any]) -> (bytes: Int?, basis: String) {
            request.settings = settings
            let estimate = NFKMLXTrainingEngine.shared.memoryEstimate(for: request)
            return (estimate.peakByteCount?.intValue, estimate.basis)
        }
        XCTAssertEqual(estimate([:]).bytes, 8_760_000_000)
        XCTAssertEqual(estimate([:]).basis, NFKTrainingMemoryBasisMeasured)
        let smaller: [[String: Any]] = [[NFKTrainingSettingBatchSize: 8], [NFKMLXTrainingSettingKey.contextLength: 512],
                                        [NFKMLXTrainingSettingKey.trainable: "head"]]
        for settings in smaller {
            XCTAssertEqual(estimate(settings).bytes, 8_760_000_000)
            XCTAssertEqual(estimate(settings).basis, NFKTrainingMemoryBasisApproximate)
        }
        XCTAssertNil(estimate([NFKTrainingSettingBatchSize: 33]).bytes)
        XCTAssertEqual(estimate([NFKTrainingSettingBatchSize: 33]).basis, NFKTrainingMemoryBasisUnknown)
    }

    func testAFolderWithoutTheWeightsIsAProblem() throws {
        let empty = directory.appendingPathComponent("empty", isDirectory: true)
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        let engine = tinyEngine()
        XCTAssertEqual(engine.problems(with: try request(output: "out.safetensors", model: empty)).map(\.code),
                       [NFKTrainingProblemMissingModel])
        XCTAssertEqual(engine.problems(with: try request(output: "out.safetensors")), [])
        let file = directory.appendingPathComponent(NFKMLXChronosTrainingRunner.weightsName)
        XCTAssertEqual(engine.problems(with: try request(output: "out.safetensors", model: file)), [])
    }

    // MARK: Runs

    func testAStoppedAndResumedRunEqualsAnUninterruptedOne() throws {
        try requireMLXRuntime()
        let whole = try request(output: "whole.safetensors")
        whole.checkpointDirectoryURL = directory.appendingPathComponent("checkpoints")
        whole.checkpointInterval = 3
        let wholeJob = finish(try tinyEngine().startTraining(whole))
        XCTAssertNil(wholeJob.error)
        XCTAssertEqual(wholeJob.stepReports.count, 6)

        let rest = try request(output: "rest.safetensors")
        rest.resumeCheckpointURL = try XCTUnwrap(wholeJob.checkpoints.first).directoryURL
        let resumed = finish(try tinyEngine().startTraining(rest))
        XCTAssertNil(resumed.error)
        XCTAssertEqual(resumed.stepReports.map(\.loss), wholeJob.stepReports.suffix(3).map(\.loss))
        XCTAssertEqual(try weights(rest.outputURL), try weights(whole.outputURL))
    }

    func testTheOutputLoadsAndTheHeadSettingLeavesTheRestAlone() throws {
        try requireMLXRuntime()
        let request = try request(output: "head.safetensors")
        request.settings[NFKMLXTrainingSettingKey.trainable] = "head"
        XCTAssertNil(finish(try tinyEngine().startTraining(request)).error)
        let tuned = NFKMLXChronosNet(.tiny)
        try tuned.loadWeights(from: request.outputURL)
        let before = Dictionary(uniqueKeysWithValues: Self.tinyNetwork().parameters().flattened())
        let changed = try tuned.parameters().flattened().filter { key, value in
            !arrayEqual(value, try XCTUnwrap(before[key])).item(Bool.self)
        }.map(\.0)
        XCTAssertFalse(changed.isEmpty)
        XCTAssertTrue(changed.allSatisfy { $0.hasPrefix("output_patch") }, "\(changed)")
    }

    func testASeriesNoLongerThanTheHorizonEndsTheRunByItsIndex() throws {
        try requireMLXRuntime()
        let job = finish(try tinyEngine().startTraining(try request(output: "out.safetensors",
                                                                   series: [series()[0], Array(series()[1].prefix(8))])))
        let error = try XCTUnwrap(job.error as NSError?)
        XCTAssertEqual(error.code, NFKTrainingError.unusableItem.rawValue)
        XCTAssertEqual((error.userInfo[NFKTrainingProblemsKey] as? [NFKTrainingProblem])?.first?.itemIndex, 1)
    }

    // MARK: The release

    /// Three steps on the released weights at the default batch, whose output forecasts through the backend.
    func testTheReleaseTrainsUnderTheEngine() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_CHRONOS"] else { throw XCTSkip("set IK_VAL_CHRONOS") }
        let long = (0 ..< 4).map { sawtooth(2200, offset: $0 * 5) }
        let request = try request(output: "tuned.safetensors", series: long, model: URL(fileURLWithPath: path))
        request.settings = [NFKTrainingSettingSteps: NFKMLXTrainingMemoryProbe.steps(or: 3)]
        NFKMLXGPU.resetPeakMemory()
        let job = finish(try NFKMLXTrainingEngine.shared.startTraining(request), within: 900)
        XCTAssertNil(job.error)
        NFKMLXTrainingMemoryProbe.printPeaks(of: "chronos batch 32", job)
        let forecast = NFKInferenceRequest(inputs: [NFKMLXForecastKey.series: long[0]])
        XCTAssertNotNil(try NFKMLXChronos.backend(weightsURL: request.outputURL).runInference(for: forecast)
            .output(forKey: NFKOutputStructured))
    }
}
