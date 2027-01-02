//
//  NFKMLXTrainingRestoreProbe.swift
//  InferKitMLXTests
//
//  What a resumed run is held to where its gradients do not repeat: a runner that restores a checkpoint and writes it
//  again without a step, and the parts of the following steps that repeat exactly.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
import XCTest
@testable import InferKitMLX

struct NFKMLXTrainingRestoreProbe<Net: Module>: NFKMLXTrainingRunner {
    let recipe: NFKTrainingRecipe
    /// A network whose weights differ from the checkpoint's.
    let network: @Sendable () throws -> Net
    let optimizer: @Sendable (Net) -> Optimizer
    /// Whether the recipe's steps draw from a seeded state of their own. Its checkpoints hold MLX's global state otherwise.
    let drawsRandomNumbers: Bool

    func run(_ run: NFKMLXTrainingRun) throws {
        let net = try run.load { try network() }
        try run.train(net, save: { try NFKMLXWeights.save($0, to: $1) }, body: { checkpoint, _ in
            var checkpoint = checkpoint
            if drawsRandomNumbers {
                checkpoint.randomState = MLXRandom.RandomState(seed: 12345)
            }
            let optimizer = self.optimizer(net)
            let completed = try checkpoint.resume(net, optimizer: optimizer)
            try checkpoint.write(net, optimizer: optimizer, completedSteps: completed)
        })
    }
}

extension XCTestCase {

    private func finished(_ job: NFKTrainingJob) -> NFKTrainingJob {
        let ended = expectation(description: "ended")
        job.completionHandler = { _ in ended.fulfill() }
        wait(for: [ended], timeout: 240)
        return job
    }

    /// Runs `whole`, resumes `rest` from its first checkpoint, and asserts what repeats exactly where the gradients do
    /// not:
    /// - the first loss, which the restored weights, the order, the draws, and the training mode decide;
    /// - the first parameter group's rate at every step, which shows the schedule all groups share. A group's base rate
    ///   is not compared: a resumed run builds its groups with the code that builds a new run's;
    /// - which of the network's top-level modules the steps after the checkpoint change, so a part left frozen shows.
    func assertResumingContinues(_ whole: NFKTrainingRequest, resumed rest: NFKTrainingRequest, with engine: NFKMLXTrainingEngine,
                                 file: StaticString = #filePath, line: UInt = #line) throws {
        let wholeJob = finished(try engine.startTraining(whole))
        XCTAssertNil(wholeJob.error, file: file, line: line)
        let checkpoint = try XCTUnwrap(wholeJob.checkpoints.first, file: file, line: line)
        rest.resumeCheckpointURL = checkpoint.directoryURL
        let resumed = finished(try engine.startTraining(rest))
        XCTAssertNil(resumed.error, file: file, line: line)

        let expected = Array(wholeJob.stepReports.dropFirst(checkpoint.completedSteps))
        XCTAssertGreaterThan(expected.count, 1, file: file, line: line)
        XCTAssertEqual(resumed.stepReports.map(\.index), expected.map(\.index), file: file, line: line)
        XCTAssertEqual(resumed.stepReports.first?.loss, expected.first?.loss, file: file, line: line)
        let rates = expected.compactMap(\.learningRate)
        XCTAssertEqual(rates.count, expected.count, file: file, line: line)
        XCTAssertEqual(resumed.stepReports.compactMap(\.learningRate), rates, file: file, line: line)

        let start = try loadArrays(url: checkpoint.outputURL)
        func changedModules(_ url: URL) throws -> Set<String> {
            let end = try loadArrays(url: url)
            let changed = start.filter { key, value in
                value.ndim > 1 && end[key]?.asData(access: .copy).data != value.asData(access: .copy).data
            }
            return Set(changed.keys.map { String($0.prefix { $0 != "." }) })
        }
        let changed = try changedModules(whole.outputURL)
        XCTAssertGreaterThan(changed.count, 1, file: file, line: line)
        XCTAssertEqual(try changedModules(rest.outputURL), changed, file: file, line: line)
    }

    /// Restores `checkpoint` through `probe` and asserts that every array it writes again has the same bytes: the
    /// weights, the statistics, the optimizer's state, and the random state.
    func assertRestoringIsExact<Net: Module>(_ checkpoint: NFKTrainingCheckpoint, through probe: NFKMLXTrainingRestoreProbe<Net>,
                                             request: NFKTrainingRequest, file: StaticString = #filePath,
                                             line: UInt = #line) throws {
        let directory = request.outputURL.deletingLastPathComponent().appendingPathComponent("restored", isDirectory: true)
        request.resumeCheckpointURL = checkpoint.directoryURL
        request.checkpointDirectoryURL = directory
        let job = finished(try NFKMLXTrainingEngine(runners: [probe]).startTraining(request))
        XCTAssertNil(job.error, file: file, line: line)
        let restored = try XCTUnwrap(job.checkpoints.first, file: file, line: line)
        XCTAssertEqual(restored.completedSteps, checkpoint.completedSteps, file: file, line: line)
        // The network's own file holds every weight, so a weight the state file leaves out shows here.
        let pairs = [(checkpoint.outputURL, restored.outputURL)] + ["training.safetensors", "optimizer.safetensors"].map {
            (checkpoint.directoryURL.appendingPathComponent($0), restored.directoryURL.appendingPathComponent($0))
        }
        for (written, again) in pairs {
            let first = try loadArrays(url: written), second = try loadArrays(url: again)
            XCTAssertFalse(first.isEmpty, file: file, line: line)
            XCTAssertEqual(Set(first.keys), Set(second.keys), written.lastPathComponent, file: file, line: line)
            let changed = first.keys.sorted().filter { key in
                first[key]?.asData(access: .copy).data != second[key]?.asData(access: .copy).data
            }
            XCTAssertEqual(changed, [], written.lastPathComponent, file: file, line: line)
        }
    }
}
