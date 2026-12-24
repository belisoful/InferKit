//
//  NFKMLXRunScopeTests.swift
//  InferKitMLXTests
//
//  What stops a generation run and what it refuses to start: a cancelled job ends at its next step or
//  stage, each step is reported, and a number no run can take is an error rather than a trap.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import XCTest
@testable import InferKitMLX

final class NFKMLXRunScopeTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil { NFKMLXGPU.clearCache() }
        super.tearDown()
    }

    private final class Record<Value>: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: [Value] = []
        var values: [Value] { lock.withLock { stored } }
        func append(_ value: Value) { lock.withLock { stored.append(value) } }
    }

    private func finish(_ job: NFKInferenceJob) {
        let ended = expectation(description: "the job ends")
        job.completionHandler = { _ in ended.fulfill() }
        wait(for: [ended], timeout: 60)
    }

    // MARK: Refused numbers

    private static let numericKeys: Set<String> = [
        NFKParameterSteps, NFKParameterFramesPerSecond, NFKParameterFrameCount, NFKParameterWidth,
        NFKParameterGuidanceScale, NFKMLXGenerationParameterKey.flowShift, NFKMLXGenerationParameterKey.keyframeSteps,
    ]

    func testANumberNoRunCanTakeFailsBeforeTheRunStarts() throws {
        let runs = Record<Bool>()
        let backend = NFKMLXGenerationBackend(identifier: "limits", inputKeys: [], parameterKeys: Self.numericKeys,
                                              outputKeys: []) { _, _ in
            runs.append(true)
            return NFKInferenceResult(outputs: [:])
        }
        let refused: [(String, Any)] = [
            (NFKParameterSteps, 0), (NFKParameterSteps, -1), (NFKParameterSteps, 1001), (NFKParameterSteps, Int.max),
            (NFKMLXGenerationParameterKey.keyframeSteps, 0),
            (NFKParameterFramesPerSecond, 0), (NFKParameterFramesPerSecond, -24),
            (NFKParameterFramesPerSecond, Double.infinity), (NFKParameterFramesPerSecond, Double.nan),
            (NFKParameterFrameCount, 0), (NFKParameterWidth, -16), (NFKMLXGenerationParameterKey.flowShift, 0),
            (NFKParameterGuidanceScale, Double.nan),
        ]
        for (key, value) in refused {
            XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [:], parameters: [key: value])),
                                 "\(key) = \(value)") { error in
                let error = error as NSError
                XCTAssertEqual(error.domain, NFKInferenceErrorDomain)
                XCTAssertEqual(error.code, Int(NFKInferenceError.error_InferenceUnsupported.rawValue))
                XCTAssertTrue(error.localizedDescription.contains(key), error.localizedDescription)
            }
        }
        XCTAssertTrue(runs.values.isEmpty)
        let taken: [String: Any] = [NFKParameterSteps: 1, NFKParameterFramesPerSecond: 23.976, NFKParameterGuidanceScale: 0]
        _ = try backend.runInference(for: NFKInferenceRequest(inputs: [:], parameters: taken))
        XCTAssertEqual(runs.values.count, 1)
    }

    func testANumberTheBackendDoesNotReadIsLeftAlone() throws {
        let backend = NFKMLXGenerationBackend(identifier: "unread", inputKeys: [], parameterKeys: [], outputKeys: []) { _, _ in
            NFKInferenceResult(outputs: [:])
        }
        XCTAssertNoThrow(try backend.runInference(for: NFKInferenceRequest(inputs: [:], parameters: [NFKParameterSteps: 0])))
    }

    func testAClipIsNotWrittenAtAFrameRateItsTimingCannotHold() throws {
        let context = try XCTUnwrap(CGContext(data: nil, width: 16, height: 16, bitsPerComponent: 8, bytesPerRow: 0,
                                              space: CGColorSpaceCreateDeviceRGB(),
                                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let frame = try XCTUnwrap(context.makeImage())
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).mov")
        for rate in [0, -1, 1e-300, Double.nan, .infinity] {
            XCTAssertThrowsError(try NFKMLXVideoFile.write([frame, frame], framesPerSecond: rate, to: url))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
    }

    // MARK: Schedules and timing

    func testNoSchedulerBuildsAScheduleItCannotStepThrough() throws {
        var flow = NFKMLXFlowMatchScheduler(.ltxVideoPipeline)
        try flow.setTimesteps(4, sequenceLength: 1024)
        let sigmas = flow.sigmas
        for steps in [Int.min, -1, 0, 1001, Int.max] {
            XCTAssertThrowsError(try flow.setTimesteps(steps, sequenceLength: 1024), "\(steps)")
            var unipc = NFKMLXUniPCScheduler(), dpm = NFKMLXDPMSolverScheduler()
            XCTAssertThrowsError(try unipc.setTimesteps(steps), "\(steps)")
            XCTAssertThrowsError(try unipc.setOriginalTimesteps(steps, shift: 5), "\(steps)")
            XCTAssertThrowsError(try dpm.setTimesteps(steps), "\(steps)")
            XCTAssertThrowsError(try NFKMLXFlux3Pipeline.schedule(steps: steps, alpha: 3), "\(steps)")
        }
        for ramp in [[], [Float.nan], [1, .infinity]] {
            XCTAssertThrowsError(try flow.setTimesteps(sigmas: ramp, sequenceLength: 1024), "\(ramp)")
        }
        XCTAssertEqual(flow.sigmas, sigmas, "a refused schedule leaves the last one")
        for steps in [1, 1000] {
            XCTAssertNoThrow(try flow.setTimesteps(steps, sequenceLength: 1024))
            XCTAssertEqual(flow.timesteps.count, steps)
        }
    }

    func testOneStepRunsFromPureNoiseWhereTheScheduleStretchesToATerminal() throws {
        for configuration in [NFKMLXFlowMatchConfiguration.ltxVideoPipeline, .qwenImage21] {
            var flow = NFKMLXFlowMatchScheduler(configuration)
            try flow.setTimesteps(1, sequenceLength: 1024)
            XCTAssertEqual(flow.sigmas, [1, 0])
            try flow.setTimesteps(2, sequenceLength: 1024)
            XCTAssertEqual(flow.sigmas[1], try XCTUnwrap(configuration.shiftTerminal), accuracy: 1e-6)
        }
    }

    func testAFlowShiftThatIsNotANumberIsRefused() {
        for shift in [Float.nan, .infinity] {
            var flow = NFKMLXFlowMatchScheduler(NFKMLXFlowMatchConfiguration(baseShift: shift, shiftTerminal: nil,
                                                                             useDynamicShifting: false))
            var unipc = NFKMLXUniPCScheduler(NFKMLXUniPCConfiguration(flowShift: shift))
            var dpm = NFKMLXDPMSolverScheduler(NFKMLXDPMSolverConfiguration(flowShift: shift))
            XCTAssertThrowsError(try flow.setTimesteps(4, sequenceLength: 0), "\(shift)")
            XCTAssertThrowsError(try unipc.setTimesteps(4), "\(shift)")
            XCTAssertThrowsError(try unipc.setOriginalTimesteps(4, shift: Double(shift)), "\(shift)")
            XCTAssertThrowsError(try dpm.setTimesteps(4), "\(shift)")
        }
    }

    func testTheLTX2GridRefusesAClipItCannotTime() throws {
        func grid(frames: Int = 9, rate: Float = 24) throws -> Int {
            try NFKMLXLTX2Pipeline.grid(frames: frames, width: 64, height: 64, frameRate: rate, video: .init(),
                                        audio: .init()).audioFrames
        }
        for rate in [0, -24, 1e-30, Float.nan, .infinity] {
            XCTAssertThrowsError(try grid(rate: rate), "\(rate)")
        }
        for frames in [Int.min, -1, 0] {
            XCTAssertThrowsError(try grid(frames: frames), "\(frames)")
        }
        XCTAssertGreaterThan(try grid(), 0)
        XCTAssertGreaterThan(try grid(rate: 0.5), try grid(), "a slow clip is a long one")
    }

    // MARK: Cancellation and progress

    func testACancelledRunStopsAtItsNextStepAndFreesTheBackend() {
        let steps = Record<Int>(), left = expectation(description: "the run leaves its loop")
        let observed = DispatchSemaphore(value: 0)
        let backend = NFKMLXGenerationBackend(identifier: "loop", inputKeys: [], parameterKeys: [], outputKeys: []) { _, _ in
            defer { left.fulfill() }
            observed.wait()
            for step in 0 ..< 1000 {
                steps.append(step)
                guard NFKMLXRunScope.continues(after: step + 1, of: 1000) else { break }
            }
            return NFKInferenceResult(outputs: [:])
        }
        let job = backend.submitInferenceJob(for: NFKInferenceRequest(inputs: [:]))
        job.progressHandler = { $0.cancel() }
        observed.signal()
        wait(for: [left], timeout: 10)
        XCTAssertEqual(job.status, .cancelled)
        XCTAssertNil(job.result)
        XCTAssertNil(job.error)
        XCTAssertEqual(steps.values, [0])
    }

    func testAStageIsNotLoadedForACancelledRun() throws {
        let staging = NFKMLXStagedModel(resident: false), loads = Record<Bool>()
        let stage = NFKMLXStage<Int> { loads.append(true); return 1 }
        let job = NFKInferenceJob()
        job.cancel()
        try NFKMLXRunScope.running(job) {
            XCTAssertThrowsError(try staging.use(stage) { $0 }) { XCTAssertTrue($0 is CancellationError) }
        }
        XCTAssertTrue(loads.values.isEmpty)
    }

    func testStepsInsidePartsReportOneRisingFraction() {
        let job = NFKInferenceJob(), reported = Record<Double>()
        job.progressHandler = { reported.append($0.progress) }
        NFKMLXRunScope.running(job) {
            for part in 0 ..< 2 {
                NFKMLXRunScope.part(part, of: 2) {
                    for step in 0 ..< 2 { XCTAssertTrue(NFKMLXRunScope.continues(after: step + 1, of: 2)) }
                }
            }
        }
        XCTAssertEqual(reported.values.count, 4)
        for (value, expected) in zip(reported.values, [0.2475, 0.495, 0.7425, 0.99]) {
            XCTAssertEqual(value, expected, accuracy: 1e-9)
        }
    }

    func testALoopOutsideARunNeverStops() {
        XCTAssertFalse(NFKMLXRunScope.isCancelled)
        XCTAssertNoThrow(try NFKMLXRunScope.verify())
        XCTAssertTrue(NFKMLXRunScope.continues(after: 1, of: 1))
    }

    // MARK: 3D models

    func testTheMeshSamplersStopAtTheStepThatIsCancelled() throws {
        try requireMLXRuntime()
        let noise = MLXArray.zeros([1, 2, 4])
        func calls(_ sample: (@escaping () -> Void) -> Void) -> Int {
            let job = NFKInferenceJob()
            job.progressHandler = { $0.cancel() }
            var count = 0
            NFKMLXRunScope.running(job) { sample { count += 1 } }
            XCTAssertEqual(job.status, .cancelled)
            return count
        }
        var triposg = NFKMLXTripoSGSampling()
        triposg.steps = 5
        triposg.guidance = 0
        XCTAssertEqual(calls { called in _ = triposg.sample(noise, velocity: { x, _ in called(); return x }) }, 1)
        var trellis = NFKMLXTrellisSampling()
        trellis.steps = 5
        trellis.guidanceInterval = 2 ... 3
        XCTAssertEqual(calls { called in _ = trellis.sample(noise, modulation: { $0 }) { x, _, _ in called(); return x } }, 1)
    }

    func testATrellisStageIsNotLoadedForACancelledRun() throws {
        let loads = Record<Bool>()
        let stage = NFKTrellisStage<Int>(keepsResident: true) { loads.append(true); return 1 }
        let job = NFKInferenceJob()
        job.cancel()
        try NFKMLXRunScope.running(job) {
            XCTAssertThrowsError(try stage.use { $0 }) { XCTAssertTrue($0 is CancellationError) }
        }
        XCTAssertTrue(loads.values.isEmpty)
        XCTAssertEqual(try stage.use { $0 }, 1, "the next run loads it")
    }

    func testASubmittedBodyRunsAsItsJobAndEndsItWithItsResultOrError() {
        let result = NFKMLXRunScope.submit {
            _ = NFKMLXRunScope.continues(after: 1, of: 2)
            return NFKInferenceResult(outputs: [NFKOutputText: "done"])
        }
        finish(result)
        XCTAssertEqual(result.result?.text, "done")
        let failure = NFKMLXRunScope.submit { throw NFKMLXError.noOutput }
        finish(failure)
        XCTAssertEqual(failure.status, .failed)

        let started = DispatchSemaphore(value: 0), cancelled = DispatchSemaphore(value: 0)
        let left = expectation(description: "the body leaves"), seen = Record<Bool>()
        let job = NFKMLXRunScope.submit {
            defer { left.fulfill() }
            started.signal()
            cancelled.wait()
            seen.append(NFKMLXRunScope.isCancelled)
            try NFKMLXRunScope.verify()
            return NFKInferenceResult(outputs: [:])
        }
        started.wait()
        job.cancel()
        cancelled.signal()
        wait(for: [left], timeout: 10)
        XCTAssertEqual(seen.values, [true])
        XCTAssertEqual(job.status, .cancelled)
        XCTAssertNil(job.result)
    }

    func testTheMeshStepCountsAreHeldToTheRange() {
        let keys: Set<String> = [NFKMLXTripoSGParameterKey.steps, NFKMLXMIDI3DParameterKey.steps,
                                 NFKMLXTrellisParameterKey.structureSteps, NFKMLXTrellisParameterKey.latentSteps]
        for key in keys {
            for value in [0, 1001, Int.max] {
                let request = NFKInferenceRequest(inputs: [:], parameters: [key: value])
                XCTAssertThrowsError(try NFKMLXRunLimits.verify(request, reading: keys), "\(key) = \(value)")
            }
            XCTAssertNoThrow(try NFKMLXRunLimits.verify(NFKInferenceRequest(inputs: [:], parameters: [key: 25]), reading: keys))
        }
    }

    // MARK: A video model

    private func wan() throws -> NFKMLXWanVideoGenerator {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_WAN22_T2V_A14B_TESTDEV"] else {
            throw XCTSkip("no tiny Wan release")
        }
        return try NFKMLXWanVideoGenerator.generator(directoryURL: URL(fileURLWithPath: path), residency: .resident)
    }

    private func clip(steps: Int, framesPerSecond: Double = 16) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: [NFKInputPrompt: "a cat"], parameters: [
            NFKParameterSteps: steps, NFKParameterFramesPerSecond: framesPerSecond, NFKParameterFrameCount: 9,
            NFKParameterWidth: 48, NFKParameterHeight: 32,
        ], outputModality: .video)
    }

    func testWanRefusesBadNumbersReportsEachStepAndStopsWhenCancelled() throws {
        let generator = try wan(), backend = generator.inferenceBackend()
        for request in [clip(steps: -1), clip(steps: 0), clip(steps: 1, framesPerSecond: 0)] {
            XCTAssertThrowsError(try backend.runInference(for: request))
        }
        let savedSteps = generator.steps
        generator.steps = -1
        XCTAssertThrowsError(try generator.video(forPrompt: "a cat", frames: 9, width: 48, height: 32), "set outside a request")
        generator.steps = savedSteps

        let reported = Record<Double>()
        let whole = try XCTUnwrap(backend.submitInferenceJob?(for: clip(steps: 5)))
        whole.progressHandler = { reported.append($0.progress) }
        finish(whole)
        let asset = try XCTUnwrap(whole.result?.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        try asset.fileURL.map(FileManager.default.removeItem(at:))
        // The handler is set after the run starts, so an early report can precede it.
        XCTAssertGreaterThanOrEqual(Set(reported.values).count, 4, "\(reported.values)")
        XCTAssertEqual(reported.values, reported.values.sorted())

        // Cancelled as its first step ends, the sampler throws at that step, before the decode.
        let job = NFKInferenceJob(), steps = Record<Double>()
        job.progressHandler = { job in
            steps.append(job.progress)
            job.cancel()
        }
        generator.steps = 50
        defer { generator.steps = savedSteps }
        try NFKMLXRunScope.running(job) {
            XCTAssertThrowsError(try generator.video(forPrompt: "a cat", frames: 9, width: 48, height: 32)) {
                XCTAssertTrue($0 is CancellationError, "\($0)")
            }
        }
        XCTAssertEqual(steps.values.count, 1)
    }
}
