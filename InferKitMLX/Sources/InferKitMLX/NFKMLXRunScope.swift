//
//  NFKMLXRunScope.swift
//  InferKitMLX
//
//  What every generation run shares: the job it runs for, which its denoising loop reads to stop and to
//  report each step, and the range of each number a request may give it.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit

/// The job the current run belongs to, as its denoising loops and its stages read it.
///
/// @discussion ``NFKMLXGenerationBackend`` runs each request inside ``running(_:_:)``, as ``NFKMLXGenerationJob`` runs
/// a text generation, and the 3D backends through ``submit(_:)``. A loop calls
/// ``continues(after:of:)`` once it has evaluated a step and stops where that answers false, and
/// ``NFKMLXStagedModel`` checks before a stage loads and after its body returns, so a cancelled run ends at
/// its next step or stage. A step under way is one evaluation and runs to its end. A generator called
/// outside a backend has no job, and never stops early.
enum NFKMLXRunScope {
    private final class Run: @unchecked Sendable {
        let job: NFKInferenceJob
        init(_ job: NFKInferenceJob) { self.job = job }
    }

    @TaskLocal private static var current: Run?
    @TaskLocal private static var share = (start: 0.0, length: 1.0)

    /// Runs `body` as the work of `job`.
    static func running<T>(_ job: NFKInferenceJob, _ body: () throws -> T) rethrows -> T {
        try $current.withValue(Run(job), operation: body)
    }

    /// Starts `body` on a background task and answers its job, which finishes with the body's result or error.
    /// A job cancelled before the task starts does not run it. An MLX error `body` raises fails the job as
    /// ``NFKMLXError/runtimeFailure(_:)`` (``NFKMLXErrorScope``) and leaves the process running.
    static func submit(_ body: @escaping @Sendable () throws -> NFKInferenceResult) -> NFKInferenceJob {
        let job = NFKInferenceJob()
        Task.detached(priority: .userInitiated) {
            do {
                job.finish(with: try running(job) {
                    try verify()
                    return try NFKMLXErrorScope.run(body)
                })
            } catch {
                job.finish(withError: error as NSError)
            }
        }
        return job
    }

    /// Runs `body` as part `index` of `count` equal parts of the current run, whose steps
    /// ``continues(after:of:)`` then reports within that part.
    static func part<T>(_ index: Int, of count: Int, _ body: () throws -> T) rethrows -> T {
        let length = share.length / Double(max(count, 1))
        return try $share.withValue((share.start + length * Double(index), length), operation: body)
    }

    /// Whether the current run's job was cancelled.
    static var isCancelled: Bool { current?.job.status == .cancelled }

    /// Whether the run ends before its reply does: an MLX evaluation failed (``NFKMLXErrorScope/hasFailed``) or its
    /// job was cancelled. A conversation such a run wrote into is dropped.
    static var wasInterrupted: Bool { NFKMLXErrorScope.hasFailed || isCancelled }

    /// Throws `CancellationError` once the current run's job was cancelled. The job is already in its final
    /// state, so the error reaches no caller.
    static func verify() throws {
        if isCancelled { throw CancellationError() }
    }

    /// Reports `done` of `total` steps to the current run's job, and answers whether the loop takes another.
    /// The last hundredth is left for the decode.
    static func continues(after done: Int, of total: Int) -> Bool {
        guard let job = current?.job else { return true }
        let fraction = min(Double(done) / Double(max(total, 1)), 1)
        job.reportProgress(0.99 * min(share.start + share.length * fraction, 1))
        return job.status != .cancelled
    }

    /// The token callback of a decode that reports no text: it counts each token of `limit` toward the run's
    /// progress, and answers false once the run's job is cancelled.
    static func tokenCounter(of limit: Int) -> (Int) -> Bool {
        var produced = 0
        return { _ in
            produced += 1
            return continues(after: produced, of: limit)
        }
    }

    /// ``continues(after:of:)`` for a loop that throws: a cancelled run ends with `CancellationError`.
    static func finished(_ done: Int, of total: Int) throws {
        guard continues(after: done, of: total) else { throw CancellationError() }
    }
}

/// The numbers a generation run can take.
///
/// @discussion A value outside these ranges traps in a schedule or a clip's timing, which ends the process,
/// so it is refused before the run starts. A generator refuses sizes and counts its own geometry excludes.
enum NFKMLXRunLimits {
    /// The most denoising steps: the length of the training schedules the samplers draw from.
    static let steps = 1.0 ... 1000.0
    static let framesPerSecond = 1.0 ... 1000.0
    static let frames = 1.0 ... 100_000.0
    static let side = 1.0 ... 16_384.0

    private static let count = 0.0 ... 100_000.0

    private static let ranges: [String: ClosedRange<Double>] = [
        NFKParameterSteps: steps,
        NFKMLXGenerationParameterKey.keyframeSteps: steps,
        NFKMLXTripoSGParameterKey.steps: steps,
        NFKMLXMIDI3DParameterKey.steps: steps,
        NFKMLXTrellisParameterKey.structureSteps: steps,
        NFKMLXTrellisParameterKey.latentSteps: steps,
        NFKParameterFramesPerSecond: framesPerSecond,
        NFKParameterFrameCount: frames,
        NFKParameterWidth: side,
        NFKParameterHeight: side,
        NFKParameterDurationSeconds: 0 ... 86_400,
        NFKMLXGenerationParameterKey.flowShift: 0.01 ... 1000,
        NFKMLXGenerationParameterKey.autoregressiveStep: count,
        NFKMLXGenerationParameterKey.causalBlockSize: frames,
        NFKMLXGenerationParameterKey.baseFrameCount: frames,
        NFKMLXGenerationParameterKey.overlapFrameCount: count,
        NFKMLXGenerationParameterKey.prefixNoiseCondition: 0 ... 1000,
        NFKMLXGenerationParameterKey.segmentLength: frames,
        NFKMLXGenerationParameterKey.carriedFrames: count,
        NFKMLXGenerationParameterKey.segmentCount: frames,
    ]

    /// Refuses a number among `keys` that is not finite or lies outside its range. A parameter the backend
    /// does not read is left alone.
    ///
    /// - Throws: `kNFKError_InferenceUnsupported`, naming the parameter and its range.
    static func verify(_ request: NFKInferenceRequest, reading keys: Set<String>) throws {
        for key in keys.sorted() {
            guard let value = request.parameter(forKey: key) as? NSNumber else { continue }
            try verify(value.doubleValue, in: ranges[key], named: key)
        }
    }

    /// Refuses a generator's own settings, which a caller sets outside a request.
    static func verify(steps: Int, framesPerSecond: Double? = nil) throws {
        try verify(Double(steps), in: self.steps, named: NFKParameterSteps)
        if let framesPerSecond {
            try verify(framesPerSecond, in: self.framesPerSecond, named: NFKParameterFramesPerSecond)
        }
    }

    /// Refuses a noise schedule no sampler can step through: an empty one, or one holding a value that is not
    /// finite, which a flow shift out of its range leaves.
    static func verify<Value: BinaryFloatingPoint>(schedule sigmas: [Value]) throws {
        guard !sigmas.isEmpty else {
            throw refusal("a noise schedule holds at least one level")
        }
        guard sigmas.allSatisfy(\.isFinite) else {
            throw refusal("a noise schedule holds finite levels; check the flow shift and the ramp")
        }
    }

    private static func verify(_ value: Double, in range: ClosedRange<Double>?, named name: String) throws {
        guard value.isFinite else {
            throw refusal("\(name) takes a finite number, not \(value)")
        }
        if let range, !range.contains(value) {
            throw refusal("\(name) takes \(text(range.lowerBound)) to \(text(range.upperBound)), not \(text(value))")
        }
    }

    private static func text(_ value: Double) -> String { String(format: "%.10g", value) }

    private static func refusal(_ description: String) -> NSError {
        NSError(domain: NFKInferenceErrorDomain, code: NFKInferenceError.error_InferenceUnsupported.rawValue,
                userInfo: [NSLocalizedDescriptionKey: description])
    }
}
