//
//  NFKMLXError.swift
//  InferKitMLX
//
//  The package-wide error type. Every file in the package uses these cases, so it has its own.
//

import Foundation
import MLX

/// The errors InferKitMLX throws.
///
/// New cases are added as the package grows, so a `switch` over this type includes
/// `@unknown default`. Without it, a later release that adds a case stops the caller's code from
/// compiling.
///
/// - Since: InferKit 0.3.1
public enum NFKMLXError: Error {
    case notReady
    case noOutput
    case unsupportedInput
    /// A checkpoint left some of the model's parameters uncovered; loading it would silently keep them
    /// randomly initialized. See `NFKMLXWeights.apply(_:to:strict:)`.
    case weightsMismatch(String)
    /// A checkpoint could not be written. See `NFKMLXWeights.save(_:to:)`.
    case checkpointNotWritable(String)
    /// A checkpoint exists but could not be read, such as a file on a volume the process may not
    /// access. See `NFKMLXWeights.loadCheckpoint(url:)`. Introduced in InferKit 0.4.0.
    case checkpointNotReadable(String)
    /// A training run's loss stopped being finite, so its parameters are unrecoverable.
    /// See `NFKMLXTrainer.train(_:optimizer:steps:batch:loss:)`.
    case trainingDiverged(String)
    /// Training data does not have the shape the model needs. See `NFKMLXTrainingData`.
    case trainingDataMismatch(String)
    /// A layer selected for low-rank adaptation cannot be replaced. See `NFKMLXLoRA.apply(to:rank:alpha:dropout:where:)`.
    case loRANotApplicable(String)
    /// A training run was asked for over a model with no trainable parameter left.
    /// See `NFKMLXTrainer.train(_:optimizer:steps:batch:loss:)`.
    case nothingToTrain(String)
    /// A model was asked for a geometry it has no architecture for, such as a super-resolution scale
    /// the reference upsampler does not build.
    case unsupportedConfiguration(String)
    /// A checkpoint's bytes do not parse as the format its header claims. See `NFKMLXTorchFormat`.
    case malformedCheckpoint(String)
    /// MLX refused an operation of a run, such as an allocation past the device's largest buffer. The
    /// detail is MLX's own message. Introduced in InferKit 0.4.0.
    case runtimeFailure(String)
    /// MLX's Metal library is not where MLX looks for it, and MLX ends the process at its first evaluation
    /// without one. A weights load throws this first. See `NFKMLXGPU.metalLibraryURL`. Introduced in
    /// InferKit 0.4.0.
    case metalLibraryNotFound
}

extension NFKMLXError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .notReady: return "the MLX backend is not ready"
        case .noOutput: return "the MLX backend produced no output"
        case .unsupportedInput: return "the request does not carry an input this MLX backend supports"
        case .weightsMismatch(let detail): return detail
        case .checkpointNotWritable(let detail): return detail
        case .checkpointNotReadable(let detail): return detail
        case .trainingDiverged(let detail): return detail
        case .trainingDataMismatch(let detail): return detail
        case .loRANotApplicable(let detail): return detail
        case .nothingToTrain(let detail): return detail
        case .unsupportedConfiguration(let detail): return detail
        case .malformedCheckpoint(let detail): return detail
        case .runtimeFailure(let detail): return "MLX failed: \(detail)"
        case .metalLibraryNotFound:
            return "MLX's Metal library was not found, and MLX ends the process without it. Add "
                + "mlx-swift_Cmlx.bundle to the target's Copy Bundle Resources, or put it beside a command-line "
                + "executable. NFKMLXGPU.metalLibraryURL reports the library MLX will load."
        }
    }
}

/// MLX's errors as thrown errors for the work run on the calling thread.
///
/// @discussion mlx-swift ends the process on an MLX error unless a handler is installed. Inside
/// ``run(_:)`` the error is recorded instead, and the run throws it as ``NFKMLXError/runtimeFailure(_:)``.
/// The arrays a failed evaluation leaves hold no values, and a read of one answers zero, so a loop that
/// evaluates step after step reads ``hasFailed`` and stops at the first failure. Scopes nest; the
/// innermost records the error.
enum NFKMLXErrorScope {
    @TaskLocal private static var errors: ErrorBox?

    /// Runs `body`, throwing the first MLX error it raised in place of whatever `body` returned or threw.
    static func run<T>(_ body: () throws -> T) throws -> T {
        try withError { box in
            let value: T
            do {
                value = try $errors.withValue(box) { try body() }
            } catch {
                throw translated(box) ?? error
            }
            if let failure = translated(box) { throw failure }
            return value
        }
    }

    /// Whether an MLX error has been raised in the innermost scope.
    static var hasFailed: Bool { errors?.firstError != nil }

    /// The innermost scope's first MLX error, or nil.
    static var failure: NFKMLXError? { errors.flatMap(translated) }

    private static func translated(_ box: ErrorBox) -> NFKMLXError? {
        switch box.firstError {
        case .none: return nil
        case .some(MLXError.caught(let message)): return .runtimeFailure(message)
        case .some(let other): return .runtimeFailure(other.localizedDescription)
        }
    }
}
