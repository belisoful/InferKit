//
//  NFKMLXChronosTraining.swift
//  InferKitMLX
//
//  Fine-tuning Chronos-Bolt on a consumer's own series: the loss of the release's own model class
//  (`ChronosBoltModelForForecasting`, chronos-forecasting 21338bb) and the settings its authors fine-tune with in AutoGluon
//  (`timeseries/models/chronos` at 077daa6).
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// Which parameters a Chronos fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXChronosTrainable)
public enum NFKMLXChronosTrainable: Int, Sendable {
    /// The block that turns the decoder's one vector into the forecast.
    case head
    /// Every parameter, as the reference trains.
    case everything
}

/// The objective Chronos-Bolt trains against.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXChronosObjective {

    /// Twice the pinball loss at each step, averaged over the quantile levels, summed over the steps, and averaged over the
    /// series. The reference's own comments name the first two axes the other way round; this follows what it computes.
    ///
    /// - Parameters:
    ///   - forecast: `[N, levels, P]`, in the scale each context was normalized to.
    ///   - target: `[N, H]` in the same scale, `H` at most `P`. A NaN scores nothing, so a short target or
    ///     a missing value weighs less.
    ///   - quantiles: the levels.
    public static func loss(forecast: MLXArray, target: MLXArray, quantiles: [Float]) -> MLXArray {
        let forecast = forecast.asType(.float32)
        let known = logicalNot(isNaN(target))
        let filled = MLX.where(known, target, MLXArray(Float(0))).expandedDimensions(axis: 1)
        let predicted = forecast[0..., 0..., 0 ..< target.dim(1)]
        let levels = MLXArray(quantiles).reshaped([1, quantiles.count, 1])
        let weight = (filled .<= predicted).asType(.float32) - levels
        let error = 2 * abs((filled - predicted) * weight) * known.asType(.float32).expandedDimensions(axis: 1)
        return error.mean(axis: 1).sum(axis: 1).mean()
    }
}

extension NFKMLXChronos {

    /// Builds the network itself, ready to fine-tune.
    ///
    /// - Parameter weightsURL: a release's `model.safetensors`, or a file `NFKMLXWeights.save` wrote. Nil leaves the network
    ///   untrained.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?) throws -> NFKMLXChronosNet {
        let net = makeNet()
        if let weightsURL {
            try net.loadWeights(from: weightsURL)
        }
        return net
    }

    /// Cuts one training window from a series: a context, and the values that follow it.
    ///
    /// With a seed the cut falls anywhere that leaves a value before it and `horizon` after it, as the reference samples its
    /// windows. Without one the window ends with the series.
    ///
    /// - Parameters:
    ///   - series: the values in order. A NaN is a missing one.
    ///   - horizon: how many values to score, at most the network's 64.
    ///   - contextLength: the longest context, which the network limits to 2,048 values.
    ///   - seed: draws the cut.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingWindow(_ series: [Float], horizon: Int = 64, contextLength: Int = 2048,
                                      seed: UInt64? = nil) throws -> (context: [Float], target: [Float]) {
        guard horizon > 0, contextLength > 0, series.count > horizon else {
            throw NFKMLXError.trainingDataMismatch("a series of \(series.count) values holds no window of one value and \(horizon) after it")
        }
        var cut = series.count - horizon
        if let seed {
            var generator = NFKMLXSplitMix64(seed: seed)
            cut = Int.random(in: 1 ... cut, using: &generator)
        }
        return (Array(series[max(cut - contextLength, 0) ..< cut]), Array(series[cut ..< cut + horizon]))
    }

    /// Fine-tunes the network on windows of series, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:)`` to build, this to train, and `NFKMLXWeights.save` to write a
    /// file `chronosWithWeightsURL:error:` loads.
    ///
    /// The reference trains with the release's dropout of 0.1. The network carries none until
    /// ``NFKMLXChronosNet/dropout`` is set.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - windows: one batch per step, from ``trainingWindow(_:horizon:contextLength:seed:)``. Contexts and targets may differ
    ///     in length within a batch. The reference draws 32. An error it throws ends the run.
    ///   - trainable: ``NFKMLXChronosTrainable/everything`` is the reference's.
    ///   - optimizer: nil uses torch's AdamW at `learningRate` with no weight decay, and a rate that falls linearly to zero.
    ///   - learningRate: the reference's rate.
    ///   - steps: the reference runs 1,000.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference bounds it at 1.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil uses the reference's, over the reference's optimizer.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXChronosNet, windows: @escaping (Int) throws -> [(context: [Float], target: [Float])],
        trainable: NFKMLXChronosTrainable = .everything, optimizer: Optimizer? = nil, learningRate: Float = 1e-5, steps: Int,
        clipGradientNorm: Float? = 1, accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        func batch(_ index: Int) throws -> [MLXArray] {
            let windows = try windows(index)
            guard !windows.isEmpty else {
                throw NFKMLXError.trainingDataMismatch("a step needs at least one window")
            }
            for window in windows {
                guard window.context.contains(where: \.isFinite), (1 ... net.config.predictionLength).contains(window.target.count) else {
                    throw NFKMLXError.trainingDataMismatch("a window needs a known value before the cut and 1 to "
                                                          + "\(net.config.predictionLength) after it; got \(window.target.count)")
                }
            }
            return [padded(windows.map(\.context), front: true), padded(windows.map(\.target), front: false)]
        }
        var latest = try batch(0)
        // The trainer's batches cannot throw, so a bad one ends the run and is reported after it.
        var failure: Error?
        let losses = try NFKMLXFineTune.run(
            net,
            freezing: {
                net.unfreeze()
                if trainable == .head {
                    net.freeze()
                    net.outputPatch.unfreeze()
                }
            },
            optimizer: optimizer,
            reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: 0) },
            referenceSchedule: { .linearWithWarmup(steps: steps, warmupSteps: 0) },
            steps: steps,
            arrays: { index in
                if index > 0, failure == nil {
                    do {
                        latest = try batch(index)
                    } catch {
                        failure = error
                    }
                }
                return latest
            },
            loss: { net, arrays in
                let (forecast, loc, scale) = net.normalizedForecast(arrays[0])
                return NFKMLXChronosObjective.loss(forecast: forecast, target: (arrays[1] - loc) / scale,
                                                   quantiles: net.config.quantiles)
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
            observer: { step in failure == nil && (observer?(step) ?? true) })
        if let failure {
            throw failure
        }
        return losses
    }

    /// Series of different lengths as `[N, longest]`, a NaN standing where one has no value.
    static func padded(_ series: [[Float]], front: Bool) -> MLXArray {
        let length = series.map(\.count).max() ?? 0
        var values = [Float]()
        values.reserveCapacity(series.count * length)
        for one in series {
            let gap = [Float](repeating: .nan, count: length - one.count)
            values += front ? gap + one : one + gap
        }
        return MLXArray(values, [series.count, length])
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXChronos chronosWithWeightsURL:error:]` and `backendWithWeightsURL:error:` load the result.
    /// Blocking; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: a release, or a file an earlier run wrote.
    ///   - series: the series to learn, each longer than the options' horizon. A NaN is a missing value.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:series:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, series: [[NSNumber]], options: NFKMLXChronosFineTuneOptions,
                                outputURL: URL) throws -> [NSNumber] {
        guard !series.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("the run needs a series")
        }
        let values = series.map { $0.map(\.floatValue) }
        let net = try network(weightsURL: weightsURL)
        net.dropout = NFKMLXSeq2SeqDropout(dropout: options.dropout, attentionDropout: options.dropout,
                                           activationDropout: options.dropout)
        let size = max(options.batchSize, 1), seed = options.seed, horizon = options.horizon
        let sampler = NFKMLXBatchSampler(count: values.count, batchSize: size, seed: seed)
        let losses = try fineTune(
            net, windows: { step in
                try sampler.indices(forStep: step).enumerated().map { slot, index in
                    try trainingWindow(values[index], horizon: horizon, contextLength: options.contextLength,
                                       seed: seed &+ UInt64(step * size + slot))
                }
            },
            trainable: options.trainable, learningRate: options.learningRate, steps: options.steps)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

// MARK: - Objective-C

/// The settings of a Chronos fine-tune from Objective-C. The defaults are the reference's, except for the steps.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXChronosFineTuneOptions)
public final class NFKMLXChronosFineTuneOptions: NSObject {
    /// How many updates. The reference runs 1,000.
    @objc public var steps = 100
    /// How many windows each step reads.
    @objc public var batchSize = 32
    /// How many values after the cut each window scores, 1 to 64.
    @objc public var horizon = 64
    /// The longest context.
    @objc public var contextLength = 2048
    /// AdamW's rate, which falls linearly to zero over the run.
    @objc public var learningRate: Float = 1e-5
    /// The dropout while the run trains.
    @objc public var dropout: Float = 0.1
    /// Which parameters move.
    @objc public var trainable = NFKMLXChronosTrainable.everything
    /// Seeds the order of the series and where each window is cut.
    @objc public var seed: UInt64 = 0
}
