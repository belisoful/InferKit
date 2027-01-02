//
//  NFKMLXVideoSRTraining.swift
//  InferKitMLX
//
//  Training BasicVSR on a consumer's own clips.
//
//  The reference is open-mmlab/mmagic at 0a560bb (`configs/basicvsr/basicvsr_2xb4_reds4.py`): the Charbonnier loss over
//  every frame of a 15-frame clip, Adam at 2e-4 with the flow network at an eighth of it, and a cosine to 1e-7. The flow
//  network stays frozen for the first 5,000 of its 300,000 updates, because the propagation branches start untrained.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// Which parameters a BasicVSR fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXVideoSRTrainable)
public enum NFKMLXVideoSRTrainable: Int, Sendable {
    /// Everything but the flow network, as the reference's first updates train.
    case propagation
    /// Every parameter, with the flow network at an eighth of the rate.
    case everything
}

extension NFKMLXVideoSR {

    /// The rate the reference trains at. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 2e-4

    /// How many frames of a clip the reference trains on at once. Introduced in InferKit 0.4.0.
    public static let referenceFrames = 15

    /// Builds the BasicVSR network itself, ready to fine-tune.
    ///
    /// - Parameters:
    ///   - weightsURL: the release, or a file `NFKMLXWeights.save` wrote. Nil leaves the network untrained.
    ///   - configuration: the network's geometry.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, configuration: NFKMLXVideoSRConfiguration = .base) throws -> NFKMLXVideoSRNet {
        let net = NFKMLXVideoSRNet(configuration)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        return net
    }

    /// Cuts one training pair from consecutive frames of a clip: the same patch of every frame, and the small patches the
    /// network enlarges into them.
    ///
    /// - Parameters:
    ///   - frames: the full-size frames, all of one size.
    ///   - smallFrames: each frame at a quarter of its size, for a degradation of the consumer's own. Nil reduces `frames`
    ///     with the antialiased bicubic the release trained on.
    ///   - patchSize: the side of the small patch. The reference reads 64.
    ///   - seed: draws the place of the patch and one of its eight flips and quarter turns. Nil cuts the middle and
    ///     leaves it as it is.
    /// - Returns: `[T, patchSize, patchSize, 3]` and `[T, 4 · patchSize, 4 · patchSize, 3]`, in `0...1`.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(frames: [CGImage], smallFrames: [CGImage]? = nil, patchSize: Int = 64,
                                       seed: UInt64? = nil) throws -> (small: MLXArray, large: MLXArray) {
        guard let first = frames.first, frames.allSatisfy({ $0.width == first.width && $0.height == first.height }) else {
            throw NFKMLXError.trainingDataMismatch("a training clip needs frames of one size")
        }
        guard smallFrames.map({ $0.count == frames.count }) ?? true else {
            throw NFKMLXError.trainingDataMismatch("the clip has \(frames.count) frames and its small copy "
                                                  + "\(smallFrames?.count ?? 0)")
        }
        // One seed cuts frames of one size at one place.
        let pairs = try frames.indices.map { index in
            try NFKMLXSuperResolutionData.trainingExample(image: frames[index], small: smallFrames?[index], scale: 4,
                                                          patchSize: patchSize, seed: seed)
        }
        return (stacked(pairs.map(\.small)), stacked(pairs.map(\.large)))
    }

    /// mmagic's `CharbonnierLoss`.
    static func loss(_ enlarged: MLXArray, _ large: MLXArray) -> MLXArray {
        sqrt((enlarged - large).square() + 1e-12).mean()
    }

    /// What of the reference's rate a parameter trains at.
    static func rateScale(_ key: String) -> Float {
        key.hasPrefix("spynet.") ? 0.125 : 1
    }

    /// Freezes all of `net` but what `trainable` names. The flow network's normalization constants stay as they are.
    static func freeze(_ net: NFKMLXVideoSRNet, _ trainable: NFKMLXVideoSRTrainable) throws {
        net.unfreeze()
        if trainable == .propagation {
            net.spynet.freeze()
        } else {
            try net.spynet.freeze(recursive: false, keys: ["mean", "std"], strict: true)
        }
    }

    /// Fine-tunes the network on pairs of small and full-size clips, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:configuration:)`` to build, this to train, and
    /// `NFKMLXWeights.save` to write a file ``clipBackend(weightsURL:)`` loads.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(weightsURL:configuration:)``. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``trainingExample(frames:smallFrames:patchSize:seed:)``: small clips
    ///     `[N, T, H, W, 3]` in `0...1`, and the originals. The reference reads four clips of 15 frames on each of two
    ///     GPUs. An error it throws ends the run.
    ///   - trainable: ``NFKMLXVideoSRTrainable/everything`` suits the release. An untrained network starts with
    ///     ``NFKMLXVideoSRTrainable/propagation`` over trained flow weights, as the reference's does.
    ///   - optimizer: nil uses the reference's Adam.
    ///   - learningRate: the flow network trains at an eighth of it.
    ///   - recomputes: recomputes each flow, propagation, and reconstruction in the backward pass, for less memory and
    ///     more time. Memory grows with the frames either way.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - learningRateSchedule: nil runs the reference's cosine over `steps` with the reference's optimizer.
    ///   - steps: how many updates to train for.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: seeds the run's random draws. Nil draws them from MLX's global random state.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXVideoSRNet, examples: @escaping (Int) throws -> (small: MLXArray, large: MLXArray),
        trainable: NFKMLXVideoSRTrainable = .everything, optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate, recomputes: Bool = true, steps: Int, clipGradientNorm: Float? = nil,
        accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        func read(_ step: Int) throws -> [MLXArray] {
            let batch = try examples(step)
            let (small, large) = (batch.small, batch.large)
            guard small.ndim == 5, small.size > 0, small.dim(4) == 3,
                  large.shape == [small.dim(0), small.dim(1), small.dim(2) * 4, small.dim(3) * 4, 3] else {
                throw NFKMLXError.trainingDataMismatch("the network trains on small clips [N, T, H, W, 3] and the same clips "
                                                      + "×4; got \(small.shape) and \(large.shape)")
            }
            return [small, large]
        }
        let first = try read(0)
        return try NFKMLXFineTune.run(
            net,
            freezing: { try freeze(net, trainable) },
            optimizer: optimizer,
            reference: {
                NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, betas: (0.9, 0.99), over: net) { key in
                    (rateScale: rateScale(key), weightDecay: 0)
                }
            },
            referenceSchedule: { .cosine(steps: steps, endScale: 1e-7 / referenceLearningRate) },
            steps: steps,
            arrays: { step in step == 0 ? first : try read(step) },
            loss: { net, arrays in loss(net.upscaleForTraining(arrays[0], recomputing: recomputes), arrays[1]) },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: observer)
    }

    /// Fine-tunes the network on clips and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXVideoSR clipBackendWithWeightsURL:error:]` loads the result. The run holds every clip's
    /// frames decoded, so it suits clips of a few seconds. Blocking; call it off the main and render threads. Introduced
    /// in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: the release, or a file an earlier run wrote.
    ///   - clips: the full-size clips, each at least `framesPerExample` frames long.
    ///   - smallClips: each clip at a quarter of its size, frame for frame. Nil reduces the clips.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:clips:smallClips:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, clips: [NFKVideoAsset], smallClips: [NFKVideoAsset]?,
                                options: NFKMLXVideoSRFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        guard !clips.isEmpty, smallClips.map({ $0.count == clips.count }) ?? true else {
            throw NFKMLXError.trainingDataMismatch("the run needs clips, and one small clip for each when it takes any")
        }
        let length = max(options.framesPerExample, 1)
        func frames(_ clip: NFKVideoAsset) throws -> [CGImage] {
            guard let url = clip.fileURL else {
                throw NFKMLXError.unsupportedInput
            }
            let frames = try NFKMLXVideoFile.read(url, frameLimit: options.frameLimit).frames
            guard frames.count >= length else {
                throw NFKMLXError.trainingDataMismatch("\(url.lastPathComponent) holds \(frames.count) frames; an example "
                                                      + "reads \(length)")
            }
            return frames
        }
        let large = try clips.map(frames), small = try smallClips?.map(frames)
        for (index, copy) in (small ?? []).enumerated() where copy.count != large[index].count {
            throw NFKMLXError.trainingDataMismatch("clip \(index) has \(large[index].count) frames and its small copy \(copy.count)")
        }
        let net = try network(weightsURL: weightsURL)
        let size = max(options.batchSize, 1), seed = options.seed
        let sampler = NFKMLXBatchSampler(count: large.count, batchSize: size, seed: seed)
        let losses = try fineTune(net, examples: { step in
            let pairs = try sampler.indices(forStep: step).enumerated().map { slot, index in
                let draw = seed &+ UInt64(step * size + slot)
                var generator = NFKMLXSplitMix64(seed: draw)
                let start = Int.random(in: 0 ... (large[index].count - length), using: &generator)
                return try trainingExample(frames: Array(large[index][start ..< start + length]),
                                           smallFrames: small.map { Array($0[index][start ..< start + length]) },
                                           patchSize: options.patchSize, seed: generator.next())
            }
            return (stacked(pairs.map(\.small)), stacked(pairs.map(\.large)))
        }, trainable: options.trainable, learningRate: options.learningRate, steps: options.steps,
           accumulationSteps: options.accumulationSteps, seed: seed)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

extension NFKMLXVideoSRNet {

    /// Enlarges a batch of clips `[N, T, H, W, 3]`, one clip at a time.
    func upscaleForTraining(_ clips: MLXArray, recomputing: Bool) -> MLXArray {
        stacked((0 ..< clips.dim(0)).map { clip in
            let frames = (0 ..< clips.dim(1)).map { clips[clip, $0] }
            return stacked(upscaleSequence(frames, evaluatingFlows: false, recomputing: recomputing))
        })
    }
}

/// The settings of a BasicVSR fine-tune from Objective-C.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXVideoSRFineTuneOptions)
public final class NFKMLXVideoSRFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 100
    /// How many clips each step reads.
    @objc public var batchSize = 1
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// Which parameters move.
    @objc public var trainable = NFKMLXVideoSRTrainable.everything
    /// Adam's rate. The flow network trains at an eighth of it.
    @objc public var learningRate: Float = NFKMLXVideoSR.referenceLearningRate
    /// How many consecutive frames an example holds.
    @objc public var framesPerExample = NFKMLXVideoSR.referenceFrames
    /// The side of the small patch.
    @objc public var patchSize = 64
    /// The longest clip the run reads, in frames. A longer one is refused.
    @objc public var frameLimit = 300
    /// Seeds the order of the clips, the frames, and the patches.
    @objc public var seed: UInt64 = 0
}
