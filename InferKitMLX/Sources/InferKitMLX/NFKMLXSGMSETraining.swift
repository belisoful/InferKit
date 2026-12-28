//
//  NFKMLXSGMSETraining.swift
//  InferKitMLX
//
//  Fine-tuning SGMSE+ and StoRM on recordings made in pairs. The objectives are the authors' own `_step` (sp-uhh/sgmse
//  1961cf4 and sp-uhh/storm 257e963, `sgmse/model.py`), measured by `run_reference.py sgmse_loss` and `storm_loss`.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// The objective SGMSE+ and StoRM share: a clean spectrogram walked toward a center to a random time, and the network asked
/// for the noise the walk added. Spectrograms are compressed and hold their real and imaginary parts last, `[B, F, T, 2]`.
enum NFKSGMSEObjective {

    /// `exp(-θt)`, the share of the clean spectrogram left at each clip's time.
    static func decay(_ t: MLXArray, _ config: NFKMLXSGMSEConfiguration) -> MLXArray {
        exp(-config.theta * t)
    }

    /// The noise level at each clip's time, ``NFKMLXOUVEScheduler/std(_:)`` for a batch of times.
    static func std(_ t: MLXArray, _ config: NFKMLXSGMSEConfiguration) -> MLXArray {
        let theta = config.theta, logSigma = config.logSigma
        let growth = exp(2 * (theta + logSigma) * t) - 1
        let variance = config.sigmaMin * config.sigmaMin * exp(-2 * theta * t) * growth * logSigma / (theta + logSigma)
        return sqrt(variance)
    }

    /// Half the squared error of the score, summed over the batch.
    static func score(_ net: NFKMLXNCSNppNet, clean: MLXArray, center: MLXArray, conditioning: [MLXArray], t: MLXArray,
                      noise: MLXArray) -> MLXArray {
        let share = decay(t, net.config).reshaped([-1, 1, 1, 1]), level = std(t, net.config).reshaped([-1, 1, 1, 1])
        let state = share * clean + (1 - share) * center + level * noise
        let score = -net(concatenated([state] + conditioning, axis: -1), sigmas: t)
        return 0.5 * square(score * level + noise).sum()
    }

    /// SGMSE+'s loss: the score's error, averaged over the clips.
    static func sgmse(_ net: NFKMLXNCSNppNet, _ arrays: [MLXArray]) -> MLXArray {
        let (clean, noisy) = (arrays[0], arrays[1])
        return score(net, clean: clean, center: noisy, conditioning: [noisy], t: arrays[2], noise: arrays[3]) / Float(clean.dim(0))
    }

    /// StoRM's two terms, each summed over the batch. The score starts from the predictor's answer, so its error reaches the
    /// predictor too.
    static func storm(_ net: NFKMLXStoRMNet, _ arrays: [MLXArray]) -> (predictor: MLXArray, score: MLXArray) {
        let (clean, noisy) = (arrays[0], arrays[1])
        let predicted = net.denoise(noisy)
        let conditioning: [MLXArray]
        switch net.config.condition {
        case .noisy: conditioning = [noisy]
        case .postDenoiser: conditioning = [predicted]
        case .both: conditioning = [noisy, predicted]
        }
        return (0.5 * square(predicted - clean).sum(),
                score(net.score, clean: clean, center: predicted, conditioning: conditioning, t: arrays[2], noise: arrays[3]))
    }
}

/// What the two recipes share: the examples, the draws, the starting weights, and the run.
enum NFKSGMSERecipe {

    /// A stretch of one pair, as the reference's data set cuts it: `frames` spectrogram frames at a random start, a shorter clip
    /// padded with silence on both sides, both scaled by the noisy clip's peak.
    ///
    /// - Parameter scalesByWholeClip: StoRM reads the peak of the whole recording; SGMSE+ reads the stretch's.
    static func example(noisy: [Float], clean: [Float], frames: Int, scalesByWholeClip: Bool, config: NFKMLXSGMSEConfiguration,
                        start: (Int) -> Int) throws -> (noisy: [Float], clean: [Float]) {
        let count = min(noisy.count, clean.count), wanted = (frames - 1) * config.hopSize
        guard count > 0, wanted > 0 else {
            throw NFKMLXError.trainingDataMismatch("a pair needs a noisy clip and the same take clean, and an example two frames or more")
        }
        let first = count > wanted ? start(count - wanted) : 0
        func cut(_ samples: [Float]) -> [Float] {
            if count > wanted {
                return Array(samples[first ..< first + wanted])
            }
            let before = (wanted - count) / 2
            return [Float](repeating: 0, count: before) + samples[0 ..< count]
                + [Float](repeating: 0, count: wanted - count - before)
        }
        let stretch = cut(noisy)
        let peak = max((scalesByWholeClip ? Array(noisy[0 ..< count]) : stretch).reduce(0) { max($0, abs($1)) }, 1e-8)
        return (stretch.map { $0 / peak }, cut(clean).map { $0 / peak })
    }

    static func example(noisy: [Float], clean: [Float], frames: Int, scalesByWholeClip: Bool, config: NFKMLXSGMSEConfiguration,
                        seed: UInt64) throws -> (noisy: [Float], clean: [Float]) {
        var generator = NFKMLXSplitMix64(seed: seed)
        return try example(noisy: noisy, clean: clean, frames: frames, scalesByWholeClip: scalesByWholeClip, config: config) {
            Int.random(in: 0 ..< $0, using: &generator)
        }
    }

    /// The compressed spectrograms of clips of one length, `[B, F, T, 2]`, through the transform the backends run.
    static func spectrograms(_ clips: [[Float]], config: NFKMLXSGMSEConfiguration) -> MLXArray {
        let signals = MLXArray(clips.flatMap { $0 }, [clips.count, clips[0].count])
        let (real, imaginary) = config.stft.transformComplex(signals)
        let (re, im) = NFKSGMSESpec.forward(re: real, im: imaginary, factor: config.specFactor, exponent: config.specAbsExponent)
        return stacked([re, im], axis: -1)
    }

    /// The arrays the loss reads for a batch: the clean and noisy spectrograms, each clip's time, and the noise. A time is
    /// uniform over `[tEps, 1]`, and each part of a noise value has variance one half.
    static func arrays(for batch: [(noisy: [Float], clean: [Float])], config: NFKMLXSGMSEConfiguration, seed: UInt64) throws
        -> [MLXArray] {
        let count = batch.first?.noisy.count ?? 0
        guard count > 0, batch.allSatisfy({ $0.noisy.count == count && $0.clean.count == count }) else {
            throw NFKMLXError.trainingDataMismatch("a batch needs noisy and clean clips of one length")
        }
        let halvings = 1 << (config.channelMultipliers.count - 1), frames = count / config.hopSize + 1
        guard frames % halvings == 0 else {
            throw NFKMLXError.trainingDataMismatch("a clip of \(count) samples makes \(frames) frames, and the network halves them "
                                                  + "\(config.channelMultipliers.count - 1) times; cut examples to a multiple of \(halvings)")
        }
        let (times, noises) = MLXRandom.split(key: MLXRandom.key(seed))
        let clean = spectrograms(batch.map(\.clean), config: config), noisy = spectrograms(batch.map(\.noisy), config: config)
        return [clean, noisy, MLXRandom.uniform(low: config.tEps, high: Float(1), [batch.count], key: times),
                MLXRandom.normal(clean.shape, key: noises) * Float(0.5).squareRoot()]
    }

    /// Freezes the random frequencies of each network's time embedding, which the reference holds as a constant.
    static func freezeFrequencies(_ nets: [NFKMLXNCSNppNet]) {
        for net in nets {
            net.allModules[0].freeze()
        }
    }

    /// Gives `net` the reference's starting weights: DDPM's scaled uniform for its layers, with each block's last layer at zero
    /// but for 1e-10, and PyTorch's own for the output layer.
    static func initialize(_ net: NFKMLXNCSNppNet) {
        func draw(_ shape: [Int], fanIn: Int, fanOut: Int, scale: Float = 1) -> MLXArray {
            let bound = (3 * max(scale, 1e-10) / (Float(fanIn + fanOut) / 2)).squareRoot()
            return MLXRandom.uniform(low: -bound, high: bound, shape)
        }
        func fill(_ conv: Conv2d, scale: Float = 1) {
            // [out, kernel, kernel, in]
            let shape = conv.weight.shape, area = shape[1] * shape[2]
            place(conv, ["weight": draw(shape, fanIn: shape[3] * area, fanOut: shape[0] * area, scale: scale),
                         "bias": MLXArray.zeros([shape[0]])])
        }
        func fill(_ linear: Linear) {
            let shape = linear.weight.shape
            place(linear, ["weight": draw(shape, fanIn: shape[1], fanOut: shape[0]), "bias": MLXArray.zeros([shape[0]])])
        }
        func fill(_ mix: NFKSGMSENIN, scale: Float) {
            place(mix, ["W": draw(mix.w.shape, fanIn: mix.w.dim(0), fanOut: mix.w.dim(1), scale: scale)])
        }
        func place(_ module: Module, _ values: [String: MLXArray]) {
            module.update(parameters: ModuleParameters.unflattened(values.map { ($0.key, $0.value) }))
        }
        var convolutions = [Conv2d]()
        for module in net.allModules {
            switch module {
            case let block as NFKSGMSEResnetBlock:
                fill(block.conv0)
                fill(block.dense0)
                fill(block.conv1, scale: 0)
                if let shortcut = block.conv2 {
                    fill(shortcut)
                }
            case let attention as NFKSGMSEAttnBlock:
                for mix in [attention.nin0, attention.nin1, attention.nin2] {
                    fill(mix, scale: 0.1)
                }
                fill(attention.nin3, scale: 0)
            case let combine as NFKSGMSECombine:
                fill(combine.conv0)
            case let linear as Linear:
                fill(linear)
            case let conv as Conv2d:
                convolutions.append(conv)
            default:
                break
            }
        }
        // The first convolution reads the spectrogram; every later one writes to the output.
        for (index, conv) in convolutions.enumerated() {
            fill(conv, scale: index == 0 ? 1 : 0)
        }
        let output = net.outputLayer.weight, bound = 1 / Float(output.dim(3)).squareRoot()
        place(net.outputLayer, ["weight": MLXRandom.uniform(low: -bound, high: bound, output.shape),
                                "bias": MLXRandom.uniform(low: -bound, high: bound, [output.dim(0)])])
        eval(net.parameters())
    }

    /// Runs either recipe: Adam at one rate, and the weights' moving average left on the network at the end.
    static func run<Net: Module>(
        _ net: Net, config: NFKMLXSGMSEConfiguration, freezing: @escaping () -> Void,
        examples: @escaping (Int) throws -> [(noisy: [Float], clean: [Float])], optimizer: Optimizer?, learningRate: Float,
        steps: Int, clipGradientNorm: Float?, accumulationSteps: Int, learningRateSchedule: NFKMLXLearningRateSchedule?,
        weightAverageDecay: Float?, checkpoint: NFKMLXTrainingCheckpoint?, seed: UInt64, observer: NFKMLXTrainer.Observer?,
        loss: @escaping (Net, [MLXArray]) -> MLXArray
    ) throws -> [Float] {
        let first = try arrays(for: try examples(0), config: config, seed: seed)
        freezing()
        var average = weightAverageDecay.map { NFKMLXModelWeightAverage(trainableParametersOf: net, decay: $0, warmingUp: true) }
        let losses = try NFKMLXFineTune.run(
            net,
            freezing: freezing,
            optimizer: optimizer,
            reference: { NFKMLXAdam(learningRate: learningRate) },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { step in
                step == 0 ? first : try arrays(for: try examples(step), config: config, seed: seed &+ UInt64(step))
            },
            loss: loss,
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: { step in
                average?.update(from: net)
                return observer?(step) ?? true
            })
        average?.apply(to: net)
        return losses
    }

    /// The Objective-C recipes: reads the pairs, trains on a stretch of each in turn, and returns each step's loss.
    static func run(noisyClips: [NFKAudioAsset], cleanClips: [NFKAudioAsset], options: NFKMLXSGMSEFineTuneOptions,
                    scalesByWholeClip: Bool, config: NFKMLXSGMSEConfiguration,
                    train: (@escaping (Int) throws -> [(noisy: [Float], clean: [Float])]) throws -> [Float]) throws -> [NSNumber] {
        guard !noisyClips.isEmpty, noisyClips.count == cleanClips.count else {
            throw NFKMLXError.trainingDataMismatch("the run needs noisy clips and one clean clip for each")
        }
        let noisy = try noisyClips.map { try samples($0, rate: config.sampleRate) }
        let clean = try cleanClips.map { try samples($0, rate: config.sampleRate) }
        let size = max(options.batchSize, 1), seed = options.seed, frames = options.framesPerExample
        let sampler = NFKMLXBatchSampler(count: noisy.count, batchSize: size, seed: seed)
        let losses = try train { step in
            try sampler.indices(forStep: step).enumerated().map { slot, index in
                try example(noisy: noisy[index], clean: clean[index], frames: frames, scalesByWholeClip: scalesByWholeClip,
                            config: config, seed: seed &+ UInt64(step * size + slot))
            }
        }
        return losses.map { NSNumber(value: $0) }
    }

    /// A WAV file's samples at `rate`.
    private static func samples(_ clip: NFKAudioAsset, rate: Int) throws -> [Float] {
        guard let url = clip.fileURL, let audio = NFKMLXWaveFile.read(try Data(contentsOf: url)) else {
            throw NFKMLXError.unsupportedInput
        }
        return NFKMLXAudioRate.matched(audio.samples, from: audio.sampleRate, to: rate)
    }
}

// MARK: - SGMSE+

extension NFKMLXSGMSE {

    /// The rate the reference trains at.
    ///
    /// Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-4

    /// Builds the score network from a converted release or a file ``fineTune(_:examples:optimizer:learningRate:steps:clipGradientNorm:accumulationSteps:learningRateSchedule:weightAverageDecay:checkpoint:seed:observer:)``
    /// trained. A nil `weightsURL` gives the reference's starting weights, for a network trained from nothing.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, config: NFKMLXSGMSEConfiguration = NFKMLXSGMSEConfiguration()) throws -> NFKMLXNCSNppNet {
        let net = NFKMLXNCSNppNet(config)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        } else {
            NFKSGMSERecipe.initialize(net)
        }
        return net
    }

    /// Cuts a random stretch from one take recorded twice, as the reference does: a clip shorter than the stretch is padded with
    /// silence on both sides, and both are scaled by the noisy stretch's peak.
    ///
    /// - Parameters:
    ///   - noisy: the noisy or reverberant recording, at the configuration's rate.
    ///   - clean: the same take clean, sample for sample. The longer of the two loses its end.
    ///   - frames: how many spectrogram frames the stretch makes, a multiple of 64 for the released geometry. The reference's 256
    ///     are two seconds at 16 kHz.
    ///   - seed: draws where the stretch begins.
    ///   - config: the network's configuration, for its spectrogram.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(noisy: [Float], clean: [Float], frames: Int = 256, seed: UInt64,
                                       config: NFKMLXSGMSEConfiguration = NFKMLXSGMSEConfiguration()) throws
        -> (noisy: [Float], clean: [Float]) {
        try NFKSGMSERecipe.example(noisy: noisy, clean: clean, frames: frames, scalesByWholeClip: false, config: config, seed: seed)
    }

    /// Fine-tunes the score network on recordings made in pairs, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:config:)`` to build, this to train, and `NFKMLXWeights.save` to write a
    /// file ``backend(weightsURL:)`` loads.
    ///
    /// - Parameters:
    ///   - net: the network. Every weight trains but the time embedding's fixed frequencies.
    ///   - examples: one batch per step, of clips of one length, from ``trainingExample(noisy:clean:frames:seed:config:)``. The
    ///     reference reads 8 clips a step. An error it throws ends the run.
    ///   - optimizer: nil uses the reference's Adam.
    ///   - learningRate: Adam's rate, held for the whole run.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference bounds nothing.
    ///   - weightAverageDecay: keeps a moving average of the weights and leaves it on `net` at the end, which is what the reference
    ///     enhances with. The decay works up from 0.18, so a short run keeps what it learned. Nil leaves the last step's weights.
    ///   - seed: seeds each step's times and noise.
    ///   - steps: how many updates to train for.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil holds it constant.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// The loss varies from step to step with the times drawn. A run takes seconds
    /// per step; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXNCSNppNet, examples: @escaping (Int) throws -> [(noisy: [Float], clean: [Float])],
        optimizer: Optimizer? = nil, learningRate: Float = referenceLearningRate, steps: Int, clipGradientNorm: Float? = nil,
        accumulationSteps: Int = 1, learningRateSchedule: NFKMLXLearningRateSchedule? = nil, weightAverageDecay: Float? = 0.999,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, seed: UInt64 = 0, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        net.recomputesBlocksInBackward = true
        defer { net.recomputesBlocksInBackward = false }
        return try NFKSGMSERecipe.run(
            net, config: net.config,
            freezing: {
                net.unfreeze()
                NFKSGMSERecipe.freezeFrequencies([net])
            },
            examples: examples, optimizer: optimizer, learningRate: learningRate, steps: steps, clipGradientNorm: clipGradientNorm,
            accumulationSteps: accumulationSteps, learningRateSchedule: learningRateSchedule,
            weightAverageDecay: weightAverageDecay, checkpoint: checkpoint, seed: seed, observer: observer,
            loss: { NFKSGMSEObjective.sgmse($0, $1) })
    }

    /// Fine-tunes the network on recordings made in pairs, noisy and clean, and writes it to `outputURL`, returning each step's
    /// loss.
    ///
    /// @discussion Clip *n* of each list holds one take, sample for sample. `+[NFKMLXSGMSE backendWithWeightsURL:error:]` loads the
    /// result. Blocking; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: the converted release, or a file an earlier run wrote.
    ///   - noisyClips: WAV files of the noisy or reverberant takes, at any rate.
    ///   - cleanClips: WAV files of the same takes clean, in the same order.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:noisyClips:cleanClips:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, noisyClips: [NFKAudioAsset], cleanClips: [NFKAudioAsset],
                                options: NFKMLXSGMSEFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        let net = try network(weightsURL: weightsURL)
        let losses = try NFKSGMSERecipe.run(noisyClips: noisyClips, cleanClips: cleanClips, options: options,
                                            scalesByWholeClip: false, config: net.config) { examples in
            try fineTune(net, examples: examples, learningRate: options.learningRate, steps: options.steps,
                         accumulationSteps: options.accumulationSteps, seed: options.seed)
        }
        try NFKMLXWeights.save(net, to: outputURL)
        return losses
    }
}

// MARK: - StoRM

extension NFKMLXStoRM {

    /// The rate the reference trains at.
    ///
    /// Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-4

    /// Builds the two networks from converted weights or a file ``fineTune(_:examples:trainsPredictor:optimizer:learningRate:steps:clipGradientNorm:accumulationSteps:learningRateSchedule:weightAverageDecay:checkpoint:seed:observer:)``
    /// trained. A nil `weightsURL` gives the reference's starting weights, for networks trained from nothing.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, config: NFKMLXStoRMConfiguration = NFKMLXStoRMConfiguration()) throws -> NFKMLXStoRMNet {
        let net = NFKMLXStoRMNet(config)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        } else {
            NFKSGMSERecipe.initialize(net.denoiser)
            NFKSGMSERecipe.initialize(net.score)
        }
        return net
    }

    /// Cuts a random stretch from one take recorded twice, as ``NFKMLXSGMSE/trainingExample(noisy:clean:frames:seed:config:)`` does,
    /// scaling both by the peak of the whole noisy recording, as StoRM's data set does.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(noisy: [Float], clean: [Float], frames: Int = 256, seed: UInt64,
                                       config: NFKMLXStoRMConfiguration = NFKMLXStoRMConfiguration()) throws
        -> (noisy: [Float], clean: [Float]) {
        try NFKSGMSERecipe.example(noisy: noisy, clean: clean, frames: frames, scalesByWholeClip: true, config: config.base, seed: seed)
    }

    /// Fine-tunes the predictor and the score network together on recordings made in pairs, returning the loss from each step.
    ///
    /// The loss is half the predictor's error and half the score's. It sums over the batch, so it grows with the batch.
    ///
    /// - Parameters:
    ///   - net: the two networks, from ``network(weightsURL:config:)``.
    ///   - examples: one batch per step, of clips of one length, from ``trainingExample(noisy:clean:frames:seed:config:)``. An error it
    ///     throws ends the run.
    ///   - trainsPredictor: false holds the predictor still, the reference's `regen-freeze-denoiser`.
    ///   - optimizer: nil uses the reference's Adam.
    ///   - learningRate: Adam's rate, held for the whole run.
    ///   - steps: how many updates to train for.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference bounds nothing.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil holds it constant.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: seeds each step's times and noise.
    ///   - observer: receives each step and can end the run early.
    ///   - weightAverageDecay: keeps a moving average of the weights and leaves it on `net` at the end, as
    ///     ``NFKMLXSGMSE``'s recipe does. Nil leaves the last step's weights.
    ///
    /// A run takes seconds per step; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXStoRMNet, examples: @escaping (Int) throws -> [(noisy: [Float], clean: [Float])], trainsPredictor: Bool = true,
        optimizer: Optimizer? = nil, learningRate: Float = referenceLearningRate, steps: Int, clipGradientNorm: Float? = nil,
        accumulationSteps: Int = 1, learningRateSchedule: NFKMLXLearningRateSchedule? = nil, weightAverageDecay: Float? = 0.999,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, seed: UInt64 = 0, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        let nets = [net.denoiser, net.score]
        nets.forEach { $0.recomputesBlocksInBackward = true }
        defer { nets.forEach { $0.recomputesBlocksInBackward = false } }
        return try NFKSGMSERecipe.run(
            net, config: net.config.base,
            freezing: {
                net.unfreeze()
                NFKSGMSERecipe.freezeFrequencies(nets)
                if !trainsPredictor {
                    net.denoiser.freeze()
                }
            },
            examples: examples, optimizer: optimizer, learningRate: learningRate, steps: steps, clipGradientNorm: clipGradientNorm,
            accumulationSteps: accumulationSteps, learningRateSchedule: learningRateSchedule,
            weightAverageDecay: weightAverageDecay, checkpoint: checkpoint, seed: seed, observer: observer,
            loss: { net, arrays in
                let terms = NFKSGMSEObjective.storm(net, arrays)
                return 0.5 * terms.predictor + 0.5 * terms.score
            })
    }

    /// Fine-tunes both networks on recordings made in pairs, noisy and clean, and writes them to `outputURL`, returning each step's
    /// loss.
    ///
    /// @discussion Clip *n* of each list holds one take, sample for sample. `+[NFKMLXStoRM backendWithWeightsURL:error:]` loads the
    /// result. Blocking; call it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(fineTuneWithWeightsURL:noisyClips:cleanClips:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, noisyClips: [NFKAudioAsset], cleanClips: [NFKAudioAsset],
                                options: NFKMLXSGMSEFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        let net = try network(weightsURL: weightsURL)
        let losses = try NFKSGMSERecipe.run(noisyClips: noisyClips, cleanClips: cleanClips, options: options,
                                            scalesByWholeClip: true, config: net.config.base) { examples in
            try fineTune(net, examples: examples, learningRate: options.learningRate, steps: options.steps,
                         accumulationSteps: options.accumulationSteps, seed: options.seed)
        }
        try NFKMLXWeights.save(net, to: outputURL)
        return losses
    }
}

/// The settings of an SGMSE+ or StoRM fine-tune from Objective-C.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSGMSEFineTuneOptions)
public final class NFKMLXSGMSEFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 100
    /// How many clips each step reads. The reference reads 8.
    @objc public var batchSize = 1
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// Adam's rate.
    @objc public var learningRate: Float = 1e-4
    /// How many spectrogram frames an example holds, a multiple of 64. 256 are two seconds.
    @objc public var framesPerExample = 256
    /// Seeds the order of the clips, where each stretch starts, and every step's times and noise.
    @objc public var seed: UInt64 = 0
}
