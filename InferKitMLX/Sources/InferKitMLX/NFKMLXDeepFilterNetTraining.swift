//
//  NFKMLXDeepFilterNetTraining.swift
//  InferKitMLX
//
//  Training DeepFilterNet3 on a consumer's own speech and noise.
//
//  The reference is Rikorose/DeepFilterNet at 7b14b89 with the release's own `config.ini`: a multi-resolution spectral loss
//  over the resynthesized waveform, a squared error on the local signal-to-noise estimate, AdamW with AMSGrad at 1e-3, a
//  warm-up into a cosine, and a weight decay that rises over the run. It has no adversary.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// DeepFilterNet3's objective, `Loss` in the reference's `df/loss.py` under the release's configuration.
enum NFKDFObjective {

    static let fftSizes = [256, 512, 1024, 2048]
    /// `multiresspecloss.factor` and `factor_complex`.
    static let spectralWeight: Float = 500
    /// `localsnrloss.factor`.
    static let snrWeight: Float = 1e-3
    /// The power every magnitude is compressed by.
    static let gamma: Float = 0.3
    /// The fewest samples the longest transform reflects.
    static let minimumSamples = 1025

    /// The samples `[B, T · hop]` of spectra `[B, T, bins, 2]`, scaled as `torch.istft(normalized=True)` scales them.
    ///
    /// @discussion The reference pads one empty frame at the end, so the last hop holds its frame's falling half alone. The
    /// analysis window is power complementary over a hop of half a frame, which is what the network's DSP uses.
    static func waveform(_ spectra: MLXArray, window: MLXArray) -> MLXArray {
        let n = window.dim(0), hop = n / 2
        let half = spectra[.ellipsis, 0].asType(.complex64)
            + spectra[.ellipsis, 1].asType(.complex64) * MLXArray(real: 0, imaginary: 1)
        let frames = NFKHTDemucsSpectrum.irfft(half * MLXArray(sqrtf(Float(n))), n: n) * window
        let rising = frames[.ellipsis, 0 ..< hop], falling = frames[.ellipsis, hop ..< n]
        let next = concatenated([rising[0..., 1...], MLXArray.zeros([rising.dim(0), 1, hop])], axis: 1)
        let envelope = window[0 ..< hop].square() + window[hop ..< n].square()
        return ((falling + next) / envelope).reshaped([spectra.dim(0), -1])
    }

    /// The magnitude to the power 0.3, and the real and imaginary parts of a number of that magnitude at the spectrum's
    /// angle.
    ///
    /// @discussion The angle's gradient divides by the power held at 1e-10 or more, as the reference's `angle` does, so
    /// near silence turns it slowly. A magnitude under 1e-12 has no gradient, as `clamp_min` leaves it.
    static func compressed(_ spectrum: MLXArray) -> (magnitude: MLXArray, real: MLXArray, imaginary: MLXArray) {
        let real = spectrum.realPart(), imaginary = spectrum.imaginaryPart()
        let power = real.square() + imaginary.square()
        let heard = greater(power, MLXArray(Float(1e-24)))
        let safe = which(heard, power, MLXArray(Float(1)))
        let magnitude = which(heard, pow(safe, gamma / 2), MLXArray(powf(1e-12, gamma)))
        let cosine = stopGradient(which(heard, real / sqrt(safe), MLXArray(Float(1))))
        let sine = stopGradient(which(heard, imaginary / sqrt(safe), MLXArray(Float(0))))
        let divisor = maximum(power, MLXArray(Float(1e-10)))
        let turn = stopGradient(real / divisor) * imaginary - stopGradient(imaginary / divisor) * real
        let angle = turn - stopGradient(turn)
        return (magnitude, magnitude * (cosine - sine * angle), magnitude * (sine + cosine * angle))
    }

    /// `MultiResSpecLoss` over waveforms `[B, L]`.
    static func spectral(_ enhanced: MLXArray, _ clean: MLXArray) -> MLXArray {
        var total = MLXArray(Float(0))
        for size in fftSizes {
            let own = compressed(NFKHTDemucsSpectrum.transform(enhanced, nFFT: size, hop: size / 4))
            let target = compressed(NFKHTDemucsSpectrum.transform(clean, nFFT: size, hop: size / 4))
            let magnitude = (own.magnitude - target.magnitude).square().mean()
            let real = (own.real - target.real).square().mean()
            let imaginary = (own.imaginary - target.imaginary).square().mean()
            total = total + spectralWeight * magnitude + spectralWeight * (real + imaginary) / 2
        }
        return total
    }

    /// `LocalSnrTarget(ws=20)`: each frame's signal-to-noise ratio in decibels, `[B, T]`, held to -16...36.
    ///
    /// @discussion Twenty milliseconds is one frame of speech, and the noise reads twice that, which the reference makes
    /// odd: three frames under a periodic Hann window, whose first weight is zero.
    static func snrTarget(noisy: MLXArray, clean: MLXArray) -> MLXArray {
        let speech = clean.square().sum(axes: [2, 3]), noise = (noisy - clean).square().sum(axes: [2, 3])
        let next = concatenated([noise[0..., 1...], MLXArray.zeros([noise.dim(0), 1])], axis: 1)
        let ratio = speech / maximum(0.25 * (noise + next), MLXArray(Float(1e-12)))
        return clip(10 * log10(maximum(ratio, MLXArray(Float(1e-12)))), min: -16, max: 36)
    }

    /// The two terms of a batch, unweighted sums of which are the loss: `[noisy, ERB feature, spectrum feature, clean]`.
    static func terms(_ net: NFKMLXDeepFilterNet, _ arrays: [MLXArray], window: MLXArray)
        -> (spectral: MLXArray, snr: MLXArray, enhanced: MLXArray) {
        let (noisy, clean) = (arrays[0], arrays[3])
        let output = net(spec: noisy, featERB: arrays[1], featSpec: arrays[2])
        let error = output.lsnr.squeezed(axis: 2) - snrTarget(noisy: noisy, clean: clean)
        return (spectral(waveform(output.specE, window: window), waveform(clean, window: window)),
                snrWeight * error.square().mean(), output.specE)
    }
}

extension NFKMLXDeepFilterNetFactory {

    /// The rate the reference trains at from scratch. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-3

    /// The signal-to-noise ratios the reference mixes at, in decibels. -100 is noise alone. Introduced in InferKit 0.4.0.
    public static let referenceRatios: [Float] = [-100, -5, 0, 5, 10, 20, 40]

    /// Builds the DeepFilterNet3 network itself, ready to fine-tune.
    ///
    /// - Parameter weightsURL: the release, or a file `NFKMLXWeights.save` wrote. Nil starts from the reference's filter
    ///   banks and random weights.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?) throws -> NFKMLXDeepFilterNet {
        let net = makeNet()
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        } else {
            initialize(net)
        }
        return net
    }

    /// Mixes speech with noise at a signal-to-noise ratio, as the reference's `mix_audio_signal` does.
    ///
    /// - Parameters:
    ///   - speech: the speech the network should return.
    ///   - noise: as many samples of noise. Its own level does not matter.
    ///   - reverberant: the same speech as the room recorded it, which the mixture holds in place of `speech`.
    ///   - ratio: the ratio of the speech's energy to the noise's, in decibels.
    ///   - gain: the speech's gain, in decibels.
    /// - Returns: the mixture and its clean speech, both turned down together where either would clip.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func mixture(speech: [Float], noise: [Float], reverberant: [Float]? = nil, ratio: Float,
                               gain: Float = 0) throws -> (noisy: [Float], clean: [Float]) {
        guard !speech.isEmpty, noise.count == speech.count, (reverberant ?? speech).count == speech.count else {
            throw NFKMLXError.trainingDataMismatch("a mixture needs speech and noise of one length; got \(speech.count) and "
                                                  + "\(noise.count) samples")
        }
        let level = powf(10, gain / 20)
        var clean = speech.map { $0 * level }
        var mixed = (reverberant ?? speech).map { $0 * level }
        let speechEnergy = energy(clean), noiseEnergy = energy(noise)
        let share = Float(1 / (noiseEnergy / speechEnergy * pow(10, Double(ratio) / 10) + 1e-10).squareRoot())
        var peak: Float = 0
        for index in clean.indices {
            let added = noise[index] * share
            mixed[index] += added
            peak = max(peak, abs(clean[index]), abs(added), abs(mixed[index]))
        }
        if peak > 1 {
            let scale = 1 / (peak + 1e-10)
            for index in clean.indices {
                clean[index] *= scale
                mixed[index] *= scale
            }
        }
        return (mixed, clean)
    }

    private static func energy(_ samples: [Float]) -> Double {
        var total = 1e-10
        for sample in samples {
            total += Double(sample) * Double(sample)
        }
        return total
    }

    /// Draws one training pair from recordings at 48 kHz, as the reference's `TdDataset` does.
    ///
    /// @discussion The draw takes a stretch of the speech, two to five of the noises (one can come up twice) at -6, 0, or
    /// 6 dB against each other, a signal-to-noise ratio, and a gain of -6, 0, or 6 dB. A noise shorter than the clip
    /// repeats. At -100 dB the clip is noise alone and its clean speech is silence. Some recordings pass a random filter,
    /// play up to a tenth faster or slower, lose their offset, or, for a noise, have their peaks cut. A twentieth of the
    /// noises are synthesized.
    ///
    /// Given `rooms`, a tenth of the examples put the speech in one, and a tenth the noise. The clean speech of such an
    /// example keeps the room's first reflections, as the reference's target does.
    ///
    /// - Parameters:
    ///   - speech: a clean recording. Silence follows one shorter than the clip.
    ///   - noises: recordings of noise.
    ///   - reverberant: the speech as a room recorded it, sample for sample. `rooms` is not read beside it.
    ///   - rooms: impulse responses of rooms.
    ///   - ratios: the ratios to draw from.
    ///   - seconds: the clip's length.
    ///   - seed: fixes the draw.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(speech: [Float], noises: [[Float]], reverberant: [Float]? = nil, rooms: [[Float]] = [],
                                       ratios: [Float] = referenceRatios, seconds: Double = 3,
                                       seed: UInt64) throws -> (noisy: [Float], clean: [Float]) {
        let config = NFKMLXDeepFilterNetConfiguration()
        let usable = noises.filter { noise in noise.contains { abs($0) > 1e-10 } }
        guard !speech.isEmpty, !usable.isEmpty, !ratios.isEmpty, (reverberant ?? speech).count == speech.count else {
            throw NFKMLXError.trainingDataMismatch("a training example needs speech, noise, a ratio, and a reverberant copy as "
                                                  + "long as its speech")
        }
        let hops = max(Int(seconds * Double(config.sampleRate)) / config.hopSize, 1), count = hops * config.hopSize
        var generator = NFKMLXSplitMix64(seed: seed)
        let ratio = ratios[Int.random(in: 0 ..< ratios.count, using: &generator)]
        let gains: [Float] = [-6, 0, 6]
        let gain = gains[Int.random(in: 0 ..< 3, using: &generator)]
        let changes = NFKRecordingChanges.speech(using: &generator)
        let start = Int.random(in: 0 ... max(speech.count - changes.needed(for: count), 0), using: &generator)
        func cut(_ samples: [Float]) -> [Float] {
            guard ratio > -100 else {
                return [Float](repeating: 0, count: count)
            }
            let stretch = changes(samples, from: start, count: count)
            return stretch + [Float](repeating: 0, count: count - stretch.count)
        }
        var noise = [Float](repeating: 0, count: count)
        for _ in 0 ..< Int.random(in: 2 ... 5, using: &generator) {
            let (source, gain) = drawnNoise(from: usable, count: count, using: &generator)
            // A short noise starts anywhere and repeats.
            let offset = source.count >= count ? 0 : Int.random(in: 0 ..< source.count, using: &generator)
            let level = powf(10, gain / 20)
            for index in 0 ..< count {
                noise[index] += level * source[(offset + index) % source.count]
            }
        }
        var clean = cut(speech), distorted = reverberant.map(cut)
        if reverberant == nil, !rooms.isEmpty {
            let speaks = generator.draws(0.1), sounds = generator.draws(0.1)
            if speaks || sounds,
               let room = NFKRoom(rooms[Int.random(in: 0 ..< rooms.count, using: &generator)], using: &generator) {
                if speaks {
                    distorted = room(clean)
                    clean = room.target(for: clean)
                }
                noise = sounds ? room(noise) : noise
            }
        }
        return try mixture(speech: clean, noise: noise, reverberant: distorted, ratio: ratio, gain: gain)
    }

    /// A noise and the gain in decibels it is mixed at. A long recording gives a stretch of itself.
    private static func drawnNoise(from recordings: [[Float]], count: Int,
                                   using generator: inout NFKMLXSplitMix64) -> (samples: [Float], gain: Float) {
        if generator.draws(0.05) {
            return NFKColoredNoise.draw(count: count, using: &generator)
        }
        let recording = recordings[Int.random(in: 0 ..< recordings.count, using: &generator)]
        let changes = NFKRecordingChanges.noise(using: &generator)
        let start = Int.random(in: 0 ... max(recording.count - changes.needed(for: count), 0), using: &generator)
        let gains: [Float] = [-6, 0, 6]
        return (changes(recording, from: start, count: count), gains[Int.random(in: 0 ..< 3, using: &generator)])
    }

    /// The reference's rate as a multiple of its peak: a fortieth of the run from a tenth of it, then a cosine to a
    /// thousandth.
    static func referenceSchedule(steps: Int) -> NFKMLXLearningRateSchedule {
        let warmup = steps * 3 / 120
        return NFKMLXLearningRateSchedule { step in
            guard step >= warmup else {
                return 0.1 + 0.9 * Float(step) / Float(max(warmup - 1, 1))
            }
            let progress = Float(step - warmup) / Float(max(steps - warmup, 1))
            return 1e-3 + 0.5 * (1 - 1e-3) * (1 + cos(Float.pi * progress))
        }
    }

    /// The reference's weight decay at `step`, a cosine from 1e-12 up to 0.01.
    static func referenceWeightDecay(step: Int, steps: Int) -> Double {
        0.01 + 0.5 * (1e-12 - 0.01) * (1 + cos(Double.pi * Double(step) / Double(max(steps, 1))))
    }

    /// `torch.optim.AdamW(amsgrad=True)` under the reference's weight decay.
    ///
    /// @discussion A recurrent cell holds the sum of the reference's two biases for its reset and update gates. The two
    /// share one gradient, so AdamW moves the sum by twice a parameter's step.
    static func referenceOptimizer(for net: NFKMLXDeepFilterNet, learningRate: Float, steps: Int) -> NFKMLXAMSGrad {
        var scales = [String: MLXArray]()
        for (key, value) in net.trainableParameters().flattened() where key.contains(".gru.") && key.hasSuffix(".b") {
            let gates = value.dim(0) / 3
            scales[key] = MLXArray([Float](repeating: 2, count: 2 * gates) + [Float](repeating: 1, count: gates))
        }
        return NFKMLXAMSGrad(learningRate: learningRate, weightDecay: { referenceWeightDecay(step: $0, steps: steps) },
                             rateScales: scales)
    }

    /// Freezes what the reference holds as buffers (the two filter banks and the running statistics) and the one layer its
    /// forward pass never reads.
    static func freezeHeldState(_ net: NFKMLXDeepFilterNet) throws {
        net.unfreeze()
        try net.freeze(recursive: false, keys: ["erb_fb", "erb_inv_fb"], strict: true)
        net.dfDec.dfFCA.freeze()
        NFKMLXTrainer.freezeHeldState(of: net)
    }

    /// The arrays the loss reads for a batch of clips: the noisy spectra, their two features, and the clean spectra.
    static func arrays(for batch: [(noisy: [Float], clean: [Float])], dsp: NFKMLXDeepFilterNetDSP) throws -> [MLXArray] {
        let hop = dsp.config.hopSize
        let count = (batch.first?.noisy.count ?? 0) / hop * hop
        guard count >= NFKDFObjective.minimumSamples,
              batch.allSatisfy({ $0.noisy.count == batch[0].noisy.count && $0.clean.count == $0.noisy.count }) else {
            throw NFKMLXError.trainingDataMismatch("a batch needs noisy and clean clips of one length, at least "
                                                  + "\(NFKDFObjective.minimumSamples) samples at 48 kHz")
        }
        let items = batch.map { pair in
            (noisy: dsp.features(Array(pair.noisy[0 ..< count])), clean: dsp.features(Array(pair.clean[0 ..< count])).spec)
        }
        return [concatenated(items.map(\.noisy.spec)), concatenated(items.map(\.noisy.featERB)),
                concatenated(items.map(\.noisy.featSpec)), concatenated(items.map(\.clean))]
    }

    /// Fine-tunes the network on noisy speech and the same speech clean, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:)`` to build, this to train, and `NFKMLXWeights.save` to write a
    /// file ``backend(weightsURL:)`` loads.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(weightsURL:)``. Every weight trains; the filter banks stay as they are.
    ///   - examples: one batch per step, of clips of one length at 48 kHz, from
    ///     ``trainingExample(speech:noises:reverberant:rooms:ratios:seconds:seed:)`` or from recordings made in pairs. The
    ///     reference reads three seconds a clip and works up from 16 clips to 128. An error it throws ends the run.
    ///   - optimizer: nil uses the reference's AdamW.
    ///   - learningRate: 1e-3 trains from scratch. A tenth of it or less keeps more of what the release knows.
    ///   - clipGradientNorm: bounds the global gradient norm, at 1 as the reference does.
    ///   - learningRateSchedule: nil runs the reference's warm-up and cosine over `steps` with the reference's optimizer.
    ///   - steps: how many updates to train for.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: fixes the run's random draws. A run without one draws differently every time.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXDeepFilterNet, examples: @escaping (Int) throws -> [(noisy: [Float], clean: [Float])],
        optimizer: Optimizer? = nil, learningRate: Float = referenceLearningRate, steps: Int,
        clipGradientNorm: Float? = 1, accumulationSteps: Int = 1,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        let dsp = NFKMLXDeepFilterNetDSP(config: net.config, erbFB: net.erbFB)
        let first = try arrays(for: try examples(0), dsp: dsp)
        return try NFKMLXFineTune.run(
            net,
            freezing: { try freezeHeldState(net) },
            optimizer: optimizer,
            reference: { referenceOptimizer(for: net, learningRate: learningRate, steps: steps) },
            referenceSchedule: { referenceSchedule(steps: steps) },
            steps: steps,
            arrays: { step in step == 0 ? first : try arrays(for: try examples(step), dsp: dsp) },
            loss: { net, arrays in
                let terms = NFKDFObjective.terms(net, arrays, window: dsp.window)
                return terms.spectral + terms.snr
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: observer)
    }

    // MARK: - An untrained network

    /// How many bins each band of the reference's filter bank covers, `erb_fb` in its `libDF`.
    static func bandWidths(_ config: NFKMLXDeepFilterNetConfiguration, minimum: Int = 2) -> [Int] {
        let scale: Float = 24.7 * 9.265
        let binWidth = Float(config.sampleRate) / Float(config.fftSize)
        let step = 9.265 * log1pf(Float(config.sampleRate / 2) / scale) / Float(config.nbERB)
        var widths = [Int](), previous = 0, owed = 0
        for band in 1 ... config.nbERB {
            let edge = Int((scale * (expf(Float(band) * step / 9.265) - 1) / binWidth).rounded())
            let width = edge - previous - owed
            owed = max(minimum - width, 0)
            widths.append(max(width, minimum))
            previous = edge
        }
        widths[config.nbERB - 1] += config.bins - widths.reduce(0, +)
        return widths
    }

    /// Gives `net` the reference's filter banks, and the starting weights of the layers this port builds empty: PyTorch's
    /// for a GRU, and `kaiming_uniform_(a=√5)` for a grouped linear layer.
    static func initialize(_ net: NFKMLXDeepFilterNet) {
        let widths = bandWidths(net.config), bands = net.config.nbERB
        var forward = [Float](repeating: 0, count: net.config.bins * bands)
        var bin = 0
        for (band, width) in widths.enumerated() {
            for _ in 0 ..< width {
                forward[bin * bands + band] = 1 / Float(width)
                bin += 1
            }
        }
        let bank = MLXArray(forward, [net.config.bins, bands])
        var values = [("erb_fb", bank), ("erb_inv_fb", which(greater(bank, MLXArray(Float(0))), 1, 0).transposed().asType(.float32))]
        func draw(_ key: String, _ shape: [Int], _ bound: Float) {
            values.append((key, MLXRandom.uniform(low: -bound, high: bound, shape)))
        }
        for (key, value) in net.parameters().flattened() {
            if key.contains(".gru.") {
                // The hidden size: the second axis of `Wh`, a third of every other array's first, and all of `bhn`.
                let hidden = key.hasSuffix(".bhn") ? value.dim(0) : value.dim(0) / 3
                draw(key, value.shape, 1 / Float(hidden).squareRoot())
            } else if value.ndim == 3 {
                draw(key, value.shape, 1 / Float(value.dim(1) * value.dim(2)).squareRoot())
            }
        }
        net.update(parameters: ModuleParameters.unflattened(values))
        eval(net.parameters())
    }
}

// MARK: - Objective-C

extension NFKMLXDeepFilterNetFactory {

    /// Fine-tunes the network on speech and noise recorded apart and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion Each step mixes clips as ``trainingExample(speech:noises:reverberant:rooms:ratios:seconds:seed:)`` does.
    /// `+[NFKMLXDeepFilterNet_Factory backendWithWeightsURL:error:]` loads the result. Blocking; call it off the main and
    /// render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: the release, or a file an earlier run wrote.
    ///   - speechClips: WAV files of clean speech, at any rate.
    ///   - noiseClips: WAV files of noise.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:speechClips:noiseClips:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, speechClips: [NFKAudioAsset], noiseClips: [NFKAudioAsset],
                                options: NFKMLXDeepFilterNetFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        guard !speechClips.isEmpty, !noiseClips.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("the run needs clips of speech and clips of noise")
        }
        let speech = try speechClips.map(samples), noises = try noiseClips.map(samples)
        let rooms = try options.roomResponses.map(samples)
        return try fineTune(weightsURL: weightsURL, count: speech.count, options: options, outputURL: outputURL) { index, seed in
            try trainingExample(speech: speech[index], noises: noises, rooms: rooms, seconds: options.secondsPerExample,
                                seed: seed)
        }
    }

    /// Fine-tunes the network on recordings made in pairs, noisy and clean, and writes it to `outputURL`, returning each
    /// step's loss.
    ///
    /// @discussion Clip *n* of each list holds one take, sample for sample. The run trains on stretches of them as they
    /// are, with no noise added. Blocking; call it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(fineTuneWithWeightsURL:noisyClips:cleanClips:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, noisyClips: [NFKAudioAsset], cleanClips: [NFKAudioAsset],
                                options: NFKMLXDeepFilterNetFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        guard !noisyClips.isEmpty, noisyClips.count == cleanClips.count else {
            throw NFKMLXError.trainingDataMismatch("the run needs noisy clips and one clean clip for each")
        }
        let noisy = try noisyClips.map(samples), clean = try cleanClips.map(samples)
        let config = NFKMLXDeepFilterNetConfiguration()
        let wanted = Int(options.secondsPerExample * Double(config.sampleRate)) / config.hopSize * config.hopSize
        for index in noisy.indices where noisy[index].count != clean[index].count || noisy[index].count < wanted {
            throw NFKMLXError.trainingDataMismatch("pair \(index) holds \(noisy[index].count) and \(clean[index].count) samples at "
                                                  + "48 kHz; an example reads \(wanted) of each")
        }
        return try fineTune(weightsURL: weightsURL, count: noisy.count, options: options, outputURL: outputURL) { index, seed in
            var generator = NFKMLXSplitMix64(seed: seed)
            let start = Int.random(in: 0 ... (noisy[index].count - wanted), using: &generator)
            return (Array(noisy[index][start ..< start + wanted]), Array(clean[index][start ..< start + wanted]))
        }
    }

    private static func fineTune(weightsURL: URL, count: Int, options: NFKMLXDeepFilterNetFineTuneOptions, outputURL: URL,
                                 example: @escaping (Int, UInt64) throws -> (noisy: [Float], clean: [Float])) throws -> [NSNumber] {
        let net = try network(weightsURL: weightsURL)
        let size = max(options.batchSize, 1), seed = options.seed
        let sampler = NFKMLXBatchSampler(count: count, batchSize: size, seed: seed)
        let losses = try fineTune(net, examples: { step in
            try sampler.indices(forStep: step).enumerated().map { slot, index in
                try example(index, seed &+ UInt64(step * size + slot))
            }
        }, learningRate: options.learningRate, steps: options.steps, accumulationSteps: options.accumulationSteps, seed: seed)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// A WAV file's samples at 48 kHz.
    private static func samples(_ clip: NFKAudioAsset) throws -> [Float] {
        guard let url = clip.fileURL, let audio = NFKMLXWaveFile.read(try Data(contentsOf: url)) else {
            throw NFKMLXError.unsupportedInput
        }
        return NFKMLXAudioRate.matched(audio.samples, from: audio.sampleRate, to: NFKMLXDeepFilterNetConfiguration().sampleRate)
    }
}

/// The settings of a DeepFilterNet3 fine-tune from Objective-C.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXDeepFilterNetFineTuneOptions)
public final class NFKMLXDeepFilterNetFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 100
    /// How many clips each step reads.
    @objc public var batchSize = 4
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// AdamW's rate at its peak: a tenth of the rate the release trained at from scratch.
    @objc public var learningRate: Float = 1e-4
    /// How many seconds of sound an example holds.
    @objc public var secondsPerExample = 3.0
    /// WAV files of impulses recorded in rooms. A tenth of the examples put the speech in one of them, and a tenth the noise.
    /// Not read by a run on pairs.
    @objc public var roomResponses: [NFKAudioAsset] = []
    /// Seeds the order of the clips and every mixture.
    @objc public var seed: UInt64 = 0
}
