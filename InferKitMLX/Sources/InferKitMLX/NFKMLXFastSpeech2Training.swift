//
//  NFKMLXFastSpeech2Training.swift
//  InferKitMLX
//
//  Fine-tuning the FastSpeech2 conformer on a consumer's own aligned recordings: ESPnet's loss (`FastSpeech2Loss`), features,
//  and fine-tuning settings (espnet/espnet f47519e, `egs2/jvs/tts1/conf/tuning/finetune_fastspeech2.yaml`), which the released
//  weights come from. The durations and the pitch track are the caller's, from a forced aligner and a pitch tracker.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

// MARK: - Dropout

/// The dropout a ``NFKMLXFastSpeech2Net`` applies while it trains.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXFastSpeech2Dropout: Sendable, Equatable {
    /// Each conformer sublayer's output, and between the feed-forward convolutions.
    public var conformer: Float
    /// The attention probabilities.
    public var attention: Float
    /// The input and the position table of each stack.
    public var positional: Float
    /// After each layer of the duration predictor.
    public var duration: Float
    /// After each layer of the pitch and energy predictors.
    public var variance: Float
    /// After each layer of the postnet.
    public var postnet: Float

    public init(conformer: Float = 0, attention: Float = 0, positional: Float = 0, duration: Float = 0, variance: Float = 0,
                postnet: Float = 0) {
        self.conformer = conformer
        self.attention = attention
        self.positional = positional
        self.duration = duration
        self.variance = variance
        self.postnet = postnet
    }

    /// No dropout anywhere.
    public static let none = NFKMLXFastSpeech2Dropout()

    /// The rates the release's `config.json` declares.
    public static let reference = NFKMLXFastSpeech2Dropout(conformer: 0.2, attention: 0.2, positional: 0.2, duration: 0.2,
                                                           variance: 0.5, postnet: 0.5)
}

/// The rates every layer of one network reads.
final class NFKFS2DropoutRates {
    var values = NFKMLXFastSpeech2Dropout.none
}

// MARK: - Targets

/// The mean and deviation the release normalizes each target with.
///
/// The transformers release carries none. ESPnet's own repository of the voice
/// (`espnet/kan-bayashi_ljspeech_conformer_fastspeech2`) has them as `feats_stats.npz`, `pitch_stats.npz`, and
/// `energy_stats.npz`. The paired vocoder reads mels normalized by them, so a run that keeps the vocoder keeps the mel's.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXFastSpeech2Statistics: Sendable, Equatable {
    /// One value a mel band.
    public var melMean: [Float]
    public var melDeviation: [Float]
    /// Of the logarithm of the pitch in hertz.
    public var pitchMean: Float
    public var pitchDeviation: Float
    public var energyMean: Float
    public var energyDeviation: Float

    public init(melMean: [Float], melDeviation: [Float], pitchMean: Float, pitchDeviation: Float, energyMean: Float,
                energyDeviation: Float) {
        self.melMean = melMean
        self.melDeviation = melDeviation
        self.pitchMean = pitchMean
        self.pitchDeviation = pitchDeviation
        self.energyMean = energyMean
        self.energyDeviation = energyDeviation
    }

    /// Reads the three archives ESPnet's `collect_stats` writes from one directory.
    public init(directoryURL: URL) throws {
        func moments(_ name: String) throws -> (mean: [Float], deviation: [Float]) {
            let url = directoryURL.appendingPathComponent("\(name)_stats.npz")
            let data = try Data(contentsOf: url), entries = try NFKMLXZipArchive.entries(in: data)
            func array(_ entry: String) throws -> NFKSF3DNumPyArray {
                guard let entry = entries.first(where: { $0.name == "\(entry).npy" }) else {
                    throw NFKMLXError.malformedCheckpoint("\(url.lastPathComponent) holds no \(entry)")
                }
                return try NFKSF3DNumPyArray(try NFKMLXZipArchive.contents(of: entry, in: data))
            }
            let count = Double(try array("count").integers()[0])
            let sums = try array("sum").doubles(), squares = try array("sum_square").doubles()
            guard count > 0, sums.count == squares.count, !sums.isEmpty else {
                throw NFKMLXError.malformedCheckpoint("\(url.lastPathComponent) holds no statistics")
            }
            var mean = [Float](), deviation = [Float]()
            for (sum, square) in zip(sums, squares) {
                let average = sum / count
                let variance = square / count - average * average
                mean.append(Float(average))
                deviation.append(Float(max(variance, 1e-20).squareRoot()))
            }
            return (mean, deviation)
        }
        let mel = try moments("feats"), pitch = try moments("pitch"), energy = try moments("energy")
        self.init(melMean: mel.mean, melDeviation: mel.deviation, pitchMean: pitch.mean[0], pitchDeviation: pitch.deviation[0],
                  energyMean: energy.mean[0], energyDeviation: energy.deviation[0])
    }
}

/// One recording as the network trains on it: phoneme ids, and the targets normalized by
/// ``NFKMLXFastSpeech2Statistics``.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXFastSpeech2Utterance {
    /// The ids, closed by the vocabulary's `<sos/eos>`.
    public var tokens: [Int]
    /// How many frames each token lasts.
    public var durations: [Int]
    /// `[frames, bands]`.
    public var mel: MLXArray
    /// One value a token.
    public var pitch: [Float]
    /// One value a token.
    public var energy: [Float]

    public init(tokens: [Int], durations: [Int], mel: MLXArray, pitch: [Float], energy: [Float]) {
        self.tokens = tokens
        self.durations = durations
        self.mel = mel
        self.pitch = pitch
        self.energy = energy
    }
}

// MARK: - The objective

/// The objective FastSpeech2 trains against.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXFastSpeech2Objective {

    /// Each of ESPnet's four terms, which add up to its loss. A mean is over every token or frame of the batch, so a longer
    /// recording weighs more.
    ///
    /// - `mel`: the mean absolute error before the postnet plus that after it.
    /// - `duration`: the squared error of the logarithm of the duration plus one.
    /// - `pitch` and `energy`: the squared error a token.
    public struct Terms {
        public var mel: MLXArray
        public var duration: MLXArray
        public var pitch: MLXArray
        public var energy: MLXArray

        public var total: MLXArray { mel + duration + pitch + energy }
    }

    /// The terms of a batch: the network's answer against the utterances it was asked for.
    static func terms(_ output: NFKFS2TrainingOutput, _ batch: NFKFS2TrainingBatch) -> Terms {
        let frames = batch.frameMask.asType(.float32).expandedDimensions(axis: -1), tokens = batch.tokenMask.asType(.float32)
        let values = frames.sum() * Float(batch.mel.dim(-1)), tokenCount = tokens.sum()
        func absolute(_ mel: MLXArray) -> MLXArray { (abs(mel - batch.mel) * frames).sum() / values }
        func squared(_ predicted: MLXArray, _ wanted: MLXArray) -> MLXArray { ((predicted - wanted).square() * tokens).sum() / tokenCount }
        return Terms(mel: absolute(output.before) + absolute(output.after),
                     duration: squared(output.durations, log(batch.durations.asType(.float32) + 1)),
                     pitch: squared(output.pitch, batch.pitch), energy: squared(output.energy, batch.energy))
    }
}

/// A batch of utterances padded with zeros. Every mask is true where a row holds a token or a frame.
struct NFKFS2TrainingBatch {
    let tokens: MLXArray
    let tokenMask: MLXArray
    let durations: MLXArray
    let pitch: MLXArray
    let energy: MLXArray
    /// The token each frame belongs to, `[batch, frames]`.
    let frameTokens: MLXArray
    let frameMask: MLXArray
    let mel: MLXArray

    init(_ utterances: [NFKMLXFastSpeech2Utterance]) {
        let rows = utterances.count, bands = utterances[0].mel.dim(1)
        let tokenCount = utterances.map(\.tokens.count).max() ?? 0, frameCount = utterances.map { $0.mel.dim(0) }.max() ?? 0
        func padded<T>(_ values: [T], _ count: Int, _ filler: T) -> [T] { values + [T](repeating: filler, count: count - values.count) }
        var ids = [Int32](), counts = [Int32](), known = [Bool](), tones = [Float](), powers = [Float]()
        var owners = [Int32](), sounding = [Bool](), mels = [MLXArray]()
        for utterance in utterances {
            ids += padded(utterance.tokens.map(Int32.init), tokenCount, 0)
            counts += padded(utterance.durations.map(Int32.init), tokenCount, 0)
            known += padded([Bool](repeating: true, count: utterance.tokens.count), tokenCount, false)
            tones += padded(utterance.pitch, tokenCount, 0)
            powers += padded(utterance.energy, tokenCount, 0)
            let owner = utterance.durations.enumerated().flatMap { [Int32](repeating: Int32($0.offset), count: $0.element) }
            owners += padded(owner, frameCount, 0)
            sounding += padded([Bool](repeating: true, count: owner.count), frameCount, false)
            let silence = MLXArray.zeros([frameCount - utterance.mel.dim(0), bands])
            mels.append(concatenated([utterance.mel.asType(.float32), silence], axis: 0))
        }
        tokens = MLXArray(ids, [rows, tokenCount])
        tokenMask = MLXArray(known, [rows, tokenCount])
        durations = MLXArray(counts, [rows, tokenCount])
        pitch = MLXArray(tones, [rows, tokenCount])
        energy = MLXArray(powers, [rows, tokenCount])
        frameTokens = MLXArray(owners, [rows, frameCount])
        frameMask = MLXArray(sounding, [rows, frameCount])
        mel = stacked(mels)
    }

    init(arrays: [MLXArray]) {
        tokens = arrays[0]
        tokenMask = arrays[1]
        durations = arrays[2]
        pitch = arrays[3]
        energy = arrays[4]
        frameTokens = arrays[5]
        frameMask = arrays[6]
        mel = arrays[7]
    }

    var arrays: [MLXArray] { [tokens, tokenMask, durations, pitch, energy, frameTokens, frameMask, mel] }
}

/// What the network predicts for a batch. The durations are logarithms of the count plus one.
struct NFKFS2TrainingOutput {
    let before: MLXArray
    let after: MLXArray
    let durations: MLXArray
    let pitch: MLXArray
    let energy: MLXArray
}

extension NFKMLXFastSpeech2Net {

    /// The training pass: the mel is decoded from the batch's own durations, pitch, and energy, and each predictor answers
    /// beside it. The pitch predictor's gradient stops at the encoder, as the release's does.
    func trainingOutput(_ batch: NFKFS2TrainingBatch) -> NFKFS2TrainingOutput {
        let encoded = encoder(batch.tokens, mask: batch.tokenMask)
        let pitch = pitchPredictor(stopGradient(encoded)), energy = energyPredictor(encoded)
        let durations = durationPredictor(encoded)
        let toned = encoded + energyEmbed(batch.energy.expandedDimensions(axis: -1))
            + pitchEmbed(batch.pitch.expandedDimensions(axis: -1))
        let owners = broadcast(batch.frameTokens.expandedDimensions(axis: -1), to: batch.frameTokens.shape + [toned.dim(-1)])
        let regulated = takeAlong(toned, owners, axis: 1) * batch.frameMask.asType(toned.dtype).expandedDimensions(axis: -1)
        let (before, after) = postnet(decoder(regulated, mask: batch.frameMask))
        return NFKFS2TrainingOutput(before: before, after: after, durations: durations.squeezed(axis: -1),
                                    pitch: pitch.squeezed(axis: -1), energy: energy.squeezed(axis: -1))
    }
}

/// Which parameters a FastSpeech2 fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXFastSpeech2Trainable)
public enum NFKMLXFastSpeech2Trainable: Int, Sendable {
    /// The mel decoder and its postnet. The phoneme encoder and the duration, pitch, and energy predictors stay as they are.
    /// The released postnet scales its signal by zero, so its convolutions get no gradient under either choice.
    case decoder
    /// Every parameter, as the reference trains.
    case everything
}

// MARK: - The recipe

extension NFKMLXFastSpeech2 {

    /// Builds the acoustic model itself, ready to fine-tune.
    ///
    /// - Parameter weightsURL: a release, or a file `NFKMLXWeights.save` wrote. Nil leaves the network untrained.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?) throws -> NFKMLXFastSpeech2Net {
        let net = makeNet()
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        return net
    }

    /// How many mel frames a recording of `sampleCount` samples at ``NFKMLXVoice/sampleRate`` has: one every 256 samples,
    /// and one more. The durations of its phonemes add up to this. Introduced in InferKit 0.4.0.
    @objc(frameCountForSampleCount:)
    public static func frameCount(sampleCount: Int) -> Int { 1 + sampleCount / hop }

    /// The ids the acoustic model reads for a phoneme sequence, closed by the vocabulary's `<sos/eos>`. A symbol outside
    /// `vocab.json` throws. Introduced in InferKit 0.4.0.
    public static func tokens(phonemes: [String], vocabularyURL: URL) throws -> [Int] {
        guard let vocabulary = try JSONSerialization.jsonObject(with: Data(contentsOf: vocabularyURL)) as? [String: Int] else {
            throw NFKMLXError.unsupportedConfiguration("\(vocabularyURL.lastPathComponent) is not a symbol → id map")
        }
        let ids = try phonemes.map { symbol -> Int in
            guard let id = vocabulary[symbol] else {
                throw NFKMLXError.trainingDataMismatch("\"\(symbol)\" is not one of the voice's phoneme symbols")
            }
            return id
        }
        return ids + (vocabulary[NFKMLXVoice.endOfSequenceSymbol].map { [$0] } ?? [])
    }

    static let hop = 256

    /// Makes the network's targets from a recording: its mel, and the pitch and energy averaged over each token.
    ///
    /// - Parameters:
    ///   - tokens: the ids, from ``tokens(phonemes:vocabularyURL:)``.
    ///   - durations: how many frames each id lasts, which a forced aligner measures. They add up to
    ///     ``frameCount(sampleCount:)``. The closing id takes the silence at the end, or zero.
    ///   - samples: the recording at ``NFKMLXVoice/sampleRate``, in -1...1.
    ///   - pitch: the fundamental frequency in hertz every 256 samples, zero where the voice is silent or unvoiced. The
    ///     reference tracks it with WORLD's DIO between 80 and 400 Hz.
    ///   - statistics: what the release normalizes the targets with.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func utterance(tokens: [Int], durations: [Int], samples: [Float], pitch: [Float],
                                 statistics: NFKMLXFastSpeech2Statistics) throws -> NFKMLXFastSpeech2Utterance {
        let frames = frameCount(sampleCount: samples.count), bands = statistics.melMean.count
        guard durations.count == tokens.count, durations.allSatisfy({ $0 >= 0 }), durations.reduce(0, +) == frames else {
            throw NFKMLXError.trainingDataMismatch("\(tokens.count) tokens over \(frames) frames came with \(durations.count) "
                                                  + "durations over \(durations.reduce(0, +))")
        }
        let transform = 1024, bins = transform / 2 + 1
        let power = NFKMLXMel.powerSpectrogram(samples, nFFT: transform, hop: hop, dropsFinalFrame: false)
        let filters = NFKMLXMel.melFilters(sampleRate: NFKMLXVoice.sampleRate, bins: bins, nMels: bands, fMinimum: 80, fMaximum: 7600)
        let floor = MLXArray(Float(1e-10))
        let mel = log10(maximum(sqrt(maximum(power, floor)).matmul(filters), floor))
        let normalized = (mel - MLXArray(statistics.melMean)) / MLXArray(statistics.melDeviation)
        let loudness = sqrt(maximum(power.sum(axis: 1), floor)).asArray(Float.self)
        eval(normalized)
        var tone = continuousPitch(pitch).map { $0 > 0 ? logf($0) : 0 }
        tone += [Float](repeating: 0, count: max(frames - tone.count, 0))
        var pitches = [Float](), energies = [Float](), start = 0
        for duration in durations {
            let voiced = tone[start ..< start + duration].filter { $0 > 0 }, heard = loudness[start ..< start + duration]
            let height = voiced.isEmpty ? 0 : voiced.reduce(0, +) / Float(voiced.count)
            let level = heard.isEmpty ? 0 : heard.reduce(0, +) / Float(heard.count)
            pitches.append((height - statistics.pitchMean) / statistics.pitchDeviation)
            energies.append((level - statistics.energyMean) / statistics.energyDeviation)
            start += duration
        }
        return NFKMLXFastSpeech2Utterance(tokens: tokens, durations: durations, mel: normalized, pitch: pitches, energy: energies)
    }

    /// A pitch track with its silent frames filled: a line between the voiced neighbors, and the nearest voiced value at
    /// either end.
    static func continuousPitch(_ track: [Float]) -> [Float] {
        let voiced = track.indices.filter { track[$0] > 0 }
        guard let first = voiced.first, let last = voiced.last else {
            return track
        }
        var filled = track
        for index in 0 ..< first { filled[index] = track[first] }
        for index in last ..< track.count { filled[index] = track[last] }
        for (before, after) in zip(voiced, voiced.dropFirst()) where after - before > 1 {
            let slope = (track[after] - track[before]) / Float(after - before)
            for index in before + 1 ..< after {
                filled[index] = track[before] + slope * Float(index - before)
            }
        }
        return filled
    }

    /// ESPnet's `NoamLR` for the network's width, over a base rate of ``fineTuningRate``: a climb over `warmupSteps` updates,
    /// then a fall with the square root of the update.
    static func schedule(warmupSteps: Int, width: Int) -> NFKMLXLearningRateSchedule {
        NFKMLXLearningRateSchedule { step in
            let update = Float(step + 1)
            return powf(Float(width), -0.5) * min(powf(update, -0.5), update * powf(Float(max(warmupSteps, 1)), -1.5))
        }
    }

    /// The rate the reference fine-tunes at, which its schedule scales. With the default warm-up the optimizer's own rate
    /// peaks at 8.1e-5 after 4,000 updates. Introduced in InferKit 0.4.0.
    public static let fineTuningRate: Float = 0.1

    /// Fine-tunes the acoustic model on aligned recordings, returning the loss from each update.
    ///
    /// The whole path is three calls: ``network(weightsURL:)`` to build, this to train, and `NFKMLXWeights.save` to write a
    /// file `voiceBackendWithAcousticURL:vocoderURL:vocabularyURL:phonemizer:error:` loads beside the release's vocoder.
    ///
    /// The reference trains at ``NFKMLXFastSpeech2Dropout/reference``. The network carries no dropout until
    /// ``NFKMLXFastSpeech2Net/dropout`` is set.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - utterances: one batch per micro-step, from ``utterance(tokens:durations:samples:pitch:statistics:)``. An error it
    ///     throws ends the run.
    ///   - trainable: ``NFKMLXFastSpeech2Trainable/everything`` is the reference's.
    ///   - optimizer: nil uses torch's Adam at `learningRate` under the reference's schedule.
    ///   - learningRate: the rate the schedule scales by `width^-0.5 · min(n^-0.5, n · warmupSteps^-1.5)` at update `n`.
    ///   - warmupSteps: how many updates the rate climbs for. A run shorter than the reference's takes a shorter one.
    ///   - steps: how many updates. The reference runs 10,000.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference bounds it at 1.
    ///   - accumulationSteps: how many batches one update averages. The reference takes 8.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil uses the reference's, over the reference's optimizer.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: draws the dropout, so a run repeats. Nil draws it from MLX's own random state.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXFastSpeech2Net, utterances: @escaping (Int) throws -> [NFKMLXFastSpeech2Utterance],
        trainable: NFKMLXFastSpeech2Trainable = .everything, optimizer: Optimizer? = nil,
        learningRate: Float = NFKMLXFastSpeech2.fineTuningRate, warmupSteps: Int = 4000, steps: Int,
        clipGradientNorm: Float? = 1, accumulationSteps: Int = 8, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        func batch(_ index: Int) throws -> [MLXArray] {
            let utterances = try utterances(index)
            guard !utterances.isEmpty else {
                throw NFKMLXError.trainingDataMismatch("a batch needs at least one recording")
            }
            for utterance in utterances {
                try check(utterance, against: net.configuration)
            }
            return NFKFS2TrainingBatch(utterances).arrays
        }
        let first = try batch(0)
        return try NFKMLXFineTune.run(
            net,
            freezing: {
                net.unfreeze()
                if trainable == .decoder {
                    net.freeze()
                    net.decoder.unfreeze()
                    net.postnet.unfreeze()
                }
            },
            optimizer: optimizer,
            reference: { NFKMLXAdam(learningRate: learningRate) },
            referenceSchedule: { schedule(warmupSteps: warmupSteps, width: net.configuration.hiddenSize) },
            steps: steps,
            arrays: { index in index == 0 ? first : try batch(index) },
            loss: { net, arrays in
                let batch = NFKFS2TrainingBatch(arrays: arrays)
                return NFKMLXFastSpeech2Objective.terms(net.trainingOutput(batch), batch).total
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: observer)
    }

    private static func check(_ utterance: NFKMLXFastSpeech2Utterance, against configuration: NFKMLXFastSpeech2Configuration) throws {
        let count = utterance.tokens.count, frames = utterance.durations.reduce(0, +)
        guard count > 0, frames > 0, utterance.durations.count == count, utterance.pitch.count == count, utterance.energy.count == count,
              utterance.durations.allSatisfy({ $0 >= 0 }), utterance.mel.shape == [frames, configuration.melBins] else {
            throw NFKMLXError.trainingDataMismatch("a recording needs a duration, a pitch, and an energy for each token, and a mel "
                                                  + "of [\(frames), \(configuration.melBins)]; got \(utterance.mel.shape)")
        }
        guard utterance.tokens.allSatisfy({ (0 ..< configuration.vocabularySize).contains($0) }) else {
            throw NFKMLXError.trainingDataMismatch("a token is outside the \(configuration.vocabularySize) the network knows")
        }
    }

    /// Fine-tunes the acoustic model and writes it to `outputURL`, returning each update's loss.
    ///
    /// @discussion `voiceBackendWithAcousticURL:vocoderURL:vocabularyURL:phonemizer:error:` loads the result beside the
    /// release's vocoder. Blocking; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - acousticURL: a release's checkpoint, or a file an earlier run wrote.
    ///   - vocabularyURL: the release's `vocab.json`.
    ///   - statisticsDirectoryURL: the directory of ``NFKMLXFastSpeech2Statistics``' three archives.
    ///   - recordings: the recordings to learn.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithAcousticURL:vocabularyURL:statisticsDirectoryURL:recordings:options:outputURL:error:)
    public static func fineTune(acousticURL: URL, vocabularyURL: URL, statisticsDirectoryURL: URL,
                                recordings: [NFKMLXFastSpeech2Recording], options: NFKMLXFastSpeech2FineTuneOptions,
                                outputURL: URL) throws -> [NSNumber] {
        guard !recordings.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("the run needs a recording")
        }
        let statistics = try NFKMLXFastSpeech2Statistics(directoryURL: statisticsDirectoryURL)
        let known = try recordings.map { recording in
            try utterance(tokens: tokens(phonemes: recording.phonemes, vocabularyURL: vocabularyURL),
                          durations: recording.durations.map(\.intValue), samples: samples(recording.clip),
                          pitch: recording.pitch.map(\.floatValue), statistics: statistics)
        }
        let net = try network(weightsURL: acousticURL)
        net.dropout = options.usesDropout ? .reference : .none
        let sampler = NFKMLXBatchSampler(count: known.count, batchSize: max(options.batchSize, 1), seed: options.seed)
        let losses = try fineTune(
            net, utterances: { index in sampler.indices(forStep: index).map { known[$0] } }, trainable: options.trainable,
            learningRate: options.learningRate, warmupSteps: options.warmupSteps, steps: options.steps,
            accumulationSteps: max(options.accumulationSteps, 1), seed: options.seed)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// A WAV file's samples at the voice's rate.
    private static func samples(_ clip: NFKAudioAsset) throws -> [Float] {
        guard let url = clip.fileURL, let audio = NFKMLXWaveFile.read(try Data(contentsOf: url)) else {
            throw NFKMLXError.unsupportedInput
        }
        return NFKMLXAudioRate.matched(audio.samples, from: audio.sampleRate, to: NFKMLXVoice.sampleRate)
    }
}

// MARK: - Objective-C

/// One recording to learn from Objective-C: a WAV file, what it says, and when.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXFastSpeech2Recording)
public final class NFKMLXFastSpeech2Recording: NSObject {
    /// The WAV file. Another sample rate is resampled to the voice's 22,050 Hz.
    @objc public let clip: NFKAudioAsset
    /// The release's ARPAbet symbols, in order.
    @objc public let phonemes: [String]
    /// How many frames each phoneme lasts at 22,050 Hz, and last the closing silence. They add up to
    /// `+[NFKMLXFastSpeech2 frameCountForSampleCount:]`.
    @objc public let durations: [NSNumber]
    /// The fundamental frequency in hertz of each frame, zero where the voice is silent or unvoiced.
    @objc public let pitch: [NSNumber]

    @objc(initWithClip:phonemes:durations:pitch:)
    public init(clip: NFKAudioAsset, phonemes: [String], durations: [NSNumber], pitch: [NSNumber]) {
        self.clip = clip
        self.phonemes = phonemes
        self.durations = durations
        self.pitch = pitch
        super.init()
    }
}

/// The settings of a FastSpeech2 fine-tune from Objective-C. The defaults are the reference's, except for the steps and the
/// batch, which the reference fills by length.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXFastSpeech2FineTuneOptions)
public final class NFKMLXFastSpeech2FineTuneOptions: NSObject {
    /// How many updates. The reference runs 10,000.
    @objc public var steps = 1000
    /// How many recordings each batch reads.
    @objc public var batchSize = 8
    /// How many batches one update averages.
    @objc public var accumulationSteps = 8
    /// The rate the schedule scales.
    @objc public var learningRate = NFKMLXFastSpeech2.fineTuningRate
    /// How many updates the rate climbs for.
    @objc public var warmupSteps = 4000
    /// Whether the run drops at the release's rates.
    @objc public var usesDropout = true
    /// Which parameters move.
    @objc public var trainable = NFKMLXFastSpeech2Trainable.everything
    /// Seeds the order of the recordings and the dropout.
    @objc public var seed: UInt64 = 0
}
