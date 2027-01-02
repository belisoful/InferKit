//
//  NFKMLXHFTTransformerTraining.swift
//  InferKitMLX
//
//  Fine-tuning hFT-Transformer on a consumer's own piano recordings and what was played in them, as Sony's trainer does
//  (sony/hFT-Transformer 226992b, `corpus/` and `training/`; code MIT): the sustain pedal folded into each note's end, targets
//  that rise and fall over three frames around each onset and offset, 128-frame segments cut every 16 frames, eight equally
//  weighted terms over the model's two levels, and Adam at 1e-4 with dropout 0.1.
//
//  The trainer divides its rate by ten when the validation loss stalls for ten epochs (`ReduceLROnPlateau`). A device run has
//  neither the validation set nor the epochs, so the reference schedule here is constant. The trainer declares a gradient clip
//  and never applies it.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// One training segment: a stretch of a recording and what sounds in it.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXHFTTransformerExample {
    /// The log-mel segment with its context, `[bins, marginBefore + segmentFrames + marginAfter]`.
    public var spectrogram: MLXArray
    /// `[frames, notes]` in `0...1`, 1 at the frame a note starts.
    public var onset: MLXArray
    /// `[frames, notes]` in `0...1`, 1 at the frame a note ends.
    public var offset: MLXArray
    /// `[frames, notes]`, 1 while a note sounds.
    public var multiPitch: MLXArray
    /// `[frames, notes]` MIDI velocities as integers: the note's own around its onset, 0 elsewhere.
    public var velocity: MLXArray

    public init(spectrogram: MLXArray, onset: MLXArray, offset: MLXArray, multiPitch: MLXArray, velocity: MLXArray) {
        self.spectrogram = spectrogram
        self.onset = onset
        self.offset = offset
        self.multiPitch = multiPitch
        self.velocity = velocity
    }
}

/// The objective of hFT-Transformer's trainer.
///
/// @discussion Each of the model's two levels adds four terms: the binary cross-entropy of its onsets, offsets, and sounding
/// notes, and the cross-entropy of its velocities, each averaged over every frame and note. The trainer weighs both levels at 1.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXHFTTransformerObjective: Sendable {
    /// The weight of the frequency level's terms.
    public var frequencyWeight: Float
    /// The weight of the time level's terms.
    public var timeWeight: Float

    public init(frequencyWeight: Float = 1, timeWeight: Float = 1) {
        self.frequencyWeight = frequencyWeight
        self.timeWeight = timeWeight
    }

    /// `torch.nn.BCELoss`: each logarithm held at -100 or above, averaged over every element.
    static func binaryCrossEntropy(_ probability: MLXArray, target: MLXArray) -> MLXArray {
        // A logarithm of zero has no gradient to multiply by zero, so zero never reaches one.
        func boundedLog(_ x: MLXArray) -> MLXArray {
            let floor = Float.leastNormalMagnitude
            return MLX.where(x .>= floor, log(maximum(x, floor)), MLXArray(Float(-100)))
        }
        return -(target * boundedLog(probability) + (1 - target) * boundedLog(1 - probability)).mean()
    }

    /// The eight terms, in the trainer's order: onset, offset, sounding, and velocity for the frequency level, then for the time
    /// level.
    public func terms(_ output: NFKMLXHFTTransformerOutput, _ example: NFKMLXHFTTransformerExample) -> [MLXArray] {
        func level(_ onset: MLXArray, _ offset: MLXArray, _ sounding: MLXArray, _ velocity: MLXArray) -> [MLXArray] {
            [Self.binaryCrossEntropy(onset, target: example.onset), Self.binaryCrossEntropy(offset, target: example.offset),
             Self.binaryCrossEntropy(sounding, target: example.multiPitch),
             crossEntropy(logits: velocity, targets: example.velocity, reduction: .mean)]
        }
        return level(output.onsetFrequency, output.offsetFrequency, output.mpeFrequency, output.velocityFrequency)
            + level(output.onset, output.offset, output.mpe, output.velocity)
    }

    /// One example's loss.
    public func callAsFunction(_ net: NFKMLXHFTTransformerNet, _ example: NFKMLXHFTTransformerExample) -> MLXArray {
        let terms = self.terms(net(example.spectrogram), example)
        let frequency = terms[0] + terms[1] + terms[2] + terms[3], time = terms[4] + terms[5] + terms[6] + terms[7]
        return frequencyWeight * frequency + timeWeight * time
    }
}

/// Which parameters an hFT-Transformer fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXHFTTransformerTrainable: Sendable {
    /// Every weight, as the trainer does.
    case everything
    /// The decoder alone, both levels and their heads. The frequency encoder's attention maps, most of a step's memory, are then
    /// not held for the backward pass.
    case decoder
}

// MARK: - Notes with the pedal

/// A piano performance read from a Standard MIDI File as the trainer reads one (`conv_midi2note.py`): a note held by the sustain
/// pedal ends when the pedal rises, when its key is struck again, or when the performance ends.
enum NFKHFTPerformance {

    struct Event {
        enum Kind {
            case on(pitch: Int, velocity: Int)
            case off(pitch: Int)
            case pedal(down: Bool)
            case tempo(microseconds: Int)
            case end
        }
        var tick: Int
        var kind: Kind
    }

    /// Every track's events, merged by time. Events at one time keep the file's order.
    static func events(_ data: Data) throws -> (events: [Event], ticksPerQuarter: Int) {
        let bytes = [UInt8](data)
        func corrupt(_ reason: String) -> NFKMLXError { .trainingDataMismatch("the MIDI file does not read: \(reason)") }
        func number(_ start: Int, _ count: Int) throws -> Int {
            guard start + count <= bytes.count else { throw corrupt("it ends early") }
            return bytes[start ..< start + count].reduce(0) { $0 << 8 | Int($1) }
        }
        guard bytes.starts(with: Array("MThd".utf8)) else { throw corrupt("it has no header") }
        let header = try number(4, 4), format = try number(8, 2), division = try number(12, 2)
        guard format < 2, division > 0, division < 0x8000 else {
            throw corrupt("only formats 0 and 1 timed in ticks per quarter note are read")
        }
        var events = [Event](), position = 8 + header
        while position + 8 <= bytes.count {
            let length = try number(position + 4, 4), isTrack = bytes[position ..< position + 4].elementsEqual("MTrk".utf8)
            let start = position + 8
            position = start + length
            guard position <= bytes.count else { throw corrupt("a track ends early") }
            if isTrack {
                try events.append(contentsOf: track(Array(bytes[start ..< position]), corrupt: corrupt))
            }
        }
        let ordered = events.enumerated().sorted { ($0.element.tick, $0.offset) < ($1.element.tick, $1.offset) }
        return (ordered.map(\.element), division)
    }

    private static func track(_ bytes: [UInt8], corrupt: (String) -> NFKMLXError) throws -> [Event] {
        var events = [Event](), position = 0, tick = 0, status: UInt8 = 0
        func byte() throws -> Int {
            guard position < bytes.count else { throw corrupt("a track ends early") }
            defer { position += 1 }
            return Int(bytes[position])
        }
        func variable() throws -> Int {
            var value = 0
            while true {
                let next = try byte()
                value = value << 7 | next & 0x7F
                if next & 0x80 == 0 { return value }
            }
        }
        while position < bytes.count {
            tick += try variable()
            guard position < bytes.count else { throw corrupt("a track ends early") }
            if bytes[position] & 0x80 != 0 {
                status = bytes[position]
                position += 1
            }
            switch status {
            case 0xFF:
                let kind = try byte(), length = try variable(), start = position
                position += length
                guard position <= bytes.count else { throw corrupt("an event ends early") }
                if kind == 0x51, length == 3 {
                    let tempo = Int(bytes[start]) << 16 | Int(bytes[start + 1]) << 8 | Int(bytes[start + 2])
                    events.append(Event(tick: tick, kind: .tempo(microseconds: tempo)))
                } else if kind == 0x2F {
                    events.append(Event(tick: tick, kind: .end))
                    return events
                }
            case 0xF0, 0xF7:
                position += try variable()
            case 0x80 ... 0xEF:
                let first = try byte(), command = status & 0xF0
                let second = command == 0xC0 || command == 0xD0 ? 0 : try byte()
                switch command {
                case 0x90 where second > 0: events.append(Event(tick: tick, kind: .on(pitch: first, velocity: second)))
                case 0x80, 0x90: events.append(Event(tick: tick, kind: .off(pitch: first)))
                case 0xB0 where first == 64: events.append(Event(tick: tick, kind: .pedal(down: second >= 64)))
                default: break
                }
            default:
                throw corrupt("an event has no status")
            }
        }
        return events
    }

    /// The notes, in order of onset and then of pitch.
    static func notes(_ data: Data) throws -> [NFKMIDINote] {
        let (events, ticksPerQuarter) = try events(data)
        var notes = [NFKMIDINote](), held = [Int: (onset: Double, velocity: Int)]()
        var pushed = Set<Int>(), sustained = Set<Int>(), pedal = false
        // A file that states no tempo plays at 120 beats a minute.
        var tempo = 500_000.0, tempoTick = 0, tempoSeconds = 0.0, seconds = 0.0
        func close(_ pitch: Int) {
            guard let note = held.removeValue(forKey: pitch) else { return }
            notes.append(NFKMIDINote(pitch: pitch, startSeconds: note.onset, endSeconds: seconds, velocity: note.velocity,
                                     program: 0, percussion: false, pitchBend: nil))
        }
        for event in events {
            seconds = tempoSeconds + Double(event.tick - tempoTick) / Double(ticksPerQuarter) * tempo / 1e6
            switch event.kind {
            case .tempo(let microseconds):
                (tempo, tempoTick, tempoSeconds) = (Double(microseconds), event.tick, seconds)
            case .pedal(down: true):
                pedal = true
                sustained.formUnion(pushed)
            case .pedal(down: false):
                pedal = false
                sustained.subtracting(pushed).forEach(close)
                sustained = []
            case .on(let pitch, let velocity):
                close(pitch)
                held[pitch] = (seconds, velocity)
                pushed.insert(pitch)
                if pedal {
                    sustained.insert(pitch)
                }
            case .off(let pitch):
                if pushed.contains(pitch), !sustained.contains(pitch) {
                    close(pitch)
                }
                pushed.remove(pitch)
            case .end:
                break
            }
        }
        Array(held.keys).forEach(close)
        return notes.sorted { ($0.startSeconds, $0.pitch) < ($1.startSeconds, $1.pitch) }
    }
}

// MARK: - Targets

/// The trainer's targets over a whole recording (`conv_note2label.py`), row-major `[frames, notes]`.
struct NFKHFTTargets {
    var frames: Int
    var onset: [Float]
    var offset: [Float]
    var multiPitch: [Float]
    var velocity: [Int32]

    /// - Parameter notes: what sounds, pedal included. A note outside the keyboard is left out.
    init(notes: [NFKMIDINote], configuration: NFKMLXHFTTransformerConfiguration) {
        let keys = configuration.notes, rate = Double(configuration.sampleRate) / Double(configuration.hopLength)
        let milliseconds = 1000 * Double(configuration.hopLength) / Double(configuration.sampleRate)
        // 50 ms on either side.
        let reach = Int(50 / milliseconds + 0.5)
        let ordered = notes.filter { (0 ..< keys).contains($0.pitch - configuration.lowestPitch) && $0.startSeconds >= 0 }
            .sorted { ($0.startSeconds, $0.pitch) < ($1.startSeconds, $1.pitch) }
        let latest = ordered.map(\.endSeconds).max() ?? 0
        frames = Int(latest * rate + 0.5) + 1
        onset = [Float](repeating: 0, count: frames * keys)
        offset = onset
        multiPitch = onset
        velocity = [Int32](repeating: 0, count: frames * keys)

        /// The target at `frame` for an event at `seconds`: 1 at the event, falling to 0 over `reach` frames.
        func height(_ frame: Int, _ seconds: Double) -> Float {
            Float(max(0, 1 - abs(Double(frame) * milliseconds - seconds * 1000) / (Double(reach) * milliseconds)))
        }
        var starts = [Int: Set<Double>]()
        for note in ordered {
            starts[note.pitch, default: []].insert(note.startSeconds)
        }
        for note in ordered {
            let key = note.pitch - configuration.lowestPitch
            let first = Int(note.startSeconds * rate + 0.5), last = Int(note.endSeconds * rate + 0.5)
            for frame in first ... first + reach where frame < frames {
                let index = frame * keys + key
                onset[index] = max(onset[index], height(frame, note.startSeconds))
                if onset[index] >= 0.5 {
                    velocity[index] = Int32(note.velocity)
                }
            }
            // Before its onset a note takes a velocity only where no earlier note has one.
            for step in 1 ... reach where first - step >= 0 {
                let index = (first - step) * keys + key
                onset[index] = max(onset[index], height(first - step, note.startSeconds))
                if onset[index] >= 0.5, velocity[index] == 0 {
                    velocity[index] = Int32(note.velocity)
                }
            }
            for frame in first ..< max(first, last + 1) {
                multiPitch[frame * keys + key] = 1
            }
            // A note that ends where its key is struck again has no offset.
            guard !starts[note.pitch]!.contains(note.endSeconds) else { continue }
            for frame in max(0, last - reach) ... last + reach where frame < frames {
                let index = frame * keys + key
                offset[index] = max(offset[index], height(frame, note.endSeconds))
            }
        }
    }
}

extension NFKMLXHFTTransformer {

    /// The trainer's settings. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-4
    public static let referenceDropout: Float = 0.1
    public static let referenceSegmentStride = 16

    // MARK: - Data

    /// A performance's notes from a Standard MIDI File, each lasting as long as it sounds under the sustain pedal.
    ///
    /// @discussion `NFKMIDISequence`'s own reader ends a note where its key is released. A recording of a pedaled piano sounds on,
    /// and the model learns what sounds. Introduced in InferKit 0.4.0.
    @objc(soundingNotesFromStandardMIDIFileData:error:)
    public static func soundingNotes(standardMIDIFileData data: Data) throws -> NFKMIDISequence {
        NFKMIDISequence(notes: try NFKHFTPerformance.notes(data))
    }

    /// Cuts a recording and its notes into training segments, one every `stride` frames.
    ///
    /// @discussion `net` supplies the log-mel front end and the geometry. A segment is 128 frames of 16 ms with 32 frames of context
    /// on either side; past the recording's ends the context is silence. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - net: the network the segments are for.
    ///   - samples: the recording, mono.
    ///   - sampleRate: its rate. Another rate than 16 kHz is resampled as inference resamples it.
    ///   - notes: what sounds in the recording, in seconds from its start. ``soundingNotes(standardMIDIFileData:)`` reads them from a
    ///     pedaled performance.
    ///   - stride: frames between segments. The trainer cuts every 16, so segments overlap.
    public static func trainingExamples(_ net: NFKMLXHFTTransformerNet, samples: [Float], sampleRate: Int, notes: NFKMIDISequence,
                                        stride: Int = referenceSegmentStride) throws -> [NFKMLXHFTTransformerExample] {
        guard !samples.isEmpty, sampleRate > 0, stride > 0 else {
            throw NFKMLXError.trainingDataMismatch("a recording holds samples at a rate above 0, cut at a stride above 0")
        }
        let matched = NFKMLXAudioRate.matched(samples, from: sampleRate, to: net.configuration.sampleRate)
        return try segments(feature: net.frontEnd(matched), targets: NFKHFTTargets(notes: notes.notes, configuration: net.configuration),
                            configuration: net.configuration, stride: stride)
    }

    static func segments(feature: MLXArray, targets: NFKHFTTargets, configuration c: NFKMLXHFTTransformerConfiguration,
                         stride: Int) throws -> [NFKMLXHFTTransformerExample] {
        let frames = max(feature.dim(0), targets.frames)
        guard frames >= stride else {
            throw NFKMLXError.trainingDataMismatch("the recording holds \(frames) frames; a stride of \(stride) needs as many")
        }
        let silence = MLXArray(c.padValue)
        let tail = frames - feature.dim(0) + c.marginAfter + c.segmentFrames - 1
        let widths: [IntOrPair] = [IntOrPair((c.marginBefore, tail)), IntOrPair((0, 0))]
        let padded = MLX.padded(feature, widths: widths, mode: .constant, value: silence)
        let below: [IntOrPair] = [IntOrPair((0, frames - targets.frames + c.segmentFrames - 1)), IntOrPair((0, 0))]
        let shape = [targets.frames, c.notes]
        let onset = MLX.padded(MLXArray(targets.onset, shape), widths: below)
        let offset = MLX.padded(MLXArray(targets.offset, shape), widths: below)
        let sounding = MLX.padded(MLXArray(targets.multiPitch, shape), widths: below)
        let velocity = MLX.padded(MLXArray(targets.velocity, shape), widths: below)
        eval(padded, onset, offset, sounding, velocity)
        let context = c.marginBefore + c.segmentFrames + c.marginAfter
        return (0 ..< frames / stride).map { index in
            let start = index * stride, end = start + c.segmentFrames
            return NFKMLXHFTTransformerExample(spectrogram: padded[start ..< start + context].transposed(1, 0),
                                               onset: onset[start ..< end], offset: offset[start ..< end],
                                               multiPitch: sounding[start ..< end], velocity: velocity[start ..< end])
        }
    }

    // MARK: - The recipe

    /// Builds the network from a checkpoint, ready to fine-tune: a converted release, or a file `NFKMLXWeights.save` wrote.
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL) throws -> NFKMLXHFTTransformerNet {
        let net = makeNet()
        try loadWeights(into: net, from: weightsURL)
        return net
    }

    /// Fine-tunes hFT-Transformer on a consumer's own recordings, returning the loss from each step.
    ///
    /// The customization path is four calls: ``network(weightsURL:)`` to build,
    /// ``trainingExamples(_:samples:sampleRate:notes:stride:)`` for the segments, this to train, and `NFKMLXWeights.save` to write a
    /// checkpoint ``backend(weightsURL:)`` loads.
    ///
    /// The released weights are CC BY-NC-SA 4.0, and a model fine-tuned from them carries the same license.
    ///
    /// - Parameters:
    ///   - net: the network to train.
    ///   - examples: one batch per step. An error it throws ends the run.
    ///   - trainable: every weight, as the trainer does, or the decoder alone.
    ///   - objective: both levels at weight 1.
    ///   - optimizer: nil uses torch's Adam at `learningRate`.
    ///   - dropout: the rate while it trains; the net's own returns afterwards.
    ///   - steps: how many updates.
    ///   - clipGradientNorm: the trainer clips nothing.
    ///   - accumulationSteps: how many batches each update averages. The trainer's batch is 8 segments; 1 segment averaged over 8 has the
    ///     same gradient and holds one segment's activations at a time.
    ///   - learningRateSchedule: nil runs a constant rate with the reference optimizer.
    ///   - learningRate: the rate the optimizer starts from.
    ///   - seed: seeds the dropout masks.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread. Introduced in
    /// InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXHFTTransformerNet, examples: @escaping (Int) throws -> [NFKMLXHFTTransformerExample],
        trainable: NFKMLXHFTTransformerTrainable = .everything, objective: NFKMLXHFTTransformerObjective = .init(),
        optimizer: Optimizer? = nil, learningRate: Float = referenceLearningRate, dropout: Float = referenceDropout, steps: Int,
        seed: UInt64 = 0, clipGradientNorm: Float? = nil, accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        // The first batch is read before anything changes.
        let first = try arrays(examples(0), configuration: net.configuration)
        let rate = net.dropout
        net.dropout = dropout
        defer { net.dropout = rate }
        return try NFKMLXFineTune.run(
            net,
            freezing: { freeze(net, trainable: trainable) },
            optimizer: optimizer,
            reference: { NFKMLXReferenceOptimizers.l2Adam(learningRate: learningRate, weightDecay: 0) },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { step in step == 0 ? first : try arrays(examples(step), configuration: net.configuration) },
            loss: { net, arrays in loss(net, arrays, objective: objective) },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: observer)
    }

    /// The front end's window and filterbank are fixed transforms, which no run trains.
    private static func freeze(_ net: NFKMLXHFTTransformerNet, trainable: NFKMLXHFTTransformerTrainable) {
        net.unfreeze()
        net.frontEnd.freeze()
        if case .decoder = trainable {
            net.encoder.freeze()
        }
    }

    /// Five arrays an example: its spectrogram, onsets, offsets, sounding notes, and velocities.
    static func arrays(_ batch: [NFKMLXHFTTransformerExample], configuration c: NFKMLXHFTTransformerConfiguration) throws -> [MLXArray] {
        guard !batch.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a batch holds one segment or more")
        }
        let context = [c.melBins, c.marginBefore + c.segmentFrames + c.marginAfter], target = [c.segmentFrames, c.notes]
        for example in batch {
            let targets = [example.onset, example.offset, example.multiPitch, example.velocity]
            guard example.spectrogram.shape == context, targets.allSatisfy({ $0.shape == target }) else {
                throw NFKMLXError.trainingDataMismatch("a segment is \(context) with targets of \(target), not "
                                                      + "\(example.spectrogram.shape) with \(targets.map(\.shape))")
            }
        }
        return batch.flatMap { [$0.spectrogram, $0.onset, $0.offset, $0.multiPitch, $0.velocity] }
    }

    static func loss(_ net: NFKMLXHFTTransformerNet, _ arrays: [MLXArray], objective: NFKMLXHFTTransformerObjective) -> MLXArray {
        let losses = Swift.stride(from: 0, to: arrays.count, by: 5).map { start in
            objective(net, NFKMLXHFTTransformerExample(spectrogram: arrays[start], onset: arrays[start + 1], offset: arrays[start + 2],
                                                       multiPitch: arrays[start + 3], velocity: arrays[start + 4]))
        }
        return MLX.stacked(losses).mean()
    }

    // MARK: - Objective-C

    /// Fine-tunes a checkpoint on recordings and their notes and writes the result to `outputURL`, returning each step's loss.
    ///
    /// @discussion `backendWithWeightsURL:error:` loads the written file. The run reads the segments in a seeded order, reshuffled
    /// each pass. Blocking and minutes long; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: the converted release, or a file an earlier run wrote.
    ///   - audioURLs: the recordings, in any format Core Audio reads.
    ///   - notes: what sounds in each recording.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write, in a directory that exists.
    @objc(fineTuneWithWeightsURL:audioURLs:notes:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, audioURLs: [URL], notes: [NFKMIDISequence],
                                options: NFKMLXHFTTransformerFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        guard !audioURLs.isEmpty, audioURLs.count == notes.count else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune reads one recording or more and the notes of each: "
                                                  + "\(audioURLs.count) recordings, \(notes.count) sequences")
        }
        let net = try network(weightsURL: weightsURL)
        var examples = [NFKMLXHFTTransformerExample]()
        for (url, sequence) in zip(audioURLs, notes) {
            guard let clip = NFKMLXWaveFile.read(try Data(contentsOf: url)) else {
                throw NFKMLXError.trainingDataMismatch("\(url.lastPathComponent) is not audio Core Audio reads")
            }
            examples += try trainingExamples(net, samples: clip.samples, sampleRate: clip.sampleRate, notes: sequence,
                                             stride: options.segmentStride)
        }
        let sampler = NFKMLXBatchSampler(count: examples.count, batchSize: options.batchSize, seed: options.seed)
        let losses = try fineTune(
            net, examples: { step in sampler.indices(forStep: step).map { examples[$0] } },
            trainable: options.trainsDecoderOnly ? .decoder : .everything, learningRate: options.learningRate,
            dropout: options.dropout, steps: options.steps, seed: options.seed, accumulationSteps: options.accumulationSteps)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

/// The settings of an hFT-Transformer fine-tune run from Objective-C, at the trainer's defaults.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXHFTTransformerFineTuneOptions)
public final class NFKMLXHFTTransformerFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// How many segments each batch holds, and how many batches each update averages: together the trainer's 8.
    @objc public var batchSize = 1
    @objc public var accumulationSteps = 8
    /// Adam's rate.
    @objc public var learningRate: Float = 1e-4
    @objc public var dropout: Float = 0.1
    /// The frames between two segments.
    @objc public var segmentStride = 16
    /// Leaves the frequency encoder as released, which holds less memory.
    @objc public var trainsDecoderOnly = false
    /// Seeds the order of the segments and the dropout.
    @objc public var seed: UInt64 = 0
}
