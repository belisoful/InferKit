//
//  NFKMLXDeepFilterNetChanges.swift
//  InferKitMLX
//
//  What a drawn DeepFilterNet3 example varies, as the reference's data set does: recordings are filtered and played at
//  other rates, some noises are synthesized, and some examples happen in a room.
//
//  The reference is Rikorose/DeepFilterNet at 7b14b89, `libDF/src/augmentations.rs` with the chances of `dataset.rs` and the
//  release's `config.ini`. The changes that configuration switches off are not here.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXFFT
import MLXRandom

/// The changes one recording takes.
struct NFKRecordingChanges {
    /// Whether the recording loses its constant offset.
    var centers = false
    /// A second-order filter: two feed-forward weights after a one, and two feedback weights after a one.
    var filter: (forward: (Double, Double), back: (Double, Double))?
    /// How many samples a second of the recording becomes.
    var rate: Int?
    /// The level that cuts the peaks, as a share of the loudest one.
    var ceiling: Float?

    static let sampleRate = 48_000
    /// The filter forgets its start by a factor of a million in this many samples.
    private static let settling = 64

    /// The draw for speech.
    static func speech(using generator: inout NFKMLXSplitMix64) -> NFKRecordingChanges {
        var changes = NFKRecordingChanges()
        changes.centers = generator.draws(0.25)
        changes.drawFilterAndRate(using: &generator)
        return changes
    }

    /// The draw for noise.
    static func noise(using generator: inout NFKMLXSplitMix64) -> NFKRecordingChanges {
        var changes = NFKRecordingChanges()
        changes.drawFilterAndRate(using: &generator)
        if generator.draws(0.1) {
            changes.ceiling = Float.random(in: 0.01 ... 0.5, using: &generator)
        }
        return changes
    }

    private mutating func drawFilterAndRate(using generator: inout NFKMLXSplitMix64) {
        if generator.draws(0.25) {
            func weight() -> Double { Double(Float.random(in: -0.375 ... 0.375, using: &generator)) }
            let back = (weight(), weight())
            filter = ((weight(), weight()), back)
        }
        if generator.draws(0.1) {
            rate = Self.rate(in: 0.9 ... 1.1, using: &generator)
        }
    }

    /// A rate within `range` of the recording's own, in steps of 500 so the two share a large divisor.
    static func rate(in range: ClosedRange<Double>, using generator: inout NFKMLXSplitMix64) -> Int {
        Int((Double.random(in: range, using: &generator) * Double(sampleRate) / 500).rounded()) * 500
    }

    /// How many samples of the recording `count` changed ones come from.
    func needed(for count: Int) -> Int {
        guard let rate else { return count }
        return (count * Self.sampleRate + rate - 1) / rate + 1
    }

    /// Up to `count` changed samples of the recording from `start`: fewer where it ends first.
    func callAsFunction(_ recording: [Float], from start: Int, count: Int) -> [Float] {
        let lead = filter == nil ? 0 : min(start, Self.settling)
        var samples = Array(recording[start - lead ..< min(start + needed(for: count), recording.count)])
        if centers {
            let mean = Float(recording.reduce(0) { $0 + Double($1) } / Double(recording.count))
            samples = samples.map { $0 - mean }
        }
        if let filter {
            samples = Array(Self.filtered(samples, forward: filter.forward, back: filter.back).dropFirst(lead))
        }
        if let rate {
            samples = NFKMLXAudioRate.matched(samples, from: Self.sampleRate, to: rate)
        }
        if let ceiling {
            let level = ceiling * samples.reduce(0) { max($0, abs($1)) }
            samples = samples.map { min(max($0, -level), level) }
        }
        return Array(samples.prefix(count))
    }

    /// The filter the reference runs: 64-bit sums over a 32-bit memory.
    static func filtered(_ samples: [Float], forward: (Double, Double), back: (Double, Double)) -> [Float] {
        var memory: (Float, Float) = (0, 0)
        return samples.map { sample in
            let input = Double(sample), output = input + Double(memory.0)
            memory.0 = Float(Double(memory.1) + (forward.0 * input - back.0 * output))
            memory.1 = Float(forward.1 * input - back.1 * output)
            return Float(output)
        }
    }
}

extension NFKMLXSplitMix64 {
    /// Whether something that happens this often happens now.
    mutating func draws(_ chance: Double) -> Bool {
        Double.random(in: 0 ..< 1, using: &self) < chance
    }
}

/// Noise made from random numbers.
enum NFKColoredNoise {

    /// `count` samples whose spectrum falls with the frequency to the power of half of `decay`: white at zero, pink at one,
    /// brown at two, and rising below zero. One second repeats.
    static func samples(decay: Float, level: Float, count: Int, seed: UInt64) -> [Float] {
        let second = NFKRecordingChanges.sampleRate, bins = second / 2 + 1
        let steps = MLXArray(0 ..< bins).asType(.float32) / Float(bins - 1)
        let slope = pow(1 + steps * (Float(bins).squareRoot() - 1), MLXArray(decay))
        // The reference's inverse transform does not divide by the length.
        let noise = irfft(rfft(MLXRandom.normal([second], key: MLXRandom.key(seed))) / slope, n: second) * Float(second)
        let drawn = (noise * (level / maximum(abs(noise).max(), 1))).asArray(Float.self)
        return (0 ..< count).map { drawn[$0 % second] }
    }

    /// The reference's draw, with the gain in decibels it mixes the noise at.
    static func draw(count: Int, using generator: inout NFKMLXSplitMix64) -> (samples: [Float], gain: Float) {
        let decay = Float.random(in: -2 ..< 2, using: &generator), level = Float.random(in: 0.01 ..< 0.95, using: &generator)
        let gains: [Float] = [-24, -12, -6, 0]
        return (samples(decay: decay, level: level, count: count, seed: generator.next()),
                gains[Int.random(in: 0 ..< gains.count, using: &generator)])
    }
}

/// A room, from the recording of an impulse in it.
struct NFKRoom {
    /// How much of the target is speech that never met the room.
    private static let dryShare: Float = 0.3
    /// The target keeps the reflections of the first 20 ms, and those after it fall by 60 dB in half a second.
    private static let early = 960, targetDecay = 0.5
    private static let sampleRate = Double(NFKRecordingChanges.sampleRate)

    let response: [Float]
    private let peak: Int

    /// Reads a response without a change.
    init?(_ response: [Float]) {
        self.init(response: response, decay: nil)
    }

    /// Reads a response as the reference's draw changes it: some play at 0.8 to 1.2 times their rate, and half fade sooner.
    init?(_ response: [Float], using generator: inout NFKMLXSplitMix64) {
        var changed = response
        if generator.draws(0.1) {
            changed = NFKMLXAudioRate.matched(response, from: NFKRecordingChanges.sampleRate,
                                              to: NFKRecordingChanges.rate(in: 0.8 ... 1.2, using: &generator))
        }
        self.init(response: changed, decay: generator.draws(0.5) ? Double.random(in: 0.2 ..< 1, using: &generator) : nil)
    }

    private init?(response: [Float], decay: Double?) {
        var high = -Float.infinity, peak = 0
        for (index, value) in response.enumerated() where value > high {
            (high, peak) = (abs(value), index)
        }
        let faded = decay.map { Self.faded(response, from: peak, decay: $0) } ?? response
        // Past the last sample within 80 dB of the peak there is only the recorder's noise.
        guard !faded.isEmpty, let last = faded.lastIndex(where: { abs($0) >= abs(faded[peak]) * 1e-4 }), faded[peak] != 0 else {
            return nil
        }
        self.peak = peak
        self.response = Self.leveled(Array(faded[...last]))
    }

    /// Lets the response fall by 60 dB more in `decay` seconds after `start`.
    private static func faded(_ response: [Float], from start: Int, decay: Double) -> [Float] {
        response.enumerated().map { index, value in
            index < start ? value : value * Float(Foundation.pow(10, -3 * Double(index - start) / (decay * sampleRate)))
        }
    }

    private static func leveled(_ response: [Float]) -> [Float] {
        let size = Float(response.reduce(0) { $0 + Double($1) * Double($1) }.squareRoot())
        return response.map { $0 / size }
    }

    /// The sound in the room, cut to its own length.
    func callAsFunction(_ sound: [Float]) -> [Float] {
        Self.convolved(sound, response)
    }

    /// The speech a network should answer with when it hears speech in the room: little of the room, at the level the speech
    /// has outside it.
    func target(for speech: [Float]) -> [Float] {
        let short = Self.leveled(Self.faded(response, from: peak + Self.early, decay: Self.targetDecay))
        let near = zip(speech, Self.convolved(speech, short)).map { Self.dryShare * $0 + (1 - Self.dryShare) * $1 }
        func size(_ samples: [Float]) -> Double {
            (samples.reduce(0) { $0 + Double($1) * Double($1) } / Double(max(samples.count, 1))).squareRoot()
        }
        let scale = Float(size(speech) / (size(near) + 1e-10))
        return near.map { $0 * scale }
    }

    private static func convolved(_ sound: [Float], _ response: [Float]) -> [Float] {
        var length = 1
        while length < sound.count + response.count - 1 {
            length *= 2
        }
        let product = rfft(MLXArray(sound), n: length) * rfft(MLXArray(response), n: length)
        return irfft(product, n: length)[0 ..< sound.count].asArray(Float.self)
    }
}
