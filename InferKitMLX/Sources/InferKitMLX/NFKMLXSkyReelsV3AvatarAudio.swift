//
//  NFKMLXSkyReelsV3AvatarAudio.swift
//  InferKitMLX
//
//  The SkyReels V3 talking avatar's speech front end (`avatar_preprocess.py`): the speech loudness-normalized to −23 LUFS
//  by pyloudnorm's BS.1770 meter, and chinese-wav2vec2-base's twelve hidden states at 25 frames a second, its
//  convolutional features linearly interpolated to the video's frames before the encoder reads them.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

/// The talking avatar's speech features.
enum NFKMLXSkyReelsV3AvatarAudio {
    /// The speech's sample rate and the video frame rate the features follow.
    static let sampleRate = 16000
    static let framesPerSecond = 25
    /// The loudness the speech is normalized to.
    static let targetLoudness = -23.0
    /// The shortest speech the preprocessing accepts, in seconds.
    static let minimumSeconds = 0.4

    // MARK: Loudness

    /// One biquad of pyloudnorm's K-weighting (`IIRfilter.generate_coefficients`, the RBJ cookbook forms), normalized by
    /// `a0`.
    static func coefficients(gain: Double, q: Double, cutoff: Double, rate: Double, highShelf: Bool)
        -> (b: [Double], a: [Double]) {
        let a = Foundation.pow(10, gain / 40), w0 = 2 * Double.pi * (cutoff / rate)
        let alpha = Foundation.sin(w0) / (2 * q), cosine = Foundation.cos(w0), root = a.squareRoot()
        let b0, b1, b2, a0, a1, a2: Double
        if highShelf {
            b0 = a * ((a + 1) + (a - 1) * cosine + 2 * root * alpha)
            b1 = -2 * a * ((a - 1) + (a + 1) * cosine)
            b2 = a * ((a + 1) + (a - 1) * cosine - 2 * root * alpha)
            a0 = (a + 1) - (a - 1) * cosine + 2 * root * alpha
            a1 = 2 * ((a - 1) - (a + 1) * cosine)
            a2 = (a + 1) - (a - 1) * cosine - 2 * root * alpha
        } else {
            b0 = (1 + cosine) / 2
            b1 = -(1 + cosine)
            b2 = (1 + cosine) / 2
            a0 = 1 + alpha
            a1 = -2 * cosine
            a2 = 1 - alpha
        }
        return ([b0 / a0, b1 / a0, b2 / a0], [1, a1 / a0, a2 / a0])
    }

    /// `x` through one biquad in direct form II transposed (`scipy.signal.lfilter`), each output rounded to float32 as
    /// the meter stores it back into its float32 buffer.
    static func filtered(_ x: [Float], b: [Double], a: [Double]) -> [Float] {
        var z1 = 0.0, z2 = 0.0
        return x.map { sample in
            let input = Double(sample)
            let output = b[0] * input + z1
            z1 = b[1] * input - a[1] * output + z2
            z2 = b[2] * input - a[2] * output
            return Float(output)
        }
    }

    /// The integrated loudness of mono `samples` in LUFS (`Meter(rate).integrated_loudness`: K-weighting, 400 ms blocks
    /// at 75 % overlap, the absolute gate at −70 LUFS and the relative gate 10 LU below the gated mean).
    static func integratedLoudness(_ samples: [Float], rate: Int = sampleRate) -> Double {
        let r = Double(rate)
        let shelf = coefficients(gain: 4, q: 1 / 2.0.squareRoot(), cutoff: 1500, rate: r, highShelf: true)
        let pass = coefficients(gain: 0, q: 0.5, cutoff: 38, rate: r, highShelf: false)
        let weighted = filtered(filtered(samples, b: shelf.b, a: shelf.a), b: pass.b, a: pass.a)
        let blockSeconds = 0.4, step = 0.25
        let duration = Double(samples.count) / r
        let blocks = Int(((duration - blockSeconds) / (blockSeconds * step)).rounded(.toNearestOrEven)) + 1
        let powers = (0 ..< max(blocks, 0)).map { j -> Double in
            let lower = Int(blockSeconds * (Double(j) * step) * r), upper = Int(blockSeconds * (Double(j) * step + 1) * r)
            let energy = weighted[min(lower, weighted.count) ..< min(upper, weighted.count)].reduce(0.0) {
                $0 + Double($1) * Double($1)
            }
            return energy / (blockSeconds * r)
        }
        let loudness = powers.map { -0.691 + 10 * log10($0) }
        func gatedMean(_ keep: (Double) -> Bool) -> Double {
            let kept = zip(powers, loudness).filter { keep($0.1) }.map(\.0)
            return kept.isEmpty ? .nan : kept.reduce(0, +) / Double(kept.count)
        }
        let relative = -0.691 + 10 * log10(gatedMean { $0 >= -70 }) - 10
        let gated = gatedMean { $0 > relative && $0 > -70 }
        return -0.691 + 10 * log10(gated.isNaN ? 0 : gated)
    }

    /// `samples` normalized to ``targetLoudness`` (`loudness_norm`): scaled by `10^((−23 − L) / 20)` in double precision,
    /// or returned as they are where the measured loudness is beyond ±100 LUFS (silence).
    static func loudnessNormalized(_ samples: [Float]) -> [Float] {
        let loudness = integratedLoudness(samples)
        guard abs(loudness) <= 100 else { return samples }
        let gain = Foundation.pow(10.0, (targetLoudness - loudness) / 20)
        return samples.map { Float(gain * Double($0)) }
    }

    // MARK: Features

    /// The speech features `[frames, layers, hidden]` of 16 kHz mono `samples` already loudness-normalized
    /// (`get_embedding`): `ceil(seconds · 25)` frames, wav2vec2's convolutional features interpolated linearly to them
    /// before the feature projection, and every encoder layer's output.
    static func embedding(_ samples: [Float], wav2vec2: NFKMLXWav2Vec2Net) -> MLXArray {
        let seconds = Double(samples.count) / Double(sampleRate)
        let frames = Int((seconds * Double(framesPerSecond)).rounded(.up))
        let input = NFKMLXWav2Vec2Processor.inputValues(samples, normalize: wav2vec2.configuration.normalizesInput)
        let features = wav2vec2.extractFeatures(input.asType(NFKReferenceRounding.parameterType(of: wav2vec2)))
        let resampled = NFKMLXWanS2VPipeline.interpolated(features, to: frames)
        let layers = wav2vec2.encode(wav2vec2.featureProjection(resampled), collecting: true).layers
        let embedding = stacked(layers.map { $0[0] }, axis: 1).asType(.float32)
        eval(embedding)
        return embedding
    }

    /// The windows `[count, 5, layers, hidden]` of the frames from `start`: each frame's features two frames either side
    /// of it, clamped to the track (`center_indices`).
    static func windows(_ embedding: MLXArray, start: Int, count: Int, window: Int = 5) -> MLXArray {
        let half = window / 2, last = embedding.dim(0) - 1
        var indices = [Int32]()
        for frame in start ..< start + count {
            for offset in -half ... half {
                indices.append(Int32(min(max(frame + offset, 0), last)))
            }
        }
        let gathered = embedding.take(MLXArray(indices), axis: 0)
        return gathered.reshaped([count, window, embedding.dim(1), embedding.dim(2)])
    }

    /// `embedding` extended to `length` frames by its last frames reversed, as a long clip pads its speech to whole
    /// segments.
    static func padded(_ embedding: MLXArray, to length: Int) -> MLXArray {
        let extra = length - embedding.dim(0)
        guard extra > 0 else { return embedding }
        let tail = embedding[(embedding.dim(0) - extra)...]
        let reversed = tail.take(MLXArray(Array((0 ..< Int32(extra)).reversed())), axis: 0)
        return concatenated([embedding, reversed], axis: 0)
    }
}
