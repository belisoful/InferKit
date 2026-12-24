//
//  NFKMLXSileroVADTests.swift
//  InferKitMLXTests
//
//  Silero VAD v6. The forward, segment decode, chunk assembly, and weight round-trip evaluate MLX
//  arrays, so they skip without a Metal library for MLX (see Tools/mlx-metallib.sh).
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXSileroVADTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func net() -> NFKMLXSileroVADNet {
        NFKMLXSileroVAD.makeNet(.v6)
    }

    func testParameterNamesFollowTheModuleLayout() throws {
        try requireMLXRuntime()
        let names = Set(net().parameters().flattened().map(\.0))
        for expected in ["encoder.stft.weight", "encoder.conv1.weight", "encoder.conv4.bias",
                         "decoder.rnn.Wx", "decoder.rnn.Wh", "decoder.rnn.bias",
                         "decoder.final.weight", "decoder.final.bias"] {
            XCTAssertTrue(names.contains(expected), "missing \(expected)")
        }
        // The STFT basis is a stored convolution, not the learned parameters plus a computed constant.
        XCTAssertFalse(names.contains("encoder.stft.bias"), "the STFT convolution carries no bias")
    }

    func testProbabilitiesAreOnePerChunkInRange() throws {
        try requireMLXRuntime()
        // 16000 samples pad up to 32 chunks of 512.
        let probabilities = net().speechProbabilities(Self.floats(samples: 16000), sampleRate: 16000)
        XCTAssertEqual(probabilities.count, 32, "one probability per 512-sample chunk, padded up")
        for probability in probabilities {
            XCTAssertGreaterThanOrEqual(probability, 0)
            XCTAssertLessThanOrEqual(probability, 1)
        }
    }

    func testChunkAssemblyCarriesContextAndReflectsTheRightPad() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXSileroVADConfiguration.v6
        let num = configuration.numSamples, ctx = configuration.contextSamples, pad = configuration.stftPadRight
        let rowIn = ctx + num, rowOut = rowIn + pad
        // A ramp, so every sample equals its own index and the context/reflection layout is checkable.
        let signal = (0 ..< 2 * num).map { Float($0) }
        let flat = NFKMLXSileroVADNet.chunkedInput(signal, configuration).reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(flat.count, 2 * rowOut)

        func value(chunk: Int, position: Int) -> Float { flat[chunk * rowOut + position] }

        // The first chunk's look-back context is zeros.
        for position in 0 ..< ctx {
            XCTAssertEqual(value(chunk: 0, position: position), 0, "the first chunk has no predecessor")
        }
        // The second chunk's context is the first chunk's final `ctx` samples.
        for i in 0 ..< ctx {
            XCTAssertEqual(value(chunk: 1, position: i), Float((num - ctx) + i),
                           "chunk 1's context is chunk 0's tail")
        }
        // The right pad reflects inward without repeating the edge sample.
        for i in 0 ..< pad {
            XCTAssertEqual(value(chunk: 0, position: rowIn + i), value(chunk: 0, position: rowIn - 2 - i),
                           "the right pad is a reflection")
        }
    }

    func testDetectionMergesChunksIntoOrderedSpans() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXSileroVADConfiguration.v6
        configuration.threshold = 0                          // keep every chunk, so the clip is one span
        let net = NFKMLXSileroVADNet(configuration)
        let segments = net.detect(Self.floats(samples: 8192), sampleRate: 16000)
        XCTAssertEqual(segments.count, 1, "a zero threshold merges the clip into a single span")
        let span = try XCTUnwrap(segments.first)
        XCTAssertEqual(span.startSeconds, 0, accuracy: 1e-6)
        XCTAssertGreaterThan(span.endSeconds, span.startSeconds)
    }

    func testASpanEndsAtTheClipRatherThanTheLastChunksPadding() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXSileroVADConfiguration.v6
        configuration.threshold = 0
        let net = NFKMLXSileroVADNet(configuration)
        // 8000 samples fill 15 chunks and part of a 16th, which is zero-padded to 8192.
        let span = try XCTUnwrap(net.detect(Self.floats(samples: 8000), sampleRate: 16000).first)
        XCTAssertEqual(span.endSeconds, 0.5, accuracy: 1e-9, "the span ends where the clip does")
    }

    /// The spans, in samples at 16 kHz, that the default timing builds from per-chunk probabilities.
    private static func spans(_ probabilities: [Float], tail: Int = 0, threshold: Float = 0.5,
                              minimumSpeech: Double = 0.25, minimumSilence: Double = 0.1) -> [[Int]] {
        var configuration = NFKMLXSileroVADConfiguration.v6
        configuration.minimumSpeechSeconds = minimumSpeech
        configuration.minimumSilenceSeconds = minimumSilence
        let timing = NFKMLXSileroVADNet(configuration).spanTiming(threshold: threshold)
        let samples = probabilities.count * 512 - tail
        let segments = NFKMLXSpeechSpans.hysteresis(probabilities, chunkSamples: 512, audioSamples: samples,
                                                    sampleRate: 16000, timing: timing, duration: Double(samples) / 16000)
        return segments.map { [Int(($0.startSeconds * 16000).rounded()), Int(($0.endSeconds * 16000).rounded())] }
    }

    private static func chunks(_ runs: [(Float, Int)]) -> [Float] {
        runs.flatMap { [Float](repeating: $0.0, count: $0.1) }
    }

    // Each expectation is what silero-vad's `get_speech_timestamps` returns for the same per-chunk
    // probabilities at its defaults, in samples.
    func testSpansFollowTheReferencesHysteresisDurationsAndPadding() throws {
        try requireMLXRuntime()
        // A dip that stays above the exit threshold (0.35) does not end a span.
        XCTAssertEqual(Self.spans(Self.chunks([(0.1, 10), (0.9, 20), (0.4, 10), (0.9, 10), (0.1, 10)])), [[4640, 26080]])
        // A silence shorter than 100 ms does not end a span; one that reaches it ends the span where it began.
        XCTAssertEqual(Self.spans(Self.chunks([(0.1, 10), (0.9, 20), (0.1, 4), (0.9, 20), (0.1, 10)])), [[4640, 28128]])
        XCTAssertEqual(Self.spans(Self.chunks([(0.1, 10), (0.9, 20), (0.1, 5), (0.9, 20), (0.1, 10)])),
                       [[4640, 15840], [17440, 28640]])
        // A span no longer than 250 ms is dropped.
        XCTAssertEqual(Self.spans(Self.chunks([(0.1, 10), (0.9, 7), (0.1, 10), (0.9, 9), (0.1, 10)])), [[13344, 18912]])
        // A span open at the end runs to the clip's end, and a span at the start is not padded before it.
        XCTAssertEqual(Self.spans(Self.chunks([(0.1, 3), (0.9, 20)]), tail: 200), [[1056, 11576]])
        XCTAssertEqual(Self.spans(Self.chunks([(0.9, 12), (0.1, 10)])), [[0, 6624]])
        // Two spans closer than two pads share the gap between them.
        XCTAssertEqual(Self.spans(Self.chunks([(0.1, 4), (0.9, 10), (0.1, 1), (0.9, 10), (0.1, 4)]),
                                  minimumSpeech: 0, minimumSilence: 0), [[1568, 7424], [7424, 13280]])
        // The exit threshold follows the speech threshold, 0.15 under it.
        XCTAssertEqual(Self.spans(Self.chunks([(0.1, 4), (0.35, 12), (0.2, 3), (0.1, 8)]), threshold: 0.3), [[1568, 10208]])
    }

    // Each span option a request sets replaces the configuration's value, and the rest keep it. The
    // durations reach the timing in samples at 16 kHz, and the exit threshold follows a requested speech
    // threshold unless the request sets it too.
    func testARequestSetsTheSpanTiming() throws {
        func timing(_ parameters: [String: Any]) throws -> NFKMLXSpeechSpans.Timing {
            try NFKMLXSileroVADBackend.spanTiming(NFKInferenceRequest(inputs: [:], parameters: parameters), configuration: .v6)
        }
        let defaults = try timing([:])
        XCTAssertEqual(defaults.threshold, 0.5)
        XCTAssertEqual(defaults.exitThreshold, 0.35, accuracy: 1e-6)
        XCTAssertEqual(defaults.minimumSpeechSamples, 4000, accuracy: 1e-6)
        XCTAssertEqual(defaults.minimumSilenceSamples, 1600, accuracy: 1e-6)
        XCTAssertEqual(defaults.padSamples, 480, accuracy: 1e-6)

        let set = try timing([NFKMLXVoiceActivityParameterKey.speechThreshold: 0.6,
                          NFKMLXVoiceActivityParameterKey.exitThreshold: 0.2,
                          NFKMLXVoiceActivityParameterKey.minimumSpeechSeconds: 0.5,
                          NFKMLXVoiceActivityParameterKey.minimumSilenceSeconds: 0.25,
                          NFKMLXVoiceActivityParameterKey.speechPadSeconds: 0.1])
        XCTAssertEqual(set.threshold, 0.6, accuracy: 1e-6)
        XCTAssertEqual(set.exitThreshold, 0.2, accuracy: 1e-6)
        XCTAssertEqual(set.minimumSpeechSamples, 8000, accuracy: 1e-6)
        XCTAssertEqual(set.minimumSilenceSamples, 4000, accuracy: 1e-6)
        XCTAssertEqual(set.padSamples, 1600, accuracy: 1e-6)

        XCTAssertEqual(try timing([NFKMLXVoiceActivityParameterKey.speechThreshold: 0.6]).exitThreshold, 0.45, accuracy: 1e-6)
        XCTAssertEqual(try timing([NFKMLXVoiceActivityParameterKey.speechPadSeconds: -1]).padSamples, 0)
    }

    // A span's confidence is the mean probability of its own chunks, before padding.
    func testASpansConfidenceIsTheMeanOfItsChunks() throws {
        try requireMLXRuntime()
        let probabilities = Self.chunks([(0.1, 10), (0.9, 10), (0.6, 10), (0.1, 10)])
        let timing = NFKMLXSileroVADNet(.v6).spanTiming(threshold: 0.5)
        let segments = NFKMLXSpeechSpans.hysteresis(probabilities, chunkSamples: 512, audioSamples: 40 * 512,
                                                    sampleRate: 16000, timing: timing, duration: 40 * 512 / 16000.0)
        XCTAssertEqual(segments.count, 1)
        XCTAssertEqual(try XCTUnwrap(segments.first).confidence, 0.75, accuracy: 1e-6)
    }

    func testASafetensorsCheckpointLoadsAndReproducesTheForward() throws {
        try requireMLXRuntime()
        let trained = net()
        // Save in PyTorch Conv1d layout (`[out, in, k]`), which the loader transposes back on load.
        let onDisk = Dictionary(uniqueKeysWithValues: trained.parameters().flattened().map { key, value -> (String, MLXArray) in
            value.ndim == 3 ? (key, value.transposed(0, 2, 1)) : (key, value)
        })
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("silero-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try save(arrays: onDisk, url: url)

        let loaded = net()
        try NFKMLXSileroVAD.loadWeights(into: loaded, from: url)

        let samples = Self.floats(samples: 4096)
        XCTAssertEqual(trained.speechProbabilities(samples, sampleRate: 16000),
                       loaded.speechProbabilities(samples, sampleRate: 16000),
                       "loaded weights reproduce the trained forward")
    }

    func testTheBackendReturnsSegments() throws {
        try requireMLXRuntime()
        let backend = try NFKMLXSileroVAD.backend(weightsURL: nil)
        let wave = NFKMLXWaveFile.data(samples: Self.floats(samples: 16000), sampleRate: 16000)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))
        XCTAssertNotNil(result.segments, "segments output present (possibly empty)")

        // Every chunk reaches a threshold of 0 and none reaches one above 1.
        func segments(_ threshold: Double) throws -> [NFKAudioSegment] {
            let request = NFKInferenceRequest(inputs: [NFKInputAudio: wave],
                                              parameters: [NFKMLXVoiceActivityParameterKey.speechThreshold: threshold,
                                                           NFKMLXVoiceActivityParameterKey.exitThreshold: 0])
            let result = try backend.runInference(for: request)
            return try XCTUnwrap(result.segments)
        }
        let whole = try segments(0)
        XCTAssertEqual(whole.count, 1)
        XCTAssertEqual(try XCTUnwrap(whole.first).startSeconds, 0)
        XCTAssertEqual(try XCTUnwrap(whole.first).endSeconds, 1, accuracy: 1e-3)
        XCTAssertEqual(try segments(1.1).count, 0)
    }

    func testAClipAtAnotherRateIsResampledRatherThanMisread() throws {
        try requireMLXRuntime()
        let net = net()
        let atModelRate = Self.tone(seconds: 0.5, rate: 16000)
        let atDoubleRate = Self.tone(seconds: 0.5, rate: 32000)

        let expected = net.speechProbabilities(atModelRate, sampleRate: 16000)
        let resampled = net.speechProbabilities(atDoubleRate, sampleRate: 32000)
        XCTAssertEqual(resampled.count, expected.count, "the resampled clip yields the same chunk count")

        let error = zip(expected, resampled).map { abs($0 - $1) }.reduce(0, +) / Float(max(expected.count, 1))
        XCTAssertLessThan(error, 0.05, "and the same speech probabilities, within resampling error")
    }

    func testSegmentTimesAreInSecondsOfTheCallersClip() throws {
        try requireMLXRuntime()
        let net = net()
        for rate in [16000, 32000] {
            let segments = net.detect(Self.tone(seconds: 1.0, rate: rate), sampleRate: rate)
            for segment in segments {
                XCTAssertGreaterThanOrEqual(segment.startSeconds, 0)
                XCTAssertLessThanOrEqual(segment.endSeconds, 1.0, "a one-second clip cannot span longer")
            }
        }
    }

    /// A voiced-like harmonic stack at a given rate, so the same sound exists at two sample rates.
    static func tone(seconds: Double, rate: Int) -> [Float] {
        let count = Int(seconds * Double(rate))
        return (0 ..< count).map { index in
            let t = Double(index) / Double(rate)
            var value = 0.0
            for harmonic in 1 ... 5 {
                value += 0.3 / Double(harmonic) * sin(2 * .pi * 150 * Double(harmonic) * t)
            }
            return Float(value)
        }
    }

    static func floats(samples: Int) -> [Float] {
        (0 ..< samples).map { sinf(Float($0) * 0.06) * 0.4 }
    }
}
