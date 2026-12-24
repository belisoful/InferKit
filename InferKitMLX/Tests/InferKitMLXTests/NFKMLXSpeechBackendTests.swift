//
//  NFKMLXSpeechBackendTests.swift
//  InferKitMLXTests
//
//  The WAV encoder and the backend contract need no GPU. The end-to-end synth evaluates an
//  MLXArray, so it skips without a Metal library for MLX (see Tools/mlx-metallib.sh).
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXSpeechBackendTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // MARK: WAV encoder (no MLX)

    func testWaveDataHasARIFFHeaderAndClampedSamples() {
        let data = NFKMLXWaveFile.data(samples: [0, 0.5, -2.0, 1.0], sampleRate: 24000)
        let bytes = [UInt8](data)
        XCTAssertEqual(String(bytes: bytes[0..<4], encoding: .ascii), "RIFF")
        XCTAssertEqual(String(bytes: bytes[8..<12], encoding: .ascii), "WAVE")
        XCTAssertEqual(String(bytes: bytes[36..<40], encoding: .ascii), "data")
        XCTAssertEqual(data.count, 44 + 4 * 2, "44-byte header + 4 Int16 samples")

        // The out-of-range -2.0 clamps to -1 (Int16 -32767) and 1.0 maps to Int16.max.
        let sampleBytes = Array(bytes[44...])
        let third = Int16(bitPattern: UInt16(sampleBytes[4]) | (UInt16(sampleBytes[5]) << 8))
        let fourth = Int16(bitPattern: UInt16(sampleBytes[6]) | (UInt16(sampleBytes[7]) << 8))
        XCTAssertEqual(third, -Int16.max)
        XCTAssertEqual(fourth, Int16.max)
    }

    func testWaveHeaderCarriesTheFormat() {
        let data = NFKMLXWaveFile.data(samples: [0, 0, 0], sampleRate: 16000, channels: 1)
        let bytes = [UInt8](data)
        let sampleRate = UInt32(bytes[24]) | (UInt32(bytes[25]) << 8) | (UInt32(bytes[26]) << 16) | (UInt32(bytes[27]) << 24)
        XCTAssertEqual(sampleRate, 16000)
        XCTAssertEqual(bytes[22], 1, "one channel")
        XCTAssertEqual(bytes[34], 16, "16 bits per sample")
    }

    // MARK: Contract (no MLX)

    func testTheBackendReportsIdentityAndReadiness() {
        let backend = NFKMLXSpeechBackend(identifier: "tts", isReady: false) { _, _ in MLXArray([Float]()) }
        XCTAssertEqual(backend.backendIdentifier, "tts")
        XCTAssertFalse(backend.isReady)
    }

    func testAnInferenceWithoutTextFails() {
        let backend = NFKMLXSpeechBackend { _, _ in MLXArray([Float(0)]) }
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: "no text"])))
    }

    func testPromptIsReadFromMessagesWhenNoPromptIsSet() {
        let request = NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": "hello"],
                                                                      ["role": "system", "content": "ignored"]]])
        XCTAssertEqual(NFKMLXSpeechBackend.text(from: request), "hello")
    }

    // MARK: End to end (needs MLX)

    func testToneSpeechWritesAPlayableWaveFile() throws {
        try requireMLXRuntime()
        NFKMLXReferenceModels.registerToneSpeech()
        let backend = try NFKMLXModelRegistry.backend(named: "tone-speech", weightsURL: nil)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"]))

        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        XCTAssertEqual(asset.sampleRate, 24000)
        XCTAssertEqual(asset.channelCount, 1)
        XCTAssertGreaterThan(asset.durationSeconds, 0)

        let url = try XCTUnwrap(asset.fileURL)
        defer { try? FileManager.default.removeItem(at: url) }
        let bytes = [UInt8](try Data(contentsOf: url))
        XCTAssertEqual(String(bytes: bytes[0..<4], encoding: .ascii), "RIFF", "a real WAV file on disk")
        XCTAssertGreaterThan(bytes.count, 44, "carries samples for 'hi' (2 characters)")
    }

    func testASampleRateParameterOverridesTheConfiguration() throws {
        try requireMLXRuntime()
        nonisolated(unsafe) var capturedRate = 0                 // set synchronously inside runInference, read after
        let backend = NFKMLXSpeechBackend(configuration: NFKMLXSpeechConfiguration(sampleRate: 24000)) { _, sampleRate in
            capturedRate = sampleRate                            // the closure generates at the requested rate
            return MLXArray([Float](repeating: 0, count: sampleRate / 100))
        }
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"],
                                          parameters: [NFKParameterSampleRate: 16000])
        let result = try backend.runInference(for: request)
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        XCTAssertEqual(capturedRate, 16000, "the request rate reaches the closure")
        XCTAssertEqual(asset.sampleRate, 16000, "and is written to the asset")

        let bytes = [UInt8](try Data(contentsOf: try XCTUnwrap(asset.fileURL)))
        defer { try? FileManager.default.removeItem(at: asset.fileURL!) }
        let headerRate = UInt32(bytes[24]) | (UInt32(bytes[25]) << 8) | (UInt32(bytes[26]) << 16) | (UInt32(bytes[27]) << 24)
        XCTAssertEqual(headerRate, 16000, "and to the WAV header")
    }

    func testAFixedRateModelIsResampledToTheRequestedRate() throws {
        try requireMLXRuntime()
        let tone = (0 ..< 24000).map { 0.4 * sinf(Float($0) * 0.05) }          // one second at 24 kHz
        nonisolated(unsafe) var capturedRate = 0
        let configuration = NFKMLXSpeechConfiguration(sampleRate: 24000, hasFixedRate: true)
        let backend = NFKMLXSpeechBackend(configuration: configuration) { _, sampleRate in
            capturedRate = sampleRate
            return MLXArray(tone)
        }
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"], parameters: [NFKParameterSampleRate: 48000])
        let asset = try XCTUnwrap(try backend.runInference(for: request).output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        let url = try XCTUnwrap(asset.fileURL)
        defer { try? FileManager.default.removeItem(at: url) }

        XCTAssertEqual(capturedRate, 24000, "the model generates at its own rate")
        XCTAssertEqual(asset.sampleRate, 48000)
        XCTAssertEqual(asset.durationSeconds, 1, accuracy: 0.001, "the speech keeps its length, so its pitch and speed")
        let written = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: url)))
        let expected = NFKMLXAudioRate.matched(tone, from: 24000, to: 48000)
        XCTAssertEqual(written.sampleRate, 48000)
        XCTAssertEqual(written.samples.count, expected.count)
        let worst = zip(written.samples, expected).map { abs($0 - $1) }.max() ?? 1
        XCTAssertLessThanOrEqual(worst, 1.0 / 32767 + 1e-6, "the generated waveform, resampled")
    }

    func testASampleRateOutsideTheRangeIsRefusedByName() {
        nonisolated(unsafe) var runs = 0
        let backend = NFKMLXSpeechBackend { _, _ in
            runs += 1
            return MLXArray([Float(0)])
        }
        for rate in [0, -1, 7999, 192_001, 1e9, Double.nan, .infinity] {
            let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"], parameters: [NFKParameterSampleRate: rate])
            XCTAssertThrowsError(try backend.runInference(for: request), "\(rate)") { error in
                XCTAssertTrue(error.localizedDescription.contains(NFKParameterSampleRate), error.localizedDescription)
            }
        }
        XCTAssertEqual(runs, 0, "the rate is checked before the model runs")
        for rate in [8000, 192_000] {
            let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"], parameters: [NFKParameterSampleRate: rate])
            XCTAssertEqual(try NFKMLXSpeechBackend.requestedSampleRate(of: request), rate)
        }
    }

    func testASpeechModelsFinishReasonReachesTheResult() throws {
        try requireMLXRuntime()
        for (reachedLimit, reason) in [(true, NFKFinishReasonLength), (false, NFKFinishReasonStop)] {
            let backend = NFKMLXSpeechBackend(identifier: "token-speech", configuration: NFKMLXSpeechConfiguration(),
                                              parameterKeys: [], outputKeys: [NFKOutputFinishReason]) { _, _, _ in
                NFKMLXSpeechRender(MLXArray([Float(0), 0.5]), reachedLimit: reachedLimit)
            }
            XCTAssertEqual(backend.supportedOutputKeys, [NFKOutputAudio, NFKOutputFinishReason])
            let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"]))
            XCTAssertEqual(result.output(forKey: NFKOutputFinishReason) as? String, reason)
            let url = try XCTUnwrap((result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)?.fileURL)
            try? FileManager.default.removeItem(at: url)
        }
        let plain = NFKMLXSpeechBackend { _, _ in MLXArray([Float(0)]) }
        XCTAssertEqual(plain.supportedOutputKeys, [NFKOutputAudio])
    }

    func testASynthesisWithNoSamplesFails() throws {
        try requireMLXRuntime()
        let backend = NFKMLXSpeechBackend { _, _ in MLXArray([Float]()) }
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"]))) { error in
            guard case .noOutput? = error as? NFKMLXError else {
                return XCTFail("\(error)")
            }
        }
    }

    func testTheShippedVoicesDeclareTheirNativeRate() {
        XCTAssertTrue(NFKMLXKokoro.speechConfiguration.hasFixedRate)
        XCTAssertEqual(NFKMLXKokoro.speechConfiguration.sampleRate, 24000)
        XCTAssertFalse(NFKMLXSpeechConfiguration().hasFixedRate, "a closure generates at the rate it is handed unless it says otherwise")
    }
}
