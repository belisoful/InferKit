//
//  NFKMLXDemucsTests.swift
//  InferKitMLXTests
//
//  A time-domain separation U-Net. These evaluate MLX arrays, so they skip without a Metal library
//  for MLX (see Tools/mlx-metallib.sh).
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXDemucsTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    func testSeparateReturnsFourStereoStemsAtInputLength() throws {
        try requireMLXRuntime()
        let net = NFKMLXDemucs.makeNet(Self.tinyConfiguration())
        let stems = net.separate(Self.samples(1024))
        eval(stems)
        XCTAssertEqual(stems.shape, [1, 1024, 8], "four stereo stems at the input length")
    }

    func testTheDefaultConfigurationIsTheReleasedMusicModel() {
        let configuration = NFKMLXDemucsConfiguration()
        XCTAssertEqual(configuration.audioChannels, 2)
        XCTAssertEqual(configuration.depth, 6)
        XCTAssertEqual(configuration.context, 3, "the decoder mixes channels over three time steps")
        XCTAssertTrue(configuration.bidirectional, "the music bottleneck runs both directions")
        XCTAssertFalse(configuration.normalize, "the music model trains without input normalization")
    }

    func testACheckpointRoundTripReproducesTheSeparation() throws {
        try requireMLXRuntime()
        let trained = NFKMLXDemucs.makeNet(Self.tinyConfiguration())
        let pytorchLayout = Dictionary(uniqueKeysWithValues: trained.parameters().flattened().map { key, value -> (String, MLXArray) in
            if value.ndim == 4 { return (key, value.transposed(0, 3, 1, 2)) }
            if value.ndim == 3 { return (key, value.transposed(0, 2, 1)) }
            return (key, value)
        })
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("demucs-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try save(arrays: pytorchLayout, url: url)

        let loaded = NFKMLXDemucs.makeNet(Self.tinyConfiguration())
        try NFKMLXDemucs.loadWeights(into: loaded, from: url)

        let input = Self.samples(512)
        let expected = trained.separate(input)
        let actual = loaded.separate(input)
        eval(expected, actual)
        XCTAssertEqual(expected.asArray(Float.self), actual.asArray(Float.self))
    }

    func testTheBackendWritesAWaveFilePerStem() throws {
        try requireMLXRuntime()
        let inputURL = FileManager.default.temporaryDirectory.appendingPathComponent("demucs-in-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: inputURL) }
        try NFKMLXWaveFile.write(samples: (0 ..< 1024).map { sinf(Float($0) * 0.1) }, sampleRate: 16000, to: inputURL)

        let backend = NFKMLXDemucsBackend(net: NFKMLXDemucs.makeNet(Self.tinyConfiguration()))
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: NFKAudioAsset(fileURL: inputURL, durationSeconds: 0, sampleRate: 16000, channelCount: 1)])
        let result = try backend.runInference(for: request)
        for name in ["drums", "bass", "other", "vocals"] {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            XCTAssertEqual(stem.channelCount, 2, "\(name) keeps the model's stereo channels")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            XCTAssertNotNil(NFKMLXWaveFile.read(try Data(contentsOf: url)), "\(name) is a readable WAV")
        }
    }

    // A stereo file reaches the network as its own two channels. Each stem file holds the network's
    // separation of those channels, which the file's mono mix does not give.
    func testAStereoFileIsSeparatedFromItsOwnChannels() throws {
        try requireMLXRuntime()
        let (wave, channels) = try Self.stereoWave(frames: 1024, sampleRate: 44100)
        let net = NFKMLXDemucs.makeNet(Self.tinyConfiguration())
        let result = try NFKMLXDemucsBackend(net: net).runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))

        let stereo = net.separate(MLXArray(NFKMLXWaveFile.interleaved(channels), [1024, 2]))[0]
        let mono = net.separate(MLXArray(try XCTUnwrap(NFKMLXWaveFile.read(wave)).samples))[0]
        eval(stereo, mono)
        for (index, name) in ["drums", "bass", "other", "vocals"].enumerated() {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url)))
            XCTAssertEqual(written.channels, 2)
            let expected = stereo[0..., (2 * index) ..< (2 * index + 2)].asArray(Float.self)
            let fromMono = mono[0..., (2 * index) ..< (2 * index + 2)].asArray(Float.self)
            XCTAssertLessThan(Self.worstDifference(written.samples, expected), 2.0 / 32767, "\(name) from the file's channels")
            XCTAssertGreaterThan(Self.worstDifference(written.samples, fromMono), 16.0 / 32767, "\(name) is not the mono mix's")
        }
    }

    // A file at another rate is resampled to the 44.1 kHz the music model is trained at, channel by channel.
    // Each stem file holds the network's separation of the resampled channels, at 44.1 kHz.
    func testAFileAtAnotherRateIsResampledToTheModelsRate() throws {
        try requireMLXRuntime()
        let (wave, channels) = try Self.stereoWave(frames: 1024, sampleRate: 22050)
        let net = NFKMLXDemucs.makeNet(Self.tinyConfiguration())
        XCTAssertEqual(net.configuration.sampleRate, 44100)
        let result = try NFKMLXDemucsBackend(net: net).runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))

        let matched = channels.map { NFKMLXAudioRate.matched($0, from: 22050, to: 44100) }
        let stems = net.separate(MLXArray(NFKMLXWaveFile.interleaved(matched), [matched[0].count, 2]))[0]
        eval(stems)
        for (index, name) in ["drums", "bass", "other", "vocals"].enumerated() {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            XCTAssertEqual(stem.sampleRate, 44100)
            XCTAssertEqual(stem.durationSeconds, 1024.0 / 22050, accuracy: 0.001)
            let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url))).samples
            let expected = stems[0..., (2 * index) ..< (2 * index + 2)].asArray(Float.self)
            XCTAssertLessThan(Self.worstDifference(written, expected), 2.0 / 32767, name)
        }
    }

    /// A stereo WAV whose channels differ, and the 16-bit samples a backend reads from it, per channel.
    static func stereoWave(frames: Int, sampleRate: Int) throws -> (data: Data, channels: [[Float]]) {
        let left = (0 ..< frames).map { 0.4 * sinf(Float($0) * 0.1) }
        let right = (0 ..< frames).map { 0.3 * sinf(Float($0) * 0.37) }
        let data = NFKMLXWaveFile.data(samples: NFKMLXWaveFile.interleaved([left, right]), sampleRate: sampleRate, channels: 2)
        let file = try XCTUnwrap(NFKMLXWaveFile.readChannels(data))
        return (data, NFKMLXWaveFile.planar(file.samples, channels: 2))
    }

    /// The largest difference between a written file's samples and `expected`, which the writer clamps.
    static func worstDifference(_ written: [Float], _ expected: [Float]) -> Float {
        guard written.count == expected.count else { return .infinity }
        return zip(written, expected).map { abs($0 - max(-1, min(1, $1))) }.max() ?? 0
    }

    /// The released geometry at a size a test can run: same stereo, context, bottleneck, and resampler,
    /// two shallow blocks instead of six wide ones.
    static func tinyConfiguration() -> NFKMLXDemucsConfiguration {
        var configuration = NFKMLXDemucsConfiguration()
        configuration.baseChannels = 8
        configuration.depth = 2
        return configuration
    }

    static func samples(_ count: Int) -> MLXArray {
        let values = (0 ..< count).map { Float(($0 * 13) % 100) / 100 - 0.5 }
        return values.withUnsafeBufferPointer { MLXArray($0, [count]) }
    }
}
