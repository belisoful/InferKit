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
        let (wave, channels) = try Self.stereoWave(frames: 32, sampleRate: 44100)
        let net = NFKMLXDemucs.makeNet(Self.singleRecurrentLayerConfiguration())
        let result = try NFKMLXDemucsBackend(net: net).runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))

        let stereo = NFKMLXDemucsBackend.separate(channels, net: net)
        let mix = try XCTUnwrap(NFKMLXWaveFile.read(wave)).samples
        let mono = NFKMLXDemucsBackend.separate([mix, mix], net: net)
        for (index, name) in ["drums", "bass", "other", "vocals"].enumerated() {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url)))
            XCTAssertEqual(written.channels, 2)
            let expected = stereo.interleaved(source: index)
            let fromMono = mono.interleaved(source: index)
            XCTAssertLessThan(Self.worstDifference(written.samples, expected), 2.0 / 32767, "\(name) from the file's channels")
            XCTAssertGreaterThan(Self.worstDifference(written.samples, fromMono), 16.0 / 32767, "\(name) is not the mono mix's")
        }
    }

    // A file at another rate is resampled to the 44.1 kHz the music model is trained at, channel by channel.
    // Each stem file holds the network's separation of the resampled channels, at 44.1 kHz.
    func testAFileAtAnotherRateIsResampledToTheModelsRate() throws {
        try requireMLXRuntime()
        let (wave, channels) = try Self.stereoWave(frames: 64, sampleRate: 22050)
        let net = NFKMLXDemucs.makeNet(Self.singleRecurrentLayerConfiguration())
        XCTAssertEqual(net.configuration.sampleRate, 44100)
        let result = try NFKMLXDemucsBackend(net: net).runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))

        let matched = channels.map { NFKMLXAudioRate.matched($0, from: 22050, to: 44100) }
        let stems = NFKMLXDemucsBackend.separate(matched, net: net)
        for (index, name) in ["drums", "bass", "other", "vocals"].enumerated() {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            XCTAssertEqual(stem.sampleRate, 44100)
            XCTAssertEqual(stem.durationSeconds, 64.0 / 22050, accuracy: 0.001)
            let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url))).samples
            let expected = stems.interleaved(source: index)
            XCTAssertLessThan(Self.worstDifference(written, expected), 2.0 / 32767, name)
        }
    }

    // The backend separates the standardized mix, as `separate.py` does, and restores the level on the
    // stems. The network on the mix as given is a different separation.
    func testTheBackendSeparatesTheStandardizedMix() throws {
        try requireMLXRuntime()
        let (wave, channels) = try Self.stereoWave(frames: 32, sampleRate: 44100)
        let net = NFKMLXDemucs.makeNet(Self.singleRecurrentLayerConfiguration())
        let result = try NFKMLXDemucsBackend(net: net).runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))

        let (mean, deviation) = NFKMLXDemucsTrack.statistics(channels)
        let standardized = channels.map { channel in channel.map { ($0 - mean) / deviation } }
        let length = net.validLength(32)
        let input = NFKMLXDemucsTrack.padded(standardized, offset: 0, chunkLength: 32, to: length)
        let estimate = NFKMLXDemucsTrack.centerTrimmed(net.estimateStems(MLXArray(input, [2, length])), to: 32)
        let restored = estimate * deviation + mean
        let unstandardized = net.separate(MLXArray(NFKMLXWaveFile.interleaved(channels), [32, 2]))[0]
        eval(restored, unstandardized)
        for (index, name) in ["drums", "bass", "other", "vocals"].enumerated() {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url))).samples
            let expected = restored[index].transposed(1, 0).reshaped([-1]).asArray(Float.self)
            let asGiven = unstandardized[0..., (2 * index) ..< (2 * index + 2)].asArray(Float.self)
            XCTAssertLessThan(Self.worstDifference(written, expected), 2.0 / 32767, name)
            XCTAssertGreaterThan(Self.worstDifference(written, asGiven), 16.0 / 32767, "\(name) is not the unstandardized mix's")
        }
    }

    // `apply_model` at `split=True` and `separate.py`'s standardization, against the reference run with a
    // scripted network: two sources, source `s` returning `(s + 1) · (x + 0.01 · position)` over the
    // chunk's valid length. Each row is a track length and the samples the network adds to a chunk; the
    // values are source 1 channel 0, then source 0 channel 1, at the start, a third, the middle, and the end.
    func testATrackSeparatesAsTheReferencesApplyModel() throws {
        try requireMLXRuntime()
        let cases: [(length: Int, extra: Int, mean: Float, deviation: Float, values: [Float])] = [
            (2500, 11, 0.1109570, 0.3941719, [-0.071540, -0.037657, 2.544335, 2.838415, 3.673488, 3.670422,
                                              0.719709, 0.723410, 2.899345, 2.438968, 0.994824, 0.973270]),
            (700, 6, 0.2105586, 0.3857168, [-0.187416, -0.153702, 1.834734, 0.538914, 5.884448, 5.867688,
                                            0.711571, 0.715188, 1.405260, 1.489050, 2.434730, 2.433454]),
            (3000, 0, 0.1068011, 0.3886569, [-0.106801, -0.073029, 2.676818, 6.910906, 7.620581, 7.635775,
                                             0.700000, 0.703646, 1.629014, 2.697508, 3.236183, 3.254983]),
        ]
        for testCase in cases {
            let length = testCase.length
            let mix: [[Float]] = [(0 ..< length).map { Float(sin(0.013 * Double($0))) },
                                  (0 ..< length).map { Float(0.5 * cos(0.031 * Double($0)) + 0.2) }]
            let statistics = NFKMLXDemucsTrack.statistics(mix)
            XCTAssertEqual(statistics.mean, testCase.mean, accuracy: 1e-6, "length \(length)")
            XCTAssertEqual(statistics.deviation, testCase.deviation, accuracy: 1e-6, "length \(length)")
            let stems = NFKMLXDemucsTrack.separate(mix, sources: 2, segment: 1000, validLength: { $0 + testCase.extra }) { x in
                let position = MLXArray((0 ..< x.dim(1)).map { Float($0) * 0.01 })
                return stacked([x + position, (x + position) * 2], axis: 0)
            }
            XCTAssertEqual(stems.length, length)
            let picks = [0, 1, length / 3, length / 2, length - 2, length - 1]
            let actual = picks.map { stems.samples[(1 * 2 + 0) * length + $0] }
                + picks.map { stems.samples[(0 * 2 + 1) * length + $0] }
            for (value, expected) in zip(actual, testCase.values) {
                XCTAssertEqual(value, expected, accuracy: 2e-5, "length \(length)")
            }
        }
    }

    // `apply_model` at `split=True` and `shifts=2` against the v2 reference, run with the scripted network
    // above at a rate of 400 (`max_shift` 200) and its `random.randint` replaced by the listed draws. Each
    // segment draws its own two shifts, in order.
    func testShiftedSegmentsAverageAsTheV2ReferencesApplyModel() throws {
        try requireMLXRuntime()
        let cases: [(length: Int, extra: Int, draws: [Int], values: [Float])] = [
            (2500, 11, [37, 200, 0, 150, 91, 3, 120, 64],
             [0.570960, 0.604843, 3.301600, 3.823845, 4.527727, 4.523248,
              1.040959, 1.044660, 3.277978, 2.931683, 1.421942, 1.399683]),
            (700, 6, [0, 199], [0.587875, 0.621589, 2.610025, 1.314205, 6.659739, 6.642979,
                                1.099217, 1.102834, 1.792906, 1.876695, 2.822376, 2.821099]),
            (180, 0, [200, 5], [-0.248905, -0.221023, 1.270630, 1.762061, 1.558868, 1.543034,
                                0.791793, 0.792495, 0.205687, -0.092887, 0.820002, 0.831505]),
        ]
        for testCase in cases {
            let length = testCase.length
            let mix: [[Float]] = [(0 ..< length).map { Float(sin(0.013 * Double($0))) },
                                  (0 ..< length).map { Float(0.5 * cos(0.031 * Double($0)) + 0.2) }]
            var taken = 0
            let shifts = NFKMLXDemucsShifts(count: 2, sampleRate: 400, scope: .eachSegment) { maximum in
                XCTAssertEqual(maximum, 200)
                defer { taken += 1 }
                return testCase.draws[taken]
            }
            let stems = NFKMLXDemucsTrack.separate(mix, sources: 2, segment: 1000, validLength: { $0 + testCase.extra },
                                                   shifts: shifts) { x in
                let position = MLXArray((0 ..< x.dim(1)).map { Float($0) * 0.01 })
                return stacked([x + position, (x + position) * 2], axis: 0)
            }
            XCTAssertEqual(taken, testCase.draws.count, "length \(length)")
            let picks = [0, 1, length / 3, length / 2, length - 2, length - 1]
            let actual = picks.map { stems.samples[(1 * 2 + 0) * length + $0] }
                + picks.map { stems.samples[(0 * 2 + 1) * length + $0] }
            for (value, expected) in zip(actual, testCase.values) {
                XCTAssertEqual(value, expected, accuracy: 2e-5, "length \(length)")
            }
        }
    }

    // A request's shift count reaches the separation: the stems are those of the track averaged over the
    // drawn shifts, which differ from the unshifted separation. A rate of 64 keeps the shifts to 32 samples.
    func testTheShiftsParameterAveragesShiftedSeparations() throws {
        try requireMLXRuntime()
        var configuration = Self.singleRecurrentLayerConfiguration()
        configuration.sampleRate = 64
        let (wave, channels) = try Self.stereoWave(frames: 32, sampleRate: 64)
        let net = NFKMLXDemucs.makeNet(configuration)
        let draws = [5, 30]
        var taken = 0
        let backend = NFKMLXDemucsBackend(net: net) { _ in
            defer { taken += 1 }
            return draws[taken]
        }
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: wave], parameters: [NFKMLXDemucsParameterKey.shifts: 2])
        let result = try backend.runInference(for: request)
        XCTAssertEqual(taken, 2)

        var replayed = 0
        let shifts = NFKMLXDemucsShifts(count: 2, maximum: 32, scope: .eachSegment) { _ in
            defer { replayed += 1 }
            return draws[replayed]
        }
        let shifted = NFKMLXDemucsBackend.separate(channels, net: net, shifts: shifts)
        let unshifted = NFKMLXDemucsBackend.separate(channels, net: net)
        XCTAssertGreaterThan(zip(shifted.samples, unshifted.samples).map { abs($0 - $1) }.max() ?? 0, 1e-4)
        for (index, name) in ["drums", "bass", "other", "vocals"].enumerated() {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url))).samples
            XCTAssertLessThan(Self.worstDifference(written, shifted.interleaved(source: index)), 2.0 / 32767, name)
        }
    }

    // The triangular weight rises to 1 at the middle of a segment and falls back, as `apply_model` builds it.
    func testTheSegmentWeightIsTheReferencesTriangle() {
        let third = Float(1) / 3, twoThirds = Float(2) / 3
        let odd: [Float] = [third, twoThirds, 1, twoThirds, third]
        let even: [Float] = [0.5, 1, 1, 0.5]
        XCTAssertEqual(NFKMLXDemucsTrack.weights(segment: 5), odd)
        XCTAssertEqual(NFKMLXDemucsTrack.weights(segment: 4), even)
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

    /// ``tinyConfiguration()`` with one bidirectional recurrent layer, whose steps run one at a time, for the
    /// tests that separate a track several times.
    static func singleRecurrentLayerConfiguration() -> NFKMLXDemucsConfiguration {
        var configuration = tinyConfiguration()
        configuration.lstmLayers = 1
        return configuration
    }

    static func samples(_ count: Int) -> MLXArray {
        let values = (0 ..< count).map { Float(($0 * 13) % 100) / 100 - 0.5 }
        return values.withUnsafeBufferPointer { MLXArray($0, [count]) }
    }
}
