//
//  NFKMLXHTDemucsTests.swift
//  InferKitMLXTests
//
//  Demucs v4: a spectrogram branch and a waveform branch joined by a cross-transformer. These
//  evaluate MLX arrays, so they skip without a Metal library for MLX (see Tools/mlx-metallib.sh).
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXHTDemucsTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    func testSeparateReturnsFourStereoStemsAtInputLength() throws {
        try requireMLXRuntime()
        let net = NFKMLXHTDemucs.makeNet(Self.tinyConfiguration())
        let stems = net.separate(Self.samples(8192), padsToTrainingSegment: false)
        eval(stems)
        XCTAssertEqual(stems.shape, [4, 2, 8192], "four stereo stems at the input length")
    }

    func testTheDefaultConfigurationIsTheReleasedMusicModel() {
        let configuration = NFKMLXHTDemucsConfiguration.htdemucs
        XCTAssertEqual(configuration.sources, 4)
        XCTAssertEqual(configuration.depth, 4)
        XCTAssertEqual(configuration.nFFT, 4096)
        XCTAssertEqual(configuration.hop, 1024, "the transform hops a quarter of its window")
        XCTAssertEqual(configuration.bottomChannels, 512, "the branches meet at the transformer's width")
        XCTAssertEqual(configuration.transformerLayers, 5)
    }

    func testAShortClipRunsAtTheTrainingSegmentAndComesBackTrimmed() throws {
        try requireMLXRuntime()
        var configuration = Self.tinyConfiguration()
        configuration.trainingSamples = 16384
        let net = NFKMLXHTDemucs.makeNet(configuration)
        let stems = net.separate(Self.samples(8192))
        eval(stems)
        XCTAssertEqual(stems.shape, [4, 2, 8192], "the padding to the training segment is trimmed back")
    }

    func testTheStagedTransformIsAsAccurateAsPocketFFT() throws {
        try requireMLXRuntime()
        let n = 4096
        let signal = (0 ..< n).map { Float(sin(Double($0) * 0.37) + 0.5 * cos(Double($0) * 1.91 + Double($0 % 7))) }
        let spectrum = NFKHTDemucsSpectrum.rfft(MLXArray(signal, [1, n]))
        eval(spectrum)
        let real = spectrum.realPart().asArray(Float.self), imaginary = spectrum.imaginaryPart().asArray(Float.self)
        var error = 0.0, norm = 0.0
        for k in 0 ... n / 2 {
            var re = 0.0, im = 0.0
            for (index, value) in signal.enumerated() {
                let angle = -2 * Double.pi * Double(k * index % n) / Double(n)
                re += Double(value) * cos(angle)
                im += Double(value) * sin(angle)
            }
            error += pow(Double(real[k]) - re, 2) + pow(Double(imaginary[k]) - im, 2)
            norm += re * re + im * im
        }
        // pocketfft, the reference's transform, sits near 1.2e-7 here; MLX's direct 4,096-point GPU kernel near 6.9e-7.
        XCTAssertLessThan(sqrt(error / norm), 3e-7)
        let restored = NFKHTDemucsSpectrum.irfft(spectrum, n: n)
        XCTAssertLessThan(abs(restored - MLXArray(signal, [1, n])).max().item(Float.self), 1e-5)
    }

    func testTheTransformInvertsToTheSignalItStartedFrom() throws {
        try requireMLXRuntime()
        let signal = (0 ..< 4096).map { sinf(Float($0) * 0.05) + 0.3 * sinf(Float($0) * 0.31) }
        let spectrum = NFKHTDemucsSpectrum.transform(MLXArray(signal, [1, signal.count]), nFFT: 256, hop: 64)
        let restored = NFKHTDemucsSpectrum.inverseTransform(spectrum, nFFT: 256, hop: 64,
                                                            length: signal.count)
        let error = zip(signal, restored[0].asArray(Float.self)).map { abs($0 - $1) }.max() ?? 1
        XCTAssertLessThan(error, 1e-4, "the windowed overlap-add reconstructs its own input")
    }

    func testACheckpointRoundTripReproducesTheSeparation() throws {
        try requireMLXRuntime()
        let trained = NFKMLXHTDemucs.makeNet(Self.tinyConfiguration())
        let pytorchLayout = Dictionary(uniqueKeysWithValues: trained.parameters().flattened()
            .map { key, value -> (String, MLXArray) in
                // A transposed convolution's axes rotate the other way, and the channel samplers are
                // linear layers here where the reference stores 1×1 convolutions.
                if key.hasSuffix("conv_tr.weight") {
                    return (key, value.ndim == 4 ? value.transposed(3, 0, 1, 2) : value.transposed(2, 0, 1))
                }
                if key.hasPrefix("channel_") && value.ndim == 2 {
                    return (key, value.expandedDimensions(axis: 2))
                }
                if value.ndim == 4 { return (key, value.transposed(0, 3, 1, 2)) }
                if value.ndim == 3 { return (key, value.transposed(0, 2, 1)) }
                return (key, value)
            })
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("htdemucs-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try save(arrays: pytorchLayout, url: url)

        let loaded = NFKMLXHTDemucs.makeNet(Self.tinyConfiguration())
        try NFKMLXHTDemucs.loadWeights(into: loaded, from: url)

        let input = Self.samples(8192)
        let expected = trained.separate(input, padsToTrainingSegment: false)
        let actual = loaded.separate(input, padsToTrainingSegment: false)
        eval(expected, actual)
        XCTAssertEqual(expected.asArray(Float.self), actual.asArray(Float.self))
    }

    func testTheRemapTranslatesTheReferenceKeys() {
        XCTAssertEqual(NFKMLXHTDemucs.remapReferenceKey("encoder.0.dconv.layers.1.3.weight"),
                       "encoder.0.dconv.layers.1.conv_out.weight")
        XCTAssertEqual(NFKMLXHTDemucs.remapReferenceKey("tdecoder.2.dconv.layers.0.6.scale"),
                       "tdecoder.2.dconv.layers.0.layer_scale.scale")
        XCTAssertEqual(NFKMLXHTDemucs.remapReferenceKey("crosstransformer.layers.3.cross_attn.in_proj_weight"),
                       "crosstransformer.cross_layers.1.attn.in_proj_weight")
        XCTAssertEqual(NFKMLXHTDemucs.remapReferenceKey("crosstransformer.layers_t.4.self_attn.out_proj.bias"),
                       "crosstransformer.self_layers_t.2.attn.out_proj.bias")
        XCTAssertEqual(NFKMLXHTDemucs.remapReferenceKey("freq_emb.embedding.weight"), "freq_emb.weight")
    }

    func testTheBackendWritesAWaveFilePerStem() throws {
        try requireMLXRuntime()
        let inputURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("htdemucs-in-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: inputURL) }
        try NFKMLXWaveFile.write(samples: (0 ..< 8192).map { sinf(Float($0) * 0.1) },
                                 sampleRate: 44100, to: inputURL)

        var configuration = Self.tinyConfiguration()
        configuration.trainingSamples = 8192
        let backend = NFKMLXHTDemucsBackend(net: NFKMLXHTDemucs.makeNet(configuration))
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: NFKAudioAsset(
            fileURL: inputURL, durationSeconds: 0, sampleRate: 44100, channelCount: 1)])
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
        let (wave, channels) = try NFKMLXDemucsTests.stereoWave(frames: 300, sampleRate: 44100)
        let configuration = Self.segmentedConfiguration()
        let net = NFKMLXHTDemucs.makeNet(configuration)
        let result = try NFKMLXHTDemucsBackend(net: net).runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))

        let forward = { (mix: MLXArray) in net.separate(mix, padsToTrainingSegment: false) }
        let stereo = NFKMLXHTDemucsBackend.separate(channels, configuration: configuration, forward: forward)
        let mix = try XCTUnwrap(NFKMLXWaveFile.read(wave)).samples
        let mono = NFKMLXHTDemucsBackend.separate([mix, mix], configuration: configuration, forward: forward)
        for (index, name) in ["drums", "bass", "other", "vocals"].enumerated() {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url)))
            XCTAssertEqual(written.channels, 2)
            let expected = stereo.interleaved(source: index)
            let fromMono = mono.interleaved(source: index)
            XCTAssertLessThan(NFKMLXDemucsTests.worstDifference(written.samples, expected), 2.0 / 32767,
                              "\(name) from the file's channels")
            XCTAssertGreaterThan(NFKMLXDemucsTests.worstDifference(written.samples, fromMono), 16.0 / 32767,
                                 "\(name) is not the mono mix's")
        }
    }

    // A track longer than the training segment is separated as `apply_model` separates it: standardized,
    // in training-length segments every three quarters of a segment, each a forward of the training length
    // with the track around it, blended by the triangular weight.
    func testATrackLongerThanTheTrainingSegmentIsSeparatedInSegments() throws {
        try requireMLXRuntime()
        let (wave, channels) = try NFKMLXDemucsTests.stereoWave(frames: 700, sampleRate: 44100)
        let configuration = Self.segmentedConfiguration()
        let net = NFKMLXHTDemucs.makeNet(configuration)
        let result = try NFKMLXHTDemucsBackend(net: net).runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))

        var forwards: [Int] = []
        let stems = NFKMLXHTDemucsBackend.separate(channels, configuration: configuration) { mix in
            forwards.append(mix.dim(1))
            return net.separate(mix, padsToTrainingSegment: false)
        }
        XCTAssertEqual(forwards, [512, 512], "segments start at 0 and 384")
        for (index, name) in ["drums", "bass", "other", "vocals"].enumerated() {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url))).samples
            XCTAssertEqual(written.count, 2 * 700)
            XCTAssertLessThan(NFKMLXDemucsTests.worstDifference(written, stems.interleaved(source: index)), 2.0 / 32767, name)
        }
    }

    // `apply_model` with `shifts` against the v4 reference, run with scripted models at a rate of 400
    // (`max_shift` 200), a 1,000-sample segment, and `random.randint` replaced by the listed draws. Model
    // `m` returns `scales · (x + 0.01 · position)` over the segment. Each shifted pass covers the whole
    // track, and each model of a bag draws its own shifts in turn. The values are source 1 channel 0, then
    // source 0 channel 1, at the start, a third, the middle, and the end.
    func testShiftedPassesAverageAsTheV4ReferencesApplyModel() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXHTDemucsConfiguration.htdemucs
        configuration.sources = 2
        configuration.sampleRate = 400
        configuration.trainingSamples = 1000
        func scripted(_ scales: [Float], _ weights: [Float]) -> NFKMLXHTDemucsModel {
            NFKMLXHTDemucsModel(forward: { x in
                let position = MLXArray((0 ..< x.dim(1)).map { Float($0) * 0.01 })
                return stacked([(x + position) * scales[0], (x + position) * scales[1]], axis: 0)
            }, weights: weights)
        }
        let single = [scripted([1, 2], [1, 1])]
        let bag = [scripted([1, 2], [1, 0.5]), scripted([3, -1], [0.25, 1])]
        let cases: [(models: [NFKMLXHTDemucsModel], length: Int, shifts: Int, draws: [Int], values: [Float])] = [
            (single, 2500, 2, [37, 200], [0.531543, 0.565426, 1.227597, 3.441498, 6.874306, 6.888907,
                                          1.021250, 1.024952, 2.240976, 2.740510, 2.595231, 2.582513]),
            (single, 700, 3, [0, 199, 120], [1.306594, 1.340308, 3.328744, 2.032924, 6.694617, 6.670174,
                                             1.458576, 1.462193, 2.152265, 2.236055, 2.839815, 2.834696]),
            (bag, 1700, 2, [150, 3, 64, 200], [0.292643, 0.292643, 0.238260, 0.030956, 0.122729, 0.122729,
                                               1.465111, 1.470235, 3.975102, 2.604737, 3.349802, 3.336336]),
        ]
        for testCase in cases {
            let length = testCase.length
            let mix: [[Float]] = [(0 ..< length).map { Float(sin(0.013 * Double($0))) },
                                  (0 ..< length).map { Float(0.5 * cos(0.031 * Double($0)) + 0.2) }]
            var taken = 0
            let shifts = NFKMLXDemucsShifts(count: testCase.shifts, sampleRate: 400, scope: .wholeTrack) { maximum in
                XCTAssertEqual(maximum, 200)
                defer { taken += 1 }
                return testCase.draws[taken]
            }
            let stems = NFKMLXHTDemucsBackend.separate(mix, configuration: configuration, models: testCase.models,
                                                       shifts: shifts)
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
    // drawn shifts. A rate of 400 keeps the shifts to 200 samples, and a draw of 150 keeps the shifted
    // track inside one segment.
    func testTheShiftsParameterAveragesShiftedSeparations() throws {
        try requireMLXRuntime()
        var configuration = Self.segmentedConfiguration()
        configuration.sampleRate = 400
        let (wave, channels) = try NFKMLXDemucsTests.stereoWave(frames: 300, sampleRate: 400)
        let net = NFKMLXHTDemucs.makeNet(configuration)
        var taken = 0
        let backend = NFKMLXHTDemucsBackend(net: net) { _ in
            taken += 1
            return 150
        }
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: wave], parameters: [NFKMLXDemucsParameterKey.shifts: 1])
        let result = try backend.runInference(for: request)
        XCTAssertEqual(taken, 1)

        var forwards: [Int] = []
        let model = NFKMLXHTDemucsModel(forward: { mix in
            forwards.append(mix.dim(1))
            return net.separate(mix, padsToTrainingSegment: false)
        }, weights: [1, 1, 1, 1])
        let shifts = NFKMLXDemucsShifts(count: 1, maximum: 200, scope: .wholeTrack) { _ in 150 }
        let stems = NFKMLXHTDemucsBackend.separate(channels, configuration: configuration, models: [model], shifts: shifts)
        XCTAssertEqual(forwards, [512], "the shifted track spans 350 samples, one segment")
        for (index, name) in ["drums", "bass", "other", "vocals"].enumerated() {
            let stem = try XCTUnwrap(result.output(forKey: name) as? NFKAudioAsset, "\(name) stem")
            let url = try XCTUnwrap(stem.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url))).samples
            XCTAssertEqual(written.count, 2 * 300)
            XCTAssertLessThan(NFKMLXDemucsTests.worstDifference(written, stems.interleaved(source: index)), 2.0 / 32767, name)
        }
    }

    /// The released geometry at a size a test can run: the same two branches, cross-transformer, and
    /// four depths, over a short transform and narrow channels.
    static func tinyConfiguration() -> NFKMLXHTDemucsConfiguration {
        var configuration = NFKMLXHTDemucsConfiguration.htdemucs
        configuration.channels = 8
        configuration.nFFT = 1024
        configuration.bottomChannels = 32
        configuration.transformerHeads = 2
        configuration.transformerHidden = 64
        configuration.trainingSamples = 8192
        return configuration
    }

    /// The fewest layers the network builds with, one depth over a 64-point transform and one bottleneck
    /// layer, trained on 512 samples: for the tests that run the segmented separation several times.
    static func segmentedConfiguration() -> NFKMLXHTDemucsConfiguration {
        var configuration = tinyConfiguration()
        configuration.depth = 1
        configuration.nFFT = 64
        configuration.transformerLayers = 1
        configuration.trainingSamples = 512
        return configuration
    }

    static func samples(_ count: Int) -> MLXArray {
        let values = (0 ..< (2 * count)).map { Float(($0 * 13) % 100) / 100 - 0.5 }
        return values.withUnsafeBufferPointer { MLXArray($0, [2, count]) }
    }
}
