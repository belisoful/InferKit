//
//  NFKMLXAudioClipBackendTests.swift
//  InferKitMLXTests
//
//  The speech enhancers' and recognizers' backends on the clips an app sends: a stereo clip at another
//  rate, a silent clip, and clips a few milliseconds long. Small random-weight networks run through
//  `runInference`, and the written file is compared with the network's own output on the resampled mix.
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXAudioClipBackendTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private static func tone(_ samples: Int) -> [Float] {
        (0 ..< samples).map { 0.4 * sinf(Float($0) * 0.1) }
    }

    /// Runs `clip` through `backend` and returns the samples of the mono file it wrote at `rate`.
    private func run(_ backend: any NFKInferenceBackend, clip: Data, rate: Int, file: StaticString = #filePath,
                     line: UInt = #line) throws -> [Float] {
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: clip]))
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset, file: file, line: line)
        let url = try XCTUnwrap(asset.fileURL, file: file, line: line)
        defer { try? FileManager.default.removeItem(at: url) }
        let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url)), file: file, line: line)
        XCTAssertEqual(written.sampleRate, rate, file: file, line: line)
        XCTAssertEqual(written.channels, 1, file: file, line: line)
        XCTAssertEqual(asset.sampleRate, Double(rate), file: file, line: line)
        XCTAssertEqual(asset.channelCount, 1, file: file, line: line)
        let seconds = Double(written.samples.count) / Double(rate)
        XCTAssertEqual(asset.durationSeconds, seconds, accuracy: 1e-9, file: file, line: line)
        return written.samples
    }

    /// Runs a stereo 44.1 kHz clip, a silent clip, and a 5 ms clip, each compared with `expected` on the
    /// clip's mono mix. `length` is the output's sample count for a clip of that many samples at `rate`.
    private func check(_ backend: any NFKInferenceBackend, rate: Int, length: (Int) -> Int,
                       expected: ([Float], Int) -> [Float], file: StaticString = #filePath, line: UInt = #line) throws {
        let stereo = try NFKMLXDemucsTests.stereoWave(frames: 4410, sampleRate: 44100).data
        let silent = NFKMLXWaveFile.data(samples: [Float](repeating: 0, count: rate / 10), sampleRate: rate)
        let short = NFKMLXWaveFile.data(samples: Self.tone(rate / 200), sampleRate: rate)
        for (name, clip) in [("stereo", stereo), ("silent", silent), ("5 ms", short)] {
            let mix = try XCTUnwrap(NFKMLXWaveFile.read(clip), name, file: file, line: line)
            let resampled = NFKMLXAudioRate.matched(mix.samples, from: mix.sampleRate, to: rate).count
            let written = try run(backend, clip: clip, rate: rate, file: file, line: line)
            XCTAssertEqual(written.count, length(resampled), name, file: file, line: line)
            let difference = NFKMLXDemucsTests.worstDifference(written, expected(mix.samples, mix.sampleRate))
            XCTAssertLessThan(difference, 2.0 / 32767, name, file: file, line: line)
        }
    }

    private func assertRefused(_ backend: any NFKInferenceBackend, samples: Int, rate: Int, naming minimum: Int,
                               file: StaticString = #filePath, line: UInt = #line) {
        let clip = NFKMLXWaveFile.data(samples: Self.tone(samples), sampleRate: rate)
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: clip])
        XCTAssertThrowsError(try backend.runInference(for: request), file: file, line: line) { error in
            XCTAssertEqual((error as NSError).domain, NFKInferenceErrorDomain, file: file, line: line)
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceUnsupported.rawValue,
                           file: file, line: line)
            XCTAssertTrue(error.localizedDescription.contains("at least \(minimum) "), error.localizedDescription,
                          file: file, line: line)
        }
    }

    // MARK: Enhancers

    func testCMGANAnswersStereoSilentAndShortClips() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXCMGANConfiguration()
        configuration.channels = 8
        configuration.heads = 2
        configuration.blockCount = 1
        let net = NFKMLXCMGAN.makeNet(configuration)
        try check(NFKMLXCMGANBackend(net: net, identifier: "cmgan-test"), rate: 16_000, length: { $0 }) { mix, rate in
            let matched = NFKMLXAudioRate.matched(mix, from: rate, to: 16_000)
            return NFKMLXCMGANBackend.enhance(matched, net: net).reshaped([-1]).asArray(Float.self)
        }
    }

    func testFRCRNAnswersStereoSilentAndShortClips() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXFRCRNConfiguration()
        configuration.channels = 8
        let net = NFKMLXFRCRN.makeNet(configuration)
        try check(NFKMLXFRCRNBackend(net: net, identifier: "frcrn-test"), rate: 16_000, length: { $0 }) { mix, rate in
            NFKMLXFRCRNBackend.restore(mix, sampleRate: rate, net: net)
        }
    }

    func testMetricGANPlusAnswersStereoSilentAndShortClips() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXMetricGANPlusConfiguration()
        configuration.hiddenSize = 8
        configuration.projectionSize = 8
        configuration.layerCount = 1
        let net = NFKMLXMetricGANPlus.makeNet(configuration)
        let backend = NFKMLXMetricGANPlusBackend(net: net, identifier: "metricgan-test")
        try check(backend, rate: 16_000, length: { $0 }) { mix, rate in
            let matched = NFKMLXAudioRate.matched(mix, from: rate, to: 16_000)
            return NFKMLXMetricGANPlusBackend.enhance(matched, net: net).reshaped([-1]).asArray(Float.self)
        }
        // The reference normalizes to the clip's peak, and a silent clip has none.
        let tone = try run(backend, clip: NFKMLXWaveFile.data(samples: Self.tone(1600), sampleRate: 16_000), rate: 16_000)
        XCTAssertEqual(tone.map { abs($0) }.max() ?? 0, 1, accuracy: 1e-3)
        let silence = [Float](repeating: 0, count: 1600)
        XCTAssertEqual(try run(backend, clip: NFKMLXWaveFile.data(samples: silence, sampleRate: 16_000), rate: 16_000), silence)
    }

    func testMossFormer2SRAnswersStereoSilentAndShortClips() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXMossFormer2SRConfiguration()
        configuration.initialChannel = 32
        configuration.backbone.numBlocks = 1
        let net = NFKMLXMossFormer2SRFactory.makeNet(configuration)
        let backend = NFKMLXMossFormer2SRBackend(net: net, identifier: "mossformer2-sr-test")
        // The generator writes whole 256-sample frames, and the clip's own length bounds the output.
        let length: (Int) -> Int = { $0 < 256 ? $0 : $0 / 256 * 256 }
        try check(backend, rate: 48_000, length: length) { mix, rate in
            net.enhance(NFKMLXAudioRate.matched(mix, from: rate, to: 48_000))
        }
        XCTAssertEqual(try run(backend, clip: NFKMLXWaveFile.data(samples: Self.tone(16), sampleRate: 48_000), rate: 48_000).count, 16)
        assertRefused(backend, samples: 15, rate: 48_000, naming: 16)
    }

    func testNUWave2AnswersStereoAndSilentClipsAndRefusesAShortOne() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXNUWave2Configuration()
        configuration.residualLayers = 1
        configuration.residualChannels = 16
        configuration.bsftChannels = 16
        configuration.positionEmbeddingDimension = 32
        configuration.positionEmbeddingChannels = 16
        configuration.schedule = [-2.6, 9.8]
        let net = NFKMLXNUWave2.makeNet(configuration)
        let backend = NFKMLXNUWave2Backend(net: net, identifier: "nuwave2-test")

        let (stereo, _) = try NFKMLXDemucsTests.stereoWave(frames: 4410, sampleRate: 44100)
        let mix = try XCTUnwrap(NFKMLXWaveFile.read(stereo))
        let written = try run(backend, clip: stereo, rate: 48_000)
        XCTAssertEqual(written.count, 4608, "4800 samples cut to whole 256-sample hops")
        let expected = NFKMLXNUWave2Backend.enhance(mix.samples, sampleRate: 44100, net: net, seed: 0)
        XCTAssertLessThan(NFKMLXDemucsTests.worstDifference(written, expected), 2.0 / 32767)

        let silent = NFKMLXWaveFile.data(samples: [Float](repeating: 0, count: 1600), sampleRate: 16_000)
        XCTAssertEqual(try run(backend, clip: silent, rate: 48_000).count, 4608)

        XCTAssertEqual(NFKMLXNUWave2Backend.minimumSamples(configuration), 768)
        let shortest = NFKMLXWaveFile.data(samples: Self.tone(256), sampleRate: 16_000)
        XCTAssertEqual(try run(backend, clip: shortest, rate: 48_000).count, 768)
        assertRefused(backend, samples: 80, rate: 16_000, naming: 768)
    }

    func testApolloRefusesAClipShorterThanItsWindow() throws {
        try requireMLXRuntime()
        let backend = NFKMLXApolloBackend(net: NFKMLXApollo.makeNet(), identifier: "apollo-test")
        assertRefused(backend, samples: 441, rate: 44_100, naming: 442)
        let shortest = NFKMLXWaveFile.data(samples: Self.tone(442), sampleRate: 44_100)
        XCTAssertEqual(try run(backend, clip: shortest, rate: 44_100).count, 442)
    }

    // MARK: Recognizers

    func testTheAudioTaggerRefusesAClipItsPoolingEmpties() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXAudioTaggerConfiguration(baseChannels: 1, embedding: 8, classCount: 6, topK: 3)
        XCTAssertEqual(configuration.minimumSamples, 9920, "32 frames, which five halvings leave as one")
        let backend = NFKMLXAudioTaggerBackend(net: NFKMLXAudioTagger.makeNet(configuration), identifier: "tagger-test", labels: nil)
        assertRefused(backend, samples: 9919, rate: 32_000, naming: 9920)
        let shortest = NFKMLXWaveFile.data(samples: Self.tone(9920), sampleRate: 32_000)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: shortest]))
        XCTAssertEqual(result.classifications?.count, 3)
    }

    func testCanaryRefusesAClipShorterThanOneFrame() throws {
        try requireMLXRuntime()
        assertRefused(NFKMLXCanary.backend(configuration: .tiny), samples: 159, rate: 16_000, naming: 160)
    }

    func testARecordingWhoseLastHourHoldsNoFrameReadsTheHoursBeforeIt() {
        let hour = 3600 * 16_000
        let hop = NFKMLXCanaryConfiguration.v2.encoderConfiguration.hopSamples
        func windows(_ samples: Int) -> [Range<Int>] {
            NFKMLXCanaryChunking.windows(totalSamples: samples, sampleRate: 16_000, minimumSamples: hop)
        }
        XCTAssertEqual(windows(hour + hop - 1), [0 ..< hour])
        XCTAssertEqual(windows(hour + hop), [0 ..< hour, hour ..< hour + hop])
    }

    func testTheWav2Vec2MinimumIsItsReceptiveField() {
        let configuration = NFKMLXWav2Vec2Configuration()
        XCTAssertEqual(configuration.minimumSamples, 400)
        XCTAssertEqual(configuration.frameCount(samples: 400), 1)
        XCTAssertGreaterThan(configuration.frameCount(samples: 390), 0,
                             "a truncating division reports a frame for a clip the convolutions cannot read")
    }

    func testWav2Vec2RefusesAClipShorterThanItsReceptiveField() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXWav2Vec2Configuration()
        configuration.hiddenSize = 32
        configuration.numHiddenLayers = 1
        configuration.numAttentionHeads = 4
        configuration.intermediateSize = 64
        configuration.convDimensions = [16, 16, 16]
        configuration.convKernels = [10, 3, 3]
        configuration.convStrides = [5, 2, 2]
        configuration.positionalConvKernel = 8
        configuration.positionalConvGroups = 4
        XCTAssertEqual(configuration.minimumSamples, 40)
        XCTAssertEqual(configuration.frameCount(samples: 39), 1)
        let net = NFKMLXWav2Vec2Net(configuration)
        net.train(false)
        let backend = NFKMLXWav2Vec2Backend(net: net, tokenizer: nil, identifier: "wav2vec2-test")
        assertRefused(backend, samples: 39, rate: 16_000, naming: 40)
        let shortest = NFKMLXWaveFile.data(samples: Self.tone(40), sampleRate: 16_000)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: shortest]))
        XCTAssertEqual((result.output(forKey: NFKOutputEmbedding) as? [NSNumber])?.count, 32)
    }
}
