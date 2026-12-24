//
//  NFKMLXWanDancerBackendTests.swift
//  InferKitMLXTests
//
//  Wan-Dancer behind the InferKit contract, at a tiny random geometry: a picture, a prompt, and music run both
//  stages to a movie that carries the music, and a request missing one is refused before a stage loads.
//

import AVFoundation
import InferKit
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXWanDancerBackendTests: XCTestCase {

    private struct StageLoaded: Error {}

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil { NFKMLXGPU.clearCache() }
        super.tearDown()
    }

    /// One block a stage over the released token layout: the image branch reads 257 CLIP tokens, which a 224-pixel
    /// side of 14-pixel patches gives.
    private func tinyPipeline() -> NFKMLXWanDancerPipeline {
        let configuration = NFKMLXWanDancerConfiguration(
            dim: 24, heads: 2, layers: 1, ffnDim: 32, textDim: NFKMLXT5Configuration.tinyUMT5.dModel, freqDim: 16,
            imageDim: 16, musicInjectLayers: [0], musicWidth: 16, musicHeads: 2, musicFeedForward: 16, musicLayers: 1)
        var vae = NFKMLXWanVAEConfiguration.wan21
        vae.baseDim = 4
        vae.decoderBaseDim = 4
        vae.numResBlocks = 1
        let encoder = NFKMLXWanAnimateImageEncoderConfiguration(hiddenSize: 16, layers: 2, heads: 2, intermediateSize: 16)
        return NFKMLXWanDancerPipeline(net: NFKMLXWanDancerNet(configuration), vae: NFKMLXWanVideoVAENet(vae),
                                       latentsMean: MLXArray.zeros([16]), latentsStd: MLXArray.ones([16]),
                                       imageEncoder: NFKMLXWanAnimateImageEncoderNet(encoder))
    }

    private func generator(loading pipeline: @escaping () throws -> NFKMLXWanDancerPipeline) throws -> NFKMLXWanDancerGenerator {
        NFKMLXWanDancerGenerator(
            resident: false, segmenter: try NFKMLXGeneratorBackendTestSupport.t5Segmenter(),
            adapters: (global: NFKWanAdapterList(), local: NFKWanAdapterList()),
            loadTextEncoder: { NFKMLXT5EncoderNet(.tinyUMT5) }, loadGlobal: pipeline, loadLocal: pipeline)
    }

    /// A tone of `seconds` at 16 kHz.
    private func music(seconds: Double) throws -> AVAudioPCMBuffer {
        let rate = 16000.0
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1))
        let frames = AVAudioFrameCount(seconds * rate)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        let channel = try XCTUnwrap(buffer.floatChannelData)[0]
        for frame in 0 ..< Int(frames) {
            channel[frame] = 0.3 * sin(Float(frame) * 0.09)
        }
        return buffer
    }

    func testAPictureAndMusicBecomeAMovieThatCarriesTheMusic() throws {
        try requireMLXRuntime()
        MLXRandom.seed(37)
        let pipeline = tinyPipeline()
        let generator = try generator(loading: { pipeline })
        let backend = generator.inferenceBackend()
        XCTAssertEqual(backend.backendIdentifier, NFKMLXWanDancerGenerator.modelName)
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "a red fox", NFKInputAudio: try music(seconds: 2.6),
                     NFKInputImage: try NFKMLXGeneratorBackendTestSupport.image(width: 64, height: 64)],
            parameters: [NFKParameterWidth: 64, NFKParameterHeight: 64, NFKParameterSteps: 1,
                         NFKMLXGenerationParameterKey.keyframeSteps: 1, NFKParameterSeed: 5])
        let result = try backend.runInference(for: request)
        let url = try XCTUnwrap((result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)?.fileURL)
        defer { try? FileManager.default.removeItem(at: url) }
        let clip = try NFKMLXVideoFile.read(url)
        XCTAssertEqual(clip.frames.count, 72, "the track less 0.2 seconds, at 30 frames a second")
        XCTAssertEqual(clip.frames.first?.width, 64)
        XCTAssertEqual(clip.frames.first?.height, 64)
        let tracks = try NFKMLXVideoFile.blocking {
            try await AVURLAsset(url: url).loadTracks(withMediaType: .audio).count
        }
        XCTAssertEqual(tracks, 1)
        XCTAssertEqual(generator.localSteps, 24, "the request's settings apply to that request only")
        XCTAssertEqual(generator.globalSteps, 48)
        XCTAssertEqual(generator.width, 720)
    }

    func testASizeTheMusicCannotDivideIsRefusedBeforeAStageLoads() throws {
        try requireMLXRuntime()
        typealias Generator = NFKMLXWanDancerGenerator
        for (width, height) in [(720, 1280), (704, 1280), (64, 64), (128, 16), (16, 384)] {
            XCTAssertNoThrow(try Generator.clipSize(width: width, height: height), "\(width) × \(height)")
        }
        let backend = try generator(loading: { throw StageLoaded() }).inferenceBackend()
        let inputs: [String: Any] = [NFKInputPrompt: "a red fox", NFKInputAudio: try music(seconds: 2.6),
                                     NFKInputImage: try NFKMLXGeneratorBackendTestSupport.image(width: 16, height: 16)]
        for (width, height, rounded) in [(720, 1264, "720 × 1264"), (48, 40, "48 × 48"), (16, 16, "16 × 16")] {
            let request = NFKInferenceRequest(inputs: inputs,
                                              parameters: [NFKParameterWidth: width, NFKParameterHeight: height])
            XCTAssertThrowsError(try backend.runInference(for: request), "\(width) × \(height)") { error in
                guard case NFKMLXError.unsupportedConfiguration(let detail) = error else {
                    return XCTFail("expected unsupportedConfiguration, got \(error)")
                }
                XCTAssertTrue(detail.contains("multiple of 8") && detail.contains("not \(rounded)"), detail)
            }
        }
    }

    func testATrainingClipTheMusicCannotDivideIsRefusedBeforeAStageLoads() throws {
        try requireMLXRuntime()
        let generator = try generator(loading: { throw StageLoaded() })
        let video = MLXArray.zeros([5, 48, 48, 3])
        let clip = NFKMLXWanDancerClip(keyframes: video, keyframeMask: [true, false, false, false, false],
                                       reference: video[0], music: MLXArray.zeros([160, 35]), fps: 30)
        XCTAssertThrowsError(try generator.trainingExample(video: video, prompt: "a", clip: clip)) { error in
            XCTAssertTrue("\(error)".contains("multiple of 8"), "\(error)")
        }
    }

    func testARequestWithoutAPictureOrEnoughMusicIsRefusedBeforeAStageLoads() throws {
        try requireMLXRuntime()
        let backend = try generator(loading: { throw StageLoaded() }).inferenceBackend()
        let image = try NFKMLXGeneratorBackendTestSupport.image(width: 16, height: 16)
        let short = try music(seconds: 0.5)
        let refused: [(inputs: [String: Any], reason: String)] = [
            ([NFKInputImage: image, NFKInputAudio: short], "no prompt"),
            ([NFKInputPrompt: "a", NFKInputAudio: short], "no picture"),
            ([NFKInputPrompt: "a", NFKInputImage: image], "no music"),
            ([NFKInputPrompt: "a", NFKInputImage: image, NFKInputAudio: short], "too little music"),
        ]
        for (inputs, reason) in refused {
            XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: inputs)), reason) { error in
                XCTAssertFalse(error is StageLoaded, reason)
                let missingInput = (error as NSError).domain == NFKInferenceErrorDomain
                    && (error as NSError).code == NFKInferenceError.error_InferenceMissingInput.rawValue
                XCTAssertTrue(reason == "no music" ? missingInput : error is NFKMLXError, "\(reason): \(error)")
            }
        }
    }
}
