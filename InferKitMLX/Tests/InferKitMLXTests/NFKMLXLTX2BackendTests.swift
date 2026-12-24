//
//  NFKMLXLTX2BackendTests.swift
//  InferKitMLXTests
//
//  What an LTX-2 backend declares and refuses, without weights: each release's keys against its catalog row,
//  and the requests refused before a stage loads. A stage that does load throws, so a refusal that arrives
//  late fails its test.
//

import Foundation
import InferKit
import MLX
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXLTX2BackendTests: XCTestCase {

    private struct StageLoaded: Error {}

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func write(_ json: [String: Any], to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: json).write(to: url)
    }

    /// A generator over the optional components a download of `variant` holds, whose stages throw as they load.
    private func generator(_ variant: NFKMLXLTX2Variant) throws -> NFKMLXLTX2Generator {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ltx2-backend-\(UUID().uuidString)")
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let vocabulary: [String: Int] = ["<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "a": 4]
        try write(["model": ["vocab": vocabulary, "merges": [String](), "unk_token": "<unk>"]],
                  to: root.appendingPathComponent("tokenizer/tokenizer.json"))
        try write([:], to: root.appendingPathComponent("vae/config.json"))
        let enhances = variant == .ltx25 || variant == .ltx25Full
        if enhances {
            for folder in ["diffusion_decoder", "latent_upsampler", "temporal_latent_upsampler"] {
                try write([:], to: root.appendingPathComponent("\(folder)/config.json"))
            }
        }
        if variant == .ltx23Distilled11 {
            for file in [NFKLTX2DecodePaths.spatialUpsamplerFile, NFKLTX2DecodePaths.temporalUpsamplerFile] {
                try Data().write(to: root.appendingPathComponent(file))
            }
        }
        let tokenizer = try XCTUnwrap(NFKMLXGemmaTokenizer(directoryURL: root.appendingPathComponent("tokenizer")))
        let loadEnhancer: (() throws -> NFKMLXLTX2PromptEnhancer)? = enhances ? { throw StageLoaded() } : nil
        let generator = NFKMLXLTX2Generator(
            variant: variant, resident: false, tokenizer: tokenizer, video: .tiny, audio: .tiny, layerCount: 2,
            audioSampleRate: 48000, loadText: { throw StageLoaded() }, loadConnectors: { throw StageLoaded() },
            loadPipeline: { throw StageLoaded() }, loadEnhancer: loadEnhancer)
        generator.decodePaths = NFKLTX2DecodePaths(directory: root)
        return generator
    }

    private func assertRefuses(_ generator: NFKMLXLTX2Generator, inputs: [String: Any] = [:],
                               _ parameters: [String: Any], mentioning text: String,
                               file: StaticString = #filePath, line: UInt = #line) {
        let request = NFKInferenceRequest(inputs: inputs.merging([NFKInputPrompt: "a"]) { given, _ in given },
                                          parameters: parameters)
        XCTAssertThrowsError(try generator.inferenceBackend().runInference(for: request), file: file, line: line) { error in
            XCTAssertTrue("\(error) \(error.localizedDescription)".contains(text), "\(error)", file: file, line: line)
        }
    }

    func testEachReleaseDeclaresTheKeysItsCatalogRowLists() throws {
        for variant in NFKMLXLTX2Variant.allCases {
            let name = variant.modelName
            let backend = try generator(variant).inferenceBackend()
            let entry = try XCTUnwrap(NFKMLXCatalogVideo.entries.first { $0.identifier == name }, name)
            XCTAssertEqual(backend.supportedInputKeys, Set(entry.inputs.map(\.key)), name)
            XCTAssertEqual(backend.supportedParameterKeys, Set(entry.parameters.map(\.key)), name)
            XCTAssertEqual(backend.supportedOutputKeys, Set(entry.outputs.map(\.key)), name)
        }
    }

    // A release directory without the optional folders, and a generator whose sigmas are cleared.
    func testTheDeclarationFollowsWhatTheGeneratorHolds() throws {
        let generator = try generator(.ltx25)
        generator.decodePaths = NFKLTX2DecodePaths(directory: nil)
        XCTAssertEqual(generator.backendInputKeys, [NFKInputPrompt, NFKInputNegativePrompt])
        let optional: Set<String> = [NFKMLXLTX2ParameterKey.diffusionDecode, NFKMLXLTX2ParameterKey.twoStageRefinement,
                                     NFKMLXLTX2ParameterKey.temporalUpsampling, NFKMLXLTX2ParameterKey.dfr,
                                     NFKParameterSteps]
        XCTAssertTrue(generator.backendParameterKeys.isDisjoint(with: optional))
        generator.sigmas = nil
        XCTAssertTrue(generator.backendParameterKeys.contains(NFKParameterSteps))
    }

    func testAPathTheReleaseDoesNotRunIsRefusedBeforeAStageLoads() throws {
        try requireMLXRuntime()
        let image = try NFKMLXGeneratorBackendTestSupport.image(width: 8, height: 8)
        for variant in [NFKMLXLTX2Variant.ltx23, .ltx23Distilled11, .ltx25Full] {
            assertRefuses(try generator(variant), [NFKMLXLTX2ParameterKey.dfr: true], mentioning: "DFR runs on")
            assertRefuses(try generator(variant), inputs: [NFKInputImage: image], [:], mentioning: NFKInputImage)
        }
        assertRefuses(try generator(.ltx23), [NFKMLXLTX2ParameterKey.diffusionDecode: true], mentioning: "diffusion_decoder")
    }

    func testThePipelineRunsOneStepAndRefusesAnEmptySigmaRamp() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXLTX2Configuration.tiny
        configuration.audioInChannels = 8
        configuration.audioOutChannels = 8
        var vocoder = NFKMLXLTX2VocoderConfiguration.tiny
        vocoder.vocoder.inChannels = 32
        let statistics = (MLXArray.zeros([8]), MLXArray.ones([8]))
        let pipeline = NFKMLXLTX2Pipeline(
            transformer: NFKMLXLTX2TransformerNet(configuration), videoDecoder: NFKMLXLTX2VideoDecoderNet(.tiny),
            videoStatistics: statistics, audioDecoder: NFKMLXLTX2AudioDecoderNet(.tiny), audioStatistics: statistics,
            vocoder: NFKMLXLTX2VocoderNet(vocoder))
        func denoise(steps: Int, sigmas: [Float]? = nil) throws {
            _ = try pipeline.denoise(
                video: MLXRandom.normal([1, 12, 8]), audio: MLXRandom.normal([1, 9, 8]),
                text: MLXRandom.normal([2, 8, 32]), audioText: MLXRandom.normal([2, 8, 16]), frames: 2, height: 2,
                width: 3, audioFrames: 9, frameRate: 24, steps: steps, perturbedBlocks: [1], sigmas: sigmas)
        }
        XCTAssertThrowsError(try denoise(steps: 0))
        XCTAssertThrowsError(try denoise(steps: 1, sigmas: []))
        XCTAssertNoThrow(try denoise(steps: 1), "one step runs from pure noise")
        XCTAssertNoThrow(try denoise(steps: 1, sigmas: [1]))
        XCTAssertNoThrow(try denoise(steps: 2))
    }

    func testTheFirstFrameImageReadsBackWhatWasSet() throws {
        try requireMLXRuntime()
        let generator = try generator(.ltx25)
        XCTAssertNil(generator.firstFrameImage)
        generator.firstFrameImage = try NFKMLXGeneratorBackendTestSupport.image(width: 12, height: 8)
        let set = generator.imageConditions[0].pixels
        let image = try XCTUnwrap(generator.firstFrameImage)
        XCTAssertEqual(image.width, 12)
        XCTAssertEqual(image.height, 8)
        generator.firstFrameImage = image
        XCTAssertEqual(generator.imageConditions[0].pixels.asArray(Float.self), set.asArray(Float.self))
        generator.imageConditions = [NFKMLXLTX2ImageCondition(pixels: set, latentIndex: 3)]
        XCTAssertNil(generator.firstFrameImage, "a later still is not the one the clip opens on")
        generator.firstFrameImage = nil
        XCTAssertTrue(generator.imageConditions.isEmpty)
    }

    // The round count is a power of two in the progress total, so it is checked before the total is formed.
    func testADFRRoundCountOutsideTheRecipeIsRefused() throws {
        try requireMLXRuntime()
        for rounds in [-1, 3, 62] {
            assertRefuses(try generator(.ltx25), [NFKMLXLTX2ParameterKey.dfr: true,
                                                  NFKMLXLTX2ParameterKey.dfrTemporalRounds: rounds],
                          mentioning: "temporal rounds")
        }
    }
}
