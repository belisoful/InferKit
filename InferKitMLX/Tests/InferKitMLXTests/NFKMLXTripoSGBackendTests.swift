//
//  NFKMLXTripoSGBackendTests.swift
//  InferKitMLXTests
//
//  TripoSG's request keys through the backend, over a tiny random pipeline: each key the backend declares
//  reaches the run, and a value it cannot take is refused.
//

import XCTest
import CoreGraphics
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXTripoSGBackendTests: XCTestCase {

    override func setUpWithError() throws {
        try super.setUpWithError()
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: - Fixtures

    /// Every parameter of `module` drawn uniformly in ±`scale`, in sorted key order from `seed`.
    private func randomize(_ module: Module, scale: Float, seed: UInt64) {
        MLXRandom.seed(seed)
        let names: [(String, MLXArray)] = module.parameters().flattened().sorted { $0.0 < $1.0 }
        let drawn = names.map { ($0.0, MLXRandom.uniform(low: -scale, high: scale, $0.1.shape)) }
        module.update(parameters: ModuleParameters.unflattened(drawn))
        eval(module)
    }

    /// A 32-wide transformer over 6 tokens and a 16-wide autoencoder whose field crosses zero inside the grid.
    private func pipeline(_ variant: NFKMLXTripoSGVariant) throws -> NFKMLXTripoSGPipeline {
        var configuration = NFKMLXTripoSGConfiguration()
        configuration.width = 32
        configuration.heads = 4
        configuration.layers = 5
        configuration.latentChannels = 8
        configuration.conditionWidth = variant == .scribble ? 12 : 16
        configuration.secondConditionWidth = variant == .scribble ? 16 : nil
        configuration.frequencies = 3
        configuration.autoencoderHeads = 2
        configuration.encoderWidth = 16
        configuration.encoderLayers = 1
        configuration.decoderWidth = 16
        configuration.decoderLayers = 2
        configuration.tokens = 6
        var dinov2 = NFKMLXDinov2Configuration()
        dinov2.width = 16
        dinov2.depth = 1
        dinov2.heads = 2
        dinov2.patchSize = 112
        dinov2.imageSize = 224
        let pipeline = NFKMLXTripoSGPipeline(randomAt: configuration, variant: variant, dinov2: dinov2)
        try pipeline.staging.use(pipeline.dinov2) { randomize($0, scale: 0.3, seed: 1) }
        try pipeline.staging.use(pipeline.transformer) { randomize($0, scale: 0.3, seed: 11) }
        try pipeline.staging.use(pipeline.autoencoder) { randomize($0, scale: 0.5, seed: 21) }
        return pipeline
    }

    /// An opaque block on transparency, whose alpha the image release reads instead of running BiRefNet.
    private func picture() throws -> CGImage {
        var rgba = [UInt8](repeating: 0, count: 32 * 32 * 4)
        for y in 8 ..< 24 {
            for x in 6 ..< 26 {
                let pixel = (y * 32 + x) * 4
                rgba[pixel] = UInt8(x * 9)
                rgba[pixel + 1] = UInt8(y * 9)
                rgba[pixel + 2] = 90
                rgba[pixel + 3] = 255
            }
        }
        return try NFKMLXImageBridge.cgImage(rgba: rgba, width: 32, height: 32, options: NFKMLXImageOptions())
    }

    // MARK: - Keys

    func testEveryDeclaredKeyReachesTheRun() throws {
        let backend = NFKMLXTripoSGBackend(pipeline: try pipeline(.base), identifier: "tiny")
        let image = try picture()
        let shortest: [String: Any] = [NFKMLXTripoSGParameterKey.steps: 2, NFKMLXTripoSGParameterKey.octreeDepth: 5]
        func mesh(_ changes: [String: Any]) throws -> NFKMesh {
            let request = NFKInferenceRequest(inputs: [NFKInputImage: image], parameters: shortest.merging(changes) { $1 })
            let result = try backend.runInference(for: request)
            return try XCTUnwrap(result.mesh)
        }
        let plain = try mesh([:])
        XCTAssertGreaterThan(plain.faceCount, 200)
        XCTAssertEqual(try mesh([NFKParameterSeed: 42]).positions, plain.positions, "42 is the default seed")
        let byDefault = [NFKMLXTripoSGParameterKey.extraction: NFKMLXTripoSGParameterKey.extractionDualMarchingCubes]
        XCTAssertEqual(try mesh(byDefault).positions, plain.positions)

        let changes: [String: Any] = [
            NFKParameterSeed: 7, NFKMLXTripoSGParameterKey.steps: 1, NFKMLXTripoSGParameterKey.guidance: 1,
            NFKMLXTripoSGParameterKey.extraction: NFKMLXTripoSGParameterKey.extractionHierarchicalMarchingCubes,
            NFKMLXTripoSGParameterKey.octreeDepth: 6, NFKMLXTripoSGParameterKey.faces: 200,
        ]
        XCTAssertEqual(Set(changes.keys), backend.supportedParameterKeys, "the test covers every declared key")
        for (key, value) in changes {
            let changed = try mesh([key: value])
            XCTAssertNotEqual(changed.positions, plain.positions, key)
            if key == NFKMLXTripoSGParameterKey.faces {
                XCTAssertLessThanOrEqual(changed.faceCount, 200)
            }
        }
    }

    func testAValueAKeyCannotTakeIsRefused() throws {
        let backend = NFKMLXTripoSGBackend(pipeline: try pipeline(.base), identifier: "tiny")
        let image = try picture()
        let refused: [(String, Any)] = [
            (NFKMLXTripoSGParameterKey.steps, 0), (NFKMLXTripoSGParameterKey.steps, 1001), (NFKMLXTripoSGParameterKey.steps, "2"),
            (NFKMLXTripoSGParameterKey.guidance, Double.nan), (NFKMLXTripoSGParameterKey.octreeDepth, 4),
            (NFKMLXTripoSGParameterKey.octreeDepth, 11), (NFKMLXTripoSGParameterKey.extraction, "marching"),
            (NFKMLXTripoSGParameterKey.extraction, 3), (NFKMLXTripoSGParameterKey.faces, -1), (NFKParameterSeed, "seven"),
        ]
        for (key, value) in refused {
            let request = NFKInferenceRequest(inputs: [NFKInputImage: image], parameters: [key: value])
            XCTAssertThrowsError(try backend.runInference(for: request), "\(key) at \(value)")
        }
    }

    func testScribbleTakesItsPromptAndItsTwoConfidences() throws {
        let pipeline = try pipeline(.scribble)
        let backend = NFKMLXTripoSGBackend(pipeline: pipeline, identifier: "tiny")
        XCTAssertEqual(backend.supportedInputKeys, [NFKInputImage, NFKInputPrompt])
        let confidences: Set<String> = [NFKMLXTripoSGParameterKey.promptConfidence, NFKMLXTripoSGParameterKey.scribbleConfidence]
        XCTAssertTrue(backend.supportedParameterKeys.isSuperset(of: confidences))
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: try picture()], parameters: [:])),
                             "a scribble without a prompt")

        let condition = NFKMLXTripoSGCondition(image: MLXRandom.normal([1, 5, 16], key: MLXRandom.key(3)),
                                               text: MLXRandom.normal([1, 4, 12], key: MLXRandom.key(4)))
        var sampling = pipeline.sampling
        sampling.steps = 1
        func latents(prompt: Float, scribble: Float) throws -> [Float] {
            try pipeline.sample(noise: pipeline.noise(seed: 5), condition: condition, sampling: sampling, promptConfidence: prompt,
                                scribbleConfidence: scribble).asArray(Float.self)
        }
        let plain: [Float] = try latents(prompt: 1, scribble: 0.4)
        XCTAssertNotEqual(try latents(prompt: 0.5, scribble: 0.4), plain)
        XCTAssertNotEqual(try latents(prompt: 1, scribble: 0.8), plain)
    }
}
