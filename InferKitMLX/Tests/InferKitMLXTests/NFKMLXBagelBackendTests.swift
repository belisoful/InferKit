//
//  NFKMLXBagelBackendTests.swift
//  InferKitMLXTests
//
//  BAGEL behind the InferKit contract, at a tiny random geometry: each task answers under its own output key,
//  and a request no task can take is refused.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXBagelBackendTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil { NFKMLXGPU.clearCache() }
        super.tearDown()
    }

    /// The position grids hold a 560-pixel SigLIP input and a 512-pixel autoencoder input, the sizes the image
    /// path fits a small picture to.
    private func tinyBagel(includesGeneration: Bool = true) -> NFKMLXBagel {
        var language = NFKMLXLanguageConfiguration()
        language.hiddenSize = 32
        language.layerCount = 1
        language.headCount = 2
        language.keyValueHeadCount = 1
        language.headDimensions = 16
        language.intermediateSize = 48
        language.vocabularySize = 160
        language.ropeTheta = 10_000
        language.rmsEpsilon = 1e-6
        language.attentionBias = true
        language.normalizesQueryAndKey = true
        language.tiesWordEmbeddings = false
        let vision = NFKMLXSigLIPConfiguration(hiddenSize: 16, layerCount: 1, headCount: 2, intermediateSize: 24,
                                               patchSize: 14, imageSize: 560)
        let configuration = NFKMLXBagelConfiguration(language: language, vision: vision, visionPatchesPerSide: 40,
                                                     latentChannels: 4, autoencoderDownsample: 8, latentPatchSize: 2,
                                                     latentPatchesPerSide: 32, includesGeneration: includesGeneration)
        var vae = NFKMLXSDVAEConfiguration()
        vae.blockChannels = [4, 4, 8, 8]
        vae.layersPerBlock = 1
        vae.normalizationGroups = 4
        MLXRandom.seed(31)
        let net = NFKMLXBagelNet(configuration)
        let autoencoder = includesGeneration ? NFKMLXSDAutoencoder(configuration: vae) : nil
        return NFKMLXBagel(net: net, autoencoder: autoencoder, tokenizer: NFKMLXScalarTestTokenizer(vocabularySize: 128),
                           markers: NFKMLXBagel.Markers(messageStart: 150, messageEnd: 151, imageStart: 152, imageEnd: 153))
    }

    private func run(_ backend: any NFKInferenceBackend, _ inputs: [String: Any],
                     _ parameters: [String: Any]) throws -> NFKInferenceResult {
        try backend.runInference(for: NFKInferenceRequest(inputs: inputs, parameters: parameters))
    }

    private func size(_ result: NFKInferenceResult) throws -> [Int] {
        let output = try XCTUnwrap(result.output(forKey: NFKOutputImage))
        XCTAssertEqual(CFGetTypeID(output as CFTypeRef), CGImage.typeID)
        let image = output as! CGImage
        return [image.width, image.height]
    }

    func testAPromptAloneDrawsAnImageAtTheRequestedSize() throws {
        try requireMLXRuntime()
        let backend = tinyBagel().inferenceBackend()
        XCTAssertEqual(backend.backendIdentifier, NFKMLXBagel.modelName)
        XCTAssertEqual(backend.supportedOutputKeys, [NFKOutputText, NFKOutputImage])
        let result = try run(backend, [NFKInputPrompt: "a red fox"],
                             [NFKParameterWidth: 48, NFKParameterHeight: 32, NFKParameterSteps: 3, NFKParameterSeed: 5])
        XCTAssertEqual(try size(result), [48, 32])
        XCTAssertNil(result.output(forKey: NFKOutputText))
    }

    func testAnImageIsAnsweredAboutOrEditedAsTheTaskSays() throws {
        try requireMLXRuntime()
        let backend = tinyBagel().inferenceBackend()
        let inputs: [String: Any] = [NFKInputPrompt: "a fox",
                                     NFKInputImage: try NFKMLXGeneratorBackendTestSupport.image(width: 32, height: 32)]
        let answer = try run(backend, inputs, [NFKParameterMaxTokens: 3])
        XCTAssertNotNil(answer.output(forKey: NFKOutputText) as? String)
        XCTAssertNil(answer.output(forKey: NFKOutputImage))
        let edit = try run(backend, inputs, [NFKMLXBagelParameterKey.task: NFKMLXBagelParameterKey.taskEdit,
                                             NFKParameterSteps: 2])
        XCTAssertEqual(try size(edit), [512, 512], "the source fitted to 512 pixels on its shortest side")
    }

    func testARequestNoTaskCanTakeIsRefused() throws {
        try requireMLXRuntime()
        let backend = tinyBagel().inferenceBackend()
        let prompt: [String: Any] = [NFKInputPrompt: "a"]
        XCTAssertThrowsError(try run(backend, [:], [:]), "no prompt")
        XCTAssertThrowsError(try run(backend, prompt, [NFKMLXBagelParameterKey.task: "paint"]), "no such task")
        XCTAssertThrowsError(try run(backend, prompt, [NFKMLXBagelParameterKey.task: NFKMLXBagelParameterKey.taskEdit]),
                             "an edit without an image")
        XCTAssertThrowsError(try run(backend, prompt, [NFKParameterSteps: 1]), "one timestep makes no step")
        let understanding = tinyBagel(includesGeneration: false).inferenceBackend()
        XCTAssertEqual(understanding.supportedOutputKeys, [NFKOutputText])
        XCTAssertThrowsError(try run(understanding, prompt, [:]), "an understanding-only load draws nothing")
    }
}
