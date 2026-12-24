//
//  NFKMLXFlux3BackendTests.swift
//  InferKitMLXTests
//
//  FLUX 3 Image Klein behind the InferKit contract, at a tiny random geometry: a prompt, a guided prompt, and
//  reference images each come back under NFKOutputImage, and a request's settings do not outlive it.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXFlux3BackendTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func tinyFlux(flowMap: Bool) throws -> NFKMLXFlux3 {
        let language = NFKMLXLanguageConfiguration.tiny
        var geometry = NFKMLXFlux3Configuration.tiny
        geometry.inChannels = 4 * 2 * 2
        geometry.conditionInChannels = 4 * 2 * 2
        geometry.jointAttentionDim = 2 * language.hiddenSize
        geometry.flowMap = flowMap
        var vae = NFKMLXSDVAEConfiguration.flux2
        vae.latentChannels = 4
        vae.blockChannels = [8, 8, 16, 16]
        vae.layersPerBlock = 1
        vae.normalizationGroups = 4
        MLXRandom.seed(29)
        let flux = NFKMLXFlux3(
            resident: true,
            loadTextEncoder: {
                NFKMLXFlux3TextEncoder(decoder: NFKMLXLanguage.makeNet(language), layers: [1, 2], padMultiple: 8,
                                       maxLength: 32, padId: 0)
            },
            loadPipeline: {
                NFKMLXFlux3Pipeline(transformer: NFKMLXFlux3TransformerNet(geometry),
                                    autoencoder: NFKMLXSDAutoencoder(configuration: vae),
                                    codec: NFKMLXFlux2LatentCodec(patchedChannels: 16, epsilon: 1e-4, patch: 2))
            },
            tokenizer: NFKMLXScalarTestTokenizer(vocabularySize: language.vocabularySize), chatTemplate: nil,
            isFlowMap: flowMap, steps: 4, guidance: 3.5, alpha: 6.93)
        try flux.loadResident()
        return flux
    }

    private func image(_ backend: any NFKInferenceBackend, _ inputs: [String: Any],
                       _ parameters: [String: Any]) throws -> CGImage {
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: inputs, parameters: parameters))
        let output = try XCTUnwrap(result.output(forKey: NFKOutputImage))
        XCTAssertEqual(CFGetTypeID(output as CFTypeRef), CGImage.typeID)
        return output as! CGImage
    }

    private func pixels(_ image: CGImage) -> Data? { image.dataProvider?.data as Data? }

    func testAGuidedRequestBecomesAnImageAtItsSizeAndLeavesTheModelsSettings() throws {
        try requireMLXRuntime()
        let flux = try tinyFlux(flowMap: false)
        let backend = flux.inferenceBackend()
        XCTAssertEqual(backend.backendIdentifier, NFKMLXFlux3.baseModelName)
        XCTAssertEqual(backend.supportedInputKeys, NFKMLXFlux3.backendInputKeys)
        let parameters: [String: Any] = [NFKParameterWidth: 48, NFKParameterHeight: 32, NFKParameterSteps: 2,
                                         NFKParameterGuidanceScale: 5, NFKParameterSeed: 5,
                                         NFKMLXFlux3ParameterKey.alpha: 16]
        let blurry = try image(backend, [NFKInputPrompt: "a red fox", NFKInputNegativePrompt: "blurry"], parameters)
        XCTAssertEqual(blurry.width, 48)
        XCTAssertEqual(blurry.height, 32)
        let dark = try image(backend, [NFKInputPrompt: "a red fox", NFKInputNegativePrompt: "dark, crowded"], parameters)
        XCTAssertNotEqual(pixels(blurry), pixels(dark), "the base release guides away from the negative prompt")
        XCTAssertEqual(flux.steps, 4, "the request's settings apply to that request only")
        XCTAssertEqual(flux.guidance, 3.5)
        XCTAssertEqual(flux.alpha, 6.93)
    }

    func testReferenceImagesConditionTheDistilledRelease() throws {
        try requireMLXRuntime()
        let backend = try tinyFlux(flowMap: true).inferenceBackend()
        XCTAssertEqual(backend.backendIdentifier, NFKMLXFlux3.modelName)
        let parameters: [String: Any] = [NFKParameterWidth: 32, NFKParameterHeight: 32, NFKParameterSteps: 2,
                                         NFKParameterSeed: 5]
        let plain = try image(backend, [NFKInputPrompt: "a red fox"], parameters)
        let reference = try NFKMLXGeneratorBackendTestSupport.image(width: 48, height: 32)
        let edited = try image(backend, [NFKInputPrompt: "a red fox", NFKInputImages: [reference]], parameters)
        XCTAssertEqual(edited.width, 32, "only the generated tokens are decoded")
        XCTAssertEqual(edited.height, 32)
        XCTAssertNotEqual(pixels(edited), pixels(plain), "a reference image changes the result")
    }

    func testARequestTheModelCannotTakeIsRefused() throws {
        try requireMLXRuntime()
        let backend = try tinyFlux(flowMap: true).inferenceBackend()
        XCTAssertThrowsError(try image(backend, [:], [:]), "no prompt")
        XCTAssertThrowsError(try image(backend, [NFKInputPrompt: "a"], [NFKParameterWidth: 40, NFKParameterHeight: 32]),
                             "a side off the 16-pixel grid")
        XCTAssertThrowsError(try image(backend, [NFKInputPrompt: "a"], [NFKParameterSteps: 0]), "no step")
    }
}
