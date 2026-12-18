//
//  NFKMLXLatentDiffusionModelsTests.swift
//  InferKitMLXTests
//
//  Marigold depth and the SD ×4 latent upscaler on the diffusion backend, at a tiny configuration.
//  These evaluate MLX arrays, so they skip without a Metal library for MLX (see
//  Tools/mlx-metallib.sh).
//

import XCTest
import CoreGraphics
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXLatentDiffusionModelsTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    /// The released structure at a size a test can run: the same blocks and attention over two narrow
    /// levels of one layer each. Channel widths stay multiples of the normalization's 32 groups.
    static func tinyUNet(_ base: NFKMLXSDUNetConfiguration) -> NFKMLXSDUNetConfiguration {
        var configuration = base
        configuration.blockChannels = [32, 64]
        configuration.layersPerBlock = 1
        configuration.attends = Array(base.attends.prefix(2))
        configuration.attentionHeads = [2, 2]
        configuration.onlyCrossAttention = Array(base.onlyCrossAttention.prefix(2))
        return configuration
    }

    /// Narrows the autoencoder but keeps its LEVEL COUNT, because that count is the spatial ratio the
    /// model is defined by — dropping one would silently turn the ×4 upscaler into a ×2.
    static func tinyVAE(_ base: NFKMLXSDVAEConfiguration) -> NFKMLXSDVAEConfiguration {
        var configuration = base
        configuration.blockChannels = base.blockChannels.indices.map { $0 == 0 ? 32 : 64 }
        configuration.layersPerBlock = 1
        return configuration
    }

    /// One plain level, for a model whose test never runs its UNet.
    static func bareUNet(_ base: NFKMLXSDUNetConfiguration) -> NFKMLXSDUNetConfiguration {
        var configuration = tinyUNet(base)
        configuration.blockChannels = [32]
        configuration.attends = [false]
        configuration.attentionHeads = [2]
        configuration.onlyCrossAttention = [false]
        configuration.transformerLayers = [1]
        return configuration
    }

    /// One level, for a model whose test never runs its autoencoder.
    static func bareVAE(_ base: NFKMLXSDVAEConfiguration) -> NFKMLXSDVAEConfiguration {
        var configuration = base
        configuration.blockChannels = [32]
        configuration.layersPerBlock = 1
        return configuration
    }

    // Each release downloads as a directory of safetensors, which the registry routes to the folder loader
    // that reads the release's text encoder and tokenizer: every file that loader reads is in the download.
    func testMarigoldAndTheUpscalerDownloadTheReleaseDirectoryTheirFolderLoadersRead() throws {
        for entry in [NFKMLXCatalogImage.marigold, NFKMLXCatalogImage.sdUpscaler] {
            let name = entry.identifier
            let descriptor = try NFKMLXCatalogLive.live(NFKMLXCatalogQuality.scored(entry)).measured().descriptor()
            let source = try XCTUnwrap(descriptor.defaultVariant?.source, name)
            XCTAssertEqual(source.layout, NFKModelSourceLayoutDirectory, name)
            XCTAssertFalse(source.requiresConversion, name)
            XCTAssertFalse(source.files.contains { $0.path.hasSuffix(".bin") }, "\(name): no pickle file is fetched")
            let required = source.files.filter { !$0.isOptional }.map(\.path)
            XCTAssertTrue(required.contains("tokenizer/vocab.json") && required.contains("tokenizer/merges.txt"), name)

            let directory = FileManager.default.temporaryDirectory.appendingPathComponent("\(name)-\(UUID().uuidString)")
            addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
            for path in required {
                let url = directory.appendingPathComponent(path)
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                XCTAssertTrue(FileManager.default.createFile(atPath: url.path, contents: Data()))
            }
            let files = try NFKMLXSDReleaseFiles(directoryURL: directory)
            XCTAssertEqual(files.textEncoder.lastPathComponent, "model.safetensors", name)
            XCTAssertTrue(NFKMLXLatentModel.isDirectory(directory), "\(name): the registry routes it to the folder loader")
        }
    }

    func testMarigoldProducesADepthImageAtInputSize() throws {
        try requireMLXRuntime()
        let backend = Self.marigold(unet: Self.bareUNet(.marigold)).makeBackend()
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(16, 16, 100, 140, 60)]))
        let output = try Self.cgImage(result.output(forKey: NFKOutputImage))
        XCTAssertEqual(output.width, 16, "depth returns at the input size")
        XCTAssertEqual(output.height, 16)
    }

    func testMarigoldCheckpointRoundTripReproducesTheOutput() throws {
        try requireMLXRuntime()
        // The loader's layout does not depend on the autoencoder's depth, so two levels stand in.
        var vae = Self.tinyVAE(.stableDiffusion)
        vae.blockChannels = [32, 64]
        let trained = Self.marigold(vae: vae)
        let pytorchLayout = Dictionary(uniqueKeysWithValues: trained.pipeline.parameters().flattened()
            .map { key, value in (key, value.ndim == 4 ? value.transposed(0, 3, 1, 2) : value) })
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("marigold-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try save(arrays: pytorchLayout, url: url)

        let loaded = Self.marigold(vae: vae)
        try loaded.pipeline.loadWeights(from: url)

        let request = NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(16, 16, 100, 140, 60)])
        let a = Self.pixels(of: try Self.cgImage(try trained.makeBackend().runInference(for: request).output(forKey: NFKOutputImage)))
        let b = Self.pixels(of: try Self.cgImage(try loaded.makeBackend().runInference(for: request).output(forKey: NFKOutputImage)))
        XCTAssertEqual(a, b, "loaded weights reproduce the depth output")
    }

    func testUpscalerProducesAFourTimesImage() throws {
        try requireMLXRuntime()
        let backend = Self.upscaler(unet: Self.bareUNet(.upscaler)).makeBackend()
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(16, 16, 200, 100, 50)]))
        let output = try Self.cgImage(result.output(forKey: NFKOutputImage))
        XCTAssertEqual(output.width, 64, "×4 upscale of the 16-px input")
        XCTAssertEqual(output.height, 64)
    }

    func testMarigoldSamplesTheVelocityItsReleasePredicts() {
        XCTAssertEqual(NFKMLXMarigoldModel.makeScheduler().predictionType, .vPrediction)
    }

    func testMarigoldResizesTheLongerSideThenPadsTheBottomWithItsEdge() throws {
        try requireMLXRuntime()
        let model = Self.marigold(processingResolution: 24)
        let image = MLXRandom.uniform(low: 0, high: 1, [6, 12, 3], key: MLXRandom.key(3))
        let (processed, padding) = try model.processed(image)
        XCTAssertEqual(processed.shape, [1, 16, 24, 3], "12 × 24, padded to the autoencoder's stride of 8")
        XCTAssertEqual(padding.bottom, 4)
        XCTAssertEqual(padding.right, 0)
        let edge = processed[0..., 11 ..< 12, 0..., 0...]
        let pad = processed[0..., 12 ..< 16, 0..., 0...]
        XCTAssertEqual((abs(pad - edge)).max().item(Float.self), 0, "the padding repeats the last row")
        XCTAssertLessThanOrEqual(processed.max().item(Float.self), 1)
        XCTAssertGreaterThanOrEqual(processed.min().item(Float.self), -1)
    }

    func testMarigoldDepthIsTheClippedChannelMeanOfTheDecode() throws {
        try requireMLXRuntime()
        // The depth read-out does not depend on the autoencoder's depth, so two narrow levels stand in.
        var vae = NFKMLXSDVAEConfiguration.stableDiffusion
        vae.blockChannels = [8, 16]
        vae.layersPerBlock = 1
        vae.normalizationGroups = 4
        let model = NFKMLXMarigoldModel(unet: Self.bareUNet(.marigold), vae: vae, steps: 1, processingResolution: 16)
        let latent = MLXRandom.normal([2, 3, 4], key: MLXRandom.key(5))
        let decoded = model.pipeline.image(from: latent.reshaped([1, 2, 3, 4]), scale: model.scale)
        let (rows, columns) = (decoded.dim(1) - 2, decoded.dim(2) - 1)
        let unpadded = (clip(decoded.mean(axis: 3, keepDims: true), min: -1, max: 1) + 1) / 2
        let expected = NFKMLXResample.resizeBilinear(unpadded[0..., 0 ..< rows, 0 ..< columns, 0...], height: 6, width: 10)
        let depth = model.depth(latent, geometry: [6, 10, 2, 1])
        XCTAssertEqual(depth.shape, [6, 10, 1], "the padding is removed and the map returns at the input size")
        XCTAssertEqual(abs(depth.squeezed() - expected.squeezed()).max().item(Float.self), 0, accuracy: 1e-6)
    }

    func testTheUpscalerSamplesTheReleaseVelocitySchedule() {
        let scheduler = NFKMLXSDUpscalerModel.makeScheduler()
        XCTAssertEqual(scheduler.predictionType, .vPrediction)
        XCTAssertEqual(scheduler.alphaBar(at: 0), 1 - 0.0001, accuracy: 1e-7, "the schedule starts at beta 0.0001")
        XCTAssertEqual(NFKMLXSDUpscaler.releaseSteps, 75, "the release pipeline's steps")
        XCTAssertEqual(NFKMLXSDUpscalerModel.releaseGuidanceScale, 9)
    }

    func testTheUpscalerNoisesTheLowResolutionImageToItsNoiseLevel() throws {
        try requireMLXRuntime()
        let model = Self.upscaler()
        let image = MLXRandom.uniform(low: 0, high: 1, [8, 8, 3], key: MLXRandom.key(9))
        let context = try model.encode(request: NFKInferenceRequest(inputs: [:]), image: image)
        let low = try XCTUnwrap(context.conditioning["low"])
        let alphaBar = NFKMLXSDUpscalerModel.makeScheduler().alphaBar(at: model.noiseLevel)
        let noise = NFKMLXDiffusionBackend.encodingNoise(height: 8, width: 8, channels: 3, stream: 1).reshaped([8, 8, 3])
        let expected = (image * 2 - 1) * sqrtf(alphaBar) + noise * sqrtf(1 - alphaBar)
        XCTAssertEqual(abs(low - expected).max().item(Float.self), 0, accuracy: 1e-6)
        XCTAssertGreaterThan(abs(low - (image * 2 - 1)).max().item(Float.self), 0.01, "the image is noised")
    }

    func testTheUpscalerEncodesThePromptAndTheNegativePrompt() throws {
        try requireMLXRuntime()
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let vocabulary: [String: Int] = ["a</w>": 1, "b</w>": 2, "<|startoftext|>": 10, "<|endoftext|>": 11]
        try JSONSerialization.data(withJSONObject: vocabulary).write(to: directory.appendingPathComponent("vocab.json"))
        try "#version: 0.2\n".write(to: directory.appendingPathComponent("merges.txt"), atomically: true, encoding: .utf8)

        let model = Self.encodingUpscaler()
        let net = NFKMLXSDTextEncoderNet(configuration: .tiny)
        model.textEncoder = NFKMLXStage { net }
        model.tokenizer = try NFKMLXSDPromptTokenizer(directoryURL: directory)
        let image = MLXArray.zeros([4, 4, 3])
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "a", NFKInputNegativePrompt: "b"])
        let context = try model.encode(request: request, image: image)
        let conditional = try XCTUnwrap(context.conditioning[NFKMLXSDUpscalerModel.contextKey])
        let unconditional = try XCTUnwrap(context.conditioning[NFKMLXSDUpscalerModel.unconditionalContextKey])
        XCTAssertGreaterThan(abs(conditional - unconditional).max().item(Float.self), 0)
        let unguided = try model.encode(request: NFKInferenceRequest(inputs: [NFKInputPrompt: "a", NFKInputNegativePrompt: "a"]),
                                        image: image)
        XCTAssertNil(unguided.conditioning[NFKMLXSDUpscalerModel.unconditionalContextKey],
                     "a negative prompt equal to the prompt guides nothing")
    }

    // A staged text encoder is released once the prompts are encoded, and encodes as a resident one does.
    func testAStagedUpscalerReleasesItsTextEncoderAfterEncoding() throws {
        try requireMLXRuntime()
        let net = NFKMLXSDTextEncoderNet(configuration: .tiny)
        var contexts = [MLXArray]()
        let model = Self.encodingUpscaler()
        for resident in [true, false] {
            let stage = NFKMLXStage { net }
            model.textEncoder = stage
            model.textStaging = NFKMLXStagedModel(resident: resident)
            let context = try model.encode(request: NFKInferenceRequest(inputs: [NFKInputPrompt: "a"]),
                                           image: MLXArray.zeros([4, 4, 3]))
            contexts.append(try XCTUnwrap(context.conditioning[NFKMLXSDUpscalerModel.contextKey]))
            XCTAssertEqual(stage.isHeld, resident, resident ? "a resident encoder stays loaded" : "a staged one is released")
        }
        XCTAssertEqual(abs(contexts[0] - contexts[1]).max().item(Float.self), 0)
    }

    // The registry hands the upscaler the residency and precision options, and a precision with no parity
    // check is refused before any weight is read.
    func testTheUpscalerTakesResidencyAndPrecisionAndRefusesFloat16() throws {
        NFKMLXReferenceModels.registerAll()
        let consumed = NFKMLXModelRegistry.consumedOptionKeys(forModelNamed: NFKMLXSDUpscaler.modelName)
        XCTAssertTrue(consumed.contains(NFKModelLoadOptionResidency) && consumed.contains(NFKModelLoadOptionPrecision))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("sd-x4-\(UUID().uuidString)")
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        for path in ["unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors",
                     "text_encoder/model.safetensors"] {
            let url = directory.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            XCTAssertTrue(FileManager.default.createFile(atPath: url.path, contents: Data()))
        }
        XCTAssertThrowsError(try NFKMLXSDUpscaler.backend(directoryURL: directory, noiseLevel: 20, residency: .staged,
                                                         textEncoderPrecision: NFKModelPrecisionFloat16)) { error in
            XCTAssertTrue("\(error)".contains(NFKModelPrecisionFloat16), "\(error)")
        }
    }

    static func marigold(processingResolution: Int = 16, unet: NFKMLXSDUNetConfiguration = tinyUNet(.marigold),
                         vae: NFKMLXSDVAEConfiguration = tinyVAE(.stableDiffusion)) -> NFKMLXMarigoldModel {
        NFKMLXMarigoldModel(unet: unet, vae: vae, steps: 1,
                            processingResolution: processingResolution)
    }

    static func upscaler(unet: NFKMLXSDUNetConfiguration = tinyUNet(.upscaler)) -> NFKMLXSDUpscalerModel {
        NFKMLXSDUpscalerModel(unet: unet, vae: tinyVAE(.upscaler), steps: 1,
                              noiseLevel: 20)
    }

    /// An upscaler for a test that only encodes: its UNet is read for its parameter type, never run.
    static func encodingUpscaler() -> NFKMLXSDUpscalerModel {
        NFKMLXSDUpscalerModel(unet: bareUNet(.upscaler), vae: bareVAE(.upscaler), steps: 1, noiseLevel: 20)
    }

    static func solid(_ width: Int, _ height: Int, _ red: UInt8, _ green: UInt8, _ blue: UInt8) -> CGImage {
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for pixel in 0 ..< (width * height) {
            pixels[pixel * 4] = red; pixels[pixel * 4 + 1] = green
            pixels[pixel * 4 + 2] = blue; pixels[pixel * 4 + 3] = 255
        }
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    static func cgImage(_ value: Any?) throws -> CGImage {
        guard let value, CFGetTypeID(value as CFTypeRef) == CGImage.typeID else { throw NFKMLXError.noOutput }
        return (value as! CGImage)
    }

    static func pixels(of image: CGImage) -> [UInt8] { [UInt8](image.dataProvider!.data! as Data) }
}
