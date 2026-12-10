//
//  NFKMLXStableDiffusionInpaintTests.swift
//  InferKitMLXTests
//
//  A latent-diffusion inpaint pipeline (VAE + UNet) on the diffusion backend. A tiny configuration
//  keeps the DDIM loop cheap. These evaluate MLX arrays, so they skip without a Metal library for
//  MLX (see Tools/mlx-metallib.sh).
//

import XCTest
import CoreGraphics
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXStableDiffusionInpaintTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    /// The released structure at a size a test can run: the same nine-channel input, blocks, and
    /// attention over two narrow levels. Widths stay multiples of the normalization's 32 groups.
    private func tinyConfiguration() -> NFKMLXSDInpaintConfiguration {
        var configuration = NFKMLXSDInpaintConfiguration.stableDiffusion15
        configuration.unet.blockChannels = [32, 64]
        configuration.unet.attends = [true, false]
        configuration.unet.attentionHeads = [2, 2]
        configuration.unet.onlyCrossAttention = [false, false]
        configuration.vae.blockChannels = [32, 64]
        configuration.steps = 2
        return configuration
    }

    func testTheInpaintPipelineRunsThroughTheDiffusionBackend() throws {
        try requireMLXRuntime()
        let backend = NFKMLXStableDiffusionInpaint.makeModel(tinyConfiguration()).makeBackend()
        let request = NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(16, 16, 180, 90, 40),
                                                   NFKInputMask: Self.leftHalfMask(16, 16)])
        let result = try backend.runInference(for: request)
        let output = try Self.cgImage(result.output(forKey: NFKOutputImage))
        XCTAssertEqual(output.width, 16, "VAE encode ÷4 then decode ×4 returns to input size")
        XCTAssertEqual(output.height, 16)
    }

    // Inpainting draws its source and masked-image latents from the autoencoder's distribution, as diffusers'
    // `retrieve_latents` samples them: the source from the run's seed advanced by 1, the masked image by 2.
    func testInpaintingDrawsItsLatentsFromTheRunsSeed() throws {
        try requireMLXRuntime()
        let configuration = tinyConfiguration()
        let model = NFKMLXStableDiffusionInpaint.makeModel(configuration)
        let image = Self.tensor([16, 16, 3], seed: 1), mask = MLXArray.zeros([16, 16, 1])
        func encoded(_ seed: UInt64) throws -> NFKDiffusionContext {
            try NFKMLXDiffusionBackend.$encodingSeed.withValue(seed) { try model.encode(image: image, mask: mask) }
        }
        let first = try encoded(7), again = try encoded(7), other = try encoded(8)
        let source = try XCTUnwrap(first.sourceLatent), masked = try XCTUnwrap(first.conditioning["masked"])
        XCTAssertTrue(arrayEqual(source, try XCTUnwrap(again.sourceLatent)).item(Bool.self), "a seed repeats its draw")
        XCTAssertFalse(arrayEqual(source, try XCTUnwrap(other.sourceLatent)).item(Bool.self),
                       "another seed draws another latent")
        XCTAssertFalse(arrayEqual(source, masked).item(Bool.self),
                       "with nothing masked the masked image is the source, drawn from the next stream")
        let mean = model.pipeline.latent(of: image.reshaped([1, 16, 16, 3]) * 2 - 1, scale: configuration.vae.scaleFactor)
        XCTAssertFalse(allClose(source, mean.reshaped(source.shape)).item(Bool.self), "the draw is not the mean")
        let noise = NFKMLXDiffusionBackend.$encodingSeed.withValue(41) {
            NFKMLXDiffusionBackend.encodingNoise(height: 2, width: 3, channels: 4, stream: 2)
        }
        XCTAssertEqual(noise.asArray(Float.self),
                       NFKMLXDiffusionBackend.gaussianNoise(height: 2, width: 3, channels: 4, seed: 43).asArray(Float.self))
    }

    func testCheckpointRoundTripReproducesTheDenoiseAndDecode() throws {
        try requireMLXRuntime()
        let trained = NFKMLXStableDiffusionInpaint.makeModel(tinyConfiguration())
        let pytorchLayout = Dictionary(uniqueKeysWithValues: trained.pipeline.parameters().flattened()
            .map { key, value in (key, value.ndim == 4 ? value.transposed(0, 3, 1, 2) : value) })
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("sdinpaint-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try save(arrays: pytorchLayout, url: url)

        let loaded = NFKMLXStableDiffusionInpaint.makeModel(tinyConfiguration())
        try loaded.pipeline.loadWeights(from: url)

        // VAE decode round-trip.
        let latent = Self.tensor([4, 4, 4], seed: 3)
        let decodedExpected = trained.decode(latent)
        let decodedActual = loaded.decode(latent)
        eval(decodedExpected, decodedActual)
        XCTAssertEqual(decodedExpected.asArray(Float.self), decodedActual.asArray(Float.self), "VAE decode")

        // UNet denoise round-trip.
        let context = NFKDiffusionContext(
            conditioning: ["masked": Self.tensor([4, 4, 4], seed: 5), "maskLatent": Self.tensor([4, 4, 1], seed: 6)],
            width: 4, height: 4)
        let step = NFKDDIMScheduler().steps(2)[0]
        let denoiseExpected = trained.denoise(latent, step, context)
        let denoiseActual = loaded.denoise(latent, step, context)
        eval(denoiseExpected, denoiseActual)
        XCTAssertEqual(denoiseExpected.asArray(Float.self), denoiseActual.asArray(Float.self), "UNet denoise")
    }

    static func tensor(_ shape: [Int], seed: Int) -> MLXArray {
        let count = shape.reduce(1, *)
        var values = [Float](repeating: 0, count: count)
        for i in 0 ..< count {
            values[i] = Float(((i + seed) * 47) % 256) / 255.0
        }
        return values.withUnsafeBufferPointer { MLXArray($0, shape) }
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

    static func leftHalfMask(_ width: Int, _ height: Int) -> CGImage {
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for row in 0 ..< height {
            for col in 0 ..< width {
                let value: UInt8 = col < width / 2 ? 255 : 0
                let base = (row * width + col) * 4
                pixels[base] = value; pixels[base + 1] = value; pixels[base + 2] = value; pixels[base + 3] = 255
            }
        }
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    static func cgImage(_ value: Any?) throws -> CGImage {
        guard let value, CFGetTypeID(value as CFTypeRef) == CGImage.typeID else {
            throw NFKMLXError.noOutput
        }
        return (value as! CGImage)
    }

    // MARK: The catalog's downloads

    // The two inpainters download as published: LaMa's checkpoint as a file the loader reads, and SD
    // inpainting's release directory of safetensors. Neither needs a converter, so the hub plans both.
    func testTheInpaintersDownloadAsPublished() throws {
        let descriptors = Dictionary(uniqueKeysWithValues: NFKMLXModelDescriptors.modelDescriptors().map { ($0.identifier, $0) })
        let lama = try XCTUnwrap(descriptors[NFKMLXLaMa.modelName]?.defaultVariant?.source)
        XCTAssertFalse(lama.requiresConversion)
        XCTAssertEqual(lama.layout, NFKModelSourceLayoutFile)
        XCTAssertEqual(lama.files.map(\.path), ["big-lama/models/best.ckpt"])
        let inpaint = try XCTUnwrap(descriptors[NFKMLXStableDiffusionInpaint.modelName]?.defaultVariant?.source)
        XCTAssertFalse(inpaint.requiresConversion)
        XCTAssertEqual(inpaint.layout, NFKModelSourceLayoutDirectory)
        let weights = inpaint.files.map(\.path).filter { $0.hasSuffix(".safetensors") }
        XCTAssertEqual(Set(weights), ["unet/diffusion_pytorch_model.fp16.safetensors",
                                      "vae/diffusion_pytorch_model.fp16.safetensors", "text_encoder/model.fp16.safetensors"])
        XCTAssertFalse(inpaint.files.contains { $0.path.hasSuffix(".bin") }, "no pickle file is fetched")
    }

    // The registry builds SD inpainting from a release directory as well as from a single checkpoint: a
    // directory reaches the directory factory, which names the release file it lacks.
    func testTheRegistryBuildsSDInpaintingFromADirectory() throws {
        NFKMLXReferenceModels.registerAll()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NFKMLXStableDiffusionInpaintTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        XCTAssertThrowsError(try NFKMLXModelRegistry.backend(named: NFKMLXStableDiffusionInpaint.modelName,
                                                            weightsURL: directory)) { error in
            XCTAssertTrue("\(error)".contains("unet/diffusion_pytorch_model.safetensors"), "\(error)")
        }
    }

    // The released directory as the catalog downloads it builds and inpaints a plate at its own size.
    func testTheReleasedDirectoryInpaints() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_SD_INPAINT_DIR"] else {
            throw XCTSkip("set IK_VAL_SD_INPAINT_DIR to the stable-diffusion-v1-5/stable-diffusion-inpainting directory")
        }
        let backend = try NFKMLXStableDiffusionInpaint.backend(directoryURL: URL(fileURLWithPath: path))
        let side = 256
        let result = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: Self.solid(side, side, 200, 120, 60), NFKInputMask: Self.leftHalfMask(side, side)],
            parameters: [NFKParameterSteps: 4, NFKParameterSeed: 1]))
        let image = try Self.cgImage(result.output(forKey: NFKOutputImage))
        XCTAssertEqual(image.width, side)
        XCTAssertEqual(image.height, side)
    }

    func testAMaskOfAnotherSizeIsFittedToTheImage() throws {
        try requireMLXRuntime()
        let model = NFKMLXStableDiffusionInpaint.makeModel(tinyConfiguration())
        let leftHalf = MLXArray((0 ..< 16).map { Float($0 % 4 < 2 ? 1 : 0) }, [4, 4, 1])
        let context = try model.encode(image: MLXArray.ones([8, 8, 3]) * 0.5, mask: leftHalf)
        let latent = try XCTUnwrap(context.mask)
        XCTAssertEqual([context.height, context.width], [4, 4], "the latent of the 8 by 8 image")
        XCTAssertEqual(latent.shape, [4, 4, 1])
        XCTAssertEqual(latent[0..., 0, 0].asArray(Float.self), [1, 1, 1, 1])
        XCTAssertEqual(latent[0..., 3, 0].asArray(Float.self), [0, 0, 0, 0])

        let fitted = NFKMLXSDInpaintModel.plateMask(MLXArray([Float(1), 0, 1, 0], [2, 2]), height: 4, width: 4)
        XCTAssertEqual(fitted.shape, [1, 4, 4, 1])
        XCTAssertEqual(fitted.reshaped([-1]).asArray(Float.self).filter { $0 != 0 && $0 != 1 }, [], "a binary mask")
        XCTAssertEqual(fitted[0, 0, 0, 0].item(Float.self), 1)
        XCTAssertEqual(fitted[0, 3, 3, 0].item(Float.self), 0)
    }
}
