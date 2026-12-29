//
//  NFKMLXStableDiffusionTrainingTests.swift
//  InferKitMLXTests
//
//  Stable Diffusion's LoRA fine-tune: the loss, its Min-SNR weights, and every adapter's gradient on diffusers'
//  own weights (`run_reference.py sd_lora_loss`, IK_PARITY_SD_LORA_LOSS), for the noise, the velocity, and the
//  inpainting UNet; how the examples are read; and train, save, reload round trips through the held adapters.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXStableDiffusionTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_222)
    }

    override func tearDown() {
        for directory in directories {
            try? FileManager.default.removeItem(at: directory)
        }
        directories = []
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: - Fixtures

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("sd-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private static let tiny = NFKMLXSDTextToImageConfiguration.tiny

    /// The tiny release's UNet with the inpainting UNet's nine channels.
    private static var painting: NFKMLXSDUNetConfiguration {
        var configuration = tiny.unet
        configuration.inputChannels = 9
        return configuration
    }

    private func reader(resolution: Int? = nil) throws -> NFKMLXSDExampleReader {
        let vae = NFKMLXSDAutoencoder(configuration: Self.tiny.vae)
        let tower = NFKMLXSDTextEncoderNet(configuration: Self.tiny.textEncoder)
        return try NFKMLXSDExampleReader(configuration: Self.tiny, vae: vae, textEncoder: tower, tokenizer: nil,
                                         resolution: resolution)
    }

    /// An image whose red rises from left to right and whose green rises from top to bottom.
    private func ramp(width: Int, height: Int) throws -> CGImage {
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let start = (y * width + x) * 4
                bytes[start] = UInt8(255 * x / max(width - 1, 1))
                bytes[start + 1] = UInt8(255 * y / max(height - 1, 1))
                bytes[start + 2] = 64
            }
        }
        let space = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                     space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        let y = b.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        guard x.count == y.count else { return 0 }
        var dot = 0.0, nx = 0.0, ny = 0.0
        for index in x.indices {
            dot += x[index] * y[index]
            nx += x[index] * x[index]
            ny += y[index] * y[index]
        }
        return nx > 0 && ny > 0 ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    private func adapters(of unet: NFKMLXSDUNet) -> [String: NFKMLXLoRAAdapter] {
        Dictionary(uniqueKeysWithValues: unet.leafModules().flattened().compactMap { path, layer in
            (layer as? NFKMLXLoRAAdapter).map { (path, $0) }
        })
    }

    // MARK: - The objective

    private struct Record {
        let arrays: [String: MLXArray]

        func array(_ name: String) throws -> MLXArray {
            try XCTUnwrap(arrays[name], name)
        }
    }

    /// The oracle's UNet, its adapters in place.
    private func recordedUNet(_ record: Record, prefix: String) throws -> NFKMLXSDUNet {
        var configuration = NFKMLXSDUNetConfiguration()
        configuration.inputChannels = prefix == "paint." ? 9 : 4
        configuration.blockChannels = [32, 64]
        configuration.attends = [true, false]
        configuration.attentionHeads = prefix == "v." ? [2, 4] : [2, 2]
        configuration.onlyCrossAttention = [false, false]
        configuration.transformerLayers = [1, 1]
        configuration.layersPerBlock = 1
        configuration.crossAttentionDimensions = 24
        configuration.usesLinearProjection = prefix == "v."
        let unet = NFKMLXSDUNet(configuration: configuration)
        let weights = Dictionary(uniqueKeysWithValues: record.arrays.compactMap { key, value in
            key.hasPrefix(prefix + "w::") ? (String(key.dropFirst(prefix.count + 3)), value) : nil
        })
        let file = try scratchDirectory().appendingPathComponent("unet.safetensors")
        try MLX.save(arrays: weights, url: file)
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: unet, from: file, precision: .float32)
        try NFKSDRecipe.freeze(.reference, in: unet, seed: 0)
        let placed = adapters(of: unet)
        XCTAssertEqual(record.arrays.keys.filter { $0.hasPrefix(prefix + "a::") }.count, placed.count * 2)
        for (path, _) in placed {
            let name = prefix + "a::" + NFKMLXSDLoRA.diffusersPath(path)
            unet.update(parameters: ModuleParameters.unflattened([
                ("\(path).lora_a", try record.array(name + ".lora_A.default.weight").transposed()),
                ("\(path).lora_b", try record.array(name + ".lora_B.default.weight").transposed()),
            ]))
        }
        return unet
    }

    func testTheObjectiveAndItsGradientsMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_SD_LORA_LOSS"] else {
            throw XCTSkip("set IK_PARITY_SD_LORA_LOSS to the record of run_reference.py sd_lora_loss")
        }
        let record = Record(arrays: try MLX.loadArrays(url: URL(fileURLWithPath: path)))
        let ratios = try record.array("alphas_cumprod")
        XCTAssertLessThan(largest(MLXArray(NFKMLXSDObjective.signalRatios) - ratios), 1e-6, "the noise schedule")

        for prefix in ["eps.", "v.", "paint."] {
            let unet = try recordedUNet(record, prefix: prefix)
            var arrays = try ["latents", "context", "timesteps", "noise"].map { try record.array(prefix + $0) }
            if prefix == "paint." {
                arrays.append(concatenated([try record.array(prefix + "mask"), try record.array(prefix + "masked")], axis: 3))
            }
            let kind: NFKDiffusionPredictionType = prefix == "v." ? .vPrediction : .epsilon
            let noisy = NFKMLXSDObjective.noised(arrays[0], noise: arrays[3], timesteps: arrays[2])
            XCTAssertLessThan(largest(noisy - (try record.array(prefix + "noisy"))), 2e-6, prefix)
            let target = NFKMLXSDObjective(predictionType: kind).target(latents: arrays[0], noise: arrays[3], timesteps: arrays[2])
            XCTAssertLessThan(largest(target - (try record.array(prefix + "target"))), 2e-6, prefix)

            for (name, gamma) in [("plain", nil), ("snr", Float(5))] as [(String, Float?)] {
                let objective = NFKMLXSDObjective(predictionType: kind, snrGamma: gamma)
                let (losses, gradients) = valueAndGrad(model: unet) { net, arrays in
                    [NFKSDRecipe.loss(net, arrays, objective: objective)]
                }(unet, arrays)
                let expected = try record.array("\(prefix)\(name).loss").item(Float.self)
                XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 2e-5 * max(expected, 1), prefix + name)
                let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
                XCTAssertEqual(flat.count, adapters(of: unet).count * 2, "only the adapters take a gradient")
                var floor = 1.0
                for (key, value) in flat {
                    let path = String(key.dropLast(".lora_a".count))
                    let part = key.hasSuffix(".lora_a") ? "lora_A" : "lora_B"
                    let reference = try record.array(
                        "\(prefix)\(name).g::\(NFKMLXSDLoRA.diffusersPath(path)).\(part).default.weight").transposed()
                    let agreement = cosine(value, reference)
                    floor = min(floor, agreement)
                    XCTAssertGreaterThan(agreement, 0.9999, "\(prefix)\(name) \(key)")
                    XCTAssertEqual(largest(value), largest(reference), accuracy: largest(reference) * 0.01 + 1e-9, key)
                }
                print("sd lora loss \(prefix)\(name): \(losses[0].item(Float.self)) against \(expected), gradient cosine \(floor)")
            }
        }
    }

    // The saved file is the one `save_lora_weights` writes: the same names, shapes, and values.
    func testTheAdapterFileMatchesTheReferences() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_SD_LORA_LOSS"] else {
            throw XCTSkip("set IK_PARITY_SD_LORA_LOSS to the record of run_reference.py sd_lora_loss")
        }
        let record = Record(arrays: try MLX.loadArrays(url: URL(fileURLWithPath: path)))
        let unet = try recordedUNet(record, prefix: "eps.")
        let file = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory())
        let written = try MLX.loadArrays(url: file)
        let expected = Dictionary(uniqueKeysWithValues: record.arrays.compactMap { key, value in
            key.hasPrefix("eps.saved::") ? (String(key.dropFirst("eps.saved::".count)), value) : nil
        })
        XCTAssertEqual(Set(written.keys), Set(expected.keys))
        for (name, value) in expected {
            XCTAssertTrue(arrayEqual(try XCTUnwrap(written[name]), value).item(Bool.self), name)
        }
    }

    func testANamedAdapterFileStatesItsBase() throws {
        try requireMLXRuntime()
        let unet = NFKMLXSDUNet(configuration: Self.tiny.unet)
        try NFKSDRecipe.freeze(.reference, in: unet, seed: 1)
        let file = try scratchDirectory().appendingPathComponent("mine/watercolor.safetensors")
        try NFKMLXTextToImage.saveAdapters(of: unet, toFileURL: file, baseModel: "someone/a-release")
        let (named, metadata) = try MLX.loadArraysAndMetadata(url: file)
        let stated = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(try XCTUnwrap(metadata["lora_adapter_metadata"]).utf8)) as? [String: Any])
        XCTAssertEqual(stated["unet.base_model_name_or_path"] as? String, "someone/a-release")
        XCTAssertEqual(stated["unet.r"] as? Int, 4)
        XCTAssertNil(metadata["modelspec.architecture"], "no release has the tiny UNet's text width")

        let (plain, unnamed) = try MLX.loadArraysAndMetadata(
            url: try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory()))
        XCTAssertEqual(Set(plain.keys), Set(named.keys))
        XCTAssertFalse(try XCTUnwrap(unnamed["lora_adapter_metadata"]).contains("base_model_name_or_path"))
        let released = NFKMLXSDTextToImageConfiguration.stableDiffusion15.unet.crossAttentionDimensions
        XCTAssertEqual(NFKMLXSDLoRA.architecture(textWidth: released), "stable-diffusion-v1/lora")
        XCTAssertEqual(NFKMLXSDLoRA.architecture(textWidth: 1024), "stable-diffusion-v2/lora")
    }

    func testTheNoiseOffsetShiftsEachChannelOfEachImage() throws {
        try requireMLXRuntime()
        let key = MLXRandom.key(4)
        let plain = NFKMLXSDObjective().draws(shape: [3, 8, 8, 4], key: key)
        let offset = NFKMLXSDObjective(noiseOffset: 0.5).draws(shape: [3, 8, 8, 4], key: key)
        XCTAssertTrue(arrayEqual(plain.timesteps, offset.timesteps).item(Bool.self))
        let shift = offset.noise - plain.noise
        XCTAssertLessThan(largest(shift - shift[0..., 0 ..< 1, 0 ..< 1, 0...]), 1e-5, "one shift per image and channel")
        XCTAssertGreaterThan(largest(shift), 0.01)
        let steps = MLXRandom.split(key: MLXRandom.key(9), into: 40)
            .map { NFKMLXSDObjective().draws(shape: [8, 1, 1, 4], key: $0).timesteps }
        let all = concatenated(steps).asArray(Int32.self)
        XCTAssertTrue(all.allSatisfy { (0 ..< 1000).contains($0) })
        XCTAssertGreaterThan(all.max() ?? 0, 900)
        XCTAssertLessThan(all.min() ?? 1000, 100)
    }

    // MARK: - Examples

    func testAnImageIsResizedOnItsShorterSideAndCut() throws {
        try requireMLXRuntime()
        let reader = try reader()
        XCTAssertEqual(reader.resolution, Self.tiny.sampleSize * Self.tiny.latentStride)
        let side = reader.resolution
        let wide = try ramp(width: 3 * side, height: side)
        let center = try reader.square(wide, cropSeed: nil, flipped: false)
        XCTAssertEqual(center.shape, [1, side, side, 3])
        let red = center[0, 0, 0..., 0]
        XCTAssertEqual(red.mean().item(Float.self), 0.5, accuracy: 0.02, "the middle third")
        let mirrored = try reader.square(wide, cropSeed: nil, flipped: true)
        XCTAssertEqual(mirrored[0, 0, 0, 0].item(Float.self), center[0, 0, side - 1, 0].item(Float.self))
        let starts = try (0 ..< 12).map { try reader.square(wide, cropSeed: $0, flipped: false)[0, 0, 0, 0].item(Float.self) }
        XCTAssertGreaterThan(Set(starts).count, 3, "a seeded cut moves")
        XCTAssertEqual(try reader.square(wide, cropSeed: 3, flipped: false)[0, 0, 0, 0].item(Float.self), starts[3])
        XCTAssertThrowsError(try self.reader(resolution: side + 1))
    }

    func testAWholePictureKeepsItsEdgesAndTrainsAtItsOwnSize() throws {
        try requireMLXRuntime()
        let reader = try reader()
        let multiple = reader.sideMultiple
        let (width, height) = (3 * multiple, 2 * multiple)
        let picture = try ramp(width: 5 * width, height: 5 * height)
        let whole = try reader.whole(picture, width: width, height: height, flipped: false)
        XCTAssertEqual(whole.shape, [1, height, width, 3])
        // An edge pixel stands for the picture's outer five, whose middle one is two steps into the ramp.
        func edge(_ side: Int) -> (value: Float, step: Float) { (2 / Float(5 * side - 1), 1 / Float(5 * side - 1)) }
        let (across, down) = (edge(width), edge(height))
        XCTAssertEqual(whole[0, 0, 0, 0].item(Float.self), across.value, accuracy: across.step, "the left edge stays")
        XCTAssertEqual(whole[0, 0, width - 1, 0].item(Float.self), 1 - across.value, accuracy: across.step, "the right edge stays")
        XCTAssertEqual(whole[0, 0, 0, 1].item(Float.self), down.value, accuracy: down.step, "the top edge stays")
        XCTAssertEqual(whole[0, height - 1, 0, 1].item(Float.self), 1 - down.value, accuracy: down.step, "the bottom edge stays")
        let mirrored = try reader.whole(picture, width: width, height: height, flipped: true)
        XCTAssertEqual(mirrored[0, 0, 0, 0].item(Float.self), whole[0, 0, width - 1, 0].item(Float.self))

        let example = try reader.example(image: picture, caption: "a ramp", width: width, height: height)
        let stride = Self.tiny.latentStride
        XCTAssertEqual(example.mean.shape, [height / stride, width / stride, 4])
        let losses = try NFKMLXTextToImage.fineTune(NFKMLXSDUNet(configuration: Self.tiny.unet), examples: { _ in [example] },
                                                    steps: 2)
        XCTAssertTrue(losses.allSatisfy(\.isFinite))
        XCTAssertThrowsError(try reader.example(image: picture, caption: "", width: width + 1, height: height))
        XCTAssertThrowsError(try reader.example(image: picture, caption: "", width: 0, height: height))
    }

    func testAnInpaintingExampleHidesThePaintedRegion() throws {
        try requireMLXRuntime()
        let reader = try reader()
        let side = reader.resolution
        let picture = try ramp(width: side, height: side)
        let drawn = try reader.inpaintingExample(image: picture, seed: 5)
        let again = try reader.inpaintingExample(image: picture, seed: 5)
        let parts = try XCTUnwrap(drawn.inpainting)
        XCTAssertEqual(parts.mask.shape, [side / 2, side / 2, 1])
        XCTAssertTrue(arrayEqual(parts.mask, try XCTUnwrap(again.inpainting).mask).item(Bool.self))
        // White everywhere hides the whole picture: the masked latents are mid gray's.
        let white = try NFKMLXImageBridge.cgImage(from: MLXArray.ones([side, side, 3]), options: NFKMLXImageOptions())
        let hidden = try XCTUnwrap(reader.inpaintingExample(image: picture, mask: white).inpainting)
        XCTAssertEqual(hidden.mask.min().item(Float.self), 1)
        let gray = reader.vae.encode(MLXArray.zeros([1, side, side, 3])).mean[0]
        XCTAssertLessThan(largest(hidden.maskedMean - gray), 1e-5)
        XCTAssertThrowsError(try reader.inpaintingExample(image: picture, mask: ramp(width: side, height: side / 2)))
    }

    func testARandomMaskIsARectangleOrAnEllipseInsideThePicture() throws {
        try requireMLXRuntime()
        var generator = NFKMLXSplitMix64(seed: 11)
        var full = 0, rounded = 0
        for _ in 0 ..< 60 {
            let mask = NFKMLXSDRandomMask.mask(width: 24, height: 16, using: &generator)
            XCTAssertEqual(mask.shape, [16, 24, 1])
            let values = mask.asArray(Float.self)
            XCTAssertTrue(values.allSatisfy { $0 == 0 || $0 == 1 })
            let rows = (0 ..< 16).filter { y in (0 ..< 24).contains { values[y * 24 + $0] == 1 } }
            let columns = (0 ..< 24).filter { x in (0 ..< 16).contains { values[$0 * 24 + x] == 1 } }
            guard !rows.isEmpty else { continue }
            let covered = values.reduce(0, +)
            if Int(covered) == rows.count * columns.count { full += 1 } else { rounded += 1 }
        }
        XCTAssertGreaterThan(full, 10)
        XCTAssertGreaterThan(rounded, 10)
    }

    // A side drawn as 0 or 1 lets the center be the picture's own width or height, where Pillow paints nothing.
    func testAMaskCenteredOnTheFarEdgeIsEmpty() throws {
        try requireMLXRuntime()
        func covered(center: (x: Int, y: Int), half: (x: Int, y: Int), isEllipse: Bool) -> Float {
            NFKMLXSDRandomMask.shape(width: 24, height: 16, center: center, half: half, isEllipse: isEllipse).sum().item(Float.self)
        }
        for isEllipse in [false, true] {
            XCTAssertEqual(covered(center: (24, 8), half: (0, 3), isEllipse: isEllipse), 0, "the right edge")
            XCTAssertEqual(covered(center: (12, 16), half: (3, 0), isEllipse: isEllipse), 0, "the bottom edge")
            XCTAssertEqual(covered(center: (24, 16), half: (0, 0), isEllipse: isEllipse), 0, "the corner")
        }
        XCTAssertEqual(covered(center: (23, 15), half: (0, 0), isEllipse: false), 1, "the last pixel")
        XCTAssertEqual(covered(center: (12, 8), half: (0, 0), isEllipse: true), 0, "an ellipse with no size")
        XCTAssertEqual(covered(center: (12, 8), half: (12, 8), isEllipse: false), 24 * 16, "a shape of the picture's size")
    }

    func testTheMasksCoverThePixelsPillowPaints() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_SD_LORA_LOSS"] else {
            throw XCTSkip("set IK_PARITY_SD_LORA_LOSS to the record of run_reference.py sd_lora_loss")
        }
        let record = Record(arrays: try MLX.loadArrays(url: URL(fileURLWithPath: path)))
        for side in [24, 128] {
            let painted = try record.array("masks.\(side)"), shapes = try record.array("masks.\(side).shapes")
            XCTAssertEqual(painted.dim(0), shapes.dim(0))
            for index in 0 ..< shapes.dim(0) {
                let shape = shapes[index].asArray(Int32.self).map(Int.init)
                let mask = NFKMLXSDRandomMask.shape(width: side, height: side, center: (shape[0], shape[1]),
                                                    half: (shape[2], shape[3]), isEllipse: shape[4] == 1)
                XCTAssertTrue(arrayEqual(mask, painted[index].asType(.float32)).item(Bool.self), "\(side): \(shape)")
            }
        }
    }

    // MARK: - The recipe

    private func learns(_ unet: NFKMLXSDUNet, _ batch: [NFKMLXSDTrainingExample], file: StaticString = #filePath,
                        line: UInt = #line) throws {
        let objective = NFKMLXSDObjective()
        let arrays = NFKSDRecipe.arrays(batch, objective: objective, key: MLXRandom.key(77))
        let before = NFKSDRecipe.loss(unet, arrays, objective: objective).item(Float.self)
        let frozen = unet.convIn.weight * 1
        eval(frozen)
        let losses = try NFKMLXTextToImage.fineTune(unet, examples: { _ in batch }, trainable: .lora(rank: 4, alpha: 4),
                                                    learningRate: 5e-3, steps: 40, seed: 3)
        XCTAssertEqual(losses.count, 40, file: file, line: line)
        let after = NFKSDRecipe.loss(unet, arrays, objective: objective).item(Float.self)
        XCTAssertLessThan(after, before, "a held-out draw scores better", file: file, line: line)
        XCTAssertTrue(arrayEqual(unet.convIn.weight, frozen).item(Bool.self), "the base weights stay", file: file, line: line)
        XCTAssertFalse(unet.recomputesBlocksInBackward, "the flag returns to its value", file: file, line: line)
    }

    func testARunLowersTheLossAndItsAdaptersReloadBesideTheRelease() throws {
        try requireMLXRuntime()
        let reader = try reader()
        let image = try ramp(width: 40, height: 32)
        let batch = try [reader.example(image: image, caption: "a ramp"),
                         reader.example(image: image, caption: "a ramp", flipped: true)]
        let model = NFKMLXSDTextToImageModel(configuration: Self.tiny)
        let unet = NFKMLXSDUNet(configuration: Self.tiny.unet)
        unet.update(parameters: model.pipeline.unet.parameters())
        try learns(unet, batch)
        let file = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory())
        XCTAssertEqual(file.lastPathComponent, "pytorch_lora_weights.safetensors")

        let latent = MLXRandom.normal([1, 8, 8, 4], key: MLXRandom.key(1))
        let context = MLXRandom.normal([1, 77, Self.tiny.unet.crossAttentionDimensions], key: MLXRandom.key(2))
        let trained = unet(latent, timestep: MLXArray([Int32(300)]), context: context)
        let base = model.pipeline.unet(latent, timestep: MLXArray([Int32(300)]), context: context)
        try model.attachAdapters([(file, 1)])
        let held = model.pipeline.unet(latent, timestep: MLXArray([Int32(300)]), context: context)
        XCTAssertLessThan(largest(held - trained), 1e-4, "the reloaded adapters run as they trained")
        XCTAssertGreaterThan(largest(trained - base), 1e-3, "the run moved the prediction")
    }

    func testAResumedRunContinuesItsDraws() throws {
        try requireMLXRuntime()
        let batch = try [reader().example(image: ramp(width: 40, height: 32), caption: "a ramp")]
        let weights = NFKMLXSDUNet(configuration: Self.tiny.unet).parameters()
        eval(weights)
        try assertAResumedRunContinuesTheDraws("stable-diffusion") { () -> NFKMLXSDUNet in
            let unet = NFKMLXSDUNet(configuration: Self.tiny.unet)
            unet.update(parameters: weights)
            return unet
        } train: { unet, checkpoint, observer in
            try NFKMLXTextToImage.fineTune(unet, examples: { _ in batch }, steps: 4, seed: 5, checkpoint: checkpoint,
                                           observer: observer)
        }
    }

    func testAnInpaintingRunReloadsAndAnswersAPromptAndAStrength() throws {
        try requireMLXRuntime()
        let reader = try reader()
        let picture = try ramp(width: 16, height: 16)
        let batch = try (0 ..< 2).map { try reader.inpaintingExample(image: picture, caption: "a ramp", seed: $0) }
        var configuration = NFKMLXSDInpaintConfiguration()
        configuration.unet = Self.painting
        configuration.vae = Self.tiny.vae
        configuration.steps = 2
        let model = NFKMLXStableDiffusionInpaint.makeModel(configuration)
        let unet = NFKMLXSDUNet(configuration: Self.painting)
        unet.update(parameters: model.pipeline.unet.parameters())
        try learns(unet, batch)
        let file = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory())

        model.prompts = .init(net: NFKMLXSDTextEncoderNet(configuration: Self.tiny.textEncoder), tokenizer: nil)
        try model.attachAdapters([(file, 1)])
        let backend = model.makeBackend()
        XCTAssertTrue(backend.supportedInputKeys.isSuperset(of: [NFKInputPrompt, NFKInputNegativePrompt]))
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        let image = MLXRandom.uniform(low: 0, high: 1, [16, 16, 3], key: MLXRandom.key(6)), mask = MLXArray.ones([16, 16, 1])
        func prediction(_ parameters: [String: Any]) throws -> MLXArray {
            let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "a ramp"], parameters: parameters)
            let context = try model.encode(request: request, image: image, mask: mask)
            return model.denoise(MLXArray.ones([8, 8, 4]), NFKDDIMScheduler().steps(2)[0], context, 1)
        }
        let full = try prediction([:]), off = try prediction([NFKParameterAdapterStrengths: [0]])
        XCTAssertGreaterThan(largest(full - off), 1e-4, "a request sets the strength")
        XCTAssertThrowsError(try prediction([NFKParameterAdapterStrengths: [1, 1]]))
    }

    // A prompt runs guided against the negative one, and a request without either runs one pass on the empty prompt.
    func testInpaintingGuidesAPromptAndLeavesAnEmptyOneAlone() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXSDInpaintConfiguration()
        configuration.unet = Self.painting
        configuration.vae = Self.tiny.vae
        let model = NFKMLXStableDiffusionInpaint.makeModel(configuration)
        model.prompts = .init(net: NFKMLXSDTextEncoderNet(configuration: Self.tiny.textEncoder), tokenizer: nil)
        let image = MLXArray.ones([16, 16, 3]) * 0.5, mask = MLXArray.ones([16, 16, 1])
        let empty = try model.encode(request: NFKInferenceRequest(inputs: [:]), image: image, mask: mask)
        XCTAssertNotNil(empty.conditioning["context"])
        XCTAssertNil(empty.conditioning["uncontext"])
        var guided = try model.encode(request: NFKInferenceRequest(inputs: [NFKInputPrompt: "a cat"]), image: image, mask: mask)
        XCTAssertNotNil(guided.conditioning["uncontext"])
        // The tiny tower has no vocabulary, so the two contexts are set apart here.
        let states = try XCTUnwrap(guided.conditioning["uncontext"])
        guided.conditioning["context"] = MLXRandom.normal(states.shape, key: MLXRandom.key(8))
        let latent = MLXRandom.normal([8, 8, 4], key: MLXRandom.key(9)), step = NFKDDIMScheduler().steps(2)[0]
        var alone = guided
        alone.conditioning["uncontext"] = nil
        let conditional = model.denoise(latent, step, alone, 7.5)
        alone.conditioning["context"] = guided.conditioning["uncontext"]
        let unconditional = model.denoise(latent, step, alone, 7.5)
        let combined = model.denoise(latent, step, guided, 3)
        XCTAssertLessThan(largest(combined - (unconditional + 3 * (conditional - unconditional))), 1e-3)
        XCTAssertGreaterThan(largest(conditional - unconditional), 1e-4)
    }

    func testRecomputingTheBlocksLeavesTheGradientsAlone() throws {
        try requireMLXRuntime()
        let unet = NFKMLXSDUNet(configuration: Self.tiny.unet)
        try NFKSDRecipe.freeze(.reference, in: unet, seed: 1)
        for path in adapters(of: unet).keys {
            let shape = try XCTUnwrap(adapters(of: unet)[path]).loraB.shape
            unet.update(parameters: ModuleParameters.unflattened([("\(path).lora_b", MLXRandom.normal(shape) * 0.05)]))
        }
        let example = try reader().example(image: ramp(width: 16, height: 16), caption: "")
        let objective = NFKMLXSDObjective()
        let arrays = NFKSDRecipe.arrays([example], objective: objective, key: MLXRandom.key(2))
        func gradients() -> [String: MLXArray] {
            let (_, gradients) = valueAndGrad(model: unet) { net, arrays in
                [NFKSDRecipe.loss(net, arrays, objective: objective)]
            }(unet, arrays)
            eval(gradients)
            return Dictionary(uniqueKeysWithValues: gradients.flattened())
        }
        let plain = gradients()
        unet.recomputesBlocksInBackward = true
        XCTAssertTrue(unet.recomputesBlocksInBackward)
        let recomputed = gradients()
        XCTAssertEqual(Set(plain.keys), Set(recomputed.keys))
        for (key, value) in plain {
            XCTAssertLessThan(largest(value - (try XCTUnwrap(recomputed[key]))), 1e-5 + 1e-3 * largest(value), key)
        }
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let reader = try reader()
        let image = try ramp(width: 16, height: 16)
        let good = try reader.example(image: image, caption: ""), masked = try reader.inpaintingExample(image: image)
        let unet = NFKMLXSDUNet(configuration: Self.tiny.unet)
        XCTAssertThrowsError(try NFKMLXTextToImage.fineTune(unet, examples: { _ in [] }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXTextToImage.fineTune(unet, examples: { $0 < 2 ? [good] : [masked] }, steps: 6,
                                                            observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("mask"), "\(error)")
        }
        XCTAssertEqual(steps, 2, "a bad batch trains nothing")
        let painter = NFKMLXSDUNet(configuration: Self.painting)
        XCTAssertThrowsError(try NFKMLXTextToImage.fineTune(painter, examples: { _ in [good] }, steps: 1)) { error in
            XCTAssertTrue("\(error)".contains("mask"), "\(error)")
        }
    }

    func testAReleaseWithoutThisObjectiveIsRefused() throws {
        for configuration in [NFKMLXSDTextToImageConfiguration.sdxl, .sdxlTurbo, .stableDiffusion15.withSampler(.lcm)] {
            XCTAssertThrowsError(try NFKSDRecipe.requireTrainable(configuration))
        }
        for configuration in [NFKMLXSDTextToImageConfiguration.stableDiffusion15, .stableDiffusion21, .stableDiffusion21V] {
            XCTAssertNoThrow(try NFKSDRecipe.requireTrainable(configuration))
        }
        let unet = NFKMLXSDUNet(configuration: Self.tiny.unet)
        XCTAssertThrowsError(try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory()),
                             "no adapter to write")
    }

    // MARK: - The releases

    /// Sixteen updates on one picture, then the adapters beside the release, at a quarter of its trained area.
    private func trains(_ configuration: NFKMLXSDTextToImageConfiguration, directoryURL: URL, inpaints: Bool) throws -> URL {
        let picture = try ramp(width: 256, height: 256)
        // The whole picture is painted, since what a smaller mask leaves in sight already tells the release the rest.
        let everything = try NFKMLXImageBridge.cgImage(from: MLXArray.ones([256, 256, 3]), options: NFKMLXImageOptions())
        var examples = [NFKMLXSDTrainingExample]()
        do {
            let reader = try NFKMLXSDExampleReader(configuration: configuration, directoryURL: directoryURL, resolution: 256)
            examples = [try inpaints ? reader.inpaintingExample(image: picture, mask: everything, caption: "a color ramp")
                        : reader.example(image: picture, caption: "a color ramp")]
        }
        NFKMLXGPU.clearCache()
        let unet = try inpaints ? NFKMLXStableDiffusionInpaint.network(directoryURL: directoryURL)
            : NFKMLXTextToImage.network(configuration: configuration, directoryURL: directoryURL)
        let objective = NFKMLXSDObjective(predictionType: configuration.predictionType)
        let held = NFKSDRecipe.arrays(examples, objective: objective, key: MLXRandom.key(70))
        let before = NFKSDRecipe.loss(unet, held, objective: objective).item(Float.self)
        let losses = try NFKMLXTextToImage.fineTune(unet, examples: { _ in examples }, objective: objective,
                                                    learningRate: 1e-3, steps: 16)
        let after = NFKSDRecipe.loss(unet, held, objective: objective).item(Float.self)
        print("sd release \(directoryURL.lastPathComponent): held-out loss \(before) → \(after), last step \(losses.last ?? 0)")
        XCTAssertLessThan(after, before * 0.9)
        return try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory())
    }

    func testTheReleasedStableDiffusion15LearnsAPicture() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_SD15_DIR"] else {
            throw XCTSkip("set IK_VAL_SD15_DIR to the stable-diffusion-v1-5 directory")
        }
        let directory = URL(fileURLWithPath: path)
        let file = try trains(.stableDiffusion15, directoryURL: directory, inpaints: false)
        NFKMLXGPU.clearCache()
        let backend = try NFKMLXTextToImage.backend(model: .stableDiffusion15, directoryURL: directory, adapterURLs: [file],
                                                    strengths: [1])
        let result = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "a color ramp"],
            parameters: [NFKParameterSteps: 2, NFKParameterWidth: 256, NFKParameterHeight: 256]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage))
    }

    /// The Objective-C entry over the release, in float32 and with the UNet held in bfloat16.
    func testTheEntryHoldsTheReleaseInLessMemoryAtHalfPrecision() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_SD15_DIR"] else {
            throw XCTSkip("set IK_VAL_SD15_DIR to the stable-diffusion-v1-5 directory")
        }
        let picture = try ramp(width: 256, height: 256)
        var peaks = [Int]()
        for half in [false, true] {
            let options = NFKMLXStableDiffusionFineTuneOptions(), directory = try scratchDirectory()
            (options.steps, options.batchSize, options.resolution, options.trainsInHalfPrecision) = (3, 1, 256, half)
            NFKMLXGPU.clearCache()
            NFKMLXGPU.resetPeakMemory()
            let losses = try autoreleasepool {
                try NFKMLXStableDiffusionFineTuning.fineTune(
                    model: .stableDiffusion15, directoryURL: URL(fileURLWithPath: path), images: [picture],
                    captions: ["a color ramp"], options: options, outputDirectoryURL: directory)
            }
            peaks.append(NFKMLXGPU.peakMemory)
            XCTAssertEqual(losses.count, 3)
            XCTAssertTrue(losses.allSatisfy { $0.floatValue.isFinite })
            let file = directory.appendingPathComponent("pytorch_lora_weights.safetensors")
            XCTAssertTrue(try MLX.loadArrays(url: file).values.allSatisfy { $0.dtype == .float32 })
        }
        print("sd entry: peak \(peaks[0] >> 20) MB in float32, \(peaks[1] >> 20) MB in bfloat16")
        XCTAssertLessThan(peaks[1], peaks[0])
    }

    func testTheReleasedInpainterLearnsAPicture() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_SD_INPAINT_DIR"] else {
            throw XCTSkip("set IK_VAL_SD_INPAINT_DIR to the stable-diffusion-inpainting directory")
        }
        let directory = URL(fileURLWithPath: path)
        let file = try trains(.stableDiffusion15, directoryURL: directory, inpaints: true)
        NFKMLXGPU.clearCache()
        let backend = try NFKMLXStableDiffusionInpaint.backend(directoryURL: directory, adapterURLs: [file], strengths: [1])
        let picture = try ramp(width: 256, height: 256)
        let result = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: picture, NFKInputMask: picture, NFKInputPrompt: "a color ramp"],
            parameters: [NFKParameterSteps: 2]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage))
    }
}
