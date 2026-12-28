//
//  NFKMLXSDUpscalerTrainingTests.swift
//  InferKitMLXTests
//
//  The ×4 upscaler's fine-tune against the published model class's own training step (`run_reference.py sd_upscaler_loss`,
//  IK_PARITY_SD_UPSCALER_LOSS): both noise schedules, the loss, every gradient, and three updates; how a picture is cut and
//  reduced; and train, save, reload round trips for adapters and for the whole UNet.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXSDUpscalerTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_224)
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
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("upscaler-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    /// The oracle's UNet: the upscaler's geometry over three narrow levels, the last with self-attention.
    private static let tiny: NFKMLXSDUNetConfiguration = {
        var configuration = NFKMLXSDUNetConfiguration.upscaler
        configuration.blockChannels = [32, 32, 64]
        configuration.attends = [false, true, true]
        configuration.attentionHeads = [2, 2, 2]
        configuration.onlyCrossAttention = [true, true, false]
        configuration.transformerLayers = [1, 1, 1]
        configuration.layersPerBlock = 1
        configuration.crossAttentionDimensions = 24
        configuration.normalizationGroups = 8
        return configuration
    }()

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self), y = b.reshaped([-1]).asType(.float32).asArray(Float.self)
        guard x.count == y.count else { return 0 }
        var dot = 0.0, nx = 0.0, ny = 0.0
        for index in x.indices {
            let (left, right) = (Double(x[index]), Double(y[index]))
            dot += left * right
            nx += left * left
            ny += right * right
        }
        return nx > 0 && ny > 0 ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    /// A picture of colored noise, which no reduction leaves alone.
    private func texture(width: Int, height: Int, seed: UInt64 = 5) throws -> CGImage {
        let values = MLXRandom.uniform(low: 0, high: 1, [height, width, 3], key: MLXRandom.key(seed))
        return try NFKMLXImageBridge.cgImage(from: values, options: NFKMLXImageOptions())
    }

    private func reader(resolution: Int = 32) throws -> NFKMLXSDUpscalerExampleReader {
        var configuration = NFKMLXSDTextToImageConfiguration.tiny
        configuration.unet = Self.tiny
        configuration.vae = NFKMLXLatentDiffusionModelsTests.tinyVAE(.upscaler)
        configuration.textEncoder.width = Self.tiny.crossAttentionDimensions
        let reader = try NFKMLXSDExampleReader(configuration: configuration, vae: NFKMLXSDAutoencoder(configuration: configuration.vae),
                                               textEncoder: NFKMLXSDTextEncoderNet(configuration: configuration.textEncoder),
                                               tokenizer: nil, resolution: resolution)
        return NFKMLXSDUpscalerExampleReader(reader: reader)
    }

    // MARK: - The objective

    private struct Record {
        let arrays: [String: MLXArray]

        func array(_ name: String) throws -> MLXArray {
            try XCTUnwrap(arrays[name], name)
        }

        /// The tensors under `prefix`, by the port's names and layout.
        func network(_ prefix: String) -> [String: MLXArray] {
            let stored = arrays.compactMap { key, value in
                key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
            }
            let mapped = NFKMLXStableDiffusionModels.mappedUNetArrays((stored, true), linearProjection: true)
            return Dictionary(uniqueKeysWithValues: mapped)
        }
    }

    private func record() throws -> Record {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_SD_UPSCALER_LOSS"] else {
            throw XCTSkip("set IK_PARITY_SD_UPSCALER_LOSS to the record of run_reference.py sd_upscaler_loss")
        }
        return Record(arrays: try MLX.loadArrays(url: URL(fileURLWithPath: path)))
    }

    private func recordedUNet(_ record: Record) throws -> NFKMLXSDUNet {
        let unet = NFKMLXSDUNet(configuration: Self.tiny)
        try NFKMLXWeights.apply(record.network("w::").map { ($0.key, $0.value) }, to: unet)
        return unet
    }

    private func batch(_ record: Record) throws -> [MLXArray] {
        try ["latents", "small.noised", "context", "timesteps", "noise", "levels"].map { try record.array($0) }
    }

    func testTheLossAndItsGradientsMatchThePublishedStep() throws {
        try requireMLXRuntime()
        let record = try record(), arrays = try batch(record), unet = try recordedUNet(record)
        let ratios = MLXArray(NFKMLXSDUpscalerObjective.schedule.ratios)
        for name in ["alphas_cumprod", "small.alphas_cumprod"] {
            XCTAssertLessThan(largest(ratios - (try record.array(name))), 1e-6, name)
        }
        let scale = NFKMLXSDVAEConfiguration.upscaler.scaleFactor
        XCTAssertLessThan(largest(try record.array("raw") * scale - arrays[0]), 1e-6, "the autoencoder's scale")
        let small = NFKMLXSDUpscalerObjective.noised(try record.array("small"), noise: try record.array("small.noise"), timesteps: arrays[5])
        XCTAssertLessThan(largest(small - arrays[1]), 5e-6, "the small picture at its own level")
        let noisy = NFKMLXSDUpscalerObjective.noised(arrays[0], noise: arrays[4], timesteps: arrays[3])
        XCTAssertLessThan(largest(noisy - (try record.array("noisy"))), 5e-6)
        let target = NFKMLXSDUpscalerObjective.target(latents: arrays[0], noise: arrays[4], timesteps: arrays[3])
        XCTAssertLessThan(largest(target - (try record.array("target"))), 5e-6)

        let (losses, gradients) = valueAndGrad(model: unet) { net, arrays in [NFKMLXSDUpscaler.loss(net, arrays)] }(unet, arrays)
        let expected = try record.array("loss").item(Float.self)
        XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 2e-5 * max(expected, 1))
        let reference = record.network("g::")
        var floor = 1.0
        for (key, value) in gradients.flattened() {
            let gradient = try XCTUnwrap(reference[key], key)
            let agreement = cosine(value, gradient)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.9999, key)
            XCTAssertEqual(largest(value), largest(gradient), accuracy: largest(gradient) * 0.01 + 1e-9, key)
        }
        XCTAssertEqual(gradients.flattened().count, reference.count)
        print("sd upscaler loss: \(losses[0].item(Float.self)) against \(expected), gradient cosine \(floor)")
    }

    func testThreeUpdatesMatchThePublishedOptimizer() throws {
        try requireMLXRuntime()
        let record = try record(), arrays = try batch(record), unet = try recordedUNet(record)
        let recipe = NFKLatentRecipe(trainable: .everything, optimizer: nil, steps: 3, seed: 0, recomputesBlocksInBackward: true,
                                     clipGradientNorm: nil, accumulationSteps: 1, precision: .float32, learningRateSchedule: nil,
                                     checkpoint: nil, observer: nil)
        _ = try recipe.run(
            unet, reference: { NFKMLXReferenceOptimizers.adamW(learningRate: 1e-3, weightDecay: NFKMLXSDUpscaler.referenceWeightDecay) },
            referenceSchedule: { .constant }, batch: { _ in arrays }, loss: { NFKMLXSDUpscaler.loss($0, $1) })
        let start = record.network("w::"), end = record.network("u::")
        var floor = 1.0
        for (key, value) in unet.parameters().flattened() {
            let origin = try XCTUnwrap(start[key], key), moved = try XCTUnwrap(end[key], key) - origin
            let agreement = cosine(value - origin, moved)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.999, key)
        }
        print("sd upscaler updates: movement cosine \(floor)")
    }

    func testEachPictureDrawsItsOwnTimestepAndNoiseLevel() throws {
        try requireMLXRuntime()
        let mean = MLXArray.zeros([8, 8, 4]), small = MLXArray.zeros([8, 8, 3])
        let example = NFKMLXSDUpscalerTrainingExample(mean: mean, logVariance: mean - 30, small: small, context: MLXArray.zeros([7, 24]))
        let batch = [NFKMLXSDUpscalerTrainingExample](repeating: example, count: 64), objective = NFKMLXSDUpscalerObjective()
        let arrays = NFKMLXSDUpscaler.arrays(batch, objective: objective, seed: 6)
        let again = NFKMLXSDUpscaler.arrays(batch, objective: objective, seed: 6)
        for (first, second) in zip(arrays, again) {
            XCTAssertTrue(arrayEqual(first, second).item(Bool.self))
        }
        let timesteps = arrays[3].asArray(Int32.self), levels = arrays[5].asArray(Int32.self)
        XCTAssertGreaterThan(Set(timesteps).count, 40)
        XCTAssertGreaterThan(Set(levels).count, 40)
        XCTAssertGreaterThan(timesteps.max() ?? 0, 700)
        XCTAssertTrue(levels.allSatisfy { (0 ..< 350).contains($0) })
        // A level's noise is the schedule's at that step: more of it at a higher one.
        let spread = variance(arrays[1], axes: [1, 2, 3]).asArray(Float.self)
        let low = levels.indices.min { levels[$0] < levels[$1] } ?? 0, high = levels.indices.max { levels[$0] < levels[$1] } ?? 0
        XCTAssertLessThan(spread[low], spread[high])
        XCTAssertLessThan(largest(arrays[0]), 1e-5, "a certain latent draws itself")
    }

    // MARK: - Examples

    func testAPictureIsCutAtItsOwnScaleAndReducedByFour() throws {
        try requireMLXRuntime()
        let reader = try reader(), picture = try texture(width: 64, height: 48)
        let plate = try NFKMLXTrainingData.tensor(picture)
        let example = try reader.example(image: picture)
        XCTAssertEqual(example.mean.shape, [8, 8, 4])
        XCTAssertEqual(example.small.shape, [8, 8, 3])
        let center = plate[8 ..< 40, 16 ..< 48].expandedDimensions(axis: 0)
        let reduced = NFKMLXResample.resizeAntialiased(center, height: 8, width: 8, filter: .bicubic)[0] * 2 - 1
        XCTAssertLessThan(largest(example.small - reduced), 1e-6)
        let mirrored = try reader.example(image: picture, flipped: true)
        XCTAssertLessThan(largest(mirrored.small[0..., 0, 0...] - example.small[0..., 7, 0...]), 1e-6)

        // A caller's own small picture is cut at the same place.
        let small = try texture(width: 16, height: 12, seed: 9)
        let paired = try reader.example(image: picture, small: small)
        let expected = try NFKMLXTrainingData.tensor(small)[2 ..< 10, 4 ..< 12] * 2 - 1
        XCTAssertLessThan(largest(paired.small - expected), 1e-6)
        XCTAssertTrue(arrayEqual(paired.mean, example.mean).item(Bool.self))
        let places = try (0 ..< 12).map { try reader.example(image: picture, small: small, cropSeed: $0).small[0, 0, 0].item(Float.self) }
        XCTAssertGreaterThan(Set(places).count, 3, "a seeded cut moves")
        XCTAssertThrowsError(try reader.example(image: picture, small: texture(width: 20, height: 12)))
        XCTAssertThrowsError(try reader.example(image: texture(width: 64, height: 24)), "smaller than the cut")
    }

    // MARK: - The recipe

    private func tinyModel() -> NFKMLXSDUpscalerModel {
        let model = NFKMLXSDUpscalerModel(unet: Self.tiny, vae: NFKMLXLatentDiffusionModelsTests.tinyVAE(.upscaler), steps: 2,
                                          noiseLevel: 20)
        model.pipeline.textContext = MLXRandom.normal([7, 24], key: MLXRandom.key(4))
        return model
    }

    private func examples() throws -> [NFKMLXSDUpscalerTrainingExample] {
        let reader = try reader(), picture = try texture(width: 40, height: 40)
        return try [UInt64(1), 2].map { try reader.example(image: picture, cropSeed: $0) }
    }

    /// Trains a copy of `model`'s UNet and returns it.
    private func trained(_ model: NFKMLXSDUpscalerModel, _ trainable: NFKMLXLatentTrainable) throws -> NFKMLXSDUNet {
        let unet = NFKMLXSDUNet(configuration: Self.tiny), batch = try examples()
        unet.update(parameters: model.pipeline.unet.parameters())
        let held = NFKMLXSDUpscaler.arrays(batch, objective: .init(), seed: 501)
        let before = NFKMLXSDUpscaler.loss(unet, held).item(Float.self)
        let losses = try NFKMLXSDUpscaler.fineTune(unet, examples: { _ in batch }, trainable: trainable,
                                                   learningRate: trainable == .everything ? 1e-3 : 5e-3, steps: 40, seed: 3)
        XCTAssertEqual(losses.count, 40)
        XCTAssertLessThan(NFKMLXSDUpscaler.loss(unet, held).item(Float.self), before)
        XCTAssertFalse(unet.recomputesBlocksInBackward, "the flag returns to its value")
        return unet
    }

    func testAdaptersReloadBesideTheReleaseAndARequestSetsTheirStrength() throws {
        try requireMLXRuntime()
        let model = tinyModel()
        XCTAssertFalse(model.makeBackend().supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        let unet = try trained(model, .adapters)
        let file = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory())
        let latent = MLXRandom.normal([1, 8, 8, 7], key: MLXRandom.key(1)), step = MLXArray([Int32(300)]), level = MLXArray([Int32(20)])
        func predicted(_ net: NFKMLXSDUNet) -> MLXArray {
            net(latent, timestep: step, context: model.context, classLabel: level)
        }
        let learned = predicted(unet), base = predicted(model.pipeline.unet)
        try model.attachAdapters([(file, 1)])
        XCTAssertLessThan(largest(predicted(model.pipeline.unet) - learned), 1e-4)
        XCTAssertGreaterThan(largest(learned - base), 1e-3)

        let backend = model.makeBackend()
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        func enlarged(_ parameters: [String: Any]) throws -> [UInt8] {
            let request = NFKInferenceRequest(inputs: [NFKInputImage: try texture(width: 8, height: 8)], parameters: parameters)
            let output = try backend.runInference(for: request).output(forKey: NFKOutputImage)
            return NFKMLXLatentDiffusionModelsTests.pixels(of: try NFKMLXLatentDiffusionModelsTests.cgImage(output))
        }
        let strong: [String: Any] = [NFKParameterAdapterStrengths: [2]], off: [String: Any] = [NFKParameterAdapterStrengths: [0]]
        XCTAssertNotEqual(try enlarged(strong), try enlarged(off))
        let many: [String: Any] = [NFKParameterAdapterStrengths: [1, 1]]
        XCTAssertThrowsError(try enlarged(many), "one adapter is held")
    }

    func testAWholeUNetReloadsInTheReleasesPlace() throws {
        try requireMLXRuntime()
        let model = tinyModel(), unet = try trained(model, .everything)
        let file = try NFKLatentRecipe.save(unet, trainable: .everything, toDirectoryURL: scratchDirectory())
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: model.pipeline.unet, from: file)
        let reloaded = Dictionary(uniqueKeysWithValues: model.pipeline.unet.parameters().flattened())
        for (key, value) in unet.parameters().flattened() {
            XCTAssertTrue(arrayEqual(try XCTUnwrap(reloaded[key], key), value).item(Bool.self), key)
        }
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let good = try examples()[0], unet = NFKMLXSDUNet(configuration: Self.tiny)
        XCTAssertThrowsError(try NFKMLXSDUpscaler.fineTune(unet, examples: { _ in [] }, steps: 1))
        var large = good
        large.small = MLXArray.zeros([32, 32, 3])
        var steps = 0
        XCTAssertThrowsError(try NFKMLXSDUpscaler.fineTune(unet, examples: { $0 < 2 ? [good] : [large] }, steps: 6,
                                                           observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("one color pixel"), "\(error)")
        }
        XCTAssertEqual(steps, 2, "a bad batch trains nothing")
        XCTAssertThrowsError(try NFKMLXSDUpscaler.backend(directoryURL: scratchDirectory(), adapterURLs: [], strengths: [1]))
    }

    // MARK: - The release

    // Synthetic latents at a quarter of the trained side, on the released UNet.
    func testTheReleasedUNetLearnsAPicture() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_UPSCALERUNET"] else {
            throw XCTSkip("set IK_VAL_UPSCALERUNET to the converted stable-diffusion-x4-upscaler UNet")
        }
        let unet = NFKMLXSDUNet(configuration: .upscaler)
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: unet, from: URL(fileURLWithPath: path))
        func smooth(_ channels: Int, _ seed: UInt64) -> MLXArray {
            NFKMLXResample.resizeBilinear(MLXRandom.normal([1, 4, 4, channels], key: MLXRandom.key(seed)), height: 32, width: 32)[0]
        }
        let mean = smooth(4, 1) * 12
        let example = NFKMLXSDUpscalerTrainingExample(mean: mean, logVariance: MLXArray.zeros([32, 32, 4]) - 10,
                                                      small: clip(smooth(3, 2), min: -1, max: 1), context: MLXArray.zeros([77, 1024]))
        // Four draws, since one timestep's loss says little about the others.
        let held = NFKMLXSDUpscaler.arrays(Array(repeating: example, count: 4), objective: .init(), seed: 501)
        let before = NFKMLXSDUpscaler.loss(unet, held).item(Float.self)
        try NFKMLXSDUpscaler.fineTune(unet, examples: { _ in [example] }, learningRate: 1e-3, steps: 64)
        let after = NFKMLXSDUpscaler.loss(unet, held).item(Float.self)
        print("sd upscaler release: held-out loss \(before) → \(after)")
        XCTAssertLessThan(after, 0.9 * before)
        let file = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory())
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))
    }
}
