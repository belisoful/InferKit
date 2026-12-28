//
//  NFKMLXMarigoldTrainingTests.swift
//  InferKitMLXTests
//
//  Marigold's fine-tune against its own trainer (`run_reference.py marigold_loss`, IK_PARITY_MARIGOLD_LOSS): the noise, the
//  masked loss, every gradient on both of its noise schedules, and three updates; how a depth map is read; and train, save,
//  reload round trips for adapters and for the whole UNet.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXMarigoldTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_223)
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
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("marigold-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    /// The oracle's UNet: Marigold's geometry over two narrow levels.
    private static let tiny: NFKMLXSDUNetConfiguration = {
        var configuration = NFKMLXSDUNetConfiguration.marigold
        configuration.blockChannels = [32, 64]
        configuration.attends = [true, false]
        configuration.attentionHeads = [2, 4]
        configuration.onlyCrossAttention = [false, false]
        configuration.transformerLayers = [1, 1]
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

    /// A picture whose red rises from left to right.
    private func ramp(width: Int, height: Int) throws -> CGImage {
        let row = MLXArray((0 ..< width).map { Float($0) / Float(max(width - 1, 1)) }).reshaped([1, width, 1])
        let red = broadcast(row, to: [height, width, 1]), rest = MLXArray.ones([height, width, 2]) * 0.25
        return try NFKMLXImageBridge.cgImage(from: concatenated([red, rest], axis: 2), options: NFKMLXImageOptions())
    }

    /// A slope that recedes to the right, in meters.
    private func slope(width: Int, height: Int) -> MLXArray {
        let row = MLXArray((0 ..< width).map { 1 + Float($0) * 0.25 }).reshaped([1, width])
        return broadcast(row, to: [height, width])
    }

    /// A gray image of 16-bit values.
    private func gray(_ values: [UInt16], width: Int, height: Int) throws -> CGImage {
        let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
        let provider = try XCTUnwrap(CGDataProvider(data: data as CFData))
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 16, bitsPerPixel: 16, bytesPerRow: width * 2,
                                     space: CGColorSpaceCreateDeviceGray(), bitmapInfo: info, provider: provider, decode: nil,
                                     shouldInterpolate: false, intent: .defaultIntent))
    }

    private func reader(resolution: Int = 32) throws -> NFKMLXMarigoldExampleReader {
        let vae = NFKMLXSDAutoencoder(configuration: NFKMLXLatentDiffusionModelsTests.tinyVAE(.stableDiffusion))
        return try NFKMLXMarigoldExampleReader(vae: vae, context: MLXRandom.normal([2, 24]), resolution: resolution)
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
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_MARIGOLD_LOSS"] else {
            throw XCTSkip("set IK_PARITY_MARIGOLD_LOSS to the record of run_reference.py marigold_loss")
        }
        return Record(arrays: try MLX.loadArrays(url: URL(fileURLWithPath: path)))
    }

    private func recordedUNet(_ record: Record) throws -> NFKMLXSDUNet {
        let unet = NFKMLXSDUNet(configuration: Self.tiny)
        try NFKMLXWeights.apply(record.network("w::").map { ($0.key, $0.value) }, to: unet)
        return unet
    }

    private func batch(_ record: Record) throws -> [MLXArray] {
        try ["image", "depth", "valid", "context", "timesteps", "noise"].map { try record.array($0) }
    }

    private func levels(_ record: Record) -> [MLXArray] {
        (0 ..< 10).compactMap { record.arrays["noise.level.\($0)"] }
    }

    func testTheNoiseMatchesTheTrainers() throws {
        try requireMLXRuntime()
        let record = try record()
        let noise = NFKMLXMarigoldObjective.multiResolutionNoise(try record.array("noise.base"), levels: levels(record),
                                                                 strengths: try record.array("strengths"))
        XCTAssertLessThan(largest(noise - (try record.array("noise"))), 1e-5)
        var factors = try record.array("noise.factors").asArray(Float.self).map { $0 * 2 + 2 }.makeIterator()
        let sizes = NFKMLXMarigoldObjective.levelSizes(height: 12, width: 16) { factors.next() ?? 2 }
        XCTAssertEqual(sizes.map { [$0.height, $0.width] }, levels(record).map { [$0.dim(1), $0.dim(2)] })
        XCTAssertNil(factors.next(), "both stop at the same level")
    }

    func testTheLossAndItsGradientsMatchTheTrainersOnBothSchedules() throws {
        try requireMLXRuntime()
        let record = try record(), arrays = try batch(record), unet = try recordedUNet(record)
        for (prefix, rescales) in [("v10.", false), ("v11.", true)] {
            let objective = NFKMLXMarigoldObjective(rescalesTerminalSNR: rescales)
            let ratios = MLXArray(objective.schedule.ratios)
            XCTAssertLessThan(largest(ratios - (try record.array(prefix + "alphas_cumprod"))), 1e-6, prefix)
            let noisy = objective.noised(arrays[1], noise: arrays[5], timesteps: arrays[4])
            XCTAssertLessThan(largest(noisy - (try record.array(prefix + "noisy"))), 5e-6, prefix)
            let target = objective.target(latents: arrays[1], noise: arrays[5], timesteps: arrays[4])
            XCTAssertLessThan(largest(target - (try record.array(prefix + "target"))), 5e-6, prefix)

            let (losses, gradients) = valueAndGrad(model: unet) { net, arrays in
                [NFKMLXMarigold.loss(net, arrays, objective: objective)]
            }(unet, arrays)
            let expected = try record.array(prefix + "loss").item(Float.self)
            XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 2e-5 * max(expected, 1), prefix)
            let reference = record.network(prefix + "g::")
            var floor = 1.0
            for (key, value) in gradients.flattened() {
                let gradient = try XCTUnwrap(reference[key], key)
                let agreement = cosine(value, gradient)
                floor = min(floor, agreement)
                XCTAssertGreaterThan(agreement, 0.9999, "\(prefix) \(key)")
                XCTAssertEqual(largest(value), largest(gradient), accuracy: largest(gradient) * 0.01 + 1e-9, key)
            }
            XCTAssertEqual(gradients.flattened().count, reference.count)
            print("marigold loss \(prefix): \(losses[0].item(Float.self)) against \(expected), gradient cosine \(floor)")
        }
    }

    func testThreeUpdatesMatchTheTrainers() throws {
        try requireMLXRuntime()
        let record = try record(), arrays = try batch(record), unet = try recordedUNet(record)
        let schedule = NFKMLXMarigold.schedule(steps: 10, finalRatio: 0.01, warmupSteps: 2)
        for (step, rate) in try record.array("rates").asArray(Float.self).enumerated() {
            XCTAssertEqual(schedule.multiplier(step), rate, accuracy: 1e-6, "step \(step)")
        }
        let recipe = NFKLatentRecipe(trainable: .everything, optimizer: nil, steps: 3, seed: 0, recomputesBlocksInBackward: true,
                                     clipGradientNorm: nil, accumulationSteps: 1, precision: .float32,
                                     learningRateSchedule: schedule, checkpoint: nil, observer: nil)
        _ = try recipe.run(unet, reference: { NFKMLXAdam(learningRate: 1e-3) }, referenceSchedule: { .constant }, batch: { _ in arrays },
                           loss: { NFKMLXMarigold.loss($0, $1, objective: NFKMLXMarigoldObjective()) })
        let start = record.network("w::"), end = record.network("u::")
        var floor = 1.0
        for (key, value) in unet.parameters().flattened() {
            let origin = try XCTUnwrap(start[key], key), moved = try XCTUnwrap(end[key], key) - origin
            let agreement = cosine(value - origin, moved)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.999, key)
        }
        print("marigold updates: movement cosine \(floor)")
    }

    func testADepthMapIsReadAsTheTrainerReadsIt() throws {
        try requireMLXRuntime()
        let record = try record()
        let raw = try record.array("depth.raw")
        let normalized = try NFKMLXMarigoldExampleReader.normalized(raw.asArray(Float.self))
        let expected = try record.array("depth.normalized")
        XCTAssertLessThan(largest(MLXArray(normalized.values, raw.shape) - expected), 1e-5)
        let resized = NFKMLXMarigoldExampleReader.nearest(expected, height: 96, width: 128)
        XCTAssertTrue(arrayEqual(resized, try record.array("depth.resized")).item(Bool.self))
        let known = NFKMLXMarigoldExampleReader.nearest(MLXArray(normalized.known, raw.shape), height: 96, width: 128)
        XCTAssertTrue(arrayEqual(NFKMLXMarigoldExampleReader.cells(known, stride: 8), try record.array("depth.cells")).item(Bool.self))
    }

    func testTheDrawsAreRepeatableAndStandard() throws {
        try requireMLXRuntime()
        let objective = NFKMLXMarigoldObjective()
        let first = objective.draws(shape: [4, 24, 32, 4], seed: 8), again = objective.draws(shape: [4, 24, 32, 4], seed: 8)
        XCTAssertTrue(arrayEqual(first.noise, again.noise).item(Bool.self))
        XCTAssertEqual(variance(first.noise).item(Float.self), 1, accuracy: 1e-3)
        XCTAssertFalse(arrayEqual(first.noise, objective.draws(shape: [4, 24, 32, 4], seed: 9).noise).item(Bool.self))
        // The coarse levels carry over a neighborhood, so nearby cells agree more than plain noise's do.
        func agreement(_ objective: NFKMLXMarigoldObjective) -> Float {
            let noise = objective.draws(shape: [4, 24, 32, 4], seed: 8).noise
            return (noise[0..., 0..., 1..., 0...] * noise[0..., 0..., ..<31, 0...]).mean().item(Float.self)
        }
        XCTAssertGreaterThan(agreement(.init(annealsNoise: false)), 0.1)
        XCTAssertLessThan(abs(agreement(.init(multiResolutionStrength: nil))), 0.05)
        let steps = first.timesteps.asArray(Int32.self)
        XCTAssertTrue(steps.allSatisfy { (0 ..< 1000).contains($0) })
    }

    // MARK: - Examples

    func testAnExampleHoldsBothLatentsAndLeavesUnknownDepthOut() throws {
        try requireMLXRuntime()
        let reader = try reader(), picture = try ramp(width: 32, height: 20)
        let depth = slope(width: 32, height: 20)
        depth[0 ..< 8, 0 ..< 9] = MLXArray(Float(0))
        let example = try reader.example(image: picture, depth: depth)
        XCTAssertEqual(example.image.shape, [3, 4, 4], "20 rows pad to 24")
        XCTAssertEqual(example.depth.shape, [3, 4, 4])
        let expected: [Float] = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
        XCTAssertEqual(example.valid.asArray(Float.self), expected, "a cell with an unknown or a padded pixel teaches nothing")
        // The unit and the offset leave no trace.
        let scaled = try reader.example(image: picture, depth: which(depth .> 0, depth * 100 + 7, depth))
        XCTAssertLessThan(largest(scaled.depth - example.depth), 1e-3)
        let mirrored = try reader.example(image: picture, depth: depth, flipped: true)
        let row: [Float] = [1, 1, 0, 0]
        XCTAssertEqual(mirrored.valid[0].asArray(Float.self), row)
        XCTAssertThrowsError(try reader.example(image: picture, depth: slope(width: 20, height: 32)), "a depth is its picture's size")
        XCTAssertThrowsError(try reader.example(image: picture, depth: MLXArray.ones([20, 32])), "one distance has no range")
        XCTAssertThrowsError(try reader.example(image: picture, depth: MLXArray.zeros([20, 32])), "nothing is known")
    }

    func testAGrayImageKeepsItsSixteenBits() throws {
        try requireMLXRuntime()
        var values = [UInt16](repeating: 0, count: 32 * 16)
        for index in values.indices where index % 32 != 0 {
            values[index] = UInt16(1000 + index)
        }
        let read = try NFKMLXMarigoldExampleReader.depth(of: gray(values, width: 32, height: 16))
        XCTAssertEqual(read.shape, [16, 32])
        let restored: [UInt16] = (read * 65_535).asArray(Float.self).map { (value: Float) -> UInt16 in UInt16(value.rounded()) }
        XCTAssertEqual(restored, values)
        let reader = try reader(), picture = try ramp(width: 32, height: 16)
        XCTAssertNoThrow(try reader.example(image: picture, depthImage: gray(values, width: 32, height: 16)))
        XCTAssertThrowsError(try reader.example(image: picture, depthImage: picture), "a color picture is no depth map")
    }

    // MARK: - The release's schedule

    func testAReleaseStatesItsOwnSchedule() throws {
        let directory = try scratchDirectory(), folder = directory.appendingPathComponent("scheduler")
        XCTAssertEqual(try NFKMLXMarigoldModel.Schedule(directoryURL: directory), .init(), "v1.0's, where none is stated")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        func state(_ json: String) throws {
            try Data(json.utf8).write(to: folder.appendingPathComponent("scheduler_config.json"))
        }
        try state("""
        {"prediction_type": "v_prediction", "rescale_betas_zero_snr": true, "steps_offset": 1, "timestep_spacing": "trailing"}
        """)
        let schedule = try NFKMLXMarigoldModel.Schedule(directoryURL: directory)
        XCTAssertTrue(schedule.rescalesTerminalSNR)
        let sampler = NFKMLXMarigoldModel.makeScheduler(schedule)
        XCTAssertEqual(sampler.steps(4).map(\.train), [999, 749, 499, 249])
        XCTAssertLessThan(sampler.alphaBar(at: 999), 1e-10, "the last step holds no signal")
        XCTAssertEqual(sampler.alphaBar(at: 0), NFKMLXMarigoldModel.makeScheduler().alphaBar(at: 0), accuracy: 1e-6)
        XCTAssertTrue(try NFKMLXMarigoldObjective.release(directoryURL: directory).rescalesTerminalSNR)
        try state("{\"prediction_type\": \"epsilon\"}")
        XCTAssertThrowsError(try NFKMLXMarigoldModel.Schedule(directoryURL: directory))
    }

    // MARK: - The recipe

    private func examples(_ reader: NFKMLXMarigoldExampleReader) throws -> [NFKMLXMarigoldTrainingExample] {
        let picture = try ramp(width: 32, height: 32), depth = slope(width: 32, height: 32)
        return try [false, true].map { try reader.example(image: picture, depth: depth, flipped: $0) }
    }

    /// Trains a copy of `model`'s UNet and returns it.
    private func trained(_ model: NFKMLXMarigoldModel, _ trainable: NFKMLXLatentTrainable) throws -> NFKMLXSDUNet {
        let unet = NFKMLXSDUNet(configuration: Self.tiny), batch = try examples(reader())
        unet.update(parameters: model.pipeline.unet.parameters())
        let objective = NFKMLXMarigoldObjective(), held = NFKMLXMarigold.arrays(batch, objective: objective, seed: 501)
        let before = NFKMLXMarigold.loss(unet, held, objective: objective).item(Float.self)
        let losses = try NFKMLXMarigold.fineTune(unet, examples: { _ in batch }, trainable: trainable,
                                                 learningRate: trainable == .everything ? 1e-3 : 5e-3, steps: 40, seed: 3)
        XCTAssertEqual(losses.count, 40)
        XCTAssertLessThan(NFKMLXMarigold.loss(unet, held, objective: objective).item(Float.self), before)
        XCTAssertFalse(unet.recomputesBlocksInBackward, "the flag returns to its value")
        return unet
    }

    private func tinyModel() -> NFKMLXMarigoldModel {
        let model = NFKMLXMarigoldModel(unet: Self.tiny, vae: NFKMLXLatentDiffusionModelsTests.tinyVAE(.stableDiffusion), steps: 2,
                                        processingResolution: 32)
        model.pipeline.textContext = MLXRandom.normal([2, 24], key: MLXRandom.key(4))
        return model
    }

    func testAdaptersReloadBesideTheReleaseAndARequestSetsTheirStrength() throws {
        try requireMLXRuntime()
        let model = tinyModel()
        XCTAssertFalse(model.makeBackend().supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        let unet = try trained(model, .adapters)
        let file = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory())
        let latent = MLXRandom.normal([1, 4, 4, 8], key: MLXRandom.key(1)), step = MLXArray([Int32(300)])
        let learned = unet(latent, timestep: step, context: model.context)
        let base = model.pipeline.unet(latent, timestep: step, context: model.context)
        try model.attachAdapters([(file, 1)])
        XCTAssertLessThan(largest(model.pipeline.unet(latent, timestep: step, context: model.context) - learned), 1e-4)
        XCTAssertGreaterThan(largest(learned - base), 1e-3)

        let backend = model.makeBackend()
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        func depth(_ parameters: [String: Any]) throws -> [UInt8] {
            let request = NFKInferenceRequest(inputs: [NFKInputImage: try ramp(width: 32, height: 32)], parameters: parameters)
            let output = try backend.runInference(for: request).output(forKey: NFKOutputImage)
            return NFKMLXLatentDiffusionModelsTests.pixels(of: try NFKMLXLatentDiffusionModelsTests.cgImage(output))
        }
        let strong: [String: Any] = [NFKParameterAdapterStrengths: [2]], off: [String: Any] = [NFKParameterAdapterStrengths: [0]]
        XCTAssertNotEqual(try depth(strong), try depth(off))
        let many: [String: Any] = [NFKParameterAdapterStrengths: [1, 1]]
        XCTAssertThrowsError(try depth(many), "one adapter is held")
    }

    func testAWholeUNetReloadsInTheReleasesPlace() throws {
        try requireMLXRuntime()
        let model = tinyModel(), unet = try trained(model, .everything)
        let file = try NFKLatentRecipe.save(unet, trainable: .everything, toDirectoryURL: scratchDirectory())
        XCTAssertEqual(file.lastPathComponent, "diffusion_pytorch_model.safetensors")
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: model.pipeline.unet, from: file)
        let reloaded = Dictionary(uniqueKeysWithValues: model.pipeline.unet.parameters().flattened())
        for (key, value) in unet.parameters().flattened() {
            XCTAssertTrue(arrayEqual(try XCTUnwrap(reloaded[key], key), value).item(Bool.self), key)
        }
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let good = try examples(reader())[0], unet = NFKMLXSDUNet(configuration: Self.tiny)
        XCTAssertThrowsError(try NFKMLXMarigold.fineTune(unet, examples: { _ in [] }, steps: 1))
        var wide = good
        wide.context = MLXArray.zeros([2, 1024])
        var steps = 0
        XCTAssertThrowsError(try NFKMLXMarigold.fineTune(unet, examples: { $0 < 2 ? [good] : [wide] }, steps: 6,
                                                         observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("24 wide"), "\(error)")
        }
        XCTAssertEqual(steps, 2, "a bad batch trains nothing")
        XCTAssertThrowsError(try NFKMLXMarigold.backend(directoryURL: scratchDirectory(), adapterURLs: [], strengths: [1]))
    }

    // MARK: - The release

    // Synthetic latents at a quarter of the trained area, on the released UNet.
    func testTheReleasedUNetLearnsADepthMap() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_MARIGOLDUNET"] else {
            throw XCTSkip("set IK_VAL_MARIGOLDUNET to the converted marigold-depth-v1-0 UNet")
        }
        let unet = NFKMLXSDUNet(configuration: .marigold)
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: unet, from: URL(fileURLWithPath: path))
        func latent(_ seed: UInt64) -> MLXArray {
            NFKMLXResample.resizeBilinear(MLXRandom.normal([1, 4, 4, 4], key: MLXRandom.key(seed)), height: 32, width: 32)[0]
        }
        let example = NFKMLXMarigoldTrainingExample(image: latent(1), depth: latent(2), valid: MLXArray.ones([32, 32, 1]),
                                                    context: MLXArray.zeros([2, 1024]))
        // Four draws, since one timestep's loss says little about the others.
        let objective = NFKMLXMarigoldObjective()
        let held = NFKMLXMarigold.arrays(Array(repeating: example, count: 4), objective: objective, seed: 501)
        let before = NFKMLXMarigold.loss(unet, held, objective: objective).item(Float.self)
        try NFKMLXMarigold.fineTune(unet, examples: { _ in [example] }, learningRate: 1e-3, steps: 16)
        let after = NFKMLXMarigold.loss(unet, held, objective: objective).item(Float.self)
        print("marigold release: held-out loss \(before) → \(after)")
        XCTAssertLessThan(after, 0.9 * before)
        let file = try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: scratchDirectory())
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))
    }
}
