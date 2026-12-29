//
//  NFKMLXStableDiffusionTrainingRunnerTests.swift
//  InferKitMLXTests
//
//  Stable Diffusion's LoRA recipe under the training engine: the sizes images train at, the batches, and a
//  tiny release trained, stopped, and resumed.
//

import CoreGraphics
import InferKit
import MLX
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXStableDiffusionTrainingRunnerTests: XCTestCase {
    private var directory: URL!

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: directory)
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
    }

    // MARK: Fixtures

    private static let recipeName = "stable-diffusion-v1-5/lora"

    /// The recipe over the tiny release, whose networks have the same weights on every call.
    private static var tiny: NFKMLXStableDiffusionTrainingRunner {
        let configuration = NFKMLXSDTextToImageConfiguration.tiny
        return NFKMLXStableDiffusionTrainingRunner(
            modelIdentifier: "tiny", displayName: "Tiny", configuration: configuration, baseModel: "example/tiny",
            reader: { _ in
                try withRandomState(MLXRandom.RandomState(seed: 1)) {
                    try NFKMLXSDExampleReader(configuration: configuration, vae: NFKMLXSDAutoencoder(configuration: configuration.vae),
                                              textEncoder: NFKMLXSDTextEncoderNet(configuration: configuration.textEncoder),
                                              tokenizer: nil, resolution: nil)
                }
            },
            network: { _ in
                withRandomState(MLXRandom.RandomState(seed: 2)) { NFKMLXSDUNet(configuration: configuration.unet) }
            })
    }

    private func picture(width: Int, height: Int, red: CGFloat) throws -> CGImage {
        let context = try XCTUnwrap(CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                              space: CGColorSpaceCreateDeviceRGB(),
                                              bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        context.setFillColor(red: red, green: 0.3, blue: 0.6, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.setFillColor(red: 0.9, green: 0.9, blue: red, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: width / 2, height: height / 3))
        return try XCTUnwrap(context.makeImage())
    }

    /// Three wide pictures and two upright ones.
    private func items() throws -> NFKTrainingItemList {
        let sizes = [(60, 40), (40, 60), (90, 60), (30, 20), (20, 30)]
        return NFKTrainingItemList(items: try sizes.enumerated().map { index, size in
            NFKTrainingItem(inputs: [NFKInputPrompt: "picture \(index)"],
                            outputs: [NFKOutputImage: try picture(width: size.0, height: size.1, red: CGFloat(index) / 5)])
        })
    }

    private func tinyRequest(output: String) throws -> NFKTrainingRequest {
        let request = NFKTrainingRequest(recipeIdentifier: "tiny/lora", modelURL: directory, items: try items(),
                                         outputURL: directory.appendingPathComponent(output))
        request.settings = [NFKTrainingSettingSteps: 6, NFKTrainingSettingBatchSize: 2, NFKTrainingSettingLearningRate: 1e-2,
                            NFKTrainingSettingSeed: 5]
        return request
    }

    /// The tiny recipe without the check for a release's files, which the tiny one does not have.
    private struct Unchecked: NFKMLXTrainingRunner {
        let base = NFKMLXStableDiffusionTrainingRunnerTests.tiny
        var recipe: NFKTrainingRecipe { base.recipe }
        var imageSideMultiple: Int? { base.imageSideMultiple }
        func run(_ run: NFKMLXTrainingRun) throws { try base.run(run) }
    }

    @discardableResult
    private func finish(_ job: NFKTrainingJob, within seconds: TimeInterval = 120) -> NFKTrainingJob {
        let ended = expectation(description: "ended")
        job.completionHandler = { _ in ended.fulfill() }
        wait(for: [ended], timeout: seconds)
        return job
    }

    private func weights(_ url: URL) throws -> [String: [Float]] {
        try loadArrays(url: url).mapValues { $0.asArray(Float.self) }
    }

    // MARK: Sizes

    private func fit(_ width: Int, _ height: Int) -> NFKMLXTrainingImageFit {
        NFKMLXTrainingImageFit(imageWidth: width, imageHeight: height, resolution: 512, sideMultiple: 64)
    }

    func testAnImageOfATrainedProportionKeepsAllOfItself() {
        for (width, height, expected) in [(1000, 1000, [512, 512]), (1500, 1000, [576, 384]), (1000, 1500, [384, 576]),
                                          (3000, 1000, [768, 256])] {
            let fit = fit(width, height)
            XCTAssertEqual([fit.width, fit.height], expected)
            XCTAssertEqual(fit.trimmedFraction, 0)
            XCTAssertEqual(fit.cropRect, CGRect(x: 0, y: 0, width: width, height: height))
        }
    }

    func testAnyOtherImageStatesWhatItLosesAndIsNotStretched() {
        let wide = fit(1600, 900)
        XCTAssertEqual([wide.width, wide.height], [640, 384])
        XCTAssertEqual(wide.cropRect, CGRect(x: 50, y: 0, width: 1500, height: 900))
        XCTAssertEqual(wide.trimmedFraction, 0.0625, accuracy: 1e-9)
        for (width, height) in [(1601, 903), (4032, 3024), (777, 1333), (5000, 211), (3, 7)] {
            let fit = fit(width, height)
            XCTAssertLessThanOrEqual(fit.width * fit.height, 512 * 512)
            XCTAssertEqual(fit.width % 64, 0)
            XCTAssertEqual(fit.height % 64, 0)
            // Within the half pixel the cut is rounded to.
            let scale = (x: Double(fit.width) / fit.cropRect.width, y: Double(fit.height) / fit.cropRect.height)
            XCTAssertEqual(scale.x / scale.y, 1, accuracy: 0.5 / min(fit.cropRect.width, fit.cropRect.height) + 1e-9)
        }
    }

    func testTheEngineAnswersTheFitOfARequest() throws {
        let request = NFKTrainingRequest(recipeIdentifier: Self.recipeName, modelURL: directory, items: try items(),
                                         outputURL: directory.appendingPathComponent("out.safetensors"))
        let fit = try XCTUnwrap(NFKMLXTrainingEngine.shared.imageFit(for: request, imageWidth: 1500, imageHeight: 1000))
        XCTAssertEqual([fit.width, fit.height], [576, 384])
        request.settings = [NFKTrainingSettingResolution: 768]
        let larger = try XCTUnwrap(NFKMLXTrainingEngine.shared.imageFit(for: request, imageWidth: 1000, imageHeight: 1000))
        XCTAssertEqual([larger.width, larger.height], [768, 768])
        request.recipeIdentifier = "none"
        XCTAssertNil(NFKMLXTrainingEngine.shared.imageFit(for: request, imageWidth: 1000, imageHeight: 1000))
    }

    // MARK: Batches

    func testABatchHoldsOneSizeAndAnEpochReadsEveryItemOnce() {
        let groups = ["wide", "upright", "wide", "wide", "upright", "square"]
        var order = NFKMLXTrainingGroupedOrder(groups: groups, batchSize: 2, seed: 9)
        // Two batches of wide, one of upright, one of square.
        let batches = (0 ..< 12).map { order.batch(at: $0) }
        for batch in batches {
            XCTAssertEqual(Set(batch.map { groups[$0] }).count, 1)
        }
        for epoch in 0 ..< 3 {
            XCTAssertEqual(batches[epoch * 4 ..< epoch * 4 + 4].flatMap { $0 }.sorted(), Array(0 ..< 6))
        }
        var late = NFKMLXTrainingGroupedOrder(groups: groups, batchSize: 2, seed: 9)
        XCTAssertEqual(late.batch(at: 10), batches[10])
        XCTAssertEqual(late.batch(at: 1), batches[1])
    }

    // MARK: The recipe

    func testTheRecipeAgreesWithTheCatalog() throws {
        let recipe = try XCTUnwrap(NFKMLXTrainingEngine.shared.recipe(withIdentifier: Self.recipeName))
        let model = try XCTUnwrap(NFKMLXModelDescriptors.modelDescriptors().first { $0.identifier == recipe.modelIdentifier })
        XCTAssertTrue(model.adapterBases.contains(try XCTUnwrap(recipe.adapterBase)))
        XCTAssertEqual(recipe.settings.first { $0.key == NFKTrainingSettingResolution }?.defaultValue as? Int, 512)
        XCTAssertEqual(NFKMLXTrainingEngine.shared.recipes(forModelIdentifier: model.identifier), [recipe])
    }

    func testTheMemoryEstimateIsRecordedBetweenTwoRunsOrUnknown() throws {
        let request = NFKTrainingRequest(recipeIdentifier: Self.recipeName, modelURL: directory, items: try items(),
                                         outputURL: directory.appendingPathComponent("out.safetensors"))
        func estimate(_ settings: [String: Any]) -> (bytes: Int?, basis: String) {
            request.settings = settings
            let estimate = NFKMLXTrainingEngine.shared.memoryEstimate(for: request)
            return (estimate.peakByteCount?.intValue, estimate.basis)
        }
        let half = NFKMLXTrainingSettingKey.halfPrecision
        XCTAssertEqual(estimate([:]).bytes, 6_220_000_000)
        XCTAssertEqual(estimate([:]).basis, NFKTrainingMemoryBasisMeasured)
        XCTAssertEqual(estimate([half: true]).bytes, 4_230_000_000)
        XCTAssertEqual(estimate([NFKTrainingSettingResolution: 768, half: true]).bytes, 4_810_000_000)

        for settings in [[NFKTrainingSettingResolution: 640], [NFKTrainingSettingBatchSize: 2]] {
            let between = estimate(settings)
            XCTAssertEqual(between.basis, NFKTrainingMemoryBasisApproximate)
            let bytes = try XCTUnwrap(between.bytes)
            XCTAssertTrue((6_220_000_001 ..< 6_290_000_000).contains(bytes), "\(bytes)")
        }
        XCTAssertEqual(estimate([NFKTrainingSettingRank: 5]).bytes, 6_223_190_000)
        XCTAssertEqual(estimate([NFKTrainingSettingResolution: 256]).bytes, 6_220_000_000)
        XCTAssertNil(estimate([NFKTrainingSettingResolution: 1024]).bytes)
        XCTAssertEqual(estimate([NFKTrainingSettingBatchSize: 3]).basis, NFKTrainingMemoryBasisUnknown)
    }

    func testAFolderOfAnotherModelIsRefused() throws {
        let request = NFKTrainingRequest(recipeIdentifier: Self.recipeName, modelURL: directory, items: try items(),
                                         outputURL: directory.appendingPathComponent("out.safetensors"))
        XCTAssertEqual(NFKMLXTrainingEngine.shared.problems(with: request).map(\.code), [NFKTrainingProblemMissingModel])
        for file in ["unet/diffusion_pytorch_model.safetensors", "vae/diffusion_pytorch_model.safetensors",
                     "text_encoder/model.safetensors"] {
            let url = directory.appendingPathComponent(file)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: url)
        }
        let configuration = directory.appendingPathComponent("unet/config.json")
        try Data(#"{"cross_attention_dim": 768, "in_channels": 9}"#.utf8).write(to: configuration)
        XCTAssertEqual(NFKMLXTrainingEngine.shared.problems(with: request).map(\.key), ["modelURL"])
        try Data(#"{"cross_attention_dim": 768, "in_channels": 4}"#.utf8).write(to: configuration)
        XCTAssertEqual(NFKMLXTrainingEngine.shared.problems(with: request), [])
    }

    // MARK: Runs

    func testAStoppedAndResumedRunOverMixedSizesEqualsAnUninterruptedOne() throws {
        try requireMLXRuntime()
        let engine = NFKMLXTrainingEngine(runners: [Unchecked()])
        let checkpoints = directory.appendingPathComponent("checkpoints")
        let whole = try tinyRequest(output: "whole.safetensors")
        whole.checkpointDirectoryURL = checkpoints
        whole.checkpointInterval = 3
        let wholeJob = finish(try engine.startTraining(whole))
        XCTAssertNil(wholeJob.error)
        XCTAssertEqual(wholeJob.stepReports.count, 6)
        let checkpoint = try XCTUnwrap(wholeJob.checkpoints.first)
        XCTAssertEqual(checkpoint.completedSteps, 3)

        let rest = try tinyRequest(output: "rest.safetensors")
        rest.resumeCheckpointURL = checkpoint.directoryURL
        let resumed = finish(try engine.startTraining(rest))
        XCTAssertNil(resumed.error)
        XCTAssertEqual(resumed.stepReports.map(\.loss), wholeJob.stepReports.suffix(3).map(\.loss))
        XCTAssertEqual(try weights(rest.outputURL), try weights(whole.outputURL))

        let report = try NFKModelCatalog().inspectAdapter(at: rest.outputURL, forModelIdentifier: nil)
        XCTAssertEqual(report.rank, 4)
        XCTAssertEqual(report.baseModelName, "example/tiny")
    }

    /// The converted network trains exactly as the trainer's own half-precision copy of it does.
    func testAHalvedNetworkTrainsAsTheTrainersCopyDoes() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXSDTextToImageConfiguration.tiny
        let shape = [configuration.sampleSize, configuration.sampleSize, 4]
        let example = NFKMLXSDTrainingExample(
            mean: MLXRandom.normal(shape, key: MLXRandom.key(3)), logVariance: MLXArray.zeros(shape),
            context: MLXRandom.normal([8, configuration.unet.crossAttentionDimensions], key: MLXRandom.key(4)))
        func trained(halved: Bool) throws -> (losses: [Float], adapters: [String: [Float]]) {
            let unet = withRandomState(MLXRandom.RandomState(seed: 2)) { NFKMLXSDUNet(configuration: configuration.unet) }
            if halved {
                NFKMLXStableDiffusionTrainingRunner.halve(unet)
                XCTAssertFalse(unet.parameters().flattened().contains { $0.1.dtype == .float32 })
            }
            let losses = try NFKMLXTextToImage.fineTune(unet, examples: { _ in [example] }, learningRate: 1e-2, steps: 3,
                                                        precision: .bfloat16)
            let adapters = unet.trainableParameters().flattened()
            XCTAssertTrue(adapters.allSatisfy { $0.1.dtype == .float32 }, "the adapters keep their float32 copy")
            return (losses, Dictionary(uniqueKeysWithValues: adapters.map { ($0.0, $0.1.asArray(Float.self)) }))
        }
        let copied = try trained(halved: false), halved = try trained(halved: true)
        XCTAssertEqual(halved.losses, copied.losses)
        XCTAssertEqual(halved.adapters, copied.adapters)
    }

    func testAnImageThatCannotBeReadEndsTheRunWithItsIndex() throws {
        try requireMLXRuntime()
        let request = try tinyRequest(output: "out.safetensors")
        let good = try XCTUnwrap((request.items as? NFKTrainingItemList)?.items.first)
        request.items = NFKTrainingItemList(items: [good, NFKTrainingItem(inputs: [NFKInputPrompt: 3],
                                                                         outputs: good.outputs)])
        let job = finish(try NFKMLXTrainingEngine(runners: [Unchecked()]).startTraining(request))
        let error = try XCTUnwrap(job.error as NSError?)
        XCTAssertEqual(error.code, NFKTrainingError.unusableItem.rawValue)
        XCTAssertEqual((error.userInfo[NFKTrainingProblemsKey] as? [NFKTrainingProblem])?.first?.itemIndex, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: request.outputURL.path))
    }

    /// A wide and an upright picture trained on the released weights, with each run's memory printed for the
    /// recipe's estimate. IK_SD15_LORA_PRECISIONS names the runs in order ("float", "half", or both, separated by
    /// a comma), and IK_SD15_LORA_RESOLUTION the resolution.
    func testTheReleasedRecipeTrainsBothPrecisions() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_SD15_DIR"] else {
            throw XCTSkip("set IK_VAL_SD15_DIR to the stable-diffusion-v1-5 directory")
        }
        let environment = ProcessInfo.processInfo.environment
        let precisions = (environment["IK_SD15_LORA_PRECISIONS"] ?? "float,half").split(separator: ",").map(String.init)
        let resolution = environment["IK_SD15_LORA_RESOLUTION"].flatMap { Int($0) } ?? 512
        let engine = NFKMLXTrainingEngine.shared
        let pictures = NFKTrainingItemList(items: try [(900, 600), (600, 900)].map { width, height in
            NFKTrainingItem(inputs: [NFKInputPrompt: "two flat colors"],
                            outputs: [NFKOutputImage: try picture(width: width, height: height, red: 0.8)])
        })
        func gigabytes(_ bytes: Int) -> String { String(format: "%.2f", Double(bytes) / 1e9) }
        var peaks = [String: Int]()
        for precision in precisions {
            let request = NFKTrainingRequest(recipeIdentifier: Self.recipeName, modelURL: URL(fileURLWithPath: path),
                                             items: pictures,
                                             outputURL: directory.appendingPathComponent("\(precision).safetensors"))
            request.settings = [NFKTrainingSettingSteps: 3, NFKTrainingSettingResolution: resolution,
                                NFKMLXTrainingSettingKey.halfPrecision: precision == "half"]
            XCTAssertEqual(engine.problems(with: request), [])
            NFKMLXGPU.clearCache()
            NFKMLXGPU.resetPeakMemory()
            let before = NFKMLXGPU.activeMemory
            let record = RunRecord()
            let job = try engine.startTraining(request)
            job.progressHandler = { record.note($0.phase) }
            job.stepHandler = { _, _ in record.notePeak() }
            finish(job, within: 1200)
            XCTAssertNil(job.error)
            XCTAssertEqual(job.stepReports.count, 3)
            XCTAssertTrue(job.stepReports.allSatisfy { $0.loss.isFinite })
            let after = NFKMLXGPU.activeMemory
            peaks[precision] = NFKMLXGPU.peakMemory
            print("MEMORY sd15-lora \(resolution)px batch 1 \(precision): active before \(gigabytes(before)) GB, peak "
                  + "\(gigabytes(NFKMLXGPU.peakMemory)) GB (by step \(record.peaks.map(gigabytes))), active after "
                  + "\(gigabytes(after)) GB, process peak \(NFKMLXTrainingMemoryProbe.footprintPeak) bytes, encoding "
                  + "\(String(format: "%.1f", record.encodingSeconds ?? -1)) s, seconds \(job.stepReports.map { String(format: "%.1f", $0.duration) })")
            XCTAssertLessThan(after - before, 100_000_000, "a finished run gives its memory back")
            let catalog = NFKModelCatalog()
            NFKMLXModelDescriptors.modelDescriptors().forEach { catalog.addDescriptor($0) }
            let report = try catalog.inspectAdapter(at: request.outputURL, forModelIdentifier: "stable-diffusion-v1-5")
            XCTAssertEqual(report.fit, .fits)
            XCTAssertEqual(report.baseModelName, "stable-diffusion-v1-5/stable-diffusion-v1-5")
        }
        if let float = peaks["float"], let half = peaks["half"] {
            XCTAssertLessThan(half, float)
        }
    }

    /// A long run over four picture sizes with checkpoints, whose footprint and step time are printed for every 25
    /// steps. IK_SD15_LORA_LONG_STEPS states the steps and IK_SD15_LORA_CHECKPOINTS the interval, 0 for none.
    /// IK_SD15_LORA_RESOLUTION sets the resolution, and IK_SD15_LORA_LONG_PRECISION "half" trains in bfloat16.
    func testALongReleasedRunHoldsItsMemoryAndPace() throws {
        try requireMLXRuntime()
        let environment = ProcessInfo.processInfo.environment
        guard let steps = environment["IK_SD15_LORA_LONG_STEPS"].flatMap({ Int($0) }),
              let path = NFKMLXValidationConfig.environment["IK_VAL_SD15_DIR"] else {
            throw XCTSkip("set IK_SD15_LORA_LONG_STEPS, and IK_VAL_SD15_DIR to the stable-diffusion-v1-5 directory")
        }
        let interval = environment["IK_SD15_LORA_CHECKPOINTS"].flatMap { Int($0) } ?? 100
        let sizes = [(1500, 900), (900, 1350), (900, 1150), (900, 1500)]
        let items = try (0 ..< 28).map { index in
            let size = sizes[index % sizes.count]
            return NFKTrainingItem(inputs: [NFKInputPrompt: "two flat colors"], outputs: [
                NFKOutputImage: try picture(width: size.0, height: size.1, red: CGFloat(index) / 28)])
        }
        let request = NFKTrainingRequest(recipeIdentifier: Self.recipeName, modelURL: URL(fileURLWithPath: path),
                                         items: NFKTrainingItemList(items: items),
                                         outputURL: directory.appendingPathComponent("long.safetensors"))
        let resolution = environment["IK_SD15_LORA_RESOLUTION"].flatMap { Int($0) } ?? 512
        let half = environment["IK_SD15_LORA_LONG_PRECISION"] == "half"
        request.settings = [NFKTrainingSettingSteps: steps, NFKTrainingSettingResolution: resolution,
                            NFKMLXTrainingSettingKey.halfPrecision: half]
        if interval > 0 {
            request.checkpointDirectoryURL = directory.appendingPathComponent("long-checkpoints")
            request.checkpointInterval = interval
        }
        NFKMLXGPU.clearCache()
        NFKMLXGPU.resetPeakMemory()
        let record = RunRecord()
        print("MEMORY sd15-lora long \(resolution)px \(half ? "half" : "float"): process peak before \(NFKMLXTrainingMemoryProbe.footprintPeak) bytes")
        let job = try NFKMLXTrainingEngine.shared.startTraining(request)
        job.stepHandler = { _, report in
            record.noteActive()
            if (report.index + 1) % 25 == 0 {
                print("MEMORY sd15-lora long step \(report.index + 1): process peak \(NFKMLXTrainingMemoryProbe.footprintPeak) bytes, "
                      + "MLX peak \(NFKMLXGPU.peakMemory), active \(NFKMLXGPU.activeMemory)")
            }
        }
        finish(job, within: 3600)
        XCTAssertNil(job.error)
        XCTAssertEqual(job.stepReports.count, steps)
        // A sample can fall inside the next step, so the lowest of each half is compared.
        let active = record.active, middle = active.count / 2
        XCTAssertLessThan(try XCTUnwrap(active[middle...].min()), try XCTUnwrap(active[..<middle].min()) + 50_000_000,
                          "a run holds no more memory at its end than at its start")
        let seconds = job.stepReports.map(\.duration)
        for start in stride(from: 0, to: seconds.count, by: 25) {
            let window = seconds[start ..< min(start + 25, seconds.count)].sorted()
            print("MEMORY sd15-lora long steps from \(start): median \(window[window.count / 2]) s, longest \(window[window.count - 1]) s")
        }
        print("MEMORY sd15-lora long end: process peak \(NFKMLXTrainingMemoryProbe.footprintPeak) bytes, MLX peak \(NFKMLXGPU.peakMemory)")
    }
}

/// The peak memory as of each step and the time the items took, recorded on the job's handler queue.
private final class RunRecord: @unchecked Sendable {
    private let lock = NSLock()
    private let start = Date()
    private var recorded = [Int]()
    private var activeBytes = [Int]()
    private var encoded: TimeInterval?

    var peaks: [Int] { lock.withLock { recorded } }
    var active: [Int] { lock.withLock { activeBytes } }
    /// From the start to the first report after the last item; nil when none came.
    var encodingSeconds: TimeInterval? { lock.withLock { encoded } }

    func notePeak() {
        let peak = NFKMLXGPU.peakMemory
        lock.withLock { recorded.append(peak) }
    }

    func noteActive() {
        let bytes = NFKMLXGPU.activeMemory
        lock.withLock { activeBytes.append(bytes) }
    }

    func note(_ phase: NFKTrainingPhase) {
        guard phase != .waiting, phase != .preparingItems else { return }
        lock.withLock { encoded = encoded ?? Date().timeIntervalSince(start) }
    }
}
