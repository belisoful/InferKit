//
//  NFKMLXSelfForcingTests.swift
//  InferKitMLXTests
//
//  Self-Forcing: the flow schedule, the released checkpoint's structure, the causal sampler held to the reference's
//  `CausalInferencePipeline`, and the DMD distillation held to the reference's trainer, on a test-dev release where
//  the validation store holds them.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXSelfForcingTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    /// The cosine of two arrays, summed in double precision on the host.
    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.asType(.float32).asArray(Float.self), y = b.asType(.float32).asArray(Float.self)
        precondition(x.count == y.count, "sizes \(a.shape) and \(b.shape)")
        var dot = 0.0, xx = 0.0, yy = 0.0
        for i in x.indices {
            dot += Double(x[i]) * Double(y[i])
            xx += Double(x[i]) * Double(x[i])
            yy += Double(y[i]) * Double(y[i])
        }
        return dot / (xx.squareRoot() * yy.squareRoot())
    }

    private func value(_ key: String) throws -> String {
        guard let path = NFKMLXValidationConfig.environment[key] else {
            throw XCTSkip("set \(key)")
        }
        return path
    }

    private func testDev() throws -> URL {
        URL(fileURLWithPath: try value("IK_VAL_SELF_FORCING_TESTDEV"))
    }

    private func record(_ key: String) throws -> [String: MLXArray] {
        try MLX.loadArrays(url: URL(fileURLWithPath: try value(key)))
    }

    private var baseDirectory: String { NFKMLXSelfForcingGenerator.baseDirectoryPath }

    // MARK: The schedule

    func testTheScheduleFollowsTheReference() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_SELF_FORCING_PIPELINE")
        let schedule = NFKSelfForcingSchedule(shift: 5)
        XCTAssertEqual(schedule.sigmas, record["schedule.sigmas"]!.asArray(Float.self))
        XCTAssertEqual(schedule.timesteps, record["schedule.timesteps"]!.asArray(Float.self))
        XCTAssertEqual(try schedule.warped([1000, 750, 500, 250]), record["t2v.denoising_steps"]!.asArray(Float.self))
        XCTAssertEqual(try schedule.warped([1000, 600]), record["steps.denoising_steps"]!.asArray(Float.self))
        XCTAssertThrowsError(try schedule.warped([1001]), "a step past the table")
    }

    // MARK: The release

    func testTheReleasedCheckpointMatchesTheLoader() throws {
        try requireMLXRuntime()
        let root = URL(fileURLWithPath: try value("IK_VAL_SELF_FORCING_FILES"))
        let checkpoint = root.appendingPathComponent(NFKMLXSelfForcingGenerator.checkpointPath)
        let configuration = try NFKMLXWanOriginalRelease.transformerConfiguration(
            fromConfigURL: root.appendingPathComponent(baseDirectory).appendingPathComponent("config.json"))
        XCTAssertTrue(configuration.formsSinusoidsInFloat64)
        let net = NFKMLXWanTransformerNet(configuration)
        let built = Dictionary(net.parameters().flattened().map { ($0.0, $0.1.shape) }, uniquingKeysWith: { a, _ in a })
        // The index alone: the archive is mapped, and no tensor is read.
        let tensors = try NFKMLXTorchFormat.read(url: checkpoint).tensors
        var mapped = [String: [Int]]()
        for (key, tensor) in tensors {
            let name = try XCTUnwrap(NFKMLXSelfForcingGenerator.generatorName(key), key)
            let (module, value) = NFKMLXWanOriginalRelease.adaptedTransformer(
                key: NFKMLXWanOriginalRelease.transformerModuleKey(forRelease: name), value: MLXArray.zeros(tensor.shape))
            mapped[module] = value.shape
            XCTAssertEqual(NFKMLXWanOriginalRelease.releaseName(forModuleKey: module), name, "the inverse name of \(module)")
        }
        let missing = built.keys.filter { mapped[$0] == nil }.sorted()
        let unconsumed = mapped.keys.filter { built[$0] == nil }.sorted()
        let mismatched = built.compactMap { key, shape in mapped[key].flatMap { $0 == shape ? nil : "\(key) \(shape) vs \($0)" } }
        print("VALIDATION structure self-forcing-dmd: \(built.count) built, \(tensors.count) released, \(missing.count) missing, "
              + "\(unconsumed.count) unconsumed, \(mismatched.count) mismatched")
        XCTAssertTrue(missing.isEmpty, "the checkpoint lacks \(missing.prefix(5))")
        XCTAssertTrue(unconsumed.isEmpty, "the checkpoint ships \(unconsumed.prefix(5)) nothing reads")
        XCTAssertTrue(mismatched.isEmpty, "\(mismatched.prefix(5))")
    }

    func testACheckpointWithoutAGeneratorIsRefused() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("self-forcing-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try MLX.save(arrays: ["model.patch_embedding.bias": MLXArray.zeros([48])], url: url)
        XCTAssertThrowsError(try NFKMLXSelfForcingGenerator.generator(
            checkpointURL: url, baseDirectoryURL: directory.appendingPathComponent(baseDirectory), residency: .resident,
            precision: .checkpoint, quantizationBits: 0).withPipeline { _ in })
    }

    // MARK: Against the reference's sampler

    private struct Run {
        let name: String
        let prompt: String
        let steps: [Int]
        let latentFrames: Int
    }

    private let runs = [
        Run(name: "t2v", prompt: "A paper boat drifts down a rain-soaked street, cinematic", steps: [1000, 750, 500, 250],
            latentFrames: 9),
        Run(name: "steps", prompt: "A lantern sways over a quiet harbor at dusk", steps: [1000, 600], latentFrames: 6),
    ]

    /// A recorded run's clip, latent, and every block step's x0 from `generator`, fed the reference's draws.
    private func replayed(_ run: Run, generator: NFKMLXSelfForcingGenerator,
                          record: [String: MLXArray]) throws -> (clip: MLXArray, latent: MLXArray, steps: [MLXArray]) {
        generator.denoisingSteps = run.steps.map { NSNumber(value: $0) }
        var steps = [MLXArray]()
        let perBlock = run.steps.count - 1
        let result = try generator.generate(
            prompt: run.prompt, frames: 4 * (run.latentFrames - 1) + 1, width: 48, height: 32,
            noise: { _ in record["\(run.name).noise"]!.transposed(1, 0, 2, 3) },
            stepNoise: { block, step, _ in record["\(run.name).step_noise.\(block * perBlock + step)"]!.transposed(1, 0, 2, 3) },
            observer: { name, value in
                if name.hasPrefix("block") { steps.append(value) }
            })
        return (result.clip, result.latent, steps)
    }

    func testTheGeneratorFollowsTheCausalPipeline() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let record = try record("IK_PARITY_SELF_FORCING_PIPELINE")
        let generator = try NFKMLXSelfForcingGenerator.generator(directoryURL: directory, residency: .resident)
        for run in runs {
            let text = try generator.encodedFeatures([run.prompt])[0]
            let textFigure = cosine(text, record["\(run.name).prompt_embeds"]!)
            let (clip, latent, steps) = try replayed(run, generator: generator, record: record)
            // The reference calls the generator once a step and once a block for the cache; the steps' x0 are the
            // calls that are not the cache's.
            let calls = (0...).prefix { record["\(run.name).x0.\($0)"] != nil }.map { record["\(run.name).x0.\($0)"]! }
            let stepCalls = calls.enumerated().filter { ($0.offset + 1) % (run.steps.count + 1) != 0 }.map(\.element)
            XCTAssertEqual(steps.count, stepCalls.count, run.name)
            let stepFigure = zip(steps, stepCalls).map { cosine($0.transposed(1, 0, 2, 3), $1) }.min() ?? 0
            let latentFigure = cosine(latent.transposed(1, 0, 2, 3), record["\(run.name).latent"]!)
            let videoFigure = cosine(clip, record["\(run.name).video"]!)
            print("self forcing \(run.name): text \(textFigure), worst step x0 \(stepFigure), latent \(latentFigure), "
                  + "video \(videoFigure)")
            XCTAssertEqual(clip.shape, record["\(run.name).video"]!.shape, run.name)
            XCTAssertGreaterThan(textFigure, 0.9999999, "\(run.name) text")
            XCTAssertGreaterThan(stepFigure, 0.9999999, "\(run.name) step x0")
            XCTAssertGreaterThan(latentFigure, 0.9999999, "\(run.name) latent")
            XCTAssertGreaterThan(videoFigure, 0.9999999, "\(run.name) video")
        }
    }

    func testTheGeneratorFollowsTheReferenceThroughEveryResidency() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let record = try record("IK_PARITY_SELF_FORCING_PIPELINE")
        let run = runs[1]
        let resident = try NFKMLXSelfForcingGenerator.generator(directoryURL: directory, residency: .resident)
        XCTAssertTrue(resident.holdsStagesResident)
        let expected = try replayed(run, generator: resident, record: record).latent
        for residency in [NFKMLXResidency.staged, .automatic, .streamed, .paged] {
            let generator = try NFKMLXSelfForcingGenerator.generator(directoryURL: directory, residency: residency)
            let latent = try replayed(run, generator: generator, record: record).latent
            XCTAssertEqual(cosine(latent, expected), 1, accuracy: 1e-12, "\(residency.rawValue)")
            if residency == .staged {
                XCTAssertFalse(generator.holdsStagesResident)
                XCTAssertFalse(generator.isHoldingTextEncoder, "the staged text encoder is released after its pass")
            }
        }
        let base = directory.appendingPathComponent(baseDirectory)
        let packed = try NFKMLXSelfForcingGenerator.generator(
            checkpointURL: directory.appendingPathComponent(NFKMLXSelfForcingGenerator.checkpointPath),
            baseDirectoryURL: base, residency: .resident, precision: .float32, bits: 8, groupSize: 32)
        let packedLayers = try packed.withPipeline { pipeline in
            pipeline.transformer!.leafModules().flattened().filter { $0.1 is QuantizedLinear }.count }
        XCTAssertEqual(packedLayers, 2, "every block's feed-forward output packs")
        let packedFigure = cosine(try replayed(run, generator: packed, record: record).latent, expected)
        print("self forcing 8-bit: latent \(packedFigure)")
        XCTAssertEqual(packed.quantizationBits, 8)
        XCTAssertGreaterThan(packedFigure, 0.999, "8-bit")
    }

    func testTheBackendReturnsAClipAndTheRegistryReachesIt() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        NFKMLXSelfForcingGenerator.register()
        XCTAssertNoThrow(try NFKMLXModelRegistry.backend(named: NFKMLXSelfForcingGenerator.modelName, weightsURL: directory))
        let backend = try NFKMLXSelfForcingGenerator.generator(directoryURL: directory).inferenceBackend()
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "A lantern sways over a quiet harbor at dusk"],
                                          parameters: [NFKParameterFrameCount: 21, NFKParameterWidth: 48,
                                                       NFKParameterHeight: 32, NFKParameterSeed: 3])
        let result = try backend.runInference(for: request)
        let video = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        XCTAssertEqual(video.dimensions, CGSize(width: 48, height: 32))
        let refused = NFKInferenceRequest(inputs: [NFKInputPrompt: "x"],
                                          parameters: [NFKParameterFrameCount: 13, NFKParameterWidth: 48,
                                                       NFKParameterHeight: 32])
        XCTAssertThrowsError(try backend.runInference(for: refused), "4 latent frames are not whole blocks of 3")
    }

    // MARK: Against the reference's trainer

    /// The reference's draws, replayed in their order.
    private final class ReplayedDraws: NFKMLXSelfForcingDrawing {
        let record: [String: MLXArray]
        var index = 0
        init(_ record: [String: MLXArray]) { self.record = record }

        private func next(kind: Int) -> MLXArray {
            defer { index += 1 }
            precondition(record["draw_kind.\(index)"]!.item(Int.self) == kind, "draw \(index) is not of kind \(kind)")
            return record["draw.\(index)"]!
        }

        func integers(low: Int, high: Int, count: Int) -> [Int] {
            let drawn = next(kind: 0).asArray(Int64.self).map(Int.init)
            precondition(drawn.count == count && drawn.allSatisfy { (low ..< high).contains($0) }, "draw \(index - 1)")
            return drawn
        }

        func normal(_ shape: [Int]) -> MLXArray { next(kind: 1).reshaped(shape) }
    }

    /// A reference wrapper parameter's module key (`model.<original name>`).
    private func moduleKey(_ name: String) -> String {
        NFKMLXWanOriginalRelease.transformerModuleKey(forRelease: String(name.dropFirst("model.".count)))
    }

    private func figure(_ arrays: [String: MLXArray], prefix: String, record: [String: MLXArray]) -> (worst: Double, key: String) {
        var worst = (1.0, "")
        for (key, value) in record where key.hasPrefix(prefix) {
            let name = String(key.dropFirst(prefix.count))
            guard let mine = arrays[moduleKey(name)] else {
                XCTFail("no \(moduleKey(name)) for \(key)")
                continue
            }
            let reference = NFKMLXWanOriginalRelease.adaptedTransformer(key: "", value: value).1
            let similarity = value.size == 1 ? 1 - Double(abs((mine - reference).item(Float.self))) : cosine(mine, reference)
            if similarity < worst.0 { worst = (similarity, name) }
        }
        return worst
    }

    func testTheDistillationFollowsTheOfficialTrainer() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let record = try record("IK_PARITY_SELF_FORCING_DMD")
        let models = directory.appendingPathComponent("wan_models")
        let networks = try NFKMLXSelfForcingGenerator.distillationNetworks(
            checkpointURL: directory.appendingPathComponent(NFKMLXSelfForcingGenerator.checkpointPath),
            baseDirectoryURL: models.appendingPathComponent("Wan2.1-T2V-1.3B"),
            criticDirectoryURL: models.appendingPathComponent("Wan2.1-T2V-1.3B"),
            teacherDirectoryURL: models.appendingPathComponent("Wan2.1-T2V-14B"))
        var configuration = NFKMLXSelfForcingDistillation()
        configuration.latentHeight = 4
        configuration.latentWidth = 6
        configuration.emaStartStep = 2
        let draws = ReplayedDraws(record)
        let (steps, ema) = try NFKMLXSelfForcingGenerator.distill(
            generator: networks.generator, critic: networks.critic, teacher: networks.teacher,
            prompts: { record["prompt_embeds.\($0 % 2)"]! }, negativePrompt: record["negative_embeds"]!,
            configuration: configuration, steps: 7, draws: draws, observer: { _, _ in true })
        XCTAssertEqual(draws.index, (0...).prefix { record["draw.\($0)"] != nil }.count, "every recorded draw is read")
        let firstExit = record["draw.2"]!.asType(.int64)[0].item(Int.self)
        let ungraded = Set(record.keys.filter { $0.hasPrefix("final.generator.") }.map { String($0.dropFirst(16)) })
            .subtracting(record.keys.filter { $0.hasPrefix("grad.generator.") }.map { String($0.dropFirst(15)) })
        let context = Set(NFKMLXSelfForcingGenerator.textContextModules(networks.generator).flatMap { path, module in
            module.parameters().flattened().map {
                "model." + NFKMLXWanOriginalRelease.releaseName(forModuleKey: path + "." + $0.0)
            }
        })
        XCTAssertEqual(ungraded, firstExit == 0 ? [] : context, "the parameters the first update leaves ungraded")
        var worstLoss = 0.0
        for (iteration, step) in steps.enumerated() {
            if let reference = record["loss.generator.\(iteration)"] {
                let loss = try XCTUnwrap(step.generatorLoss, "iteration \(iteration) updates the generator")
                worstLoss = max(worstLoss, Double(abs(loss - reference.item(Float.self)) / abs(reference.item(Float.self))))
            } else {
                XCTAssertNil(step.generatorLoss, "iteration \(iteration)")
            }
            let critic = record["loss.critic.\(iteration)"]!.item(Float.self)
            worstLoss = max(worstLoss, Double(abs(step.criticLoss - critic) / abs(critic)))
        }
        let generator = Dictionary(uniqueKeysWithValues: networks.generator.parameters().flattened())
        let critic = Dictionary(uniqueKeysWithValues: networks.critic.parameters().flattened())
        let generatorFigure = figure(generator, prefix: "final.generator.", record: record)
        let criticFigure = figure(critic, prefix: "final.critic.", record: record)
        let emaFigure = figure(try XCTUnwrap(ema).shadow, prefix: "final.ema.", record: record)
        print("self forcing dmd: worst relative loss \(worstLoss), generator \(generatorFigure), critic \(criticFigure), "
              + "ema \(emaFigure)")
        XCTAssertLessThan(worstLoss, 1e-5, "losses")
        XCTAssertGreaterThan(generatorFigure.worst, 0.9999999, "generator \(generatorFigure.key)")
        XCTAssertGreaterThan(criticFigure.worst, 0.9999999, "critic \(criticFigure.key)")
        XCTAssertGreaterThan(emaFigure.worst, 0.9999999, "ema \(emaFigure.key)")
    }

    func testTheDistilledGeneratorSavesAndReloadsThroughItsFactory() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let models = directory.appendingPathComponent("wan_models")
        let base = models.appendingPathComponent("Wan2.1-T2V-1.3B")
        let checkpoint = directory.appendingPathComponent(NFKMLXSelfForcingGenerator.checkpointPath)
        let original = try NFKMLXSelfForcingGenerator.generator(directoryURL: directory, residency: .resident)
        let prompt = "A lantern sways over a quiet harbor at dusk"
        let networks = try NFKMLXSelfForcingGenerator.distillationNetworks(
            checkpointURL: checkpoint, baseDirectoryURL: base, criticDirectoryURL: base,
            teacherDirectoryURL: models.appendingPathComponent("Wan2.1-T2V-14B"))
        var configuration = NFKMLXSelfForcingDistillation()
        configuration.latentFrames = 6
        configuration.latentHeight = 4
        configuration.latentWidth = 6
        configuration.generatorLearningRate = 1e-2
        configuration.emaStartStep = 0
        configuration.emaDecay = 0.5
        let text = try original.encodedFeatures([prompt])[0]
        let negative = try original.encodedFeatures([NFKMLXSelfForcingDistillation.negativePrompt])[0]
        let (steps, ema) = try NFKMLXSelfForcingGenerator.distill(
            generator: networks.generator, critic: networks.critic, teacher: networks.teacher, prompts: { _ in text },
            negativePrompt: negative, configuration: configuration, steps: 2,
            draws: NFKMLXSelfForcingSeededDraws(seed: 5))
        XCTAssertEqual(steps.count, 2)
        XCTAssertNotNil(steps[0].generatorLoss)
        XCTAssertNil(steps[1].generatorLoss)
        let saved = FileManager.default.temporaryDirectory.appendingPathComponent("self-forcing-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: saved) }
        try NFKMLXSelfForcingGenerator.saveCheckpoint(generator: networks.generator, ema: ema, to: saved)
        let reloaded = try NFKMLXSelfForcingGenerator.generator(checkpointURL: saved, baseDirectoryURL: base,
                                                               residency: .resident, precision: .checkpoint,
                                                               quantizationBits: 0)
        let averaged = try XCTUnwrap(ema).shadow
        let loaded = try reloaded.withPipeline { Dictionary(uniqueKeysWithValues: $0.transformer!.parameters().flattened()) }
        XCTAssertEqual(Set(loaded.keys), Set(averaged.keys))
        for (key, value) in averaged {
            XCTAssertEqual(cosine(loaded[key]!, value), 1, accuracy: 1e-12, "the average reloads at \(key)")
        }
        let before = try original.video(forPrompt: prompt, frames: 21, width: 48, height: 32, seed: 1)
        let after = try reloaded.video(forPrompt: prompt, frames: 21, width: 48, height: 32, seed: 1)
        XCTAssertLessThan(cosine(before, after), 0.9999, "the distilled generator changes the clip")
    }
}
