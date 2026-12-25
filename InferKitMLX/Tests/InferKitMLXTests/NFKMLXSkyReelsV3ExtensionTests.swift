//
//  NFKMLXSkyReelsV3ExtensionTests.swift
//  InferKitMLXTests
//
//  SkyReels V3 video extension: the roll plan, and the single-shot and shot-switching samplers held to SkyReels-V3's
//  own `SingleShotExtensionPipeline` and `ShotSwitchingExtensionPipeline` on a test-dev release, and the released
//  transformers' structure.
//

import CoreGraphics
import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXSkyReelsV3ExtensionTests: XCTestCase {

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
        URL(fileURLWithPath: try value("IK_VAL_SKYREELS_V3_V2V_TESTDEV"))
    }

    private func record() throws -> [String: MLXArray] {
        try MLX.loadArrays(url: URL(fileURLWithPath: try value("IK_PARITY_SKYREELS_V3_V2V_PIPELINE")))
    }

    private struct Run {
        let name: String
        let mode: NFKMLXSkyReelsV3ExtensionMode
        let prompt: String
        let negative: String?
        let seconds: Int
        let steps: Int
        let guidance: Float
    }

    private let runs = [
        Run(name: "single", mode: .singleShot, prompt: "A man walks slowly along a park path, leaning on a white cane.",
            negative: nil, seconds: 7, steps: 8, guidance: 1),
        Run(name: "shot", mode: .shotSwitching,
            prompt: "[ZOOM_IN_CUT] The scene cuts to a close-up of the man's face and upper torso.", negative: nil,
            seconds: 2, steps: 8, guidance: 1),
        Run(name: "shot_guided", mode: .shotSwitching, prompt: "[ZOOM_OUT_CUT] The shot cuts out to the whole park.",
            negative: "blurry, static", seconds: 2, steps: 3, guidance: 3),
    ]

    // MARK: Planning

    func testTheRollPlanFollowsTheReference() throws {
        XCTAssertEqual(NFKMLXSkyReelsV3ExtensionGenerator.rolls(seconds: 7), [5, 2])
        XCTAssertEqual(NFKMLXSkyReelsV3ExtensionGenerator.rolls(seconds: 15), [5, 5, 5])
        XCTAssertEqual(NFKMLXSkyReelsV3ExtensionGenerator.rolls(seconds: 3), [3])
        // 25 condition frames encode to 7 latent frames; `extend_video` keeps each roll's total a multiple of 8.
        let first = NFKMLXSkyReelsV3ExtensionGenerator.rollLatentFrames(seconds: 5, conditionLatentFrames: 7, padding: 0)
        XCTAssertEqual([first.frames, first.padding], [33, 3])
        let second = NFKMLXSkyReelsV3ExtensionGenerator.rollLatentFrames(seconds: 5, conditionLatentFrames: 7, padding: 3)
        XCTAssertEqual([second.frames, second.padding], [33, 6])
        let short = NFKMLXSkyReelsV3ExtensionGenerator.rollLatentFrames(seconds: 2, conditionLatentFrames: 7, padding: 3)
        XCTAssertEqual([short.frames, short.padding], [9, 0])
        XCTAssertEqual(NFKMLXSkyReelsV3ExtensionGenerator.nearestIndices(from: 60, to: 48).prefix(6), [0, 1, 2, 3, 5, 6])
        XCTAssertEqual(NFKMLXSkyReelsV3ExtensionGenerator.nearestIndices(from: 40, to: 32).last, 38)
    }

    // MARK: Against the reference's pipelines

    func testTheGeneratorFollowsTheReferencePipelines() throws {
        try requireMLXRuntime()
        let record = try record()
        let generator = try NFKMLXSkyReelsV3ExtensionGenerator.generator(
            directoryURL: try testDev(), residency: .resident, precision: .float32, bits: nil)
        for run in runs {
            generator.steps = run.steps
            generator.guidance = run.guidance
            let features = try generator.encodedFeatures([run.prompt] + (run.negative.map { [$0] } ?? []))
            var textFigure = cosine(features[0], record["\(run.name).prompt_embeds"]!)
            if run.negative != nil {
                textFigure = min(textFigure, cosine(features[1], record["\(run.name).negative_embeds"]!))
            }
            let source = record["\(run.name).source"]!.asType(.float32) / 255
            var steps = [String: MLXArray](), conditions = [Int: MLXArray]()
            let result = try generator.generate(
                prompt: run.prompt, video: source, mode: run.mode, seconds: run.seconds, negativePrompt: run.negative,
                width: 48, height: 32, noise: { roll, _ in record["\(run.name).noise.\(roll)"]! },
                observer: { name, value in
                    if name.contains("step") { steps[name] = value }
                    if name.hasSuffix("condition"), let roll = Int(name.dropFirst(4).dropLast(9)) { conditions[roll] = value }
                })
            let rolls = result.latents.count
            let perStep = run.guidance > 1 ? 2 : 1
            var stepFigure = 1.0, latentFigure = 1.0
            let conditionFigure = cosine(try XCTUnwrap(conditions[0]), record["\(run.name).condition.0"]!)
            for roll in 0 ..< rolls {
                latentFigure = min(latentFigure, cosine(result.latents[roll], record["\(run.name).latent.\(roll)"]!))
                for step in 0 ..< run.steps {
                    let call = (roll * run.steps + step) * perStep
                    var expected = record["\(run.name).call.\(call)"]!
                    if perStep == 2 {
                        let unconditioned = record["\(run.name).call.\(call + 1)"]!
                        expected = unconditioned + run.guidance * (expected - unconditioned)
                    }
                    let observed = try XCTUnwrap(steps["roll\(roll)step\(step)"], "\(run.name) roll \(roll) step \(step)")
                    stepFigure = min(stepFigure, cosine(observed, expected))
                }
            }
            XCTAssertNil(record["\(run.name).condition.\(rolls)"], "\(run.name): the reference ran \(rolls) rolls")
            XCTAssertNil(record["\(run.name).call.\(rolls * run.steps * perStep)"], "\(run.name): every call is held")
            let video = record["\(run.name).video"]!
            XCTAssertEqual(result.clip.shape, video.shape, run.name)
            let videoFigure = cosine(result.clip, video)
            let firstRollFrames = rolls > 1
                ? 4 * result.latents[0].dim(1) + 4 * (try XCTUnwrap(conditions[0]).dim(1) - 1) + 1
                    - NFKMLXSkyReelsV3ExtensionGenerator.conditionFrames
                : video.dim(0)
            let firstRollFigure = cosine(result.clip[0 ..< firstRollFrames], video[0 ..< firstRollFrames])
            let byteGaps = MLX.round(abs(result.clip - video) * 255)
            let gap = byteGaps.max().item(Float.self), differing = (byteGaps .> 0).sum().item(Int.self)
            // Each later roll continues the reference's own last 25 frames: its condition from those bytes isolates the
            // seam from the bytes the truncation turns at a boundary.
            var seamFigure = 1.0
            if rolls > 1 {
                let carried = try generator.withPipeline(run.mode) { pipeline -> [MLXArray] in
                    var end = 0
                    return try (0 ..< rolls - 1).map { roll in
                        end += 4 * result.latents[roll].dim(1) + 4 * (try XCTUnwrap(conditions[roll]).dim(1) - 1) + 1
                            - NFKMLXSkyReelsV3ExtensionGenerator.conditionFrames
                        let frames = MLX.round(video[(end - NFKMLXSkyReelsV3ExtensionGenerator.conditionFrames) ..< end] * 255)
                        return pipeline.encoded(frames / Float(127.5) - 1)
                    }
                }
                for (index, condition) in carried.enumerated() {
                    seamFigure = min(seamFigure, cosine(condition, record["\(run.name).condition.\(index + 1)"]!))
                }
            }
            let ownConditionFigure = (1 ..< max(rolls, 1)).map {
                cosine(conditions[$0]!, record["\(run.name).condition.\($0)"]!)
            }.min() ?? 1
            print("skyreels v3 v2v \(run.name): text \(textFigure), condition \(conditionFigure), carried conditions "
                  + "\(seamFigure) (from its own bytes \(ownConditionFigure)), worst step \(stepFigure), latents "
                  + "\(latentFigure), first roll's clip \(firstRollFigure), clip \(videoFigure), \(differing) of "
                  + "\(video.size) bytes apart, the largest by \(gap)")
            XCTAssertGreaterThan(textFigure, 0.9999999, "\(run.name) text")
            XCTAssertGreaterThan(conditionFigure, 0.9999999, "\(run.name) condition")
            XCTAssertGreaterThan(seamFigure, 0.9999999, "\(run.name) carried conditions, from the reference's frames")
            XCTAssertGreaterThan(stepFigure, 0.9999999, "\(run.name) steps")
            XCTAssertGreaterThan(latentFigure, 0.9999999, "\(run.name) latents")
            XCTAssertGreaterThan(firstRollFigure, 0.9999999, "\(run.name) first roll's clip")
            // The clip is bytes cut by truncation: a value at a boundary turns a byte, and a later roll reads those bytes.
            XCTAssertLessThanOrEqual(gap, 1, "\(run.name): the clip's bytes are at most one apart")
        }
        XCTAssertThrowsError(try generator.generate(
            prompt: "x", video: MLXArray.zeros([30, 40, 60, 3]), mode: .shotSwitching, seconds: 6, negativePrompt: nil,
            width: 48, height: 32, noise: { MLXArray.zeros($1) }, observer: nil), "a shot switch runs 2 to 5 seconds")
        XCTAssertThrowsError(try generator.generate(
            prompt: "x", video: MLXArray.zeros([30, 40, 60, 3]), mode: .singleShot, seconds: 4, negativePrompt: nil,
            width: 48, height: 32, noise: { MLXArray.zeros($1) }, observer: nil), "a single shot runs 5 to 30 seconds")
    }

    func testTheBackendReturnsAClipAndTheRegistryReachesIt() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        NFKMLXSkyReelsV3ExtensionGenerator.register()
        XCTAssertNoThrow(try NFKMLXModelRegistry.backend(named: NFKMLXSkyReelsV3ExtensionGenerator.modelName,
                                                          weightsURL: directory))
        let generator = try NFKMLXSkyReelsV3ExtensionGenerator.generator(directoryURL: directory)
        // The released sizes start near 400,000 pixels; a one-entry table keeps the clip at the test-dev's 48 × 32.
        generator.sizes = ["TEST": [("0.67", 32, 48)]]
        MLXRandom.seed(5)
        let source = try XCTUnwrap(NFKMLXGenerationBackend.videoResult(
            MLX.round(MLXRandom.uniform(0 ..< 1, [12, 40, 60, 3]) * 255) / 255, framesPerSecond: 24,
            identifier: "source").output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        let result = try generator.inferenceBackend().runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "[CUT_AWAY] The shot cuts away to the sky", NFKMLXVideoInputKey.sourceVideo: source],
            parameters: [NFKMLXGenerationParameterKey.extensionMode: 1, NFKParameterDurationSeconds: 2, NFKParameterSteps: 1,
                         NFKParameterSeed: 2, NFKMLXGenerationParameterKey.resolution: "TEST"]))
        let video = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        XCTAssertEqual(video.dimensions, CGSize(width: 48, height: 32))
        XCTAssertEqual(video.framesPerSecond, 24)
        XCTAssertThrowsError(try generator.inferenceBackend().runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "x"], parameters: [:])), "an extension needs a source video")
        XCTAssertThrowsError(try generator.inferenceBackend().runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "x", NFKMLXVideoInputKey.sourceVideo: source],
            parameters: [NFKMLXGenerationParameterKey.extensionMode: 2])), "the modes are 0 and 1")
        XCTAssertThrowsError(try generator.inferenceBackend().runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "x", NFKMLXVideoInputKey.sourceVideo: source],
            parameters: [NFKMLXGenerationParameterKey.extensionMode: 1, NFKMLXGenerationParameterKey.resolution: "TEST",
                         NFKParameterDurationSeconds: 6])), "a cut runs 2 to 5 seconds") { error in
            XCTAssertTrue(error.localizedDescription.contains("2 to 5 seconds"), error.localizedDescription)
        }
    }

    // MARK: Customization

    func testEachTransformerTrainsSavesAndReloadsThroughItsFactory() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let generator = try NFKMLXSkyReelsV3ExtensionGenerator.generator(
            directoryURL: directory, residency: .resident, precision: .float32, bits: nil)
        MLXRandom.seed(3)
        let video = MLXRandom.uniform(0 ..< 1, [5, 32, 48, 3])
        let example = try generator.trainingExample(video: video, prompt: "A heron lands on a still pond")
        XCTAssertEqual(example.latent.shape, [16, 2, 4, 6])
        XCTAssertEqual(example.text.shape, [512, 32])
        XCTAssertThrowsError(try generator.trainingExample(video: video[0 ..< 4], prompt: "x"), "4 frames are not 4k + 1")
        var preset = NFKMLXSkyReelsV3ExtensionGenerator.diffSynthPreset
        preset.learningRate = 1e-2
        preset.warmupSteps = 0
        let draw = NFKMLXWanTrainingDraw(sigma: 0.5, timestep: 500, weight: 1)
        let noise = MLXRandom.normal(example.latent.shape, key: MLXRandom.key(9)), epsilon = MLXArray.zeros(noise.shape)
        let objective = preset.objective
        for mode in NFKMLXSkyReelsV3ExtensionMode.allCases {
            let net = try NFKMLXSkyReelsV3ExtensionGenerator.network(directoryURL: directory, mode: mode, precision: .float32)
            XCTAssertFalse(net.config.formsRotaryAnglesInFloat64, "SkyReels V3 forms its rotary angles in float32")
            let losses = try NFKMLXSkyReelsV3ExtensionGenerator.fineTune(net, examples: { _ in [example] }, preset: preset,
                                                                         steps: 3, seed: 7)
            XCTAssertEqual(losses.count, 3)
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("skyreels-v3-v2v-lora-\(UUID().uuidString).safetensors")
            defer { try? FileManager.default.removeItem(at: url) }
            try NFKMLXSkyReelsV3ExtensionGenerator.saveAdapters(of: net, to: url, preset: preset)
            let trained = objective.prediction(net, example: example, draw: draw, noise: noise, epsilon: epsilon)
            let before = try generator.withPipeline(mode) {
                objective.prediction($0.transformer!, example: example, draw: draw, noise: noise, epsilon: epsilon)
            }
            try generator.addAdapter(at: url, scale: 1, mode: mode)
            XCTAssertEqual(generator.adapterCount(for: mode), 1)
            let after = try generator.withPipeline(mode) {
                objective.prediction($0.transformer!, example: example, draw: draw, noise: noise, epsilon: epsilon)
            }
            let untrained = cosine(before, trained), reloaded = cosine(after, trained)
            print("skyreels v3 v2v lora \(mode.transformerDirectory): reloaded \(reloaded), untrained \(untrained)")
            XCTAssertLessThan(untrained, 0.9999, "three steps at 1e-2 move the prediction")
            XCTAssertLessThan((after - trained).abs().max().item(Float.self), 1e-3, "the generator's transformer reads the adapter")
        }
        generator.removeAdapters()
        XCTAssertEqual(generator.adapterCount(for: .singleShot) + generator.adapterCount(for: .shotSwitching), 0)
    }

    // MARK: The release

    func testBothReleasedTransformersMatchTheLoader() throws {
        try requireMLXRuntime()
        guard let root = NFKMLXValidationConfig.environment["IK_SHAPES_ROOT"] else { throw XCTSkip("set IK_SHAPES_ROOT") }
        for name in ["skyreels-v3-v2v-14b", "skyreels-v3-v2v-14b-shot"] {
            let directory = URL(fileURLWithPath: root).appendingPathComponent(name)
            guard let data = try? Data(contentsOf: directory.appendingPathComponent("shapes.json")),
                  let released = try JSONSerialization.jsonObject(with: data) as? [String: [Int]] else {
                throw XCTSkip("fetch \(name) with Tools/validation-assets/shapes.py")
            }
            var configuration = try NFKMLXWanOriginalRelease.transformerConfiguration(
                fromConfigURL: directory.appendingPathComponent("config.json"))
            configuration.formsRotaryAnglesInFloat64 = false
            let net = NFKMLXWanTransformerNet(configuration)
            let built = Dictionary(net.parameters().flattened().map { ($0.0, $0.1.shape) }, uniquingKeysWith: { a, _ in a })
            var mapped = [String: [Int]]()
            for (key, shape) in released {
                let (module, value) = NFKMLXWanOriginalRelease.adaptedTransformer(
                    key: NFKMLXWanOriginalRelease.transformerModuleKey(forRelease: key), value: MLXArray.zeros(shape))
                mapped[module] = value.shape
            }
            let missing = built.keys.filter { mapped[$0] == nil }.sorted()
            let unconsumed = mapped.keys.filter { built[$0] == nil }.sorted()
            let mismatched = built.compactMap { key, shape in mapped[key].flatMap { $0 == shape ? nil : "\(key) \(shape) vs \($0)" } }
            print("VALIDATION structure \(name): \(built.count) built, \(released.count) released, "
                  + "\(missing.count) missing, \(unconsumed.count) unconsumed, \(mismatched.count) mismatched")
            XCTAssertTrue(missing.isEmpty, "\(name) \(missing.prefix(5))")
            XCTAssertTrue(unconsumed.isEmpty, "\(name) \(unconsumed.prefix(5))")
            XCTAssertTrue(mismatched.isEmpty, "\(name) \(mismatched.prefix(5))")
        }
    }
}
