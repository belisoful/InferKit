//
//  NFKMLXSkyReelsV3Tests.swift
//  InferKitMLXTests
//
//  SkyReels V3 reference-to-video: the size table, the letterbox, and the sampler held to SkyReels-V3's own
//  `WanSkyReelsA2WanT2VPipeline` on a test-dev release, and the released transformer's structure.
//

import CoreGraphics
import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXSkyReelsV3Tests: XCTestCase {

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

    private func record() throws -> [String: MLXArray] {
        try MLX.loadArrays(url: URL(fileURLWithPath: try value("IK_PARITY_SKYREELS_V3_R2V_PIPELINE")))
    }

    private struct Run {
        let name: String
        let prompt: String
        let negative: String
        let references: Int
        let steps: Int
        let guidance: Float
        let referenceGuidance: Float
    }

    private let runs = [
        Run(name: "plain", prompt: "A girl in a red coat walks her dog along a beach", negative: "", references: 2,
            steps: 4, guidance: 1, referenceGuidance: 1),
        Run(name: "guided", prompt: "A man reads a newspaper on a park bench", negative: "blurry, low quality",
            references: 1, steps: 3, guidance: 3, referenceGuidance: 2),
    ]

    /// `[H, W, 3]` uint8 pixels as an sRGB `CGImage`.
    private func image(_ pixels: MLXArray) throws -> CGImage {
        try NFKMLXImageBridge.cgImage(from: pixels.asType(.float32) / 255, options: NFKMLXImageOptions())
    }

    // MARK: Sizes and references

    func testTheSizeTableFollowsTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        let shapes = record["sizes.shapes"]!.asArray(Int32.self).map(Int.init)
        for resolution in ["480P", "540P", "720P"] {
            let picks = record["sizes.\(resolution)"]!.asArray(Int32.self).map(Int.init)
            for index in 0 ..< shapes.count / 2 {
                let size = try NFKMLXSkyReelsV3ReferenceGenerator.size(
                    width: shapes[2 * index], height: shapes[2 * index + 1], resolution: resolution)
                XCTAssertEqual([size.height, size.width], [picks[2 * index], picks[2 * index + 1]],
                               "\(resolution) \(shapes[2 * index]) × \(shapes[2 * index + 1])")
            }
        }
        XCTAssertThrowsError(try NFKMLXSkyReelsV3ReferenceGenerator.size(width: 10, height: 10, resolution: "1080P"))
    }

    func testTheLetterboxFollowsTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        for run in runs {
            for index in 0 ..< run.references {
                let picture = try image(record["\(run.name).reference.\(index)"]!)
                let boxed = try NFKMLXSkyReelsV3ReferenceGenerator.letterboxed(picture, width: 48, height: 32)
                let bytes = ((boxed + 1) / 2 * 255).round().asType(.int32)
                let reference = record["\(run.name).letterboxed.\(index)"]!.asType(.int32)
                XCTAssertEqual(bytes.shape, reference.shape)
                let gap = (bytes - reference).abs().max().item(Int32.self)
                XCTAssertEqual(gap, 0, "\(run.name) reference \(index): PIL's Lanczos onto white")
            }
        }
    }

    // MARK: Against the reference's pipeline

    func testTheGeneratorFollowsTheReferencePipeline() throws {
        try requireMLXRuntime()
        let record = try record()
        let generator = try NFKMLXSkyReelsV3ReferenceGenerator.generator(
            directoryURL: URL(fileURLWithPath: try value("IK_VAL_SKYREELS_V3_R2V_TESTDEV")), residency: .resident,
            precision: .float32, bits: nil)
        for run in runs {
            generator.steps = run.steps
            generator.guidance = run.guidance
            generator.imageGuidance = run.referenceGuidance
            let features = try generator.base.withEncodedPrompts([run.prompt, run.negative]) { features, _, _ in features }
            let textFigure = min(cosine(features[0], record["\(run.name).prompt_embeds"]!),
                                 cosine(features[1], record["\(run.name).negative_embeds"]!))
            let references = (0 ..< run.references).map {
                record["\(run.name).letterboxed.\($0)"]!.asType(.float32) / 255 * 2 - 1
            }
            var steps = [MLXArray](), condition: MLXArray?
            let result = try generator.generate(
                prompt: run.prompt, references: references, negativePrompt: run.negative, frames: 9, width: 48,
                height: 32, noise: { _ in record["\(run.name).noise"]! },
                referenceNoise: { index, _ in record["\(run.name).reference_noise.\(index)"]! },
                observer: { name, value in
                    if name.hasPrefix("step") { steps.append(value) }
                    if name == "condition" { condition = value }
                })
            let calls = (0...).prefix { record["\(run.name).call.\($0)"] != nil }
                .map { record["\(run.name).call.\($0)"]![0..., 0 ..< 3] }
            let perStep = run.guidance > 1 ? 3 : 1
            XCTAssertEqual(calls.count, perStep * run.steps, run.name)
            let expected = stride(from: 0, to: calls.count, by: perStep).map { index -> MLXArray in
                guard perStep == 3 else { return calls[index] }
                let (guided, withoutText, withoutEither) = (calls[index], calls[index + 1], calls[index + 2])
                return withoutEither + run.referenceGuidance * (withoutText - withoutEither)
                    + run.guidance * (guided - withoutText)
            }
            let stepFigure = zip(steps, expected).map { cosine($0, $1) }.min() ?? 0
            let conditionFigure = cosine(try XCTUnwrap(condition), record["\(run.name).condition"]!)
            let latentFigure = cosine(result.latent, record["\(run.name).latent"]!)
            let videoFigure = cosine(result.clip, record["\(run.name).video"]!)
            print("skyreels v3 r2v \(run.name): text \(textFigure), condition \(conditionFigure), worst step "
                  + "\(stepFigure), latent \(latentFigure), video \(videoFigure)")
            XCTAssertEqual(steps.count, run.steps, run.name)
            XCTAssertEqual(result.clip.shape, record["\(run.name).video"]!.shape, run.name)
            XCTAssertGreaterThan(textFigure, 0.9999999, "\(run.name) text")
            XCTAssertGreaterThan(conditionFigure, 0.9999999, "\(run.name) condition")
            XCTAssertGreaterThan(stepFigure, 0.9999999, "\(run.name) steps")
            XCTAssertGreaterThan(latentFigure, 0.9999999, "\(run.name) latent")
            XCTAssertGreaterThan(videoFigure, 0.9999999, "\(run.name) video")
        }
        XCTAssertThrowsError(try generator.generate(
            prompt: "x", references: [], negativePrompt: nil, frames: 9, width: 48, height: 32,
            noise: { MLXArray.zeros($0) }, referenceNoise: { MLXArray.zeros($1) }, observer: nil), "no reference")
    }

    func testTheBackendReturnsAClipAndTheRegistryReachesIt() throws {
        try requireMLXRuntime()
        let directory = URL(fileURLWithPath: try value("IK_VAL_SKYREELS_V3_R2V_TESTDEV"))
        NFKMLXSkyReelsV3ReferenceGenerator.register()
        XCTAssertNoThrow(try NFKMLXModelRegistry.backend(named: NFKMLXSkyReelsV3ReferenceGenerator.modelName,
                                                          weightsURL: directory))
        let generator = try NFKMLXSkyReelsV3ReferenceGenerator.generator(directoryURL: directory)
        let record = try record()
        let picture = try image(record["plain.reference.0"]!)
        let size = try NFKMLXSkyReelsV3ReferenceGenerator.size(width: picture.width, height: picture.height,
                                                               resolution: "480P")
        let result = try generator.inferenceBackend().runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "A dog runs", NFKInputImage: [picture]],
            parameters: [NFKParameterDurationSeconds: 0, NFKParameterSteps: 1, NFKParameterSeed: 2,
                         NFKMLXGenerationParameterKey.resolution: "480P"]))
        let video = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        XCTAssertEqual(video.dimensions, CGSize(width: size.width, height: size.height))
        XCTAssertThrowsError(try generator.inferenceBackend().runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "x"], parameters: [:])), "a clip needs a reference image")
    }

    // MARK: Customization

    func testTheTransformerTrainsSavesAndReloadsThroughItsFactory() throws {
        try requireMLXRuntime()
        let directory = URL(fileURLWithPath: try value("IK_VAL_SKYREELS_V3_R2V_TESTDEV"))
        let generator = try NFKMLXSkyReelsV3ReferenceGenerator.generator(directoryURL: directory, residency: .resident)
        MLXRandom.seed(3)
        let example = try generator.trainingExample(video: MLXRandom.uniform(0 ..< 1, [5, 32, 48, 3]), prompt: "a dog runs")
        XCTAssertEqual(example.latent.shape, [16, 2, 4, 6])
        var preset = NFKMLXSkyReelsV3ReferenceGenerator.finetrainersPreset
        preset.learningRate = 1e-2
        preset.warmupSteps = 0
        let net = try NFKMLXSkyReelsV3ReferenceGenerator.network(directoryURL: directory)
        let losses = try NFKMLXSkyReelsV3ReferenceGenerator.fineTune(net, examples: { _ in [example] }, preset: preset,
                                                                     steps: 3, seed: 7)
        XCTAssertEqual(losses.count, 3)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("skyreels-v3-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXSkyReelsV3ReferenceGenerator.saveAdapters(of: net, to: url, preset: preset)
        let draw = NFKMLXWanTrainingDraw(sigma: 0.5, timestep: 500, weight: 1)
        let noise = MLXRandom.normal(example.latent.shape, key: MLXRandom.key(9)), epsilon = MLXArray.zeros(noise.shape)
        let objective = preset.objective
        let trained = objective.prediction(net, example: example, draw: draw, noise: noise, epsilon: epsilon)
        func predicted() throws -> MLXArray {
            try generator.base.withEncodedPrompts(["a dog runs"]) { _, _, transformer in
                objective.prediction(transformer, example: example, draw: draw, noise: noise, epsilon: epsilon)
            }
        }
        let before = try predicted()
        try generator.addAdapter(at: url, scale: 1)
        let after = try predicted()
        let untrained = cosine(before, trained), reloaded = cosine(after, trained)
        print("skyreels v3 r2v lora: reloaded \(reloaded), untrained \(untrained)")
        XCTAssertLessThan(untrained, 0.9999, "three steps at 1e-2 move the prediction")
        XCTAssertGreaterThan(reloaded, 0.99999, "the generator's transformer reads the trained adapters, at bfloat16")
        generator.removeAdapters()
    }

    // MARK: The release

    func testTheReleasedTransformerMatchesTheLoader() throws {
        try requireMLXRuntime()
        guard let root = NFKMLXValidationConfig.environment["IK_SHAPES_ROOT"] else { throw XCTSkip("set IK_SHAPES_ROOT") }
        let directory = URL(fileURLWithPath: root).appendingPathComponent("skyreels-v3-r2v-14b")
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("shapes.json")),
              let released = try JSONSerialization.jsonObject(with: data) as? [String: [Int]] else {
            throw XCTSkip("fetch skyreels-v3-r2v-14b with Tools/validation-assets/shapes.py")
        }
        let configuration = try NFKMLXWanRelease.transformerConfiguration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        XCTAssertFalse(configuration.formsSinusoidsInFloat64, "SkyReels V3 runs diffusers' float32 sinusoid")
        let net = NFKMLXWanTransformerNet(configuration)
        let built = Dictionary(net.parameters().flattened().map { ($0.0, $0.1.shape) }, uniquingKeysWith: { a, _ in a })
        var mapped = [String: [Int]]()
        for (key, shape) in released {
            let (module, value) = NFKMLXWanRelease.adaptedTransformer(key: key, value: MLXArray.zeros(shape))
            mapped[module] = value.shape
        }
        let missing = built.keys.filter { mapped[$0] == nil }.sorted()
        let unconsumed = mapped.keys.filter { built[$0] == nil }.sorted()
        let mismatched = built.compactMap { key, shape in mapped[key].flatMap { $0 == shape ? nil : "\(key) \(shape) vs \($0)" } }
        print("VALIDATION structure skyreels-v3-r2v-14b: \(built.count) built, \(released.count) released, "
              + "\(missing.count) missing, \(unconsumed.count) unconsumed, \(mismatched.count) mismatched")
        XCTAssertTrue(missing.isEmpty, "\(missing.prefix(5))")
        XCTAssertTrue(unconsumed.isEmpty, "\(unconsumed.prefix(5))")
        XCTAssertTrue(mismatched.isEmpty, "\(mismatched.prefix(5))")
    }
}
