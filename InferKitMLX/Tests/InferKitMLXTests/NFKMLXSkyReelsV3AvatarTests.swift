//
//  NFKMLXSkyReelsV3AvatarTests.swift
//  InferKitMLXTests
//
//  SkyReels V3 talking avatar: the speech front end and the long-video sampler held to SkyReels-V3's own audio
//  preprocessing and `TalkingAvatarPipeline` on a test-dev release, and the released transformer's structure.
//

import CoreGraphics
import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXSkyReelsV3AvatarTests: XCTestCase {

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
        URL(fileURLWithPath: try value("IK_VAL_SKYREELS_V3_A2V_TESTDEV"))
    }

    private func record() throws -> [String: MLXArray] {
        try MLX.loadArrays(url: URL(fileURLWithPath: try value("IK_PARITY_SKYREELS_V3_A2V_PIPELINE")))
    }

    private struct Run {
        let name: String
        let prompt: String
        let negative: String
        let steps: Int
        let textGuidance: Float
        let audioGuidance: Float
    }

    private let runs = [
        Run(name: "long", prompt: "A woman is giving a speech. She is confident, poised, and joyful.", negative: "",
            steps: 2, textGuidance: 1, audioGuidance: 1),
        Run(name: "short_both", prompt: "A man explains a chart to the camera.", negative: "blurry, static", steps: 3,
            textGuidance: 2, audioGuidance: 1.5),
        Run(name: "short_text", prompt: "A child reads a poem aloud.", negative: "", steps: 2, textGuidance: 2,
            audioGuidance: 1),
        Run(name: "short_audio", prompt: "An old man tells a story by the fire.", negative: "", steps: 2, textGuidance: 1,
            audioGuidance: 2),
    ]

    /// `[H, W, 3]` uint8 pixels as an sRGB `CGImage`.
    private func image(_ pixels: MLXArray) throws -> CGImage {
        try NFKMLXImageBridge.cgImage(from: pixels.asType(.float32) / 255, options: NFKMLXImageOptions())
    }

    /// A generator over the test-dev release with the oracle's clip plan and one 48 × 32 size.
    private func testGenerator(_ directory: URL, residency: NFKMLXResidency = .resident) throws -> NFKMLXSkyReelsV3AvatarGenerator {
        let generator = try NFKMLXSkyReelsV3AvatarGenerator.generator(directoryURL: directory, residency: residency,
                                                                      precision: .float32, bits: nil)
        generator.sizes = ["TEST": [("0.67", 32, 48)]]
        generator.resolution = "TEST"
        generator.framesPerClip = 21
        generator.droppedFrames = 4
        return generator
    }

    // MARK: Planning

    func testTheSchedulesAndTheKeyframePlanFollowTheReference() {
        XCTAssertEqual(NFKMLXSkyReelsV3AvatarPipeline.keyframes(audioFrames: 50, framesPerClip: 21, interval: 12), [8, 13, 18, 20])
        XCTAssertEqual(NFKMLXSkyReelsV3AvatarPipeline.keyframes(audioFrames: 15, framesPerClip: 21, interval: 12), [20])
        let timesteps = NFKMLXSkyReelsV3AvatarPipeline.timesteps(steps: 4, shift: 11)
        XCTAssertEqual(timesteps.count, 5)
        XCTAssertEqual(timesteps.first, 1000)
        XCTAssertEqual(timesteps.last, 0)
    }

    // MARK: Against the reference

    func testTheSpeechFrontEndFollowsTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        let generator = try testGenerator(try testDev())
        for run in runs {
            let speech = record["\(run.name).speech"]!.asArray(Float.self)
            let loudness = NFKMLXSkyReelsV3AvatarAudio.integratedLoudness(speech)
            let reference = Double(record["\(run.name).loudness"]!.item(Float64.self))
            let normalized = NFKMLXSkyReelsV3AvatarAudio.loudnessNormalized(speech)
            let normalizedFigure = cosine(MLXArray(normalized), record["\(run.name).normalized"]!)
            let gap = (MLXArray(normalized) - record["\(run.name).normalized"]!).abs().max().item(Float.self)
            let embedding = try generator.encodedSpeech(speech)
            let embeddingFigure = cosine(embedding, record["\(run.name).embedding"]!)
            print("skyreels v3 a2v speech \(run.name): loudness \(loudness) against \(reference), normalized "
                  + "\(normalizedFigure) (largest gap \(gap)), embedding \(embeddingFigure)")
            XCTAssertEqual(loudness, reference, accuracy: 1e-5, "\(run.name) loudness")
            XCTAssertGreaterThan(normalizedFigure, 0.9999999, "\(run.name) normalized speech")
            XCTAssertEqual(embedding.shape, record["\(run.name).embedding"]!.shape, run.name)
            XCTAssertGreaterThan(embeddingFigure, 0.9999999, "\(run.name) embedding")
        }
    }

    func testTheGeneratorFollowsTheReferencePipeline() throws {
        try requireMLXRuntime()
        let record = try record()
        let generator = try testGenerator(try testDev())
        for run in runs {
            generator.steps = run.steps
            generator.textGuidance = run.textGuidance
            generator.audioGuidance = run.audioGuidance
            let negative = run.negative.isEmpty ? NFKMLXSkyReelsV3AvatarGenerator.defaultNegativePrompt : run.negative
            let features = try generator.encodedFeatures([run.prompt, negative, generator.connectionPrompt])
            let textFigure = zip(features, ["prompt_embeds", "negative_embeds", "connection_embeds"]).map {
                cosine($0, record["\(run.name).\($1)"]!)
            }.min()!
            let kinds = record["\(run.name).draw_kinds"]!.asArray(Int32.self)
            var noiseDraws = [Int](), motionDraws = [[Int]]()
            for (index, kind) in kinds.enumerated() {
                if kind == 0 {
                    noiseDraws.append(index)
                    motionDraws.append([])
                } else {
                    motionDraws[motionDraws.count - 1].append(index)
                }
            }
            var seams = [String: MLXArray]()
            let portrait = try NFKMLXSkyReelsV3AvatarGenerator.portrait(try image(record["\(run.name).portrait"]!), width: 48,
                                                                        height: 32)
            let video = try generator.generate(
                prompt: run.prompt, portrait: portrait, embedding: record["\(run.name).embedding"]!,
                negativePrompt: run.negative,
                noise: { clip, _ in record["\(run.name).draw.\(noiseDraws[clip])"]! },
                motionNoise: { clip, draw, _ in record["\(run.name).draw.\(motionDraws[clip][draw])"]! },
                observer: { seams[$0] = $1 })
            let clips = (0...).prefix { record["\(run.name).latent.\($0)"] != nil }.count
            let perStep = run.textGuidance > 1 && run.audioGuidance > 1 ? 3 : (run.textGuidance > 1 || run.audioGuidance > 1 ? 2 : 1)
            var conditionFigure = 1.0, featureFigure = 1.0, audioFigure = 1.0, stepFigure = 1.0, latentFigure = 1.0
            for clip in 0 ..< clips {
                conditionFigure = min(conditionFigure, cosine(try XCTUnwrap(seams["clip\(clip)condition"]),
                                                              record["\(run.name).condition.\(clip)"]!))
                featureFigure = min(featureFigure, cosine(try XCTUnwrap(seams["clip\(clip)features"]),
                                                          record["\(run.name).clip.\(clip)"]!))
                audioFigure = min(audioFigure, cosine(try XCTUnwrap(seams["clip\(clip)audio"]),
                                                      record["\(run.name).audio.\(clip)"]!))
                latentFigure = min(latentFigure, cosine(try XCTUnwrap(seams["clip\(clip)latent"]),
                                                        record["\(run.name).latent.\(clip)"]!))
                for step in 0 ..< run.steps {
                    let call = (clip * run.steps + step) * perStep
                    let c = record["\(run.name).call.\(call)"]!
                    var expected = c
                    if perStep == 3 {
                        let withoutText = record["\(run.name).call.\(call + 1)"]!, without = record["\(run.name).call.\(call + 2)"]!
                        expected = without + run.textGuidance * (c - withoutText) + run.audioGuidance * (withoutText - without)
                    } else if perStep == 2 {
                        let other = record["\(run.name).call.\(call + 1)"]!
                        expected = other + (run.textGuidance > 1 ? run.textGuidance : run.audioGuidance) * (c - other)
                    }
                    stepFigure = min(stepFigure, cosine(try XCTUnwrap(seams["clip\(clip)step\(step)"]), expected))
                }
            }
            let reference = record["\(run.name).video"]!
            XCTAssertEqual(video.shape, reference.shape, run.name)
            let videoFigure = cosine(video, reference)
            let gaps = MLX.round(abs(video - reference) * 255)
            let gap = gaps.max().item(Float.self), apart = (gaps .> 0).sum().item(Int.self)
            print("skyreels v3 a2v \(run.name): \(clips) clips, text \(textFigure), conditions \(conditionFigure), CLIP "
                  + "\(featureFigure), audio \(audioFigure), worst step \(stepFigure), latents \(latentFigure), video "
                  + "\(videoFigure), \(apart) of \(reference.size) bytes apart, the largest by \(gap)")
            XCTAssertGreaterThan(textFigure, 0.9999999, "\(run.name) text")
            XCTAssertGreaterThan(conditionFigure, 0.9999999, "\(run.name) conditions")
            XCTAssertGreaterThan(featureFigure, 0.9999999, "\(run.name) CLIP features")
            XCTAssertGreaterThan(audioFigure, 0.9999999, "\(run.name) audio windows")
            XCTAssertGreaterThan(stepFigure, 0.9999999, "\(run.name) steps")
            XCTAssertGreaterThan(latentFigure, 0.9999999, "\(run.name) latents")
            XCTAssertGreaterThan(videoFigure, 0.9999999, "\(run.name) video")
            XCTAssertLessThanOrEqual(gap, 1, "\(run.name): the video's bytes are at most one apart")
        }
    }

    func testTheBackendReturnsAClipAndTheRegistryReachesIt() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        NFKMLXSkyReelsV3AvatarGenerator.register()
        XCTAssertNoThrow(try NFKMLXModelRegistry.backend(named: NFKMLXSkyReelsV3AvatarGenerator.modelName,
                                                          weightsURL: directory))
        let generator = try NFKMLXSkyReelsV3AvatarGenerator.generator(directoryURL: directory)
        // The released sizes start near 250,000 pixels; a one-entry table keeps the clip at the test-dev's 48 × 32.
        generator.sizes = ["TEST": [("0.67", 32, 48)]]
        let record = try record()
        let audio = NFKMLXWaveFile.data(samples: record["short_text.speech"]!.asArray(Float.self), sampleRate: 16000)
        let result = try generator.inferenceBackend().runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "A person talks", NFKInputImage: try image(record["short_text.portrait"]!),
                     NFKInputAudio: audio],
            parameters: [NFKParameterSteps: 1, NFKParameterSeed: 2, NFKMLXGenerationParameterKey.resolution: "TEST"]))
        let video = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        XCTAssertEqual(video.dimensions, CGSize(width: 48, height: 32))
        XCTAssertEqual(video.framesPerSecond, 25)
        XCTAssertThrowsError(try generator.inferenceBackend().runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "x", NFKInputImage: try image(record["short_text.portrait"]!)], parameters: [:])),
                             "an avatar needs speech")
    }

    // MARK: Customization

    func testTheTransformerTrainsSavesAndReloadsThroughItsFactory() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let generator = try testGenerator(directory)
        let record = try record()
        MLXRandom.seed(3)
        let video = MLXRandom.uniform(0 ..< 1, [5, 32, 48, 3])
        let example = try generator.trainingExample(video: video, prompt: "A woman speaks to the camera",
                                                    speech: record["long.speech"]!.asArray(Float.self))
        XCTAssertEqual(example.latent.shape, [16, 2, 4, 6])
        XCTAssertEqual(example.inputs.audio.dim(0), 5)
        var preset = NFKMLXSkyReelsV3AvatarGenerator.diffSynthPreset
        preset.learningRate = 1e-2
        preset.warmupSteps = 0
        let net = try NFKMLXSkyReelsV3AvatarGenerator.network(directoryURL: directory, precision: .float32)
        let losses = try NFKMLXSkyReelsV3AvatarGenerator.fineTune(net, examples: { _ in [example] }, preset: preset,
                                                                  steps: 3, seed: 7)
        XCTAssertEqual(losses.count, 3)
        try assertAResumedRunContinuesTheDraws("skyreels-v3-avatar") {
            try NFKMLXSkyReelsV3AvatarGenerator.network(directoryURL: directory, precision: .float32)
        } train: { net, checkpoint, observer in
            try NFKMLXSkyReelsV3AvatarGenerator.fineTune(net, examples: { _ in [example] }, preset: preset, steps: 4, seed: 7,
                                                         checkpoint: checkpoint, observer: observer)
        }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("skyreels-v3-a2v-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXSkyReelsV3AvatarGenerator.saveAdapters(of: net, to: url, preset: preset)
        let draw = NFKMLXWanTrainingDraw(sigma: 0.5, timestep: 500, weight: 1)
        let noise = MLXRandom.normal(example.latent.shape, key: MLXRandom.key(9))
        let trained = NFKMLXSkyReelsV3AvatarGenerator.prediction(net, example: example, draw: draw, noise: noise)
        let before = try generator.withPipeline {
            NFKMLXSkyReelsV3AvatarGenerator.prediction($0.net, example: example, draw: draw, noise: noise)
        }
        try generator.addAdapter(at: url, scale: 1)
        XCTAssertEqual(generator.adapterCount, 1)
        let after = try generator.withPipeline {
            NFKMLXSkyReelsV3AvatarGenerator.prediction($0.net, example: example, draw: draw, noise: noise)
        }
        let untrained = cosine(before, trained), reloaded = cosine(after, trained)
        print("skyreels v3 a2v lora: reloaded \(reloaded), untrained \(untrained)")
        XCTAssertLessThan(untrained, 0.9999, "three steps at 1e-2 move the prediction")
        XCTAssertLessThan((after - trained).abs().max().item(Float.self), 1e-3, "the generator's transformer reads the adapter")
        generator.removeAdapters()
        XCTAssertEqual(generator.adapterCount, 0)
    }

    // MARK: The release

    func testTheReleasedTransformerMatchesTheLoader() throws {
        try requireMLXRuntime()
        guard let root = NFKMLXValidationConfig.environment["IK_SHAPES_ROOT"] else { throw XCTSkip("set IK_SHAPES_ROOT") }
        let directory = URL(fileURLWithPath: root).appendingPathComponent("skyreels-v3-a2v-19b")
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("shapes.json")),
              let released = try JSONSerialization.jsonObject(with: data) as? [String: [Int]] else {
            throw XCTSkip("fetch skyreels-v3-a2v-19b with Tools/validation-assets/shapes.py")
        }
        let net = NFKMLXSkyReelsV3AvatarNet(try NFKMLXSkyReelsV3AvatarConfiguration.reading(
            directory.appendingPathComponent("config.json")))
        let built = Dictionary(net.parameters().flattened().map { ($0.0, $0.1.shape) }, uniquingKeysWith: { a, _ in a })
        var mapped = [String: [Int]]()
        for (key, shape) in released {
            let (module, value) = NFKMLXWanDancerNet.adapted(key: key, value: MLXArray.zeros(shape))
            mapped[module] = value.shape
        }
        let missing = built.keys.filter { mapped[$0] == nil }.sorted()
        let unconsumed = mapped.keys.filter { built[$0] == nil }.sorted()
        let mismatched = built.compactMap { key, shape in mapped[key].flatMap { $0 == shape ? nil : "\(key) \(shape) vs \($0)" } }
        print("VALIDATION structure skyreels-v3-a2v-19b: \(built.count) built, \(released.count) released, "
              + "\(missing.count) missing, \(unconsumed.count) unconsumed, \(mismatched.count) mismatched")
        XCTAssertTrue(missing.isEmpty, "\(missing.prefix(5))")
        XCTAssertTrue(unconsumed.isEmpty, "\(unconsumed.prefix(5))")
        XCTAssertTrue(mismatched.isEmpty, "\(mismatched.prefix(5))")
    }
}
