//
//  NFKMLXSkyReelsV2Tests.swift
//  InferKitMLXTests
//
//  SkyReels V2 diffusion forcing: the timestep matrix, the released transformers' structure, and the generator held
//  to diffusers' three diffusion-forcing pipelines on a test-dev release, where the validation store holds them.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXSkyReelsV2Tests: XCTestCase {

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

    private func integers(_ array: MLXArray) -> [Int] { array.asType(.int32).asArray(Int32.self).map(Int.init) }

    private func testDev() throws -> URL {
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_SKYREELS_V2_DF_TESTDEV"] else {
            throw XCTSkip("set IK_VAL_SKYREELS_V2_DF_TESTDEV (Tools/skyreels-v2-testdev/make_testdev.py)")
        }
        return URL(fileURLWithPath: path)
    }

    private func pipelineRecord() throws -> (URL, [String: MLXArray]) {
        let directory = try testDev()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_SKYREELS_V2_PIPELINE"] else {
            throw XCTSkip("set IK_PARITY_SKYREELS_V2_PIPELINE (run_reference.py skyreels_v2_pipeline)")
        }
        return (directory, try MLX.loadArrays(url: URL(fileURLWithPath: path)))
    }

    // MARK: The schedule

    func testTheTimestepMatrixFollowsTheReference() throws {
        try requireMLXRuntime()
        let (_, record) = try pipelineRecord()
        let template = integers(record["matrix.template"]!)
        for name in ["sync", "wave", "slide", "prefix", "ready"] {
            let settings = integers(record["matrix.\(name).settings"]!)
            let matrix = try NFKSkyReelsTimestepMatrix.diffusionForcing(
                latentFrames: settings[0], template: template, baseLatentFrames: settings[1], arStep: settings[2],
                preReady: settings[3], causalBlock: settings[4])
            let steps = record["matrix.\(name).steps"]!, updates = record["matrix.\(name).updates"]!
            XCTAssertEqual(matrix.steps.count, steps.dim(0), name)
            XCTAssertEqual(matrix.steps.flatMap { $0 }, integers(steps), name)
            XCTAssertEqual(matrix.updates.flatMap { $0 }.map { $0 ? 1 : 0 }, integers(updates), name)
            let intervals = integers(record["matrix.\(name).intervals"]!)
            XCTAssertEqual(matrix.intervals.flatMap { [$0.lowerBound, $0.upperBound] }, intervals, name)
        }
        XCTAssertThrowsError(try NFKSkyReelsTimestepMatrix.diffusionForcing(
            latentFrames: 10, template: template, baseLatentFrames: 5, arStep: 1, preReady: 0, causalBlock: 1),
                             "an autoregressive step below the template over the base blocks")
    }

    // MARK: The releases

    func testTheReleasedTransformersMatchTheLoader() throws {
        try requireMLXRuntime()
        guard let root = NFKMLXValidationConfig.environment["IK_SHAPES_ROOT"] else { throw XCTSkip("set IK_SHAPES_ROOT") }
        for release in ["skyreels-v2-df-1.3b-540p", "skyreels-v2-df-14b-540p", "skyreels-v2-df-14b-720p"] {
            let directory = URL(fileURLWithPath: root).appendingPathComponent(release)
            guard let data = try? Data(contentsOf: directory.appendingPathComponent("shapes.json")) else {
                throw XCTSkip("fetch \(release) with Tools/validation-assets/shapes.py")
            }
            let released = try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: [Int]])
            let configuration = try NFKMLXWanRelease.transformerConfiguration(
                fromHuggingFace: directory.appendingPathComponent("config.json"))
            XCTAssertTrue(configuration.formsSinusoidsInFloat64, release)
            let net = NFKMLXWanTransformerNet(configuration)
            let built = Dictionary(net.parameters().flattened().map { ($0.0, $0.1.shape) }, uniquingKeysWith: { a, _ in a })
            let mapped = Dictionary(released.map { key, shape -> (String, [Int]) in
                let (name, value) = NFKMLXWanRelease.adaptedTransformer(key: key, value: MLXArray.zeros(shape))
                return (name, value.shape)
            }, uniquingKeysWith: { a, _ in a })
            let missing = built.keys.filter { mapped[$0] == nil }.sorted()
            let unconsumed = mapped.keys.filter { built[$0] == nil }.sorted()
            let mismatched = built.compactMap { key, shape in mapped[key].flatMap { $0 == shape ? nil : "\(key) \(shape) vs \($0)" } }
            print("VALIDATION structure \(release): \(built.count) built, \(released.count) released, \(missing.count) missing, "
                  + "\(unconsumed.count) unconsumed, \(mismatched.count) mismatched, frame rate \(configuration.injectsSampleInfo)")
            XCTAssertTrue(missing.isEmpty, "\(release) lacks \(missing.prefix(5))")
            XCTAssertTrue(unconsumed.isEmpty, "\(release) ships \(unconsumed.prefix(5)) nothing reads")
            XCTAssertTrue(mismatched.isEmpty, "\(release) \(mismatched.prefix(5))")
        }
    }

    // MARK: Against diffusers

    private let prompt = "A paper boat drifts down a rain-soaked street, cinematic"
    private let negative = "worst quality, blurry"

    /// One recorded run's settings.
    private struct Run {
        let name: String
        var frames: Int
        var steps: Int
        var guidance: Float
        var arStep = 0
        var causalBlock = 1
        var baseFrames = 97
        var overlap = 0
        var addNoise = 0
        var fps = 24
    }

    private let runs: [Run] = [
        Run(name: "t2v", frames: 17, steps: 4, guidance: 6),
        Run(name: "async", frames: 21, steps: 4, guidance: 6, arStep: 2, causalBlock: 2),
        Run(name: "long", frames: 33, steps: 3, guidance: 6, baseFrames: 17, overlap: 9, addNoise: 20, fps: 16),
        Run(name: "i2v", frames: 17, steps: 4, guidance: 5),
        Run(name: "i2v_last", frames: 17, steps: 4, guidance: 5),
        Run(name: "i2v_long", frames: 33, steps: 3, guidance: 5, baseFrames: 17, overlap: 9, addNoise: 20),
        Run(name: "v2v", frames: 45, steps: 3, guidance: 6, causalBlock: 2, baseFrames: 21, overlap: 9, addNoise: 20),
    ]

    private func picture(_ array: MLXArray) throws -> CGImage {
        try NFKMLXImageBridge.cgImage(from: array.asType(.float32) / 255, options: NFKMLXImageOptions())
    }

    /// `run` through `generator` from the record's draws: its clip, final latent, and guided predictions.
    private func generated(_ generator: NFKMLXSkyReelsV2Generator, _ record: [String: MLXArray],
                           _ run: Run) throws -> (clip: MLXArray, latent: MLXArray, guided: [MLXArray]) {
        generator.steps = run.steps
        (generator.guidance, generator.imageGuidance) = (run.guidance, run.guidance)
        generator.arStep = run.arStep
        generator.causalBlockSize = run.causalBlock
        generator.baseFrames = run.baseFrames
        generator.overlapHistory = run.overlap
        generator.addNoiseCondition = run.addNoise
        generator.framesPerSecond = run.fps
        let source: NFKMLXSkyReelsV2Generator.Source
        switch run.name {
        case "i2v", "i2v_long": source = .image(try picture(record["picture"]!), last: nil)
        case "i2v_last": source = .image(try picture(record["picture"]!), last: try picture(record["last_picture"]!))
        case "v2v": source = .video(record["source"]!.asType(.float32) / 255)
        default: source = .text
        }
        var draws = 0, prefixDraws = 0
        var guided = [MLXArray]()
        let (clip, latent) = try generator.generate(
            prompt: prompt, negativePrompt: negative, source: source, frames: run.frames, width: 48, height: 32, seed: 0,
            noise: { _, shape in
                defer { draws += 1 }
                let value = record["\(run.name).noise.\(draws)"]!
                XCTAssertEqual(value.shape, shape, "\(run.name) noise \(draws)")
                return value
            },
            prefixNoise: { _, _, shape in
                defer { prefixDraws += 1 }
                let value = record["\(run.name).prefix_noise.\(prefixDraws)"]!
                XCTAssertEqual(value.shape, shape, "\(run.name) prefix noise \(prefixDraws)")
                return value
            },
            observer: { _, _, velocity in guided.append(velocity) })
        XCTAssertNil(record["\(run.name).noise.\(draws)"], "\(run.name) drew every starting noise")
        XCTAssertNil(record["\(run.name).prefix_noise.\(prefixDraws)"], "\(run.name) drew every prefix noise")
        return (clip, latent, guided)
    }

    /// The release's latent statistics, `(mean, std)` per channel.
    private func latentStatistics(_ directory: URL) throws -> (MLXArray, MLXArray) {
        let json = try NFKMLXWanRelease.json(directory.appendingPathComponent("vae/config.json"))
        let mean = try XCTUnwrap(json["latents_mean"] as? [Double]).map(Float.init)
        let std = try XCTUnwrap(json["latents_std"] as? [Double]).map(Float.init)
        return (MLXArray(mean).reshaped([-1, 1, 1, 1]), MLXArray(std).reshaped([-1, 1, 1, 1]))
    }

    func testThePromptFeaturesFollowTheReference() throws {
        try requireMLXRuntime()
        let (directory, record) = try pipelineRecord()
        let generator = try NFKMLXSkyReelsV2Generator.generator(directoryURL: directory, residency: .resident,
                                                                precision: .float32, quantizationBits: 0)
        let features = try generator.base.withEncodedPrompts([prompt, negative]) { features, _, _ in features }
        let figures = (cosine(features[0], record["prompt_embeds"]!), cosine(features[1], record["negative_embeds"]!))
        print(String(format: "skyreels v2 prompt features %.16f, negative %.16f", figures.0, figures.1))
        XCTAssertGreaterThan(figures.0, 0.9999999)
        XCTAssertGreaterThan(figures.1, 0.9999999)
    }

    func testTheGeneratorFollowsTheDiffusionForcingPipelines() throws {
        try requireMLXRuntime()
        let (directory, record) = try pipelineRecord()
        let (mean, std) = try latentStatistics(directory)
        let generator = try NFKMLXSkyReelsV2Generator.generator(directoryURL: directory, residency: .resident,
                                                                precision: .float32, quantizationBits: 0)
        XCTAssertTrue(generator.readsFrameRate)
        for run in runs {
            let (clip, latent, guided) = try generated(generator, record, run)
            var calls = [Double]()
            for (index, velocity) in guided.enumerated() {
                let conditioned = record["\(run.name).call.\(2 * index)"]!, unconditioned = record["\(run.name).call.\(2 * index + 1)"]!
                let expected = unconditioned + run.guidance * (conditioned - unconditioned)
                calls.append(cosine(velocity, expected))
            }
            XCTAssertNil(record["\(run.name).call.\(2 * guided.count)"], "\(run.name) made every call")
            let decodeInput = record["\(run.name).decode_input"]!
            XCTAssertEqual(latent.shape, decodeInput.shape, run.name)
            let figures = (calls.min() ?? 0, cosine(latent * std + mean, decodeInput), cosine(clip, record["\(run.name).video"]!))
            print(String(format: "skyreels v2 %@: %d calls, lowest %.16f; final latents %.16f; clip %.16f; calls %@",
                         run.name, guided.count, figures.0, figures.1, figures.2,
                         calls.map { String(format: "%.10f", $0) }.joined(separator: " ")))
            XCTAssertEqual(clip.shape, record["\(run.name).video"]!.shape, run.name)
            XCTAssertGreaterThan(figures.0, 0.9999999, run.name)
            XCTAssertGreaterThan(figures.1, 0.9999999, run.name)
            XCTAssertGreaterThan(figures.2, 0.9999999, run.name)
        }
    }

    func testTheGeneratorFollowsTheReferenceThroughEveryResidency() throws {
        try requireMLXRuntime()
        let (directory, record) = try pipelineRecord()
        let run = runs[1]
        let held = try generated(try NFKMLXSkyReelsV2Generator.generator(directoryURL: directory, residency: .resident,
                                                                         precision: .float32, quantizationBits: 0),
                                 record, run).latent
        let cases: [(String, NFKMLXResidency, Set<Int>?, Int?)] = [
            ("staged", .staged, nil, nil), ("automatic", .automatic, nil, nil), ("streamed", .streamed, [1], nil),
            ("packed to 8 bits", .staged, nil, 8)]
        // At the test-dev's 48 width a 32-wide group packs each block's feed-forward output (96 wide in).
        for (name, residency, streamed, bits) in cases {
            let generator = try NFKMLXSkyReelsV2Generator.generator(
                directoryURL: directory, residency: residency, transformerType: nil, precision: .float32, bits: bits,
                groupSize: 32, streamedBlocks: streamed)
            XCTAssertEqual(generator.streamedLayerCount, streamed?.count ?? 0, name)
            if bits != nil {
                let packed = try generator.base.withEncodedPrompts([prompt]) { _, _, transformer in
                    transformer.leafModules().flattened().filter { $0.1 is QuantizedLinear }.count
                }
                XCTAssertEqual(packed, 2, "every block's feed-forward output packs")
            }
            let latent = try generated(generator, record, run).latent
            let figure = cosine(latent, held)
            print(String(format: "skyreels v2 residency %@: %.16f", name, figure))
            if bits == nil {
                XCTAssertEqual((latent - held).abs().max().item(Float.self), 0, name)
            } else {
                XCTAssertGreaterThan(figure, 0.999, name)
            }
        }
    }

    func testTheBackendReturnsAClipAndTheRegistryReachesIt() throws {
        try requireMLXRuntime()
        let (directory, record) = try pipelineRecord()
        let generator = try NFKMLXSkyReelsV2Generator.generator(directoryURL: directory)
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: prompt, NFKInputImage: try picture(record["picture"]!)],
            parameters: [NFKParameterWidth: 48, NFKParameterHeight: 32, NFKParameterFrameCount: 9, NFKParameterSteps: 2])
        let result = try generator.inferenceBackend().runInference(for: request)
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        XCTAssertEqual(asset.dimensions, CGSize(width: 48, height: 32))
        NFKMLXSkyReelsV2Generator.register()
        XCTAssertNoThrow(try NFKMLXModelRegistry.backend(named: NFKMLXSkyReelsV2Generator.modelName, weightsURL: directory))
    }

    func testAWanReleaseIsRefused() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("skyreels-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory.appendingPathComponent("transformer"),
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"_class_name": "WanTransformer3DModel"}"#.utf8)
            .write(to: directory.appendingPathComponent("transformer/config.json"))
        XCTAssertThrowsError(try NFKMLXSkyReelsV2Generator.generator(directoryURL: directory))
    }

    // MARK: Training

    private func section(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
        })
    }

    func testTheLoRAMatchesFinetrainersOverTheSkyReelsTransformer() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_SKYREELS_V2_LORA_FINETRAINERS"] else {
            throw XCTSkip("set IK_PARITY_SKYREELS_V2_LORA_FINETRAINERS (run_reference.py skyreels_v2_lora_finetrainers)")
        }
        let record = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        let preset = NFKMLXSkyReelsV2Generator.finetrainersPreset
        let net = try NFKMLXSkyReelsV2Generator.network(directoryURL: directory)
        let adapted = try NFKMLXLoRA.apply(to: net, rank: 4, alpha: 8) { path, _ in preset.targets.contains(path) }
        let adapters = section(record, "lora::")
        XCTAssertEqual(adapted * 2, adapters.count, "the oracle adapts the preset's targets")
        let shapes = Dictionary(net.parameters().flattened().map { ($0.0, $0.1.shape) }, uniquingKeysWith: { a, _ in a })
        for (key, value) in adapters {
            XCTAssertEqual(shapes[key], value.shape, key)
        }
        try NFKMLXWeights.apply(adapters.map { ($0.key, $0.value) }, to: net, strict: false)
        let objective = preset.objective

        for name in ["fast", "slow"] {
            func value(_ key: String) -> MLXArray { record["\(name).\(key)"]! }
            let example = NFKMLXWanTrainingExample(latent: value("latent"), logVariance: value("log_variance"),
                                                   text: value("text"), sampleInfo: integers(value("rate"))[0])
            let draw = NFKMLXWanTrainingDraw(sigma: value("sigma").item(Float.self),
                                             timestep: value("timestep").item(Float.self), weight: 1)
            let clean = objective.clean(example, epsilon: value("epsilon"))
            let noisy = (1 - draw.sigma) * clean + draw.sigma * value("noise")
            let noisyGap = (noisy - value("noisy")).abs().max().item(Float.self)
            XCTAssertLessThan(noisyGap, 1e-6, name)
            let prediction = objective.prediction(net, example: example, draw: draw, noise: value("noise"),
                                                  epsilon: value("epsilon"))
            let predictionCosine = cosine(prediction, value("prediction"))
            var other = example
            other.sampleInfo = 1 - example.sampleInfo!
            let control = cosine(objective.prediction(net, example: other, draw: draw, noise: value("noise"),
                                                      epsilon: value("epsilon")), value("prediction"))
            XCTAssertLessThan(control, 0.9999999, "\(name): the other frame-rate class moves the prediction")
            let loss = objective.score(net, example: example, draw: draw, noise: value("noise"), epsilon: value("epsilon"))
            XCTAssertEqual(loss.item(Float.self), value("loss").item(Float.self), accuracy: 1e-5 * value("loss").item(Float.self))

            net.freeze()
            for (_, layer) in net.leafModules().flattened() where layer is NFKMLXLoRALinear {
                layer.unfreeze(recursive: false, keys: ["lora_a", "lora_b"])
            }
            let lossAndGradient = valueAndGrad(model: net) { net, _ in
                [objective.score(net, example: example, draw: draw, noise: value("noise"), epsilon: value("epsilon"))]
            }
            let gradients = Dictionary(uniqueKeysWithValues: lossAndGradient(net, []).1.flattened())
            let recorded = section(record, "\(name).grad::")
            XCTAssertEqual(Set(gradients.keys), Set(recorded.keys), "\(name): a gradient for every adapter")
            var lowest = 1.0
            for (key, reference) in recorded {
                guard let ours = gradients[key] else { continue }
                lowest = min(lowest, cosine(ours, reference))
            }
            XCTAssertGreaterThan(lowest, 0.999999, name)
            print(String(format: "skyreels v2 lora %@: noisy gap %.3g, prediction %.16f (other class %.6f), loss %.8f vs %.8f, "
                         + "lowest of %d gradients %.12f", name, noisyGap, predictionCosine, control, loss.item(Float.self),
                         value("loss").item(Float.self), recorded.count, lowest))
            XCTAssertGreaterThan(predictionCosine, 0.9999999, name)
        }

        let url = FileManager.default.temporaryDirectory.appendingPathComponent("skyreels-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        var saving = preset
        saving.alpha = 8
        try NFKMLXSkyReelsV2Generator.saveAdapters(of: net, to: url, preset: saving)
        let ours = try MLX.loadArrays(url: url)
        let theirs = section(record, "file::")
        XCTAssertEqual(Set(ours.keys), Set(theirs.keys), "finetrainers' key set")
        for (key, value) in theirs {
            guard let mine = ours[key] else { continue }
            XCTAssertLessThan((mine.asType(.float32).reshaped(value.shape) - value).abs().max().item(Float.self), 1e-6, key)
        }
        let fresh = try NFKMLXSkyReelsV2Generator.network(directoryURL: directory)
        try NFKMLXWanLoRA.merge(adapterURL: url, into: fresh)
        let fast = NFKMLXWanTrainingExample(latent: record["fast.latent"]!, text: record["fast.text"]!, sampleInfo: 1)
        var conditioning = NFKWanConditioning()
        conditioning.sampleInfo = fast.sampleInfo
        let merged = fresh(record["fast.noisy"]!, text: fast.text, t: Double(record["fast.timestep"]!.item(Float.self)),
                           conditioning: conditioning)
        let mergedCosine = cosine(merged, record["adapted"]!)
        print(String(format: "skyreels v2 lora merged file: %.16f", mergedCosine))
        XCTAssertGreaterThan(mergedCosine, 0.9999999)
    }

    func testTheTransformerTrainsSavesAndReloadsThroughItsFactory() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let generator = try NFKMLXSkyReelsV2Generator.generator(directoryURL: directory, residency: .resident,
                                                                precision: .float32, quantizationBits: 0)
        MLXRandom.seed(5)
        let video = MLXRandom.uniform(0 ..< 1, [9, 32, 48, 3])
        let example = try generator.trainingExample(video: video, prompt: prompt, framesPerSecond: 16)
        XCTAssertEqual(example.latent.shape, [16, 3, 4, 6])
        XCTAssertEqual(example.sampleInfo, 0)
        var preset = NFKMLXSkyReelsV2Generator.finetrainersPreset
        preset.learningRate = 1e-2
        preset.warmupSteps = 0
        let net = try NFKMLXSkyReelsV2Generator.network(directoryURL: directory)
        let losses = try NFKMLXSkyReelsV2Generator.fineTune(net, examples: { _ in [example] }, preset: preset, steps: 3, seed: 7)
        XCTAssertEqual(losses.count, 3)

        let url = FileManager.default.temporaryDirectory.appendingPathComponent("skyreels-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXSkyReelsV2Generator.saveAdapters(of: net, to: url, preset: preset)
        let fresh = try NFKMLXSkyReelsV2Generator.network(directoryURL: directory)
        let report = try NFKMLXWanLoRA.merge(adapterURL: url, into: fresh)
        XCTAssertEqual(report.mergedLayers, 2 * 8)
        let draw = NFKMLXWanTrainingDraw(sigma: 0.5, timestep: 500, weight: 1)
        let noise = MLXRandom.normal(example.latent.shape, key: MLXRandom.key(9))
        let trained = preset.objective.prediction(net, example: example, draw: draw, noise: noise, epsilon: nil)
        let merged = preset.objective.prediction(fresh, example: example, draw: draw, noise: noise, epsilon: nil)
        XCTAssertLessThan((trained - merged).abs().max().item(Float.self), 1e-3, "the saved adapters merge to the trained network")

        generator.steps = 2
        let before = try generator.video(forPrompt: prompt, frames: 9, width: 48, height: 32, seed: 1)
        try generator.addAdapter(at: url, scale: 1)
        let after = try generator.video(forPrompt: prompt, frames: 9, width: 48, height: 32, seed: 1)
        XCTAssertEqual(before.shape, [9, 32, 48, 3])
        XCTAssertGreaterThan((after - before).abs().max().item(Float.self), 0, "the adapter changes the clip")
        generator.removeAdapters()
        let removed = try generator.video(forPrompt: prompt, frames: 9, width: 48, height: 32, seed: 1)
        XCTAssertEqual((removed - before).abs().max().item(Float.self), 0, "removing the adapter restores the clip")
    }
}
