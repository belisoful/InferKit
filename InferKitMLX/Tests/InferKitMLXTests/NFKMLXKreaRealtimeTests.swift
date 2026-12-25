//
//  NFKMLXKreaRealtimeTests.swift
//  InferKitMLXTests
//
//  Krea Realtime 14B: the denoising timesteps, the released transformer's structure, and the streaming sampler held
//  to the release's own modular blocks (text to video, video to video, and streamed video to video) on a test-dev
//  release where the validation store holds them.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXKreaRealtimeTests: XCTestCase {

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
        URL(fileURLWithPath: try value("IK_VAL_KREA_RT_TESTDEV"))
    }

    private func record() throws -> [String: MLXArray] {
        try MLX.loadArrays(url: URL(fileURLWithPath: try value("IK_PARITY_KREA_RT_PIPELINE")))
    }

    private struct Run {
        let name: String
        let prompt: String
        let blocks: Int
        let steps: Int
        let strength: Float?
        let streamed: Bool
    }

    private let runs = [
        Run(name: "t2v", prompt: "A paper boat drifts down a rain-soaked street, cinematic", blocks: 4, steps: 4,
            strength: nil, streamed: false),
        Run(name: "v2v", prompt: "A lantern sways over a quiet harbor at dusk", blocks: 3, steps: 6, strength: 0.7,
            streamed: false),
        Run(name: "stream", prompt: "A red fox walking through fresh snow", blocks: 3, steps: 4, strength: 0.6,
            streamed: true),
    ]

    // MARK: The schedule

    func testTheTimestepsFollowTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        let schedule = NFKSelfForcingSchedule(shift: 5)
        for run in runs {
            XCTAssertEqual(try schedule.streamingTimesteps(steps: run.steps, strength: run.strength ?? 1),
                           record["\(run.name).timesteps"]!.asArray(Float.self), run.name)
        }
        XCTAssertThrowsError(try schedule.streamingTimesteps(steps: 0, strength: 1), "no step")
        XCTAssertThrowsError(try schedule.streamingTimesteps(steps: 4, strength: 1.5), "a strength past 1")
    }

    // MARK: The release

    func testTheReleasedTransformerMatchesTheLoader() throws {
        try requireMLXRuntime()
        guard let root = NFKMLXValidationConfig.environment["IK_SHAPES_ROOT"] else {
            throw XCTSkip("set IK_SHAPES_ROOT (shapes.py)")
        }
        let directory = URL(fileURLWithPath: root).appendingPathComponent("krea-realtime-14b")
        let url = directory.appendingPathComponent("shapes.json")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("run shapes.py krea/krea-realtime-video \(directory.path) transformer")
        }
        let released = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: [Int]])
        let configuration = try NFKMLXWanOriginalRelease.transformerConfiguration(
            fromConfigURL: directory.appendingPathComponent("config.json"))
        XCTAssertEqual(configuration.layers, 40)
        XCTAssertEqual(configuration.heads * configuration.headDim, 5120)
        let net = NFKMLXWanTransformerNet(configuration)
        let built = Dictionary(net.parameters().flattened().map { ($0.0, $0.1.shape) }, uniquingKeysWith: { a, _ in a })
        let shards = NFKKreaRealtimeFiles(release: directory, base: directory, transformer: directory, prefixed: false)
        let single = NFKKreaRealtimeFiles(release: directory, base: directory, transformer: directory, prefixed: true)
        var mapped = [String: [Int]]()
        for (name, shape) in released {
            let module = shards.moduleKey(name)
            XCTAssertEqual(single.moduleKey(NFKMLXKreaRealtimeGenerator.singleFilePrefix + name), module,
                           "the single file's \(name)")
            mapped[module] = NFKMLXWanOriginalRelease.adaptedTransformer(key: module, value: MLXArray.zeros(shape)).1.shape
        }
        let missing = built.keys.filter { mapped[$0] == nil }.sorted()
        let unconsumed = mapped.keys.filter { built[$0] == nil }.sorted()
        let mismatched = built.compactMap { key, shape in mapped[key].flatMap { $0 == shape ? nil : "\(key) \(shape) vs \($0)" } }
        print("VALIDATION structure krea-realtime-14b: \(built.count) built, \(released.count) released, \(missing.count) missing, "
              + "\(unconsumed.count) unconsumed, \(mismatched.count) mismatched")
        XCTAssertTrue(missing.isEmpty, "the release lacks \(missing.prefix(5))")
        XCTAssertTrue(unconsumed.isEmpty, "the release ships \(unconsumed.prefix(5)) nothing reads")
        XCTAssertTrue(mismatched.isEmpty, "\(mismatched.prefix(5))")
    }

    func testTheReleaseStatesItsBlockAndCacheSizes() throws {
        try requireMLXRuntime()
        let files = try NFKKreaRealtimeFiles.resolve(try testDev())
        XCTAssertFalse(files.prefixed, "the shards are read where they are present")
        XCTAssertEqual(files.transformer.lastPathComponent, "transformer")
        let sizes = try files.blockSizes()
        XCTAssertEqual(sizes.framesPerBlock, 3)
        XCTAssertEqual(sizes.contextFrames, 3)
    }

    // MARK: Against the reference's blocks

    /// The run's recorded frames `[T, 32, 48, 3]` in −1…1.
    private func input(_ run: Run, _ record: [String: MLXArray]) -> MLXArray {
        record["\(run.name).input"]!.asType(.float32) / 255 * 2 - 1
    }

    /// A recorded run replayed through `generator`: every transformer prediction in turn, each re-encoded first
    /// context frame, each block's latent, and the clip.
    private func replayed(_ run: Run, generator: NFKMLXKreaRealtimeGenerator, record: [String: MLXArray]) throws
        -> (calls: [MLXArray], anchors: [MLXArray], blocks: [MLXArray], clip: MLXArray) {
        generator.inferenceSteps = run.steps
        var calls = [MLXArray](), anchors = [MLXArray]()
        let observer: (String, MLXArray) -> Void = { name, value in
            if name == "call" { calls.append(value) }
            if name.hasPrefix("anchor") { anchors.append(value) }
        }
        let perBlock = run.steps - 1
        let stepNoise: (Int, Int, [Int]) -> MLXArray = { block, step, _ in
            record["\(run.name).step_noise.\(block * perBlock + step)"]!.transposed(1, 0, 2, 3)
        }
        if run.streamed {
            let session = try generator.session(width: 48, height: 32, seed: 0)
            let frames = input(run, record)
            var blocks = [MLXArray](), clips = [MLXArray]()
            for block in 0 ..< run.blocks {
                let clip = try session.next(prompt: run.prompt, strength: run.strength!, stepNoise: stepNoise,
                                            observer: { name, value in
                                                observer(name, value)
                                                if name == "block\(block)" { blocks.append(value) }
                                            },
                                            input: frames[(12 * block) ..< (12 * (block + 1))]) { block, _ in
                    record["\(run.name).input_noise.\(block)"]!
                }
                clips.append(clip)
            }
            return (calls, anchors, blocks, concatenated(clips, axis: 0))
        }
        let result = try generator.generate(
            prompt: run.prompt, blocks: run.blocks, width: 48, height: 32,
            source: run.strength == nil ? nil : input(run, record), strength: run.strength ?? 1,
            noise: { _ in record["\(run.name).\(run.strength == nil ? "init_latents" : "input_noise.0")"]! },
            stepNoise: stepNoise, observer: observer)
        return (calls, anchors, result.latents, result.clip)
    }

    func testTheGeneratorFollowsTheModularPipeline() throws {
        try requireMLXRuntime()
        let record = try record()
        let generator = try NFKMLXKreaRealtimeGenerator.generator(
            directoryURL: try testDev(), residency: .resident, precision: .float32, bits: nil)
        for run in runs {
            let text = try generator.encodedFeatures([run.prompt])[0]
            let textFigure = cosine(text, record["\(run.name).prompt_embeds"]!)
            let (calls, anchors, blocks, clip) = try replayed(run, generator: generator, record: record)
            let recordedCalls = (0...).prefix { record["\(run.name).call.\($0)"] != nil }.map { record["\(run.name).call.\($0)"]! }
            let recordedAnchors = (0...).prefix { record["\(run.name).anchor.\($0)"] != nil }
                .map { record["\(run.name).anchor.\($0)"]! }
            XCTAssertEqual(calls.count, recordedCalls.count, "\(run.name) calls")
            XCTAssertEqual(anchors.count, recordedAnchors.count, "\(run.name) re-encoded frames")
            XCTAssertEqual(blocks.count, run.blocks, run.name)
            let callFigure = zip(calls, recordedCalls).map { cosine($0, $1) }.min() ?? 0
            let anchorFigure = zip(anchors, recordedAnchors).map { cosine($0, $1) }.min() ?? 1
            let blockFigure = blocks.indices.map { cosine(blocks[$0], record["\(run.name).block.\($0)"]!) }.min() ?? 0
            let videoFigure = cosine(clip, record["\(run.name).video"]!)
            print("krea realtime \(run.name): text \(textFigure), worst call \(callFigure), worst anchor \(anchorFigure), "
                  + "worst block \(blockFigure), video \(videoFigure)")
            XCTAssertEqual(clip.shape, record["\(run.name).video"]!.shape, run.name)
            XCTAssertGreaterThan(textFigure, 0.9999999, "\(run.name) text")
            XCTAssertGreaterThan(callFigure, 0.9999999, "\(run.name) calls")
            XCTAssertGreaterThan(anchorFigure, 0.9999999, "\(run.name) re-encoded frames")
            XCTAssertGreaterThan(blockFigure, 0.9999999, "\(run.name) blocks")
            XCTAssertGreaterThan(videoFigure, 0.9999999, "\(run.name) video")
        }
    }

    func testTheGeneratorFollowsTheReferenceThroughEveryResidencyAndLayout() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let record = try record()
        let run = runs[0]
        let resident = try NFKMLXKreaRealtimeGenerator.generator(directoryURL: directory, residency: .resident)
        XCTAssertTrue(resident.holdsStagesResident)
        let expected = try replayed(run, generator: resident, record: record).blocks
        func figure(_ generator: NFKMLXKreaRealtimeGenerator) throws -> Double {
            let blocks = try replayed(run, generator: generator, record: record).blocks
            return zip(blocks, expected).map { cosine($0, $1) }.min() ?? 0
        }
        for residency in [NFKMLXResidency.staged, .automatic, .paged] {
            let generator = try NFKMLXKreaRealtimeGenerator.generator(directoryURL: directory, residency: residency)
            XCTAssertEqual(try figure(generator), 1, accuracy: 1e-12, "\(residency.rawValue)")
            if residency == .staged {
                XCTAssertFalse(generator.holdsStagesResident)
                XCTAssertFalse(generator.isHoldingTextEncoder, "the staged text encoder is released after its pass")
            }
        }
        let streamed = try NFKMLXKreaRealtimeGenerator.generator(
            directoryURL: directory, residency: .streamed, precision: .checkpoint, bits: nil, streamedBlocks: [1])
        XCTAssertEqual(streamed.streamedLayerCount, 1)
        XCTAssertEqual(try figure(streamed), 1, accuracy: 1e-12, "a streamed block")

        // The single file in place of the shards.
        let release = FileManager.default.temporaryDirectory.appendingPathComponent("krea-rt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: release) }
        let source = directory.appendingPathComponent(NFKMLXKreaRealtimeGenerator.releaseFolder)
        try FileManager.default.createDirectory(at: release.appendingPathComponent("transformer"),
                                                withIntermediateDirectories: true)
        for name in ["modular_model_index.json", "transformer/config.json", NFKMLXKreaRealtimeGenerator.singleFile] {
            try FileManager.default.copyItem(at: source.appendingPathComponent(name), to: release.appendingPathComponent(name))
        }
        let single = try NFKMLXKreaRealtimeGenerator.generator(
            releaseDirectoryURL: release, baseDirectoryURL: directory.appendingPathComponent(NFKMLXKreaRealtimeGenerator.baseFolder),
            residency: .resident)
        XCTAssertEqual(try figure(single), 1, accuracy: 1e-12, "the single file")

        let packed = try NFKMLXKreaRealtimeGenerator.generator(
            directoryURL: directory, residency: .resident, precision: .float32, bits: 8, groupSize: 32)
        let packedLayers = try packed.withPipeline { pipeline in
            pipeline.transformer!.leafModules().flattened().filter { $0.1 is QuantizedLinear }.count }
        XCTAssertEqual(packedLayers, 2, "every block's feed-forward output packs")
        let packedFigure = try figure(packed)
        print("krea realtime 8-bit: worst block \(packedFigure)")
        XCTAssertEqual(packed.quantizationBits, 8)
        XCTAssertGreaterThan(packedFigure, 0.999, "8-bit")
    }

    func testASessionStreamsBlocksAndRefusesTooFewInputFrames() throws {
        try requireMLXRuntime()
        let generator = try NFKMLXKreaRealtimeGenerator.generator(directoryURL: try testDev(), residency: .resident)
        generator.inferenceSteps = 2
        let session = try generator.session(width: 48, height: 32, seed: 5)
        let first = try session.nextBlock(prompt: "A red fox walking through fresh snow")
        let second = try session.nextBlock(prompt: "A lantern sways over a quiet harbor at dusk")
        XCTAssertEqual(first.shape, [9, 32, 48, 3], "the first block's 3 latent frames decode to 9")
        XCTAssertEqual(second.shape, [12, 32, 48, 3], "every later block's decode to 12")
        XCTAssertEqual(session.blockCount, 2)
        let streaming = try generator.session(width: 48, height: 32, seed: 5)
        XCTAssertThrowsError(try streaming.nextBlock(prompt: "x", inputFrames: MLXArray.zeros([5, 32, 48, 3])),
                             "a first block reads 9 input frames")
        XCTAssertThrowsError(try streaming.nextBlock(prompt: "x", inputFrames: MLXArray.zeros([9, 16, 48, 3])),
                             "input frames at the session's size")
        XCTAssertEqual(try streaming.nextBlock(prompt: "x", inputFrames: MLXArray.zeros([9, 32, 48, 3])).shape,
                       [9, 32, 48, 3])
        XCTAssertThrowsError(try generator.session(width: 40, height: 32), "sides of multiples of 16")
    }

    // MARK: Against the reference's trainer

    func testTheLoRAMatchesDiffSynth() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_KREA_RT_LORA_DIFFSYNTH"] else {
            throw XCTSkip("set IK_PARITY_KREA_RT_LORA_DIFFSYNTH (run_reference.py krea_rt_lora_diffsynth --checkpoint <testdev>)")
        }
        let record = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        let preset = NFKMLXKreaRealtimeGenerator.diffSynthPreset
        let objective = preset.objective
        let draw = objective.sampler.draw(record["index"]!.item(Float.self), weighting: objective.weighting)
        XCTAssertEqual(draw.timestep, record["timestep"]!.item(Float.self))
        XCTAssertEqual(draw.sigma, record["sigma"]!.item(Float.self))
        XCTAssertEqual(draw.weight, record["weight"]!.item(Float.self), accuracy: 1e-6)
        let net = try NFKMLXKreaRealtimeGenerator.network(directoryURL: directory, precision: .float32)
        let adapted = try NFKMLXLoRA.apply(to: net, rank: 4, alpha: 8) { path, _ in preset.targets.contains(path) }
        let adapters = try record.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("lora::") else { return nil }
            let name = String(key.dropFirst("lora::".count))
            let layer = String(name[..<name.lastIndex(of: ".")!])
            let module = try XCTUnwrap(NFKMLXWanLoRA.textToVideoPath(original: layer), layer)
            return ("\(module).\(name.hasSuffix("lora_a") ? "lora_a" : "lora_b")", value)
        }
        XCTAssertEqual(adapted * 2, adapters.count, "the recipe adapts DiffSynth's targets")
        try NFKMLXWeights.apply(adapters, to: net, strict: false)
        let example = NFKMLXWanTrainingExample(latent: record["latent"]!, text: record["text"]!)
        let noise = record["noise"]!, epsilon = MLXArray.zeros(noise.shape)
        let predictionCosine = cosine(objective.prediction(net, example: example, draw: draw, noise: noise, epsilon: epsilon),
                                      record["prediction"]!)
        let loss = objective.score(net, example: example, draw: draw, noise: noise, epsilon: epsilon).item(Float.self)
        let reference = record["loss"]!.item(Float.self)
        XCTAssertEqual(loss, reference, accuracy: 1e-5 * reference)
        net.freeze()
        for (_, layer) in net.leafModules().flattened() where layer is NFKMLXLoRALinear {
            layer.unfreeze(recursive: false, keys: ["lora_a", "lora_b"])
        }
        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, _ in
            [objective.score(net, example: example, draw: draw, noise: noise, epsilon: epsilon)]
        }(net, []).1.flattened())
        var lowest = 1.0, matched = 0
        for (key, value) in record where key.hasPrefix("grad::") {
            let name = String(key.dropFirst("grad::".count))
            let layer = String(name[..<name.lastIndex(of: ".")!])
            let module = "\(NFKMLXWanLoRA.textToVideoPath(original: layer) ?? layer).\(name.hasSuffix("lora_a") ? "lora_a" : "lora_b")"
            guard let ours = gradients[module] else {
                XCTFail("no gradient for \(key)")
                continue
            }
            matched += 1
            lowest = Swift.min(lowest, cosine(ours, value))
        }
        XCTAssertEqual(matched, gradients.count, "a gradient for every adapter")
        print("krea realtime lora diffsynth: prediction \(String(format: "%.16f", predictionCosine)), loss \(loss) vs \(reference), "
              + "lowest gradient cosine \(String(format: "%.12f", lowest)), \(adapted) adapters")
        XCTAssertGreaterThan(predictionCosine, 0.999999)
        XCTAssertGreaterThan(lowest, 0.999999)
    }

    func testTheTransformerTrainsSavesAndReloadsThroughItsFactory() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        let generator = try NFKMLXKreaRealtimeGenerator.generator(
            directoryURL: directory, residency: .resident, precision: .float32, bits: nil)
        MLXRandom.seed(3)
        let video = MLXRandom.uniform(0 ..< 1, [5, 32, 48, 3])
        let example = try generator.trainingExample(video: video, prompt: "A paper boat drifts down a rain-soaked street")
        XCTAssertEqual(example.latent.shape, [16, 2, 4, 6])
        XCTAssertEqual(example.text.shape, [512, 32])
        XCTAssertThrowsError(try generator.trainingExample(video: video[0 ..< 4], prompt: "x"), "4 frames are not 4k + 1")
        var preset = NFKMLXKreaRealtimeGenerator.diffSynthPreset
        preset.learningRate = 1e-2
        preset.warmupSteps = 0
        let net = try NFKMLXKreaRealtimeGenerator.network(directoryURL: directory, precision: .float32)
        let losses = try NFKMLXKreaRealtimeGenerator.fineTune(net, examples: { _ in [example] }, preset: preset, steps: 3, seed: 7)
        XCTAssertEqual(losses.count, 3)

        let url = FileManager.default.temporaryDirectory.appendingPathComponent("krea-rt-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXKreaRealtimeGenerator.saveAdapters(of: net, to: url, preset: preset)
        let fresh = try NFKMLXKreaRealtimeGenerator.network(directoryURL: directory, precision: .float32)
        let merged = try NFKMLXWanLoRA.apply(NFKMLXWanLoRA.deltas(adapterURL: url, naming: NFKMLXWanLoRA.textToVideoPath(original:),
                                                                  scale: 1).deltas, to: fresh)
        XCTAssertEqual(merged, 2 * 10)
        let draw = NFKMLXWanTrainingDraw(sigma: 0.5, timestep: 500, weight: 1)
        let noise = MLXRandom.normal(example.latent.shape, key: MLXRandom.key(9)), epsilon = MLXArray.zeros(noise.shape)
        let objective = preset.objective
        let trained = objective.prediction(net, example: example, draw: draw, noise: noise, epsilon: epsilon)
        let reloaded = objective.prediction(fresh, example: example, draw: draw, noise: noise, epsilon: epsilon)
        XCTAssertLessThan((trained - reloaded).abs().max().item(Float.self), 1e-3, "the saved adapters merge to the trained network")

        let before = try generator.withPipeline { objective.prediction($0.transformer!, example: example, draw: draw,
                                                                         noise: noise, epsilon: epsilon) }
        try generator.addAdapter(at: url, scale: 1)
        XCTAssertEqual(generator.adapterCount, 1)
        let after = try generator.withPipeline { objective.prediction($0.transformer!, example: example, draw: draw,
                                                                        noise: noise, epsilon: epsilon) }
        XCTAssertGreaterThan((after - before).abs().max().item(Float.self), 0, "the adapter changes the transformer")
        XCTAssertLessThan((after - trained).abs().max().item(Float.self), 1e-3, "the generator's transformer reads the adapter")
        generator.removeAdapters()
        XCTAssertEqual(generator.adapterCount, 0)
    }

    func testTheBackendReturnsAClipAndTheRegistryReachesIt() throws {
        try requireMLXRuntime()
        let directory = try testDev()
        NFKMLXKreaRealtimeGenerator.register()
        XCTAssertNoThrow(try NFKMLXModelRegistry.backend(named: NFKMLXKreaRealtimeGenerator.modelName, weightsURL: directory))
        let backend = try NFKMLXKreaRealtimeGenerator.generator(directoryURL: directory).inferenceBackend()
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "A lantern sways over a quiet harbor at dusk"],
                                          parameters: [NFKParameterFrameCount: 9, NFKParameterWidth: 48,
                                                       NFKParameterHeight: 32, NFKParameterSeed: 3, NFKParameterSteps: 2])
        let result = try backend.runInference(for: request)
        let video = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        XCTAssertEqual(video.dimensions, CGSize(width: 48, height: 32))
        let refused = NFKInferenceRequest(inputs: [NFKInputPrompt: "x"],
                                          parameters: [NFKParameterFrameCount: 13, NFKParameterWidth: 48,
                                                       NFKParameterHeight: 32])
        XCTAssertThrowsError(try backend.runInference(for: refused), "4 latent frames are not whole blocks of 3")

        let transformed = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "A red fox walking through fresh snow", NFKMLXVideoInputKey.sourceVideo: video],
            parameters: [NFKParameterStrength: 0.5, NFKParameterSteps: 2]))
        let regenerated = try XCTUnwrap(transformed.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        XCTAssertEqual(regenerated.dimensions, CGSize(width: 48, height: 32))
        XCTAssertEqual(regenerated.framesPerSecond, 24)
    }
}
