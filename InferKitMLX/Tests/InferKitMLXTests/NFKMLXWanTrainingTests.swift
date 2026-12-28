//
//  NFKMLXWanTrainingTests.swift
//  InferKitMLXTests
//
//  Wan LoRA fine-tuning as finetrainers, DiffSynth-Studio, and musubi-tuner train it: each trainer's draws,
//  its objective's prediction, loss, and adapter gradients, and its saved file merged back, against the
//  trainer's own code where the validation store holds its record (`run_reference.py wan_lora_finetrainers`,
//  `wan_lora_diffsynth`, `wan_lora_musubi`); and, weight-free, the presets' schedules and names, a run
//  that moves only the adapters, and a save in each layout that merges back to the trained network.
//  Runs where MLX has a Metal library (see Tools/mlx-metallib.sh).
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
@testable import InferKitMLX

final class NFKMLXWanTrainingTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // MARK: Weight-free

    func testTorchLinspaceFusesEachEntryFromItsNearerEnd() {
        let values = NFKTorchLinspace.float32(from: 1, to: 0, count: 1001)
        XCTAssertEqual(values.first, 1)
        XCTAssertEqual(values.last, 0)
        // torch.linspace(1, 0, 1001)[30] is 0.96999997, the fused 1 + step·30; an unfused product and sum give 0.97.
        XCTAssertEqual(values[30], 0.96999997)
        XCTAssertEqual(values[997], Float(0).addingProduct(Float(1) / 1000, 3))
    }

    func testThePresetsWarmUpAsTheirTrainersDo() {
        let finetrainers = NFKMLXWanTrainingPreset.finetrainers.schedule
        XCTAssertEqual(finetrainers.multiplier(0), 0, "finetrainers' warm-up multiplies by step / warmup")
        XCTAssertEqual(finetrainers.multiplier(500), 0.5)
        XCTAssertEqual(finetrainers.multiplier(5000), 1)
        let diffSynth = NFKMLXWanTrainingPreset.diffSynth.schedule
        XCTAssertEqual(diffSynth.multiplier(0), 0.2, "DiffSynth-Studio's warm-up multiplies by (step + 1) / warmup")
        XCTAssertEqual(diffSynth.multiplier(4), 1)
        XCTAssertEqual(NFKMLXWanTrainingPreset.musubi.schedule.multiplier(0), 1)
    }

    func testTheTargetsNameTheTrainersLayers() {
        let attention = NFKMLXWanLoRATargets.attention, both = NFKMLXWanLoRATargets.attentionAndFeedForward
        XCTAssertTrue(attention.contains("blocks.0.attn1.to_q"))
        XCTAssertTrue(attention.contains("blocks.3.attn2.to_out.0"))
        XCTAssertFalse(attention.contains("blocks.0.ffn.net.0.proj"))
        XCTAssertTrue(both.contains("blocks.0.ffn.net.0.proj"))
        XCTAssertTrue(both.contains("blocks.0.ffn.net.2"))
        XCTAssertFalse(both.contains("proj_out"))
        XCTAssertFalse(both.contains("condition_embedder.text_embedder.linear_1"))
    }

    func testOriginalNamesInvertTheReadersMapping() throws {
        for path in ["blocks.1.attn1.to_q", "blocks.1.attn1.to_out.0", "blocks.0.attn2.to_v", "blocks.0.ffn.net.0.proj",
                     "blocks.2.ffn.net.2"] {
            let original = try NFKMLXWanVideoGenerator.originalName(path)
            XCTAssertEqual(NFKMLXWanLoRA.textToVideoPath(original: original), path)
        }
        XCTAssertThrowsError(try NFKMLXWanVideoGenerator.originalName("proj_out"))
    }

    func testDiffSynthTableWeightsAverageOne() throws {
        try requireMLXRuntime()
        let table = NFKMLXWanSigmaSampler.diffSynthTable(shift: 5)
        XCTAssertEqual(table.sigmas.count, 1000)
        XCTAssertEqual(table.sigmas[0], 1)
        XCTAssertEqual(table.weights.reduce(0, +) / 1000, 1, accuracy: 1e-5)
        XCTAssertEqual(table.weights.min()!, 0)
    }

    private func tinyExamples(count: Int) -> [NFKMLXWanTrainingExample] {
        let config = NFKMLXWanConfiguration.tiny
        return (0 ..< count).map { index in
            let key = MLXRandom.key(UInt64(100 + index))
            let keys = MLXRandom.split(key: key, into: 3)
            return NFKMLXWanTrainingExample(
                latent: MLXRandom.normal([config.inChannels, 3, 4, 4], key: keys[0]),
                logVariance: MLXRandom.normal([config.inChannels, 3, 4, 4], key: keys[1]) * 0.5 - 2,
                text: MLXRandom.normal([8, config.textDim], key: keys[2]))
        }
    }

    func testAResumedRunContinuesTheDraws() throws {
        try requireMLXRuntime()
        let examples = tinyExamples(count: 2)
        try assertAResumedRunContinuesTheDraws("wan") { () -> NFKMLXWanTransformerNet in
            MLXRandom.seed(7)
            let net = NFKMLXWanTransformerNet(.tiny)
            eval(net)
            return net
        } train: { net, checkpoint, observer in
            try NFKMLXWanVideoGenerator.fineTune(net, examples: { _ in examples }, preset: .finetrainers, steps: 4, seed: 3,
                                                 checkpoint: checkpoint, observer: observer)
        }
    }

    func testFineTuningMovesOnlyTheAdaptersAndLowersTheLoss() throws {
        try requireMLXRuntime()
        for preset in [NFKMLXWanTrainingPreset.finetrainers, .diffSynth, .musubi] {
            MLXRandom.seed(7)
            let net = NFKMLXWanTransformerNet(.tiny)
            let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
            eval(Array(before.values))
            let examples = tinyExamples(count: 2)
            var fast = preset
            fast.rank = 4
            fast.alpha = preset.alpha == 1 ? 1 : 4
            fast.objective.sampler = preset.objective.sampler
            let losses = try NFKMLXWanVideoGenerator.fineTune(
                net, examples: { _ in examples }, preset: fast, optimizer: Adam(learningRate: 1e-2), steps: 40, seed: 3,
                learningRateSchedule: .constant)
            XCTAssertEqual(losses.count, 40)
            let early = losses.prefix(5).reduce(0, +), late = losses.suffix(5).reduce(0, +)
            XCTAssertLessThan(late, early, "\(fast.format): the loss falls")
            for (key, value) in net.parameters().flattened() {
                let lora = key.hasSuffix(".lora_a") || key.hasSuffix(".lora_b")
                guard let original = before[key] else {
                    XCTAssertTrue(lora, "\(key) is new and not an adapter")
                    continue
                }
                XCTAssertEqual(abs(value - original).max().item(Float.self), 0, "\(fast.format): \(key) is frozen")
            }
            let adapted = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRALinear }.map(\.0)
            XCTAssertEqual(adapted.count, fast.targets == .attention ? 16 : 20)
        }
    }

    // The recipe's seed fixes the adapters' initialization: two runs of one network from different global
    // random states train the same adapters to the same losses.
    func testTheSeedFixesTheAdaptersWhateverTheGlobalRandomState() throws {
        try requireMLXRuntime()
        let examples = tinyExamples(count: 1)
        var fast = NFKMLXWanTrainingPreset.finetrainers
        fast.rank = 4
        fast.alpha = 4
        func run(globalSeed: UInt64) throws -> (losses: [Float], adapters: [String: MLXArray]) {
            MLXRandom.seed(7)
            let net = NFKMLXWanTransformerNet(.tiny)
            eval(net)
            MLXRandom.seed(globalSeed)
            let losses = try NFKMLXWanVideoGenerator.fineTune(net, examples: { _ in examples }, preset: fast,
                                                              optimizer: Adam(learningRate: 1e-2), steps: 3, seed: 3,
                                                              learningRateSchedule: .constant)
            let adapters = Dictionary(uniqueKeysWithValues: net.trainableParameters().flattened())
            eval(Array(adapters.values))
            return (losses, adapters)
        }
        let first = try run(globalSeed: 100), second = try run(globalSeed: 200)
        XCTAssertFalse(first.adapters.isEmpty)
        XCTAssertEqual(Set(second.adapters.keys), Set(first.adapters.keys))
        let gap = try first.adapters.reduce(Float(0)) { worst, entry in
            max(worst, abs(try XCTUnwrap(second.adapters[entry.key]) - entry.value).max().item(Float.self))
        }
        print("wan fine-tune from two global random states: losses \(second.losses) against \(first.losses), "
              + "largest adapter difference \(gap) over \(first.adapters.count) arrays")
        XCTAssertEqual(second.losses, first.losses)
        XCTAssertEqual(gap, 0)
    }

    func testRecomputingBlocksInTheBackwardKeepsTheGradients() throws {
        try requireMLXRuntime()
        MLXRandom.seed(21)
        let net = NFKMLXWanTransformerNet(.tiny)
        try NFKMLXLoRA.apply(to: net, rank: 4, alpha: 4) { path, _ in NFKMLXWanLoRATargets.attention.contains(path) }
        for (_, layer) in net.leafModules().flattened() {
            if let adapter = layer as? NFKMLXLoRALinear {
                adapter.update(parameters: ModuleParameters.unflattened(["lora_b": MLXRandom.normal(adapter.loraB.shape) * 0.1]))
            }
        }
        net.freeze()
        for (_, layer) in net.leafModules().flattened() where layer is NFKMLXLoRALinear {
            layer.unfreeze(recursive: false, keys: ["lora_a", "lora_b"])
        }
        let example = tinyExamples(count: 1)[0]
        let draw = NFKMLXWanTrainingDraw(sigma: 0.6, timestep: 600, weight: 1)
        let noise = MLXRandom.normal(example.latent.shape, key: MLXRandom.key(4))
        let objective = NFKMLXWanTrainingPreset.diffSynth.objective
        func gradients(recomputing: Bool) -> (Float, [String: MLXArray]) {
            net.recomputesBlocksInBackward = recomputing
            let lossAndGradient = valueAndGrad(model: net) { net, _ in
                [objective.score(net, example: example, draw: draw, noise: noise, epsilon: nil)]
            }
            let (values, grads) = lossAndGradient(net, [])
            return (values[0].item(Float.self), Dictionary(uniqueKeysWithValues: grads.flattened()))
        }
        func largestDifference(_ a: [String: MLXArray], _ b: [String: MLXArray]) throws -> Float {
            XCTAssertEqual(Set(a.keys), Set(b.keys))
            return try a.reduce(Float(0)) { worst, entry in
                max(worst, abs(try XCTUnwrap(b[entry.key]) - entry.value).max().item(Float.self))
            }
        }
        let plain = gradients(recomputing: false), again = gradients(recomputing: false)
        let recomputed = gradients(recomputing: true)
        let control = try largestDifference(plain.1, again.1), gap = try largestDifference(plain.1, recomputed.1)
        print("wan recomputed backward: loss \(recomputed.0) against \(plain.0), largest gradient difference \(gap) "
              + "over \(plain.1.count) arrays, plain against itself \(control)")
        XCTAssertEqual(plain.1.count, 16 * 2)
        XCTAssertEqual(control, 0, "the plain backward is deterministic")
        XCTAssertEqual(recomputed.0, plain.0)
        XCTAssertEqual(gap, 0, "the recomputed backward is the plain one")
    }

    // Three steps of the finetrainers recipe at the geometry of Wan 2.1 T2V 1.3B's released transformer, 2 drawn
    // blocks at its stored float32, over the released step's 7,800-token latent and 512 text tokens: run plain twice
    // and recomputed twice, every step's loss and every trained adapter of each run equal the first plain run's.
    func testRecomputingAtTheReleasedGeometryKeepsEveryStep() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_WAN21_T2V_1_3B"] else {
            throw XCTSkip("set IK_VAL_WAN21_T2V_1_3B (Wan-AI/Wan2.1-T2V-1.3B-Diffusers)")
        }
        var geometry = try NFKMLXWanRelease.transformerConfiguration(fromHuggingFace: URL(fileURLWithPath: path)
            .appendingPathComponent("transformer/config.json"))
        geometry.layers = 2
        let keys = MLXRandom.split(key: MLXRandom.key(8), into: 3)
        let example = NFKMLXWanTrainingExample(latent: MLXRandom.normal([16, 5, 60, 104], key: keys[0]),
                                               logVariance: MLXRandom.normal([16, 5, 60, 104], key: keys[1]) - 4,
                                               text: MLXRandom.normal([512, geometry.textDim], key: keys[2]))
        func run(recomputing: Bool) throws -> (losses: [Float], adapters: [String: MLXArray]) {
            MLXRandom.seed(3)
            let net = NFKMLXWanTransformerNet(geometry)
            eval(net)
            let losses = try NFKMLXWanVideoGenerator.fineTune(net, examples: { _ in [example] }, preset: .finetrainers,
                                                              steps: 3, seed: 1, recomputesBlocksInBackward: recomputing)
            let adapters = Dictionary(uniqueKeysWithValues: net.trainableParameters().flattened())
            eval(Array(adapters.values))
            return (losses, adapters)
        }
        func largestDifference(_ a: [String: MLXArray], _ b: [String: MLXArray]) throws -> Float {
            XCTAssertEqual(Set(a.keys), Set(b.keys))
            return try a.reduce(Float(0)) { worst, entry in
                max(worst, abs(try XCTUnwrap(b[entry.key]) - entry.value).max().item(Float.self))
            }
        }
        let plain = try run(recomputing: false)
        let runs = [("plain", try run(recomputing: false)), ("recomputed", try run(recomputing: true)),
                    ("recomputed", try run(recomputing: true))]
        XCTAssertFalse(plain.adapters.isEmpty)
        for (name, other) in runs {
            let gap = try largestDifference(plain.adapters, other.adapters)
            print("wan2.1-1.3b geometry \(name): losses \(other.losses) against \(plain.losses), largest adapter "
                  + "difference \(gap) over \(plain.adapters.count) arrays")
            fflush(stdout)
            XCTAssertEqual(other.losses, plain.losses, name)
            XCTAssertEqual(gap, 0, name)
        }
    }

    // Three LoRA steps of the finetrainers recipe (rank 32 on the attention projections) on Wan 2.1 T2V 1.3B's
    // released transformer at its stored float32, from an example the generator's own stages build of a 17-frame
    // 480 × 832 clip (7,800 tokens), with each block recomputed in the backward and its attention in query blocks.
    // Each stage is released before the next loads: umT5 once the prompt is encoded, the transformer and
    // autoencoder once the clip's latents exist. Prints the process footprint and MLX's memory after each stage
    // and step. Loads the release: run it under LMC.
    func testA13BLoRAStepOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_WAN21_T2V_1_3B"] else {
            throw XCTSkip("set IK_VAL_WAN21_T2V_1_3B (Wan-AI/Wan2.1-T2V-1.3B-Diffusers)")
        }
        // Under MLX's default cache limit each float32 group umT5's load narrows to bfloat16 stays cached, and
        // the footprint grows by up to its 22.7 GB stored size; the standing cap returns the groups as they free.
        let (cacheLimit, memoryLimit) = (NFKMLXGPU.cacheLimit, NFKMLXGPU.memoryLimit)
        NFKMLXGPU.applyStandingLimits()
        addTeardownBlock {
            NFKMLXGPU.setCacheLimit(cacheLimit)
            NFKMLXGPU.setMemoryLimit(memoryLimit)
        }
        func gigabytes(_ bytes: Int) -> String { String(format: "%.2f", Double(bytes) / 1e9) }
        @discardableResult
        func memory(_ stage: String, since start: Date) -> Int {
            let peak = NFKMLXGPU.peakMemory
            var info = rusage_info_v4()
            _ = withUnsafeMutablePointer(to: &info) { pointer in
                pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) }
            }
            print("MEMORY wan2.1-1.3b-lora \(stage): \(String(format: "%.1f", Date().timeIntervalSince(start))) s, footprint "
                  + "\(gigabytes(Int(info.ri_phys_footprint))) GB, lifetime peak \(gigabytes(Int(info.ri_lifetime_max_phys_footprint))) GB, "
                  + "MLX active \(gigabytes(NFKMLXGPU.activeMemory)) GB, peak \(gigabytes(peak)) GB")
            // A run stopped by a watchdog keeps only the lines already flushed from the test's piped output.
            fflush(stdout)
            NFKMLXGPU.resetPeakMemory()
            return peak
        }
        let directory = URL(fileURLWithPath: path)
        let clip = MLXRandom.uniform(low: 0, high: 1, [17, 480, 832, 3], key: MLXRandom.key(8))
        let example: NFKMLXWanTrainingExample
        do {
            // An 18 GiB budget holds umT5 at bfloat16 (11.4 GB), the reference pipeline's precision, over its
            // stored float32 (22.7 GB).
            let generator = try NFKMLXWanVideoGenerator.generator(directoryURL: directory, residency: .staged,
                                                                  transformerType: nil, budget: 18 << 30)
            XCTAssertFalse(generator.encodesInFloat32)
            NFKMLXGPU.resetPeakMemory()
            var start = Date()
            // The finetrainers preset keeps the padded encode, as `trainingExample(video:prompt:preset:)` reads it.
            let text = try generator.usingText { stage -> MLXArray in
                let features = stage.encoder(generator.prompt("a red fox walking through fresh snow").tokens)[0]
                eval(features)
                return features
            }
            XCTAssertFalse(generator.isHoldingTextEncoder, "umT5 is released once the prompt is encoded")
            NFKMLXGPU.clearCache()
            memory("umT5 encode", since: start)
            start = Date()
            let moments = try generator.usingPipeline { pipeline -> [MLXArray] in
                let encoded = pipeline.normalizedMoments(clip * 2 - 1)
                return [encoded.mean, encoded.logVariance]
            }
            XCTAssertFalse(generator.isHoldingPipeline, "the transformer and autoencoder are released once the latents exist")
            NFKMLXGPU.clearCache()
            memory("example build", since: start)
            example = NFKMLXWanTrainingExample(latent: moments[0], logVariance: moments[1], text: text)
        }
        NFKMLXGPU.clearCache()
        XCTAssertEqual(example.latent.shape, [16, 5, 60, 104])
        var start = Date()
        let net = try NFKMLXWanVideoGenerator.network(directoryURL: directory)
        memory("build", since: start)
        var stepPeaks = [Int]()
        start = Date()
        let losses = try NFKMLXWanVideoGenerator.fineTune(net, examples: { _ in [example] }, preset: .finetrainers,
                                                          steps: 3, seed: 1) { _ in
            stepPeaks.append(memory("step \(stepPeaks.count + 1)", since: start))
            start = Date()
            return true
        }
        print("MEMORY wan2.1-1.3b-lora steps: losses \(losses), trainable \(NFKMLXLoRA.trainableParameterCount(of: net)) parameters")
        XCTAssertEqual(losses.count, 3)
        XCTAssertTrue(losses.allSatisfy(\.isFinite))
        // Measured 11.03 GB at most (2026-11-22); the bar leaves 1.85 GB.
        XCTAssertLessThan(stepPeaks.max() ?? 0, 12 << 30)
    }

    func testEachLayoutSavesWhatMergesBackToTheTrainedNetwork() throws {
        try requireMLXRuntime()
        let examples = tinyExamples(count: 1)
        let input = MLXRandom.normal([4, 3, 4, 4], key: MLXRandom.key(9))
        for preset in [NFKMLXWanTrainingPreset.finetrainers, .diffSynth, .musubi] {
            MLXRandom.seed(11)
            let base = NFKMLXWanTransformerNet(.tiny)
            let weights = base.parameters().flattened().map { ($0.0, $0.1 * 1) }
            eval(weights.map(\.1))
            var fast = preset
            fast.rank = 4
            fast.alpha = preset.alpha == 1 ? 1 : 8
            try NFKMLXWanVideoGenerator.fineTune(base, examples: { _ in examples }, preset: fast,
                                                 optimizer: Adam(learningRate: 1e-2), steps: 3, seed: 5,
                                                 learningRateSchedule: .constant)
            let trained = base(input, text: examples[0].text, t: MLXArray([Float(500)]))

            let url = FileManager.default.temporaryDirectory.appendingPathComponent("wan-train-\(UUID().uuidString).safetensors")
            defer { try? FileManager.default.removeItem(at: url) }
            try NFKMLXWanVideoGenerator.saveAdapters(of: base, to: url, preset: fast)
            let fresh = NFKMLXWanTransformerNet(.tiny)
            try NFKMLXWeights.apply(weights, to: fresh, verifyShapes: true)
            let report = try NFKMLXWanLoRA.merge(adapterURL: url, into: fresh)
            XCTAssertEqual(report.mergedLayers, fast.targets == .attention ? 16 : 20, "\(fast.format)")
            XCTAssertTrue(report.droppedKeys.isEmpty)
            let merged = fresh(input, text: examples[0].text, t: MLXArray([Float(500)]))
            XCTAssertLessThan(abs(merged - trained).max().item(Float.self), 1e-5, "\(fast.format) merges to the trained network")
        }
    }

    // MARK: Against each trainer

    /// The oracles' geometry: width 48 over 2 heads, 2 blocks, a 48-wide feed-forward, 32-wide text.
    private let geometry = NFKMLXWanConfiguration(inChannels: 4, heads: 2, headDim: 24, layers: 2, ffnDim: 48,
                                                  textDim: 32, patchSize: [1, 2, 2])

    private struct Record {
        let arrays: [String: MLXArray]
        subscript(_ key: String) -> MLXArray { arrays[key]! }
        func section(_ prefix: String) -> [String: MLXArray] {
            Dictionary(uniqueKeysWithValues: arrays.compactMap { key, value in
                key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
            })
        }
    }

    private func record(_ variable: String, _ mode: String) throws -> Record {
        guard let path = NFKMLXValidationConfig.environment[variable] else {
            throw XCTSkip("set \(variable) (run_reference.py \(mode))")
        }
        return Record(arrays: try MLX.loadArrays(url: URL(fileURLWithPath: path)))
    }

    private func baseWeights(_ record: Record) -> [(String, MLXArray)] {
        record.section("w::").map { ($0.key, $0.value.ndim == 5 ? $0.value.transposed(0, 2, 3, 4, 1) : $0.value) }
    }

    /// The oracle's network with its adapters (rank 4, alpha 8) at the recorded values.
    private func adaptedNetwork(_ record: Record, targets: NFKMLXWanLoRATargets,
                                geometry: NFKMLXWanConfiguration? = nil) throws -> NFKMLXWanTransformerNet {
        let net = NFKMLXWanTransformerNet(geometry ?? self.geometry)
        let adapted = try NFKMLXLoRA.apply(to: net, rank: 4, alpha: 8) { path, _ in targets.contains(path) }
        let adapters = record.section("lora::")
        XCTAssertEqual(adapted * 2, adapters.count, "the oracle adapts the preset's targets")
        try NFKMLXWeights.apply(baseWeights(record) + adapters.map { ($0.key, $0.value) }, to: net, verifyShapes: true)
        return net
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.asType(.float32).flattened(), y = b.asType(.float32).flattened()
        let dot = Double((x * y).sum().item(Float.self))
        return dot / (Double(sqrt((x * x).sum()).item(Float.self)) * Double(sqrt((y * y).sum()).item(Float.self)))
    }

    /// The objective's gradient for each adapter against the recorded one; returns the lowest cosine.
    private func assertGradientsMatch(_ net: NFKMLXWanTransformerNet, _ record: Record,
                                      loss: @escaping (NFKMLXWanTransformerNet) -> MLXArray) -> Double {
        net.freeze()
        for (_, layer) in net.leafModules().flattened() where layer is NFKMLXLoRALinear {
            layer.unfreeze(recursive: false, keys: ["lora_a", "lora_b"])
        }
        let lossAndGradient = valueAndGrad(model: net) { net, _ in [loss(net)] }
        let gradients = Dictionary(uniqueKeysWithValues: lossAndGradient(net, []).1.flattened())
        let recorded = record.section("grad::")
        XCTAssertEqual(Set(gradients.keys), Set(recorded.keys), "a gradient for every adapter and nothing else")
        var lowest = 1.0
        for (key, reference) in recorded {
            guard let ours = gradients[key] else { continue }
            let c = cosine(ours, reference)
            lowest = min(lowest, c)
            XCTAssertGreaterThan(c, 0.999999, key)
        }
        return lowest
    }

    /// Writes the trainer's saved file (`file::` keys, `file_metadata::` strings) back as a safetensors file.
    private func trainerFile(_ record: Record) throws -> URL {
        var metadata = [String: String]()
        for (key, bytes) in record.section("file_metadata::") {
            metadata[key] = String(decoding: bytes.asArray(UInt8.self), as: UTF8.self)
        }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("wan-trainer-\(UUID().uuidString).safetensors")
        try MLX.save(arrays: record.section("file::"), metadata: metadata, url: url)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    /// Our save of `net` in `preset`'s layout against the trainer's own file, key for key.
    private func assertSavesTheTrainersFile(_ net: NFKMLXWanTransformerNet, _ record: Record,
                                            preset: NFKMLXWanTrainingPreset) throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("wan-ours-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        var preset = preset
        preset.alpha = 8
        try NFKMLXWanVideoGenerator.saveAdapters(of: net, to: url, preset: preset)
        let ours = try MLX.loadArrays(url: url)
        let theirs = record.section("file::")
        XCTAssertEqual(Set(ours.keys), Set(theirs.keys), "\(preset.format): the trainer's key set")
        for (key, value) in theirs {
            guard let mine = ours[key] else { continue }
            XCTAssertLessThan(abs(mine.asType(.float32).reshaped(value.shape) - value).max().item(Float.self), 1e-6, key)
        }
    }

    /// Every parameter of a fresh network merged with the trainer's file against the trainer's own merge.
    private func assertMergesAsTheTrainerDoes(_ record: Record) throws -> Float {
        let net = NFKMLXWanTransformerNet(geometry)
        let base = baseWeights(record)
        try NFKMLXWeights.apply(base, to: net, verifyShapes: true)
        let report = try NFKMLXWanLoRA.merge(adapterURL: try trainerFile(record), into: net)
        XCTAssertTrue(report.droppedKeys.isEmpty)
        let fused = record.section("fused::"), original = Dictionary(uniqueKeysWithValues: base)
        XCTAssertEqual(report.mergedLayers, fused.count)
        var worst: Float = 0
        for (key, value) in net.parameters().flattened() {
            let expected = fused[key] ?? original[key]!
            let gap = abs(value - expected).max().item(Float.self)
            worst = max(worst, gap)
            XCTAssertLessThan(gap, 1e-6, key)
        }
        return worst
    }

    func testFinetrainersObjectiveMatchesTheTrainer() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_WAN_LORA_FINETRAINERS", "wan_lora_finetrainers")
        let uniform = NFKMLXWanSigmaSampler.finetrainers(.uniform)
        let u = record["sampler.u"].asArray(Float.self)
        let sigmas = record["sampler.sigma"].asArray(Float.self), timesteps = record["sampler.timestep"].asArray(Float.self)
        for index in u.indices {
            let draw = uniform.draw(u[index])
            XCTAssertEqual(draw.sigma, sigmas[index], "draw \(index)")
            XCTAssertEqual(draw.timestep, timesteps[index], "draw \(index)")
        }
        let draw = uniform.draw(record["u"].item(Float.self))
        XCTAssertEqual(draw.sigma, record["sigma"].item(Float.self))
        XCTAssertEqual(draw.timestep, record["timestep"].item(Float.self))

        let net = try adaptedNetwork(record, targets: NFKMLXWanTrainingPreset.finetrainers.targets)
        let objective = NFKMLXWanTrainingPreset.finetrainers.objective
        let example = NFKMLXWanTrainingExample(latent: record["latent"], logVariance: record["log_variance"],
                                               text: record["text"])
        let clean = objective.clean(example, epsilon: record["epsilon"])
        let noisy = (1 - draw.sigma) * clean + draw.sigma * record["noise"]
        let noisyGap = abs(noisy - record["noisy"]).max().item(Float.self)
        XCTAssertLessThan(noisyGap, 1e-6)
        let prediction = net(record["noisy"], text: example.text, t: MLXArray([draw.timestep]))
        let predictionCosine = cosine(prediction, record["prediction"])
        XCTAssertGreaterThan(predictionCosine, 0.999999)
        let loss = objective.score(net, example: example, draw: draw, noise: record["noise"], epsilon: record["epsilon"])
        XCTAssertEqual(loss.item(Float.self), record["loss"].item(Float.self), accuracy: 1e-5 * record["loss"].item(Float.self))
        let gradientCosine = assertGradientsMatch(net, record) {
            objective.score($0, example: example, draw: draw, noise: record["noise"], epsilon: record["epsilon"])
        }

        try assertSavesTheTrainersFile(net, record, preset: .finetrainers)
        let fresh = NFKMLXWanTransformerNet(geometry)
        try NFKMLXWeights.apply(baseWeights(record), to: fresh, verifyShapes: true)
        try NFKMLXWanLoRA.merge(adapterURL: try trainerFile(record), into: fresh)
        let adaptedCosine = cosine(fresh(record["noisy"], text: example.text, t: MLXArray([draw.timestep])),
                                   record["adapted"])
        XCTAssertGreaterThan(adaptedCosine, 0.999999)
        print("VALIDATION PARITY wan-lora-finetrainers: noisy gap \(noisyGap), prediction cosine \(predictionCosine), "
              + "loss \(loss.item(Float.self)) vs \(record["loss"].item(Float.self)), lowest gradient cosine "
              + "\(gradientCosine), merged-file cosine \(adaptedCosine)")
    }

    func testDiffSynthObjectiveMatchesTheTrainer() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_WAN_LORA_DIFFSYNTH", "wan_lora_diffsynth")
        let table = NFKMLXWanSigmaSampler.diffSynthTable(shift: 5)
        XCTAssertEqual(table.sigmas, record["sampler.sigma"].asArray(Float.self))
        XCTAssertEqual(table.timesteps, record["sampler.timestep"].asArray(Float.self))
        let weightGap = zip(table.weights, record["sampler.weight"].asArray(Float.self)).map { abs($0 - $1) }.max()!
        XCTAssertLessThan(weightGap, 1e-6)

        let preset = NFKMLXWanTrainingPreset.diffSynth
        let draw = preset.objective.sampler.draw(record["index"].item(Float.self), weighting: preset.objective.weighting)
        XCTAssertEqual(draw.sigma, record["sigma"].item(Float.self))
        XCTAssertEqual(draw.timestep, record["timestep"].item(Float.self))
        XCTAssertEqual(draw.weight, record["weight"].item(Float.self), accuracy: 1e-7)

        let net = try adaptedNetwork(record, targets: preset.targets)
        let example = NFKMLXWanTrainingExample(latent: record["latent"], text: record["text"])
        let noisy = (1 - draw.sigma) * example.latent + draw.sigma * record["noise"]
        let predictionCosine = cosine(net(noisy, text: example.text, t: MLXArray([draw.timestep])), record["prediction"])
        XCTAssertGreaterThan(predictionCosine, 0.999999)
        let loss = preset.objective.score(net, example: example, draw: draw, noise: record["noise"], epsilon: nil)
        XCTAssertEqual(loss.item(Float.self), record["loss"].item(Float.self), accuracy: 1e-5 * record["loss"].item(Float.self))
        let gradientCosine = assertGradientsMatch(net, record) {
            preset.objective.score($0, example: example, draw: draw, noise: record["noise"], epsilon: nil)
        }

        try assertSavesTheTrainersFile(net, record, preset: preset)
        let mergeGap = try assertMergesAsTheTrainerDoes(record)
        print("VALIDATION PARITY wan-lora-diffsynth: table weight gap \(weightGap), prediction cosine \(predictionCosine), "
              + "loss \(loss.item(Float.self)) vs \(record["loss"].item(Float.self)), lowest gradient cosine "
              + "\(gradientCosine), merge gap \(mergeGap)")
    }

    func testDiffSynthExpertsTrainOnTheirSideOfTheBoundary() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_WAN_LORA_DIFFSYNTH_EXPERTS", "wan_lora_diffsynth_experts")
        for (key, expert, imageToVideo) in [("t2v_high", NFKMLXWanExpert.highNoise, false), ("t2v_low", .lowNoise, false),
                                            ("i2v_high", .highNoise, true), ("i2v_low", .lowNoise, true)] {
            guard case let .diffSynth(_, lower, upper) = NFKMLXWanTrainingPreset.diffSynth(expert: expert,
                                                                                         imageToVideo: imageToVideo).objective.sampler
            else { return XCTFail("\(key) is not DiffSynth's sampler") }
            let range = NFKMLXWanSigmaSampler.indexRange(lower: lower, upper: upper)
            XCTAssertEqual([range.low, range.high], record["range.\(key)"].asArray(Int32.self).map(Int.init), key)
        }

        let preset = NFKMLXWanTrainingPreset.diffSynth(expert: .lowNoise, imageToVideo: true)
        let draw = preset.objective.sampler.draw(record["index"].item(Float.self), weighting: preset.objective.weighting)
        XCTAssertEqual(draw.timestep, record["timestep"].item(Float.self))
        XCTAssertEqual(draw.sigma, record["sigma"].item(Float.self))
        XCTAssertEqual(draw.weight, record["weight"].item(Float.self), accuracy: 1e-7)
        let raws = preset.objective.sampler.raw(count: 256, key: MLXRandom.key(1))
        XCTAssertTrue(raws.allSatisfy { (358 ..< 1000).contains(Int($0)) }, "every draw on the low-noise side")

        var imageGeometry = geometry
        imageGeometry.inChannels = 12
        imageGeometry.outChannels = 4
        let net = try adaptedNetwork(record, targets: preset.targets, geometry: imageGeometry)
        let example = NFKMLXWanTrainingExample(latent: record["latent"], text: record["text"], condition: record["condition"])
        let noisy = (1 - draw.sigma) * example.latent + draw.sigma * record["noise"]
        let input = concatenated([noisy, record["condition"]], axis: 0)
        let predictionCosine = cosine(net(input, text: example.text, t: MLXArray([draw.timestep])), record["prediction"])
        XCTAssertGreaterThan(predictionCosine, 0.999999)
        let loss = preset.objective.score(net, example: example, draw: draw, noise: record["noise"], epsilon: nil)
        XCTAssertEqual(loss.item(Float.self), record["loss"].item(Float.self), accuracy: 1e-5 * record["loss"].item(Float.self))
        let gradientCosine = assertGradientsMatch(net, record) {
            preset.objective.score($0, example: example, draw: draw, noise: record["noise"], epsilon: nil)
        }
        print("VALIDATION PARITY wan-lora-diffsynth-experts: ranges equal, prediction cosine \(predictionCosine), "
              + "loss \(loss.item(Float.self)) vs \(record["loss"].item(Float.self)), lowest gradient cosine \(gradientCosine)")
    }

    func testMusubiObjectiveMatchesTheTrainer() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_WAN_LORA_MUSUBI", "wan_lora_musubi")
        let preset = NFKMLXWanTrainingPreset.musubi
        let z = record["sampler.z"].asArray(Float.self), shifted = record["sampler.timestep"].asArray(Float.self)
        var shiftGap: Float = 0
        for index in z.indices {
            shiftGap = max(shiftGap, abs(preset.objective.sampler.draw(z[index]).timestep - shifted[index]))
        }
        XCTAssertLessThan(shiftGap, 1e-4, "float32 timesteps near 1000 hold 6e-5")
        let table = NFKMLXWanSigmaSampler.musubiTable(.uniform, minimum: 0, maximum: 1000)
        let u = record["table.u"].asArray(Float.self)
        let tableTimesteps = record["table.timestep"].asArray(Float.self), tableSigmas = record["table.sigma"].asArray(Float.self)
        for index in u.indices {
            let draw = table.draw(u[index])
            XCTAssertEqual(draw.timestep, tableTimesteps[index], "table draw \(index)")
            XCTAssertEqual(draw.sigma, tableSigmas[index], accuracy: 1e-6, "table draw \(index)")
        }

        let draw = preset.objective.sampler.draw(record["z"].item(Float.self))
        XCTAssertEqual(draw.timestep, record["timestep"].item(Float.self), accuracy: 1e-4)
        let net = try adaptedNetwork(record, targets: preset.targets)
        let example = NFKMLXWanTrainingExample(latent: record["latent"], text: record["text"])
        let noisy = (1 - draw.sigma) * example.latent + draw.sigma * record["noise"]
        let noisyGap = abs(noisy - record["noisy"]).max().item(Float.self)
        XCTAssertLessThan(noisyGap, 1e-6)
        let prediction = net(noisy, text: example.text, t: MLXArray([draw.timestep]))
        let predictionCosine = cosine(prediction, record["prediction"])
        XCTAssertGreaterThan(predictionCosine, 0.999999)
        // musubi's own attention rounds its inputs to bfloat16; the record proper attends in float32.
        let asRunCosine = cosine(prediction, record["as_run.prediction"])
        XCTAssertGreaterThan(asRunCosine, 0.9999)
        let loss = preset.objective.score(net, example: example, draw: draw, noise: record["noise"], epsilon: nil)
        XCTAssertEqual(loss.item(Float.self), record["loss"].item(Float.self), accuracy: 1e-5 * record["loss"].item(Float.self))
        let gradientCosine = assertGradientsMatch(net, record) {
            preset.objective.score($0, example: example, draw: draw, noise: record["noise"], epsilon: nil)
        }

        try assertSavesTheTrainersFile(net, record, preset: preset)
        let mergeGap = try assertMergesAsTheTrainerDoes(record)
        print("VALIDATION PARITY wan-lora-musubi: shift timestep gap \(shiftGap), prediction cosine \(predictionCosine) "
              + "(\(asRunCosine) against musubi's bfloat16 attention), "
              + "loss \(loss.item(Float.self)) vs \(record["loss"].item(Float.self)), lowest gradient cosine "
              + "\(gradientCosine), merge gap \(mergeGap)")
    }
}
