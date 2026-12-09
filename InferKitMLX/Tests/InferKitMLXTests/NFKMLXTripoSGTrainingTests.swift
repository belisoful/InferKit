//
//  NFKMLXTripoSGTrainingTests.swift
//  InferKitMLXTests
//
//  TripoSG's customization. The structural tests run tiny configurations with random weights: the objective's
//  shape and sign, the freezing policy, one step's descent, the adapters' round trip, recomputed and blocked
//  backward passes, and the data path from a mesh to a latent. The parity tests read the release
//  (IK_VAL_TRIPOSG), the oracle records (IK_PARITY_TRIPOSG_OBJECTIVE from `run_reference.py
//  triposg_objective`, IK_PARITY_TRIPOSG for its condition, IK_PARITY_TRIPOSG_VAE), and the floor records
//  (IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE from `triposg_floor_objective`, IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE_ORDERS
//  and IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE_LINEAR_ORDERS from `triposg_floor_orders`,
//  IK_PARITY_TRIPOSG_FLOOR_ATTENTION from `triposg_floor_attention`, IK_PARITY_TRIPOSG_FLOOR), and skip without
//  them.
//

import CoreGraphics
import Darwin
import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXTripoSGTrainingTests: XCTestCase {

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // MARK: - Helpers

    /// A 32-wide transformer of 5 blocks (blocks 0 and 1 push, 2 is the middle, 3 and 4 pop) over 6 latent
    /// tokens of 8 channels, and a 16-wide autoencoder.
    private func tinyConfiguration(scribble: Bool = false, tokens: Int = 6) -> NFKMLXTripoSGConfiguration {
        var configuration = NFKMLXTripoSGConfiguration()
        configuration.width = 32
        configuration.heads = 4
        configuration.layers = 5
        configuration.latentChannels = 8
        configuration.conditionWidth = scribble ? 12 : 16
        configuration.secondConditionWidth = scribble ? 16 : nil
        configuration.frequencies = 3
        configuration.autoencoderHeads = 2
        configuration.encoderWidth = 16
        configuration.encoderLayers = 1
        configuration.decoderWidth = 16
        configuration.decoderLayers = 2
        configuration.tokens = tokens
        return configuration
    }

    /// Every parameter of `module` drawn uniformly in ±`scale`, in sorted key order from `seed`.
    private func randomize(_ module: Module, scale: Float, seed: UInt64) {
        MLXRandom.seed(seed)
        let drawn = module.parameters().flattened().sorted { $0.0 < $1.0 }.map { key, value in
            (key, MLXRandom.uniform(low: -scale, high: scale, value.shape))
        }
        module.update(parameters: ModuleParameters.unflattened(drawn))
        eval(module)
    }

    /// The transformer's LoRA adapters with nonzero `B`, so every adapter changes the output and every adapter
    /// array receives a gradient.
    private func drawAdapters(_ module: Module, key: UInt64, scale: Float = 0.1) throws {
        var adapters = NFKMLXLoRA.adapterArrays(of: module)
        for (index, name) in adapters.keys.sorted().enumerated() where name.hasSuffix(".lora_b") {
            adapters[name] = scale * MLXRandom.normal(adapters[name]!.shape, key: MLXRandom.key(key + UInt64(index)))
        }
        XCTAssertGreaterThan(try NFKMLXLoRA.loadAdapters(adapters, into: module), 0)
    }

    /// The example of a tiny configuration: a latent and the image's (and scribble's prompt's) condition.
    private func drawnExample(_ configuration: NFKMLXTripoSGConfiguration, key: UInt64) -> NFKMLXTripoSGTrainingExample {
        let keys = MLXRandom.split(key: MLXRandom.key(key), into: 3)
        let latent = MLXRandom.normal([1, configuration.tokens, configuration.latentChannels], key: keys[0])
        guard let second = configuration.secondConditionWidth else {
            return NFKMLXTripoSGTrainingExample(latent: latent, condition: NFKMLXTripoSGCondition(
                image: MLXRandom.normal([1, 5, configuration.conditionWidth], key: keys[1])))
        }
        return NFKMLXTripoSGTrainingExample(latent: latent, condition: NFKMLXTripoSGCondition(
            image: MLXRandom.normal([1, 5, second], key: keys[1]), text: MLXRandom.normal([1, 4, configuration.conditionWidth], key: keys[2])))
    }

    /// Copies of every parameter, held apart from the arrays the module updates in place.
    private func snapshot(_ module: Module) -> [String: MLXArray] {
        let copies = Dictionary(uniqueKeysWithValues: module.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(copies.values))
        return copies
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.asType(.float32).reshaped([-1]).asArray(Float.self), y = b.asType(.float32).reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(x.count, y.count)
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0 ..< min(x.count, y.count) {
            dot += Double(x[i]) * Double(y[i]); na += Double(x[i]) * Double(x[i]); nb += Double(y[i]) * Double(y[i])
        }
        return dot / (na.squareRoot() * nb.squareRoot() + 1e-30)
    }

    private func maximumDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    private func relative(_ a: MLXArray, _ b: MLXArray) -> Float {
        (abs(a.asType(.float32) - b.asType(.float32)).max() / abs(b.asType(.float32)).max()).item(Float.self)
    }

    /// Writes a measured figure to standard error, unbuffered, so a later crash in the process keeps it.
    private func report(_ line: String) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    private func temporaryURL(_ name: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("NFKMLXTripoSGTrainingTests-\(UUID().uuidString)-\(name)")
    }

    private func envPath(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key)")
        }
        return URL(fileURLWithPath: path)
    }

    private func record(_ key: String) throws -> [String: MLXArray] {
        try MLX.loadArrays(url: try envPath(key))
    }

    private func array(_ record: [String: MLXArray], _ name: String) throws -> MLXArray {
        guard let value = record[name] else {
            throw XCTSkip("the record has no \(name)")
        }
        return value
    }

    /// A square of two triangles in the plane z = 0 (area 3) and a triangle in the plane x = 5 (area 1), each
    /// counter-clockwise about its normal (+z, then +x).
    private func twoPlaneMesh() throws -> NFKMesh {
        let positions: [Float] = [0, 0, 0, 3, 0, 0, 0, 2, 0, 5, 0, 0, 5, 1, 0, 5, 0, 2]
        let indices: [UInt32] = [0, 1, 2, 3, 4, 5]
        return try NFKMesh(positions: positions.withUnsafeBufferPointer { Data(buffer: $0) }, normals: nil, colors: nil,
                           textureCoordinates: nil, indices: indices.withUnsafeBufferPointer { Data(buffer: $0) })
    }

    // MARK: - Objective

    // Expected z from scipy 1.18.1's `wilcoxon(zero_method="wilcox", correction=False, method="approx")` on the
    // same differences, signed toward the port.
    func testTheRankTestIsWilcoxonsSignedRankWithTies() {
        let ranks = NFKMLXTripoSGRanks()
        let pairs: [(Double, Double)] = [(3.5, 2.5), (2, 2.5), (3.5, 2.5), (5, 2.5), (1.5, 2.5), (2.5, 2.5), (3, 2.5),
                                         (4, 1), (1.5, 3.5), (3.5, 2.5), (3, 2.5), (0.5, 0.5)]
        for (index, pair) in pairs.enumerated() {
            ranks.record("seam\(index)", port: pair.0, reference: pair.1, reruns: [1, 2, 3, 4])
        }
        XCTAssertEqual(ranks.differences.map(\.difference), [0.25, -0.125, 0.25, 0.5, -0.25, 0, 0.125, 0.75, -0.5, 0.25, 0.125, 0])
        XCTAssertEqual(ranks.z, 1.1837755291064511, accuracy: 1e-12)
    }

    func testTheObjectiveNoisesTowardTheNoiseAndTargetsCleanMinusNoise() throws {
        try requireMLXRuntime()
        let x0 = MLXRandom.normal([2, 6, 8], key: MLXRandom.key(1)), noise = MLXRandom.normal([2, 6, 8], key: MLXRandom.key(2))
        let ends = NFKMLXTripoSGObjective.noised(x0, noise: noise, sigma: MLXArray([Float(0), 1]))
        XCTAssertEqual(maximumDifference(ends[0 ..< 1], x0[0 ..< 1]), 0)
        XCTAssertEqual(maximumDifference(ends[1 ..< 2], noise[1 ..< 2]), 0)
        let target = NFKMLXTripoSGObjective.target(x0, noise: noise)
        XCTAssertEqual(maximumDifference(target, x0 - noise), 0)

        // An Euler step of σ along the target lands on the clean latent; the reversed sign moves away from it.
        let sigma = MLXArray([Float(0.3), 0.7])
        let noised = NFKMLXTripoSGObjective.noised(x0, noise: noise, sigma: sigma)
        XCTAssertLessThan(maximumDifference(noised + sigma.reshaped([2, 1, 1]) * target, x0), 1e-5)
        XCTAssertGreaterThan(maximumDifference(noised - sigma.reshaped([2, 1, 1]) * target, x0), 0.1)

        let loss = NFKMLXTripoSGObjective.loss(prediction: target, target: target)
        XCTAssertEqual(loss.shape, [])
        XCTAssertEqual(loss.item(Float.self), 0)
        let control = NFKMLXTripoSGObjective.loss(prediction: target, target: noise - x0).item(Float.self)
        let expected = 4 * mean(square(target)).item(Float.self)
        XCTAssertEqual(control, expected, accuracy: 1e-5 * expected)
    }

    func testTheLevelsAreSigmoidsOfNormalsReadBackThroughTheThousandScale() throws {
        try requireMLXRuntime()
        let levels = NFKMLXTripoSGObjective.sigmas(normal: MLXArray([Float(-1), 0, 2])).asArray(Float.self)
        for (level, value) in zip(levels, [Float(-1), 0, 2]) {
            XCTAssertEqual(level, 1 / (1 + exp(-value)), accuracy: 1e-6)
        }
        let u: [Float] = [0.123456789, 0.5, 0.999]
        let (t, sigmas) = NFKMLXTripoSGObjective.timesteps(levels: MLXArray(u))
        XCTAssertEqual(t.asArray(Float.self), u.map { $0 * 1000 })
        XCTAssertEqual(sigmas.asArray(Float.self), u.map { $0 * 1000 / 1000 })
        let drawn = NFKMLXTripoSGObjective.sampleSigmas(4096, key: MLXRandom.key(3))
        XCTAssertGreaterThan(drawn.min().item(Float.self), 0)
        XCTAssertLessThan(drawn.max().item(Float.self), 1)
        XCTAssertEqual(drawn.mean().item(Float.self), 0.5, accuracy: 0.02)
    }

    // MARK: - Freezing and the recipe

    func testTheRecipeAdaptsItsTargetsAndLeavesEveryOtherWeightUnchanged() throws {
        try requireMLXRuntime()
        let cases: [(NFKMLXTripoSGTrainable, Bool, Int)] = [
            (.attentionLoRA(rank: 4, alpha: 4), false, 8), (.attentionAndFeedForwardLoRA(rank: 4, alpha: 4), false, 10),
            (.attentionLoRA(rank: 4, alpha: 4), true, 12),
        ]
        for (trainable, scribble, perBlock) in cases {
            let configuration = tinyConfiguration(scribble: scribble)
            let net = try NFKMLXTripoSGTraining.network(weightsURL: nil, configuration: configuration)
            randomize(net, scale: 0.2, seed: 5)
            let before = snapshot(net)
            let losses = try NFKMLXTripoSGTraining.fineTune(net, examples: [drawnExample(configuration, key: 7)], trainable: trainable,
                                                            optimizer: NFKMLXAdam(learningRate: 1e-3), steps: 2, seed: 3)
            XCTAssertEqual(losses.count, 2)
            XCTAssertTrue(losses.allSatisfy(\.isFinite))
            let after = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
            for (key, value) in before {
                XCTAssertEqual(maximumDifference(try XCTUnwrap(after[key], key), value), 0, "\(key) is frozen")
            }
            let adapters = NFKMLXLoRA.adapterArrays(of: net)
            XCTAssertEqual(adapters.count, 2 * perBlock * configuration.layers, "\(trainable), scribble \(scribble)")
            for (name, value) in adapters where name.hasSuffix(".lora_b") {
                XCTAssertGreaterThan(abs(value).max().item(Float.self), 0, "\(name) trained")
                let path = String(name.dropLast(".lora_b".count))
                XCTAssertTrue(trainable.targets(path), path)
                XCTAssertTrue(path.contains(".attn") || path.contains(".ff.net."), path)
            }
        }
    }

    func testOneStepReducesTheLossOnAFixedBatch() throws {
        try requireMLXRuntime()
        let configuration = tinyConfiguration()
        let net = try NFKMLXTripoSGTraining.network(weightsURL: nil, configuration: configuration)
        randomize(net, scale: 0.2, seed: 11)
        let example = drawnExample(configuration, key: 13)
        // The recipe's first step trains on these draws.
        let arrays = NFKMLXTripoSGTraining.draws(example, step: 0, seed: 9)
        func score() -> Float {
            NFKMLXTripoSGObjective.loss(net, x0: arrays[0], noise: arrays[1], timesteps: arrays[2], sigmas: arrays[3],
                                        condition: arrays[4]).item(Float.self)
        }
        let before = score()
        let losses = try NFKMLXTripoSGTraining.fineTune(net, examples: [example], optimizer: NFKMLXAdam(learningRate: 1e-3), steps: 1, seed: 9)
        // The adapters start with B at zero, so the step's own loss is the base's.
        XCTAssertEqual(losses[0], before, accuracy: 1e-6 * before)
        let after = score()
        report("TripoSG tiny LoRA step: loss \(before) → \(after)")
        XCTAssertLessThan(after, before)
    }

    func testTheRecipeRecomputesTheBlocksForItsRunAndRefusesAnExampleItCannotRead() throws {
        try requireMLXRuntime()
        let configuration = tinyConfiguration()
        let net = try NFKMLXTripoSGTraining.network(weightsURL: nil, configuration: configuration)
        var seen = [Bool]()
        try NFKMLXTripoSGTraining.fineTune(net, examples: [drawnExample(configuration, key: 1)], steps: 1) { _ in
            seen.append(net.recomputesBlocksInBackward)
            return true
        }
        XCTAssertEqual(seen, [true])
        XCTAssertFalse(net.recomputesBlocksInBackward)

        let wrongChannels = NFKMLXTripoSGTrainingExample(latent: MLXRandom.normal([1, 6, 4]),
                                                         condition: NFKMLXTripoSGCondition(image: MLXRandom.normal([1, 5, 16])))
        XCTAssertThrowsError(try NFKMLXTripoSGTraining.fineTune(net, examples: [wrongChannels], steps: 1))
        let scribble = try NFKMLXTripoSGTraining.network(weightsURL: nil, configuration: tinyConfiguration(scribble: true))
        let withoutPrompt = NFKMLXTripoSGTrainingExample(latent: MLXRandom.normal([1, 6, 8]),
                                                         condition: NFKMLXTripoSGCondition(image: MLXRandom.normal([1, 5, 16])))
        XCTAssertThrowsError(try NFKMLXTripoSGTraining.fineTune(scribble, examples: [withoutPrompt], steps: 1))
        XCTAssertThrowsError(try NFKMLXTripoSGTraining.fineTune(net, examples: [], steps: 1))
    }

    func testTheObjectiveCOptionsNameTheRecipesDefaults() throws {
        let options = NFKMLXTripoSGFineTuneOptions()
        XCTAssertEqual(options.trainable, .attentionLoRA(rank: 16, alpha: 16))
        XCTAssertEqual(options.learningRate, 5e-5)
        XCTAssertEqual(options.weightDecay, 0.01)
        XCTAssertEqual(options.clipGradientNorm, 1)
        XCTAssertEqual(options.surfacePoints, 20480)
        XCTAssertEqual(options.latentDraw, .sample)
        options.adaptsFeedForward = true
        options.rank = 8
        XCTAssertEqual(options.trainable, .attentionAndFeedForwardLoRA(rank: 8, alpha: 16))
    }

    // MARK: - Adapters

    func testSavedAdaptersHeldBesideAFreshTransformerReproduceTheAdaptedVelocity() throws {
        try requireMLXRuntime()
        let configuration = tinyConfiguration()
        let baseURL = temporaryURL("base.safetensors"), adapterURL = temporaryURL("adapters.safetensors")
        let mergedURL = temporaryURL("merged.safetensors")
        defer {
            for url in [baseURL, adapterURL, mergedURL] {
                try? FileManager.default.removeItem(at: url)
            }
        }
        let net = try NFKMLXTripoSGTraining.network(weightsURL: nil, configuration: configuration)
        randomize(net, scale: 0.2, seed: 21)
        try NFKMLXWeights.save(net, to: baseURL)
        let x = MLXRandom.normal([1, 6, 8], key: MLXRandom.key(22)), t = MLXArray([Float(640)])
        let condition = MLXRandom.normal([1, 5, 16], key: MLXRandom.key(23))
        let plain = net(x, timestep: t, condition: condition)
        try NFKMLXTripoSGTraining.freeze(net, .attentionLoRA(rank: 4, alpha: 8))
        try drawAdapters(net, key: 24)
        let adapted = net(x, timestep: t, condition: condition)
        eval(plain, adapted)
        XCTAssertGreaterThan(maximumDifference(adapted, plain), 1e-3)

        try NFKMLXTripoSGTraining.saveAdapters(of: net, to: adapterURL)
        let (stored, metadata) = try MLX.loadArraysAndMetadata(url: adapterURL)
        XCTAssertEqual(stored.count, 2 * 8 * configuration.layers)
        XCTAssertNotNil(stored["transformer.blocks.0.attn1.to_out.0.lora_A.weight"])
        XCTAssertEqual(stored["transformer.blocks.4.attn2.to_k.lora_B.weight"]?.shape, [32, 4])
        XCTAssertTrue(metadata["lora_adapter_metadata"]?.contains("\"transformer.lora_alpha\":8") == true)

        let fresh = try NFKMLXTripoSGTraining.network(weightsURL: baseURL, configuration: configuration)
        XCTAssertEqual(try NFKMLXDiTAdapters.hold([NFKMLXTripoSGAdapter(url: adapterURL)], in: fresh), [1])
        let held = fresh(x, timestep: t, condition: condition)
        report("TripoSG tiny held adapters: largest difference \(maximumDifference(held, adapted)) against the adapted transformer")
        XCTAssertLessThan(relative(held, adapted), 1e-5)
        let off = NFKMLXAdapterRun.$strengths.withValue([0]) { fresh(x, timestep: t, condition: condition) }
        XCTAssertLessThan(relative(off, plain), 1e-6)

        try NFKMLXLoRA.merge(into: net)
        try NFKMLXWeights.save(net, to: mergedURL)
        let merged = try NFKMLXTripoSGTraining.network(weightsURL: mergedURL, configuration: configuration)
        XCTAssertLessThan(relative(merged(x, timestep: t, condition: condition), adapted), 1e-5)
    }

    // MARK: - Backward passes

    /// The loss and the gradients of the objective over `net`, plain and with its blocks recomputed. Each
    /// gradient array's largest difference between the two is measured in float32 rounding steps (ulps) of the
    /// array's largest magnitude, split by where the array sits: upstream of a skip source (`time_proj`,
    /// `proj_in`, and the blocks whose outputs the long skips carry) or downstream of every one.
    private func recomputationGap(_ net: NFKMLXTripoSGTransformer, arrays: [MLXArray])
        -> (plain: Float, recomputed: Float, upstreamSteps: Float, downstream: Float, upstreamCount: Int, count: Int) {
        func step(_ recomputes: Bool) -> (Float, [String: MLXArray]) {
            net.recomputesBlocksInBackward = recomputes
            let (values, gradients) = valueAndGrad(model: net) { net, arrays in
                [NFKMLXTripoSGObjective.loss(net, x0: arrays[0], noise: arrays[1], timesteps: arrays[2], sigmas: arrays[3],
                                             condition: arrays[4], secondCondition: arrays.count > 5 ? arrays[5] : nil)]
            }(net, arrays)
            let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
            eval([values[0]] + Array(flat.values))
            return (values[0].item(Float.self), flat)
        }
        let plain = step(false), recomputed = step(true)
        net.recomputesBlocksInBackward = false
        XCTAssertEqual(Set(recomputed.1.keys), Set(plain.1.keys))
        let sources = (0 ..< net.configuration.layers / 2).map { "blocks.\($0)." }
        func upstream(_ key: String) -> Bool {
            key.hasPrefix("time_proj.") || key.hasPrefix("proj_in.") || sources.contains { key.hasPrefix($0) }
        }
        var upstreamSteps: Float = 0, downstream: Float = 0, upstreamCount = 0
        for (key, value) in plain.1.sorted(by: { $0.key < $1.key }) {
            let gap = recomputed.1[key].map { maximumDifference($0, value) } ?? .infinity
            let magnitude = abs(value).max().item(Float.self)
            if gap > 0 {
                report("TripoSG recomputed gradient \(key): difference \(gap), largest magnitude \(magnitude)")
            }
            guard upstream(key) else {
                downstream = max(downstream, gap)
                continue
            }
            upstreamCount += 1
            upstreamSteps = max(upstreamSteps, gap == 0 ? 0 : gap / max(magnitude, .leastNormalMagnitude).ulp)
        }
        return (plain.0, recomputed.0, upstreamSteps, downstream, upstreamCount, plain.1.count)
    }

    // A long skip hands an early block's output to the next block and to a later block. Its gradient is then a
    // sum whose terms the plain and the recomputed backward add in a different order, so the arrays upstream of
    // a skip source differ by rounding: at most 18 steps of their largest magnitude, measured on these three
    // networks. They are held to twice that; every array downstream of the sources, and the loss, are exact.
    func testRecomputingTheBlocksKeepsTheLossAndGradients() throws {
        try requireMLXRuntime()
        try forEachRecomputationCase { label, net, arrays in
            let gap = recomputationGap(net, arrays: arrays)
            report("TripoSG recomputed (\(label)): loss \(gap.recomputed) against \(gap.plain), "
                   + "upstream of the skip sources \(gap.upstreamSteps) rounding steps over \(gap.upstreamCount) arrays, "
                   + "downstream largest difference \(gap.downstream) over \(gap.count - gap.upstreamCount) arrays")
            XCTAssertGreaterThan(gap.upstreamCount, 0)
            XCTAssertGreaterThan(gap.count, gap.upstreamCount)
            XCTAssertEqual(gap.recomputed, gap.plain)
            XCTAssertEqual(gap.downstream, 0)
            XCTAssertLessThanOrEqual(gap.upstreamSteps, 36)
        }
    }

    /// Runs `body` on each network the recomputed backward is measured on, with the network's drawn step.
    private func forEachRecomputationCase(_ body: (String, NFKMLXTripoSGTransformer, [MLXArray]) throws -> Void) throws {
        let cases: [(NFKMLXTripoSGTrainable, Bool)] = [(.all, false), (.attentionLoRA(rank: 4, alpha: 4), false),
                                                       (.attentionLoRA(rank: 4, alpha: 4), true)]
        for (trainable, scribble) in cases {
            let configuration = tinyConfiguration(scribble: scribble)
            let net = try NFKMLXTripoSGTraining.network(weightsURL: nil, configuration: configuration)
            randomize(net, scale: 0.2, seed: 31)
            try NFKMLXTripoSGTraining.freeze(net, trainable)
            if trainable != .all {
                try drawAdapters(net, key: 32)
            }
            let arrays = NFKMLXTripoSGTraining.draws(drawnExample(configuration, key: 33), step: 1, seed: 34)
            try body("\(trainable), scribble \(scribble)", net, arrays)
        }
    }

    /// The objective's loss and gradients over `net` for a drawn step, the velocity given by `velocity`.
    private func objectiveGradients(_ net: NFKMLXTripoSGTransformer, arrays: [MLXArray],
                                    velocity: @escaping (NFKMLXTripoSGTransformer, [MLXArray]) -> MLXArray)
        -> (loss: Float, gradients: [String: MLXArray]) {
        let (values, gradients) = valueAndGrad(model: net) { net, arrays in
            [NFKMLXTripoSGObjective.loss(prediction: velocity(net, arrays),
                                         target: NFKMLXTripoSGObjective.target(arrays[0], noise: arrays[1]))]
        }(net, arrays)
        let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
        eval([values[0]] + Array(flat.values))
        return (values[0].item(Float.self), flat)
    }

    /// The velocity of a drawn step computed as the transformer's forward computes it, each block's input and
    /// skip passed through `boundary` when one is given.
    private func replicatedVelocity(_ net: NFKMLXTripoSGTransformer, arrays: [MLXArray],
                                    boundary: (([MLXArray]) -> [MLXArray])?) -> MLXArray {
        let latents = NFKMLXTripoSGObjective.noised(arrays[0], noise: arrays[1], sigma: arrays[3])
        let conditions = NFKTripoSGConditions(first: arrays[4], second: arrays.count > 5 ? arrays[5] : nil)
        let token = net.timeProjection(arrays[2], width: net.configuration.width, dtype: net.dtype)
        var h = concatenated([token, net.projIn(latents)], axis: 1)
        var skips = [MLXArray]()
        let middle = net.configuration.layers / 2
        for (index, block) in net.blocks.enumerated() {
            var inputs = [h]
            if index > middle {
                inputs.append(skips.removeLast())
            }
            if let boundary {
                inputs = boundary(inputs)
            }
            h = block(inputs[0], conditions: conditions, skip: inputs.count > 1 ? inputs[1] : nil)
            if index < middle {
                skips.append(h)
            }
        }
        let normalized = net.normOut(h)
        return net.projOut(normalized[0..., (normalized.dim(1) - latents.dim(1))...])
    }

    /// The largest difference over every gradient array, and how many arrays differ at all.
    private func gradientDifference(_ a: [String: MLXArray], _ b: [String: MLXArray]) -> (largest: Float, differing: Int) {
        XCTAssertEqual(Set(a.keys), Set(b.keys))
        var largest: Float = 0, differing = 0
        for (key, value) in a {
            let gap = b[key].map { maximumDifference($0, value) } ?? .infinity
            largest = max(largest, gap)
            differing += gap == 0 ? 0 : 1
        }
        return (largest, differing)
    }

    // The control for the upstream bound above. An identity whose backward hands its cotangents on, placed on
    // each block's input and skip, makes the plain backward add an early block's gradient terms from inside the
    // next block before the long skip's term joins them: the order the recomputed backward adds them in. The
    // plain backward in that order gives the recomputed loss and every recomputed gradient exactly, so the
    // summation order is the whole of the gap. The replica of the forward is first held to the plain forward's
    // gradients exactly, and the plain and recomputed gradients must differ somewhere for the control to show it.
    func testThePlainBackwardInTheRecomputedOrderGivesTheRecomputedGradientsExactly() throws {
        try requireMLXRuntime()
        let boundary = NFKMLXCustomFunction.make {
            Forward { arrays in arrays }
            VJP { _, cotangents in cotangents }
        }
        var reordered = 0
        try forEachRecomputationCase { label, net, arrays in
            func forward(_ net: NFKMLXTripoSGTransformer, _ arrays: [MLXArray]) -> MLXArray {
                net(NFKMLXTripoSGObjective.noised(arrays[0], noise: arrays[1], sigma: arrays[3]), timestep: arrays[2],
                    condition: arrays[4], secondCondition: arrays.count > 5 ? arrays[5] : nil)
            }
            let plain = objectiveGradients(net, arrays: arrays, velocity: forward)
            net.recomputesBlocksInBackward = true
            let recomputed = objectiveGradients(net, arrays: arrays, velocity: forward)
            net.recomputesBlocksInBackward = false
            let replica = objectiveGradients(net, arrays: arrays) { self.replicatedVelocity($0, arrays: $1, boundary: nil) }
            let ordered = objectiveGradients(net, arrays: arrays) { self.replicatedVelocity($0, arrays: $1, boundary: boundary) }
            let replicaGap = gradientDifference(replica.gradients, plain.gradients)
            let orderGap = gradientDifference(plain.gradients, recomputed.gradients)
            let controlGap = gradientDifference(ordered.gradients, recomputed.gradients)
            report("TripoSG plain backward in the recomputed order (\(label)): loss \(ordered.loss) against \(recomputed.loss), "
                   + "largest gradient difference \(controlGap.largest), \(controlGap.differing) of \(recomputed.gradients.count) "
                   + "arrays differing; plain against recomputed \(orderGap.largest) over \(orderGap.differing) arrays; "
                   + "the replica against the plain forward \(replicaGap.largest)")
            XCTAssertEqual(replica.loss, plain.loss)
            XCTAssertEqual(replicaGap.largest, 0)
            XCTAssertEqual(ordered.loss, recomputed.loss)
            XCTAssertEqual(controlGap.largest, 0)
            XCTAssertEqual(controlGap.differing, 0)
            reordered += orderGap.differing
        }
        XCTAssertGreaterThan(reordered, 0)
    }

    // 1,100 latent tokens and the timestep token put the self-attention and the cross-attention past two query
    // blocks, so a training run attends blockwise.
    func testTheBlockedAttentionGivesTheFullAttentionsLossAndGradients() throws {
        try requireMLXRuntime()
        let configuration = tinyConfiguration(tokens: 1100)
        let net = try NFKMLXTripoSGTraining.network(weightsURL: nil, configuration: configuration)
        randomize(net, scale: 0.2, seed: 41)
        try NFKMLXTripoSGTraining.freeze(net, .attentionLoRA(rank: 4, alpha: 4))
        try drawAdapters(net, key: 42)
        net.recomputesBlocksInBackward = true
        let arrays = NFKMLXTripoSGTraining.draws(drawnExample(configuration, key: 43), step: 1, seed: 44)
        XCTAssertGreaterThan(arrays[0].dim(1) + 1, 2 * NFKMLXBlockedAttention.queryBlock)
        func step(blocked: Bool) -> (MLXArray, [String: MLXArray]) {
            NFKMLXBlockedAttention.$isTraining.withValue(blocked) {
                let (values, gradients) = valueAndGrad(model: net) { net, arrays in
                    [NFKMLXTripoSGObjective.loss(net, x0: arrays[0], noise: arrays[1], timesteps: arrays[2], sigmas: arrays[3],
                                                 condition: arrays[4])]
                }(net, arrays)
                let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
                eval([values[0]] + Array(flat.values))
                return (values[0], flat)
            }
        }
        let full = step(blocked: false), blocked = step(blocked: true)
        XCTAssertLessThan(relative(blocked.0, full.0), 1e-5)
        XCTAssertEqual(Set(full.1.keys), Set(blocked.1.keys))
        XCTAssertFalse(full.1.isEmpty)
        for (key, value) in full.1 where abs(value).max().item(Float.self) > 0 {
            XCTAssertLessThan(relative(try XCTUnwrap(blocked.1[key]), value), 1e-5, key)
        }
    }

    // MARK: - Data

    func testTheSurfaceSampleWeighsTrianglesByAreaAndCarriesTheirNormals() throws {
        try requireMLXRuntime()
        let mesh = try twoPlaneMesh()
        let surface = try NFKMLXTripoSGTraining.surface(of: mesh, count: 20000, seed: 4)
        XCTAssertEqual(surface.shape, [1, 20000, 6])
        let rows = surface[0].asArray(Float.self)
        var onFloor = 0
        for index in 0 ..< 20000 {
            let p = rows[(6 * index) ..< (6 * index + 3)].map { $0 }, n = rows[(6 * index + 3) ..< (6 * index + 6)].map { $0 }
            if n == [0, 0, 1] {
                onFloor += 1
                XCTAssertEqual(p[2], 0)
                XCTAssertGreaterThanOrEqual(min(p[0], p[1]), 0)
                XCTAssertLessThanOrEqual(p[0] / 3 + p[1] / 2, 1 + 1e-6)
            } else {
                XCTAssertEqual(n, [1, 0, 0])
                XCTAssertEqual(p[0], 5)
                XCTAssertGreaterThanOrEqual(min(p[1], p[2]), 0)
                XCTAssertLessThanOrEqual(p[1] + p[2] / 2, 1 + 1e-6)
            }
        }
        XCTAssertEqual(Double(onFloor) / 20000, 0.75, accuracy: 0.015)
        XCTAssertEqual(maximumDifference(try NFKMLXTripoSGTraining.surface(of: mesh, count: 20000, seed: 4), surface), 0)
        XCTAssertGreaterThan(maximumDifference(try NFKMLXTripoSGTraining.surface(of: mesh, count: 20000, seed: 5), surface), 0)

        let flat = try NFKMesh(positions: ([0, 0, 0, 1, 0, 0, 2, 0, 0] as [Float]).withUnsafeBufferPointer { Data(buffer: $0) },
                               normals: nil, colors: nil, textureCoordinates: nil,
                               indices: ([0, 1, 2] as [UInt32]).withUnsafeBufferPointer { Data(buffer: $0) })
        XCTAssertThrowsError(try NFKMLXTripoSGTraining.surface(of: flat, count: 10))
    }

    func testTheSurfaceEncodersBlockedCrossAttentionIsTheAutoencodersOnePass() throws {
        try requireMLXRuntime()
        let configuration = tinyConfiguration()
        let autoencoder = NFKMLXTripoSGAutoencoder(configuration, includesEncoder: true)
        randomize(autoencoder, scale: 0.3, seed: 51)
        let encoder = NFKMLXTripoSGTraining.surfaceEncoder(configuration: configuration)
        encoder.update(parameters: ModuleParameters.unflattened(
            autoencoder.parameters().flattened().filter { NFKMLXTripoSGPipeline.isEncoderKey($0.0) }))
        let points = concatenated([MLXRandom.uniform(low: -1, high: 1, [1, 50, 3], key: MLXRandom.key(52)),
                                   MLXRandom.normal([1, 50, 3], key: MLXRandom.key(53))], axis: -1)
        let queries = [3, 17, 0, 42, 8, 29]
        let reference = autoencoder.moments(points: points, queries: queries)
        // One query a block, then every query in one block.
        let perQuery = encoder.moments(points: points, queries: queries, scoreBytes: configuration.autoencoderHeads * 50 * 4)
        let whole = encoder.moments(points: points, queries: queries)
        XCTAssertEqual(reference.shape, [1, 6, 16])
        XCTAssertLessThan(relative(whole, reference), 1e-6)
        XCTAssertLessThan(relative(perQuery, reference), 1e-6)
    }

    func testALatentDrawsItsQueriesBySeedAndReadsThePosterior() throws {
        try requireMLXRuntime()
        let configuration = tinyConfiguration()
        let encoder = NFKMLXTripoSGTraining.surfaceEncoder(configuration: configuration)
        randomize(encoder, scale: 0.3, seed: 61)
        let surface = try NFKMLXTripoSGTraining.surface(of: try twoPlaneMesh(), count: 40, seed: 1)
        // Forty points hold the 24 candidates without replacement; twenty do not.
        for count in [40, 20] {
            let points = surface[0..., 0 ..< count]
            let queries = encoder.queries(of: points, key: MLXRandom.key(2))
            XCTAssertEqual(queries.count, configuration.tokens)
            XCTAssertTrue(queries.allSatisfy { (0 ..< count).contains($0) })
            XCTAssertEqual(encoder.queries(of: points, key: MLXRandom.key(2)), queries)
            if count >= 4 * configuration.tokens {
                XCTAssertEqual(Set(queries).count, queries.count)
            }
        }
        let mean = encoder.latent(of: surface, draw: .mean, seed: 3), sample = encoder.latent(of: surface, draw: .sample, seed: 3)
        XCTAssertEqual(mean.shape, [1, configuration.tokens, configuration.latentChannels])
        XCTAssertEqual(sample.shape, mean.shape)
        XCTAssertGreaterThan(maximumDifference(sample, mean), 0)
        XCTAssertEqual(maximumDifference(encoder.latent(of: surface, draw: .sample, seed: 3), sample), 0)
    }

    // MARK: - Parity and released weights

    /// A record name's port parameter: PEFT's `<layer>.lora_A.default.weight` `[rank, inputs]` is the port's
    /// `<layer>.lora_a` `[inputs, rank]`, `lora_B` likewise; any other name is the port's own.
    private func portParameter(_ name: String) -> (key: String, transposed: Bool) {
        for (peft, port) in [(".lora_A.default.weight", ".lora_a"), (".lora_B.default.weight", ".lora_b")] where name.hasSuffix(peft) {
            return (String(name.dropLast(peft.count)) + port, true)
        }
        return (name, false)
    }

    // The objective through MIDI-3D's functions on identical tensors (design §6): the levels, the noising, the
    // released transformer's losses against the target and the reversed control, the gradients of PEFT's LoRA
    // (and of two full fine-tune parameters) with the blocks recomputed, the clipped norm, and one AdamW step.
    // The seams the transformer reaches are held together by `NFKMLXTripoSGRanks`: on each, the port's place
    // among the reference's reruns against the reference's own place, and the signed-rank z across them at most
    // 2. The reruns sum the linears, attention, and norms in the fixed orders
    // (IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE_ORDERS from `run_reference.py triposg_floor_orders`), and the linears
    // alone in those orders beside torch's attention and norms (IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE_LINEAR_ORDERS,
    // `IK_TRIPOSG_ORDERS=linears`). Loads the release: about 8 GB, run it under LMC.
    func testTheObjectiveMatchesTheRecord() throws {
        try requireMLXRuntime()
        let reference = try record("IK_PARITY_TRIPOSG_OBJECTIVE")
        let floors = try record("IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE")
        let orders = try record("IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE_ORDERS")
            .merging(try record("IK_PARITY_TRIPOSG_FLOOR_OBJECTIVE_LINEAR_ORDERS")) { whole, _ in whole }
        let ranks = NFKMLXTripoSGRanks()
        let condition = try array(try record("IK_PARITY_TRIPOSG"), "cond")
        let release = try envPath("IK_VAL_TRIPOSG")
        let levels = NFKMLXTripoSGObjective.timesteps(levels: try array(reference, "objective.u"))
        XCTAssertEqual(levels.timesteps.asArray(Float.self), try array(reference, "objective.t").asArray(Float.self))
        XCTAssertEqual(levels.sigmas.asArray(Float.self), try array(reference, "objective.sigma").asArray(Float.self))
        XCTAssertEqual(try array(reference, "objective.weight").asArray(Float.self), [1, 1])
        let x0 = try array(reference, "objective.x0")
        let transformer = try NFKMLXTripoSGTraining.network(directoryURL: release)

        var cases = [String: [MLXArray]]()
        for (index, name) in ["cond", "drop"].enumerated() {
            let eps = try array(reference, "objective.\(name).eps")
            XCTAssertEqual(try array(reference, "objective.\(name).drop").asArray(Int64.self), [Int64(index)])
            let context = index == 1 ? MLXArray.zeros(like: condition) : condition
            let (t, sigma) = (levels.timesteps[index ..< index + 1], levels.sigmas[index ..< index + 1])
            let noised = NFKMLXTripoSGObjective.noised(x0, noise: eps, sigma: sigma)
            try assertWithinTripoSGFloor("objective.\(name).x_t", noised, floors, reference, orders: orders, ranks: ranks)
            let target = NFKMLXTripoSGObjective.target(x0, noise: eps)
            XCTAssertEqual(maximumDifference(target, try array(reference, "objective.\(name).target")), 0)
            let v = transformer(noised, timestep: t, condition: context)
            try assertWithinTripoSGFloor("objective.\(name).v_released", v, floors, reference, orders: orders, ranks: ranks)
            let loss = NFKMLXTripoSGObjective.loss(prediction: v, target: target).item(Float.self)
            let control = NFKMLXTripoSGObjective.loss(prediction: v, target: -target).item(Float.self)
            try assertTripoSGScalarsWithinFloor("objective.\(name).loss_released", [loss], floors, reference, orders: orders, ranks: ranks)
            try assertTripoSGScalarsWithinFloor("objective.\(name).loss_control_released", [control], floors, reference, orders: orders, ranks: ranks)
            XCTAssertGreaterThan(control, loss, "the released transformer predicts x0 − eps, not eps − x0")
            cases[name] = [x0, eps, t, sigma, context]
        }

        // The control minus the loss is four times the mean of the prediction times the target, so the control
        // exceeds the loss exactly when the prediction leans toward x0 − eps.
        let fixed = try array(reference, "objective.sign.sigma").asArray(Float.self)
        var signLosses = [Float](), signControls = [Float]()
        for (index, level) in fixed.enumerated() {
            let eps = try array(reference, "objective.sign.eps\(index)")
            let (t, sigma) = NFKMLXTripoSGObjective.timesteps(levels: MLXArray([level]))
            let v = transformer(NFKMLXTripoSGObjective.noised(x0, noise: eps, sigma: sigma), timestep: t, condition: condition)
            let target = NFKMLXTripoSGObjective.target(x0, noise: eps)
            let loss = NFKMLXTripoSGObjective.loss(prediction: v, target: target).item(Float.self)
            let control = NFKMLXTripoSGObjective.loss(prediction: v, target: -target).item(Float.self)
            signLosses.append(loss)
            signControls.append(control)
            XCTAssertGreaterThan(control, loss, "σ \(level)")
        }
        try assertTripoSGScalarsWithinFloor("objective.sign.loss", signLosses, floors, reference, orders: orders, ranks: ranks)
        try assertTripoSGScalarsWithinFloor("objective.sign.loss_control", signControls, floors, reference, orders: orders, ranks: ranks)
        if let shape = reference["objective.vae.x0"] {
            let eps = try array(reference, "objective.vae.eps")
            let (t, sigma) = NFKMLXTripoSGObjective.timesteps(levels: MLXArray([Float(0.5)]))
            let noised = NFKMLXTripoSGObjective.noised(shape, noise: eps, sigma: sigma)
            let v = transformer(noised, timestep: t, condition: MLXArray.zeros(like: condition))
            try assertWithinTripoSGFloor("objective.vae.x_t", noised, floors, reference, orders: orders, ranks: ranks)
            try assertWithinTripoSGFloor("objective.vae.v", v, floors, reference, orders: orders, ranks: ranks)
            let target = NFKMLXTripoSGObjective.target(shape, noise: eps)
            let loss = NFKMLXTripoSGObjective.loss(prediction: v, target: target).item(Float.self)
            let control = NFKMLXTripoSGObjective.loss(prediction: v, target: -target).item(Float.self)
            try assertTripoSGScalarsWithinFloor("objective.vae.loss", [loss], floors, reference, orders: orders, ranks: ranks)
            try assertTripoSGScalarsWithinFloor("objective.vae.loss_control", [control], floors, reference, orders: orders, ranks: ranks)
            XCTAssertGreaterThan(control, loss, "an encoded shape")
        }

        // PEFT's LoRA at the record's seeded A and B; placing every adapter checks that the two target sets agree.
        try NFKMLXTripoSGTraining.freeze(transformer, .attentionLoRA(rank: 4, alpha: 4))
        var initial = [String: MLXArray]()
        for (name, value) in reference where name.hasPrefix("lora_init.") {
            let port = portParameter(String(name.dropFirst("lora_init.".count)))
            initial[port.key] = port.transposed ? value.transposed() : value
        }
        XCTAssertEqual(try NFKMLXLoRA.loadAdapters(initial, into: transformer), 21 * 8)
        transformer.projOut.unfreeze(keys: ["weight"])
        transformer.blocks[20].ff.net[2].unfreeze(keys: ["weight"])
        transformer.recomputesBlocksInBackward = true
        var conditional = [String: MLXArray]()
        try NFKMLXBlockedAttention.training {
            for name in ["drop", "cond"] {
                let arrays = try XCTUnwrap(cases[name])
                let (values, gradients) = valueAndGrad(model: transformer) { net, arrays in
                    [NFKMLXTripoSGObjective.loss(net, x0: arrays[0], noise: arrays[1], timesteps: arrays[2], sigmas: arrays[3],
                                                 condition: arrays[4])]
                }(transformer, arrays)
                let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
                eval([values[0]] + Array(flat.values))
                try assertTripoSGScalarsWithinFloor("objective.\(name).loss", [values[0].item(Float.self)], floors, reference, orders: orders, ranks: ranks)
                for key in reference.keys.sorted() where key.hasPrefix("grad.\(name).") {
                    let port = portParameter(String(key.dropFirst("grad.\(name).".count)))
                    let ours = try XCTUnwrap(flat[port.key], port.key)
                    try assertWithinTripoSGFloor(key, port.transposed ? ours.transposed() : ours, floors, reference, orders: orders, ranks: ranks)
                }
                if name == "cond" {
                    conditional = flat
                }
                NFKMLXGPU.clearCache()
            }
        }
        transformer.recomputesBlocksInBackward = false

        let lora = conditional.filter { $0.key.hasSuffix(".lora_a") || $0.key.hasSuffix(".lora_b") }
        let norm = sqrt(lora.values.map { square($0).sum() }.reduce(MLXArray(Float(0))) { $0 + $1 })
        try assertTripoSGScalarsWithinFloor("objective.clip.total_norm", [norm.item(Float.self)], floors, reference, orders: orders, ranks: ranks)
        let watched = reference.keys.filter { $0.hasPrefix("lora_after_step.") }
        let before = Dictionary(uniqueKeysWithValues: transformer.parameters().flattened().filter { lora[$0.0] != nil }.map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        let optimizer = NFKMLXReferenceOptimizers.adamW(learningRate: NFKMLXTripoSGTraining.referenceLearningRate,
                                                        weightDecay: NFKMLXTripoSGTraining.referenceWeightDecay)
        optimizer.update(model: transformer, gradients: NFKMLXTrainer.bounded(ModuleParameters.unflattened(lora.map { ($0.key, $0.value) }), maxNorm: 1))
        let after = Dictionary(uniqueKeysWithValues: transformer.parameters().flattened())
        XCTAssertFalse(watched.isEmpty)
        for key in watched {
            let name = String(key.dropFirst("lora_after_step.".count))
            let port = portParameter(name)
            let ours = try XCTUnwrap(after[port.key], port.key), start = try XCTUnwrap(before[port.key], port.key)
            let theirs = try array(reference, key), theirStart = try array(reference, "lora_init.\(name)")
            func layout(_ x: MLXArray) -> MLXArray { port.transposed ? x.transposed() : x }
            try assertWithinTripoSGFloor(key, layout(ours), floors, reference, orders: orders, ranks: ranks)
            let exactAfter = try NFKMLXTripoSGFloors.exact(floors, key), initial = NFKMLXTripoSGFloors.doubles(theirStart)
            assertWithinTripoSGFloor("\(key) update", layout(ours - start), recorded: theirs - theirStart,
                                     exact: zip(exactAfter, initial).map { $0 - $1 },
                                     reruns: NFKMLXTripoSGFloors.reruns(orders, key).map { ($0.0, $0.1 - theirStart) }, ranks: ranks)
        }
        ranks.assertNoFartherThanTheReference()
    }

    // Block 20's self- and cross-attention backward on the inputs torch's ran on in the objective's "cond" case,
    // held to torch's own distance from float64 on those inputs (IK_PARITY_TRIPOSG_FLOOR_ATTENTION from
    // `run_reference.py triposg_floor_attention`).
    func testTheAttentionBackwardMatchesItsFloor() throws {
        try requireMLXRuntime()
        let floors = try record("IK_PARITY_TRIPOSG_FLOOR_ATTENTION")
        for name in ["attn1", "attn2"] {
            let prefix = "attention.\(name)"
            let (q, k, v) = (try array(floors, "\(prefix).input.q"), try array(floors, "\(prefix).input.k"),
                             try array(floors, "\(prefix).input.v"))
            let upstream = try array(floors, "\(prefix).input.d_out")
            let scale = 1 / Float(q.dim(-1)).squareRoot()
            let (outputs, gradients) = vjp({ [NFKMLXBlockedAttention.attention(queries: $0[0], keys: $0[1], values: $0[2], scale: scale)] },
                                           primals: [q, k, v], cotangents: [upstream])
            eval(outputs + gradients)
            for (seam, ours) in zip(["out", "d_q", "d_k", "d_v"], outputs + gradients) {
                let label = "\(prefix).\(seam)"
                assertWithinTripoSGFloor(label, ours, recorded: try array(floors, "\(prefix).reference.\(seam)"),
                                         exact: try NFKMLXTripoSGFloors.exact(floors, label))
            }
            NFKMLXGPU.clearCache()
        }
    }

    // The release's encoder on the record's surface and queries: the moments, the clamped posterior, and the
    // sample at the record's noise, with the cross-attention run in query blocks over the 204,800 points.
    func testTheSurfaceEncoderMatchesTheRecord() throws {
        try requireMLXRuntime()
        let reference = try record("IK_PARITY_TRIPOSG_VAE")
        let encoder = try NFKMLXTripoSGTraining.surfaceEncoder(directoryURL: try envPath("IK_VAL_TRIPOSG"))
        let surface = try array(reference, "vae.surface")
        let candidates = try array(reference, "vae.idx_8192").asArray(Int64.self).map(Int.init)
        let selected = try array(reference, "vae.fps_2048").asArray(Int64.self).map { candidates[Int($0)] }
        let moments = encoder.moments(points: surface, queries: selected)
        let floors = try record("IK_PARITY_TRIPOSG_FLOOR")
        try assertWithinTripoSGFloor("quant", moments, floors, reference)
        let channels = encoder.configuration.latentChannels
        let exact = try NFKMLXTripoSGFloors.exact(floors, "quant")
        assertWithinTripoSGFloor("posterior.mean", moments[.ellipsis, 0 ..< channels], recorded: try array(reference, "posterior.mean"),
                                 exact: NFKMLXTripoSGFloors.channels(exact, width: 2 * channels, 0 ..< channels))
        assertWithinTripoSGFloor("posterior.logvar", clip(moments[.ellipsis, channels...], min: -30, max: 20),
                                 recorded: try array(reference, "posterior.logvar"),
                                 exact: NFKMLXTripoSGFloors.channels(exact, width: 2 * channels, channels ..< 2 * channels).map { min(max($0, -30), 20) })
        let noise = try array(reference, "posterior.eps")
        let sample = NFKMLXTripoSGAutoencoder.sample(moments: moments, noise: noise)
        assertWithinTripoSGFloor("posterior.sample", sample, recorded: try array(reference, "posterior.sample"),
                                 exact: NFKMLXTripoSGFloors.posteriorSample(exact, noise: NFKMLXTripoSGFloors.doubles(noise), channels: channels))
    }

    /// The process's footprint and MLX's memory, flushed to standard error, and MLX's peak reset.
    private func memory(_ stage: String, since start: Date) -> Int {
        var info = rusage_info_v4()
        _ = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) }
        }
        func gigabytes(_ bytes: Int) -> String { String(format: "%.3f", Double(bytes) / 1e9) }
        let peak = NFKMLXGPU.peakMemory
        report("MEMORY triposg \(stage): \(String(format: "%.1f", Date().timeIntervalSince(start))) s, footprint "
               + "\(gigabytes(Int(info.ri_phys_footprint))) GB, lifetime peak \(gigabytes(Int(info.ri_lifetime_max_phys_footprint))) GB, "
               + "MLX active \(gigabytes(NFKMLXGPU.activeMemory)) GB, peak \(gigabytes(peak)) GB")
        NFKMLXGPU.resetPeakMemory()
        return peak
    }

    /// A drawn example at the release's shapes: 2,048 latent tokens and DINOv2's 257 condition tokens.
    private func releasedShapeExample() -> NFKMLXTripoSGTrainingExample {
        let example = NFKMLXTripoSGTrainingExample(latent: MLXRandom.normal([1, 2048, 64], key: MLXRandom.key(1)),
                                                   condition: NFKMLXTripoSGCondition(image: MLXRandom.normal([1, 257, 1024], key: MLXRandom.key(2))))
        eval(example.latent, example.condition.image)
        return example
    }

    // One LoRA step of the default recipe (rank 16 on every attention projection, blocks recomputed, blocked
    // attention) on the released float32 transformer, 2,049 tokens a block. Then the release's geometry at 3 and 5
    // random blocks, plain and recomputed: the plain peak's growth per two blocks is what the plain backward holds
    // for them. Loads the release: run it under LMC.
    func testALoRAStepOnTheReleasedTransformerHoldsOneBlockAtATime() throws {
        try requireMLXRuntime()
        let release = try envPath("IK_VAL_TRIPOSG")
        let example = releasedShapeExample()
        NFKMLXGPU.resetPeakMemory()
        var start = Date()
        do {
            let transformer = try NFKMLXTripoSGTraining.network(directoryURL: release)
            eval(transformer)
            _ = memory("released transformer build", since: start)
            start = Date()
            let losses = try NFKMLXTripoSGTraining.fineTune(transformer, examples: [example], steps: 1, seed: 1)
            let peak = memory("released transformer LoRA step (loss \(losses[0]))", since: start)
            XCTAssertEqual(losses.count, 1)
            XCTAssertTrue(losses[0].isFinite)
            // Predicted 7.5 GB (design §9); the bar is the prediction's margin, not a measurement yet.
            XCTAssertLessThan(peak, 9 << 30)
        }
        NFKMLXGPU.clearCache()
        var peaks = [String: Int]()
        for (layers, recomputes) in [(3, false), (5, false), (3, true), (5, true)] {
            var geometry = NFKMLXTripoSGConfiguration.base
            geometry.layers = layers
            MLXRandom.seed(3)
            let transformer = try NFKMLXTripoSGTraining.network(weightsURL: nil, configuration: geometry)
            eval(transformer)
            NFKMLXGPU.resetPeakMemory()
            start = Date()
            try NFKMLXTripoSGTraining.fineTune(transformer, examples: [example], steps: 1, seed: 1, recomputesBlocksInBackward: recomputes)
            peaks["\(layers) \(recomputes)"] = memory("\(layers) blocks of the release's geometry, " + (recomputes ? "recomputed" : "plain"),
                                                      since: start)
            NFKMLXGPU.clearCache()
        }
        report("MEMORY triposg per two blocks: plain \(String(format: "%.3f", Double(peaks["5 false"]! - peaks["3 false"]!) / 1e9)) GB, "
               + "recomputed \(String(format: "%.3f", Double(peaks["5 true"]! - peaks["3 true"]!) / 1e9)) GB")
        XCTAssertLessThan(peaks["5 true"]!, peaks["5 false"]!)
    }

    // The 16 GB tier's paths: one LoRA step on the released transformer loaded at bfloat16, then on it packed to
    // 8 bits as it is read (QLoRA), each within the tier's 5.44 GB beside the memory reserve. Loads the release
    // twice: run it under LMC.
    func testHalfPrecisionAndEightBitBasesTrainWithinTheSixteenGigabyteTier() throws {
        try requireMLXRuntime()
        let release = try envPath("IK_VAL_TRIPOSG")
        let example = releasedShapeExample()
        for (precision, bits) in [(NFKMLXTripoSGPrecision.bfloat16, Int?.none), (.float32, 8)] {
            NFKMLXGPU.clearCache()
            NFKMLXGPU.resetPeakMemory()
            var start = Date()
            let transformer = try NFKMLXTripoSGTraining.network(directoryURL: release, precision: precision, quantizationBits: bits)
            eval(transformer)
            let label = bits.map { "\($0)-bit" } ?? "\(precision)"
            _ = memory("released transformer build at \(label)", since: start)
            start = Date()
            let losses = try NFKMLXTripoSGTraining.fineTune(transformer, examples: [example], steps: 1, seed: 1)
            let peak = memory("released transformer LoRA step at \(label) (loss \(losses[0]))", since: start)
            XCTAssertTrue(losses[0].isFinite, label)
            XCTAssertLessThan(peak, 5_440_000_000, label)
            let adapters = NFKMLXLoRA.adapterArrays(of: transformer)
            XCTAssertEqual(adapters.count, 2 * 8 * 21, label)
            XCTAssertTrue(adapters.values.allSatisfy { $0.dtype == .float32 }, label)
        }
    }

    // Adapters drawn on the released transformer, saved, and held by a staged pipeline through the load options:
    // the pipeline's transformer computes the adapted velocity, and at strength 0 the release's. The factory builds
    // a backend that takes NFKParameterAdapterStrengths, and a transformer that streams refuses adapters. Loads the
    // release three times, one at a time: run it under LMC.
    func testAdaptersSavedFromTheReleasedTransformerReloadThroughThePipelineAndTheFactory() throws {
        try requireMLXRuntime()
        let release = try envPath("IK_VAL_TRIPOSG")
        let adapterURL = temporaryURL("adapters.safetensors")
        defer { try? FileManager.default.removeItem(at: adapterURL) }
        let x = MLXRandom.normal([1, 2048, 64], key: MLXRandom.key(71)), t = MLXArray([Float(500)])
        let condition = MLXRandom.normal([1, 257, 1024], key: MLXRandom.key(72))
        var (plain, adapted) = (MLXArray(Float(0)), MLXArray(Float(0)))
        do {
            let transformer = try NFKMLXTripoSGTraining.network(directoryURL: release)
            plain = transformer(x, timestep: t, condition: condition)
            try NFKMLXTripoSGTraining.freeze(transformer, .attentionLoRA(rank: 4, alpha: 4))
            try drawAdapters(transformer, key: 73, scale: 0.01)
            adapted = transformer(x, timestep: t, condition: condition)
            eval(plain, adapted)
            try NFKMLXTripoSGTraining.saveAdapters(of: transformer, to: adapterURL)
        }
        NFKMLXGPU.clearCache()
        report("TripoSG released adapters move the velocity by \(maximumDifference(adapted, plain))")
        XCTAssertGreaterThan(maximumDifference(adapted, plain), 1e-3)

        let pipeline = try NFKMLXTripoSGPipeline(directoryURL: release, birefnetWeightsURL: nil,
                                                 options: NFKMLXTripoSGLoadOptions(residency: .staged, adapters: [NFKMLXTripoSGAdapter(url: adapterURL)]))
        XCTAssertEqual(pipeline.adapterStrengths, [1])
        let held = try pipeline.staging.with(pipeline.transformer) { $0(x, timestep: t, condition: condition) }
        // The held adapters and the adapted transformer compute the same operations in the same order.
        report("TripoSG released held adapters against the adapted transformer: largest difference \(maximumDifference(held, adapted))")
        XCTAssertEqual(maximumDifference(held, adapted), 0)
        let off = try NFKMLXAdapterRun.$strengths.withValue([0]) {
            try pipeline.staging.with(pipeline.transformer) { $0(x, timestep: t, condition: condition) }
        }
        report("TripoSG released held adapters at strength 0 against the release: largest difference \(maximumDifference(off, plain))")
        XCTAssertEqual(maximumDifference(off, plain), 0)

        let backend = try NFKMLXTripoSGFactory.backend(variant: .base, directoryURL: release, birefnetWeightsURL: nil, residency: .staged,
                                                       adapterURLs: [adapterURL], strengths: [0.5])
        XCTAssertTrue(backend.supportedParameterKeys?.contains(NFKParameterAdapterStrengths) == true)
        XCTAssertThrowsError(try NFKMLXTripoSGFactory.backend(variant: .base, directoryURL: release, birefnetWeightsURL: nil,
                                                              residency: .staged, adapterURLs: [adapterURL], strengths: []))
        XCTAssertThrowsError(try NFKMLXTripoSGPipeline(release: NFKMLXTripoSGRelease(directoryURL: release), birefnetWeightsURL: nil,
                                                       options: NFKMLXTripoSGLoadOptions(residency: .streamed,
                                                                                          adapters: [NFKMLXTripoSGAdapter(url: adapterURL)]),
                                                       budget: 5 << 30)) { error in
            XCTAssertTrue("\(error)".contains("adapters"), "\(error)")
        }
    }

    // The Objective-C entry end to end on the release: an image with a valid alpha and a box mesh through the
    // conditions, the encoder, and one LoRA step at rank 4, written to an adapter file the factory holds. Loads
    // DINOv2, the encoder, and the transformer in turn: run it under LMC.
    func testTheObjectiveCFineTuneWritesAdaptersTheFactoryHolds() throws {
        try requireMLXRuntime()
        let release = try envPath("IK_VAL_TRIPOSG")
        let adapterURL = temporaryURL("objc-adapters.safetensors")
        defer { try? FileManager.default.removeItem(at: adapterURL) }
        var rgba = [UInt8](repeating: 0, count: 64 * 64 * 4)
        for y in 16 ..< 48 {
            for x in 16 ..< 48 {
                rgba.replaceSubrange((4 * (64 * y + x)) ..< (4 * (64 * y + x) + 4), with: [180, 120, 60, 255])
            }
        }
        let image = try NFKMLXImageBridge.cgImage(rgba: rgba, width: 64, height: 64, options: NFKMLXImageOptions())
        var positions = [Float]()
        for corner in 0 ..< 8 {
            positions += [corner & 1 == 0 ? -0.5 : 0.5, corner & 2 == 0 ? -0.3 : 0.3, corner & 4 == 0 ? -0.4 : 0.4]
        }
        let indices: [UInt32] = [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]
        let box = try NFKMesh(positions: positions.withUnsafeBufferPointer { Data(buffer: $0) }, normals: nil, colors: nil,
                              textureCoordinates: nil, indices: indices.withUnsafeBufferPointer { Data(buffer: $0) })
        let options = NFKMLXTripoSGFineTuneOptions()
        options.steps = 1
        options.rank = 4
        options.alpha = 4
        NFKMLXGPU.resetPeakMemory()
        let start = Date()
        let losses = try NFKMLXTripoSGFineTuning.fineTune(directoryURL: release, birefnetWeightsURL: nil, meshes: [box], images: [image],
                                                          prompts: nil, options: options, adapterURL: adapterURL)
        _ = memory("Objective-C fine-tune, one step (loss \(losses.first?.floatValue ?? .nan))", since: start)
        XCTAssertEqual(losses.count, 1)
        XCTAssertTrue(losses[0].floatValue.isFinite)
        XCTAssertEqual(try MLX.loadArrays(url: adapterURL).count, 2 * 8 * 21)
        let backend = try NFKMLXTripoSGFactory.backend(variant: .base, directoryURL: release, birefnetWeightsURL: nil, residency: .staged,
                                                       adapterURLs: [adapterURL], strengths: [1])
        XCTAssertTrue(backend.supportedParameterKeys?.contains(NFKParameterAdapterStrengths) == true)
    }
}
