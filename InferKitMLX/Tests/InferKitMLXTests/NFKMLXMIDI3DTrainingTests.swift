//
//  NFKMLXMIDI3DTrainingTests.swift
//  InferKitMLXTests
//
//  MIDI-3D's customization on tiny configurations with random weights: the training batch's padding and
//  subsetting, the scene attention the objective trains through, the whole-scene condition dropout, one
//  step's descent, the recipe's freezing and refusals, and the adapters' round trip.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXMIDI3DTrainingTests: XCTestCase {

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

    /// A 32-wide transformer of 5 blocks over 6 latent tokens of 8 channels, whose blocks 1 and 2 share a scene.
    private func tinyConfiguration() -> NFKMLXTripoSGConfiguration {
        var configuration = NFKMLXTripoSGConfiguration()
        configuration.width = 32
        configuration.heads = 4
        configuration.layers = 5
        configuration.latentChannels = 8
        configuration.conditionWidth = 12
        configuration.secondConditionWidth = 16
        configuration.frequencies = 3
        configuration.autoencoderHeads = 2
        configuration.encoderWidth = 16
        configuration.encoderLayers = 1
        configuration.decoderWidth = 16
        configuration.decoderLayers = 2
        configuration.tokens = 6
        configuration.multiInstanceBlocks = [1, 2]
        return configuration
    }

    private func randomize(_ module: Module, scale: Float, seed: UInt64) {
        MLXRandom.seed(seed)
        let drawn = module.parameters().flattened().sorted { $0.0 < $1.0 }.map { key, value in
            (key, MLXRandom.uniform(low: -scale, high: scale, value.shape))
        }
        module.update(parameters: ModuleParameters.unflattened(drawn))
        eval(module)
    }

    private func scene(objects: Int, key: UInt64) -> NFKMLXMIDI3DTrainingScene {
        let keys = MLXRandom.split(key: MLXRandom.key(key), into: 3)
        return NFKMLXMIDI3DTrainingScene(latents: MLXRandom.normal([objects, 6, 8], key: keys[0]),
                                         condition: NFKMLXMIDI3DCondition(embedding: MLXRandom.normal([objects, 1, 12], key: keys[1]),
                                                                          tokens: MLXRandom.normal([objects, 5, 16], key: keys[2])))
    }

    private func network() -> NFKMLXTripoSGTransformer {
        let net = NFKMLXTripoSGTransformer(tinyConfiguration())
        randomize(net, scale: 0.2, seed: 17)
        return net
    }

    private func maximumDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    private func relative(_ a: MLXArray, _ b: MLXArray) -> Float {
        maximumDifference(a, b) / max(abs(b.asType(.float32)).max().item(Float.self), 1e-30)
    }

    private func temporaryURL(_ name: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("NFKMLXMIDI3DTrainingTests-\(UUID().uuidString)-\(name)")
    }

    // MARK: - Batches

    func testAShortSceneIsPaddedWithItsOwnObjectsWhichAttendAlone() throws {
        try requireMLXRuntime()
        let batch = NFKMLXMIDI3DTraining.batch(objects: 2, instancesPerStep: 5, key: MLXRandom.key(3))
        XCTAssertEqual(batch.indices.count, 5)
        XCTAssertEqual(Array(batch.indices.prefix(2)), [0, 1])
        XCTAssertTrue(batch.indices.dropFirst(2).allSatisfy { (0 ..< 2).contains($0) })
        XCTAssertEqual(batch.shared, 2)
    }

    func testALongSceneKeepsADistinctSubsetThatSharesTheScene() throws {
        try requireMLXRuntime()
        let batch = NFKMLXMIDI3DTraining.batch(objects: 7, instancesPerStep: 4, key: MLXRandom.key(4))
        XCTAssertEqual(batch.indices.count, 4)
        XCTAssertEqual(Set(batch.indices).count, 4)
        XCTAssertEqual(batch.shared, 4)
        let whole = NFKMLXMIDI3DTraining.batch(objects: 3, instancesPerStep: nil, key: MLXRandom.key(4))
        XCTAssertEqual(whole.indices, [0, 1, 2])
        XCTAssertEqual(whole.shared, 3)
    }

    // MARK: - Objective

    func testTheObjectiveSharesTheSceneAmongTheFirstObjectsOnly() throws {
        try requireMLXRuntime()
        let net = network()
        let arrays = NFKMLXMIDI3DTraining.draws(scene(objects: 2, key: 5), step: 0, seed: 1, instancesPerStep: 3)
        XCTAssertEqual(arrays[0].dim(0), 3)
        XCTAssertEqual(arrays[6].item(Int32.self), 2)
        let loss = NFKMLXMIDI3DTraining.loss(net, arrays: arrays)

        func manual(_ groups: [NFKMLXTripoSGInstanceGroup]) -> MLXArray {
            let conditions = NFKTripoSGConditions(first: arrays[4], second: arrays[5], instanceGroups: groups)
            let prediction = net.forward(NFKMLXTripoSGObjective.noised(arrays[0], noise: arrays[1], sigma: arrays[3]),
                                         timestep: arrays[2], conditions: conditions, observe: nil)
            return NFKMLXTripoSGObjective.loss(prediction: prediction,
                                               target: NFKMLXTripoSGObjective.target(arrays[0], noise: arrays[1]))
        }
        let expected = manual([NFKMLXTripoSGInstanceGroup(count: 2, shared: true), NFKMLXTripoSGInstanceGroup(count: 1, shared: false)])
        let allShared = manual([NFKMLXTripoSGInstanceGroup(count: 3, shared: true)])
        XCTAssertEqual(loss.item(Float.self), expected.item(Float.self), accuracy: 1e-6)
        XCTAssertNotEqual(loss.item(Float.self), allShared.item(Float.self), accuracy: 1e-6,
                          "the padded object attends alone, not to the scene")
    }

    func testEachObjectDrawsItsOwnLevelAndDroppingZeroesTheWholeScene() throws {
        try requireMLXRuntime()
        let scene = scene(objects: 3, key: 6)
        var drops = 0
        for step in 0 ..< 100 {
            let arrays = NFKMLXMIDI3DTraining.draws(scene, step: step, seed: 2, instancesPerStep: nil)
            XCTAssertEqual(Set(arrays[3].asArray(Float.self)).count, 3, "three objects, three levels")
            let zeroEmbedding = abs(arrays[4]).max().item(Float.self) == 0, zeroTokens = abs(arrays[5]).max().item(Float.self) == 0
            XCTAssertEqual(zeroEmbedding, zeroTokens, "both conditions drop together")
            if zeroEmbedding {
                drops += 1
            } else {
                XCTAssertEqual(maximumDifference(arrays[4], scene.condition.embedding), 0)
            }
        }
        XCTAssertTrue((2 ... 25).contains(drops), "about one step in ten drops: \(drops) of 100")
    }

    // MARK: - Recipe

    func testOneStepReducesTheLossOnAFixedScene() throws {
        try requireMLXRuntime()
        let net = network()
        let scene = scene(objects: 3, key: 13)
        let arrays = NFKMLXMIDI3DTraining.draws(scene, step: 0, seed: 9, instancesPerStep: nil)
        func score() -> Float { NFKMLXMIDI3DTraining.loss(net, arrays: arrays).item(Float.self) }
        let before = score()
        let losses = try NFKMLXMIDI3DTraining.fineTune(net, scenes: [scene], optimizer: NFKMLXAdam(learningRate: 1e-3), steps: 1, seed: 9)
        XCTAssertEqual(losses[0], before, accuracy: 1e-6 * before)
        XCTAssertLessThan(score(), before)
    }

    func testTheRecipeAdaptsOnlyItsTargetsAndRefusesASceneItCannotRead() throws {
        try requireMLXRuntime()
        let net = network()
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        let losses = try NFKMLXMIDI3DTraining.fineTune(net, scenes: [scene(objects: 2, key: 7)], trainable: .attentionLoRA(rank: 4, alpha: 4),
                                                       instancesPerStep: 3, optimizer: NFKMLXAdam(learningRate: 1e-3), steps: 2, seed: 3)
        XCTAssertEqual(losses.count, 2)
        XCTAssertTrue(losses.allSatisfy(\.isFinite))
        let after = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, value) in before {
            XCTAssertEqual(maximumDifference(try XCTUnwrap(after[key], key), value), 0, "\(key) is frozen")
        }
        XCTAssertEqual(NFKMLXLoRA.adapterArrays(of: net).count, 2 * 12 * 5, "four projections of three attentions a block")

        let fresh = network()
        let wrongWidth = NFKMLXMIDI3DTrainingScene(latents: MLXRandom.normal([2, 6, 8]),
                                                   condition: NFKMLXMIDI3DCondition(embedding: MLXRandom.normal([2, 1, 10]),
                                                                                    tokens: MLXRandom.normal([2, 5, 16])))
        XCTAssertThrowsError(try NFKMLXMIDI3DTraining.fineTune(fresh, scenes: [wrongWidth], steps: 1))
        let wrongCount = NFKMLXMIDI3DTrainingScene(latents: MLXRandom.normal([3, 6, 8]),
                                                   condition: NFKMLXMIDI3DCondition(embedding: MLXRandom.normal([2, 1, 12]),
                                                                                    tokens: MLXRandom.normal([2, 5, 16])))
        XCTAssertThrowsError(try NFKMLXMIDI3DTraining.fineTune(fresh, scenes: [wrongCount], steps: 1))
        XCTAssertThrowsError(try NFKMLXMIDI3DTraining.fineTune(fresh, scenes: [scene(objects: 2, key: 8)], instancesPerStep: 0, steps: 1))
        XCTAssertThrowsError(try NFKMLXMIDI3DTraining.fineTune(fresh, scenes: [], steps: 1))
    }

    func testTheObjectiveCOptionsNameTheRecipesDefaults() {
        let options = NFKMLXMIDI3DFineTuneOptions()
        XCTAssertEqual(options.trainable, .attentionLoRA(rank: 16, alpha: 16))
        XCTAssertEqual(options.instancesPerStep, 0)
        XCTAssertEqual(options.learningRate, 5e-5)
        XCTAssertEqual(options.weightDecay, 0.01)
        XCTAssertEqual(options.clipGradientNorm, 1)
        XCTAssertEqual(options.surfacePoints, 20480)
    }

    // MARK: - Adapters

    func testSavedAdaptersHeldBesideAFreshTransformerReproduceTheTrainedScene() throws {
        try requireMLXRuntime()
        let baseURL = temporaryURL("base.safetensors"), adapterURL = temporaryURL("adapters.safetensors")
        defer {
            for url in [baseURL, adapterURL] {
                try? FileManager.default.removeItem(at: url)
            }
        }
        let net = network()
        try NFKMLXWeights.save(net, to: baseURL)
        let scene = scene(objects: 2, key: 21)
        let groups = NFKMLXTripoSGInstanceGroup.scenes(objects: 2, copies: 1)
        let conditions = NFKTripoSGConditions(first: scene.condition.embedding, second: scene.condition.tokens, instanceGroups: groups)
        let x = MLXRandom.normal([2, 6, 8], key: MLXRandom.key(22)), t = MLXArray([Float(640), 300])
        let plain = net.forward(x, timestep: t, conditions: conditions, observe: nil)
        try NFKMLXMIDI3DTraining.fineTune(net, scenes: [scene], trainable: .attentionLoRA(rank: 4, alpha: 8),
                                          optimizer: NFKMLXAdam(learningRate: 1e-2), steps: 3, seed: 5)
        let adapted = net.forward(x, timestep: t, conditions: conditions, observe: nil)
        eval(plain, adapted)
        XCTAssertGreaterThan(maximumDifference(adapted, plain), 1e-4)

        try NFKMLXTripoSGTraining.saveAdapters(of: net, to: adapterURL)
        let fresh = try NFKMLXTripoSGTraining.network(weightsURL: baseURL, configuration: tinyConfiguration())
        XCTAssertEqual(try NFKMLXDiTAdapters.hold([NFKMLXTripoSGAdapter(url: adapterURL)], in: fresh), [1])
        let held = fresh.forward(x, timestep: t, conditions: conditions, observe: nil)
        XCTAssertLessThan(relative(held, adapted), 1e-5)
        let off = NFKMLXAdapterRun.$strengths.withValue([0]) { fresh.forward(x, timestep: t, conditions: conditions, observe: nil) }
        XCTAssertLessThan(relative(off, plain), 1e-6)
    }
}
