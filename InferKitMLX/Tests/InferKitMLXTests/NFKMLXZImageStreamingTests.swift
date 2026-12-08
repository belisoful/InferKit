//
//  NFKMLXZImageStreamingTests.swift
//  InferKitMLXTests
//
//  Streaming the Z-Image transformer's main layers. A random transformer is written out as a sharded
//  diffusers release, and the same release loaded with every layer held and with its main layers streamed
//  must compute the same values, element for element, with and without held adapters; the refiners stay
//  held. The generator plans the stream from the release's shard headers, beside any adapters' detours. On released weights (`IK_VAL_Z_IMAGE_TURBO`), the Turbo
//  transformer streams to its held velocity, and the generator draws through its streamed transformer.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXZImageStreamingTests: XCTestCase {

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

    /// Five main layers beside two refiner blocks of each kind.
    private let configuration = NFKMLXZImageConfiguration(
        inChannels: 4, dim: 32, layers: 5, refinerLayers: 2, heads: 2, captionFeatureDim: 24, axesDims: [4, 6, 6])

    private let shardNames = ["diffusion_pytorch_model-00001-of-00002.safetensors",
                              "diffusion_pytorch_model-00002-of-00002.safetensors"]

    private func temporaryDirectory(_ name: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }

    /// A random transformer written as a two-shard diffusers release at `dtype`, the same values at every
    /// type, with its `config.json`.
    private func release(storedAs dtype: DType, in directory: URL? = nil) throws -> URL {
        let directory = try directory ?? temporaryDirectory("zimage-stream")
        MLXRandom.seed(5)
        let net = NFKMLXZImageTransformerNet(configuration)
        let stored = net.parameters().flattened().map { key, value -> (String, MLXArray) in
            let random = key.contains("norm") ? 1 + MLXRandom.normal(value.shape) * 0.1 : MLXRandom.normal(value.shape) * 0.2
            return (key, random.asType(.bfloat16).asType(dtype))
        }.sorted { $0.0 < $1.0 }
        var weightMap = [String: String]()
        for (index, half) in [stored.prefix(stored.count / 2), stored.dropFirst(stored.count / 2)].enumerated() {
            try save(arrays: Dictionary(half.map { $0 }, uniquingKeysWith: { first, _ in first }),
                     url: directory.appendingPathComponent(shardNames[index]))
            half.forEach { weightMap[$0.0] = shardNames[index] }
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: directory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json"))
        let config: [String: Any] = [
            "all_patch_size": [2], "all_f_patch_size": [1], "in_channels": 4, "dim": 32, "n_layers": 5,
            "n_refiner_layers": 2, "n_heads": 2, "n_kv_heads": 2, "norm_eps": 1e-5, "qk_norm": true,
            "cap_feat_dim": 24, "rope_theta": 256.0, "t_scale": 1000.0, "axes_dims": [4, 6, 6]]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
        return directory
    }

    private func transformer(_ directory: URL, dtype: DType, streamed: Set<Int> = []) throws -> NFKMLXZImageTransformerNet {
        let net = NFKMLXZImageTransformerNet(configuration)
        try NFKMLXZImageRelease.loadTransformer(into: net, fromDirectory: directory, dtype: dtype, streamed: streamed)
        return net
    }

    private struct Inputs {
        let latent: MLXArray
        let captions: [MLXArray]
        let t: MLXArray
    }

    /// A latent whose 24 patch tokens pad to 32, and two captions of different padded lengths.
    private func inputs(dtype: DType) -> Inputs {
        MLXRandom.seed(11)
        let latent = MLXRandom.normal([4, 1, 8, 12]).asType(dtype)
        let captions = [MLXRandom.normal([7, 24]).asType(dtype), MLXRandom.normal([40, 24]).asType(dtype)]
        return Inputs(latent: latent, captions: captions, t: MLXArray([Float(0.6)]))
    }

    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    private func velocity(_ net: NFKMLXZImageTransformerNet, _ input: Inputs, caption: Int = 0) -> MLXArray {
        let value = net(input.latent, capFeats: input.captions[caption], t: input.t)
        eval(value)
        return value
    }

    private func assertHoldsNothing(_ net: NFKMLXZImageTransformerNet, _ label: String) throws {
        for index in try XCTUnwrap(net.layerStream, label).layers {
            XCTAssertTrue(net.layers[index].parameters().flattened().allSatisfy { $0.1.size == 0 },
                          "\(label): layer \(index) holds nothing between its turns")
        }
    }

    /// The stream's read bytes once its reads reach `expected`, and any read past it has had time to land.
    private func settledReadBytes(_ stream: NFKMLXLayerStream, expecting expected: Int) -> Int {
        let deadline = Date().addingTimeInterval(10)
        while stream.readStatistics.bytes < expected, Date() < deadline {
            usleep(5_000)
        }
        usleep(50_000)
        return stream.readStatistics.bytes
    }

    // MARK: The transformer

    func testAStreamedTransformerComputesWhatAHeldOneDoes() throws {
        try requireMLXRuntime()
        let bfloat16 = try release(storedAs: .bfloat16)
        let float32 = try release(storedAs: .float32)
        let streamedSets: [Set<Int>] = [[1, 2, 3, 4], [0, 2, 4], [4], [0, 1, 2, 3, 4]]
        for (directory, dtype, kind) in [(bfloat16, DType.bfloat16, "bfloat16 at bfloat16"),
                                         (float32, .bfloat16, "float32 at bfloat16"),
                                         (float32, .float32, "float32 at float32")] {
            let held = try transformer(directory, dtype: dtype)
            XCTAssertNil(held.layerStream, kind)
            let input = inputs(dtype: dtype)
            let expected = velocity(held, input)
            for streamed in streamedSets {
                let label = "\(kind), streaming \(streamed.sorted())"
                let net = try transformer(directory, dtype: dtype, streamed: streamed)
                XCTAssertEqual(net.layerStream?.layers, streamed.sorted(), label)
                for pass in 0 ..< 2 {
                    let actual = velocity(net, input)
                    XCTAssertEqual(actual.dtype, expected.dtype, label)
                    XCTAssertEqual(maxDifference(actual, expected), 0, "\(label), pass \(pass)")
                    try assertHoldsNothing(net, "\(label), pass \(pass)")
                }
                XCTAssertTrue(net.noiseRefiner.allSatisfy { $0.parameters().flattened().allSatisfy { $0.1.size > 0 } }
                              && net.contextRefiner.allSatisfy { $0.parameters().flattened().allSatisfy { $0.1.size > 0 } },
                              "\(label): the refiners stay held")
                try net.verifyStream()
            }
        }
    }

    func testEveryCaptionOfOnePassIsTheVelocityItsOwnPassComputes() throws {
        try requireMLXRuntime()
        let directory = try release(storedAs: .bfloat16)
        let held = try transformer(directory, dtype: .bfloat16)
        let streamed = try transformer(directory, dtype: .bfloat16, streamed: [1, 2, 3, 4])
        let input = inputs(dtype: .bfloat16)
        let alone = input.captions.indices.map { velocity(held, input, caption: $0) }
        XCTAssertGreaterThan(maxDifference(alone[0], alone[1]), 0, "the two captions differ")
        for (label, net) in [("held", held), ("streamed", streamed)] {
            let together = net.velocities(input.latent, captions: input.captions, t: input.t)
            eval(together)
            XCTAssertEqual(together.count, 2, label)
            for (caption, value) in together.enumerated() {
                XCTAssertEqual(maxDifference(value, alone[caption]), 0, "\(label) caption \(caption)")
            }
        }
    }

    func testEachPassReadsEveryStreamedLayerOnce() throws {
        try requireMLXRuntime()
        let directory = try release(storedAs: .float32)
        let net = try transformer(directory, dtype: .bfloat16, streamed: [1, 3])
        let stream = try XCTUnwrap(net.layerStream)
        let stored = try NFKMLXZImageTransformerNet.footprint(directory: directory)
        XCTAssertEqual(stream.bytesPerPass, stored.layerBytes[1] + stored.layerBytes[3],
                       "a pass reads the streamed layers as the release stores them")
        // The load reads the first streamed layer ahead, and each pass reads the next pass's first one.
        let ahead = stored.layerBytes[1]
        XCTAssertEqual(settledReadBytes(stream, expecting: ahead), ahead, "the load reads one layer ahead")
        let input = inputs(dtype: .bfloat16)
        _ = velocity(net, input)
        XCTAssertEqual(settledReadBytes(stream, expecting: stream.bytesPerPass + ahead), stream.bytesPerPass + ahead,
                       "one pass reads each streamed layer once")
        eval(net.velocities(input.latent, captions: input.captions, t: input.t))
        XCTAssertEqual(settledReadBytes(stream, expecting: 2 * stream.bytesPerPass + ahead),
                       2 * stream.bytesPerPass + ahead, "one read serves both captions")
        try net.verifyStream()
    }

    func testAFailedReadThrowsOnceAndTheNextPassReadsEveryLayer() throws {
        try requireMLXRuntime()
        let directory = try release(storedAs: .bfloat16)
        let held = try transformer(directory, dtype: .bfloat16)
        let streamed = try transformer(directory, dtype: .bfloat16, streamed: [2, 3, 4])
        let input = inputs(dtype: .bfloat16)
        let expected = velocity(held, input)

        let shards = shardNames.map { directory.appendingPathComponent($0) }
        let originals = try shards.map { try Data(contentsOf: $0) }
        // A pass primes the next one's first streamed layer, so read past it before cutting the files.
        _ = velocity(streamed, input)
        for file in shards {
            let start = try XCTUnwrap(NFKMLXSafetensors.entries(inFile: file).values.map(\.start).min())
            let handle = try FileHandle(forWritingTo: file)
            try handle.truncate(atOffset: UInt64(start))
            try handle.close()
        }
        _ = velocity(streamed, input)
        _ = velocity(streamed, input)
        XCTAssertThrowsError(try streamed.verifyStream(), "the truncated release cannot be read")
        XCTAssertNoThrow(try streamed.verifyStream(), "a failure is reported once")
        for (file, original) in zip(shards, originals) {
            try original.write(to: file)
        }
        _ = velocity(streamed, input)
        try streamed.verifyStream()
        XCTAssertEqual(maxDifference(velocity(streamed, input), expected), 0, "the next pass reads every layer again")
        try streamed.verifyStream()
    }

    func testTheFootprintCountsTheMainLayersAndTheRefinersOutsideThem() throws {
        try requireMLXRuntime()
        let bfloat16 = try release(storedAs: .bfloat16)
        let float32 = try release(storedAs: .float32)
        let stored = try NFKMLXZImageTransformerNet.footprint(directory: bfloat16)
        let converted = try NFKMLXZImageTransformerNet.footprint(directory: float32, converting: .bfloat16)
        let widened = try NFKMLXZImageTransformerNet.footprint(directory: bfloat16, converting: .float32)
        XCTAssertEqual(stored.layerBytes.count, 5, "the main layers alone")
        XCTAssertEqual(converted, stored)
        XCTAssertEqual(widened.layerBytes, stored.layerBytes.map { $0 * 2 })
        XCTAssertEqual(try NFKMLXZImageTransformerNet.footprint(directory: float32), widened)
        XCTAssertEqual(stored.bytes, try NFKMLXStageWeights.bytes(inDirectory: float32, holding: .bfloat16),
                       "the stage weighs what the held load weighed it at")
        let parameters = NFKMLXZImageTransformerNet(configuration).parameters().flattened()
        let outside = parameters.filter { !$0.0.hasPrefix("layers.") }.reduce(0) { $0 + $1.1.size * 2 }
        XCTAssertEqual(stored.unstreamableBytes, outside, "the refiners and the embedders count outside the layers")
        XCTAssertTrue(parameters.contains { $0.0.hasPrefix("noise_refiner.") }
                      && parameters.contains { $0.0.hasPrefix("context_refiner.") })
    }

    // MARK: Held adapters

    private typealias Support = NFKMLXStreamedAdapterTestSupport

    /// Two adapters over the tiny transformer the release at `directory` holds. The first, in diffusers' layout at
    /// float32, adapts main layers, a refiner, and the embedder, the one-row modulations among them. The second,
    /// in the original model's layout at bfloat16, names attention output projections `out`.
    private func adapters(beside directory: URL) throws -> [URL] {
        let net = try transformer(directory, dtype: .bfloat16)
        let paths = ["all_x_embedder.2-1", "noise_refiner.0.attention.to_k", "layers.0.attention.to_q",
                     "layers.1.adaLN_modulation.0", "layers.2.feed_forward.w2", "layers.3.feed_forward.w1",
                     "layers.4.adaLN_modulation.0", "layers.4.attention.to_v"]
        let diffusers = try Support.halves(of: net, paths: paths, seed: 29).reduce(into: [String: MLXArray]()) {
            $0["transformer.\($1.key).lora_A.weight"] = $1.value.down
            $0["transformer.\($1.key).lora_B.weight"] = $1.value.up
        }
        let outputs = ["layers.1.attention.to_out.0", "layers.3.attention.to_out.0", "context_refiner.1.attention.to_out.0"]
        let original = try Support.halves(of: net, paths: outputs, seed: 31).reduce(into: [String: MLXArray]()) {
            let layer = $1.key.replacingOccurrences(of: ".to_out.0", with: ".out")
            $0["diffusion_model.\(layer).lora_A.weight"] = $1.value.down.asType(.bfloat16)
            $0["diffusion_model.\(layer).lora_B.weight"] = $1.value.up.asType(.bfloat16)
            $0["diffusion_model.\(layer).alpha"] = MLXArray(Float(4))
        }
        let folder = try temporaryDirectory("zimage-stream-adapters")
        return [try Support.write(diffusers, named: "diffusers.safetensors", in: folder),
                try Support.write(original, named: "original.safetensors", in: folder)]
    }

    private func held(_ files: [URL], at strengths: [Float], in net: NFKMLXZImageTransformerNet) throws {
        XCTAssertEqual(try NFKMLXDiTAdapters.hold(zip(files, strengths).map { (url: $0, strength: $1) }, in: net),
                       strengths)
    }

    private let runs: [[Float]] = [[1.3, 0], [0, 0.9], [-0.5]]

    func testAStreamedTransformerHoldsAdaptersAsAHeldOneDoes() throws {
        try requireMLXRuntime()
        let bfloat16 = try release(storedAs: .bfloat16)
        let float32 = try release(storedAs: .float32)
        for (directory, dtype, kind) in [(bfloat16, DType.bfloat16, "bfloat16 at bfloat16"),
                                         (float32, .bfloat16, "float32 at bfloat16"),
                                         (float32, .float32, "float32 at float32")] {
            let files = try adapters(beside: directory)
            let input = inputs(dtype: dtype)
            let base = velocity(try transformer(directory, dtype: dtype), input)
            for strengths in [[Float(1), 0.6], [0.4, -0.8]] {
                let held = try transformer(directory, dtype: dtype)
                try self.held(files, at: strengths, in: held)
                for plan in [Set([1, 3, 4]), [0, 1, 2, 3, 4]] {
                    let label = "\(kind) at \(strengths) streaming \(plan.sorted())"
                    let streamed = try transformer(directory, dtype: dtype, streamed: plan)
                    try self.held(files, at: strengths, in: streamed)
                    Support.assertStreamedMatchesHeld(label, held: { velocity(held, input) },
                                                      streamed: { velocity(streamed, input) }, base: base, runs: runs,
                                                      adapterCount: files.count)
                    let together = streamed.velocities(input.latent, captions: input.captions, t: input.t)
                    eval(together)
                    for (caption, value) in together.enumerated() {
                        XCTAssertEqual(Support.maxDifference(value, velocity(held, input, caption: caption)), 0,
                                       "\(label) caption \(caption) of one pass")
                    }
                    try assertHoldsNothing(streamed, label)
                    Support.assertBasesHoldNothing(plan.sorted().map { streamed.layers[$0] }, label: label,
                                                   typed: ["adaLN_modulation.0": NFKLinear.self])
                    try streamed.verifyStream()
                }
            }
        }
    }

    func testAdaptersHeldBeforeTheLayersStreamComputeWhatHeldOnesDo() throws {
        try requireMLXRuntime()
        let directory = try release(storedAs: .float32)
        let files = try adapters(beside: directory)
        let strengths: [Float] = [0.8, 0.5]
        let input = inputs(dtype: .bfloat16)
        let base = velocity(try transformer(directory, dtype: .bfloat16), input)
        let held = try transformer(directory, dtype: .bfloat16)
        try self.held(files, at: strengths, in: held)
        let streamed = try transformer(directory, dtype: .bfloat16)
        try self.held(files, at: strengths, in: streamed)
        try NFKMLXZImageRelease.loadTransformer(into: streamed, fromDirectory: directory, dtype: .bfloat16,
                                                streamed: [1, 3, 4])
        XCTAssertEqual(streamed.layerStream?.layers, [1, 3, 4])
        Support.assertBasesHoldNothing([1, 3, 4].map { streamed.layers[$0] }, label: "after the vacate")
        Support.assertStreamedMatchesHeld("held before streaming", held: { velocity(held, input) },
                                          streamed: { velocity(streamed, input) }, base: base, runs: runs,
                                          adapterCount: files.count)
        try assertHoldsNothing(streamed, "held before streaming")
        Support.assertBasesHoldNothing([1, 3, 4].map { streamed.layers[$0] }, label: "held before streaming")
        try streamed.verifyStream()
    }

    // MARK: The plan

    private struct Footprints {
        let encoder: NFKMLXStageFootprint
        let transformer: NFKMLXStageFootprint
        let vaeBytes: Int
        var pipeline: NFKMLXStageFootprint {
            NFKMLXStageFootprint(bytes: transformer.bytes + vaeBytes, layerBytes: transformer.layerBytes)
        }
    }

    private func plan(_ footprints: Footprints, _ residency: NFKMLXResidency, budget: Int,
                      adapterBytes: Int = 0) throws -> (resident: Bool, streamed: Set<Int>) {
        let (plan, streamed) = try NFKMLXZImageGenerator.plan(
            textEncoder: footprints.encoder, transformer: footprints.transformer,
            heldBeside: footprints.vaeBytes + adapterBytes, residency: residency, budget: budget)
        return (plan.holdsStagesResident, streamed)
    }

    func testThePlanStreamsTheMainLayersOnlyWhereThePipelineStageDoesNotFitWhole() throws {
        try requireMLXRuntime()
        let transformer = try NFKMLXZImageTransformerNet.footprint(directory: try release(storedAs: .float32),
                                                                   converting: .bfloat16)
        let footprints = Footprints(encoder: NFKMLXStageFootprint(bytes: transformer.layerBytes[0]),
                                    transformer: transformer, vaeBytes: 4096)
        let pipeline = footprints.pipeline
        // Holds the first main layer beside everything else and the two in flight.
        let tight = NFKMLXResidencyBudget.leastBudget(holding: pipeline.streamedMinimumBytes + transformer.layerBytes[0])
        let stagedWhole = NFKMLXResidencyBudget.leastBudget(holding: pipeline.bytes)
        let roomy = NFKMLXResidencyBudget.leastBudget(holding: pipeline.bytes + footprints.encoder.bytes)

        for residency in [NFKMLXResidency.automatic, .streamed] {
            let label = "\(residency.optionValue)"
            let streamed = try plan(footprints, residency, budget: tight)
            XCTAssertEqual(streamed.streamed, [1, 2, 3, 4], "\(label): the main layers past the first stream")
            XCTAssertFalse(streamed.resident, label)
            XCTAssertEqual(try plan(footprints, residency, budget: stagedWhole).streamed, [],
                           "\(label): a stage that fits whole streams nothing")
            XCTAssertEqual(try plan(footprints, residency, budget: tight, adapterBytes: 1024).streamed, [0, 1, 2, 3, 4],
                           "\(label): held adapters' detours take the room the first main layer held in")
        }
        XCTAssertFalse(try plan(footprints, .automatic, budget: stagedWhole).resident, "automatic stages")
        XCTAssertTrue(try plan(footprints, .automatic, budget: roomy).resident, "automatic holds what fits")
        XCTAssertEqual(try plan(footprints, .automatic, budget: roomy).streamed, [])
        XCTAssertFalse(try plan(footprints, .streamed, budget: roomy).resident, "streamed stages")
        XCTAssertEqual(try plan(footprints, .streamed, budget: roomy).streamed, [])

        for residency in [NFKMLXResidency.staged, .paged] {
            let placement = try plan(footprints, residency, budget: tight, adapterBytes: 1024)
            XCTAssertEqual(placement.streamed, [], "\(residency.optionValue) keeps every layer held")
            XCTAssertFalse(placement.resident)
        }
        XCTAssertThrowsError(try plan(footprints, .resident, budget: tight), "resident refuses what does not fit")
        XCTAssertTrue(try plan(footprints, .resident, budget: roomy).resident)

        XCTAssertEqual(try plan(footprints, .automatic, budget: 0).streamed, [], "no budget stages")
        XCTAssertEqual(try plan(footprints, .streamed, budget: 0).streamed, [0, 1, 2, 3, 4],
                       "no budget streams every main layer")
    }

    /// A release of the generator's layout whose transformer is `release(storedAs:)`'s and whose other stages
    /// are weighed by their headers alone, which is all a staged or streamed factory reads.
    private func generatorRelease() throws -> URL {
        let root = try temporaryDirectory("zimage-stream-release")
        func write(_ json: [String: Any], _ path: String) throws {
            let url = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: url)
        }
        try write(["_class_name": "ZImagePipeline"], "model_index.json")
        try write(["shift": 3.0, "num_train_timesteps": 1000], "scheduler/scheduler_config.json")
        try write(["architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 24,
                   "num_hidden_layers": 3, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 12,
                   "intermediate_size": 48, "vocab_size": 16], "text_encoder/config.json")
        try save(arrays: ["model.embed_tokens.weight": MLXArray.zeros([16, 24], dtype: .bfloat16)],
                 url: root.appendingPathComponent("text_encoder/model.safetensors"))
        try write(["h": 0, "e": 1, "l": 2, "o": 3], "tokenizer/vocab.json")
        try "#version: 0.2\n".write(to: root.appendingPathComponent("tokenizer/merges.txt"), atomically: true,
                                    encoding: .utf8)
        try write(["tokenizer_class": "Qwen2Tokenizer"], "tokenizer/tokenizer_config.json")
        try write(["latent_channels": 4, "block_out_channels": [8, 16], "layers_per_block": 1, "norm_num_groups": 4,
                   "use_quant_conv": false, "use_post_quant_conv": false, "scaling_factor": 0.3611,
                   "shift_factor": 0.1159], "vae/config.json")
        try save(arrays: ["decoder.conv_out.weight": MLXArray.zeros([3, 8, 3, 3])],
                 url: root.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"))
        let transformer = root.appendingPathComponent("transformer", isDirectory: true)
        try FileManager.default.createDirectory(at: transformer, withIntermediateDirectories: true)
        _ = try release(storedAs: .float32, in: transformer)
        return root
    }

    func testTheFactoryStreamsWhatItsPlanLeavesInTheRelease() throws {
        try requireMLXRuntime()
        let root = try generatorRelease()
        let directory = { (name: String) in root.appendingPathComponent(name) }
        let transformer = try NFKMLXZImageTransformerNet.footprint(directory: directory("transformer"),
                                                                   converting: .bfloat16)
        let stored = try NFKMLXZImageTransformerNet.footprint(directory: directory("transformer"))
        let pipeline = NFKMLXStageFootprint(
            bytes: transformer.bytes + (try NFKMLXStageWeights.bytes(inDirectory: directory("vae"), precision: .checkpoint)),
            layerBytes: transformer.layerBytes)
        let tight = NFKMLXResidencyBudget.leastBudget(
            holding: pipeline.streamedMinimumBytes + transformer.layerBytes.prefix(2).reduce(0, +))

        for residency in [NFKMLXResidency.streamed, .automatic] {
            let generator = try NFKMLXZImageGenerator.generator(directoryURL: root, residency: residency, budget: tight)
            XCTAssertFalse(generator.holdsStagesResident, residency.optionValue)
            XCTAssertEqual(generator.streamedLayerCount, 3, "\(residency.optionValue): the main layers past the first two")
            XCTAssertEqual(generator.streamedBytesPerPass, stored.layerBytes.suffix(3).reduce(0, +),
                           "\(residency.optionValue): the bytes the release stores them in")
        }
        let staged = try NFKMLXZImageGenerator.generator(directoryURL: root, residency: .staged, budget: tight)
        XCTAssertEqual(staged.streamedLayerCount, 0)
        XCTAssertEqual(staged.streamedBytesPerPass, 0)
        let roomy = try NFKMLXZImageGenerator.generator(directoryURL: root, residency: .streamed,
                                                        budget: NFKMLXResidencyBudget.leastBudget(holding: pipeline.bytes))
        XCTAssertEqual(roomy.streamedLayerCount, 0, "a budget that holds the stage whole streams nothing")

        // The detours count beside the transformer: the budget that held two main layers holds one beside them.
        let files = try adapters(beside: directory("transformer"))
        let adapters = zip(files, [Float(1), 0.5]).map { (url: $0, strength: $1) }
        let adapterBytes = NFKMLXDiTAdapters.heldBytes(adapters, dtype: .bfloat16)
        XCTAssertGreaterThan(adapterBytes, 0)
        XCTAssertLessThan(adapterBytes, transformer.layerBytes[1], "the detours weigh less than a main layer")
        let adapted = try NFKMLXZImageGenerator.generator(directoryURL: root, residency: .streamed, budget: tight,
                                                          adapters: adapters)
        XCTAssertEqual(adapted.streamedLayerCount, 4, "the main layers past the first stream beside the detours")
        XCTAssertEqual(adapted.adapterStrengths, [1, 0.5])
        let missing = root.appendingPathComponent("adapter.safetensors")
        XCTAssertNoThrow(try NFKMLXZImageGenerator.generator(directoryURL: root, residency: .staged, budget: tight,
                                                             adapters: [(url: missing, strength: 1)]),
                         "a staged release holds its adapters at its first image")
    }

    // MARK: The generator

    // A guided generator over a streamed transformer draws the held one's image, throws a failed read once, and
    // draws the held image again on the next call.
    func testTheGeneratorThrowsAFailedReadAndDrawsAgainAfter() throws {
        try requireMLXRuntime()
        let directory = try release(storedAs: .float32)
        var vaeConfiguration = NFKMLXSDVAEConfiguration()
        vaeConfiguration.latentChannels = 4
        vaeConfiguration.blockChannels = [8, 16]
        vaeConfiguration.layersPerBlock = 1
        vaeConfiguration.normalizationGroups = 4
        vaeConfiguration.useQuantConv = false
        vaeConfiguration.scaleFactor = 0.3611
        vaeConfiguration.shiftFactor = 0.1159
        let text = NFKMLXLanguageConfiguration(hiddenSize: 24, layerCount: 3, headCount: 2, keyValueHeadCount: 1,
                                               headDimensions: 12, intermediateSize: 48, vocabularySize: 512)
        MLXRandom.seed(21)
        func captured(_ module: Module) -> [(String, MLXArray)] {
            let parameters = module.parameters().flattened()
            eval(parameters.map(\.1))
            return parameters
        }
        let decoderWeights = captured(NFKMLXLanguage.makeNet(text))
        let vaeWeights = captured(NFKMLXSDAutoencoder(configuration: vaeConfiguration))
        func generator(streamed: Set<Int>) throws -> NFKMLXZImageGenerator {
            let generator = NFKMLXZImageGenerator(
                resident: true, tokenizer: NFKMLXScalarTestTokenizer(vocabularySize: 512),
                loadTextEncoder: {
                    let decoder = NFKMLXLanguage.makeNet(text)
                    try NFKMLXWeights.apply(decoderWeights, to: decoder)
                    return decoder
                },
                loadPipeline: {
                    let vae = NFKMLXSDAutoencoder(configuration: vaeConfiguration)
                    try NFKMLXWeights.apply(vaeWeights, to: vae)
                    return NFKMLXZImagePipeline(transformer: try self.transformer(directory, dtype: .bfloat16, streamed: streamed),
                                                vae: vae, schedule: .zImageTurbo)
                })
            try generator.loadResident()
            generator.steps = 3
            generator.guidance = 4
            return generator
        }
        func image(_ generator: NFKMLXZImageGenerator) throws -> [Float] {
            try generator.image(forPrompt: "a red fox", negativePrompt: "blurry", width: 16, height: 16, seed: 3)
                .reshaped([-1]).asArray(Float.self)
        }
        let expected = try image(try generator(streamed: []))
        let streamed = try generator(streamed: [1, 2, 4])
        XCTAssertEqual(try image(streamed), expected, "the streamed transformer draws the held image")

        let shards = shardNames.map { directory.appendingPathComponent($0) }
        let originals = try shards.map { try Data(contentsOf: $0) }
        for file in shards {
            let start = try XCTUnwrap(NFKMLXSafetensors.entries(inFile: file).values.map(\.start).min())
            let handle = try FileHandle(forWritingTo: file)
            try handle.truncate(atOffset: UInt64(start))
            try handle.close()
        }
        XCTAssertThrowsError(try image(streamed), "the generator throws the failed read")
        for (file, original) in zip(shards, originals) {
            try original.write(to: file)
        }
        XCTAssertEqual(try image(streamed), expected, "the next image reads every layer again")
    }

    // MARK: Released weights

    private func environmentURL(_ key: String) -> URL? {
        NFKMLXValidationConfig.environment[key].map { URL(fileURLWithPath: $0) }
    }

    // The released Turbo transformer at the bfloat16 its generator loads it at, its last 20 main layers
    // streamed, against the same release held whole, on a seeded 16×24 latent and 37 caption features.
    func testTheZImageTurboTransformerStreamsToTheValuesItsHeldLoadComputes() throws {
        try requireMLXRuntime()
        guard let release = environmentURL("IK_VAL_Z_IMAGE_TURBO") else {
            throw XCTSkip("set IK_VAL_Z_IMAGE_TURBO (the Z-Image-Turbo diffusers release)")
        }
        let directory = release.appendingPathComponent("transformer")
        let configuration = try NFKMLXZImageRelease.transformerConfiguration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        MLXRandom.seed(37)
        let latent = MLXRandom.normal([configuration.inChannels, 1, 16, 24]).asType(.bfloat16)
        let captions = [(MLXRandom.normal([37, configuration.captionFeatureDim]) * 0.5).asType(.bfloat16)]
        let t = MLXArray([Float(0.5)])
        func velocity(_ streamed: Set<Int>) throws -> (value: MLXArray, read: Int) {
            try autoreleasepool {
                let net = NFKMLXZImageTransformerNet(configuration)
                try NFKMLXZImageRelease.loadTransformer(into: net, fromDirectory: directory, dtype: .bfloat16,
                                                        streamed: streamed)
                let value = net.velocities(latent, captions: captions, t: t)[0]
                eval(value)
                try net.verifyStream()
                return (value, net.layerStream?.bytesPerPass ?? 0)
            }
        }
        let started = Date()
        let held = try velocity([])
        NFKMLXGPU.clearCache()
        let streamed = try velocity(Set(10 ..< configuration.layers))
        XCTAssertEqual(held.value.dtype, .bfloat16)
        XCTAssertEqual(maxDifference(streamed.value, held.value), 0)
        print("VALIDATION z-image-turbo streamed transformer: \(configuration.layers - 10) of \(configuration.layers) "
              + "main layers streamed, \(streamed.read) bytes per pass, \(Int(Date().timeIntervalSince(started))) s")
    }

    // The Turbo generator planned against the budget that holds its first 20 main layers beside the autoencoder,
    // drawing three guided steps at 256 through the 10 it streams.
    func testTheZImageTurboGeneratorDrawsThroughItsStreamedTransformer() throws {
        try requireMLXRuntime()
        guard let release = environmentURL("IK_VAL_Z_IMAGE_TURBO") else {
            throw XCTSkip("set IK_VAL_Z_IMAGE_TURBO (the Z-Image-Turbo diffusers release)")
        }
        let transformerDirectory = release.appendingPathComponent("transformer")
        let transformer = try NFKMLXZImageTransformerNet.footprint(directory: transformerDirectory, converting: .bfloat16)
        let stored = try NFKMLXZImageTransformerNet.footprint(directory: transformerDirectory)
        let pipeline = NFKMLXStageFootprint(
            bytes: transformer.bytes + (try NFKMLXStageWeights.bytes(inDirectory: release.appendingPathComponent("vae"),
                                                                     precision: .checkpoint)),
            layerBytes: transformer.layerBytes)
        let budget = NFKMLXResidencyBudget.leastBudget(
            holding: pipeline.streamedMinimumBytes + transformer.layerBytes.prefix(20).reduce(0, +))
        let generator = try NFKMLXZImageGenerator.generator(directoryURL: release, residency: .streamed, budget: budget)
        XCTAssertFalse(generator.holdsStagesResident)
        XCTAssertEqual(generator.streamedLayerCount, 10, "the main layers past the first 20")
        XCTAssertEqual(generator.streamedBytesPerPass, stored.layerBytes.suffix(10).reduce(0, +))
        let automatic = try NFKMLXZImageGenerator.generator(directoryURL: release, residency: .automatic, budget: budget)
        XCTAssertEqual(automatic.streamedLayerCount, 10, "automatic streams the stage it cannot hold whole")
        let roomy = try NFKMLXZImageGenerator.generator(directoryURL: release, residency: .automatic,
                                                        budget: NFKMLXResidencyBudget.leastBudget(holding: pipeline.bytes))
        XCTAssertEqual(roomy.streamedLayerCount, 0, "a budget that holds the stage whole streams nothing")
        generator.steps = 3
        generator.guidance = 2
        let started = Date()
        let image = try generator.image(forPrompt: "a red fox in the snow", width: 256, height: 256, seed: 7)
        eval(image)
        XCTAssertEqual(image.shape, [256, 256, 3])
        let deviation = image.variance().sqrt().item(Float.self)
        XCTAssertTrue(deviation.isFinite)
        XCTAssertGreaterThan(deviation, 0.02, "the image is not flat")
        print("VALIDATION z-image-turbo streamed generator: \(generator.streamedLayerCount) main layers streamed, "
              + "\(generator.streamedBytesPerPass) bytes per pass, two guided passes at 256 in "
              + "\(Int(Date().timeIntervalSince(started))) s")
    }
}
