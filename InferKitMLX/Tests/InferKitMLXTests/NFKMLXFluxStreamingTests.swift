//
//  NFKMLXFluxStreamingTests.swift
//  InferKitMLXTests
//
//  Streaming the FLUX.1 transformer's blocks across its two stacks. A random transformer is written out
//  as a sharded bfloat16 diffusers release, and the same release loaded with every block held and with
//  its blocks streamed must compute the same values, element for element, with and without a
//  ControlNet's residuals. One stream index runs over the double blocks and then the single blocks. Held
//  adapters compute on a streamed block what they compute on a held one, at every strength. The planner
//  streams the blocks past those a budget holds beside any adapters' detours, and the factories report them.
//  On released weights, the streamed [schnell] transformer computes its held velocity on `run_reference.py
//  flux_real`'s inputs (`IK_VAL_FLUX_SCHNELL`, `IK_PARITY_FLUX_REAL`), and the facade draws through its
//  streamed transformer (`IK_VAL_FLUX_SCHNELL_FULL`).
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXFluxStreamingTests: XCTestCase {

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

    /// Two double blocks (stream indices 0 and 1) and three single blocks (2, 3, and 4), guidance-embedding.
    private let configuration = NFKMLXFluxConfiguration(
        inChannels: 8, outChannels: 8, numLayers: 2, numSingleLayers: 3, attentionHeadDim: 6,
        numAttentionHeads: 2, jointAttentionDim: 24, pooledProjectionDim: 10, guidanceEmbeds: true,
        axesDimsRope: [2, 2, 2])

    private func temporaryDirectory(_ name: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }

    /// A random transformer written as a two-shard bfloat16 diffusers release with its `config.json`.
    private func release() throws -> URL {
        let directory = try temporaryDirectory("flux-stream")
        try writeTransformer(to: directory)
        return directory
    }

    private func writeTransformer(to directory: URL) throws {
        MLXRandom.seed(5)
        let net = NFKMLXFluxTransformerNet(configuration)
        let stored = net.parameters().flattened().map { key, value -> (String, MLXArray) in
            let varied = key.hasSuffix("norm_q.weight") || key.hasSuffix("norm_k.weight")
                || key.hasSuffix("norm_added_q.weight") || key.hasSuffix("norm_added_k.weight")
            let random = varied ? 1 + MLXRandom.normal(value.shape) * 0.1 : MLXRandom.normal(value.shape) * 0.2
            return (key, random.asType(.bfloat16))
        }.sorted { $0.0 < $1.0 }
        var weightMap = [String: String]()
        for (index, half) in [stored.prefix(stored.count / 2), stored.dropFirst(stored.count / 2)].enumerated() {
            let name = "diffusion_pytorch_model-0000\(index + 1)-of-00002.safetensors"
            try save(arrays: Dictionary(half.map { $0 }, uniquingKeysWith: { first, _ in first }),
                     url: directory.appendingPathComponent(name))
            half.forEach { weightMap[$0.0] = name }
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: directory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json"))
        let config: [String: Any] = [
            "_class_name": "FluxTransformer2DModel", "in_channels": configuration.inChannels,
            "out_channels": configuration.outChannels, "num_layers": configuration.numLayers,
            "num_single_layers": configuration.numSingleLayers, "attention_head_dim": configuration.attentionHeadDim,
            "num_attention_heads": configuration.numAttentionHeads,
            "joint_attention_dim": configuration.jointAttentionDim,
            "pooled_projection_dim": configuration.pooledProjectionDim, "guidance_embeds": configuration.guidanceEmbeds,
            "axes_dims_rope": configuration.axesDimsRope,
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
    }

    private func transformer(_ directory: URL, precision: NFKMLXWeightPrecision,
                             streamed: Set<Int> = []) throws -> NFKMLXFluxTransformerNet {
        let net = NFKMLXFluxTransformerNet(configuration)
        try NFKMLXFluxTransformerNet.loadWeights(into: net, from: directory, precision: precision, streamed: streamed)
        return net
    }

    private struct Inputs {
        let hidden: MLXArray
        let encoder: MLXArray
        let pooled: MLXArray
        let timestep: MLXArray
        let guidance: MLXArray
        let imageIds: MLXArray
        let doubleResiduals: [MLXArray]
        let singleResiduals: [MLXArray]
    }

    private func inputs(dtype: DType) -> Inputs {
        MLXRandom.seed(13)
        let sequence = 6, inner = configuration.innerDim
        return Inputs(hidden: MLXRandom.normal([1, sequence, 8]).asType(dtype),
                      encoder: MLXRandom.normal([1, 5, 24]).asType(dtype),
                      pooled: MLXRandom.normal([1, 10]).asType(dtype), timestep: MLXArray([Float(0.6)]),
                      guidance: MLXArray([Float(3.5)]), imageIds: NFKMLXFluxTransformerNet.imageIds(height: 2, width: 3),
                      doubleResiduals: [MLXRandom.normal([1, sequence, inner]).asType(dtype)],
                      singleResiduals: (0 ..< 2).map { _ in MLXRandom.normal([1, sequence, inner]).asType(dtype) })
    }

    private func velocity(_ net: NFKMLXFluxTransformerNet, _ input: Inputs, residuals: Bool = false) -> MLXArray {
        let value = net(input.hidden, encoderHidden: input.encoder, pooled: input.pooled, timestep: input.timestep,
                        guidance: input.guidance, imageIds: input.imageIds,
                        controlnetBlockSamples: residuals ? input.doubleResiduals : nil,
                        controlnetSingleBlockSamples: residuals ? input.singleResiduals : nil)
        eval(value)
        return value
    }

    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    private func assertHoldsNothing(_ net: NFKMLXFluxTransformerNet, _ label: String) throws {
        let blocks = net.streamableBlocks
        for index in try XCTUnwrap(net.layerStream, label).layers {
            XCTAssertTrue(blocks[index].parameters().flattened().allSatisfy { $0.1.size == 0 },
                          "\(label): block \(index) holds nothing between its turns")
        }
    }

    // MARK: Stream index

    func testOneStreamIndexRunsOverTheDoubleBlocksThenTheSingleBlocks() {
        let double = NFKMLXFluxTransformerNet.block(ofKey: "transformer_blocks.1.ff.net.2.weight", doubleBlocks: 19)
        XCTAssertEqual(double?.layer, 1)
        XCTAssertEqual(double?.name, "ff.net.2.weight")
        let single = NFKMLXFluxTransformerNet.block(ofKey: "single_transformer_blocks.0.attn.to_q.weight", doubleBlocks: 19)
        XCTAssertEqual(single?.layer, 19)
        XCTAssertEqual(single?.name, "attn.to_q.weight")
        XCTAssertEqual(NFKMLXFluxTransformerNet.block(ofKey: "single_transformer_blocks.37.proj_out.bias",
                                                      doubleBlocks: 19)?.layer, 56)
        XCTAssertNil(NFKMLXFluxTransformerNet.block(ofKey: "x_embedder.weight", doubleBlocks: 19))
        XCTAssertNil(NFKMLXFluxTransformerNet.block(ofKey: "norm_out.linear.weight", doubleBlocks: 19))
        XCTAssertEqual(NFKMLXFluxTransformerNet.keyPrefix(ofLayer: 18, doubleBlocks: 19), "transformer_blocks.18.")
        XCTAssertEqual(NFKMLXFluxTransformerNet.keyPrefix(ofLayer: 19, doubleBlocks: 19), "single_transformer_blocks.0.")
    }

    func testTheFootprintCountsBothStacksInStreamOrder() throws {
        try requireMLXRuntime()
        let directory = try release()
        let stored = try NFKMLXFluxTransformerNet.footprint(directory: directory, configuration: configuration,
                                                            precision: .checkpoint)
        let widened = try NFKMLXFluxTransformerNet.footprint(directory: directory, configuration: configuration,
                                                             precision: .float32)
        XCTAssertEqual(stored.layerBytes.count, 5)
        XCTAssertEqual(stored.layerBytes[0], stored.layerBytes[1], "the double blocks weigh the same")
        XCTAssertEqual(Set(stored.layerBytes[2...]).count, 1, "the single blocks weigh the same")
        XCTAssertGreaterThan(stored.layerBytes[0], stored.layerBytes[2], "a double block outweighs a single block")
        XCTAssertEqual(widened.layerBytes, stored.layerBytes.map { $0 * 2 })
        XCTAssertEqual(widened.bytes, stored.bytes * 2)
        XCTAssertEqual(stored.bytes, try NFKMLXStageWeights.bytes(inDirectory: directory, holding: .bfloat16))
    }

    // MARK: Streamed values

    func testAStreamedTransformerComputesWhatAHeldOneDoesAcrossBothStacks() throws {
        try requireMLXRuntime()
        let directory = try release()
        // Doubles only, singles only, the pair across the boundary, and every block but the first.
        let plans: [Set<Int>] = [[0, 1], [2, 3, 4], [1, 2], [1, 2, 3, 4]]
        for precision in [NFKMLXWeightPrecision.float32, .checkpoint] {
            let held = try transformer(directory, precision: precision)
            XCTAssertNil(held.layerStream)
            let input = inputs(dtype: precision == .float32 ? .float32 : .bfloat16)
            let expected = velocity(held, input)
            let expectedControlled = velocity(held, input, residuals: true)
            XCTAssertGreaterThan(maxDifference(expected, expectedControlled), 0, "the residuals move the velocity")
            for plan in plans {
                let label = "\(precision) streaming \(plan.sorted())"
                let streamed = try transformer(directory, precision: precision, streamed: plan)
                XCTAssertEqual(streamed.layerStream?.layers, plan.sorted(), label)
                for pass in 0 ..< 2 {
                    XCTAssertEqual(maxDifference(velocity(streamed, input), expected), 0, "\(label) pass \(pass)")
                    XCTAssertEqual(maxDifference(velocity(streamed, input, residuals: true), expectedControlled), 0,
                                   "\(label) pass \(pass) with a ControlNet's residuals")
                    try assertHoldsNothing(streamed, "\(label) pass \(pass)")
                }
                try streamed.verifyStream()
            }
        }
    }

    func testAStreamedPassReadsEachStreamedBlockOnce() throws {
        try requireMLXRuntime()
        let directory = try release()
        let streamed = try transformer(directory, precision: .checkpoint, streamed: [1, 2, 3])
        let stream = try XCTUnwrap(streamed.layerStream)
        let footprint = try NFKMLXFluxTransformerNet.footprint(directory: directory, configuration: configuration,
                                                               precision: .checkpoint)
        XCTAssertEqual(stream.bytesPerPass, footprint.layerBytes[1] + footprint.layerBytes[2] + footprint.layerBytes[3])
        let input = inputs(dtype: .bfloat16)
        _ = velocity(streamed, input)
        let before = stream.readStatistics.bytes
        _ = velocity(streamed, input)
        XCTAssertEqual(stream.readStatistics.bytes - before, stream.bytesPerPass)
        try streamed.verifyStream()
    }

    func testAFailedReadThrowsOnceAndTheNextPassReadsEveryBlock() throws {
        try requireMLXRuntime()
        let directory = try release()
        let held = try transformer(directory, precision: .float32)
        let streamed = try transformer(directory, precision: .float32, streamed: [1, 2, 3, 4])
        let input = inputs(dtype: .float32)
        let expected = velocity(held, input)

        let shards = ["diffusion_pytorch_model-00001-of-00002.safetensors", "diffusion_pytorch_model-00002-of-00002.safetensors"]
            .map { directory.appendingPathComponent($0) }
        let originals = try shards.map { try Data(contentsOf: $0) }
        // A pass primes the next one's first streamed block, so read past it before cutting the files.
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
        XCTAssertEqual(maxDifference(velocity(streamed, input), expected), 0, "the next pass reads every block again")
        try streamed.verifyStream()
    }

    // MARK: Held adapters

    private typealias Support = NFKMLXStreamedAdapterTestSupport

    /// Two adapters over the tiny transformer the release at `directory` holds. The first, in diffusers' layout at float32, adapts layers of both
    /// stacks and outside them, the double and single blocks' one-row modulations among them. The second, in
    /// kohya's layout at bfloat16, adapts the original model's fused layers of a double and a single block.
    private func adapters(beside directory: URL) throws -> [URL] {
        let net = try transformer(directory, precision: .checkpoint)
        let paths = ["x_embedder", "context_embedder", "transformer_blocks.0.attn.to_q",
                     "transformer_blocks.1.norm1.linear", "transformer_blocks.1.ff.net.2",
                     "transformer_blocks.1.attn.to_add_out", "single_transformer_blocks.0.proj_out",
                     "single_transformer_blocks.2.norm.linear", "proj_out"]
        let diffusers = try Support.halves(of: net, paths: paths, seed: 29).reduce(into: [String: MLXArray]()) {
            $0["transformer.\($1.key).lora_A.weight"] = $1.value.down
            $0["transformer.\($1.key).lora_B.weight"] = $1.value.up
        }
        let layers = Dictionary(net.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        func outputs(_ path: String) throws -> Int { try XCTUnwrap(layers[path] as? Linear, path).weight.dim(0) }
        let inner = configuration.innerDim
        let linear1 = try 3 * outputs("single_transformer_blocks.1.attn.to_q")
            + outputs("single_transformer_blocks.1.proj_mlp")
        MLXRandom.seed(31)
        let kohya: [String: MLXArray] = [
            "lora_unet_double_blocks_1_img_attn_qkv.lora_down.weight": MLXRandom.normal([4, inner]) * 0.3,
            "lora_unet_double_blocks_1_img_attn_qkv.lora_up.weight": MLXRandom.normal([3 * inner, 4]) * 0.3,
            "lora_unet_double_blocks_1_img_attn_qkv.alpha": MLXArray(Float(2)),
            "lora_unet_single_blocks_1_linear1.lora_down.weight": MLXRandom.normal([4, inner]) * 0.3,
            "lora_unet_single_blocks_1_linear1.lora_up.weight": MLXRandom.normal([linear1, 4]) * 0.3,
            "lora_unet_single_blocks_1_linear1.alpha": MLXArray(Float(8)),
        ].mapValues { $0.asType(.bfloat16) }
        let folder = try temporaryDirectory("flux-stream-adapters")
        return [try Support.write(diffusers, named: "diffusers.safetensors", in: folder),
                try Support.write(kohya, named: "kohya.safetensors", in: folder)]
    }

    private func held(_ files: [URL], at strengths: [Float], in net: NFKMLXFluxTransformerNet) throws {
        XCTAssertEqual(try NFKMLXFluxAdapters.hold(zip(files, strengths).map { (url: $0, strength: $1) }, in: net),
                       strengths)
    }

    private let runs: [[Float]] = [[1.3, 0], [0, 0.9], [-0.5]]

    func testAStreamedTransformerHoldsAdaptersAsAHeldOneDoes() throws {
        try requireMLXRuntime()
        let directory = try release()
        let files = try adapters(beside: directory)
        for precision in [NFKMLXWeightPrecision.checkpoint, .float32] {
            let input = inputs(dtype: precision == .float32 ? .float32 : .bfloat16)
            let unadapted = try transformer(directory, precision: precision)
            let base = velocity(unadapted, input, residuals: true)
            for strengths in [[Float(1), 0.6], [0.4, -0.8]] {
                let held = try transformer(directory, precision: precision)
                try self.held(files, at: strengths, in: held)
                for plan in [Set([1, 3, 4]), [0, 1, 2, 3, 4]] {
                    let label = "\(precision) at \(strengths) streaming \(plan.sorted())"
                    let streamed = try transformer(directory, precision: precision, streamed: plan)
                    try self.held(files, at: strengths, in: streamed)
                    Support.assertStreamedMatchesHeld(label, held: { velocity(held, input, residuals: true) },
                                                      streamed: { velocity(streamed, input, residuals: true) },
                                                      base: base, runs: runs, adapterCount: files.count)
                    XCTAssertEqual(Support.maxDifference(velocity(streamed, input), velocity(held, input)), 0,
                                   "\(label) without a ControlNet's residuals")
                    try assertHoldsNothing(streamed, label)
                    Support.assertBasesHoldNothing(plan.sorted().map { streamed.streamableBlocks[$0] }, label: label,
                                                   typed: ["norm1.linear": NFKLinear.self, "norm.linear": NFKLinear.self])
                    try streamed.verifyStream()
                }
            }
        }
    }

    func testAdaptersHeldBeforeTheBlocksStreamComputeWhatHeldOnesDo() throws {
        try requireMLXRuntime()
        let directory = try release()
        let files = try adapters(beside: directory)
        let strengths: [Float] = [0.8, 0.5]
        let input = inputs(dtype: .bfloat16)
        let base = velocity(try transformer(directory, precision: .checkpoint), input)
        let held = try transformer(directory, precision: .checkpoint)
        try self.held(files, at: strengths, in: held)
        let streamed = try transformer(directory, precision: .checkpoint)
        try self.held(files, at: strengths, in: streamed)
        try NFKMLXFluxTransformerNet.loadWeights(into: streamed, from: directory, precision: .checkpoint,
                                                 streamed: [1, 2, 4])
        XCTAssertEqual(streamed.layerStream?.layers, [1, 2, 4])
        Support.assertBasesHoldNothing([1, 2, 4].map { streamed.streamableBlocks[$0] }, label: "after the vacate")
        Support.assertStreamedMatchesHeld("held before streaming", held: { velocity(held, input) },
                                          streamed: { velocity(streamed, input) }, base: base, runs: runs,
                                          adapterCount: files.count)
        try assertHoldsNothing(streamed, "held before streaming")
        Support.assertBasesHoldNothing([1, 2, 4].map { streamed.streamableBlocks[$0] }, label: "held before streaming")
        try streamed.verifyStream()
    }

    // MARK: Planning

    /// A FLUX.1 release directory the planners read: the tiny transformer, and small stand-ins for the
    /// autoencoder and the two text encoders, whose sizes are all a plan reads of them. With `t5`, the
    /// second text encoder is a T5 of that geometry, its tensors named as the release names them.
    private func releaseDirectory(t5: NFKMLXT5Configuration? = nil) throws -> URL {
        let directory = try temporaryDirectory("flux-stream-release")
        for component in ["transformer", "vae", "text_encoder", "text_encoder_2"] {
            try FileManager.default.createDirectory(at: directory.appendingPathComponent(component),
                                                    withIntermediateDirectories: true)
        }
        try writeTransformer(to: directory.appendingPathComponent("transformer"))
        let standIn = ["weight": MLXArray.zeros([4, 4])]
        try save(arrays: standIn, url: directory.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"))
        try save(arrays: standIn, url: directory.appendingPathComponent("text_encoder/model.safetensors"))
        if let t5 {
            let arrays = NFKMLXT5Encoder.makeNet(t5).parameters().flattened().map { ($0.0, MLXArray.zeros($0.1.shape, dtype: .bfloat16)) }
            try save(arrays: Dictionary(arrays, uniquingKeysWith: { first, _ in first }),
                     url: directory.appendingPathComponent("text_encoder_2/model.safetensors"))
        } else {
            try save(arrays: standIn, url: directory.appendingPathComponent("text_encoder_2/model.safetensors"))
        }
        return directory
    }

    /// A T5 whose stages outweigh the tiny transformer's, so a budget can stream either stage.
    /// A T5 near the tiny transformer's size, so a budget can stream both stages.
    private let t5 = NFKMLXT5Configuration(dModel: 16, layers: 6, heads: 2, keyDim: 8, ffDim: 32, vocabularySize: 32,
                                           relativeBuckets: 8, relativeMaxDistance: 16)
    /// A T5 whose streamed minimum outweighs the tiny transformer, so a budget can stream T5 and hold the transformer.
    private let largeT5 = NFKMLXT5Configuration(dModel: 16, layers: 6, heads: 2, keyDim: 8, ffDim: 256, vocabularySize: 32,
                                                relativeBuckets: 8, relativeMaxDistance: 16)

    /// The text-encoder stage the planner weighs for `directory`, T5's weights at `dtype`.
    private func encoderFootprint(_ directory: URL, dtype: DType) throws -> (stage: NFKMLXStageFootprint, t5: NFKMLXStageFootprint) {
        let t5 = try NFKMLXT5Encoder.footprint(directory: directory.appendingPathComponent("text_encoder_2"), dtype: dtype)
        let clip = NFKMLXFlux.fileBytes(directory.appendingPathComponent("text_encoder/model.safetensors"))
        return (NFKMLXStageFootprint(bytes: clip + t5.bytes, layerBytes: t5.layerBytes), t5)
    }

    /// The pipeline stage the planner weighs for `directory`, with `beside` bytes held beside the transformer.
    private func pipelineFootprint(_ directory: URL, beside: Int) throws -> NFKMLXStageFootprint {
        let transformerDirectory = directory.appendingPathComponent("transformer")
        let transformer = try NFKMLXFluxTransformerNet.footprint(directory: transformerDirectory, configuration: configuration,
                                                                 precision: .checkpoint)
        return NFKMLXStageFootprint(bytes: try NFKMLXReleaseWeights.weightBytes(inDirectory: transformerDirectory) + beside,
                                    layerBytes: transformer.layerBytes)
    }

    func testThePlanStreamsTheBlocksPastThoseTheBudgetHolds() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory()
        let vaeBytes = NFKMLXFlux.fileBytes(directory.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"))
        let pipeline = try pipelineFootprint(directory, beside: vaeBytes)
        // The budget that holds the first double block beside the autoencoder: every later block streams,
        // the second double block and the three single blocks.
        let tight = NFKMLXResidencyBudget.leastBudget(holding: pipeline.streamedMinimumBytes + pipeline.layerBytes[0])
        func plan(_ residency: NFKMLXResidency, _ budget: Int) throws -> Set<Int> {
            try NFKMLXFlux.plan(directoryURL: directory, configuration: configuration, heldBesideTransformer: vaeBytes,
                                residency: residency, budget: budget).streamed
        }
        XCTAssertEqual(try plan(.streamed, tight), [1, 2, 3, 4])
        XCTAssertEqual(try plan(.automatic, tight), [1, 2, 3, 4], "automatic streams the stage it cannot hold whole")
        XCTAssertEqual(try plan(.staged, tight), [], "a staged load holds the transformer whole")
        XCTAssertEqual(try plan(.paged, tight), [], "a paged load of a model without experts stages")
        XCTAssertThrowsError(try plan(.resident, tight), "a resident load is refused where it is known not to fit")
        let roomy = NFKMLXResidencyBudget.leastBudget(holding: pipeline.bytes)
        XCTAssertEqual(try plan(.automatic, roomy), [], "a budget that holds the stage whole streams nothing")
        let placement = try NFKMLXFlux.plan(directoryURL: directory, configuration: configuration,
                                            heldBesideTransformer: vaeBytes, residency: .streamed, budget: tight)
        XCTAssertEqual(placement.streamedBytesPerPass, pipeline.layerBytes[1...].reduce(0, +))
        XCTAssertFalse(placement.plan.holdsStagesResident)
    }

    func testTheFactoriesReportTheirStreamedBlocksAndCountHeldAdaptersBesideThem() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory()
        let vaeBytes = NFKMLXFlux.fileBytes(directory.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"))
        let pipeline = try pipelineFootprint(directory, beside: vaeBytes)
        let tight = NFKMLXResidencyBudget.leastBudget(holding: pipeline.streamedMinimumBytes + pipeline.layerBytes[0])
        let flux = try NFKMLXFlux.flux(directoryURL: directory, schedule: .fluxSchnell, residency: .streamed, adapters: [],
                                       budget: tight)
        XCTAssertFalse(flux.holdsStagesResident)
        XCTAssertEqual(flux.streamedLayerCount, 4)
        XCTAssertEqual(flux.streamedBytesPerPass, pipeline.layerBytes[1...].reduce(0, +))
        let staged = try NFKMLXFlux.flux(directoryURL: directory, schedule: .fluxSchnell, residency: .staged, adapters: [],
                                         budget: tight)
        XCTAssertEqual(staged.streamedLayerCount, 0)
        XCTAssertEqual(staged.streamedBytesPerPass, 0)
        // The detours count beside the transformer: the budget that held the first block holds it no longer.
        let files = try adapters(beside: directory.appendingPathComponent("transformer"))
        let adapters = zip(files, [Float(1), 0.5]).map { (url: $0, strength: $1) }
        let adapterBytes = NFKMLXDiTAdapters.heldBytes(adapters, dtype: .bfloat16)
        XCTAssertGreaterThan(adapterBytes, 0)
        XCTAssertLessThan(adapterBytes, pipeline.layerBytes[0], "the detours weigh less than a block")
        let adapted = try NFKMLXFlux.flux(directoryURL: directory, schedule: .fluxSchnell, residency: .streamed,
                                          adapters: adapters, budget: tight)
        XCTAssertEqual(adapted.streamedLayerCount, 5, "every block streams beside the detours")
        XCTAssertEqual(adapted.adapterStrengths, [1, 0.5])
        let roomier = NFKMLXResidencyBudget.leastBudget(
            holding: pipeline.streamedMinimumBytes + pipeline.layerBytes[0] + adapterBytes)
        XCTAssertEqual(try NFKMLXFlux.flux(directoryURL: directory, schedule: .fluxSchnell, residency: .streamed,
                                           adapters: adapters, budget: roomier).streamedLayerCount, 4)

        // The ControlNet is held beside the base transformer, whose blocks stream as the base's do.
        let controlNet = try temporaryDirectory("flux-stream-controlnet")
        try JSONSerialization.data(withJSONObject: ["_class_name": "FluxControlNetModel"])
            .write(to: controlNet.appendingPathComponent("config.json"))
        try save(arrays: ["weight": MLXArray.zeros([8, 8])],
                 url: controlNet.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        let controlBytes = try NFKMLXReleaseWeights.weightBytes(inDirectory: controlNet)
        let controlled = try pipelineFootprint(directory, beside: vaeBytes + controlBytes)
        let controlledBudget = NFKMLXResidencyBudget.leastBudget(
            holding: controlled.streamedMinimumBytes + controlled.layerBytes[0])
        let generator = try NFKMLXFluxControlNetGenerator.generator(
            directoryURL: directory, controlNetDirectoryURL: controlNet, residency: .automatic, budget: controlledBudget)
        XCTAssertFalse(generator.holdsStagesResident)
        XCTAssertEqual(generator.streamedLayerCount, 4)
        XCTAssertEqual(generator.streamedBytesPerPass, controlled.layerBytes[1...].reduce(0, +))
    }

    func testThePlanStreamsT5XXLsBlocksWhereTheTextEncodersDoNotFitAndHoldsThemWhereTheyDo() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory(t5: largeT5)
        let vaeBytes = NFKMLXFlux.fileBytes(directory.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"))
        let (encoders, t5Footprint) = try encoderFootprint(directory, dtype: .float32)
        let pipeline = try pipelineFootprint(directory, beside: vaeBytes)
        XCTAssertEqual(encoders.layerBytes.count, largeT5.layers - 1, "T5's blocks after block 0")
        XCTAssertEqual(t5Footprint.layerBytes, encoders.layerBytes)
        func placement(_ residency: NFKMLXResidency, _ budget: Int, _ dtype: DType = .float32) throws -> NFKMLXFluxPlacement {
            try NFKMLXFlux.plan(directoryURL: directory, configuration: configuration, heldBesideTransformer: vaeBytes,
                                residency: residency, budget: budget, textEncoderType: dtype)
        }
        // The budget that holds block 1 beside CLIP-L, block 0, the embedding, and the two blocks in flight.
        let tight = NFKMLXResidencyBudget.leastBudget(holding: encoders.streamedMinimumBytes + encoders.layerBytes[0])
        XCTAssertLessThan(pipeline.bytes + NFKMLXResidencyBudget.reserve(forBudget: tight), tight,
                          "the transformer stage fits the tight budget whole")
        for residency in [NFKMLXResidency.streamed, .automatic] {
            let streamed = try placement(residency, tight)
            XCTAssertEqual(streamed.streamedTextEncoderBlocks, [2, 3, 4, 5], "\(residency) streams the blocks past block 1")
            XCTAssertEqual(streamed.streamedTextEncoderBytesPerPass, encoders.layerBytes[1...].reduce(0, +))
            XCTAssertEqual(streamed.streamed, [], "\(residency) holds the transformer, which fits whole")
            XCTAssertFalse(streamed.plan.holdsStagesResident)
        }
        XCTAssertEqual(try placement(.staged, tight).streamedTextEncoderBlocks, [], "a staged load holds T5 whole")
        XCTAssertEqual(try placement(.paged, tight).streamedTextEncoderBlocks, [])
        XCTAssertThrowsError(try placement(.resident, tight))
        let roomy = NFKMLXResidencyBudget.leastBudget(holding: encoders.bytes)
        XCTAssertEqual(try placement(.automatic, roomy).streamedTextEncoderBlocks, [], "a budget that holds the stage whole")
        XCTAssertEqual(try placement(.streamed, roomy).streamedTextEncoderBlocks, [])
        XCTAssertEqual(try placement(.automatic, roomy).streamedTextEncoderBytesPerPass, 0)

        // At bfloat16 the encoders fit where float32 streams them.
        let (half, _) = try encoderFootprint(directory, dtype: .bfloat16)
        XCTAssertEqual(half.layerBytes, encoders.layerBytes.map { $0 / 2 })
        XCTAssertLessThanOrEqual(half.bytes + NFKMLXResidencyBudget.reserve(forBudget: tight), tight)
        XCTAssertEqual(try placement(.automatic, tight, .bfloat16).streamedTextEncoderBlocks, [])
    }

    // The two stages load in turn, so each stage's stream holds what the budget leaves beside that stage alone,
    // and a plan that streams both streams each as a plan of that stage alone would.
    func testEachStageStreamsAgainstTheBudgetBesideItAlone() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory(t5: t5)
        let vaeBytes = NFKMLXFlux.fileBytes(directory.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"))
        let (encoders, _) = try encoderFootprint(directory, dtype: .float32)
        let pipeline = try pipelineFootprint(directory, beside: vaeBytes)
        let weights = max(encoders.streamedMinimumBytes, pipeline.streamedMinimumBytes)
        XCTAssertLessThan(weights, min(encoders.bytes, pipeline.bytes), "neither stage fits whole")
        let budget = NFKMLXResidencyBudget.leastBudget(holding: weights)
        let placement = try NFKMLXFlux.plan(directoryURL: directory, configuration: configuration,
                                            heldBesideTransformer: vaeBytes, residency: .automatic, budget: budget)
        XCTAssertFalse(placement.plan.holdsStagesResident)
        XCTAssertFalse(placement.streamedTextEncoderBlocks.isEmpty)
        XCTAssertFalse(placement.streamed.isEmpty)
        let alone = try NFKMLXResidencyBudget.plan([encoders], residency: .automatic, budget: budget)
        XCTAssertEqual(placement.streamedTextEncoderBlocks, NFKMLXT5Encoder.streamedBlocks(alone, stage: 0, footprint: encoders))
        let transformerAlone = try NFKMLXResidencyBudget.plan([pipeline], residency: .automatic, budget: budget)
        XCTAssertEqual(placement.streamed,
                       Set(transformerAlone.heldLayers(0, of: pipeline).upperBound ..< pipeline.layerBytes.count))
    }

    func testTheFactoriesReportTheirStreamedT5BlocksAndTheirTextEncoderPrecision() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory(t5: largeT5)
        let (encoders, _) = try encoderFootprint(directory, dtype: .float32)
        let tight = NFKMLXResidencyBudget.leastBudget(holding: encoders.streamedMinimumBytes + encoders.layerBytes[0])
        let flux = try NFKMLXFlux.flux(directoryURL: directory, schedule: .fluxSchnell, residency: .automatic, adapters: [],
                                       budget: tight)
        XCTAssertFalse(flux.holdsStagesResident)
        XCTAssertTrue(flux.encodesInFloat32)
        XCTAssertEqual(flux.streamedTextEncoderLayerCount, 4)
        XCTAssertEqual(flux.streamedTextEncoderBytesPerPass, encoders.layerBytes[1...].reduce(0, +))
        XCTAssertEqual(flux.streamedLayerCount, 0)
        let half = try NFKMLXFlux.flux(directoryURL: directory, schedule: .fluxSchnell, residency: .automatic, adapters: [],
                                       textEncoderType: .bfloat16, budget: tight)
        XCTAssertFalse(half.encodesInFloat32)
        XCTAssertEqual(half.streamedTextEncoderLayerCount, 0, "bfloat16 holds the encoders the budget streams at float32")

        let controlNet = try temporaryDirectory("flux-stream-t5-controlnet")
        try JSONSerialization.data(withJSONObject: ["_class_name": "FluxControlNetModel"])
            .write(to: controlNet.appendingPathComponent("config.json"))
        try save(arrays: ["weight": MLXArray.zeros([8, 8])],
                 url: controlNet.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        let generator = try NFKMLXFluxControlNetGenerator.generator(
            directoryURL: directory, controlNetDirectoryURL: controlNet, residency: .automatic, budget: tight)
        XCTAssertTrue(generator.encodesInFloat32)
        XCTAssertEqual(generator.streamedTextEncoderLayerCount, 4)
        XCTAssertEqual(generator.streamedTextEncoderBytesPerPass, flux.streamedTextEncoderBytesPerPass)
    }

    // MARK: Released weights

    private func environmentURL(_ key: String) -> URL? {
        NFKMLXValidationConfig.environment[key].map { URL(fileURLWithPath: $0) }
    }

    func testTheStreamedSchnellTransformerComputesItsHeldVelocityOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let directory = environmentURL("IK_VAL_FLUX_SCHNELL"), let recordURL = environmentURL("IK_PARITY_FLUX_REAL"),
              FileManager.default.fileExists(atPath: recordURL.path) else {
            throw XCTSkip("set IK_VAL_FLUX_SCHNELL and IK_PARITY_FLUX_REAL (run_reference.py flux_real)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: recordURL).arrays
        let configuration = try NFKMLXFluxTransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        let hidden = try XCTUnwrap(record["hidden"]).asType(.bfloat16)
        let encoder = try XCTUnwrap(record["encoder"]).asType(.bfloat16)
        let pooled = try XCTUnwrap(record["pooled"]).asType(.bfloat16)
        let timestep = try XCTUnwrap(record["timestep"]).asType(.bfloat16)
        let imageIds = try XCTUnwrap(record["img_ids"])
        // The last seven double blocks and every single block stream, so the stream crosses the stacks.
        let blocks = configuration.numLayers + configuration.numSingleLayers
        let streamedBlocks = Set(12 ..< blocks)
        func velocity(_ streamed: Set<Int>) throws -> (MLXArray, NFKMLXLayerStream?) {
            try autoreleasepool {
                let net = NFKMLXFluxTransformerNet(configuration)
                try NFKMLXFluxTransformerNet.loadWeights(into: net, from: directory, precision: .checkpoint,
                                                         streamed: streamed)
                let value = net(hidden, encoderHidden: encoder, pooled: pooled, timestep: timestep, guidance: nil,
                                imageIds: imageIds)
                eval(value)
                try net.verifyStream()
                return (value, net.layerStream)
            }
        }
        let (held, _) = try velocity([])
        NFKMLXGPU.clearCache()
        let started = Date()
        let (streamed, reader) = try velocity(streamedBlocks)
        let seconds = Date().timeIntervalSince(started)
        let stream = try XCTUnwrap(reader)
        let similarity = NFKMLXWav2Vec2Tests.cosine(streamed.asType(.float32), try XCTUnwrap(record["output"]))
        let (bytes, readSeconds) = stream.readStatistics
        print("VALIDATION PARITY flux-schnell-real streamed: \(stream.layers.count) of \(blocks) blocks streamed, "
              + "\(stream.bytesPerPass) bytes per pass, load and pass \(Int(seconds)) s, read \(bytes) bytes in "
              + "\(readSeconds) s; velocity cosine \(similarity), max difference from held "
              + "\(maxDifference(streamed, held))")
        XCTAssertEqual(maxDifference(streamed, held), 0, "the streamed velocity is the held one")
        XCTAssertGreaterThan(similarity, 0.99, "the streamed FLUX.1 [schnell] transformer matches the reference")
    }

    func testTheSchnellFacadeDrawsThroughItsStreamedTransformer() throws {
        try requireMLXRuntime()
        guard let release = environmentURL("IK_VAL_FLUX_SCHNELL_FULL") else {
            throw XCTSkip("set IK_VAL_FLUX_SCHNELL_FULL (the FLUX.1 [schnell] diffusers release)")
        }
        let configuration = try NFKMLXFluxTransformerNet.configuration(
            fromHuggingFace: release.appendingPathComponent("transformer/config.json"))
        let vaeBytes = NFKMLXFlux.fileBytes(release.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"))
        let transformerDirectory = release.appendingPathComponent("transformer")
        let transformer = try NFKMLXFluxTransformerNet.footprint(directory: transformerDirectory,
                                                                 configuration: configuration, precision: .checkpoint)
        let pipeline = NFKMLXStageFootprint(
            bytes: try NFKMLXReleaseWeights.weightBytes(inDirectory: transformerDirectory) + vaeBytes,
            layerBytes: transformer.layerBytes)
        // The budget that holds the first 12 double blocks beside the autoencoder.
        let budget = NFKMLXResidencyBudget.leastBudget(
            holding: pipeline.streamedMinimumBytes + transformer.layerBytes.prefix(12).reduce(0, +))
        let flux = try NFKMLXFlux.flux(directoryURL: release, schedule: .fluxSchnell, residency: .streamed, adapters: [],
                                       budget: budget)
        XCTAssertFalse(flux.holdsStagesResident)
        XCTAssertEqual(flux.streamedLayerCount, transformer.layerBytes.count - 12, "the blocks past the first 12")
        XCTAssertEqual(flux.streamedBytesPerPass, transformer.layerBytes.dropFirst(12).reduce(0, +))
        flux.steps = 2
        let started = Date()
        let image = try flux.image(forPrompt: "a red fox in the snow", width: 256, height: 256, seed: 7)
        eval(image)
        XCTAssertEqual(image.shape, [1, 256, 256, 3])
        let deviation = image.variance().sqrt().item(Float.self)
        XCTAssertTrue(deviation.isFinite)
        XCTAssertGreaterThan(deviation, 0.02, "the image is not flat")
        print("VALIDATION flux-schnell streamed facade: \(flux.streamedLayerCount) blocks streamed, "
              + "\(flux.streamedBytesPerPass) bytes per pass, two steps at 256 in \(Int(Date().timeIntervalSince(started))) s")
    }
}
