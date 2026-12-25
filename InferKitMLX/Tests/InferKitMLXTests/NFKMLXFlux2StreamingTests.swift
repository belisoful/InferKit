//
//  NFKMLXFlux2StreamingTests.swift
//  InferKitMLXTests
//
//  Streaming FLUX.2's two stages. A random transformer is written out as a sharded bfloat16 diffusers
//  release, and the same release loaded with every block held and with its blocks streamed must compute
//  the same values, element for element, through both stacks and through the 9B KV release's reference
//  cache. Held adapters compute on a streamed block what they compute on a held one. A random Qwen3 text
//  encoder streamed encodes what a held one does. The planner streams the layers of each stage past those
//  a budget holds beside that stage alone. On released weights, klein 4B draws through both streamed
//  stages what it draws through held ones (`IK_VAL_FLUX2_KLEIN_4B_ROOT`).
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXFlux2StreamingTests: XCTestCase {

    private typealias Support = NFKMLXStreamedAdapterTestSupport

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
    private let configuration = NFKMLXFlux2Configuration(
        inChannels: 16, numLayers: 2, numSingleLayers: 3, attentionHeadDim: 8, numAttentionHeads: 2,
        jointAttentionDim: 24, timestepGuidanceChannels: 16, axesDimsRope: [2, 2, 2, 2], guidanceEmbeds: true)

    /// A six-layer Qwen3 whose hidden width is a third of the transformer's text width. At an intermediate
    /// width of 16 it weighs a fraction of the tiny transformer; at 2048 its two largest layers outweigh it.
    private func encoderGeometry(intermediate: Int = 16) -> NFKMLXLanguageConfiguration {
        var geometry = NFKMLXLanguageConfiguration.tiny
        geometry.hiddenSize = 8
        geometry.headCount = 2
        geometry.keyValueHeadCount = 1
        geometry.headDimensions = 8
        geometry.intermediateSize = intermediate
        geometry.vocabularySize = 64
        geometry.layerCount = 6
        geometry.tiesWordEmbeddings = false
        return geometry
    }

    private func temporaryDirectory(_ name: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }

    /// `arrays` written as a two-shard release in `directory`, its index named `index`.
    private func writeShards(_ stored: [(String, MLXArray)], prefix: String, index: String, to directory: URL) throws {
        var weightMap = [String: String]()
        for (shard, half) in [stored.prefix(stored.count / 2), stored.dropFirst(stored.count / 2)].enumerated() {
            let name = "\(prefix)-0000\(shard + 1)-of-00002.safetensors"
            try save(arrays: Dictionary(half.map { $0 }, uniquingKeysWith: { first, _ in first }),
                     url: directory.appendingPathComponent(name))
            half.forEach { weightMap[$0.0] = name }
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: directory.appendingPathComponent(index))
    }

    private func writeTransformer(to directory: URL) throws {
        MLXRandom.seed(5)
        let net = NFKMLXFlux2TransformerNet(configuration)
        let stored = net.parameters().flattened().map { key, value -> (String, MLXArray) in
            let varied = key.contains("norm_q") || key.contains("norm_k") || key.contains("norm_added")
            let random = varied ? 1 + MLXRandom.normal(value.shape) * 0.1 : MLXRandom.normal(value.shape) * 0.2
            return (key, random.asType(.bfloat16))
        }.sorted { $0.0 < $1.0 }
        try writeShards(stored, prefix: "diffusion_pytorch_model",
                        index: "diffusion_pytorch_model.safetensors.index.json", to: directory)
        let config: [String: Any] = [
            "_class_name": "Flux2Transformer2DModel", "in_channels": configuration.inChannels,
            "num_layers": configuration.numLayers, "num_single_layers": configuration.numSingleLayers,
            "attention_head_dim": configuration.attentionHeadDim,
            "num_attention_heads": configuration.numAttentionHeads,
            "joint_attention_dim": configuration.jointAttentionDim,
            "timestep_guidance_channels": configuration.timestepGuidanceChannels,
            "axes_dims_rope": configuration.axesDimsRope, "guidance_embeds": configuration.guidanceEmbeds,
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
    }

    private func writeEncoder(to directory: URL, intermediate: Int = 16) throws {
        let geometry = encoderGeometry(intermediate: intermediate)
        let config: [String: Any] = [
            "model_type": "qwen3", "hidden_size": geometry.hiddenSize, "num_hidden_layers": geometry.layerCount,
            "num_attention_heads": geometry.headCount, "num_key_value_heads": geometry.keyValueHeadCount,
            "head_dim": geometry.headDimensions, "intermediate_size": geometry.intermediateSize,
            "vocab_size": geometry.vocabularySize, "rope_theta": geometry.ropeTheta,
            "tie_word_embeddings": geometry.tiesWordEmbeddings,
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
        MLXRandom.seed(7)
        let net = NFKMLXLanguage.makeNet(geometry)
        let stored = net.parameters().flattened().map { key, value in
            (key, (key.hasSuffix("norm.weight") ? 1 + MLXRandom.normal(value.shape) * 0.1 : value).asType(.bfloat16))
        }.sorted { $0.0 < $1.0 }
        try writeShards(stored, prefix: "model", index: "model.safetensors.index.json", to: directory)
    }

    /// A FLUX.2 release directory the planner reads: the tiny transformer, the tiny Qwen3 text encoder at
    /// `encoderIntermediate`, and a small stand-in for the autoencoder, whose size is all a plan reads of it.
    private func releaseDirectory(encoderIntermediate: Int = 16) throws -> URL {
        let directory = try temporaryDirectory("flux2-stream-release")
        for component in ["transformer", "vae", "text_encoder"] {
            try FileManager.default.createDirectory(at: directory.appendingPathComponent(component),
                                                    withIntermediateDirectories: true)
        }
        try writeTransformer(to: directory.appendingPathComponent("transformer"))
        try writeEncoder(to: directory.appendingPathComponent("text_encoder"), intermediate: encoderIntermediate)
        try save(arrays: ["weight": MLXArray.zeros([4, 4])],
                 url: directory.appendingPathComponent("vae/diffusion_pytorch_model.safetensors"))
        return directory
    }

    private func transformer(_ directory: URL, precision: NFKMLXWeightPrecision,
                             streamed: Set<Int> = []) throws -> NFKMLXFlux2TransformerNet {
        let net = NFKMLXFlux2TransformerNet(configuration)
        try NFKMLXFlux2TransformerNet.loadWeights(into: net, from: directory, precision: precision, streamed: streamed)
        return net
    }

    private struct Inputs {
        let hidden: MLXArray
        let references: MLXArray
        let encoder: MLXArray
        let timestep: MLXArray
        let guidance: MLXArray
        let imageIds: MLXArray
        let referenceIds: MLXArray
        let textIds: MLXArray
    }

    private func inputs(dtype: DType) -> Inputs {
        MLXRandom.seed(13)
        return Inputs(hidden: MLXRandom.normal([1, 6, 16]).asType(dtype),
                      references: MLXRandom.normal([1, 4, 16]).asType(dtype),
                      encoder: MLXRandom.normal([1, 5, 24]).asType(dtype), timestep: MLXArray([Float(0.6)]),
                      guidance: MLXArray([Float(3.5)]),
                      imageIds: NFKMLXFlux2TransformerNet.imageIds(height: 2, width: 3),
                      referenceIds: NFKMLXFlux2TransformerNet.referenceImageIds(height: 2, width: 2, index: 0),
                      textIds: NFKMLXFlux2TransformerNet.textIds(length: 5))
    }

    private func velocity(_ net: NFKMLXFlux2TransformerNet, _ input: Inputs) -> MLXArray {
        let value = net(input.hidden, encoderHidden: input.encoder, timestep: input.timestep, guidance: input.guidance,
                        imageIds: input.imageIds, textIds: input.textIds)
        eval(value)
        return value
    }

    /// The extracting pass of the reference cache, then a cached step: the two velocities and the cache.
    private func cachedVelocities(_ net: NFKMLXFlux2TransformerNet, _ input: Inputs) -> [MLXArray] {
        let (first, cache) = net.extractingReferences(
            concatenated([input.references, input.hidden], axis: 1), referenceCount: input.references.dim(1),
            encoderHidden: input.encoder, timestep: input.timestep, guidance: input.guidance,
            imageIds: concatenated([input.referenceIds, input.imageIds], axis: 0), textIds: input.textIds)
        eval([first] + cache.arrays)
        let later = net(input.hidden, encoderHidden: input.encoder, timestep: input.timestep * 0.5,
                        guidance: input.guidance, imageIds: input.imageIds, textIds: input.textIds,
                        referenceCache: cache)
        eval(later)
        return [first, later] + cache.arrays
    }

    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    private func assertHoldsNothing(_ net: NFKMLXFlux2TransformerNet, _ label: String) throws {
        let blocks = net.streamableBlocks
        for index in try XCTUnwrap(net.layerStream, label).layers {
            XCTAssertTrue(blocks[index].parameters().flattened().allSatisfy { $0.1.size == 0 },
                          "\(label): block \(index) holds nothing between its turns")
        }
    }

    // MARK: The transformer

    func testTheFootprintCountsBothStacksInStreamOrder() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory("flux2-stream")
        try writeTransformer(to: directory)
        let footprint = try NFKMLXFlux2TransformerNet.footprint(directory: directory, configuration: configuration,
                                                                precision: .checkpoint)
        XCTAssertEqual(footprint.layerBytes.count, configuration.numLayers + configuration.numSingleLayers)
        let tensorBytes = try NFKMLXReleaseWeights.files(inDirectory: directory).reduce(0) { total, url in
            try NFKMLXSafetensors.entries(inFile: url).values.reduce(total) { $0 + $1.byteCount }
        }
        XCTAssertEqual(footprint.bytes, tensorBytes, "every tensor, without the files' headers")
        XCTAssertGreaterThan(footprint.layerBytes[0], footprint.layerBytes[2], "a double block outweighs a single block")
        XCTAssertEqual(Set(footprint.layerBytes[..<2]).count, 1)
        XCTAssertEqual(Set(footprint.layerBytes[2...]).count, 1)
    }

    func testAStreamedTransformerComputesWhatAHeldOneDoesAcrossBothStacks() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory("flux2-stream")
        try writeTransformer(to: directory)
        // Doubles only, singles only, the pair across the boundary, and every block but the first.
        let plans: [Set<Int>] = [[0, 1], [2, 3, 4], [1, 2], [1, 2, 3, 4]]
        for precision in [NFKMLXWeightPrecision.float32, .checkpoint] {
            let held = try transformer(directory, precision: precision)
            XCTAssertNil(held.layerStream)
            let input = inputs(dtype: precision == .float32 ? .float32 : .bfloat16)
            let expected = velocity(held, input)
            let expectedCached = cachedVelocities(held, input)
            for plan in plans {
                let label = "\(precision) streaming \(plan.sorted())"
                let streamed = try transformer(directory, precision: precision, streamed: plan)
                XCTAssertEqual(streamed.layerStream?.layers, plan.sorted(), label)
                for pass in 0 ..< 2 {
                    XCTAssertEqual(maxDifference(velocity(streamed, input), expected), 0, "\(label) pass \(pass)")
                    try assertHoldsNothing(streamed, "\(label) pass \(pass)")
                }
                let cached = cachedVelocities(streamed, input)
                XCTAssertEqual(cached.count, expectedCached.count, label)
                for (index, pair) in zip(cached, expectedCached).enumerated() {
                    XCTAssertEqual(maxDifference(pair.0, pair.1), 0, "\(label): reference-cache array \(index)")
                }
                try assertHoldsNothing(streamed, "\(label) after the reference cache")
                try streamed.verifyStream()
            }
        }
    }

    private func adapters(beside directory: URL) throws -> [URL] {
        let net = try transformer(directory, precision: .checkpoint)
        let paths = ["x_embedder", "context_embedder", "transformer_blocks.0.attn.to_q",
                     "transformer_blocks.1.ff.linear_out", "transformer_blocks.1.attn.to_add_out",
                     "single_transformer_blocks.0.attn.to_qkv_mlp_proj", "single_transformer_blocks.2.attn.to_out",
                     "proj_out"]
        let diffusers = try Support.halves(of: net, paths: paths, seed: 29).reduce(into: [String: MLXArray]()) {
            $0["transformer.\($1.key).lora_A.weight"] = $1.value.down.asType(.bfloat16)
            $0["transformer.\($1.key).lora_B.weight"] = $1.value.up.asType(.bfloat16)
        }
        let folder = try temporaryDirectory("flux2-stream-adapters")
        return [try Support.write(diffusers, named: "diffusers.safetensors", in: folder)]
    }

    private let runs: [[Float]] = [[1.3], [0], [-0.5]]

    func testAStreamedTransformerHoldsAdaptersAsAHeldOneDoes() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory("flux2-stream")
        try writeTransformer(to: directory)
        let files = try adapters(beside: directory)
        for precision in [NFKMLXWeightPrecision.checkpoint, .float32] {
            let input = inputs(dtype: precision == .float32 ? .float32 : .bfloat16)
            let base = velocity(try transformer(directory, precision: precision), input)
            for strength in [Float(1), -0.6] {
                let held = try transformer(directory, precision: precision)
                XCTAssertEqual(try NFKMLXDiTAdapters.hold([(url: files[0], strength: strength)], in: held), [strength])
                for plan in [Set([1, 3, 4]), [0, 1, 2, 3, 4]] {
                    let label = "\(precision) at \(strength) streaming \(plan.sorted())"
                    let streamed = try transformer(directory, precision: precision, streamed: plan)
                    XCTAssertEqual(try NFKMLXDiTAdapters.hold([(url: files[0], strength: strength)], in: streamed),
                                   [strength])
                    Support.assertStreamedMatchesHeld(label, held: { velocity(held, input) },
                                                      streamed: { velocity(streamed, input) },
                                                      base: base, runs: runs, adapterCount: files.count)
                    try assertHoldsNothing(streamed, label)
                    // The adapters reach blocks 0, 1, 2, and 4: both double blocks and single blocks 0 and 2.
                    Support.assertBasesHoldNothing(plan.sorted().filter { [0, 1, 2, 4].contains($0) }
                        .map { streamed.streamableBlocks[$0] }, label: label)
                    try streamed.verifyStream()
                }
            }
        }
    }

    // MARK: The text encoder

    func testAStreamedQwen3EncoderEncodesWhatAHeldOneDoes() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory("flux2-stream-encoder")
        try writeEncoder(to: directory)
        let (heldDecoder, _) = try NFKMLXLanguage.loadedRelease(at: directory, precision: .checkpoint)
        XCTAssertNil(heldDecoder.layerStream)
        let held = NFKMLXFlux2TextEncoder(decoder: heldDecoder, layers: [2, 4, 6], contextLength: 12, padToken: 0)
        let tokens = [3, 17, 42, 59, 7, 61, 12]
        let expected = held.encode(tokens: tokens)
        eval(expected)
        XCTAssertEqual(expected.shape, [1, 12, 24])
        for plan in [Set([5]), [2, 3, 4, 5], [0, 1, 2, 3, 4, 5]] {
            let label = "streaming \(plan.sorted())"
            let decoder = NFKMLXLanguage.makeNet(encoderGeometry())
            let load = try NFKMLXFlux2.encoderLoad(directory: directory, configuration: encoderGeometry(), layers: [2, 4, 6])
            XCTAssertFalse(load.isTrimmed, "a conditioning that reads the last layer loads the whole encoder")
            try NFKMLXLanguage.loadStreamedWeights(into: decoder, fromDirectory: directory, precision: .checkpoint,
                                                   streamed: plan, moduleKey: load.moduleKey)
            let encoder = NFKMLXFlux2TextEncoder(decoder: decoder, layers: [2, 4, 6], contextLength: 12, padToken: 0)
            XCTAssertEqual(encoder.layerStream?.layers, plan.sorted(), label)
            for pass in 0 ..< 2 {
                let encoded = encoder.encode(tokens: tokens)
                eval(encoded)
                XCTAssertEqual(maxDifference(encoded, expected), 0, "\(label) pass \(pass)")
            }
            try encoder.verifyStream()
        }
    }

    // MARK: Planning

    private func stages(_ directory: URL, beside: Int = 0) throws -> (encoder: NFKMLXStageFootprint,
                                                                      pipeline: NFKMLXStageFootprint) {
        let encoderDirectory = directory.appendingPathComponent("text_encoder")
        let encoderConfiguration = try NFKMLXLanguage.configuration(
            fromHuggingFace: encoderDirectory.appendingPathComponent("config.json"))
        let load = try NFKMLXFlux2.encoderLoad(
            directory: encoderDirectory, configuration: encoderConfiguration,
            layers: try NFKMLXFlux2.conditioningLayers(transformer: configuration, encoder: encoderConfiguration))
        let encoder = try NFKMLXLayerStream.footprint(
            directory: encoderDirectory, precision: .checkpoint, includes: { load.moduleKey($0) != nil },
            layerOf: { load.moduleKey($0).flatMap(NFKMLXLanguage.streamedLayer(ofModuleKey:))?.layer })
        let transformerDirectory = directory.appendingPathComponent("transformer")
        let transformer = try NFKMLXFlux2TransformerNet.footprint(directory: transformerDirectory,
                                                                  configuration: configuration, precision: .checkpoint)
        let pipeline = NFKMLXStageFootprint(
            bytes: try NFKMLXReleaseWeights.weightBytes(inDirectory: transformerDirectory)
                + NFKMLXReleaseWeights.weightBytes(inDirectory: directory.appendingPathComponent("vae")) + beside,
            layerBytes: transformer.layerBytes)
        return (NFKMLXStageFootprint(bytes: encoder.bytes, widenedBytes: 2 * encoder.bytes,
                                     layerBytes: encoder.layerBytes), pipeline)
    }

    private func placement(_ directory: URL, _ residency: NFKMLXResidency, _ budget: Int,
                           beside: Int = 0) throws -> NFKMLXFlux2Placement {
        try NFKMLXFlux2.plan(directoryURL: directory, configuration: configuration, heldBesideTransformer: beside,
                             residency: residency, budget: budget)
    }

    func testThePlanStreamsTheTransformerBlocksPastThoseTheBudgetHolds() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory()
        let (encoder, pipeline) = try stages(directory)
        XCTAssertEqual(encoder.layerBytes.count, 4, "the encoder's layers up to layer 4, the deepest the conditioning reads")
        XCTAssertEqual(pipeline.layerBytes.count, configuration.numLayers + configuration.numSingleLayers)
        // The budget that holds the first double block beside the autoencoder; the encoder fits it whole.
        let needs = pipeline.streamedMinimumBytes + pipeline.layerBytes[0]
        XCTAssertLessThan(encoder.bytes, needs, "the small encoder fits beside nothing more than the transformer needs")
        let tight = NFKMLXResidencyBudget.leastBudget(holding: needs)
        let streaming = try placement(directory, .streamed, tight)
        XCTAssertFalse(streaming.plan.holdsStagesResident, "a plan that streams stages")
        XCTAssertEqual(streaming.streamed, [1, 2, 3, 4])
        XCTAssertEqual(streaming.streamedBytesPerPass, pipeline.layerBytes[1...].reduce(0, +))
        XCTAssertEqual(streaming.streamedTextEncoderLayers, [], "the encoder fits whole")
        XCTAssertEqual(try placement(directory, .automatic, tight).streamed, [1, 2, 3, 4],
                       "automatic streams the stage it cannot hold whole")
        XCTAssertThrowsError(try placement(directory, .staged, tight), "a staged stage that does not load is refused")
        XCTAssertThrowsError(try placement(directory, .resident, tight), "a resident load is refused where it does not fit")
        // Held adapters count beside the transformer: the budget that held its first block holds it no longer.
        XCTAssertEqual(try placement(directory, .streamed, tight, beside: pipeline.layerBytes[0] / 2).streamed,
                       [0, 1, 2, 3, 4])

        let roomy = NFKMLXResidencyBudget.leastBudget(holding: pipeline.bytes)
        let holding = try placement(directory, .automatic, roomy)
        XCTAssertEqual(holding.streamed, [], "a budget that holds each stage whole streams nothing")
        XCTAssertEqual(holding.streamedBytesPerPass, 0)
        let widening = try placement(directory, .automatic,
                                     NFKMLXResidencyBudget.leastBudget(holding: 2 * encoder.bytes + pipeline.bytes))
        XCTAssertTrue(widening.plan.holdsStagesResident)
        XCTAssertTrue(widening.plan.widens(0), "an encoder that fits at float32 beside the transformer widens")
    }

    func testThePlanStreamsTheQwen3LayersPastThoseTheBudgetHolds() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory(encoderIntermediate: 2048)
        let (encoder, pipeline) = try stages(directory)
        // The conditioning reads layers 1, 3, and 4, so the encoder loads 4 layers. The budget holds its first
        // layer beside the two in flight; the transformer fits it whole.
        XCTAssertEqual(encoder.layerBytes.count, 4)
        let needs = encoder.streamedMinimumBytes + encoder.layerBytes[0]
        XCTAssertLessThan(pipeline.bytes, needs, "the transformer fits beside nothing more than the encoder needs")
        let tight = NFKMLXResidencyBudget.leastBudget(holding: needs)
        let streaming = try placement(directory, .automatic, tight)
        XCTAssertFalse(streaming.plan.holdsStagesResident)
        XCTAssertEqual(streaming.streamedTextEncoderLayers, [1, 2, 3])
        XCTAssertEqual(streaming.streamedTextEncoderBytesPerPass, encoder.layerBytes[1...].reduce(0, +))
        XCTAssertFalse(streaming.plan.widens(0), "a streamed encoder runs as stored")
        XCTAssertEqual(streaming.streamed, [], "the transformer fits whole")
        let roomy = try placement(directory, .automatic, NFKMLXResidencyBudget.leastBudget(holding: encoder.bytes))
        XCTAssertEqual(roomy.streamedTextEncoderLayers, [])
        XCTAssertEqual(roomy.streamedTextEncoderBytesPerPass, 0)
    }

    // MARK: Released weights

    private lazy var validation: [String: String] = {
        var merged = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { merged[$0.key] = $0.value }
        }
        return merged
    }()

    // klein 4B staged with both stages held, and streamed with each stage holding about half its layers,
    // draws the same image from the same seed.
    func testKlein4BDrawsThroughBothStreamedStagesWhatItDrawsThroughHeldOnes() throws {
        try requireMLXRuntime()
        guard let path = validation["IK_VAL_FLUX2_KLEIN_4B_ROOT"],
              FileManager.default.fileExists(atPath: path + "/vae/diffusion_pytorch_model.safetensors") else {
            throw XCTSkip("set IK_VAL_FLUX2_KLEIN_4B_ROOT to a full klein 4B release directory")
        }
        let root = URL(fileURLWithPath: path)
        let configuration = try NFKMLXFlux2TransformerNet.configuration(
            fromHuggingFace: root.appendingPathComponent("transformer/config.json"))
        let encoderDirectory = root.appendingPathComponent("text_encoder")
        let encoderConfiguration = try NFKMLXLanguage.configuration(
            fromHuggingFace: encoderDirectory.appendingPathComponent("config.json"))
        let load = try NFKMLXFlux2.encoderLoad(
            directory: encoderDirectory, configuration: encoderConfiguration,
            layers: try NFKMLXFlux2.conditioningLayers(transformer: configuration, encoder: encoderConfiguration))
        let encoder = try NFKMLXLayerStream.footprint(
            directory: encoderDirectory, precision: .checkpoint, includes: { load.moduleKey($0) != nil },
            layerOf: { load.moduleKey($0).flatMap(NFKMLXLanguage.streamedLayer(ofModuleKey:))?.layer })
        let transformer = try NFKMLXFlux2TransformerNet.footprint(directory: root.appendingPathComponent("transformer"),
                                                                  configuration: configuration, precision: .checkpoint)
        let vae = try NFKMLXReleaseWeights.weightBytes(inDirectory: root.appendingPathComponent("vae"))
        let pipelineBytes = try NFKMLXReleaseWeights.weightBytes(inDirectory: root.appendingPathComponent("transformer")) + vae
        // A staged load widens the text encoder to float32 where the budget holds it, and a streamed stage runs as
        // stored, so the held run gets a budget that holds each stage only as stored.
        XCTAssertGreaterThan(2 * encoder.bytes, max(encoder.bytes, pipelineBytes), "the held budget leaves no room to widen")
        let heldBudget = NFKMLXResidencyBudget.leastBudget(holding: max(encoder.bytes, pipelineBytes))
        let budget = NFKMLXResidencyBudget.leastBudget(holding: max(
            encoder.streamedMinimumBytes + encoder.layerBytes.prefix(encoder.layerBytes.count / 2).reduce(0, +),
            transformer.streamedMinimumBytes + vae + transformer.layerBytes.prefix(transformer.layerBytes.count / 2).reduce(0, +)))

        func draw(_ flux: NFKMLXFlux2) throws -> MLXArray {
            flux.steps = 2
            let image = try flux.image(forPrompt: "a red fox in the snow", width: 256, height: 256, seed: 3)
            eval(image)
            return image
        }
        let started = Date()
        let holding = try NFKMLXFlux2.flux2(directoryURL: root, residency: .staged, adapters: [], budget: heldBudget)
        XCTAssertFalse(holding.encodesInFloat32, "the held encoder runs as stored")
        XCTAssertEqual(holding.streamedLayerCount, 0)
        XCTAssertEqual(holding.streamedTextEncoderLayerCount, 0)
        let held = try draw(holding)
        let heldSeconds = Date().timeIntervalSince(started)
        NFKMLXGPU.clearCache()
        let streamingStarted = Date()
        let streaming = try NFKMLXFlux2.flux2(directoryURL: root, residency: .streamed, adapters: [], budget: budget)
        XCTAssertFalse(streaming.holdsStagesResident)
        XCTAssertGreaterThan(streaming.streamedLayerCount, 0, "the transformer streams")
        XCTAssertGreaterThan(streaming.streamedTextEncoderLayerCount, 0, "the text encoder streams")
        XCTAssertFalse(streaming.encodesInFloat32)
        let streamed = try draw(streaming)
        let streamedSeconds = Date().timeIntervalSince(streamingStarted)
        XCTAssertEqual(streamed.shape, [1, 256, 256, 3])
        XCTAssertEqual(maxDifference(streamed, held), 0, "the streamed stages draw the held image")
        XCTAssertFalse(streaming.isHoldingTextEncoder || streaming.isHoldingPipeline, "a staged run holds neither stage after")
        print("VALIDATION flux2-klein-4b streamed: \(streaming.streamedTextEncoderLayerCount) of "
              + "\(encoder.layerBytes.count) Qwen3 layers and \(streaming.streamedLayerCount) of "
              + "\(transformer.layerBytes.count) blocks streamed, "
              + String(format: "%.0f s held, %.0f s streamed, 256x256 in 2 steps with both loads", heldSeconds, streamedSeconds))
        NFKMLXGPU.clearCache()
    }
}
