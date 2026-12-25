//
//  NFKMLXT5StreamingTests.swift
//  InferKitMLXTests
//
//  Streaming the blocks of the encoder-only T5 (`NFKMLXT5EncoderNet`). A random encoder is written out as a
//  sharded bfloat16 release, and the same release loaded with every block held and with blocks streamed
//  must encode the same values, element for element, at float32 and at bfloat16, with and without a
//  padding mask. A plain T5 holds block 0, whose relative-position table gives every block its bias; umT5,
//  whose every block carries its own, streams any block. A pass reads each streamed block once and reads
//  nothing ahead past its last, and a failed read is reported once. On released weights, FLUX.1
//  [schnell]'s T5-XXL at float32 encodes a prompt streamed as it does held (`IK_VAL_FLUX_SCHNELL_FULL`).
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXT5StreamingTests: XCTestCase {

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

    /// Four blocks of the tiny geometry, so a stream can leave out blocks on either side of a held one.
    private let plain = NFKMLXT5Configuration(dModel: 32, layers: 4, heads: 2, keyDim: 16, ffDim: 64, vocabularySize: 128,
                                              relativeBuckets: 16, relativeMaxDistance: 32)
    private let perLayer = NFKMLXT5Configuration(dModel: 32, layers: 4, heads: 2, keyDim: 16, ffDim: 64, vocabularySize: 128,
                                                 relativeBuckets: 16, relativeMaxDistance: 32, perLayerBias: true)

    private func temporaryDirectory(_ name: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }

    private let shardNames = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]

    /// A random encoder of `configuration` written as a two-shard bfloat16 release.
    private func release(_ configuration: NFKMLXT5Configuration) throws -> URL {
        try requireMLXRuntime()
        let directory = try temporaryDirectory("t5-stream")
        MLXRandom.seed(9)
        let net = NFKMLXT5Encoder.makeNet(configuration)
        let stored = net.parameters().flattened().map { key, value -> (String, MLXArray) in
            let random = key.hasSuffix("layer_norm.weight")
                ? 1 + MLXRandom.normal(value.shape) * 0.1 : MLXRandom.normal(value.shape) * 0.2
            return (key, random.asType(.bfloat16))
        }.sorted { $0.0 < $1.0 }
        var weightMap = [String: String]()
        for (name, half) in zip(shardNames, [stored.prefix(stored.count / 2), stored.dropFirst(stored.count / 2)]) {
            try save(arrays: Dictionary(half.map { $0 }, uniquingKeysWith: { first, _ in first }),
                     url: directory.appendingPathComponent(name))
            half.forEach { weightMap[$0.0] = name }
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
        return directory
    }

    private func encoder(_ directory: URL, _ configuration: NFKMLXT5Configuration, dtype: DType,
                         streamed: Set<Int> = []) throws -> NFKMLXT5EncoderNet {
        let net = NFKMLXT5Encoder.makeNet(configuration)
        try NFKMLXT5Encoder.loadWeights(into: net, from: directory, precision: .float32,
                                        dtype: dtype == .float32 ? nil : dtype, streamed: streamed)
        return net
    }

    private lazy var tokens = MLXArray([Int32(5), 17, 3, 99, 42, 7, 0, 0]).reshaped([1, 8])
    private lazy var mask = MLXArray([Int32(1), 1, 1, 1, 1, 1, 0, 0]).reshaped([1, 8])

    private func encode(_ net: NFKMLXT5EncoderNet, masked: Bool) -> MLXArray {
        let value = net(tokens, mask: masked ? mask : nil)
        eval(value)
        return value
    }

    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    private func assertHoldsNothing(_ net: NFKMLXT5EncoderNet, _ label: String) throws {
        for index in try XCTUnwrap(net.layerStream, label).layers {
            XCTAssertTrue(net.encoder.block[index].parameters().flattened().allSatisfy { $0.1.size == 0 },
                          "\(label): block \(index) holds nothing between its turns")
        }
    }

    // MARK: Keys and footprint

    func testTheBlocksAreReadFromTheEncoderStack() {
        let block = NFKMLXT5Encoder.block(ofKey: "encoder.block.3.layer.1.DenseReluDense.wo.weight")
        XCTAssertEqual(block?.layer, 3)
        XCTAssertEqual(block?.name, "layer.1.DenseReluDense.wo.weight")
        XCTAssertEqual(NFKMLXT5Encoder.block(ofKey: "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight")?.layer, 0)
        XCTAssertNil(NFKMLXT5Encoder.block(ofKey: "shared.weight"))
        XCTAssertNil(NFKMLXT5Encoder.block(ofKey: "encoder.final_layer_norm.weight"))
        XCTAssertNil(NFKMLXT5Encoder.block(ofKey: "decoder.block.1.layer.0.SelfAttention.q.weight"))
    }

    func testTheFootprintHoldsBlockZeroAndListsTheBlocksAfterIt() throws {
        let directory = try release(plain)
        let stored = try NFKMLXT5Encoder.footprint(directory: directory, dtype: .bfloat16)
        let widened = try NFKMLXT5Encoder.footprint(directory: directory, dtype: .float32)
        XCTAssertEqual(stored.layerBytes.count, plain.layers - 1, "blocks 1 to 3")
        XCTAssertEqual(Set(stored.layerBytes).count, 1, "the blocks after block 0 weigh the same")
        XCTAssertEqual(widened.layerBytes, stored.layerBytes.map { $0 * 2 })
        XCTAssertEqual(widened.bytes, stored.bytes * 2)
        XCTAssertEqual(stored.bytes, try NFKMLXStageWeights.bytes(inDirectory: directory, holding: .bfloat16))
        // Block 0 and its relative-position table, the embedding, and the final norm are held.
        let block = stored.layerBytes[0], table = plain.relativeBuckets * plain.heads * 2
        XCTAssertEqual(stored.unstreamableBytes, block + table + plain.vocabularySize * plain.dModel * 2 + plain.dModel * 2)
    }

    func testThePlanStreamsTheBlocksPastThoseItHoldsNumberedAsTheEncoderNumbersThem() throws {
        let six = NFKMLXT5Configuration(dModel: 32, layers: 6, heads: 2, keyDim: 16, ffDim: 64, vocabularySize: 128,
                                        relativeBuckets: 16, relativeMaxDistance: 32)
        let directory = try release(six)
        let footprint = try NFKMLXT5Encoder.footprint(directory: directory, dtype: .float32)
        let tight = NFKMLXResidencyBudget.leastBudget(holding: footprint.streamedMinimumBytes + footprint.layerBytes[0])
        XCTAssertLessThan(tight, NFKMLXResidencyBudget.leastBudget(holding: footprint.bytes), "the encoder does not fit whole")
        let plan = try NFKMLXResidencyBudget.plan([footprint], residency: .streamed, budget: tight)
        XCTAssertEqual(NFKMLXT5Encoder.streamedBlocks(plan, stage: 0, footprint: footprint), [2, 3, 4, 5])
        let roomy = try NFKMLXResidencyBudget.plan([footprint], residency: .automatic,
                                                   budget: NFKMLXResidencyBudget.leastBudget(holding: footprint.bytes))
        XCTAssertEqual(NFKMLXT5Encoder.streamedBlocks(roomy, stage: 0, footprint: footprint), [])
    }

    // MARK: Streamed values

    func testAStreamedEncoderEncodesWhatAHeldOneDoes() throws {
        try requireMLXRuntime()
        let directory = try release(plain)
        let plans: [Set<Int>] = [[1, 2, 3], [1], [3], [1, 3], [2, 3]]
        for dtype in [DType.float32, .bfloat16] {
            let held = try encoder(directory, plain, dtype: dtype)
            XCTAssertNil(held.layerStream)
            for masked in [false, true] {
                let expected = encode(held, masked: masked)
                XCTAssertEqual(expected.dtype, dtype)
                for plan in plans {
                    let label = "\(dtype) \(masked ? "masked" : "unmasked") streaming \(plan.sorted())"
                    let streamed = try encoder(directory, plain, dtype: dtype, streamed: plan)
                    XCTAssertEqual(streamed.layerStream?.layers, plan.sorted(), label)
                    for pass in 0 ..< 2 {
                        XCTAssertEqual(maxDifference(encode(streamed, masked: masked), expected), 0, "\(label) pass \(pass)")
                        try assertHoldsNothing(streamed, "\(label) pass \(pass)")
                    }
                    try streamed.verifyStream()
                }
            }
        }
    }

    func testAPerLayerBiasEncoderStreamsAnyBlock() throws {
        try requireMLXRuntime()
        let directory = try release(perLayer)
        let held = try encoder(directory, perLayer, dtype: .float32)
        let expected = encode(held, masked: true)
        for plan: Set<Int> in [[0], [0, 2], [1, 2, 3], [0, 1, 2, 3]] {
            let streamed = try encoder(directory, perLayer, dtype: .float32, streamed: plan)
            XCTAssertEqual(maxDifference(encode(streamed, masked: true), expected), 0, "umT5 streaming \(plan.sorted())")
            try assertHoldsNothing(streamed, "umT5 streaming \(plan.sorted())")
            try streamed.verifyStream()
        }
    }

    func testAPlainEncoderRefusesToStreamBlockZero() throws {
        let directory = try release(plain)
        XCTAssertThrowsError(try encoder(directory, plain, dtype: .float32, streamed: [0, 1]))
    }

    func testAPassReadsEachStreamedBlockOnceAndNothingAhead() throws {
        try requireMLXRuntime()
        let directory = try release(plain)
        let streamed = try encoder(directory, plain, dtype: .bfloat16, streamed: [1, 2, 3])
        let stream = try XCTUnwrap(streamed.layerStream)
        let footprint = try NFKMLXT5Encoder.footprint(directory: directory, dtype: .bfloat16)
        XCTAssertEqual(stream.bytesPerPass, footprint.layerBytes.reduce(0, +))
        XCTAssertEqual(stream.readStatistics.bytes, 0, "a load reads no block before the first pass")
        _ = encode(streamed, masked: false)
        XCTAssertEqual(stream.readStatistics.bytes, stream.bytesPerPass, "the first pass reads no block ahead")
        _ = encode(streamed, masked: false)
        XCTAssertEqual(stream.readStatistics.bytes, 2 * stream.bytesPerPass)
        try streamed.verifyStream()
    }

    func testAFailedReadThrowsOnceAndTheNextPassReadsEveryBlock() throws {
        try requireMLXRuntime()
        let directory = try release(plain)
        let held = try encoder(directory, plain, dtype: .float32)
        let streamed = try encoder(directory, plain, dtype: .float32, streamed: [1, 2, 3])
        let expected = encode(held, masked: true)
        XCTAssertEqual(maxDifference(encode(streamed, masked: true), expected), 0)

        let shards = shardNames.map { directory.appendingPathComponent($0) }
        let originals = try shards.map { try Data(contentsOf: $0) }
        for file in shards {
            let start = try XCTUnwrap(NFKMLXSafetensors.entries(inFile: file).values.map(\.start).min())
            let handle = try FileHandle(forWritingTo: file)
            try handle.truncate(atOffset: UInt64(start))
            try handle.close()
        }
        _ = encode(streamed, masked: true)
        _ = encode(streamed, masked: true)
        XCTAssertThrowsError(try streamed.verifyStream(), "the truncated release cannot be read")
        XCTAssertNoThrow(try streamed.verifyStream(), "a failure is reported once")
        for (file, original) in zip(shards, originals) {
            try original.write(to: file)
        }
        XCTAssertEqual(maxDifference(encode(streamed, masked: true), expected), 0, "the next pass reads every block again")
        try streamed.verifyStream()
    }

    // MARK: Released weights

    // FLUX.1 [schnell]'s T5-XXL at float32 on a short prompt, its last eight blocks streamed, against the
    // same release held.
    func testTheSchnellT5XXLEncodesItsHeldValuesStreamedOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let release = NFKMLXValidationConfig.environment["IK_VAL_FLUX_SCHNELL_FULL"].map(URL.init(fileURLWithPath:)) else {
            throw XCTSkip("set IK_VAL_FLUX_SCHNELL_FULL (the FLUX.1 [schnell] diffusers release)")
        }
        func encoded(_ streamed: Set<Int>) throws -> (MLXArray, Int, Double) {
            try autoreleasepool {
                let encoder = try NFKMLXFluxTextEncoder.textEncoder(directoryURL: release, t5Context: 256, t5Type: .float32,
                                                                    streamedT5Blocks: streamed)
                let started = Date()
                let (embeds, _) = encoder.encode(prompt: "a red fox in the snow")
                eval(embeds)
                let seconds = Date().timeIntervalSince(started)
                try encoder.verifyStream()
                return (embeds, encoder.t5LayerStream?.bytesPerPass ?? 0, seconds)
            }
        }
        let (held, _, heldSeconds) = try encoded([])
        NFKMLXGPU.clearCache()
        let (streamed, bytes, streamedSeconds) = try encoded(Set(16 ..< 24))
        print("VALIDATION flux-schnell T5-XXL streamed: blocks 16 to 23 streamed, \(bytes) bytes per pass, "
              + "encode held \(heldSeconds) s, streamed \(streamedSeconds) s, max difference from held "
              + "\(maxDifference(streamed, held))")
        XCTAssertEqual(held.dtype, .float32)
        XCTAssertEqual(maxDifference(streamed, held), 0, "the streamed encoding is the held one")
    }
}
