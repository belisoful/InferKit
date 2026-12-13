//
//  NFKMLXQwenImageStreamingTests.swift
//  InferKitMLXTests
//
//  Qwen-Image 2.1's layer streaming: the transformer's blocks read from the release on every pass compute
//  what held blocks compute, the plan streams each stage past the layers its budget holds, and the released
//  model draws through both streamed stages the image it draws through held ones.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXQwenImageStreamingTests: XCTestCase {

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

    /// Six blocks, so a plan can hold some and stream the rest.
    private var geometry: NFKMLXQwenImageConfiguration {
        var geometry = NFKMLXQwenImageConfiguration.tiny
        geometry.layers = 6
        return geometry
    }

    private func temporaryDirectory(_ name: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(name)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }

    /// A random tiny transformer written as a two-shard bfloat16 release under the release's names.
    private func writeTransformer(to directory: URL) throws {
        MLXRandom.seed(11)
        let net = NFKMLXQwenImage.makeNet(geometry)
        let releaseName = ["modulation.weight": "modulation.1.weight", "norm_out.weight": "norm_out.linear.weight"]
        let stored = net.parameters().flattened().map { key, value in
            (releaseName[key] ?? key, (key.hasSuffix("norm_q.weight") || key.hasSuffix("norm_k.weight")
                ? MLXRandom.normal(value.shape) * 0.1 : value).asType(.bfloat16))
        }.sorted { $0.0 < $1.0 }
        var weightMap = [String: String]()
        for (shard, half) in [stored.prefix(stored.count / 2), stored.dropFirst(stored.count / 2)].enumerated() {
            let name = "diffusion_pytorch_model-0000\(shard + 1)-of-00002.safetensors"
            try save(arrays: Dictionary(half.map { $0 }, uniquingKeysWith: { first, _ in first }),
                     url: directory.appendingPathComponent(name))
            half.forEach { weightMap[$0.0] = name }
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: directory.appendingPathComponent("diffusion_pytorch_model.safetensors.index.json"))
    }

    private func loaded(_ directory: URL, streamed: Set<Int>) throws -> NFKMLXQwenImageNet {
        let net = NFKMLXQwenImage.makeNet(geometry)
        try NFKMLXQwenImage.loadWeights(into: net, fromDirectory: directory, precision: .checkpoint, streamed: streamed)
        return net
    }

    private func velocity(_ net: NFKMLXQwenImageNet) -> MLXArray {
        MLXRandom.seed(3)
        let latents = MLXRandom.normal([16, geometry.patchInputDimensions]).asType(.bfloat16)
        let caption = MLXRandom.normal([5, geometry.contextInDimensions]).asType(.bfloat16)
        let mask = [Bool](repeating: false, count: 5) + [Bool](repeating: true, count: 4)
        let output = net(latents: latents, encoderHidden: caption, timestep: 0.6,
                         imageShapes: [(frame: 1, height: 4, width: 4)], imageMask: mask)
        eval(output)
        return output
    }

    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    func testTheFootprintCountsEachBlockAsALayer() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory("qwen-image-stream-footprint")
        try writeTransformer(to: directory)
        let footprint = try NFKMLXQwenImage.footprint(directory: directory, precision: .checkpoint)
        XCTAssertEqual(footprint.layerBytes.count, geometry.layers)
        XCTAssertEqual(Set(footprint.layerBytes).count, 1, "every block weighs the same")
        let tensorBytes = try NFKMLXReleaseWeights.files(inDirectory: directory).reduce(0) { total, url in
            try NFKMLXSafetensors.entries(inFile: url).values.reduce(total) { $0 + $1.byteCount }
        }
        XCTAssertEqual(footprint.bytes, tensorBytes, "every tensor, without the files' headers")
        XCTAssertLessThan(footprint.layerBytes.reduce(0, +), footprint.bytes, "the embedders and the output stay out of the blocks")
    }

    func testAStreamedTransformerComputesWhatAHeldOneDoes() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory("qwen-image-stream-transformer")
        try writeTransformer(to: directory)
        let held = try loaded(directory, streamed: [])
        XCTAssertNil(held.layerStream)
        let expected = velocity(held)
        for plan in [Set([5]), [2, 3, 4, 5], [0, 1, 2, 3, 4, 5]] {
            let label = "streaming \(plan.sorted())"
            let streamed = try loaded(directory, streamed: plan)
            XCTAssertEqual(streamed.layerStream?.layers, plan.sorted(), label)
            for pass in 0 ..< 2 {
                XCTAssertEqual(maxDifference(velocity(streamed), expected), 0, "\(label) pass \(pass)")
            }
            try streamed.verifyStream()
            for index in plan {
                XCTAssertTrue(streamed.blocks[index].parameters().flattened().allSatisfy { $0.1.size == 0 },
                              "\(label): block \(index) holds nothing between its turns")
            }
        }
    }

    func testThePlanStreamsEachStagePastTheLayersTheBudgetHolds() throws {
        let encoder = NFKMLXStageFootprint(bytes: 1_000_000_000, layerBytes: Array(repeating: 100_000_000, count: 6))
        let pipeline = NFKMLXStageFootprint(bytes: 900_000_000, layerBytes: Array(repeating: 100_000_000, count: 6))
        XCTAssertGreaterThan(encoder.streamedMinimumBytes, pipeline.streamedMinimumBytes)

        let roomy = NFKMLXResidencyBudget.leastBudget(holding: encoder.bytes + pipeline.bytes)
        let whole = try NFKMLXQwenImageGenerator.placement(encoder: encoder, pipeline: pipeline,
                                                           residency: .automatic, budget: roomy)
        XCTAssertTrue(whole.plan.holdsStagesResident)
        XCTAssertTrue(whole.streamed.isEmpty)
        XCTAssertTrue(whole.streamedTextEncoderLayers.isEmpty)

        // The encoder holds one layer beside the two in flight; the lighter pipeline stage holds two.
        let tight = NFKMLXResidencyBudget.leastBudget(holding: encoder.streamedMinimumBytes + encoder.layerBytes[0])
        for residency in [NFKMLXResidency.automatic, .streamed] {
            let placement = try NFKMLXQwenImageGenerator.placement(encoder: encoder, pipeline: pipeline,
                                                                   residency: residency, budget: tight)
            XCTAssertFalse(placement.plan.holdsStagesResident, "\(residency)")
            XCTAssertEqual(placement.streamedTextEncoderLayers, Set(1 ..< 6), "\(residency)")
            XCTAssertEqual(placement.streamedTextEncoderBytesPerPass, 500_000_000, "\(residency)")
            XCTAssertEqual(placement.streamed, Set(2 ..< 6), "\(residency)")
            XCTAssertEqual(placement.streamedBytesPerPass, 400_000_000, "\(residency)")
        }

        XCTAssertThrowsError(try NFKMLXQwenImageGenerator.placement(
            encoder: encoder, pipeline: pipeline, residency: .streamed,
            budget: NFKMLXResidencyBudget.leastBudget(holding: encoder.streamedMinimumBytes) / 2),
            "a budget below the encoder's two layers in flight refuses")
    }

    func testTheReleaseDrawsThroughBothStreamedStagesWhatItDrawsThroughHeldOnes() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_QWEN_IMAGE"],
              FileManager.default.fileExists(atPath: path + "/transformer/config.json") else {
            throw XCTSkip("set IK_VAL_QWEN_IMAGE to the Qwen-Image 2.1 release directory")
        }
        let root = URL(fileURLWithPath: path)
        let stages = try NFKMLXQwenImageGenerator.stageFootprints(directoryURL: root)
        func half(_ stage: NFKMLXStageFootprint) -> Int {
            stage.streamedMinimumBytes + stage.layerBytes.prefix(stage.layerBytes.count / 2).reduce(0, +)
        }
        let budget = NFKMLXResidencyBudget.leastBudget(holding: max(half(stages.encoder), half(stages.pipeline)))

        func draw(_ generator: NFKMLXQwenImageGenerator) throws -> MLXArray {
            generator.steps = 2
            let image = try generator.image(forPrompt: "a red fox in the snow", width: 256, height: 256, seed: 3)
            eval(image)
            return image
        }
        let started = Date()
        let held = try draw(try NFKMLXQwenImageGenerator.generator(directoryURL: root, residency: .staged))
        let heldSeconds = Date().timeIntervalSince(started)
        NFKMLXGPU.clearCache()
        let streamingStarted = Date()
        let streaming = try NFKMLXQwenImageGenerator.generator(directoryURL: root, residency: .streamed, budget: budget)
        XCTAssertFalse(streaming.holdsStagesResident)
        XCTAssertGreaterThan(streaming.streamedLayerCount, 0, "the transformer streams")
        XCTAssertGreaterThan(streaming.streamedTextEncoderLayerCount, 0, "the text encoder streams")
        let streamed = try draw(streaming)
        let streamedSeconds = Date().timeIntervalSince(streamingStarted)
        XCTAssertEqual(streamed.shape, [256, 256, 4])
        XCTAssertEqual(maxDifference(streamed, held), 0, "the streamed stages draw the held image")
        XCTAssertFalse(streaming.isHoldingTextEncoder || streaming.isHoldingPipeline, "a staged run holds neither stage after")
        print("VALIDATION qwen-image-2.1 streamed: \(streaming.streamedTextEncoderLayerCount) of "
              + "\(stages.encoder.layerBytes.count) decoder layers and \(streaming.streamedLayerCount) of "
              + "\(stages.pipeline.layerBytes.count) blocks streamed, "
              + String(format: "%.0f s held, %.0f s streamed, 256x256 in 2 steps with both loads", heldSeconds, streamedSeconds))
        NFKMLXGPU.clearCache()
    }
}
