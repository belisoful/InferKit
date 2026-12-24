//
//  NFKMLXGroundingDINOTests.swift
//  InferKitMLXTests
//
//  Grounding DINO's pieces without weights: the tokenizer, the phrase mask, the processor's sizing, the
//  checkpoint names, the deformable sampler, and a pass through a small random network.
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXGroundingDINOTests: XCTestCase {

    override func setUpWithError() throws {
        try super.setUpWithError()
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private static var small: NFKMLXGroundingDINOConfiguration {
        var configuration = NFKMLXGroundingDINOConfiguration(swinEmbedDimensions: 32, swinDepths: [1, 2, 1, 1],
                                                             swinHeads: [1, 2, 4, 8], swinWindowSize: 2)
        configuration.modelDimensions = 64
        configuration.encoderLayers = 1
        configuration.decoderLayers = 2
        configuration.encoderHeads = 4
        configuration.decoderHeads = 4
        configuration.encoderFeedForward = 128
        configuration.decoderFeedForward = 128
        configuration.queries = 10
        configuration.textHidden = 32
        configuration.textLayers = 1
        configuration.textHeads = 2
        configuration.textIntermediate = 64
        configuration.textVocabulary = 1100
        configuration.textPositions = 32
        return configuration
    }

    func testTheTokenizerFollowsBertsUncasedRules() throws {
        let tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", ".", ",", "potted", "plant", "cafe", "chair", "##s", "un", "##der"]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gdino-vocab-\(UUID().uuidString).txt")
        try tokens.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }
        let tokenizer = try NFKMLXGroundingDINOTokenizer(vocabularyURL: url)

        XCTAssertEqual(tokenizer.encode("Potted  PLANT."), [2, 6, 7, 4, 3])
        XCTAssertEqual(tokenizer.encode("Café chairs,under"), [2, 8, 9, 10, 5, 11, 12, 3])
        XCTAssertEqual(tokenizer.encode("sofa"), [2, 1, 3])
        XCTAssertEqual(NFKMLXGroundingDINOTokenizer.words("a\u{4E2D}b"), ["a", "\u{4E2D}", "b"])
    }

    func testThePhraseMaskBlocksEachPhraseAndRestartsPositions() {
        let text = NFKMLXGroundingDINOText(ids: [101, 2003, 1012, 3000, 1012, 102], maxLength: 256)
        let allowed = text.attention.asType(.int32).asArray(Int32.self)
        var expected = [Int32](repeating: 0, count: 36)
        for (row, column) in [(0, 0), (1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (3, 4), (4, 3), (4, 4), (5, 5)] {
            expected[row * 6 + column] = 1
        }
        XCTAssertEqual(allowed, expected)
        XCTAssertEqual(text.positions.asArray(Int32.self), [0, 0, 1, 0, 1, 0])
        XCTAssertEqual(NFKMLXGroundingDINOText(ids: Array(repeating: 2000, count: 300), maxLength: 256).ids.dim(0), 256)
    }

    func testTheResizeFollowsTheProcessor() {
        let sizes = [(1024, 1024), (640, 480), (2000, 500), (480, 800)].map {
            NFKMLXGroundingDINOImageProcessing.resizedSize(width: $0.0, height: $0.1)
        }
        XCTAssertEqual(sizes.map(\.width), [800, 1066, 1333, 800])
        XCTAssertEqual(sizes.map(\.height), [800, 800, 333, 1333])
    }

    func testAnImageTooNarrowForTheResizeIsRefused() throws {
        for (width, height) in [(1, 2667), (4000, 1), (2, 5333)] {
            XCTAssertThrowsError(try NFKMLXGroundingDINOImageProcessing.verifyShape(width: width, height: height)) { error in
                XCTAssertTrue(error.localizedDescription.contains("shorter side"), error.localizedDescription)
            }
        }
        for (width, height) in [(1, 2665), (4000, 2), (3, 5333), (640, 480)] {
            XCTAssertNoThrow(try NFKMLXGroundingDINOImageProcessing.verifyShape(width: width, height: height))
        }
    }

    /// The release resizes to 800 on the shorter side, so the image is 32:1, which caps the longer at 1333.
    func testTheBackendReadsItsBoxThreshold() throws {
        let tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", ".", "cat"]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gdino-vocab-\(UUID().uuidString).txt")
        try tokens.joined(separator: "\n").write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }
        NFKMLXRandom.seed(43)
        let model = NFKMLXGroundingDINO(net: NFKMLXGroundingDINONet(Self.small),
                                        tokenizer: try NFKMLXGroundingDINOTokenizer(vocabularyURL: url))
        let backend = model.inferenceBackend(identifier: "tiny")
        let key = NFKMLXGroundingDINOParameterKey.boxThreshold
        XCTAssertEqual(backend.supportedParameterKeys, [key])

        func boxes(_ threshold: Double, width: Int = 256, height: Int = 8) throws -> [NFKDetection] {
            let gray = [UInt8](repeating: 120, count: width * height * 4)
            let image = try NFKMLXImageBridge.cgImage(rgba: gray, width: width, height: height, options: NFKMLXImageOptions())
            let request = NFKInferenceRequest(inputs: [NFKInputImage: image, NFKInputPrompt: "cat"],
                                              parameters: [key: threshold])
            let result = try backend.runInference(for: request)
            return try XCTUnwrap(result.output(forKey: NFKOutputDetections) as? [NFKDetection])
        }
        let every = try boxes(0)
        XCTAssertEqual(every.count, Self.small.queries, "every query passes 0")
        XCTAssertTrue(every.allSatisfy { $0.label == "cat" && $0.classIndex == 0 })
        XCTAssertEqual(try boxes(1).count, 0)
        XCTAssertThrowsError(try boxes(.nan)) { error in
            XCTAssertTrue(error.localizedDescription.contains(key), error.localizedDescription)
        }
        XCTAssertThrowsError(try boxes(0, width: 4000, height: 1), "too narrow for the resize")
    }

    func testTheCheckpointKeysReachTheNetwork() {
        let keys = [
            "model.backbone.conv_encoder.model.embeddings.patch_embeddings.projection.weight",
            "model.backbone.conv_encoder.model.encoder.layers.1.blocks.0.attention.self.relative_position_bias_table",
            "model.backbone.conv_encoder.model.encoder.layers.0.downsample.reduction.weight",
            "model.backbone.conv_encoder.model.hidden_states_norms.stage3.bias",
            "model.text_backbone.encoder.layer.0.attention.output.LayerNorm.weight",
            "model.text_backbone.embeddings.token_type_embeddings.weight",
            "model.input_proj_vision.3.0.weight", "model.input_proj_vision.1.1.bias",
            "model.encoder.layers.0.fusion_layer.vision_param",
            "model.encoder.layers.0.text_enhancer_layer.self_attn.out_proj.weight",
            "model.encoder.layers.0.deformable_layer.self_attn.sampling_offsets.bias",
            "model.decoder.layers.1.encoder_attn_text.query.weight",
            "model.decoder.reference_points_head.layers.1.weight", "model.level_embed",
            "model.query_position_embeddings.weight", "model.encoder_output_bbox_embed.layers.2.bias",
            "bbox_embed.0.layers.2.weight", "model.decoder.bbox_embed.0.layers.0.bias",
        ]
        let net = NFKMLXGroundingDINONet(Self.small)
        let names = Set(net.parameters().flattened().map(\.0))
        for key in keys {
            guard let path = NFKMLXGroundingDINONet.modulePath(key) else {
                XCTFail("\(key) maps to nothing")
                continue
            }
            XCTAssertTrue(names.contains(path), "\(key) -> \(path)")
        }
        XCTAssertNil(NFKMLXGroundingDINONet.modulePath(
            "model.backbone.conv_encoder.model.encoder.layers.0.blocks.0.attention.self.relative_position_index"))
        XCTAssertNil(NFKMLXGroundingDINONet.modulePath("bbox_embed.3.layers.0.weight"))
        XCTAssertNil(NFKMLXGroundingDINONet.modulePath("model.decoder.bbox_embed.5.layers.1.bias"))
    }

    func testTheSamplerFollowsGridSampleAtZeroPadding() {
        let (height, width) = (3, 4)
        let values = (0 ..< height * width).map { Float($0 * $0) }
        let value = MLXArray(values, [1, height * width, 1])
        let points: [(Float, Float)] = [(0.5, 0.5), (0.1, 0.9), (0.0, 0.0), (0.99, 0.2), (1.2, 0.5)]
        let grid = MLXArray(points.flatMap { [$0.0, $0.1] }, [1, points.count, 2])
        let sampled = NFKGDINODeformableAttention.sample(value, grid: grid, height: height, width: width)
            .reshaped([-1]).asArray(Float.self)
        for (index, (u, v)) in points.enumerated() {
            let x = u * Float(width) - 0.5, y = v * Float(height) - 0.5
            let (x0, y0) = (x.rounded(.down), y.rounded(.down))
            var expected: Float = 0
            for (cx, cy) in [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)] {
                guard cx >= 0, cx <= Float(width - 1), cy >= 0, cy <= Float(height - 1) else { continue }
                let weight = (1 - abs(x - cx)) * (1 - abs(y - cy))
                expected += weight * values[Int(cy) * width + Int(cx)]
            }
            XCTAssertEqual(sampled[index], expected, accuracy: 1e-4, "point \(index)")
        }
    }

    func testADetectionPassRunsOnASmallNetwork() {
        let net = NFKMLXGroundingDINONet(Self.small)
        let pixels = MLXRandom.normal([1, 64, 72, 3], key: MLXRandom.key(3))
        let image = net.imageFeatures(pixels)
        XCTAssertEqual(image.shapes.map(\.0), [8, 4, 2, 1])
        XCTAssertEqual(image.shapes.map(\.1), [9, 5, 3, 2])
        let text = NFKMLXGroundingDINOText(ids: [101, 700, 1012, 102], maxLength: 256)
        let output = net.detect(image, text: text)
        XCTAssertEqual(output.logits.shape, [10, 4])
        XCTAssertEqual(output.boxes.shape, [10, 4])
        XCTAssertEqual(output.encoderLogits.shape, [image.sources.dim(1), 4])
        XCTAssertTrue(output.logits.asArray(Float.self).allSatisfy(\.isFinite))
        let boxes = output.boxes.asArray(Float.self)
        XCTAssertTrue(boxes.allSatisfy { $0 >= 0 && $0 <= 1 })

        let ranking = MLXArray((0 ..< 10).map(Int32.init))
        let fixed = net.detect(image, text: text, ranking: ranking)
        XCTAssertEqual(fixed.logits.shape, [10, 4])
        XCTAssertEqual(fixed.encoderLogits.asArray(Float.self), output.encoderLogits.asArray(Float.self))
    }
}
