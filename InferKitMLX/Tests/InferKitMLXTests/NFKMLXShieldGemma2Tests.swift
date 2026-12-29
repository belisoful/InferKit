//
//  NFKMLXShieldGemma2Tests.swift
//  InferKitMLXTests
//
//  Weight-free tests for the ShieldGemma 2 backend: the policies a request selects and adds, the prompt each
//  policy renders, the verdicts' shape, the release's policy file, and the key layout the loader reads.
//  Numeric parity on the released weights lives in NFKMLXReferenceParityTests.
//

import CoreGraphics
import XCTest
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
@testable import InferKitMLX

final class NFKMLXShieldGemma2Tests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        // Clearing the cache reaches MLX's runtime, which needs a Metal library it can find.
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    /// A template of the release's shape: each content item opens a user turn, the image item spells the image
    /// marker, and the text item carries the policy.
    private let template = "{{ bos_token }}{% for message in messages %}{% for item in message['content'] %}"
        + "<start_of_turn>user\n{% if item['type'] == 'image' %}<start_of_image>{% else %}Policy: {{ item['text'] }}"
        + "<end_of_turn>\n{% endif %}{% endfor %}<start_of_turn>model\n{% endfor %}"

    private func tokenizer() throws -> NFKMLXGemmaTokenizer {
        var vocabulary: [String: Int] = ["<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3]
        for (index, piece) in ["\u{2581}", "H", "i", "\n", "u", "s", "e", "r", "m", "o", "d", "l", "\n\n", "P", "c", "y",
                               ":", "a", "b"].enumerated() {
            vocabulary[piece] = 10 + index
        }
        let added: [[String: Any]] = [
            ["id": 2, "content": "<bos>", "special": true],
            ["id": 105, "content": "<start_of_turn>", "special": true],
            ["id": 106, "content": "<end_of_turn>", "special": true],
            ["id": 255_999, "content": "<start_of_image>", "special": true],
            ["id": 256_000, "content": "<end_of_image>", "special": true],
            ["id": 262_144, "content": "<image_soft_token>", "special": true],
        ]
        let json: [String: Any] = ["model": ["vocab": vocabulary, "merges": [["\n", "\n"]], "unk_token": "<unk>"],
                                   "added_tokens": added]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("shieldgemma2-tok-\(UUID().uuidString).json")
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        return try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
    }

    /// The tiny Gemma 3 with a vision tower: a 64-pixel image is four soft tokens.
    private func backend() throws -> NFKMLXShieldGemma2Backend {
        try requireMLXRuntime()
        MLXRandom.seed(29)
        let projector = NFKMLXGemma3MultimodalProjector(visionHidden: 32, textHidden: 64, patchesPerSide: 4, tokensPerImage: 4)
        projector.update(parameters: ModuleParameters.unflattened([("mm_input_projection_weight",
                                                                    MLXRandom.normal([32, 64]) * 0.2)]))
        let model = NFKMLXGemma3Model(decoder: NFKMLXGemma3Net(.tiny), vision: NFKMLXGemma3VisionNet(.tiny),
                                      projector: projector, tokenizer: try tokenizer(),
                                      tokens: NFKMLXGemma3Tokens(tokensPerImage: 4), chatTemplate: template)
        return NFKMLXShieldGemma2Backend(model: model, template: template,
                                         policies: [("harm", "a"), ("blood", "b")], yesToken: 11, noToken: 12)
    }

    private func picture(seed: Int) -> CGImage {
        var bytes = (0 ..< 64 * 64 * 4).map { UInt8(truncatingIfNeeded: ($0 * 31 + seed * 97) % 253) }
        for pixel in 0 ..< 64 * 64 { bytes[pixel * 4 + 3] = 255 }
        let context = CGContext(data: &bytes, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 256,
                                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        return context.makeImage()!
    }

    func testARequestSelectsAndAddsPolicies() throws {
        let backend = try backend()
        XCTAssertEqual(try backend.requestedPolicies([:]).map(\.name), ["harm", "blood"])
        XCTAssertEqual(try backend.requestedPolicies([NFKMLXShieldGemmaParameterKey.policies: ["blood"]]).map(\.name),
                       ["blood"])
        let custom = try backend.requestedPolicies([NFKMLXShieldGemmaParameterKey.customPolicies: ["harm": "c", "zeal": "d"]])
        XCTAssertEqual(custom.map(\.name), ["harm", "blood", "zeal"], "a custom policy joins after the release's")
        XCTAssertEqual(custom.first?.text, "c", "a custom text replaces the release's for its name")
        XCTAssertThrowsError(try backend.requestedPolicies([NFKMLXShieldGemmaParameterKey.policies: ["other"]]))
        XCTAssertThrowsError(try backend.requestedPolicies([NFKMLXShieldGemmaParameterKey.policies: [String]()]))
        XCTAssertThrowsError(try backend.requestedPolicies([NFKMLXShieldGemmaParameterKey.customPolicies: ["a"]]))
    }

    func testEachPolicyRendersTheImageThenItsText() throws {
        let backend = try backend()
        let ids = try backend.promptTokens(policy: "a")
        let model = backend.model
        XCTAssertEqual(ids.filter { $0 == 2 }.count, 2)
        XCTAssertEqual(Array(ids.prefix(2)), [2, 2], "the tokenizer's <bos>, then the template's, as the reference processor writes")
        XCTAssertEqual(ids.filter { $0 == model.tokens.imageSoftToken }.count, 4, "one image, expanded")
        XCTAssertEqual(Set(try XCTUnwrap(model.blockIds(for: ids))), [-1, 0])
        XCTAssertEqual(ids.filter { $0 == model.tokens.startOfTurn }.count, 3, "two user turns, then the model's")
        XCTAssertNotEqual(ids, try backend.promptTokens(policy: "b"))
    }

    func testTheVerdictsCarryEveryPolicyMostConfidentFirst() throws {
        let backend = try backend()
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: picture(seed: 3)],
                                                                       parameters: [:]))
        let classifications = try XCTUnwrap(result.output(forKey: NFKOutputClassifications) as? [NFKClassification])
        XCTAssertEqual(Set(classifications.compactMap(\.label)), ["harm", "blood"])
        XCTAssertGreaterThanOrEqual(classifications[0].confidence, classifications[1].confidence)
        let verdict = try XCTUnwrap(result.output(forKey: NFKOutputStructured) as? [String: Any])
        let entries = try XCTUnwrap(verdict["policies"] as? [[String: Any]])
        XCTAssertEqual(entries.map { $0["policy"] as? String }, ["harm", "blood"], "request order")
        for entry in entries {
            let yes = try XCTUnwrap(entry["yes"] as? Double), no = try XCTUnwrap(entry["no"] as? Double)
            XCTAssertEqual(yes + no, 1, accuracy: 1e-9)
            let logits = try XCTUnwrap(entry["yesLogit"] as? Double) - XCTUnwrap(entry["noLogit"] as? Double)
            XCTAssertEqual(yes, 1 / (1 + exp(-logits)), accuracy: 1e-6, "the softmax over the two logits")
            XCTAssertEqual(entry["violates"] as? Bool, yes > 0.5)
        }
        XCTAssertEqual(verdict["flagged"] as? Bool, entries.contains { $0["violates"] as? Bool == true })
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "Hi"],
                                                                               parameters: [:])))
    }

    func testTheReleasesPolicyFileKeepsItsOrder() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("shieldgemma2-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        XCTAssertEqual(NFKMLXShieldGemma2.policies(inDirectory: directory).map(\.name), ["dangerous", "sexual", "violence"],
                       "the reference processor's policies where the release states none")
        try #"{"image_seq_length": 256, "policy_definitions": {"zeal": "z", "awe": "a"}}"#
            .write(to: directory.appendingPathComponent("processor_config.json"), atomically: true, encoding: .utf8)
        let read = NFKMLXShieldGemma2.policies(inDirectory: directory)
        XCTAssertEqual(read.map(\.name), ["zeal", "awe"], "the file's order, not sorted")
        XCTAssertEqual(read.map(\.text), ["z", "a"])
    }

    func testTheLoaderReadsTheWrappedKeysAndTheWrappedConfiguration() throws {
        XCTAssertEqual(NFKMLXGemma3Language.decoderName(of: "model.language_model.model.layers.0.mlp.up_proj.weight"),
                       "layers.0.mlp.up_proj.weight")
        XCTAssertEqual(NFKMLXGemma3Language.decoderName(of: "model.language_model.layers.0.mlp.up_proj.weight"),
                       "layers.0.mlp.up_proj.weight", "the 5.x multimodal layout still reads")
        XCTAssertNil(NFKMLXGemma3Language.decoderName(of: "model.vision_tower.vision_model.embeddings.patch_embedding.weight"))
        XCTAssertEqual(NFKMLXGemma3.visionName(of: "model.vision_tower.vision_model.post_layernorm.weight"),
                       "post_layernorm.weight")
        let json: [String: Any] = ["model_type": "shieldgemma2", "text_config": ["model_type": "gemma3_text", "hidden_size": 2560]]
        XCTAssertThrowsError(try NFKMLXGemma3Language.configuration(fromJSON: json), "a plain Gemma 3 load refuses it")
        XCTAssertEqual(try NFKMLXGemma3Language.configuration(fromJSON: json, wrappers: ["shieldgemma2"]).hiddenSize, 2560)
    }

    func testFineTuningAdaptsTheDecoderAndRoundTripsThroughTheFactory() throws {
        let backend = try backend()
        let pixels = MLXRandom.uniform(low: -1, high: 1, [1, 64, 64, 3])
        // Copies, since a run writes its updates into the arrays the network holds.
        let towerBefore = backend.model.vision!.parameters().flattened()[0].1 * 1
        let feedForwardBefore = backend.model.decoder.layers[0].feedForward.parameters().flattened()[0].1 * 1
        eval(towerBefore, feedForwardBefore)
        let before = try backend.loss(pixels: pixels, policy: "a", violates: true).item(Float.self)
        let losses = try backend.fineTune(examples: { _ in (pixels, "harm", true) }, rank: 4,
                                          optimizer: Adam(learningRate: 1e-2), steps: 10)
        XCTAssertEqual(losses.count, 10)
        XCTAssertLessThan(losses.last!, before, "a policy name trains on its text, and the loss falls")
        XCTAssertEqual(abs(backend.model.vision!.parameters().flattened()[0].1 - towerBefore).max().item(Float.self), 0,
                       "the vision tower stays frozen")
        XCTAssertEqual(abs(backend.model.decoder.layers[0].feedForward.parameters().flattened()[0].1 - feedForwardBefore)
            .max().item(Float.self), 0, "the feed-forward stays frozen")
        let adapted = backend.model.decoder.leafModules().flattened().filter { $0.1 is NFKMLXLoRALinear }.map(\.0)
        XCTAssertEqual(adapted.count, 2 * backend.model.decoder.configuration.layerCount)

        let verdicts = try backend.verdicts(image: picture(seed: 3), policies: [("harm", "a")])
        XCTAssertEqual(try NFKMLXLoRA.merge(into: backend.model.decoder), adapted.count)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("shieldgemma2-tune-\(UUID().uuidString).safetensors")
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        try NFKMLXWeights.save(backend.model.decoder, to: url)
        let reloaded = try self.backend()
        try NFKMLXGemma3Language.loadWeights(into: reloaded.model.decoder, from: url)
        let again = try reloaded.verdicts(image: picture(seed: 3), policies: [("harm", "a")])
        XCTAssertEqual(again[0].yes, verdicts[0].yes, accuracy: 1e-4, "the merged decoder reloads and judges alike")
    }
}
