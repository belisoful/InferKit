//
//  NFKMLXEagle3DraftTests.swift
//  InferKitMLXTests
//

import XCTest
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXEagle3DraftTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func tinyTarget() -> NFKMLXLanguageNet { NFKMLXLanguage.makeNet(.tiny) }

    /// A one-layer draft over the tiny target's vocabulary, scoring every other target token.
    private func tinyDraft(layers: Int = 1, auxiliary: [Int]? = [0, 1, 2]) -> NFKMLXEagle3Draft {
        var layer = NFKMLXLanguageConfiguration.tiny
        layer.layerCount = layers
        // A draft layer is Llama's, without the per-head query and key norms the tiny configuration carries.
        layer.normalizesQueryAndKey = false
        let configuration = NFKMLXEagle3Configuration(
            layer: layer, draftVocabularySize: 256, targetHiddenSize: layer.hiddenSize, auxiliaryLayers: auxiliary,
            normBeforeResidual: true, normBeforeFusion: false, normsEachFusedState: false, carriesNormalizedState: false,
            proposalsPerRound: nil)
        return NFKMLXEagle3Draft(configuration, targetIds: (0 ..< 256).map { Int32(2 * $0) })
    }

    private func greedy(_ maxTokens: Int, draftTokens: Int = 4) -> NFKMLXGenerationOptions {
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = maxTokens
        options.draftTokens = draftTokens
        return options
    }

    func testGreedyEagleDecodingMatchesPlainDecoding() throws {
        try requireMLXRuntime()
        let target = tinyTarget()
        let prompt = [3, 17, 42, 8]
        let plain = target.generate(prompt: prompt, options: greedy(24))
        for (layers, draftTokens) in [(1, 4), (2, 3), (1, 1)] {
            var report = NFKMLXSpeculativeReport()
            let drafted = target.generate(prompt: prompt, options: greedy(24, draftTokens: draftTokens),
                                          eagleDraft: tinyDraft(layers: layers), report: &report)
            XCTAssertEqual(drafted, plain, "\(layers) draft layers, \(draftTokens) proposals")
            XCTAssertGreaterThan(report.rounds, 0)
            XCTAssertEqual(report.proposed, report.rounds * draftTokens)
        }
    }

    func testAPenalizedEagleRunMatchesThePenalizedPlainRun() throws {
        try requireMLXRuntime()
        let target = tinyTarget()
        let prompt = [3, 17, 42, 8]
        // A penalty this large moves a greedy run off any token it holds, whatever the seed.
        var options = greedy(24)
        options.repetitionPenalty = 1000
        let plain = target.generate(prompt: prompt, options: options)
        XCTAssertNotEqual(target.generate(prompt: prompt, options: greedy(24)), plain, "the penalty moves this run")
        var report = NFKMLXSpeculativeReport()
        XCTAssertEqual(target.generate(prompt: prompt, options: options, eagleDraft: tinyDraft(), report: &report), plain)
        XCTAssertGreaterThan(report.rounds, 0)
    }

    func testEagleDecodingHonorsStopsAndTheHandler() throws {
        try requireMLXRuntime()
        let target = tinyTarget()
        let draft = tinyDraft()
        let plain = target.generate(prompt: [7], options: greedy(12))
        var report = NFKMLXSpeculativeReport()
        var stopping = greedy(12)
        stopping.stopTokens = [plain[0]]
        XCTAssertTrue(target.generate(prompt: [7], options: stopping, eagleDraft: draft, report: &report).isEmpty)
        if let later = plain.indices.dropFirst().first(where: { !plain[..<$0].contains(plain[$0]) }) {
            stopping.stopTokens = [plain[later]]
            XCTAssertEqual(target.generate(prompt: [7], options: stopping, eagleDraft: draft, report: &report),
                           Array(plain.prefix(later)))
        }
        var seen = 0
        let cut = target.generate(prompt: [7], options: greedy(12), eagleDraft: draft, report: &report) { _ in
            seen += 1
            return seen < 3
        }
        XCTAssertEqual(cut, Array(plain.prefix(3)))
    }

    func testEagleDecodingReusesAPromptCache() throws {
        try requireMLXRuntime()
        let target = tinyTarget()
        let draft = tinyDraft()
        let promptCache = NFKMLXPromptCache(layerCount: target.configuration.layerCount)
        let first = [3, 17, 42, 8]
        var report = NFKMLXSpeculativeReport()
        let reply = target.generate(prompt: first, options: greedy(6), eagleDraft: draft, promptCache: promptCache,
                                    report: &report)
        XCTAssertEqual(reply, target.generate(prompt: first, options: greedy(6)))
        let second = first + reply + [91, 5]
        let continued = target.generate(prompt: second, options: greedy(6), eagleDraft: draft,
                                        promptCache: promptCache, report: &report)
        XCTAssertEqual(continued, target.generate(prompt: second, options: greedy(6)))
    }

    func testSampledEagleDecodingStaysInTheTargetVocabulary() throws {
        try requireMLXRuntime()
        let target = tinyTarget()
        var options = greedy(16)
        options.temperature = 0.8
        options.topP = 0.9
        options.seed = 3
        var report = NFKMLXSpeculativeReport()
        let produced = target.generate(prompt: [3, 17], options: options, eagleDraft: tinyDraft(), report: &report)
        XCTAssertEqual(produced.count, 16)
        XCTAssertTrue(produced.allSatisfy { $0 >= 0 && $0 < target.configuration.vocabularySize })
    }

    func testTheDraftMapsItsVocabularyToTheTargets() throws {
        try requireMLXRuntime()
        let draft = tinyDraft()
        var row = [Float](repeating: 0, count: 256)
        row[37] = 5
        let logits = MLXArray(row)
        XCTAssertEqual(draft.targetToken(ofDraftLogits: logits), 74)
        let spread = draft.targetLogits(ofDraftLogits: logits).asArray(Float.self)
        XCTAssertEqual(spread.count, NFKMLXLanguageConfiguration.tiny.vocabularySize)
        XCTAssertEqual(spread[74], 5)
        XCTAssertEqual(spread[2], 0)
        XCTAssertEqual(spread[3], -.infinity)
    }

    func testCaptureReturnsTheStatesEnteringEachLayer() throws {
        try requireMLXRuntime()
        let target = tinyTarget()
        let tokens = MLXArray([3, 17, 42, 8].map { Int32($0) }).reshaped([1, 4])
        let states = target.layerStates(tokens, normalizesLast: false)
        let pass = target.hiddenStates(fromEmbeddings: target.embed(tokens), cache: nil, capturing: [2, 0, 1])
        XCTAssertEqual(pass.captured.count, 3)
        for (captured, layer) in zip(pass.captured, [2, 0, 1]) {
            XCTAssertTrue(allClose(captured, states[layer], atol: 1e-5).item(Bool.self), "layer \(layer)")
        }
        XCTAssertTrue(allClose(pass.hidden, target.model.norm(states[2]), atol: 1e-5).item(Bool.self))
    }

    func testTheConfigurationReadsTheSpeculatorsLayout() throws {
        let json: [String: Any] = [
            "architectures": ["Eagle3Speculator"], "speculators_model_type": "eagle3", "draft_vocab_size": 32000,
            "norm_before_residual": true, "target_hidden_size": NSNull(),
            "transformer_layer_config": [
                "model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 5120,
                "num_hidden_layers": 1, "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128,
                "intermediate_size": 17408, "vocab_size": 151936, "rope_theta": 1_000_000, "rms_norm_eps": 1e-6,
                "max_position_embeddings": 40960, "tie_word_embeddings": false,
            ] as [String: Any],
        ]
        let configuration = try NFKMLXEagle3Draft.configuration(fromJSON: json)
        XCTAssertEqual(configuration.draftVocabularySize, 32000)
        XCTAssertEqual(configuration.targetHiddenSize, 5120)
        XCTAssertEqual(configuration.layer.vocabularySize, 151936)
        XCTAssertEqual(configuration.layer.layerCount, 1)
        XCTAssertTrue(configuration.normBeforeResidual)
        XCTAssertFalse(configuration.normBeforeFusion)
        XCTAssertEqual(configuration.auxiliaryLayers(targetLayerCount: 40), [2, 20, 37])
        XCTAssertNil(configuration.proposalsPerRound)
        XCTAssertEqual(configuration.auxiliaryLayers(targetLayerCount: 64), [2, 32, 61])

        var published = json
        published["speculators_config"] = ["proposal_methods": [["proposal_type": "greedy", "speculative_tokens": 3]]]
        XCTAssertEqual(try NFKMLXEagle3Draft.configuration(fromJSON: published).proposalsPerRound, 3)

        var named = json
        named["eagle_aux_hidden_state_layer_ids"] = [2, 30, 57]
        XCTAssertEqual(try NFKMLXEagle3Draft.configuration(fromJSON: named).auxiliaryLayers(targetLayerCount: 60),
                       [2, 30, 57])
        named["eagle_aux_hidden_state_layer_ids"] = [2, 30]
        XCTAssertThrowsError(try NFKMLXEagle3Draft.configuration(fromJSON: named))
    }

    func testReleaseKeysMapToTheDraftModule() {
        let cases: [(String, String?)] = [
            ("layers.0.self_attn.q_proj.weight", "first_layer.self_attn.q_proj.weight"),
            ("layers.0.hidden_norm.weight", "first_layer.hidden_norm.weight"),
            ("midlayer.input_layernorm.weight", "first_layer.input_layernorm.weight"),
            ("layers.2.mlp.down_proj.weight", "layers.1.mlp.down_proj.weight"),
            ("model.embed_tokens.weight", "embed_tokens.weight"),
            ("fc.weight", "fc.weight"), ("lm_head.weight", "lm_head.weight"), ("norm.weight", "norm.weight"),
            ("d2t", nil), ("t2d", nil),
        ]
        for (key, expected) in cases {
            XCTAssertEqual(NFKMLXEagle3Draft.moduleKey(ofReleaseKey: key), expected, key)
        }
    }

    func testTheDraftRefusesAMismatchedTarget() throws {
        try requireMLXRuntime()
        XCTAssertNoThrow(try tinyDraft().verifyFits(tinyTarget()))
        XCTAssertThrowsError(try tinyDraft(auxiliary: [0, 1, 3]).verifyFits(tinyTarget()))
        XCTAssertThrowsError(try tinyDraft(auxiliary: nil).verifyFits(tinyTarget()),
                             "the default reads layer L − 3, which a two-layer target lacks")
        var wide = NFKMLXLanguageConfiguration.tiny
        wide.vocabularySize = 1024
        XCTAssertThrowsError(try tinyDraft().verifyFits(NFKMLXLanguage.makeNet(wide)))
    }

    func testADraftReleaseLoadsBesideItsTarget() throws {
        try requireMLXRuntime()
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("eagle3-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = tinyDraft()
        var arrays = [String: MLXArray]()
        for (key, value) in source.parameters().flattened() {
            arrays[key.hasPrefix("first_layer.") ? "layers.0." + key.dropFirst("first_layer.".count) : key] = value
        }
        // Each draft id's offset to its target id: draft id i is target id 2i.
        arrays["d2t"] = MLXArray((0 ..< 256).map { Int64($0) })
        arrays["t2d"] = MLXArray((0 ..< 512).map { $0 % 2 == 0 })
        try MLX.save(arrays: arrays, url: directory.appendingPathComponent("model.safetensors"))
        let tiny = NFKMLXLanguageConfiguration.tiny
        let config: [String: Any] = [
            "architectures": ["Eagle3Speculator"], "speculators_model_type": "eagle3", "draft_vocab_size": 256,
            "norm_before_residual": true, "eagle_aux_hidden_state_layer_ids": [0, 1, 2],
            "transformer_layer_config": [
                "model_type": "llama", "hidden_size": tiny.hiddenSize, "num_hidden_layers": 1,
                "num_attention_heads": tiny.headCount, "num_key_value_heads": tiny.keyValueHeadCount,
                "head_dim": tiny.headDimensions, "intermediate_size": tiny.intermediateSize,
                "vocab_size": tiny.vocabularySize, "rope_theta": tiny.ropeTheta, "rms_norm_eps": tiny.rmsEpsilon,
            ] as [String: Any],
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))

        XCTAssertTrue(NFKMLXEagle3Draft.isRelease(at: directory))
        let target = tinyTarget()
        let loaded = try NFKMLXLanguage.loadedEagleDraft(at: directory, precision: .float32, target: target)
        XCTAssertEqual(loaded.targetToken(ofDraftLogits: MLXArray((0 ..< 256).map { Float($0 == 9 ? 1 : 0) })), 18)
        let tokens = MLXArray([Int32(3), 17]).reshaped([1, 2])
        let states = MLXRandom.normal([1, 2, 3 * tiny.hiddenSize])
        let expected = source(tokens: tokens, states: states, cache: source.makeCache(window: nil))
        let actual = loaded(tokens: tokens, states: states, cache: loaded.makeCache(window: nil))
        XCTAssertTrue(allClose(actual.logits, expected.logits, atol: 1e-5).item(Bool.self))
        XCTAssertTrue(allClose(actual.carried, expected.carried, atol: 1e-5).item(Bool.self))
    }
}
