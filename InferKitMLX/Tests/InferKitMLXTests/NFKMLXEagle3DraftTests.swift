//
//  NFKMLXEagle3DraftTests.swift
//  InferKitMLXTests
//

import XCTest
import InferKit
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

    /// A one-layer draft over the tiny target's vocabulary, scoring every other target token; with `parallel`, a
    /// P-EAGLE draft reading that token at the positions it drafts in parallel.
    private func tinyDraft(layers: Int = 1, auxiliary: [Int]? = [0, 1, 2], vocabularySize: Int? = nil,
                           parallel: Int? = nil) -> NFKMLXEagle3Draft {
        var layer = NFKMLXLanguageConfiguration.tiny
        layer.layerCount = layers
        layer.vocabularySize = vocabularySize ?? layer.vocabularySize
        // A draft layer is Llama's, without the per-head query and key norms the tiny configuration carries.
        layer.normalizesQueryAndKey = false
        let configuration = NFKMLXEagle3Configuration(
            layer: layer, draftVocabularySize: 256, targetHiddenSize: layer.hiddenSize, auxiliaryLayers: auxiliary,
            normBeforeResidual: true, normBeforeFusion: false, normsEachFusedState: false, carriesNormalizedState: false,
            proposalsPerRound: nil, parallelDraftToken: parallel)
        let draftIds = Swift.min(256, layer.vocabularySize / 2)
        var configured = configuration
        configured.draftVocabularySize = draftIds
        let draft = NFKMLXEagle3Draft(configured, targetIds: (0 ..< draftIds).map { Int32(2 * $0) })
        if parallel != nil {
            draft.update(parameters: ModuleParameters.unflattened([("mask_hidden",
                                                                    MLXRandom.normal([1, 1, 3 * layer.hiddenSize]))]))
        }
        return draft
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

    func testParallelDraftingMatchesPlainDecoding() throws {
        try requireMLXRuntime()
        MLXRandom.seed(5)
        let target = tinyTarget()
        let prompt = [3, 17, 42, 8]
        let plain = target.generate(prompt: prompt, options: greedy(24))
        for (layers, draftTokens) in [(1, 4), (2, 3), (1, 1)] {
            let draft = tinyDraft(layers: layers, parallel: 500)
            let (tokens, states) = draft.parallelInputs(depths: 2)
            XCTAssertEqual(tokens, [500, 500])
            XCTAssertEqual(states.shape, [1, 2, 3 * NFKMLXLanguageConfiguration.tiny.hiddenSize])
            var report = NFKMLXSpeculativeReport()
            let drafted = target.generate(prompt: prompt, options: greedy(24, draftTokens: draftTokens),
                                          eagleDraft: draft, report: &report)
            XCTAssertEqual(drafted, plain, "\(layers) draft layers, \(draftTokens) proposals")
            XCTAssertEqual(report.proposed, report.rounds * draftTokens)
        }
        var sampling = greedy(16)
        sampling.temperature = 0.8
        sampling.seed = 3
        var report = NFKMLXSpeculativeReport()
        let sampled = target.generate(prompt: [3, 17], options: sampling, eagleDraft: tinyDraft(parallel: 500),
                                      report: &report)
        XCTAssertEqual(sampled.count, 16)
    }

    func testGemmaEagleDraftingMatchesTheDecodersGreedyRun() throws {
        try requireMLXRuntime()
        MLXRandom.seed(11)
        let net = NFKMLXGemmaLanguage.makeNet(.sharedKeyValueTiny)
        eval(net)
        let prompt = [5, 17, 42, 8, 99]
        var sequence = prompt
        for _ in 0 ..< 20 {
            let logits = net(MLXArray(sequence.map { Int32($0) }).reshaped([1, sequence.count]))
            sequence.append(argMax(logits[0, -1]).item(Int.self))
        }
        let plain = Array(sequence.dropFirst(prompt.count))
        let vocabulary = net.configuration.vocabularySize
        for draft in [tinyDraft(auxiliary: [0, 1, 2], vocabularySize: vocabulary),
                      tinyDraft(auxiliary: [0, 1, 2], vocabularySize: vocabulary, parallel: 100)] {
            XCTAssertNoThrow(try draft.verifyFits(vocabularySize: vocabulary, hiddenSize: net.configuration.hiddenSize,
                                                  layerCount: net.configuration.layerCount))
            for proposals in [1, 4] {
                var report = NFKMLXSpeculativeReport()
                let drafted = try NFKGemmaEagleDraft(draft: draft, net: net).generate(
                    prompt: prompt, verify: {}, proposals: proposals, sampling: NFKMLXStepSampling(release: nil), limit: plain.count,
                    seed: nil, stops: [], report: &report)
                XCTAssertEqual(drafted, plain, "\(proposals) proposals")
                XCTAssertGreaterThan(report.rounds, 0)
            }
        }
    }

    /// A tiny Gemma decoder of 128 tokens with an EAGLE-3 draft beside it, a backend that decodes alone, and one
    /// that drafts. The tokenizer's `<eos>` and `<unk>` lie past the decoder's 128 ids, so no run ends early, and
    /// every id the decoder writes is a letter, the space, or its number in brackets (``replyTokens(_:)``).
    private func gemmaBackends() throws -> (plain: NFKMLXGemmaBackend, drafted: NFKMLXGemmaBackend) {
        MLXRandom.seed(37)
        var c = NFKMLXGemmaConfiguration.sharedKeyValueTiny
        c.vocabularySize = 128
        c.perLayerVocabularySize = 128
        let net = NFKMLXGemmaLanguage.makeNet(c)
        let draft = tinyDraft(auxiliary: [0, 1, 2], vocabularySize: 128)
        eval(net, draft)
        let markers = ["<eos>": 200]
        var vocabulary = markers
        vocabulary["<unk>"] = 201
        vocabulary["\u{2581}"] = 4
        for (index, letter) in "abcdefghijklmnopqrstuvwxyz".enumerated() {
            vocabulary[String(letter)] = 5 + index
        }
        for id in Array(0 ..< 4) + Array(31 ..< 128) {
            vocabulary["[\(id)]"] = id
        }
        let json: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocabulary, "merges": [] as [Any], "unk_token": "<unk>"],
            "added_tokens": markers.map { ["content": $0.key, "id": $0.value, "special": true] as [String: Any] },
        ]
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("gemma-eagle-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("tokenizer.json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        let tokenizer = try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
        let plain = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "gemma")
        let drafted = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "gemma",
                                         cached: NFKMLXGemmaLanguage.cachedGeneration(net),
                                         eagle: NFKGemmaEagleDraft(draft: draft, net: net))
        return (plain, drafted)
    }

    /// The tokens of a reply from ``gemmaBackends()``: each bracketed number, letter, or space.
    private func replyTokens(_ text: String) throws -> [String] {
        let tokens = text.matches(of: try Regex(#"\[\d+\]|[a-z]| "#)).map { String(text[$0.range]) }
        XCTAssertEqual(tokens.joined(), text, "every piece of \(text) is a token")
        return tokens
    }

    // The request's repetition penalty reaches the drafted run through the backend's sampling.
    func testAPenalizedGemmaEagleReplyIsThePenalizedPlainOne() throws {
        try requireMLXRuntime()
        let (plain, drafted) = try gemmaBackends()
        XCTAssertTrue(drafted.hasDraftModel)
        // A penalty this large moves a greedy run off any token it holds, whatever the seed.
        let parameters: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 12,
                                         NFKParameterRepetitionPenalty: 1000]
        let inputs: [String: Any] = [NFKInputPrompt: "the quiet harbour"]
        let expected = try NFKMLXReplyControlTestSupport.reply(plain, inputs, parameters)
        let reply = try NFKMLXReplyControlTestSupport.reply(drafted, inputs, parameters)
        XCTAssertEqual(expected.tokens, 12, "the plain reply runs to its limit")
        XCTAssertEqual(try replyTokens(expected.text).count, 12)
        XCTAssertEqual(reply.text, expected.text)
        XCTAssertEqual(reply.tokens, expected.tokens)
        XCTAssertGreaterThan(drafted.lastSpeculativeReport.rounds, 0)
        var unpenalized = parameters
        unpenalized[NFKParameterRepetitionPenalty] = nil
        let free = try NFKMLXReplyControlTestSupport.reply(plain, inputs, unpenalized)
        XCTAssertEqual(free.tokens, 12, "the unpenalized reply runs to its limit")
        XCTAssertNotEqual(Array(try replyTokens(free.text).dropFirst()), Array(try replyTokens(expected.text).dropFirst()),
                          "the penalty moves this run after its first token")
    }

    // The backend's token observer reaches the drafted run: a stop sequence ends the greedy drafted reply where it
    // ends the plain one, and a job reports the reply as it generates. The penalty keeps the reply's tokens apart,
    // so a token from its second half names a stop the run reaches after drafting rounds.
    func testAGemmaEagleReplyStopsAndStreamsAsThePlainOne() throws {
        try requireMLXRuntime()
        let (plain, drafted) = try gemmaBackends()
        let parameters: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 16,
                                         NFKParameterRepetitionPenalty: 1000]
        let inputs: [String: Any] = [NFKInputPrompt: "the quiet harbour"]
        let whole = try NFKMLXReplyControlTestSupport.reply(plain, inputs, parameters)
        XCTAssertEqual(whole.tokens, 16, "the plain reply runs to its limit")
        XCTAssertEqual(try replyTokens(whole.text).count, 16)
        XCTAssertEqual(try NFKMLXReplyControlTestSupport.reply(drafted, inputs, parameters).text, whole.text)
        let names = whole.text.matches(of: try Regex(#"\[\d+\]"#)).map { String(whole.text[$0.range]) }
        let stop = try XCTUnwrap(names.dropFirst(names.count / 2).first { whole.text.components(separatedBy: $0).count == 2 },
                                 "the reply \(whole.text) names a token once in its second half")
        var stopping = parameters
        stopping[NFKParameterStopSequences] = [stop]
        let expected = try NFKMLXReplyControlTestSupport.reply(plain, inputs, stopping)
        let reply = try NFKMLXReplyControlTestSupport.reply(drafted, inputs, stopping)
        XCTAssertLessThan(try XCTUnwrap(expected.tokens), try XCTUnwrap(whole.tokens), "the stop ends the plain run early")
        XCTAssertEqual(reply.text, expected.text)
        XCTAssertEqual(reply.tokens, expected.tokens)
        XCTAssertEqual(reply.finish, NFKFinishReasonStop)
        XCTAssertGreaterThan(drafted.lastSpeculativeReport.rounds, 0)
        try NFKMLXReplyControlTestSupport.checkJob("gemma eagle", drafted, inputs, parameters)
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

    func testTheConfigurationReadsAPEagleRelease() throws {
        let json: [String: Any] = [
            "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 2880, "num_hidden_layers": 4,
            "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 64, "intermediate_size": 14336,
            "vocab_size": 201088, "draft_vocab_size": 201088, "ptd_token_id": 201020, "rms_norm_eps": 1e-5,
            "rope_theta": 500_000, "max_position_embeddings": 131072, "tie_word_embeddings": false,
            "rope_scaling": ["rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                             "original_max_position_embeddings": 8192] as [String: Any],
        ]
        let configuration = try NFKMLXEagle3Draft.configuration(fromJSON: json)
        XCTAssertEqual(configuration.parallelDraftToken, 201020)
        XCTAssertEqual(configuration.draftVocabularySize, 201088)
        XCTAssertEqual(configuration.targetHiddenSize, 2880)
        XCTAssertEqual(configuration.layer.layerCount, 4)
        XCTAssertFalse(configuration.normBeforeResidual)
        XCTAssertEqual(configuration.auxiliaryLayers(targetLayerCount: 24), [2, 12, 21])
        XCTAssertNil(try NFKMLXEagle3Draft.configuration(fromJSON: ["speculators_model_type": "eagle3",
            "draft_vocab_size": 32000, "transformer_layer_config": json] as [String: Any]).parallelDraftToken)

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("peagle-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try JSONSerialization.data(withJSONObject: json).write(to: directory.appendingPathComponent("config.json"))
        XCTAssertTrue(NFKMLXEagle3Draft.isRelease(at: directory))
    }

    func testReleaseKeysMapToTheDraftModule() {
        let cases: [(String, String?)] = [
            ("layers.0.self_attn.q_proj.weight", "first_layer.self_attn.q_proj.weight"),
            ("layers.0.hidden_norm.weight", "first_layer.hidden_norm.weight"),
            ("midlayer.input_layernorm.weight", "first_layer.input_layernorm.weight"),
            ("mask_hidden", "mask_hidden"),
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
