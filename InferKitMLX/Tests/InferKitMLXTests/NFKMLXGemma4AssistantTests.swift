//
//  NFKMLXGemma4AssistantTests.swift
//  InferKitMLXTests
//
//  The Gemma 4 multi-token-prediction drafter: its configuration reader, its window and centroid head, the
//  keys and values a round reads, greedy drafted generation equal to the target's own, and the released E2B
//  drafter against transformers' assisted generation.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXGemma4AssistantTests: XCTestCase {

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

    /// The shared-key-value geometry at 128 tokens and a window of 4, far shorter than the prompts.
    private var target: NFKMLXGemmaConfiguration {
        var c = NFKMLXGemmaConfiguration.sharedKeyValueTiny
        c.vocabularySize = 128
        c.perLayerVocabularySize = 128
        c.slidingWindow = 4
        return c
    }

    private func drafter(orderedEmbeddings: Bool, proposals: Int = 3) -> NFKMLXGemma4AssistantNet {
        let text = NFKMLXGemmaConfiguration(
            hiddenSize: 32, layerCount: 2, intermediateSize: 48, vocabularySize: 128, headCount: 2,
            keyValueHeadCount: 2, headDimensions: 16, globalHeadDimensions: 32, slidingWindow: 4,
            perLayerInputSize: 0, sharedKeyValueLayers: 2, sharedLayerIntermediateSize: 48, finalLogitSoftcap: 0,
            layerTypes: [.sliding, .full])
        return NFKMLXGemma4AssistantNet(NFKMLXGemma4AssistantConfiguration(
            text: text, backboneHiddenSize: 64, usesOrderedEmbeddings: orderedEmbeddings, centroidCount: 8,
            centroidTopK: 2, proposals: proposals))
    }

    /// A Gemma tokenizer over the lowercase letters; with `writesEveryId`, every other id writes its number, so a
    /// reply's text names its tokens.
    private func tokenizer(writesEveryId: Bool = false) throws -> NFKMLXGemmaTokenizer {
        let markers = ["<eos>": 1, "<bos>": 2]
        var vocabulary = markers
        vocabulary["<unk>"] = 3
        vocabulary["\u{2581}"] = 4
        for (index, letter) in "abcdefghijklmnopqrstuvwxyz".enumerated() {
            vocabulary[String(letter)] = 5 + index
        }
        if writesEveryId {
            for id in [0] + Array(31 ..< 128) {
                vocabulary["[\(id)]"] = id
            }
        }
        let json: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocabulary, "merges": [] as [Any], "unk_token": "<unk>"],
            "added_tokens": markers.map { ["content": $0.key, "id": $0.value, "special": true] as [String: Any] },
        ]
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("gemma4-assistant-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("tokenizer.json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        return try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
    }

    func testTheSlidingLayersReadTheLastWindowAndOne() throws {
        try requireMLXRuntime()
        XCTAssertNil(NFKMLXGemma4AssistantNet.windowMask(keys: 5, window: 4))
        let mask = try XCTUnwrap(NFKMLXGemma4AssistantNet.windowMask(keys: 8, window: 4)).reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(mask.map { $0 == 0 }, [false, false, false, true, true, true, true, true])
    }

    // After a verifying pass whose new positions start at 10, the full layer's keys run to the sequence's length
    // and the sliding layer's start `window` − 1 positions before 10, as the reference's caches return them.
    func testARoundReadsTheKeysAndValuesTheReferencesCachesReturn() throws {
        try requireMLXRuntime()
        let keys = MLXArray(Array(0 ..< Int32(16))).reshaped([1, 1, 16, 1]).asType(.float32)
        let pass: [NFKMLXGemmaAttentionKind: (keys: MLXArray, values: MLXArray)] = [.full: (keys, keys), .sliding: (keys, keys)]
        let cut = NFKMLXGemma4AssistedDrafting.shared(pass, length: 13, firstNew: 10, window: 4)
        XCTAssertEqual(try XCTUnwrap(cut[.full]).keys.reshaped([-1]).asArray(Float.self), (0 ..< 13).map(Float.init))
        XCTAssertEqual(try XCTUnwrap(cut[.sliding]).keys.reshaped([-1]).asArray(Float.self), (7 ..< 16).map(Float.init),
                       "past the sequence's length the cut keeps what the pass computed")
        let prompt = NFKMLXGemma4AssistedDrafting.shared(pass, length: 9, firstNew: 0, window: 4)
        XCTAssertEqual(try XCTUnwrap(prompt[.sliding]).keys.dim(2), 9)
    }

    // A round verified through the cache, after an earlier round's rejected proposals rolled back out of it, reads
    // what a pass over the whole sequence computes: the rows of its new positions, and the keys and values cut as
    // the reference's caches return them, the sliding layer's past its window.
    func testACachedRoundReadsWhatAWholePassComputes() throws {
        try requireMLXRuntime()
        MLXRandom.seed(41)
        let net = NFKMLXGemmaLanguage.makeNet(target)
        eval(net)
        let c = net.configuration
        func input(_ sequence: [Int]) -> MLXArray { MLXArray(sequence.map(Int32.init)).reshaped([1, sequence.count]) }
        let cache = NFKMLXGemma3Cache(layerCount: c.layerCount, slidingWindow: c.slidingWindow)
        let prompt = [2, 17, 23, 40, 9, 61, 5, 88]
        _ = net.assistedPass(input(prompt), cache: cache)
        _ = net.assistedPass(input([30, 12, 7, 99]), cache: cache)
        XCTAssertTrue(cache.rollback(by: 2, kinds: Array(c.layerTypes.prefix(c.firstSharedLayer))),
                      "the two rejected proposals roll back")
        let held = prompt + [30, 12]
        let round = [64, 44, 3]
        let cached = net.assistedPass(input(round), cache: cache)
        let whole = net.assistedPass(input(held + round))
        let newRows = held.count ..< (held.count + round.count)
        XCTAssertLessThan(abs(cached.logits - whole.logits[newRows]).max().item(Float.self), 1e-4, "the new rows' logits")
        XCTAssertLessThan(abs(cached.hidden - whole.hidden[newRows]).max().item(Float.self), 1e-4, "the new rows' hidden state")
        let length = held.count + 2
        let fromCache = NFKMLXGemma4AssistedDrafting.shared(cached.shared, length: length, firstNew: 0, window: c.slidingWindow)
        let fromWhole = NFKMLXGemma4AssistedDrafting.shared(whole.shared, length: length, firstNew: held.count,
                                                            window: c.slidingWindow)
        for kind in [NFKMLXGemmaAttentionKind.full, .sliding] {
            let read = try XCTUnwrap(fromCache[kind]), expected = try XCTUnwrap(fromWhole[kind])
            XCTAssertEqual(read.keys.shape, expected.keys.shape, "\(kind)")
            XCTAssertLessThan(abs(read.keys - expected.keys).max().item(Float.self), 1e-4, "\(kind) keys")
            XCTAssertLessThan(abs(read.values - expected.values).max().item(Float.self), 1e-4, "\(kind) values")
        }
    }

    func testTheCentroidHeadScoresTheBestCentroidsTokens() throws {
        try requireMLXRuntime()
        MLXRandom.seed(5)
        let head = NFKGemma4CentroidHead(hidden: 4, centroidCount: 4, vocabularySize: 12, topK: 2)
        head.tokenOrdering = MLXArray([Int32(11), 0, 5, 1, 2, 3, 4, 6, 7, 8, 9, 10]).reshaped([4, 3])
        try head.update(parameters: ModuleParameters.unflattened([
            "centroids.weight": MLXArray([Float(1), 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]).reshaped([4, 4])]),
                        verify: .none)
        let table = Embedding(embeddingCount: 12, dimensions: 4)
        let hidden = MLXArray([Float(3), 0, 2, -1])
        let logits = head(hidden, table: table, vocabularySize: 12).asArray(Float.self)
        let selected = [11, 0, 5, 4, 6, 7]
        let rows = table.weight.asArray(Float.self)
        let expected = selected.map { token in (0 ..< 4).reduce(Float(0)) { $0 + rows[token * 4 + $1] * hidden.asArray(Float.self)[$1] } }
        for (token, value) in zip(selected, expected) {
            XCTAssertEqual(logits[token], value, accuracy: 1e-5)
        }
        let fill = expected.min()! - 1
        for token in Set(0 ..< 12).subtracting(selected) {
            XCTAssertEqual(logits[token], fill, accuracy: 1e-5)
        }
    }

    // Each round's proposals are kept only where they are the target's argmax, so the drafted reply is the
    // target's greedy reply whatever the drafter's weights, with either head.
    func testGreedyDraftedGenerationIsTheTargetsGreedyReply() throws {
        try requireMLXRuntime()
        for ordered in [false, true] {
            MLXRandom.seed(31)
            let net = NFKMLXGemmaLanguage.makeNet(target)
            let draft = drafter(orderedEmbeddings: ordered)
            eval(net, draft)
            let prompt = [2, 17, 23, 40, 9, 61, 5, 88, 12, 30]
            var plain = prompt
            for _ in 0 ..< 12 {
                let input = MLXArray(plain.map(Int32.init)).reshaped([1, plain.count])
                plain.append(net(input)[0, plain.count - 1].argMax().item(Int.self))
            }
            var report = NFKMLXSpeculativeReport()
            var rounds = [[Int]]()
            let produced = try NFKMLXGemma4AssistedDrafting.generate(
                prompt: prompt,
                assistant: NFKGemma4AssistedDraft(net: draft, configuration: net.configuration, makeCache: net.makeCache,
                                                  target: { net.assistedPass($0, cache: $1) }, embed: { net.embed($0) }),
                verify: {}, proposals: 3, sampling: NFKMLXStepSampling(release: nil), limit: 12, seed: nil, stops: [],
                report: &report, onProposals: { rounds.append($0) })
            XCTAssertEqual(produced, Array(plain[prompt.count...]), "ordered embeddings \(ordered)")
            XCTAssertEqual(report.rounds, rounds.count)
            XCTAssertTrue(rounds.allSatisfy { $0.count <= 3 })
            XCTAssertEqual(report.proposed, rounds.map(\.count).reduce(0, +))
        }
    }

    // The drafter proposes from its own rows, and the target's rows take the penalty.
    func testAPenalizedDraftedReplyIsThePlainOne() throws {
        try requireMLXRuntime()
        MLXRandom.seed(31)
        let net = NFKMLXGemmaLanguage.makeNet(target)
        let draft = drafter(orderedEmbeddings: false)
        eval(net, draft)
        let assistant = NFKGemma4AssistedDraft(net: draft, configuration: net.configuration, makeCache: net.makeCache,
                                               target: { net.assistedPass($0, cache: $1) }, embed: { net.embed($0) })
        let tokenizer = try tokenizer(writesEveryId: true)
        let plain = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "gemma")
        let drafted = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "gemma",
                                         cached: NFKMLXGemmaLanguage.cachedGeneration(net), assistant: assistant)
        // A penalty this large moves a greedy run off any token it holds, whatever the seed.
        let parameters: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 12,
                                         NFKParameterRepetitionPenalty: 1000]
        let inputs: [String: Any] = [NFKInputPrompt: "the quiet harbour"]
        let expected = try NFKMLXReplyControlTestSupport.reply(plain, inputs, parameters)
        let reply = try NFKMLXReplyControlTestSupport.reply(drafted, inputs, parameters)
        XCTAssertEqual(reply.text, expected.text)
        XCTAssertEqual(reply.tokens, expected.tokens)
        XCTAssertGreaterThan(drafted.lastSpeculativeReport.rounds, 0)
        var unpenalized = parameters
        unpenalized[NFKParameterRepetitionPenalty] = nil
        XCTAssertNotEqual(try NFKMLXReplyControlTestSupport.reply(plain, inputs, unpenalized).text, expected.text,
                          "the penalty moves this run")
    }

    func testTheDrafterRefusesALoopedDecoder() throws {
        try requireMLXRuntime()
        MLXRandom.seed(29)
        var c = target
        c.layerCount = 6
        c.layerTypes = (0 ..< 6).map { $0 % 2 == 1 ? .full : .sliding }
        let net = NFKMLXGemmaLanguage.makeNet(c)
        let draft = drafter(orderedEmbeddings: false)
        eval(net, draft)
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 2 ..< 4, passes: 2))
        var report = NFKMLXSpeculativeReport()
        XCTAssertThrowsError(try NFKMLXGemma4AssistedDrafting.generate(
            prompt: [2, 17, 23], assistant: NFKGemma4AssistedDraft(net: draft, configuration: net.configuration,
                                                                   makeCache: net.makeCache,
                                                                   target: { net.assistedPass($0, cache: $1) },
                                                                   embed: { net.embed($0) }),
            verify: {}, proposals: 3, sampling: NFKMLXStepSampling(release: nil), limit: 4, seed: nil, stops: [],
            report: &report))
    }

    func testAReleaseDrafterProposesThreeARoundUnlessSetOtherwise() throws {
        try requireMLXRuntime()
        MLXRandom.seed(53)
        let net = NFKMLXGemmaLanguage.makeNet(target)
        let draft = drafter(orderedEmbeddings: false, proposals: 6)
        eval(net, draft)
        let backend = NFKMLXGemmaBackend(
            logits: { net($0) }, tokenizer: try tokenizer(), identifier: "gemma",
            cached: NFKMLXGemmaLanguage.cachedGeneration(net),
            assistant: NFKGemma4AssistedDraft(net: draft, configuration: net.configuration, makeCache: net.makeCache,
                                              target: { net.assistedPass($0, cache: $1) }, embed: { net.embed($0) }))
        XCTAssertEqual(backend.defaultDraftTokens, 3)
        XCTAssertEqual(backend.releaseDraftTokens, 6)
        func run(_ parameters: [String: Any] = [:]) throws -> NFKMLXSpeculativeReport {
            var all: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 16]
            all.merge(parameters) { $1 }
            _ = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "the quiet harbour"],
                                                                  parameters: all))
            return backend.lastSpeculativeReport
        }
        let byDefault = try run()
        XCTAssertGreaterThan(byDefault.rounds, 0)
        XCTAssertLessThanOrEqual(byDefault.proposed, 3 * byDefault.rounds)
        backend.defaultDraftTokens = backend.releaseDraftTokens
        let released = try run()
        XCTAssertGreaterThan(released.proposed, 3 * released.rounds, "the release's count drafts past 3 a round")
        let requested = try run([NFKMLXGenerationParameterKey.draftTokens: 2])
        XCTAssertLessThanOrEqual(requested.proposed, 2 * requested.rounds, "a request's count wins over the default")
    }

    func testTheConfigurationReaderReadsADrafterRelease() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("gemma4assistant-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let config: [String: Any] = [
            "model_type": "gemma4_assistant", "backbone_hidden_size": 1536, "use_ordered_embeddings": true,
            "num_centroids": 2048, "centroid_intermediate_top_k": 32,
            "text_config": [
                "model_type": "gemma4_text", "hidden_size": 256, "intermediate_size": 2048, "num_hidden_layers": 4,
                "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 256, "global_head_dim": 512,
                "sliding_window": 512, "use_double_wide_mlp": false, "final_logit_softcapping": NSNull(),
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "rope_parameters": ["full_attention": ["partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0],
                                    "sliding_attention": ["rope_theta": 10_000.0]],
            ] as [String: Any],
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
        try JSONSerialization.data(withJSONObject: ["num_assistant_tokens": 6])
            .write(to: directory.appendingPathComponent("generation_config.json"))
        XCTAssertTrue(NFKMLXGemmaLanguage.isAssistant(directoryURL: directory))
        let c = try NFKMLXGemmaLanguage.assistantConfiguration(directoryURL: directory)
        XCTAssertEqual(c.backboneHiddenSize, 1536)
        XCTAssertTrue(c.usesOrderedEmbeddings)
        XCTAssertEqual(c.proposals, 6)
        XCTAssertEqual(c.text.layerTypes, [.sliding, .sliding, .sliding, .full])
        XCTAssertEqual(c.text.firstSharedLayer, 0)
        XCTAssertEqual(c.text.intermediateSize(atLayer: 0), 2048)
        XCTAssertEqual(c.text.finalLogitSoftcap, 0)
        XCTAssertEqual(c.text.headDimensions(for: .full), 512)
    }

    // The released E2B and its drafter at float32: a drafted greedy reply, verified through the target's cache, is
    // the plain cached reply at every round length. The figures are each path's decode rate after a warm-up and the
    // drafter's acceptance at each round length, on a story (few proposals kept) and on code (many kept).
    func testTheReleasedDrafterDecodesThePlainReplyThroughTheCache() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let release = environment["IK_VAL_GEMMA4"], let drafterPath = environment["IK_VAL_GEMMA4_E2B_ASSISTANT"] else {
            throw XCTSkip("set IK_VAL_GEMMA4 and IK_VAL_GEMMA4_E2B_ASSISTANT")
        }
        let backend = try NFKMLXGemmaLanguage.backend(directoryURL: URL(fileURLWithPath: release),
                                                      draftDirectoryURL: URL(fileURLWithPath: drafterPath))
        let prompts = ["story": "Write a short story about a lighthouse keeper.",
                       "code": "Write a Python function that returns the n-th Fibonacci number, with a docstring and tests."]
        for name in prompts.keys.sorted() {
            let prompt = try XCTUnwrap(prompts[name])
            func reply(draftTokens: Int) throws -> (text: String, rate: Double) {
                let request = NFKInferenceRequest(inputs: [NFKInputPrompt: prompt],
                                                  parameters: [NFKParameterMaxTokens: 128, NFKParameterTemperature: 0,
                                                               NFKMLXGenerationParameterKey.draftTokens: draftTokens,
                                                               NFKMLXGenerationParameterKey.reusesPromptCache: false])
                let start = Date()
                let result = try backend.runInference(for: request)
                let seconds = Date().timeIntervalSince(start)
                let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
                return (try XCTUnwrap(result.output(forKey: NFKOutputText) as? String),
                        Double(try XCTUnwrap(usage[NFKUsageOutputTokens])) / seconds)
            }
            _ = try reply(draftTokens: 0)
            let plain = try reply(draftTokens: 0)
            _ = try reply(draftTokens: 2)
            var rates = ["plain \(plain.rate)"]
            for draftTokens in [1, 2, 3, 4, 6] {
                let drafted = try reply(draftTokens: draftTokens)
                let report = backend.lastSpeculativeReport
                rates.append("\(draftTokens) a round \(drafted.rate) (accepted \(report.accepted)/\(report.proposed) over "
                             + "\(report.rounds) rounds)")
                XCTAssertEqual(drafted.text, plain.text, "the drafted greedy \(name) is the plain one at \(draftTokens) a round")
                XCTAssertGreaterThan(report.rounds, 0)
            }
            print("VALIDATION SPEED gemma4-e2b-assistant \(name) (tokens a second): " + rates.joined(separator: ", "))
        }
    }

    // The released E2B drafter (google/gemma-4-E2B-it-assistant) beside the E2B at float32, against transformers'
    // assisted generation: the target's hidden state, keys, and values the second round reads, the drafter's first
    // step on the reference's own inputs, each round's proposals, and the greedy reply.
    func testTheReleasedDrafterProposesAsTheReferenceDoes() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let recordPath = environment["IK_PARITY_GEMMA4_ASSISTANT"], let release = environment["IK_VAL_GEMMA4"],
              let drafterPath = environment["IK_VAL_GEMMA4_E2B_ASSISTANT"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_ASSISTANT, IK_VAL_GEMMA4, and IK_VAL_GEMMA4_E2B_ASSISTANT")
        }
        let record = try loadArrays(url: URL(fileURLWithPath: recordPath))
        func ids(_ key: String) throws -> [Int] { try XCTUnwrap(record[key]).reshaped([-1]).asArray(Int32.self).map(Int.init) }
        func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
            let x = a.reshaped([-1]).asType(.float32), y = b.reshaped([-1]).asType(.float32)
            return Double((x * y).sum().item(Float.self) / (sqrt((x * x).sum()) * sqrt((y * y).sum())).item(Float.self))
        }
        let prompt = try ids("tokens"), continuation = try ids("continuation")
        let lengths = try ids("round_lengths"), matches = try ids("round_matches")
        let recordedProposals = try XCTUnwrap(record["round_proposals"]).asType(.int32)
        let rounds = (0 ..< recordedProposals.dim(0)).map { row in
            recordedProposals[row].asArray(Int32.self).map(Int.init).filter { $0 >= 0 }
        }

        let draft = try NFKMLXGemmaLanguage.assistant(directoryURL: URL(fileURLWithPath: drafterPath))
        let inputs = try XCTUnwrap(record["draft_inputs"]).reshaped([1, 1, -1])
        let position = try ids("draft_position")[0]
        func batched(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key]).expandedDimensions(axis: 0) }
        let (logits, hidden) = draft.step(inputs, position: position, shared: [
            .full: (try batched("draft_full_keys"), try batched("draft_full_values")),
            .sliding: (try batched("draft_sliding_keys"), try batched("draft_sliding_values"))])
        let referenceLogits = try XCTUnwrap(record["draft_logits"])
        let stepLogits = cosine(logits, referenceLogits), stepHidden = cosine(hidden, try XCTUnwrap(record["draft_hidden"]))
        XCTAssertEqual(logits.argMax().item(Int.self), referenceLogits.argMax().item(Int.self))

        let directory = URL(fileURLWithPath: release)
        let net = NFKMLXGemmaLanguage.makeNet(
            try NFKMLXGemmaLanguage.configuration(fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXGemmaLanguage.loadWeights(into: net, fromDirectory: directory)
        // The sequence the first round verified, and what the second round read from that pass.
        let verified = prompt + [continuation[0]] + rounds[0]
        let pass = net.assistedPass(MLXArray(verified.map(Int32.init)).reshaped([1, verified.count]))
        let shared = NFKMLXGemma4AssistedDrafting.shared(pass.shared, length: lengths[1], firstNew: lengths[0] - 1,
                                                         window: draft.configuration.text.slidingWindow)
        let backbone = draft.configuration.backboneHiddenSize
        let readHidden = cosine(pass.hidden[lengths[0] - 1 + matches[1]], inputs[0..., 0..., backbone...])
        // The second round's newest token is the first round's verified one, which can differ from its draft.
        let accepted = prompt + continuation
        let readEmbedding = cosine(net.embed(MLXArray([Int32(accepted[lengths[1] - 1])]).reshaped([1, 1])),
                                   inputs[0..., 0..., ..<backbone])
        let full = try XCTUnwrap(shared[.full]), sliding = try XCTUnwrap(shared[.sliding])
        XCTAssertEqual(full.keys.shape, try batched("draft_full_keys").shape)
        XCTAssertEqual(sliding.keys.shape, try batched("draft_sliding_keys").shape)
        let readKeys = [cosine(full.keys, try batched("draft_full_keys")), cosine(full.values, try batched("draft_full_values")),
                        cosine(sliding.keys, try batched("draft_sliding_keys")),
                        cosine(sliding.values, try batched("draft_sliding_values"))].min() ?? 0

        var report = NFKMLXSpeculativeReport()
        var proposed = [[Int]]()
        let produced = try NFKMLXGemma4AssistedDrafting.generate(
            prompt: prompt, assistant: NFKGemma4AssistedDraft(net: draft, configuration: net.configuration,
                                                              makeCache: net.makeCache,
                                                              target: { net.assistedPass($0, cache: $1) },
                                                              embed: { net.embed($0) }),
            verify: {}, proposals: draft.configuration.proposals, sampling: NFKMLXStepSampling(release: nil),
            limit: continuation.count, seed: nil, stops: [1, 106], report: &report, onProposals: { proposed.append($0) })
        let agreeingRounds = zip(proposed, rounds).prefix { $0 == $1 }.count
        print("VALIDATION PARITY gemma4-e2b-assistant: step logits \(stepLogits), step hidden \(stepHidden), "
              + "read hidden \(readHidden), read embedding \(readEmbedding), read keys and values \(readKeys), "
              + "rounds \(agreeingRounds)/\(rounds.count) proposing alike, accepted \(report.accepted)/\(report.proposed)")
        XCTAssertGreaterThan(stepLogits, 0.9999, "the drafter's step on the reference's inputs")
        XCTAssertGreaterThan(stepHidden, 0.9999, "the drafter's projected hidden state")
        XCTAssertGreaterThan(readHidden, 0.9999, "the target's hidden state the round reads")
        XCTAssertGreaterThan(readEmbedding, 0.9999, "the target's embedding of the newest token")
        XCTAssertGreaterThan(readKeys, 0.9999, "the target's keys and values the round reads")
        XCTAssertEqual(produced, Array(continuation.prefix { ![1, 106].contains($0) }), "the drafted reply is the greedy reply")
        XCTAssertEqual(agreeingRounds, rounds.count, "every round proposes what the reference's does")
    }
}
