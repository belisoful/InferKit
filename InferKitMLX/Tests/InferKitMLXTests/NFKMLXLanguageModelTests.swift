//
//  NFKMLXLanguageModelTests.swift
//  InferKitMLXTests
//
//  The decoder's contract: shapes, the causal mask, the key-value cache, and sampling. Numeric
//  agreement with a released model is measured separately against real weights — what these cover is
//  everything that must hold before that comparison means anything.
//

import XCTest
import InferKit
import MLX
import MLXFast
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXLanguageModelTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func tinyNet() -> NFKMLXLanguageNet { NFKMLXLanguage.makeNet(.tiny) }

    // MARK: Shapes and the stack

    func testTheModelProducesLogitsForEveryPosition() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let tokens = MLXArray((0 ..< 6).map { Int32($0) }).reshaped([1, 6])
        let logits = net(tokens)
        eval(logits)
        XCTAssertEqual(logits.shape, [1, 6, NFKMLXLanguageConfiguration.tiny.vocabularySize])
    }

    // A tied model has no `lm_head`: the embedding matrix is the output projection. Building one
    // anyway would leave it randomly initialized while a strict load still passed.
    func testTiedEmbeddingsCarryNoOutputProjection() throws {
        try requireMLXRuntime()
        var tied = NFKMLXLanguageConfiguration.tiny
        tied.tiesWordEmbeddings = true
        XCTAssertNil(NFKMLXLanguage.makeNet(tied).lmHead)

        var untied = NFKMLXLanguageConfiguration.tiny
        untied.tiesWordEmbeddings = false
        XCTAssertNotNil(NFKMLXLanguage.makeNet(untied).lmHead)
    }

    // Query and key normalization is Qwen3's; a Llama-shaped config carries no such weights, and
    // building them would make a strict load of a Llama checkpoint fail.
    func testQueryKeyNormalizationFollowsTheConfiguration() throws {
        try requireMLXRuntime()
        var qwen = NFKMLXLanguageConfiguration.tiny
        qwen.normalizesQueryAndKey = true
        let withNorm = NFKMLXLanguage.makeNet(qwen).parameters().flattened().map(\.0)
        XCTAssertTrue(withNorm.contains { $0.hasSuffix("q_norm.weight") })

        var llama = NFKMLXLanguageConfiguration.tiny
        llama.normalizesQueryAndKey = false
        let without = NFKMLXLanguage.makeNet(llama).parameters().flattened().map(\.0)
        XCTAssertFalse(without.contains { $0.hasSuffix("q_norm.weight") })
    }

    // The module keys ARE the released checkpoint's names, which is what lets a release load with no
    // remapping. A rename here would break every checkpoint silently.
    func testParameterNamesMatchTheReleasedLayout() throws {
        try requireMLXRuntime()
        let names = Set(tinyNet().parameters().flattened().map(\.0))
        for expected in ["model.embed_tokens.weight", "model.norm.weight",
                         "model.layers.0.self_attn.q_proj.weight",
                         "model.layers.0.self_attn.k_proj.weight",
                         "model.layers.0.self_attn.v_proj.weight",
                         "model.layers.0.self_attn.o_proj.weight",
                         "model.layers.0.self_attn.q_norm.weight",
                         "model.layers.0.mlp.gate_proj.weight",
                         "model.layers.0.mlp.up_proj.weight",
                         "model.layers.0.mlp.down_proj.weight",
                         "model.layers.0.input_layernorm.weight",
                         "model.layers.0.post_attention_layernorm.weight"] {
            XCTAssertTrue(names.contains(expected), "missing \(expected)")
        }
    }

    // MARK: The causal mask

    /// A `.checkpoint`-precision load of a bf16 release makes the whole module bf16, and the fused
    /// attention refuses a float32 mask against a bf16 module. Invisible at float32, which is how it
    /// shipped: the mask now takes the queries' dtype, and this holds that open.
    func testABF16ModuleStillForwards() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let halved = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map {
            ($0.0, $0.1.asType(.bfloat16))
        })
        net.update(parameters: ModuleParameters.unflattened(halved))
        let logits = net(MLXArray([Int32(1), 2, 3]).reshaped([1, 3]))
        eval(logits)
        XCTAssertEqual(logits.dtype, .bfloat16)
        XCTAssertTrue(logits.asType(.float32).sum().item(Float.self).isFinite)
    }

    func testTheCausalMaskForbidsAttendingForward() throws {
        try requireMLXRuntime()
        let mask = NFKMLXLanguageNet.causalMask(4, offset: 0)
        eval(mask)
        let values = mask.asArray(Float.self)
        for row in 0 ..< 4 {
            for column in 0 ..< 4 {
                let value = values[row * 4 + column]
                if column <= row {
                    XCTAssertEqual(value, 0, "position \(row) may attend to \(column)")
                } else {
                    XCTAssertLessThan(value, -1e8, "position \(row) may not attend to \(column)")
                }
            }
        }
    }

    // With a cache, a step's row covers the whole prefix, so the mask widens by the offset.
    func testTheMaskWidensWithTheCacheOffset() throws {
        try requireMLXRuntime()
        let mask = NFKMLXLanguageNet.causalMask(2, offset: 3)
        XCTAssertEqual(mask.shape, [2, 5])
        eval(mask)
        let values = mask.asArray(Float.self)
        XCTAssertEqual(values[0 * 5 + 3], 0, "the first new position sees itself")
        XCTAssertLessThan(values[0 * 5 + 4], -1e8, "but not the one after it")
    }

    // MARK: The key-value cache

    // The cache is what makes generation linear rather than quadratic, and it is only correct if a
    // cached step produces the same logits as recomputing the whole prefix. This is the assertion the
    // whole generation path rests on.
    func testACachedStepMatchesRecomputingThePrefix() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let prompt = [3, 17, 42, 8, 91]

        // Whole sequence at once.
        let full = net(MLXArray(prompt.map { Int32($0) }).reshaped([1, prompt.count]))
        eval(full)
        let expected = full[0, -1].asArray(Float.self)

        // The same sequence one token at a time through the cache.
        let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        var stepped: [Float] = []
        for token in prompt {
            let logits = net(MLXArray([Int32(token)]).reshaped([1, 1]), cache: cache)
            eval(logits)
            stepped = logits[0, -1].asArray(Float.self)
        }

        XCTAssertEqual(cache.offset, prompt.count, "the cache holds every position")
        XCTAssertEqual(stepped.count, expected.count)
        let worst = zip(stepped, expected).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(worst, 2e-3, "cached decoding agrees with a full forward pass")
    }

    // The quantized cache stores the same positions in less memory; its dequantized read tracks the
    // full-precision logits closely rather than exactly, which is the one place a tolerance — not the
    // float path's near-equality — is the right claim. The head dimension (64) is divisible by the
    // group size, which the packing requires.
    func testAQuantizedCacheTracksTheFullPrecisionLogits() throws {
        try requireMLXRuntime()
        let config = NFKMLXLanguageConfiguration(hiddenSize: 128, layerCount: 2, headCount: 2,
                                                 keyValueHeadCount: 1, headDimensions: 64,
                                                 intermediateSize: 128, vocabularySize: 512, ropeTheta: 10_000)
        let net = NFKMLXLanguage.makeNet(config)
        let prompt = [3, 17, 42, 8, 91]

        let full = net(MLXArray(prompt.map { Int32($0) }).reshaped([1, prompt.count]))
        eval(full)
        let expected = full[0, -1].asArray(Float.self)

        let cache = NFKMLXKeyValueCache(layerCount: config.layerCount,
                                        quantization: .init(bits: 8, groupSize: 64))
        var stepped: [Float] = []
        for token in prompt {
            let logits = net(MLXArray([Int32(token)]).reshaped([1, 1]), cache: cache)
            eval(logits)
            stepped = logits[0, -1].asArray(Float.self)
        }

        XCTAssertEqual(cache.offset, prompt.count, "the quantized cache counts positions the same way")
        XCTAssertEqual(stepped.count, expected.count)
        let dot = zip(stepped, expected).map(*).reduce(0, +)
        let steppedNorm = sqrt(stepped.map { $0 * $0 }.reduce(0, +))
        let expectedNorm = sqrt(expected.map { $0 * $0 }.reduce(0, +))
        XCTAssertGreaterThan(dot / (steppedNorm * expectedNorm), 0.99,
                             "8-bit KV cache decoding tracks the full-precision logits")
    }

    // A bounded quantized cache drops the oldest positions exactly as the float one does.
    func testAQuantizedWindowedCacheAgreesWithTheFloatWindow() throws {
        try requireMLXRuntime()
        let config = NFKMLXLanguageConfiguration(hiddenSize: 128, layerCount: 2, headCount: 2,
                                                 keyValueHeadCount: 1, headDimensions: 64,
                                                 intermediateSize: 128, vocabularySize: 512, ropeTheta: 10_000)
        let net = NFKMLXLanguage.makeNet(config)
        let prompt: [Int32] = (0 ..< 20).map { (index: Int) -> Int32 in Int32((index * 7 + 3) % 512) }

        func decode(_ cache: NFKMLXKeyValueCache) -> [Float] {
            var last: [Float] = []
            for token in prompt {
                let logits = net(MLXArray([token]).reshaped([1, 1]), cache: cache)
                eval(logits)
                last = logits[0, -1].asArray(Float.self)
            }
            return last
        }
        let float = decode(NFKMLXKeyValueCache(layerCount: config.layerCount, window: 8))
        let quantized = decode(NFKMLXKeyValueCache(layerCount: config.layerCount, window: 8,
                                                   quantization: .init(bits: 8, groupSize: 64)))
        let dot = zip(quantized, float).map(*).reduce(0, +)
        let qn = sqrt(quantized.map { $0 * $0 }.reduce(0, +))
        let fn = sqrt(float.map { $0 * $0 }.reduce(0, +))
        XCTAssertGreaterThan(dot / (qn * fn), 0.99, "the quantized window tracks the float window")
    }

    // The ChatML template renders roles and turn markers and opens an assistant turn, which is the
    // format an instruct release is trained on. The default flattens contents, unchanged.
    func testChatMLTemplateRendersRolesAndTurnMarkers() throws {
        let messages: [[AnyHashable: Any]] = [
            ["role": "system", "content": "You are terse."],
            ["role": "user", "content": "Hi"],
        ]
        XCTAssertEqual(NFKMLXLanguageBackend.chatMLPrompt(from: messages),
                       "<|im_start|>system\nYou are terse.<|im_end|>\n"
                       + "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n")
        XCTAssertEqual(try NFKMLXLanguageBackend.prompt(from:
            NFKInferenceRequest(inputs: [NFKInputMessages: messages]), template: .none),
                       "You are terse.\nHi")
    }

    // Chunked prefill is exact: feeding the prompt in slices through the cache lands the same logits
    // as one pass, because each chunk attends to the same prefix. Only the peak memory differs.
    func testChunkedPrefillMatchesASinglePass() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let prompt = [3, 17, 42, 8, 91, 5, 60, 22]

        let whole = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        let single = net.prefill(prompt, cache: whole, chunkSize: nil)
        eval(single)
        let expected = single[0, -1].asArray(Float.self)

        let chunked = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        let stepped = net.prefill(prompt, cache: chunked, chunkSize: 3)
        eval(stepped)
        let actual = stepped[0, -1].asArray(Float.self)

        XCTAssertEqual(chunked.offset, prompt.count, "chunked prefill fills the whole cache")
        let worst = zip(actual, expected).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(worst, 2e-3, "chunked prefill agrees with a single pass")
    }

    func testAPrefillPassIsHalvedUntilItsScoresFitTheBudget() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let heads = net.configuration.headCount
        XCTAssertEqual(net.prefillPassLength(cached: 0, remaining: 5000, limit: 2048), 2048)
        XCTAssertEqual(net.prefillPassLength(cached: 0, remaining: 7, limit: 2048), 7)
        let budget = heads * 512 * (1000 + 512) * 4
        XCTAssertEqual(net.prefillPassLength(cached: 1000, remaining: 5000, limit: 2048, budget: budget), 512)
        XCTAssertEqual(net.prefillPassLength(cached: 1000, remaining: 5000, limit: 2048, budget: budget - 1), 256)
        XCTAssertEqual(net.prefillPassLength(cached: 1000, remaining: 5000, limit: 2048, budget: 0), 1)
    }

    // A prompt past the default chunk prefills in several passes and lands the logits of one.
    func testALongPromptPrefillsInPassesAndMatchesASinglePass() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let vocabulary = net.configuration.vocabularySize
        let prompt = (0 ..< NFKMLXLanguageNet.defaultPrefillChunk + 300).map { ($0 * 37 + 11) % vocabulary }

        let whole = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        let single = net(MLXArray(prompt.map { Int32($0) }).reshaped([1, prompt.count]), cache: whole)
        let expected = single[0, -1].asArray(Float.self)

        let passes = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        let stepped = net.prefill(prompt, cache: passes, chunkSize: nil)
        XCTAssertEqual(stepped.dim(1), 300, "the last pass holds the prompt's last 300 tokens")
        let actual = stepped[0, -1].asArray(Float.self)

        XCTAssertEqual(passes.offset, prompt.count)
        let worst = zip(actual, expected).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(worst, 2e-3, "a prefill in passes agrees with a single pass")
    }

    // An MLX error during generation ends the run with no token, and the scope throws it.
    func testGenerationStopsAtAnMLXErrorAndTheScopeThrowsIt() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        var reported = 0
        var produced = [Int]()
        XCTAssertThrowsError(try NFKMLXErrorScope.run {
            eval(MLXArray.zeros([1 << 20, 1 << 20]) + 1)
            var options = NFKMLXGenerationOptions()
            options.maxTokens = 20
            produced = net.generate(prompt: [3, 17, 42], options: options) { _ in
                reported += 1
                return true
            }
        }) { error in
            guard case NFKMLXError.runtimeFailure(let detail) = error else {
                return XCTFail("expected runtimeFailure, got \(error)")
            }
            XCTAssertTrue(detail.contains("malloc"), detail)
        }
        XCTAssertEqual(produced, [])
        XCTAssertEqual(reported, 0)
        XCTAssertFalse(NFKMLXErrorScope.hasFailed, "the failure belongs to the scope that ended")
    }

    // The declared-facts check: a checkpoint whose shape disagrees with a config-built module is
    // rejected when verifyShapes is on, and adopted silently when it is off (the default, which a
    // placeholder-width model relies on).
    func testVerifyShapesRejectsAShapeTheConfigDoesNotExpect() throws {
        try requireMLXRuntime()
        var mapped = tinyNet().parameters().flattened().map { ($0.0, $0.1) }
        mapped[0] = (mapped[0].0, MLXArray.zeros(mapped[0].1.shape + [2]))   // one wrong shape

        // Off (the default): MLX adopts the shape, no error — what a placeholder-width model needs.
        XCTAssertNoThrow(try NFKMLXWeights.apply(mapped, to: tinyNet(), verifyShapes: false))

        // On: refused, naming the parameter and both shapes.
        XCTAssertThrowsError(try NFKMLXWeights.apply(mapped, to: tinyNet(), verifyShapes: true)) { error in
            guard case NFKMLXError.weightsMismatch(let detail) = error else {
                return XCTFail("expected weightsMismatch, got \(error)")
            }
            XCTAssertTrue(detail.contains("shape") && detail.contains(mapped[0].0),
                          "expected the mismatch to name the parameter: \(detail)")
        }
    }

    // Every MLX generation option is reachable as a request parameter, which is how an Objective-C
    // caller sets them — parity with the Swift options struct.
    func testMLXGenerationParametersOverrideTheOptions() throws {
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"], parameters: [
            NFKMLXGenerationParameterKey.contextWindow: 128,
            NFKMLXGenerationParameterKey.prefillChunkSize: 64,
            NFKMLXGenerationParameterKey.cacheQuantizationBits: 8,
            NFKMLXGenerationParameterKey.cacheQuantizationGroupSize: 64,
            NFKMLXGenerationParameterKey.chatTemplate: "chatml",
        ])
        var options = NFKMLXGenerationOptions()
        try NFKMLXLanguageBackend.applyMLXParameters(from: request, to: &options)
        XCTAssertEqual(options.contextWindow, 128)
        XCTAssertEqual(options.prefillChunkSize, 64)
        XCTAssertEqual(options.cacheQuantization, .init(bits: 8, groupSize: 64))
        if case .chatML = options.chatTemplate {} else { XCTFail("the chatml parameter selects the template") }

        let speculative = NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"], parameters: [
            NFKMLXGenerationParameterKey.draftTokens: 6,
            NFKMLXGenerationParameterKey.reusesPromptCache: true,
        ])
        var runtime = NFKMLXGenerationOptions()
        try NFKMLXLanguageBackend.applyMLXParameters(from: speculative, to: &runtime)
        XCTAssertEqual(runtime.draftTokens, 6)
        XCTAssertTrue(runtime.reusesPromptCache)

        // Absent parameters leave the defaults, so an existing caller is unchanged.
        var untouched = NFKMLXGenerationOptions()
        try NFKMLXLanguageBackend.applyMLXParameters(
            from: NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"]), to: &untouched)
        XCTAssertNil(untouched.contextWindow)
        XCTAssertNil(untouched.cacheQuantization)
    }

    // Prefill then step: the shape generation actually uses.
    func testAPrefillFollowedByAStepAdvancesTheCache() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        _ = net(MLXArray([Int32(1), 2, 3]).reshaped([1, 3]), cache: cache)
        XCTAssertEqual(cache.offset, 3)
        let logits = net(MLXArray([Int32(4)]).reshaped([1, 1]), cache: cache)
        eval(logits)
        XCTAssertEqual(cache.offset, 4)
        XCTAssertEqual(logits.shape, [1, 1, net.configuration.vocabularySize])
    }

    // MARK: Sampling

    func testGreedySamplingIsDeterministicAndTakesTheArgmax() throws {
        try requireMLXRuntime()
        var logits = [Float](repeating: 0, count: 8)
        logits[5] = 10
        let array = MLXArray(logits)
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        XCTAssertEqual(NFKMLXLanguageNet.sample(array, options: options), 5)
        XCTAssertEqual(NFKMLXLanguageNet.sample(array, options: options), 5)
    }

    func testASeedMakesSampledGenerationRepeatable() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        var options = NFKMLXGenerationOptions()
        options.temperature = 0.8
        options.maxTokens = 12
        options.seed = 1234

        let first = net.generate(prompt: [1, 2, 3], options: options)
        let again = net.generate(prompt: [1, 2, 3], options: options)
        XCTAssertEqual(first, again, "the same seed produces the same tokens")
        XCTAssertEqual(first.count, 12)
    }

    func testGenerationStopsAtAStopToken() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = 20

        let unbounded = net.generate(prompt: [7], options: options)
        XCTAssertFalse(unbounded.isEmpty)

        // Stopping on the token greedy decoding produces first must end the run immediately.
        options.stopTokens = [unbounded[0]]
        XCTAssertTrue(net.generate(prompt: [7], options: options).isEmpty)
    }

    /// A release directory holding a hand-written byte-level vocabulary, removed after the test.
    private func releaseDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("NFKMLXLanguageModelTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let vocabulary: [String: Int] = ["h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hello": 6, "Ġ": 7]
        try JSONSerialization.data(withJSONObject: vocabulary).write(to: directory.appendingPathComponent("vocab.json"))
        try "#version: 0.2\nh e\nl l\nhe ll\nhell o\n".write(
            to: directory.appendingPathComponent("merges.txt"), atomically: true, encoding: .utf8)
        return directory
    }

    /// A run's limit is the room its context leaves after the prompt, and a prompt that fills the context
    /// is refused, naming both counts.
    func testTheContextBoundsTheReplyAndRefusesAPromptThatFillsIt() throws {
        XCTAssertEqual(try NFKMLXContextRoom.bounded(256, promptTokens: 10, contextLength: 16, source: "m"), 6)
        XCTAssertEqual(try NFKMLXContextRoom.bounded(4, promptTokens: 10, contextLength: 16, source: "m"), 4)
        XCTAssertEqual(try NFKMLXContextRoom.bounded(256, promptTokens: 10, contextLength: nil, source: "m"), 256)
        XCTAssertEqual(try NFKMLXContextRoom.bounded(0, promptTokens: 10, contextLength: 16, source: "m"), 0)
        XCTAssertThrowsError(try NFKMLXContextRoom.bounded(-1, promptTokens: 10, contextLength: 16, source: "m")) { error in
            XCTAssertTrue(error.localizedDescription.contains(NFKParameterMaxTokens), error.localizedDescription)
        }
        XCTAssertThrowsError(try NFKMLXContextRoom.bounded(4, promptTokens: 0, contextLength: 16, source: "m"),
                             "a prompt without a token leaves nothing to generate from")
        XCTAssertThrowsError(try NFKMLXContextRoom.bounded(1, promptTokens: 16, contextLength: 16, source: "m")) { error in
            let error = error as NSError
            XCTAssertEqual(error.domain, NFKInferenceErrorDomain)
            XCTAssertEqual(error.code, NFKInferenceError.error_InferenceContextExceeded.rawValue)
            XCTAssertEqual(error.userInfo[NFKErrorPromptTokenCountKey] as? Int, 16)
            XCTAssertEqual(error.userInfo[NFKErrorContextLimitKey] as? Int, 16)
            XCTAssertTrue(error.localizedDescription.contains("16-token context"), error.localizedDescription)
        }

        try requireMLXRuntime()
        let directory = try releaseDirectory()
        let tokenizer = try NFKTokenizer(forManifest: ["tokenizer": ["type": "bpe-bytelevel"]], directory: directory)
        let prompt = tokenizer.encode("hello hello").count
        var configuration = NFKMLXLanguageConfiguration.tiny
        configuration.maximumPositions = prompt + 2
        let backend = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(configuration), tokenizer: tokenizer, identifier: "tiny")
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello hello"],
                                          parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 64])
        let result = try backend.runInference(for: request)
        XCTAssertEqual((result.output(forKey: NFKOutputUsage) as? [String: Int])?[NFKUsageOutputTokens], 2)
        XCTAssertEqual(result.output(forKey: NFKOutputFinishReason) as? String, NFKFinishReasonLength)
        // A request's window that the prompt fills is refused before the prompt runs, rather than losing its start.
        let windowed = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello hello"],
                                           parameters: [NFKParameterMaxTokens: 4,
                                                        NFKMLXGenerationParameterKey.contextWindow: prompt])
        XCTAssertThrowsError(try backend.runInference(for: windowed)) { error in
            let error = error as NSError
            XCTAssertEqual(error.code, NFKInferenceError.error_InferenceContextExceeded.rawValue)
            XCTAssertEqual(error.userInfo[NFKErrorContextLimitKey] as? Int, prompt)
        }
        configuration.maximumPositions = prompt
        let full = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(configuration), tokenizer: tokenizer, identifier: "tiny")
        XCTAssertThrowsError(try full.runInference(for: request))
    }

    /// A run whose request and options set no limit runs to the room its context leaves, or its cache
    /// window's; a prompt that fills its window is refused. A release that states no context stops at 256.
    func testAnUnsetLimitRunsToTheRoomTheContextLeaves() throws {
        XCTAssertEqual(try NFKMLXContextRoom.bounded(nil, promptTokens: 10, contextLength: 40_960, source: "m"), 40_950)
        XCTAssertEqual(try NFKMLXContextRoom.bounded(nil, promptTokens: 10, contextLength: 40_960, window: 4_096, source: "m"),
                       4_086)
        XCTAssertThrowsError(try NFKMLXContextRoom.bounded(nil, promptTokens: 5_000, contextLength: 40_960, window: 4_096,
                                                           source: "m"), "a prompt past its window is refused") { error in
            let error = error as NSError
            XCTAssertEqual(error.code, NFKInferenceError.error_InferenceContextExceeded.rawValue)
            XCTAssertEqual(error.userInfo[NFKErrorPromptTokenCountKey] as? Int, 5_000)
            XCTAssertEqual(error.userInfo[NFKErrorContextLimitKey] as? Int, 4_096)
            XCTAssertTrue(error.localizedDescription.contains("4096-token window"), error.localizedDescription)
        }
        XCTAssertThrowsError(try NFKMLXContextRoom.bounded(16, promptTokens: 4_096, contextLength: nil, window: 4_096,
                                                           source: "m"), "a prompt that fills its window is refused")
        XCTAssertEqual(try NFKMLXContextRoom.bounded(nil, promptTokens: 10, contextLength: nil, source: "m"),
                       NFKMLXContextRoom.unstatedContextLimit)
        XCTAssertEqual(try NFKMLXContextRoom.bounded(256, promptTokens: 10, contextLength: 40_960, window: 64, source: "m"), 256,
                       "a set limit is bounded by the context alone")

        try requireMLXRuntime()
        let directory = try releaseDirectory()
        let tokenizer = try NFKTokenizer(forManifest: ["tokenizer": ["type": "bpe-bytelevel"]], directory: directory)
        let prompt = tokenizer.encode("hello hello").count
        var configuration = NFKMLXLanguageConfiguration.tiny
        configuration.maximumPositions = prompt + 300
        let backend = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(configuration), tokenizer: tokenizer, identifier: "tiny")
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello hello"],
                                                                       parameters: [NFKParameterTemperature: 0]))
        XCTAssertEqual((result.output(forKey: NFKOutputUsage) as? [String: Int])?[NFKUsageOutputTokens], 300)
        XCTAssertEqual(result.output(forKey: NFKOutputFinishReason) as? String, NFKFinishReasonLength)

        var options = NFKMLXGenerationOptions()
        options.maxTokens = 256
        let limited = NFKMLXLanguageBackend(net: NFKMLXLanguage.makeNet(configuration), tokenizer: tokenizer,
                                            identifier: "tiny", options: options)
        let capped = try limited.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello hello"],
                                                                       parameters: [NFKParameterTemperature: 0]))
        XCTAssertEqual((capped.output(forKey: NFKOutputUsage) as? [String: Int])?[NFKUsageOutputTokens], 256,
                       "a limit set on the build options counts even at the default")
    }

    /// A release that stretches its window with YaRN bounds a run by the stretched window, so Qwen3 at four
    /// times its 32,768 positions takes a prompt past its stated 40,960.
    func testAStretchedWindowBoundsTheRunByItsStretchedLength() throws {
        var configuration = NFKMLXLanguageConfiguration.tiny
        configuration.maximumPositions = 40_960
        XCTAssertEqual(configuration.contextLength, 40_960)
        configuration.ropeScaling = try NFKMLXRoPEScaling.read(
            ["rope_type": "yarn", "factor": 4, "original_max_position_embeddings": 32_768], maximumPositions: 40_960)
        XCTAssertEqual(configuration.contextLength, 131_072)
    }

    /// A request without tools ends on an id the release's `generation_config.json` lists, as the
    /// reference's generate does.
    func testAPlainRequestStopsWhereTheGenerationConfigSays() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory()
        let tokenizer = try NFKTokenizer(forManifest: ["tokenizer": ["type": "bpe-bytelevel"]], directory: directory)
        let net = tinyNet()
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = 4
        let first = try XCTUnwrap(net.generate(prompt: tokenizer.encode("hello").map(\.intValue), options: options).first)
        try JSONSerialization.data(withJSONObject: ["eos_token_id": first])
            .write(to: directory.appendingPathComponent("generation_config.json"))
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                          parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 4])
        func outputTokens(_ backend: NFKMLXLanguageBackend) throws -> Int? {
            let usage = try backend.runInference(for: request).output(forKey: NFKOutputUsage) as? [String: Int]
            return usage?[NFKUsageOutputTokens]
        }

        XCTAssertEqual(try outputTokens(NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "tiny")), 4,
                       "without the release's generation config the run reaches its limit")
        XCTAssertEqual(try outputTokens(NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "tiny",
                                                              releaseURL: directory)), 0)
        var chosen = NFKMLXGenerationOptions()
        chosen.stopTokens = [-1]
        XCTAssertEqual(try outputTokens(NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "tiny",
                                                              options: chosen, releaseURL: directory)), 4,
                       "stop tokens the caller chose replace the release's")
    }

    /// A run that reaches its token limit reports length, and one that ends on a stop token reports stop.
    func testARunReportsWhyItStopped() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory()
        let tokenizer = try NFKTokenizer(forManifest: ["tokenizer": ["type": "bpe-bytelevel"]], directory: directory)
        let net = tinyNet()
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = 4
        let first = try XCTUnwrap(net.generate(prompt: tokenizer.encode("hello").map(\.intValue), options: options).first)
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                          parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 4])
        let limited = NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "tiny")
        XCTAssertEqual(try limited.runInference(for: request).output(forKey: NFKOutputFinishReason) as? String,
                       NFKFinishReasonLength)
        var stopping = NFKMLXGenerationOptions()
        stopping.stopTokens = [first]
        let stopped = NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "tiny", options: stopping)
        XCTAssertEqual(try stopped.runInference(for: request).output(forKey: NFKOutputFinishReason) as? String,
                       NFKFinishReasonStop)
    }

    /// A reply decodes without the tokens the release marks special, as the reference decodes with
    /// `skip_special_tokens`, except those a reasoning or tool-call marker holds. Text that ordinary
    /// tokens spell stays.
    func testAReplySkipsTheReleasesSpecialTokensByID() throws {
        let directory = try releaseDirectory()
        let decoder: [String: Any] = ["151643": ["content": "<|endoftext|>", "special": true],
                                      "151645": ["content": "<|im_end|>", "special": true],
                                      "151668": ["content": "</think>", "special": false]]
        try JSONSerialization.data(withJSONObject: ["added_tokens_decoder": decoder])
            .write(to: directory.appendingPathComponent("tokenizer_config.json"))
        let added: [[String: Any]] = [["id": 200005, "content": "<|channel|>", "special": true]]
        try JSONSerialization.data(withJSONObject: ["added_tokens": added])
            .write(to: directory.appendingPathComponent("tokenizer.json"))

        let specials = NFKMLXLanguage.specialTokenIDs(inDirectory: directory)
        XCTAssertEqual(specials, ["<|endoftext|>": 151643, "<|im_end|>": 151645, "<|channel|>": 200005])
        let qwen = NFKMLXReasoningFormat.thinkTags
        XCTAssertEqual(NFKMLXLanguage.skippedSpecialTokens(specials, keepingMarkers: [qwen.opening, qwen.closing]
                                                            + NFKMLXToolCallFormat.hermes.markers),
                       [151643, 151645, 200005])
        let harmony = NFKMLXReasoningFormat.harmonyChannels
        XCTAssertEqual(NFKMLXLanguage.skippedSpecialTokens(specials, keepingMarkers: [harmony.opening, harmony.closing,
                                                                                      harmony.answerPrefix]),
                       [151643, 151645], "harmony's reader reads <|channel|>")

        let vocabulary: [String: Int] = ["<": 0, "|": 1, "end": 2, ">": 3, "ok": 4]
        try JSONSerialization.data(withJSONObject: vocabulary).write(to: directory.appendingPathComponent("vocab.json"))
        try "#version: 0.2\n".write(to: directory.appendingPathComponent("merges.txt"), atomically: true, encoding: .utf8)
        let tokenizer = try NFKTokenizer(forManifest: ["tokenizer": ["type": "bpe-bytelevel",
                                                                     "specialTokens": ["<|im_end|>": 5]]],
                                         directory: directory)
        let decode = NFKMLXLanguage.replyDecoder(tokenizer, skipping: [5])
        XCTAssertEqual(tokenizer.decode([4, 5].map { NSNumber(value: $0) }), "ok<|im_end|>")
        XCTAssertEqual(decode([4, 5]), "ok")
        XCTAssertEqual(decode([0, 1, 2, 1, 3, 4]), "<|end|>ok", "the literal spelled by ordinary tokens stays")
    }

    /// A generation config samples only with `do_sample`, and a value it leaves out takes transformers'
    /// default.
    func testAReleasesGenerationConfigSetsItsSampling() {
        XCTAssertEqual(NFKMLXReleaseSampling(generationConfig: ["do_sample": true, "temperature": 0.6, "top_p": 0.95,
                                                                "top_k": 20]),
                       NFKMLXReleaseSampling(temperature: 0.6, topP: 0.95, topK: 20))
        XCTAssertEqual(NFKMLXReleaseSampling(generationConfig: ["do_sample": true]),
                       NFKMLXReleaseSampling(temperature: 1, topP: 1, topK: 50))
        XCTAssertNil(NFKMLXReleaseSampling(generationConfig: ["temperature": 0.6]), "without do_sample, greedy")
        XCTAssertNil(NFKMLXReleaseSampling(generationConfig: ["do_sample": false, "top_k": 20]))
    }

    /// Top-k keeps the most probable tokens and any tied with the last of them, then the nucleus filter
    /// reads what is left.
    func testTopKKeepsTheMostProbableTokensAndTheirTies() throws {
        try requireMLXRuntime()
        var options = NFKMLXGenerationOptions()
        options.temperature = 1
        options.topK = 2
        let kept = NFKMLXLanguageNet.probabilities(of: MLXArray([Float(3), 2, 1, 0]), options: options).asArray(Float.self)
        XCTAssertEqual(kept.map { $0 > 0 }, [true, true, false, false])
        XCTAssertEqual(kept.reduce(0, +), 1, accuracy: 1e-6)
        let tied = NFKMLXLanguageNet.probabilities(of: MLXArray([Float(1), 2, 1, 0]), options: options).asArray(Float.self)
        XCTAssertEqual(tied.map { $0 > 0 }, [true, true, true, false], "a token tied with the second stays")
        options.topP = 0.5
        let nucleus = NFKMLXLanguageNet.probabilities(of: MLXArray([Float(3), 2, 1, 0]), options: options).asArray(Float.self)
        XCTAssertEqual(nucleus.map { $0 > 0 }, [true, false, false, false])
    }

    /// A request that sets no sampling samples as the release's generation config says, the request's
    /// values override it, and a backend that does not use the release's sampling decodes as its options say.
    func testARequestSamplesAsTheReleasesGenerationConfigSays() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory()
        // Every id the tiny net samples spells its own text, so two replies differ where their ids do.
        var vocabulary: [String: Int] = ["h": 0, "e": 1, "l": 2, "o": 3]
        for id in 4 ..< NFKMLXLanguageConfiguration.tiny.vocabularySize {
            vocabulary["w\(id)"] = id
        }
        try JSONSerialization.data(withJSONObject: vocabulary).write(to: directory.appendingPathComponent("vocab.json"))
        try "#version: 0.2\n".write(to: directory.appendingPathComponent("merges.txt"), atomically: true, encoding: .utf8)
        let tokenizer = try NFKTokenizer(forManifest: ["tokenizer": ["type": "bpe-bytelevel"]], directory: directory)
        try JSONSerialization.data(withJSONObject: ["do_sample": true, "temperature": 50, "top_k": 0])
            .write(to: directory.appendingPathComponent("generation_config.json"))
        let net = tinyNet()
        func reply(_ backend: NFKMLXLanguageBackend, _ parameters: [String: Any]) throws -> String {
            let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                              parameters: parameters.merging([NFKParameterMaxTokens: 12, NFKParameterSeed: 7]) { $1 })
            return try XCTUnwrap(backend.runInference(for: request).text)
        }
        let release = NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "tiny", releaseURL: directory)
        let plain = NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "tiny")
        var own = NFKMLXGenerationOptions()
        own.usesReleaseSampling = false
        let ownOptions = NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "tiny", options: own,
                                               releaseURL: directory)

        let sampled = try reply(release, [:])
        XCTAssertEqual(sampled, try reply(plain, [NFKParameterTemperature: 50, NFKParameterTopK: 0]))
        let greedy = try reply(plain, [:])
        XCTAssertNotEqual(sampled, greedy, "at temperature 50 twelve tokens leave the greedy path")
        XCTAssertEqual(try reply(release, [NFKParameterTemperature: 0]), greedy)
        XCTAssertEqual(try reply(ownOptions, [:]), greedy)
        var chosenGreedy = NFKMLXGenerationOptions()
        chosenGreedy.temperature = 0
        XCTAssertEqual(try reply(NFKMLXLanguageBackend(net: net, tokenizer: tokenizer, identifier: "tiny", options: chosenGreedy,
                                                       releaseURL: directory), [:]), greedy,
                       "a temperature the caller builds with wins over the release's")
    }

    /// A release's sampling fills only the values the options leave unset, and none when the options turn
    /// it off.
    func testAReleasesSamplingFillsOnlyTheValuesTheOptionsLeaveUnset() {
        let release = NFKMLXReleaseSampling(temperature: 0.6, topP: 0.95, topK: 20)
        let unset = NFKMLXGenerationOptions().sampling(from: release)
        XCTAssertEqual(unset.temperature, 0.6)
        XCTAssertEqual(unset.topP, 0.95)
        XCTAssertEqual(unset.topK, 20)
        var chosen = NFKMLXGenerationOptions()
        chosen.temperature = 0
        let filled = chosen.sampling(from: release)
        XCTAssertEqual(filled.temperature, 0, "the caller's value is kept")
        XCTAssertEqual(filled.topK, 20, "the values the caller left unset come from the release")
        var off = NFKMLXGenerationOptions()
        off.usesReleaseSampling = false
        let kept = off.sampling(from: release)
        XCTAssertEqual(kept.temperature, 0)
        XCTAssertEqual(kept.topP, 1)
        XCTAssertEqual(kept.topK, 0)
    }

    /// A decoder with its own token loop samples as the shared sampler filters: greedy at temperature 0,
    /// the most probable token at top-k 1 whatever the temperature, and the request's values over the
    /// release's.
    func testTheStepSamplerFiltersAsTheSharedSamplerDoes() throws {
        try requireMLXRuntime()
        let logits = MLXArray([Float(0.1), 3, 0.2, 2.9])
        var sampling = NFKMLXStepSampling(release: nil)
        XCTAssertEqual(sampling.next(logits, seed: nil, step: 0), 1, "greedy without a release's sampling")
        sampling = NFKMLXStepSampling(release: NFKMLXReleaseSampling(temperature: 50, topP: 1, topK: 1))
        for step in 0 ..< 8 {
            XCTAssertEqual(sampling.next(logits, seed: 7, step: step), 1, "top-k 1 keeps the most probable token")
        }
        try sampling.read(NFKInferenceRequest(inputs: [NFKInputPrompt: "x"], parameters: [NFKParameterTemperature: 0, NFKParameterTopK: 0]))
        XCTAssertEqual(sampling.temperature, 0)
        XCTAssertEqual(sampling.topK, 0)
        XCTAssertEqual(sampling.topP, 1, "a value the request leaves out keeps the release's")
        for refused in [0, -0.5, 1.5, Double.nan] {
            XCTAssertThrowsError(try sampling.read(NFKInferenceRequest(inputs: [NFKInputPrompt: "x"],
                                                                       parameters: [NFKParameterTopP: refused])),
                                 "top-p \(refused)")
        }
        try sampling.read(NFKInferenceRequest(inputs: [NFKInputPrompt: "x"], parameters: [NFKParameterTopP: 0.25]))
        XCTAssertEqual(sampling.topP, 0.25)
    }

    /// A presence penalty lowers every token the run has produced, as vLLM's does: greedy decoding leaves the
    /// best token once it falls below the next, and returns to it once that one is penalized too.
    func testThePresencePenaltyLowersEveryProducedToken() throws {
        try requireMLXRuntime()
        let logits = MLXArray([Float(0), 3, 2.5, 0])
        var sampling = NFKMLXStepSampling(release: nil)
        sampling.readPresencePenalty(NFKInferenceRequest(
            inputs: [NFKInputPrompt: "x"], parameters: [NFKMLXGenerationParameterKey.presencePenalty: 1.5]))
        XCTAssertEqual(sampling.presencePenalty, 1.5)
        XCTAssertEqual((0 ..< 4).map { sampling.next(logits, seed: nil, step: $0) }, [1, 2, 1, 1],
                       "3 - 1.5 falls below 2.5, and both penalized leave 1 first again")
        let unpenalized = NFKMLXStepSampling(release: nil)
        XCTAssertEqual((0 ..< 3).map { unpenalized.next(logits, seed: nil, step: $0) }, [1, 1, 1])
    }

    /// The catalog's other families sample by default as their releases' generation configs say.
    func testTheCatalogsOtherFamiliesSampleAsTheirGenerationConfigsSay() throws {
        func defaults(_ identifier: String) throws -> [String: Double] {
            let entry = try XCTUnwrap(NFKMLXCatalogLanguage.entries.first { $0.identifier == identifier }, identifier)
            var values = [String: Double]()
            for option in try entry.descriptor().options where [NFKParameterTemperature, NFKParameterTopP, NFKParameterTopK].contains(option.key) {
                values[option.key] = (option.defaultValue as? NSNumber)?.doubleValue
            }
            return values
        }
        let gemma: [String: Double] = [NFKParameterTemperature: 1, NFKParameterTopP: 0.95, NFKParameterTopK: 64]
        for identifier in ["gemma-3-1b-it", "gemma-3n-e2b-it", "gemma-4-e2b-it", "gemma4-multimodal"] {
            XCTAssertEqual(try defaults(identifier).mapValues { ($0 * 100).rounded() }, gemma.mapValues { ($0 * 100).rounded() }, identifier)
        }
        XCTAssertEqual(try defaults("qwen4-exp")[NFKParameterTopK], 20)
        XCTAssertEqual(try defaults("deepseek-v4-flash-0731"), [NFKParameterTemperature: 1, NFKParameterTopP: 1, NFKParameterTopK: 50])
        XCTAssertEqual(try defaults("granite-4.0-h")[NFKParameterTemperature], 0, "a release whose config does not sample decodes greedily")
    }

    /// The catalog's Qwen3 samples by default as its release's generation config says.
    func testTheCatalogsQwen3SamplesAsItsGenerationConfigSays() throws {
        let entry = try XCTUnwrap(NFKMLXCatalogLanguage.entries.first { $0.identifier == "qwen3-0.6b" })
        let options = try entry.descriptor().options
        func defaultValue(_ key: String) -> Double? {
            (options.first { $0.key == key }?.defaultValue as? NSNumber)?.doubleValue
        }
        XCTAssertEqual(defaultValue(NFKParameterTemperature) ?? -1, 0.6, accuracy: 1e-6)
        XCTAssertEqual(defaultValue(NFKParameterTopP) ?? -1, 0.95, accuracy: 1e-6)
        XCTAssertEqual(defaultValue(NFKParameterTopK), 20)
        let mixtral = try XCTUnwrap(NFKMLXCatalogLanguage.entries.first { $0.identifier == "mixtral-8x7b-instruct" })
        XCTAssertEqual((try mixtral.descriptor().options.first { $0.key == NFKParameterTemperature }?.defaultValue as? NSNumber)?
                        .doubleValue, 0, "a release whose config does not sample decodes greedily")
    }

    func testAHandlerCanStopGeneration() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        var options = NFKMLXGenerationOptions()
        options.maxTokens = 50
        var seen = 0
        let produced = net.generate(prompt: [5], options: options) { _ in
            seen += 1
            return seen < 3                       // this is how a job's cancellation reaches generation
        }
        XCTAssertEqual(produced.count, 3)
    }

    // MARK: Configuration parsing

    func testAHybridOrExpertConfigurationIsRejected() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        // Qwen3.5 and 3.6 interleave linear attention with full attention; loading them into a dense
        // stack would produce confident nonsense rather than an error.
        let hybrid = directory.appendingPathComponent("hybrid.json")
        try #"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5"}"#
            .write(to: hybrid, atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try NFKMLXLanguage.configuration(fromHuggingFace: hybrid))

        // Qwen2-MoE carries a shared expert this network does not implement; it is refused by name
        // rather than loaded as the family it resembles.
        let experts = directory.appendingPathComponent("moe.json")
        try #"{"architectures":["Qwen2MoeForCausalLM"],"model_type":"qwen2_moe","num_experts":60,"num_experts_per_tok":4}"#
            .write(to: experts, atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try NFKMLXLanguage.configuration(fromHuggingFace: experts))

        // A Qwen3-MoE config that names experts but not the routing is incomplete, not dense.
        let incomplete = directory.appendingPathComponent("incomplete.json")
        try #"{"architectures":["Qwen3MoeForCausalLM"],"model_type":"qwen3_moe","num_experts":128}"#
            .write(to: incomplete, atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try NFKMLXLanguage.configuration(fromHuggingFace: incomplete))
    }

    func testAMixtureConfigurationIsReadForBothFamilies() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        func configuration(_ json: String) throws -> NFKMLXLanguageConfiguration {
            let url = directory.appendingPathComponent("\(UUID().uuidString).json")
            try json.write(to: url, atomically: true, encoding: .utf8)
            return try NFKMLXLanguage.configuration(fromHuggingFace: url)
        }

        // Qwen3-30B-A3B's geometry.
        let qwen = try configuration(#"""
        {"architectures":["Qwen3MoeForCausalLM"],"model_type":"qwen3_moe","hidden_size":2048,
         "num_hidden_layers":48,"num_attention_heads":32,"num_key_value_heads":4,"head_dim":128,
         "intermediate_size":6144,"moe_intermediate_size":768,"num_experts":128,"num_experts_per_tok":8,
         "norm_topk_prob":true,"decoder_sparse_step":1,"mlp_only_layers":[],"vocab_size":151936}
        """#)
        XCTAssertTrue(qwen.isMixtureOfExperts)
        XCTAssertEqual(qwen.expertCount, 128)
        XCTAssertEqual(qwen.activeExpertCount, 8)
        XCTAssertEqual(qwen.expertIntermediateSize, 768)
        XCTAssertTrue(qwen.normalizesExpertWeights)
        XCTAssertTrue(qwen.normalizesQueryAndKey, "Qwen3-MoE keeps Qwen3's per-head norms")

        // Mixtral-8x7B's geometry: the expert width is the plain intermediate size, and the
        // selected weights always renormalize.
        let mixtral = try configuration(#"""
        {"architectures":["MixtralForCausalLM"],"model_type":"mixtral","hidden_size":4096,
         "num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,
         "intermediate_size":14336,"num_local_experts":8,"num_experts_per_tok":2,
         "sliding_window":null,"rope_theta":1000000.0,"vocab_size":32000}
        """#)
        XCTAssertEqual(mixtral.expertCount, 8)
        XCTAssertEqual(mixtral.activeExpertCount, 2)
        XCTAssertEqual(mixtral.expertIntermediateSize, 14336)
        XCTAssertTrue(mixtral.normalizesExpertWeights)
        XCTAssertFalse(mixtral.normalizesQueryAndKey)
        XCTAssertEqual(mixtral.headDimensions, 128)

        // What is refused: a sliding window, and dense layers among the expert ones.
        XCTAssertThrowsError(try configuration(#"""
        {"architectures":["MixtralForCausalLM"],"model_type":"mixtral","num_local_experts":8,
         "num_experts_per_tok":2,"intermediate_size":14336,"sliding_window":4096}
        """#))
        XCTAssertThrowsError(try configuration(#"""
        {"architectures":["Qwen3MoeForCausalLM"],"model_type":"qwen3_moe","num_experts":128,
         "num_experts_per_tok":8,"moe_intermediate_size":768,"mlp_only_layers":[1,3]}
        """#))
        XCTAssertFalse(try configuration(#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3"}"#)
                           .isMixtureOfExperts)
    }

    func testAHunyuanDenseConfigurationIsRead() throws {
        func configuration(_ json: String) throws -> NFKMLXLanguageConfiguration {
            try NFKMLXLanguage.configuration(fromJSON: try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]))
        }
        let hymt = try configuration(#"""
        {"architectures":["HunYuanDenseV1ForCausalLM"],"model_type":"hunyuan_v1_dense","hidden_size":2048,
         "num_hidden_layers":32,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":128,
         "intermediate_size":6144,"vocab_size":120818,"rope_theta":10000.0,"rms_norm_eps":1e-05,
         "tie_word_embeddings":true,"use_qk_norm":true,"use_cla":false,"norm_type":"rms",
         "max_position_embeddings":262144,"rope_scaling":{"alpha":1000.0,"beta_fast":32,"beta_slow":1,
         "factor":1.0,"mscale":1.0,"mscale_all_dim":1.0,"type":"dynamic"}}
        """#)
        XCTAssertTrue(hymt.normalizesRotatedQueryAndKey)
        XCTAssertFalse(hymt.normalizesQueryAndKey, "the norms follow the rotary embedding")
        XCTAssertNil(hymt.ropeScaling, "alpha raises the base; no rescaling applies within the window")
        XCTAssertEqual(hymt.ropeTheta, Float(10_000 * pow(1000.0, 128.0 / 126.0)))
        XCTAssertEqual(hymt.ropeTheta, 11_158_840, accuracy: 1)
        XCTAssertTrue(hymt.tiesWordEmbeddings)
        XCTAssertEqual(hymt.maximumPositions, 262_144)
        XCTAssertThrowsError(try configuration(#"""
        {"architectures":["HunYuanDenseV1ForCausalLM"],"model_type":"hunyuan_v1_dense","use_cla":true}
        """#), "cross-layer attention")
        XCTAssertThrowsError(try configuration(#"""
        {"architectures":["HunYuanDenseV1ForCausalLM"],"model_type":"hunyuan_v1_dense","rope_scaling":{"type":"dynamic","factor":2.0}}
        """#), "dynamic scaling without alpha")
    }

    func testAHunyuanMixtureConfigurationIsRead() throws {
        func configuration(_ json: String) throws -> NFKMLXLanguageConfiguration {
            try NFKMLXLanguage.configuration(fromJSON: try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]))
        }
        let release = try configuration(#"""
        {"architectures":["HYV3ForCausalLM"],"model_type":"hy_v3","hidden_size":2048,"num_hidden_layers":48,
         "num_attention_heads":32,"num_key_value_heads":4,"head_dim":128,"intermediate_size":6912,
         "moe_intermediate_size":768,"num_experts":128,"num_experts_per_tok":8,"num_shared_experts":1,
         "first_k_dense_replace":1,"moe_router_use_sigmoid":true,"moe_router_enable_expert_bias":true,
         "route_norm":true,"router_scaling_factor":2.826,"enable_moe_fp32_combine":false,"qk_norm":true,
         "rope_theta":11158840.0,"rms_norm_eps":1e-05,"tie_word_embeddings":false,"vocab_size":120832,
         "max_position_embeddings":262144}
        """#)
        XCTAssertEqual(release.expertCount, 128)
        XCTAssertEqual(release.activeExpertCount, 8)
        XCTAssertEqual(release.expertIntermediateSize, 768)
        XCTAssertEqual(release.sharedExpertIntermediateSize, 768)
        XCTAssertFalse(release.gatesSharedExpert)
        XCTAssertEqual(release.denseLeadingLayerCount, 1)
        XCTAssertEqual(release.sigmoidRouterScale, 2.826)
        XCTAssertTrue(release.sumsExpertsInFloat32, "transformers 5 dispatches grouped_mm")
        XCTAssertTrue(release.normalizesQueryAndKey, "the norms precede the rotary embedding")
        XCTAssertFalse(release.normalizesRotatedQueryAndKey)
        XCTAssertEqual(release.ropeTheta, 11_158_840)
        XCTAssertFalse(release.tiesWordEmbeddings)
        XCTAssertThrowsError(try configuration(#"""
        {"architectures":["HYV3ForCausalLM"],"model_type":"hy_v3","num_experts":8,"num_experts_per_tok":2,
         "moe_intermediate_size":16,"enable_moe_fp32_combine":true}
        """#), "a float32 shared-expert sum")
        XCTAssertThrowsError(try configuration(#"""
        {"architectures":["HYV3ForCausalLM"],"model_type":"hy_v3","num_experts":8,"num_experts_per_tok":2,
         "moe_intermediate_size":16,"mlp_layer_types":["dense","sparse","dense"]}
        """#), "dense layers among the expert layers")
        XCTAssertEqual(NFKMLXLanguage.moduleKey(forRelease: "model.layers.3.mlp.router.gate.weight"),
                       "model.layers.3.mlp.gate.weight")
        XCTAssertEqual(NFKMLXLanguage.moduleKey(forRelease: "model.layers.3.mlp.shared_mlp.up_proj.weight"),
                       "model.layers.3.mlp.shared_expert.up_proj.weight")
        XCTAssertEqual(NFKMLXLanguage.moduleKey(forRelease: "model.layers.3.mlp.expert_bias"), "model.layers.3.mlp.expert_bias")
    }

    // hy_v3's router chooses by the sigmoid scores plus a per-expert bias and weighs the chosen experts by
    // their unbiased scores, renormalized and scaled; its first layer stays dense and its shared expert
    // adds ungated. The block's output is rebuilt by hand from its own modules.
    func testTheSigmoidRouterChoosesByItsBiasAndWeighsByTheScores() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXLanguageConfiguration.tinyMixture
        configuration.sigmoidRouterScale = 2.5
        configuration.sharedExpertIntermediateSize = 24
        configuration.gatesSharedExpert = false
        configuration.denseLeadingLayerCount = 1
        let net = NFKMLXLanguage.makeNet(configuration)
        XCTAssertTrue(net.model.layers[0].feedForward is NFKLMFeedForward, "the leading layer stays dense")
        let mixture = try XCTUnwrap(net.model.layers[1].feedForward as? NFKLMMixtureFeedForward)
        XCTAssertNil(mixture.sharedExpertGate)
        let bias = MLXArray([Float(0), 0, 0, 0, 0, 0, 0, 5])
        mixture.update(parameters: ModuleParameters.unflattened(["expert_bias": bias]))

        let x = MLXRandom.normal([1, 3, configuration.hiddenSize])
        let scores = sigmoid(matmul(x, mixture.router.weight.transposed()))
        let (weights, chosen) = mixture.route(x)
        let picked = chosen.asArray(Int32.self)
        for token in 0 ..< 3 {
            XCTAssertTrue(picked[(2 * token) ..< (2 * token + 2)].contains(7), "the bias puts expert 7 in every choice")
        }
        let kept = takeAlong(scores, chosen, axis: -1)
        let expectedWeights = kept / kept.sum(axis: -1, keepDims: true) * 2.5
        XCTAssertLessThan(abs(weights - expectedWeights).max().item(Float.self), 1e-6)
        XCTAssertLessThan(abs(weights.sum(axis: -1) - 2.5).max().item(Float.self), 1e-5, "the kept weights sum to the scale")

        let routed = (mixture.experts(x, experts: chosen) * weights.expandedDimensions(axis: -1)).sum(axis: -2)
        let shared = try XCTUnwrap(mixture.sharedExpert)
        let expected = routed + shared(x)
        XCTAssertLessThan(abs(mixture(x) - expected).max().item(Float.self), 1e-5)
    }

    // The norms that follow the rotary embedding see the rotated heads, which is what separates them from
    // Qwen3's norms that precede it: a norm weight that is not constant does not commute with the rotation.
    // The layer is rebuilt by hand from its own modules, and the cached decode reads normalized keys.
    func testRotatedQueryAndKeyNormsFollowTheRotaryEmbedding() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 1, headCount: 4, keyValueHeadCount: 2, headDimensions: 16, intermediateSize: 96,
            vocabularySize: 64, ropeTheta: 10_000, rmsEpsilon: 1e-5, tiesWordEmbeddings: true, normalizesQueryAndKey: false)
        configuration.normalizesRotatedQueryAndKey = true
        let net = NFKMLXLanguage.makeNet(configuration)
        let attention = net.model.layers[0].attention
        let queryNorm = try XCTUnwrap(attention.rotatedQueryNorm), keyNorm = try XCTUnwrap(attention.rotatedKeyNorm)
        queryNorm.update(parameters: ModuleParameters.unflattened(["weight": MLXRandom.uniform(0.5 ..< 1.5, [16])]))
        keyNorm.update(parameters: ModuleParameters.unflattened(["weight": MLXRandom.uniform(0.5 ..< 1.5, [16])]))
        XCTAssertNil(attention.queryNorm)

        let x = MLXRandom.normal([1, 5, 64])
        func heads(_ projection: Linear, _ count: Int) -> MLXArray {
            projection(x).reshaped([1, 5, count, 16]).transposed(0, 2, 1, 3)
        }
        let queries = queryNorm(MLXFast.RoPE(heads(attention.queryProjection, 4), dimensions: 16, traditional: false,
                                             base: 10_000, scale: 1, offset: 0))
        let keys = keyNorm(MLXFast.RoPE(heads(attention.keyProjection, 2), dimensions: 16, traditional: false,
                                        base: 10_000, scale: 1, offset: 0))
        let attended = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: heads(attention.valueProjection, 2),
                                                         scale: 1 / sqrt(16), mask: .causal)
        let expected = attention.outputProjection(attended.transposed(0, 2, 1, 3).reshaped([1, 5, 64]))
        let mask = MLXArray.tri(5, k: 0).asType(.bool)
        let actual = attention(x, mask: MLX.where(mask, MLXArray(Float(0)), MLXArray(-Float.infinity)), cache: nil, layer: 0)
        XCTAssertLessThan(abs(actual - expected).max().item(Float.self), 1e-4)

        let tokens = [Int(3), 9, 17, 4]
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = 3
        let cached = net.generate(prompt: tokens, options: options)
        var uncached = tokens
        for _ in 0 ..< 3 {
            let input = MLXArray(uncached.map { Int32($0) }).reshaped([1, uncached.count])
            uncached.append(Int(net(input)[0, uncached.count - 1].argMax().item(Int32.self)))
        }
        XCTAssertEqual(cached, Array(uncached.dropFirst(tokens.count)), "the cache holds the normalized keys")
    }

    func testAMistralWindowBandsEveryLayer() throws {
        func configuration(_ json: String) throws -> NFKMLXLanguageConfiguration {
            try NFKMLXLanguage.configuration(fromJSON: try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]))
        }
        let seedX = try configuration(#"""
        {"architectures":["MistralForCausalLM"],"model_type":"mistral","num_hidden_layers":32,
         "sliding_window":4096,"max_position_embeddings":32768,"rope_theta":10000.0}
        """#)
        XCTAssertEqual(seedX.slidingWindows, Array(repeating: 4096, count: 32))
        let small = try configuration(#"""
        {"architectures":["MistralForCausalLM"],"model_type":"mistral","num_hidden_layers":40,"sliding_window":null}
        """#)
        XCTAssertTrue(small.slidingWindows.isEmpty, "Mistral Small 3 states no window")
    }

    // A one-layer decoder's last position under a window of 4 sees only its last four keys, which is what
    // the unwindowed decoder computes from those four tokens alone: rotary attention depends on relative
    // positions only. Inside the window the windowed decoder takes the fused path and matches exactly.
    func testAWindowedLayerAttendsWithinItsWindow() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 1, headCount: 4, keyValueHeadCount: 2, headDimensions: 16, intermediateSize: 96,
            vocabularySize: 64, ropeTheta: 10_000, rmsEpsilon: 1e-5, tiesWordEmbeddings: false)
        let full = NFKMLXLanguage.makeNet(configuration)
        configuration.slidingWindows = [4]
        let windowed = NFKMLXLanguage.makeNet(configuration)
        windowed.update(parameters: full.parameters())
        let tokens = MLXArray([Int32(3), 9, 17, 4, 22, 8, 31, 5]).reshaped([1, 8])
        let short = tokens[0..., 0 ..< 3]
        XCTAssertEqual(abs(full(short) - windowed(short)).max().item(Float.self), 0, "inside the window")
        let banded = windowed(tokens)[0, 7]
        let lastFour = full(tokens[0..., 4 ..< 8])[0, 3]
        XCTAssertLessThan(abs(banded - lastFour).max().item(Float.self), 1e-4, "the window's last four keys")
        XCTAssertGreaterThan(abs(banded - full(tokens)[0, 7]).max().item(Float.self), 1e-3, "earlier keys are masked")
    }

    func testADenseConfigurationIsRead() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let url = directory.appendingPathComponent("config.json")
        try #"""
        {"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":1024,
         "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,
         "intermediate_size":3072,"vocab_size":151936,"rope_theta":1000000.0,
         "rms_norm_eps":1e-06,"tie_word_embeddings":true}
        """#.write(to: url, atomically: true, encoding: .utf8)

        let configuration = try NFKMLXLanguage.configuration(fromHuggingFace: url)
        XCTAssertEqual(configuration.hiddenSize, 1024)
        XCTAssertEqual(configuration.layerCount, 28)
        XCTAssertEqual(configuration.keyValueHeadCount, 8, "grouped-query attention is read")
        XCTAssertEqual(configuration.headDimensions, 128)
        XCTAssertTrue(configuration.tiesWordEmbeddings)
        XCTAssertTrue(configuration.normalizesQueryAndKey, "qwen3 normalizes queries and keys")
    }

    // MARK: The backend contract

    func testTheBackendReportsAMissingTokenizer() throws {
        try requireMLXRuntime()
        let backend = try NFKMLXLanguage.backend(weightsURL: nil, tokenizer: nil, configuration: .tiny)
        XCTAssertFalse(backend.isReady, "a backend that reads text prompts is not ready without a tokenizer")
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "hello"])))
    }

    // A release whose tokenizer is missing is refused when it is built, not at its first prompt.
    func testAReleaseWithoutATokenizerIsRefused() throws {
        try requireMLXRuntime()
        guard let store = NFKMLXValidationConfig.environment["IK_VAL_QWEN3"] else { throw XCTSkip("set IK_VAL_QWEN3") }
        let partial = try release(store, without: ["tokenizer.json", "vocab.json", "merges.txt"])
        defer { try? FileManager.default.removeItem(at: partial) }
        XCTAssertThrowsError(try NFKMLXLanguage.backend(directoryURL: partial)) { error in
            XCTAssertTrue("\(error)".contains("no readable tokenizer"), "\(error)")
        }
    }

    /// A copy of a release directory with some files left out, linked file by file.
    private func release(_ store: String, without omitted: Set<String>) throws -> URL {
        let source = URL(fileURLWithPath: store)
        let copy = FileManager.default.temporaryDirectory.appendingPathComponent("partial-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: copy, withIntermediateDirectories: true)
        for name in try FileManager.default.contentsOfDirectory(atPath: source.path) where !omitted.contains(name) {
            try FileManager.default.createSymbolicLink(at: copy.appendingPathComponent(name),
                                                       withDestinationURL: source.appendingPathComponent(name))
        }
        return copy
    }

    func testTheBackendFlattensAMessageList() throws {
        let request = NFKInferenceRequest(inputs: [NFKInputMessages: [
            ["role": "system", "content": "be brief"],
            ["role": "user", "content": "hello"],
        ]])
        XCTAssertEqual(try NFKMLXLanguageBackend.prompt(from: request), "be brief\nhello")
    }

    func testAMessageListWinsOverTheRawPromptARequestAlsoCarries() throws {
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello",
                                                   NFKInputMessages: [["role": "user", "content": "hello"]]])
        XCTAssertEqual(try NFKMLXLanguageBackend.prompt(from: request, template: .chatML),
                       "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n")
        XCTAssertEqual(try NFKMLXLanguageBackend.prompt(from: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"]),
                                                        template: .chatML), "hello")
    }

    // MARK: A bounded cache

    // The window is the whole point: memory stops growing with the conversation.
    func testAWindowedCacheStopsGrowing() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, window: 8)
        for token in 0 ..< 40 {
            _ = net(MLXArray([Int32(token % 100)]).reshaped([1, 1]), cache: cache)
        }
        XCTAssertEqual(cache.offset, 40, "the position count is absolute and keeps counting")
        XCTAssertLessThanOrEqual(cache.retainedLength(), 8, "but the rows retained are bounded")
        XCTAssertGreaterThan(cache.retainedLength(), 1)
    }

    // An unbounded cache retains everything, which is what makes the bound a deliberate choice.
    func testAnUnboundedCacheRetainsEveryPosition() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        for token in 0 ..< 12 {
            _ = net(MLXArray([Int32(token)]).reshaped([1, 1]), cache: cache)
        }
        XCTAssertEqual(cache.offset, 12)
        XCTAssertEqual(cache.retainedLength(), 12)
    }

    // The exactness condition. While the sequence fits inside the window, a bounded cache has dropped
    // nothing, so it must agree with an unbounded one to the last bit. Past the window it diverges,
    // and that divergence is the approximation being bought — not a defect.
    func testABoundedCacheIsExactUntilItStartsDropping() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let prompt: [Int32] = [3, 17, 42, 8, 91, 12, 55, 7]
        let window = 6

        let unbounded = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        let bounded = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, window: window)

        for (index, token) in prompt.enumerated() {
            let a = net(MLXArray([token]).reshaped([1, 1]), cache: unbounded)
            let b = net(MLXArray([token]).reshaped([1, 1]), cache: bounded)
            eval(a, b)
            let worst = zip(a[0, -1].asArray(Float.self), b[0, -1].asArray(Float.self))
                .map { abs($0 - $1) }.max() ?? 0
            if index < window {
                XCTAssertLessThan(worst, 1e-5,
                                  "step \(index) is inside the window, so nothing has been dropped")
            }
        }
        XCTAssertEqual(unbounded.retainedLength(), prompt.count)
        XCTAssertLessThanOrEqual(bounded.retainedLength(), window)
    }

    // A prefill longer than one token must still agree, which is where the mask width matters: it is
    // built against the rows the pass will actually see, not against the absolute position count.
    func testAPrefillIntoABoundedCacheAgreesWithSteppingIntoIt() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let prompt: [Int32] = [5, 9, 11, 2]

        let stepped = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, window: 16)
        var last = MLXArray.zeros([1])
        for token in prompt {
            last = net(MLXArray([token]).reshaped([1, 1]), cache: stepped)[0, -1]
        }
        let prefilled = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, window: 16)
        let whole = net(MLXArray(prompt).reshaped([1, prompt.count]), cache: prefilled)[0, -1]
        eval(last, whole)

        XCTAssertEqual(stepped.offset, prefilled.offset)
        let worst = zip(last.asArray(Float.self), whole.asArray(Float.self))
            .map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(worst, 2e-3, "a prefill and a walk reach the same state")
    }

    // A prefill that follows a trim is the case the mask width was wrong for before: the cache holds
    // fewer rows than the offset says, and a mask sized to the offset would not match the keys.
    func testAPrefillAfterTheWindowHasTrimmedStillRuns() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, window: 4)
        for token in 0 ..< 10 {
            _ = net(MLXArray([Int32(token)]).reshaped([1, 1]), cache: cache)
        }
        XCTAssertGreaterThan(cache.offset, cache.retainedLength(),
                             "the premise: more seen than retained")

        let logits = net(MLXArray([Int32(1), 2, 3]).reshaped([1, 3]), cache: cache)
        eval(logits)
        XCTAssertEqual(logits.shape, [1, 3, net.configuration.vocabularySize])
        XCTAssertEqual(cache.offset, 13)
    }

    // The rotary offset is the ABSOLUTE position, so a token's angle does not change when older rows
    // are dropped. Reusing the retained count here would silently rewind every remaining position.
    func testTheRotaryOffsetIgnoresWhatTheWindowDropped() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, window: 4)
        for token in 0 ..< 9 {
            _ = net(MLXArray([Int32(token)]).reshaped([1, 1]), cache: cache)
        }
        XCTAssertEqual(cache.offset, 9)
        XCTAssertLessThanOrEqual(cache.retainedLength(), 4)
        XCTAssertEqual(cache.maskCacheLength, 3, "one short of the window, which is what a step reads")
    }

    // MARK: Rollback

    private func lastLogits(_ net: NFKMLXLanguageNet, _ tokens: [Int], cache: NFKMLXKeyValueCache) -> [Float] {
        let logits = net(MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count]), cache: cache)
        eval(logits)
        return logits[0, -1].asArray(Float.self)
    }

    private func worstDifference(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
    }

    // Rolling back must leave the cache exactly as it was before the discarded positions were
    // written: a step after the rollback matches a step on a cache that never saw them.
    func testARollbackRestoresTheEarlierState() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let prompt = [3, 17, 42, 8]
        let rolled = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        _ = lastLogits(net, prompt, cache: rolled)
        _ = lastLogits(net, [91, 5], cache: rolled)
        XCTAssertTrue(rolled.rollback(by: 2))
        XCTAssertEqual(rolled.offset, prompt.count)
        XCTAssertEqual(rolled.retainedLength(), prompt.count)
        let afterRollback = lastLogits(net, [60], cache: rolled)

        let fresh = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        _ = lastLogits(net, prompt, cache: fresh)
        let expected = lastLogits(net, [60], cache: fresh)
        XCTAssertLessThan(worstDifference(afterRollback, expected), 2e-3)
    }

    /// The tiny geometry's 16-wide heads admit no MLX quantization group, so the quantized tests
    /// widen the head to 64.
    private func wideHeadNet() -> NFKMLXLanguageNet {
        NFKMLXLanguage.makeNet(NFKMLXLanguageConfiguration(
            hiddenSize: 128, layerCount: 2, headCount: 2, keyValueHeadCount: 1, headDimensions: 64,
            intermediateSize: 128, vocabularySize: 512, ropeTheta: 10_000))
    }

    func testAQuantizedCacheRollsBackToo() throws {
        try requireMLXRuntime()
        let net = wideHeadNet()
        let quantization = NFKMLXKeyValueCache.Quantization(bits: 8, groupSize: 64)
        let rolled = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, quantization: quantization)
        _ = lastLogits(net, [3, 17, 42], cache: rolled)
        _ = lastLogits(net, [8, 91, 5], cache: rolled)
        XCTAssertTrue(rolled.rollback(by: 3))
        let afterRollback = lastLogits(net, [60], cache: rolled)

        let fresh = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, quantization: quantization)
        _ = lastLogits(net, [3, 17, 42], cache: fresh)
        let expected = lastLogits(net, [60], cache: fresh)
        XCTAssertLessThan(worstDifference(afterRollback, expected), 2e-3)
    }

    // Every width the catalog offers packs a decoder's weights and its cache: the reconstruction tightens
    // with each bit, and a decoder quantized at each width decodes 70 positions through a cache packed at
    // the same width, two groups of 32 keys per channel and a residual.
    func testEveryCatalogBitWidthPacksTheWeightsAndTheCache() throws {
        try requireMLXRuntime()
        let widths = NFKMLXLoadProfile.bitWidths
        MLXRandom.seed(5)
        let weight = MLXRandom.normal([64, 256])
        let errors = widths.map { bits -> Float in
            let (packed, scales, biases) = quantized(weight, groupSize: 64, bits: bits)
            let restored = dequantized(packed, scales: scales, biases: biases, groupSize: 64, bits: bits)
            return abs(restored - weight).mean().item(Float.self)
        }
        XCTAssertEqual(errors, errors.sorted(), "each narrower width reconstructs further from the weights: \(errors)")
        XCTAssertEqual(Set(errors).count, widths.count)

        let prompt: [Int32] = (0 ..< 70).map { (index: Int) -> Int32 in Int32((index * 7 + 3) % 512) }
        MLXRandom.seed(9)
        let reference = wideHeadNet()
        let float = stepped(reference, prompt, cache: NFKMLXKeyValueCache(layerCount: reference.configuration.layerCount))
        var cosines = [Double]()
        for bits in widths {
            MLXRandom.seed(9)
            let net = wideHeadNet()
            try NFKMLXLoadOptions([NFKModelLoadOptionQuantizationBits: bits]).applyWeightQuantization(to: net)
            let packed = net.leafModules().flattened().compactMap { $0.1 as? QuantizedLinear }
            XCTAssertFalse(packed.isEmpty)
            XCTAssertTrue(packed.allSatisfy { $0.bits == bits }, "\(bits)-bit")
            let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount,
                                            quantization: .init(bits: bits, groupSize: 32))
            let logits = stepped(net, prompt, cache: cache)
            XCTAssertTrue(logits.allSatisfy(\.isFinite), "\(bits)-bit")
            cosines.append(cosine(logits, float))
        }
        XCTAssertGreaterThan(cosines[0], cosines[cosines.count - 1], "8 bits track the float decoder closer than 2: \(cosines)")
    }

    // A mixture's stacked experts pack at the odd widths too, through the gathered quantized matmul: a tiny
    // mixture quantized at 3 and at 5 bits in groups of 32 routes and decodes, 5 bits closer to float.
    func testAMixturesExpertsPackAtTheOddWidths() throws {
        try requireMLXRuntime()
        let tokens = MLXArray((0 ..< 12).map { (index: Int) -> Int32 in Int32((index * 11 + 5) % 512) }).reshaped([1, 12])
        MLXRandom.seed(13)
        let float = NFKMLXLanguage.makeNet(.tinyMixture)
        let reference = float(tokens)[0, -1].asArray(Float.self)
        var cosines = [Double]()
        for bits in [3, 5] {
            MLXRandom.seed(13)
            let net = NFKMLXLanguage.makeNet(.tinyMixture)
            try NFKMLXQuantization.quantize(module: net, bits: bits, groupSize: 32)
            let experts = net.leafModules().flattened().compactMap { $0.1 as? NFKLMQuantizedSwitchLinear }
            XCTAssertFalse(experts.isEmpty, "\(bits)-bit")
            XCTAssertTrue(experts.allSatisfy { $0.bits == bits }, "\(bits)-bit")
            let logits = net(tokens)[0, -1].asArray(Float.self)
            XCTAssertTrue(logits.allSatisfy(\.isFinite), "\(bits)-bit")
            cosines.append(cosine(logits, reference))
        }
        XCTAssertGreaterThan(cosines[1], cosines[0], "5 bits track the float mixture closer than 3: \(cosines)")
    }

    // A key-padded forward (FLUX.2's text encoder reads one) keeps its padding under the mlx placement: the
    // fused kernel takes the padding mask as an array, so the pad rows match the torch placement's and differ
    // from an unpadded forward's.
    func testAKeyPaddedForwardUnderTheMLXPlacementMasksThePadKeys() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXLanguageConfiguration.tiny
        MLXRandom.seed(21)
        let torch = NFKMLXLanguage.makeNet(configuration)
        configuration.halfPrecisionPlacement = .mlx
        let placed = NFKMLXLanguage.makeNet(configuration)
        placed.update(parameters: torch.parameters())
        let tokens = MLXArray([5, 9, 11, 3, 0, 0].map(Int32.init)).reshaped([1, 6])
        let padding = MLXArray([true, true, true, true, false, false])
        let reference = try XCTUnwrap(torch.layerStates(tokens, keyPadding: padding).last)
        let padded = try XCTUnwrap(placed.layerStates(tokens, keyPadding: padding).last)
        let unpadded = try XCTUnwrap(placed.layerStates(tokens).last)
        XCTAssertLessThan(abs(padded - reference).max().item(Float.self), 1e-4)
        XCTAssertGreaterThan(abs(unpadded[0..., 4...] - reference[0..., 4...]).max().item(Float.self), 1e-3,
                             "the pad rows read the pad keys only without the padding mask")
    }

    // MARK: Keys grouped along the sequence

    /// Eight bits, groups of 32 positions (the smallest MLX packs) — small enough that a short prompt
    /// packs a group and leaves a residual, so every path (packed, skipped, residual) is reached.
    private let perChannel = NFKMLXKeyValueCache.Quantization(bits: 8, groupSize: 32, keyAxis: .sequence)

    private func cosine(_ a: [Float], _ b: [Float]) -> Double {
        let dot = zip(a, b).map { Double($0) * Double($1) }.reduce(0, +)
        let na = sqrt(a.map { Double($0) * Double($0) }.reduce(0, +))
        let nb = sqrt(b.map { Double($0) * Double($0) }.reduce(0, +))
        return dot / (na * nb)
    }

    private func stepped(_ net: NFKMLXLanguageNet, _ tokens: [Int32], cache: NFKMLXKeyValueCache) -> [Float] {
        var last = [Float]()
        for token in tokens {
            let logits = net(MLXArray([token]).reshaped([1, 1]), cache: cache)
            eval(logits)
            last = logits[0, -1].asArray(Float.self)
        }
        return last
    }

    // A prompt of 50 positions packs one group of 32 and leaves 18 in the residual; the read tracks
    // the float cache. One prefill pass packs the same group the steps did — the stored arrays are
    // compared directly, because the logits legitimately differ: while stepping, the early positions
    // attended to keys still in the float residual that the prefill attended to already packed.
    func testAPerChannelKeyCacheTracksTheFloatLogits() throws {
        try requireMLXRuntime()
        let net = wideHeadNet()
        let prompt: [Int32] = (0 ..< 50).map { (index: Int) -> Int32 in Int32((index * 7 + 3) % 512) }
        let float = stepped(net, prompt, cache: NFKMLXKeyValueCache(layerCount: 2))
        let packed = NFKMLXKeyValueCache(layerCount: 2, quantization: perChannel)
        let decoded = stepped(net, prompt, cache: packed)
        XCTAssertGreaterThan(cosine(decoded, float), 0.99, "per-channel keys track the float cache")
        XCTAssertEqual(packed.retainedLength(), 50)

        let prefilled = NFKMLXKeyValueCache(layerCount: 2, quantization: perChannel)
        let logits = net(MLXArray(prompt).reshaped([1, prompt.count]), cache: prefilled)
        eval(logits)
        XCTAssertGreaterThan(cosine(logits[0, -1].asArray(Float.self), decoded), 0.99)
        // Layer 0's keys depend on the embeddings alone, so its packed group is the same either way;
        // a deeper layer's keys carry the difference in what the early positions attended to.
        let steppedArrays = packed.exportedArrays(), prefilledArrays = prefilled.exportedArrays()
        for key in ["layer.0.key_groups", "layer.0.key_group_scales", "layer.0.key_residual"] {
            let a = try XCTUnwrap(steppedArrays[key], key), b = try XCTUnwrap(prefilledArrays[key], key)
            XCTAssertEqual(a.shape, b.shape, key)
            XCTAssertLessThan(abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self), 1e-2,
                              "\(key): prefill and stepping pack the same positions")
        }
        XCTAssertEqual(steppedArrays["layer.0.key_residual"]?.dim(2), 18)
    }

    // A rollback inside the residual, or of everything, is exact: re-feeding the same tokens lands
    // where a run that never rolled back lands. A rollback that cuts INTO a packed group returns the
    // group's surviving positions to the residual dequantized, so the re-fed tokens attend to keys
    // the original run saw in full precision; that is lossy by construction and is held to a cosine.
    func testAPerChannelKeyCacheRollsBackIntoAPackedGroup() throws {
        try requireMLXRuntime()
        let net = wideHeadNet()
        let prompt: [Int32] = (0 ..< 40).map { (index: Int) -> Int32 in Int32((index * 11 + 5) % 512) }
        let fresh = NFKMLXKeyValueCache(layerCount: 2, quantization: perChannel)
        _ = stepped(net, prompt, cache: fresh)
        let expected = stepped(net, [60], cache: fresh)

        for (count, exact) in [(5, true), (8, true), (12, false), (40, true)] {   // in the residual; exactly it; into the group; everything
            let rolled = NFKMLXKeyValueCache(layerCount: 2, quantization: perChannel)
            _ = stepped(net, prompt, cache: rolled)
            XCTAssertTrue(rolled.rollback(by: count))
            XCTAssertEqual(rolled.offset, 40 - count)
            XCTAssertEqual(rolled.retainedLength(), 40 - count)
            _ = stepped(net, Array(prompt.suffix(count)), cache: rolled)
            let afterRollback = stepped(net, [60], cache: rolled)
            if exact {
                XCTAssertLessThan(worstDifference(afterRollback, expected), 2e-3, "rollback by \(count)")
            } else {
                XCTAssertGreaterThan(cosine(afterRollback, expected), 0.99, "rollback by \(count) into the group")
            }
        }
    }

    // A window drops the oldest positions from the packed groups too, part of a group included. The
    // window here is wider than a group, so the group packs and then has its front skipped; the read
    // tracks the float window. A rollback inside a window re-feeds tokens against a SHORTER context
    // than the original run had (the dropped positions are gone for good), so it is compared with a
    // float window doing the same rollback rather than with the uninterrupted run.
    func testAPerChannelWindowedCacheTracksTheFloatWindow() throws {
        try requireMLXRuntime()
        let net = wideHeadNet()
        let prompt: [Int32] = (0 ..< 60).map { (index: Int) -> Int32 in Int32((index * 13 + 7) % 512) }
        let float = stepped(net, prompt, cache: NFKMLXKeyValueCache(layerCount: 2, window: 40))
        let windowed = NFKMLXKeyValueCache(layerCount: 2, window: 40, quantization: perChannel)
        let decoded = stepped(net, prompt, cache: windowed)
        XCTAssertGreaterThan(cosine(decoded, float), 0.99, "the per-channel window tracks the float window")
        XCTAssertEqual(windowed.retainedLength(), 40)
        let arrays = windowed.exportedArrays()
        XCTAssertEqual(arrays["layer.0.key_group_scales"]?.dim(3), 1, "one group of 32 is packed")
        XCTAssertEqual(arrays["layer.0.key_skip"]?.item(Int32.self), 20, "the window took 20 positions off its front")
        XCTAssertEqual(arrays["layer.0.key_residual"]?.dim(2), 28)

        func rolledBack(_ cache: NFKMLXKeyValueCache) -> [Float] {
            _ = stepped(net, prompt, cache: cache)
            XCTAssertTrue(cache.rollback(by: 7))
            _ = stepped(net, Array(prompt.suffix(7)), cache: cache)
            return stepped(net, [60], cache: cache)
        }
        let floatRolled = rolledBack(NFKMLXKeyValueCache(layerCount: 2, window: 40))
        let rolled = NFKMLXKeyValueCache(layerCount: 2, window: 40, quantization: perChannel)
        XCTAssertGreaterThan(cosine(rolledBack(rolled), floatRolled), 0.99)
        XCTAssertFalse(rolled.rollback(by: 45), "positions the window dropped cannot be recovered")
    }

    // The per-channel layout persists and restores through the prompt cache, groups, skip, and
    // residual alike, so a continuation from disk equals the direct run.
    func testAPerChannelPromptCacheRoundTripsThroughDisk() throws {
        try requireMLXRuntime()
        let net = wideHeadNet()
        let saved = NFKMLXPromptCache(layerCount: 2, quantization: perChannel)
        let system: [Int] = (0 ..< 40).map { (index: Int) -> Int in Int((index * 3 + 1) % 512) }
        _ = net.generate(prompt: system, options: greedy(2), promptCache: saved)
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("prompt-cache-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try saved.save(to: url)

        let loaded = try NFKMLXPromptCache.load(from: url)
        XCTAssertEqual(loaded.tokens, saved.tokens)
        XCTAssertEqual(loaded.quantization, perChannel, "the key axis survives the metadata")
        let followUp = system + [60, 22]
        let continued = net.generate(prompt: followUp, options: greedy(5), promptCache: loaded)
        var options = greedy(5)
        options.cacheQuantization = perChannel
        XCTAssertEqual(continued, net.generate(prompt: followUp, options: options))
    }

    func testTheRequestKeySelectsPerChannelKeys() throws {
        var options = NFKMLXGenerationOptions()
        try NFKMLXLanguageBackend.applyMLXParameters(
            from: NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"],
                                      parameters: [NFKMLXGenerationParameterKey.cacheQuantizationBits: 4,
                                                   NFKMLXGenerationParameterKey.cacheQuantizationGroupSize: 32,
                                                   NFKMLXGenerationParameterKey.cacheQuantizationPerChannelKeys: false]),
            to: &options)
        XCTAssertEqual(options.cacheQuantization, .init(bits: 4, groupSize: 32, keyAxis: .headDimension))
        try NFKMLXLanguageBackend.applyMLXParameters(
            from: NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"],
                                      parameters: [NFKMLXGenerationParameterKey.cacheQuantizationBits: 8]),
            to: &options)
        XCTAssertEqual(options.cacheQuantization, .init(bits: 8, groupSize: 64, keyAxis: .sequence),
                       "per-channel keys by default")
    }

    func testACacheQuantizationMLXCannotPackIsRefused() {
        typealias Quantization = NFKMLXKeyValueCache.Quantization
        func refusal(_ quantization: Quantization, headDimensions: Int) -> String? {
            do {
                try quantization.validate(headDimensions: headDimensions)
                return nil
            } catch NFKMLXError.unsupportedConfiguration(let reason) {
                return reason
            } catch {
                return "\(error)"
            }
        }
        XCTAssertNil(refusal(Quantization(bits: 8, groupSize: 64), headDimensions: 128))
        XCTAssertNil(refusal(Quantization(bits: 4, groupSize: 32), headDimensions: 96))
        for bits in [1, 7, 16] {
            let reason = refusal(Quantization(bits: bits, groupSize: 64), headDimensions: 128)
            XCTAssertEqual(reason?.hasSuffix("asks for \(bits)"), true, reason ?? "\(bits) bits pass")
        }
        for groupSize in [0, 16, 48, 256] {
            let reason = refusal(Quantization(bits: 8, groupSize: groupSize), headDimensions: 768)
            XCTAssertEqual(reason?.hasSuffix("asks for \(groupSize)"), true, reason ?? "a group of \(groupSize) passes")
        }
        let undivided = refusal(Quantization(bits: 8, groupSize: 64), headDimensions: 96)
        XCTAssertEqual(undivided?.hasSuffix("head dimension 96"), true, undivided ?? "64 passes for 96")
    }

    // MLX stops the process on these settings, so the request is refused before a cache is built.
    func testARequestForACacheQuantizationMLXCannotPackFailsAndTheNextRequestRuns() throws {
        try requireMLXRuntime()
        let directory = try releaseDirectory()
        let tokenizer = try NFKTokenizer(forManifest: ["tokenizer": ["type": "bpe-bytelevel"]], directory: directory)
        let backend = NFKMLXLanguageBackend(net: wideHeadNet(), tokenizer: tokenizer, identifier: "wide")
        let unsupported: [[String: Any]] = [
            [NFKMLXGenerationParameterKey.cacheQuantizationBits: 8, NFKMLXGenerationParameterKey.cacheQuantizationGroupSize: 16],
            [NFKMLXGenerationParameterKey.cacheQuantizationBits: 8, NFKMLXGenerationParameterKey.cacheQuantizationGroupSize: 0],
            [NFKMLXGenerationParameterKey.cacheQuantizationBits: 7],
            [NFKMLXGenerationParameterKey.cacheQuantizationBits: 8, NFKMLXGenerationParameterKey.cacheQuantizationGroupSize: 128],
        ]
        for parameters in unsupported {
            let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello hello"],
                                              parameters: parameters.merging([NFKParameterMaxTokens: 2]) { first, _ in first })
            XCTAssertThrowsError(try backend.runInference(for: request), "\(parameters)")
        }
        let supported = NFKInferenceRequest(inputs: [NFKInputPrompt: "hello hello"],
                                            parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 2,
                                                         NFKMLXGenerationParameterKey.cacheQuantizationBits: 8])
        XCTAssertNotNil(try backend.runInference(for: supported).output(forKey: NFKOutputUsage))
    }

    // A window drops positions for good, so a rollback that would need them is refused and changes
    // nothing, which is what tells a prompt cache to rebuild instead.
    func testARollbackPastTheWindowIsRefused() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, window: 4)
        for token in 0 ..< 8 {
            _ = net(MLXArray([Int32(token)]).reshaped([1, 1]), cache: cache)
        }
        XCTAssertTrue(cache.rollback(by: 2))
        XCTAssertEqual(cache.offset, 6)
        XCTAssertFalse(cache.rollback(by: 5), "the dropped positions cannot be recovered")
        XCTAssertEqual(cache.offset, 6, "a refused rollback leaves the cache untouched")
        XCTAssertTrue(cache.rollback(by: 0))
    }

    // MARK: Prompt cache

    private func greedy(_ maxTokens: Int) -> NFKMLXGenerationOptions {
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = maxTokens
        return options
    }

    // A follow-up prompt that extends the last one produces what a fresh run produces, and the
    // cache records exactly the tokens it holds rows for.
    func testAPromptCacheContinuesAConversationExactly() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let promptCache = NFKMLXPromptCache(layerCount: net.configuration.layerCount)
        let first = [3, 17, 42, 8]
        let reply = net.generate(prompt: first, options: greedy(6), promptCache: promptCache)
        XCTAssertEqual(reply.count, 6)
        XCTAssertEqual(promptCache.tokens, first + reply, "every fed token is recorded")

        let second = first + reply + [91, 5, 60]
        let continued = net.generate(prompt: second, options: greedy(6), promptCache: promptCache)
        let fresh = net.generate(prompt: second, options: greedy(6))
        XCTAssertEqual(continued, fresh)
        XCTAssertEqual(promptCache.tokens, second + continued)
    }

    func testAPromptCacheRollsBackToWhereANewPromptDiverges() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let promptCache = NFKMLXPromptCache(layerCount: net.configuration.layerCount)
        _ = net.generate(prompt: [1, 2, 3, 4], options: greedy(3), promptCache: promptCache)
        XCTAssertEqual(promptCache.align(to: [1, 2, 9, 9]), 2)
        XCTAssertEqual(promptCache.tokens, [1, 2])
        XCTAssertEqual(promptCache.cache.offset, 2)
        // A prompt the cache holds in full still leaves its last token to run, so logits exist.
        _ = net.generate(prompt: [1, 2, 9, 9], options: greedy(2), promptCache: promptCache)
        XCTAssertEqual(promptCache.align(to: [1, 2, 9, 9]), 3)
        // Nothing shared: the cache empties.
        XCTAssertEqual(promptCache.align(to: [7, 7]), 0)
        XCTAssertTrue(promptCache.tokens.isEmpty)
    }

    // Past a window the shared prefix may lie in dropped positions; the cache rebuilds rather than
    // producing rows it cannot recover, and the output is still the fresh run's.
    func testAWindowedPromptCacheRebuildsWhenItCannotRollBack() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let promptCache = NFKMLXPromptCache(layerCount: net.configuration.layerCount, window: 4)
        _ = net.generate(prompt: [3, 17, 42, 8, 91], options: greedy(4), promptCache: promptCache)
        let diverging = [3, 9, 9, 9, 9]
        let continued = net.generate(prompt: diverging, options: greedy(3), promptCache: promptCache)
        var windowed = greedy(3)
        windowed.contextWindow = 4
        XCTAssertEqual(continued, net.generate(prompt: diverging, options: windowed))
        XCTAssertEqual(promptCache.tokens, diverging + continued)
    }

    func testAPromptCacheRoundTripsThroughDisk() throws {
        try requireMLXRuntime()
        let net = wideHeadNet()
        for quantization in [nil, NFKMLXKeyValueCache.Quantization(bits: 8, groupSize: 64)] {
            let saved = NFKMLXPromptCache(layerCount: net.configuration.layerCount, quantization: quantization)
            let system = [3, 17, 42, 8, 91, 5]
            _ = net.generate(prompt: system, options: greedy(2), promptCache: saved)
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("prompt-cache-\(UUID().uuidString).safetensors")
            defer { try? FileManager.default.removeItem(at: url) }
            try saved.save(to: url)

            let loaded = try NFKMLXPromptCache.load(from: url)
            XCTAssertEqual(loaded.tokens, saved.tokens)
            XCTAssertEqual(loaded.quantization, quantization)
            let followUp = system + [60, 22]
            let continued = net.generate(prompt: followUp, options: greedy(5), promptCache: loaded)
            var options = greedy(5)
            options.cacheQuantization = quantization
            XCTAssertEqual(continued, net.generate(prompt: followUp, options: options))
        }
    }

    // MARK: Speculative decoding

    // The whole point: the output is the plain run's output. A draft that IS the target accepts
    // every proposal; an unrelated draft rejects most of them; the tokens are identical either way.
    func testGreedySpeculativeDecodingMatchesPlainDecoding() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let prompt = [3, 17, 42, 8]
        let plain = net.generate(prompt: prompt, options: greedy(24))

        var report = NFKMLXSpeculativeReport()
        let selfDrafted = net.generate(prompt: prompt, options: greedy(24), draft: net, report: &report)
        XCTAssertEqual(selfDrafted, plain)
        XCTAssertEqual(report.accepted, report.proposed, "a draft identical to the target is always right")
        XCTAssertGreaterThan(report.rounds, 0)

        var stranger = NFKMLXSpeculativeReport()
        let otherDrafted = net.generate(prompt: prompt, options: greedy(24), draft: tinyNet(), report: &stranger)
        XCTAssertEqual(otherDrafted, plain, "a wrong draft costs time, never correctness")
        XCTAssertGreaterThan(stranger.rounds, 0)
    }

    // The penalty reads each verified row over the proposals before it, so a drafted run keeps the plain run's
    // tokens, whether the draft agrees or not, and a run continuing a cached prompt keeps them too.
    func testAPenalizedDraftedRunMatchesThePenalizedPlainRun() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let prompt = [3, 17, 42, 8]
        // A penalty this large moves a greedy run off any token it holds, whatever the seed.
        var options = greedy(24)
        options.repetitionPenalty = 1000
        let plain = net.generate(prompt: prompt, options: options)
        XCTAssertNotEqual(plain, net.generate(prompt: prompt, options: greedy(24)), "the penalty moves this run")
        for draft in [net, tinyNet()] {
            var report = NFKMLXSpeculativeReport()
            XCTAssertEqual(net.generate(prompt: prompt, options: options, draft: draft, report: &report), plain)
            XCTAssertGreaterThan(report.rounds, 0)
        }
        let cache = NFKMLXPromptCache(layerCount: net.configuration.layerCount)
        _ = net.generate(prompt: Array(prompt.prefix(3)), options: greedy(1), promptCache: cache)
        XCTAssertEqual(net.generate(prompt: prompt, options: options, promptCache: cache), plain,
                       "the penalty covers the prompt's cached tokens")
    }

    func testSpeculativeDecodingHonorsStopsAndTheHandler() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let draft = tinyNet()
        let plain = net.generate(prompt: [7], options: greedy(12))
        var stopping = greedy(12)
        stopping.stopTokens = [plain[0]]
        XCTAssertTrue(net.generate(prompt: [7], options: stopping, draft: draft).isEmpty)
        // A stop token that first appears mid-run ends the run exactly there.
        if let later = plain.indices.dropFirst().first(where: { !plain[..<$0].contains(plain[$0]) }) {
            stopping.stopTokens = [plain[later]]
            XCTAssertEqual(net.generate(prompt: [7], options: stopping, draft: draft),
                           Array(plain.prefix(later)))
        }

        var seen = 0
        let cut = net.generate(prompt: [7], options: greedy(12), draft: draft) { _ in
            seen += 1
            return seen < 3
        }
        XCTAssertEqual(cut, Array(plain.prefix(3)))
        XCTAssertEqual(net.generate(prompt: [7], options: greedy(5), draft: draft), Array(plain.prefix(5)))
    }

    // Sampling: an identical draft passes the acceptance test with probability one at every
    // position, and a foreign one still produces in-vocabulary tokens to the requested length.
    func testSampledSpeculativeDecodingAcceptsAnIdenticalDraft() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        var options = NFKMLXGenerationOptions()
        options.temperature = 0.8
        options.topP = 0.9
        options.maxTokens = 16
        options.seed = 3
        var report = NFKMLXSpeculativeReport()
        let produced = net.generate(prompt: [3, 17], options: options, draft: net, report: &report)
        XCTAssertEqual(produced.count, 16)
        XCTAssertEqual(report.acceptanceRate, 1, accuracy: 1e-9)

        var foreign = NFKMLXSpeculativeReport()
        let other = net.generate(prompt: [3, 17], options: options, draft: tinyNet(), report: &foreign)
        XCTAssertEqual(other.count, 16)
        XCTAssertTrue(other.allSatisfy { $0 >= 0 && $0 < net.configuration.vocabularySize })
    }

    func testSpeculativeDecodingReusesAPromptCache() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let draft = tinyNet()
        let promptCache = NFKMLXPromptCache(layerCount: net.configuration.layerCount)
        let first = [3, 17, 42, 8]
        let reply = net.generate(prompt: first, options: greedy(6), draft: draft, promptCache: promptCache)
        XCTAssertEqual(reply, net.generate(prompt: first, options: greedy(6)))
        // What the cache holds past the prompt is what was FED: the accepted proposals, which are
        // the target's own greedy choices, so they are a prefix of a longer plain run even when a
        // round accepted more than the token budget let it emit.
        XCTAssertTrue(promptCache.tokens.starts(with: first))
        let fed = Array(promptCache.tokens.dropFirst(first.count))
        XCTAssertTrue(net.generate(prompt: first, options: greedy(40)).starts(with: fed))

        let second = first + reply + [91, 5]
        let continued = net.generate(prompt: second, options: greedy(6), draft: draft, promptCache: promptCache)
        XCTAssertEqual(continued, net.generate(prompt: second, options: greedy(6)))
    }

    // MARK: Mixture of experts

    private func tinyMixtureNet() -> NFKMLXLanguageNet { NFKMLXLanguage.makeNet(.tinyMixture) }

    func testTheMixtureFeedForwardProducesLogitsForEveryPosition() throws {
        try requireMLXRuntime()
        let net = tinyMixtureNet()
        let logits = net(MLXArray([3, 17, 42, 8].map { Int32($0) }).reshaped([1, 4]))
        eval(logits)
        XCTAssertEqual(logits.shape, [1, 4, NFKMLXLanguageConfiguration.tinyMixture.vocabularySize])
        XCTAssertTrue(logits.asArray(Float.self).allSatisfy(\.isFinite))
        XCTAssertTrue(net.model.layers[0].feedForward is NFKLMMixtureFeedForward)
        XCTAssertTrue(tinyNet().model.layers[0].feedForward is NFKLMFeedForward)
    }

    // A release stores each expert as its own tensor, in Qwen3-MoE's spelling or Mixtral's; the
    // loader stacks them into the module's one tensor per projection, in expert order.
    func testPerExpertTensorsStackIntoTheModuleLayout() throws {
        try requireMLXRuntime()
        let source = tinyMixtureNet()
        let tokens = MLXArray([3, 17, 42, 8, 91].map { Int32($0) }).reshaped([1, 5])
        let expected = source(tokens)
        eval(expected)

        // Unstack into the two released spellings, one per layer, with the experts shuffled so the
        // order the loader restores is the index's and not the file's.
        var released = [(String, MLXArray)]()
        for (name, value) in source.parameters().flattened() {
            guard name.contains(".mlp.experts.") else {
                released.append((name, value))
                continue
            }
            let parts = name.components(separatedBy: ".")        // model.layers.L.mlp.experts.proj.weight
            let layer = parts[2], projection = parts[5]
            for expert in (0 ..< value.dim(0)).reversed() {
                let key = layer == "0"
                    ? "model.layers.0.mlp.experts.\(expert).\(projection).weight"
                    : "model.layers.\(layer).block_sparse_moe.experts.\(expert)."
                        + ["gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"][projection]! + ".weight"
                released.append((key, value[expert]))
            }
        }
        let mapped = NFKMLXLanguage.stackingExperts(released.map { (NFKMLXLanguage.moduleKey(forRelease: $0.0), $0.1) })
        XCTAssertEqual(Set(mapped.map(\.0)), Set(source.parameters().flattened().map(\.0)))

        let loaded = tinyMixtureNet()
        try NFKMLXWeights.apply(mapped, to: loaded, verifyShapes: true)
        let actual = loaded(tokens)
        eval(actual)
        XCTAssertEqual(actual.asArray(Float.self), expected.asArray(Float.self))
    }

    // Quantizing packs the stacked experts too, the checkpoint records it, and the loader rebuilds
    // the packed structure before applying — the same contract the dense layers have.
    func testAQuantizedMixtureRoundTripsThroughTheCheckpoint() throws {
        try requireMLXRuntime()
        let net = tinyMixtureNet()
        try NFKMLXQuantization.quantize(module: net, bits: 8, groupSize: 32)
        XCTAssertTrue(net.model.layers[0].feedForward is NFKLMMixtureFeedForward)
        let experts = (net.model.layers[0].feedForward as! NFKLMMixtureFeedForward).experts as! NFKLMSwitchGLU
        XCTAssertTrue(experts.gate is NFKLMQuantizedSwitchLinear)
        XCTAssertTrue(experts.down is NFKLMQuantizedSwitchLinear)
        let tokens = MLXArray([3, 17, 42, 8].map { Int32($0) }).reshaped([1, 4])
        let expected = net(tokens)
        eval(expected)

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mixture-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXWeights.save(net, to: url)

        let loaded = tinyMixtureNet()
        try NFKMLXLanguage.loadWeights(into: loaded, from: url)
        let reloaded = (loaded.model.layers[0].feedForward as! NFKLMMixtureFeedForward).experts as! NFKLMSwitchGLU
        XCTAssertTrue(reloaded.up is NFKLMQuantizedSwitchLinear)
        let actual = loaded(tokens)
        eval(actual)
        XCTAssertEqual(actual.asArray(Float.self), expected.asArray(Float.self))
    }

    func testAMixtureGeneratesThroughTheCacheAndTheDraft() throws {
        try requireMLXRuntime()
        let net = tinyMixtureNet()
        let prompt = [3, 17, 42, 8]
        let plain = net.generate(prompt: prompt, options: greedy(10))
        XCTAssertEqual(plain.count, 10)
        let promptCache = NFKMLXPromptCache(layerCount: net.configuration.layerCount)
        XCTAssertEqual(net.generate(prompt: prompt, options: greedy(10), promptCache: promptCache), plain)
        XCTAssertEqual(net.generate(prompt: prompt, options: greedy(10), draft: tinyNet()), plain,
                       "a dense draft of the same vocabulary can propose for a mixture")
    }

    // The released Qwen3-30B-A3B cannot run here, so its checkpoint is held to the module by
    // shape: every parameter this module builds must exist in the release at the built shape —
    // with a stacked expert tensor unstacked into the release's per-expert entries — and every
    // tensor the release ships must be one this module consumes, so nothing is silently skipped.
    // MLX arrays are lazy, so a 30B module costs nothing to build until it is evaluated.
    func testEveryParameterMatchesTheReleasedQwen3MoeCheckpoint() throws {
        try releasedMixtureStructure(shapesKey: "IK_SHAPES_QWEN3_MOE", configKey: "IK_CONFIG_QWEN3_MOE",
                                     label: "qwen3-30B-A3B") { geometry in
            XCTAssertEqual(geometry.expertCount, 128)
            XCTAssertEqual(geometry.activeExpertCount, 8)
            XCTAssertEqual(geometry.layerCount, 48)
        }
    }

    // The released Qwen1.5-MoE-A2.7B, the same way: its shared expert and gate, its attention biases
    // (spelled `qkv_bias` and absent from the config), and its 60 routed experts of 1408.
    func testEveryParameterMatchesTheReleasedQwen2MoeCheckpoint() throws {
        try releasedMixtureStructure(shapesKey: "IK_SHAPES_QWEN2_MOE", configKey: "IK_CONFIG_QWEN2_MOE",
                                     label: "qwen1.5-MoE-A2.7B") { geometry in
            XCTAssertEqual(geometry.expertCount, 60)
            XCTAssertEqual(geometry.activeExpertCount, 4)
            XCTAssertEqual(geometry.expertIntermediateSize, 1408)
            XCTAssertEqual(geometry.sharedExpertIntermediateSize, 5632)
            XCTAssertFalse(geometry.normalizesExpertWeights)
            XCTAssertTrue(geometry.attentionBias)
            XCTAssertEqual(geometry.layerCount, 24)
        }
    }

    private func releasedMixtureStructure(shapesKey: String, configKey: String, label: String,
                                          check: (NFKMLXLanguageConfiguration) -> Void) throws {
        try requireMLXRuntime()       // building the module initializes MLX
        var config = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { config[$0.key] = $0.value }
        }
        guard let shapesPath = config[shapesKey], let configPath = config[configKey],
              let data = FileManager.default.contents(atPath: shapesPath),
              let released = try JSONSerialization.jsonObject(with: data) as? [String: [Int]]
        else { throw XCTSkip("set \(shapesKey) and \(configKey) (Tools/validation-assets/shapes.py)") }

        let geometry = try NFKMLXLanguage.configuration(fromHuggingFace: URL(fileURLWithPath: configPath))
        check(geometry)
        let net = NFKMLXLanguage.makeNet(geometry)

        var consumed = Set<String>()
        var missing = [String]()
        var mismatched = [String]()
        for (name, value) in net.parameters().flattened() {
            // A stacked expert tensor [E, out, in] is E released tensors [out, in].
            if let range = name.range(of: ".mlp.experts."), name.hasSuffix(".weight") {
                let projection = name[range.upperBound...].dropLast(".weight".count)
                for expert in 0 ..< value.dim(0) {
                    let key = "\(name[..<range.lowerBound]).mlp.experts.\(expert).\(projection).weight"
                    guard let shape = released[key] else { missing.append(key); continue }
                    consumed.insert(key)
                    if shape != [value.dim(1), value.dim(2)] {
                        mismatched.append("\(key): built \([value.dim(1), value.dim(2)]), released \(shape)")
                    }
                }
                continue
            }
            guard let shape = released[name] else { missing.append(name); continue }
            consumed.insert(name)
            if shape != value.shape {
                mismatched.append("\(name): built \(value.shape), released \(shape)")
            }
        }
        let unaccounted = released.keys.filter { !consumed.contains($0) }.sorted()
        print("VALIDATION structure \(label): \(consumed.count) released tensors consumed, "
              + "\(missing.count) missing, \(mismatched.count) mismatched, \(unaccounted.count) unaccounted")
        XCTAssertTrue(mismatched.isEmpty, "shape mismatches:\n" + mismatched.prefix(8).joined(separator: "\n"))
        XCTAssertTrue(missing.isEmpty, "absent from the release:\n" + missing.prefix(8).joined(separator: "\n"))
        XCTAssertTrue(unaccounted.isEmpty, "released tensors nothing here reads:\n"
                      + unaccounted.prefix(8).joined(separator: "\n"))
        XCTAssertEqual(consumed.count, released.count)
    }
}
