//
//  NFKMLXGemma4LoopedDepthTests.swift
//  InferKitMLXTests
//
//  The Gemma 4 decoders at a looped depth: the core's bounds, the stock stack at one pass, the cache's
//  per-pass slots against an uncached pass over the whole sequence, and the backend's loop keys.
//

import XCTest
import InferKit
import MLX
import MLXRandom
@testable import InferKitMLX

final class NFKMLXGemma4LoopedDepthTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // Eight layers alternating sliding and full, a window of 4, per-layer inputs, and a shared tail of two.
    private var eSeries: NFKMLXGemmaConfiguration {
        NFKMLXGemmaConfiguration(
            hiddenSize: 32, layerCount: 8, intermediateSize: 48, vocabularySize: 64, headCount: 2,
            keyValueHeadCount: 1, headDimensions: 16, globalHeadDimensions: 16, slidingWindow: 4,
            perLayerInputSize: 8, sharedKeyValueLayers: 2, finalLogitSoftcap: 30,
            layerTypes: (0 ..< 8).map { $0 % 2 == 1 ? .full : .sliding }, perLayerVocabularySize: 64)
    }

    // Nine layers in three periods of two sliding and one full, the 12B's shape.
    private var unified: NFKMLXGemmaConfiguration {
        var c = NFKMLXGemmaConfiguration.unifiedTiny
        c.layerCount = 9
        c.layerTypes = (0 ..< 9).map { $0 % 3 == 2 ? .full : .sliding }
        c.slidingWindow = 4
        return c
    }

    private let sequence = [3, 17, 41, 9, 60, 22, 5, 33, 48, 12, 7, 29, 51, 2]

    private func input(_ tokens: [Int]) -> MLXArray {
        MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])
    }

    private func largestDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    func testTheCoreLiesOnWholePeriodsBeforeTheSharedTail() throws {
        try requireMLXRuntime()
        XCTAssertEqual(NFKMLXGemmaConfiguration.e2b.layerPatternPeriod, 5)
        XCTAssertEqual(NFKMLXGemmaConfiguration.twelveB.layerPatternPeriod, 6)
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        XCTAssertNoThrow(try net.setLoopedDepth(NFKMLXLoopedDepth(core: 2 ..< 6, passes: 2)))
        XCTAssertThrowsError(try net.setLoopedDepth(NFKMLXLoopedDepth(core: 4 ..< 7, passes: 2)),
                             "a core past the first sharing layer")
        XCTAssertThrowsError(try net.setLoopedDepth(NFKMLXLoopedDepth(core: 1 ..< 3, passes: 2)),
                             "a core off the layer pattern")
        XCTAssertEqual(net.loopedDepth, NFKMLXLoopedDepth(core: 2 ..< 6, passes: 2), "a refused depth leaves the set one")
        var tail = eSeries
        tail.sharedKeyValueLayers = 4
        XCTAssertThrowsError(try NFKMLXGemmaLanguage.makeNet(tail).setLoopedDepth(NFKMLXLoopedDepth(core: 2 ..< 6,
                                                                                                     passes: 2)),
                             "a core whose last layers share earlier keys and values")
    }

    func testTheSlotKindsLeaveTheSharedTailOutOfEveryPass() {
        let c = eSeries
        let depth = NFKMLXLoopedDepth(core: 2 ..< 4, passes: 3, cacheMode: .perLoop)
        let kinds = c.storingSlotKinds(depth)
        XCTAssertEqual(kinds.count, 12)
        XCTAssertEqual(kinds[6], nil)
        XCTAssertEqual(kinds[7], nil)
        XCTAssertEqual(Array(kinds[8...]), [.sliding, .full, .sliding, .full], "the second and third passes' slots")
        XCTAssertEqual(c.storingSlotKinds(nil), c.layerTypes.prefix(6).map { Optional($0) } + [nil, nil])
        XCTAssertEqual(c.storingSlotKinds(NFKMLXLoopedDepth(core: 2 ..< 4, passes: 3)).count, 8, "last-loop slots")
    }

    func testOnePassRunsTheStockStack() throws {
        try requireMLXRuntime()
        MLXRandom.seed(7)
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        eval(net)
        let stockLogits = net(input(sequence))
        let stockCache = net.makeCache()
        let stockLast = net.lastLogits(input(sequence), cache: stockCache)
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 2 ..< 4, passes: 1, cacheMode: .perLoop))
        XCTAssertTrue(arrayEqual(net(input(sequence)), stockLogits).item(Bool.self), "every logit, bit for bit")
        let cache = net.makeCache()
        XCTAssertNil(cache.loopedDepth)
        XCTAssertTrue(arrayEqual(net.lastLogits(input(sequence), cache: cache), stockLast).item(Bool.self),
                      "the cached logits, bit for bit")
    }

    func testPerLoopPassesReadTheWholeLoopedSequenceAtAnyChunking() throws {
        try requireMLXRuntime()
        MLXRandom.seed(11)
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        eval(net)
        let depth = NFKMLXLoopedDepth(core: 2 ..< 4, passes: 3, cacheMode: .perLoop)
        try net.setLoopedDepth(depth)
        try checkCachedPasses(depth: depth, kinds: net.configuration.storingSlotKinds(depth), whole: { net($0) },
                              cached: { net.lastLogits($0, cache: $1) }, makeCache: net.makeCache)
    }

    func testTheUnifiedDecoderLoopsAsTheESeriesDoes() throws {
        try requireMLXRuntime()
        MLXRandom.seed(13)
        let net = NFKMLXGemmaLanguage.makeUnifiedNet(unified)
        eval(net)
        let stock = net(input(sequence))
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 3 ..< 6, passes: 1))
        XCTAssertTrue(arrayEqual(net(input(sequence)), stock).item(Bool.self), "one pass, bit for bit")
        let depth = NFKMLXLoopedDepth(core: 3 ..< 6, passes: 2, cacheMode: .perLoop)
        try net.setLoopedDepth(depth)
        XCTAssertGreaterThan(largestDifference(net(input(sequence)), stock), 1e-3, "a second pass moves the logits")
        try checkCachedPasses(depth: depth, kinds: net.configuration.storingSlotKinds(depth), whole: { net($0) },
                              cached: { net.lastLogits($0, cache: $1) }, makeCache: net.makeCache)
    }

    func testALastLoopPrefillFromAnEmptyCacheIsTheUncachedPass() throws {
        try requireMLXRuntime()
        MLXRandom.seed(17)
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        eval(net)
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 2 ..< 4, passes: 3, cacheMode: .lastLoop))
        let whole = net(input(sequence))
        let cache = net.makeCache()
        let last = net.lastLogits(input(sequence), cache: cache)
        XCTAssertLessThan(largestDifference(last, whole[0..., sequence.count - 1]), 1e-4)
        XCTAssertEqual(cache.offset, sequence.count)
    }

    func testAConversationAtALoopedDepthRollsBackEveryPass() throws {
        try requireMLXRuntime()
        MLXRandom.seed(19)
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        eval(net)
        let c = net.configuration
        let depth = NFKMLXLoopedDepth(core: 2 ..< 4, passes: 2, cacheMode: .perLoop)
        try net.setLoopedDepth(depth)
        let conversation = NFKMLXGemma4Conversation(layerTypes: c.layerTypes, slidingWindow: c.slidingWindow,
                                                    storingLayers: c.firstSharedLayer, loopedDepth: depth)
        XCTAssertNotEqual(conversation.optionsSignature,
                          NFKMLXGemma4Conversation.optionsSignature(slidingWindow: c.slidingWindow, loopedDepth: nil))
        let first = Array(sequence.prefix(10))
        _ = net.lastLogits(input(first), cache: conversation.cache)
        conversation.record(first)
        let follow = Array(sequence.prefix(8)) + [44, 45]
        XCTAssertEqual(conversation.resume(for: follow), 8, "the held prefix the window still reaches")
        let resumed = net.lastLogits(input([44, 45]), cache: conversation.cache)
        XCTAssertLessThan(largestDifference(resumed, net(input(follow))[0..., follow.count - 1]), 1e-4)
    }

    // MARK: The backend

    private func tokenizer() throws -> NFKMLXGemmaTokenizer {
        let markers = ["<eos>": 1, "<bos>": 2]
        var vocabulary = markers
        vocabulary["<unk>"] = 3
        vocabulary["\u{2581}"] = 4
        for (index, letter) in "abcdefghijklmnopqrstuvwxyz".enumerated() {
            vocabulary[String(letter)] = 5 + index
        }
        let json: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocabulary, "merges": [] as [Any], "unk_token": "<unk>"],
            "added_tokens": markers.map { ["content": $0.key, "id": $0.value, "special": true] as [String: Any] },
        ]
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("gemma4-looped-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("tokenizer.json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        return try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
    }

    private let loopKeys: [String: Any] = [NFKMLXGenerationParameterKey.loopCount: 2,
                                           NFKMLXGenerationParameterKey.loopCore: "2-4",
                                           NFKMLXGenerationParameterKey.loopCacheMode: "per-loop"]

    private func reply(_ backend: NFKMLXGemmaBackend, _ prompt: String,
                       _ parameters: [String: Any] = [:]) throws -> (text: String, cached: Int) {
        var all: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 6]
        all.merge(parameters) { $1 }
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: prompt], parameters: all))
        let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
        return (result.output(forKey: NFKOutputText) as? String ?? "", usage[NFKUsageCachedTokens] ?? -1)
    }

    func testARequestsLoopKeysRunTheDepthSetOnTheNet() throws {
        try requireMLXRuntime()
        MLXRandom.seed(37)
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        eval(net)
        let tokenizer = try tokenizer()
        let prompt = "the quiet harbour town sleeps"
        let keyed = try reply(NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "gemma",
                                                 cached: NFKMLXGemmaLanguage.cachedGeneration(net)), prompt, loopKeys)
        XCTAssertNil(net.loopedDepth, "a request's depth holds for its run alone")
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 2 ..< 4, passes: 2, cacheMode: .perLoop))
        let set = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "gemma",
                                     cached: NFKMLXGemmaLanguage.cachedGeneration(net))
        XCTAssertEqual(keyed.text, try reply(set, prompt).text)
    }

    func testACachedBackendDeclaresTheLoopKeysAndAnUncachedOneDoesNot() throws {
        try requireMLXRuntime()
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        let tokenizer = try tokenizer()
        let cached = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "gemma",
                                        cached: NFKMLXGemmaLanguage.cachedGeneration(net))
        XCTAssertTrue(cached.supportedParameterKeys.isSuperset(of: NFKMLXLoopedDepth.parameterKeys))
        let uncached = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: tokenizer, identifier: "gemma")
        XCTAssertTrue(uncached.supportedParameterKeys.isDisjoint(with: NFKMLXLoopedDepth.parameterKeys))
    }

    func testARequestsCoreIsCheckedAgainstTheStack() throws {
        try requireMLXRuntime()
        MLXRandom.seed(41)
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        eval(net)
        let backend = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: try tokenizer(), identifier: "gemma",
                                         cached: NFKMLXGemmaLanguage.cachedGeneration(net))
        typealias Key = NFKMLXGenerationParameterKey
        for (parameters, reason) in [([Key.loopCount: 2, Key.loopCore: "1-4"], "off the layer pattern"),
                                     ([Key.loopCount: 2, Key.loopCore: "4-8"], "into the shared tail"),
                                     ([Key.loopCount: 2], "with no core")] as [([String: Any], String)] {
            XCTAssertThrowsError(try reply(backend, "the town", parameters), reason)
        }
        XCTAssertNoThrow(try reply(backend, "the town", [Key.loopCount: 1]))
    }

    func testAConversationKeptAtOneDepthStartsOverAtAnother() throws {
        try requireMLXRuntime()
        MLXRandom.seed(43)
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        eval(net)
        let backend = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: try tokenizer(), identifier: "gemma",
                                         cached: NFKMLXGemmaLanguage.cachedGeneration(net))
        let opening = "tell me about the harbour"
        let followUp = opening + " and the boats"
        var looped = loopKeys
        looped[NFKParameterConversationKey] = "a"
        XCTAssertEqual(try reply(backend, opening, looped).cached, 0)
        XCTAssertGreaterThan(try reply(backend, followUp, looped).cached, 0, "the looped conversation continues")
        XCTAssertEqual(try reply(backend, followUp + " today", [NFKParameterConversationKey: "a"]).cached, 0,
                       "the stock stack starts over")
    }

    func testADraftedRequestTakesNoLoopedDepth() throws {
        try requireMLXRuntime()
        MLXRandom.seed(47)
        let net = NFKMLXGemmaLanguage.makeNet(eSeries)
        eval(net)
        let backend = NFKMLXGemmaBackend(logits: { net($0) }, tokenizer: try tokenizer(), identifier: "gemma",
                                         draft: { net($0) }, cached: NFKMLXGemmaLanguage.cachedGeneration(net))
        XCTAssertThrowsError(try reply(backend, "the town", loopKeys))
        var undrafted = loopKeys
        undrafted[NFKMLXGenerationParameterKey.draftTokens] = 0
        XCTAssertNoThrow(try reply(backend, "the town", undrafted))
    }

    // A cached prefill in two chunks, three one-token steps, and a two-token pass rolled back, each against the
    // uncached pass over the whole sequence it extends.
    private func checkCachedPasses(depth: NFKMLXLoopedDepth, kinds: [NFKMLXGemmaAttentionKind?],
                                   whole: (MLXArray) -> MLXArray, cached: (MLXArray, NFKMLXGemma3Cache) -> MLXArray,
                                   makeCache: () -> NFKMLXGemma3Cache) throws {
        let cache = makeCache()
        XCTAssertEqual(cache.loopedDepth, depth)
        let reference = whole(input(sequence))
        var position = 0
        for chunk in [5, 4, 1, 1, 1] {
            let last = cached(input(Array(sequence[position ..< (position + chunk)])), cache)
            position += chunk
            XCTAssertLessThan(largestDifference(last, reference[0..., position - 1]), 1e-4, "through \(position)")
        }
        _ = cached(input([30, 31]), cache)
        XCTAssertTrue(cache.rollback(by: 2, kinds: kinds), "a pass rolls back over every pass's slots")
        let next = sequence[..<position] + [50]
        let stepped = cached(input([50]), cache)
        XCTAssertLessThan(largestDifference(stepped, whole(input(Array(next)))[0..., next.count - 1]), 1e-4,
                          "the step after the rollback")
    }
}
