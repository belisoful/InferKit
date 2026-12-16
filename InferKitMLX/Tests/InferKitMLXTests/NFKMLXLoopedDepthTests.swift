//
//  NFKMLXLoopedDepthTests.swift
//  InferKitMLXTests
//
//  Looped depth on the hybrid decoder: one pass is the stock stack, a per-loop cache reproduces the looped full
//  sequence, a last-loop cache stays the size of one pass, a cache peek reads without storing, and a request's
//  loop keys set the depth one run takes.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXLoopedDepthTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    /// The release's structure at a size a test runs, three periods deep so a one-period core has a prelude
    /// and a coda.
    private var small: NFKMLXHybridConfiguration {
        NFKMLXHybridConfiguration(hiddenSize: 64, layerCount: 12, intermediateSize: 128,
                                  vocabularySize: 256, headCount: 4, keyValueHeadCount: 2,
                                  headDimensions: 16, ropeTheta: 10_000, partialRotaryFactor: 0.25,
                                  gatesAttentionOutput: true,
                                  linearKeyHeadCount: 2, linearKeyHeadDimensions: 8,
                                  linearValueHeadCount: 4, linearValueHeadDimensions: 8,
                                  linearConvolutionKernel: 4, fullAttentionInterval: 4)
    }

    private func tokens(_ count: Int, seed: Int) -> [Int] {
        (0 ..< count).map { ($0 * 37 + seed * 11 + 5) % 256 }
    }

    private func fullLastLogits(_ net: NFKMLXHybridLanguageNet, _ sequence: [Int]) -> MLXArray {
        let logits = net(MLXArray(sequence.map(Int32.init)).reshaped([1, sequence.count]))[0, sequence.count - 1]
        eval(logits)
        return logits
    }

    private func worst(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    private func loopedNet(passes: Int, cacheMode: NFKMLXLoopCacheMode) throws -> NFKMLXHybridLanguageNet {
        let net = NFKMLXHybridLanguage.makeNet(small)
        eval(net)
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 4 ..< 8, passes: passes, cacheMode: cacheMode))
        return net
    }

    func testTheSlotsOfAPerLoopDepthFollowTheStack() {
        let depth = NFKMLXLoopedDepth(core: 4 ..< 8, passes: 3, cacheMode: .perLoop)
        XCTAssertEqual(depth.slotCount(layerCount: 12), 20)
        XCTAssertEqual(depth.effectiveDepth(layerCount: 12), 20)
        XCTAssertEqual(depth.slot(layer: 5, pass: 0, layerCount: 12), 5)
        XCTAssertEqual(depth.slot(layer: 5, pass: 2, layerCount: 12), 17)
        XCTAssertEqual(depth.slot(layer: 9, pass: 2, layerCount: 12), 9)
        XCTAssertEqual(depth.slotLayers(layerCount: 12), Array(0 ..< 12) + [4, 5, 6, 7, 4, 5, 6, 7])
        XCTAssertEqual((0 ..< 3).map { depth.keepsCache(pass: $0) }, [true, true, true])

        let lastLoop = NFKMLXLoopedDepth(core: 4 ..< 8, passes: 3, cacheMode: .lastLoop)
        XCTAssertEqual(lastLoop.slotCount(layerCount: 12), 12)
        XCTAssertEqual(lastLoop.slot(layer: 5, pass: 2, layerCount: 12), 5)
        XCTAssertEqual((0 ..< 3).map { lastLoop.keepsCache(pass: $0) }, [false, false, true])
    }

    func testTheCoreMustLieInsideTheStackAndOnItsPattern() {
        XCTAssertNoThrow(try NFKMLXLoopedDepth(core: 4 ..< 8, passes: 2).validate(layerCount: 12, period: 4))
        XCTAssertThrowsError(try NFKMLXLoopedDepth(core: 0 ..< 8, passes: 2).validate(layerCount: 12, period: 4))
        XCTAssertThrowsError(try NFKMLXLoopedDepth(core: 4 ..< 12, passes: 2).validate(layerCount: 12, period: 4))
        XCTAssertThrowsError(try NFKMLXLoopedDepth(core: 4 ..< 6, passes: 2).validate(layerCount: 12, period: 4))
        XCTAssertThrowsError(try NFKMLXLoopedDepth(core: 4 ..< 8, passes: 0).validate(layerCount: 12, period: 4))
        XCTAssertEqual(small.layerPatternPeriod, 4)
    }

    func testOnePassIsTheStockStack() throws {
        try requireMLXRuntime()
        let net = NFKMLXHybridLanguage.makeNet(small)
        eval(net)
        let prompt = tokens(40, seed: 1)
        let stock = fullLastLogits(net, prompt)
        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 4 ..< 8, passes: 1, extrapolation: 0.5))
        XCTAssertEqual(worst(fullLastLogits(net, prompt), stock), 0)
        XCTAssertNil(net.activeLoopedDepth)
    }

    func testMorePassesChangeTheLogits() throws {
        try requireMLXRuntime()
        let net = try loopedNet(passes: 3, cacheMode: .perLoop)
        let prompt = tokens(40, seed: 2)
        let looped = fullLastLogits(net, prompt)
        try net.setLoopedDepth(nil)
        XCTAssertGreaterThan(worst(looped, fullLastLogits(net, prompt)), 1e-3)
    }

    // Each pass keeps its own keys, values, and recurrent state, so a prompt prefilled in passes and tokens run one at
    // a time give the logits the looped full sequence gives.
    func testAPerLoopCacheGivesTheLoopedFullSequence() throws {
        try requireMLXRuntime()
        let net = try loopedNet(passes: 3, cacheMode: .perLoop)
        let prompt = tokens(150, seed: 3)
        let cache = NFKMLXHybridCache(configuration: small, loopedDepth: net.activeLoopedDepth)
        var logits = net.prefill(prompt, cache: cache, limit: 64)
        eval(logits)
        XCTAssertLessThan(worst(logits, fullLastLogits(net, prompt)), 1e-4, "the prefill's last row")
        var sequence = prompt
        for token in tokens(4, seed: 4) {
            logits = net.lastLogits(MLXArray([Int32(token)]).reshaped([1, 1]), cache: cache)[0]
            eval(logits)
            sequence.append(token)
            XCTAssertLessThan(worst(logits, fullLastLogits(net, sequence)), 1e-4, "after \(sequence.count) tokens")
        }
        XCTAssertEqual(cache.offset, sequence.count)
    }

    // A last-loop cache keeps one slot per layer. A prefill in one pass from an empty cache sees within the pass what
    // the full sequence sees, and the cache it leaves is the size a one-pass stack's is.
    func testALastLoopCacheIsTheSizeOfOnePass() throws {
        try requireMLXRuntime()
        let net = try loopedNet(passes: 3, cacheMode: .lastLoop)
        let prompt = tokens(96, seed: 5)
        let cache = NFKMLXHybridCache(configuration: small, loopedDepth: net.activeLoopedDepth)
        let logits = net.prefill(prompt, cache: cache, limit: 512)
        eval(logits)
        XCTAssertLessThan(worst(logits, fullLastLogits(net, prompt)), 1e-4)

        let stock = NFKMLXHybridLanguage.makeNet(small)
        eval(stock)
        let stockCache = NFKMLXHybridCache(configuration: small)
        eval(stock.prefill(prompt, cache: stockCache, limit: 512))
        XCTAssertEqual(cache.allocatedBytes, stockCache.allocatedBytes)

        let step = net.lastLogits(MLXArray([Int32(7)]).reshaped([1, 1]), cache: cache)
        eval(step)
        XCTAssertEqual(cache.offset, prompt.count + 1)
        XCTAssertEqual(cache.attention.retainedLength(layer: 7), prompt.count + 1)
    }

    // A peek returns the keys and values an update would, the window's trim included, and leaves the slot as it was.
    func testAPeekReadsWhatAnUpdateWouldWithoutStoring() throws {
        try requireMLXRuntime()
        func filled() -> NFKMLXKeyValueCache {
            let cache = NFKMLXKeyValueCache(layerCount: 1, window: 8)
            _ = cache.update(layer: 0, keys: MLXRandom.normal([1, 2, 6, 4], key: MLXRandom.key(1)),
                             values: MLXRandom.normal([1, 2, 6, 4], key: MLXRandom.key(2)))
            cache.advance(by: 6)
            return cache
        }
        let newKeys = MLXRandom.normal([1, 2, 5, 4], key: MLXRandom.key(3))
        let newValues = MLXRandom.normal([1, 2, 5, 4], key: MLXRandom.key(4))
        let updated = filled(), peeked = filled()
        let (updatedKeys, updatedValues) = updated.update(layer: 0, keys: newKeys, values: newValues)
        let (peekedKeys, peekedValues) = peeked.peek(slot: 0, keys: newKeys, values: newValues)
        eval(updatedKeys, updatedValues, peekedKeys, peekedValues)
        XCTAssertEqual(peekedKeys.shape, updatedKeys.shape)
        XCTAssertEqual(worst(peekedKeys, updatedKeys), 0)
        XCTAssertEqual(worst(peekedValues, updatedValues), 0)
        XCTAssertEqual(peeked.retainedLength(layer: 0), 6)
    }

    func testTheExtrapolationKeepsTheLastPassScale() throws {
        try requireMLXRuntime()
        let last = MLXRandom.normal([1, 3, 16], key: MLXRandom.key(5))
        let reference = MLXRandom.normal([1, 3, 16], key: MLXRandom.key(6))
        let pushed = NFKMLXLoopedDepth.extrapolated(last, from: reference, strength: 0.25)
        func rms(_ x: MLXArray) -> MLXArray { sqrt((x * x).mean(axis: -1)) }
        eval(pushed)
        XCTAssertLessThan(worst(rms(pushed), rms(last)), 1e-4)
        XCTAssertGreaterThan(worst(pushed, last), 1e-3)
    }

    // A per-loop conversation written to disk reads back every slot's snapshots, so a prompt that parts from it
    // resumes from a snapshot as the held conversation does.
    func testASavedPerLoopConversationResumesAsTheHeldOne() throws {
        try requireMLXRuntime()
        let depth = NFKMLXLoopedDepth(core: 4 ..< 8, passes: 2, cacheMode: .perLoop)
        let net = try loopedNet(passes: 2, cacheMode: .perLoop)
        let held = NFKMLXHybridConversation(configuration: small, window: nil, quantization: nil, adapterStrengths: nil,
                                            loopedDepth: depth)
        let prompt = tokens(150, seed: 4)
        // A turn starting at 128 places a snapshot there, inside the 140 positions the parted prompt shares.
        let stops = NFKMLXHybridConversation.snapshotPositions(start: 0, end: prompt.count, turnStart: 128)
        _ = net.prefill(prompt, cache: held.cache, limit: 64, stops: stops) { _ in held.snapshot() }
        held.record(prompt)
        held.snapshot()

        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("looped-spill-\(UUID().uuidString)", isDirectory: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("conversation.safetensors")
        try held.save(to: url)
        let loaded = try XCTUnwrap(NFKMLXHybridConversation.load(from: url, tokens: prompt, configuration: small,
                                                                 window: nil, quantization: nil, adapterStrengths: nil,
                                                                 loopedDepth: depth))

        let parted = Array(prompt[..<140]) + tokens(12, seed: 9)
        func continued(_ kept: NFKMLXHybridConversation) -> (start: Int, logits: MLXArray) {
            let start = kept.resume(for: parted)
            let logits = net.prefill(Array(parted[start...]), cache: kept.cache, limit: 64)
            eval(logits)
            return (start, logits)
        }
        let fromMemory = continued(held)
        let fromDisk = continued(loaded)
        XCTAssertEqual(fromMemory.start, 128)
        XCTAssertEqual(fromDisk.start, fromMemory.start)
        XCTAssertLessThan(worst(fromDisk.logits, fromMemory.logits), 1e-5)
    }

    // MARK: Request keys

    private typealias Key = NFKMLXGenerationParameterKey

    func testTheRequestKeysReplaceTheModelsDepth() throws {
        let model = NFKMLXLoopedDepth(core: 4 ..< 8, passes: 2)
        XCTAssertEqual(try NFKMLXLoopedDepth.resolved(parameters: [:], model: model), model)
        XCTAssertNil(try NFKMLXLoopedDepth.resolved(parameters: [:], model: nil))

        let asked = try NFKMLXLoopedDepth.resolved(
            parameters: [Key.loopCount: 3, Key.loopCacheMode: "per-loop", Key.loopExtrapolation: 0.5,
                         Key.loopExtrapolationReference: "first"], model: model)
        XCTAssertEqual(asked, NFKMLXLoopedDepth(core: 4 ..< 8, passes: 3, cacheMode: .perLoop, extrapolation: 0.5,
                                                extrapolationReference: .firstPass))
        let named = try NFKMLXLoopedDepth.resolved(parameters: [Key.loopCount: 2, Key.loopCore: "8-12"], model: nil)
        XCTAssertEqual(named, NFKMLXLoopedDepth(core: 8 ..< 12, passes: 2))
        XCTAssertNil(try NFKMLXLoopedDepth.resolved(parameters: [Key.loopCount: 1], model: nil))
    }

    func testMorePassesWithoutACoreAndMalformedKeysAreRefused() {
        XCTAssertThrowsError(try NFKMLXLoopedDepth.resolved(parameters: [Key.loopCount: 2], model: nil))
        let malformed: [[String: Any]] = [
            [Key.loopCount: 0], [Key.loopCount: 1.5], [Key.loopCount: "2"],
            [Key.loopCore: "8"], [Key.loopCore: "8-4"], [Key.loopCore: 8],
            [Key.loopCacheMode: "every-loop"], [Key.loopExtrapolation: Float.nan],
            [Key.loopExtrapolationReference: "last"],
        ]
        for parameters in malformed {
            XCTAssertThrowsError(try NFKMLXLoopedDepth.resolved(
                parameters: parameters, model: NFKMLXLoopedDepth(core: 4 ..< 8, passes: 2)), "\(parameters)")
        }
    }

    func testTheSignatureIsTheConversationsSuffix() {
        let depth = NFKMLXLoopedDepth(core: 4 ..< 8, passes: 3, cacheMode: .perLoop, extrapolation: 0.25)
        XCTAssertEqual(depth.signature, "4-8x3:per-loop:0.25:previous")
        XCTAssertEqual(NFKMLXHybridConversation.optionsSignature(window: nil, quantization: nil, adapterStrengths: nil,
                                                                 loopedDepth: depth),
                       "-|-|-|4-8x3:per-loop:0.25:previous")
        XCTAssertEqual(NFKMLXHybridConversation.optionsSignature(window: nil, quantization: nil, adapterStrengths: nil),
                       "-|-|-")
    }

    func testAPerLoopConversationBudgetsItsExtraSlots() {
        let stock = NFKMLXHybridConversation.bytes(positions: 1024, configuration: small, quantization: nil,
                                                   elementBytes: 2)
        let lastLoop = NFKMLXHybridConversation.bytes(positions: 1024, configuration: small, quantization: nil,
                                                      elementBytes: 2,
                                                      loopedDepth: NFKMLXLoopedDepth(core: 4 ..< 8, passes: 3))
        let perLoop = NFKMLXHybridConversation.bytes(positions: 1024, configuration: small, quantization: nil,
                                                     elementBytes: 2,
                                                     loopedDepth: NFKMLXLoopedDepth(core: 4 ..< 8, passes: 3,
                                                                                    cacheMode: .perLoop))
        XCTAssertEqual(lastLoop, stock)
        // The core's four layers are one full-attention layer and three linear ones, and each of the two extra
        // passes copies them.
        let attention = 2 * small.keyValueHeadCount * small.headDimensions * 2 * 1024 * 2
        let states = NFKMLXHybridConversation.stateBytes(configuration: small, elementBytes: 2) / 9 * 3
        XCTAssertEqual(perLoop - stock, attention + (NFKMLXHybridConversation.keptSnapshots + 1) * 2 * states)
    }

    func testARunsDepthOverridesTheNets() throws {
        try requireMLXRuntime()
        let net = try loopedNet(passes: 2, cacheMode: .lastLoop)
        let sequence = tokens(40, seed: 3)
        let looped = fullLastLogits(net, sequence)
        let stock = NFKMLXLoopRun.$depth.withValue(.some(nil)) { fullLastLogits(net, sequence) }
        try net.setLoopedDepth(nil)
        XCTAssertEqual(worst(stock, fullLastLogits(net, sequence)), 0)
        let asked = NFKMLXLoopRun.$depth.withValue(.some(NFKMLXLoopedDepth(core: 4 ..< 8, passes: 2))) {
            fullLastLogits(net, sequence)
        }
        XCTAssertEqual(worst(asked, looped), 0)
    }

    // MARK: The backend

    private let template = "{% for m in messages %}<{{ m.role }}>{{ m.content }}\n{% endfor %}"
        + "{% if add_generation_prompt %}<assistant>{% endif %}"

    private func backend(_ net: NFKMLXHybridLanguageNet) -> NFKMLXDecoderBackend {
        NFKMLXDecoderBackend(logits: { net($0) }, tokenizer: NFKMLXScalarTestTokenizer(vocabularySize: 256),
                             identifier: "qwen3.5", chatTemplate: template, stopTokens: [], modules: [net],
                             cached: net.cachedGeneration)
    }

    private func run(_ backend: NFKMLXDecoderBackend, _ messages: [[String: Any]],
                     _ parameters: [String: Any] = [:]) throws -> (text: String, cached: Int) {
        var all: [String: Any] = [NFKParameterTemperature: 0, NFKParameterMaxTokens: 6]
        all.merge(parameters) { $1 }
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputMessages: messages],
                                                                       parameters: all))
        let usage = result.output(forKey: NFKOutputUsage) as? [String: Any]
        return (result.output(forKey: NFKOutputText) as? String ?? "", (usage?[NFKUsageCachedTokens] as? Int) ?? -1)
    }

    // A request's loop keys run the decoder at the depth set on a net, and a follow-up at the same depth continues
    // the conversation while one at another depth starts it over.
    func testALoopRequestRunsAtTheDepthItNames() throws {
        try requireMLXRuntime()
        let net = NFKMLXHybridLanguage.makeNet(small)
        eval(net)
        let opening: [[String: Any]] = [["role": "system", "content": String(repeating: "Think twice. ", count: 8)],
                                        ["role": "user", "content": "hi"]]
        let loopKeys: [String: Any] = [Key.loopCount: 2, Key.loopCore: "4-8"]
        let served = backend(net)
        let asked = try run(served, opening, loopKeys)

        try net.setLoopedDepth(NFKMLXLoopedDepth(core: 4 ..< 8, passes: 2))
        let modelDepth = try run(backend(net), opening)
        XCTAssertEqual(asked.text, modelDepth.text)
        try net.setLoopedDepth(nil)

        let followUp = opening + [["role": "assistant", "content": asked.text], ["role": "user", "content": "more"]]
        XCTAssertGreaterThan(try run(served, followUp, loopKeys).cached, 0)
        let deeper = followUp + [["role": "assistant", "content": "ok"], ["role": "user", "content": "again"]]
        XCTAssertEqual(try run(served, deeper, [Key.loopCount: 3, Key.loopCore: "4-8"]).cached, 0)
    }

    func testACachedDecoderDeclaresTheLoopKeysAndAnUncachedOneDoesNot() throws {
        try requireMLXRuntime()
        let net = NFKMLXHybridLanguage.makeNet(small)
        XCTAssertTrue(backend(net).supportedParameterKeys.isSuperset(of: NFKMLXLoopedDepth.parameterKeys))
        let uncached = NFKMLXDecoderBackend(logits: { net($0) }, tokenizer: NFKMLXScalarTestTokenizer(vocabularySize: 256),
                                           identifier: "qwen4-exp", chatTemplate: template, stopTokens: [])
        XCTAssertTrue(uncached.supportedParameterKeys.isDisjoint(with: NFKMLXLoopedDepth.parameterKeys))
    }

    func testALoopRequestTheStackCannotTakeIsRefused() throws {
        try requireMLXRuntime()
        let net = NFKMLXHybridLanguage.makeNet(small)
        eval(net)
        let served = backend(net)
        let messages: [[String: Any]] = [["role": "user", "content": "hi"]]
        XCTAssertThrowsError(try run(served, messages, [Key.loopCount: 2]))
        XCTAssertThrowsError(try run(served, messages, [Key.loopCount: 2, Key.loopCore: "5-8"]))
        XCTAssertThrowsError(try run(served, messages, [Key.loopCount: 2, Key.loopCore: "0-8"]))
        XCTAssertEqual(served.conversationCacheCount, 0)
    }
}
