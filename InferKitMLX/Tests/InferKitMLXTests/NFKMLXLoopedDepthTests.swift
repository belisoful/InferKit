//
//  NFKMLXLoopedDepthTests.swift
//  InferKitMLXTests
//
//  Looped depth on the hybrid decoder: one pass is the stock stack, a per-loop cache reproduces the looped full
//  sequence, a last-loop cache stays the size of one pass, and a cache peek reads without storing.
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
}
