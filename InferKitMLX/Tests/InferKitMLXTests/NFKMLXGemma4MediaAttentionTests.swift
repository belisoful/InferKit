//
//  NFKMLXGemma4MediaAttentionTests.swift
//  InferKitMLXTests
//

import XCTest
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXGemma4MediaAttentionTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    func testEachRunOfPlaceholdersIsOneBlock() {
        XCTAssertEqual(NFKMLXGemmaCachedPass.blocks(of: [2, 5, 5, 9, 5, 5, 5, 3], media: [5]),
                       [-1, 0, 0, -1, 1, 1, 1, -1])
        XCTAssertEqual(NFKMLXGemmaCachedPass.blocks(of: [2, 5, 6, 3], media: [5, 6]), [-1, 0, 0, -1],
                       "adjacent placeholders of the media set run together")
        XCTAssertNil(NFKMLXGemmaCachedPass.blocks(of: [2, 9, 3], media: [5]))
    }

    func testAPassEndsOutsideABlock() {
        let blocks = [-1, 0, 0, 0, -1, 1, 1]
        XCTAssertEqual(NFKMLXGemmaCachedPass.opening(of: 3, blocks: blocks), 1)
        XCTAssertEqual(NFKMLXGemmaCachedPass.opening(of: 1, blocks: blocks), 1, "a block's first position opens it")
        XCTAssertEqual(NFKMLXGemmaCachedPass.opening(of: 4, blocks: blocks), 4)
        XCTAssertEqual(NFKMLXGemmaCachedPass.boundary(2, after: 0, blocks: blocks), 1, "the pass stops before the block")
        XCTAssertEqual(NFKMLXGemmaCachedPass.boundary(2, after: 1, blocks: blocks), 4, "a pass that opens the block holds it whole")
        XCTAssertEqual(NFKMLXGemmaCachedPass.boundary(6, after: 5, blocks: blocks), 7)
        XCTAssertEqual(NFKMLXGemmaCachedPass.boundary(4, after: 0, blocks: blocks), 4)
        XCTAssertEqual(NFKMLXGemmaCachedPass.boundary(3, after: 0, blocks: nil), 3)
    }

    func testTheBidirectionalSettingNamesTheMediaAttention() throws {
        XCTAssertEqual(try NFKMLXGemmaLanguage.mediaAttention([:], reaching: .blocks), .causal)
        XCTAssertEqual(try NFKMLXGemmaLanguage.mediaAttention(["use_bidirectional_attention": NSNull()], reaching: .blocks),
                       .causal)
        XCTAssertEqual(try NFKMLXGemmaLanguage.mediaAttention(["use_bidirectional_attention": "vision"],
                                                              reaching: .slidingBlocks), .slidingBlocks)
        XCTAssertEqual(try NFKMLXGemmaLanguage.mediaAttention(["use_bidirectional_attention": "vision"], reaching: .blocks),
                       .blocks)
        XCTAssertThrowsError(try NFKMLXGemmaLanguage.mediaAttention(["use_bidirectional_attention": "all"], reaching: .blocks))
    }

    // Six positions, a three-token picture at 1 ... 3, and a window of 2: the sliding layers see a picture past
    // their window only under the unified release's attention, and the full layers see one at all only there.
    // The release's window bounds earlier positions only, so a picture position sees every later one.
    func testThePictureMasksFollowTheReleasesAttention() throws {
        try requireMLXRuntime()
        let blocks = [-1, 0, 0, 0, -1, -1]
        func admitted(_ media: NFKMLXGemmaMediaAttention) -> (full: [[Bool]], sliding: [[Bool]]) {
            let masks = NFKMLXGemmaCachedPass.masks(length: 6, cache: nil, window: 2, blocks: blocks, media: media)
            func grid(_ mask: MLXArray?) -> [[Bool]] {
                let values = (mask ?? MLXArray.zeros([6, 6])).reshaped([6, 6]).asArray(Float.self)
                return (0 ..< 6).map { row in (0 ..< 6).map { values[row * 6 + $0] == 0 } }
            }
            return (grid(masks.full), grid(masks.sliding))
        }
        let causal = admitted(.causal), sliding = admitted(.slidingBlocks), unified = admitted(.blocks)
        XCTAssertFalse(causal.full[1][3])
        XCTAssertFalse(causal.sliding[2][3])
        XCTAssertFalse(causal.sliding[3][1], "the window holds two positions")

        XCTAssertFalse(sliding.full[1][3], "a full layer stays causal")
        XCTAssertTrue(sliding.sliding[1][2])
        XCTAssertTrue(sliding.sliding[2][3])
        XCTAssertTrue(sliding.sliding[1][3], "the window bounds earlier positions only")
        XCTAssertFalse(sliding.sliding[3][1])

        XCTAssertTrue(unified.full[1][3])
        XCTAssertTrue(unified.sliding[1][3], "the picture past the window")
        XCTAssertTrue(unified.sliding[3][1])
        XCTAssertFalse(unified.full[0][1], "text before the picture stays causal")
        XCTAssertFalse(unified.sliding[4][1], "text after the picture keeps its window")
        XCTAssertTrue(unified.full[4][1])
    }

    // A prefill in passes of two positions, which would split the picture, gives the logits one whole-sequence pass
    // gives, under each attention, on both decoders.
    func testAPrefillInPassesMatchesTheWholeSequence() throws {
        try requireMLXRuntime()
        MLXRandom.seed(41)
        let tokens = [2, 17, 23, 99, 99, 99, 99, 99, 31, 40, 52, 61]
        let blocks = NFKMLXGemmaCachedPass.blocks(of: tokens, media: [99])
        let ids = MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])
        for media in [NFKMLXGemmaMediaAttention.causal, .slidingBlocks, .blocks] {
            var configuration = NFKMLXGemmaConfiguration.sharedKeyValueTiny
            configuration.slidingWindow = 4
            configuration.layerTypes = [.sliding, .full, .sliding]
            configuration.layerCount = 3
            configuration.mediaAttention = media
            let decoders: [any NFKGemma4SplicingDecoder] = [NFKMLXGemmaLanguage.makeNet(configuration),
                                                            NFKMLXGemmaLanguage.makeUnifiedNet(configuration)]
            for decoder in decoders {
                let embeddings = decoder.embed(ids)
                let whole = decoder.logits(fromEmbeddings: embeddings, tokens: ids, blocks: blocks)[0, tokens.count - 1]
                let cached = decoder.cachedGeneration
                let passes = cached.prefill(tokens, embeddings: embeddings, blocks: blocks, cache: cached.makeCache(), limit: 2)
                let difference = abs(passes - whole).max().item(Float.self)
                XCTAssertLessThan(difference, 1e-4, "\(type(of: decoder)) under \(media)")
            }
        }
    }

    func testTheUnifiedFramesPadTheLastFrame() throws {
        try requireMLXRuntime()
        let waveform = (0 ..< 1300).map { Float($0) / 1300 }
        let frames = NFKMLXGemma4UnifiedAudio.frames(waveform)
        XCTAssertEqual(frames.shape, [3, 640])
        let flat = frames.reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(Array(flat[..<1300]), waveform)
        XCTAssertEqual(Set(flat[1300...]), [0])
        XCTAssertEqual(NFKMLXGemma4UnifiedAudio.frames([]).shape, [0, 640])
    }

    // The table's first slot follows a block's column and its second its row: one-hot rows make the column and the
    // row readable through the final layer norm as the two largest entries.
    func testTheBlockEmbedderReadsTheColumnAndTheRowFromTheirSlots() throws {
        try requireMLXRuntime()
        let embedder = NFKMLXGemma4UnifiedVisionEmbedder(blockWidth: 12, hidden: 8, positions: 4)
        var table = [Float](repeating: 0, count: 4 * 2 * 8)
        for index in 0 ..< 4 {
            table[(index * 2 + 0) * 8 + index] = 1
            table[(index * 2 + 1) * 8 + 4 + index] = 2
        }
        try embedder.update(parameters: ModuleParameters.unflattened([
            "pos_embedding": MLXArray(table).reshaped([4, 2, 8]),
            "patch_dense.weight": MLXArray.zeros([8, 12]), "patch_dense.bias": MLXArray.zeros([8]),
        ]), verify: .none)
        let positions = MLXArray([Int32(2), 1, 0, 3, 3, 0]).reshaped([3, 2])
        let output = embedder(MLXRandom.normal([3, 12]), positions: positions)
        let order = argSort(-output, axis: -1)[0..., ..<2].asArray(Int32.self)
        XCTAssertEqual(order, [5, 2, 7, 0, 4, 3], "the row's slot first, then the column's")
    }
}
