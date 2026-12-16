//
//  NFKMLXGemmaCachedGeneration.swift
//  InferKitMLX
//
//  Generation through a Gemma 4 decoder's key-value cache: the prompt prefills the cache in passes, and
//  each new token then runs alone.
//

import Foundation
import InferKit
import MLX

/// The masks of one pass over a Gemma 4 decoder.
enum NFKMLXGemmaCachedPass {
    struct Masks {
        let full: MLXArray?
        let sliding: MLXArray?

        func mask(for kind: NFKMLXGemmaAttentionKind) -> MLXArray? { kind == .full ? full : sliding }
    }

    /// Each kind's mask for `length` positions after those `cache` holds, over the keys a layer of that kind
    /// sees: every earlier position for a full layer, and for a sliding one the last `window - 1` its cache
    /// retains (``NFKMLXGemma3Masks``), or, without a cache, the positions inside its window.
    ///
    /// @discussion `blocks` gives each position of the sequence, from the first the cache holds, the index of
    /// the picture or video frame whose soft tokens it carries, or -1. Where `media` lets them, a block's
    /// positions attend to each other in both directions: on the sliding layers alone, inside the window,
    /// for ``NFKMLXGemmaMediaAttention/slidingBlocks``, and on every layer, the window aside, for
    /// ``NFKMLXGemmaMediaAttention/blocks``. A block has to lie within one pass.
    static func masks(length: Int, cache: NFKMLXGemma3Cache?, window: Int, blocks: [Int]? = nil,
                      media: NFKMLXGemmaMediaAttention = .causal) -> Masks {
        let offset = cache?.offset ?? 0
        guard media != .causal, let blocks, blocks[offset...].contains(where: { $0 >= 0 }) else {
            guard let cache else {
                guard length > 1 else { return Masks(full: nil, sliding: nil) }
                return Masks(full: NFKMLXLanguageNet.causalMask(length, offset: 0),
                             sliding: NFKMLXGemmaLanguage.windowMask(length, window: window))
            }
            let made = NFKMLXGemma3Masks.make(length: length, offset: cache.offset, window: cache.window,
                                              blockIds: nil, bidirectional: false)
            return Masks(full: made.full, sliding: made.sliding)
        }
        let total = offset + length
        let rows = MLXArray(Int32(offset) ..< Int32(total)).reshaped([length, 1])
        let ids = MLXArray(blocks[..<total].map(Int32.init))
        func admitted(from keyStart: Int, sliding: Bool) -> MLXArray {
            let columns = MLXArray(Int32(keyStart) ..< Int32(total)).reshaped([1, total - keyStart])
            let causal = columns .<= rows
            let rowBlocks = ids[offset ..< total].reshaped([length, 1])
            let together = (rowBlocks .== ids[keyStart ..< total].reshaped([1, total - keyStart])) .&& (rowBlocks .>= Int32(0))
            guard sliding else { return media == .blocks ? causal .|| together : causal }
            let inWindow = (rows - columns) .< Int32(window)
            return media == .blocks ? (causal .&& inWindow) .|| together : (causal .|| together) .&& inWindow
        }
        func additive(_ allowed: MLXArray) -> MLXArray { MLX.where(allowed, MLXArray(Float(0)), MLXArray(Float(-1e9))) }
        let keyStart = cache == nil ? 0 : offset - Swift.min(offset, window - 1)
        return Masks(full: additive(admitted(from: 0, sliding: false)), sliding: additive(admitted(from: keyStart, sliding: true)))
    }

    /// `position`, or the first position of the block that straddles it: a block runs on both sides of
    /// `position` when the positions before and at it belong to it.
    static func opening(of position: Int, blocks: [Int]?) -> Int {
        guard let blocks, position > 0, position < blocks.count, blocks[position] >= 0,
              blocks[position - 1] == blocks[position] else { return position }
        return blocks[..<position].lastIndex { $0 != blocks[position] }.map { $0 + 1 } ?? 0
    }

    /// Where a pass that may end at `end` ends so it splits no block: at `end` where no block straddles it,
    /// else at the straddling block's first position where that is past `start`, else after its last.
    static func boundary(_ end: Int, after start: Int, blocks: [Int]?) -> Int {
        let first = opening(of: end, blocks: blocks)
        guard first != end, let blocks else { return end }
        if first > start {
            return first
        }
        return blocks[end...].firstIndex { $0 != blocks[end] } ?? blocks.count
    }

    /// Each position's block among `tokens`: a run of `media` placeholders is one picture or one frame, a new
    /// block starting wherever a placeholder follows anything else, as the reference's
    /// `get_block_sequence_ids_for_mask` numbers them. Nil where no placeholder appears.
    static func blocks(of tokens: [Int], media: Set<Int>) -> [Int]? {
        guard tokens.contains(where: media.contains) else { return nil }
        var blocks = [Int](repeating: -1, count: tokens.count)
        var current = -1
        for (index, token) in tokens.enumerated() where media.contains(token) {
            if index == 0 || !media.contains(tokens[index - 1]) {
                current += 1
            }
            blocks[index] = current
        }
        return blocks
    }
}

/// Generation through a Gemma 4 decoder's cache, which keeps the full-attention layers' keys and values
/// whole and the sliding layers' to their window, as the reference's hybrid cache does.
///
/// @discussion `pass` runs tokens, with their embeddings where a caller supplies them, after the positions
/// the cache holds, writes them to it, and returns the logits `[batch, vocabulary]` after the last. `blocks`,
/// where given, numbers the media blocks of every position from the first the cache holds through the pass's
/// last (``NFKMLXGemmaCachedPass/masks(length:cache:window:blocks:media:)``).
struct NFKGemmaCachedGeneration {
    let configuration: NFKMLXGemmaConfiguration
    /// An empty cache for this decoder at its looped depth.
    let makeCache: () -> NFKMLXGemma3Cache
    /// The looped depth set on the decoder, which a request without loop keys runs at.
    let loopedDepth: () -> NFKMLXLoopedDepth?
    let pass: (_ tokens: MLXArray, _ embeddings: MLXArray?, _ blocks: [Int]?, _ cache: NFKMLXGemma3Cache) -> MLXArray

    /// Fills `cache` with `tokens` and returns the logits `[vocabulary]` after the last.
    ///
    /// @discussion The tokens run in passes of at most `limit`, halved while a pass's attention scores, four
    /// bytes for each head, query, and key it sees, would pass `budget` bytes. A pass also ends at each of
    /// `stops`, positions of the sequence, where `atStop` sees the cache. `embeddings` `[1, count, hidden]`,
    /// where given, are sliced with the tokens. `blocks`, where given, numbers the media blocks of `tokens`
    /// (``NFKMLXGemmaCachedPass/blocks(of:media:)``); a pass holds a block whole, past `limit` and `budget`
    /// where it has to, and a stop inside a block is skipped. An MLX error ends the passes.
    func prefill(_ tokens: [Int], embeddings: MLXArray? = nil, blocks: [Int]? = nil, cache: NFKMLXGemma3Cache,
                 limit: Int = NFKMLXLanguageNet.defaultPrefillChunk, budget: Int = NFKMLXLanguageNet.prefillScoreBudget,
                 stops: [Int] = [], atStop: (NFKMLXGemma3Cache) -> Void = { _ in }) -> MLXArray {
        var start = 0
        let first = cache.offset
        var stops = stops.drop { $0 <= first }
            .filter { NFKMLXGemmaCachedPass.boundary($0 - first, after: 0, blocks: blocks) == $0 - first }[...]
        let absolute = blocks.map { [Int](repeating: -1, count: first) + $0 }
        var logits: MLXArray
        repeat {
            var length = Swift.min(tokens.count - start, limit)
            while length > 1 && configuration.headCount * length * (cache.offset + length) * 4 > budget {
                length = (length + 1) / 2
            }
            if let stop = stops.first {
                length = Swift.min(length, stop - cache.offset)
            }
            length = NFKMLXGemmaCachedPass.boundary(start + length, after: start, blocks: blocks) - start
            let ids = MLXArray(tokens[start ..< start + length].map(Int32.init)).reshaped([1, length])
            logits = pass(ids, embeddings.map { $0[0..., start ..< (start + length)] }, absolute, cache)
            start += length
            if cache.offset == stops.first {
                eval(logits)
                atStop(cache)
                stops = stops.dropFirst()
            } else if start < tokens.count {
                eval(logits)                                    // free a pass's activations before the next
            }
        } while start < tokens.count && !NFKMLXErrorScope.hasFailed
        return logits[0]
    }

    /// The logits `[vocabulary]` after one more token, a scalar that may be unevaluated, through `cache`.
    func step(_ token: MLXArray, cache: NFKMLXGemma3Cache) -> MLXArray {
        pass(token.reshaped([1, 1]), nil, nil, cache)[0]
    }
}

extension NFKGemmaCachedGeneration {
    /// The looped depth `request` runs at (``NFKMLXLoopedDepth/resolved(parameters:model:)``) over the depth set on
    /// the decoder, checked against its stack, or nil where it runs a single pass. Gemma 4 has no looped core of
    /// its own, so a request for more than one pass names one under ``NFKMLXGenerationParameterKey/loopCore``.
    func loopedDepth(for request: NFKInferenceRequest) throws -> NFKMLXLoopedDepth? {
        guard let depth = try NFKMLXLoopedDepth.resolved(parameters: request.parameters, model: loopedDepth()) else {
            return nil
        }
        try configuration.validate(depth)
        return depth.isLooped ? depth : nil
    }

    /// The bytes one run's keys and values take over `positions` positions at `depth`, `elementBytes` each:
    /// every position for a full slot, the window for a sliding one, the shared tail's slots storing none.
    static func keyValueBytes(_ c: NFKMLXGemmaConfiguration, positions: Int?, elementBytes: Int,
                              depth: NFKMLXLoopedDepth?) -> Int {
        c.storingSlotKinds(depth).reduce(0) { total, kind in
            guard let kind else { return total }
            let rows = kind == .full ? (positions ?? 0) : Swift.min(positions ?? 0, c.slidingWindow)
            return total + 2 * c.keyValueHeadCount(for: kind) * c.headDimensions(for: kind) * rows * elementBytes
        }
    }
}
