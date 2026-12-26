//
//  NFKMLXPEagleTraining.swift
//  InferKitMLX
//
//  Training a P-EAGLE draft, the parallel-drafting recipe of speculators' `peagle` model.
//
//  A training pass runs the draft once over rows sampled from one sequence the target scored. Each row is an
//  (anchor, depth) pair: depth 0 holds every draft position with its token and the target's states, and each
//  deeper depth holds a geometrically shrinking sample of anchors (conditional-on-distribution sampling), each
//  row reading the parallel-drafting token and the learned state `mask_hidden` at sequence position
//  anchor + depth. A row attends causally over depth 0 and to the shallower rows of its own anchor, the key set
//  the position at that depth sees when the draft proposes in parallel. Every row is scored against the
//  target's next-token distribution at its sequence position by a forward KL divergence.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN
import MLXRandom

/// The objective a P-EAGLE draft trains on, speculators' `peagle` sampling and its `kl_div` loss.
///
/// @discussion ``sample(admitted:length:)`` draws the rows: depth 0 is every draft position, and depth d keeps
/// `⌊(n − d) · max(r^d, r_min)⌋` positions drawn from the positions depth d − 1 kept, each shifted one further,
/// where n is the count of positions the loss mask admits. A depth whose count reaches 0 ends the sample.
/// ``loss(logits:targetLogits:lossMask:anchors:depths:)`` sums
/// `KL(p_target ‖ p_draft) = Σ p_target · (log p_target − log p_draft)` in float32 over the rows the loss mask
/// admits and divides it by the sequence's draft positions. The reference divides each packed row by its
/// length, so a row holding this sequence alone matches.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXPEagleObjective: Sendable {
    /// The depths a pass trains, speculators' `num_depths`.
    public var depths: Int
    /// The ratio r each depth keeps of the one before, speculators' `down_sample_ratio`.
    public var downSampleRatio: Float
    /// The least share of positions a depth keeps, speculators' `down_sample_ratio_min`.
    public var minimumRatio: Float
    /// The most anchors depth 1 draws from, nil for every admitted position; speculators' `max_anchors`.
    public var maximumAnchors: Int?

    public init(depths: Int = 8, downSampleRatio: Float = 0.7, minimumRatio: Float = 0.2, maximumAnchors: Int? = nil) {
        self.depths = depths
        self.downSampleRatio = downSampleRatio
        self.minimumRatio = minimumRatio
        self.maximumAnchors = maximumAnchors
    }

    /// The rows of one pass over `length` draft positions, of which the loss mask admits `admitted` (ascending):
    /// each row's anchor and depth, ordered by depth and, within a depth, by anchor. Draws from the MLX random
    /// state.
    public func sample(admitted: [Int], length: Int) -> (anchors: [Int], depths: [Int]) {
        func shuffled(_ values: [Int]) -> [Int] {
            guard values.count > 1 else { return values }
            let order = argSort(MLXRandom.uniform(low: 0, high: 1, [values.count])).asArray(Int32.self)
            return order.map { values[Int($0)] }
        }
        var seeds = admitted
        if let maximumAnchors, seeds.count > maximumAnchors {
            seeds = Array(shuffled(seeds).prefix(maximumAnchors)).sorted()
        }
        let valid = Set(admitted)
        var anchors = Array(0 ..< length)
        var rowDepths = [Int](repeating: 0, count: length)
        var candidates = seeds
        for depth in 1 ..< Swift.max(depths, 1) {
            let ratio = Swift.max(Foundation.pow(downSampleRatio, Float(depth)), minimumRatio)
            let size = Int(Float(Swift.max(0, seeds.count - depth)) * ratio)
            guard size > 0 else { break }
            let chosen = candidates.count >= size ? Array(shuffled(candidates).prefix(size)).sorted() : candidates
            // A position whose anchor would precede the sequence has no row.
            let kept = chosen.filter { $0 >= depth }
            anchors += kept.map { $0 - depth }
            rowDepths += [Int](repeating: depth, count: kept.count)
            candidates = chosen.map { ($0 + 1) % length }.filter { $0 != 0 && valid.contains($0) }
        }
        return (anchors, rowDepths)
    }

    /// The loss of one sequence.
    ///
    /// - Parameters:
    ///   - logits: the draft's logits at each row, `[1, rows, draftVocabulary]`, from
    ///     ``NFKMLXEagle3Draft/parallelLogits(tokens:states:anchors:depths:)``.
    ///   - targetLogits: the target's logits over the draft vocabulary at sequence positions 1 through L,
    ///     `[1, L, draftVocabulary]`.
    ///   - lossMask: 1 where the target's distribution at sequence positions 1 through L is scored, `[1, L]`.
    ///   - anchors: each row's anchor.
    ///   - depths: each row's depth.
    public func loss(logits: MLXArray, targetLogits: MLXArray, lossMask: MLXArray, anchors: [Int],
                     depths: [Int]) -> MLXArray {
        let positions = MLXArray(zip(anchors, depths).map { Int32($0 + $1) })
        let target = logSoftmax(targetLogits.take(positions, axis: 1).asType(.float32), axis: -1)
        let draft = logSoftmax(logits.asType(.float32), axis: -1)
        let divergence = (exp(target) * (target - draft)).sum(axis: -1)
        let mask = lossMask.take(positions, axis: 1).asType(.float32)
        return (divergence * mask).sum() / Float(targetLogits.dim(1))
    }
}

extension NFKLMAttention {

    /// Attention over the rows of a parallel pass, `x` `[1, rows, width]`: each block of `blocks` (row range,
    /// sequence positions) turns at its rows' positions, and `blocked` is the additive mask `[rows, rows]`.
    func parallel(_ x: MLXArray, blocks: [(rows: Range<Int>, positions: [Int])], length: Int,
                  blocked: MLXArray) -> MLXArray {
        precondition(sinks == nil, "a parallel pass has no slot for attention sinks")
        let (batch, count) = (x.dim(0), x.dim(1))
        var queries = queryProjection.decoderProduct(x).reshaped([batch, count, heads, headDimensions])
        var keys = keyProjection.decoderProduct(x).reshaped([batch, count, keyValueHeads, headDimensions])
        let values = valueProjection.decoderProduct(x).reshaped([batch, count, keyValueHeads, headDimensions])
            .transposed(0, 2, 1, 3)
        if let queryNorm { queries = queryNorm(queries) }
        if let keyNorm { keys = keyNorm(keys) }

        // The rotary turns a sequence from one offset, so each block's rows are spread to their sequence
        // positions, turned, and gathered back.
        func rotated(_ x: MLXArray) -> MLXArray {
            let parts = blocks.map { block -> MLXArray in
                let rows = x[0..., 0..., block.rows]
                var slot = [Int32](repeating: Int32(block.rows.count), count: length)
                for (row, position) in block.positions.enumerated() {
                    slot[position] = Int32(row)
                }
                let padded = concatenated([rows, MLXArray.zeros([batch, x.dim(1), 1, x.dim(3)], dtype: x.dtype)], axis: 2)
                return rope(padded.take(MLXArray(slot), axis: 2), offset: 0)
                    .take(MLXArray(block.positions.map(Int32.init)), axis: 2)
            }
            return concatenated(parts, axis: 2)
        }
        queries = rotated(queries.transposed(0, 2, 1, 3))
        keys = rotated(keys.transposed(0, 2, 1, 3))
        if let rotatedQueryNorm { queries = rotatedQueryNorm(queries) }
        if let rotatedKeyNorm { keys = rotatedKeyNorm(keys) }

        let groups = heads / keyValueHeads
        func spread(_ x: MLXArray) -> MLXArray {
            guard groups > 1 else { return x }
            return broadcast(x.expandedDimensions(axis: 2), to: [batch, keyValueHeads, groups, x.dim(2), headDimensions])
                .reshaped([batch, heads, x.dim(2), headDimensions])
        }
        let scores = matmul(queries, spread(keys).transposed(0, 1, 3, 2)) * scale + blocked.asType(queries.dtype)
        let weights = softmax(scores.asType(.float32), axis: -1, precise: true).asType(queries.dtype)
        let attended = matmul(weights, spread(values))
        return outputProjection(attended.transposed(0, 2, 1, 3).reshaped([batch, count, heads * headDimensions]))
    }
}

public extension NFKMLXEagle3Draft {

    /// The P-EAGLE draft's logits at each sampled row of one sequence the target scored, the training-time
    /// pass. Introduced in InferKit 0.4.0.
    ///
    /// @discussion `tokens` `[1, T]` are target ids and `states` `[1, T, 3 · targetHidden]` the target's
    /// auxiliary states at each position; there are L = T − 1 draft positions. A row of depth 0 at anchor a
    /// reads the state of position a and the token at position a + 1; a deeper row reads the parallel-drafting
    /// token and `mask_hidden`. A row sits at sequence position anchor + depth. It attends to depth-0 rows at
    /// or before its anchor (within a sliding window, where the layer has one), to the rows of its own anchor at
    /// or above its depth, and to itself. `anchors` and `depths`
    /// (``NFKMLXPEagleObjective/sample(admitted:length:)``) list the rows ordered by depth, and depth 0 holds
    /// every draft position. Returns `[1, rows, draftVocabulary]`.
    func parallelLogits(tokens: MLXArray, states: MLXArray, anchors: [Int], depths: [Int]) -> MLXArray {
        let length = tokens.dim(1) - 1
        precondition(configuration.parallelDraftToken != nil && maskHidden != nil, "a P-EAGLE draft trains in parallel")
        precondition(depths.prefix(length) == ArraySlice(repeating: 0, count: length)
                     && anchors.prefix(length).elementsEqual(0 ..< length), "depth 0 holds every draft position")
        precondition(zip(depths, depths.dropFirst()).allSatisfy { $0 <= $1 }, "the rows are ordered by depth")
        guard let embedding = embedTokens ?? sharedEmbedding else {
            preconditionFailure("an EAGLE-3 draft without its own embedding reads its target's")
        }
        let rows = anchors.count
        let deeper = rows - length
        var blocks = [(rows: Range<Int>, positions: [Int])]()
        var start = 0
        while start < rows {
            let depth = depths[start]
            let end = depths[start...].firstIndex { $0 != depth } ?? rows
            blocks.append((start ..< end, (start ..< end).map { anchors[$0] + depth }))
            start = end
        }

        let rowTokens = concatenated([tokens[0..., 1...],
                                      MLXArray.full([1, deeper], values: MLXArray(Int32(configuration.parallelDraftToken!)))
                                          .asType(tokens.dtype)], axis: 1)
        let learned = maskHidden!
        let rowStates = concatenated([states[0..., 0 ..< length].asType(learned.dtype),
                                      broadcast(learned, to: [1, deeper, learned.dim(-1)])], axis: 1)

        let queryAnchors = MLXArray(anchors.map(Int32.init)).reshaped([rows, 1])
        let keyAnchors = queryAnchors.reshaped([1, rows])
        let queryDepths = MLXArray(depths.map(Int32.init)).reshaped([rows, 1])
        let keyDepths = queryDepths.reshaped([1, rows])
        let itself = MLXArray(Int32(0) ..< Int32(rows)).reshaped([rows, 1]) .== MLXArray(Int32(0) ..< Int32(rows)).reshaped([1, rows])
        let sameRollout = (queryAnchors .== keyAnchors) .&& (queryDepths .>= keyDepths)
        func blocked(window: Int?) -> MLXArray {
            var context = (keyDepths .== Int32(0)) .&& (keyAnchors .<= queryAnchors)
            if let window {
                context = context .&& (keyAnchors .> queryAnchors + queryDepths - Int32(window))
            }
            return MLX.where(itself .|| context .|| sameRollout, MLXArray(Float(0)), MLXArray(-Float.infinity))
        }
        var masks = [Int?: MLXArray]()
        func mask(for attention: NFKLMAttention) -> MLXArray {
            if let cached = masks[attention.slidingWindow] {
                return cached
            }
            let made = blocked(window: attention.slidingWindow)
            masks[attention.slidingWindow] = made
            return made
        }

        let embeddings = stopGradient(embedding(rowTokens)).asType(fusion.weight.dtype)
        var output = firstLayer(embeddings: embeddings, hidden: fused(rowStates)) { attention, input in
            attention.parallel(input, blocks: blocks, length: length, blocked: mask(for: attention))
        }
        for layer in layers {
            output = layer(output) { attention, input in
                attention.parallel(input, blocks: blocks, length: length, blocked: mask(for: attention))
            }
        }
        return lmHead(norm(output))
    }
}
