//
//  NFKMLXStepKeys.swift
//  InferKitMLX
//
//  Introduced in InferKit 0.4.0.
//

import MLX
import MLXRandom

/// The random keys of a run whose every batch splits one key and carries the first part to the next batch.
///
/// @discussion ``keys(at:)`` answers a batch's keys by its index, so a run resumed at batch `n` draws what the
/// uninterrupted run drew there. Batches read in order cost one split each.
struct NFKMLXStepKeys {
    private let seed: UInt64
    private let count: Int
    private var key: MLXArray
    private var next = 0

    /// Keys for batches that each split into `count` parts, the first of which seeds the next batch.
    init(seed: UInt64, count: Int) {
        self.seed = seed
        self.count = count
        key = MLXRandom.key(seed)
    }

    /// The `count` parts of batch `index`'s split. The first belongs to the next batch; draw from the others.
    mutating func keys(at index: Int) -> [MLXArray] {
        if index < next {
            key = MLXRandom.key(seed)
            next = 0
        }
        while next < index {
            advance()
        }
        return advance()
    }

    @discardableResult
    private mutating func advance() -> [MLXArray] {
        let parts = MLXRandom.split(key: key, into: count)
        key = parts[0]
        next += 1
        // Skipped batches would otherwise chain one unevaluated split on another.
        eval(key)
        return parts
    }
}
