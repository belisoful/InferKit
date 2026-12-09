//
//  NFKMLXChunkedProducts.swift
//  InferKitMLX
//
//  The float32 products of the linear layers while a model trains, summed in chunks.
//

import Foundation
import MLX

/// The float32 matrix products of the linear layers while a model trains, summed 64 terms at a time with the
/// chunks added in a pairwise tree, in the forward and in both products of the backward. Off by default.
///
/// @discussion MLX's float32 matrix product adds a long contraction into one running sum per output. The
/// rounding of a projection every token reads, such as a self-attention's keys and values, reaches each token
/// alike, and the gradients sum it over the tokens. TripoSG's training objective sits at a signed-rank z of 1.94
/// against torch's own float32 reruns under MLX's product (190 seams) and at z −7.19 under the chunked one.
///
/// - The products chunk while ``NFKMLXTrainer`` trains and ``isEnabled`` holds.
/// - Inference, a product whose operands are not float32, and a product whose contractions in both passes
///   are at most one chunk take MLX's product unchanged.
/// - The linear layers the models build (`NFKTrainingLinear`, ``NFKMLXLoRALinear``) take the chunked product,
///   their bias added after it. A quantized base keeps MLX's quantized product.
/// - Each chunk allocates a partial the size of the product's output, and its operands wait on the sums before
///   it. MLX releases a buffer when its command buffer completes and queues a product's chunks ahead of the
///   GPU, so a product holds most of its partials at once, up to MLX's memory limit, where it waits. Measured:
///   124 of 128 partials of 4 MB, all 64 of 16 MB. TripoSG's float32 objective peaks at 15.4 GB against 13.3 GB.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXChunkedProducts)
public final class NFKMLXChunkedProducts: NSObject {

    /// The terms one partial product sums.
    static let chunk = 64

    private static let lock = NSLock()
    private static var enabled = false

    /// Whether the linear layers' products chunk while a model trains. False by default, which gives every
    /// product MLX's own order. Each product reads it.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc public static var isEnabled: Bool {
        get { lock.withLock { enabled } }
        set { lock.withLock { enabled = newValue } }
    }

    /// Whether a training run is in progress on this task. ``NFKMLXTrainer`` sets it for its run.
    @TaskLocal static var isTraining = false

    /// Runs `body` with ``isTraining`` set.
    static func training<T>(_ body: () throws -> T) rethrows -> T {
        try $isTraining.withValue(true, operation: body)
    }

    /// Whether the product of `a` `[…, M, K]` and `b` `[K, N]` chunks: one of its three contractions, K in the
    /// forward, N in `a`'s gradient, and `a`'s rows in `b`'s gradient, is longer than a chunk.
    static func applies(_ a: MLXArray, _ b: MLXArray) -> Bool {
        guard isTraining, isEnabled, a.dtype == .float32, b.dtype == .float32, b.ndim == 2, a.ndim >= 1 else {
            return false
        }
        return a.dim(-1) > chunk || b.dim(1) > chunk || a.size / max(a.dim(-1), 1) > chunk
    }

    /// `a` `[…, M, K]` · `b` `[K, N]`, chunked where ``applies(_:_:)`` holds.
    static func matmul(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        applies(a, b) ? product(a, b) : MLX.matmul(a, b)
    }

    /// `x·Wᵀ + bias` chunked, or nil where ``applies(_:_:)`` does not hold and the layer takes its own path.
    static func linear(_ x: MLXArray, weight: MLXArray, bias: MLXArray?) -> MLXArray? {
        let transposed = weight.T
        guard applies(x, transposed) else {
            return nil
        }
        let y = product(x, transposed)
        return bias.map { y + $0 } ?? y
    }

    /// `a` `[…, M, K]` · `b` `[K, N]` with a gradient whose two products also sum in chunks: `a`'s over N,
    /// `b`'s over every row of `a`.
    static func product(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        let function = NFKMLXCustomFunction.make {
            Forward { arrays in [summed(arrays[0], arrays[1])] }
            VJP { primals, cotangents in
                let (a, b, upstream) = (primals[0], primals[1], cotangents[0])
                let rows = a.reshaped([-1, a.dim(-1)]).transposed()
                let upstreamRows = upstream.reshaped([-1, upstream.dim(-1)])
                return [summed(upstream, b.transposed()), summed(rows, upstreamRows)]
            }
        }
        return function([a, b])[0]
    }

    /// `a` `[…, M, K]` · `b` `[K, N]` with the K terms summed ``chunk`` at a time and the chunks added in a
    /// pairwise tree, an odd chunk joining the tree at the end.
    static func summed(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        let count = a.dim(-1)
        var levels = [(level: Int, sum: MLXArray)]()
        for start in stride(from: 0, to: count, by: chunk) {
            let range = start ..< min(start + chunk, count)
            var operands = [a[.ellipsis, range], b[range, 0...]]
            if let last = levels.last {
                operands = depends(inputs: operands, dependencies: [last.sum])
            }
            var part = (level: 0, sum: MLX.matmul(operands[0], operands[1]))
            while let last = levels.last, last.level == part.level {
                levels.removeLast()
                part = (part.level + 1, last.sum + part.sum)
            }
            levels.append(part)
        }
        var total = levels.removeLast().sum
        while let next = levels.popLast() {
            total = next.sum + total
        }
        return total
    }
}
