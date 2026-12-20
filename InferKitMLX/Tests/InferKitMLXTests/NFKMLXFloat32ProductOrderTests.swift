//
//  NFKMLXFloat32ProductOrderTests.swift
//  InferKitMLXTests
//
//  The summation order of MLX's float32 GPU products and convolutions at Grounding DINO's, DINOv2's, and CLIP's
//  shapes, element by element against candidate orders formed on the CPU: one running sum, split-K parts added
//  in order, and fixed-width blocks added to a running sum, each with the products rounded or fused into the
//  sum, and a bias added after the sum or taken as its first term. The candidate `mlx` is the order MLX's
//  kernels take on this device class (`run_reference.py`'s `mlx` summation order): a fused running sum whose
//  unaligned tail of fewer than 16 terms comes first, split-K parts where MLX's dispatch takes them, and a
//  convolution's terms in 16-channel chunks, each chunk over the kernel's rows and columns. The test runs with
//  IK_MLX_PRODUCT_ORDER=1 and reports each shape's matching orders.
//

import XCTest
import MLX
@testable import InferKitMLX

final class NFKMLXFloat32ProductOrderTests: XCTestCase {

    override func setUpWithError() throws {
        try super.setUpWithError()
        try XCTSkipUnless(NFKMLXValidationConfig.environment["IK_MLX_PRODUCT_ORDER"] == "1",
                          "set IK_MLX_PRODUCT_ORDER=1")
    }

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private static let samples = 160

    /// A candidate order: the sum of `a[k] · b[k]` over the terms, started from `initial`.
    private struct Order {
        let name: String
        let sum: (_ a: [Float], _ b: [Float], _ initial: Float) -> Float
    }

    private static func chain(_ a: [Float], _ b: [Float], _ range: Range<Int>, fused: Bool, from start: Float) -> Float {
        var total = start
        for k in range {
            total = fused ? total.addingProduct(a[k], b[k]) : total + a[k] * b[k]
        }
        return total
    }

    private static func pairwise(_ values: ArraySlice<Float>) -> Float {
        if values.count == 1 {
            return values[values.startIndex]
        }
        let middle = values.startIndex + values.count / 2
        return pairwise(values[values.startIndex ..< middle]) + pairwise(values[middle ..< values.endIndex])
    }

    /// The bounds of the split-K parts MLX's float32 dispatch on an M1 Max takes for an `m`×`k` by `k`×`n` product
    /// over `batch` matrices, or `nil` for its regular kernel.
    static func mlxSplitBounds(m: Int, n: Int, k: Int, batch: Int) -> [Int]? {
        let blocks = k / 16
        guard batch == 1, ((m + 15) / 16) * ((n + 15) / 16) <= 2_048, blocks >= 8, k >= max(m, n) else {
            return nil
        }
        let quotient = blocks / (((m + 31) / 32) * ((n + 31) / 32))
        var power = quotient == 0 ? 0 : 1
        while power < quotient {
            power *= 2
        }
        let parts = min(max(2, power), 32)
        let size = (blocks / parts) * 16
        return (0 ..< parts).map { $0 * size } + [k]
    }

    /// The fused running sum of MLX's regular kernel: the tail past the last whole 16-term block, then the blocks.
    static func mlxChain(_ a: [Float], _ b: [Float], from start: Float) -> Float {
        let aligned = a.count - a.count % 16
        let tail = chain(a, b, aligned ..< a.count, fused: true, from: start)
        return chain(a, b, 0 ..< aligned, fused: true, from: tail)
    }

    /// The `mlx` candidate for a product of `m`×`k` by `k`×`n` over `batch` matrices.
    private static func mlxOrder(m: Int, n: Int, batch: Int) -> Order {
        Order(name: "mlx") { a, b, start in
            guard let edges = mlxSplitBounds(m: m, n: n, k: a.count, batch: batch) else {
                return mlxChain(a, b, from: start)
            }
            var total = chain(a, b, edges[0] ..< edges[1], fused: true, from: start)
            for index in 1 ..< edges.count - 1 {
                total += chain(a, b, edges[index] ..< edges[index + 1], fused: true, from: 0)
            }
            return total
        }
    }

    private static func bounds(_ count: Int, parts: Int) -> [Int] {
        (0 ... parts).map { Int((Double(count) * Double($0) / Double(parts)).rounded()) }
    }

    private static let orders: [Order] = {
        var orders = [Order]()
        for fused in [false, true] {
            let suffix = fused ? "-fma" : ""
            orders.append(Order(name: "sequential" + suffix) { a, b, start in chain(a, b, 0 ..< a.count, fused: fused, from: start) })
            for parts in [2, 4, 8, 16, 32] {
                orders.append(Order(name: "split\(parts)" + suffix) { a, b, start in
                    let edges = bounds(a.count, parts: parts)
                    var total = chain(a, b, edges[0] ..< edges[1], fused: fused, from: start)
                    for index in 1 ..< parts where edges[index] < edges[index + 1] {
                        total += chain(a, b, edges[index] ..< edges[index + 1], fused: fused, from: 0)
                    }
                    return total
                })
            }
            for width in [4, 8, 16, 32] {
                orders.append(Order(name: "block\(width)" + suffix) { a, b, start in
                    var total = start
                    for begin in stride(from: 0, to: a.count, by: width) {
                        total += chain(a, b, begin ..< min(begin + width, a.count), fused: fused, from: 0)
                    }
                    return total
                })
            }
        }
        for width in [4, 8, 16, 32] {
            orders.append(Order(name: "block\(width)-pairwise") { a, b, start in
                var total = start
                for begin in stride(from: 0, to: a.count, by: width) {
                    total += pairwise((begin ..< min(begin + width, a.count)).map { a[$0] * b[$0] }[...])
                }
                return total
            })
        }
        return orders
    }()

    /// Reports, for `name`, the candidate orders whose result equals MLX's at every sampled element, where
    /// `terms(sample)` gives a sample's two term vectors and MLX's value, and `bias(sample)` its bias.
    private func report(_ name: String, count: Int, mlx: Order, terms: (Int) -> ([Float], [Float], Float),
                        bias: ((Int) -> Float)?) {
        var misses = [String: Int]()
        let candidates: [Order] = [mlx] + Self.orders
        for sample in 0 ..< count {
            let (a, b, value) = terms(sample)
            for order in candidates {
                if let bias = bias?(sample) {
                    let after = order.sum(a, b, 0) + bias
                    misses[order.name + " bias-after", default: 0] += after.bitPattern == value.bitPattern ? 0 : 1
                    let first = order.sum(a, b, bias)
                    misses[order.name + " bias-first", default: 0] += first.bitPattern == value.bitPattern ? 0 : 1
                } else {
                    let total = order.sum(a, b, 0)
                    misses[order.name, default: 0] += total.bitPattern == value.bitPattern ? 0 : 1
                }
            }
        }
        let ranked: [(key: String, value: Int)] = misses.sorted { (left: (key: String, value: Int), right: (key: String, value: Int)) -> Bool in
            left.value == right.value ? left.key < right.key : left.value < right.value
        }
        let exact = ranked.filter { $0.value == 0 }.map(\.key)
        let exactList: String = exact.isEmpty ? "none" : exact.joined(separator: ", ")
        let closest: [String] = ranked.prefix(4).map { (entry: (key: String, value: Int)) -> String in
            "\(entry.key) \(entry.value)/\(count)"
        }
        NFKMLXTripoSGFloors.report("MLX float32 product order \(name): exact \(exactList); closest \(closest.joined(separator: ", "))")
        if !name.hasSuffix("row-column-channel") {
            XCTAssertTrue(exact.contains { $0.hasPrefix("mlx") }, "\(name): the mlx order does not reproduce MLX's sums")
        }
    }

    private func linear(rows: Int, inputs: Int, outputs: Int, biased: Bool = true) {
        MLXRandom.seed(UInt64(rows * 31 + inputs * 7 + outputs))
        let x = MLXRandom.normal([rows, inputs])
        let weight = MLXRandom.normal([outputs, inputs]) * Float(1 / Double(inputs).squareRoot())
        let bias = MLXRandom.normal([outputs]) * 0.1
        let y = biased ? addMM(bias, x, weight.T) : matmul(x, weight.T)
        eval(y)
        let (xs, ws, bs, ys) = (x.asArray(Float.self), weight.asArray(Float.self), bias.asArray(Float.self), y.asArray(Float.self))
        func element(_ sample: Int) -> (Int, Int) { ((sample * 7919) % rows, (sample * 104_729) % outputs) }
        let mlx = Self.mlxOrder(m: rows, n: outputs, batch: 1)
        report("linear \(rows)×\(inputs)×\(outputs)\(biased ? "" : " unbiased")", count: Self.samples, mlx: mlx, terms: { sample in
            let (row, column) = element(sample)
            return (Array(xs[row * inputs ..< (row + 1) * inputs]), Array(ws[column * inputs ..< (column + 1) * inputs]),
                    ys[row * outputs + column])
        }, bias: biased ? { bs[element($0).1] } : nil)
    }

    /// `a` [batch, M, K] times the transpose of `b` [batch, N, K], as the attention forms its scores.
    private func batched(batch: Int, rows: Int, inner: Int, columns: Int, transposedRight: Bool) {
        MLXRandom.seed(UInt64(batch * 131 + rows * 17 + inner * 5 + columns))
        let a = MLXRandom.normal([batch, rows, inner])
        let b = MLXRandom.normal(transposedRight ? [batch, columns, inner] : [batch, inner, columns])
        let y = matmul(a, transposedRight ? b.transposed(0, 2, 1) : b)
        eval(y)
        let (av, bv, yv) = (a.asArray(Float.self), b.asArray(Float.self), y.asArray(Float.self))
        let mlx = Self.mlxOrder(m: rows, n: columns, batch: batch)
        report("batched \(batch)×\(rows)×\(inner)×\(columns)\(transposedRight ? " Bᵀ" : "")", count: Self.samples, mlx: mlx, terms: { sample in
            let (index, row, column) = ((sample * 31) % batch, (sample * 7919) % rows, (sample * 104_729) % columns)
            let left = Array(av[(index * rows + row) * inner ..< (index * rows + row + 1) * inner])
            let right = (0 ..< inner).map { k in
                transposedRight ? bv[(index * columns + column) * inner + k] : bv[(index * inner + k) * columns + column]
            }
            return (left, right, yv[(index * rows + row) * columns + column])
        }, bias: nil)
    }

    /// A convolution of a channels-last image without a bias, its terms in MLX's order (16-channel chunks, each
    /// over the kernel's rows and columns, a chunk of at most four channels whole) for the candidate `mlx` and
    /// in the kernel's row, column, channel order for the rest.
    private func convolution(size: Int, channels: Int, outputs: Int, kernel: Int, stride: Int, padding: Int = 0) {
        MLXRandom.seed(UInt64(size + channels * 3 + outputs * 11 + kernel * 101 + stride))
        let x = MLXRandom.normal([1, size, size, channels])
        let weight = MLXRandom.normal([outputs, kernel, kernel, channels]) * Float(1 / Double(kernel * kernel * channels).squareRoot())
        let y = conv2d(x, weight, stride: IntOrPair(stride), padding: IntOrPair(padding))
        eval(y)
        let (xv, wv, yv) = (x.asArray(Float.self), weight.asArray(Float.self), y.asArray(Float.self))
        let grid = (size + 2 * padding - kernel) / stride + 1
        let chunk = channels <= 4 ? channels : 16
        var mlxIndices = [(Int, Int, Int)]()
        for first in Swift.stride(from: 0, to: channels, by: chunk) {
            for ky in 0 ..< kernel {
                for kx in 0 ..< kernel {
                    for c in first ..< min(first + chunk, channels) {
                        mlxIndices.append((ky, kx, c))
                    }
                }
            }
        }
        var kernelIndices = [(Int, Int, Int)]()
        for ky in 0 ..< kernel {
            for kx in 0 ..< kernel {
                for c in 0 ..< channels {
                    kernelIndices.append((ky, kx, c))
                }
            }
        }
        func terms(_ sample: Int, _ indices: [(Int, Int, Int)]) -> ([Float], [Float], Float) {
            let (oy, ox, o) = ((sample * 7919) % grid, (sample * 104_729) % grid, (sample * 31) % outputs)
            var (a, b) = ([Float](), [Float]())
            for (ky, kx, c) in indices {
                let (iy, ix) = (oy * stride + ky - padding, ox * stride + kx - padding)
                let inside = iy >= 0 && iy < size && ix >= 0 && ix < size
                a.append(inside ? xv[(iy * size + ix) * channels + c] : 0)
                b.append(wv[((o * kernel + ky) * kernel + kx) * channels + c])
            }
            return (a, b, yv[(oy * grid + ox) * outputs + o])
        }
        let name = "convolution \(size)²×\(channels)→\(outputs) k\(kernel) s\(stride)"
        let mlx = Order(name: "mlx") { a, b, start in Self.chain(a, b, 0 ..< a.count, fused: true, from: start) }
        report(name + " mlx-order", count: Self.samples, mlx: mlx, terms: { terms($0, mlxIndices) }, bias: nil)
        report(name + " row-column-channel", count: Self.samples, mlx: mlx, terms: { terms($0, kernelIndices) }, bias: nil)
    }

    func testSwinProductsSumInAKnownOrder() throws {
        try requireMLXRuntime()
        for (rows, width) in [(40_000, 128), (10_000, 256), (2_500, 512), (625, 1_024)] {
            linear(rows: rows, inputs: width, outputs: width)
            linear(rows: rows, inputs: width, outputs: width * 4)
            linear(rows: rows, inputs: width * 4, outputs: width)
            MLX.Memory.clearCache()
        }
        linear(rows: 10_000, inputs: 512, outputs: 256, biased: false)
        linear(rows: 2_500, inputs: 1_024, outputs: 512, biased: false)
        linear(rows: 625, inputs: 2_048, outputs: 1_024, biased: false)
        batched(batch: 400, rows: 144, inner: 32, columns: 144, transposedRight: true)
        batched(batch: 400, rows: 144, inner: 144, columns: 32, transposedRight: false)
        batched(batch: 288, rows: 144, inner: 32, columns: 144, transposedRight: true)
        batched(batch: 288, rows: 144, inner: 144, columns: 32, transposedRight: false)
        convolution(size: 800, channels: 3, outputs: 128, kernel: 4, stride: 4)
    }

    func testConvolutionsSumInAKnownOrder() throws {
        try requireMLXRuntime()
        convolution(size: 512, channels: 7, outputs: 1_024, kernel: 14, stride: 14)
        convolution(size: 224, channels: 3, outputs: 1_024, kernel: 14, stride: 14)
        convolution(size: 100, channels: 256, outputs: 256, kernel: 1, stride: 1)
        convolution(size: 25, channels: 1_024, outputs: 256, kernel: 1, stride: 1)
        convolution(size: 25, channels: 1_024, outputs: 256, kernel: 3, stride: 2, padding: 1)
        convolution(size: 50, channels: 40, outputs: 64, kernel: 3, stride: 2, padding: 1)
    }

    func testEncoderAndDecoderProductsSumInAKnownOrder() throws {
        try requireMLXRuntime()
        linear(rows: 13_294, inputs: 256, outputs: 256)
        linear(rows: 13_294, inputs: 256, outputs: 2_048)
        linear(rows: 13_294, inputs: 2_048, outputs: 256)
        linear(rows: 900, inputs: 256, outputs: 256)
        linear(rows: 900, inputs: 256, outputs: 2_048)
        linear(rows: 900, inputs: 2_048, outputs: 256)
        linear(rows: 7, inputs: 768, outputs: 768)
        linear(rows: 7, inputs: 768, outputs: 3_072)
        linear(rows: 7, inputs: 3_072, outputs: 768)
        batched(batch: 8, rows: 900, inner: 32, columns: 900, transposedRight: true)
        batched(batch: 8, rows: 900, inner: 900, columns: 32, transposedRight: false)
    }
}
