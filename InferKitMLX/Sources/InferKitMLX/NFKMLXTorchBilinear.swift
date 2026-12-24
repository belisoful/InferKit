//
//  NFKMLXTorchBilinear.swift
//  InferKitMLX
//
//  PyTorch's CPU float32 bilinear resize (`F.interpolate(mode: "bilinear", align_corners: false)`) computed on the
//  CPU in its own arithmetic, so a threshold applied afterwards falls where PyTorch's falls.
//

import Foundation

/// PyTorch's CPU float32 bilinear resize of `[planes, height, width]` planes, without antialiasing and with
/// `align_corners` false.
///
/// @discussion Per output column (and row) the source position is `scale · (i + 0.5) − 0.5` with `scale` the
/// float32 ratio of the input size to the output size, clamped at zero. The lower tap is the position's floor,
/// held below the last index, and the upper tap is the next index unless the lower one is the last. The upper
/// weight is the position's fraction clamped to `0...1`, the lower weight its complement. An axis of unchanged
/// size copies.
///
/// PyTorch takes one of two kernels for planes of three or fewer channels:
/// - An output whose height and width sum past 128 → the two-tap sums nest: `order` names the axis summed first,
///   and `sum` how each two-term sum rounds.
/// - Any smaller output → the four corners' weights are the products of the axes' weights, and the value is their
///   weighted sum in the order top left, top right, bottom left, bottom right; `cornerSum` names how it rounds.
///
/// ``reference`` matches PyTorch 2.14's arm64 build in every value of twelve resizes, the largest 9,437,184 values.
/// It is the one match among twelve nested variants. Its compiler contracts `t0 · w0 + t1 · w1` to one multiply-add that fuses the first
/// product. The four-corner kernel's 15 measured values cannot tell the two fused forms apart; it takes the same
/// contraction.
struct NFKMLXTorchBilinear {
    /// The axis summed first.
    enum Order {
        /// The columns' weighted sums of each row, then the rows' weighted sum of those.
        case widthFirst
        /// The rows' weighted sums of each column, then the columns' weighted sum of those.
        case heightFirst
    }

    /// How a weighted sum `a · wa + b · wb` rounds.
    enum Sum {
        /// Each product rounds, then their sum.
        case plain
        /// `a · wa` rounds and `b · wb` accumulates onto it in one rounding.
        case fusedSecond
        /// `b · wb` rounds and `a · wa` accumulates onto it in one rounding.
        case fusedFirst
    }

    var fusedPosition: Bool
    var order: Order
    var sum: Sum
    var cornerSum: Sum

    /// PyTorch's arithmetic as its arm64 CPU build runs it.
    static let reference = NFKMLXTorchBilinear(fusedPosition: true, order: .widthFirst, sum: .fusedFirst, cornerSum: .fusedFirst)

    /// The largest output height plus width the four-corner kernel takes.
    static let cornerKernelLimit = 128

    /// One axis's taps and weights per output index.
    struct Axis {
        let lower: [Int]
        let upper: [Int]
        let lowerWeight: [Float]
        let upperWeight: [Float]
    }

    func axis(from inSize: Int, to outSize: Int) -> Axis {
        guard inSize != outSize else {
            let identity = Array(0 ..< outSize)
            return Axis(lower: identity, upper: identity, lowerWeight: Array(repeating: 1, count: outSize),
                        upperWeight: Array(repeating: 0, count: outSize))
        }
        let scale = Float(inSize) / Float(outSize)
        var lower = [Int](), upper = [Int](), lowerWeight = [Float](), upperWeight = [Float]()
        for index in 0 ..< outSize {
            let center = Float(index) + 0.5
            var position = fusedPosition ? Float(-0.5).addingProduct(scale, center) : scale * center - 0.5
            position = max(position, 0)
            let tap = min(Int(position.rounded(.down)), inSize - 1)
            let fraction = min(max(position - Float(tap), 0), 1)
            lower.append(tap)
            upper.append(tap < inSize - 1 ? tap + 1 : tap)
            upperWeight.append(fraction)
            lowerWeight.append(1 - fraction)
        }
        return Axis(lower: lower, upper: upper, lowerWeight: lowerWeight, upperWeight: upperWeight)
    }

    /// `planes` planes of `height` × `width`, row-major, resized to `toHeight` × `toWidth`.
    func resized(_ values: [Float], planes: Int, height: Int, width: Int, toHeight: Int, toWidth: Int) -> [Float] {
        let rows = axis(from: height, to: toHeight), columns = axis(from: width, to: toWidth)
        let corners = toHeight + toWidth <= Self.cornerKernelLimit
        var output = [Float](repeating: 0, count: planes * toHeight * toWidth)
        values.withUnsafeBufferPointer { source in
            output.withUnsafeMutableBufferPointer { target in
                for plane in 0 ..< planes {
                    let base = plane * height * width, out = plane * toHeight * toWidth
                    for y in 0 ..< toHeight {
                        let (top, bottom) = (base + rows.lower[y] * width, base + rows.upper[y] * width)
                        let (h0, h1) = (rows.lowerWeight[y], rows.upperWeight[y])
                        for x in 0 ..< toWidth {
                            let (left, right) = (columns.lower[x], columns.upper[x])
                            let (w0, w1) = (columns.lowerWeight[x], columns.upperWeight[x])
                            let (a, b) = (source[top + left], source[top + right])
                            let (c, d) = (source[bottom + left], source[bottom + right])
                            let value: Float
                            if corners {
                                value = cornerValue(a, h0 * w0, b, h0 * w1, c, h1 * w0, d, h1 * w1)
                            } else if order == .widthFirst {
                                value = weighted(weighted(a, w0, b, w1, sum), h0, weighted(c, w0, d, w1, sum), h1, sum)
                            } else {
                                value = weighted(weighted(a, h0, c, h1, sum), w0, weighted(b, h0, d, h1, sum), w1, sum)
                            }
                            target[out + y * toWidth + x] = value
                        }
                    }
                }
            }
        }
        return output
    }

    /// `a · wa + b · wb` rounded as `sum` names.
    @inline(__always)
    func weighted(_ a: Float, _ wa: Float, _ b: Float, _ wb: Float, _ sum: Sum) -> Float {
        switch sum {
        case .plain: return a * wa + b * wb
        case .fusedSecond: return (a * wa).addingProduct(b, wb)
        case .fusedFirst: return (b * wb).addingProduct(a, wa)
        }
    }

    /// The four corners' weighted sum, accumulated left to right: the first two as `cornerSum` names, each later
    /// product rounded before it is added under `.plain` and accumulated in one rounding otherwise.
    @inline(__always)
    func cornerValue(_ a: Float, _ wa: Float, _ b: Float, _ wb: Float, _ c: Float, _ wc: Float, _ d: Float, _ wd: Float) -> Float {
        let first = weighted(a, wa, b, wb, cornerSum)
        guard cornerSum != .plain else {
            return first + c * wc + d * wd
        }
        return first.addingProduct(c, wc).addingProduct(d, wd)
    }
}
