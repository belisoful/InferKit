//
//  NFKMLXFloat32LayerNormOrderTests.swift
//  InferKitMLXTests
//
//  The arithmetic of MLX's float32 GPU layer norm (`MLXFast.layerNorm`, the `layer_norm_single_row` kernel) at
//  DINOv2's and CLIP's widths, step by step. A unit-weight, zero-bias run gives each row's output as
//  `(x − mean) · rstd`; the test finds the float32 `mean` and `rstd` that reproduce the row exactly, then holds
//  each step's candidates to them. The kernel gives each thread 8 consecutive values, reduces each SIMD group of
//  32 threads, and reduces the groups' sums padded to 32 lanes again. The Metal library is built with fast math,
//  so the candidates vary the thread's grouping of its 8 values (in order, last to first, in pairs, or folded
//  into four pairs as a vector of four and then summed in pairs or in order), the SIMD reduction's order (an
//  exchange tree halving its distance from 16, a tree doubling it from 1, or lane by lane), whether a square
//  fuses into a sum, the division by the width (exact, by the rounded reciprocal, or fused with `eps`), the
//  rounding of `rstd` (once, or after the square root), and the output's form against a second run with a
//  weight and a bias. A second test finds the sums' association directly from cancelling rows. Both run with
//  IK_MLX_PRODUCT_ORDER=1, report each candidate's matching rows, and assert a candidate for every step.
//

import XCTest
import MLX
import MLXFast
@testable import InferKitMLX

final class NFKMLXFloat32LayerNormOrderTests: XCTestCase {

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

    private enum Reduction: CaseIterable {
        case halving, doubling, sequential
    }

    private enum Grouping: CaseIterable {
        case sequential, reversed, pairwise, folded, foldedSequential
    }

    private enum Division: CaseIterable {
        case exact, reciprocal, fusedReciprocal
    }

    private struct Solution {
        let mean: Float
        let rstd: Float
        let count: Int
    }

    /// The sum of 32 lane values as the SIMD reduction `reduction` takes it.
    private static func simdSum(_ lanes: [Float], _ reduction: Reduction) -> Float {
        switch reduction {
        case .sequential:
            return lanes.dropFirst().reduce(lanes[0], +)
        case .halving, .doubling:
            var values = lanes
            let offsets = reduction == .halving ? [16, 8, 4, 2, 1] : [1, 2, 4, 8, 16]
            for offset in offsets {
                values = values.indices.map { values[$0] + values[$0 ^ offset] }
            }
            return values[0]
        }
    }

    /// The threadgroup sum of a row's per-thread values: each SIMD group's 32 lanes reduced, then the groups'
    /// sums, padded with zeros to 32 lanes, reduced again.
    private static func threadgroupSum(_ threads: [Float], _ reduction: Reduction) -> Float {
        var groups = [Float]()
        for start in stride(from: 0, to: threads.count, by: 32) {
            groups.append(simdSum(Array(threads[start ..< start + 32]), reduction))
        }
        groups += [Float](repeating: 0, count: 32 - groups.count)
        return simdSum(groups, reduction)
    }

    /// The row's values as the kernel's threads hold them: 8 consecutive values each, zero past the row, over a
    /// whole number of SIMD groups.
    private static func threads(_ values: [Float]) -> [[Float]] {
        let count = ((values.count + 7) / 8 + 31) / 32 * 32
        return (0 ..< count).map { thread in
            (0 ..< 8).map { i -> Float in
                let index = thread * 8 + i
                return index < values.count ? values[index] : 0
            }
        }
    }

    private static func group(_ v: [Float], _ grouping: Grouping) -> Float {
        switch grouping {
        case .sequential:
            return v.dropFirst().reduce(v[0], +)
        case .reversed:
            return v.dropLast().reversed().reduce(v[7], +)
        case .pairwise:
            let left: Float = (v[0] + v[1]) + (v[2] + v[3])
            let right: Float = (v[4] + v[5]) + (v[6] + v[7])
            return left + right
        case .folded, .foldedSequential:
            let a: [Float] = (0 ..< 4).map { v[$0] + v[$0 + 4] }
            return fold(a, grouping)
        }
    }

    private static func fold(_ a: [Float], _ grouping: Grouping) -> Float {
        if grouping == .folded {
            return (a[0] + a[1]) + (a[2] + a[3])
        }
        return ((a[0] + a[1]) + a[2]) + a[3]
    }

    private static func squares(_ c: [Float], _ grouping: Grouping, fused: Bool) -> Float {
        guard fused else {
            return group(c.map { $0 * $0 }, grouping)
        }
        switch grouping {
        case .sequential, .reversed:
            var total: Float = 0
            for value in grouping == .sequential ? c : c.reversed() {
                total = total.addingProduct(value, value)
            }
            return total
        case .pairwise:
            let q: [Float] = stride(from: 0, to: 8, by: 2).map { (c[$0] * c[$0]).addingProduct(c[$0 + 1], c[$0 + 1]) }
            return (q[0] + q[1]) + (q[2] + q[3])
        case .folded, .foldedSequential:
            let a: [Float] = (0 ..< 4).map { (c[$0] * c[$0]).addingProduct(c[$0 + 4], c[$0 + 4]) }
            return fold(a, grouping)
        }
    }

    private static func divide(_ total: Float, _ width: Int, _ division: Division, plus eps: Float) -> Float {
        let size = Float(width)
        switch division {
        case .exact:
            return total / size + eps
        case .reciprocal:
            return total * (1 / size) + eps
        case .fusedReciprocal:
            return eps.addingProduct(total, 1 / size)
        }
    }

    /// The float32 `mean` and `rstd` within 64 and 16 steps of the exact ones whose `(x − mean) · rstd`
    /// reproduces `y` exactly; `count` is the number of pairs that do.
    private static func solve(_ x: [Float], _ y: ArraySlice<Float>, eps: Float) -> Solution? {
        let exactMean: Double = x.reduce(0.0) { $0 + Double($1) } / Double(x.count)
        var found: (Float, Float)?
        var count = 0
        var mean = Float(exactMean)
        for _ in 0 ..< 64 {
            mean = mean.nextDown
        }
        for _ in 0 ... 128 {
            let centered: [Float] = x.map { $0 - mean }
            let squares: Double = centered.reduce(0.0) { $0 + Double($1) * Double($1) }
            let variance: Double = squares / Double(x.count) + Double(eps)
            var rstd = Float(1 / variance.squareRoot())
            for _ in 0 ..< 16 {
                rstd = rstd.nextDown
            }
            for _ in 0 ... 32 {
                if zip(centered, y).allSatisfy({ $0 * rstd == $1 }) {
                    count += 1
                    found = found ?? (mean, rstd)
                }
                rstd = rstd.nextUp
            }
            mean = mean.nextUp
        }
        guard let pair = found else {
            return nil
        }
        return Solution(mean: pair.0, rstd: pair.1, count: count)
    }

    private static func ranked(_ counts: [String: Int], top: Int) -> [String] {
        let order = counts.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
        return order.prefix(top).map { "\($0.key) \($0.value)" }
    }

    private func check(width: Int, rows: Int = 64, eps: Float) {
        NFKMLXRandom.seed(UInt64(width))
        let noise: MLXArray = MLXRandom.normal([rows, width])
        let spread: MLXArray = MLXRandom.uniform(low: 0.5, high: 4, [rows, 1])
        let offset: MLXArray = MLXRandom.uniform(low: 1, high: 3, [rows, 1])
        let x = (noise * spread + offset).asType(.float32)
        let w = MLXRandom.uniform(low: 0.2, high: 2, [width]).asType(.float32)
        let shift: MLXArray = MLXRandom.normal([width])
        let b = (shift * 0.3).asType(.float32)
        let unit = MLXFast.layerNorm(x, weight: MLXArray.ones([width]),
                                     bias: MLXArray.zeros([width]), eps: eps)
        let affine = MLXFast.layerNorm(x, weight: w, bias: b, eps: eps)
        eval(unit, affine)
        let values = x.asArray(Float.self), weights = w.asArray(Float.self), biases = b.asArray(Float.self)
        let unitOutputs = unit.asArray(Float.self), affineOutputs = affine.asArray(Float.self)

        var solved = 0, ambiguous = 0
        var means = [String: Int](), rstds = [String: Int](), outputs = [String: Int]()
        for row in 0 ..< rows {
            let slice = Array(values[row * width ..< (row + 1) * width])
            guard let solution = Self.solve(slice, unitOutputs[row * width ..< (row + 1) * width], eps: eps) else {
                continue
            }
            solved += 1
            ambiguous += solution.count > 1 ? 1 : 0
            let held = Self.threads(slice)
            let centered = Self.threads(slice.map { $0 - solution.mean })
            for reduction in Reduction.allCases {
                for grouping in Grouping.allCases {
                    let total = Self.threadgroupSum(held.map { Self.group($0, grouping) }, reduction)
                    for division in [Division.exact, .reciprocal]
                        where Self.divide(total, width, division, plus: 0) == solution.mean {
                        means["\(grouping) \(reduction) \(division)", default: 0] += 1
                    }
                    for fused in [false, true] {
                        let squares = Self.threadgroupSum(centered.map { Self.squares($0, grouping, fused: fused) },
                                                          reduction)
                        for division in Division.allCases {
                            let variance = Self.divide(squares, width, division, plus: eps)
                            let once = Float(1 / Double(variance).squareRoot())
                            let twice: Float = 1 / variance.squareRoot()
                            let name = "\(grouping) \(reduction) \(fused ? "fused" : "rounded") squares \(division)"
                            if once == solution.rstd {
                                rstds[name + " once", default: 0] += 1
                            }
                            if twice == solution.rstd {
                                rstds[name + " twice", default: 0] += 1
                            }
                        }
                    }
                }
            }
            var forms = [String: Int]()
            for i in 0 ..< width {
                let c = slice[i] - solution.mean
                let y = c * solution.rstd
                let wi = weights[i], bi = biases[i], gpu = affineOutputs[row * width + i]
                let product: Float = wi * y
                let scaled: Float = wi * c
                let candidates: [(String, Float)] = [
                    ("rounded", product + bi), ("fused", bi.addingProduct(wi, y)),
                    ("weight first, fused", bi.addingProduct(scaled, solution.rstd)),
                    ("weight first, rounded", scaled * solution.rstd + bi),
                ]
                for (form, value) in candidates where value == gpu {
                    forms[form, default: 0] += 1
                }
            }
            for (form, equal) in forms where equal == width {
                outputs[form, default: 0] += 1
            }
        }
        let label = "MLX layer norm width \(width) eps \(eps)"
        NFKMLXTripoSGFloors.report("\(label): rows solved \(solved) of \(rows), \(ambiguous) with more than one pair")
        for line in Self.ranked(means, top: 6) {
            NFKMLXTripoSGFloors.report("\(label): mean \(line)")
        }
        for line in Self.ranked(rstds, top: 10) {
            NFKMLXTripoSGFloors.report("\(label): rstd \(line)")
        }
        for line in Self.ranked(outputs, top: 4) {
            NFKMLXTripoSGFloors.report("\(label): output \(line)")
        }
        XCTAssertEqual(solved, rows, "\(label): rows no mean and rstd reproduce")
        XCTAssertEqual(means.values.max(), solved, "\(label): no mean candidate matches every row")
        XCTAssertEqual(rstds.values.max(), solved, "\(label): no rstd candidate matches every row")
        XCTAssertEqual(outputs.values.max(), solved, "\(label): no output form matches every row")
    }

    func testTheLayerNormStepsFollowKnownCandidates() throws {
        try requireMLXRuntime()
        check(width: 1024, eps: 1e-6)
        check(width: 1024, eps: 1e-5)
        check(width: 768, eps: 1e-6)
        check(width: 100, eps: 1e-5)
    }

    /// Whether each 1024-wide row's sum loses its 1: a zero mean leaves the row's last value, which is zero,
    /// at zero.
    private func losesTheOne(_ rows: [[Float]]) -> [Bool] {
        let width = 1024
        var lost = [Bool]()
        for start in stride(from: 0, to: rows.count, by: 2048) {
            let batch = Array(rows[start ..< min(start + 2048, rows.count)])
            let x = MLXArray(batch.flatMap { $0 }, [batch.count, width])
            let y = MLXFast.layerNorm(x, weight: MLXArray.ones([width]), bias: MLXArray.zeros([width]), eps: 1e-6)
            eval(y)
            let values = y.asArray(Float.self)
            lost += (0 ..< batch.count).map { values[$0 * width + width - 1] == 0 }
        }
        return lost
    }

    private static func row(_ entries: [(Int, Float)]) -> [Float] {
        var values = [Float](repeating: 0, count: 1024)
        for (index, value) in entries {
            values[index] = value
        }
        return values
    }

    /// The association of the kernel's sums, from rows holding 2³⁰ and −2³⁰ and a 1: the float32 sum keeps the
    /// 1 only when the two cancel before it joins them. Within one thread the three sit among its 8 values;
    /// across a SIMD group each sits at the first value of its lane's thread; across groups, at the first
    /// thread of its group. The test reports each candidate's matching rows, lane 0's profile (for each lane,
    /// the lanes lost beside it), and the lane pairs that cancel with no lane lost, and asserts a candidate for
    /// each level.
    func testTheLayerNormSumsAssociateAsAKnownTree() throws {
        try requireMLXRuntime()
        let big: Float = 1_073_741_824
        var triples = [(Int, Int, Int)]()
        for p in 0 ..< 8 {
            for q in p + 1 ..< 8 {
                for r in 0 ..< 8 where r != p && r != q {
                    triples.append((p, q, r))
                }
            }
        }
        let threadLost = losesTheOne(triples.map { Self.row([($0.0, big), ($0.1, -big), ($0.2, 1)]) })
        var groupings = [String]()
        for grouping in Grouping.allCases {
            let equal = triples.indices.filter { index -> Bool in
                let (p, q, r) = triples[index]
                let held = Self.row([(p, big), (q, -big), (r, 1)])
                return (Self.group(Array(held[0 ..< 8]), grouping) == 0) == threadLost[index]
            }.count
            groupings.append("\(grouping) \(equal)")
            if equal == triples.count {
                NFKMLXTripoSGFloors.report("MLX layer norm thread grouping matches: \(grouping)")
            }
        }
        let summary = groupings.joined(separator: ", ")
        NFKMLXTripoSGFloors.report("MLX layer norm thread grouping of \(triples.count): " + summary)
        let threadLosses = triples.indices.filter { threadLost[$0] }.map { "\(triples[$0])" }
        NFKMLXTripoSGFloors.report("MLX layer norm thread losses: " + threadLosses.joined(separator: " "))

        var lanes = [(Int, Int, Int)]()
        for a in 0 ..< 32 {
            for b in a + 1 ..< 32 {
                for c in 0 ..< 32 where c != a && c != b {
                    lanes.append((a, b, c))
                }
            }
        }
        let laneLost = losesTheOne(lanes.map { Self.row([($0.0 * 8, big), ($0.1 * 8, -big), ($0.2 * 8, 1)]) })
        var profile = [Int](repeating: 0, count: 32)
        var losses = [String: Int]()
        for index in lanes.indices where laneLost[index] {
            let (a, b, _) = lanes[index]
            losses["\(a)-\(b)", default: 0] += 1
            if a == 0 {
                profile[b] += 1
            }
        }
        var first = [String]()
        for a in 0 ..< 32 {
            for b in a + 1 ..< 32 where losses["\(a)-\(b)"] == nil {
                first.append("\(a)-\(b)")
            }
        }
        let counts = profile.map(String.init).joined(separator: " ")
        NFKMLXTripoSGFloors.report("MLX layer norm SIMD lane 0 profile: " + counts)
        NFKMLXTripoSGFloors.report("MLX layer norm SIMD pairs with no lane lost: " + first.joined(separator: " "))
        var matched = [Reduction]()
        for reduction in Reduction.allCases {
            let equal = lanes.indices.filter { index -> Bool in
                let (a, b, c) = lanes[index]
                var held = [Float](repeating: 0, count: 128)
                held[a] = big
                held[b] = -big
                held[c] = 1
                return (Self.threadgroupSum(held, reduction) == 0) == laneLost[index]
            }.count
            NFKMLXTripoSGFloors.report("MLX layer norm SIMD reduction \(reduction): \(equal) of \(lanes.count)")
            if equal == lanes.count {
                matched.append(reduction)
            }
        }

        var groups = [(Int, Int, Int)]()
        for a in 0 ..< 4 {
            for b in a + 1 ..< 4 {
                for c in 0 ..< 4 where c != a && c != b {
                    groups.append((a, b, c))
                }
            }
        }
        let groupLost = losesTheOne(groups.map { Self.row([($0.0 * 256, big), ($0.1 * 256, -big), ($0.2 * 256, 1)]) })
        var groupMatched = [Reduction]()
        for reduction in Reduction.allCases {
            let equal = groups.indices.filter { index -> Bool in
                let (a, b, c) = groups[index]
                var held = [Float](repeating: 0, count: 128)
                held[a * 32] = big
                held[b * 32] = -big
                held[c * 32] = 1
                return (Self.threadgroupSum(held, reduction) == 0) == groupLost[index]
            }.count
            NFKMLXTripoSGFloors.report("MLX layer norm group reduction \(reduction): \(equal) of \(groups.count)")
            if equal == groups.count {
                groupMatched.append(reduction)
            }
        }
        XCTAssertTrue(groupings.contains { $0.hasSuffix(" \(triples.count)") }, "no thread grouping matches the kernel")
        XCTAssertFalse(matched.isEmpty, "no SIMD reduction matches the kernel")
        XCTAssertFalse(groupMatched.isEmpty, "no group reduction matches the kernel")
    }
}
