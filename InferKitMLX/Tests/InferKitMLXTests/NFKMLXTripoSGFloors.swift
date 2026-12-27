//
//  NFKMLXTripoSGFloors.swift
//  InferKitMLXTests
//
//  The comparisons the TripoSG parity tests hold seams to. A floor record (`run_reference.py triposg_floor` and
//  its parts) holds each seam rerun through the release's code in float64 on the parity record's inputs, as its
//  float32 rounding and the float32 residual (`<seam>.residual`), summed here in double. A seam's floor is the
//  reference's own float32 gap to that result, and the port's gap to the same result is held to twice the floor.
//  Where an order record (`run_reference.py triposg_floor_orders`) carries the reference's reruns of a seam in
//  the fixed summation orders (`<seam>.order.<order>`), the port is held instead to the farthest of the
//  reference's runs from the float64 result: its own and each rerun. A test that tallies its seams in an
//  `NFKMLXTripoSGRanks` holds the port across them instead: on each seam, the share of the reruns nearer the
//  float64 result than the port, less the share nearer than the reference's own run, and the Wilcoxon
//  signed-rank z of those differences at most 2.
//

import XCTest
import MLX

/// The float64 results the floor records hold, and the measures the TripoSG parity tests read from them.
enum NFKMLXTripoSGFloors {

    /// Writes a measured figure to standard error, unbuffered, so a later crash in the process keeps it.
    static func report(_ line: String) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    static func value(_ record: [String: MLXArray], _ name: String) throws -> MLXArray {
        guard let value = record[name] else {
            throw XCTSkip("the record has no \(name)")
        }
        return value
    }

    static func doubles(_ a: MLXArray) -> [Double] {
        a.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init)
    }

    /// A float64 result from its float32 rounding and its float32 residual.
    static func float64(_ rounded: MLXArray, _ residual: MLXArray) -> [Double] {
        let (high, low) = (doubles(rounded), doubles(residual))
        XCTAssertEqual(high.count, low.count)
        var sum = [Double](repeating: 0, count: high.count)
        var index = 0
        while index < sum.count {
            sum[index] = high[index] + low[index]
            index += 1
        }
        return sum
    }

    /// The float64 result a floor record holds for `name`.
    static func exact(_ floors: [String: MLXArray], _ name: String) throws -> [Double] {
        float64(try value(floors, name), try value(floors, name + ".residual"))
    }

    /// One minus the cosine, computed as half the squared distance between the unit vectors: the plain
    /// 1 − a·b / (|a| |b|) loses about 1e-12 to the rounding of its sums over millions of elements, more than
    /// several floors.
    static func separation(_ x: [Double], _ y: [Double]) -> Double {
        XCTAssertEqual(x.count, y.count)
        let count = min(x.count, y.count)
        return x.withUnsafeBufferPointer { x -> Double in
            y.withUnsafeBufferPointer { y -> Double in
                var na = 0.0, nb = 0.0, index = 0
                while index < count {
                    na += x[index] * x[index]
                    nb += y[index] * y[index]
                    index += 1
                }
                let (sa, sb) = (1 / na.squareRoot(), 1 / nb.squareRoot())
                var sum = 0.0
                index = 0
                while index < count {
                    let d = x[index] * sa - y[index] * sb
                    sum += d * d
                    index += 1
                }
                return sum / 2
            }
        }
    }

    /// The reference's reruns of seam `name` in other summation orders, `<name>.order.<order>` of the order
    /// record `orders`, by order.
    static func reruns(_ orders: [String: MLXArray]?, _ name: String) -> [(String, MLXArray)] {
        guard let orders else {
            return []
        }
        let prefix = "\(name).order."
        return orders.keys.filter { $0.hasPrefix(prefix) }.sorted().compactMap { key in
            orders[key].map { (String(key.dropFirst(prefix.count)), $0) }
        }
    }

    /// The Euclidean norm, which the separation does not see: a seam scaled by 1 + ε keeps its direction.
    static func magnitude(_ x: [Double]) -> Double {
        x.reduce(0) { $0 + $1 * $1 }.squareRoot()
    }

    static func cosine(_ x: [Double], _ y: [Double]) -> Double {
        var dot = 0.0, na = 0.0, nb = 0.0, index = 0
        while index < min(x.count, y.count) {
            dot += x[index] * y[index]
            na += x[index] * x[index]
            nb += y[index] * y[index]
            index += 1
        }
        return dot / (na.squareRoot() * nb.squareRoot() + 1e-300)
    }

    /// The channels `range` of values laid out `[…, width]`.
    static func channels(_ values: [Double], width: Int, _ range: Range<Int>) -> [Double] {
        var picked = [Double]()
        picked.reserveCapacity(values.count / width * range.count)
        var row = 0
        while row < values.count / width {
            picked.append(contentsOf: values[(row * width + range.lowerBound) ..< (row * width + range.upperBound)])
            row += 1
        }
        return picked
    }

    /// The posterior sample mean + exp(½ · clamp(log variance, −30, 20)) · noise in double, of moments laid out
    /// `[…, 2 · channels]` with the means first.
    static func posteriorSample(_ moments: [Double], noise: [Double], channels: Int) -> [Double] {
        var sample = [Double](repeating: 0, count: noise.count)
        var index = 0
        while index < sample.count {
            let base = (index / channels) * 2 * channels + index % channels
            let logVariance = min(max(moments[base + channels], -30), 20)
            sample[index] = moments[base] + Foundation.exp(0.5 * logVariance) * noise[index]
            index += 1
        }
        return sample
    }
}

/// The port's and the reference's places among the reference's reruns, seam by seam, and the rank test across
/// the seams.
final class NFKMLXTripoSGRanks {

    /// Each seam's share of the reruns nearer the float64 result than the port, less the share nearer than the
    /// reference's own run, ties counting half.
    private(set) var differences = [(name: String, difference: Double)]()

    /// Each seam's port distance, and the distance of the reference's own run, from the float64 result as multiples
    /// of the farthest of the reference's runs.
    private(set) var widestShares = [(name: String, share: Double, reference: Double)]()

    /// Records seam `name` from the port's, the reference's, and each rerun's distance from the float64 result.
    func record(_ name: String, port: Double, reference: Double, reruns: [Double]) {
        let widest = reruns.reduce(reference, max)
        widestShares.append((name, port / widest, reference / widest))
        func share(_ distance: Double) -> Double {
            reruns.reduce(0) { $0 + ($1 < distance ? 1 : $1 == distance ? 0.5 : 0) } / Double(reruns.count)
        }
        differences.append((name, share(port) - share(reference)))
    }

    /// The Wilcoxon signed-rank z of the nonzero differences: midranks for tied magnitudes, the variance reduced
    /// by the ties. Positive where the port sits farther from the float64 result than the reference does.
    var z: Double {
        let nonzero = differences.map(\.difference).filter { $0 != 0 }.sorted { abs($0) < abs($1) }
        let count = Double(nonzero.count)
        guard count > 0 else {
            return 0
        }
        var positive = 0.0, ties = 0.0, start = 0
        while start < nonzero.count {
            var end = start
            while end + 1 < nonzero.count && abs(nonzero[end + 1]) == abs(nonzero[start]) {
                end += 1
            }
            let rank = Double(start + end) / 2 + 1, run = Double(end - start + 1)
            positive += nonzero[start ... end].filter { $0 > 0 }.reduce(0) { sum, _ in sum + rank }
            ties += run * run * run - run
            start = end + 1
        }
        let variance = count * (count + 1) * (2 * count + 1) / 24 - ties / 48
        return (positive - count * (count + 1) / 4) / variance.squareRoot()
    }

    /// Holds the port to the reference across the recorded seams: z at most 2.
    func assertNoFartherThanTheReference(file: StaticString = #filePath, line: UInt = #line) {
        let nonzero = differences.filter { $0.difference != 0 }
        NFKMLXTripoSGFloors.report("TripoSG rank test: \(differences.count) seams, \(nonzero.count) with a difference, "
                                   + "\(nonzero.filter { $0.difference > 0 }.count) with the port farther, z \(z)")
        XCTAssertFalse(differences.isEmpty, "no seam recorded", file: file, line: line)
        XCTAssertLessThanOrEqual(z, 2, "the port sits farther from float64 among the reference's reruns than the reference does",
                                 file: file, line: line)
    }
}

extension XCTestCase {

    /// Holds `ours` at seam `name` to twice the floor: the reference's gap from the float64 result `floors`
    /// holds, the reference's value being `parity`'s.
    func assertWithinTripoSGFloor(_ name: String, _ ours: MLXArray, _ floors: [String: MLXArray], _ parity: [String: MLXArray],
                                  orders: [String: MLXArray]? = nil, ranks: NFKMLXTripoSGRanks? = nil,
                                  file: StaticString = #filePath, line: UInt = #line) throws {
        assertWithinTripoSGFloor(name, ours, recorded: try NFKMLXTripoSGFloors.value(parity, name),
                                 exact: try NFKMLXTripoSGFloors.exact(floors, name),
                                 reruns: NFKMLXTripoSGFloors.reruns(orders, name), ranks: ranks, file: file, line: line)
    }

    /// Holds `ours` to twice the reference value `recorded`'s gap from the float64 result `exact`, or, given the
    /// reference's `reruns` in other summation orders, to the farthest of the reference's runs from it, or
    /// records the seam in `ranks` where one is given. Where the float64 result and the reference are both zero,
    /// the port is held to zero.
    func assertWithinTripoSGFloor(_ name: String, _ ours: MLXArray, recorded: MLXArray, exact: [Double],
                                  reruns: [(String, MLXArray)] = [], ranks: NFKMLXTripoSGRanks? = nil,
                                  file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(ours.shape, recorded.shape, name, file: file, line: line)
        let (port, reference) = (NFKMLXTripoSGFloors.doubles(ours), NFKMLXTripoSGFloors.doubles(recorded))
        guard exact.contains(where: { $0 != 0 }) || reference.contains(where: { $0 != 0 }) else {
            let largest = port.map(abs).max() ?? 0
            NFKMLXTripoSGFloors.report("TripoSG parity \(name): zero in the reference and the float64 result; port largest magnitude \(largest)")
            XCTAssertEqual(largest, 0, name, file: file, line: line)
            return
        }
        let floor = NFKMLXTripoSGFloors.separation(reference, exact), gap = NFKMLXTripoSGFloors.separation(port, exact)
        NFKMLXTripoSGFloors.report("TripoSG parity \(name) cosine \(NFKMLXTripoSGFloors.cosine(port, reference)); "
                                   + "floor: port \(gap), reference \(floor), ratio \(gap / floor)")
        let size = NFKMLXTripoSGFloors.magnitude(exact)
        NFKMLXTripoSGFloors.report("TripoSG magnitude \(name): port \(NFKMLXTripoSGFloors.magnitude(port) / size - 1), "
                                   + "reference \(NFKMLXTripoSGFloors.magnitude(reference) / size - 1)")
        guard !reruns.isEmpty else {
            XCTAssertLessThanOrEqual(gap, 2 * floor, name, file: file, line: line)
            return
        }
        let distances = reruns.map { ($0.0, NFKMLXTripoSGFloors.separation(NFKMLXTripoSGFloors.doubles($0.1), exact)) }
        let widest = distances.map(\.1).reduce(floor, max)
        NFKMLXTripoSGFloors.report("TripoSG order floor \(name): summation orders of the floor "
                                   + distances.map { "\($0.0) \($0.1 / floor)" }.joined(separator: ", ")
                                   + "; port \(gap / floor) of the floor, \(gap / widest) of the widest run")
        if let ranks {
            ranks.record(name, port: gap, reference: floor, reruns: distances.map(\.1))
            return
        }
        XCTAssertLessThanOrEqual(gap, widest, "\(name): farther from float64 than the reference's widest summation order",
                                 file: file, line: line)
    }

    // A scalar's floor is the reference's distance from the float64 result, and at least half a float32 rounding
    // step of that result: a float32 scalar is never closer than its own rounding.
    // Given the reference's reruns in other summation orders, the bar is the farthest of the reference's runs
    // instead of twice the floor, or the rank test where `ranks` tallies the seams.
    func assertTripoSGScalarsWithinFloor(_ name: String, _ ours: [Float], _ floors: [String: MLXArray], _ parity: [String: MLXArray],
                                         orders: [String: MLXArray]? = nil, ranks: NFKMLXTripoSGRanks? = nil,
                                         file: StaticString = #filePath, line: UInt = #line) throws {
        let exact = try NFKMLXTripoSGFloors.exact(floors, name)
        let reference = NFKMLXTripoSGFloors.doubles(try NFKMLXTripoSGFloors.value(parity, name))
        let reruns = NFKMLXTripoSGFloors.reruns(orders, name).map { ($0.0, NFKMLXTripoSGFloors.doubles($0.1)) }
        XCTAssertEqual(ours.count, exact.count, name, file: file, line: line)
        for index in 0 ..< min(ours.count, exact.count, reference.count) {
            let rounding = Double(Float(abs(exact[index])).ulp) / 2
            let floor = max(abs(reference[index] - exact[index]), rounding), gap = abs(Double(ours[index]) - exact[index])
            NFKMLXTripoSGFloors.report("TripoSG parity \(name)[\(index)] \(ours[index]) against \(reference[index]); floor: port "
                                       + "\(gap / abs(exact[index])), reference \(abs(reference[index] - exact[index]) / abs(exact[index])) "
                                       + "relative, ratio \(gap / floor)")
            guard !reruns.isEmpty else {
                XCTAssertLessThanOrEqual(gap, 2 * floor, "\(name)[\(index)]", file: file, line: line)
                continue
            }
            let distances = reruns.map { ($0.0, abs($0.1[index] - exact[index])) }
            let widest = distances.map(\.1).reduce(floor, max)
            NFKMLXTripoSGFloors.report("TripoSG order floor \(name)[\(index)]: summation orders of the floor "
                                       + distances.map { "\($0.0) \($0.1 / floor)" }.joined(separator: ", ")
                                       + "; port \(gap / floor) of the floor, \(gap / widest) of the widest run")
            if let ranks {
                ranks.record("\(name)[\(index)]", port: gap, reference: abs(reference[index] - exact[index]),
                             reruns: distances.map(\.1))
                continue
            }
            XCTAssertLessThanOrEqual(gap, widest, "\(name)[\(index)]: farther from float64 than the reference's widest summation order",
                                     file: file, line: line)
        }
    }

    // A seam whose floor is the float32 rounding of its own values is held in float32 rounding steps of the
    // float64 result: each element's largest distance and the root mean square over the seam.
    func assertWithinFloat32Steps(_ name: String, _ ours: MLXArray, exact: [Double], largest: Double, rootMeanSquare: Double,
                                  file: StaticString = #filePath, line: UInt = #line) {
        let port = NFKMLXTripoSGFloors.doubles(ours)
        XCTAssertEqual(port.count, exact.count, name, file: file, line: line)
        var worst = 0.0, squares = 0.0, index = 0
        while index < min(port.count, exact.count) {
            let step = Double(max(Float(abs(exact[index])).ulp, Float.leastNormalMagnitude))
            let steps = abs(port[index] - exact[index]) / step
            worst = max(worst, steps)
            squares += steps * steps
            index += 1
        }
        let rms = (squares / Double(max(index, 1))).squareRoot()
        NFKMLXTripoSGFloors.report("TripoSG parity \(name): largest \(worst) float32 steps from the float64 result, root mean square \(rms)")
        XCTAssertLessThanOrEqual(worst, largest, "\(name): largest steps", file: file, line: line)
        XCTAssertLessThanOrEqual(rms, rootMeanSquare, "\(name): root mean square steps", file: file, line: line)
    }
}
