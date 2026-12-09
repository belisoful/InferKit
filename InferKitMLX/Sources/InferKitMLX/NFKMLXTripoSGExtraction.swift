//
//  NFKMLXTripoSGExtraction.swift
//  InferKitMLX
//
//  TripoSG's surface extraction from its geometry decoder's occupancy logits (positive inside), on the
//  CPU. Two methods follow the release's two paths:
//  - Dual marching cubes (the default): the release's octree refinement, a 64³ grid refined near the
//    surface to 127³, 253³, and 505³ in float32, then FlexiCubes at uniform weights over the band cubes
//    whose eight corners were queried. That is dual marching cubes with each vertex at the centroid of its
//    edge crossings. The release's own last step is a CUDA dual marching cubes this port does not run.
//  - Hierarchical marching cubes: a dense 256³ grid in half precision, refined to 512³ in a band around
//    the surface, then scikit-image's Lewiner marching cubes, swept one plane at a time.
//  Either mesh then takes trimesh's processing: vertices merged at the eighth decimal, unreferenced and
//  non-finite ones dropped.
//

import Foundation
import InferKit
import MLX

/// How TripoSG turns its decoder's logits into a surface. `octreeDepth` names the finest grid: 2^depth
/// cells a side for the hierarchical path, and the octree whose resolutions round to 63 · 2^k for the dual
/// path (505³ points at depth 9).
enum NFKTripoSGExtractionMethod: Equatable {
    case dualMarchingCubes(octreeDepth: Int)
    case hierarchicalMarchingCubes(octreeDepth: Int)

    /// The release's default: dual marching cubes over the depth-9 octree.
    static let `default` = NFKTripoSGExtractionMethod.dualMarchingCubes(octreeDepth: NFKTripoSGSurface.defaultOctreeDepth)
}

/// One call's worth of points for the logit query.
struct NFKTripoSGQueryBatch {
    /// The grid the points belong to: 0 for the first, then one a refinement.
    let level: Int
    /// The points' integer coordinates on that grid, x, y, z triples.
    let indices: [Int32]
    /// The points in the decoder's space, x, y, z triples.
    let points: [Float]

    var count: Int { indices.count / 3 }
}

/// Maps a batch to one logit a point.
typealias NFKTripoSGQuery = (NFKTripoSGQueryBatch) throws -> [Float]

/// Gathers points into batches of at most `chunk` and collects the logits the query gives them.
struct NFKTripoSGQueryBuffer {
    let level: Int
    let chunk: Int
    let query: NFKTripoSGQuery
    private var indices = [Int32]()
    private var points = [Float]()
    private(set) var logits = [Float]()

    init(level: Int, chunk: Int, query: @escaping NFKTripoSGQuery) {
        self.level = level
        self.chunk = chunk
        self.query = query
    }

    mutating func append(_ x: Int, _ y: Int, _ z: Int, _ point: (Float, Float, Float)) throws {
        indices.append(Int32(x))
        indices.append(Int32(y))
        indices.append(Int32(z))
        points.append(point.0)
        points.append(point.1)
        points.append(point.2)
        if indices.count / 3 == chunk {
            try flush()
        }
    }

    mutating func flush() throws {
        guard !indices.isEmpty else { return }
        let batch = NFKTripoSGQueryBatch(level: level, indices: indices, points: points)
        let answer = try query(batch)
        guard answer.count == batch.count else {
            throw NFKMLXError.runtimeFailure("the logit query answered \(answer.count) values for \(batch.count) points")
        }
        logits += answer
        indices.removeAll(keepingCapacity: true)
        points.removeAll(keepingCapacity: true)
    }
}

/// A set of points of a cubic grid with `side` points along each axis, one bit a point. Each (x, y) row of
/// z bits fills whole 64-bit words. Enumeration and `index` follow ascending x, then y, then z.
struct NFKTripoSGPointSet {
    let side: Int
    let wordsPerRow: Int
    var words: [UInt64]
    /// The number of points before each word, built by `indexed()`.
    private(set) var ranks: [Int32] = []

    init(side: Int) {
        self.side = side
        wordsPerRow = (side + 63) / 64
        words = [UInt64](repeating: 0, count: side * side * wordsPerRow)
    }

    /// The points given as x, y, z triples.
    init(side: Int, coordinates: [Int32]) {
        self.init(side: side)
        for point in 0 ..< coordinates.count / 3 {
            insert(Int(coordinates[3 * point]), Int(coordinates[3 * point + 1]), Int(coordinates[3 * point + 2]))
        }
    }

    /// Every point of the grid.
    static func full(side: Int) -> NFKTripoSGPointSet {
        var set = NFKTripoSGPointSet(side: side)
        let mask = set.lastWordMask
        for row in 0 ..< side * side {
            for w in 0 ..< set.wordsPerRow {
                set.words[row * set.wordsPerRow + w] = w == set.wordsPerRow - 1 ? mask : ~0
            }
        }
        return set
    }

    /// The bits of a row's last word that lie on the grid.
    var lastWordMask: UInt64 { side % 64 == 0 ? ~0 : (1 << UInt64(side % 64)) - 1 }

    var count: Int { words.reduce(0) { $0 + $1.nonzeroBitCount } }

    private func word(_ x: Int, _ y: Int, _ z: Int) -> Int { (x * side + y) * wordsPerRow + (z >> 6) }

    mutating func insert(_ x: Int, _ y: Int, _ z: Int) {
        words[word(x, y, z)] |= 1 << UInt64(z & 63)
    }

    func contains(_ x: Int, _ y: Int, _ z: Int) -> Bool {
        (words[word(x, y, z)] >> UInt64(z & 63)) & 1 == 1
    }

    /// A copy whose `index(_:_:_:)` answers.
    func indexed() -> NFKTripoSGPointSet {
        var copy = self
        var ranks = [Int32](repeating: 0, count: words.count)
        var total: Int32 = 0
        for w in words.indices {
            ranks[w] = total
            total += Int32(words[w].nonzeroBitCount)
        }
        copy.ranks = ranks
        return copy
    }

    /// The position of the point (on the grid) among the set's points in ascending order, or nil when the
    /// set lacks it. The set must be `indexed()`.
    func index(_ x: Int, _ y: Int, _ z: Int) -> Int? {
        let w = word(x, y, z)
        let bit = UInt64(1) << UInt64(z & 63)
        let value = words[w]
        guard value & bit != 0 else { return nil }
        return Int(ranks[w]) + (value & (bit - 1)).nonzeroBitCount
    }

    /// Calls `body` with each point, in ascending order.
    func forEach(_ body: (_ x: Int, _ y: Int, _ z: Int) throws -> Void) rethrows {
        for row in 0 ..< side * side {
            let (x, y) = (row / side, row % side)
            for w in 0 ..< wordsPerRow {
                var bits = words[row * wordsPerRow + w]
                while bits != 0 {
                    try body(x, y, w * 64 + bits.trailingZeroBitCount)
                    bits &= bits - 1
                }
            }
        }
    }

    /// The points as x, y, z triples, in ascending order.
    var coordinates: [Int32] {
        var triples = [Int32]()
        triples.reserveCapacity(count * 3)
        forEach { x, y, z in
            triples.append(Int32(x))
            triples.append(Int32(y))
            triples.append(Int32(z))
        }
        return triples
    }

    /// ORs `source` (one row, `count` words) moved `shift` bits toward higher z into `destination`.
    private static func orShifted(_ source: UnsafePointer<UInt64>, count: Int, shift: Int,
                                  into destination: UnsafeMutablePointer<UInt64>) {
        let distance = abs(shift), words = distance >> 6, bits = UInt64(distance & 63)
        for i in 0 ..< count {
            if shift >= 0 {
                let from = i - words
                guard from >= 0 else { continue }
                var value = source[from] << bits
                if bits > 0 && from > 0 {
                    value |= source[from - 1] >> (64 - bits)
                }
                destination[i] |= value
            } else {
                let from = i + words
                guard from < count else { continue }
                var value = source[from] >> bits
                if bits > 0 && from + 1 < count {
                    value |= source[from + 1] << (64 - bits)
                }
                destination[i] |= value
            }
        }
    }

    /// Each row's bits spread to every z within `radius` of them, kept on a grid of `side` points.
    private static func dilatedRows(_ rows: [UInt64], wordsPerRow: Int, side: Int, radius: Int) -> [UInt64] {
        var out = [UInt64](repeating: 0, count: rows.count)
        let mask = side % 64 == 0 ? ~UInt64(0) : (UInt64(1) << UInt64(side % 64)) - 1
        rows.withUnsafeBufferPointer { source in
            out.withUnsafeMutableBufferPointer { destination in
                for row in 0 ..< rows.count / wordsPerRow {
                    let base = row * wordsPerRow
                    for shift in -radius ... radius {
                        orShifted(source.baseAddress! + base, count: wordsPerRow, shift: shift,
                                  into: destination.baseAddress! + base)
                    }
                    destination[base + wordsPerRow - 1] &= mask
                }
            }
        }
        return out
    }

    /// The grid's points within Chebyshev distance `radius` of a point of the set: a 3 × 3 × 3 box filter
    /// applied `radius` times with zero padding, then thresholded above 0.
    func dilated(radius: Int) -> NFKTripoSGPointSet {
        let w = wordsPerRow
        let alongZ = Self.dilatedRows(words, wordsPerRow: w, side: side, radius: radius)
        var alongY = [UInt64](repeating: 0, count: words.count)
        for x in 0 ..< side {
            for y in 0 ..< side {
                for other in max(0, y - radius) ... min(side - 1, y + radius) {
                    for k in 0 ..< w {
                        alongY[(x * side + y) * w + k] |= alongZ[(x * side + other) * w + k]
                    }
                }
            }
        }
        var result = NFKTripoSGPointSet(side: side)
        for x in 0 ..< side {
            for other in max(0, x - radius) ... min(side - 1, x + radius) {
                for cell in 0 ..< side * w {
                    result.words[x * side * w + cell] |= alongY[other * side * w + cell]
                }
            }
        }
        return result
    }

    /// The points of the grid with 2 (side − 1) + 1 points a side within Chebyshev distance `radius` of
    /// twice a point of the set: the set's points marked at twice their coordinates, then dilated by
    /// `radius`.
    func refined(radius: Int) -> NFKTripoSGPointSet {
        var fine = NFKTripoSGPointSet(side: 2 * (side - 1) + 1)
        let fineWords = fine.wordsPerRow, fineSide = fine.side

        // Each coarse row's bits at twice their z, dilated along z on the fine row.
        var spread = [UInt64](repeating: 0, count: side * side * fineWords)
        for row in 0 ..< side * side {
            for w in 0 ..< wordsPerRow {
                var bits = words[row * wordsPerRow + w]
                while bits != 0 {
                    let z = 2 * (w * 64 + bits.trailingZeroBitCount)
                    spread[row * fineWords + (z >> 6)] |= 1 << UInt64(z & 63)
                    bits &= bits - 1
                }
            }
        }
        spread = Self.dilatedRows(spread, wordsPerRow: fineWords, side: fineSide, radius: radius)

        // Fine row (X, Y) gathers the coarse rows (cx, cy) with |X − 2 cx| ≤ radius and |Y − 2 cy| ≤ radius.
        func coarseRange(_ fineCoordinate: Int) -> ClosedRange<Int>? {
            let low = max(0, (fineCoordinate - radius + 1) >> 1), high = min(side - 1, (fineCoordinate + radius) >> 1)
            return low <= high ? low ... high : nil
        }
        for fx in 0 ..< fineSide {
            guard let xs = coarseRange(fx) else { continue }
            for fy in 0 ..< fineSide {
                guard let ys = coarseRange(fy) else { continue }
                let target = (fx * fineSide + fy) * fineWords
                for cx in xs {
                    for cy in ys {
                        let source = (cx * side + cy) * fineWords
                        for k in 0 ..< fineWords {
                            fine.words[target + k] |= spread[source + k]
                        }
                    }
                }
            }
        }
        return fine
    }
}

/// One grid of the octree: the points queried on it and their logits, in ascending order.
struct NFKTripoSGOctreeLevel {
    /// The cells along each axis; the grid has one more point.
    let resolution: Int
    /// The queried points, indexed.
    let points: NFKTripoSGPointSet
    let logits: [Float]

    init(resolution: Int, points: NFKTripoSGPointSet, logits: [Float]) {
        self.resolution = resolution
        self.points = points.ranks.isEmpty ? points.indexed() : points
        self.logits = logits
    }

    var side: Int { resolution + 1 }

    /// The logit of a grid point, or nil where it was not queried.
    func logit(_ x: Int, _ y: Int, _ z: Int) -> Float? { points.index(x, y, z).map { logits[$0] } }
}

/// The release's octree refinement (its flash extraction), in its float32 arithmetic.
///
/// - Resolutions: 2^depth halves while it is at least 63 (512, 256, 128, 64 at depth 9); the coarsest
///   becomes round(r / 4) · 4 − 1 (63) and each finer one twice the previous (126, 252, 504).
/// - The first grid holds every point: per axis numpy's float64 `linspace` over the bounds, rounded to
///   float32.
/// - Each refinement marks the coarse points whose sign differs from one of their six neighbors (a missing
///   neighbor reads the point's own value, the border repeats itself, a point at or below −9000 counts as
///   missing) and those with |logit| < 0.95. Below the last refinement the marks dilate twice by a 3³ box;
///   the fine points within one cell of twice a mark are queried. The last refinement queries the fine
///   points within two cells of twice a mark.
/// - A refined point sits at float32(i) · float32(size / r) + float32(min) per axis, two roundings.
enum NFKTripoSGOctree {
    /// The logit the release gives an unqueried point of the finest grid, read there as missing.
    static let unqueried: Float = -10000

    static func resolutions(octreeDepth: Int) -> [Int] {
        var resolution = 1 << octreeDepth
        var resolutions = [Int]()
        if resolution < 63 {
            resolutions.append(resolution)
        }
        while resolution >= 63 {
            resolutions.append(resolution)
            resolution /= 2
        }
        resolutions.reverse()
        let first = Int((Double(resolutions[0]) / 4).rounded(.toNearestOrEven)) * 4 - 1
        return resolutions.indices.map { first << $0 }
    }

    /// The divisor the release turns logits into its dual marching cubes SDF with (−logit / divisor): the
    /// last value its resolution loop halves to, 32 at depth 9. A power of two leaves the crossings as
    /// they are.
    static func sdfDivisor(octreeDepth: Int) -> Float {
        var resolution = 1 << octreeDepth
        while resolution >= 63 {
            resolution /= 2
        }
        return Float(resolution)
    }

    /// The first grid's coordinates along one axis: numpy's float64 `linspace` rounded to float32.
    static func denseAxis(from low: Double, to high: Double, count: Int) -> [Float] {
        let step = (high - low) / Double(count - 1)
        return (0 ..< count).map { i in i == count - 1 ? Float(high) : Float(Double(i) * step + low) }
    }

    /// A refined grid's coordinates along one axis, `resolution` cells over the bounds.
    static func refinedAxis(from low: Double, to high: Double, resolution: Int) -> [Float] {
        let step = Float((high - low) / Double(resolution)), origin = Float(low)
        return (0 ... resolution).map { i in
            let offset = Float(i) * step
            return offset + origin
        }
    }

    /// The coarse points a refinement grows from.
    static func marked(_ level: NFKTripoSGOctreeLevel) -> NFKTripoSGPointSet {
        let last = level.side - 1
        var marked = NFKTripoSGPointSet(side: level.side)
        func sign(_ value: Float) -> Int { value > 0 ? 1 : (value < 0 ? -1 : 0) }
        var point = 0
        level.points.forEach { x, y, z in
            let value = level.logits[point]
            point += 1
            if abs(value) < 0.95 {
                marked.insert(x, y, z)
                return
            }
            guard value > -9000 else { return }
            let own = sign(value)
            let neighbors: [(Int, Int, Int)] = [(min(x + 1, last), y, z), (max(x - 1, 0), y, z), (x, min(y + 1, last), z),
                             (x, max(y - 1, 0), z), (x, y, min(z + 1, last)), (x, y, max(z - 1, 0))]
            for (nx, ny, nz) in neighbors {
                var neighbor = value
                if let logit = level.logit(nx, ny, nz), logit > -9000 {
                    neighbor = logit
                }
                if sign(neighbor) != own {
                    marked.insert(x, y, z)
                    return
                }
            }
        }
        return marked
    }

    /// Every grid of the octree over `resolutions` (each twice the previous), first to finest.
    static func levels(bounds: (min: SIMD3<Double>, max: SIMD3<Double>), resolutions: [Int], chunk: Int,
                       query: @escaping NFKTripoSGQuery) throws -> [NFKTripoSGOctreeLevel] {
        var levels = [NFKTripoSGOctreeLevel]()
        for (k, resolution) in resolutions.enumerated() {
            let points: NFKTripoSGPointSet
            let axes: [[Float]]
            if k == 0 {
                points = .full(side: resolution + 1)
                axes = (0 ..< 3).map { denseAxis(from: bounds.min[$0], to: bounds.max[$0], count: resolution + 1) }
            } else {
                let isLast = k == resolutions.count - 1
                var seeds = marked(levels[k - 1])
                if !isLast {
                    seeds = seeds.dilated(radius: 2)
                }
                points = seeds.refined(radius: isLast ? 2 : 1)
                axes = (0 ..< 3).map { refinedAxis(from: bounds.min[$0], to: bounds.max[$0], resolution: resolution) }
            }
            var buffer = NFKTripoSGQueryBuffer(level: k, chunk: chunk, query: query)
            try points.forEach { x, y, z in
                try buffer.append(x, y, z, (axes[0][x], axes[1][y], axes[2][z]))
            }
            try buffer.flush()
            levels.append(NFKTripoSGOctreeLevel(resolution: resolution, points: points, logits: buffer.logits))
        }
        return levels
    }
}

/// FlexiCubes at uniform weights (β, α, γ all 1; no deformation) over an octree grid's band: the cubes
/// whose eight corners hold a finite logit other than `NFKTripoSGOctree.unqueried`. A cube with a missing
/// corner takes no part, and a crossing edge without four band cubes around it makes no quad.
///
/// The SDF is −logit / divisor, inside where negative. The arithmetic and every order follow
/// `NFKTrellisFlexiCubes`, which reproduces NVIDIA's FlexiCubes:
/// - surface cubes in x-major order, each case complemented where an ambiguous face meets another
///   one-vertex ambiguous case;
/// - dual vertices grouped by their cube's vertex count, then in cube order, each the mean of its edges'
///   crossings (pa · s_b − pb · s_a) / (s_b − s_a);
/// - quads by ascending edge (the edge's first corner, then its second: per point the y edge toward lower
///   y, then the z and x edges toward higher), the four cubes in cube order, those whose first corner is
///   outside first as (0, 1, 3, 2) and the rest as (2, 3, 1, 0), each split (0, 1, 3), (3, 1, 2).
/// Triangles wind counter-clockwise seen from the positive (outside) side.
enum NFKTripoSGDualMarchingCubes {
    struct Surface {
        /// Three floats a vertex, in grid units.
        var vertices: [Float]
        /// Three vertex indices a triangle.
        var triangles: [UInt32]
    }

    /// For each case, the dual vertex each crossing edge belongs to, or −1.
    static let groupOfEdge: [[Int8]] = NFKTrellisDualCubes.cases.map { entry in
        var row = [Int8](repeating: -1, count: 12)
        for (group, edges) in entry.groups.enumerated() {
            for edge in edges {
                row[edge] = Int8(group)
            }
        }
        return row
    }

    static func isUsable(_ logit: Float) -> Bool { logit.isFinite && logit != NFKTripoSGOctree.unqueried }

    /// The lowest corners of the band cubes, x, y, z triples in ascending order.
    static func bandCubes(of level: NFKTripoSGOctreeLevel) -> [Int32] {
        var cubes = [Int32]()
        level.points.forEach { x, y, z in
            if insidePattern(level, x, y, z, divisor: 1) != nil {
                cubes += [Int32(x), Int32(y), Int32(z)]
            }
        }
        return cubes
    }

    private static func sdf(_ level: NFKTripoSGOctreeLevel, _ x: Int, _ y: Int, _ z: Int, divisor: Float) -> Float? {
        guard let logit = level.logit(x, y, z), isUsable(logit) else { return nil }
        return -logit / divisor
    }

    /// The cube's inside corners as bits, or nil for a cube outside the grid or the band.
    private static func insidePattern(_ level: NFKTripoSGOctreeLevel, _ x: Int, _ y: Int, _ z: Int, divisor: Float) -> Int? {
        let r = level.resolution
        guard x >= 0, y >= 0, z >= 0, x < r, y < r, z < r else { return nil }
        var pattern = 0
        for corner in 0 ..< 8 {
            let (cx, cy, cz) = NFKTrellisDualCubes.corner(corner)
            guard let value = sdf(level, x + cx, y + cy, z + cz, divisor: divisor) else { return nil }
            if value < 0 {
                pattern |= 1 << corner
            }
        }
        return pattern
    }

    static func surface(of level: NFKTripoSGOctreeLevel, divisor: Float) -> Surface {
        let cases = NFKTrellisDualCubes.cases
        func sdf(_ x: Int, _ y: Int, _ z: Int) -> Float? { Self.sdf(level, x, y, z, divisor: divisor) }

        // Surface cubes: band cubes with inside and outside corners, in x-major order.
        var surfaceCubes = NFKTripoSGPointSet(side: level.side)
        var lowest = [Int32](), codes = [Int]()
        level.points.forEach { x, y, z in
            guard let code = insidePattern(level, x, y, z, divisor: divisor), code != 0, code != 255 else { return }
            surfaceCubes.insert(x, y, z)
            lowest += [Int32(x), Int32(y), Int32(z)]
            codes.append(code)
        }
        let count = codes.count
        guard count > 0 else { return Surface(vertices: [], triangles: []) }
        surfaceCubes = surfaceCubes.indexed()
        func cube(_ i: Int) -> (Int, Int, Int) { (Int(lowest[3 * i]), Int(lowest[3 * i + 1]), Int(lowest[3 * i + 2])) }
        func surfaceIndex(_ x: Int, _ y: Int, _ z: Int) -> Int? {
            let r = level.resolution
            guard x >= 0, y >= 0, z >= 0, x < r, y < r, z < r else { return nil }
            return surfaceCubes.index(x, y, z)
        }

        // A one-vertex case across an ambiguous face from another such case takes its complement.
        var decided = codes
        for i in 0 ..< count {
            guard let normal = cases[codes[i]].ambiguousNormal else { continue }
            let (x, y, z) = cube(i)
            if let j = surfaceIndex(x + normal.0, y + normal.1, z + normal.2), cases[codes[j]].ambiguousNormal != nil {
                decided[i] = 255 - codes[i]
            }
        }

        // Dual vertices: cubes in order of their vertex count, then in cube order; a cube's vertices are
        // consecutive, so each cube keeps its first.
        var vertices = [Float]()
        var firstVertex = [Int32](repeating: 0, count: count)
        let groupCounts = decided.map { cases[$0].groups.count }
        for vertexCount in Set(groupCounts).sorted() {
            for i in 0 ..< count where groupCounts[i] == vertexCount {
                firstVertex[i] = Int32(vertices.count / 3)
                let (x, y, z) = cube(i)
                for group in cases[decided[i]].groups {
                    var sum: (Float, Float, Float) = (0, 0, 0)
                    var weight: Float = 0
                    for edge in group {
                        let (ca, cb) = NFKTrellisDualCubes.edges[edge]
                        let a = NFKTrellisDualCubes.corner(ca), b = NFKTrellisDualCubes.corner(cb)
                        let (ax, ay, az) = (x + a.0, y + a.1, z + a.2), (bx, by, bz) = (x + b.0, y + b.1, z + b.2)
                        let w0 = sdf(ax, ay, az)!, w1 = sdf(bx, by, bz)!
                        let denominator = w1 + -w0
                        sum.0 += (Float(ax) * w1 + Float(bx) * -w0) / denominator
                        sum.1 += (Float(ay) * w1 + Float(by) * -w0) / denominator
                        sum.2 += (Float(az) * w1 + Float(bz) * -w0) / denominator
                        weight += 1
                    }
                    vertices += [sum.0 / weight, sum.1 / weight, sum.2 / weight]
                }
            }
        }

        // Quads, by ascending edge. Each entry names a cube around the edge (its lowest corner) and the
        // edge's index in it.
        var flipped = [UInt32](), unflipped = [UInt32]()
        level.points.forEach { x, y, z in
            guard let first = sdf(x, y, z) else { return }
            for kind in 0 ..< 3 {
                let other: (Int, Int, Int)
                let around: [(Int, Int, Int, Int)]
                switch kind {
                case 0:
                    guard y > 0 else { continue }
                    other = (x, y - 1, z)
                    around = [(x - 1, y - 1, z - 1, 10), (x - 1, y - 1, z, 9), (x, y - 1, z - 1, 11), (x, y - 1, z, 8)]
                case 1:
                    guard z < level.resolution else { continue }
                    other = (x, y, z + 1)
                    around = [(x - 1, y - 1, z, 5), (x - 1, y, z, 1), (x, y - 1, z, 7), (x, y, z, 3)]
                default:
                    guard x < level.resolution else { continue }
                    other = (x + 1, y, z)
                    around = [(x, y - 1, z - 1, 6), (x, y - 1, z, 4), (x, y, z - 1, 2), (x, y, z, 0)]
                }
                guard let second = sdf(other.0, other.1, other.2), (first < 0) != (second < 0) else { continue }
                var quad = [UInt32]()
                for (cx, cy, cz, edge) in around {
                    guard let i = surfaceIndex(cx, cy, cz) else { break }
                    quad.append(UInt32(Int(firstVertex[i]) + Int(groupOfEdge[decided[i]][edge])))
                }
                guard quad.count == 4 else { continue }
                if first > 0 {
                    flipped += [quad[0], quad[1], quad[3], quad[2]]
                } else {
                    unflipped += [quad[2], quad[3], quad[1], quad[0]]
                }
            }
        }
        var triangles = [UInt32]()
        triangles.reserveCapacity((flipped.count + unflipped.count) / 4 * 6)
        for quads in [flipped, unflipped] {
            for start in stride(from: 0, to: quads.count, by: 4) {
                for corner in [0, 1, 3, 3, 1, 2] {
                    triangles.append(quads[start + corner])
                }
            }
        }
        return Surface(vertices: vertices, triangles: triangles)
    }
}

/// The release's hierarchical extraction, in its half-precision arithmetic.
///
/// - The dense grid has 2^(depth − 1) points a side: per axis torch's float16 `linspace` (step
///   fp16(fp16(high − low) / (count − 1)); point i below count / 2 at fp16(low + fp16(i · step)), the rest
///   at fp16(high − fp16((count − 1 − i) · step))). Its logits round to half precision.
/// - The band holds the dense grid's inner points where |fp16(fp16(2 · fp16(σ(logit))) − 1)| < 1, logits
///   from −9.0078125 to 8.3125. It dilates by two points (one where the grid has 512 or more a side), and
///   every point of the dilation queries its eight children on the fine grid of 2^depth points a side.
/// - Child c sits at fp16(float32(c − n) · float32(|low.x| / n)), n = 2^(depth − 1), on every axis: the
///   reference places the children by the first bound alone.
/// - The fine grid repeats each dense value over its eight children, the queried children holding their
///   own half-precision logits.
struct NFKTripoSGHierarchicalGrid {
    /// The dense grid's points a side; the fine grid has twice as many.
    let count: Int
    /// The dense grid's logits, x-major.
    let dense: [Float16]
    /// The band's points on the dense grid.
    let bandCount: Int
    /// The dense points whose children were queried, indexed.
    let expanded: NFKTripoSGPointSet
    /// The queried children's logits: eight a point of `expanded`, in its order, child dx · 4 + dy · 2 + dz.
    let children: [Float16]

    /// The band test on a dense logit.
    static func inBand(_ logit: Float16) -> Bool {
        let probability = Float16(1 / (1 + exp(-Float(logit))))
        let doubled = Float16(Float(probability) * 2)
        let centered = Float16(Float(doubled) - 1)
        return abs(Float(centered)) < 1
    }

    /// torch's float16 `linspace` on the CPU.
    static func denseAxis(from low: Float, to high: Float, count: Int) -> [Float16] {
        let start = Float16(low), end = Float16(high)
        let span = Float16(Float(end) - Float(start))
        let step = Float16(Float(span) / Float(Float16(count - 1)))
        return (0 ..< count).map { i in
            if i < count / 2 {
                return Float16(Float(start) + Float(Float16(Float(step) * Float(Float16(i)))))
            }
            return Float16(Float(end) - Float(Float16(Float(step) * Float(Float16(count - 1 - i)))))
        }
    }

    /// The fine grid's coordinates along each axis.
    static func fineAxis(halfExtent: Double, count: Int) -> [Float16] {
        let scale = Float(halfExtent / Double(count))
        return (0 ..< 2 * count).map { c in Float16(Float(c - count) * scale) }
    }

    /// The dense query, the band, and the children's query at `octreeDepth` (the fine grid's depth).
    static func make(bounds: (min: SIMD3<Float>, max: SIMD3<Float>), halfExtent: Double, octreeDepth: Int, chunk: Int,
                     query: @escaping NFKTripoSGQuery) throws -> NFKTripoSGHierarchicalGrid {
        let n = 1 << (octreeDepth - 1)
        let axes = (0 ..< 3).map { denseAxis(from: bounds.min[$0], to: bounds.max[$0], count: n) }
        var buffer = NFKTripoSGQueryBuffer(level: 0, chunk: chunk, query: query)
        try NFKTripoSGPointSet.full(side: n).forEach { x, y, z in
            try buffer.append(x, y, z, (Float(axes[0][x]), Float(axes[1][y]), Float(axes[2][z])))
        }
        try buffer.flush()
        let dense = buffer.logits.map { Float16($0) }

        var band = NFKTripoSGPointSet(side: n)
        for x in 1 ..< n - 1 {
            for y in 1 ..< n - 1 {
                for z in 1 ..< n - 1 where inBand(dense[(x * n + y) * n + z]) {
                    band.insert(x, y, z)
                }
            }
        }
        let expanded = band.dilated(radius: n < 512 ? 2 : 1).indexed()

        let fine = fineAxis(halfExtent: halfExtent, count: n)
        var childBuffer = NFKTripoSGQueryBuffer(level: 1, chunk: chunk, query: query)
        try expanded.forEach { x, y, z in
            for child in 0 ..< 8 {
                let (cx, cy, cz) = (2 * x + (child >> 2), 2 * y + ((child >> 1) & 1), 2 * z + (child & 1))
                try childBuffer.append(cx, cy, cz, (Float(fine[cx]), Float(fine[cy]), Float(fine[cz])))
            }
        }
        try childBuffer.flush()
        return NFKTripoSGHierarchicalGrid(count: n, dense: dense, bandCount: band.count, expanded: expanded,
                                          children: childBuffer.logits.map { Float16($0) })
    }

    /// Writes fine plane `x` into `values`, the point (x, y, z) at y · 2n + z.
    func loadPlane(_ x: Int, into values: inout [Float]) {
        let side = 2 * count, px = x >> 1, dx = x & 1
        let rowWords = expanded.wordsPerRow
        for y in 0 ..< side {
            let py = y >> 1, dy = y & 1
            let row = (px * count + py) * rowWords
            var parent = Int(expanded.ranks[row])
            for pz in 0 ..< count {
                let present = (expanded.words[row + (pz >> 6)] >> UInt64(pz & 63)) & 1 == 1
                if present {
                    let first = parent * 8 + dx * 4 + dy * 2
                    values[y * side + 2 * pz] = Float(children[first])
                    values[y * side + 2 * pz + 1] = Float(children[first + 1])
                    parent += 1
                } else {
                    let coarse = Float(dense[(px * count + py) * count + pz])
                    values[y * side + 2 * pz] = coarse
                    values[y * side + 2 * pz + 1] = coarse
                }
            }
        }
    }

    /// scikit-image's marching cubes at level 0 over the fine grid, in its grid units.
    func surface(winding: NFKHi3DGenMarchingCubes.Winding) -> NFKHi3DGenMarchingCubes.Surface {
        NFKHi3DGenMarchingCubes.surface(resolution: 2 * count - 1, winding: winding) { x, values in
            loadPlane(x, into: &values)
        }
    }
}

/// trimesh's processing of a new mesh (`process=True`, no validation).
/// - A vertex with a non-finite coordinate goes, and every triangle that uses it.
/// - Vertices merge where their float64 coordinates times 10^8, rounded half to even, agree. Only vertices
///   a triangle uses take part; the first in vertex order keeps its own coordinates.
/// - The vertices keep their first-occurrence order and the triangles their order.
/// A mesh without triangles comes back unchanged.
enum NFKTripoSGMeshCleanup {
    static func processed(positions: [Float], triangles: [UInt32]) -> (positions: [Float], triangles: [UInt32]) {
        guard !positions.isEmpty, !triangles.isEmpty else { return (positions, triangles) }
        var positions = positions, triangles = triangles

        let vertexCount = positions.count / 3
        let finite = (0 ..< vertexCount).map { v in
            positions[3 * v].isFinite && positions[3 * v + 1].isFinite && positions[3 * v + 2].isFinite
        }
        if finite.contains(false) {
            var renumbered = [UInt32](repeating: 0, count: vertexCount)
            var kept = [Float]()
            for v in 0 ..< vertexCount where finite[v] {
                renumbered[v] = UInt32(kept.count / 3)
                kept += positions[3 * v ..< 3 * v + 3]
            }
            var faces = [UInt32]()
            for face in 0 ..< triangles.count / 3 {
                let corners = triangles[3 * face ..< 3 * face + 3]
                if corners.allSatisfy({ finite[Int($0)] }) {
                    faces += corners.map { renumbered[Int($0)] }
                }
            }
            positions = kept
            triangles = faces
            guard !triangles.isEmpty else { return (positions, triangles) }
        }

        let count = positions.count / 3
        var referenced = [Bool](repeating: false, count: count)
        for index in triangles {
            referenced[Int(index)] = true
        }
        func key(_ value: Float) -> Int64 { Int64((Double(value) * 1e8).rounded(.toNearestOrEven)) }
        var firstOf = [SIMD3<Int64>: UInt32](minimumCapacity: count)
        var renumbered = [UInt32](repeating: 0, count: count)
        var merged = [Float]()
        merged.reserveCapacity(positions.count)
        for v in 0 ..< count where referenced[v] {
            let rounded = SIMD3(key(positions[3 * v]), key(positions[3 * v + 1]), key(positions[3 * v + 2]))
            if let existing = firstOf[rounded] {
                renumbered[v] = existing
            } else {
                let index = UInt32(merged.count / 3)
                firstOf[rounded] = index
                renumbered[v] = index
                merged += positions[3 * v ..< 3 * v + 3]
            }
        }
        return (merged, triangles.map { renumbered[Int($0)] })
    }
}

/// TripoSG's mesh from a logit field: the extraction, the release's vertex scale, and the cleanup.
enum NFKTripoSGSurface {
    /// The release's bounds, ±1.005 on every axis.
    static let defaultBounds: (min: SIMD3<Float>, max: SIMD3<Float>) = (SIMD3(repeating: -1.005), SIMD3(repeating: 1.005))
    /// The release's octree depth for both methods; the hierarchical dense grid sits one level coarser.
    static let defaultOctreeDepth = 9
    /// The release's points per decoder call in its octree refinement.
    static let defaultChunk = 10_000
    /// The release's points per decoder call in its hierarchical path (the VAE's own decode chunk).
    static let hierarchicalChunk = 50_000

    /// A bound as the double its shortest decimal form names: the Float nearest −1.005 reads −1.005, the
    /// Python literal the release computes with.
    static func referenceDouble(_ value: Float) -> Double { Double(value.description) ?? Double(value) }

    /// The mesh of the logits `query` gives (positive inside), in the decoder's space, without normals:
    /// positions and counter-clockwise triangles.
    /// - `query` maps [N, 3] float32 points to N logits; it is called with at most `chunk` points.
    /// - Bounds read through `referenceDouble(_:)` where the release computes in float64.
    /// - Dual marching cubes places vertex v at v / 2^depth · size + min, over a grid of 63 · 2^k cells:
    ///   the release's scale, which spans −1.005...0.9736 at depth 9.
    /// - Hierarchical marching cubes returns the release's mesh with each triangle reversed: the release
    ///   takes scikit-image's `descent` on logits that rise inward, which winds clockwise seen from outside.
    /// - No surface gives an empty mesh.
    static func extract(method: NFKTripoSGExtractionMethod, bounds: (min: SIMD3<Float>, max: SIMD3<Float>), chunk: Int,
                        query: (MLXArray) throws -> MLXArray) throws -> NFKMesh {
        let surface = try withoutActuallyEscaping(query) { query in
            try extractSurface(method: method, bounds: bounds, chunk: chunk) { batch in
                let logits = try query(MLXArray(batch.points).reshaped([batch.count, 3])).asType(.float32).reshaped([-1])
                return logits.asArray(Float.self)
            }
        }
        return try mesh(positions: surface.positions, triangles: surface.triangles)
    }

    /// The extraction on the CPU: the cleaned positions and counter-clockwise triangles.
    static func extractSurface(method: NFKTripoSGExtractionMethod, bounds: (min: SIMD3<Float>, max: SIMD3<Float>), chunk: Int,
                               query: @escaping NFKTripoSGQuery) throws -> (positions: [Float], triangles: [UInt32]) {
        guard chunk > 0 else {
            throw NFKMLXError.unsupportedConfiguration("the extraction chunk must hold at least one point, not \(chunk)")
        }
        switch method {
        case .dualMarchingCubes(let depth):
            guard (2 ... 10).contains(depth) else {
                throw NFKMLXError.unsupportedConfiguration("the dual marching cubes octree depth must lie in 2...10, not \(depth)")
            }
            let doubles = referenceBounds(bounds)
            let levels = try NFKTripoSGOctree.levels(bounds: doubles, resolutions: NFKTripoSGOctree.resolutions(octreeDepth: depth),
                                                     chunk: chunk, query: query)
            let surface = NFKTripoSGDualMarchingCubes.surface(of: levels[levels.count - 1],
                                                              divisor: NFKTripoSGOctree.sdfDivisor(octreeDepth: depth))
            let positions = dualPositions(surface.vertices, bounds: doubles, octreeDepth: depth)
            return NFKTripoSGMeshCleanup.processed(positions: positions, triangles: surface.triangles)
        case .hierarchicalMarchingCubes(let depth):
            guard (2 ... 10).contains(depth) else {
                throw NFKMLXError.unsupportedConfiguration("the hierarchical marching cubes depth must lie in 2...10, not \(depth)")
            }
            let grid = try NFKTripoSGHierarchicalGrid.make(bounds: bounds, halfExtent: abs(referenceDouble(bounds.min.x)),
                                                           octreeDepth: depth, chunk: chunk, query: query)
            let surface = grid.surface(winding: .ascent)
            let positions = hierarchicalPositions(surface.vertices, bounds: bounds, octreeDepth: depth)
            return NFKTripoSGMeshCleanup.processed(positions: positions, triangles: surface.triangles)
        }
    }

    static func referenceBounds(_ bounds: (min: SIMD3<Float>, max: SIMD3<Float>)) -> (min: SIMD3<Double>, max: SIMD3<Double>) {
        (SIMD3((0 ..< 3).map { referenceDouble(bounds.min[$0]) }), SIMD3((0 ..< 3).map { referenceDouble(bounds.max[$0]) }))
    }

    /// The release's dual marching cubes vertex scale: float32(v / 2^depth · size + min) in float64.
    static func dualPositions(_ vertices: [Float], bounds: (min: SIMD3<Double>, max: SIMD3<Double>), octreeDepth: Int) -> [Float] {
        let cells = Double(1 << octreeDepth)
        return vertices.indices.map { i in
            let axis = i % 3
            return Float(Double(vertices[i]) / cells * (bounds.max[axis] - bounds.min[axis]) + bounds.min[axis])
        }
    }

    /// The release's marching cubes vertex scale, in float32: (v / 2^depth) · size, then + min.
    static func hierarchicalPositions(_ vertices: [Float], bounds: (min: SIMD3<Float>, max: SIMD3<Float>), octreeDepth: Int) -> [Float] {
        let cells = Float(1 << octreeDepth)
        let size = bounds.max - bounds.min
        return vertices.indices.map { i in
            let axis = i % 3
            let scaled = vertices[i] / cells * size[axis]
            return scaled + bounds.min[axis]
        }
    }

    static func mesh(positions: [Float], triangles: [UInt32]) throws -> NFKMesh {
        try NFKMesh(positions: positions.withUnsafeBufferPointer { Data(buffer: $0) }, normals: nil, colors: nil,
                    textureCoordinates: nil, indices: triangles.withUnsafeBufferPointer { Data(buffer: $0) })
    }
}
