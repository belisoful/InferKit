//
//  NFKMLXTripoSGExtractionTests.swift
//  InferKitMLXTests
//
//  The weight-free tests run on the CPU without MLX, except the one that drives the extraction through an
//  MLX query. The parity tests read the oracle records (IK_PARITY_TRIPOSG from `run_reference.py triposg`,
//  IK_PARITY_TRIPOSG_MC from `run_reference.py triposg_mc`) and skip without them. The pinned coordinates,
//  scales, and band ends are numpy 2.5.4 and torch 2.14.1 on the CPU (2026-11-28).
//

import XCTest
import MLX
@testable import InferKitMLX

final class NFKMLXTripoSGExtractionTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private func record(_ key: String) throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key)")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    /// Writes a measured figure to standard error, unbuffered, so a later crash in the process keeps it.
    private func report(_ line: String) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    private func ulps(_ a: Float, _ b: Float) -> Int {
        abs(Int(Int32(bitPattern: a.bitPattern)) - Int(Int32(bitPattern: b.bitPattern)))
    }

    private static let referenceBounds = NFKTripoSGSurface.referenceBounds(NFKTripoSGSurface.defaultBounds)

    /// Logits of an ellipsoid off the origin, positive inside, rising `steepness` from the surface to the
    /// center.
    private static func ellipsoid(steepness: Float) -> (Float, Float, Float) -> Float {
        { x, y, z in
            let (dx, dy, dz) = (x - 0.1, y + 0.05, z - 0.02)
            let r = (dx * dx / 0.36 + dy * dy / 0.25 + dz * dz / 0.2).squareRoot()
            return steepness * (1 - r)
        }
    }

    private static let ellipsoidVolume = 4 / 3 * Double.pi * 0.6 * 0.5 * 0.2.squareRoot()

    private static func query(_ field: @escaping (Float, Float, Float) -> Float, chunk: Int = .max) -> NFKTripoSGQuery {
        { batch in
            XCTAssertLessThanOrEqual(batch.count, chunk)
            return (0 ..< batch.count).map { i in field(batch.points[3 * i], batch.points[3 * i + 1], batch.points[3 * i + 2]) }
        }
    }

    /// Closed (every directed edge meets its reverse once), its Euler characteristic, and its signed volume.
    private func shape(positions: [Float], triangles: [UInt32]) -> (closed: Bool, euler: Int, volume: Double) {
        var directed = [UInt64: Int]()
        var volume = 0.0
        for face in 0 ..< triangles.count / 3 {
            let ids = (0 ..< 3).map { triangles[face * 3 + $0] }
            for k in 0 ..< 3 {
                directed[UInt64(ids[k]) << 32 | UInt64(ids[(k + 1) % 3]), default: 0] += 1
            }
            let p = ids.map { i in (0 ..< 3).map { Double(positions[Int(i) * 3 + $0]) } }
            volume += (p[0][1] * p[1][2] - p[0][2] * p[1][1]) * p[2][0] + (p[0][2] * p[1][0] - p[0][0] * p[1][2]) * p[2][1]
                + (p[0][0] * p[1][1] - p[0][1] * p[1][0]) * p[2][2]
        }
        let closed = directed.allSatisfy { key, count in count == 1 && directed[(key << 32) | (key >> 32)] == 1 }
        return (closed, positions.count / 3 - directed.count / 2 + triangles.count / 3, volume / 6)
    }

    // MARK: - Reference arithmetic

    func testResolutionsAndTheSDFDivisorFollowTheRelease() {
        XCTAssertEqual(NFKTripoSGOctree.resolutions(octreeDepth: 9), [63, 126, 252, 504])
        XCTAssertEqual(NFKTripoSGOctree.resolutions(octreeDepth: 8), [63, 126, 252])
        XCTAssertEqual(NFKTripoSGOctree.resolutions(octreeDepth: 6), [63])
        XCTAssertEqual(NFKTripoSGOctree.resolutions(octreeDepth: 5), [31])
        XCTAssertEqual(NFKTripoSGOctree.resolutions(octreeDepth: 4), [15])
        XCTAssertEqual(NFKTripoSGOctree.sdfDivisor(octreeDepth: 9), 32)
        XCTAssertEqual(NFKTripoSGOctree.sdfDivisor(octreeDepth: 6), 32)
        XCTAssertEqual(NFKTripoSGOctree.sdfDivisor(octreeDepth: 4), 16)
        XCTAssertEqual(NFKTripoSGExtractionMethod.default, .dualMarchingCubes(octreeDepth: 9))
        XCTAssertEqual(NFKTripoSGSurface.defaultChunk, 10_000)
    }

    func testCoordinatesAndScalesMatchTheReferenceArithmetic() {
        XCTAssertEqual(NFKTripoSGSurface.referenceDouble(-1.005), -1.005)
        let bounds = Self.referenceBounds
        let dense = NFKTripoSGOctree.denseAxis(from: bounds.min.x, to: bounds.max.x, count: 64)
        XCTAssertEqual([0, 1, 31, 32, 62, 63].map { dense[$0].bitPattern },
                       [0xbf80a3d7, 0xbf791cc5, 0xbc82ae91, 0x3c82ae91, 0x3f791cc5, 0x3f80a3d7])
        let level1 = NFKTripoSGOctree.refinedAxis(from: bounds.min.x, to: bounds.max.x, resolution: 126)
        XCTAssertEqual([0, 1, 63, 125, 126].map { level1[$0].bitPattern }, [0xbf80a3d7, 0xbf7d3239, 0, 0x3f7d3238, 0x3f80a3d7])
        let level3 = NFKTripoSGOctree.refinedAxis(from: bounds.min.x, to: bounds.max.x, resolution: 504)
        XCTAssertEqual([0, 1, 252, 503, 504].map { level3[$0].bitPattern }, [0xbf80a3d7, 0xbf802128, 0, 0x3f802127, 0x3f80a3d7])

        let half = NFKTripoSGHierarchicalGrid.denseAxis(from: -1.005, to: 1.005, count: 256)
        XCTAssertEqual([0, 1, 100, 127, 128, 254, 255].map { half[$0].bitPattern },
                       [0xbc05, 0xbbfa, 0xb2f0, 0x9c00, 0x1c00, 0x3bfa, 0x3c05])
        let fine = NFKTripoSGHierarchicalGrid.fineAxis(halfExtent: 1.005, count: 256)
        XCTAssertEqual([0, 1, 255, 256, 257, 511].map { fine[$0].bitPattern }, [0xbc05, 0xbc01, 0x9c05, 0, 0x1c05, 0x3c01])

        let vertex: [Float] = [0, 252.25, 503.5]
        XCTAssertEqual(NFKTripoSGSurface.dualPositions(vertex, bounds: bounds, octreeDepth: 9).map(\.bitPattern),
                       [0xbf80a3d7, 0xbc713333, 0x3f78bccd])
        XCTAssertEqual(NFKTripoSGSurface.hierarchicalPositions(vertex, bounds: NFKTripoSGSurface.defaultBounds, octreeDepth: 9)
                        .map(\.bitPattern), [0xbf80a3d7, 0xbc713340, 0x3f78bccc])
    }

    func testTheBandEndsWhereTheReferenceDoes() {
        XCTAssertTrue(NFKTripoSGHierarchicalGrid.inBand(-9.0078125))
        XCTAssertFalse(NFKTripoSGHierarchicalGrid.inBand(-9.015625))
        XCTAssertTrue(NFKTripoSGHierarchicalGrid.inBand(8.3125))
        XCTAssertFalse(NFKTripoSGHierarchicalGrid.inBand(8.3203125))
        // torch's `abs(sigmoid(l) * 2 - 1) < 1` in float16 holds for 37,035 finite half-precision values.
        let inside = (0 ... UInt16.max).map { Float16(bitPattern: $0) }.filter { $0.isFinite && NFKTripoSGHierarchicalGrid.inBand($0) }
        XCTAssertEqual(inside.count, 37_035)
        XCTAssertEqual(inside.map { Float($0) }.min(), -9.0078125)
        XCTAssertEqual(inside.map { Float($0) }.max(), 8.3125)
    }

    // MARK: - Point sets and the octree

    private struct Generator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state >> 33
        }
    }

    private func randomSet(side: Int, count: Int, seed: UInt64) -> NFKTripoSGPointSet {
        var generator = Generator(state: seed)
        var set = NFKTripoSGPointSet(side: side)
        for _ in 0 ..< count {
            set.insert(Int(generator.next() % UInt64(side)), Int(generator.next() % UInt64(side)), Int(generator.next() % UInt64(side)))
        }
        return set
    }

    private func pointList(_ set: NFKTripoSGPointSet) -> [[Int]] {
        var points = [[Int]]()
        set.forEach { x, y, z in points.append([x, y, z]) }
        return points
    }

    /// The points of a `side`³ grid within Chebyshev distance `radius` of `scale` times a point of `points`.
    private func neighborhood(of points: [[Int]], scale: Int, radius: Int, side: Int) -> [[Int]] {
        var inside = [Bool](repeating: false, count: side * side * side)
        for point in points {
            for x in max(0, scale * point[0] - radius) ... min(side - 1, scale * point[0] + radius) {
                for y in max(0, scale * point[1] - radius) ... min(side - 1, scale * point[1] + radius) {
                    for z in max(0, scale * point[2] - radius) ... min(side - 1, scale * point[2] + radius) {
                        inside[(x * side + y) * side + z] = true
                    }
                }
            }
        }
        return inside.indices.filter { inside[$0] }.map { [$0 / (side * side), $0 / side % side, $0 % side] }
    }

    func testPointSetsDilateAndRefineAsBoxFiltersDo() {
        for (side, count) in [(9, 12), (70, 40), (100, 60)] {
            let set = randomSet(side: side, count: count, seed: UInt64(side))
            let points = pointList(set)
            for radius in 1 ... 2 {
                let fineSide = 2 * (side - 1) + 1
                XCTAssertEqual(pointList(set.dilated(radius: radius)), neighborhood(of: points, scale: 1, radius: radius, side: side),
                               "side \(side) radius \(radius)")
                let refined = set.refined(radius: radius)
                let fine = neighborhood(of: points, scale: 2, radius: radius, side: fineSide)
                XCTAssertEqual(refined.side, fineSide)
                XCTAssertEqual(pointList(refined), fine, "side \(side) radius \(radius)")
                let indexed = refined.indexed()
                for (rank, point) in fine.enumerated() where rank % 7 == 0 {
                    XCTAssertEqual(indexed.index(point[0], point[1], point[2]), rank)
                }
            }
        }
        XCTAssertEqual(NFKTripoSGPointSet.full(side: 65).count, 65 * 65 * 65)
    }

    /// The octree read straight from the release's steps on dense grids: the queried points of each level
    /// and their logits.
    private func denseOctree(resolutions: [Int], field: (Float, Float, Float) -> Float) -> [(points: [[Int]], logits: [Float])] {
        let bounds = Self.referenceBounds
        var levels = [(points: [[Int]], logits: [Float])]()
        var values = [Float]()
        for (k, r) in resolutions.enumerated() {
            let side = r + 1
            var queried = [Bool](repeating: k == 0, count: side * side * side)
            if k > 0 {
                let coarse = resolutions[k - 1] + 1
                func at(_ x: Int, _ y: Int, _ z: Int) -> Float { values[(x * coarse + y) * coarse + z] }
                var marks = [Float](repeating: 0, count: coarse * coarse * coarse)
                for x in 0 ..< coarse {
                    for y in 0 ..< coarse {
                        for z in 0 ..< coarse {
                            let v = at(x, y, z)
                            func sign(_ value: Float) -> Int { value > 0 ? 1 : (value < 0 ? -1 : 0) }
                            var differs = false
                            let near: [(Int, Int, Int)] = [(min(x + 1, coarse - 1), y, z), (max(x - 1, 0), y, z), (x, min(y + 1, coarse - 1), z),
                                        (x, max(y - 1, 0), z), (x, y, min(z + 1, coarse - 1)), (x, y, max(z - 1, 0))]
                            for (nx, ny, nz) in near {
                                let n = at(nx, ny, nz) > -9000 ? at(nx, ny, nz) : v
                                differs = differs || sign(n) != sign(v)
                            }
                            marks[(x * coarse + y) * coarse + z] = (v > -9000 && differs ? 1 : 0) + (abs(v) < 0.95 ? 1 : 0)
                        }
                    }
                }
                func box(_ grid: [Float], side: Int) -> [Float] {
                    var out = [Float](repeating: 0, count: grid.count)
                    for x in 0 ..< side {
                        for y in 0 ..< side {
                            for z in 0 ..< side {
                                var sum: Float = 0
                                for dx in -1 ... 1 {
                                    for dy in -1 ... 1 {
                                        for dz in -1 ... 1 {
                                            let (px, py, pz) = (x + dx, y + dy, z + dz)
                                            if px >= 0, py >= 0, pz >= 0, px < side, py < side, pz < side {
                                                sum += grid[(px * side + py) * side + pz]
                                            }
                                        }
                                    }
                                }
                                out[(x * side + y) * side + z] = sum
                            }
                        }
                    }
                    return out
                }
                let isLast = k == resolutions.count - 1
                if !isLast {
                    marks = box(box(marks, side: coarse), side: coarse)
                }
                var next = [Float](repeating: 0, count: side * side * side)
                for x in 0 ..< coarse {
                    for y in 0 ..< coarse {
                        for z in 0 ..< coarse where marks[(x * coarse + y) * coarse + z] > 0 {
                            next[(2 * x * side + 2 * y) * side + 2 * z] = 1
                        }
                    }
                }
                for _ in 0 ..< (isLast ? 2 : 1) {
                    next = box(next, side: side)
                }
                queried = next.map { $0 > 0 }
            }
            let axes: [[Float]] = (0 ..< 3).map { axis in
                let (low, high) = (bounds.min[axis], bounds.max[axis])
                if k == 0 {
                    return (0 ..< side).map { i in i == r ? Float(high) : Float(Double(i) * ((high - low) / Double(r)) + low) }
                }
                let step = Float((high - low) / Double(r))
                return (0 ..< side).map { i in
                    let offset = Float(i) * step
                    return offset + Float(low)
                }
            }
            values = [Float](repeating: -10000, count: side * side * side)
            var level = (points: [[Int]](), logits: [Float]())
            for x in 0 ..< side {
                for y in 0 ..< side {
                    for z in 0 ..< side where queried[(x * side + y) * side + z] {
                        let logit = field(axes[0][x], axes[1][y], axes[2][z])
                        values[(x * side + y) * side + z] = logit
                        level.points.append([x, y, z])
                        level.logits.append(logit)
                    }
                }
            }
            levels.append(level)
        }
        return levels
    }

    func testTheOctreeQueriesWhatADenseReadingOfTheReleaseQueries() throws {
        let field = Self.ellipsoid(steepness: 12)
        let resolutions = [15, 30, 60]
        let levels = try NFKTripoSGOctree.levels(bounds: Self.referenceBounds, resolutions: resolutions, chunk: 1000,
                                                 query: Self.query(field, chunk: 1000))
        let expected = denseOctree(resolutions: resolutions, field: field)
        XCTAssertEqual(levels.count, 3)
        for k in 0 ..< 3 {
            report("TripoSG octree level \(k): \(levels[k].logits.count) points, dense reading \(expected[k].logits.count)")
            XCTAssertEqual(pointList(levels[k].points), expected[k].points, "level \(k)")
            XCTAssertEqual(levels[k].logits.map(\.bitPattern), expected[k].logits.map(\.bitPattern), "level \(k)")
        }
        XCTAssertLessThan(levels[2].logits.count, 61 * 61 * 61 / 2)
    }

    // MARK: - Surfaces

    func testDualMarchingCubesClosesAnEllipsoidFacingOutward() throws {
        let surface = try NFKTripoSGSurface.extractSurface(method: .dualMarchingCubes(octreeDepth: 7), bounds: NFKTripoSGSurface.defaultBounds,
                                                    chunk: 4096, query: Self.query(Self.ellipsoid(steepness: 12), chunk: 4096))
        let measured = shape(positions: surface.positions, triangles: surface.triangles)
        report("TripoSG dual marching cubes ellipsoid: \(surface.positions.count / 3) vertices, \(surface.triangles.count / 3) faces, "
               + "closed \(measured.closed), Euler \(measured.euler), volume \(measured.volume)")
        XCTAssertGreaterThan(surface.triangles.count, 3000)
        XCTAssertTrue(measured.closed)
        XCTAssertEqual(measured.euler, 2)
        // The release scales 126 cells by 1 / 128, shrinking volumes by (126 / 128)³.
        XCTAssertEqual(measured.volume, Self.ellipsoidVolume * pow(126.0 / 128, 3), accuracy: Self.ellipsoidVolume * 0.02)
    }

    func testHierarchicalMarchingCubesClosesAnEllipsoidFacingOutward() throws {
        let field = Self.ellipsoid(steepness: 60)
        let surface = try NFKTripoSGSurface.extractSurface(method: .hierarchicalMarchingCubes(octreeDepth: 6), bounds: NFKTripoSGSurface.defaultBounds,
                                                    chunk: 4096, query: Self.query(field, chunk: 4096))
        let measured = shape(positions: surface.positions, triangles: surface.triangles)
        report("TripoSG hierarchical marching cubes ellipsoid: \(surface.positions.count / 3) vertices, \(surface.triangles.count / 3) faces, "
               + "closed \(measured.closed), Euler \(measured.euler), volume \(measured.volume)")
        XCTAssertTrue(measured.closed)
        XCTAssertEqual(measured.euler, 2)
        XCTAssertEqual(measured.volume, Self.ellipsoidVolume, accuracy: Self.ellipsoidVolume * 0.03)

        // The release's own winding (scikit-image's descent) faces inward.
        let grid = try NFKTripoSGHierarchicalGrid.make(bounds: NFKTripoSGSurface.defaultBounds, halfExtent: 1.005, octreeDepth: 6,
                                                       chunk: 4096, query: Self.query(field))
        let raw = grid.surface(winding: .descent)
        let positions = NFKTripoSGSurface.hierarchicalPositions(raw.vertices, bounds: NFKTripoSGSurface.defaultBounds, octreeDepth: 6)
        XCTAssertLessThan(shape(positions: positions, triangles: raw.triangles).volume, 0)
    }

    func testTheHierarchicalGridMatchesADenseBruteForceGrid() throws {
        let field = Self.ellipsoid(steepness: 40)
        let depth = 5, n = 16, side = 32
        let bounds = NFKTripoSGSurface.defaultBounds
        let grid = try NFKTripoSGHierarchicalGrid.make(bounds: bounds, halfExtent: 1.005, octreeDepth: depth, chunk: 333,
                                                       query: Self.query(field, chunk: 333))

        let axis = NFKTripoSGHierarchicalGrid.denseAxis(from: -1.005, to: 1.005, count: n)
        let fineAxis = NFKTripoSGHierarchicalGrid.fineAxis(halfExtent: 1.005, count: n)
        var dense = [Float16]()
        for x in 0 ..< n {
            for y in 0 ..< n {
                for z in 0 ..< n {
                    dense.append(Float16(field(Float(axis[x]), Float(axis[y]), Float(axis[z]))))
                }
            }
        }
        var band = [[Int]]()
        for x in 1 ..< n - 1 {
            for y in 1 ..< n - 1 {
                for z in 1 ..< n - 1 where NFKTripoSGHierarchicalGrid.inBand(dense[(x * n + y) * n + z]) {
                    band.append([x, y, z])
                }
            }
        }
        var fine = [Float](repeating: 0, count: side * side * side)
        var expandedCount = 0
        for x in 0 ..< n {
            for y in 0 ..< n {
                for z in 0 ..< n {
                    let expanded = band.contains { abs($0[0] - x) <= 2 && abs($0[1] - y) <= 2 && abs($0[2] - z) <= 2 }
                    expandedCount += expanded ? 1 : 0
                    for child in 0 ..< 8 {
                        let (cx, cy, cz) = (2 * x + (child >> 2), 2 * y + ((child >> 1) & 1), 2 * z + (child & 1))
                        let value = expanded ? Float16(field(Float(fineAxis[cx]), Float(fineAxis[cy]), Float(fineAxis[cz]))) : dense[(x * n + y) * n + z]
                        fine[(cx * side + cy) * side + cz] = Float(value)
                    }
                }
            }
        }
        XCTAssertEqual(grid.bandCount, band.count)
        XCTAssertEqual(grid.expanded.count, expandedCount)
        XCTAssertGreaterThan(expandedCount, 0)
        XCTAssertLessThan(expandedCount, n * n * n)

        for winding in [NFKHi3DGenMarchingCubes.Winding.descent, .ascent] {
            let swept = grid.surface(winding: winding)
            let brute = NFKHi3DGenMarchingCubes.surface(resolution: side - 1, winding: winding) { x, values in
                for cell in 0 ..< side * side {
                    values[cell] = fine[x * side * side + cell]
                }
            }
            XCTAssertGreaterThan(swept.triangles.count, 300)
            XCTAssertEqual(swept.vertices.map(\.bitPattern), brute.vertices.map(\.bitPattern))
            XCTAssertEqual(swept.triangles, brute.triangles)
        }

        // A corner set holding every point marches as the grid does.
        var coordinates = [Int32](), attributes = [Float]()
        for x in 0 ..< side {
            for y in 0 ..< side {
                for z in 0 ..< side {
                    coordinates += [Int32(x), Int32(y), Int32(z)]
                    attributes += [fine[(x * side + y) * side + z]] + [Float](repeating: 0, count: 9)
                }
            }
        }
        let cornerSet = NFKHi3DGenCorners(resolution: side - 1, coordinates: coordinates, attributes: attributes)
        let marched = NFKHi3DGenMarchingCubes.surface(of: cornerSet)
        let ascent = grid.surface(winding: .ascent)
        XCTAssertEqual(marched.vertices.map(\.bitPattern), ascent.vertices.map(\.bitPattern))
        XCTAssertEqual(marched.triangles, ascent.triangles)
    }

    func testTheChunkLeavesTheSurfaceUnchanged() throws {
        let field = Self.ellipsoid(steepness: 30)
        for method in [NFKTripoSGExtractionMethod.dualMarchingCubes(octreeDepth: 6), .hierarchicalMarchingCubes(octreeDepth: 5)] {
            let large = try NFKTripoSGSurface.extractSurface(method: method, bounds: NFKTripoSGSurface.defaultBounds, chunk: 100_000,
                                                      query: Self.query(field))
            let small = try NFKTripoSGSurface.extractSurface(method: method, bounds: NFKTripoSGSurface.defaultBounds, chunk: 777,
                                                      query: Self.query(field, chunk: 777))
            XCTAssertGreaterThan(large.triangles.count, 0)
            XCTAssertEqual(large.positions.map(\.bitPattern), small.positions.map(\.bitPattern))
            XCTAssertEqual(large.triangles, small.triangles)
        }
        XCTAssertThrowsError(try NFKTripoSGSurface.extractSurface(method: .dualMarchingCubes(octreeDepth: 6), bounds: NFKTripoSGSurface.defaultBounds,
                                                                  chunk: 0, query: Self.query(field)))
        let short: NFKTripoSGQuery = { batch in [Float](repeating: 0, count: batch.count - 1) }
        XCTAssertThrowsError(try NFKTripoSGSurface.extractSurface(method: .dualMarchingCubes(octreeDepth: 6), bounds: NFKTripoSGSurface.defaultBounds,
                                                                  chunk: 10, query: short))
    }

    func testDualMarchingCubesSkipsCubesWithAnUnqueriedCorner() throws {
        // A 3³ grid inside only at its center: each of the eight cubes holds one vertex, and the center's six
        // crossing edges join the four cubes around each into a closed box.
        func level(dropping missing: [Int32]?) -> NFKTripoSGOctreeLevel {
            var coordinates = [Int32](), logits = [Float]()
            for x in 0 ..< 3 {
                for y in 0 ..< 3 {
                    for z in 0 ..< 3 where [Int32(x), Int32(y), Int32(z)] != missing {
                        coordinates += [Int32(x), Int32(y), Int32(z)]
                        logits.append(x == 1 && y == 1 && z == 1 ? 1 : -1)
                    }
                }
            }
            return NFKTripoSGOctreeLevel(resolution: 2, points: NFKTripoSGPointSet(side: 3, coordinates: coordinates), logits: logits)
        }
        let full = NFKTripoSGDualMarchingCubes.surface(of: level(dropping: nil), divisor: 32)
        let measured = shape(positions: full.vertices, triangles: full.triangles)
        XCTAssertEqual(full.vertices.count / 3, 8)
        XCTAssertEqual(full.triangles.count / 3, 12)
        XCTAssertTrue(measured.closed)
        XCTAssertGreaterThan(measured.volume, 0)

        // Without the corner at the origin the cube there leaves the band, and so do the three quads around
        // the edges it shares with the center.
        let partial = level(dropping: [0, 0, 0])
        XCTAssertEqual(NFKTripoSGDualMarchingCubes.bandCubes(of: partial).count / 3, 7)
        let surface = NFKTripoSGDualMarchingCubes.surface(of: partial, divisor: 32)
        XCTAssertEqual(surface.vertices.count / 3, 7)
        XCTAssertEqual(surface.triangles.count / 3, 6)
    }

    func testCleanupMergesAtTheEighthDecimalAndDropsWhatTrimeshDrops() {
        let small: Float = 0.00123
        let positions: [Float] = [0.5, 0.25, 0.125,
                                  small, 0, 0,
                                  small.nextUp, 0, 0,
                                  0.75, 0.75, 0.75,
                                  0.00124, 0, 0,
                                  .nan, 0, 0,
                                  0.5, 0.25, 0.125]
        let triangles: [UInt32] = [2, 4, 6, 0, 1, 4, 5, 0, 1]
        let processed = NFKTripoSGMeshCleanup.processed(positions: positions, triangles: triangles)
        XCTAssertEqual(processed.positions.map(\.bitPattern), ([0.5, 0.25, 0.125, small, 0, 0, 0.00124, 0, 0] as [Float]).map(\.bitPattern))
        XCTAssertEqual(processed.triangles, [1, 2, 0, 0, 1, 2])
        // Coordinates a half unit of the eighth decimal apart stay apart.
        let apart = NFKTripoSGMeshCleanup.processed(positions: [0.1, 0, 0, 0.1 + 6e-9, 0, 0, 0, 1, 0], triangles: [0, 1, 2])
        XCTAssertEqual(apart.positions.count, 9)
        let empty = NFKTripoSGMeshCleanup.processed(positions: [], triangles: [])
        XCTAssertTrue(empty.positions.isEmpty && empty.triangles.isEmpty)
    }

    func testTheExtractionRunsThroughAnMLXQuery() throws {
        try requireMLXRuntime()
        let center = MLXArray([0.1, -0.05, 0.02] as [Float]), axes = MLXArray([0.36, 0.25, 0.2] as [Float])
        for method in [NFKTripoSGExtractionMethod.dualMarchingCubes(octreeDepth: 6), .hierarchicalMarchingCubes(octreeDepth: 6)] {
            var calls = 0
            let mesh = try NFKTripoSGSurface.extract(method: method, bounds: NFKTripoSGSurface.defaultBounds, chunk: 5000) { points in
                calls += 1
                XCTAssertEqual(points.ndim, 2)
                XCTAssertLessThanOrEqual(points.dim(0), 5000)
                let offset = points - center
                let radius = sqrt((offset * offset / axes).sum(axis: 1))
                return (Float(1) - radius) * Float(30)
            }
            let positions = mesh.positions.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let triangles = mesh.indices.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
            let measured = shape(positions: positions, triangles: triangles)
            report("TripoSG \(method) through MLX: \(calls) calls, \(mesh.vertexCount) vertices, \(mesh.faceCount) faces, volume \(measured.volume)")
            XCTAssertNil(mesh.normals)
            XCTAssertTrue(measured.closed)
            XCTAssertGreaterThan(measured.volume, Self.ellipsoidVolume * 0.85)
        }
    }

    // MARK: - Parity

    private func ints(_ array: MLXArray) -> [Int32] { array.asType(.int32).reshaped([-1]).asArray(Int32.self) }

    /// Recorded points (x, y, z triples on a grid of `side` points) by linear index: the indices ascending,
    /// with each one's row in the record.
    private struct Lookup {
        let linear: [Int32]
        let rows: [Int32]

        init(_ points: [Int32], side: Int) {
            var keys = (0 ..< points.count / 3).map { i -> UInt64 in
                let index = (Int(points[3 * i]) * side + Int(points[3 * i + 1])) * side + Int(points[3 * i + 2])
                return UInt64(index) << 32 | UInt64(i)
            }
            if !zip(keys, keys.dropFirst()).allSatisfy({ $0 < $1 }) {
                keys.sort()
            }
            linear = keys.map { Int32($0 >> 32) }
            rows = keys.map { Int32(truncatingIfNeeded: $0) }
        }

        func row(of target: Int) -> Int? {
            var low = 0, high = linear.count
            while low < high {
                let middle = (low + high) / 2
                if Int(linear[middle]) < target {
                    low = middle + 1
                } else {
                    high = middle
                }
            }
            return low < linear.count && Int(linear[low]) == target ? Int(rows[low]) : nil
        }
    }

    /// The level-3 grid as the record holds it.
    private func recordedFinestLevel(_ reference: [String: MLXArray]) -> NFKTripoSGOctreeLevel {
        NFKTripoSGOctreeLevel(resolution: 504, points: NFKTripoSGPointSet(side: 505, coordinates: ints(reference["level3.points"]!)),
                              logits: reference["level3.logits"]!.asArray(Float.self))
    }

    func testTheOctreeMatchesTheRecordedLevels() throws {
        try requireMLXRuntime()
        let reference = try record("IK_PARITY_TRIPOSG")
        let first = reference["level0.logits"]!.asArray(Float.self)
        let resolutions = NFKTripoSGOctree.resolutions(octreeDepth: 9)
        let points = (1 ... 3).map { ints(reference["level\($0).points"]!) }
        let logits = (1 ... 3).map { reference["level\($0).logits"]!.asArray(Float.self) }
        let lookups = (1 ... 3).map { Lookup(points[$0 - 1], side: resolutions[$0] + 1) }
        var missing = 0
        let levels = try NFKTripoSGOctree.levels(bounds: Self.referenceBounds, resolutions: resolutions,
                                                 chunk: NFKTripoSGSurface.defaultChunk) { batch in
            (0 ..< batch.count).map { i -> Float in
                let (x, y, z) = (Int(batch.indices[3 * i]), Int(batch.indices[3 * i + 1]), Int(batch.indices[3 * i + 2]))
                guard batch.level > 0 else { return first[(x * 64 + y) * 64 + z] }
                let side = resolutions[batch.level] + 1
                guard let row = lookups[batch.level - 1].row(of: (x * side + y) * side + z) else {
                    missing += 1
                    return .nan
                }
                return logits[batch.level - 1][row]
            }
        }
        for k in 1 ... 3 {
            let ours = levels[k].points.coordinates
            report("TripoSG octree level \(k): \(ours.count / 3) points against \(points[k - 1].count / 3) recorded")
            XCTAssertEqual(ours, points[k - 1], "level \(k), in ascending order")
        }
        XCTAssertEqual(missing, 0)
        XCTAssertEqual(NFKTripoSGDualMarchingCubes.bandCubes(of: levels[3]), ints(reference["dmc_standin.cubes"]!))
    }

    func testDualMarchingCubesMatchesFlexiCubesOnTheRecordedBand() throws {
        try requireMLXRuntime()
        let reference = try record("IK_PARITY_TRIPOSG")
        let level = recordedFinestLevel(reference)
        let cubes = NFKTripoSGDualMarchingCubes.bandCubes(of: level)
        XCTAssertEqual(cubes, ints(reference["dmc_standin.cubes"]!))

        let surface = NFKTripoSGDualMarchingCubes.surface(of: level, divisor: NFKTripoSGOctree.sdfDivisor(octreeDepth: 9))
        let vertices = reference["dmc_standin.grid_verts"]!.asArray(Float.self)
        let faces = ints(reference["dmc_standin.faces"]!)
        let worst = surface.vertices.count == vertices.count ? zip(surface.vertices, vertices).map(ulps).max() ?? 0 : -1
        let sameFaces = surface.triangles.count == faces.count && zip(surface.triangles, faces).allSatisfy { Int64($0) == Int64($1) }
        report("TripoSG dual marching cubes: \(cubes.count / 3) band cubes, \(surface.vertices.count / 3) vertices against "
               + "\(vertices.count / 3), \(surface.triangles.count / 3) faces against \(faces.count / 3); max ulp \(worst), faces identical \(sameFaces)")
        XCTAssertEqual(worst, 0)
        XCTAssertTrue(sameFaces)

        let scaled = NFKTripoSGSurface.dualPositions(surface.vertices, bounds: Self.referenceBounds, octreeDepth: 9)
        XCTAssertEqual(scaled.map(\.bitPattern), reference["dmc_standin.verts"]!.asArray(Float.self).map(\.bitPattern))
        let processed = NFKTripoSGMeshCleanup.processed(positions: scaled, triangles: surface.triangles)
        let finalVertices = reference["final_standin.vertices"]!.asArray(Float.self)
        let finalFaces = ints(reference["final_standin.faces"]!)
        report("TripoSG dual marching cubes processed: \(processed.positions.count / 3) vertices against \(finalVertices.count / 3)")
        XCTAssertEqual(processed.positions.map(\.bitPattern), finalVertices.map(\.bitPattern))
        XCTAssertTrue(processed.triangles.count == finalFaces.count && zip(processed.triangles, finalFaces).allSatisfy { Int64($0) == Int64($1) })
    }

    func testHierarchicalMarchingCubesMatchesTheRecordInOrder() throws {
        try requireMLXRuntime()
        let reference = try record("IK_PARITY_TRIPOSG_MC")
        let dense = reference["grid256"]!.asArray(Float.self)
        let children = Lookup(ints(reference["expanded.points"]!), side: 512)
        let childLogits = reference["expanded.logits"]!.asType(.float32).asArray(Float.self)
        var missing = 0
        let grid = try NFKTripoSGHierarchicalGrid.make(bounds: NFKTripoSGSurface.defaultBounds, halfExtent: 1.005, octreeDepth: 9,
                                                       chunk: NFKTripoSGSurface.hierarchicalChunk) { batch in
            (0 ..< batch.count).map { i -> Float in
                let (x, y, z) = (Int(batch.indices[3 * i]), Int(batch.indices[3 * i + 1]), Int(batch.indices[3 * i + 2]))
                guard batch.level > 0 else { return dense[(x * 256 + y) * 256 + z] }
                guard let row = children.row(of: (x * 512 + y) * 512 + z) else {
                    missing += 1
                    return .nan
                }
                return childLogits[row]
            }
        }
        let recordedBand = ints(reference["band.count"]!)[0]
        report("TripoSG hierarchical band \(grid.bandCount) against \(recordedBand), children \(grid.children.count) against \(children.linear.count)")
        XCTAssertEqual(grid.bandCount, Int(recordedBand))
        XCTAssertEqual(grid.children.count, children.linear.count)
        XCTAssertEqual(missing, 0)

        let surface = grid.surface(winding: .descent)
        let vertices = reference["skimage.verts"]!.asArray(Float.self)
        let faces = ints(reference["skimage.faces"]!)
        let sameVertices = surface.vertices.map(\.bitPattern) == vertices.map(\.bitPattern)
        let sameFaces = surface.triangles.count == faces.count && zip(surface.triangles, faces).allSatisfy { Int64($0) == Int64($1) }
        report("TripoSG hierarchical marching cubes: \(surface.vertices.count / 3) vertices against \(vertices.count / 3), "
               + "\(surface.triangles.count / 3) faces against \(faces.count / 3); vertices bitwise \(sameVertices), faces identical \(sameFaces)")
        XCTAssertTrue(sameVertices)
        XCTAssertTrue(sameFaces)

        let scaled = NFKTripoSGSurface.hierarchicalPositions(surface.vertices, bounds: NFKTripoSGSurface.defaultBounds, octreeDepth: 9)
        XCTAssertEqual(scaled.map(\.bitPattern), reference["verts_scaled"]!.asArray(Float.self).map(\.bitPattern))
        // The port's mesh reverses each of the release's triangles; the cleanup reads no winding.
        var ascent = surface.triangles
        for face in 0 ..< ascent.count / 3 {
            ascent.swapAt(face * 3, face * 3 + 2)
        }
        let processed = NFKTripoSGMeshCleanup.processed(positions: scaled, triangles: ascent)
        var finalFaces = ints(reference["final.faces"]!)
        for face in 0 ..< finalFaces.count / 3 {
            finalFaces.swapAt(face * 3, face * 3 + 2)
        }
        XCTAssertEqual(processed.positions.map(\.bitPattern), reference["final.vertices"]!.asArray(Float.self).map(\.bitPattern))
        XCTAssertTrue(processed.triangles.count == finalFaces.count && zip(processed.triangles, finalFaces).allSatisfy { Int64($0) == Int64($1) })
    }
}
