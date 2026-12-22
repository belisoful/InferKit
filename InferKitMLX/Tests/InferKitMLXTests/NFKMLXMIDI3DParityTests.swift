//
//  NFKMLXMIDI3DParityTests.swift
//  InferKitMLXTests
//
//  MIDI-3D against its reference. The tests read the release (IK_VAL_MIDI3D), the oracle record
//  (IK_PARITY_MIDI3D, `run_reference.py midi3d`), and the floor records (IK_PARITY_MIDI3D_FLOOR,
//  IK_PARITY_MIDI3D_FLOOR_DIT, IK_PARITY_MIDI3D_FLOOR_SAMPLING, `run_reference.py midi3d_floor` and its
//  parts), and skip without them. A seam is held to twice the reference's own float32 gap from the float64
//  result (`assertWithinTripoSGFloor`). Where the order record (IK_PARITY_MIDI3D_FLOOR_ORDERS,
//  `run_reference.py midi3d_floor_orders`) carries the reference's reruns of an image-encoder seam in the fixed
//  summation orders, that seam is held instead to the farthest rerun's gap. The image encoders also run in the
//  reference arithmetic (`NFKMLXHalfPrecision.arithmetic`), where DINOv2's layer norms and attention take torch's
//  float32 kernels. The preparation and the extraction, which run on the CPU in float32, are held to the
//  record's bytes.
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXMIDI3DParityTests: XCTestCase {

    override func setUpWithError() throws {
        try super.setUpWithError()
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private enum Seam {
        static let layers = [0, 11, 23]
        static let transformerSeams = ["temb", "proj_in", "block0", "block8", "block9", "block10", "block11.skip", "block11",
                                       "block12", "block20", "norm_out"]
        static func call(_ index: Int, _ name: String) -> String { "call\(index).\(name)" }
    }

    private static let side = (1 << NFKMIDI3DSurface.defaultOctreeDepth) + 1

    private func envPath(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key)")
        }
        return URL(fileURLWithPath: path)
    }

    private func record(_ key: String) throws -> [String: MLXArray] {
        try MLX.loadArrays(url: try envPath(key))
    }

    /// The record a key names, or nil where the key or its file is missing.
    private func optionalRecord(_ key: String) throws -> [String: MLXArray]? {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            return nil
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func array(_ record: [String: MLXArray], _ name: String) throws -> MLXArray {
        try NFKMLXTripoSGFloors.value(record, name)
    }

    private func bytes(_ a: MLXArray) -> [UInt8] {
        a.asType(.uint8).reshaped([-1]).asArray(UInt8.self)
    }

    private func floats(_ a: MLXArray) -> [Float] {
        a.asType(.float32).reshaped([-1]).asArray(Float.self)
    }

    private func ints(_ a: MLXArray) -> [Int64] {
        a.asType(.int64).reshaped([-1]).asArray(Int64.self)
    }

    private func objects(_ reference: [String: MLXArray]) throws -> Int {
        Int(try array(reference, "objects").reshaped([-1])[0].item(Int32.self))
    }

    /// The calls the record holds, in order.
    private func recordedCalls(_ reference: [String: MLXArray]) -> [Int] {
        reference.keys.compactMap { key -> Int? in
            guard key.hasPrefix("call"), key.hasSuffix(".x") else { return nil }
            return Int(key.dropFirst(4).dropLast(2))
        }.sorted()
    }

    private func pipeline() throws -> NFKMLXMIDI3DPipeline {
        try NFKMLXMIDI3DPipeline(directoryURL: try envPath("IK_VAL_MIDI3D"), options: NFKMLXTripoSGLoadOptions(residency: .staged))
    }

    private func steps(_ reference: [String: MLXArray]) throws -> NFKMLXTripoSGSampling {
        var sampling = try NFKMLXMIDI3DRelease(directoryURL: try envPath("IK_VAL_MIDI3D")).sampling
        sampling.steps = Int(try array(reference, "steps").reshaped([-1])[0].item(Int32.self))
        return sampling
    }

    /// The conditional half of the conditions call 0 read.
    private func condition(_ reference: [String: MLXArray]) throws -> NFKMLXMIDI3DCondition {
        let count = try objects(reference)
        return NFKMLXMIDI3DCondition(embedding: try array(reference, "cond")[count...], tokens: try array(reference, "cond2")[count...])
    }

    // MARK: - Preparation

    func testThePreparationMatchesTheRecord() throws {
        let reference = try record("IK_PARITY_MIDI3D")
        let rgb = bytes(try array(reference, "input.rgb")), labels = bytes(try array(reference, "input.labels"))
        let (height, width) = (try array(reference, "input.labels").dim(0), try array(reference, "input.labels").dim(1))
        let prepared = NFKMIDI3DPreparation.objects(rgb: rgb, labels: labels, width: width, height: height)
        XCTAssertEqual(prepared.count, try objects(reference))
        var clip = [MLXArray](), dino = [MLXArray]()
        for (index, object) in prepared.enumerated() {
            XCTAssertEqual(object.rgb, bytes(try array(reference, "prep.object\(index).rgb")), "object \(index)'s image")
            XCTAssertEqual(object.mask, bytes(try array(reference, "prep.object\(index).mask")), "object \(index)'s mask")
            clip.append(NFKMIDI3DPreparation.clipPixels(object, width: width, height: height))
            dino.append(NFKMIDI3DPreparation.dinoPixels(object, scene: rgb, width: width, height: height))
        }
        let clipPixels = try array(reference, "clip.pixel_values").transposed(0, 2, 3, 1)
        let dinoPixels = try array(reference, "dino.pixel_values").transposed(0, 2, 3, 1)
        XCTAssertEqual(floats(stacked(clip)).map(\.bitPattern), floats(clipPixels).map(\.bitPattern), "CLIP's pixels")
        XCTAssertEqual(floats(stacked(dino)).map(\.bitPattern), floats(dinoPixels).map(\.bitPattern), "DINOv2's pixels")
    }

    // MARK: - Networks

    func testTheScheduleMatchesTheRecord() throws {
        let reference = try record("IK_PARITY_MIDI3D")
        let sampling = try steps(reference)
        XCTAssertEqual(MLXArray(sampling.timesteps).asArray(Float.self), floats(try array(reference, "timesteps")))
        XCTAssertEqual(MLXArray(sampling.sigmas).asArray(Float.self), floats(try array(reference, "sigmas")))
    }

    func testTheImageEncodersMatchTheRecord() throws {
        try checkImageEncoders()
    }

    func testTheImageEncodersMatchTheRecordInTheReferenceArithmetic() throws {
        NFKMLXHalfPrecision.arithmetic = .reference
        defer { NFKMLXHalfPrecision.arithmetic = .fast }
        try checkImageEncoders()
    }

    private func checkImageEncoders() throws {
        let reference = try record("IK_PARITY_MIDI3D")
        let floors = try record("IK_PARITY_MIDI3D_FLOOR")
        let orders = try optionalRecord("IK_PARITY_MIDI3D_FLOOR_ORDERS")
        let pipeline = try pipeline()
        try pipeline.staging.use(pipeline.imageEncoder) { encoder in
            var seams = [String: MLXArray]()
            let out = encoder.forward(try array(reference, "clip.pixel_values").transposed(0, 2, 3, 1)) { name, value in
                seams[name] = value
            }
            try assertWithinTripoSGFloor("clip.embeddings", seams["embeddings"]!, floors, reference, orders: orders)
            for layer in Seam.layers {
                try assertWithinTripoSGFloor("clip.layer\(layer)", seams["layer\(layer)"]!, floors, reference, orders: orders)
            }
            try assertWithinTripoSGFloor("clip.out", out, floors, reference, orders: orders)
        }
        try pipeline.staging.use(pipeline.dinov2) { model in
            let (output, trace) = model.forward(try array(reference, "dino.pixel_values").transposed(0, 2, 3, 1),
                                                tracing: Set(Seam.layers))
            try assertWithinTripoSGFloor("dino.pos", trace.positions!, floors, reference)
            try assertWithinTripoSGFloor("dino.embeddings", trace.embeddings!, floors, reference, orders: orders)
            for layer in Seam.layers {
                try assertWithinTripoSGFloor("dino.layer\(layer)", trace.layers[layer]!, floors, reference, orders: orders)
            }
            try assertWithinTripoSGFloor("dino.out", output, floors, reference, orders: orders)
        }
    }

    func testTheTransformersRecordedCallsMatchTheRecord() throws {
        let reference = try record("IK_PARITY_MIDI3D")
        let floors = try record("IK_PARITY_MIDI3D_FLOOR_DIT")
        let pipeline = try pipeline()
        let conditions = NFKTripoSGConditions(first: try array(reference, "cond"), second: try array(reference, "cond2"),
                                              instanceGroups: NFKMLXTripoSGInstanceGroup.scenes(objects: try objects(reference), copies: 2))
        try pipeline.staging.use(pipeline.transformer) { net in
            for call in recordedCalls(reference) {
                var seams = [String: MLXArray]()
                let out = net.forward(try array(reference, Seam.call(call, "x")), timestep: try array(reference, Seam.call(call, "t")),
                                      conditions: conditions, observe: call == 0 ? { name, value in seams[name] = value } : nil)
                try assertWithinTripoSGFloor(Seam.call(call, "out"), out, floors, reference)
                for name in call == 0 ? Seam.transformerSeams : [] where floors[Seam.call(0, name)] != nil {
                    guard let ours = seams[name] else {
                        return XCTFail("the transformer reported no \(name)")
                    }
                    try assertWithinTripoSGFloor(Seam.call(0, name), ours, floors, reference)
                }
            }
        }
    }

    func testTheSamplerMatchesTheRecord() throws {
        let reference = try record("IK_PARITY_MIDI3D")
        let floors = try record("IK_PARITY_MIDI3D_FLOOR_SAMPLING")
        let pipeline = try pipeline()
        let noise = try array(reference, "noise")
        let exactSteps = try NFKMLXTripoSGFloors.exact(floors, "latents_final.steps")
        let sigmas = floats(try array(reference, "sigmas")).map(Double.init)
        let count = noise.size
        func after(_ step: Int) -> [Double] {
            step < 0 ? NFKMLXTripoSGFloors.doubles(noise) : Array(exactSteps[(step * count) ..< ((step + 1) * count)])
        }
        var seams = [String: MLXArray]()
        let calls = Set(recordedCalls(reference))
        let latents = try pipeline.sample(noise: noise, condition: try condition(reference), sampling: try steps(reference),
                                          observe: { step, name, value in
                                              if calls.contains(step) { seams[Seam.call(step, name)] = value }
                                          }, observeTransformer: nil)
        for call in calls.sorted() {
            let (before, later) = (after(call - 1), after(call))
            let size = sigmas[call] - sigmas[call + 1]
            let velocity = zip(later, before).map { ($0 - $1) / size }
            for (name, exact) in [("guided", velocity), ("latents_after", later)] {
                guard let ours = seams[Seam.call(call, name)] else {
                    return XCTFail("the sampler reported no \(Seam.call(call, name))")
                }
                assertWithinTripoSGFloor(Seam.call(call, name), ours, recorded: try array(reference, Seam.call(call, name)), exact: exact)
            }
        }
        try assertWithinTripoSGFloor("latents_final", latents, floors, reference)
    }

    func testTheDecoderMatchesTheRecord() throws {
        let reference = try record("IK_PARITY_MIDI3D")
        let floors = try record("IK_PARITY_MIDI3D_FLOOR")
        let pipeline = try pipeline()
        let latents = try array(reference, "latents_final")[0 ..< 1]
        let points = try array(reference, "obj0.probe.points").reshaped([1, -1, 3])
        try pipeline.staging.use(pipeline.autoencoder) { vae in
            let (projected, features) = vae.decoderFeatures(latents)
            try assertWithinTripoSGFloor("obj0.post_quant", projected, floors, reference)
            try assertWithinTripoSGFloor("obj0.kv", features, floors, reference)
            let logits = vae.logits(points, cache: vae.cache(latents))
            try assertWithinTripoSGFloor("obj0.probe.logits", logits.reshaped([-1, 1]), floors, reference)
        }
    }

    // MARK: - Extraction

    /// Object 0's extraction from the record's grids: the box its first read spans, the box mean of its second,
    /// and marching cubes and trimesh's processing of the recorded mean.
    func testTheExtractionMatchesTheRecord() throws {
        let reference = try record("IK_PARITY_MIDI3D")
        let side = Self.side
        let coarse = floats(try array(reference, "obj0.coarse"))
        let box = try XCTUnwrap(NFKMIDI3DSurface.occupiedBox(field: coarse, axes: NFKMIDI3DSurface.firstBox.axes(count: side)))
        let low = floats(try array(reference, "decode.bbox_min")[0]), high = floats(try array(reference, "decode.bbox_max")[0])
        XCTAssertEqual((0 ..< 3).map { Float(box.low[$0]).bitPattern }, low.map(\.bitPattern), "the box's low corner")
        XCTAssertEqual((0 ..< 3).map { Float(box.high[$0]).bitPattern }, high.map(\.bitPattern), "the box's high corner")

        let fine = floats(try array(reference, "obj0.fine"))
        let recorded = try array(reference, "obj0.smoothed")
        let exact = Self.boxMean(fine, side: side)
        assertWithinTripoSGFloor("obj0.smoothed", MLXArray(NFKMIDI3DSurface.smoothed(fine, side: side)), recorded: recorded, exact: exact)

        let smoothed = floats(recorded)
        let raw = NFKHi3DGenMarchingCubes.surface(resolution: side - 1, winding: .descent) { x, values in
            for y in 0 ..< side {
                for z in 0 ..< side {
                    values[y * side + z] = smoothed[(x * side + y) * side + z]
                }
            }
        }
        let mcFaces = ints(try array(reference, "mesh0.mc_faces"))
        FileHandle.standardError.write(Data(("MIDI-3D marching cubes: \(raw.vertices.count / 3) vertices against "
                                             + "\(try array(reference, "mesh0.mc_vertices").dim(0))\n").utf8))
        XCTAssertEqual(raw.vertices.map(\.bitPattern), floats(try array(reference, "mesh0.mc_vertices")).map(\.bitPattern))
        XCTAssertTrue(raw.triangles.count == mcFaces.count && zip(raw.triangles, mcFaces).allSatisfy { Int64($0) == $1 })

        let fineBox = NFKMIDI3DSurface.Box(low: SIMD3<Double>(low.map(Double.init)), high: SIMD3<Double>(high.map(Double.init)), isFloat: true)
        let surface = NFKMIDI3DSurface.surface(smoothed: smoothed, side: side, box: fineBox)
        let faces = ints(try array(reference, "mesh0.faces"))
        XCTAssertEqual(surface.positions.map(\.bitPattern), floats(try array(reference, "mesh0.vertices")).map(\.bitPattern))
        XCTAssertTrue(surface.triangles.count == faces.count && zip(surface.triangles, faces).allSatisfy { Int64($0) == $1 })
    }

    /// The 3 × 3 × 3 mean of an x-major cube in double, zero beyond its faces.
    private static func boxMean(_ field: [Float], side: Int) -> [Double] {
        var out = [Double](repeating: 0, count: field.count)
        for x in 0 ..< side {
            for y in 0 ..< side {
                for z in 0 ..< side {
                    var sum = 0.0
                    for px in max(x - 1, 0) ... min(x + 1, side - 1) {
                        for py in max(y - 1, 0) ... min(y + 1, side - 1) {
                            for pz in max(z - 1, 0) ... min(z + 1, side - 1) {
                                sum += Double(field[(px * side + py) * side + pz])
                            }
                        }
                    }
                    out[(x * side + y) * side + z] = sum / 27
                }
            }
        }
        return out
    }

    /// Every object's mesh from the recorded latents. The decoder's float32 rounding moves the surface by less
    /// than a grid step, so the figures are reported beside the record's and the count is held.
    func testEachObjectsMeshFollowsTheRecordedLatents() throws {
        let reference = try record("IK_PARITY_MIDI3D")
        let pipeline = try pipeline()
        let meshes = try pipeline.meshes(latents: try array(reference, "latents_final"))
        XCTAssertEqual(meshes.count, try objects(reference))
        for (index, mesh) in meshes.enumerated() {
            let recorded = try array(reference, "mesh\(index).vertices").dim(0)
            FileHandle.standardError.write(Data(("MIDI-3D object \(index): \(mesh.vertexCount) vertices against \(recorded), "
                                                 + "\(mesh.faceCount) faces against \(try array(reference, "mesh\(index).faces").dim(0))\n").utf8))
            XCTAssertGreaterThan(mesh.vertexCount, 0)
        }
    }
}
