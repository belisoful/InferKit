//
//  NFKMLXGroundingDINOParityTests.swift
//  InferKitMLXTests
//
//  Grounding DINO against transformers 4.45.2. The tests read a release (IK_VAL_GROUNDING_DINO_TINY,
//  IK_VAL_GROUNDING_DINO_BASE) and its oracle record (IK_PARITY_GROUNDING_DINO_TINY,
//  IK_PARITY_GROUNDING_DINO_BASE, `run_reference.py grounding_dino`), and skip without them. The seams and labels
//  run in the reference arithmetic (`NFKMLXHalfPrecision.arithmetic`), with the decoder started from the
//  reference's proposals. A seam is held to twice the reference's own float32 gap from its float64 rerun
//  (`assertWithinTripoSGFloor`), or, where the order record (IK_PARITY_GROUNDING_DINO_TINY_ORDERS,
//  IK_PARITY_GROUNDING_DINO_BASE_ORDERS, `run_reference.py grounding_dino_floor_orders`) carries the reference's
//  reruns of the seam in fixed summation orders, to the farthest rerun's gap. The same scene run under transformers
//  4.49.0 (IK_PARITY_GROUNDING_DINO_TINY_TRANSFORMERS449, IK_PARITY_GROUNDING_DINO_BASE_TRANSFORMERS449, the version
//  MIDI-3D's requirements pin, whose text tower attends through scaled_dot_product_attention) joins the reruns at
//  each seam it computes differently. One rerun sums as MLX does, and the port matches it exactly at every recorded
//  seam. The fast arithmetic is held to the seams recorded beyond the
//  widest rerun, and across the seams to the reference's own mean distance from float64. The preparation and the
//  pipeline's detections are held to the record exactly.
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXGroundingDINOParityTests: XCTestCase {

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

    /// The labels the oracle runs, in its order.
    private static let labels = ["chair", "dog", "potted plant", "table"]

    private static let seams = ["backbone.stage2", "backbone.stage3", "backbone.stage4", "proj.level0", "proj.level1",
                                "proj.level2", "proj.level3", "text.bert", "text.projected", "encoder.layer0.vision",
                                "encoder.layer0.text", "encoder.layer5.vision", "encoder.layer5.text", "two_stage.logits"]
        + (0 ..< 6).flatMap { ["decoder.reference\($0)", "decoder.position\($0)", "decoder.layer\($0)", "decoder.delta\($0)"] }

    private struct Fixture {
        let model: NFKMLXGroundingDINO
        let record: [String: MLXArray]
        let floors: [String: MLXArray]
        let orders: [String: MLXArray]?
    }

    private func envPath(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key)")
        }
        return URL(fileURLWithPath: path)
    }

    private func fixture(_ variant: NFKMLXGroundingDINOVariant) throws -> Fixture {
        let suffix = variant == .tiny ? "TINY" : "BASE"
        let record = try MLX.loadArrays(url: try envPath("IK_PARITY_GROUNDING_DINO_\(suffix)"))
        let model = try NFKMLXGroundingDINO.load(directoryURL: try envPath("IK_VAL_GROUNDING_DINO_\(suffix)"))
        XCTAssertEqual(model.net.configuration, NFKMLXGroundingDINO.configuration(variant))
        let floors = Dictionary(uniqueKeysWithValues: record.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("f64.") ? (String(key.dropFirst(4)), value) : nil
        })
        let ordersPath = NFKMLXValidationConfig.environment["IK_PARITY_GROUNDING_DINO_\(suffix)_ORDERS"]
            .flatMap { FileManager.default.fileExists(atPath: $0) ? $0 : nil }
        let orders = try ordersPath.map { try MLX.loadArrays(url: URL(fileURLWithPath: $0)) }
        let rerun = try transformers449(suffix, record: record, floors: floors)
        let reruns = rerun.isEmpty ? orders : (orders ?? [:]).merging(rerun) { recorded, _ in recorded }
        return Fixture(model: model, record: record, floors: floors, orders: reruns)
    }

    /// The scene run under transformers 4.49.0 as summation-order reruns of the record's floored seams that it
    /// computes differently, or none where it is not set. Its inputs and detections must equal the record's, and its
    /// decoder starts from the record's top-k, so its seams answer the same prompts from the same proposals.
    private func transformers449(_ suffix: String, record: [String: MLXArray],
                                 floors: [String: MLXArray]) throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_GROUNDING_DINO_\(suffix)_TRANSFORMERS449"],
              FileManager.default.fileExists(atPath: path) else {
            return [:]
        }
        let rerun = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        let identical = ["pixel_values", "pipeline.labels", "pipeline.boxes"]
            + Self.labels.indices.flatMap { ["label\($0).input_ids", "label\($0).two_stage.topk"] }
        for name in identical {
            let (ours, theirs) = (try array(record, name), try array(rerun, name))
            XCTAssertEqual(ours.shape, theirs.shape, "\(name) under transformers 4.49.0")
            if ours.shape == theirs.shape {
                XCTAssertTrue(MLX.arrayEqual(ours, theirs).item(Bool.self), "\(name) under transformers 4.49.0")
            }
        }
        // A seam the rerun computes bit for bit as the record does holds no second summation order.
        return Dictionary(uniqueKeysWithValues: rerun.compactMap { key, value -> (String, MLXArray)? in
            guard floors[key] != nil, let recorded = record[key], recorded.shape != value.shape
                    || !MLX.arrayEqual(recorded, value).item(Bool.self) else {
                return nil
            }
            return ("\(key).order.transformers-4.49", value)
        })
    }

    private func array(_ record: [String: MLXArray], _ name: String) throws -> MLXArray {
        try NFKMLXTripoSGFloors.value(record, name)
    }

    private func rgb(_ record: [String: MLXArray]) throws -> (bytes: [UInt8], width: Int, height: Int) {
        let image = try array(record, "rgb")
        return (image.asType(.uint8).reshaped([-1]).asArray(UInt8.self), image.dim(1), image.dim(0))
    }

    // MARK: Preparation

    private func checkPreparation(_ variant: NFKMLXGroundingDINOVariant) throws {
        let fixture = try fixture(variant)
        let image = try rgb(fixture.record)
        let ours = NFKMLXGroundingDINOImageProcessing.pixels(rgb: image.bytes, width: image.width, height: image.height)
        let recorded = try array(fixture.record, "pixel_values")
        XCTAssertEqual(ours.shape, recorded.shape)
        XCTAssertEqual(ours.asArray(Float.self), recorded.asArray(Float.self), "pixels")
        for (index, label) in Self.labels.enumerated() {
            let ids = try array(fixture.record, "label\(index).input_ids").asType(.int32).asArray(Int32.self)
            XCTAssertEqual(fixture.model.text(label).ids.asArray(Int32.self), ids, label)
        }
    }

    func testTheTinyPreparationMatchesTheRecord() throws { try checkPreparation(.tiny) }

    func testTheBasePreparationMatchesTheRecord() throws { try checkPreparation(.base) }

    // MARK: Seams

    private func checkSeams(_ variant: NFKMLXGroundingDINOVariant, ranks: NFKMLXTripoSGRanks? = nil) throws {
        let fixture = try fixture(variant)
        let (record, floors) = (fixture.record, fixture.floors)
        var observed = [String: MLXArray]()
        let observe: (String, MLXArray) -> Void = { name, value in
            if Self.seams.contains(name) || name == "two_stage.coordinates" {
                eval(value)
                observed[name] = value
            }
        }
        let net = fixture.model.net
        let image = net.imageFeatures(try array(record, "pixel_values"), observe: observe)
        let ranking = try array(record, "label0.two_stage.topk").asType(.int32)
        let output = net.detect(image, text: fixture.model.text(Self.labels[0]), ranking: ranking, observe: observe)

        for name in Self.seams {
            let recorded = try array(record, name)
            guard let ours = observed[name] else {
                XCTFail("the port reported no \(name)")
                continue
            }
            XCTAssertEqual(ours.size, recorded.size, name)
            try assertWithinTripoSGFloor(name, ours.reshaped(recorded.shape), floors, record, orders: fixture.orders,
                                         ranks: ranks)
        }

        try assertWithinTripoSGFloor("label0.logits", output.logits, floors, record, orders: fixture.orders, ranks: ranks)
        try assertWithinTripoSGFloor("label0.boxes", output.boxes, floors, record, orders: fixture.orders, ranks: ranks)
        guard ranks == nil else {
            return
        }

        let coordinates = try array(record, "two_stage.coordinates")
        let valid = coordinates.asArray(Float.self).enumerated().filter(\.element.isFinite).map { Int32($0.offset) }
        let ours = try XCTUnwrap(observed["two_stage.coordinates"]).reshaped([-1])
        XCTAssertEqual(ours.asArray(Float.self).filter(\.isFinite).count, valid.count, "valid proposals")
        let picked = MLXArray(valid)
        assertWithinTripoSGFloor("two_stage.coordinates", ours[picked],
                                 recorded: coordinates.reshaped([-1])[picked],
                                 exact: try NFKMLXTripoSGFloors.exact(floors, "two_stage.coordinates")
                                     .enumerated().filter { $0.element.isFinite }.map(\.element))

        let own = argSort(-output.encoderLogits.max(axis: -1))[0 ..< net.configuration.queries].asType(.int32)
            .asArray(Int32.self)
        let recordedRanking = ranking.asArray(Int32.self)
        let samePlace = zip(own, recordedRanking).filter { $0 == $1 }.count
        let shared = Set(own).intersection(recordedRanking).count
        NFKMLXTripoSGFloors.report("Grounding DINO top-k: \(samePlace) of \(own.count) in the reference's place, "
                                   + "\(shared) shared")
    }

    func testTheTinySeamsAreWithinTheFloor() throws { try inTheReferenceArithmetic { try checkSeams(.tiny) } }

    func testTheBaseSeamsAreWithinTheFloor() throws { try inTheReferenceArithmetic { try checkSeams(.base) } }

    // MARK: Labels

    private func checkLabels(_ variant: NFKMLXGroundingDINOVariant, ranks: NFKMLXTripoSGRanks? = nil) throws {
        let fixture = try fixture(variant)
        let net = fixture.model.net
        let image = net.imageFeatures(try array(fixture.record, "pixel_values"))
        for (index, label) in Self.labels.enumerated() {
            let ranking = try array(fixture.record, "label\(index).two_stage.topk").asType(.int32)
            var decoding = [String: MLXArray]()
            let output = net.detect(image, text: fixture.model.text(label), ranking: ranking) { name, value in
                if name.hasPrefix("decoder.") {
                    eval(value)
                    decoding[name] = value
                }
            }
            for layer in 0 ..< 6 {
                for seam in ["decoder.reference\(layer)", "decoder.position\(layer)", "decoder.layer\(layer)", "decoder.delta\(layer)"] {
                    let name = "label\(index).\(seam)"
                    let recorded = try array(fixture.record, name)
                    let ours = try XCTUnwrap(decoding[seam], "the port reported no \(seam)").reshaped(recorded.shape)
                    try assertWithinTripoSGFloor(name, ours, fixture.floors, fixture.record, orders: fixture.orders,
                                                 ranks: ranks)
                }
            }
            try assertWithinTripoSGFloor("label\(index).logits", output.logits, fixture.floors, fixture.record,
                                         orders: fixture.orders, ranks: ranks)
            try assertWithinTripoSGFloor("label\(index).boxes", output.boxes, fixture.floors, fixture.record,
                                         orders: fixture.orders, ranks: ranks)
            MLX.Memory.clearCache()
        }
    }

    func testTheTinyLabelsAreWithinTheFloor() throws { try inTheReferenceArithmetic { try checkLabels(.tiny) } }

    func testTheBaseLabelsAreWithinTheFloor() throws { try inTheReferenceArithmetic { try checkLabels(.base) } }

    private func inTheReferenceArithmetic(_ body: () throws -> Void) rethrows {
        NFKMLXHalfPrecision.arithmetic = .reference
        defer { NFKMLXHalfPrecision.arithmetic = .fast }
        try body()
    }

    // MARK: Fast arithmetic

    // The seams and labels in the fast arithmetic (the default), each seam's distance from float64 reported as a
    // multiple of the reference's widest summation-order rerun. No more than `recorded` of them sit beyond it, the
    // farthest is no farther than `farthest` times it, and their mean is no larger than the reference's own run's.
    // Which seam is farthest follows the rounding, so it is reported and not held.
    private func measureFastArithmetic(_ variant: NFKMLXGroundingDINOVariant, beyond recorded: Int,
                                       farthest: Double) throws {
        let ranks = NFKMLXTripoSGRanks()
        try checkSeams(variant, ranks: ranks)
        try checkLabels(variant, ranks: ranks)
        let shares = ranks.widestShares.sorted { $0.share > $1.share }
        let name = variant == .tiny ? "tiny" : "base"
        guard let widest = shares.first else {
            throw XCTSkip("set IK_PARITY_GROUNDING_DINO_\(name.uppercased())_ORDERS to hold the fast arithmetic to the reruns")
        }
        let beyond = shares.filter { $0.share > 1 }.count
        let mean = shares.map(\.share).reduce(0, +) / Double(shares.count)
        let reference = shares.map(\.reference).reduce(0, +) / Double(shares.count)
        NFKMLXTripoSGFloors.report("Grounding DINO fast arithmetic \(name): \(shares.count) seams, \(beyond) beyond the "
                                   + "widest rerun; mean \(mean), the reference's own \(reference); farthest "
                                   + shares.prefix(5).map { "\($0.name) \($0.share)" }.joined(separator: ", "))
        XCTAssertEqual(shares.count, 140, "\(name): seams held to the reruns")
        XCTAssertLessThanOrEqual(beyond, recorded, "\(name): seams beyond the widest rerun")
        XCTAssertLessThanOrEqual(widest.share, farthest, "\(name): \(widest.name)")
        XCTAssertLessThanOrEqual(mean, reference, "\(name): the mean distance from float64")
    }

    func testTheTinyFastArithmeticIsMeasured() throws { try measureFastArithmetic(.tiny, beyond: 7, farthest: 1.94) }

    // `checkSeams` and `checkLabels` both reach label 0, so its decoder seams, logits, and boxes are counted twice.
    func testTheBaseFastArithmeticIsMeasured() throws { try measureFastArithmetic(.base, beyond: 6, farthest: 1.16) }

    // MARK: MLX-order rerun

    // Every recorded seam of the port in the reference arithmetic against the reference's `mlx` summation-order
    // rerun (`<seam>.order.mlx` in the order record), in forward order: the elements that differ, the largest
    // difference, and the port's and the rerun's distances from float64 as multiples of the reference's own where the
    // parity record holds the seam. The rerun sums and rounds each operation as the port does, so every seam matches
    // it exactly.
    func testTheTinySeamsFollowTheMLXRerun() throws { try followMLXRerun(.tiny) }

    func testTheBaseSeamsFollowTheMLXRerun() throws { try followMLXRerun(.base) }

    private func followMLXRerun(_ variant: NFKMLXGroundingDINOVariant) throws {
        let fixture = try fixture(variant)
        guard let orders = fixture.orders, orders.keys.contains(where: { $0.hasSuffix(".order.mlx") }) else {
            throw XCTSkip("the order record (IK_PARITY_GROUNDING_DINO_\(variant == .tiny ? "TINY" : "BASE")_ORDERS) is not set")
        }
        let net = fixture.model.net
        var observed = [(String, MLXArray)]()
        func keep(_ names: [String], _ value: MLXArray) {
            for name in names where orders[name + ".order.mlx"] != nil {
                eval(value)
                observed.append((name, value))
            }
        }
        try inTheReferenceArithmetic {
            let image = net.imageFeatures(try array(fixture.record, "pixel_values")) { name, value in
                keep([name], value)
            }
            for (index, label) in Self.labels.enumerated() {
                let ranking = try array(fixture.record, "label\(index).two_stage.topk").asType(.int32)
                let output = net.detect(image, text: fixture.model.text(label), ranking: ranking) { name, value in
                    var names = ["label\(index).\(name)"]
                    if index == 0 {
                        names.insert(name, at: 0)
                    }
                    keep(names, value)
                }
                keep(["label\(index).logits"], output.logits)
                keep(["label\(index).boxes"], output.boxes)
            }
        }
        for (name, ours) in observed {
            let rerun = try array(orders, name + ".order.mlx")
            let port = NFKMLXTripoSGFloors.doubles(ours.reshaped(rerun.shape))
            let replay = NFKMLXTripoSGFloors.doubles(rerun)
            let differing = zip(port, replay).filter { $0 != $1 }.count
            let largest = zip(port, replay).map { abs($0 - $1) }.max() ?? 0
            var line = "Grounding DINO mlx rerun \(name): \(differing) of \(port.count) differ, largest \(largest)"
            if let recorded = fixture.record[name], let exact = try? NFKMLXTripoSGFloors.exact(fixture.floors, name) {
                let floor = NFKMLXTripoSGFloors.separation(NFKMLXTripoSGFloors.doubles(recorded), exact)
                let portDistance = NFKMLXTripoSGFloors.separation(port, exact) / floor
                let replayDistance = NFKMLXTripoSGFloors.separation(replay, exact) / floor
                line += "; port \(portDistance), rerun \(replayDistance) of the floor"
            }
            NFKMLXTripoSGFloors.report(line)
            XCTAssertEqual(differing, 0, "\(name): the port departs from the mlx rerun")
        }
        XCTAssertFalse(observed.isEmpty, "the order record holds no seam the port reports")
    }

    // MARK: Detections

    private func checkDetections(_ variant: NFKMLXGroundingDINOVariant) throws {
        let fixture = try fixture(variant)
        let image = try rgb(fixture.record)
        let pixels = NFKMLXGroundingDINOImageProcessing.pixels(rgb: image.bytes, width: image.width, height: image.height)
        let found = fixture.model.detect(pixels: pixels, phrases: Self.labels, threshold: 0.3)
        let scores = try array(fixture.record, "pipeline.scores").asArray(Float.self)
        let labels = try array(fixture.record, "pipeline.labels").asType(.int32).asArray(Int32.self)
        let boxes = try array(fixture.record, "pipeline.boxes").asType(.int32).asArray(Int32.self)
        let size = [Float(image.width), Float(image.height), Float(image.width), Float(image.height)]
        let ours = found.map { entry in (0 ..< 4).map { Int32(entry.found.corners[$0] * size[$0]) } }
        NFKMLXTripoSGFloors.report("Grounding DINO detections: port "
                                   + found.map { "\(Self.labels[$0.phrase]) \($0.found.score)" }.joined(separator: ", ")
                                   + "; reference " + zip(labels, scores).map { "\(Self.labels[Int($0)]) \($1)" }
                                       .joined(separator: ", "))
        XCTAssertEqual(found.map { Int32($0.phrase) }, labels, "labels in score order")
        XCTAssertEqual(ours.flatMap { $0 }, boxes, "pixel boxes")
        let largest = zip(found.map(\.found.score), scores).map { abs($0 - $1) }.max() ?? 0
        NFKMLXTripoSGFloors.report("Grounding DINO detection scores: largest difference \(largest)")
    }

    func testTheTinyDetectionsMatchThePipeline() throws { try checkDetections(.tiny) }

    func testTheBaseDetectionsMatchThePipeline() throws { try checkDetections(.base) }
}
