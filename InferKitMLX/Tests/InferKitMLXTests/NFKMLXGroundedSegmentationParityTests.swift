//
//  NFKMLXGroundedSegmentationParityTests.swift
//  InferKitMLXTests
//
//  MIDI-3D's grounded segmentation against its reference (IK_PARITY_GROUNDED_SAM, `run_reference.py grounded_sam`),
//  with the detector (IK_VAL_GROUNDING_DINO_TINY) and the segmenter (IK_VAL_SAM_VIT_BASE_HF). The segmenter's input
//  is held to the processor's bytes. Its seams are held to twice the reference's own float32 gap from the float64
//  result, or, with the same scene run under transformers 4.49.0 (IK_PARITY_GROUNDED_SAM_TRANSFORMERS449, the version
//  MIDI-3D's requirements pin, whose Grounding DINO text tower attends through scaled_dot_product_attention), to
//  the farther of the two runs where that run computes the seam differently. SAM attends eagerly under both
//  versions, so its seams keep the twice-the-gap bar. The CPU stages after it (the resize, the threshold, the
//  polygon refinement, and the label map) are held to the record's bytes from the record's own logits. End to
//  end, the detections are held to the pipeline's.
//

import XCTest
import MLX
@testable import InferKitMLX

final class NFKMLXGroundedSegmentationParityTests: XCTestCase {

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

    private func envPath(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key)")
        }
        return URL(fileURLWithPath: path)
    }

    private func record() throws -> [String: MLXArray] {
        try MLX.loadArrays(url: try envPath("IK_PARITY_GROUNDED_SAM"))
    }

    /// The scene run under transformers 4.49.0 as summation-order reruns of the record's seams that it computes
    /// differently, or nil where it is not set. Its detections must equal the record's, so its seams answer the same prompts.
    private func transformers449(_ record: [String: MLXArray]) throws -> [String: MLXArray]? {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_GROUNDED_SAM_TRANSFORMERS449"],
              FileManager.default.fileExists(atPath: path) else {
            return nil
        }
        let rerun = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        for name in ["det.boxes", "det.labels", "sam.input_boxes", "sam.pixel_values"] {
            let (ours, theirs) = (try array(record, name), try array(rerun, name))
            XCTAssertEqual(ours.shape, theirs.shape, "\(name) under transformers 4.49.0")
            if ours.shape == theirs.shape {
                XCTAssertTrue(MLX.arrayEqual(ours, theirs).item(Bool.self), "\(name) under transformers 4.49.0")
            }
        }
        // A seam the rerun computes bit for bit as the record does holds no second summation order, so it keeps
        // the floor's default bar.
        return Dictionary(uniqueKeysWithValues: rerun.compactMap { key, value -> (String, MLXArray)? in
            guard !key.hasPrefix("f64."), let recorded = record[key], recorded.shape != value.shape
                    || !MLX.arrayEqual(recorded, value).item(Bool.self) else {
                return nil
            }
            return ("\(key).order.transformers-4.49", value)
        })
    }

    private func floors(_ record: [String: MLXArray]) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("f64.") ? (String(key.dropFirst(4)), value) : nil
        })
    }

    private func array(_ record: [String: MLXArray], _ name: String) throws -> MLXArray {
        try NFKMLXTripoSGFloors.value(record, name)
    }

    private func bytes(_ a: MLXArray) -> [UInt8] {
        a.asType(.uint8).reshaped([-1]).asArray(UInt8.self)
    }

    private func ints(_ a: MLXArray) -> [Int] {
        a.asType(.int32).reshaped([-1]).asArray(Int32.self).map(Int.init)
    }

    private func floats(_ a: MLXArray) -> [Float] {
        a.asType(.float32).reshaped([-1]).asArray(Float.self)
    }

    private func rgb(_ record: [String: MLXArray]) throws -> (bytes: [UInt8], width: Int, height: Int) {
        let image = try array(record, "rgb")
        return (bytes(image), image.dim(1), image.dim(0))
    }

    private func boxes(_ record: [String: MLXArray]) throws -> [[Int]] {
        let values = ints(try array(record, "det.boxes"))
        return Swift.stride(from: 0, to: values.count, by: 4).map { Array(values[$0 ..< $0 + 4]) }
    }

    private func segmenter() throws -> NFKMLXSAMNet {
        try NFKMLXSAM.net(transformersDirectoryURL: try envPath("IK_VAL_SAM_VIT_BASE_HF"))
    }

    private func segmentation() throws -> NFKMLXGroundedSegmentation {
        try NFKMLXGroundedSegmentation.segmentation(detectorDirectoryURL: try envPath("IK_VAL_GROUNDING_DINO_TINY"),
                                                    segmenterDirectoryURL: try envPath("IK_VAL_SAM_VIT_BASE_HF"))
    }

    // MARK: - The segmenter's release

    func testTheTransformersReleaseReadsAsTheOriginalCheckpoint() throws {
        let transformers = try segmenter()
        let original = NFKMLXSAMNet(NFKMLXSAM.configuration(for: .vitB))
        try NFKMLXSAM.loadWeights(into: original, from: try envPath("IK_VAL_SAM"))
        let ours = Dictionary(uniqueKeysWithValues: transformers.parameters().flattened())
        let theirs = Dictionary(uniqueKeysWithValues: original.parameters().flattened())
        XCTAssertEqual(Set(ours.keys), Set(theirs.keys))
        let differing = ours.keys.sorted().filter { key in
            guard let a = ours[key], let b = theirs[key], a.shape == b.shape else { return true }
            return !MLX.arrayEqual(a, b).item(Bool.self)
        }
        XCTAssertEqual(differing, [], "parameters that differ between facebook/sam-vit-base and sam_vit_b_01ec64.pth")
        XCTAssertEqual(transformers.configuration.decoderNormEpsilon, 1e-6, "transformers' two-way layer norms")
        XCTAssertEqual(original.configuration.decoderNormEpsilon, 1e-5, "segment-anything's two-way layer norms")
    }

    // MARK: - The segmenter's input

    func testTheSegmenterInputMatchesTheProcessor() throws {
        let reference = try record()
        let image = try rgb(reference)
        let prepared = NFKMLXGroundedSegmentation.segmenterPixels(rgb: image.bytes, width: image.width, height: image.height)
        let recorded = try array(reference, "sam.pixel_values").transposed(0, 2, 3, 1)
        XCTAssertEqual(floats(prepared.pixels).map(\.bitPattern), floats(recorded).map(\.bitPattern), "pixel values")
        XCTAssertEqual([prepared.height, prepared.width], ints(try array(reference, "sam.reshaped_input_sizes")))
        let ours = try boxes(reference).flatMap { box -> [Float] in
            let scaled = NFKMLXGroundedSegmentation.segmenterBox(box, width: image.width, height: image.height,
                                                                 fittedWidth: prepared.width, fittedHeight: prepared.height)
            return [scaled.0, scaled.1, scaled.2, scaled.3]
        }
        XCTAssertEqual(ours.map(\.bitPattern), floats(try array(reference, "sam.input_boxes")).map(\.bitPattern), "boxes")
    }

    // MARK: - The segmenter

    func testTheSegmenterMatchesTheRecord() throws {
        let reference = try record(), floors = floors(reference)
        let orders = try transformers449(reference)
        let net = try segmenter()
        let pixels = try array(reference, "sam.pixel_values").transposed(0, 2, 3, 1)
        let encoder = net.imageEncoder
        var hidden = encoder.patchEmbed(pixels)
        try assertWithinTripoSGFloor("sam.patch", hidden, floors, reference, orders: orders)
        hidden = hidden + encoder.posEmbed
        for (index, block) in encoder.blocks.enumerated() {
            hidden = block(hidden)
            if [0, 5, 11].contains(index) {
                try assertWithinTripoSGFloor("sam.layer\(index)", hidden, floors, reference, orders: orders)
            }
        }
        let embedding = net.imageEncoder(pixels)
        try assertWithinTripoSGFloor("sam.embeddings", embedding.transposed(0, 3, 1, 2), floors, reference, orders: orders)
        let context = net.boxContext(pixels)
        let recordedBoxes = floats(try array(reference, "sam.input_boxes"))
        var sparse = [MLXArray](), masks = [MLXArray](), scores = [MLXArray]()
        let side = Float(net.configuration.imageSize)
        for start in Swift.stride(from: 0, to: recordedBoxes.count, by: 4) {
            let box = (recordedBoxes[start], recordedBoxes[start + 1], recordedBoxes[start + 2], recordedBoxes[start + 3])
            let tokens = net.promptEncoder.sparse(box: ((box.0 + 0.5) / side, (box.1 + 0.5) / side, (box.2 + 0.5) / side,
                                                        (box.3 + 0.5) / side))
            sparse.append(tokens)
            let (all, iou) = net.maskDecoder(context.image, imagePE: context.position, sparse: tokens)
            masks.append(all[0..., 0..., 0..., 1...].transposed(0, 3, 1, 2))
            scores.append(iou[0..., 1...])
        }
        try assertWithinTripoSGFloor("sam.sparse", concatenated(sparse, axis: 0).expandedDimensions(axis: 0), floors, reference, orders: orders)
        try assertWithinTripoSGFloor("sam.pred_masks", concatenated(masks, axis: 0).expandedDimensions(axis: 0), floors, reference, orders: orders)
        try assertWithinTripoSGFloor("sam.iou_scores", concatenated(scores, axis: 0).expandedDimensions(axis: 0), floors, reference, orders: orders)
    }

    // MARK: - The CPU stages

    func testThePostProcessingMatchesTheRecord() throws {
        let reference = try record()
        let image = try rgb(reference)
        let fitted = ints(try array(reference, "sam.reshaped_input_sizes"))
        let predicted = try array(reference, "sam.pred_masks")
        let resized = try array(reference, "post.logits"), thresholded = try array(reference, "post.masks")
        let count = predicted.dim(1), grid = predicted.dim(3), pixels = image.width * image.height
        var detections = [NFKMLXGroundedDetection]()
        for index in 0 ..< count {
            let logits = floats(predicted[0, index])
            let ours = NFKMLXGroundedSegmentation.resizedLogits(logits, grid: grid, fittedHeight: fitted[0], fittedWidth: fitted[1],
                                                  width: image.width, height: image.height)
            let differing = zip(ours, floats(resized[index])).filter { $0.bitPattern != $1.bitPattern }.count
            NFKMLXTripoSGFloors.report("grounded segmentation detection \(index): \(differing) of \(ours.count) resized logits differ")
            XCTAssertEqual(differing, 0, "detection \(index)'s resized logits")
            XCTAssertEqual(ours.map { $0 > 0 ? UInt8(1) : 0 }, bytes(thresholded[index]), "detection \(index)'s masks")
            let union = NFKMLXGroundedSegmentation.union(ours, planes: 3)
            XCTAssertEqual(union, bytes(try array(reference, "refine.raw\(index)")), "detection \(index)'s union")
            let polygon = NFKMLXMaskPolygon.largest(NFKMLXMaskPolygon.externalBorders(union, width: image.width, height: image.height))
            let recordedPolygon = ints(try array(reference, "refine.polygon\(index)"))
            XCTAssertEqual(polygon?.flatMap { [$0.x, $0.y] }, recordedPolygon, "detection \(index)'s polygon")
            let mask = NFKMLXMaskPolygon.refined(union, width: image.width, height: image.height) ?? [UInt8](repeating: 0, count: pixels)
            XCTAssertEqual(mask, bytes(try array(reference, "refine.mask\(index)")), "detection \(index)'s refined mask")
            detections.append(NFKMLXGroundedDetection(phrase: 0, score: 0, box: [], mask: mask))
        }
        let indices = NFKMLXGroundedSegmentation.labelIndices(detections, width: image.width, height: image.height)
        XCTAssertEqual(indices, bytes(try array(reference, "seg.indices")), "palette indices")
        XCTAssertEqual(NFKMLXGroundedSegmentation.labelLuminance(indices), bytes(try array(reference, "seg.luminance")), "luminance")
        XCTAssertEqual(NFKMLXGroundedSegmentation.labelLuminance((0 ... 255).map(UInt8.init)),
                       bytes(try array(reference, "seg.palette_luminance")), "every palette index's luminance")
        let objects = Set(NFKMLXGroundedSegmentation.labelLuminance(indices)).subtracting([0]).sorted().map(Int.init)
        XCTAssertEqual(objects, ints(try array(reference, "split.labels")), "MIDI-3D's objects")
    }

    // MARK: - End to end

    func testTheSegmentationFollowsTheScene() throws {
        let reference = try record()
        let image = try rgb(reference)
        let model = try segmentation()
        let phrases = ["chair", "dog", "potted plant", "table"]
        let detections = try model.segmented(rgb: image.bytes, width: image.width, height: image.height, phrases: phrases,
                                             threshold: 0.3)
        XCTAssertEqual(detections.map(\.phrase), ints(try array(reference, "det.labels")), "phrases in score order")
        XCTAssertEqual(detections.map(\.box), try boxes(reference), "pixel boxes")
        let recordedCount = ints(try array(reference, "det.labels")).count
        for (index, detection) in detections.enumerated() where index < recordedCount {
            let recorded = bytes(try array(reference, "refine.mask\(index)"))
            let differing = zip(detection.mask, recorded).filter { $0 != $1 }.count
            NFKMLXTripoSGFloors.report("grounded segmentation detection \(index) (\(phrases[detection.phrase])): \(differing) of "
                                       + "\(recorded.count) refined-mask pixels differ, \(recorded.filter { $0 > 0 }.count) set in the reference")
        }
        let indices = NFKMLXGroundedSegmentation.labelIndices(detections, width: image.width, height: image.height)
        let recorded = bytes(try array(reference, "seg.indices"))
        let differing = zip(indices, recorded).filter { $0 != $1 }.count
        NFKMLXTripoSGFloors.report("grounded segmentation label map: \(differing) of \(recorded.count) pixels differ")
        XCTAssertEqual(differing, 0, "label map pixels that differ from the reference's")
    }
}
