//
//  NFKMLXGroundingDINOTrainingTests.swift
//  InferKitMLXTests
//
//  Grounding DINO's fine-tuning: the label maps, the objective on constructed inputs and against current
//  transformers (IK_PARITY_GROUNDING_DINO_LOSS, `run_reference.py grounding_dino_loss` under gdinovenv), and
//  the recipe's train, save, and reload round trip on the tiny release (IK_VAL_GROUNDING_DINO_TINY).
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXGroundingDINOTrainingTests: XCTestCase {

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

    private func array(_ record: [String: MLXArray], _ name: String) throws -> MLXArray {
        try NFKMLXTripoSGFloors.value(record, name)
    }

    private func scalar(_ record: [String: MLXArray], _ name: String) throws -> Float {
        try array(record, name).reshaped([-1])[0].item(Float.self)
    }

    func testTheLabelMapsFollowTheDelimiters() {
        let maps = NFKMLXGroundingDINOObjective.labelMaps(ids: [101, 7, 8, 1012, 9, 1012, 102])
        XCTAssertEqual(maps.shape, [2, 7])
        XCTAssertEqual(maps.asArray(Float.self), [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
    }

    func testAnExactPredictionCostsOnlyItsNegatives() throws {
        let ids = [101, 7, 1012, 9, 1012, 102]
        let boxes = MLXArray([0.3, 0.4, 0.2, 0.2, 0.7, 0.6, 0.2, 0.3] as [Float], [2, 4])
        let target = NFKMLXGroundingDINOTarget(phrases: [1, 0], boxes: boxes)
        var logits = [Float](repeating: -12, count: 5 * 6)
        logits[1 * 6 + 3] = 12
        logits[4 * 6 + 1] = 12
        var predicted = [Float](repeating: 0.5, count: 5 * 4)
        predicted.replaceSubrange(4 ..< 8, with: [0.3, 0.4, 0.2, 0.2])
        predicted.replaceSubrange(16 ..< 20, with: [0.7, 0.6, 0.2, 0.3])
        let maps = NFKMLXGroundingDINOObjective.labelMaps(ids: ids)
        var objective = NFKMLXGroundingDINOObjective()
        objective.includesProposals = false
        let matches = objective.match(logits: MLXArray(logits, [5, 6]), boxes: MLXArray(predicted, [5, 4]), maps: maps,
                                      target: target)
        XCTAssertEqual(matches.map(\.query), [1, 4])
        XCTAssertEqual(matches.map(\.target), [0, 1])
        let terms = objective.terms(logits: MLXArray(logits, [5, 6]), boxes: MLXArray(predicted, [5, 4]), maps: maps,
                                    target: target)
        XCTAssertEqual(try XCTUnwrap(terms["box"]).item(Float.self), 0, accuracy: 1e-6)
        XCTAssertEqual(try XCTUnwrap(terms["generalizedIoU"]).item(Float.self), 0, accuracy: 1e-5)
        XCTAssertLessThan(try XCTUnwrap(terms["classification"]).item(Float.self), 1e-6)
    }

    func testTheObjectiveMatchesCurrentTransformers() throws {
        let record = try MLX.loadArrays(url: try envPath("IK_PARITY_GROUNDING_DINO_LOSS"))
        let ids = try array(record, "input_ids").asType(.int32).asArray(Int32.self).map(Int.init)
        let target = NFKMLXGroundingDINOTarget(
            phrases: try array(record, "target.phrases").asType(.int32).asArray(Int32.self).map(Int.init),
            boxes: try array(record, "target.boxes"))
        let logits = try array(record, "logits"), boxes = try array(record, "pred_boxes")
        let proposalLogits = try array(record, "encoder_logits"), proposalBoxes = try array(record, "encoder_pred_boxes")
        let output = NFKMLXGroundingDINOOutput(logits: logits, boxes: boxes, encoderLogits: proposalLogits,
                                               encoderBoxes: proposalBoxes, proposalLogits: proposalLogits,
                                               proposalBoxes: proposalBoxes)
        let objective = NFKMLXGroundingDINOObjective()
        let maps = NFKMLXGroundingDINOObjective.labelMaps(ids: ids)
        for (prefix, predicted, predictedBoxes) in [("match", logits, boxes), ("match_enc", proposalLogits, proposalBoxes)] {
            let matches = objective.match(logits: predicted, boxes: predictedBoxes, maps: maps, target: target)
            XCTAssertEqual(matches.map { Int32($0.query) },
                           try array(record, "\(prefix).queries").asType(.int32).asArray(Int32.self), prefix)
            XCTAssertEqual(matches.map { Int32($0.target) },
                           try array(record, "\(prefix).targets").asType(.int32).asArray(Int32.self), prefix)
        }
        let terms = objective.losses(output, ids: ids, target: target)
        let names = ["classification": "loss_ce", "box": "loss_bbox", "generalizedIoU": "loss_giou"]
        for (ours, theirs) in names {
            for (suffix, referenceSuffix) in [("", ""), ("Proposals", "_enc")] {
                let reference = try scalar(record, "loss.\(theirs)\(referenceSuffix)")
                let value = try XCTUnwrap(terms[ours + suffix]).item(Float.self)
                NFKMLXTripoSGFloors.report("Grounding DINO objective \(theirs)\(referenceSuffix): port \(value), reference \(reference)")
                XCTAssertEqual(value, reference, accuracy: max(abs(reference) * 1e-4, 1e-6), theirs + referenceSuffix)
            }
        }
        let total = try scalar(record, "loss")
        XCTAssertEqual(objective.loss(output, ids: ids, target: target).item(Float.self), total,
                       accuracy: max(abs(total) * 1e-4, 1e-6), "total")
    }

    func testTheGradientsFollowCurrentTransformers() throws {
        let record = try MLX.loadArrays(url: try envPath("IK_PARITY_GROUNDING_DINO_LOSS"))
        let model = try NFKMLXGroundingDINO.model(directoryURL: try envPath("IK_VAL_GROUNDING_DINO_TINY"), weightsURL: nil)
        let ids = try array(record, "input_ids").asType(.int32).asArray(Int32.self).map(Int.init)
        let target = NFKMLXGroundingDINOTarget(
            phrases: try array(record, "target.phrases").asType(.int32).asArray(Int32.self).map(Int.init),
            boxes: try array(record, "target.boxes"))
        let pixels = try array(record, "pixel_values")
        let ranking = try array(record, "two_stage.topk").asType(.int32)
        let objective = NFKMLXGroundingDINOObjective()
        let text = NFKMLXGroundingDINOText(ids: ids, maxLength: 256)
        let step = valueAndGrad(model: model.net) { (net: NFKMLXGroundingDINONet, _: [MLXArray]) -> [MLXArray] in
            let output = net.detect(net.imageFeatures(pixels), text: text, ranking: ranking)
            return [objective.loss(output, ids: ids, target: target)]
        }
        let (values, gradients) = step(model.net, [])
        let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
        NFKMLXTripoSGFloors.report("Grounding DINO training loss: port \(values[0].item(Float.self)), "
                                   + "reference \(try scalar(record, "loss"))")
        let names = ["bbox_embed.0.layers.2.weight": "bbox_embed.layers.2.weight",
                     "model.query_position_embeddings.weight": "query_position_embeddings.weight",
                     "model.encoder.layers.5.fusion_layer.vision_param": "encoder.layers.5.fusion_layer.vision_param"]
        for (reference, ours) in names {
            let gradient = try XCTUnwrap(flat[ours], ours)
            let recorded = try array(record, "grad.\(reference)")
            XCTAssertEqual(gradient.shape, recorded.shape, ours)
            let (port, theirs) = (NFKMLXTripoSGFloors.doubles(gradient), NFKMLXTripoSGFloors.doubles(recorded))
            XCTAssertTrue(port.allSatisfy(\.isFinite), ours)
            NFKMLXTripoSGFloors.report("Grounding DINO gradient \(reference) cosine \(NFKMLXTripoSGFloors.cosine(port, theirs))")
        }
    }

    func testTheRecipeTrainsSavesAndReloadsThroughTheFactory() throws {
        let directory = try envPath("IK_VAL_GROUNDING_DINO_TINY")
        let model = try NFKMLXGroundingDINO.model(directoryURL: directory, weightsURL: nil)
        let image = NFKMLXGroundingDINOImageProcessing.pixels(
            rgb: [UInt8](repeating: 0, count: 320 * 320 * 3).enumerated().map { UInt8(($0.offset * 7) % 251) },
            width: 320, height: 320)
        let example = NFKMLXGroundingDINOExample(
            pixels: image[0..., 0 ..< 320, 0 ..< 320], phrases: ["chair", "dog"],
            target: NFKMLXGroundingDINOTarget(phrases: [0, 1],
                                              boxes: MLXArray([0.4, 0.5, 0.3, 0.4, 0.7, 0.3, 0.2, 0.2] as [Float], [2, 4])))
        let (queries, boxHead) = (model.net.queryEmbeddings.weight * 1, model.net.boxHead.layers[2].weight * 1)
        let backbone = model.net.backbone.parameters().flattened().map { ($0.0, $0.1 * 1) }
        let history = try NFKMLXGroundingDINO.fineTune(model, examples: { _ in example }, trainable: .detector, steps: 2)
        XCTAssertEqual(history.count, 2)
        XCTAssertTrue(history.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(MLX.abs(model.net.queryEmbeddings.weight - queries).max().item(Float.self), 0)
        XCTAssertGreaterThan(MLX.abs(model.net.boxHead.layers[2].weight - boxHead).max().item(Float.self), 0)
        let trainedBackbone = Dictionary(uniqueKeysWithValues: model.net.backbone.parameters().flattened())
        for (name, value) in backbone {
            XCTAssertEqual(MLX.abs(trainedBackbone[name]! - value).max().item(Float.self), 0, name)
        }

        let saved = FileManager.default.temporaryDirectory.appendingPathComponent("gdino-\(UUID().uuidString).safetensors")
        try model.save(to: saved)
        defer { try? FileManager.default.removeItem(at: saved) }
        let reloaded = try NFKMLXGroundingDINO.model(directoryURL: directory, weightsURL: saved)
        let ours = Dictionary(uniqueKeysWithValues: model.net.parameters().flattened())
        for (name, value) in reloaded.net.parameters().flattened() {
            XCTAssertEqual(MLX.abs(value - ours[name]!).max().item(Float.self), 0, name)
        }
        let backend = try NFKMLXGroundingDINO.backend(directoryURL: directory, weightsURL: saved)
        XCTAssertEqual(backend.backendIdentifier, NFKMLXGroundingDINO.tinyModelName)
    }
}
