//
//  NFKMLXFlux3Tests.swift
//  InferKitMLXTests
//
//  FLUX 3 Image Klein: the transformer against diffusers' Flux3Transformer2DModel at a tiny random
//  configuration (`run_reference.py flux3`, IK_PARITY_FLUX3), seam by seam, and the rotary ids the
//  pipeline builds. Runs where MLX has a Metal library (see Tools/mlx-metallib.sh).
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXFlux3Tests: XCTestCase {

    private let config = NFKMLXValidationConfig.environment

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asArray(Float.self).map(Double.init)
        let y = b.reshaped([-1]).asArray(Float.self).map(Double.init)
        var dot = 0.0, nx = 0.0, ny = 0.0
        for i in 0 ..< min(x.count, y.count) {
            dot += x[i] * y[i]; nx += x[i] * x[i]; ny += y[i] * y[i]
        }
        return (nx > 0 && ny > 0) ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    func testImageIdsScaleTheGridAndNumberReferencesOnTheLastAxis() throws {
        try requireMLXRuntime()
        let generated = NFKMLXFlux3TransformerNet.imageIds(height: 2, width: 2).asArray(Float.self)
        XCTAssertEqual(generated, [0, 0, 0, 0, 0, 0, 0.5, 0, 0, 0.5, 0, 0, 0, 0.5, 0.5, 0])
        let second = NFKMLXFlux3TransformerNet.referenceImageIds(height: 1, width: 2, index: 1).asArray(Float.self)
        XCTAssertEqual(second, [0, 0, 0, -2, 0, 0, 0.5, -2])
        XCTAssertEqual(NFKMLXFlux3TransformerNet.textIds(length: 3).asArray(Float.self),
                       [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2])
    }

    func testTheReleasedConfigurationsRead() throws {
        let distilled: [String: Any] = [
            "_class_name": "Flux3Transformer2DModel", "attention_head_dim": 128, "axes_dims_rope": [32, 32, 32, 32],
            "cond_in_channels": 128, "eps": 1e-6, "flow_map": true, "in_channels": 128, "joint_attention_dim": 20480,
            "mlp_ratio": 3.0, "num_attention_heads": 24, "num_layers": 5, "num_single_layers": 28,
            "rope_theta": 10000, "timestep_channels": 256]
        let read = try NFKMLXFlux3TransformerNet.configuration(fromJSON: distilled)
        XCTAssertTrue(read.flowMap)
        XCTAssertEqual(read.innerDim, 3072)
        XCTAssertEqual(read.mlpHiddenDim, 9216)
        var base = distilled
        base.removeValue(forKey: "flow_map")
        XCTAssertFalse(try NFKMLXFlux3TransformerNet.configuration(fromJSON: base).flowMap,
                       "the base release omits flow_map, which the reference defaults to false")
        XCTAssertThrowsError(try NFKMLXFlux3TransformerNet.configuration(
            fromJSON: ["_class_name": "Flux2Transformer2DModel"]))
    }

    func testTransformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX3"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX3 (run_reference.py flux3)")
        }
        let arrays = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], "the record has no \(key)") }
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        let net = NFKMLXFlux3TransformerNet(.tiny)
        try NFKMLXWeights.apply(weights, to: net, verifyShapes: true)

        let hidden = try value("hidden"), encoder = try value("encoder"), references = try value("references")
        let timestep = try value("timestep"), target = try value("target")
        let imageIds = try value("img_ids"), conditionIds = try value("cond_ids"), textIds = try value("txt_ids")

        XCTAssertEqual(NFKMLXFlux3TransformerNet.imageIds(height: 2, width: 3).asArray(Float.self),
                       imageIds.asArray(Float.self), "the image ids match the pipeline's")
        let ownConditionIds = concatenated([
            NFKMLXFlux3TransformerNet.referenceImageIds(height: 2, width: 2, index: 0),
            NFKMLXFlux3TransformerNet.referenceImageIds(height: 1, width: 2, index: 1)], axis: 0)
        XCTAssertEqual(ownConditionIds.asArray(Float.self), conditionIds.asArray(Float.self),
                       "the reference ids match the pipeline's")
        XCTAssertEqual(NFKMLXFlux3TransformerNet.textIds(length: encoder.dim(1)).asArray(Float.self),
                       textIds.asArray(Float.self))

        func compare(_ name: String, _ mine: MLXArray, _ key: String) throws {
            eval(mine)
            let similarity = cosine(mine, try value(key))
            print("SEAM flux3 \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "\(name) matches the reference")
        }

        func sinusoid(_ fraction: MLXArray) -> MLXArray {
            sd3TimestepEmbedding(fraction * 1000, dimensions: net.config.timestepChannels)
        }
        let imageTemb = net.timestepEmbedder(sinusoid(timestep))
        let zeroTemb = net.timestepEmbedder(sinusoid(MLXArray.zeros([2])))
        let targetTemb = try XCTUnwrap(net.targetTimestepEmbedder)(sinusoid(target))
        try compare("image timestep embedding", imageTemb, "image_temb")
        try compare("zero timestep embedding", zeroTemb, "zero_temb")
        try compare("target timestep embedding", targetTemb, "target_temb")

        let imageActivated = silu((imageTemb + targetTemb)[0..., .newAxis, 0...])
        let zeroActivated = silu((zeroTemb + targetTemb)[0..., .newAxis, 0...])
        let textRope = net.rope.table(ids: textIds)
        let imageRope = net.rope.table(ids: imageIds)
        let conditionRope = net.rope.table(ids: conditionIds)
        let text0 = net.textModeBlocks[0](
            net.contextEmbedder(encoder), modulation: NFKFlux3Modulated(net.earlyModulations.text(zeroActivated)),
            cos: textRope.cos, sin: textRope.sin)
        try compare("first text mode block", text0, "txt_mode0")
        let image0 = net.modeBlocks.image[0](
            net.xEmbedders.image(hidden), modulation: NFKFlux3Modulated(net.earlyModulations.image(imageActivated)),
            cos: imageRope.cos, sin: imageRope.sin)
        try compare("first image mode block", image0, "image_mode0")
        let condition0 = net.modeBlocks.imageCondition[0](
            net.xEmbedders.imageCondition(references),
            modulation: NFKFlux3Modulated(net.earlyModulations.imageCondition(zeroActivated)),
            cos: conditionRope.cos, sin: conditionRope.sin)
        try compare("first reference mode block", condition0, "cond_mode0")

        let output = net(hidden, encoderHidden: encoder, timestep: timestep, imageIds: imageIds, textIds: textIds,
                         conditionHidden: references, conditionIds: conditionIds, targetTimestep: target)
        try compare("velocity with two references", output, "output")
        let plain = net(hidden, encoderHidden: encoder, timestep: timestep, imageIds: imageIds, textIds: textIds,
                        targetTimestep: target)
        try compare("velocity without references", plain, "plain")

        var baseGeometry = NFKMLXFlux3Configuration.tiny
        baseGeometry.flowMap = false
        let base = NFKMLXFlux3TransformerNet(baseGeometry)
        try NFKMLXWeights.apply(weights.filter { !$0.0.hasPrefix("target_timestep_embedder.") }, to: base,
                                verifyShapes: true)
        let guided = base(hidden, encoderHidden: encoder, timestep: timestep, imageIds: imageIds, textIds: textIds,
                          conditionHidden: references, conditionIds: conditionIds)
        try compare("base velocity with two references", guided, "base")
        print("VALIDATION PARITY flux3: velocity cosine \(cosine(output, try value("output")))")
    }
}
