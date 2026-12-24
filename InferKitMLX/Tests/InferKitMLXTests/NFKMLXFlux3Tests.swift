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

    func testTextEncodingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX3_TEXT"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX3_TEXT (run_reference.py flux3_text)")
        }
        let arrays = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        let ids = try XCTUnwrap(arrays["input_ids"]).asArray(Int32.self)
        let mask = try XCTUnwrap(arrays["attention_mask"]).asArray(Int32.self)
        var geometry = NFKMLXLanguageConfiguration(
            hiddenSize: 32, layerCount: 4, headCount: 4, keyValueHeadCount: 2, headDimensions: 8,
            intermediateSize: 64, vocabularySize: 128, ropeTheta: 5_000_000, rmsEpsilon: 1e-6,
            tiesWordEmbeddings: true, normalizesQueryAndKey: true, attentionBias: false)
        geometry.modelType = "qwen3_vl_text"
        let decoder = NFKMLXLanguageNet(geometry)
        let prefix = "w::model.language_model."
        try NFKMLXWeights.apply(arrays.compactMap { key, value in
            key.hasPrefix(prefix) ? ("model." + key.dropFirst(prefix.count), value) : nil
        }, to: decoder)

        let real = mask.filter { $0 != 0 }.count
        let encoder = NFKMLXFlux3TextEncoder(decoder: decoder, layers: [1, 2, 3], padMultiple: 8, maxLength: 8192,
                                             padId: Int(ids[ids.count - 1]))
        XCTAssertEqual(encoder.paddedLength(forTokenCount: real), ids.count)
        let embedded = encoder.encode(tokens: ids.prefix(real).map(Int.init))
        let similarity = cosine(embedded, try XCTUnwrap(arrays["embedding"]))
        let control = cosine(embedded, try XCTUnwrap(arrays["embedding_default_positions"]))
        print("SEAM flux3-text default-positions control: cosine \(control)")
        print("VALIDATION PARITY flux3-text: conditioning cosine \(similarity)")
        XCTAssertEqual(embedded.dim(1), ids.count, "the window is padded to the pad multiple")
        XCTAssertEqual(embedded.dim(2), 3 * geometry.hiddenSize, "three layers wide")
        XCTAssertGreaterThan(similarity, 0.9999, "the conditioning matches the reference")
        XCTAssertLessThan(control, similarity, "the pad positions at 1 are what the record measures")
    }

    func testScheduleMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX3_SCHEDULER"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX3_SCHEDULER (run_reference.py flux3_scheduler)")
        }
        let arrays = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        for (steps, shift, key) in [(16, Float(6.93), "16x6.93"), (50, 6.93, "50x6.93"), (4, 6.93, "4x6.93"),
                                    (16, 16, "16x16")] {
            let (timesteps, sigmas) = try NFKMLXFlux3Pipeline.schedule(steps: steps, alpha: shift)
            let referenceSigmas = try XCTUnwrap(arrays["sigmas.\(key)"]).asArray(Float.self)
            let referenceTimesteps = try XCTUnwrap(arrays["timesteps.\(key)"]).asArray(Float.self)
            XCTAssertEqual(sigmas.count, referenceSigmas.count, key)
            XCTAssertEqual(timesteps.count, referenceTimesteps.count, key)
            let sigmaError = zip(sigmas, referenceSigmas).map { abs($0 - $1) }.max() ?? .infinity
            let timestepError = zip(timesteps, referenceTimesteps).map { abs($0 - $1) }.max() ?? .infinity
            print("SEAM flux3-schedule \(key): max sigma error \(sigmaError), max timestep error \(timestepError)")
            XCTAssertLessThanOrEqual(sigmaError, 1e-6, key)
            XCTAssertLessThanOrEqual(timestepError, 1e-3, key)
        }
    }

    func testBoxRowsWriteAsPythonJSONDumps() throws {
        let boxes = [
            NFKMLXFlux3Box(identifier: "cat", desc: "a ginger cat \"Milo\"\nsitting", bbox: [0.1, 0.25, 0.6, 0.75]),
            NFKMLXFlux3Box(identifier: "", desc: "Ünïcode é", origin: "ref_image_0", source: [0, 0, 0.5, 0.5],
                           target: nil),
        ]
        let rows = try NFKMLXFlux3Layout.rows(boxes)
        XCTAssertEqual(NFKMLXFlux3Layout.json(rows),
                       "[{\"id\": \"cat\", \"bbox\": [100, 250, 600, 750], \"desc\": \"a ginger cat \\\"Milo\\\"\\nsitting\"}, "
                       + "{\"id\": \"obj_2\", \"from\": \"ref_image_0\", \"src_bbox\": [0, 0, 500, 500], "
                       + "\"tgt_bbox\": null, \"desc\": \"Ünïcode é\"}]")
        XCTAssertEqual(try NFKMLXFlux3Layout.canvas([0.1255, 0.0125, 0.0005, 0.0015]), [126, 12, 0, 2],
                       "Python's round, half to even on the scaled double")
        XCTAssertEqual(try NFKMLXFlux3Layout.canvas([-0.5, 1.5, 0, 1]), [0, 1000, 0, 1000], "clamped to the canvas")
        XCTAssertThrowsError(try NFKMLXFlux3Layout.canvas([0, 1]))

        let plan = try NFKMLXFlux3Layout.plan(prompt: " a cat ", boxes: [boxes[0]], referenceCount: 0)
        XCTAssertEqual(plan.task, "t2i_bbox")
        XCTAssertTrue(plan.text.hasPrefix("ORIGINAL PROMPT:\na cat\n\nLOCKED BOUNDING-BOX ANNOTATIONS"))
        XCTAssertEqual(try NFKMLXFlux3Layout.plan(prompt: "x", boxes: [], referenceCount: 2).task, "i2i")
    }

    func testReconcileReimposesTheLockedBoxes() throws {
        let locked = try NFKMLXFlux3Layout.rows([
            NFKMLXFlux3Box(identifier: "cat", desc: "a cat", bbox: [0.1, 0.1, 0.5, 0.5])])
        let answer = "A <kitty> beside a <lamp>. [{\"id\": \"kitty\", \"bbox\": [101, 100, 500, 500], "
            + "\"desc\": \"a fluffy cat\"}, {\"id\": \"lamp\", \"bbox\": [600, 600, 900, 800], \"desc\": \"a lamp\"}, "
            + "{\"id\": \"ghost\", \"bbox\": [0, 0, 10, 10], \"desc\": \"uncited\"}]"
        XCTAssertEqual(NFKMLXFlux3Layout.reconcile(answer, locked: locked),
                       "A <cat> beside a <lamp>. [{\"id\": \"cat\", \"bbox\": [100, 100, 500, 500], "
                       + "\"desc\": \"a fluffy cat\"}, {\"id\": \"lamp\", \"bbox\": [600, 600, 900, 800], "
                       + "\"desc\": \"a lamp\"}]")

        let edit = "Edit <a> and <b> [{\"desc\": \"first\", \"id\": \"a\", \"from\": \"ref_image_0\", "
            + "\"src_bbox\": [10.5, 0, 500, 500], \"tgt_bbox\": null}, {\"id\": \"b\", \"from\": \"target\", "
            + "\"src_bbox\": null, \"tgt_bbox\": [1e2, 1, 2e2, 300.0], \"desc\": \" second \"}, "
            + "{\"id\":\"a\",\"bbox\":[5,5,6,6],\"desc\":\"dup\"}]  "
        XCTAssertEqual(NFKMLXFlux3Layout.reconcile(edit, locked: []),
                       "Edit <a> and <b> [{\"id\": \"a\", \"from\": \"ref_image_0\", \"src_bbox\": [10.5, 0, 500, 500], "
                       + "\"tgt_bbox\": null, \"desc\": \"first\"}, {\"id\": \"b\", \"from\": \"target\", "
                       + "\"src_bbox\": null, \"tgt_bbox\": [100.0, 1, 200.0, 300.0], \"desc\": \"second\"}]")
    }

    func testAPromptCarryingBoxesSwitchesToTheLayoutMode() throws {
        let carried = "a red car [{\"id\": \"car\", \"bbox\": [100, 100, 500, 900], \"desc\": \"a red car\"}]"
        let found = try XCTUnwrap(NFKMLXFlux3Layout.detect(carried))
        XCTAssertEqual(found.prompt, "a red car")
        XCTAssertEqual(NFKMLXFlux3Layout.json(found.rows),
                       "[{\"id\": \"car\", \"bbox\": [100, 100, 500, 900], \"desc\": \"a red car\"}]")
        XCTAssertFalse(NFKMLXFlux3Layout.isFinished(carried))
        XCTAssertTrue(NFKMLXFlux3Layout.isFinished(
            "a <car> [{\"id\": \"car\", \"bbox\": [100, 100, 500, 900], \"desc\": \"x\"}]"))
        XCTAssertNil(NFKMLXFlux3Layout.detect("a poster that reads [SALE]"))
        XCTAssertEqual(try NFKMLXFlux3Layout.plan(prompt: carried, boxes: [], referenceCount: 0).task, "t2i_bbox")
    }

    /// The upsampler's request: the task's system prompt, greedy decoding bounded at 3584 tokens, thinking
    /// off, and a presence penalty of 1.5 for text-to-image only. A request with references is refused.
    func testThePromptUpsamplerAsksAsTheReleaseDoes() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("flux3-pup-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let prompts = ["t2i": "T", "t2i_bbox": "TB", "i2i": "I", "i2i_bbox": "IB"]
        try JSONSerialization.data(withJSONObject: prompts).write(to: directory.appendingPathComponent("system_prompts.json"))
        let upsampler = try NFKMLXFlux3PromptUpsampling(directoryURL: directory)

        let request = try upsampler.request(task: "t2i_bbox", text: "a cat")
        let messages = try XCTUnwrap(request.messages)
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["system", "user"])
        XCTAssertEqual(messages.map { $0["content"] as? String }, ["TB", "a cat"])
        XCTAssertEqual((request.parameter(forKey: NFKParameterTemperature) as? NSNumber)?.floatValue, 0)
        XCTAssertEqual((request.parameter(forKey: NFKParameterMaxTokens) as? NSNumber)?.intValue, 3584)
        XCTAssertEqual(request.parameter(forKey: NFKParameterReasoningEffort) as? String, NFKReasoningEffortLight)
        XCTAssertEqual((request.parameter(forKey: NFKMLXGenerationParameterKey.presencePenalty) as? NSNumber)?.floatValue, 1.5)
        let edit = try upsampler.request(task: "i2i", text: "make it red")
        XCTAssertEqual((edit.parameter(forKey: NFKMLXGenerationParameterKey.presencePenalty) as? NSNumber)?.floatValue, 0)
        XCTAssertThrowsError(try upsampler.upsampledPrompt(task: "i2i", text: "x", references: [NSNull()]))
    }

    /// The boxes parameter reads the reference's rows as JSON text or dictionaries, as well as box values.
    func testTheBoxesParameterReadsTheReferenceRows() throws {
        let rows = #"[{"id": "cat", "desc": "a cat", "bbox": [0.1, 0.2, 0.5, 0.6]},"#
            + #" {"desc": "the lamp", "from": "ref_image_0", "src_bbox": [0, 0, 0.5, 0.5], "tgt_bbox": null}]"#
        let boxes = try NFKMLXFlux3.boxes(rows)
        XCTAssertEqual(boxes.count, 2)
        XCTAssertEqual(boxes[0].identifier, "cat")
        XCTAssertEqual(boxes[0].bbox?.map(\.doubleValue), [0.1, 0.2, 0.5, 0.6])
        XCTAssertEqual(boxes[1].origin, "ref_image_0")
        XCTAssertEqual(boxes[1].source?.map(\.doubleValue), [0, 0, 0.5, 0.5])
        XCTAssertNil(boxes[1].target)
        XCTAssertEqual(NFKMLXFlux3Layout.json(try NFKMLXFlux3Layout.rows(try NFKMLXFlux3.boxes([["bbox": [0, 0, 1, 1]]]))),
                       NFKMLXFlux3Layout.json(try NFKMLXFlux3Layout.rows([NFKMLXFlux3Box(identifier: "", desc: "",
                                                                                         bbox: [0, 0, 1, 1])])))
        XCTAssertThrowsError(try NFKMLXFlux3.boxes([["desc": "nowhere"]]))
        XCTAssertThrowsError(try NFKMLXFlux3.boxes([["bbox": [0, 1]]]))
    }

    // MARK: The runtime: streamed blocks, packed layers, and the trimmed encoder

    /// A geometry whose every linear layer packs in groups of 32.
    private static let packableGeometry = NFKMLXFlux3Configuration(
        inChannels: 32, conditionInChannels: 32, numLayers: 2, numSingleLayers: 2, attentionHeadDim: 32,
        numAttentionHeads: 2, jointAttentionDim: 64, timestepChannels: 32, axesDimsRope: [8, 8, 8, 8], flowMap: true)

    /// A `transformer/` directory holding a random transformer of `geometry` at bfloat16, as a release stores it.
    private func writtenTransformer(_ geometry: NFKMLXFlux3Configuration) throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("flux3-runtime-\(UUID().uuidString)/transformer")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        MLXRandom.seed(7)
        let net = NFKMLXFlux3TransformerNet(geometry)
        let arrays = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) })
        try MLX.save(arrays: arrays, url: directory.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        return directory
    }

    /// The velocity of `net` over seeded inputs with one reference, so every stack runs.
    private func velocity(_ net: NFKMLXFlux3TransformerNet) -> MLXArray {
        let geometry = net.config
        MLXRandom.seed(11)
        let hidden = MLXRandom.normal([1, 6, geometry.inChannels]).asType(.bfloat16)
        let encoder = MLXRandom.normal([1, 5, geometry.jointAttentionDim]).asType(.bfloat16)
        let references = MLXRandom.normal([1, 4, geometry.conditionInChannels]).asType(.bfloat16)
        let output = net(hidden, encoderHidden: encoder, timestep: MLXArray([Float(0.7)]).asType(.bfloat16),
                         imageIds: NFKMLXFlux3TransformerNet.imageIds(height: 2, width: 3),
                         textIds: NFKMLXFlux3TransformerNet.textIds(length: 5), conditionHidden: references,
                         conditionIds: NFKMLXFlux3TransformerNet.referenceImageIds(height: 2, width: 2, index: 0),
                         targetTimestep: MLXArray([Float(0.4)]).asType(.bfloat16)).asType(.float32)
        eval(output)
        return output
    }

    /// The four stacks share one stream index in the order a pass runs them, and the keys round-trip.
    func testTheStreamIndexRunsOverTheFourStacksInPassOrder() {
        let blocks = [("txt_mode_blocks.1.attn.to_q.weight", 1), ("mode_blocks.image.0.ff.linear_in.weight", 5),
                      ("mode_blocks.image_cond.4.attn.norm_q.weight", 14), ("single_transformer_blocks.27.attn.to_k.weight", 42)]
        for (key, index) in blocks {
            let found = NFKMLXFlux3TransformerNet.block(ofKey: key, modeLayers: 5)
            XCTAssertEqual(found?.layer, index, key)
            XCTAssertEqual(NFKMLXFlux3TransformerNet.keyPrefix(ofLayer: index, modeLayers: 5) + (found?.name ?? ""), key)
        }
        XCTAssertNil(NFKMLXFlux3TransformerNet.block(ofKey: "context_embedder.weight", modeLayers: 5))
        XCTAssertNil(NFKMLXFlux3TransformerNet.block(ofKey: "single_stream_modulations.image.linear.weight", modeLayers: 5))
    }

    /// A transformer that leaves blocks of every stack in the release computes the held transformer's velocity
    /// exactly, and its footprint counts each block once.
    func testAStreamedTransformerMatchesTheHeldOneExactly() throws {
        try requireMLXRuntime()
        let directory = try writtenTransformer(.tiny)
        defer { try? FileManager.default.removeItem(at: directory.deletingLastPathComponent()) }
        let held = NFKMLXFlux3TransformerNet(.tiny)
        try NFKMLXFlux3TransformerNet.loadWeights(into: held, from: directory, precision: .checkpoint, streamed: [])
        XCTAssertNil(held.layerStream)
        let expected = velocity(held)

        let streamed = NFKMLXFlux3TransformerNet(.tiny)
        try NFKMLXFlux3TransformerNet.loadWeights(into: streamed, from: directory, precision: .checkpoint,
                                                  streamed: [1, 2, 4, 5, 7])
        XCTAssertNotNil(streamed.layerStream)
        let output = velocity(streamed)
        try streamed.verifyStream()
        XCTAssertEqual(output.asArray(Float.self), expected.asArray(Float.self), "streaming changes no value")

        let footprint = try NFKMLXFlux3TransformerNet.footprint(directory: directory, configuration: .tiny,
                                                                precision: .checkpoint)
        XCTAssertEqual(footprint.layerBytes.count, 8, "2 blocks in each of the three mode stacks and 2 single blocks")
        XCTAssertEqual(footprint.bytes, NFKMLXLanguage.heldBytes(of: held), "the footprint counts the tensors the file holds")
    }

    /// A transformer packed as it is read holds every linear layer packed, computes what the held transformer
    /// packed after loading computes, and stays close to the unpacked velocity.
    func testAPackedTransformerPacksEveryLinearLayerAsItIsRead() throws {
        try requireMLXRuntime()
        let geometry = Self.packableGeometry
        let directory = try writtenTransformer(geometry)
        defer { try? FileManager.default.removeItem(at: directory.deletingLastPathComponent()) }
        let held = NFKMLXFlux3TransformerNet(geometry)
        try NFKMLXFlux3TransformerNet.loadWeights(into: held, from: directory, precision: .checkpoint, streamed: [])
        let unpacked = velocity(held)
        let linearCount = held.leafModules().flattened().filter { $0.1 is Linear }.count

        let packed = NFKMLXFlux3TransformerNet(geometry)
        try NFKMLXFlux3TransformerNet.loadWeights(into: packed, from: directory, precision: .checkpoint, streamed: [],
                                                  bits: 8, groupSize: 32)
        XCTAssertEqual(packed.leafModules().flattened().filter { $0.1 is QuantizedLinear }.count, linearCount,
                       "every linear layer packs")
        try NFKMLXQuantization.quantize(module: held, bits: 8, groupSize: 32)
        let output = velocity(packed)
        XCTAssertEqual(output.asArray(Float.self), velocity(held).asArray(Float.self),
                       "packing as it reads equals packing after the load")
        let similarity = cosine(output, unpacked)
        print("SEAM flux3 8-bit packed velocity against unpacked: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.999)

        let footprint = try NFKMLXFlux3TransformerNet.packedFootprint(directory: directory, precision: .checkpoint,
                                                                      bits: 8, groupSize: 32)
        XCTAssertLessThan(footprint.bytes, try NFKMLXReleaseWeights.weightBytes(inDirectory: directory))
        XCTAssertThrowsError(try NFKMLXFlux3TransformerNet.loadWeights(
            into: NFKMLXFlux3TransformerNet(geometry), from: directory, precision: .checkpoint, streamed: [1], bits: 8,
            groupSize: 32), "a packed transformer does not stream")
    }

    /// An encoder built only up to the deepest layer the conditioning reads, its last state left before the final
    /// norm, encodes exactly what the whole encoder encodes.
    func testATrimmedEncoderEncodesWhatTheWholeEncoderEncodes() throws {
        try requireMLXRuntime()
        var geometry = NFKMLXLanguageConfiguration(
            hiddenSize: 32, layerCount: 4, headCount: 4, keyValueHeadCount: 2, headDimensions: 8,
            intermediateSize: 64, vocabularySize: 128, ropeTheta: 5_000_000, rmsEpsilon: 1e-6,
            tiesWordEmbeddings: true, normalizesQueryAndKey: true, attentionBias: false)
        geometry.modelType = "qwen3_vl_text"
        MLXRandom.seed(3)
        let whole = NFKMLXLanguageNet(geometry)
        eval(whole)
        var trimmedGeometry = geometry
        trimmedGeometry.layerCount = 2
        let trimmed = NFKMLXLanguageNet(trimmedGeometry)
        try NFKMLXWeights.apply(whole.parameters().flattened().filter {
            NFKMLXLanguage.streamedLayer(ofModuleKey: $0.0).map { $0.layer < 2 } ?? true
        }, to: trimmed, verifyShapes: true)

        let tokens = [5, 9, 17, 33, 2, 64, 101]
        let expected = NFKMLXFlux3TextEncoder(decoder: whole, layers: [1, 2], padMultiple: 8).encode(tokens: tokens)
        let encoder = NFKMLXFlux3TextEncoder(decoder: trimmed, layers: [1, 2], padMultiple: 8)
        encoder.normalizesLastState = false
        let output = encoder.encode(tokens: tokens)
        XCTAssertEqual(output.asArray(Float.self), expected.asArray(Float.self))
        encoder.normalizesLastState = true
        XCTAssertNotEqual(encoder.encode(tokens: tokens).asArray(Float.self), expected.asArray(Float.self),
                          "the final norm on the deepest read state is what the trim leaves off")
    }

    func testAnEditReferenceTakesTheReleasesSizeUnderItsBudget() throws {
        let cases: [(Int, Int, Int, Int, Int)] = [(300, 200, 1, 288, 192), (4000, 3000, 1, 1152, 864),
                                                  (1000, 1000, 2, 704, 704), (5000, 30, 3, 4992, 32),
                                                  (48, 48, 10, 64, 64), (1024, 1024, 1, 1024, 1024),
                                                  (16, 3000, 1, 32, 3008)]
        for (width, height, count, expectedWidth, expectedHeight) in cases {
            let size = try NFKMLXFlux3PromptUpsampling.referenceSize(width: width, height: height, referenceCount: count)
            XCTAssertEqual(size.width, expectedWidth, "\(width)×\(height), \(count) references")
            XCTAssertEqual(size.height, expectedHeight, "\(width)×\(height), \(count) references")
        }
        XCTAssertThrowsError(try NFKMLXFlux3PromptUpsampling.referenceSize(width: 4020, height: 20, referenceCount: 1))
        XCTAssertTrue(NFKMLXFlux3PromptUpsampling.editScaffold(task: "i2i", request: "x")
            .hasSuffix("User request: x\nOutput the caption."))
        XCTAssertTrue(NFKMLXFlux3PromptUpsampling.editScaffold(task: "i2i_bbox", request: "x")
            .contains("User editing instruction: x\n"))
    }

    func testAnUpsamplerRequestCarriesReferencesExactlyWhenItIsAnEdit() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(#"{"t2i": "a", "t2i_bbox": "b", "i2i": "c", "i2i_bbox": "d"}"#.utf8)
            .write(to: directory.appendingPathComponent("system_prompts.json"))
        let upsampler = try NFKMLXFlux3PromptUpsampling(directoryURL: directory)
        XCTAssertThrowsError(try upsampler.upsampledPrompt(task: "i2i", text: "x", references: []))
        XCTAssertThrowsError(try upsampler.upsampledPrompt(task: "t2i", text: "x", references: [NSNull()]))
    }

    /// A text position is the same on the three rotary axes, so a multimodal pass's tables turn a text prompt as
    /// the decoder's own rotary turns it. After a prompt whose positions run ahead of its indices, a token turns at
    /// its index plus the cache's shift, as a whole pass over the same positions turns it; without the shift its
    /// distance to the cached keys changes, and so do its logits.
    func testTheHybridDecoderTurnsTextByItsTablesAsByItsPositions() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXHybridConfiguration(
            hiddenSize: 64, layerCount: 4, intermediateSize: 128, vocabularySize: 256, headCount: 4,
            keyValueHeadCount: 2, headDimensions: 32, ropeTheta: 10_000, partialRotaryFactor: 0.25,
            linearKeyHeadCount: 2, linearKeyHeadDimensions: 8, linearValueHeadCount: 4, linearValueHeadDimensions: 8)
        configuration.mropeSection = [2, 1, 1]
        MLXRandom.seed(41)
        let net = NFKMLXHybridLanguage.makeNet(configuration)
        eval(net)
        func table(_ positions: [Int]) -> (cos: MLXArray, sin: MLXArray) {
            NFKMLXQwen3VL.mropeCosSin(positionIds: [positions, positions, positions],
                                      headDimensions: configuration.rotaryDimensions, theta: configuration.ropeTheta,
                                      section: configuration.mropeSection)
        }
        func embedded(_ tokens: [Int]) -> MLXArray {
            net.model.embedTokens(MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count]))
        }
        let tokens = (0 ..< 12).map { ($0 * 37 + 5) % 256 }

        let tabled = NFKMLXHybridCache(configuration: configuration)
        let byTables = net.prefill(embeddings: embedded(tokens), rope: table(Array(tokens.indices)), cache: tabled,
                                   limit: 5)
        let byIndices = net.lastLogits(MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count]),
                                       cache: NFKMLXHybridCache(configuration: configuration))[0]
        XCTAssertLessThan(abs(byTables - byIndices).max().item(Float.self), 1e-4)

        // A prompt whose last nine positions sit 7 ahead of their indices, as the text after an image does.
        let shift = 7
        let positions = tokens.indices.map { $0 < 3 ? $0 : $0 + shift }
        let next = 3
        let whole = net.lastLogits(embeddings: embedded(tokens + [next]), rope: table(positions + [tokens.count + shift]),
                                   cache: NFKMLXHybridCache(configuration: configuration))[0]
        func continued(_ delta: Int) -> MLXArray {
            let cache = NFKMLXHybridCache(configuration: configuration)
            _ = net.prefill(embeddings: embedded(tokens), rope: table(positions), cache: cache)
            cache.ropeDelta = delta
            return net.lastLogits(MLXArray([Int32(next)]).reshaped([1, 1]), cache: cache)[0]
        }
        XCTAssertLessThan(abs(continued(shift) - whole).max().item(Float.self), 1e-4)
        XCTAssertGreaterThan(abs(continued(0) - whole).max().item(Float.self), 1e-3, "the shift moves the token")
    }
}
