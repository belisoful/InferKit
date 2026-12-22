//
//  NFKMLXMIDI3DTests.swift
//  InferKitMLXTests
//
//  The structural tests run tiny configurations with random weights; each mechanism test also computes a
//  plausible wrong mechanism and asserts the port separates from it. The parity tests read the release
//  (IK_VAL_MIDI3D) and the oracle record (IK_PARITY_MIDI3D) from `run_reference.py midi3d`, and skip
//  without them.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXMIDI3DTests: XCTestCase {

    private let separationBar = 0.99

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

    // MARK: - Helpers

    /// A 32-wide transformer of 5 blocks over 6 latent tokens of 8 channels, whose block 1 shares a scene.
    private func tinyConfiguration(sharing: [Int] = [1]) -> NFKMLXTripoSGConfiguration {
        var configuration = NFKMLXTripoSGConfiguration()
        configuration.width = 32
        configuration.heads = 4
        configuration.layers = 5
        configuration.latentChannels = 8
        configuration.conditionWidth = 12
        configuration.secondConditionWidth = 16
        configuration.frequencies = 3
        configuration.autoencoderHeads = 2
        configuration.encoderWidth = 16
        configuration.encoderLayers = 1
        configuration.decoderWidth = 16
        configuration.decoderLayers = 2
        configuration.tokens = 6
        configuration.multiInstanceBlocks = sharing
        return configuration
    }

    private func randomize(_ module: Module, scale: Float, seed: UInt64) {
        MLXRandom.seed(seed)
        let drawn = module.parameters().flattened().sorted { $0.0 < $1.0 }.map { key, value in
            (key, MLXRandom.uniform(low: -scale, high: scale, value.shape))
        }
        module.update(parameters: ModuleParameters.unflattened(drawn))
        eval(module)
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.asType(.float32).reshaped([-1]).asArray(Float.self), y = b.asType(.float32).reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(x.count, y.count)
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0 ..< min(x.count, y.count) {
            dot += Double(x[i]) * Double(y[i]); na += Double(x[i]) * Double(x[i]); nb += Double(y[i]) * Double(y[i])
        }
        return dot / (na.squareRoot() * nb.squareRoot() + 1e-30)
    }

    private func maximumDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    /// Softmax attention of heads `[B, H, L, D]` over keys and values `[B, H, M, D]`.
    private func attention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
        let scale = 1 / Float(q.dim(-1)).squareRoot()
        return matmul(softmax(matmul(q, k.transposed(0, 1, 3, 2)) * scale, axis: -1, precise: true), v)
    }

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("NFKMLXMIDI3DTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    // MARK: - Multi-instance attention

    func testASharedRunAttendsOverEveryObjectsTokensInObjectOrder() throws {
        MLXRandom.seed(3)
        let (q, k, v) = (MLXRandom.normal([3, 2, 5, 4]) * 2, MLXRandom.normal([3, 2, 5, 4]) * 2, MLXRandom.normal([3, 2, 5, 4]))
        let output = NFKTripoSGAttention.grouped(q, keys: k, values: v, groups: [NFKMLXTripoSGInstanceGroup(count: 3, shared: true)])
        let joinedK = concatenated([k[0 ..< 1], k[1 ..< 2], k[2 ..< 3]], axis: 2)
        let joinedV = concatenated([v[0 ..< 1], v[1 ..< 2], v[2 ..< 3]], axis: 2)
        let expected = concatenated((0 ..< 3).map { attention(q[$0 ..< $0 + 1], joinedK, joinedV) }, axis: 0)
        let alone = attention(q, k, v)
        let (agreement, separation) = (cosine(output, expected), cosine(output, alone))
        XCTAssertGreaterThan(agreement, 0.99999, "shared run \(agreement)")
        XCTAssertLessThan(separation, separationBar, "control (each object alone) \(separation)")
    }

    func testEachGuidanceCopyIsItsOwnScene() throws {
        MLXRandom.seed(5)
        let (q, k, v) = (MLXRandom.normal([4, 2, 5, 4]) * 2, MLXRandom.normal([4, 2, 5, 4]) * 2, MLXRandom.normal([4, 2, 5, 4]))
        let groups = NFKMLXTripoSGInstanceGroup.scenes(objects: 2, copies: 2)
        XCTAssertEqual(groups, [NFKMLXTripoSGInstanceGroup(count: 2, shared: true), NFKMLXTripoSGInstanceGroup(count: 2, shared: true)])
        let output = NFKTripoSGAttention.grouped(q, keys: k, values: v, groups: groups)
        let shared = NFKMLXTripoSGInstanceGroup(count: 2, shared: true)
        let expected = concatenated([NFKTripoSGAttention.grouped(q[0 ..< 2], keys: k[0 ..< 2], values: v[0 ..< 2], groups: [shared]),
                                     NFKTripoSGAttention.grouped(q[2 ..< 4], keys: k[2 ..< 4], values: v[2 ..< 4], groups: [shared])],
                                    axis: 0)
        let oneScene = NFKTripoSGAttention.grouped(q, keys: k, values: v, groups: [NFKMLXTripoSGInstanceGroup(count: 4, shared: true)])
        let (agreement, separation) = (cosine(output, expected), cosine(output, oneScene))
        XCTAssertGreaterThan(agreement, 0.99999, "per-copy scenes \(agreement)")
        XCTAssertLessThan(separation, separationBar, "control (both copies one scene) \(separation)")
    }

    func testASeparateRunAttendsSampleBySample() throws {
        MLXRandom.seed(7)
        let (q, k, v) = (MLXRandom.normal([3, 2, 5, 4]), MLXRandom.normal([3, 2, 5, 4]), MLXRandom.normal([3, 2, 5, 4]))
        let groups = [NFKMLXTripoSGInstanceGroup(count: 2, shared: true), NFKMLXTripoSGInstanceGroup(count: 1, shared: false)]
        let output = NFKTripoSGAttention.grouped(q, keys: k, values: v, groups: groups)
        XCTAssertLessThan(maximumDifference(output[2 ..< 3], attention(q[2 ..< 3], k[2 ..< 3], v[2 ..< 3])), 1e-5)
    }

    func testOnlyTheMultiInstanceBlocksShareTheScene() throws {
        let configuration = tinyConfiguration(sharing: [1])
        let net = NFKMLXTripoSGTransformer(configuration)
        randomize(net, scale: 0.3, seed: 11)
        MLXRandom.seed(13)
        let latents = MLXRandom.normal([2, 6, 8]), t = MLXArray([Float(500), 500])
        let first = MLXRandom.normal([2, 1, 12]), second = MLXRandom.normal([2, 4, 16])
        func seams(_ transformer: NFKMLXTripoSGTransformer, groups: [NFKMLXTripoSGInstanceGroup]?) -> [String: MLXArray] {
            var recorded = [String: MLXArray]()
            let conditions = NFKTripoSGConditions(first: first, second: second, instanceGroups: groups)
            recorded["out"] = transformer.forward(latents, timestep: t, conditions: conditions) { name, value in
                if name == "block0" || name == "block1" {
                    recorded[name] = value
                }
            }
            return recorded
        }
        let scene = NFKMLXTripoSGInstanceGroup.scenes(objects: 2, copies: 1)
        let alone = seams(net, groups: nil), together = seams(net, groups: scene)
        XCTAssertEqual(maximumDifference(together["block0"]!, alone["block0"]!), 0, "block 0 reads each object alone")
        XCTAssertGreaterThan(maximumDifference(together["block1"]!, alone["block1"]!), 1e-3, "block 1 reads the scene")

        let unshared = NFKMLXTripoSGTransformer(tinyConfiguration(sharing: []))
        unshared.update(parameters: net.parameters())
        let ignored = seams(unshared, groups: scene)
        XCTAssertEqual(maximumDifference(ignored["out"]!, alone["out"]!), 0, "blocks outside the list read each object alone")
    }

    // MARK: - Preparation

    func testObjectsFollowAscendingLabelsOnWhite() {
        let rgb: [UInt8] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
        let labels: [UInt8] = [7, 0, 3, 7]
        let objects = NFKMIDI3DPreparation.objects(rgb: rgb, labels: labels, width: 2, height: 2)
        XCTAssertEqual(objects.map(\.label), [3, 7])
        XCTAssertEqual(objects[0].mask, [0, 0, 255, 0])
        XCTAssertEqual(objects[0].rgb, [255, 255, 255, 255, 255, 255, 70, 80, 90, 255, 255, 255])
        XCTAssertEqual(objects[1].mask, [255, 0, 0, 255])
        XCTAssertEqual(objects[1].rgb, [10, 20, 30, 255, 255, 255, 255, 255, 255, 100, 110, 120])
    }

    func testTheMaskResizesByTorchsNearestWithoutACrop() {
        // 3 → 4: scale 0.75, sources floor(0, 0.75, 1.5, 2.25) = 0, 0, 1, 2.
        let mask: [UInt8] = [255, 0, 255,
                             0, 255, 0,
                             0, 0, 255]
        let resized = NFKMIDI3DPreparation.maskChannel(mask, width: 3, height: 3, side: 4)
        let rows: [[Float]] = [[1, 1, 0, 1], [1, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]
        XCTAssertEqual(resized, rows.flatMap { $0 })
    }

    func testTheProcessorsResizeTheShortestEdgeAndCropTheCenter() {
        let processor = NFKMIDI3DPreparation.dinoProcessor
        XCTAssertEqual(processor.resizedSize(width: 1024, height: 768).width, 682)
        XCTAssertEqual(processor.resizedSize(width: 1024, height: 768).height, 512)
        XCTAssertEqual(processor.resizedSize(width: 300, height: 700).height, 1194)
        let clip = NFKMIDI3DPreparation.clipProcessor
        let white = [UInt8](repeating: 255, count: 240 * 224 * 3)
        let values = clip.pixelValues(rgb: white, width: 240, height: 224)
        XCTAssertEqual(values.count, 224 * 224 * 3)
        XCTAssertEqual(values[0], (1 - 0.48145466) / 0.26862954, accuracy: 1e-6)
        XCTAssertEqual(values[2], (1 - 0.40821073) / 0.27577711, accuracy: 1e-6)
    }

    func testPaddingGrowsAboutTheCenterThenSquaresAtTheBottomRight() {
        // An object touching the left border of a 10 × 6 image: rows 1…4, columns 0…9.
        var labels = [UInt8](repeating: 0, count: 60)
        for y in 1 ... 4 {
            for x in 0 ..< 10 {
                labels[y * 10 + x] = 1
            }
        }
        let rgb = [UInt8](repeating: 9, count: 180)
        let padded = NFKMIDI3DPreparation.padded(rgb: rgb, labels: labels, width: 10, height: 6)
        // Rows measure against width / 2 = 5: 8; columns against height / 2 = 3: 12. Extent 12 > 8 and > 4.8.
        XCTAssertEqual(padded.width, 15)
        XCTAssertEqual(padded.height, 15)
        XCTAssertEqual(padded.labels[(1 + 4) * 15 + 2], 1, "offset (15 − 10) // 2 = 2 across, (15 − 6) // 2 = 4 down")
        XCTAssertEqual(padded.labels[(1 + 4) * 15 + 1], 0)
        XCTAssertEqual(padded.rgb[0], 255)
        XCTAssertEqual(NFKMIDI3DPreparation.floorDivide(-5, 2), -3)
    }

    // MARK: - Surface

    func testTheFloatAxisEndsAtItsBoundAndStepsInFloat() {
        let axis = NFKMIDI3DSurface.floatAxis(from: -0.3, to: 0.7, count: 5)
        let step = (Float(0.7) - Float(-0.3)) / 4
        XCTAssertEqual(axis.first, -0.3)
        XCTAssertEqual(axis.last, 0.7)
        XCTAssertEqual(axis[3], Float(3) * step + Float(-0.3))
        let double = NFKMIDI3DSurface.doubleAxis(from: -1.005, to: 1.005, count: 3)
        XCTAssertEqual(double, [Float(-1.005), 0, Float(1.005)])
    }

    func testTheBoxMeanCountsOnlyTheCellsInsideTheCube() {
        let side = 4
        let smoothed = NFKMIDI3DSurface.smoothed([Float](repeating: 27, count: side * side * side), side: side)
        XCTAssertEqual(smoothed[0], 8, accuracy: 1e-5, "a corner reads 8 of its 27 cells")
        XCTAssertEqual(smoothed[1], 12, accuracy: 1e-5, "an edge reads 12")
        XCTAssertEqual(smoothed[(1 * side + 1) * side], 18, accuracy: 1e-5, "a face reads 18")
        XCTAssertEqual(smoothed[(1 * side + 1) * side + 1], 27, accuracy: 1e-5)
    }

    func testTheProgressiveExtractionBoundsASphereAndWindsItOutward() throws {
        let radius: Float = 0.4
        var reads = 0
        let extracted = try NFKMIDI3DSurface.extract(octreeDepth: 4) { points in
            reads += 1
            return sqrt((points * points).sum(axis: -1)) - radius
        }
        XCTAssertEqual(reads, 2, "17³ points read in one chunk, twice")
        let box = extracted.box, spacing = 2.01 / 16
        XCTAssertTrue(box.isFloat)
        for axis in 0 ..< 3 {
            XCTAssertLessThan(abs(box.high[axis] - Double(radius + 0.05)), spacing)
            XCTAssertLessThan(abs(box.low[axis] + Double(radius + 0.05)), spacing)
        }
        let positions = extracted.mesh.positions.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let triangles = extracted.mesh.indices.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        XCTAssertFalse(triangles.isEmpty)
        func point(_ i: UInt32) -> SIMD3<Float> { SIMD3(positions[Int(i) * 3], positions[Int(i) * 3 + 1], positions[Int(i) * 3 + 2]) }
        var volume: Float = 0
        for t in stride(from: 0, to: triangles.count, by: 3) {
            let (a, b, c) = (point(triangles[t]), point(triangles[t + 1]), point(triangles[t + 2]))
            let normal = SIMD3(b.y * c.z - b.z * c.y, b.z * c.x - b.x * c.z, b.x * c.y - b.y * c.x)
            volume += (a * normal).sum() / 6
        }
        XCTAssertGreaterThan(volume, 0, "counter-clockwise from outside encloses a positive volume")
    }

    func testAnEmptyObjectReadsTheBoxTheObjectBeforeItRead() throws {
        let previous = NFKMIDI3DSurface.Box(low: SIMD3(repeating: -0.2), high: SIMD3(repeating: 0.3), isFloat: true)
        var boxes = [MLXArray]()
        _ = try? NFKMIDI3DSurface.extract(octreeDepth: 2, previous: previous) { points in
            boxes.append(points)
            return MLXArray.ones([points.dim(0)])
        }
        XCTAssertEqual(boxes.count, 2)
        XCTAssertEqual(boxes[1].min().item(Float.self), -0.2, accuracy: 1e-7)
        XCTAssertEqual(boxes[1].max().item(Float.self), 0.3, accuracy: 1e-7)
    }

    func testTheMergedMeshRenumbersEachObjectPastTheVerticesBeforeIt() throws {
        let a = try NFKTripoSGSurface.mesh(positions: [0, 0, 0, 1, 0, 0, 0, 1, 0], triangles: [0, 1, 2])
        let b = try NFKTripoSGSurface.mesh(positions: [0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1], triangles: [0, 1, 2, 1, 3, 2])
        let merged = try NFKMLXMIDI3DPipeline.merged([a, b])
        let triangles = merged.indices.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
        XCTAssertEqual(triangles, [0, 1, 2, 3, 4, 5, 4, 6, 5])
        XCTAssertEqual(merged.positions.count, 7 * 3 * MemoryLayout<Float>.size)
    }

    // MARK: - Pipeline

    func testARandomSceneSamplesEveryObjectAndExtractsEachMesh() throws {
        let configuration = tinyConfiguration(sharing: [1, 2])
        let clip = NFKMLXMIDI3DImageEncoderConfiguration(
            tower: NFKMLXWanAnimateImageEncoderConfiguration(hiddenSize: 16, layers: 1, heads: 2, intermediateSize: 32, imageSize: 224,
                                                             patchSize: 56, layerNormEps: 1e-5, quickGELU: true),
            projectionWidth: 12)
        var dino = NFKMLXDinov2Configuration()
        dino.width = 16
        dino.depth = 1
        dino.heads = 2
        dino.patchSize = 128
        dino.imageSize = 512
        dino.channels = 7
        let pipeline = NFKMLXMIDI3DPipeline(randomAt: configuration, imageEncoder: clip, dinov2: dino)
        let condition = try pipeline.condition(clipPixels: MLXRandom.normal([2, 224, 224, 3]), dinoPixels: MLXRandom.normal([2, 512, 512, 7]))
        XCTAssertEqual(condition.embedding.shape, [2, 1, 12])
        XCTAssertEqual(condition.tokens.shape, [2, 17, 16])
        var sampling = NFKMLXTripoSGSampling.base
        sampling.steps = 2
        let latents = try pipeline.sample(noise: pipeline.noise(seed: 1, objects: 2), condition: condition, sampling: sampling)
        XCTAssertEqual(latents.shape, [2, 6, 8])
        XCTAssertThrowsError(try pipeline.sample(noise: pipeline.noise(seed: 1, objects: 3), condition: condition))
    }

    // MARK: - Release reader

    private let index: [String: Any] = [
        "_class_name": "MIDIPipeline", "_diffusers_version": "0.32.2",
        "feature_extractor_1": ["transformers", "CLIPImageProcessor"], "feature_extractor_2": ["transformers", "BitImageProcessor"],
        "image_encoder_1": ["transformers", "CLIPVisionModelWithProjection"], "image_encoder_2": ["transformers", "Dinov2Model"],
        "scheduler": ["midi.schedulers.scheduling_rectified_flow", "RectifiedFlowScheduler"],
        "transformer": ["midi.models.transformers.triposg_transformer", "TripoSGDiTModel"],
        "vae": ["midi.models.autoencoders.autoencoder_kl_triposg", "TripoSGVAEModel"],
    ]
    private let transformer: [String: Any] = [
        "_class_name": "TripoSGDiTModel", "_diffusers_version": "0.32.2", "cross_attention_2_dim": 1024, "cross_attention_dim": 768,
        "in_channels": 64, "num_attention_heads": 16, "num_layers": 21, "width": 2048,
    ]
    private let vae: [String: Any] = [
        "_class_name": "TripoSGVAEModel", "_diffusers_version": "0.32.2", "embed_frequency": 8, "embed_include_pi": false,
        "embedding_type": "frequency", "in_channels": 3, "latent_channels": 64, "num_attention_heads": 8, "num_layers_decoder": 16,
        "num_layers_encoder": 8, "width_decoder": 1024, "width_encoder": 512,
    ]
    private let scheduler: [String: Any] = [
        "_class_name": "RectifiedFlowScheduler", "_diffusers_version": "0.32.2", "num_train_timesteps": 1000, "shift": 2,
        "use_dynamic_shifting": false,
    ]
    private func processor(clip: Bool) -> [String: Any] {
        let edge = clip ? 224 : 512
        return [
            "crop_size": ["height": edge, "width": edge], "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
            "do_rescale": true, "do_resize": true, "resample": 3, "rescale_factor": 0.00392156862745098,
            "image_mean": clip ? [0.48145466, 0.4578275, 0.40821073] : [0.485, 0.456, 0.406],
            "image_std": clip ? [0.26862954, 0.26130258, 0.27577711] : [0.229, 0.224, 0.225],
            "image_processor_type": clip ? "CLIPImageProcessor" : "BitImageProcessor", "size": ["shortest_edge": edge],
        ]
    }
    private let clipConfig: [String: Any] = [
        "architectures": ["CLIPVisionModelWithProjection"], "attention_dropout": 0.0, "dropout": 0.0, "hidden_act": "quick_gelu",
        "hidden_size": 1024, "image_size": 224, "initializer_factor": 1.0, "initializer_range": 0.02, "intermediate_size": 4096,
        "layer_norm_eps": 1e-05, "model_type": "clip_vision_model", "num_attention_heads": 16, "num_channels": 3,
        "num_hidden_layers": 24, "patch_size": 14, "projection_dim": 768, "torch_dtype": "bfloat16",
    ]
    private let dinoConfig: [String: Any] = [
        "apply_layernorm": true, "architectures": ["Dinov2Model"], "hidden_act": "gelu", "hidden_size": 1024, "image_size": 518,
        "layer_norm_eps": 1e-06, "layerscale_value": 1.0, "mlp_ratio": 4, "model_type": "dinov2", "num_attention_heads": 16,
        "num_channels": 7, "num_hidden_layers": 24, "patch_size": 14, "qkv_bias": true, "use_swiglu_ffn": false,
    ]

    private func release(edits: [String: [String: Any]] = [:]) throws -> URL {
        let directory = try temporaryDirectory()
        var files: [String: [String: Any]] = [
            "model_index.json": index, "transformer/config.json": transformer, "vae/config.json": vae,
            "scheduler/scheduler_config.json": scheduler, "feature_extractor_1/preprocessor_config.json": processor(clip: true),
            "feature_extractor_2/preprocessor_config.json": processor(clip: false), "image_encoder_1/config.json": clipConfig,
            "image_encoder_2/config.json": dinoConfig,
        ]
        files.merge(edits) { $1 }
        for (path, json) in files {
            let url = directory.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: json).write(to: url)
        }
        return directory
    }

    private func assertRefused(_ edits: [String: [String: Any]], _ reason: String) throws {
        let directory = try release(edits: edits)
        defer { try? FileManager.default.removeItem(at: directory) }
        XCTAssertThrowsError(try NFKMLXMIDI3DRelease(directoryURL: directory), reason)
    }

    func testTheReaderReadsTheRelease() throws {
        let directory = try release()
        defer { try? FileManager.default.removeItem(at: directory) }
        let release = try NFKMLXMIDI3DRelease(directoryURL: directory)
        XCTAssertEqual(release.configuration.conditionWidth, 768)
        XCTAssertEqual(release.configuration.secondConditionWidth, 1024)
        XCTAssertEqual(release.configuration.tokens, 2048)
        XCTAssertEqual(release.configuration.multiInstanceBlocks, [8, 9, 10, 11, 12])
        XCTAssertEqual(release.sampling.shift, 2)
        XCTAssertEqual(release.dinov2.channels, 7)
        XCTAssertEqual(release.imageEncoder.projectionWidth, 768)
        XCTAssertTrue(release.imageEncoder.tower.quickGELU)
    }

    func testTheReaderRefusesWhatThePortDoesNotRead() throws {
        var other = index
        other["_class_name"] = "TripoSGPipeline"
        try assertRefused(["model_index.json": other], "another pipeline")
        var threeChannels = dinoConfig
        threeChannels["num_channels"] = 3
        try assertRefused(["image_encoder_2/config.json": threeChannels], "a DINOv2 without the scene and mask")
        var bilinear = processor(clip: true)
        bilinear["resample"] = 2
        try assertRefused(["feature_extractor_1/preprocessor_config.json": bilinear], "another resample")
        var projection = clipConfig
        projection["projection_dim"] = 512
        try assertRefused(["image_encoder_1/config.json": projection], "a projection the transformer does not read")
        var unknown = transformer
        unknown["use_cross_attention_2"] = false
        try assertRefused(["transformer/config.json": unknown], "a field the port does not read")
    }
}
