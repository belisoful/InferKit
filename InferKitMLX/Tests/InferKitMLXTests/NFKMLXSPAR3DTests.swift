//
//  NFKMLXSPAR3DTests.swift
//  InferKitMLXTests
//

import CoreGraphics
import ImageIO
import InferKit
@testable import InferKitMLX
import MLX
import MLXNN
import XCTest

final class NFKMLXSPAR3DTests: XCTestCase {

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

    /// Stable Fast 3D's tiny reconstruction network, a one-layer 32-wide denoiser over 16 points, a one-block
    /// 16-wide point tokenizer, the tiny image tower, and a one-layer RENI++ field over three latents and a
    /// 4 × 8 map.
    private func tinyConfiguration() -> NFKMLXSPAR3DConfiguration {
        var reconstruction = NFKMLXSPAR3DConfiguration.releasedReconstruction
        reconstruction.imageSize = 28
        reconstruction.pretrainedPositionGrid = 3
        reconstruction.dinoWidth = 16
        reconstruction.dinoDepth = 1
        reconstruction.dinoHeads = 2
        reconstruction.dinoHidden = 32
        reconstruction.modulationWidth = 8
        reconstruction.planeSize = 8
        reconstruction.tokenWidth = 32
        reconstruction.latentCount = 3
        reconstruction.backboneBlocks = 1
        reconstruction.basicBlocks = 1
        reconstruction.heads = 2
        reconstruction.headDimensions = 16
        reconstruction.normGroups = 4
        reconstruction.upsampleLayers = 2
        reconstruction.upsampleFactor = 2
        reconstruction.planeChannels = 4
        reconstruction.decoderNeurons = 8
        reconstruction.clip = .tiny
        reconstruction.estimatorWidth = NFKMLXCLIPConfiguration.tiny.embedDimensions
        reconstruction.illuminationWidth = 8
        var configuration = NFKMLXSPAR3DConfiguration()
        configuration.reconstruction = reconstruction
        configuration.pointCount = 16
        configuration.denoiserWidth = 32
        configuration.denoiserLayers = 1
        configuration.denoiserHeads = 2
        configuration.pointTokenizerHeads = 2
        configuration.pointTokenizerHeadDimensions = 8
        configuration.pointTokenizerLayers = 1
        configuration.pointTokenizerGroups = 4
        configuration.environmentLatents = 3
        configuration.environmentWidth = 8
        configuration.environmentHeads = 2
        configuration.environmentLayers = 1
        configuration.environmentResolution = 4
        return configuration
    }

    private func envPath(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key)")
        }
        return URL(fileURLWithPath: path)
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        NFKMLXTripoSGFloors.cosine(NFKMLXTripoSGFloors.doubles(a), NFKMLXTripoSGFloors.doubles(b))
    }

    private func floats(_ a: MLXArray) -> [Float] { a.asType(.float32).reshaped([-1]).asArray(Float.self) }

    /// A disc of color on transparent black.
    private func disc(side: Int) -> [UInt8] {
        var rgba = [UInt8](repeating: 0, count: side * side * 4)
        let center = side / 2, radius = side * side / 12
        for y in 0 ..< side {
            for x in 0 ..< side where (x - center) * (x - center) + (y - center) * (y - center) < radius {
                let at = (y * side + x) * 4
                rgba[at] = UInt8(100 + x); rgba[at + 1] = UInt8(60 + y); rgba[at + 2] = 90; rgba[at + 3] = 255
            }
        }
        return rgba
    }

    /// The tiny model over networks built once and held.
    private func tinyModel(_ configuration: NFKMLXSPAR3DConfiguration, grid: NFKMLXTetrahedralGrid)
        -> (model: NFKMLXSPAR3DModel, points: NFKMLXSPAR3DPointDiffusionNet, reconstruction: NFKMLXSPAR3DNet) {
        let points = NFKMLXSPAR3DPointDiffusionNet(configuration)
        let reconstruction = NFKMLXSPAR3DNet(configuration)
        let estimators = NFKMLXSPAR3DEstimatorNet(configuration)
        let model = NFKMLXSPAR3DModel(configuration: configuration, grid: grid, resident: true,
                                      pointDiffusion: { points }, reconstruction: { reconstruction }, estimators: { estimators })
        return (model, points, reconstruction)
    }

    // MARK: - Structure

    func testAResidentModelLoadsEachStageOnceAndHoldsIt() throws {
        let configuration = tinyConfiguration()
        var loads = [0, 0, 0]
        let model = NFKMLXSPAR3DModel(configuration: configuration, grid: NFKMLXTetrahedralGrid.lattice(divisions: 2), resident: true,
                                      pointDiffusion: { loads[0] += 1; return NFKMLXSPAR3DPointDiffusionNet(configuration) },
                                      reconstruction: { loads[1] += 1; return NFKMLXSPAR3DNet(configuration) },
                                      estimators: { loads[2] += 1; return NFKMLXSPAR3DEstimatorNet(configuration) })
        try model.loadResident()
        try model.loadResident()
        XCTAssertEqual(loads, [1, 1, 1])
        XCTAssertEqual([model.pointDiffusion.isHeld, model.reconstruction.isHeld, model.estimators.isHeld], [true, true, true])
    }

    func testTheTinyNetworksRunEachSeamAtItsShape() throws {
        let configuration = tinyConfiguration()
        let diffusion = NFKMLXSPAR3DPointDiffusionNet(configuration)
        let images = MLXRandom.uniform(0 ..< 1, [1, 28, 28, 3], key: MLXRandom.key(3))
        let condition = diffusion.condition(images)
        XCTAssertEqual(condition.shape, [1, 5, 16], "the class token and four patches")
        let points = MLXRandom.normal([2, 16, 6], key: MLXRandom.key(4))
        let noise = diffusion.denoise(points, timesteps: [992, 992], condition: concatenated([condition, zeros(like: condition)], axis: 0))
        XCTAssertEqual(noise.shape, [2, 16, 6])

        let net = NFKMLXSPAR3DNet(configuration)
        let pointTokens = net.pointTokens(points[0 ..< 1])
        XCTAssertEqual(pointTokens.shape, [1, 16, 16])
        let triplane = net.triplaneTokens(imageTokens: net.imageTokens(images), pointTokens: pointTokens)
        XCTAssertEqual(triplane.shape, [1, 3 * 64, 32])
        let codes = net.sceneCodes(triplane)
        XCTAssertEqual(codes.shape, [1, 3, 16, 16, 4])
        let geometry = net.geometry(MLXRandom.uniform(-0.8 ..< 0.8, [8, 3], key: MLXRandom.key(5)), sceneCode: codes[0])
        eval(geometry.density)
        XCTAssertTrue(geometry.density.asArray(Float.self).allSatisfy { $0 > 0 }, "density is an exponential")

        let estimators = NFKMLXSPAR3DEstimatorNet(configuration)
        let masks = MLXRandom.uniform(0 ..< 1, [1, 28, 28, 1], key: MLXRandom.key(6))
        let materials = estimators.materials(images, masks: masks)
        eval(materials.roughness, materials.metallic)
        for value in [materials.roughness[0].item(Float.self), materials.metallic[0].item(Float.self)] {
            XCTAssertTrue(value >= 0 && value <= 1, "a beta mean and mode lie in 0...1")
        }
        let environment = estimators.illumination(triplane)
        eval(environment)
        XCTAssertEqual(environment.shape, [1, 4, 8, 3])
        XCTAssertTrue(environment.asArray(Float.self).allSatisfy { $0 > 0 }, "the radiance is an exponential")
    }

    func testTheReleaseKeyLayoutIsHeld() throws {
        let configuration = tinyConfiguration()
        let diffusion = Set(NFKMLXSPAR3DPointDiffusionNet(configuration).parameters().flattened().map(\.0))
        for expected in ["pdiff_camera_embedder.linear.weight", "pdiff_image_tokenizer.model.embeddings.position_embeddings",
                         "pdiff_backbone.cond_embed.0.weight", "pdiff_backbone.cond_embed.1.bias",
                         "pdiff_backbone.denoiser.time_embed.c_fc.weight", "pdiff_backbone.denoiser.time_embed.c_proj.bias",
                         "pdiff_backbone.denoiser.input_proj.weight", "pdiff_backbone.denoiser.ln_pre.weight",
                         "pdiff_backbone.denoiser.backbone.resblocks.0.attn.c_qkv.weight",
                         "pdiff_backbone.denoiser.backbone.resblocks.0.attn.c_proj.bias",
                         "pdiff_backbone.denoiser.backbone.resblocks.0.mlp.c_fc.weight",
                         "pdiff_backbone.denoiser.backbone.resblocks.0.ln_2.bias", "pdiff_backbone.denoiser.ln_post.bias",
                         "pdiff_backbone.denoiser.output_proj.weight"] {
            XCTAssertTrue(diffusion.contains(expected), expected)
        }
        let reconstruction = Set(NFKMLXSPAR3DNet(configuration).parameters().flattened().map(\.0))
        for expected in ["point_embedder.linear_in.weight", "point_embedder.linear_out.bias", "point_embedder.model.norm.weight",
                         "point_embedder.model.proj_in.weight", "point_embedder.model.proj_out.bias",
                         "point_embedder.model.transformer_blocks.0.norm1.weight",
                         "point_embedder.model.transformer_blocks.0.attn1.to_q.weight",
                         "point_embedder.model.transformer_blocks.0.attn1.to_out.0.bias",
                         "point_embedder.model.transformer_blocks.0.norm3.bias",
                         "point_embedder.model.transformer_blocks.0.ff.net.0.proj.weight",
                         "point_embedder.model.transformer_blocks.0.ff.net.2.weight",
                         "backbone.main_blocks.0.fuse_block_in.attn.wq.weight", "tokenizer.embeddings",
                         "post_processor.upsample.0.weight", "decoder.heads.density.0.weight"] {
            XCTAssertTrue(reconstruction.contains(expected), expected)
        }
        XCTAssertFalse(reconstruction.contains { $0.contains("attn1.to_q.bias") }, "the point attention's projections carry no bias")
        XCTAssertFalse(reconstruction.contains { $0.hasPrefix("point_embedder.") && $0.contains("attn2") },
                       "the point blocks have no cross-attention")
        let estimators = Set(NFKMLXSPAR3DEstimatorNet(configuration).parameters().flattened().map(\.0))
        for expected in ["image_estimator.model.visual.conv1.weight", "image_estimator.model.visual.conv1_alpha.weight",
                         "image_estimator.model.visual.transformer.resblocks.0.attn.in_proj_weight",
                         "image_estimator.model.visual.proj", "image_estimator.heads.roughness.shared.0.weight",
                         "image_estimator.heads.metallic.beta.2.bias", "global_estimator.layers.0.weight",
                         "global_estimator.layers.2.bias", "global_estimator.fc_latents.weight", "global_estimator.fc_rotations.bias",
                         "global_estimator.fc_scale.weight", "global_estimator.reni_env_map.sample_directions",
                         "global_estimator.reni_env_map.field.vn_proj_in.1.weight",
                         "global_estimator.reni_env_map.field.vn_invar.mlp.0.weight",
                         "global_estimator.reni_env_map.field.vn_invar.mlp.1.W",
                         "global_estimator.reni_env_map.field.vn_invar.mlp.1.U",
                         "global_estimator.reni_env_map.field.network.residual_projection.weight",
                         "global_estimator.reni_env_map.field.network.layers.0.mha.query.weight",
                         "global_estimator.reni_env_map.field.network.layers.0.mha.fc_out.bias",
                         "global_estimator.reni_env_map.field.network.layers.0.norm2.weight",
                         "global_estimator.reni_env_map.field.network.layers.0.fc.2.weight",
                         "global_estimator.reni_env_map.field.network.fc.bias"] {
            XCTAssertTrue(estimators.contains(expected), expected)
        }
        XCTAssertTrue(NFKMLXSPAR3D.droppedKey("pdiff_image_tokenizer.model.embeddings.mask_token"))
        XCTAssertTrue(NFKMLXSPAR3D.droppedKey("background.env_color"))
        XCTAssertTrue(NFKMLXSPAR3D.droppedKey("image_estimator.model.text_projection"))
        XCTAssertFalse(NFKMLXSPAR3D.droppedKey("image_estimator.model.visual.conv1_alpha.weight"))
    }

    func testEveryReleaseTensorLoadsIntoAStage() throws {
        let weights = try envPath("IK_VAL_SPAR3D").appendingPathComponent(NFKMLXSPAR3D.weightsFileName)
        let entries = try NFKMLXSafetensors.entries(inFile: weights)
        let configuration = NFKMLXSPAR3DConfiguration.released
        var held = [String: [Int]]()
        for (net, prefixes) in [(NFKMLXSPAR3DPointDiffusionNet(configuration) as Module, NFKMLXSPAR3D.pointDiffusionPrefixes),
                                (NFKMLXSPAR3DNet(configuration), NFKMLXSPAR3D.reconstructionPrefixes),
                                (NFKMLXSPAR3DEstimatorNet(configuration), NFKMLXSPAR3D.estimatorPrefixes)] {
            for (key, value) in net.parameters().flattened() {
                XCTAssertTrue(prefixes.contains(where: key.hasPrefix), key)
                held[key] = value.shape
            }
        }
        var read = Set<String>()
        for (key, entry) in entries where !NFKMLXSPAR3D.droppedKey(key) {
            var name = NFKSF3DBetaHead.moduleKey(key)
            if key.hasSuffix(".attn.in_proj.weight") { name = String(key.dropLast("in_proj.weight".count)) + "in_proj_weight" }
            if key.hasSuffix(".attn.in_proj.bias") { name = String(key.dropLast("in_proj.bias".count)) + "in_proj_bias" }
            XCTAssertNotNil(held[name], "\(key) has a place")
            if let shape = held[name], !key.hasSuffix("position_embeddings") {
                XCTAssertEqual(shape.reduce(1, *), entry.shape.reduce(1, *), key)
            }
            read.insert(name)
        }
        XCTAssertEqual(Set(held.keys).subtracting(read), [], "every module parameter is in the release")
    }

    // MARK: - Sampling

    func testTheScheduleIsTheSpacedSigmoidSchedule() throws {
        let schedule = NFKMLXSPAR3DSchedule()
        XCTAssertEqual(schedule.timesteps, Array(stride(from: 0, to: 1024, by: 32)))
        XCTAssertEqual(schedule.alphasCumprodPrevious[0], 1)
        XCTAssertTrue(zip(schedule.alphasCumprod, schedule.alphasCumprod.dropFirst()).allSatisfy { $0 > $1 }, "the signal falls")
        let record = try MLX.loadArrays(url: try envPath("IK_PARITY_SPAR3D"))
        // The record stores each float64 schedule as its int64 bit patterns: MLX's reader refuses F64.
        func doubles(_ key: String) throws -> [Double] {
            try XCTUnwrap(record[key], key).asArray(Int64.self).map { Double(bitPattern: UInt64(bitPattern: $0)) }
        }
        let timesteps = try XCTUnwrap(record["schedule.timestep_map"]).asArray(Int64.self).map(Int.init)
        XCTAssertEqual(schedule.timesteps, timesteps)
        for (name, ours) in [("schedule.alphas_cumprod", schedule.alphasCumprod),
                             ("schedule.alphas_cumprod_prev", schedule.alphasCumprodPrevious),
                             ("schedule.sqrt_recip_alphas_cumprod", schedule.sqrtRecipAlphasCumprod),
                             ("schedule.sqrt_recipm1_alphas_cumprod", schedule.sqrtRecipm1AlphasCumprod)] {
            let reference = try doubles(name)
            let worst = zip(ours, reference).map { abs($0 - $1) / abs($1) }.max() ?? .infinity
            NFKMLXTripoSGFloors.report("SPAR3D \(name): largest relative difference \(worst)")
            XCTAssertLessThanOrEqual(worst, 4e-16, name)
        }
    }

    func testTheBoxNormalizationCentersAndScalesThePositionsAndKeepsTheColors() {
        let points: [Float] = [0, 0, 0, 0.1, 0.2, 0.3,
                               2, 1, 4, 0.4, 0.5, 0.6]
        let normalized = NFKMLXSPAR3D.normalizedBox(points, count: 2, channels: 6)
        XCTAssertEqual(Array(normalized[0 ..< 3]), [-0.25, -0.125, -0.5])
        XCTAssertEqual(Array(normalized[6 ..< 9]), [0.25, 0.125, 0.5])
        XCTAssertEqual(Array(normalized[3 ..< 6]), [0.1, 0.2, 0.3])
        XCTAssertEqual(Array(normalized[9 ..< 12]), [0.4, 0.5, 0.6])
    }

    func testTheRotationsFollowTheReference() throws {
        let identity = NFKMLXSPAR3D.rotationFrom6D(MLXArray([Float(2), 0, 0, 0.5, 3, 0]).reshaped([1, 6]))
        XCTAssertEqual(floats(identity), [1, 0, 0, 0, 1, 0, 0, 0, 1], "the normalized columns of a frame along the axes")
        let output = floats(NFKMLXSPAR3D.outputRotation())
        let expected: [Float] = [0, -1, 0, 0, 0, 1, -1, 0, 0]
        XCTAssertTrue(zip(output, expected).allSatisfy { abs($0 - $1) < 1e-7 }, "\(output)")
    }

    func testTheTimestepAndDirectionEncodingsFollowTheirFormulas() {
        let embedding = floats(NFKMLXSPAR3D.timestepEmbedding([0, 10], width: 4))
        XCTAssertEqual(Array(embedding[0 ..< 4]), [1, 1, 0, 0])
        XCTAssertEqual(embedding[4], Float(cos(10.0)), accuracy: 1e-7)
        XCTAssertEqual(embedding[5], Float(cos(Double(Float(10) * Float(exp(-log(10000.0) / 2))))), accuracy: 1e-7)
        let encoded = floats(NFKMLXSPAR3D.nerfEncoding(MLXArray([Float(0.5), -1]).reshaped([1, 2])))
        XCTAssertEqual(encoded.count, 10)
        XCTAssertEqual(encoded[0], Float(sin(0.5)), accuracy: 1e-7)
        XCTAssertEqual(encoded[1], Float(sin(2.0)), accuracy: 1e-7)
        XCTAssertEqual(encoded[4], Float(cos(0.5)), accuracy: 1e-6)
        XCTAssertEqual(Array(encoded[8 ..< 10]), [0.5, -1], "the input follows")
        let directions = NFKMLXSPAR3D.sampleDirections(resolution: 4)
        XCTAssertEqual(directions.count, 4 * 8 * 3)
        for index in 0 ..< 32 {
            let v = directions[(index * 3) ..< (index * 3 + 3)]
            XCTAssertEqual(v.reduce(0) { $0 + $1 * $1 }, 1, accuracy: 1e-6)
        }
        XCTAssertGreaterThan(directions[2], 0, "the first row looks up")
    }

    func testAPointCloudTurnsIntoTheMeshFrameAndBack() throws {
        let points: [Float] = [1, 2, 3, 0.1, 0.2, 0.3, -1, 0.5, 0.25, 1, 0, 0.5]
        let cloud = try NFKMLXSPAR3D.pointCloud(points, channels: 6)
        XCTAssertEqual(cloud.count, 2)
        let position = cloud.position(at: 0)
        XCTAssertEqual([position.x, position.y, position.z], [2, 3, 1], "the export's (x, y, z) → (y, z, x)")
        XCTAssertEqual(try NFKMLXSPAR3D.referencePoints(cloud), points)
        let bare = try NFKPointCloud(positions: cloud.positions, normals: nil, colors: nil)
        XCTAssertThrowsError(try NFKMLXSPAR3D.referencePoints(bare), "the release conditions on colored points")
    }

    // MARK: - The run

    func testTheTinyRunBuildsAMeshFromItsPointsOrTheCallersOwn() throws {
        let configuration = tinyConfiguration()
        let (model, _, reconstruction) = tinyModel(configuration, grid: NFKMLXTetrahedralGrid.lattice(divisions: 12))
        let side = 40
        let rgba = disc(side: side)
        let given = (0 ..< configuration.pointCount).flatMap { index -> [Float] in
            let t = Float(index) / Float(configuration.pointCount)
            return [t - 0.5, 0.3 * sin(6 * t), 0.2, t, 0.5, 1 - t]
        }
        // The random network's density has no fixed scale; draw the surface at its median over the grid.
        let (color, _) = NFKMLXSPAR3D.conditioning(rgba: rgba, width: side, height: side, side: 28, foregroundRatio: 1.3, background: 0.5)
        let images = color.expandedDimensions(axis: 0)
        let tokens = reconstruction.triplaneTokens(imageTokens: reconstruction.imageTokens(images),
                                                   pointTokens: reconstruction.pointTokens(MLXArray(given).reshaped([1, -1, 6])))
        let grid = NFKMLXTetrahedralGrid.lattice(divisions: 12)
        let gridPoints = MLXArray(grid.vertices.map { $0 * 1.74 - 0.87 }).reshaped([grid.vertexCount, 3])
        let density = reconstruction.geometry(gridPoints, sceneCode: reconstruction.sceneCodes(tokens)[0]).density.asArray(Float.self).sorted()
        var options = NFKMLXSPAR3DOptions()
        options.threshold = density[density.count / 2]
        options.textureResolution = 64
        options.estimateIllumination = true
        let edited = try model.reconstruct(rgba: rgba, width: side, height: side, points: given, options: options)
        XCTAssertGreaterThan(edited.mesh.faceCount, 0)
        XCTAssertNotNil(edited.mesh.material?.baseColorTexture)
        XCTAssertEqual(try NFKMLXSPAR3D.referencePoints(edited.points), given, "the caller's points are the ones it conditioned on")
        XCTAssertEqual(edited.environmentMap?.count, 4 * 8 * 3)
        let map = try NFKMLXSPAR3DBackend.environmentImage(try XCTUnwrap(edited.environmentMap), width: 8, height: 4)
        let texels = try XCTUnwrap(map.dataProvider?.data as Data?).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        XCTAssertEqual([map.width, map.height, map.bitsPerPixel], [8, 4, 128])
        XCTAssertEqual(texels.enumerated().filter { $0.offset % 4 != 3 }.map(\.element), edited.environmentMap,
                       "the image holds the map's radiance texel for texel")

        let sampled = try model.reconstruct(rgba: rgba, width: side, height: side, points: nil, options: options)
        XCTAssertEqual(sampled.points.count, UInt(configuration.pointCount))
        let positions = try NFKMLXSPAR3D.referencePoints(sampled.points)
        let extents = (0 ..< 3).map { axis -> Float in
            let values = stride(from: axis, to: positions.count, by: 6).map { positions[$0] }
            return values.max()! - values.min()!
        }
        XCTAssertEqual(extents.max()!, 1, accuracy: 1e-6, "the sample's box is normalized")
        let colors = stride(from: 3, to: positions.count, by: 6).flatMap { positions[$0 ..< $0 + 3] }
        XCTAssertTrue(colors.allSatisfy { $0 >= 0 && $0 <= 1 }, "the clamp holds the colors in 0...1")
        let again = try model.reconstruct(rgba: rgba, width: side, height: side, points: nil, options: options)
        XCTAssertEqual(try NFKMLXSPAR3D.referencePoints(again.points), positions, "one seed draws one sample")
    }

    func testTheBackendReadsItsKeysAndRefusesAnUntypedCloud() throws {
        let configuration = tinyConfiguration()
        let backend = NFKMLXSPAR3DBackend(model: tinyModel(configuration, grid: NFKMLXTetrahedralGrid.lattice(divisions: 4)).model,
                                          identifier: NFKMLXSPAR3D.modelName)
        XCTAssertTrue(backend.supportedInputKeys.isSuperset(of: [NFKInputImage, NFKInputPointCloud]))
        XCTAssertTrue(backend.supportedOutputKeys.isSuperset(of: [NFKOutputMesh, NFKOutputPointCloud, NFKMLXSPAR3DOutputKey.environmentMap]))
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterGuidanceScale))
        let defaults = try NFKMLXSPAR3DBackend.options(from: NFKInferenceRequest(inputs: [:], parameters: [:]))
        XCTAssertEqual(defaults.threshold, 9.5)
        XCTAssertEqual(defaults.foregroundRatio, 1.3)
        XCTAssertEqual(defaults.guidanceScale, 3)
        let request = NFKInferenceRequest(inputs: [:], parameters: [NFKParameterGuidanceScale: 5, NFKParameterSeed: 7,
                                                                   NFKMLXStableFast3DParameterKey.foregroundRatio: 1.5])
        let options = try NFKMLXSPAR3DBackend.options(from: request)
        XCTAssertEqual(options.guidanceScale, 5)
        XCTAssertEqual(options.seed, 7)
        XCTAssertEqual(options.foregroundRatio, 1.5)
        XCTAssertThrowsError(try NFKMLXSPAR3DBackend.options(from: NFKInferenceRequest(inputs: [:], parameters: [NFKParameterGuidanceScale: Double.nan])))
        for refused: [String: Any] in [[NFKMLXStableFast3DParameterKey.foregroundRatio: 0.85], [NFKMLXStableFast3DParameterKey.foregroundRatio: 5],
                                       [NFKMLXStableFast3DParameterKey.threshold: "high"], [NFKParameterGuidanceScale: 101]] {
            XCTAssertThrowsError(try NFKMLXSPAR3DBackend.options(from: NFKInferenceRequest(inputs: [:], parameters: refused)), "\(refused)")
        }
        XCTAssertNoThrow(try NFKMLXSPAR3D.verifyFraming(rgba: disc(side: 16), width: 16, height: 16, foregroundRatio: 4))
        XCTAssertThrowsError(try NFKMLXSPAR3D.verifyFraming(rgba: disc(side: 16), width: 16, height: 16, foregroundRatio: 0.9))
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [:], parameters: [:])), "no image")
        let image = try NFKMLXImageBridge.cgImage(rgba: disc(side: 16), width: 16, height: 16, options: NFKMLXImageOptions())
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: image, NFKInputPointCloud: "points"],
                                                                               parameters: [:])))
    }

    func testABFloat16CastAndAPackedLoadReproduceTheStages() throws {
        let configuration = tinyConfiguration()
        let net = NFKMLXSPAR3DNet(configuration)
        let images = MLXRandom.uniform(0 ..< 1, [1, 28, 28, 3], key: MLXRandom.key(7))
        let points = MLXRandom.uniform(-0.5 ..< 0.5, [1, 16, 6], key: MLXRandom.key(8))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("spar3d-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXWeights.save(net, to: url)
        func codes(_ net: NFKMLXSPAR3DNet, _ type: DType = .float32) -> MLXArray {
            net.sceneCodes(net.triplaneTokens(imageTokens: net.imageTokens(images.asType(type)), pointTokens: net.pointTokens(points.asType(type))))
        }
        let reference = codes(net)
        let reloaded = codes(try NFKMLXSPAR3D.reconstructionNetwork(weightsURL: url, configuration: configuration))
        let half = codes(try NFKMLXSPAR3D.reconstructionNetwork(weightsURL: url, configuration: configuration, castingTo: .bfloat16), .bfloat16)
        let packed = codes(try NFKMLXSPAR3D.reconstructionNetwork(weightsURL: url, configuration: configuration, quantizationBits: 8, groupSize: 32))
        eval(reference, reloaded, half, packed)
        XCTAssertEqual(cosine(reference, reloaded), 1, accuracy: 1e-7, "a saved network reloads through the factory")
        XCTAssertGreaterThan(cosine(reference, half), 0.99)
        XCTAssertGreaterThan(cosine(reference, packed), 0.99)
        XCTAssertThrowsError(try NFKMLXSPAR3D.reconstructionNetwork(weightsURL: url, configuration: configuration, quantizationBits: 4, groupSize: 16))
    }

    // MARK: - The release

    private struct Release {
        let weights: URL
        let record: [String: MLXArray]
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
    }

    private func release() throws -> Release {
        let directory = try envPath("IK_VAL_SPAR3D")
        return Release(weights: directory.appendingPathComponent(NFKMLXSPAR3D.weightsFileName),
                       record: try MLX.loadArrays(url: try envPath("IK_PARITY_SPAR3D")))
    }

    /// `[…, 6, N]` from the record as the port's `[…, N, 6]`.
    private func channelsLast(_ x: MLXArray) -> MLXArray { x.swappedAxes(-1, -2) }

    func testTheFramingAndConditioningMatchTheRecord() throws {
        let release = try release()
        let plate = floats(try release.array("input_image")), alpha = floats(try release.array("input_alpha"))
        let side = Int(Double(alpha.count).squareRoot())
        var rgba = [UInt8](repeating: 0, count: side * side * 4)
        for pixel in 0 ..< side * side {
            for channel in 0 ..< 3 { rgba[pixel * 4 + channel] = UInt8(plate[pixel * 3 + channel] * 255) }
            rgba[pixel * 4 + 3] = UInt8(alpha[pixel] * 255)
        }
        let framed = NFKMLXStableFast3D.cropped(rgba: rgba, width: side, height: side) { $0 * 1.3 }
        let framedReference = floats(try release.array("framed"))
        XCTAssertEqual(framed.pixels.count, framedReference.count)
        let mismatched = zip(framed.pixels, framedReference).filter { (pair: (UInt8, Float)) -> Bool in
            let expected: Float = (pair.1 * 255).rounded()
            return Float(pair.0) != expected
        }.count
        XCTAssertEqual(mismatched, 0, "the crop is the reference's, byte for byte")
        let (color, mask) = NFKMLXSPAR3D.conditioning(rgba: rgba, width: side, height: side, side: 512, foregroundRatio: 1.3, background: 0.5)
        let colorGap = zip(floats(color), floats(try release.array("conditioning"))).map { abs($0 - $1) }.max() ?? .infinity
        let maskGap = zip(floats(mask), floats(try release.array("conditioning_mask"))).map { abs($0 - $1) }.max() ?? .infinity
        NFKMLXTripoSGFloors.report("SPAR3D conditioning: largest difference \(colorGap), mask \(maskGap)")
        XCTAssertLessThanOrEqual(colorGap, 1e-6)
        XCTAssertLessThanOrEqual(maskGap, 1e-6)
    }

    func testThePointDiffusionMatchesTheReferenceSeams() throws {
        let release = try release()
        let floors = try MLX.loadArrays(url: try envPath("IK_PARITY_SPAR3D_FLOOR_PDIFF"))
        let net = try NFKMLXSPAR3D.pointDiffusionNetwork(weightsURL: release.weights)
        let conditioning = try release.array("conditioning").reshaped([1, 512, 512, 3])
        try assertWithinTripoSGFloor("pdiff.camera_embedding", net.cameraEmbedding()[0], floors, release.record)
        let tokens = net.condition(conditioning)
        eval(tokens)
        try assertWithinTripoSGFloor("pdiff.image_tokens", tokens[0], floors, release.record)

        let recorded = try release.array("pdiff.image_tokens").expandedDimensions(axis: 0)
        let pair = concatenated([recorded, zeros(like: recorded)], axis: 0)
        let inputs = channelsLast(try release.array("steps.x"))
        let timesteps = try release.array("steps.t").asType(.int64).asArray(Int64.self).map(Float.init)
        var seams = [String: MLXArray]()
        var outputs = [MLXArray]()
        for call in 0 ..< inputs.dim(0) {
            let output = net.backbone(inputs[call], timesteps: Array(timesteps[(call * 2) ..< (call * 2 + 2)]), condition: pair,
                                      observe: call == 0 ? { name, value in eval(value); seams["call0." + name] = value } : nil)
            eval(output)
            outputs.append(channelsLast(output))
        }
        for name in ["call0.time_embed", "call0.cond_embed", "call0.input_proj", "call0.ln_pre", "call0.block0", "call0.block11",
                     "call0.block23", "call0.ln_post"] {
            try assertWithinTripoSGFloor(name, try XCTUnwrap(seams[name], name), floors, release.record)
        }
        try assertWithinTripoSGFloor("steps.out", stacked(outputs), floors, release.record)
    }

    func testTheGuidedChainMatchesTheReference() throws {
        let release = try release()
        let floors = try MLX.loadArrays(url: try envPath("IK_PARITY_SPAR3D_FLOOR_CHAIN"))
        let net = try NFKMLXSPAR3D.pointDiffusionNetwork(weightsURL: release.weights)
        let configuration = net.configuration
        var starts = [MLXArray](), previous = [MLXArray]()
        let shape = [1, configuration.pointCount, configuration.pointChannels]
        let sample = try NFKMLXSPAR3D.samplePoints(net: net, condition: try release.array("pdiff.image_tokens").expandedDimensions(axis: 0),
                                                   noise: channelsLast(try release.array("noise")), schedule: NFKMLXSPAR3DSchedule(),
                                                   guidanceScale: configuration.guidanceScale) { step in
            starts.append(self.channelsLast(MLXArray(step.start).reshaped(shape)))
            previous.append(self.channelsLast(MLXArray(step.previous).reshaped(shape)))
        }
        try assertWithinTripoSGFloor("steps.xstart", stacked(starts), floors, release.record)
        try assertWithinTripoSGFloor("steps.xprev", stacked(previous), floors, release.record)
        try assertWithinTripoSGFloor("samples", MLXArray(sample).reshaped([configuration.pointCount, 6]), floors, release.record)
        let normalized = NFKMLXSPAR3D.normalizedBox(sample, count: configuration.pointCount, channels: 6)
        try assertWithinTripoSGFloor("pc_cond", MLXArray(normalized).reshaped([configuration.pointCount, 6]), floors, release.record)
    }

    func testTheReconstructionMatchesTheReferenceSeams() throws {
        let release = try release()
        let floors = try MLX.loadArrays(url: try envPath("IK_PARITY_SPAR3D_FLOOR_MAIN"))
        let net = try NFKMLXSPAR3D.reconstructionNetwork(weightsURL: release.weights)
        let width = net.configuration.reconstruction.dinoWidth
        try assertWithinTripoSGFloor("camera_embedding", net.cameraEmbedding()[0], floors, release.record)
        let tokens = net.imageTokens(try release.array("conditioning").reshaped([1, 512, 512, 3]))
        eval(tokens)
        try assertWithinTripoSGFloor("image_tokens", tokens[0], floors, release.record)
        var seams = [String: MLXArray]()
        let pointTokens = net.pointTokens(try release.array("pc_cond").expandedDimensions(axis: 0)) { name, value in
            eval(value)
            seams["point." + name] = value[0]
        }
        eval(pointTokens)
        for name in ["point.linear_in", "point.block0", "point.block5", "point.block11"] {
            try assertWithinTripoSGFloor(name, try XCTUnwrap(seams[name], name), floors, release.record)
        }
        try assertWithinTripoSGFloor("point_tokens", pointTokens[0], floors, release.record)
        let triplane = net.triplaneTokens(imageTokens: try release.array("image_tokens").reshaped([1, -1, width]),
                                          pointTokens: try release.array("point_tokens").reshaped([1, -1, width]))
        eval(triplane)
        try assertWithinTripoSGFloor("triplane_tokens", triplane[0], floors, release.record)
        let codes = net.sceneCodes(try release.array("triplane_tokens").expandedDimensions(axis: 0))
        eval(codes)
        assertWithinTripoSGFloor("scene_codes", codes[0], recorded: try release.array("output"),
                                 exact: try NFKMLXTripoSGFloors.exact(floors, "scene_codes"))

        let grid = try NFKMLXTetrahedralGrid(contentsOf: try NFKMLXSPAR3D.releaseFiles(at: release.weights.deletingLastPathComponent()).grid)
        let configuration = net.configuration.reconstruction
        let span = 2 * configuration.radius
        let points = MLXArray(grid.vertices.map { $0 * span - configuration.radius }).reshaped([grid.vertexCount, 3])
        let sceneCode = try release.array("output")
        var density = [MLXArray](), offsets = [MLXArray]()
        var start = 0
        while start < grid.vertexCount {
            let end = min(start + (1 << 17), grid.vertexCount)
            let (d, o) = net.geometry(points[start ..< end], sceneCode: sceneCode)
            eval(d, o)
            density.append(d)
            offsets.append(o)
            start = end
        }
        try assertWithinTripoSGFloor("grid_density", concatenated(density), floors, release.record)
        try assertWithinTripoSGFloor("grid_vertex_offset", concatenated(offsets), floors, release.record)
        let recordedDensity = floats(try release.array("grid_density"))
        let surface = NFKMLXStableFast3DGeometry.surface(grid: grid, density: recordedDensity,
                                                         vertexOffsets: floats(try release.array("grid_vertex_offset")),
                                                         threshold: configuration.threshold,
                                                         resolution: configuration.gridResolution, radius: configuration.radius)
        let referenceFaces = try release.array("extracted_faces").asType(.int64).reshaped([-1]).asArray(Int64.self).map(UInt32.init)
        NFKMLXTripoSGFloors.report("SPAR3D surface: density \(recordedDensity.min() ?? .nan) to \(recordedDensity.max() ?? .nan), "
                                   + "\(recordedDensity.filter { $0 > configuration.threshold }.count) vertices inside, "
                                   + "\(surface.faces.count / 3) faces against the reference's \(referenceFaces.count / 3)")
        XCTAssertEqual(surface.faces, referenceFaces, "the extractor draws the reference's triangles in its order")
        let positionGap = zip(surface.positions, floats(try release.array("extracted_positions"))).map { abs($0 - $1) }.max() ?? .infinity
        XCTAssertLessThanOrEqual(positionGap, 1e-6, "the surface's positions")
    }

    func testTheEstimatorsMatchTheReference() throws {
        let release = try release()
        let floors = try MLX.loadArrays(url: try envPath("IK_PARITY_SPAR3D_FLOOR_ESTIMATORS"))
        let orders = try MLX.loadArrays(url: try envPath("IK_PARITY_SPAR3D_FLOOR_ESTIMATORS_ORDERS"))
        let net = try NFKMLXSPAR3D.estimatorNetwork(weightsURL: release.weights)
        let features = net.imageFeatures(try release.array("conditioning").reshaped([1, 512, 512, 3]),
                                         masks: try release.array("conditioning_mask").reshaped([1, 512, 512, 1]))
        eval(features)
        try assertWithinTripoSGFloor("clip.features", features[0], floors, release.record, orders: orders)
        let materials = net.materials(features: features)
        eval(materials.roughness, materials.metallic, materials.roughnessAlpha, materials.roughnessBeta,
             materials.metallicAlpha, materials.metallicBeta)
        for (name, value) in [("roughness", materials.roughness), ("roughness.alpha", materials.roughnessAlpha),
                              ("roughness.beta", materials.roughnessBeta), ("metallic.alpha", materials.metallicAlpha),
                              ("metallic.beta", materials.metallicBeta)] {
            try assertTripoSGScalarsWithinFloor(name, floats(value), floors, release.record, orders: orders)
        }
        XCTAssertEqual(floats(materials.metallic), [1], "both concentrations below one put the mode at one, as the reference's")

        let pooled = net.pooledPlanes(try release.array("triplane_tokens").expandedDimensions(axis: 0))
        eval(pooled)
        try assertWithinTripoSGFloor("reni.pooled", pooled[0], floors, release.record, orders: orders)
        let code = net.environmentCode(try release.array("reni.pooled").expandedDimensions(axis: 0))
        eval(code.latents, code.rotation, code.logScale)
        try assertWithinTripoSGFloor("reni.latents", code.latents[0], floors, release.record, orders: orders)
        try assertWithinTripoSGFloor("reni.rotation", code.rotation[0], floors, release.record, orders: orders)
        try assertTripoSGScalarsWithinFloor("reni.scale", floats(code.logScale), floors, release.record, orders: orders)
        let map = net.environmentMap(latents: try release.array("reni.latents").expandedDimensions(axis: 0),
                                     rotation: try release.array("reni.rotation").expandedDimensions(axis: 0),
                                     logScale: try release.array("reni.scale").reshaped([1, 1]))
        eval(map)
        try assertWithinTripoSGFloor("illumination", map[0], floors, release.record, orders: orders)

        let stored = net.illuminationEstimator.environmentMap.sampleDirections
        let computed = MLXArray(NFKMLXSPAR3D.sampleDirections(resolution: 64)).reshaped([-1, 3])
        let directionGap = zip(floats(stored), floats(computed)).map { abs($0 - $1) }.max() ?? .infinity
        NFKMLXTripoSGFloors.report("SPAR3D sample directions: largest difference from the formula \(directionGap)")
        XCTAssertLessThanOrEqual(directionGap, 1e-6, "the release stores the grid's directions")
    }

    func testTheLadderHoldsTheReleaseNearTheRecord() throws {
        let release = try release()
        let width = NFKMLXSPAR3DConfiguration.released.reconstruction.dinoWidth
        let imageTokens = try release.array("image_tokens").reshaped([1, -1, width])
        let points = try release.array("pc_cond").expandedDimensions(axis: 0)
        let reference = try release.array("output")
        func codes(_ net: NFKMLXSPAR3DNet, _ type: DType) -> MLXArray {
            let result = net.sceneCodes(net.triplaneTokens(imageTokens: imageTokens.asType(type), pointTokens: net.pointTokens(points.asType(type))))[0]
            eval(result)
            NFKMLXGPU.clearCache()
            return result
        }
        let halfCosine = cosine(codes(try NFKMLXSPAR3D.reconstructionNetwork(weightsURL: release.weights, castingTo: .bfloat16), .bfloat16), reference)
        let packedCosine = cosine(codes(try NFKMLXSPAR3D.reconstructionNetwork(weightsURL: release.weights, quantizationBits: 4), .float32), reference)
        NFKMLXTripoSGFloors.report("SPAR3D ladder: bfloat16 scene codes \(halfCosine), 4-bit scene codes \(packedCosine)")
        XCTAssertGreaterThan(halfCosine, 0.99)
        XCTAssertGreaterThan(packedCosine, 0.99)
    }

    func testTheReleaseRunsEndToEndThroughTheRegistry() throws {
        let release = try release()
        let directory = release.weights.deletingLastPathComponent()
        _ = try envPath("IK_VAL_SPAR3D")
        NFKMLXSPAR3D.register()
        let backend = try NFKMLXModelRegistry.backend(named: NFKMLXSPAR3D.modelName, weightsURL: directory,
                                                      options: [NFKModelLoadOptionResidency: NFKModelResidencyStaged])
        let plate = floats(try release.array("input_image")), alpha = floats(try release.array("input_alpha"))
        let side = Int(Double(alpha.count).squareRoot())
        var rgba = [UInt8](repeating: 0, count: side * side * 4)
        for pixel in 0 ..< side * side {
            for channel in 0 ..< 3 { rgba[pixel * 4 + channel] = UInt8(plate[pixel * 3 + channel] * 255) }
            rgba[pixel * 4 + 3] = UInt8(alpha[pixel] * 255)
        }
        let image = try NFKMLXImageBridge.cgImage(rgba: rgba, width: side, height: side, options: NFKMLXImageOptions())
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: image],
                                                                      parameters: [NFKMLXStableFast3DParameterKey.estimateIllumination: true]))
        let mesh = try XCTUnwrap(result.output(forKey: NFKOutputMesh) as? NFKMesh)
        let cloud = try XCTUnwrap(result.output(forKey: NFKOutputPointCloud) as? NFKPointCloud)
        let environment = try XCTUnwrap(result.output(forKey: NFKMLXSPAR3DOutputKey.environmentMap))
        XCTAssertEqual(CFGetTypeID(environment as CFTypeRef), CGImage.typeID)
        NFKMLXTripoSGFloors.report("SPAR3D end to end: \(mesh.faceCount) faces, \(cloud.count) points")
        XCTAssertGreaterThan(mesh.faceCount, 10_000)
        XCTAssertEqual(cloud.count, 512)
        let map = environment as! CGImage
        XCTAssertEqual([map.width, map.height, map.bitsPerComponent], [128, 64, 32])
        XCTAssertEqual(try XCTUnwrap(mesh.material).roughnessFactor, floats(try release.array("roughness"))[0], accuracy: 1e-3)

        // The sampler's noise is MLX's own; the record's points close the chain to the release's mesh.
        let recordPoints = try NFKMLXSPAR3D.pointCloud(floats(try release.array("pc_cond")), channels: 6)
        let edited = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: image, NFKInputPointCloud: recordPoints],
                                                                       parameters: [:]))
        let editedMesh = try XCTUnwrap(edited.output(forKey: NFKOutputMesh) as? NFKMesh)
        let releasedFaces = try release.array("released_faces").size / 3
        NFKMLXTripoSGFloors.report("SPAR3D end to end from the record's points: \(editedMesh.faceCount) faces against the release's \(releasedFaces)")
        XCTAssertEqual(Int(editedMesh.faceCount), releasedFaces, "the record's points give the release's surface")
    }
}
