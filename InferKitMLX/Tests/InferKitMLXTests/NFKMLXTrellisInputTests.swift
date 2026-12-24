//
//  NFKMLXTrellisInputTests.swift
//  InferKitMLXTests
//
//  What a TRELLIS request may carry, what a release holds against a memory budget, and where a named build
//  reads its files, over a tiny random pipeline and a placeholder release.
//

import XCTest
import CoreGraphics
import InferKit
import MLX
@testable import InferKitMLX

/// A release directory of the image release's geometry whose checkpoints are placeholder bytes. A pipeline
/// built from it plans its memory and reads no network until a stage runs.
struct NFKMLXTrellisPlaceholderRelease {
    let directory: URL
    var encoder: URL { directory.appendingPathComponent(NFKMLXTrellisFactory.encoderFileName) }

    /// Five checkpoints and DINOv2's, each of `checkpointBytes`.
    init(checkpointBytes: Int) throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("trellis-\(UUID().uuidString)")
        let flow: [String: Any] = ["model_channels": 1024, "cond_channels": 1024, "num_blocks": 24, "num_heads": 16, "in_channels": 8,
                                   "out_channels": 8, "mlp_ratio": 4, "pe_mode": "ape", "qk_rms_norm": true]
        let structure: [String: Any] = ["resolution": 16, "patch_size": 1]
        let latent: [String: Any] = ["resolution": 64, "patch_size": 2, "num_io_res_blocks": 2, "io_block_channels": [128]]
        let decoder: [String: Any] = ["model_channels": 768, "num_blocks": 12, "attn_mode": "swin", "window_size": 8,
                                      "representation_config": ["use_color": true]]
        let networks: [String: [String: Any]] = [
            "sparse_structure_flow_model": ["name": "SparseStructureFlowModel", "args": flow.merging(structure) { $1 }],
            "slat_flow_model": ["name": "SLatFlowModel", "args": flow.merging(latent) { $1 }],
            "slat_decoder_mesh": ["name": "SLatMeshDecoder", "args": decoder],
            "slat_decoder_gs": ["name": "SLatGaussianDecoder", "args": [String: Any]()],
            "sparse_structure_decoder": ["name": "SparseStructureDecoder", "args": [String: Any]()],
        ]
        let sampler: [String: Any] = ["name": "FlowEulerGuidanceIntervalSampler", "args": ["sigma_min": 1e-5],
                                      "params": ["steps": 25, "cfg_strength": 5.0, "cfg_interval": [0.5, 1.0], "rescale_t": 3.0]]
        let arguments: [String: Any] = [
            "models": Dictionary(uniqueKeysWithValues: networks.keys.map { ($0, "ckpts/\($0)") }),
            "sparse_structure_sampler": sampler, "slat_sampler": sampler,
            "slat_normalization": ["mean": [Double](repeating: 0, count: 8), "std": [Double](repeating: 1, count: 8)],
            "image_cond_model": "dinov2_vitl14_reg",
        ]
        try Self.write(["name": "TrellisImageTo3DPipeline", "args": arguments], to: directory.appendingPathComponent("pipeline.json"))
        for (name, configuration) in networks {
            let base = directory.appendingPathComponent("ckpts/\(name)")
            try Self.write(configuration, to: base.appendingPathExtension("json"))
            try Data(count: checkpointBytes).write(to: base.appendingPathExtension("safetensors"))
        }
        try Data(count: checkpointBytes).write(to: encoder)
    }

    func remove() { try? FileManager.default.removeItem(at: directory) }

    private static func write(_ json: [String: Any], to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: json).write(to: url)
    }

    /// A safetensors file of one half-precision tensor of `count` zeros.
    static func writeHalf(_ count: Int, to url: URL) throws {
        let entry: [String: Any] = ["dtype": "F16", "shape": [count], "data_offsets": [0, 2 * count]]
        let header = try JSONSerialization.data(withJSONObject: ["weight": entry])
        var data = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
        data.append(header)
        data.append(Data(count: 2 * count))
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
    }
}

final class NFKMLXTrellisInputTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func request(_ parameters: [String: Any], image: CGImage? = nil) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: image.map { [NFKInputImage: $0] } ?? [:], parameters: parameters)
    }

    /// A 16 × 16 transparent image with one opaque row of `extent` pixels.
    private func dot(extent: Int) throws -> CGImage {
        var rgba = [UInt8](repeating: 0, count: 16 * 16 * 4)
        for x in 5 ..< 5 + extent { rgba[(8 * 16 + x) * 4 + 3] = 255 }
        return try NFKMLXImageBridge.cgImage(rgba: rgba, width: 16, height: 16, options: NFKMLXImageOptions())
    }

    // MARK: - Requests

    func testTheOutputsAreTheNamedOnesAndAnythingElseIsRefused() throws {
        let key = NFKMLXTrellisParameterKey.outputs
        func outputs(_ value: Any) throws -> NFKMLXTrellisOutputs { try NFKMLXTrellisBackend.outputs(of: request([key: value])) }
        XCTAssertEqual(try NFKMLXTrellisBackend.outputs(of: request([:])), .all)
        XCTAssertEqual(try outputs([NFKOutputMesh]), .mesh)
        XCTAssertEqual(try outputs([NFKOutputGaussianSplats, NFKOutputMesh]), .all)
        let refused: [Any] = [NFKOutputMesh, [String](), [NFKOutputMesh, "radianceField"], [1]]
        for value in refused {
            XCTAssertThrowsError(try outputs(value), "\(value)") { error in
                XCTAssertTrue(error.localizedDescription.contains(key), error.localizedDescription)
            }
        }
    }

    func testAnUnreadableParameterAndAnObjectOfTwoPixelsAreRefusedBeforeTheRun() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXTrellisConfiguration()
        configuration.imageSize = 28
        let backend = NFKMLXTrellisFactory.backend(randomWeightsAt: configuration)
        XCTAssertThrowsError(try backend.runInference(for: request([NFKMLXTrellisParameterKey.latentSteps: "two"], image: dot(extent: 8)))) {
            XCTAssertTrue($0.localizedDescription.contains(NFKMLXTrellisParameterKey.latentSteps), $0.localizedDescription)
        }
        for extent in [1, 2] {
            XCTAssertThrowsError(try backend.runInference(for: request([:], image: dot(extent: extent)))) {
                XCTAssertTrue($0.localizedDescription.contains("at least 3"), $0.localizedDescription)
            }
        }
    }

    func testTheLeastObjectIsThreePixelsOnItsLongerSide() {
        func box(_ width: Int, _ height: Int) -> NFKTrellisImagePreparation.ObjectBox {
            NFKTrellisImagePreparation.cropBox(rgba: [UInt8](repeating: 255, count: width * height * 4), width: width, height: height)
        }
        XCTAssertThrowsError(try box(1, 1).verify())
        XCTAssertThrowsError(try box(2, 2).verify())
        XCTAssertNoThrow(try box(1, 3).verify())
        let prepared: [UInt8] = NFKTrellisImagePreparation.prepare(rgba: [UInt8](repeating: 255, count: 3 * 4), width: 1, height: 3, side: 8)
        XCTAssertEqual(prepared.count, 8 * 8 * 3)
    }

    // MARK: - Residency

    func testAStageThatDoesNotLoadAloneIsRefusedAndATotalPastTheBudgetStages() throws {
        try requireMLXRuntime()
        let mebibyte = 1 << 20
        let placeholder = try NFKMLXTrellisPlaceholderRelease(checkpointBytes: mebibyte)
        defer { placeholder.remove() }
        let release = try NFKMLXTrellisRelease(directoryURL: placeholder.directory, imageReleaseDirectoryURL: placeholder.directory)
        func resident(_ residency: NFKMLXResidency, bits: Int? = nil, budget: Int) throws -> Bool {
            try NFKMLXTrellisPipeline(release: release, encoderWeightsURL: placeholder.encoder, textEncoderDirectoryURL: nil,
                                      quantizationBits: bits, residency: residency, budget: budget).holdsStagesResident
        }
        // At float32 the five checkpoints hold 2 MiB each and DINOv2 1 MiB. Half of a budget this small is its reserve.
        XCTAssertTrue(try resident(.automatic, budget: 22 * mebibyte))
        XCTAssertFalse(try resident(.automatic, budget: 22 * mebibyte - 2))
        XCTAssertFalse(try resident(.staged, budget: 4 * mebibyte))
        for residency in [NFKMLXResidency.automatic, .staged] {
            XCTAssertThrowsError(try resident(residency, budget: 4 * mebibyte - 2)) { error in
                XCTAssertTrue(error.localizedDescription.contains("the structure flow alone needs"), error.localizedDescription)
            }
        }
        XCTAssertThrowsError(try resident(.staged, bits: 4, budget: 4 * mebibyte - 2), "the decoders are not packed") { error in
            XCTAssertTrue(error.localizedDescription.contains("the structure decoder alone needs"), error.localizedDescription)
        }
        XCTAssertFalse(try resident(.staged, budget: 0), "a machine that reports no budget stages")
        XCTAssertEqual(NFKMLXTrellisPipeline.packed(3200, bits: 4), 500, "4 bits a weight and a 64-bit scale and bias a group of 64")
        XCTAssertEqual(NFKMLXTrellisPipeline.packed(3200, bits: nil), 3200)
    }

    // MARK: - Files

    func testACompleteLocalReleaseBuildsWithoutTheHub() throws {
        try requireMLXRuntime()
        let placeholder = try NFKMLXTrellisPlaceholderRelease(checkpointBytes: 16)
        defer { placeholder.remove() }
        let cache = placeholder.directory.appendingPathComponent("cache")
        let files = try NFKMLXTrellisFactory.files(variant: .imageLarge, release: placeholder.directory, cacheDirectoryURL: cache)
        XCTAssertEqual(files.release, placeholder.directory)
        XCTAssertEqual(files.imageRelease, placeholder.directory)
        XCTAssertEqual(files.encoder?.path, placeholder.encoder.path)
        XCTAssertNil(files.textEncoder)
        XCTAssertFalse(FileManager.default.fileExists(atPath: cache.path), "nothing was looked for in the cache")
        XCTAssertEqual(try NFKMLXTrellisFactory.encoder(beside: placeholder.directory, cacheDirectoryURL: cache).path, placeholder.encoder.path)
    }

    // MARK: - Stages

    func testAStagedNetworkIsReleasedBeforeItsBuffersAreReturned() throws {
        try requireMLXRuntime()
        final class Network {}
        weak var released: Network?
        let stage = NFKTrellisStage<Network>(keepsResident: false) { Network() }
        let answer: Int = try stage.use { network in
            released = network
            return 7
        }
        XCTAssertEqual(answer, 7)
        XCTAssertNil(released)
        let resident = NFKTrellisStage<Network>(keepsResident: true) { Network() }
        let first: ObjectIdentifier = try resident.use { ObjectIdentifier($0) }
        XCTAssertEqual(try resident.use { ObjectIdentifier($0) }, first)
    }
}
