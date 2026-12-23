//
//  NFKMLXRawReleaseTests.swift
//  InferKitMLXTests
//
//  The catalog's `requiresConversion` flags held to the published files. A source the catalog lists as
//  loading directly builds its backend, through its own registry name, from the file its publisher
//  serves. The inventory of flagged sources needs no weights; the loads need MLX's Metal library and
//  the raw files `IK_RAW_*` name.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXRawReleaseTests: XCTestCase {

    override func tearDown() {
        // Clearing the cache reaches MLX's runtime, which needs a Metal library it can find.
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    /// The sources whose published files InferKit does not load as served, or that no test has loaded, each
    /// with the reason.
    private static let needingConversion: [String: String] = [
        "allin1": "the converter adds madmom's filterbank, which the checkpoint does not hold",
        "basic-pitch": "ONNX",
        "deepfilternet3": "the checkpoint is inside a zip",
        "hft-transformer": "the checkpoint is inside a zip",
        "raft": "the checkpoint is inside a zip",
        "rife-v4": "no test has loaded the published file, which has no download address",
        "rife-v4-clip": "no test has loaded the published file, which has no download address",
        "sam3.1": "the facebook/sam3 layout, not the transformers layout",
        "sgmse": "the converter applies the moving-average weights",
        "siglip2-giant-opt-patch16-256": "sharded",
        "siglip2-giant-opt-patch16-384": "sharded",
        "storm": "the converter applies the moving-average weights",
        "taesd": "the encoder and decoder are separate files",
        "u2netp": "no test has loaded the published file, which has no download address",
    ]

    /// The measured descriptors, whose files carry the published byte counts.
    private static let descriptors = NFKMLXModelDescriptors.modelDescriptors()

    private func source(_ name: String) throws -> NFKModelSource {
        let descriptor = try XCTUnwrap(Self.descriptors.first { $0.identifier == name }, name)
        return try XCTUnwrap(descriptor.defaultVariant?.source, name)
    }

    func testOnlySourcesThatNeedAConverterAreFlagged() {
        let flagged = Self.descriptors.filter { descriptor in
            descriptor.variants.contains { $0.source?.requiresConversion == true }
        }
        XCTAssertEqual(Set(flagged.map(\.identifier)), Set(Self.needingConversion.keys))
    }

    /// Builds each of `names` from the raw file under `key`, after checking the file is the one the
    /// catalog serves and that `convertedKey`'s tensors are the raw file's own. `rename` maps a
    /// checkpoint name onto the converted file's name.
    private func assertTheRawReleaseLoads(_ names: [String], _ key: String, converted convertedKey: String? = nil,
                                          rename: (String) -> String = { $0 },
                                          file: StaticString = #filePath, line: UInt = #line) throws {
        try XCTSkipIf(names.contains(where: NFKMLXSupportLevels.isRetired),
                      "retired by support level: \(names); set IK_TEST_RETIRED=1 to run it")
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
        let raw = try path(key)
        NFKMLXReferenceModels.registerAll()
        for name in names {
            let source = try source(name)
            XCTAssertFalse(source.requiresConversion, name, file: file, line: line)
            if let published = source.files.first(where: { $0.role == NFKModelFileRoleWeights })?.byteCount {
                let attributes = try FileManager.default.attributesOfItem(atPath: raw.path)
                XCTAssertEqual(attributes[.size] as? Int64, published.int64Value, "\(name): not the file the catalog serves",
                               file: file, line: line)
            }
            XCTAssertNoThrow(try NFKMLXModelRegistry.backend(named: name, weightsURL: raw), name, file: file, line: line)
            NFKMLXGPU.clearCache()
        }
        guard let convertedKey else { return }
        try assertTensors(of: raw, cover: try path(convertedKey), rename: rename, file: file, line: line)
    }

    private func path(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key) in ~/.inferkit-validation.json (Tools/validation-assets/fetch.py)")
        }
        return URL(fileURLWithPath: path)
    }

    private func assertTensors(of raw: URL, cover converted: URL, rename: (String) -> String,
                               file: StaticString, line: UInt) throws {
        let released = try NFKMLXWeights.loadCheckpoint(url: raw).arrays
        let renamed = Dictionary(released.map { (rename($0.key), $0.value) }, uniquingKeysWith: { first, _ in first })
        for (name, expected) in try loadArrays(url: converted) {
            guard let array = renamed[name] else {
                XCTFail("the raw release has no \(name)", file: file, line: line)
                continue
            }
            guard array.shape == expected.shape else {
                XCTFail("\(name): the raw release holds \(array.shape), the converted file \(expected.shape)",
                        file: file, line: line)
                continue
            }
            let difference = (array.asType(.float32) - expected.asType(.float32)).abs().max()
            XCTAssertEqual(difference.item(Float.self), 0, "\(name) differs", file: file, line: line)
        }
    }

    /// Holds a load to the shapes `net` declares. A loader adopts a tensor of another shape silently, so a
    /// release without a converted counterpart is checked here.
    private func assertTheLoadKeepsTheShapes<Net: Module>(of net: Net, _ key: String, load: (Net, URL) throws -> Void,
                                                          file: StaticString = #filePath, line: UInt = #line) throws {
        let declared = net.parameters().flattened().map { ($0.0, $0.1.shape) }
        try load(net, try path(key))
        let loaded = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1.shape) })
        for (name, shape) in declared {
            XCTAssertEqual(loaded[name], shape, name, file: file, line: line)
        }
    }

    private func assertSAM21Loads(_ name: String, _ variant: NFKMLXSAM2Variant, _ key: String,
                                  file: StaticString = #filePath, line: UInt = #line) throws {
        try assertTheRawReleaseLoads([name, name + "-video"], key, file: file, line: line)
        try assertTheLoadKeepsTheShapes(of: NFKMLXSAM2.makeTracker(variant: variant, release: .sam21), key,
                                        load: { try NFKMLXSAM2.loadWeights(into: $0, from: $1) }, file: file, line: line)
    }

    // MARK: - Upscaling and restoration

    func testRealESRGANx4() throws {
        try assertTheRawReleaseLoads(["real-esrgan-x4"], "IK_RAW_REALESRGAN", converted: "IK_VAL_REALESRGAN")
    }

    func testRealESRGANx2() throws {
        try assertTheRawReleaseLoads(["real-esrgan-x2"], "IK_RAW_REALESRGAN_X2PLUS")
        try assertTheLoadKeepsTheShapes(of: NFKRealESRGANNet(blocks: 23, scale: 2), "IK_RAW_REALESRGAN_X2PLUS",
                                        load: { try NFKMLXRealESRGAN.loadWeights(into: $0, from: $1) })
    }

    func testRealESRGANAnime() throws {
        try assertTheRawReleaseLoads(["real-esrgan-x4-anime"], "IK_RAW_REALESRGAN_ANIME",
                                     converted: "IK_VAL_REALESRGAN_ANIME")
    }

    func testSwinIRClassicalX2() throws {
        try assertTheRawReleaseLoads(["swinir-classical-x2"], "IK_RAW_SWINIR_X2", converted: "IK_VAL_SWINIR_X2")
    }

    func testSwinIRClassicalX3() throws {
        try assertTheRawReleaseLoads(["swinir-classical-x3"], "IK_RAW_SWINIR_X3", converted: "IK_VAL_SWINIR_X3")
    }

    func testSwinIRClassicalX4() throws {
        try assertTheRawReleaseLoads(["swinir-classical-x4"], "IK_RAW_SWINIR", converted: "IK_VAL_SWINIR")
    }

    func testSwinIRClassicalX8() throws {
        try assertTheRawReleaseLoads(["swinir-classical-x8"], "IK_RAW_SWINIR_X8", converted: "IK_VAL_SWINIR_X8")
    }

    func testSwinIRLightweightX2() throws {
        try assertTheRawReleaseLoads(["swinir-lightweight-x2"], "IK_RAW_SWINIR_LIGHT_X2",
                                     converted: "IK_VAL_SWINIR_LIGHT_X2")
    }

    func testSwinIRLightweightX3() throws {
        try assertTheRawReleaseLoads(["swinir-lightweight-x3"], "IK_RAW_SWINIR_LIGHT_X3",
                                     converted: "IK_VAL_SWINIR_LIGHT_X3")
    }

    func testSwinIRLightweightX4() throws {
        try assertTheRawReleaseLoads(["swinir-lightweight-x4"], "IK_RAW_SWINIR_LIGHT_X4",
                                     converted: "IK_VAL_SWINIR_LIGHT_X4")
    }

    func testSwinIRRealWorldMedium() throws {
        try assertTheRawReleaseLoads(["swinir-real-x4-m"], "IK_RAW_SWINIR_REAL_M", converted: "IK_VAL_SWINIR_REAL_M")
    }

    func testSwinIRRealWorldLarge() throws {
        try assertTheRawReleaseLoads(["swinir-real-x4-l"], "IK_RAW_SWINIR_REAL_L", converted: "IK_VAL_SWINIR_REAL_L")
    }

    private func assertNAFNetLoads(_ name: String, _ key: String, converted: String,
                                   file: StaticString = #filePath, line: UInt = #line) throws {
        try assertTheRawReleaseLoads([name], key, converted: converted, rename: NFKMLXNAFNet.remapReferenceKey,
                                     file: file, line: line)
    }

    func testNAFNetSIDD() throws {
        try assertNAFNetLoads("nafnet", "IK_RAW_NAFNET", converted: "IK_VAL_NAFNET")
    }

    func testNAFNetSIDDWidth64() throws {
        try assertNAFNetLoads("nafnet-sidd-width64", "IK_RAW_NAFNET_SIDD64", converted: "IK_VAL_NAFNET_SIDD64")
    }

    func testNAFNetGoPro() throws {
        try assertNAFNetLoads("nafnet-gopro", "IK_RAW_NAFNET_GOPRO", converted: "IK_VAL_NAFNET_GOPRO")
    }

    func testNAFNetGoProWidth64() throws {
        try assertNAFNetLoads("nafnet-gopro-width64", "IK_RAW_NAFNET_GOPRO64", converted: "IK_VAL_NAFNET_GOPRO64")
    }

    func testNAFNetREDS() throws {
        try assertNAFNetLoads("nafnet-reds", "IK_RAW_NAFNET_REDS", converted: "IK_VAL_NAFNET_REDS")
    }

    func testZeroDCE() throws {
        try assertTheRawReleaseLoads(["zero-dce"], "IK_RAW_ZERODCE", converted: "IK_VAL_ZERODCE")
    }

    func testCodeFormer() throws {
        try assertTheRawReleaseLoads(["codeformer", "codeformer-photo"], "IK_RAW_CODEFORMER", converted: "IK_VAL_CODEFORMER")
    }

    func testBasicVSR() throws {
        try assertTheRawReleaseLoads(["video-super-resolution", "video-super-resolution-clip"], "IK_RAW_VIDEOSR",
                                     converted: "IK_VAL_VIDEOSR")
    }

    // The eccv16 converter renames the layers and swaps one kernel's axes; `NFKMLXTorchParityTests` holds
    // the parameters the two files land.
    func testColorizerECCV16() throws {
        try assertTheRawReleaseLoads(["colorizer-eccv16"], "IK_RAW_COLORIZER")
    }

    func testColorizerSIGGRAPH17() throws {
        try assertTheRawReleaseLoads(["colorizer-siggraph17"], "IK_RAW_SIGGRAPH17", converted: "IK_VAL_SIGGRAPH17")
    }

    func testFastStyleTransfer() throws {
        try assertTheRawReleaseLoads(["fast-style-transfer"], "IK_VAL_STYLE")
    }

    // MARK: - Depth, segmentation, and matting

    func testDepthAnythingSmall() throws {
        try assertTheRawReleaseLoads(["depth-anything-v2-small"], "IK_RAW_DEPTH", converted: "IK_VAL_DEPTH")
    }

    func testDepthAnythingBase() throws {
        try assertTheRawReleaseLoads(["depth-anything-v2-base"], "IK_RAW_DEPTH_BASE", converted: "IK_VAL_DEPTH_BASE")
    }

    func testDepthAnythingLarge() throws {
        try assertTheRawReleaseLoads(["depth-anything-v2-large"], "IK_RAW_DEPTH_LARGE", converted: "IK_VAL_DEPTH_LARGE")
    }

    func testSAMViTB() throws {
        try assertTheRawReleaseLoads(["sam-vit-b"], "IK_RAW_SAM", converted: "IK_VAL_SAM")
    }

    func testSAMViTL() throws {
        try assertTheRawReleaseLoads(["sam-vit-l"], "IK_RAW_SAM_L", converted: "IK_VAL_SAM_L")
    }

    func testSAMViTH() throws {
        try assertTheRawReleaseLoads(["sam-vit-h"], "IK_RAW_SAM_H", converted: "IK_VAL_SAM_H")
    }

    func testSAM2Tiny() throws {
        try assertTheRawReleaseLoads(["sam2-hiera-tiny", "sam2-hiera-tiny-video"], "IK_RAW_SAM2_TINY", converted: "IK_VAL_SAM2")
    }

    func testSAM2Small() throws {
        try assertTheRawReleaseLoads(["sam2-hiera-small", "sam2-hiera-small-video"], "IK_RAW_SAM2_SMALL",
                                     converted: "IK_VAL_SAM2_SMALL")
    }

    func testSAM2BasePlus() throws {
        try assertTheRawReleaseLoads(["sam2-hiera-base-plus", "sam2-hiera-base-plus-video"], "IK_RAW_SAM2_BASE_PLUS",
                                     converted: "IK_VAL_SAM2_BASE_PLUS")
    }

    func testSAM2Large() throws {
        try assertTheRawReleaseLoads(["sam2-hiera-large", "sam2-hiera-large-video"], "IK_RAW_SAM2_LARGE",
                                     converted: "IK_VAL_SAM2_LARGE")
    }

    func testSAM21Tiny() throws {
        try assertTheRawReleaseLoads(["sam2", "sam2-video"], "IK_RAW_SAM2_1_TINY", converted: "IK_VAL_SAM2_1_TINY")
    }

    func testSAM21Small() throws {
        try assertSAM21Loads("sam2.1-hiera-small", .small, "IK_RAW_SAM2_1_SMALL")
    }

    func testSAM21BasePlus() throws {
        try assertSAM21Loads("sam2.1-hiera-base-plus", .basePlus, "IK_RAW_SAM2_1_BASE_PLUS")
    }

    func testSAM21Large() throws {
        try assertSAM21Loads("sam2.1-hiera-large", .large, "IK_RAW_SAM2_1_LARGE")
    }

    func testSegFormer() throws {
        try assertTheRawReleaseLoads(["segformer-b0"], "IK_RAW_SEGFORMER", converted: "IK_VAL_SEGFORMER")
    }

    func testDeepLab() throws {
        try assertTheRawReleaseLoads(["deeplabv3"], "IK_RAW_DEEPLAB", converted: "IK_VAL_DEEPLAB")
    }

    func testBiSeNet() throws {
        try assertTheRawReleaseLoads(["bisenet"], "IK_RAW_BISENET", converted: "IK_VAL_BISENET")
    }

    func testBiSeNetV2() throws {
        try assertTheRawReleaseLoads(["bisenet-v2"], "IK_RAW_BISENETV2", converted: "IK_VAL_BISENETV2")
    }

    func testRobustVideoMattingMobileNet() throws {
        try assertTheRawReleaseLoads(["robust-video-matting", "robust-video-matting-clip"], "IK_RAW_RVM", converted: "IK_VAL_RVM")
    }

    func testRobustVideoMattingResNet50() throws {
        try assertTheRawReleaseLoads(["robust-video-matting-resnet50", "robust-video-matting-resnet50-clip"],
                                     "IK_RAW_RVM_RESNET50", converted: "IK_VAL_RVM_RESNET50")
    }

    func testMODNet() throws {
        try assertTheRawReleaseLoads(["modnet"], "IK_RAW_MODNET")
    }

    func testU2Net() throws {
        try assertTheRawReleaseLoads(["u2net"], "IK_RAW_U2NET")
    }

    // MARK: - Detection, pose, and embeddings

    func testRetinaFace() throws {
        try assertTheRawReleaseLoads(["retinaface-mobile025"], "IK_RAW_RETINAFACE")
    }

    func testYOLOv8Nano() throws {
        try assertTheRawReleaseLoads(["yolo"], "IK_RAW_YOLO", converted: "IK_VAL_YOLO")
    }

    func testYOLOv8Small() throws {
        try assertTheRawReleaseLoads(["yolov8s"], "IK_RAW_YOLO_SMALL", converted: "IK_VAL_YOLO_SMALL")
    }

    func testYOLOv8Medium() throws {
        try assertTheRawReleaseLoads(["yolov8m"], "IK_RAW_YOLO_MEDIUM", converted: "IK_VAL_YOLO_MEDIUM")
    }

    func testYOLOv8Large() throws {
        try assertTheRawReleaseLoads(["yolov8l"], "IK_RAW_YOLO_LARGE", converted: "IK_VAL_YOLO_LARGE")
    }

    func testYOLOv8ExtraLarge() throws {
        try assertTheRawReleaseLoads(["yolov8x"], "IK_RAW_YOLO_XLARGE", converted: "IK_VAL_YOLO_XLARGE")
    }

    // The converter swaps the deconvolutions' axes; `NFKMLXTorchParityTests` holds the parameters the two
    // files land.
    func testSimpleBaselinePose() throws {
        try assertTheRawReleaseLoads(["pose-simplebaseline"], "IK_RAW_POSE")
    }

    // The base release stands for its family: its converter copies the published safetensors, and
    // `NFKMLXReleasedSizesTests` holds every other size to its published names and shapes.
    func testSigLIP2Base() throws {
        try assertTheRawReleaseLoads(["siglip2-base-patch16-224"], "IK_RAW_SIGLIP2")
    }

    // MARK: - Frame interpolation

    func testRIFEHDv3() throws {
        try assertTheRawReleaseLoads(["rife", "rife-clip"], "IK_RAW_RIFE")
    }
}
