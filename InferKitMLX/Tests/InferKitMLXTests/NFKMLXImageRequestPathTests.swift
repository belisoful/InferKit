//
//  NFKMLXImageRequestPathTests.swift
//  InferKitMLXTests
//
//  What the detectors, the pose estimators, and the image encoders make of a request's image before the
//  network runs: the color under transparency, the resize, the crop, and what they report afterward.
//  Every network here is tiny or randomly initialized, and each expectation is the same network on an
//  input prepared the way its reference prepares it.
//

import XCTest
import CoreGraphics
import Metal
import MLX
import InferKit
@testable import InferKitMLX

final class NFKMLXImageRequestPathTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: Images

    /// Straight RGBA noise, `height × width`. With `transparent`, every other pixel has zero alpha and
    /// keeps its color.
    private static func noise(width: Int, height: Int, transparent: Bool, seed: UInt32 = 7) -> [UInt8] {
        var state = seed
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for pixel in 0 ..< (width * height) {
            for channel in 0 ..< 3 {
                state = state &* 1664525 &+ 1013904223
                bytes[pixel * 4 + channel] = UInt8(truncatingIfNeeded: state >> 16)
            }
            if transparent && pixel % 2 == 0 {
                bytes[pixel * 4 + 3] = 0
            }
        }
        return bytes
    }

    private static func image(_ rgba: [UInt8], width: Int, alpha: CGImageAlphaInfo = .last) throws -> CGImage {
        let provider = try XCTUnwrap(CGDataProvider(data: Data(rgba) as CFData))
        return try XCTUnwrap(CGImage(width: width, height: rgba.count / 4 / width, bitsPerComponent: 8,
                                     bitsPerPixel: 32, bytesPerRow: width * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue), provider: provider,
                                     decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    /// The stored color of `rgba` as the `[H, W, 3]` tensor a reference loader hands its processor.
    private static func stored(_ rgba: [UInt8], width: Int) -> MLXArray {
        NFKMLXImageBridge.tensor(rgba: rgba, width: width, height: rgba.count / 4 / width, channels: 3)
    }

    private static func rgb(_ rgba: [UInt8]) -> [UInt8] {
        stride(from: 0, to: rgba.count, by: 4).flatMap { rgba[$0 ..< $0 + 3] }
    }

    /// `rgba`'s stored color resized by the 8-bit antialiased resize of transformers' image processors,
    /// as `[1, toHeight, toWidth, 3]` in `0...1`.
    private static func processorResize(_ rgba: [UInt8], width: Int, toWidth: Int, toHeight: Int,
                                        filter: NFKMLXPILResample.Filter) -> MLXArray {
        let height = rgba.count / 4 / width
        let resized = NFKMLXPILResample.resampled(rgb(rgba), width: width, height: height, toWidth: toWidth,
                                                  toHeight: toHeight, filter: filter, precision: .torchvision)
        return MLXArray(resized.map { Float($0) / 255 }, [1, toHeight, toWidth, 3])
    }

    private static func largestDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    private func request(_ image: CGImage, _ parameters: [String: Any] = [:]) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: [NFKInputImage: image], parameters: parameters)
    }

    private func assertSame(_ found: [NFKDetection], _ expected: [NFKDetection], _ name: String,
                            file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertFalse(expected.isEmpty, "\(name): the comparison needs detections", file: file, line: line)
        XCTAssertEqual(found.count, expected.count, name, file: file, line: line)
        for (mine, theirs) in zip(found, expected) {
            XCTAssertEqual(mine.classIndex, theirs.classIndex, name, file: file, line: line)
            XCTAssertEqual(mine.confidence, theirs.confidence, accuracy: 1e-5, name, file: file, line: line)
            XCTAssertEqual(mine.boundingBox.minX, theirs.boundingBox.minX, accuracy: 1e-5, name, file: file, line: line)
            XCTAssertEqual(mine.boundingBox.minY, theirs.boundingBox.minY, accuracy: 1e-5, name, file: file, line: line)
            XCTAssertEqual(mine.boundingBox.width, theirs.boundingBox.width, accuracy: 1e-5, name, file: file, line: line)
            XCTAssertEqual(mine.boundingBox.height, theirs.boundingBox.height, accuracy: 1e-5, name, file: file, line: line)
        }
    }

    private func assertSame(_ found: [NFKKeypoint], _ expected: [NFKKeypoint], _ name: String,
                            file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertFalse(expected.isEmpty, "\(name): the comparison needs joints", file: file, line: line)
        XCTAssertEqual(found.count, expected.count, name, file: file, line: line)
        for (mine, theirs) in zip(found, expected) {
            XCTAssertEqual(mine.position.x, theirs.position.x, accuracy: 1e-5, name, file: file, line: line)
            XCTAssertEqual(mine.position.y, theirs.position.y, accuracy: 1e-5, name, file: file, line: line)
            XCTAssertEqual(mine.confidence, theirs.confidence, accuracy: 1e-5, name, file: file, line: line)
        }
    }

    private static let everyQuery = [NFKMLXDetectionParameterKey.confidenceThreshold: 0]

    /// The parity configuration with one decoder layer, at a 64-pixel input, which its three strides divide.
    /// Built once for the class, its parameters evaluated.
    private static let tinyRTDetr: NFKMLXRTDetrNet = {
        NFKMLXRandom.seed(11)
        var configuration = NFKMLXRTDetrConfiguration.tiny
        configuration.inputResolution = 64
        configuration.decoderLayers = 1
        let net = NFKMLXRTDetrNet(configuration)
        net.train(false)
        eval(net.parameters())
        return net
    }()

    // MARK: The color under transparency

    func testRTDetrReadsTheStoredColorOfATransparentPixel() throws {
        try requireMLXRuntime()
        let net = Self.tinyRTDetr
        let side = net.config.inputResolution
        let rgba = Self.noise(width: side, height: side, transparent: true)
        let backend = NFKMLXRTDetrBackend(net: net, identifier: "tiny", labels: nil)
        let result = try backend.runInference(for: request(try Self.image(rgba, width: side), Self.everyQuery))
        let expected = net.detect(Self.stored(rgba, width: side), labels: nil, confidenceThreshold: 0)
        assertSame(try XCTUnwrap(result.detections), expected, "RT-DETR")
    }

    // MARK: The forms of one image

    func testEveryFormOfOneImageReturnsTheSameDetections() throws {
        try requireMLXRuntime()
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("no Metal device")
        }
        let net = Self.tinyRTDetr
        let side = net.config.inputResolution
        let rgba = Self.noise(width: side, height: side, transparent: false)
        let picture = try Self.image(rgba, width: side)
        var bgra = rgba
        for pixel in 0 ..< side * side {
            bgra.swapAt(pixel * 4, pixel * 4 + 2)
        }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: side, height: side,
                                                                  mipmapped: false)
        let swapped = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        swapped.replace(region: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0, withBytes: bgra, bytesPerRow: side * 4)
        let forms: [(String, Any)] = [
            ("CGImage", picture), ("BGRA pixel buffer", try XCTUnwrap(NFKImageCoding.pixelBuffer(with: picture))),
            ("BGRA texture", swapped),
            ("RGBA texture", try NFKMLXImageBridge.texture(rgba: rgba, width: side, height: side, device: device,
                                                           options: NFKMLXImageOptions())),
        ]

        let backend = NFKMLXRTDetrBackend(net: net, identifier: "tiny", labels: nil)
        let expected = net.detect(Self.stored(rgba, width: side), labels: nil, confidenceThreshold: 0)
        for (name, form) in forms {
            let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: form],
                                                                           parameters: Self.everyQuery))
            assertSame(try XCTUnwrap(result.detections), expected, name)
        }
    }

    func testRFDetrReadsTheStoredColorOfATransparentPixel() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(12)
        let net = NFKMLXRFDetrNet(.tiny)
        net.train(false)
        let side = net.config.inputResolution
        let rgba = Self.noise(width: side, height: side, transparent: true)
        let backend = NFKMLXRFDetrBackend(net: net, identifier: "tiny", labels: nil)
        let result = try backend.runInference(for: request(try Self.image(rgba, width: side), Self.everyQuery))
        let expected = net.detect(Self.stored(rgba, width: side), labels: nil, confidenceThreshold: 0)
        assertSame(try XCTUnwrap(result.detections), expected, "RF-DETR")
    }

    func testYOLOReadsTheStoredColorOfATransparentPixel() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(13)
        let net = NFKMLXYOLONet(.tiny)
        net.train(false)
        let side = net.configuration.inputResolution
        let rgba = Self.noise(width: side, height: side, transparent: true)
        let backend = NFKMLXYOLOBackend(net: net, identifier: "tiny", labels: nil)
        let result = try backend.runInference(for: request(try Self.image(rgba, width: side)))
        let expected = net.detect(Self.stored(rgba, width: side), labels: nil)
        assertSame(try XCTUnwrap(result.detections), expected, "YOLOv8")
    }

    func testTheYOLOGenerationsReadTheStoredColorOfATransparentPixel() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(14)
        let net = NFKMLXYOLOGenerationNet(generation: .v11, letter: .nano, classCount: 3)
        net.train(false)
        net.inputResolution = 64
        let rgba = Self.noise(width: 64, height: 64, transparent: true)
        let backend = NFKMLXYOLOGenerationBackend(net: net, identifier: "tiny", labels: nil)
        let result = try backend.runInference(for: request(try Self.image(rgba, width: 64), Self.everyQuery))
        let expected = net.detect(Self.stored(rgba, width: 64), labels: nil, confidenceThreshold: 0)
        assertSame(try XCTUnwrap(result.detections), expected, "YOLO11")
    }

    func testThePoseEstimatorsReadTheStoredColorOfATransparentPixel() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(15)
        let rgba = Self.noise(width: 30, height: 40, transparent: true)
        let image = try Self.image(rgba, width: 30)

        let baseline = NFKMLXPoseNet(.tiny)
        baseline.train(false)
        let baselinePose = try NFKMLXPoseBackend(net: baseline, identifier: "tiny", jointNames: nil)
            .runInference(for: request(image)).pose
        assertSame(try XCTUnwrap(baselinePose), baseline.estimate(Self.stored(rgba, width: 30), jointNames: nil),
                   "SimpleBaseline")

        let vitPose = NFKMLXVitPoseNet(.tiny)
        vitPose.train(false)
        let vitPosePose = try NFKMLXVitPoseBackend(net: vitPose, identifier: "tiny", jointNames: nil)
            .runInference(for: request(image)).pose
        assertSame(try XCTUnwrap(vitPosePose), vitPose.estimate(Self.stored(rgba, width: 30), jointNames: nil),
                   "ViTPose")
    }

    func testRetinaFaceReadsTheStoredColorOfATransparentPixel() throws {
        try requireMLXRuntime()
        let rgba = Self.noise(width: 12, height: 10, transparent: true)
        let prepared = NFKMLXRetinaFace.prepared(try Self.image(rgba, width: 12))
        let expected = NFKMLXRetinaFace.prepared(Self.stored(rgba, width: 12))
        XCTAssertEqual(prepared.shape, expected.shape)
        XCTAssertEqual(Self.largestDifference(prepared, expected), 0, "cv2.imread keeps the stored color")
    }

    func testCLIPReadsTheStoredColorOfATransparentPixel() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(16)
        let net = NFKMLXCLIPNet(.tiny)
        let side = NFKMLXCLIPConfiguration.tiny.imageResolution
        let rgba = Self.noise(width: side, height: side, transparent: true)
        let image = try Self.image(rgba, width: side)
        let expected = net.encodeImage(Self.stored(rgba, width: side)).asArray(Float.self)

        let backend = NFKMLXCLIPBackend(net: net, identifier: "tiny")
        let embedding = try XCTUnwrap(try backend.runInference(for: request(image)).embedding)
        XCTAssertEqual(embedding.count, expected.count)
        for (mine, theirs) in zip(embedding, expected) {
            XCTAssertEqual(mine.floatValue, theirs, accuracy: 1e-5, "the backend's embedding")
        }

        let cached = try NFKMLXCLIP.embeddings(for: [image], using: net).asArray(Float.self)
        for (mine, theirs) in zip(cached, expected) {
            XCTAssertEqual(mine, theirs, accuracy: 1e-5, "a probe's cached embedding")
        }

        let probe = NFKMLXCLIPProbe(embedDimensions: expected.count, classCount: 2)
        let classes = try NFKMLXCLIP.probeBackend(net: net, probe: probe).runInference(for: request(image))
        let opaque = try Self.image(rgba.enumerated().map { $0.offset % 4 == 3 ? 255 : $0.element }, width: side)
        let opaqueClasses = try NFKMLXCLIP.probeBackend(net: net, probe: probe).runInference(for: request(opaque))
        let found = try XCTUnwrap(classes.classifications).map(\.confidence)
        let wanted = try XCTUnwrap(opaqueClasses.classifications).map(\.confidence)
        XCTAssertEqual(found.count, wanted.count)
        for (mine, theirs) in zip(found, wanted) {
            XCTAssertEqual(mine, theirs, accuracy: 1e-5, "the probe backend classifies the stored color")
        }
    }

    // MARK: The processor's resize

    /// The 2-tap sampler the processors replaced misses this reference by far more than the bar.
    private func assertTheTwoTapSamplerIsNotTheReference(_ rgba: [UInt8], width: Int, reference: MLXArray,
                                                         file: StaticString = #filePath, line: UInt = #line) {
        let source = Self.stored(rgba, width: width).expandedDimensions(axis: 0)
        let sampled = NFKMLXResample.resizeBilinear(source, height: reference.dim(1), width: reference.dim(2))
        XCTAssertGreaterThan(Self.largestDifference(sampled, reference), 0.1,
                             "the noise image discriminates the two resizes", file: file, line: line)
    }

    func testRTDetrResizesAsItsProcessorDoes() throws {
        try requireMLXRuntime()
        let rgba = Self.noise(width: 128, height: 96, transparent: false)
        let prepared = NFKMLXRTDetrNet.pixelValues(Self.stored(rgba, width: 128).expandedDimensions(axis: 0),
                                                   resolution: 32)
        let reference = Self.processorResize(rgba, width: 128, toWidth: 32, toHeight: 32, filter: .bilinear)
        XCTAssertEqual(prepared.shape, reference.shape)
        XCTAssertLessThanOrEqual(Self.largestDifference(prepared, reference), 1.01 / 255,
                                 "one 8-bit level of the processor's resize")
        assertTheTwoTapSamplerIsNotTheReference(rgba, width: 128, reference: reference)
    }

    func testRTDetrDetectsOnTheProcessorsPixels() throws {
        try requireMLXRuntime()
        let net = Self.tinyRTDetr
        let side = net.config.inputResolution
        let rgba = Self.noise(width: side * 3, height: side * 2, transparent: false)
        let tensor = Self.stored(rgba, width: side * 3)
        let prepared = NFKMLXRTDetrNet.pixelValues(tensor.expandedDimensions(axis: 0), resolution: side)
        let expected = net.detect(prepared[0], labels: nil, confidenceThreshold: 0)
        assertSame(net.detect(tensor, labels: nil, confidenceThreshold: 0), expected, "RT-DETR")
    }

    func testTheTableTransformerPreparesAPageAsItsProcessorDoes() throws {
        try requireMLXRuntime()
        let rgba = Self.noise(width: 150, height: 120, transparent: true)
        let sizing = NFKMLXTableTransformerSizing.longestEdge(50)
        let prepared = try NFKMLXTableTransformerProcessor.pixelValues(try Self.image(rgba, width: 150), sizing: sizing)
        let target = NFKMLXTableTransformerProcessor.targetSize(height: 120, width: 150, sizing: sizing)
        XCTAssertEqual([target.height, target.width], [40, 50])

        let resized = Self.processorResize(rgba, width: 150, toWidth: 50, toHeight: 40, filter: .bilinear)
        let mean = MLXArray(NFKMLXTableTransformerProcessor.imageNetMean)
        let deviation = MLXArray(NFKMLXTableTransformerProcessor.imageNetStd)
        let reference = (resized - mean) / deviation
        XCTAssertEqual(prepared.shape, reference.shape)
        XCTAssertLessThanOrEqual(Self.largestDifference(prepared, reference), 1.01 / 255 / 0.224,
                                 "one 8-bit level of the processor's resize, in normalized units")
        assertTheTwoTapSamplerIsNotTheReference(rgba, width: 150, reference: resized)
    }

    func testSigLIP2PreparesAnImageAsItsProcessorDoes() throws {
        try requireMLXRuntime()
        let rgba = Self.noise(width: 96, height: 72, transparent: true)
        let prepared = try NFKMLXSigLIP2.pixelValues(from: try Self.image(rgba, width: 96), imageSize: 32)
        let resized = Self.processorResize(rgba, width: 96, toWidth: 32, toHeight: 32, filter: .bilinear)
        let reference = resized * 2 - 1
        XCTAssertEqual(prepared.shape, reference.shape)
        XCTAssertLessThanOrEqual(Self.largestDifference(prepared, reference), 2.02 / 255,
                                 "one 8-bit level of the processor's resize, in -1...1")
        assertTheTwoTapSamplerIsNotTheReference(rgba, width: 96, reference: resized)
    }

    func testCLIPResizesTheShortestSideAndCropsTheCenter() throws {
        try requireMLXRuntime()
        let rgba = Self.noise(width: 100, height: 40, transparent: false)
        let prepared = NFKCLIPVisionTransformer.resizedAndCropped(
            Self.stored(rgba, width: 100).expandedDimensions(axis: 0), resolution: 16)
        // 40 → 16 on the shortest side; 100 → int(16 · 100 / 40) = 40; the crop starts at (40 − 16) / 2.
        let resized = Self.processorResize(rgba, width: 100, toWidth: 40, toHeight: 16, filter: .bicubic)
        let reference = resized[0..., 0..., 12 ..< 28, 0...]
        XCTAssertEqual(prepared.shape, [1, 16, 16, 3])
        XCTAssertLessThanOrEqual(Self.largestDifference(prepared, reference), 1.6 / 255,
                                 "the rounding of the processor's two 8-bit bicubic passes")
    }

    func testCLIPCropsATallImageToItsCentralSquare() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(18)
        let side = NFKMLXCLIPConfiguration.tiny.imageResolution
        let center = Self.noise(width: side, height: side, transparent: false, seed: 3)
        let above = Self.noise(width: side, height: side, transparent: false, seed: 4)
        let below = Self.noise(width: side, height: side, transparent: false, seed: 5)
        let tall = concatenated([Self.stored(above, width: side), Self.stored(center, width: side),
                                 Self.stored(below, width: side)], axis: 0)
        let cropped = NFKCLIPVisionTransformer.resizedAndCropped(tall.expandedDimensions(axis: 0), resolution: side)
        XCTAssertEqual(Self.largestDifference(cropped[0], Self.stored(center, width: side)), 0,
                       "an image at the tower's width keeps its central rows unresampled")

        let net = NFKMLXCLIPNet(.tiny)
        let embedding = net.encodeImage(tall).asArray(Float.self)
        let expected = net.encodeImage(Self.stored(center, width: side)).asArray(Float.self)
        for (mine, theirs) in zip(embedding, expected) {
            XCTAssertEqual(mine, theirs, accuracy: 1e-5, "the embedding is the central square's")
        }
    }

    // MARK: The class names of an 80-class detector

    /// Tiny YOLOv8, YOLO11, and RT-DETR backends over a head of `classCount` classes.
    private func tinyDetectors(classCount: Int, labels: [String]?) -> [any NFKInferenceBackend] {
        NFKMLXRandom.seed(51)
        var yoloConfiguration = NFKMLXYOLOConfiguration.tiny
        yoloConfiguration.classCount = classCount
        let yolo = NFKMLXYOLONet(yoloConfiguration)
        yolo.train(false)
        let generation = NFKMLXYOLOGenerationNet(generation: .v11, letter: .nano, classCount: classCount)
        generation.train(false)
        generation.inputResolution = 64
        var detrConfiguration = NFKMLXRTDetrConfiguration.tiny
        detrConfiguration.inputResolution = 64
        detrConfiguration.decoderLayers = 1
        detrConfiguration.numLabels = classCount
        let detr = NFKMLXRTDetrNet(detrConfiguration)
        detr.train(false)
        return [NFKMLXYOLOBackend(net: yolo, identifier: "yolov8", labels: labels),
                NFKMLXYOLOGenerationBackend(net: generation, identifier: "yolo11", labels: labels),
                NFKMLXRTDetrBackend(net: detr, identifier: "rtdetr", labels: labels)]
    }

    private func assertNames(classCount: Int, labels: [String]?, expected: [String]?,
                             file: StaticString = #filePath, line: UInt = #line) throws {
        let image = try Self.image(Self.noise(width: 64, height: 64, transparent: false), width: 64)
        for backend in tinyDetectors(classCount: classCount, labels: labels) {
            let found = try XCTUnwrap(backend.runInference(for: request(image, Self.everyQuery)).detections)
            XCTAssertFalse(found.isEmpty, "\(backend.backendIdentifier) needs detections", file: file, line: line)
            for detection in found {
                XCTAssertEqual(detection.label, expected?[detection.classIndex], backend.backendIdentifier,
                               file: file, line: line)
            }
        }
    }

    func testAnEightyClassDetectorNamesTheCOCOClasses() throws {
        try requireMLXRuntime()
        let names = NFKMLXRFDetr.contiguousCOCOLabels
        XCTAssertEqual(names.count, 80)
        XCTAssertEqual([names[0], names[11], names[15], names[57], names[62], names[79]],
                       ["person", "stop sign", "cat", "couch", "tv", "toothbrush"], "the releases' order")
        try assertNames(classCount: 80, labels: nil, expected: names)
    }

    func testACallersLabelsReplaceTheCOCONames() throws {
        try requireMLXRuntime()
        let own = (0 ..< 80).map { "class \($0)" }
        try assertNames(classCount: 80, labels: own, expected: own)
    }

    func testAnotherClassCountStaysUnnamed() throws {
        try requireMLXRuntime()
        try assertNames(classCount: 3, labels: nil, expected: nil)
    }

    func testTheRegisteredAndTheDirectYOLOBuildsNameTheirClasses() throws {
        try requireMLXRuntime()
        NFKMLXYOLO.register()
        let registered = try NFKMLXModelRegistry.backend(named: NFKMLXYOLO.modelName, weightsURL: nil)
        let direct = try NFKMLXYOLO.backend(weightsURL: nil, labels: nil)
        for backend in [registered, direct] {
            XCTAssertEqual(try XCTUnwrap(backend as? NFKMLXYOLOBackend).classLabels, NFKMLXRFDetr.contiguousCOCOLabels)
        }
    }

    // MARK: RF-DETR's classes

    func testRFDetrNamesAClassByTheReleasesIdentifier() throws {
        let coco = NFKMLXRFDetr.cocoLabels
        XCTAssertEqual(coco.count, NFKMLXRFDetrConfiguration.base.numLabels, "one name per class id")
        XCTAssertEqual(coco.filter { $0 != "N/A" }.count, 80, "the 80 COCO classes")
        XCTAssertEqual([coco[0], coco[1], coco[12], coco[13], coco[90]],
                       ["N/A", "person", "N/A", "stop sign", "toothbrush"], "indexed by COCO category id")

        XCTAssertEqual(NFKMLXRFDetr.resolvedLabels(["a"], classCount: 91, weightsURL: nil), ["a"], "a caller's names win")
        XCTAssertEqual(NFKMLXRFDetr.resolvedLabels(nil, classCount: 91, weightsURL: nil), coco)
        XCTAssertNil(NFKMLXRFDetr.resolvedLabels(nil, classCount: 4, weightsURL: nil), "another class count has no names")

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("rfdetr-labels-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let config: [String: Any] = ["id2label": ["0": "cell", "1": "nucleus", "2": "membrane", "3": "N/A"]]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
        let weightsURL = directory.appendingPathComponent("model.safetensors")
        XCTAssertEqual(NFKMLXRFDetr.resolvedLabels(nil, classCount: 4, weightsURL: weightsURL),
                       ["cell", "nucleus", "membrane", "N/A"], "the release's own id2label, in id order")
        XCTAssertNil(NFKMLXRFDetr.resolvedLabels(nil, classCount: 5, weightsURL: weightsURL),
                     "an id2label of another class count is not this network's")
    }

    func testTheRFDetrFactoriesLabelEachDetection() throws {
        try requireMLXRuntime()
        let detector = try XCTUnwrap(try NFKMLXRFDetr.backend(variant: .nano, weightsURL: nil, labels: nil)
                                         as? NFKMLXRFDetrBackend)
        XCTAssertEqual(detector.labels, NFKMLXRFDetr.cocoLabels, detector.backendIdentifier)
        let segmenter = try XCTUnwrap(try NFKMLXRFDetrSegmentation.backend(variant: .nano, weightsURL: nil, labels: nil)
                                          as? NFKMLXRFDetrSegmentationBackend)
        XCTAssertEqual(segmenter.labels, NFKMLXRFDetr.cocoLabels, segmenter.backendIdentifier)

        let image = try Self.image(Self.noise(width: 48, height: 24, transparent: false), width: 48)
        let backends: [any NFKInferenceBackend] = [
            NFKMLXRFDetrBackend(net: Self.tinyDetector, identifier: "tiny", labels: NFKMLXRFDetr.cocoLabels),
            NFKMLXRFDetrSegmentationBackend(net: Self.tinySegmenter, identifier: "tiny-seg",
                                            labels: NFKMLXRFDetr.cocoLabels),
        ]
        for backend in backends {
            let detections = try XCTUnwrap(try backend.runInference(for: request(image, Self.everyQuery)).detections)
            XCTAssertFalse(detections.isEmpty, backend.backendIdentifier)
            for detection in detections {
                XCTAssertEqual(detection.label, NFKMLXRFDetr.cocoLabels[detection.classIndex], backend.backendIdentifier)
            }
        }
    }

    // MARK: RF-DETR segmentation's masks

    /// The tiny configuration with one decoder layer and one C2f block.
    private static var smallRFDetr: NFKMLXRFDetrConfiguration {
        var configuration = NFKMLXRFDetrConfiguration.tiny
        configuration.decoderLayers = 1
        configuration.c2fNumBlocks = 1
        return configuration
    }

    /// A detector of ``smallRFDetr``, built once for the class, its parameters evaluated.
    private static let tinyDetector: NFKMLXRFDetrNet = {
        NFKMLXRandom.seed(19)
        let net = NFKMLXRFDetrNet(smallRFDetr)
        net.train(false)
        eval(net.parameters())
        return net
    }()

    /// A segmenter of ``smallRFDetr``, built once for the class, its parameters evaluated.
    private static let tinySegmenter: NFKMLXRFDetrSegmentationNet = {
        NFKMLXRandom.seed(20)
        var configuration = smallRFDetr
        configuration.maskDownsampleRatio = 4
        configuration.segmentationIntermediateSize = 16
        let net = NFKMLXRFDetrSegmentationNet(configuration)
        net.train(false)
        eval(net.parameters())
        return net
    }()

    /// `F.interpolate(mode="bilinear", align_corners=False)` of one `height × width` map at one output pixel.
    private static func interpolated(_ map: [Float], height: Int, width: Int, toHeight: Int, toWidth: Int,
                                     row: Int, column: Int) -> Float {
        func taps(_ index: Int, _ size: Int, _ toSize: Int) -> (low: Int, high: Int, fraction: Float) {
            let source = max((Float(index) + 0.5) * Float(size) / Float(toSize) - 0.5, 0)
            let low = min(Int(source), size - 1)
            return (low, min(low + 1, size - 1), source - Float(low))
        }
        let y = taps(row, height, toHeight), x = taps(column, width, toWidth)
        let top = map[y.low * width + x.low] * (1 - x.fraction) + map[y.low * width + x.high] * x.fraction
        let bottom = map[y.high * width + x.low] * (1 - x.fraction) + map[y.high * width + x.high] * x.fraction
        return top * (1 - y.fraction) + bottom * y.fraction
    }

    private static func gray(_ mask: CGImage) throws -> [UInt8] {
        XCTAssertEqual([mask.bitsPerPixel, mask.bitsPerComponent], [8, 8], "one 8-bit gray channel")
        XCTAssertEqual(mask.alphaInfo, .none)
        let data = try XCTUnwrap(mask.dataProvider?.data) as Data
        return (0 ..< mask.height).flatMap { row in data[(row * mask.bytesPerRow) ..< (row * mask.bytesPerRow + mask.width)] }
    }

    func testRFDetrSegmentationMasksEachObjectAtTheImagesSize() throws {
        try requireMLXRuntime()
        let net = Self.tinySegmenter
        let (width, height) = (32, 16)
        let tensor = Self.stored(Self.noise(width: width, height: height, transparent: false), width: width)

        let found = net.instances(tensor, labels: nil, confidenceThreshold: 0)
        let side = net.config.inputResolution / net.config.maskDownsampleRatio
        XCTAssertEqual(found.maskLogits.shape, [found.detections.count, side, side], "the head's own resolution")
        let logits = found.maskLogits.asArray(Float.self)

        var expected = [(detection: NFKDetection, mask: [UInt8])]()
        var undecided = Set<Int>()
        for (index, detection) in found.detections.enumerated() {
            let map = Array(logits[(index * side * side) ..< ((index + 1) * side * side)])
            var mask = [UInt8](repeating: 0, count: width * height)
            for row in 0 ..< height {
                for column in 0 ..< width {
                    let value = Self.interpolated(map, height: side, width: side, toHeight: height, toWidth: width,
                                                  row: row, column: column)
                    mask[row * width + column] = value > 0 ? 255 : 0
                    if abs(value) < 1e-5 {
                        undecided.insert(expected.count * width * height + row * width + column)
                    }
                }
            }
            if mask.contains(255) {
                expected.append((detection, mask))
            }
        }
        XCTAssertGreaterThan(expected.count, 1, "the comparison needs several objects")

        let objects = try net.maskedDetections(tensor, labels: nil, confidenceThreshold: 0)
        XCTAssertEqual(objects.count, expected.count, "an object whose mask is empty is not returned")
        for (index, (object, wanted)) in zip(objects, expected).enumerated() {
            XCTAssertEqual(object.detection.classIndex, wanted.detection.classIndex)
            XCTAssertEqual(object.detection.confidence, wanted.detection.confidence, accuracy: 1e-5)
            XCTAssertEqual([object.mask.width, object.mask.height], [width, height], "the image's size")
            let mask = try Self.gray(object.mask)
            XCTAssertTrue(mask.allSatisfy { $0 == 0 || $0 == 255 }, "a binary mask")
            let differing = mask.indices.filter { mask[$0] != wanted.mask[$0] }
            XCTAssertTrue(differing.allSatisfy { undecided.contains(index * width * height + $0) },
                          "object \(index): \(differing.count) pixels off the resized logits' sign")
        }
    }

    func testTheRFDetrSegmentationBackendReturnsEachObjectsMask() throws {
        try requireMLXRuntime()
        let net = Self.tinySegmenter
        let (width, height) = (32, 16)
        let rgba = Self.noise(width: width, height: height, transparent: true)
        let backend = NFKMLXRFDetrSegmentationBackend(net: net, identifier: "tiny", labels: nil)
        XCTAssertTrue(backend.supportedOutputKeys.contains(NFKMLXRFDetrSegmentationOutputKey.objectMasks))
        let result = try backend.runInference(for: request(try Self.image(rgba, width: width), Self.everyQuery))

        let expected = try net.maskedDetections(Self.stored(rgba, width: width), labels: nil, confidenceThreshold: 0)
        let detections = try XCTUnwrap(result.detections)
        assertSame(detections, expected.map(\.detection), "RF-DETR Seg")

        let objects = NFKMLXMaskedDetection.maskedDetections(in: result)
        XCTAssertEqual(objects.count, detections.count, "one mask per detection")
        var union = [UInt8](repeating: 0, count: width * height)
        for (object, wanted) in zip(objects, expected) {
            XCTAssertEqual([object.mask.width, object.mask.height], [width, height])
            let mask = try Self.gray(object.mask)
            XCTAssertEqual(mask, try Self.gray(wanted.mask))
            for pixel in mask.indices where mask[pixel] == 255 {
                union[pixel] = 255
            }
        }

        let combined = try NFKMLXImageBridge.rgbaBytes(from: try XCTUnwrap(result.output(forKey: NFKOutputMask)),
                                                       colorSpace: CGColorSpaceCreateDeviceRGB())
        XCTAssertEqual([combined.width, combined.height], [width, height], "the union is at the image's size")
        XCTAssertEqual(stride(from: 0, to: combined.bytes.count, by: 4).map { combined.bytes[$0] }, union,
                       "the union is the objects' masks, binary")
    }

    // MARK: RF-DETR's antialiased resize

    func testRFDetrResizesWithAntialiasingOnlyWhenAsked() throws {
        try requireMLXRuntime()
        let rgba = Self.noise(width: 112, height: 84, transparent: false)
        let source = Self.stored(rgba, width: 112).expandedDimensions(axis: 0)
        let plain = NFKMLXRFDetrNet.resized(source, resolution: 56, antialias: false)
        XCTAssertEqual(Self.largestDifference(plain, NFKMLXResample.resizeBilinear(source, height: 56, width: 56)), 0,
                       "the rfdetr package's resize without antialiasing")
        let smooth = NFKMLXRFDetrNet.resized(source, resolution: 56, antialias: true)
        let reference = Self.processorResize(rgba, width: 112, toWidth: 56, toHeight: 56, filter: .bilinear)
        XCTAssertEqual(smooth.shape, reference.shape)
        XCTAssertLessThanOrEqual(Self.largestDifference(smooth, reference), 1.01 / 255,
                                 "one 8-bit level of transformers' processor's resize")
        assertTheTwoTapSamplerIsNotTheReference(rgba, width: 112, reference: reference)
    }

    func testRFDetrsBackendsReadTheAntialiasedResizeKey() throws {
        try requireMLXRuntime()
        let key = NFKMLXDetectionParameterKey.antialiasedResize
        XCTAssertTrue(NFKMLXRFDetrBackend(net: NFKMLXRFDetrNet(Self.smallRFDetr), identifier: "tiny", labels: nil)
            .supportedParameterKeys.contains(key))
        XCTAssertTrue(NFKMLXRFDetrSegmentationBackend(net: NFKMLXRFDetrSegmentationNet(Self.smallRFDetr),
                                                      identifier: "tiny", labels: nil)
            .supportedParameterKeys.contains(key))
        func flag(_ parameters: [String: Any]) -> Bool {
            NFKMLXDetectionParameterKey.flag(NFKInferenceRequest(inputs: [:], parameters: parameters), key)
        }
        XCTAssertTrue(flag([key: true]))
        XCTAssertFalse(flag([key: false]))
        XCTAssertFalse(flag([:]), "off by default")
    }

    func testAResultWithoutMasksPairsNothing() {
        let detection = NFKDetection(label: nil, classIndex: 1, confidence: 0.5, boundingBox: .zero)
        let result = NFKInferenceResult(outputs: [NFKOutputDetections: [detection]])
        XCTAssertTrue(NFKMLXMaskedDetection.maskedDetections(in: result).isEmpty)
    }

    // MARK: Catalog text

    private func entry(_ name: String, in entries: [NFKMLXCatalogEntry]) throws -> NFKMLXCatalogEntry {
        try XCTUnwrap(entries.first { $0.identifier == name }, name)
    }

    private func help(_ ports: [NFKModelPort], _ key: String) throws -> String {
        try XCTUnwrap(ports.first { $0.key == key }?.help, key)
    }

    func testTheCatalogStatesThePersonCropThePoseModelsExpect() throws {
        let poseEstimators = NFKMLXCatalogImage.poseEstimators
        for name in [NFKMLXPose.modelName, "vitpose-base", "vitpose-base-simple"] {
            let text = try help(try entry(name, in: poseEstimators).inputs, NFKInputImage)
            XCTAssertTrue(text.contains("3 wide by 4 tall"), "\(name): \(text)")
            XCTAssertTrue(text.contains("192 by 256"), "\(name): \(text)")
        }
    }

    func testTheCatalogStatesWhatTheDETRFamilyReturns() throws {
        let detectors = NFKMLXCatalogImage.rtDetrEntries + NFKMLXCatalogImage.rfDetrEntries
            + NFKMLXCatalogImage.rfDetrSegmentationEntries + NFKMLXCatalogImage.tableTransformerEntries
        for name in ["rf-detr", "rf-detr-nano", "rf-detr-seg", "rf-detr-seg-xxlarge"] {
            let text = try help(try entry(name, in: detectors).outputs, NFKOutputDetections)
            XCTAssertTrue(text.contains("COCO category id"), "\(name): \(text)")
        }
        for name in ["rtdetr", "rtdetr-v2-r18vd", "rf-detr", "rf-detr-seg", "table-transformer-detection"] {
            let text = try help(try entry(name, in: detectors).outputs, NFKOutputDetections)
            XCTAssertTrue(text.contains("at most one box"), "\(name): \(text)")
        }
        let segmenter = try entry("rf-detr-seg", in: detectors)
        let masks = try XCTUnwrap(segmenter.outputs.first { $0.key == NFKMLXRFDetrSegmentationOutputKey.objectMasks })
        XCTAssertEqual(masks.valueType, NFKModelValueTypeImages)
        XCTAssertTrue(try help(segmenter.outputs, NFKOutputMask).contains("at the image's size"))
    }

    func testTheCatalogOffersRFDetrsAntialiasedResizeOffByDefault() throws {
        let entries = NFKMLXCatalogImage.rfDetrEntries + NFKMLXCatalogImage.rfDetrSegmentationEntries
        XCTAssertFalse(entries.isEmpty)
        for entry in entries {
            let option = try XCTUnwrap(entry.parameters.first { $0.key == NFKMLXDetectionParameterKey.antialiasedResize },
                                       entry.identifier)
            XCTAssertEqual(option.kind, NFKModelOptionKindBoolean, entry.identifier)
            XCTAssertEqual(option.defaultValue as? Bool, false, entry.identifier)
        }
    }
}
