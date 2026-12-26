//
//  NFKMLXImagePreparationTests.swift
//  InferKitMLXTests
//
//  The request paths of the dense-prediction, restoration, colorization, style, and depth backends: each
//  prepares an image as its reference's inference code does, on random or tiny networks. No weights.
//

import CoreGraphics
import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXImagePreparationTests: XCTestCase {

    private func requireMLXRuntime() throws {
        // Evaluating with no Metal library aborts the process rather than failing, so skip instead;
        // Tools/mlx-metallib.sh places one for a SwiftPM build.
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // MARK: Fixtures

    /// A deterministic image `[height, width, 3]` on 8-bit levels.
    static func image(height: Int, width: Int, seed: Int = 0) -> MLXArray {
        let values = (0 ..< height * width * 3).map { Float(($0 * 37 + seed * 11) % 256) / 255 }
        return MLXArray(values, [height, width, 3])
    }

    /// A straight (unpremultiplied) RGBA8 image.
    static func straightImage(_ bytes: [UInt8], width: Int, height: Int) -> CGImage {
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    static func bytes(of value: Any?) throws -> (bytes: [UInt8], width: Int, height: Int) {
        let image = try XCTUnwrap(value as CFTypeRef?)
        XCTAssertEqual(CFGetTypeID(image), CGImage.typeID)
        return NFKMLXImageBridge.rgbaBytes(from: image as! CGImage, colorSpace: CGColorSpaceCreateDeviceRGB())
    }

    /// `x` `[N, H, W, C]` gathered at explicit row and column indices.
    static func gathered(_ x: MLXArray, rows: [Int], columns: [Int]) -> MLXArray {
        x.take(MLXArray(rows.map(Int32.init)), axis: 1).take(MLXArray(columns.map(Int32.init)), axis: 2)
    }

    static func maximumDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    // MARK: Shared backends

    func testATransparentPixelKeepsItsStoredColorThroughAModuleBackend() throws {
        try requireMLXRuntime()
        var bytes = [UInt8](repeating: 0, count: 4 * 4 * 4)
        for pixel in 0 ..< 16 {
            bytes[pixel * 4 + 2] = 255
            bytes[pixel * 4 + 3] = 255
        }
        bytes[0] = 255; bytes[1] = 0; bytes[2] = 0; bytes[3] = 0
        let backend = NFKMLXModuleBackend { $0 }
        let result = try backend.runInference(
            for: NFKInferenceRequest(inputs: [NFKInputImage: Self.straightImage(bytes, width: 4, height: 4)]))
        let output = try Self.bytes(of: result.output(forKey: NFKOutputImage))
        XCTAssertEqual(Array(output.bytes[0 ..< 4]), [255, 0, 0, 255])
        XCTAssertEqual(Array(output.bytes[4 ..< 8]), [0, 0, 255, 255])
    }

    func testARestorerCarriesTheInputsAlpha() throws {
        try requireMLXRuntime()
        var bytes = [UInt8](repeating: 200, count: 4 * 4 * 4)
        for pixel in 0 ..< 16 {
            bytes[pixel * 4 + 3] = pixel < 8 ? 128 : 255
        }
        let backend = NFKMLXModuleBackend(carriesAlpha: true) { $0 }
        let result = try backend.runInference(
            for: NFKInferenceRequest(inputs: [NFKInputImage: Self.straightImage(bytes, width: 4, height: 4)]))
        let output = try Self.bytes(of: result.output(forKey: NFKOutputImage))
        for pixel in 0 ..< 16 {
            XCTAssertEqual(Int(output.bytes[pixel * 4 + 3]), pixel < 8 ? 128 : 255, accuracy: 1, "pixel \(pixel)")
        }
    }

    func testAMattingHintOfAnotherSizeResamplesToThePlate() throws {
        try requireMLXRuntime()
        let plate = Self.straightImage([UInt8](repeating: 255, count: 8 * 6 * 4), width: 8, height: 6)
        let hint = Self.straightImage([UInt8](repeating: 255, count: 4 * 3 * 4), width: 4, height: 3)
        let backend = NFKMLXMattingBackend { plate, hint in
            concatenated([plate, hint ?? MLXArray.zeros([plate.dim(0), plate.dim(1), 1])], axis: 2)
        }
        let result = try backend.runInference(
            for: NFKInferenceRequest(inputs: [NFKInputImage: plate, NFKInputMask: hint]))
        let output = try Self.bytes(of: result.output(forKey: NFKOutputImage))
        XCTAssertEqual(output.width, 8)
        XCTAssertEqual(output.height, 6)
        for pixel in 0 ..< 48 {
            XCTAssertEqual(output.bytes[pixel * 4 + 3], 255, "pixel \(pixel)")
        }
    }

    // MARK: Sides a network cannot divide

    func testRealESRGANx2RunsAnOddSideAsTheReferencePadsIt() throws {
        try requireMLXRuntime()
        MLXRandom.seed(3)
        let net = NFKRealESRGANNet(features: 8, blocks: 1, growth: 4, scale: 2)
        let input = Self.image(height: 7, width: 9).expandedDimensions(axis: 0)
        let output = net(input)
        XCTAssertEqual(output.shape, [1, 14, 18, 3])
        let padded = Self.gathered(input, rows: Array(0 ..< 7) + [5], columns: Array(0 ..< 9) + [7])
        let expected = net(padded)[0..., 0 ..< 14, 0 ..< 18, 0...]
        XCTAssertLessThan(Self.maximumDifference(output, expected), 1e-5)
    }

    func testSwinIRUpscalesASideOffTheWindowAsTheTestScriptPadsIt() throws {
        try requireMLXRuntime()
        MLXRandom.seed(5)
        let net = NFKMLXSwinIRNet(.tiny)
        let image = Self.image(height: 10, width: 13)
        let output = net.upscaleAnySize(image)
        XCTAssertEqual(output.shape, [20, 26, 3])
        let padded = Self.gathered(image.expandedDimensions(axis: 0), rows: Array(0 ..< 10) + [9, 8],
                                   columns: Array(0 ..< 13) + [12, 11, 10])[0]
        XCTAssertLessThan(Self.maximumDifference(output, net.upscale(padded)[0 ..< 20, 0 ..< 26, 0...]), 1e-5)
    }

    func testHATUpscalesASideOffTheWindowAsTheReferencePadsIt() throws {
        try requireMLXRuntime()
        MLXRandom.seed(7)
        let configuration = NFKMLXHATConfiguration(dimensions: 12, groups: 1, blocksPerGroup: 2, heads: 2,
                                                   windowSize: 4, compressRatio: 3, squeezeFactor: 4,
                                                   upscale: 2, features: 8)
        let net = NFKMLXHATNet(configuration)
        let input = Self.image(height: 10, width: 13).expandedDimensions(axis: 0)
        let output = net.upscaleAnySize(input)
        XCTAssertEqual(output.shape, [1, 20, 26, 3])
        let padded = Self.gathered(input, rows: Array(0 ..< 10) + [8, 7], columns: Array(0 ..< 13) + [11, 10, 9])
        let expected = net.upscale(padded)[0..., 0 ..< 20, 0 ..< 26, 0...]
        XCTAssertLessThan(Self.maximumDifference(output, expected), 1e-5)
    }

    func testLaMaInpaintsASideOffTheModuloAsTheReferencePadsIt() throws {
        try requireMLXRuntime()
        MLXRandom.seed(11)
        var configuration = NFKMLXLaMaConfiguration()
        configuration.baseChannels = 8
        configuration.downsampling = 2
        configuration.blocks = 1
        configuration.ratio = 0.5
        let net = NFKMLXLaMa.makeNet(configuration)
        let image = Self.image(height: 10, width: 13)
        var maskValues = [Float](repeating: 0, count: 10 * 13)
        for row in 3 ..< 7 {
            for column in 4 ..< 9 {
                maskValues[row * 13 + column] = 0.3
            }
        }
        let mask = MLXArray(maskValues, [10, 13, 1])
        let output = net.inpaintAnySize(image, mask: mask)
        XCTAssertEqual(output.shape, [10, 13, 3])
        let rows = Array(0 ..< 10) + [9, 8, 7, 6, 5, 4]
        let columns = Array(0 ..< 13) + [12, 11, 10]
        let paddedImage = Self.gathered(image.expandedDimensions(axis: 0), rows: rows, columns: columns)[0]
        let paddedMask = Self.gathered((mask .> 0).asType(.float32).expandedDimensions(axis: 0),
                                       rows: rows, columns: columns)[0]
        let expected = net.inpaint(paddedImage, mask: paddedMask)[0 ..< 10, 0 ..< 13, 0...]
        XCTAssertLessThan(Self.maximumDifference(output, expected), 1e-5)
    }

    func testTheSiggraphColorizerRunsASideOffItsSubsampling() throws {
        try requireMLXRuntime()
        MLXRandom.seed(0)
        let net = NFKMLXSiggraphNet()
        net.train(false)
        let colorized = net.colorize(Self.image(height: 30, width: 30), side: 32)
        eval(colorized)
        XCTAssertEqual(colorized.shape, [30, 30, 3])
    }

    // MARK: Colorization

    func testECCV16ReadsThePillowBicubicResizesLightness() throws {
        try requireMLXRuntime()
        MLXRandom.seed(0)
        let net = NFKMLXColorizerNet(.tiny)
        net.train(false)
        let side = NFKMLXColorizerConfiguration.tiny.resolution
        let image = Self.image(height: 20, width: 28)
        let small = NFKMLXImagePreparation.pillowResized(image, height: side, width: side, filter: .bicubic)
        let reference = net.abPrediction(small).expandedDimensions(axis: 0)
        let expected = NFKMLXResample.resizeBilinear(reference, height: 20, width: 28)[0]
        XCTAssertLessThan(Self.maximumDifference(net.abPrediction(image), expected), 1e-4)
    }

    func testASiggraphHintReducesToTheNetworksGridByArea() throws {
        try requireMLXRuntime()
        let side = 4
        var hintValues = [Float](repeating: 0.5, count: 8 * 8 * 3)
        hintValues[0] = 1; hintValues[1] = 0; hintValues[2] = 0
        let hint = MLXArray(hintValues, [8, 8, 3])
        var maskValues = [Float](repeating: 0, count: 64)
        maskValues[0] = 1
        let mask = MLXArray(maskValues, [8, 8, 1])
        let hints = try XCTUnwrap(NFKMLXSiggraphNet.networkHints(hint: hint, mask: mask, side: side))
        XCTAssertEqual(hints.mask.shape, [1, side, side, 1])
        let hinted = hints.mask.reshaped([side * side]).asArray(Float.self)
        XCTAssertEqual(hinted[0], 1)
        XCTAssertEqual(hinted[1 ..< hinted.count].reduce(0, +), 0)
        let red = NFKLabColor.toLab(MLXArray([Float(1), 0, 0], [1, 1, 3]))[0, 0, 1 ..< 3].asArray(Float.self)
        let cell = hints.ab[0, 0, 0].asArray(Float.self)
        XCTAssertEqual(cell[0], red[0], accuracy: 1e-3)
        XCTAssertEqual(cell[1], red[1], accuracy: 1e-3)
    }

    func testDDColorBringsTheChromaBackByNearestNeighbor() throws {
        try requireMLXRuntime()
        MLXRandom.seed(7)
        let configuration = NFKMLXDDColorConfiguration.tiny
        let net = NFKMLXDDColor.makeNet(configuration)
        let side = configuration.inputSize
        let image = Self.image(height: side * 2, width: side * 2)
        let small = NFKMLXResample.resizeBilinear(image.expandedDimensions(axis: 0), height: side, width: side)[0]
        let smallLightness = NFKLabColor.toLab(small)[0..., 0..., 0 ..< 1]
        let gray = NFKLabColor.toRGB(concatenated([smallLightness, MLXArray.zeros([side, side, 2])], axis: 2))
        let chroma = NFKMLXResample.resizeNearest(net(gray.expandedDimensions(axis: 0)), height: side * 2,
                                                  width: side * 2)[0]
        let lightness = NFKLabColor.toLab(image)[0..., 0..., 0 ..< 1]
        let expected = NFKLabColor.toRGB(concatenated([lightness, chroma], axis: 2))
        XCTAssertLessThan(Self.maximumDifference(net.colorize(image), expected), 1e-4)
    }

    // MARK: Matting and saliency

    func testMODNetWorksAtTheReferenceSize() {
        XCTAssertTrue(NFKMLXMODNetNet.workingSize(height: 300, width: 400) == (512, 672))
        XCTAssertTrue(NFKMLXMODNetNet.workingSize(height: 1000, width: 800) == (640, 512))
        XCTAssertTrue(NFKMLXMODNetNet.workingSize(height: 600, width: 400) == (576, 384))
    }

    func testMODNetsForegroundIsThePlateStraight() throws {
        try requireMLXRuntime()
        let image = Self.image(height: 40, width: 56)
        var seen: [Int]?
        let matted = NFKMLXMODNetNet.matte(image) { input in
            seen = input.shape
            return input[0..., 0..., 0..., 0 ..< 1]
        }
        XCTAssertEqual(seen, [1, 512, 704, 3])
        XCTAssertEqual(matted.shape, [40, 56, 4])
        XCTAssertEqual(Self.maximumDifference(matted[0..., 0..., 0 ..< 3], image), 0)
    }

    func testRVMMattesASingleFrameAtTheAutomaticRatio() throws {
        try requireMLXRuntime()
        let image = Self.image(height: 24, width: 640)
        let alpha = MLXArray.ones([1, 24, 640, 1]) * 0.25
        var seen: (shape: [Int], ratio: Float)?
        let matted = NFKMLXRVMNet.matte(image) { frame, state, ratio in
            seen = (frame.shape, ratio)
            return (frame * 0.5, alpha, state)
        }
        XCTAssertEqual(seen?.shape, [1, 24, 640, 3])
        XCTAssertEqual(seen?.ratio, 0.8)
        let expected = concatenated([image * 0.5, MLXArray.ones([24, 640, 1]) * 0.25], axis: 2)
        XCTAssertLessThan(Self.maximumDifference(matted, expected), 1e-6)
        _ = NFKMLXRVMNet.matte(Self.image(height: 8, width: 12)) { frame, state, ratio in
            seen = (frame.shape, ratio)
            return (frame, frame[0..., 0..., 0..., 0 ..< 1], state)
        }
        XCTAssertEqual(seen?.ratio, 1)
    }

    // scikit-image 0.24's `resize(mode="constant")` of [0.4, 0.8, 0.6, 1] to 8 is [0.4, 0.5, 0.7, 0.75, 0.65, 0.7, 0.9, 0.75]:
    // the last value blends with black, and the first would read 0.3 without the hold at the smallest value.
    func testU2NetEnlargesAsScikitImageDoes() throws {
        try requireMLXRuntime()
        let weights = NFKMLXImagePreparation.scikitResizeWeights(from: 4, to: 8).matrix
        let line = matmul(weights, MLXArray([0.4, 0.8, 0.6, 1] as [Float], [4, 1])).reshaped([-1]).asArray(Float.self)
        for (own, expected) in zip(line, [0.3, 0.5, 0.7, 0.75, 0.65, 0.7, 0.9, 0.75] as [Float]) {
            XCTAssertEqual(own, expected, accuracy: 1e-6)
        }
        let even = NFKMLXU2Net.resized(MLXArray.ones([200, 90, 3]) * 0.5)
        XCTAssertEqual(even.shape, [NFKMLXU2Net.inputSize, NFKMLXU2Net.inputSize, 3])
        XCTAssertEqual(abs(even - 0.5).max().item(Float.self), 0, accuracy: 1e-6)
    }

    func testU2NetStretchesItsSaliencyAsNormPREDDoes() throws {
        try requireMLXRuntime()
        let side = NFKMLXU2Net.inputSize
        var seen: [Int]?
        let matte = NFKMLXU2Net.matte(Self.image(height: side, width: side)) { input in
            seen = input.shape
            return input.mean(axis: -1, keepDims: true) * 0.01 + 0.5
        }
        XCTAssertEqual(seen, [1, side, side, 3])
        XCTAssertEqual(matte.shape, [side, side, 1])
        XCTAssertEqual(matte.min().item(Float.self), 0)
        XCTAssertEqual(matte.max().item(Float.self), 1)
    }

    // MARK: Segmentation

    func testSegFormerResizesToItsProcessorSquareAndItsLogitsBack() throws {
        try requireMLXRuntime()
        MLXRandom.seed(0)
        XCTAssertEqual(NFKMLXSegFormerNet.processorSize, 512)
        let net = NFKMLXSegFormerNet(.tiny)
        let image = Self.image(height: 40, width: 56)
        let side = 32
        let resized = NFKMLXImagePreparation.pillowResized(image, height: side, width: side, filter: .bilinear)
        let scores = NFKMLXResample.resizeBilinear(net.logits(net.normalized(resized)), height: 40, width: 56)
        let expected = scores.argMax(axis: -1).asType(.float32) / Float(max(scores.dim(-1) - 1, 1))
        let segmented = net.segment(image, side: side).reshaped([40, 56])
        XCTAssertEqual(Self.maximumDifference(segmented, expected.reshaped([40, 56])), 0)
    }

    func testDeepLabResizesItsShorterSideToThePreset() throws {
        try requireMLXRuntime()
        MLXRandom.seed(0)
        XCTAssertEqual(NFKMLXDeepLabNet.presetSize, 520)
        XCTAssertTrue(NFKMLXDeepLabNet.presetShape(height: 30, width: 40) == (520, 693))
        XCTAssertTrue(NFKMLXDeepLabNet.presetShape(height: 40, width: 30) == (693, 520))
        let net = NFKMLXDeepLab.makeNet(.tiny)
        let image = Self.image(height: 30, width: 40)
        let (height, width) = (24, 32)
        let resized = NFKMLXImagePreparation.pillowResized(image, height: height, width: width, filter: .bilinear)
        let scores = net.logits(NFKMLXDeepLabNet.normalized(resized).expandedDimensions(axis: 0))
        let full = NFKMLXResample.resizeBilinear(NFKMLXResample.resizeBilinear(scores, height: height, width: width),
                                                 height: 30, width: 40)
        let expected = full.argMax(axis: -1).asType(.float32) / Float(max(full.dim(-1) - 1, 1))
        let segmented = net.segment(image, shorterSide: height).reshaped([30, 40])
        XCTAssertEqual(Self.maximumDifference(segmented, expected.reshaped([30, 40])), 0)
    }

    func testBiSeNetSegmentsWithTheCityscapesStatistics() throws {
        try requireMLXRuntime()
        let normalized = NFKMLXBiSeNetNet.cityscapesNormalized(MLXArray.ones([1, 1, 1, 3]) * 0.5)
            .reshaped([3]).asArray(Float.self)
        XCTAssertEqual(normalized[0], (0.5 - 0.3257) / 0.2112, accuracy: 1e-5)
        XCTAssertEqual(normalized[1], (0.5 - 0.3690) / 0.2148, accuracy: 1e-5)
        XCTAssertEqual(normalized[2], (0.5 - 0.3223) / 0.2115, accuracy: 1e-5)
    }

    func testSAMFitsTheLongerSideAndReturnsThePlatesSize() throws {
        try requireMLXRuntime()
        XCTAssertTrue(NFKMLXSAMHolder.preprocessSize(height: 300, width: 401, longest: 64) == (48, 64))
        XCTAssertTrue(NFKMLXSAMHolder.preprocessSize(height: 50, width: 20, longest: 64) == (64, 26))
        MLXRandom.seed(3)
        var configuration = NFKMLXSAMConfiguration()
        configuration.imageSize = 64
        configuration.encoderEmbed = 32
        configuration.encoderHeads = 2
        configuration.embedDim = 32
        configuration.decoderDepth = 2
        configuration.decoderHeads = 2
        configuration.encoderDepth = 2
        configuration.windowSize = 2
        configuration.globalAttnIndexes = [1]
        let holder = NFKMLXSAMHolder(NFKMLXSAM.makeNet(configuration))
        let plate = Self.image(height: 30, width: 40)
        let segmented = holder.segment(plate, point: (x: 0.5, y: 0.5))
        XCTAssertEqual(segmented.shape, [30, 40, 4])
        XCTAssertEqual(Self.maximumDifference(segmented[0..., 0..., 0 ..< 3], plate), 0)
    }

    // MARK: Restoration

    func testNAFNetLocalPoolingAveragesTheReferencesWindow() throws {
        try requireMLXRuntime()
        let (height, width, channels) = (5, 7, 2)
        let values = (0 ..< height * width * channels).map { Float(($0 * 13) % 17) }
        let x = MLXArray(values, [1, height, width, channels])
        func value(_ row: Int, _ column: Int, _ channel: Int) -> Float {
            values[(row * width + column) * channels + channel]
        }
        func expected(kernel: Int) -> [Float] {
            let (k1, k2) = (min(height, kernel), min(width, kernel))
            let (outHeight, outWidth) = (height - k1 + 1, width - k2 + 1)
            let (top, left) = ((height - outHeight) / 2, (width - outWidth) / 2)
            var result = [Float]()
            for row in 0 ..< height {
                for column in 0 ..< width {
                    let r = min(max(row - top, 0), outHeight - 1), c = min(max(column - left, 0), outWidth - 1)
                    for channel in 0 ..< channels {
                        var sum: Float = 0
                        for dy in 0 ..< k1 {
                            for dx in 0 ..< k2 {
                                sum += value(r + dy, c + dx, channel)
                            }
                        }
                        result.append(sum / Float(k1 * k2))
                    }
                }
            }
            return result
        }
        for kernel in [3, 6] {
            let pooled = NFKNAFBlock.pooled(x, kernel: kernel)
            XCTAssertEqual(pooled.shape, [1, height, width, channels])
            for (actual, reference) in zip(pooled.asArray(Float.self), expected(kernel: kernel)) {
                XCTAssertEqual(actual, reference, accuracy: 1e-4, "kernel \(kernel)")
            }
        }
        let global = NFKNAFBlock.pooled(x, kernel: 7).reshaped([channels]).asArray(Float.self)
        for channel in 0 ..< channels {
            let mean = (0 ..< height * width).map { values[$0 * channels + channel] }.reduce(0, +) / Float(height * width)
            XCTAssertEqual(global[channel], mean, accuracy: 1e-4)
        }
    }

    func testEachSwinIRAndNAFNetReleaseReportsItsOwnName() throws {
        try requireMLXRuntime()
        let swinIR = try NFKMLXSwinIR.backend(variant: .classicalX3, weightsURL: nil)
        XCTAssertEqual(swinIR.backendIdentifier, NFKMLXCatalogImage.swinIRName(.classicalX3))
        XCTAssertNotEqual(swinIR.backendIdentifier, NFKMLXSwinIR.modelName)
        let nafNet = try NFKMLXNAFNet.backend(variant: .goPro, weightsURL: nil)
        XCTAssertEqual(nafNet.backendIdentifier, NFKMLXCatalogImage.nafNetName(.goPro))
        XCTAssertNotEqual(nafNet.backendIdentifier, NFKMLXCatalogImage.nafNetName(.sidd))
    }

    // MARK: Faces

    private final class RecordingDetector: NFKMLXFaceDetecting, @unchecked Sendable {
        var seen: (width: Int, height: Int)?
        let faces: [NFKFaceObservation]
        init(faces: [NFKFaceObservation]) { self.faces = faces }
        func faces(in image: CGImage) throws -> [NFKFaceObservation] {
            seen = (image.width, image.height)
            return faces
        }
    }

    static func face(_ landmarks: [CGPoint]) -> NFKFaceObservation {
        NFKFaceObservation(boundingBox: CGRect(x: 0, y: 0, width: 40, height: 40), landmarks: landmarks, confidence: 1)
    }

    func testCodeFormerMeasuresTheEyeDistanceAsTheReferenceIndexesIt() {
        let face = Self.face([CGPoint(x: 10, y: 10), CGPoint(x: 14, y: 11), CGPoint(x: 12, y: 15),
                              CGPoint(x: 10, y: 20), CGPoint(x: 14, y: 20)])
        XCTAssertEqual(NFKMLXCodeFormer.eyeDistance(of: face), 5.0.squareRoot(), accuracy: 1e-9)
    }

    func testCodeFormerSkipsAFaceWhoseEyesAreCloserThanTheThreshold() throws {
        try requireMLXRuntime()
        let photo = Self.straightImage([UInt8](repeating: 90, count: 64 * 64 * 4), width: 64, height: 64)
        let detector = RecordingDetector(faces: [Self.face([CGPoint(x: 30, y: 30), CGPoint(x: 31, y: 30),
                                                            CGPoint(x: 30.5, y: 31), CGPoint(x: 30, y: 33),
                                                            CGPoint(x: 31, y: 33)])])
        let restored = try NFKMLXCodeFormer.restoreFaces(in: photo, using: NFKMLXCodeFormerNet(.tiny), detector: detector)
        XCTAssertTrue(restored === photo)
    }

    func testTheScaledDetectorReadsTheShorterSideAtTheReferenceSize() throws {
        try requireMLXRuntime()
        XCTAssertEqual(NFKMLXCodeFormer.detectorShorterSide, 640)
        let base = RecordingDetector(faces: [Self.face([CGPoint(x: 20, y: 30), CGPoint(x: 26, y: 30),
                                                        CGPoint(x: 23, y: 34), CGPoint(x: 21, y: 38),
                                                        CGPoint(x: 25, y: 38)])])
        let detector = NFKMLXScaledFaceDetector(base, shorterSide: 32)
        let photo = Self.straightImage([UInt8](repeating: 255, count: 16 * 24 * 4), width: 16, height: 24)
        let faces = try detector.faces(in: photo)
        XCTAssertEqual(base.seen?.width, 32)
        XCTAssertEqual(base.seen?.height, 48)
        let first = try XCTUnwrap(faces.first)
        XCTAssertEqual(first.leftEye.x, 10, accuracy: 1e-6)
        XCTAssertEqual(first.leftEye.y, 15, accuracy: 1e-6)
    }

    func testTheAlignedCropFillsOutsideThePhotographWithTheReferencesGray() throws {
        var bytes = [UInt8](repeating: 0, count: 64 * 64 * 4)
        for pixel in 0 ..< 64 * 64 {
            bytes[pixel * 4 + 3] = 255
        }
        let photo = Self.straightImage(bytes, width: 64, height: 64)
        let landmarks = NFKMLXFaceAlignment.template512.map { CGPoint(x: $0.x * 0.1 - 20, y: $0.y * 0.1 + 5) }
        let (crop, _) = try XCTUnwrap(NFKMLXFaceAlignment.alignedCrop(from: photo, face: Self.face(landmarks),
                                                                      side: 32))
        let read = NFKMLXImageBridge.rgbaBytes(from: crop, colorSpace: CGColorSpaceCreateDeviceRGB())
        let left = (16 * read.width + 0) * 4
        XCTAssertEqual(Int(read.bytes[left]), 132, accuracy: 2)
        XCTAssertEqual(Int(read.bytes[left + 1]), 133, accuracy: 2)
        XCTAssertEqual(Int(read.bytes[left + 2]), 135, accuracy: 2)
        let right = (16 * read.width + read.width - 1) * 4
        XCTAssertLessThanOrEqual(Int(read.bytes[right]), 2)
    }

    // MARK: Style

    func testAdaINResizesItsShorterSideTo512() throws {
        try requireMLXRuntime()
        XCTAssertEqual(NFKMLXAdaIN.referenceShorterSide, 512)
        XCTAssertEqual(NFKMLXAdaIN.resized(MLXArray.zeros([700, 512, 3])).shape, [700, 512, 3])
        XCTAssertEqual(NFKMLXAdaIN.resized(MLXArray.zeros([30, 40, 3]), shorterSide: 52).shape, [52, 69, 3])
        XCTAssertEqual(NFKMLXAdaIN.resized(MLXArray.zeros([40, 30, 3]), shorterSide: 52).shape, [69, 52, 3])
    }

    func testAdaINsRegistryRouteFindsTheEncoderOrRefuses() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("adain-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let decoder = directory.appendingPathComponent("decoder.pth")
        try Data().write(to: decoder)
        let cached = NFKMLXDownload.cachedURLFile(URL(string: NFKMLXAdaIN.encoderAddress)!, besideSnapshot: directory,
                                                  repository: nil)
        if cached == nil {
            XCTAssertThrowsError(try NFKMLXAdaIN.encoderURL(forDecoderAt: decoder))
        }
        let encoder = directory.appendingPathComponent("vgg_normalised.pth")
        try Data().write(to: encoder)
        XCTAssertEqual(try NFKMLXAdaIN.encoderURL(forDecoderAt: decoder).standardizedFileURL, encoder.standardizedFileURL)
    }

    func testAdaINsCatalogRowDownloadsTheEncoderBesideTheDecoder() throws {
        let source = try XCTUnwrap(NFKMLXCatalogImage.adaIN.variants.first?.source)
        XCTAssertEqual(source.kind, NFKModelSourceKindURL)
        XCTAssertEqual(source.files.map(\.path), ["decoder.pth", "vgg_normalised.pth"])
        let encoder = try XCTUnwrap(source.files.last)
        XCTAssertEqual(encoder.url?.absoluteString, NFKMLXAdaIN.encoderAddress)
        XCTAssertFalse(encoder.isOptional)
    }

    func testAdaINFindsTheEncoderInTheCacheThatHoldsTheDecoder() throws {
        let cache = FileManager.default.temporaryDirectory.appendingPathComponent("adain-cache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cache) }
        let hub = NFKHFHub(cacheDirectoryURL: cache)
        let decoderAddress = try XCTUnwrap(URL(string: "https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/decoder.pth"))
        let decoder = try XCTUnwrap(hub.localURL(for: decoderAddress, fileName: "decoder.pth"))
        let encoder = try XCTUnwrap(hub.localURL(for: try XCTUnwrap(URL(string: NFKMLXAdaIN.encoderAddress)),
                                                 fileName: "vgg_normalised.pth"))
        for file in [decoder, encoder] {
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([0]).write(to: file)
        }
        XCTAssertEqual(try NFKMLXAdaIN.encoderURL(forDecoderAt: decoder).standardizedFileURL, encoder.standardizedFileURL)
    }

    // MARK: Depth Anything 3

    func testDepthAnything3PreparesTheReferencesSizes() {
        let landscape = NFKMLXDepthAnything3Net.processedSizes(height: 300, width: 400)
        XCTAssertTrue(landscape.scaled == (378, 504))
        XCTAssertTrue(landscape.final == (378, 504))
        let video = NFKMLXDepthAnything3Net.processedSizes(height: 1080, width: 1920)
        XCTAssertTrue(video.scaled == (284, 504))
        XCTAssertTrue(video.final == (280, 504))
        let portrait = NFKMLXDepthAnything3Net.processedSizes(height: 504, width: 200)
        XCTAssertTrue(portrait.final == (504, 196))
    }

    func testDepthAnything3ResamplesItsPositionEmbeddingAsDINOv2Does() throws {
        try requireMLXRuntime()
        let (side, dimensions, rows, columns) = (4, 2, 3, 5)
        let values = (0 ..< (side * side + 1) * dimensions).map { Float(($0 * 7) % 11) - 5 }
        let stored = MLXArray(values, [1, side * side + 1, dimensions])
        XCTAssertEqual(Self.maximumDifference(NFKDA3Encoder.positionEmbedding(stored, rows: side, columns: side),
                                              stored), 0)
        func taps(_ output: Int, count: Int) -> [(Int, Double)] {
            let a = -0.75
            let x = (Double(output) + 0.5) * Double(side) / (Double(count) + 0.1) - 0.5
            let base = Int(x.rounded(.down)), t = x - Double(base)
            func near(_ d: Double) -> Double { ((a + 2) * d - (a + 3)) * d * d + 1 }
            func far(_ d: Double) -> Double { ((a * d - 5 * a) * d + 8 * a) * d - 4 * a }
            let weights = [far(t + 1), near(t), near(1 - t), far(2 - t)]
            return weights.enumerated().map { (min(max(base - 1 + $0.offset, 0), side - 1), $0.element) }
        }
        let resampled = NFKDA3Encoder.positionEmbedding(stored, rows: rows, columns: columns)
        XCTAssertEqual(resampled.shape, [1, rows * columns + 1, dimensions])
        let actual = resampled.asArray(Float.self)
        for channel in 0 ..< dimensions {
            XCTAssertEqual(actual[channel], values[channel])
        }
        for row in 0 ..< rows {
            for column in 0 ..< columns {
                for channel in 0 ..< dimensions {
                    var sum = 0.0
                    for (sourceRow, rowWeight) in taps(row, count: rows) {
                        for (sourceColumn, columnWeight) in taps(column, count: columns) {
                            let index = (1 + sourceRow * side + sourceColumn) * dimensions + channel
                            sum += rowWeight * columnWeight * Double(values[index])
                        }
                    }
                    let index = (1 + row * columns + column) * dimensions + channel
                    XCTAssertEqual(Double(actual[index]), sum, accuracy: 1e-4)
                }
            }
        }
    }

    func testDepthAnything3DrawsTheNearestDepthBrightest() throws {
        try requireMLXRuntime()
        let net = NFKMLXDepthAnything3.makeNet(.small)
        let depth = MLXArray([Float(1), 2, 4, 8], [1, 2, 2])
        let gray = net.grayscaleDepth(depth, height: 2, width: 2)[0..., 0..., 0].reshaped([4]).asArray(Float.self)
        XCTAssertEqual(gray[0], 1, accuracy: 1e-6)
        XCTAssertEqual(gray[3], 0, accuracy: 1e-6)
        XCTAssertGreaterThan(gray[1], gray[2])
    }
}
