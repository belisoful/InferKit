//
//  NFKMLXVisionLanguageInputTests.swift
//  InferKitMLXTests
//
//  Weight-free tests of how the vision-language and multimodal models prepare their inputs and read their
//  outputs: the resize arithmetic, filters, and alpha handling of the image processors, the audio front
//  ends' length limits, the Qwen3-VL reranker's per-image positions, the Sa2VA mask, and Florence-2's
//  region text. The expected values follow the release processors' own arithmetic.
//

import XCTest
import CoreGraphics
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXVisionLanguageInputTests: XCTestCase {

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

    /// A `width × height` image in straight (unpremultiplied) RGBA, every pixel `pixel`.
    private static func straightImage(width: Int, height: Int, pixel: [UInt8]) -> CGImage {
        let bytes = (0 ..< width * height).flatMap { _ in pixel }
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue), provider: provider,
                       decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    /// A `side × side` opaque image whose every third column is white and the rest black: a mean level of 85.
    private static func stripes(side: Int) -> CGImage {
        let bytes = (0 ..< side * side).flatMap { index -> [UInt8] in
            let level: UInt8 = (index % side) % 3 == 0 ? 255 : 0
            return [level, level, level, 255]
        }
        return CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: side * 4,
                       space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: CGDataProvider(data: Data(bytes) as CFData)!, decode: nil,
                       shouldInterpolate: false, intent: .defaultIntent)!
    }

    private static func values(_ array: MLXArray) -> [Float] {
        array.asType(.float32).asArray(Float.self)
    }

    // MARK: Qwen3-VL

    func testSmartResizeRoundsAHalfMultipleToTheEvenOne() {
        let processor = NFKMLXQwen3VLImageProcessor()
        XCTAssertTrue(processor.smartResize(height: 720, width: 1280) == (704, 1280), "720 / 32 = 22.5 rounds to 22")
        XCTAssertTrue(processor.smartResize(height: 1280, width: 720) == (1280, 704))
        XCTAssertTrue(processor.smartResize(height: 720, width: 1296) == (704, 1280), "1296 / 32 = 40.5 rounds to 40")
    }

    func testQwen3VLCompositesATransparentPictureOntoWhite() throws {
        try requireMLXRuntime()
        let processor = NFKMLXQwen3VLBackendTests.processor
        let transparent = processor.process(Self.straightImage(width: 8, height: 8, pixel: [10, 20, 30, 0]))
        let white = processor.process(NFKMLXBackendTestSupport.solidImage(width: 8, height: 8, gray: 255))
        XCTAssertTrue(transparent.grid == white.grid)
        XCTAssertEqual(Self.values(transparent.pixelValues), Self.values(white.pixelValues))
    }

    func testTheRerankerPositionsEachImageByItsOwnGrid() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(9)
        let vision = NFKMLXQwen3VLVisionNet(NFKMLXQwen3VLBackendTests.vision)
        let decoder = NFKMLXLanguage.makeNet(NFKMLXQwen3VLBackendTests.decoder)
        let tokenizer = try NFKMLXQwen3VLBackendTests.tokenizer()
        let processor = NFKMLXQwen3VLBackendTests.processor
        let reranker = NFKMLXQwen3VLReranker(visionNet: vision, decoder: decoder, tokenizer: tokenizer,
                                             processor: processor, yesToken: 1, noToken: 2)
        let square = NFKMLXBackendTestSupport.solidImage(width: 8, height: 8, gray: 40)
        let wide = NFKMLXBackendTestSupport.solidImage(width: 16, height: 4, gray: 200)

        let prepared = [processor.process(square), processor.process(wide)]
        let grids = prepared.map(\.grid)
        XCTAssertTrue(grids[0] == (1, 4, 4) && grids[1] == (1, 2, 8), "two shapes, four merged tokens each")
        let towers = prepared.map { vision($0.pixelValues, grid: $0.grid) }
        let features = concatenated(towers.map { $0.0.reshaped([-1, decoder.configuration.hiddenSize]) }, axis: 0)
        let deepstack = (0 ..< towers[0].1.count).map { level in
            concatenated(towers.map { $0.1[level].reshaped([-1, $0.1[level].dim(-1)]) }, axis: 0)
        }
        let ids = tokenizer.encode(NFKMLXQwen3VLReranker.prompt(
            query: "a", queryImageTokens: 4, document: "b", documentImageTokens: 4, instruction: nil)).map(\.intValue)
        func score(_ positions: [(t: Int, h: Int, w: Int)]) -> Double {
            let hidden = NFKMLXQwen3VL.hiddenStates(decoder: decoder, inputIds: ids, visionFeatures: features,
                                                    deepstack: deepstack, grids: positions)
            let last = hidden[0..., (hidden.dim(1) - 1)...]
            return NFKMLXQwen3VLReranker.score(logits: decoder.logits(fromHidden: last), yesToken: 1, noToken: 2)
        }
        let expected = score(grids)
        XCTAssertGreaterThan(abs(expected - score([grids[0], grids[0]])), 1e-6,
                             "the first image's grid places the second image elsewhere")
        XCTAssertEqual(reranker.score(query: "a", queryImage: square, document: "b", documentImage: wide),
                       expected, accuracy: 1e-6)
    }

    // MARK: Sa2VA

    func testSa2VAResizesAsProcessVisionInfoBeforeTheImageProcessor() throws {
        XCTAssertTrue(NFKMLXSa2VAQwen.visionInfoSize(height: 360, width: 640) == (364, 644))
        XCTAssertTrue(NFKMLXSa2VAQwen.visionInfoSize(height: 667, width: 1000) == (672, 1008))
        XCTAssertTrue(NFKMLXSa2VAQwen.visionInfoSize(height: 200, width: 300) == (196, 308))
        XCTAssertTrue(NFKMLXSa2VAQwen.visionInfoSize(height: 3000, width: 20) == (2996, 28), "a side is at least 28")

        try requireMLXRuntime()
        func grid(patch: Int) -> (t: Int, h: Int, w: Int) {
            let processor = NFKMLXQwen3VLImageProcessor(patchSize: patch, minPixels: 1, maxPixels: 1 << 30)
            let rgb = [UInt8](repeating: 90, count: 20 * 30 * 3)
            return NFKMLXSa2VAQwen.process(rgb: rgb, width: 20, height: 30, processor: processor).grid
        }
        // 20 × 30 resizes to 56 × 84 first. The image processor alone would read 32 × 32 and 28 × 28.
        XCTAssertTrue(NFKMLXSa2VAQwen.visionInfoSize(height: 30, width: 20) == (84, 56))
        XCTAssertTrue(grid(patch: 16) == (1, 6, 4), "96 × 64 at Qwen3-VL's factor of 32")
        XCTAssertTrue(grid(patch: 14) == (1, 6, 4), "84 × 56 at Qwen2.5-VL's factor of 28")
    }

    func testTheSa2VAMaskIsTheImagesSizeResizedBeforeTheThreshold() throws {
        try requireMLXRuntime()
        let logits = MLXArray([Float(-1), 3, -1, 3]).reshaped([1, 2, 2])
        let mask = try XCTUnwrap(NFKMLXSa2VABackend.maskImage(logits, width: 8, height: 3))
        XCTAssertEqual(mask.width, 8)
        XCTAssertEqual(mask.height, 3)
        // Bilinear logits along a row, align_corners false: -1, -1, -0.5, 0.5, 1.5, 2.5, 3, 3.
        let row: [UInt8] = [0, 0, 0, 255, 255, 255, 255, 255]
        XCTAssertEqual([UInt8](mask.dataProvider!.data! as Data), row + row + row)
    }

    func testSa2VAGeneratesUpToTheReleasesTokenBudget() {
        XCTAssertEqual(NFKMLXSa2VA.maximumTokens, 2048, "predict_forward's max_new_tokens")
    }

    // MARK: SmolVLM2

    func testSmolVLMTilesAsTheReferencesIntegerArithmetic() {
        func grid(_ width: Int, _ height: Int) -> (rows: Int, cols: Int) {
            NFKMLXSmolVLMImageProcessor.tileGrid(width: width, height: height, tileSize: 512, longestEdge: 2048)
        }
        XCTAssertTrue(grid(1999, 1000) == (2, 4), "2048 × 1024, where rounding gives 1025 and three rows")
        XCTAssertTrue(grid(1000, 1999) == (4, 2))
        XCTAssertTrue(grid(2048, 1025) == (3, 4))
        XCTAssertTrue(grid(640, 480) == (3, 4))
    }

    // MARK: Gemma 3, Gemma 3n, Florence-2

    func testTheGemmaAndFlorenceProcessorsAverageAPictureDown() throws {
        try requireMLXRuntime()
        let stripes = Self.stripes(side: 48)
        let levels: [(String, [Float])] = [
            ("Gemma 3", Self.values(try NFKMLXGemma3ImageProcessor.pixelValues(from: stripes, imageSize: 8))
                .map { $0 * 127.5 + 127.5 }),
            ("Gemma 3n", Self.values(try NFKMLXGemma3nImageProcessor.pixelValues(from: stripes, imageSize: 8))
                .map { $0 * 255 }),
            ("Florence-2", Self.values(try NFKMLXFlorence2Processor.pixelValues(stripes, side: 8)).enumerated()
                .map { index, value in
                    let mean: [Float] = [0.485, 0.456, 0.406], std: [Float] = [0.229, 0.224, 0.225]
                    return (value * std[index % 3] + mean[index % 3]) * 255
                }),
        ]
        // A two-tap sampler at this scale reads one white and one black column: 127.5 everywhere.
        for (model, pixels) in levels {
            XCTAssertEqual(pixels.count, 8 * 8 * 3, model)
            for level in pixels {
                XCTAssertEqual(level, 85, accuracy: 15, "\(model) averages the columns")
            }
        }
    }

    func testTheGemmaAndFlorenceProcessorsKeepTheColorUnderAlpha() throws {
        try requireMLXRuntime()
        let transparent = Self.straightImage(width: 4, height: 4, pixel: [200, 100, 50, 0])
        let opaque = Self.straightImage(width: 4, height: 4, pixel: [200, 100, 50, 255])
        let processors: [(String, (CGImage) throws -> MLXArray)] = [
            ("Gemma 3", { try NFKMLXGemma3ImageProcessor.pixelValues(from: $0, imageSize: 4) }),
            ("Gemma 3n", { try NFKMLXGemma3nImageProcessor.pixelValues(from: $0, imageSize: 4) }),
            ("Florence-2", { try NFKMLXFlorence2Processor.pixelValues($0, side: 4) }),
        ]
        for (model, process) in processors {
            XCTAssertEqual(Self.values(try process(transparent)), Self.values(try process(opaque)),
                           "\(model) drops alpha as convert(\"RGB\") does")
        }
    }

    // MARK: Florence-2

    func testFlorenceRegionTextBecomesLabeledQuadrilaterals() throws {
        let corners = "<loc_100><loc_200><loc_300><loc_200><loc_300><loc_400><loc_100><loc_400>"
        let detections = NFKMLXFlorence2Processor.parseRegionText(
            "</s>Hello" + corners + "World<loc_0><loc_0><loc_999><loc_0><loc_999><loc_9><loc_0><loc_9></s>")
        XCTAssertEqual(detections.map(\.label), ["Hello", "World"])
        let region = try XCTUnwrap(detections.first?.quadrilateral)
        XCTAssertEqual(region.topLeft.x, 0.1005, accuracy: 1e-9)
        XCTAssertEqual(region.topLeft.y, 0.2005, accuracy: 1e-9)
        XCTAssertEqual(region.topRight.x, 0.3005, accuracy: 1e-9)
        XCTAssertEqual(region.bottomRight.y, 0.4005, accuracy: 1e-9)
        XCTAssertEqual(region.bottomLeft.x, 0.1005, accuracy: 1e-9)
        XCTAssertEqual(region.bottomLeft.y, 0.4005, accuracy: 1e-9)
    }

    // MARK: Audio front ends

    func testPhi4RefusesAClipShorterThanOneFrame() throws {
        try requireMLXRuntime()
        XCTAssertEqual(NFKMLXPhi4MMAudioFeatures.logMel([Float](repeating: 0.1, count: 300)).dim(0), 0)
        XCTAssertEqual(NFKMLXPhi4MMAudioFeatures.logMel([Float](repeating: 0.1, count: 400)).dim(0), 1)
        XCTAssertThrowsError(try NFKMLXPhi4MMAudioFeatures.logMel([Float](repeating: 0.1, count: 300),
                                                                   sampleRate: 16_000))
    }

    func testPhi4ReadsAClipAtAnyRateAsTheSameClipAt16Kilohertz() throws {
        try requireMLXRuntime()
        func tone(rate: Int) -> [Float] {
            (0 ..< rate / 2).map { Float(sin(2 * Double.pi * 1000 * Double($0) / Double(rate))) * 0.5 }
        }
        func strongestBands(_ features: MLXArray) -> [Int] {
            let middle = features[5 ..< (features.dim(0) - 5)]
            return argMax(middle, axis: 1).asArray(Int32.self).map(Int.init)
        }
        let reference = try NFKMLXPhi4MMAudioFeatures.logMel(tone(rate: 16_000), sampleRate: 16_000)
        XCTAssertEqual(reference.dim(0), 48, "half a second in 10 ms hops")
        for rate in [44_100, 22_050, 24_000, 11_025] {
            let features = try NFKMLXPhi4MMAudioFeatures.logMel(tone(rate: rate), sampleRate: rate)
            XCTAssertEqual(features.shape, reference.shape, "\(rate) Hz frame count")
            XCTAssertEqual(strongestBands(features), strongestBands(reference), "\(rate) Hz reads the 1 kHz tone")
        }
    }

    func testTheGemmaAudioFrontEndsReadTheFirstThirtySeconds() throws {
        try requireMLXRuntime()
        var gemma3n = NFKMLXGemma3nAudioFeatures()
        var gemma4 = NFKMLXGemma4AudioFeatureExtractor()
        XCTAssertEqual(gemma3n.maximumSamples, 480_000, "30 seconds at 16 kHz")
        XCTAssertEqual(gemma4.maximumSamples, 480_000, "30 seconds at 16 kHz")
        // The cut is read at a 4,000-sample cap so the features stay small.
        gemma3n.maximumSamples = 4_000
        gemma4.maximumSamples = 4_000
        let samples = (0 ..< 4_000 + 1_600).map { Float(sin(Double($0) * 0.01)) * 0.5 }
        let first = Array(samples.prefix(4_000))

        let whole3n = gemma3n(MLXArray(samples)), cut3n = gemma3n(MLXArray(first))
        XCTAssertEqual(whole3n.shape, cut3n.shape)
        XCTAssertEqual(whole3n.dim(1), gemma3n.frameCount(samples: 4_000))
        XCTAssertTrue(MLX.allClose(whole3n, cut3n).item(Bool.self))

        let whole4 = gemma4.features(samples), cut4 = gemma4.features(first)
        XCTAssertEqual(whole4.shape, cut4.shape)
        XCTAssertTrue(MLX.allClose(whole4, cut4).item(Bool.self))
    }
}
