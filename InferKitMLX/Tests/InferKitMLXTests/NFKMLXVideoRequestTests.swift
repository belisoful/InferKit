//
//  NFKMLXVideoRequestTests.swift
//  InferKitMLXTests
//
//  How the video models take a request without weights: each release's own defaults, the clip size an image
//  gives, the requests a model refuses with an error, the frames a long source is read by, and the audio track
//  a speech- or music-driven clip carries. A test that reaches MLX calls `requireMLXRuntime()` first.
//

import AVFoundation
import CoreGraphics
import InferKit
import MLX
import XCTest
@testable import InferKitMLX

final class NFKMLXVideoRequestTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    /// A picture whose columns hold `columns` colors left to right, each band `bandWidth` wide.
    private func bandedImage(_ columns: [(UInt8, UInt8, UInt8)], bandWidth: Int, height: Int) -> CGImage {
        let width = columns.count * bandWidth
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0 ..< height {
            for x in 0 ..< width {
                let color = columns[x / bandWidth]
                (bytes[(y * width + x) * 4], bytes[(y * width + x) * 4 + 1], bytes[(y * width + x) * 4 + 2]) = color
            }
        }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: CGDataProvider(data: Data(bytes) as CFData)!, decode: nil, shouldInterpolate: false,
                       intent: .defaultIntent)!
    }

    private func grayImage(width: Int, height: Int, level: UInt8 = 128) -> CGImage {
        bandedImage([(level, level, level)], bandWidth: width, height: height)
    }

    private func assertRefuses<T>(_ expression: @autoclosure () throws -> T, mentioning text: String,
                               file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try expression(), file: file, line: line) { error in
            guard case NFKMLXError.unsupportedConfiguration(let detail) = error else {
                return XCTFail("expected unsupportedConfiguration, got \(error)", file: file, line: line)
            }
            XCTAssertTrue(detail.contains(text), detail, file: file, line: line)
        }
    }

    private func assertRefusesAudio<T>(_ expression: @autoclosure () throws -> T, code: NFKInferenceError,
                                       mentioning text: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try expression(), file: file, line: line) { error in
            let error = error as NSError
            XCTAssertEqual(error.domain, NFKInferenceErrorDomain, file: file, line: line)
            XCTAssertEqual(error.code, code.rawValue, error.localizedDescription, file: file, line: line)
            XCTAssertTrue(error.localizedDescription.contains(text), error.localizedDescription, file: file, line: line)
        }
    }

    private func option(_ name: String, _ key: String) throws -> NFKModelOption? {
        let entry = try XCTUnwrap(NFKMLXCatalogVideo.entries.first { $0.identifier == name }, name)
        return try entry.descriptor().option(withKey: key)
    }

    // MARK: Wan release defaults

    func testEachWanReleaseSamplesAtItsOwnDefaults() {
        typealias Values = NFKMLXWanReleaseDefaults.Values
        XCTAssertEqual(NFKMLXWanReleaseDefaults.of(hasExperts: true, imageToVideo: false, startsFromImage: false),
                       Values(steps: 40, guidance: 4, lowNoiseGuidance: 3, frames: 81, width: 832, height: 480),
                       "Wan 2.2 T2V-A14B")
        XCTAssertEqual(NFKMLXWanReleaseDefaults.of(hasExperts: true, imageToVideo: true, startsFromImage: false),
                       Values(steps: 40, guidance: 3.5, lowNoiseGuidance: nil, frames: 81, width: 832, height: 480),
                       "Wan 2.2 I2V-A14B")
        XCTAssertEqual(NFKMLXWanReleaseDefaults.of(hasExperts: false, imageToVideo: false, startsFromImage: true),
                       Values(steps: 50, guidance: 5, lowNoiseGuidance: nil, frames: 121, width: 1280, height: 704),
                       "Wan 2.2 TI2V-5B")
        XCTAssertEqual(NFKMLXWanReleaseDefaults.of(hasExperts: false, imageToVideo: false, startsFromImage: false),
                       Values(steps: 50, guidance: 5, lowNoiseGuidance: nil, frames: 81, width: 832, height: 480),
                       "Wan 2.1")
    }

    func testTheWanCatalogRowsStateEachReleasesDefaults() throws {
        XCTAssertEqual(try option("wan2.2-ti2v-5b", NFKParameterFrameCount)?.defaultValue as? Int, 121)
        XCTAssertEqual(try option("wan2.2-ti2v-5b", NFKParameterWidth)?.defaultValue as? Int, 1280)
        XCTAssertEqual(try option("wan2.2-ti2v-5b", NFKParameterHeight)?.defaultValue as? Int, 704)
        XCTAssertEqual(try option("wan2.2-t2v-a14b", NFKParameterSteps)?.defaultValue as? Int, 40)
        XCTAssertEqual(try option("wan2.2-t2v-a14b", NFKParameterGuidanceScale)?.defaultValue as? Double, 4)
        XCTAssertEqual(try option("wan2.2-t2v-a14b", NFKMLXGenerationParameterKey.lowNoiseGuidanceScale)?.defaultValue as? Double, 3)
        XCTAssertEqual(try option("wan2.2-i2v-a14b", NFKParameterSteps)?.defaultValue as? Int, 40)
        XCTAssertEqual(try option("wan2.2-i2v-a14b", NFKParameterGuidanceScale)?.defaultValue as? Double, 3.5)
        XCTAssertNil(try option("wan2.2-i2v-a14b", NFKParameterWidth)?.defaultValue, "the first frame's shape sizes the clip")
        XCTAssertEqual(try option(NFKMLXWanVideoGenerator.modelName, NFKParameterWidth)?.defaultValue as? Int, 832)
        let frames = try XCTUnwrap(try option("wan2.2-t2v-a14b", NFKParameterFrameCount))
        XCTAssertTrue(frames.help?.contains("Rounded down") ?? false, frames.help ?? "")
    }

    // MARK: Wan clip size from an image

    func testAnImageToVideoClipTakesTheImagesShapeAsTheModelCardSizesIt() {
        let area = 832 * 480
        XCTAssertTrue(NFKMLXWanReleaseDefaults.aspectSize(imageWidth: 1080, imageHeight: 1920, area: area, grid: 16)
                      == (464, 832), "a portrait photo films a portrait clip")
        XCTAssertTrue(NFKMLXWanReleaseDefaults.aspectSize(imageWidth: 1920, imageHeight: 1080, area: area, grid: 16)
                      == (832, 464))
        XCTAssertTrue(NFKMLXWanReleaseDefaults.aspectSize(imageWidth: 1024, imageHeight: 768, area: area, grid: 16)
                      == (720, 544))
    }

    func testTI2VSizesItsClipByTheOfficialBestOutputSize() {
        let area = 1280 * 704
        XCTAssertTrue(NFKMLXWanReleaseDefaults.bestOutputSize(imageWidth: 1080, imageHeight: 1920, area: area, grid: 32)
                      == (704, 1248))
        XCTAssertTrue(NFKMLXWanReleaseDefaults.bestOutputSize(imageWidth: 1920, imageHeight: 1080, area: area, grid: 32)
                      == (1248, 704))
        XCTAssertTrue(NFKMLXWanReleaseDefaults.bestOutputSize(imageWidth: 1000, imageHeight: 1000, area: area, grid: 32)
                      == (960, 928))
    }

    func testTI2VCoversTheClipAndCropsTheCenterWhereAStretchKeepsTheEdges() throws {
        try requireMLXRuntime()
        let image = bandedImage([(255, 0, 0), (255, 255, 255), (255, 255, 255), (0, 0, 255)], bandWidth: 16, height: 32)
        let covered = try NFKMLXWanVideoGenerator.coveredImage(image, width: 32, height: 32)
        XCTAssertEqual(covered.shape, [32, 32, 3])
        XCTAssertGreaterThan(covered.min().item(Float.self), 0.95, "the center of a 64 × 32 picture is white")
        let stretched = try NFKMLXWanVideoGenerator.preparedImage(image, width: 32, height: 32)
        XCTAssertLessThan(stretched.min().item(Float.self), -0.5, "a stretch keeps the red and blue edges")
    }

    func testSkyReelsV2CropsItsStartImageToTheClipsShapeAndTurnsForAPortrait() throws {
        typealias Generator = NFKMLXSkyReelsV2Generator
        XCTAssertTrue(Generator.imageClipSize(imageWidth: 600, imageHeight: 800, width: nil, height: nil,
                                              variant: .resolution540P) == (544, 960))
        XCTAssertTrue(Generator.imageClipSize(imageWidth: 800, imageHeight: 600, width: nil, height: nil,
                                              variant: .resolution540P) == (960, 544))
        XCTAssertTrue(Generator.imageClipSize(imageWidth: 600, imageHeight: 800, width: nil, height: nil,
                                              variant: .resolution720P) == (720, 1280))
        XCTAssertTrue(Generator.imageClipSize(imageWidth: 600, imageHeight: 800, width: 960, height: 544,
                                              variant: .resolution720P) == (960, 544), "a size the request names stands")
        let cropped = try NFKMLXSkyReelsV2Generator.croppedToAspect(grayImage(width: 100, height: 50), width: 960, height: 544)
        XCTAssertEqual(cropped.width, 88, "int(50 · 960 / 544)")
        XCTAssertEqual(cropped.height, 50)
        let tall = try NFKMLXSkyReelsV2Generator.croppedToAspect(grayImage(width: 50, height: 100), width: 544, height: 960)
        XCTAssertEqual(tall.width, 50)
        XCTAssertEqual(tall.height, 88)
    }

    func testEachSkyReelsV2ReleaseTakesTheSizeFramesAndWindowOfItsResolution() throws {
        typealias Generator = NFKMLXSkyReelsV2Generator
        XCTAssertEqual(Generator.variant(forModelName: "skyreels-v2-df-14b-720p"), .resolution720P)
        XCTAssertEqual(Generator.variant(forRepo: Generator.highResolutionReleaseRepo), .resolution720P)
        XCTAssertEqual(Generator.variant(forRepo: nil), .resolution540P)
        XCTAssertEqual(Generator.releaseRepo(for: .resolution720P), Generator.highResolutionReleaseRepo)
        XCTAssertEqual(Generator.releaseRepo(for: .resolution540P), Generator.releaseRepo)
        let expected = [Generator.modelName: (960, 544, 97), "skyreels-v2-df-14b-540p": (960, 544, 97),
                        "skyreels-v2-df-14b-720p": (1280, 720, 121)]
        XCTAssertEqual(Set(Generator.releases.map(\.name)), Set(expected.keys))
        for (name, (width, height, frames)) in expected {
            XCTAssertEqual(try option(name, NFKParameterWidth)?.defaultValue as? Int, width, name)
            XCTAssertEqual(try option(name, NFKParameterHeight)?.defaultValue as? Int, height, name)
            XCTAssertEqual(try option(name, NFKParameterFrameCount)?.defaultValue as? Int, frames, name)
            XCTAssertEqual(try option(name, NFKMLXGenerationParameterKey.baseFrameCount)?.defaultValue as? Int, frames, name)
        }
    }

    func testSkyReelsV2ContinuesAVideoWithTheReadmesOverlapAndPrefixNoise() throws {
        XCTAssertEqual(NFKMLXSkyReelsV2Generator.extensionOverlapHistory, 17)
        XCTAssertEqual(NFKMLXSkyReelsV2Generator.extensionNoiseCondition, 20)
        let name = NFKMLXSkyReelsV2Generator.modelName
        XCTAssertNil(try option(name, NFKMLXGenerationParameterKey.overlapFrameCount)?.defaultValue,
                     "0 would refuse every extension")
        XCTAssertNil(try option(name, NFKMLXGenerationParameterKey.prefixNoiseCondition)?.defaultValue)
    }

    // MARK: LTX-2

    func testADistilledLTX2RowStatesItsUnguidedSampling() throws {
        for variant in [NFKMLXLTX2Variant.ltx25, .ltx23Distilled11] {
            let name = variant.modelName
            XCTAssertEqual(try option(name, NFKParameterGuidanceScale)?.defaultValue as? Double, 1, name)
            XCTAssertEqual(try option(name, NFKMLXLTX2ParameterKey.audioGuidanceScale)?.defaultValue as? Double, 1, name)
            XCTAssertEqual(try option(name, NFKMLXLTX2ParameterKey.spatioTemporalGuidanceScale)?.defaultValue as? Double, 0, name)
            XCTAssertEqual(try option(name, NFKMLXLTX2ParameterKey.modalityGuidanceScale)?.defaultValue as? Double, 1, name)
            XCTAssertNil(try option(name, NFKParameterSteps), "\(name) samples fixed sigmas and reads no step count")
        }
        for variant in [NFKMLXLTX2Variant.ltx23, .ltx25Full] {
            let name = variant.modelName
            XCTAssertEqual(try option(name, NFKParameterSteps)?.defaultValue as? Int, 30, name)
            XCTAssertEqual(try option(name, NFKParameterGuidanceScale)?.defaultValue as? Double, 3, name)
            XCTAssertEqual(try option(name, NFKMLXLTX2ParameterKey.audioGuidanceScale)?.defaultValue as? Double, 7, name)
        }
        let width = try XCTUnwrap(try option(NFKMLXLTX2Variant.ltx23.modelName, NFKParameterWidth))
        XCTAssertTrue(width.help?.contains("multiple of 32") ?? false, width.help ?? "")
    }

    // MARK: Wan Dancer and Wan Animate

    func testWanDancerRoundsAnOffGridSizeUpTo16() throws {
        XCTAssertTrue(try NFKMLXWanDancerGenerator.clipSize(width: 700, height: 1270) == (704, 1280))
        XCTAssertTrue(try NFKMLXWanDancerGenerator.clipSize(width: 720, height: 1280) == (720, 1280))
        assertRefuses(try NFKMLXWanDancerGenerator.clipSize(width: 0, height: 1280), mentioning: "positive size")
    }

    func testWanDancerRefusesMusicTooShortToPlanAKeyframeClip() throws {
        XCTAssertEqual(NFKMLXWanDancerGenerator.minimumFeatureFrames, 75)
        assertRefuses(try NFKMLXWanDancerGenerator.checkMusicLength(featureFrames: 74), mentioning: "at least 75")
        XCTAssertNoThrow(try NFKMLXWanDancerGenerator.checkMusicLength(featureFrames: 75))
        XCTAssertGreaterThan(NFKMLXWanDancerGenerator.globalFrameRate(featureFrames: 75), 0)
        // `featureRows` makes one row per frame of the power spectrogram of the track resampled to 15360 Hz
        // (the mel, decibel, and onset stages keep the count, and it preconditions that the other features
        // agree), so the framing of the resampled track fixes the count the refusal reads. The resampler cuts or
        // pads to ceil(samples · 15360 / rate), so each length leaves a fraction to round up. 16 and 48 kHz reduce
        // to 24/25 and 8/25, whose 501-tap filters design in milliseconds; 22.05 and 44.1 kHz reduce to x/735,
        // whose 14,701-tap Kaiser design alone takes about 120 ms unoptimized.
        for rate in [15360, 16000, 48000] {
            let samples = rate / 8 + 1
            let tone = (0 ..< samples).map { 0.3 * sin(Double($0) * 2 * .pi * 220 / Double(rate)) }
            let resampled = NFKMLXWanDancerMusic.resampled(tone, from: rate, to: NFKMLXWanDancerMusic.sampleRate)
            let frames = NFKMLXWanDancerMusic.centeredFrames(resampled, fftSize: NFKMLXWanDancerMusic.fftSize,
                                                              hop: NFKMLXWanDancerMusic.hop)
            XCTAssertEqual(NFKMLXWanDancerGenerator.featureFrameCount(samples: samples, sampleRate: rate), frames.count,
                           "\(rate) Hz")
        }
    }

    func testWanAnimateRefusesAReferenceImageUnder16Pixels() {
        assertRefuses(try NFKWanAnimatePreprocess.checkReference(width: 15, height: 200), mentioning: "15 × 200")
        assertRefuses(try NFKWanAnimatePreprocess.checkReference(width: 200, height: 8), mentioning: "at least 16 × 16")
        XCTAssertNoThrow(try NFKWanAnimatePreprocess.checkReference(width: 16, height: 16))
    }

    // MARK: Two-frame models

    func testAFramePairRequestNeedsBothFramesAtOneSize() throws {
        let keys = (NFKMLXRIFE.frame0Key, NFKMLXRIFE.frame1Key)
        let small = grayImage(width: 32, height: 32), wide = grayImage(width: 64, height: 32)
        assertRefuses(try NFKMLXFramePairBackend.check(NFKInferenceRequest(inputs: [NFKMLXRIFE.frame0Key: small]), keys: keys),
                      mentioning: "none under frame1")
        assertRefuses(try NFKMLXFramePairBackend.check(
            NFKInferenceRequest(inputs: [NFKMLXRIFE.frame0Key: small, NFKMLXRIFE.frame1Key: wide]), keys: keys),
                      mentioning: "differ in size")
        XCTAssertNoThrow(try NFKMLXFramePairBackend.check(
            NFKInferenceRequest(inputs: [NFKMLXRIFE.frame0Key: small, NFKMLXRIFE.frame1Key: small]), keys: keys))
    }

    func testRIFEAndRAFTRefuseAMismatchedPairInsteadOfTrapping() throws {
        try requireMLXRuntime()
        let small = grayImage(width: 32, height: 32), wide = grayImage(width: 64, height: 32)
        let backends: [(String, any NFKInferenceBackend)] = [
            ("rife", try NFKMLXRIFE.backend(weightsURL: nil)), ("rife-v4", try NFKMLXRIFEv4.backend(weightsURL: nil)),
            ("raft", try NFKMLXRAFT.backend(weightsURL: nil)),
        ]
        for (name, backend) in backends {
            XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKMLXRIFE.frame0Key: small])), name)
            XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(
                inputs: [NFKMLXRIFE.frame0Key: small, NFKMLXRIFE.frame1Key: wide])), name)
            XCTAssertEqual(backend.supportedInputKeys, [NFKMLXRIFE.frame0Key, NFKMLXRIFE.frame1Key], name)
        }
    }

    func testRAFTRefusesAFrameTooSmallForItsCorrelationPyramid() throws {
        try requireMLXRuntime()
        XCTAssertEqual(NFKMLXRAFT.minimumSide, 57)
        let backend = try NFKMLXRAFT.backend(weightsURL: nil)
        func run(_ width: Int, _ height: Int) throws -> NFKInferenceResult {
            let frame = grayImage(width: width, height: height)
            return try backend.runInference(for: NFKInferenceRequest(
                inputs: [NFKMLXRAFT.frame0Key: frame, NFKMLXRAFT.frame1Key: frame]))
        }
        assertRefuses(try run(64, 56), mentioning: "at least 57 × 57")
        XCTAssertNotNil(try run(57, 57).output(forKey: NFKOutputImage))
    }

    func testTheRAFTRowStatesTheFlowMapsEncoding() throws {
        let entry = try XCTUnwrap(NFKMLXCatalogVideo.entries.first { $0.identifier == NFKMLXRAFT.modelName })
        let help = try XCTUnwrap(entry.outputs.first?.help)
        XCTAssertTrue(help.contains("0.5 + dx / 64") && help.contains("±32 pixels"), help)
    }

    // MARK: Cosmos

    func testACosmosCodeRefusesAShapeItsEncoderCannotCodeWhole() {
        let image = NFKMLXCosmosTokenizerConfiguration.variant(.continuousImage8x8)
        XCTAssertNoThrow(try NFKMLXCosmosTokenizer.checkShape(width: 24, height: 16, frames: 1, configuration: image))
        assertRefuses(try NFKMLXCosmosTokenizer.checkShape(width: 20, height: 16, frames: 1, configuration: image),
                      mentioning: "multiples of 8")
        let video = NFKMLXCosmosTokenizerConfiguration.variant(.continuousVideo8x8x8)
        XCTAssertNoThrow(try NFKMLXCosmosTokenizer.checkShape(width: 16, height: 16, frames: 9, configuration: video))
        XCTAssertNoThrow(try NFKMLXCosmosTokenizer.checkShape(width: 16, height: 16, frames: 1, configuration: video))
        assertRefuses(try NFKMLXCosmosTokenizer.checkShape(width: 16, height: 16, frames: 4, configuration: video),
                      mentioning: "1 + 8k")
    }

    // MARK: V-JEPA 2

    func testVJEPA2ReadsTheFirstFramesOfAClip() {
        XCTAssertEqual(NFKMLXVJEPA2Processor.sampleIndices(available: 900, want: 64, tubeletSize: 2), Array(0 ..< 64))
        XCTAssertEqual(NFKMLXVJEPA2Processor.sampleIndices(available: 5, want: 16, tubeletSize: 2), [0, 1, 2, 3, 4, 4])
        XCTAssertEqual(NFKMLXVJEPA2Processor.sampleIndices(available: 1, want: 16, tubeletSize: 2), [0, 0])
    }

    func testVJEPA2ResizesAsTheTransformersProcessorDoes() throws {
        XCTAssertTrue(NFKMLXVJEPA2Processor.resizedSize(height: 480, width: 641, shortestEdge: 292) == (292, 389),
                      "the long side truncates")
        XCTAssertTrue(NFKMLXVJEPA2Processor.resizedSize(height: 641, width: 480, shortestEdge: 292) == (389, 292))
        try requireMLXRuntime()
        // One-pixel stripes reduced by 3 stay near mid-gray under an antialiased filter; a two-tap one lands on
        // single stripes and keeps them black and white.
        let side = 96
        let stripes = MLXArray((0 ..< side * side * 3).map { Float(($0 / 3) % 2) }).reshaped([side, side, 3])
        let normalized = NFKMLXVJEPA2Processor.normalizedFrame(stripes, cropSize: 32, shortestEdge: 32)
        let pixels = normalized * MLXArray(NFKMLXVJEPA2Processor.imageNetStd).reshaped([1, 1, 3])
            + MLXArray(NFKMLXVJEPA2Processor.imageNetMean).reshaped([1, 1, 3])
        XCTAssertEqual(normalized.shape, [32, 32, 3])
        XCTAssertLessThan(pixels.max().item(Float.self) - pixels.min().item(Float.self), 0.3)
    }

    // MARK: Frame timing

    func testAPerFrameTransformKeepsAnUnevenSourcesTimes() {
        let frames = [CGImage](repeating: grayImage(width: 16, height: 16), count: 3)
        let uneven = NFKMLXVideoFile.Clip(frames: frames, framesPerSecond: 10, presentationTimes: [0, 0.1, 0.5], duration: 0.6)
        var configuration = NFKMLXVideoConfiguration()
        XCTAssertTrue(uneven.hasUnevenTiming)
        XCTAssertTrue(NFKMLXVideoBackend.keepsSourceTimes(uneven, produced: 3, requestedRate: nil, configuration: configuration))
        XCTAssertFalse(NFKMLXVideoBackend.keepsSourceTimes(uneven, produced: 5, requestedRate: nil, configuration: configuration),
                       "a transform that adds frames writes at a rate")
        XCTAssertFalse(NFKMLXVideoBackend.keepsSourceTimes(uneven, produced: 3, requestedRate: 24, configuration: configuration))
        configuration.frameRateMultiplier = 2
        XCTAssertFalse(NFKMLXVideoBackend.keepsSourceTimes(uneven, produced: 3, requestedRate: nil, configuration: configuration))
        let even = NFKMLXVideoFile.Clip(frames: frames, framesPerSecond: 10, presentationTimes: [0, 0.1, 0.2], duration: 0.3)
        XCTAssertFalse(NFKMLXVideoBackend.keepsSourceTimes(even, produced: 3, requestedRate: nil,
                                                           configuration: NFKMLXVideoConfiguration()))
    }

    // MARK: Requests refused before a run

    func testWanS2VRefusesASizeOrSegmentNoClipCanTake() throws {
        typealias Generator = NFKMLXWanS2VGenerator
        assertRefuses(try Generator.verifiedClipSize(imageWidth: 640, imageHeight: 480, maximumArea: 32 * 32),
                      mentioning: "at least 64 × 64")
        assertRefuses(try Generator.verifiedClipSize(imageWidth: 4096, imageHeight: 16, maximumArea: 64 * 64),
                      mentioning: "4096 × 16")
        let size = try Generator.verifiedClipSize(imageWidth: 1280, imageHeight: 720, maximumArea: 1280 * 720)
        XCTAssertTrue(size == Generator.clipSize(imageWidth: 1280, imageHeight: 720, maximumArea: 1280 * 720))
        for frames in [-4, 0, 6] {
            assertRefuses(try Generator.verify(framesPerSegment: frames, segments: nil), mentioning: "multiple of 4")
        }
        for segments in [-1, 0] {
            assertRefuses(try Generator.verify(framesPerSegment: 80, segments: segments), mentioning: "at least one segment")
        }
        XCTAssertNoThrow(try Generator.verify(framesPerSegment: 80, segments: nil))
    }

    func testWanS2VBoundsItsAreaByOneSideAlone() {
        XCTAssertEqual(NFKMLXWanS2VGenerator.requestedArea(width: 640, height: nil), 640 * 720)
        XCTAssertEqual(NFKMLXWanS2VGenerator.requestedArea(width: nil, height: 480), 1280 * 480)
        XCTAssertEqual(NFKMLXWanS2VGenerator.requestedArea(width: 640, height: 480), 640 * 480)
        XCTAssertNil(NFKMLXWanS2VGenerator.requestedArea(width: nil, height: nil))
    }

    func testWanFunRefusesPicturesThatExcludeOneAnother() {
        let image = grayImage(width: 16, height: 16)
        let start = NFKInputImage, end = NFKMLXVideoInputKey.lastImage
        let video = NFKMLXVideoInputKey.inpaintVideo, mask = NFKMLXVideoInputKey.inpaintMask
        func check(_ keys: [String]) throws {
            let inputs: [String: Any] = Dictionary(uniqueKeysWithValues: keys.map { ($0, image as Any) })
            try NFKMLXWanFunGenerator.verifyPictures(NFKInferenceRequest(inputs: inputs))
        }
        assertRefuses(try check([mask]), mentioning: video)
        assertRefuses(try check([video]), mentioning: mask)
        assertRefuses(try check([start, video, mask]), mentioning: "not both")
        assertRefuses(try check([end]), mentioning: "needs a start image")
        for accepted in [[], [start], [start, end], [video, mask]] {
            XCTAssertNoThrow(try check(accepted), "\(accepted)")
        }
    }

    func testSkyReelsV3ReadsItsReferencesUnderEitherImageKey() throws {
        typealias Generator = NFKMLXSkyReelsV3ReferenceGenerator
        func widths(_ inputs: [String: Any]) throws -> [Int] {
            try Generator.references(NFKInferenceRequest(inputs: inputs)).map(\.width)
        }
        let images = [16, 32, 48, 64, 80].map { grayImage(width: $0, height: 16) }
        XCTAssertEqual(try widths([NFKInputImages: [images[0], images[1]]]), [16, 32])
        XCTAssertEqual(try widths([NFKInputImages: [images[1]], NFKInputImage: images[0]]), [16, 32])
        assertRefuses(try widths([:]), mentioning: "not 0")
        assertRefuses(try widths([NFKInputImages: images]), mentioning: "not 5")
    }

    func testSkyReelsV3RefusesAResolutionThatIsNotOneOfItsNames() throws {
        func resolution<Table>(_ value: Any?, _ sizes: [String: Table]) throws -> String {
            let parameters: [String: Any] = value.map { [NFKMLXGenerationParameterKey.resolution: $0] } ?? [:]
            return try NFKMLXSkyReelsV3ReferenceGenerator.requestedResolution(
                NFKInferenceRequest(inputs: [:], parameters: parameters), current: "720P", sizes: sizes)
        }
        let clips = NFKMLXSkyReelsV3ReferenceGenerator.sizes, avatars = NFKMLXSkyReelsV3AvatarGenerator.releasedSizes
        XCTAssertEqual(try resolution(nil, clips), "720P")
        XCTAssertEqual(try resolution("540P", clips), "540P")
        XCTAssertEqual(try resolution("480P", avatars), "480P")
        for refused in [NSNumber(value: 480) as Any, NSNull(), "1080P"] {
            assertRefuses(try resolution(refused, clips), mentioning: "480P, 540P, 720P")
            assertRefuses(try resolution(refused, avatars), mentioning: "480P, 720P")
        }
        assertRefuses(try resolution("540P", avatars), mentioning: "480P, 720P")
    }

    func testTheSkyReelsV3BackendsRefuseANumberForTheResolutionBeforeAStageLoads() throws {
        try requireMLXRuntime()
        struct StageLoaded: Error {}
        let segmenter = try NFKMLXGeneratorBackendTestSupport.t5Segmenter()
        let base = NFKMLXWanVideoGenerator(resident: false, segmenter: segmenter, compression: (spatial: 8, temporal: 4),
                                           loadTextEncoder: { throw StageLoaded() }, loadPipeline: { throw StageLoaded() })
        let reference = NFKMLXSkyReelsV3ReferenceGenerator(base: base)
        let avatar = NFKMLXSkyReelsV3AvatarGenerator(
            resident: false, segmenter: segmenter, adapters: NFKWanAdapterList(), mergesOnLoad: false,
            loadTextEncoder: { throw StageLoaded() }, loadAudioEncoder: { throw StageLoaded() },
            loadPipeline: { throw StageLoaded() })
        let extending = NFKMLXSkyReelsV3ExtensionGenerator(
            resident: false, segmenter: segmenter, adapters: [], mergesOnLoad: false,
            loadTextEncoder: { throw StageLoaded() }, loadPipelines: [{ throw StageLoaded() }, { throw StageLoaded() }])
        let source = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).mov")
        let image = grayImage(width: 32, height: 32)
        try NFKMLXVideoFile.write([CGImage](repeating: image, count: 40), framesPerSecond: 24, to: source)
        defer { try? FileManager.default.removeItem(at: source) }
        let speech = NFKMLXWaveFile.data(samples: [Float](repeating: 0.1, count: 16000), sampleRate: 16000)
        let runs: [(backend: any NFKInferenceBackend, inputs: [String: Any])] = [
            (reference.inferenceBackend(), [NFKInputPrompt: "a", NFKInputImage: image]),
            (avatar.inferenceBackend(), [NFKInputPrompt: "a", NFKInputImage: image, NFKInputAudio: speech]),
            (extending.inferenceBackend(), [NFKInputPrompt: "a",
                                            NFKMLXVideoInputKey.sourceVideo: NFKVideoAsset(fileURL: source)]),
        ]
        for (backend, inputs) in runs {
            let request = NFKInferenceRequest(inputs: inputs, parameters: [NFKMLXGenerationParameterKey.resolution: 480])
            assertRefuses(try backend.runInference(for: request), mentioning: "720P")
        }
    }

    func testSkyReelsV2ReadsTheSixteenFrameClassOnlyAtSixteen() {
        XCTAssertEqual(NFKMLXSkyReelsV2Generator.conditioningRate(16), 16)
        XCTAssertNotEqual(NFKMLXSkyReelsV2Generator.conditioningRate(15.98), 16)
        XCTAssertNotEqual(NFKMLXSkyReelsV2Generator.conditioningRate(16.4), 16)
        XCTAssertEqual(NFKMLXSkyReelsV2Generator.conditioningRate(23.976), 24)
    }

    func testAudioThatCannotBeReadIsToldFromAudioThatIsMissing() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).mp3")
        try Data("ID3 not a wave file".utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        for unreadable in [NFKAudioAsset(fileURL: url) as Any, Data([1, 2, 3])] {
            assertRefusesAudio(try NFKMLXWanS2VGenerator.speechSamples(unreadable), code: .error_InferenceUnreadableInput,
                               mentioning: "not an audio file")
            assertRefusesAudio(try NFKMLXWanDancerGenerator.music(unreadable), code: .error_InferenceUnreadableInput,
                               mentioning: "NFKInputAudio")
        }
        assertRefusesAudio(try NFKMLXWanDancerGenerator.music(nil), code: .error_InferenceMissingInput, mentioning: "needs music")
        assertRefusesAudio(try NFKMLXWanDancerGenerator.music("clip.wav"), code: .error_InferenceUnsupported, mentioning: "NSString")
    }

    func testACatalogRowStatesTheLeastStepsAndTheFramesItsModelTakes() throws {
        let sampled = [NFKMLXLTXVideoGenerator.modelName, NFKMLXLTX2Variant.ltx23.modelName,
                       NFKMLXLTX2Variant.ltx25Full.modelName, NFKMLXWanVideoGenerator.modelName]
        for name in sampled {
            XCTAssertEqual(try option(name, NFKParameterSteps)?.minimum?.intValue, 1, name)
        }
        for variant in [NFKMLXLTX2Variant.ltx25, .ltx25Full] {
            let frames = try XCTUnwrap(try option(variant.modelName, NFKParameterFrameCount))
            XCTAssertNil(frames.defaultValue, "the release predicts its length")
        }
    }

    // MARK: Concurrent requests

    /// More runs than the cooperative pool has threads, each waiting on an asynchronous reader, as a run that
    /// decodes a video does.
    func testManyRunsThatReadVideoAllFinish() {
        let backend = NFKMLXGenerationBackend(identifier: "video-readers", inputKeys: [], parameterKeys: [],
                                              outputKeys: []) { _, _ in
            try NFKMLXVideoFile.blocking { try await Task.sleep(nanoseconds: 1_000_000) }
            return NFKInferenceResult(outputs: [:])
        }
        let count = 2 * ProcessInfo.processInfo.activeProcessorCount
        let finished = expectation(description: "every run finishes")
        finished.expectedFulfillmentCount = count
        for _ in 0 ..< count {
            backend.submitInferenceJob(for: NFKInferenceRequest(inputs: [:])).completionHandler = { job in
                if job.result != nil { finished.fulfill() }
            }
        }
        wait(for: [finished], timeout: 30)
    }

    // MARK: Long sources

    private func countingClip(_ count: Int, framesPerSecond: Double) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).mov")
        let frames = (0 ..< count).map { grayImage(width: 16, height: 16, level: UInt8(10 + 20 * $0)) }
        try NFKMLXVideoFile.write(frames, framesPerSecond: framesPerSecond, to: url)
        return url
    }

    func testWanFunTakesOnlyTheSourceFramesItsClipNeeds() throws {
        XCTAssertEqual(try NFKMLXWanFunGenerator.sourceIndices(count: 100, sourceRate: 30, frames: 5, framesPerSecond: 16),
                       [0, 2, 4, 6, 8])
        assertRefuses(try NFKMLXWanFunGenerator.sourceIndices(count: 8, sourceRate: 30, frames: 5, framesPerSecond: 16),
                      mentioning: "the clip needs 5")
        try requireMLXRuntime()
        let url = try countingClip(6, framesPerSecond: 30)
        defer { try? FileManager.default.removeItem(at: url) }
        let partial = try NFKMLXWanFunGenerator.preparedVideo(at: url, frames: 3, framesPerSecond: 16, width: 16, height: 16)
        let whole = try NFKMLXWanFunGenerator.preparedVideo(try NFKMLXVideoFile.read(url), frames: 3, framesPerSecond: 16,
                                                            width: 16, height: 16)
        XCTAssertEqual(partial.shape, [3, 16, 16, 3])
        XCTAssertEqual(abs(partial - whole).max().item(Float.self), 0)
    }

    func testWanS2VReadsThePoseFramesItsSpeechDrives() throws {
        XCTAssertEqual(NFKMLXWanS2VGenerator.poseIndices(frameCount: 20, framesPerSecond: 30, count: 4), [0, 2, 4, 6])
        XCTAssertEqual(NFKMLXWanS2VGenerator.poseIndices(frameCount: 5, framesPerSecond: 16, count: 80), [0, 1, 2, 3, 4])
        XCTAssertEqual(NFKMLXWanS2VGenerator.segmentBound(speechSamples: 16000 * 10, framesPerSegment: 80), 4)
        let url = try countingClip(6, framesPerSecond: 30)
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertEqual(try NFKMLXWanS2VGenerator.poseFrames(at: url, count: 2).count, 2)
        XCTAssertEqual(try NFKMLXWanS2VGenerator.poseFrames(at: url, count: 80).count, 3, "frames 0, 2, and 4 at 16 per second")
    }

    func testSkyReelsV3ExtendsFromTheSourcesLastFramesInWholeSeconds() {
        XCTAssertEqual(NFKMLXSkyReelsV3ExtensionGenerator.sourceFramesRead, 34)
        XCTAssertEqual(try NFKMLXSkyReelsV3ExtensionGenerator.wholeSeconds(NSNumber(value: 7)), 7)
        XCTAssertNil(try NFKMLXSkyReelsV3ExtensionGenerator.wholeSeconds(nil))
        assertRefuses(try NFKMLXSkyReelsV3ExtensionGenerator.wholeSeconds(NSNumber(value: 2.5)), mentioning: "whole seconds")
    }

    // MARK: Driving audio

    private func pcmBuffer(seconds: Double, sampleRate: Double, channels: AVAudioChannelCount = 1) throws -> AVAudioPCMBuffer {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: channels))
        let frames = AVAudioFrameCount(seconds * sampleRate)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        for channel in 0 ..< Int(channels) {
            for frame in 0 ..< Int(frames) {
                buffer.floatChannelData![channel][frame] = 0.25 * sin(Float(frame) * 0.05)
            }
        }
        return buffer
    }

    func testSpeechAtAnyRateResamplesTo16kHz() throws {
        try requireMLXRuntime()
        let speech = try NFKMLXWanS2VGenerator.speechSamples(try pcmBuffer(seconds: 0.5, sampleRate: 8000, channels: 2))
        XCTAssertEqual(speech.count, 8000)
        assertRefusesAudio(try NFKMLXWanS2VGenerator.speechSamples(nil, model: "SkyReels V3 avatar"),
                           code: .error_InferenceMissingInput, mentioning: "SkyReels V3 avatar request")
    }

    func testADrivenClipCarriesItsAudioCutToTheClip() throws {
        try requireMLXRuntime()
        let soundtrack = NFKMLXVideoFile.Soundtrack(samples: [Float](repeating: 0.1, count: 16000), sampleRate: 16000,
                                                    channels: 1)
        XCTAssertEqual(soundtrack.cut(toSeconds: 0.25).samples.count, 4000)
        XCTAssertEqual(soundtrack.cut(toSeconds: 3).samples.count, 16000)
        let clip = MLXArray.zeros([4, 16, 16, 3]) + 0.5
        let result = try NFKMLXGenerationBackend.videoResult(clip, framesPerSecond: 16, soundtrack: soundtrack,
                                                             identifier: "video-request-test")
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        let url = try XCTUnwrap(asset.fileURL)
        defer { try? FileManager.default.removeItem(at: url) }
        final class Box: @unchecked Sendable { var seconds: Double? }
        let box = Box()
        try NFKMLXVideoFile.blocking {
            let tracks = try await AVURLAsset(url: url).loadTracks(withMediaType: .audio)
            box.seconds = try await tracks.first?.load(.timeRange).duration.seconds
        }
        XCTAssertEqual(try XCTUnwrap(box.seconds), 0.25, accuracy: 0.01)
    }
}
