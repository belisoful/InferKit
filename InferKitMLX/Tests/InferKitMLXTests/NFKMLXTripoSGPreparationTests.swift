//
//  NFKMLXTripoSGPreparationTests.swift
//  InferKitMLXTests
//
//  TripoSG's image preparation and DINOv2 processor, and Pillow's pass order in the shared resamplers. The
//  byte tests run on the CPU against cases `Tools/reference-parity/triposg_preparation_cases.py` recorded from
//  Pillow, OpenCV, scikit-image, torchvision, transformers and the reference's `prepare_image`
//  (`NFKMLXTripoSGPreparationCases`); they need neither MLX nor weights. The record tests read the oracle
//  record (IK_PARITY_TRIPOSG, from `run_reference.py triposg`) and skip without it.
//

import XCTest
import MLX
@testable import InferKitMLX

final class NFKMLXTripoSGPreparationTests: XCTestCase {
    private typealias Cases = NFKMLXTripoSGPreparationCases

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // MARK: Case inputs, as the recording script forms them

    /// The script's generator: `state = state · 1664525 + 1013904223`, each byte `state >> 24`.
    private func generated(seed: Int, count: Int) -> [UInt8] {
        var state = UInt32(truncatingIfNeeded: seed)
        return (0 ..< count).map { _ in
            state = state &* 1664525 &+ 1013904223
            return UInt8(state >> 24)
        }
    }

    private func bytes(hex: String) -> [UInt8] {
        let characters = Array(hex.utf8)
        return stride(from: 0, to: characters.count, by: 2).map { UInt8(String(decoding: characters[$0 ..< $0 + 2], as: UTF8.self), radix: 16)! }
    }

    private func floats(hex: String) -> [Float] {
        let characters = Array(hex.utf8)
        return stride(from: 0, to: characters.count, by: 8).map {
            Float(bitPattern: UInt32(String(decoding: characters[$0 ..< $0 + 8], as: UTF8.self), radix: 16)!)
        }
    }

    /// numpy's `packbits` read back: most significant bit first.
    private func bits(hex: String, count: Int) -> [UInt8] {
        let packed = bytes(hex: hex)
        return (0 ..< count).map { (packed[$0 / 8] >> (7 - UInt8($0 % 8))) & 1 }
    }

    private func fnv(_ data: [UInt8]) -> UInt64 {
        var hash: UInt64 = 0xCBF29CE484222325
        for byte in data {
            hash = (hash ^ UInt64(byte)) &* 0x100000001B3
        }
        return hash
    }

    private func fnv(_ values: [Float]) -> UInt64 {
        fnv(values.flatMap { value -> [UInt8] in
            let pattern = value.bitPattern
            return [UInt8(pattern & 0xFF), UInt8(pattern >> 8 & 0xFF), UInt8(pattern >> 16 & 0xFF), UInt8(pattern >> 24)]
        })
    }

    private func filter(_ name: String) -> NFKMLXPillowLanczos.Filter {
        switch name {
        case "bilinear": return .bilinear
        case "bicubic": return .bicubic
        default: return .lanczos
        }
    }

    private func resampleFilter(_ name: String) -> NFKMLXPILResample.Filter {
        switch name {
        case "bilinear": return .bilinear
        case "bicubic": return .bicubic
        default: return .lanczos
        }
    }

    /// The fixed map the script's stand-in network returns.
    private func standInProbability() -> [Float] {
        let side = NFKTripoSGImagePreparation.maskSide
        var map = [Float](repeating: 0, count: side * side)
        for y in 0 ..< side {
            for x in 0 ..< side {
                let inside = (x - 600) * (x - 600) + (y - 480) * (y - 480) < 300 * 300
                let spot = (x - 150) * (x - 150) + (y - 150) * (y - 150) < 40 * 40
                map[y * side + x] = Float((x * 37 + y * 11) % 64 + (inside || spot ? 900 : 40)) / 1024
            }
        }
        return map
    }

    // MARK: Pillow's pass order

    func testThePassOrderRuleNamesTheRecordedOrder() {
        for c in Cases.pillow {
            XCTAssertEqual(NFKMLXPillowLanczos.resamplesHeightFirst(width: c.w, height: c.h, outWidth: c.W, outHeight: c.H),
                           c.heightFirst, "\(c.w)×\(c.h) → \(c.W)×\(c.H)")
        }
        XCTAssertTrue(Cases.pillow.contains { $0.heightFirst } && Cases.pillow.contains { !$0.heightFirst })
    }

    func testPillowResizeMatchesPillowInEitherPassOrder() {
        for c in Cases.pillow where c.ch != 4 {
            let input = generated(seed: c.seed, count: c.w * c.h * c.ch)
            let expected = bytes(hex: c.out)
            let label = "\(c.filter) \(c.w)×\(c.h)×\(c.ch) → \(c.W)×\(c.H)"
            XCTAssertEqual(NFKMLXPillowLanczos.resize(input, width: c.w, height: c.h, outWidth: c.W, outHeight: c.H, channels: c.ch,
                                                      filter: filter(c.filter)), expected, label)
            let other: [UInt8]
            if c.heightFirst {
                let wide = NFKMLXPillowLanczos.resizeWidth(input, width: c.w, height: c.h, outWidth: c.W, channels: c.ch,
                                                           filter: filter(c.filter))
                other = NFKMLXPillowLanczos.resizeHeight(wide, width: c.W, height: c.h, outHeight: c.H, channels: c.ch,
                                                         filter: filter(c.filter))
            } else {
                let tall = NFKMLXPillowLanczos.resizeHeight(input, width: c.w, height: c.h, outHeight: c.H, channels: c.ch,
                                                            filter: filter(c.filter))
                other = NFKMLXPillowLanczos.resizeWidth(tall, width: c.w, height: c.H, outWidth: c.W, channels: c.ch,
                                                        filter: filter(c.filter))
            }
            XCTAssertNotEqual(other, expected, "\(label): the other pass order must differ")
            if c.ch == 3 {
                XCTAssertEqual(NFKMLXPILResample.resampled(input, width: c.w, height: c.h, toWidth: c.W, toHeight: c.H,
                                                           filter: resampleFilter(c.filter)), expected, "\(label) (NFKMLXPILResample)")
            }
        }
    }

    func testPillowRGBAResizeMatchesPillow() {
        for c in Cases.pillow where c.ch == 4 {
            let input = generated(seed: c.seed, count: c.w * c.h * 4)
            XCTAssertTrue(c.heightFirst)
            XCTAssertEqual(NFKMLXPillowLanczos.resizeRGBA(input, width: c.w, height: c.h, outWidth: c.W, outHeight: c.H),
                           bytes(hex: c.out), "\(c.w)×\(c.h) → \(c.W)×\(c.H)")
        }
    }

    // MARK: The resamplers the reference reaches through OpenCV and torchvision

    func testAreaResizeMatchesOpenCV() {
        for c in Cases.area {
            let input = generated(seed: c.seed, count: c.w * c.h * c.ch)
            let output = NFKMLXAreaResample.resized(input, width: c.w, height: c.h, channels: c.ch, outWidth: c.W, outHeight: c.H)
            let label = "\(c.w)×\(c.h)×\(c.ch) → \(c.W)×\(c.H)"
            if c.out.isEmpty {
                XCTAssertEqual(fnv(output), c.hash, label)
            } else {
                XCTAssertEqual(output, bytes(hex: c.out), label)
            }
        }
    }

    func testAntialiasedBilinearMatchesTorchvision() {
        for c in Cases.antialias {
            let planes = generated(seed: c.seed, count: c.c * c.h * c.w).map { Float($0) / 255 }
            let output = NFKMLXAntialiasedBilinear.resized(planes, channels: c.c, width: c.w, height: c.h, outWidth: c.W,
                                                            outHeight: c.H)
            let label = "\(c.c)×\(c.h)×\(c.w) → \(c.H)×\(c.W)"
            if c.out.isEmpty {
                XCTAssertEqual(fnv(output), c.hash, label)
            } else {
                XCTAssertEqual(output.map(\.bitPattern), floats(hex: c.out).map(\.bitPattern), label)
            }
        }
    }

    func testMaskInputIsTorchvisionsResizeTo1024() throws {
        let c = try XCTUnwrap(Cases.antialias.first { $0.H == 1024 && $0.c == 3 })
        let planes = generated(seed: c.seed, count: 3 * c.h * c.w)
        var rgb = [UInt8](repeating: 0, count: planes.count)
        for pixel in 0 ..< c.h * c.w {
            for channel in 0 ..< 3 {
                rgb[pixel * 3 + channel] = planes[channel * c.h * c.w + pixel]
            }
        }
        let interleaved = try NFKTripoSGImagePreparation.maskInput(rgb: rgb, width: c.w, height: c.h)
        let side = 1024
        var planar = [Float](repeating: 0, count: interleaved.count)
        for pixel in 0 ..< side * side {
            for channel in 0 ..< 3 {
                planar[channel * side * side + pixel] = interleaved[pixel * 3 + channel]
            }
        }
        XCTAssertEqual(fnv(planar), c.hash)
        XCTAssertThrowsError(try NFKTripoSGImagePreparation.maskInput(rgb: [UInt8](repeating: 0, count: 12), width: 2, height: 2))
    }

    // MARK: The mask's cleanup

    private func otsuInput(_ c: NFKMLXTripoSGPreparationCases.OtsuCase) -> [UInt8] {
        generated(seed: c.seed, count: c.w * c.h).map { byte -> UInt8 in
            let raw = Int(byte)
            switch c.kind {
            case "uniform": return byte
            case "bimodal": return UInt8(raw < 90 ? 40 + raw % 30 : 170 + raw % 50)
            case "two": return raw < 128 ? 17 : 201
            case "constant": return 133
            default: return UInt8(raw * raw * raw / (255 * 255))
            }
        }
    }

    func testOtsuThresholdMatchesOpenCV() {
        for c in Cases.otsu {
            XCTAssertEqual(NFKTripoSGImagePreparation.otsuThreshold(otsuInput(c)), c.threshold, "\(c.kind) \(c.w)×\(c.h)")
        }
    }

    func testSmallComponentRemovalMatchesScikitImage() {
        for c in Cases.components {
            let mask = c.mask.isEmpty ? generated(seed: c.seed, count: c.w * c.h).map { Int($0) < c.threshold ? UInt8(1) : 0 }
                : bits(hex: c.mask, count: c.w * c.h)
            let cleaned = NFKTripoSGImagePreparation.removingSmallComponents(mask, width: c.w, height: c.h, largestRemoved: c.removed)
            XCTAssertEqual(cleaned, bits(hex: c.out, count: c.w * c.h), "\(c.w)×\(c.h) removing ≤ \(c.removed)")
        }
        XCTAssertTrue(Cases.components.contains { $0.removed == NFKTripoSGImagePreparation.removedComponentPixels },
                      "the release's 200 is recorded")
    }

    func testLargestContourBoxMatchesOpenCV() throws {
        for c in Cases.contours {
            let mask = bits(hex: c.mask, count: c.w * c.h)
            let box = try XCTUnwrap(NFKTripoSGImagePreparation.largestContourBox(mask, width: c.w, height: c.h))
            XCTAssertEqual([box.x, box.y, box.width, box.height], c.box, "\(c.w)×\(c.h)")
            let largest = NFKTripoSGImagePreparation.components(mask, width: c.w, height: c.h).map {
                NFKTripoSGImagePreparation.doubledArea(NFKTripoSGImagePreparation.outerBorder(mask, width: c.w, height: c.h,
                                                                                             start: $0[0]))
            }.max()
            XCTAssertEqual(largest, c.doubledArea, "\(c.w)×\(c.h)")
        }
        XCTAssertNil(NFKTripoSGImagePreparation.largestContourBox([0, 0, 0, 0], width: 2, height: 2))
    }

    // MARK: The processor

    func testDinoPixelValuesMatchTheProcessor() {
        for c in Cases.dino {
            let rgb = generated(seed: c.seed, count: c.w * c.h * 3)
            let label = "\(c.w)×\(c.h)"
            let resized = NFKTripoSGImagePreparation.dinoResized(rgb: rgb, width: c.w, height: c.h)
            XCTAssertEqual([resized.width, resized.height], [c.resizedW, c.resizedH], label)
            XCTAssertEqual(fnv(resized.pixels), c.resizedHash, label)
            let values = NFKTripoSGImagePreparation.dinoPixelValues(rgb: rgb, width: c.w, height: c.h)
            XCTAssertEqual(values.prefix(6).map(\.bitPattern), floats(hex: c.head).map(\.bitPattern), label)
            XCTAssertEqual(fnv(values), c.pixelHash, label)
        }
        XCTAssertTrue(Cases.dino.contains {
            NFKMLXPillowLanczos.resamplesHeightFirst(width: $0.w, height: $0.h, outWidth: $0.resizedW, outHeight: $0.resizedH)
        }, "a portrait case takes the height-first order")
    }

    func testDinoPixelsAreChannelsLastFloat32() throws {
        try requireMLXRuntime()
        let c = Cases.dino[0]
        let rgb = generated(seed: c.seed, count: c.w * c.h * 3)
        let pixels = NFKTripoSGImagePreparation.dinoPixels(rgb: rgb, width: c.w, height: c.h)
        XCTAssertEqual(pixels.shape, [1, 224, 224, 3])
        XCTAssertEqual(pixels.dtype, .float32)
        XCTAssertEqual(fnv(pixels.asArray(Float.self)), c.pixelHash)
    }

    // MARK: prepare_image end to end

    private func prepareInput(_ c: NFKMLXTripoSGPreparationCases.PrepareCase) -> [UInt8] {
        var rgba = generated(seed: c.seed, count: c.w * c.h * 4)
        switch c.kind {
        case "alpha":
            let soft = generated(seed: 801, count: 8 * 9)
            for y in 0 ..< c.h {
                for x in 0 ..< c.w {
                    var alpha: UInt8 = (8 ..< 33).contains(y) && (11 ..< 41).contains(x) ? 255 : 0
                    if (8 ..< 16).contains(y) && (11 ..< 20).contains(x) {
                        alpha = soft[(y - 8) * 9 + x - 11]
                    }
                    rgba[(y * c.w + x) * 4 + 3] = alpha
                }
            }
        case "cap":
            for y in 0 ..< c.h {
                for x in 0 ..< c.w {
                    rgba[(y * c.w + x) * 4 + 3] = (5 ..< 25).contains(y) && (300 ..< 1800).contains(x) ? 255 : 0
                }
            }
        default:
            for pixel in 0 ..< c.w * c.h {
                rgba[pixel * 4 + 3] = 255
            }
        }
        return rgba
    }

    func testPreparationMatchesTheReference() throws {
        let probability = standInProbability()
        for c in Cases.prepare {
            let rgba = prepareInput(c)
            var asked = false
            let prepared = try NFKTripoSGImagePreparation.prepare(rgba: rgba, width: c.w, height: c.h) { resized in
                XCTAssertEqual(resized.count, 1024 * 1024 * 3)
                asked = true
                return probability
            }
            XCTAssertEqual(asked, c.kind == "mask", "\(c.kind): the mask runs exactly when the alpha is not valid")
            XCTAssertEqual([prepared.width, prepared.height], [c.outW, c.outH], c.kind)
            XCTAssertEqual(fnv(prepared.pixels), c.hash, c.kind)
            if !c.out.isEmpty {
                XCTAssertEqual(prepared.pixels, bytes(hex: c.out), c.kind)
            }
        }
    }

    func testAnImageWithoutAValidAlphaNeedsTheMask() {
        let c = Cases.prepare.first { $0.kind == "mask" }!
        XCTAssertThrowsError(try NFKTripoSGImagePreparation.prepare(rgba: prepareInput(c), width: c.w, height: c.h, mask: nil))
    }

    // MARK: Against the oracle record

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_TRIPOSG"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_TRIPOSG")
        }
        try requireMLXRuntime()
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func value(_ record: [String: MLXArray], _ key: String) throws -> MLXArray {
        try XCTUnwrap(record[key], "the record has no \(key)")
    }

    private func image(_ array: MLXArray) -> (pixels: [UInt8], width: Int, height: Int) {
        (array.asType(.uint8).asArray(UInt8.self), array.dim(1), array.dim(0))
    }

    func testPreparedImageMatchesTheRecord() throws {
        let reference = try record()
        let input = image(try value(reference, "prep.input"))
        let expected = image(try value(reference, "prep.image"))
        let prepared = try NFKTripoSGImagePreparation.prepare(rgba: input.pixels, width: input.width, height: input.height,
                                                              mask: nil)
        XCTAssertEqual([prepared.width, prepared.height], [expected.width, expected.height])
        XCTAssertEqual(prepared.pixels, expected.pixels)
    }

    func testALargeImageMatchesTheRecordThroughTheAreaResampleToTheLongestSide() throws {
        let reference = try record()
        let input = image(try value(reference, "prep_large.input"))
        // The reference resizes the BGRA pixels `cv2.imread` returns, before its conversion to RGBA.
        let resized = image(try value(reference, "prep_large.resized")[.ellipsis, MLXArray([2, 1, 0, 3])])
        XCTAssertEqual(max(resized.width, resized.height), NFKTripoSGImagePreparation.longestSide)
        XCTAssertEqual(NFKMLXAreaResample.resized(input.pixels, width: input.width, height: input.height, channels: 4,
                                                  outWidth: resized.width, outHeight: resized.height), resized.pixels, "prep_large.resized")
        let expected = image(try value(reference, "prep_large.image"))
        let prepared = try NFKTripoSGImagePreparation.prepare(rgba: input.pixels, width: input.width, height: input.height,
                                                              mask: nil)
        XCTAssertEqual([prepared.width, prepared.height], [expected.width, expected.height])
        XCTAssertEqual(prepared.pixels, expected.pixels, "prep_large.image")
    }

    func testMaskPathMatchesTheRecordSeamBySeam() throws {
        let reference = try record()
        // The plate is opaque RGB, which takes the reference's mask path; an alpha of 255 everywhere is not a
        // valid alpha, so the port's preparation takes the same path.
        let plate = try value(reference, "prep_mask.input")
        XCTAssertEqual(plate.dim(2), 3)
        let input = image(plate)
        let network = try value(reference, "mask.net").reshaped([-1]).asArray(Float.self)
        let resized = try value(reference, "mask.resized_1024").reshaped([-1]).asArray(Float.self)
        let rgb = input.pixels
        var rgba = [UInt8](repeating: 255, count: input.width * input.height * 4)
        for pixel in 0 ..< input.width * input.height {
            for channel in 0 ..< 3 {
                rgba[pixel * 4 + channel] = rgb[pixel * 3 + channel]
            }
        }
        let side = NFKTripoSGImagePreparation.maskSide
        let interleaved = try NFKTripoSGImagePreparation.maskInput(rgb: rgb, width: input.width, height: input.height)
        var planar = [Float](repeating: 0, count: interleaved.count)
        for pixel in 0 ..< side * side {
            for channel in 0 ..< 3 {
                planar[channel * side * side + pixel] = interleaved[pixel * 3 + channel]
            }
        }
        XCTAssertEqual(planar.map(\.bitPattern), resized.map(\.bitPattern), "mask.resized_1024")
        let back = NFKTripoSGImagePreparation.probabilityResizedBack(network, width: input.width, height: input.height)
        XCTAssertEqual(back.map(\.bitPattern), try value(reference, "mask.back").reshaped([-1]).asArray(Float.self).map(\.bitPattern),
                       "mask.back")
        let bytes = try NFKTripoSGImagePreparation.normalizedBytes(back)
        XCTAssertEqual(bytes, try value(reference, "mask.minmax_u8").asType(.uint8).reshaped([-1]).asArray(UInt8.self), "mask.minmax_u8")
        let threshold = Int(try value(reference, "mask.otsu_t").asType(.int32).item(Int32.self))
        XCTAssertEqual(NFKTripoSGImagePreparation.otsuThreshold(bytes), threshold, "mask.otsu_t")
        let cleaned = try NFKTripoSGImagePreparation.cleanedMask(probability: network, width: input.width, height: input.height)
        let recordedMask = try value(reference, "mask.cleaned").asType(.uint8).reshaped([-1]).asArray(UInt8.self).map { $0 > 0 ? UInt8(1) : 0 }
        XCTAssertEqual(cleaned.mask, recordedMask, "mask.cleaned")
        let box = try value(reference, "mask.box").asType(.int32).asArray(Int32.self).map(Int.init)
        XCTAssertEqual([cleaned.box.x, cleaned.box.y, cleaned.box.width, cleaned.box.height], box, "mask.box")
        let expected = image(try value(reference, "prep_mask.image"))
        let prepared = try NFKTripoSGImagePreparation.prepare(rgba: rgba, width: input.width, height: input.height) { _ in network }
        XCTAssertEqual([prepared.width, prepared.height], [expected.width, expected.height])
        XCTAssertEqual(prepared.pixels, expected.pixels, "prep_mask.image")
    }

    func testDinoPixelsMatchTheRecord() throws {
        let reference = try record()
        let prepared = image(try value(reference, "prep.image"))
        let values = NFKTripoSGImagePreparation.dinoPixelValues(rgb: prepared.pixels, width: prepared.width, height: prepared.height)
        let recorded = try value(reference, "dino.pixel_values")
        XCTAssertEqual(recorded.shape, [1, 3, 224, 224])
        let planes = recorded.asType(.float32).asArray(Float.self)
        let side = NFKTripoSGImagePreparation.dinoCrop
        var expected = [Float](repeating: 0, count: planes.count)
        for pixel in 0 ..< side * side {
            for channel in 0 ..< 3 {
                expected[pixel * 3 + channel] = planes[channel * side * side + pixel]
            }
        }
        XCTAssertEqual(values.map(\.bitPattern), expected.map(\.bitPattern), "dino.pixel_values")
    }
}
