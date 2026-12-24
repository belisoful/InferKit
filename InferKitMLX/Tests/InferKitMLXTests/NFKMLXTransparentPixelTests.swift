//
//  NFKMLXTransparentPixelTests.swift
//  InferKitMLXTests
//
//  The image reads that need no network keep the color stored under a transparent pixel, as the
//  references' Pillow `convert("RGB")` keeps it.
//

import CoreGraphics
import InferKit
import MLX
import XCTest
@testable import InferKitMLX

final class NFKMLXTransparentPixelTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func assertEqual(_ a: MLXArray, _ b: MLXArray, _ message: String,
                             file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.shape, b.shape, message, file: file, line: line)
        XCTAssertTrue(arrayEqual(a, b).item(Bool.self), message, file: file, line: line)
    }

    func testFlux2ReadsTheStoredColorOfItsReferencesAndItsInpaintingInputs() throws {
        try requireMLXRuntime()
        let pictures = NFKMLXTransparentImage.pair(width: 32, height: 32)
        let stored = NFKMLXTransparentImage.stored(width: 32, height: 32).expandedDimensions(axis: 0)
        assertEqual(try NFKMLXFlux2.referencePixels(pictures.transparent), stored, "a reference image")
        assertEqual(try NFKMLXFlux2.pixels(pictures.transparent), stored, "the inpainting image of cgInpaint")
        let transparent = try NFKMLXFlux2.backendInpaintingPixels(image: pictures.transparent, mask: pictures.transparent)
        let opaque = try NFKMLXFlux2.backendInpaintingPixels(image: pictures.opaque, mask: pictures.opaque)
        assertEqual(transparent.0, opaque.0, "the backend's inpainting image")
        assertEqual(transparent.1, opaque.1, "the backend's mask, read as PIL's L conversion reads it")
    }

    func testFlux3ReadsTheStoredColorOfAReference() throws {
        try requireMLXRuntime()
        let pictures = NFKMLXTransparentImage.pair(width: 24, height: 16)
        assertEqual(try NFKMLXFlux3.pixels(pictures.transparent),
                    NFKMLXTransparentImage.stored(width: 24, height: 16).expandedDimensions(axis: 0), "a reference image")
    }

    /// The bytes of a backend's image output for each of the transparent, the opaque, and the blackened picture.
    private func outputs(of backend: any NFKInferenceBackend) throws -> (transparent: [UInt8], opaque: [UInt8], black: [UInt8]) {
        let pictures = NFKMLXTransparentImage.pair(width: 8, height: 8)
        func output(_ image: CGImage) throws -> [UInt8] {
            let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: image]))
            return try NFKMLXTransparentImage.bytes(result.output(forKey: NFKOutputImage))
        }
        return (try output(pictures.transparent), try output(pictures.opaque),
                try output(NFKMLXTransparentImage.blackened(width: 8, height: 8)))
    }

    /// The picture's stored color at full alpha.
    private var storedBytes: [UInt8] {
        NFKMLXImageBridge.opaqueBytes(rgba: NFKMLXTransparentImage.rgba(width: 8, height: 8), opaque: .stored)
    }

    func testTheMattingBackendReadsTheStoredColorOfAThreeChannelPlate() throws {
        try requireMLXRuntime()
        let backend = NFKMLXMattingBackend(identifier: "opaque") { plate, _ in
            concatenated([plate, MLXArray.ones([plate.dim(0), plate.dim(1), 1])], axis: 2)
        }
        let read = try outputs(of: backend)
        XCTAssertEqual(read.transparent, storedBytes, "the color under zero alpha reaches the model")
        XCTAssertEqual(read.opaque, storedBytes, "an opaque plate is unchanged")
        XCTAssertNotEqual(read.black, storedBytes)
    }

    func testAFourChannelPlateKeepsItsAlpha() throws {
        let configuration = NFKMattingConfiguration(plateChannels: 4)
        let pictures = NFKMLXTransparentImage.pair(width: 8, height: 8)
        let plate = try NFKMLXMattingBackend.plateBytes(from: pictures.transparent, configuration: configuration)
        let plain = NFKMLXImageBridge.rgbaBytes(from: pictures.transparent, colorSpace: configuration.imageOptions.colorSpace)
        XCTAssertEqual(plate.bytes, plain.bytes)
        XCTAssertEqual([plate.bytes[3], plate.bytes[7]], [0, 255], "the alpha channel reaches the model")
    }

    func testTheTensorBackendReadsTheStoredColorOfAThreeChannelPort() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXTensorConfiguration(
            inputs: [NFKMLXTensorPort(key: NFKInputImage, tensorName: "plate")],
            outputs: [NFKMLXTensorPort(key: NFKOutputImage, tensorName: "plate")])
        let read = try outputs(of: NFKMLXTensorBackend(identifier: "identity", configuration: configuration) { $0 })
        XCTAssertEqual(read.transparent, storedBytes)
        XCTAssertEqual(read.opaque, storedBytes, "an opaque picture is unchanged")
        XCTAssertNotEqual(read.black, storedBytes)
    }

    func testAOneChannelPortReadsATransparentPixelAsUnpainted() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXTensorConfiguration(
            inputs: [NFKMLXTensorPort(key: NFKInputImage, tensorName: "mask", channels: 1)],
            outputs: [NFKMLXTensorPort(key: NFKOutputImage, tensorName: "mask")])
        let read = try outputs(of: NFKMLXTensorBackend(identifier: "mask", configuration: configuration) { $0 })
        XCTAssertEqual(read.transparent, read.black)
    }

    func testTheVideoBackendReadsAFramesStoredColor() throws {
        try requireMLXRuntime()
        try NFKMLXTransparentImage.assertReadsStoredColor {
            try NFKMLXVideoBackend.frameTensor($0, colorSpace: CGColorSpaceCreateDeviceRGB())
        }
    }

    func testTheRGBByteReadersKeepTheStoredColorAndLeaveAnOpaquePictureAlone() throws {
        let pictures = NFKMLXTransparentImage.pair(width: 8, height: 8)
        let space = CGColorSpaceCreateDeviceRGB()
        let stored = storedBytes.enumerated().filter { $0.offset % 4 != 3 }.map(\.element)
        let readers: [(name: String, read: (CGImage) throws -> [UInt8])] = [
            ("Grounding DINO", { try NFKMLXGroundingDINOImageProcessing.rgbBytes(from: $0).bytes }),
            ("Sa2VA", { try NFKMLXSa2VAProcessor.rgbBytes($0).bytes }),
        ]
        for reader in readers {
            XCTAssertEqual(try reader.read(pictures.transparent), stored, reader.name)
            XCTAssertEqual(try reader.read(pictures.opaque), stored, reader.name)
        }
        XCTAssertEqual(try NFKMLXImageBridge.rgbBytes(from: pictures.opaque, colorSpace: space).bytes, stored,
                       "the plain read of an opaque picture is the same bytes")
        XCTAssertNotEqual(try NFKMLXImageBridge.rgbBytes(from: pictures.transparent, colorSpace: space).bytes, stored)
    }

    func testTrOCRReadsTheStoredColor() throws {
        try requireMLXRuntime()
        try NFKMLXTransparentImage.assertReadsStoredColor {
            (try NFKMLXTrOCRProcessor.pixelValues($0, side: 8)[0] + 1) / 2
        }
    }

    func testAnOpaqueReadInAnotherColorSpaceIsThePlainRead() throws {
        let opaque = NFKMLXTransparentImage.pair(width: 8, height: 8).opaque
        let wide = try XCTUnwrap(CGColorSpace(name: CGColorSpace.displayP3))
        XCTAssertEqual(try NFKMLXImageBridge.opaqueBytes(from: opaque, opaque: .stored, colorSpace: wide).bytes,
                       NFKMLXImageBridge.rgbaBytes(from: opaque, colorSpace: wide).bytes)
    }

    func testTrainingDataReadsTheStoredColor() throws {
        try requireMLXRuntime()
        let pictures = NFKMLXTransparentImage.pair(width: 6, height: 4)
        let stored = NFKMLXTransparentImage.stored(width: 6, height: 4)
        assertEqual(try NFKMLXTrainingData.tensor(pictures.transparent), stored, "one image")
        assertEqual(try NFKMLXTrainingData.batch([pictures.transparent, pictures.opaque]),
                    stacked([stored, stored]), "a batch")
        let unpainted = NFKMLXTransparentImage.blackened(width: 6, height: 4)
        assertEqual(try NFKMLXTrainingData.matte(pictures.transparent), try NFKMLXTrainingData.matte(unpainted),
                    "a matte reads a transparent pixel as unpainted")
    }
}
