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
