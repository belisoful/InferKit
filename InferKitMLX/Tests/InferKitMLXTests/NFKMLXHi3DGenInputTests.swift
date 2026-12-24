//
//  NFKMLXHi3DGenInputTests.swift
//  InferKitMLXTests
//
//  The images Hi3DGen takes and refuses, what it holds against a memory budget, and where a named build
//  reads its files, over tiny random networks and small placeholder files.
//

import XCTest
import CoreGraphics
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXHi3DGenInputTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: - Fixtures

    /// StableNormal at two levels, whose step runs at a longer side of 64.
    private func tinyNormals() -> NFKMLXStableNormalModel {
        var unet = NFKMLXSDUNetConfiguration.yoso
        unet.blockChannels = [32, 64]
        unet.layersPerBlock = 1
        unet.attends = [true, false]
        unet.attentionHeads = [2, 2]
        unet.onlyCrossAttention = [false, false]
        unet.transformerLayers = [1, 1]
        unet.crossAttentionDimensions = 16
        unet.normalizationGroups = 8
        var vae = NFKMLXSDVAEConfiguration.stableDiffusion
        vae.blockChannels = [32, 32]
        vae.layersPerBlock = 1
        vae.normalizationGroups = 8
        let net = NFKMLXStableNormalNet(unet: unet, vae: vae)
        net.train(false)
        return NFKMLXStableNormalModel(net: net, processingResolution: 64)
    }

    private func tinyTrellis() -> NFKMLXTrellisPipeline {
        var configuration = NFKMLXTrellisConfiguration()
        configuration.imageSize = 28
        configuration.encoderPositionGrid = 2
        configuration.encoderWidth = 16
        configuration.encoderDepth = 1
        configuration.encoderHeads = 2
        configuration.encoderHidden = 32
        configuration.conditionWidth = 16
        return .random(configuration: configuration)
    }

    private struct UnexpectedCutout: Error {}

    private func tinyPipeline() -> NFKMLXHi3DGenPipeline {
        NFKMLXHi3DGenPipeline(trellis: tinyTrellis(), normals: NFKTrellisStage(keepsResident: true) { self.tinyNormals() },
                              birefnet: NFKTrellisStage(keepsResident: true) { throw UnexpectedCutout() })
    }

    /// A `width × height` RGBA picture of one alpha.
    private func picture(width: Int, height: Int, alpha: UInt8) -> [UInt8] {
        var rgba = [UInt8](repeating: alpha, count: width * height * 4)
        for pixel in 0 ..< width * height {
            rgba[pixel * 4] = UInt8(pixel % 251)
            rgba[pixel * 4 + 1] = UInt8(pixel % 13 * 19)
            rgba[pixel * 4 + 2] = 90
        }
        return rgba
    }

    // MARK: - An image with no foreground

    func testAnOpaqueImageBiRefNetFindsNothingInRunsWholeAtItsOwnSize() throws {
        for (width, height) in [(20, 12), (12, 20)] {
            let rgba = picture(width: width, height: height, alpha: 255)
            let prepared = try NFKHi3DGenImagePreparation.prepare(rgba: rgba, width: width, height: height, side: 32) { _, w, h in
                [UInt8](repeating: 0, count: w * h)
            }
            XCTAssertEqual(prepared.width, width)
            XCTAssertEqual(prepared.height, height)
            XCTAssertEqual(prepared.pixels, rgba)
        }
    }

    func testAnImageWithNoForegroundReachesTheConditionAndASquareNormalMap() throws {
        try requireMLXRuntime()
        let pipeline = tinyPipeline()
        for (width, height) in [(96, 64), (64, 96)] {
            // No pixel's alpha is above 0.8 of full, which is what an opaque image cut out to nothing leaves.
            let prepared = try pipeline.prepared(rgba: picture(width: width, height: height, alpha: 100), width: width, height: height)
            XCTAssertEqual([prepared.width, prepared.height], [width, height])
            let map: [UInt8] = try pipeline.normalMap(prepared: prepared)
            XCTAssertEqual(map.count, width * height * 3)
            let condition = try pipeline.condition(normalMap: map, width: width, height: height)
            XCTAssertEqual(condition.condition.dim(2), 16)
            let outputs = try NFKMLXHi3DGenBackend.outputs(of: NFKMLXHi3DGenResult(normalMap: map, width: width, height: height, mesh: nil))
            let image = outputs[NFKOutputImage] as! CGImage
            XCTAssertEqual([image.width, image.height], [1024, 1024])
        }
    }

    func testTheSquareMapKeepsAPreparedMapAndStretchesTheWholeOfAnother() {
        let square: [UInt8] = (0 ..< 4 * 4 * 3).map { UInt8($0) }
        let kept: [UInt8] = NFKMLXHi3DGenResult(normalMap: square, width: 4, height: 4, mesh: nil).squareMap(side: 4)
        XCTAssertEqual((0 ..< 16).flatMap { Array(kept[$0 * 4 ..< $0 * 4 + 3]) }, square)
        XCTAssertTrue((0 ..< 16).allSatisfy { kept[$0 * 4 + 3] == 255 })

        // Two columns of gray 40 beside two of gray 200, one row high, cover the square's two halves.
        let wide: [UInt8] = [40, 40, 40, 40, 40, 40, 200, 200, 200, 200, 200, 200]
        let stretched: [UInt8] = NFKMLXHi3DGenResult(normalMap: wide, width: 4, height: 1, mesh: nil).squareMap(side: 8)
        XCTAssertEqual(stretched.count, 8 * 8 * 4)
        for row in [0, 7] {
            XCTAssertLessThan(stretched[row * 8 * 4], 60)
            XCTAssertGreaterThan(stretched[(row * 8 + 7) * 4], 180)
        }
    }

    // MARK: - The least object

    func testAnObjectOfOneOrTwoPixelsIsRefusedAndThreeRuns() throws {
        func prepare(extent: Int) throws -> Int {
            var rgba = [UInt8](repeating: 0, count: 16 * 16 * 4)
            for x in 5 ..< 5 + extent { rgba[(8 * 16 + x) * 4 + 3] = 255 }
            return try NFKHi3DGenImagePreparation.prepare(rgba: rgba, width: 16, height: 16, side: 8) { _, _, _ in
                throw UnexpectedCutout()
            }.pixels.count
        }
        for extent in [1, 2] {
            XCTAssertThrowsError(try prepare(extent: extent)) { error in
                XCTAssertTrue(error.localizedDescription.contains("at least 3"), error.localizedDescription)
            }
        }
        XCTAssertEqual(try prepare(extent: 3), 8 * 8 * 4)
    }

    func testAnOpaqueImageThatScalesToNoHeightIsRefused() {
        XCTAssertThrowsError(try NFKHi3DGenImagePreparation.prepare(rgba: picture(width: 2100, height: 1, alpha: 255), width: 2100,
                                                                    height: 1) { _, _, _ in [] })
    }

    // MARK: - Residency

    func testThePlanCoversStableNormalAndBiRefNet() throws {
        try requireMLXRuntime()
        let release = try NFKMLXTrellisPlaceholderRelease(checkpointBytes: 1 << 20)
        defer { release.remove() }
        // At float32: 10 MiB in TRELLIS's five checkpoints, 1 MiB in DINOv2, 3 MiB in StableNormal, 2 MiB in BiRefNet.
        let mebibyte = 1 << 20
        let normals = release.directory.appendingPathComponent("normals")
        for folder in ["unet", "controlnet", "vae"] {
            try NFKMLXTrellisPlaceholderRelease.writeHalf(mebibyte / 4, to: normals.appendingPathComponent("\(folder)/diffusion_pytorch_model.fp16.safetensors"))
        }
        let birefnet = release.directory.appendingPathComponent("birefnet.safetensors")
        try NFKMLXTrellisPlaceholderRelease.writeHalf(mebibyte / 2, to: birefnet)
        func resident(_ residency: NFKMLXResidency, budget: Int) throws -> Bool {
            try NFKMLXHi3DGenPipeline(directoryURL: release.directory, normalDirectoryURL: normals, encoderWeightsURL: release.encoder,
                                      birefnetWeightsURL: birefnet, residency: residency, flows: NFKMLXTrellisFlowWeights(),
                                      budget: budget).trellis.holdsStagesResident
        }
        // Half of a budget this small is its reserve.
        let trellis = 11 * mebibyte, whole = 16 * mebibyte
        XCTAssertTrue(try resident(.automatic, budget: 2 * whole))
        XCTAssertFalse(try resident(.automatic, budget: 2 * whole - 2))
        XCTAssertFalse(try resident(.automatic, budget: 2 * trellis), "TRELLIS alone fits, and the whole does not")
        XCTAssertThrowsError(try resident(.resident, budget: 2 * trellis))
        XCTAssertThrowsError(try resident(.staged, budget: 5 * mebibyte)) { error in
            XCTAssertTrue(error.localizedDescription.contains("StableNormal alone needs"), error.localizedDescription)
        }
    }
}
