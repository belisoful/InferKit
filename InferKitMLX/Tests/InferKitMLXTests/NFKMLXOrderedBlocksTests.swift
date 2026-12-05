//
//  NFKMLXOrderedBlocksTests.swift
//  InferKitMLXTests
//
//  A forward split into ordered pieces equals the unsplit forward bit for bit. The super-resolution
//  geometries run at their released widths, so the tails' convolutions take MLX's Winograd kernel in
//  every strip as they do over the whole image.
//

import XCTest
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXOrderedBlocksTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func image(height: Int, width: Int, seed: UInt64) -> MLXArray {
        MLXRandom.uniform(low: 0, high: 1, [height, width, 3], key: MLXRandom.key(seed))
    }

    /// The row strips an image's upsampling tail runs over at `pieceBytes`, with the tail's `halo`.
    private func strips(height: Int, width: Int, scale: Int, halo: Int, pieceBytes: Int) -> Int {
        NFKMLXOrderedBlocks.$pieceBytes.withValue(pieceBytes) {
            NFKMLXOrderedBlocks.strips(height: height, width: width, halo: NFKMLXOrderedBlocks.aligned(halo),
                                       bytesPerRow: width * scale * scale * 64 * MemoryLayout<Float>.size).count
        }
    }

    /// The largest absolute difference between `body` run whole and run with pieces of `pieceBytes`.
    private func splitDifference(pieceBytes: Int, _ body: () -> MLXArray) -> Float {
        let whole = NFKMLXOrderedBlocks.$pieceBytes.withValue(Int.max) { body() }
        let split = NFKMLXOrderedBlocks.$pieceBytes.withValue(pieceBytes) { body() }
        eval(whole, split)
        XCTAssertEqual(whole.shape, split.shape)
        return abs(whole - split).max().item(Float.self)
    }

    func testRangesCoverEveryItemOnceWithinTheBudget() {
        NFKMLXOrderedBlocks.$pieceBytes.withValue(100) {
            let ranges = NFKMLXOrderedBlocks.ranges(count: 25, bytesPerItem: 30)
            XCTAssertEqual(ranges, [0 ..< 3, 3 ..< 6, 6 ..< 9, 9 ..< 12, 12 ..< 15, 15 ..< 18, 18 ..< 21,
                                    21 ..< 24, 24 ..< 25])
            XCTAssertEqual(NFKMLXOrderedBlocks.ranges(count: 4, bytesPerItem: 1000), [0 ..< 1, 1 ..< 2, 2 ..< 3, 3 ..< 4])
        }
    }

    // A whole computation past MLX's large-matmul size splits only into pieces past it too, the short
    // remainder joining the last piece; one under it splits by bytes alone.
    func testRangesKeepEachPieceOnTheWholeComputationsSideOfTheLargeMatmulSize() {
        NFKMLXOrderedBlocks.$pieceBytes.withValue(100) {
            let outputs = NFKMLXOrderedBlocks.largeMatmulOutputs / 4
            XCTAssertEqual(NFKMLXOrderedBlocks.ranges(count: 10, bytesPerItem: 30, outputsPerItem: outputs),
                           [0 ..< 4, 4 ..< 10])
            XCTAssertEqual(NFKMLXOrderedBlocks.ranges(count: 3, bytesPerItem: 30, outputsPerItem: outputs),
                           [0 ..< 3])
            XCTAssertEqual(NFKMLXOrderedBlocks.ranges(count: 7, bytesPerItem: 30, outputsPerItem: 1),
                           [0 ..< 3, 3 ..< 6, 6 ..< 7])
            // Only the wider matmul reaches the size, so it sets the piece.
            XCTAssertEqual(NFKMLXOrderedBlocks.ranges(count: 10, bytesPerItem: 30, outputsPerItem: 1, outputs),
                           [0 ..< 4, 4 ..< 10])
        }
    }

    // A Winograd-eligible 3×3 convolution reaches five rows in floating point; the direct kernels their half width.
    func testAConvolutionsRowReachFollowsMLXsWinogradChoice() {
        XCTAssertEqual(NFKMLXOrderedBlocks.rowReach(kernel: 3, inputChannels: 64, outputChannels: 256), 5)
        XCTAssertEqual(NFKMLXOrderedBlocks.rowReach(kernel: 3, inputChannels: 128, outputChannels: 128), 5)
        XCTAssertEqual(NFKMLXOrderedBlocks.rowReach(kernel: 3, inputChannels: 180, outputChannels: 64), 1)
        XCTAssertEqual(NFKMLXOrderedBlocks.rowReach(kernel: 3, inputChannels: 64, outputChannels: 64), 1)
        XCTAssertEqual(NFKMLXOrderedBlocks.rowReach(kernel: 3, inputChannels: 288, outputChannels: 144), 1)
        XCTAssertEqual(NFKMLXOrderedBlocks.rowReach(kernel: 1, inputChannels: 128, outputChannels: 64), 0)
    }

    // `unroll` undoes `roll` on a map taller than it is wide, which rolls its two axes by different amounts.
    func testUnrollUndoesRollOnANonSquareMap() throws {
        try requireMLXRuntime()
        let map = MLXRandom.normal([1, 40, 16, 3], key: MLXRandom.key(18))
        let restored = NFKSwinOps.unroll(NFKSwinOps.roll(map, shift: 4), shift: 4)
        XCTAssertEqual(abs(restored - map).max().item(Float.self), 0)
    }

    func testRowStripsKeepEachStripsOwnRowsOfALocalComputation() throws {
        try requireMLXRuntime()
        let input = MLXRandom.normal([1, 120, 128, 4], key: MLXRandom.key(3))
        let convolution = Conv2d(inputChannels: 4, outputChannels: 4, kernelSize: 3, padding: 1)
        let body: ([MLXArray]) -> MLXArray = { convolution(convolution($0[0])) }
        // At 128 columns a strip holds at least 36 rows, and the 12-row remainder joins the last.
        XCTAssertEqual(NFKMLXOrderedBlocks.$pieceBytes.withValue(24) {
            NFKMLXOrderedBlocks.strips(height: 120, width: 128, halo: 6, bytesPerRow: 1)
        }, [0 ..< 36, 36 ..< 72, 72 ..< 120])
        let difference = splitDifference(pieceBytes: 24) {
            NFKMLXOrderedBlocks.rowStrips([input], halo: 2, scale: 1, bytesPerRow: 1, body)
        }
        XCTAssertEqual(difference, 0)
    }

    func testAClassicalSwinIRSplitIntoWindowAndRowPiecesEqualsTheWholeForward() throws {
        try requireMLXRuntime()
        let net = NFKMLXSwinIRNet(.classicalSRx2)
        // conv_before_upsample reads one row, the Winograd upsampler five, conv_last half a row at ×2.
        XCTAssertEqual(net.tailHalo, 7)
        let input = image(height: 96, width: 128, seed: 1)
        // Two strips at 128 columns, and 48-window attention pieces.
        let rowBytes = 128 * 4 * 64 * MemoryLayout<Float>.size
        let pieceBytes = 36 * rowBytes
        XCTAssertEqual(strips(height: 96, width: 128, scale: 2, halo: net.tailHalo, pieceBytes: pieceBytes), 2)
        XCTAssertGreaterThan(NFKMLXOrderedBlocks.$pieceBytes.withValue(pieceBytes) {
            NFKMLXOrderedBlocks.ranges(count: 12 * 16, bytesPerItem: 6 * 64 * 64 * 4, outputsPerItem: 6 * 64 * 30).count
        }, 1)
        XCTAssertEqual(splitDifference(pieceBytes: pieceBytes) { net.upscale(input) }, 0)
    }

    func testARealWorldSwinIRSplitIntoRowPiecesEqualsTheWholeForward() throws {
        try requireMLXRuntime()
        let net = NFKMLXSwinIRNet(.realSRx4Medium)
        // Taller than wide, so the shifted windows unroll each axis by its own length.
        let input = image(height: 192, width: 72, seed: 2)
        let pieceBytes = 24 * 72 * 16 * 64 * MemoryLayout<Float>.size
        XCTAssertEqual(strips(height: 192, width: 72, scale: 4, halo: net.tailHalo, pieceBytes: pieceBytes), 3)
        XCTAssertGreaterThan(NFKMLXOrderedBlocks.$pieceBytes.withValue(pieceBytes) {
            NFKMLXOrderedBlocks.ranges(count: 24 * 9, bytesPerItem: 6 * 64 * 64 * 4, outputsPerItem: 6 * 64 * 30).count
        }, 1)
        XCTAssertEqual(splitDifference(pieceBytes: pieceBytes) { net.upscale(input) }, 0)
    }

    func testAHATForwardSplitIntoWindowAndRowPiecesEqualsTheWholeForward() throws {
        try requireMLXRuntime()
        let net = NFKMLXHATNet(.base)
        let input = image(height: 112, width: 112, seed: 4).reshaped([1, 112, 112, 3])
        let pieceBytes = 24 * 112 * 16 * 64 * MemoryLayout<Float>.size
        XCTAssertEqual(strips(height: 112, width: 112, scale: 4, halo: net.tailHalo, pieceBytes: pieceBytes), 2)
        XCTAssertGreaterThan(NFKMLXOrderedBlocks.$pieceBytes.withValue(pieceBytes) {
            NFKMLXOrderedBlocks.ranges(count: 7 * 7, bytesPerItem: 6 * 256 * 576 * 4, outputsPerItem: 6 * 256 * 30).count
        }, 1)
        XCTAssertEqual(splitDifference(pieceBytes: pieceBytes) { net.upscale(input) }, 0)
    }

    // Eight rows of 16-pixel windows split into two pieces of four, each reading the other's edge rows.
    func testHATsOverlapBlockSplitIntoWindowRowPiecesEqualsTheWholeBlock() throws {
        try requireMLXRuntime()
        let block = NFKHATOverlapBlock(.base)
        let (height, width, dimensions) = (128, 112, 180)
        let input = MLXRandom.normal([1, height * width, dimensions], key: MLXRandom.key(10))
        let rowBytes = 7 * (6 * 256 * 576 + 2 * 576 * dimensions) * MemoryLayout<Float>.size
        let tokensPerRow = 16 * width
        XCTAssertEqual(NFKMLXOrderedBlocks.$pieceBytes.withValue(rowBytes) {
            NFKMLXOrderedBlocks.ranges(count: 8, bytesPerItem: rowBytes,
                                       outputsPerItem: tokensPerRow * 3 * dimensions, 7 * 6 * 256 * 576,
                                       7 * 6 * 256 * 30, tokensPerRow * dimensions, tokensPerRow * 2 * dimensions)
        }, [0 ..< 4, 4 ..< 8])
        XCTAssertEqual(splitDifference(pieceBytes: rowBytes) { block(input, height: height, width: width) }, 0)
    }

    func testCMGANsAttentionSplitIntoSequencePiecesEqualsTheWholeAttention() throws {
        try requireMLXRuntime()
        let attention = NFKCMGANAttention(dim: 64, heads: 4, headDimension: 16, maximumPosition: 1000)
        let input = MLXRandom.normal([12, 40, 64], key: MLXRandom.key(5))
        XCTAssertEqual(splitDifference(pieceBytes: 3 * 2 * 4 * 40 * 40 * 4) { attention(input) }, 0)
    }

    func testMPSENetsAttentionSplitIntoSequencePiecesEqualsTheWholeAttention() throws {
        try requireMLXRuntime()
        let attention = NFKMPSEAttention(dim: 64, heads: 4)
        attention.update(parameters: ModuleParameters.unflattened([
            "in_proj_weight": MLXRandom.normal([192, 64], key: MLXRandom.key(6)) * 0.2,
            "in_proj_bias": MLXRandom.normal([192], key: MLXRandom.key(7)) * 0.2,
        ]))
        let input = MLXRandom.normal([12, 40, 64], key: MLXRandom.key(8))
        XCTAssertEqual(splitDifference(pieceBytes: 3 * 4 * 40 * 40 * 4) { attention(input) }, 0)
    }

    func testAKernelPredictorLayerIsItsSliceOfTheWholePrediction() throws {
        try requireMLXRuntime()
        let predictor = NFKResembleKernelPredictor(condChannels: 160, convInChannels: 96, convOutChannels: 192,
                                                   convLayers: 4)
        let hidden = predictor.hidden(MLXRandom.normal([1, 9, 160], key: MLXRandom.key(9)))
        let kernels = predictor.kernelConv(hidden).reshaped([1, 9, 4, 96, 192, 3])
        let biases = predictor.biasConv(hidden).reshaped([1, 9, 4, 192])
        for index in 0 ..< 4 {
            let (kernel, bias) = predictor.layer(index, hidden: hidden)
            XCTAssertEqual(abs(kernel - kernels[0..., 0..., index]).max().item(Float.self), 0)
            XCTAssertEqual(abs(bias - biases[0..., 0..., index]).max().item(Float.self), 0)
        }
    }

    func testResembleEnhancesVocoderSplitIntoSegmentPiecesEqualsTheWholeVocoder() throws {
        try requireMLXRuntime()
        let vocoder = NFKMLXResembleUnivNet(NFKMLXResembleConfiguration())
        let features = MLXRandom.normal([1, 8, 160], key: MLXRandom.key(10))
        let noise = MLXRandom.normal([1, 18, vocoder.dNoise], key: MLXRandom.key(11))
        XCTAssertEqual(splitDifference(pieceBytes: 4 << 20) { vocoder(features, noise: noise) }, 0)
    }

    func testAResembleAMPLayerSplitIntoTimeStripsEqualsTheWholeLayer() throws {
        try requireMLXRuntime()
        // Strips of 12000 samples keep every convolution on the whole layer's side of MLX's large-matmul size.
        let layer = NFKResembleAMPLayer(channels: 96, kernel: 3, dilation: 5)
        let input = MLXRandom.normal([1, 24_000, 96], key: MLXRandom.key(20))
        let sampleBytes = 2 * 12 * 96 * MemoryLayout<Float>.size
        let pieceBytes = 12_024 * sampleBytes
        XCTAssertEqual(layer.reach, 12)
        XCTAssertEqual(NFKMLXOrderedBlocks.$pieceBytes.withValue(pieceBytes) {
            NFKMLXOrderedBlocks.strips(height: 24_000, width: 1, halo: NFKMLXOrderedBlocks.aligned(layer.reach),
                                       bytesPerRow: sampleBytes)
        }, [0 ..< 12_000, 12_000 ..< 24_000])
        XCTAssertEqual(splitDifference(pieceBytes: pieceBytes) { layer(input) }, 0)
    }

    func testStripedStableDiffusionConvolutionsAndFeedForwardEqualTheWholeOnes() throws {
        try requireMLXRuntime()
        // Every convolution here takes MLX's Winograd kernel, and each strip holds at least 4096 pixels.
        let resnet = NFKSDResnetBlock(inputChannels: 256, outputChannels: 128, timeChannels: nil, groups: 32)
        let upsample = NFKSDUpsample(channels: 128)
        let feedForward = NFKSDFeedForward(dimensions: 64)
        let map = MLXRandom.normal([1, 192, 64, 256], key: MLXRandom.key(21))
        let low = MLXRandom.normal([1, 96, 32, 128], key: MLXRandom.key(22))
        let tokens = MLXRandom.normal([1, 4096, 64], key: MLXRandom.key(23))
        let pieceBytes = 1 << 20
        XCTAssertEqual(NFKMLXOrderedBlocks.$pieceBytes.withValue(pieceBytes) {
            NFKMLXOrderedBlocks.strips(height: 192, width: 64, halo: 6, bytesPerRow: pieceBytes)
        }, [0 ..< 66, 66 ..< 192])
        let unstriped = resnet(map, time: nil)
        NFKMLXOrderedBlocks.$stripsLargeMaps.withValue(true) {
            // The whole-map statistics and the in-strip normalization equal the normalization of the map.
            let whole = NFKMLXOrderedBlocks.$pieceBytes.withValue(Int.max) { resnet(map, time: nil) }
            XCTAssertEqual(abs(whole - unstriped).max().item(Float.self), 0)
            XCTAssertEqual(splitDifference(pieceBytes: pieceBytes) { resnet(map, time: nil) }, 0)
            XCTAssertEqual(splitDifference(pieceBytes: pieceBytes) { upsample(low) }, 0)
            XCTAssertEqual(splitDifference(pieceBytes: pieceBytes) { feedForward(tokens) }, 0)
        }
    }

    func testATiledDecodeCoversTheWholeImageAndOneTileDecodesWhole() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXSDVAEConfiguration.upscaler
        configuration.blockChannels = [32, 32, 32]
        let net = NFKMLXSDAutoencoder(configuration: configuration)
        net.train(false)
        // A 64-pixel tile is 16 latent positions, started every 12.
        let wide = MLXRandom.normal([1, 30, 41, 4], key: MLXRandom.key(12))
        XCTAssertEqual(net.tiledDecode(wide, sampleSize: 64).shape, [1, 120, 164, 3])
        // A latent within one stride is one tile.
        let single = MLXRandom.normal([1, 12, 12, 4], key: MLXRandom.key(13))
        let difference = abs(net.tiledDecode(single, sampleSize: 64) - net.decode(single)).max()
        XCTAssertEqual(difference.item(Float.self), 0)
    }

    func testAnUnfusedFloat32AttentionSplitIntoQueryBlocksEqualsMLXsFallback() throws {
        try requireMLXRuntime()
        // Stable Diffusion 1.5's top level: 40-wide heads, which MLX attends unfused.
        let queries = MLXRandom.normal([1, 8, 600, 40], key: MLXRandom.key(14))
        let keys = MLXRandom.normal([1, 8, 600, 40], key: MLXRandom.key(15))
        let values = MLXRandom.normal([1, 8, 600, 40], key: MLXRandom.key(16))
        let mask = MLXRandom.normal([1, 1, 600, 600], key: MLXRandom.key(17))
        let rowBytes = 8 * 600 * MemoryLayout<Float>.size
        for added in [nil, mask] {
            XCTAssertEqual(splitDifference(pieceBytes: 128 * rowBytes) {
                NFKReferenceRounding.flashAttention(queries: queries, keys: keys, values: values, scale: 0.158,
                                                    mask: added)
            }, 0)
        }
    }

    func testAnImageOnlyWanDecodersStripedTailEqualsTheWholeDecode() throws {
        try requireMLXRuntime()
        // Qwen-Image 2.1's shape at widths where the striped tail holds Winograd and direct convolutions.
        let configuration = NFKMLXWanVAEConfiguration(
            baseDim: 32, decoderBaseDim: 64, zDim: 16, dimMult: [1, 2, 4, 4], numResBlocks: 1,
            temporalDownsample: [false, true, true], patchSize: 1, inChannels: 3, isResidual: true,
            imageOnly: true)
        let vae = NFKMLXWanVideoVAENet(configuration)
        let latent = MLXRandom.normal([1, 1, 48, 16, 16], key: MLXRandom.key(20))
        // The tail starts at the last upsampling block, whose input is 192 × 64.
        let start = vae.decoder.stripStart(frames: 1)
        XCTAssertEqual(start, 2)
        let (scale, halo) = vae.decoder.tailGeometry(from: start)
        let rowBytes = scale * scale * 64 * 128 * MemoryLayout<Float>.size
        let pieceBytes = 24 * rowBytes
        XCTAssertGreaterThan(NFKMLXOrderedBlocks.$pieceBytes.withValue(pieceBytes) {
            NFKMLXOrderedBlocks.strips(height: 192, width: 64, halo: NFKMLXOrderedBlocks.aligned(halo),
                                       bytesPerRow: rowBytes).count
        }, 1)
        XCTAssertEqual(splitDifference(pieceBytes: pieceBytes) { vae.decode(latent) }, 0)
    }

    func testABasicVSRClipSplitIntoFrameAndRowPiecesEqualsTheWholeForward() throws {
        try requireMLXRuntime()
        let net = NFKMLXVideoSRNet(.base)
        let frames = (0 ..< 3).map { image(height: 72, width: 128, seed: 10 + UInt64($0)) }
        let pieceBytes = 24 * 128 * 16 * 64 * MemoryLayout<Float>.size
        XCTAssertEqual(strips(height: 72, width: 128, scale: 4, halo: net.tailHalo, pieceBytes: pieceBytes), 2)
        XCTAssertEqual(splitDifference(pieceBytes: pieceBytes) { stacked(net.upscaleSequence(frames)) }, 0)
    }
}
