//
//  NFKMLXCheckpointRoundTripTests.swift
//  InferKitMLXTests
//
//  A model's own `loadWeights` has to read back what `NFKMLXWeights.save` writes, because a fine-tuned
//  checkpoint reloads through the model's existing `backendWith…weightsURL:` factory. The file records
//  its layout, and the loader skips its PyTorch transpose for a file already in the module's layout —
//  so a model that ignored the flag would transpose twice and load silently wrong weights.
//
//  The models here are the ones whose transpose is NOT the common `[out, in, kH, kW]` case, which is
//  where a double transpose does the most damage: SAM's `up1`/`up2` and the Colorizer's deconvolutions
//  use `transposed(1, 2, 3, 0)`, and Demucs carries 3-D Conv1d weights.
//

import XCTest
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXCheckpointRoundTripTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func temporaryURL() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).safetensors")
    }

    /// Saves `source`, reloads through `load`, and asserts every parameter survives unchanged.
    private func assertRoundTrips(_ source: Module, into destination: Module,
                                  load: (Module, URL) throws -> Void,
                                  file: StaticString = #filePath, line: UInt = #line) throws {
        let url = temporaryURL()
        defer { try? FileManager.default.removeItem(at: url) }

        try NFKMLXWeights.save(source, to: url)
        XCTAssertFalse(try NFKMLXWeights.loadCheckpoint(url: url).needsConvTranspose,
                       "a saved checkpoint records the module's own layout", file: file, line: line)
        try load(destination, url)

        let before = Dictionary(uniqueKeysWithValues: source.parameters().flattened())
        let after = Dictionary(uniqueKeysWithValues: destination.parameters().flattened())
        XCTAssertEqual(before.count, after.count, "the same parameters come back", file: file, line: line)
        for (key, original) in before {
            guard let reloaded = after[key] else {
                XCTFail("\(key) is missing after the round trip", file: file, line: line); continue
            }
            guard original.shape == reloaded.shape else {
                XCTFail("\(key) reloads as \(reloaded.shape), not \(original.shape)", file: file, line: line); continue
            }
            eval(original, reloaded)
            let worst = (original - reloaded).abs().max().item(Float.self)
            XCTAssertEqual(worst, 0, accuracy: 0, "\(key) reloads exactly", file: file, line: line)
        }
    }

    func testSAMRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        let source = NFKMLXSAM.makeNet()
        let destination = NFKMLXSAM.makeNet()
        try assertRoundTrips(source, into: destination) { net, url in
            try NFKMLXSAM.loadWeights(into: net as! NFKMLXSAMNet, from: url)
        }
    }

    func testColorizerRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXColorizer.makeNet(), into: NFKMLXColorizer.makeNet()) { net, url in
            try NFKMLXColorizer.loadWeights(into: net as! NFKMLXColorizerNet, from: url)
        }
    }

    func testDemucsRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXDemucs.makeNet(), into: NFKMLXDemucs.makeNet()) { net, url in
            try NFKMLXDemucs.loadWeights(into: net as! NFKMLXDemucsNet, from: url)
        }
    }

    // Silero VAD carries 3-D Conv1d weights (the STFT basis and the encoder), so a fine-tuned save must
    // skip the PyTorch transpose the released `.jit` needs. The LSTM parameters round-trip as the
    // module's own `Wx`/`Wh`/`bias` rather than through the reference bias fold.
    func testSileroVADRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXSileroVAD.makeNet(), into: NFKMLXSileroVAD.makeNet()) { net, url in
            try NFKMLXSileroVAD.loadWeights(into: net as! NFKMLXSileroVADNet, from: url)
        }
    }

    // DAC's decoder carries weight-normalized transposed convolutions (the shared vocoder block's
    // `conv_t1`) and Snake `alpha`; a fine-tuned save is already fused and in the module's layout, so the
    // loader must skip both the weight-norm fusion and every transpose. The codebook embeddings ride
    // along as ordinary 2-D parameters.
    func testDACRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXDAC.makeNet(.tiny), into: NFKMLXDAC.makeNet(.tiny)) { net, url in
            try NFKMLXDAC.loadWeights(into: net as! NFKMLXDACNet, from: url)
        }
    }

    // SNAC carries depthwise convolutions, weight-normalized transposed convolutions, and the decoder
    // noise block's 1×1 conv; a fine-tuned save is fused and in the module's layout, so the loader skips
    // both the parametrization fusion and every transpose.
    func testSNACRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXSNAC.makeNet(.tiny), into: NFKMLXSNAC.makeNet(.tiny)) { net, url in
            try NFKMLXSNAC.loadWeights(into: net as! NFKMLXSNACNet, from: url)
        }
    }

    // SigLIP 2's only transposed weight is the 4-D patch convolution; a fine-tuned save is in the
    // module's layout, so the loader must skip that transpose. The probe and fused attention projection
    // are 2-D/3-D and ride along untouched.
    // Laya carries no convolution, so nothing is transposed either way; the round trip pins the
    // numeric Sequential keys of the scorer and the act head and the head's fused attention parameter.
    func testLayaRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXLayaNet(.tiny), into: NFKMLXLayaNet(.tiny)) { net, url in
            try NFKMLXLaya.loadWeights(into: net as! NFKMLXLayaNet, from: url)
        }
    }

    func testSigLIP2RoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXSigLIP2.makeNet(.tiny), into: NFKMLXSigLIP2.makeNet(.tiny)) { net, url in
            try NFKMLXSigLIP2.loadWeights(into: net as! NFKMLXSigLIP2Net, from: url)
        }
    }

    // TAESD's convolutions are its only transposed weights; a fine-tuned save is in the module's layout,
    // so the loader must skip the 4-D transpose. The [Module]-array Sequential keys match either way.
    func testTAESDRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXTAESD.makeNet(), into: NFKMLXTAESD.makeNet()) { net, url in
            try NFKMLXTAESD.loadWeights(into: net as! NFKMLXTAESDNet, from: url)
        }
    }

    // The Cosmos Tokenizer's video variants carry 5-D causal-convolution weights and its image variants
    // 4-D ones; a fine-tuned save is in the module's layout, so the loader must skip both transposes.
    func testCosmosTokenizerRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        for variant in [NFKMLXCosmosTokenizerVariant.continuousVideo4x8x8, .discreteImage8x8] {
            let configuration = NFKMLXCosmosTokenizerConfiguration.variant(variant)
            try assertRoundTrips(NFKMLXCosmosTokenizerNet(configuration: configuration),
                                 into: NFKMLXCosmosTokenizerNet(configuration: configuration)) { net, url in
                try NFKMLXCosmosTokenizer.loadWeights(into: net as! NFKMLXCosmosTokenizerNet, from: [url])
            }
        }
    }

    // A saved music vocoder is already fused and in the module's layout, so the loader must skip both
    // the weight-norm fusion and every transpose — the alpha reshape included, which is this model's
    // own variant of the double-transpose hazard.
    func testMusic3VocoderRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXMusic3.makeVocoder(.tiny), into: NFKMLXMusic3.makeVocoder(.tiny)) { net, url in
            try NFKMLXMusic3.loadVocoderWeights(into: net as! NFKMusic3VocoderNet, from: url)
        }
    }

    func testMusic3DepthDecoderRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXMusic3.makeDepthDecoder(.tiny),
                             into: NFKMLXMusic3.makeDepthDecoder(.tiny)) { net, url in
            try NFKMLXMusic3.loadDepthWeights(into: net as! NFKMusic3DepthDecoderNet, from: url)
        }
    }

    func testMusic3DiTRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXMusic3.makeDiT(.tiny), into: NFKMLXMusic3.makeDiT(.tiny)) { net, url in
            try NFKMLXMusic3.loadDiTWeights(into: net as! NFKMusic3DiTNet, from: url)
        }
    }

    func testMusic3ConditionEncoderRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        try assertRoundTrips(NFKMLXMusic3.makeConditionEncoder(.tiny),
                             into: NFKMLXMusic3.makeConditionEncoder(.tiny)) { net, url in
            try NFKMLXMusic3.loadConditionWeights(into: net as! NFKMusic3ConditionEncoderNet, from: url)
        }
    }

    // MARK: Models that load a release directory

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("round-trip-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func assertSameParameters(_ source: Module, _ reloaded: Module,
                                      file: StaticString = #filePath, line: UInt = #line) {
        let after = Dictionary(uniqueKeysWithValues: reloaded.parameters().flattened())
        let before = source.parameters().flattened()
        XCTAssertEqual(before.count, after.count, file: file, line: line)
        for (key, original) in before {
            XCTAssertTrue(after[key].map { $0.shape == original.shape && ($0 .== original).all().item(Bool.self) } ?? false,
                          "\(key) reloads exactly", file: file, line: line)
        }
    }

    /// `net`'s parameters as a PyTorch release stores them, with each 3-D `.weight` as `[out, in, kernel]`.
    private func releaseArrays(of net: Module) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { key, value in
            (key, value.ndim == 3 && key.hasSuffix(".weight") ? value.transposed(0, 2, 1) : value)
        })
    }

    private func voxtralNet() -> NFKMLXVoxtralNet {
        let text = NFKMLXGraniteTextConfiguration(
            hiddenSize: 64, layerCount: 1, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
            intermediateSize: 128, vocabularySize: 40, ropeTheta: 10_000, rmsEpsilon: 1e-5,
            embeddingMultiplier: 1, residualMultiplier: 1, attentionMultiplier: 0.25, logitsScaling: 1,
            tiesWordEmbeddings: false)
        return NFKMLXVoxtral.makeNet(NFKMLXVoxtralConfiguration(
            audioMels: 32, audioState: 64, audioHeads: 4, audioLayers: 1, projectorInputSize: 256,
            audioTokenId: 39, text: text))
    }

    private func graniteSpeechNet() -> NFKMLXGraniteSpeechNet {
        let encoder = NFKMLXGraniteSpeechEncoderConfiguration(
            inputDim: 16, hiddenDim: 32, outputDim: 24, layerCount: 2, headCount: 2, headDimensions: 16,
            feedForwardMultiplier: 2, convolutionExpansionFactor: 2, convolutionKernel: 5,
            contextSize: 8, maxPositionEmbeddings: 16)
        let projector = NFKMLXGraniteSpeechProjectorConfiguration(
            hiddenSize: 32, layerCount: 1, headCount: 2, intermediateSize: 64, encoderHiddenSize: 32,
            layerNormEpsilon: 1e-12, windowSize: 4, downsampleRate: 2)
        let text = NFKMLXGraniteTextConfiguration(
            hiddenSize: 32, layerCount: 1, headCount: 4, keyValueHeadCount: 2, headDimensions: 8,
            intermediateSize: 64, vocabularySize: 40, ropeTheta: 1_000_000, rmsEpsilon: 1e-5,
            embeddingMultiplier: 2, residualMultiplier: 0.5, attentionMultiplier: 0.25, logitsScaling: 3,
            tiesWordEmbeddings: false)
        return NFKMLXGraniteSpeechNet(encoder: encoder, projector: projector, text: text, audioTokenId: 39)
    }

    func testHFTTransformerRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXHFTTransformerConfiguration(hidden: 32, feedForward: 32, layers: 1)
        try assertRoundTrips(NFKMLXHFTTransformer.makeNet(configuration),
                             into: NFKMLXHFTTransformer.makeNet(configuration)) { net, url in
            try NFKMLXHFTTransformer.loadWeights(into: net as! NFKMLXHFTTransformerNet, from: url)
        }
    }

    func testSANARoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = NFKMLXSANATransformerNet(.tiny), reloaded = NFKMLXSANATransformerNet(.tiny)
        try NFKMLXWeights.save(source, to: directory.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        try NFKMLXSANATransformerNet.loadWeights(into: reloaded, fromDirectory: directory)
        assertSameParameters(source, reloaded)
    }

    /// `net`'s parameters under their own names with every 4-D and 5-D one in PyTorch's channels-first layout.
    private func channelsFirst(_ net: Module) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { key, value in
            switch value.ndim {
            case 4: return (key, value.transposed(0, 3, 1, 2))
            case 5: return (key, value.transposed(0, 4, 1, 2, 3))
            default: return (key, value)
            }
        })
    }

    /// Saves one network from `make` as a component directory's weights, reads them into another through
    /// `load`, and asserts every parameter survives unchanged. `asReleased` repeats the read over the
    /// same network as a release stores it, for a loader whose only change is the 4-D and 5-D convolutions' layout.
    private func assertDirectoryRoundTrips<Net: Module>(_ make: () -> Net, asReleased: Bool = false,
                                                        file: StaticString = #filePath, line: UInt = #line,
                                                        load: (Net, URL) throws -> Void) throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = directory.appendingPathComponent("diffusion_pytorch_model.safetensors")
        let source = make(), reloaded = make()
        try NFKMLXWeights.save(source, to: weights)
        try load(reloaded, directory)
        assertSameParameters(source, reloaded, file: file, line: line)

        guard asReleased else { return }
        let stored = channelsFirst(source)
        XCTAssertTrue(stored.values.contains { $0.ndim >= 4 }, "a convolution to transpose", file: file, line: line)
        try MLX.save(arrays: stored, url: weights)
        let fromRelease = make()
        try load(fromRelease, directory)
        assertSameParameters(source, fromRelease, file: file, line: line)
    }

    func testSD3TransformerRoundTripsThroughBothOfItsLoaders() throws {
        try requireMLXRuntime()
        try assertDirectoryRoundTrips({ NFKMLXSD3TransformerNet(.tiny) }, asReleased: true) { net, directory in
            try NFKMLXSD3TransformerNet.loadWeights(into: net, from: directory)
        }
        try assertDirectoryRoundTrips({ NFKMLXSD3TransformerNet(.tiny) }, asReleased: true) { net, directory in
            try NFKMLXSD3TransformerNet.loadWeights(into: net, from: directory, precision: .float32, streamed: [])
        }
    }

    func testSD3ControlNetRoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        for configuration in [NFKMLXSD3ControlNetConfiguration.tiny, .tinySingle] {
            try assertDirectoryRoundTrips({ NFKMLXSD3ControlNetNet(configuration) }, asReleased: true) { net, directory in
                try NFKMLXSD3ControlNetNet.loadWeights(into: net, from: directory)
            }
        }
    }

    // Only the hint pyramid carries convolutions; the plain configuration has none to transpose.
    func testFluxControlNetRoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        try assertDirectoryRoundTrips({ NFKMLXFluxControlNetNet(.tinyHint) }, asReleased: true) { net, directory in
            try NFKMLXFluxControlNetNet.loadWeights(into: net, from: directory)
        }
    }

    func testLTX2VocoderRoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        try assertDirectoryRoundTrips({ NFKMLXLTX2VocoderNet(.tiny) }) { net, directory in
            try NFKMLXLTX2Vocoder.loadWeights(into: net, from: directory)
        }
    }

    // The rational resampler is renamed from the release's `upsampler`, the plain one is 2-D, and the
    // temporal one is 3-D.
    func testLTX2LatentUpsamplersRoundTripThroughTheirDirectoryLoader() throws {
        try requireMLXRuntime()
        let arrangements = [#""spatial_upsample": true, "use_rational_resampler": true, "rational_spatial_scale": 1.5"#,
                            #""spatial_upsample": true, "use_rational_resampler": false"#,
                            #""spatial_upsample": false, "temporal_upsample": true"#]
        for arrangement in arrangements {
            let directory = try temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let geometry = directory.appendingPathComponent("config.json")
            let shared = #""in_channels": 8, "mid_channels": 32, "num_blocks_per_stage": 1"#
            try Data("{\(shared), \(arrangement)}".utf8).write(to: geometry)
            let source = NFKMLXLTX2LatentUpsamplerNet(try NFKMLXLTX2LatentUpsamplers.configuration(fromHuggingFace: geometry))
            try NFKMLXWeights.save(source, to: directory.appendingPathComponent("diffusion_pytorch_model.safetensors"))
            assertSameParameters(source, try NFKMLXLTX2LatentUpsamplers.load(from: directory))
        }
    }

    func testWanAnimateImageEncoderRoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXWanAnimateImageEncoderConfiguration(
            hiddenSize: 16, layers: 1, heads: 2, intermediateSize: 32, imageSize: 16, patchSize: 4)
        try assertDirectoryRoundTrips({ NFKMLXWanAnimateImageEncoderNet(configuration) }, asReleased: true) { net, directory in
            try NFKMLXWanAnimateImageEncoderNet.loadWeights(into: net, fromDirectory: directory)
        }
    }

    // The release stores its causal convolutions without the temporal axis the module holds.
    func testWanTransformerRoundTripsThroughEachOfItsLoaders() throws {
        try requireMLXRuntime()
        try assertDirectoryRoundTrips({ NFKMLXWanTransformerNet(.tiny) }, asReleased: true) { net, directory in
            try NFKMLXWanRelease.loadTransformer(into: net, fromDirectory: directory, precision: .float32)
        }
        try assertDirectoryRoundTrips({ NFKMLXWanTransformerNet(.tiny) }, asReleased: true) { net, directory in
            try NFKMLXWanRelease.loadTransformer(into: net, fromDirectory: directory, converting: .float32)
        }
        try assertDirectoryRoundTrips({ NFKMLXWanTransformerNet(.tiny) }, asReleased: true) { net, directory in
            try NFKMLXWanOriginalRelease.loadTransformer(into: net, fromDirectory: directory)
        }
    }

    func testWanAutoencodersRoundTripThroughTheirDirectoryLoader() throws {
        try requireMLXRuntime()
        for configuration in [NFKMLXWanVAEConfiguration.tiny, .tiny21] {
            try assertDirectoryRoundTrips({ NFKMLXWanVideoVAENet(configuration) }, asReleased: true) { net, directory in
                try NFKMLXWanRelease.loadVAE(into: net, fromDirectory: directory)
            }
        }
    }

    // A packed load reads the blocks apart from the tensors outside them, so it is held to the packed load of
    // the same network as a release stores it.
    func testTheBlockwiseWanLoadReadsASavedNetworkHeldStreamedAndPacked() throws {
        try requireMLXRuntime()
        func load(_ directory: URL, streamed: Set<Int> = [], bits: Int? = nil) throws -> NFKMLXWanTransformerNet {
            let net = NFKMLXWanTransformerNet(.tiny)
            net.layerStream = try NFKMLXWanBlockedLoad.load(
                into: net, blocks: net.blocks, fromDirectory: directory, precision: .float32, streamed: streamed,
                bits: bits, groupSize: 32, rename: NFKMLXWanOriginalRelease.transformerModuleKey(forRelease:),
                adapt: NFKMLXWanOriginalRelease.adaptedTransformer)
            return net
        }
        let saved = try temporaryDirectory(), released = try temporaryDirectory()
        defer {
            try? FileManager.default.removeItem(at: saved)
            try? FileManager.default.removeItem(at: released)
        }
        let source = NFKMLXWanTransformerNet(.tiny)
        try NFKMLXWeights.save(source, to: saved.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        try MLX.save(arrays: channelsFirst(source),
                     url: released.appendingPathComponent("diffusion_pytorch_model.safetensors"))

        assertSameParameters(source, try load(saved))
        assertSameParameters(try load(released, bits: 8), try load(saved, bits: 8))
        let streamed = try load(saved, streamed: [1])
        XCTAssertNotNil(streamed.layerStream)
        XCTAssertEqual(streamed.patchEmbedding.weight.shape, source.patchEmbedding.weight.shape)
        XCTAssertTrue((streamed.patchEmbedding.weight .== source.patchEmbedding.weight).all().item(Bool.self))
    }

    func testWanAnimateTransformerRoundTripsThroughBothOfItsLoaders() throws {
        try requireMLXRuntime()
        try assertDirectoryRoundTrips({ NFKMLXWanAnimateNet(.tiny) }, asReleased: true) { net, directory in
            try NFKMLXWanAnimate.loadWeights(into: net, fromDirectory: directory)
        }
        try assertDirectoryRoundTrips({ NFKMLXWanAnimateNet(.tiny) }, asReleased: true) { net, directory in
            try NFKMLXWanAnimateRelease.loadTransformer(into: net, fromDirectory: directory, precision: .float32)
        }
    }

    func testWanDancerTransformerRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXWanDancerConfiguration(
            dim: 32, inChannels: 8, outChannels: 4, heads: 2, layers: 2, ffnDim: 48, textDim: 10, freqDim: 16,
            imageDim: 12, musicInjectLayers: [0], musicWidth: 16, musicHeads: 2, musicFeedForward: 32, musicLayers: 1,
            ropeEnd: 64)
        try assertDirectoryRoundTrips({ NFKMLXWanDancerNet(configuration) }, asReleased: true) { net, directory in
            try NFKMLXWanDancerNet.loadWeights(
                into: net, file: directory.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        }
    }

    func testWanS2VTransformerRoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXWanS2VConfiguration(
            base: .tiny, conditionChannels: 4, audioDim: 16, audioLayers: 3, audioTokens: 2, audioInjectLayers: [0])
        try assertDirectoryRoundTrips({ NFKMLXWanS2VNet(configuration) }) { net, directory in
            try NFKMLXWanS2VNet.loadWeights(into: net, fromDirectory: directory)
        }
    }

    func testSkyReelsV3AvatarTransformerRoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXSkyReelsV3AvatarConfiguration(
            dim: 32, inChannels: 8, outChannels: 4, heads: 2, layers: 1, ffnDim: 48, textDim: 10, freqDim: 16,
            imageDim: 12, audioBlocks: 2, audioChannels: 8, audioIntermediate: 16, audioOutput: 12, audioTokens: 2)
        try assertDirectoryRoundTrips({ NFKMLXSkyReelsV3AvatarNet(configuration) }, asReleased: true) { net, directory in
            try NFKMLXSkyReelsV3AvatarNet.loadWeights(into: net, fromDirectory: directory)
        }
    }

    func testDINOv2RoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXDinov2Configuration()
        configuration.width = 16
        configuration.depth = 1
        configuration.heads = 2
        configuration.patchSize = 4
        configuration.imageSize = 16
        try assertDirectoryRoundTrips({ NFKMLXDinov2Model(configuration) }, asReleased: true) { net, directory in
            try NFKMLXDinov2.loadWeights(into: net, from: directory, dtype: .float32)
        }
    }

    func testMIDI3DImageEncoderRoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXMIDI3DImageEncoderConfiguration(
            tower: NFKMLXWanAnimateImageEncoderConfiguration(hiddenSize: 16, layers: 1, heads: 2, intermediateSize: 32,
                                                             imageSize: 16, patchSize: 4),
            projectionWidth: 12)
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = directory.appendingPathComponent("model.safetensors")
        let source = NFKMLXMIDI3DImageEncoder(configuration)
        func load() throws -> NFKMLXMIDI3DImageEncoder {
            try .load(directory: directory, configuration: configuration, dtype: .float32)
        }
        try NFKMLXWeights.save(source, to: weights)
        assertSameParameters(source, try load())
        try MLX.save(arrays: channelsFirst(source), url: weights)
        assertSameParameters(source, try load())
    }

    func testQwenImageAutoencoderRoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        try assertDirectoryRoundTrips({ NFKMLXQwenImageVAE.makeNet(.qwenImage21Tiny) }) { net, directory in
            try NFKMLXQwenImageVAE.loadWeights(into: net, fromDirectory: directory)
        }
    }

    func testQwen4ExpRoundTripsThroughItsDirectoryLoader() throws {
        try requireMLXRuntime()
        try assertDirectoryRoundTrips({ NFKMLXQwen4Exp.makeNet(.tiny) }) { net, directory in
            try NFKMLXQwen4Exp.loadWeights(into: net, fromDirectory: directory)
        }
    }

    // The release interleaves the duration encoder's LSTMs and norms under one index, which the module
    // splits; renaming a saved file's `lstms.1` as a release key would file it under the norms. Two layers
    // give the module that key.
    func testKokoroRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXKokoroConfiguration()
        configuration.hiddenDim = 32
        configuration.styleDim = 16
        configuration.nToken = 8
        configuration.maxDur = 4
        configuration.nLayer = 2
        configuration.bertHidden = 32
        configuration.bertHeads = 2
        configuration.bertIntermediate = 32
        configuration.bertLayers = 1
        configuration.bertEmbedding = 8
        configuration.maxPositions = 16
        configuration.upsampleInitialChannel = 32
        try assertRoundTrips(NFKMLXKokoroNet(configuration), into: NFKMLXKokoroNet(configuration)) { net, url in
            try NFKMLXKokoro.loadWeights(into: net as! NFKMLXKokoroNet, from: url)
        }
    }

    func testKokoroReadsASavedNetworkBeforeTheRelease() throws {
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        XCTAssertEqual(NFKMLXKokoro.weightsURL(inDirectory: directory).lastPathComponent, "kokoro-v1_0.pth")
        try Data().write(to: directory.appendingPathComponent("kokoro-v1_0.safetensors"))
        XCTAssertEqual(NFKMLXKokoro.weightsURL(inDirectory: directory).lastPathComponent, "kokoro-v1_0.safetensors")
    }

    // A saved file holds each transposed convolution's kernel already flipped, so a second flip would
    // reverse it at an unchanged shape.
    func testMimiRoundTripsThroughItsOwnLoader() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXMimiConfiguration()
        configuration.hiddenSize = 32
        configuration.numFilters = 4
        configuration.numQuantizers = 2
        configuration.codebookSize = 8
        configuration.codebookDim = 8
        configuration.numHiddenLayers = 1
        configuration.numHeads = 2
        configuration.headDim = 16
        configuration.intermediateSize = 32
        try assertRoundTrips(NFKMLXMimiNet(configuration), into: NFKMLXMimiNet(configuration)) { net, url in
            try (net as! NFKMLXMimiNet).loadWeights(from: url)
        }
    }

    func testVoxtralLoadsASavedDirectoryAndARelease() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = directory.appendingPathComponent("model.safetensors")
        let source = voxtralNet()

        try NFKMLXWeights.save(source, to: weights)
        let reloaded = voxtralNet()
        try NFKMLXVoxtral.loadWeights(into: reloaded, fromDirectory: directory)
        assertSameParameters(source, reloaded)

        try MLX.save(arrays: releaseArrays(of: source), url: weights)
        let released = voxtralNet()
        try NFKMLXVoxtral.loadWeights(into: released, fromDirectory: directory)
        assertSameParameters(source, released)
    }

    // The release's adapter beside saved weights is already in them; a second fold would change them.
    func testGraniteSpeechFoldsItsAdapterIntoAReleaseAndNotIntoASavedNetwork() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = directory.appendingPathComponent("model.safetensors")
        let base = graniteSpeechNet()
        try MLX.save(arrays: releaseArrays(of: base), url: weights)
        let projection = "language_model.model.layers.0.self_attn.q_proj"
        try MLX.save(arrays: [projection + ".lora_A.weight": MLXArray.ones([2, 32]),
                              projection + ".lora_B.weight": MLXArray.ones([32, 2])],
                     url: directory.appendingPathComponent("adapter_model.safetensors"))
        try Data(#"{"r": 2, "lora_alpha": 4}"#.utf8).write(to: directory.appendingPathComponent("adapter_config.json"))

        let released = graniteSpeechNet()
        try NFKMLXGraniteSpeech.loadWeights(into: released, fromDirectory: directory)
        let folded = Dictionary(uniqueKeysWithValues: released.parameters().flattened())[projection + ".weight"]!
        let original = Dictionary(uniqueKeysWithValues: base.parameters().flattened())[projection + ".weight"]!
        XCTAssertEqual((folded - original).mean().item(Float.self), 4, accuracy: 1e-4)

        try NFKMLXWeights.save(released, to: weights)
        let reloaded = graniteSpeechNet()
        try NFKMLXGraniteSpeech.loadWeights(into: reloaded, fromDirectory: directory)
        assertSameParameters(released, reloaded)
    }

    func testShardsInDifferentLayoutsAreRefused() throws {
        try requireMLXRuntime()
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        try NFKMLXWeights.save(Linear(2, 2), to: directory.appendingPathComponent("a.safetensors"))
        try MLX.save(arrays: ["other": MLXArray.ones([2])], url: directory.appendingPathComponent("b.safetensors"))
        try Data(#"{"weight_map": {"weight": "a.safetensors", "other": "b.safetensors"}}"#.utf8)
            .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
        XCTAssertThrowsError(try NFKMLXReleaseWeights.needsConvTranspose(inDirectory: directory))
    }

    // MARK: NeMo releases

    func testCanaryLoadsTheDirectoryItSaves() throws {
        try requireMLXRuntime()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let release = root.appendingPathComponent("release"), saved = root.appendingPathComponent("saved")
        try FileManager.default.createDirectory(at: release, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: release.appendingPathComponent("tokenizer.json"))
        let source = NFKMLXCanaryNet(.tiny)
        source.frontEnd.load(window: source.frontEnd.window * 0.5)
        source.frontEnd.load(filterbank: source.frontEnd.filterbank * 2)

        XCTAssertThrowsError(try NFKMLXCanary.save(source, toDirectoryURL: release, release: release))
        try NFKMLXCanary.save(source, toDirectoryURL: saved, release: release)
        XCTAssertTrue(FileManager.default.fileExists(atPath: saved.appendingPathComponent("tokenizer.json").path))
        let reloaded = NFKMLXCanaryNet(.tiny)
        try NFKMLXCanary.loadWeights(into: reloaded, checkpoint: try NFKMLXCanary.releaseCheckpoint(inDirectory: saved))
        assertSameParameters(source, reloaded)
        XCTAssertTrue((reloaded.frontEnd.window .== source.frontEnd.window).all().item(Bool.self))
        XCTAssertTrue((reloaded.frontEnd.filterbank .== source.frontEnd.filterbank).all().item(Bool.self))
    }

    func testParakeetLoadsTheDirectoryItSaves() throws {
        try requireMLXRuntime()
        let root = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let release = root.appendingPathComponent("release"), saved = root.appendingPathComponent("saved")
        try FileManager.default.createDirectory(at: release, withIntermediateDirectories: true)
        let source = NFKMLXParakeetNet(.tiny)
        source.frontEnd.load(window: source.frontEnd.window * 0.5)

        XCTAssertThrowsError(try NFKMLXParakeet.save(source, toDirectoryURL: saved, release: release),
                             "a release without a piece table cannot decode")
        let table = Data("a\t0\nb\t-1\n".utf8)
        try table.write(to: release.appendingPathComponent("0123_tokenizer.vocab"))
        try NFKMLXParakeet.save(source, toDirectoryURL: saved, release: release)
        XCTAssertEqual(try Data(contentsOf: saved.appendingPathComponent("model_tokenizer.vocab")), table)
        let reloaded = NFKMLXParakeetNet(.tiny)
        try NFKMLXParakeet.loadWeights(into: reloaded, checkpoint: try NFKMLXParakeet.releaseCheckpoint(inDirectory: saved))
        assertSameParameters(source, reloaded)
        XCTAssertTrue((reloaded.frontEnd.window .== source.frontEnd.window).all().item(Bool.self))
    }
}
