//
//  MLXModelSnippetExamples.swift
//  InferKitMLXExamples
//
//  The per-model snippets from Docs/examples.md that load a released checkpoint or directory. Each
//  method runs the snippet's calls on a tiny random stand-in, so the documented API cannot drift
//  without a download. Constructing a model builds MLXNN layers (initializes MLX), so each method
//  skips without a Metal library for MLX (see Tools/mlx-metallib.sh).
//

import XCTest
import CoreGraphics
import InferKit
import MLX
import MLXRandom
@testable import InferKitMLX

final class MLXModelSnippetExamples: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "building a real model initializes MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // Docs/examples.md: RF-DETR detection. A nil weightsURL stands in for the released checkpoint.
    func testExampleRFDetrDetection() throws {
        try requireMLXRuntime()
        let detector = try NFKMLXRFDetr.backend(variant: .nano, weightsURL: nil, labels: ["person", "bicycle"])
        let result = try detector.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)]))
        XCTAssertNotNil(result.detections, "detections (possibly empty)")
        XCTAssertEqual(detector.backendIdentifier, "rf-detr-nano")

        let smooth = NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)],
                                         parameters: [NFKMLXDetectionParameterKey.antialiasedResize: true])
        XCTAssertEqual(smooth.parameter(forKey: NFKMLXDetectionParameterKey.antialiasedResize) as? Bool, true)
        XCTAssertTrue(detector.supportedParameterKeys?.contains(NFKMLXDetectionParameterKey.antialiasedResize) == true)
    }

    // Docs/examples.md: thresholds and lengths a request sets. A random RF-DETR stands in for the release;
    // nothing passes a threshold above 1.
    func testExampleRequestThresholds() throws {
        try requireMLXRuntime()
        let detector = try NFKMLXRFDetr.backend(variant: .nano, weightsURL: nil, labels: nil)
        let confident = NFKInferenceRequest(inputs: [NFKInputImage: Self.solid(64)],
                                            parameters: [NFKMLXDetectionParameterKey.confidenceThreshold: 1.01])
        XCTAssertEqual(try detector.runInference(for: confident).detections?.count, 0)
        XCTAssertTrue(detector.supportedParameterKeys?.contains(NFKMLXDetectionParameterKey.confidenceThreshold) == true)
        let speech = NFKInferenceRequest(inputs: [NFKInputPrompt: "unused"],
                                         parameters: [NFKMLXVoiceActivityParameterKey.speechThreshold: 0.7])
        XCTAssertEqual(speech.parameter(forKey: NFKMLXVoiceActivityParameterKey.speechThreshold) as? Double, 0.7)
        let spans = NFKInferenceRequest(inputs: [NFKInputPrompt: "unused"],
                                        parameters: [NFKMLXVoiceActivityParameterKey.exitThreshold: 0.3,
                                                     NFKMLXVoiceActivityParameterKey.minimumSpeechSeconds: 0.5,
                                                     NFKMLXVoiceActivityParameterKey.minimumSilenceSeconds: 0.3,
                                                     NFKMLXVoiceActivityParameterKey.speechPadSeconds: 0.1])
        XCTAssertEqual(spans.parameter(forKey: NFKMLXVoiceActivityParameterKey.minimumSilenceSeconds) as? Double, 0.3)
        let vad = try NFKMLXSileroVAD.backend(weightsURL: nil)
        XCTAssertTrue(vad.supportedParameterKeys?.contains(NFKMLXVoiceActivityParameterKey.speechPadSeconds) == true)
        let separated = NFKInferenceRequest(inputs: [NFKInputPrompt: "unused"], parameters: [NFKMLXDemucsParameterKey.shifts: 2])
        XCTAssertEqual(separated.parameter(forKey: NFKMLXDemucsParameterKey.shifts) as? Int, 2)
        let allInOne = try XCTUnwrap(NFKModelCatalog.shared.descriptor(withIdentifier: NFKMLXAllInOne.modelName))
        XCTAssertEqual(allInOne.option(withKey: NFKMLXDemucsParameterKey.shifts)?.defaultValue as? Int, 0)
    }

    // Docs/examples.md: IP-Adapter image prompts. A tiny random Stable Diffusion model and an adapter
    // file written in the released layout stand in for the SD 1.5 release and ip-adapter_sd15.
    func testExampleIPAdapterImagePrompt() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(14)
        let adapterURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("ip-adapter-example-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: adapterURL) }

        let model = NFKMLXSDTextToImageModel(configuration: .tiny)
        let attentions = model.pipeline.unet.crossAttentions
        let width = try XCTUnwrap(attentions.first).contextDimensions
        var arrays: [String: MLXArray] = [
            "image_proj.proj.weight": MLXRandom.normal([4 * width, 1024]) * 0.02,
            "image_proj.proj.bias": MLXArray.zeros([4 * width]),
            "image_proj.norm.weight": MLXArray.ones([width]),
            "image_proj.norm.bias": MLXArray.zeros([width]),
        ]
        for (index, attention) in attentions.enumerated() {
            let shape = [attention.dimensions, attention.contextDimensions]
            arrays["ip_adapter.\(index).to_k_ip.weight"] = MLXRandom.normal(shape) * 0.02
            arrays["ip_adapter.\(index).to_v_ip.weight"] = MLXRandom.normal(shape) * 0.02
        }
        try MLX.save(arrays: arrays, url: adapterURL)
        try model.attachImageAdapter(url: adapterURL, scale: 0.7)

        let referenceEmbedding = (0 ..< 1024).map { NSNumber(value: Float(sin(Double($0) * 0.01))) }
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "a watercolor lighthouse at dawn",
                     NFKMLXInputImageEmbedding: referenceEmbedding],
            parameters: [NFKParameterSteps: 2, NFKParameterSeed: 42])
        XCTAssertNotNil(try model.makeBackend().runInference(for: request).output(forKey: NFKOutputImage))
    }

    // Docs/examples.md: SD3 ControlNet. A tiny random MMDiT, ControlNet, and autoencoder stand in for
    // the released stages, and random embeddings for what NFKMLXSD3Generator.promptEmbeddings(for:)
    // returns from a release's text stage (NFKMLXSD3GeneratorTests holds those to the reference).
    func testExampleSD3ControlNet() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(15)
        var autoencoder = NFKMLXSDVAEConfiguration()
        autoencoder.latentChannels = 4
        autoencoder.blockChannels = [8, 16]
        autoencoder.layersPerBlock = 1
        autoencoder.normalizationGroups = 4
        autoencoder.scaleFactor = 1.5305
        autoencoder.shiftFactor = 0.0609
        let controlnet = NFKMLXSD3ControlNetNet(.tiny)
        let pipeline = NFKMLXSD3ControlNetPipeline(transformer: NFKMLXSD3TransformerNet(.tiny), controlnet: controlnet,
                                                   vae: NFKMLXSDAutoencoder(configuration: autoencoder))
        let image = try pipeline.generate(promptEmbeds: MLXRandom.normal([7, 24]), pooled: MLXRandom.normal([20]),
                                          negativeEmbeds: MLXRandom.normal([7, 24]), negativePooled: MLXRandom.normal([20]),
                                          controlImage: MLXRandom.uniform(low: -1, high: 1, [1, 8, 8, 3]),
                                          controlnetScale: 0.7, latentHeight: 4, latentWidth: 4, steps: 2)
        eval(image)
        XCTAssertEqual(image.shape, [1, 8, 8, 3])
    }

    // Docs/examples.md: FLUX.1 ControlNet. A tiny random transformer, ControlNet, and autoencoder stand in
    // for the released stages, and random embeddings for the text encoder's.
    func testExampleFluxControlNet() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(16)
        var autoencoder = NFKMLXSDVAEConfiguration()
        autoencoder.latentChannels = 2
        autoencoder.blockChannels = [8, 16]
        autoencoder.layersPerBlock = 1
        autoencoder.normalizationGroups = 4
        autoencoder.useQuantConv = false
        autoencoder.scaleFactor = 0.3611
        autoencoder.shiftFactor = 0.1159
        let controlnet = NFKMLXFluxControlNetNet(.tiny)
        let pipeline = NFKMLXFluxControlNetPipeline(transformer: NFKMLXFluxTransformerNet(.tiny), controlnet: controlnet,
                                                    vae: NFKMLXSDAutoencoder(configuration: autoencoder))
        let image = try pipeline.generate(promptEmbeds: MLXRandom.normal([5, 24]), pooled: MLXRandom.normal([10]),
                                          controlImage: MLXRandom.uniform(low: -1, high: 1, [1, 8, 8, 3]),
                                          controlnetScale: 0.7, latentHeight: 4, latentWidth: 4, steps: 2)
        eval(image)
        XCTAssertEqual(image.shape, [1, 8, 8, 3])
    }

    // Docs/examples.md: LTX-2 audio and video, the pieces. Tiny random stages stand in for the release, which
    // NFKMLXLTX2Generator.generator(directoryURL:residency:) assembles.
    func testExampleLTX2Pipeline() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(17)
        var transformerConfiguration = NFKMLXLTX2Configuration.tiny
        transformerConfiguration.audioInChannels = 8
        transformerConfiguration.audioOutChannels = 8
        var vocoderConfiguration = NFKMLXLTX2VocoderConfiguration.tiny
        vocoderConfiguration.vocoder.inChannels = 32
        let transformer = NFKMLXLTX2TransformerNet(transformerConfiguration)
        let videoDecoder = NFKMLXLTX2VideoDecoderNet(.tiny), audioDecoder = NFKMLXLTX2AudioDecoderNet(.tiny)
        let vocoder = NFKMLXLTX2VocoderNet(vocoderConfiguration)
        let videoStatistics = (mean: MLXArray.zeros([8]), std: MLXArray.ones([8]))
        let audioStatistics = (mean: MLXArray.zeros([8]), std: MLXArray.ones([8]))
        let videoNoise = MLXRandom.normal([1, 12, 8]), audioNoise = MLXRandom.normal([1, 9, 8])
        let videoText = MLXRandom.normal([2, 8, 32]), audioText = MLXRandom.normal([2, 8, 16])

        let pipeline = NFKMLXLTX2Pipeline(
            transformer: transformer, videoDecoder: videoDecoder, videoStatistics: videoStatistics,
            audioDecoder: audioDecoder, audioStatistics: audioStatistics, vocoder: vocoder)
        let (videoLatents, audioLatents) = try pipeline.denoise(
            video: videoNoise, audio: audioNoise, text: videoText, audioText: audioText,
            frames: 2, height: 2, width: 3, audioFrames: 9, frameRate: 24, steps: 2, perturbedBlocks: [1])
        let clip = pipeline.decodeVideo(videoLatents, frames: 2, height: 2, width: 3)
        let waveform = pipeline.decodeAudio(audioLatents)
        XCTAssertEqual(clip.shape, [1, 9, 64, 96, 3], "eight frames per latent frame after the first")
        XCTAssertEqual(waveform.shape, [1, 990, 2], "a stereo soundtrack")

        var draws = 0
        let unguided = NFKMLXLTX2Guidance(textScale: 1, spatioTemporalScale: 0, modalityScale: 1, rescale: 0.7)
        let renoise = NFKMLXLTX2AncestralSampling(eta: 1) { shape in draws += 1; return MLXRandom.normal(shape) }
        let (ancestralVideo, ancestralAudio) = try pipeline.denoise(
            video: videoNoise, audio: audioNoise, text: videoText[1 ..< 2], audioText: audioText[1 ..< 2],
            frames: 2, height: 2, width: 3, audioFrames: 9, frameRate: 24, steps: 2,
            videoGuidance: unguided, audioGuidance: unguided, perturbedBlocks: [],
            sigmas: [1.0, 0.5], ancestral: renoise)
        XCTAssertEqual(ancestralVideo.shape, videoLatents.shape)
        XCTAssertEqual(ancestralAudio.shape, audioLatents.shape)
        XCTAssertEqual(draws, 2, "a video and an audio draw per step before the last")
    }

    // Docs/examples.md: LTX-2.5's DFR recipe. The generator's switches and loaders are reachable; the canvas, the
    // round's seam tiles, and the ancestral sampler run here on their own.
    func testExampleLTX25DFR() throws {
        try requireMLXRuntime()
        for selector in ["setRendersWithDFR:", "setDfrTemporalRounds:", "setDfrEpilogue:", "setFirstFrameImage:",
                         "loadDetailingLoRAFromRepo:revision:cacheDirectoryURL:error:", "loadDetailingLoRAAtURL:error:"] {
            XCTAssertTrue(NFKMLXLTX2Generator.instancesRespond(to: NSSelectorFromString(selector)), selector)
        }
        let canvas = try NFKMLXLTX2DFRLayout.canvas(frames: 121)
        XCTAssertEqual(canvas.positions, [24, 48, 72, 96, 120])
        let tiles = try NFKMLXLTX2DFRLayout.temporalTiles(seamPositions: canvas.positions.map { 2 * $0 }, frames: 241,
                                                          tiles: 2)
        XCTAssertEqual(tiles.count, 2)
        let sampler = NFKMLXLTX2AncestralScheduler(sigmas: NFKMLXLTX2DFR.temporalSigmas)
        XCTAssertEqual(sampler.steps, 4)
        let stepped = sampler.step(velocity: MLXArray.zeros([1, 4, 8]), sample: MLXArray.ones([1, 4, 8]), index: 0) {
            MLXArray.zeros($0)
        }
        XCTAssertEqual(stepped.shape, [1, 4, 8])
    }

    // Docs/examples.md: LTX-2.5's decode-side paths and the keyframe decode. The switches are the generator's;
    // tiny random pieces stand in for the release's diffusion_decoder/ and latent_upsampler/, which the loaders
    // read.
    func testExampleLTX25DecodePaths() throws {
        try requireMLXRuntime()
        XCTAssertTrue(NFKMLXLTX2Generator.instancesRespond(to: NSSelectorFromString("setRefinesUpsampled:")))
        XCTAssertTrue(NFKMLXLTX2Generator.instancesRespond(to: NSSelectorFromString("setDecodesWithDiffusionDecoder:")))
        XCTAssertTrue(NFKMLXLTX2Generator.instancesRespond(to: NSSelectorFromString("setUpsamplesTemporally:")))
        XCTAssertTrue(NFKMLXLTX2Generator.instancesRespond(to: NSSelectorFromString("outputFrameRate")))
        XCTAssertTrue(NFKMLXLTX2Generator.instancesRespond(to: NSSelectorFromString("setSampler:")))
        XCTAssertEqual(NFKMLXLTX2Sampler.allCases, [.euler, .eulerAncestral])
        NFKMLXRandom.seed(19)
        let decoder = NFKMLXLTX2DiffusionDecoder(
            decoder: NFKMLXLTX2DiffusionDecoderNet(.tiny), statistics: (MLXArray.zeros([8]), MLXArray.ones([8])))
        let upsampler = NFKMLXLTX2LatentUpsamplerNet(
            NFKMLXLTX2LatentUpsamplerConfiguration(inChannels: 8, midChannels: 32, blocksPerStage: 1))
        let latent = MLXRandom.normal([1, 2, 2, 3, 8])
        let doubled = NFKMLXLTX2Pipeline.upsampled(latent, by: upsampler)
        XCTAssertEqual(doubled.shape, [1, 2, 4, 6, 8])
        let decoded = decoder.decodeLatent(doubled) { shape in MLXRandom.normal(shape) }
        XCTAssertEqual(decoded.shape, [1, 9, 128, 192, 3])

        var tagged = NFKMLXLTX2DiffusionDecoderConfiguration.tiny
        tagged.keyframeTypeEmbedding = true
        let keyframeDecoder = NFKMLXLTX2DiffusionDecoder(
            decoder: NFKMLXLTX2DiffusionDecoderNet(tagged), statistics: (MLXArray.zeros([8]), MLXArray.ones([8])))
        let planes = MLXRandom.normal([1, 2, 4, 6, 8])
        let anchors = NFKMLXLTX2DecodeKeyframes(latents: planes, frameIndices: [0, 8])
        let anchored = try keyframeDecoder.decodeLatent(doubled, keyframes: anchors) { shape in MLXRandom.normal(shape) }
        XCTAssertEqual(anchored.shape, [1, 9, 128, 192, 3])
    }

    // Docs/examples.md: Wan 2.2 T2V-A14B and I2V-A14B. The generator needs a release directory; the
    // test-dev releases measure the two experts end to end (NFKMLXWanExpertsTests).
    func testExampleWan22Experts() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXWanVideoGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-wan-a14b"), residency: .automatic, precision: .checkpoint,
            quantizationBits: 4))
        for selector in ["framesForPrompt:image:lastImage:negativePrompt:frames:width:height:seed:error:",
                         "addAdapterAtURL:scale:expert:error:", "setLowNoiseGuidance:", "hasExperts", "isImageToVideo"] {
            XCTAssertTrue(NFKMLXWanVideoGenerator.instancesRespond(to: NSSelectorFromString(selector)), selector)
        }
        XCTAssertEqual(NFKMLXWanVideoGenerator.imageToVideoExpertsRepo, "Wan-AI/Wan2.2-I2V-A14B-Diffusers")
        XCTAssertEqual(NFKMLXWanExpert.lowNoise.rawValue, 1)
    }

    // Docs/examples.md: Wan 2.2 Fun. The generator needs a release directory; the conditions and the camera
    // trajectory build without one.
    // Docs/examples.md: Wan 2.2 VACE-Fun. The generator needs a release directory; the conditions and the recipe
    // build without one.
    func testExampleWanVACEFun() throws {
        try requireMLXRuntime()
        XCTAssertEqual(NFKMLXWanFunVariant.vaceA14B.releaseRepo, "alibaba-pai/Wan2.2-VACE-Fun-A14B")
        XCTAssertEqual(NFKMLXWanFunVariant.vaceA14B.modelName, "wan2.2-vace-fun-a14b")
        XCTAssertTrue(NFKMLXWanFunVariant.vaceA14B.isVACE && NFKMLXWanFunVariant.vaceA14B.hasExperts)
        let conditions = NFKMLXWanVACEConditions(controlVideo: MLXRandom.uniform(low: 0, high: 1, [9, 32, 32, 3]),
                                                 subjectImages: [MLXRandom.uniform(low: 0, high: 1, [32, 32, 3])])
        XCTAssertEqual(conditions.subjectImages.count, 1)
        XCTAssertEqual(NFKMLXWanFunGenerator.referencePreset(variant: .vaceA14B, expert: .highNoise).targets,
                       .vaceAttentionAndFeedForward)
    }

    // Docs/examples.md: Wan 2.2 S2V. The generator needs a release directory; the clip size and the prompt cleanup
    // compute without one.
    func testExampleWanS2V() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXWanS2VGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-wan-s2v"), residency: .automatic))
        XCTAssertTrue(NFKMLXWanS2VGenerator.instancesRespond(to: NSSelectorFromString(
            "framesForPrompt:negativePrompt:referenceImage:audio:poseFrames:startsFromReference:segments:seed:error:")))
        XCTAssertTrue(NFKMLXWanS2VGenerator.instancesRespond(to: NSSelectorFromString("addAdapterAtURL:scale:error:")))
        let size = NFKMLXWanS2VGenerator.clipSize(imageWidth: 1920, imageHeight: 1080, maximumArea: 1280 * 720)
        XCTAssertEqual(size.width, 1280)
        XCTAssertEqual(size.height, 704)
        XCTAssertEqual(NFKMLXWanS2VGenerator.releaseRepo, "Wan-AI/Wan2.2-S2V-14B")
    }

    func testExampleWanDancer() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXWanDancerGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-wan-dancer"), residency: .automatic))
        XCTAssertTrue(NFKMLXWanDancerGenerator.instancesRespond(to: NSSelectorFromString(
            "framesForPrompt:localPrompt:negativePrompt:referenceImage:music:sampleRate:seed:error:")))
        XCTAssertTrue(NFKMLXWanDancerGenerator.instancesRespond(to: NSSelectorFromString("addAdapterAtURL:scale:global:error:")))
        let music = (0 ..< 15360).map { Float(sin(Double($0) * 0.03)) * 0.4 }
        let features = NFKMLXWanDancerMusic.features(samples: music, sampleRate: NFKMLXWanDancerMusic.sampleRate)
        XCTAssertEqual(features.shape, [31, NFKMLXWanDancerMusic.featureCount], "30 frames a second of music")
        XCTAssertEqual(NFKMLXWanDancerGenerator.framesPerClip, 149)
        XCTAssertEqual(NFKMLXWanDancerGenerator.releaseRepo, "Wan-AI/Wan-Dancer-14B")
    }

    func testExampleSkyReelsV2() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXSkyReelsV2Generator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-skyreels-v2"), residency: .automatic))
        XCTAssertThrowsError(try NFKMLXSkyReelsV2Generator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-skyreels-v2"), variant: .resolution720P, residency: .automatic))
        XCTAssertEqual(NFKMLXSkyReelsV2Variant.resolution720P.width, 1280)
        XCTAssertEqual(NFKMLXSkyReelsV2Variant.resolution720P.frameCount, 121)
        XCTAssertEqual(NFKMLXSkyReelsV2Generator.variant(forModelName: "skyreels-v2-df-14b-720p"), .resolution720P)
        XCTAssertTrue(NFKMLXSkyReelsV2Generator.instancesRespond(to: NSSelectorFromString(
            "framesForPrompt:extendingFrames:negativePrompt:frames:width:height:seed:error:")))
        XCTAssertTrue(NFKMLXSkyReelsV2Generator.instancesRespond(to: NSSelectorFromString("addAdapterAtURL:scale:error:")))
        XCTAssertEqual(NFKMLXSkyReelsV2Generator.releaseRepo, "Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers")
        XCTAssertEqual(NFKMLXSkyReelsV2Generator.modelName, "skyreels-v2-df")
    }

    func testExampleSelfForcing() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXSelfForcingGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-self-forcing"), residency: .automatic))
        XCTAssertEqual(NFKMLXSelfForcingGenerator.maximumLatentFrames(width: 832, height: 480), 21)
        XCTAssertEqual(NFKMLXSelfForcingGenerator.releaseRepo, "gdhe17/Self-Forcing")
        XCTAssertEqual(NFKMLXSelfForcingGenerator.modelName, "self-forcing-dmd")
        let configuration = NFKMLXSelfForcingDistillation()
        XCTAssertEqual(configuration.denoisingSteps, [1000, 750, 500, 250])
        XCTAssertEqual(configuration.criticUpdatesPerGeneratorUpdate, 5)
    }

    func testExampleSkyReelsV3Reference() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXSkyReelsV3ReferenceGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-skyreels-v3"), residency: .automatic))
        XCTAssertEqual(NFKMLXSkyReelsV3ReferenceGenerator.releaseRepo, "Skywork/SkyReels-V3-R2V-14B")
        XCTAssertEqual(NFKMLXSkyReelsV3ReferenceGenerator.maximumReferences, 4)
        let size = try NFKMLXSkyReelsV3ReferenceGenerator.size(width: 1920, height: 1080, resolution: "720P")
        XCTAssertEqual(size.height % 16, 0)
        XCTAssertTrue(NFKMLXSkyReelsV3ReferenceGenerator.instancesRespond(to: NSSelectorFromString(
            "framesForPrompt:references:negativePrompt:seconds:seed:error:")))
    }

    func testExampleSkyReelsV3Extension() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXSkyReelsV3ExtensionGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-skyreels-v3-v2v"), residency: .automatic))
        XCTAssertEqual(NFKMLXSkyReelsV3ExtensionGenerator.releaseRepo, "Skywork/SkyReels-V3-V2V-14B")
        XCTAssertEqual(NFKMLXSkyReelsV3ExtensionGenerator.conditionFrames, 25)
        XCTAssertEqual(NFKMLXSkyReelsV3ExtensionMode.allCases.count, 2)
        XCTAssertTrue(NFKMLXSkyReelsV3ExtensionGenerator.instancesRespond(to: NSSelectorFromString(
            "framesForPrompt:extendingFrames:mode:seconds:negativePrompt:seed:error:")))
    }

    func testExampleSkyReelsV3Avatar() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXSkyReelsV3AvatarGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-skyreels-v3-a2v"), residency: .automatic))
        XCTAssertEqual(NFKMLXSkyReelsV3AvatarGenerator.releaseRepo, "Skywork/SkyReels-V3-A2V-19B")
        XCTAssertTrue(NFKMLXSkyReelsV3AvatarGenerator.instancesRespond(to: NSSelectorFromString(
            "framesForPrompt:image:speech:negativePrompt:seed:error:")))
    }

    func testExampleKreaRealtime() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXKreaRealtimeGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-krea-realtime"), residency: .automatic))
        XCTAssertEqual(NFKMLXKreaRealtimeGenerator.releaseRepo, "krea/krea-realtime-video")
        XCTAssertEqual(NFKMLXKreaRealtimeGenerator.baseRepo, "Wan-AI/Wan2.1-T2V-14B-Diffusers")
        XCTAssertEqual(NFKMLXKreaRealtimeGenerator.modelName, "krea-realtime-14b")
        XCTAssertTrue(NFKMLXKreaRealtimeGenerator.instancesRespond(to: NSSelectorFromString("sessionWithWidth:height:seed:error:")))
        XCTAssertTrue(NFKMLXKreaRealtimeSession.instancesRespond(to: NSSelectorFromString(
            "framesForNextBlockWithPrompt:inputFrames:error:")))
        let preset = NFKMLXKreaRealtimeGenerator.diffSynthPreset
        XCTAssertEqual(preset.rank, 32)
        XCTAssertEqual(preset.learningRate, 1e-4)
    }

    func testExampleWanFun() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXWanFunGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-wan-fun"), residency: .automatic))
        XCTAssertTrue(NFKMLXWanFunGenerator.instancesRespond(to: NSSelectorFromString(
            "framesForPrompt:negativePrompt:controlFrames:startImage:endImage:referenceImage:cameraTrajectory:frames:width:height:seed:error:")))
        XCTAssertTrue(NFKMLXWanFunGenerator.instancesRespond(to: NSSelectorFromString("addAdapterAtURL:scale:expert:error:")))
        let start = NFKMLXWanFunConditions.startImage(MLXRandom.uniform(low: 0, high: 1, [32, 32, 3]),
                                                      endImage: MLXRandom.uniform(low: 0, high: 1, [32, 32, 3]), frames: 9)
        XCTAssertEqual(start.video.shape, [9, 32, 32, 3])
        XCTAssertEqual(start.mask[0].max().item(Float.self), 0, "the start image is kept")
        let poses = try NFKMLXWanCameraTrajectory(poseFileContents: """
            source
            0 0.53 0.95 0.5 0.5 0 0 1 0 0 0 0 1 0 0 0 0 1 0
            1 0.53 0.95 0.5 0.5 0 0 1 0 0 0 0 1 0 0 0 0 1 -0.04
            """)
        XCTAssertEqual(try poses.plucker(width: 16, height: 16).shape, [6, 2, 16, 16])
        XCTAssertEqual(NFKMLXWanFunVariant.cameraA14B.releaseRepo, "alibaba-pai/Wan2.2-Fun-A14B-Control-Camera")
    }

    // Docs/examples.md: Wan 2.2 Animate. The generator needs the release directory; the tiny
    // configuration stands in for the 14B transformer, whose release
    // NFKMLXWanAnimate.loadWeights(into:fromDirectory:precision:) reads (NFKMLXWanAnimateTests).
    func testExampleWanAnimate() throws {
        try requireMLXRuntime()
        XCTAssertThrowsError(try NFKMLXWanAnimateGenerator.generator(
            directoryURL: URL(fileURLWithPath: "/nonexistent-wan-animate"), residency: .automatic))
        XCTAssertTrue(NFKMLXWanAnimateGenerator.instancesRespond(to: NSSelectorFromString(
            "framesForReferenceImage:drivingFrames:drivingFramesPerSecond:prompt:negativePrompt:seed:error:")))
        XCTAssertTrue(NFKMLXWanAnimateGenerator.instancesRespond(to: NSSelectorFromString("inferenceBackend")))
        // Docs/examples.md: released Wan LoRAs merge through either generator.
        for generator in [NFKMLXWanVideoGenerator.self, NFKMLXWanAnimateGenerator.self] as [NSObject.Type] {
            XCTAssertTrue(generator.instancesRespond(to: NSSelectorFromString("addAdapterAtURL:scale:error:")))
            XCTAssertTrue(generator.instancesRespond(to: NSSelectorFromString("removeAdapters")))
        }
        NFKMLXRandom.seed(18)
        let animate = NFKMLXWanAnimate.makeNet(.tiny)
        let cache = NFKMLXWanAnimate.makeCache(layerCount: 2)
        let textStates = MLXRandom.normal([7, 10])
        let clipFeatures = MLXRandom.normal([5, 1280])
        _ = try animate.extractReference(latent: MLXRandom.normal([4, 2, 8, 8]),
                                         condition: MLXRandom.normal([4, 2, 8, 8]),
                                         text: textStates, imageEmbeddings: clipFeatures, into: cache)
        let velocity = try animate.generate(latent: MLXRandom.normal([4, 3, 8, 8]),
                                            condition: MLXRandom.normal([4, 3, 8, 8]), text: textStates,
                                            imageEmbeddings: clipFeatures, timestep: MLXArray([Float(0.35)]),
                                            cache: cache, referenceGrid: (2, 4, 4), videoFrames: 2, videoArea: 16)
        eval(velocity)
        XCTAssertEqual(velocity.shape, [4, 3, 8, 8], "the chunk's latent shape")
    }

    // Docs/examples.md: Kokoro. The factories need the release; here the released geometry at random
    // weights runs through the same phoneme-in, WAV-out speech backend.
    func testExampleKokoroSpeech() throws {
        try requireMLXRuntime()
        XCTAssertTrue(NFKMLXKokoro.responds(to: NSSelectorFromString("kokoroBackendWithRepo:revision:cacheDirectoryURL:voiceName:error:")))
        XCTAssertThrowsError(try NFKMLXKokoro.backend(directoryURL: URL(fileURLWithPath: "/nonexistent-kokoro"),
                                                      voiceName: "af_heart"))
        XCTAssertTrue(NFKMLXKokoro.releaseVoiceNames.contains("bm_george"), "a request may name any released voice")
        let british = NFKInferenceRequest(inputs: [NFKInputPrompt: "həlˈoʊ wˈɜːld"],
                                          parameters: [NFKParameterVoice: "bm_george"])
        XCTAssertEqual(british.parameter(forKey: NFKParameterVoice) as? String, "bm_george")
        NFKMLXRandom.seed(19)
        var vocabulary = [String: Int]()
        for scalar in "həlˈoʊ".unicodeScalars { vocabulary[String(scalar)] = Int(scalar.value) % 170 + 1 }
        let speaker = KokoroSpeaker(net: NFKMLXKokoroNet(.v1), voice: MLXArray.zeros([512, 1, 256]) + 0.01,
                                    vocabulary: vocabulary)
        let kokoro = NFKMLXSpeechBackend(identifier: "kokoro",
                                         configuration: NFKMLXSpeechConfiguration(sampleRate: 24000)) { phonemes, _ in
            speaker.net.synthesize(phonemes: phonemes, voice: speaker.voice, vocab: speaker.vocabulary)
        }
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "həlˈoʊ"])
        XCTAssertNotNil(try kokoro.runInference(for: request).output(forKey: NFKOutputAudio) as? NFKAudioAsset)
    }

    // Docs/examples.md: Chatterbox voice cloning. The factories need the 3.2 GB release; the gallery's
    // testAudioModels runs the voice encoder, the speech tokenizer, and T3 at tiny geometries.
    func testExampleChatterboxSpeech() throws {
        XCTAssertTrue(NFKMLXChatterbox.responds(to: NSSelectorFromString(
            "chatterboxBackendWithRepo:revision:cacheDirectoryURL:voiceURL:error:")))
        XCTAssertThrowsError(try NFKMLXChatterbox.backend(directoryURL: URL(fileURLWithPath: "/nonexistent-chatterbox"),
                                                          voiceURL: nil))
        let clip = NFKAudioAsset(fileURL: URL(fileURLWithPath: "/path/to/voice.wav"))
        let cloned = NFKInferenceRequest(inputs: [NFKInputPrompt: "Hello there.", NFKInputVoiceReference: clip])
        XCTAssertTrue(cloned.input(forKey: NFKInputVoiceReference) is NFKAudioAsset)
    }

    /// Holds the network, voicepack, and vocabulary for capture in the speech backend's `@Sendable`
    /// closure, as the release factory does.
    private final class KokoroSpeaker: @unchecked Sendable {
        let net: NFKMLXKokoroNet
        let voice: MLXArray
        let vocabulary: [String: Int]
        init(net: NFKMLXKokoroNet, voice: MLXArray, vocabulary: [String: Int]) {
            self.net = net
            self.voice = voice
            self.vocabulary = vocabulary
        }
    }

    private static func solid(_ side: Int, value: UInt8 = 128) -> CGImage {
        let pixels = [UInt8](repeating: value, count: side * side * 4)
        let provider = CGDataProvider(data: Data(pixels) as CFData)!
        return CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: side * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    // Docs/examples.md: Text → text, the Qwen3.5 hybrid and Qwen4-Exp. A tiny release directory (its
    // config.json, weights under the release's names, tokenizer, and chat template) stands in for a
    // downloaded one, so the public factory runs end to end.
    func testExampleQwenHybridTextBackend() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(21)
        let releaseDirectory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: releaseDirectory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: releaseDirectory) }
        let decoder: [String: Any] = [
            "model_type": "qwen3_5_text", "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
            "vocab_size": 12, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rope_parameters": ["rope_theta": 10_000, "partial_rotary_factor": 0.25],
            "linear_num_key_heads": 2, "linear_key_head_dim": 8, "linear_num_value_heads": 4,
            "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4, "full_attention_interval": 4,
            "tie_word_embeddings": false,
        ]
        try JSONSerialization.data(withJSONObject: ["model_type": "qwen3_5", "text_config": decoder])
            .write(to: releaseDirectory.appendingPathComponent("config.json"))
        let trained = NFKMLXHybridLanguage.makeNet(try NFKMLXHybridLanguage.configuration(
            fromHuggingFace: releaseDirectory.appendingPathComponent("config.json")))
        let released = Dictionary(uniqueKeysWithValues: trained.parameters().flattened().map { key, value in
            (NFKMLXHybridLanguage.referenceKey(for: key),
             key.hasSuffix("conv1d.weight") && value.ndim == 3 ? value.transposed(0, 2, 1) : value)
        })
        try save(arrays: released, url: releaseDirectory.appendingPathComponent("model.safetensors"))
        let vocabulary: [String: Int] = ["h": 0, "e": 1, "l": 2, "o": 3, "he": 4, "ll": 5, "hello": 6,
                                         "Ġ": 7, "Ċ": 8, "<eos>": 9]
        try JSONSerialization.data(withJSONObject: vocabulary)
            .write(to: releaseDirectory.appendingPathComponent("vocab.json"))
        try "#version: 0.2\nh e\nl l\nhe ll\nhell o\n".write(
            to: releaseDirectory.appendingPathComponent("merges.txt"), atomically: true, encoding: .utf8)
        // A release with no tokenizer.json names its tokenizer class, which fixes the pre-tokenization.
        try JSONSerialization.data(withJSONObject: [
            "tokenizer_class": "Qwen2Tokenizer", "eos_token": "<|im_end|>",
            "added_tokens_decoder": ["10": ["content": "<|im_start|>"], "11": ["content": "<|im_end|>"]],
        ]).write(to: releaseDirectory.appendingPathComponent("tokenizer_config.json"))
        try ("{% for m in messages %}<|im_start|>{{ m.content }}<|im_end|>{% endfor %}"
             + "{% if add_generation_prompt %}<|im_start|>{% endif %}")
            .write(to: releaseDirectory.appendingPathComponent("chat_template.jinja"), atomically: true, encoding: .utf8)

        let qwen = try NFKMLXHybridLanguage.backend(directoryURL: releaseDirectory)
        let result = try qwen.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputMessages: [["role": "user", "content": "hello"]]],
            parameters: [NFKParameterMaxTokens: 3]))
        XCTAssertNotNil(result.text, "a reply, however short, from random weights")
        XCTAssertEqual(qwen.backendIdentifier, "qwen3.5")
    }

    // Docs/examples.md: SANA. A tiny transformer directory, read through the same configuration reader
    // and loader pipeline(directoryURL:) uses, and a tiny autoencoder stand in for the release; random
    // captions stand in for Gemma 2's.
    func testExampleSANAPipeline() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(22)
        let transformerDirectory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: transformerDirectory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: transformerDirectory) }
        try JSONSerialization.data(withJSONObject: [
            "in_channels": 8, "num_attention_heads": 2, "attention_head_dim": 8, "num_layers": 2,
            "num_cross_attention_heads": 2, "cross_attention_head_dim": 8, "caption_channels": 12,
            "mlp_ratio": 2.0,
        ]).write(to: transformerDirectory.appendingPathComponent("config.json"))
        let geometry = try NFKMLXSANATransformerNet.configuration(
            fromHuggingFace: transformerDirectory.appendingPathComponent("config.json"))
        let released = Dictionary(uniqueKeysWithValues: NFKMLXSANATransformerNet(geometry).parameters().flattened()
            .map { key, value in (key, value.ndim == 4 ? value.transposed(0, 3, 1, 2) : value) })
        try save(arrays: released, url: transformerDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        let transformer = NFKMLXSANATransformerNet(geometry)
        try NFKMLXSANATransformerNet.loadWeights(into: transformer, fromDirectory: transformerDirectory)

        let sana = NFKMLXSANAPipeline(transformer: transformer, vae: NFKMLXDCAutoencoderNet(.tiny))
        let image = try sana.generate(promptEmbeds: MLXRandom.normal([6, 12]), negativeEmbeds: MLXRandom.normal([6, 12]),
                                      latentHeight: 4, latentWidth: 4, steps: 2, guidance: 4.5)
        eval(image)
        XCTAssertEqual(image.shape[3], 3, "an RGB image")
    }
}
