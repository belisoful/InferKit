//
//  NFKMLXLTX2StageTests.swift
//  InferKitMLXTests
//
//  The LTX-2 stages beside the transformer, each against diffusers at a tiny random configuration:
//  the video decoder, the audio decoder, the vocoder with bandwidth extension, the text connectors,
//  and the transformer's sampling-time paths. Each record comes from
//  `Tools/reference-parity/run_reference.py ltx2_<stage>`; each test skips without its key.
//

import AVFoundation
import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXLTX2StageTests: XCTestCase {

    override func setUpWithError() throws {
        try super.setUpWithError()
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private lazy var config: [String: String] = {
        var merged = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { merged[$0.key] = $0.value }
        }
        return merged
    }()

    private func record(_ key: String, oracle: String) throws -> [String: MLXArray] {
        guard let path = config[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key) (run_reference.py \(oracle))")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func cosine(_ mine: MLXArray, _ reference: MLXArray) -> Double {
        let a = mine.asType(.float32).reshaped([-1]).asArray(Float.self)
        let b = reference.asType(.float32).reshaped([-1]).asArray(Float.self)
        var dot = 0.0, na = 0.0, nb = 0.0
        var i = 0
        while i < min(a.count, b.count) {
            let x = Double(a[i]), y = Double(b[i])
            dot += x * y; na += x * x; nb += y * y
            i += 1
        }
        return dot / (na.squareRoot() * nb.squareRoot())
    }

    @discardableResult
    private func compare(_ label: String, _ mine: MLXArray, _ reference: MLXArray?,
                         file: StaticString = #filePath, line: UInt = #line) -> Double {
        guard let reference else {
            XCTFail("the record has no \(label)", file: file, line: line)
            return 0
        }
        eval(mine)
        XCTAssertEqual(mine.shape, reference.shape, "\(label) shape", file: file, line: line)
        let similarity = cosine(mine, reference)
        print("SEAM \(label): cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99999, "\(label) matches the reference", file: file, line: line)
        return similarity
    }

    /// The `w::<prefix>.` weights of a record, without the prefix.
    private func weights(_ arrays: [String: MLXArray], prefix: String) -> [(String, MLXArray)] {
        arrays.compactMap { key, value in
            key.hasPrefix("w::\(prefix).") ? (String(key.dropFirst(3 + prefix.count + 1)), value) : nil
        }
    }

    /// NDHWC → the reference's NCDHW.
    private func channelsFirst(_ x: MLXArray) -> MLXArray { x.transposed(0, 4, 1, 2, 3) }

    // The release's decoder arrangement, and the residual-upsampler arrangement with reflected spatial
    // padding the class also carries, so neither upsampler path or padding mode is unmeasured.
    func testLTX2VideoDecoderMatchesTheReference() throws {
        let arrays = try record("IK_PARITY_LTX2_VIDEO_VAE", oracle: "ltx2_video_vae")
        let latent = try XCTUnwrap(arrays["latent"]).transposed(0, 2, 3, 4, 1)
        var residual = NFKMLXLTX2VideoVAEConfiguration.tiny
        residual.upsampleResidual = [true, true, true, true]
        residual.reflectsSpatialPadding = true
        for (prefix, configuration) in [("rel", NFKMLXLTX2VideoVAEConfiguration.tiny), ("res", residual)] {
            let decoder = NFKMLXLTX2VideoDecoderNet(configuration)
            let laid = weights(arrays, prefix: prefix).map { key, value in
                (key, value.ndim == 5 ? value.transposed(0, 2, 3, 4, 1) : value)
            }
            try NFKMLXLTX2VideoVAE.apply(laid, to: decoder)

            let causal = configuration.isCausal
            var h = decoder.convIn(latent, causal: causal)
            compare("ltx2-video-vae \(prefix) conv_in", channelsFirst(h), arrays["\(prefix).seam.conv_in"])
            h = decoder.midBlock(h, causal: causal)
            compare("ltx2-video-vae \(prefix) mid", channelsFirst(h), arrays["\(prefix).seam.mid"])
            for (index, block) in decoder.upBlocks.enumerated() {
                h = block(h, causal: causal)
                compare("ltx2-video-vae \(prefix) up\(index)", channelsFirst(h), arrays["\(prefix).seam.up\(index)"])
            }
            compare("ltx2-video-vae \(prefix) norm_out", channelsFirst(decoder.features(latent)),
                    arrays["\(prefix).seam.norm_out"])
            let similarity = compare("ltx2-video-vae \(prefix) decoded", channelsFirst(decoder(latent)),
                                     arrays["\(prefix).decoded"])
            print("VALIDATION PARITY ltx2-video-vae-\(prefix): decoded video cosine \(similarity)")
        }
    }

    func testLTX2AudioDecoderMatchesTheReference() throws {
        let arrays = try record("IK_PARITY_LTX2_AUDIO_VAE", oracle: "ltx2_audio_vae")
        let decoder = NFKMLXLTX2AudioDecoderNet(.tiny)
        let laid = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            return (String(key.dropFirst(3)), value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXLTX2AudioVAE.apply(laid, to: decoder)
        func channelsFirst(_ x: MLXArray) -> MLXArray { x.transposed(0, 3, 1, 2) }

        let latent = try XCTUnwrap(arrays["latent"]).transposed(0, 2, 3, 1)
        var h = decoder.convIn(latent)
        compare("ltx2-audio-vae conv_in", channelsFirst(h), arrays["seam.conv_in"])
        h = decoder.mid.block2(decoder.mid.block1(h))
        compare("ltx2-audio-vae mid", channelsFirst(h), arrays["seam.mid"])
        for level in decoder.up.indices.reversed() {
            let stage = decoder.up[level]
            for block in stage.block { h = block(h) }
            if let upsample = stage.upsample {
                h = upsample(h)
                compare("ltx2-audio-vae up\(level)", channelsFirst(h), arrays["seam.up\(level)"])
            }
        }
        let similarity = compare("ltx2-audio-vae decoded", channelsFirst(decoder(latent)), arrays["decoded"])
        print("VALIDATION PARITY ltx2-audio-vae: decoded mel cosine \(similarity)")
    }

    func testLTX2VocoderMatchesTheReference() throws {
        let arrays = try record("IK_PARITY_LTX2_VOCODER", oracle: "ltx2_vocoder")
        let net = NFKMLXLTX2VocoderNet(.tiny)
        let laid = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? NFKMLXLTX2Vocoder.mapped(String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(laid, to: net)

        compare("ltx2-vocoder resampler filter", net.resamplerFilter, arrays["resampler_filter"].map { $0.reshaped([-1]) })
        let mel = try XCTUnwrap(arrays["mel"]).transposed(0, 2, 3, 1)
        let base = net.baseWaveform(mel)
        compare("ltx2-vocoder base waveform", base.transposed(0, 2, 1), arrays["seam.vocoder"])
        // The reference's log-mel is `[B · channels, melChannels, frames]`.
        let logMel = net.extensionMel(base)
        compare("ltx2-vocoder log-mel",
                logMel.transposed(0, 3, 2, 1).reshaped([-1, logMel.dim(2), logMel.dim(1)]), arrays["seam.log_mel"])
        let waveform = net(mel)
        let similarity = compare("ltx2-vocoder waveform", waveform.transposed(0, 2, 1), arrays["waveform"])
        print("VALIDATION PARITY ltx2-vocoder: 48 kHz waveform cosine \(similarity)")
    }

    // Row 0 of the record is left-padded and row 1 is full, so both the front alignment of the valid
    // tokens and the register fill are measured.
    func testLTX2ConnectorsMatchTheReference() throws {
        let arrays = try record("IK_PARITY_LTX2_CONNECTORS", oracle: "ltx2_connectors")
        let net = NFKMLXLTX2ConnectorsNet(.tiny)
        try NFKMLXWeights.apply(arrays.compactMap { key, value in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }, to: net)
        let hidden = try XCTUnwrap(arrays["hidden"])
        let mask = try XCTUnwrap(arrays["mask"])
        let (video, audio) = net(hidden, mask: mask)
        let videoSimilarity = compare("ltx2-connectors video", video, arrays["video"])
        let audioSimilarity = compare("ltx2-connectors audio", audio, arrays["audio"])
        XCTAssertEqual(try XCTUnwrap(arrays["out_mask"]).asArray(Int32.self), [Int32](repeating: 1, count: 16),
                       "the registers leave every text token valid")
        print("VALIDATION PARITY ltx2-connectors: video text cosine \(videoSimilarity), audio \(audioSimilarity)")
    }

    // The four paths the pipeline's default guidance runs that `testLTX2TransformerMatchesTheReference`
    // does not: a text mask, the cross timestep, spatio-temporal guidance, and modality isolation.
    func testLTX2TransformerGuidancePathsMatchTheReference() throws {
        let arrays = try record("IK_PARITY_LTX2_GUIDANCE", oracle: "ltx2_guidance")
        let net = NFKMLXLTX2TransformerNet(.tiny)
        try NFKMLXWeights.apply(arrays.compactMap { key, value in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }, to: net)
        let video = try XCTUnwrap(arrays["hidden"]), audio = try XCTUnwrap(arrays["audio_hidden"])
        let text = try XCTUnwrap(arrays["encoder"]), audioText = try XCTUnwrap(arrays["audio_encoder"])
        let timestep = try XCTUnwrap(arrays["timestep"]), audioTimestep = try XCTUnwrap(arrays["audio_timestep"])
        let sigma = try XCTUnwrap(arrays["sigma"]), audioSigma = try XCTUnwrap(arrays["audio_sigma"])
        let mask = try XCTUnwrap(arrays["mask"])

        func run(_ name: String, textMask: MLXArray? = nil, crossTimestep: Bool = false, perturbed: Set<Int> = [],
                 isolates: Bool = false) {
            let (predictedVideo, predictedAudio) = net(
                video: video, audio: audio, text: text, audioText: audioText, timestep: timestep,
                audioTimestep: audioTimestep, sigma: sigma, frames: 2, height: 2, width: 3,
                audioFrames: audio.dim(1), textMask: textMask, audioSigma: crossTimestep ? audioSigma : nil,
                crossTimestep: crossTimestep, perturbedBlocks: perturbed, isolatesModalities: isolates)
            let videoSimilarity = compare("ltx2-guidance \(name) video", predictedVideo, arrays["\(name).video"])
            compare("ltx2-guidance \(name) audio", predictedAudio, arrays["\(name).audio"])
            print("VALIDATION PARITY ltx2-guidance-\(name): video velocity cosine \(videoSimilarity)")
        }
        run("mask", textMask: mask)
        run("cross", crossTimestep: true)
        run("stg", perturbed: [1])
        run("isolate", isolates: true)
    }
}

extension NFKMLXLTX2StageTests {

    // Spatio-temporal guidance over part of a batch: the mask `[0, 1, 0]` perturbs the outer examples and leaves
    // the middle one attended, against the all-perturbed control the middle example must differ from.
    func testLTX2PartialSpatioTemporalGuidanceMatchesTheReference() throws {
        let arrays = try record("IK_PARITY_LTX2_STG_MASK", oracle: "ltx2_stg_mask")
        let net = NFKMLXLTX2TransformerNet(.tiny)
        try NFKMLXWeights.apply(arrays.compactMap { key, value in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }, to: net)
        func run(_ mask: MLXArray?) throws -> (video: MLXArray, audio: MLXArray) {
            net(video: try XCTUnwrap(arrays["hidden"]), audio: try XCTUnwrap(arrays["audio_hidden"]),
                text: try XCTUnwrap(arrays["encoder"]), audioText: try XCTUnwrap(arrays["audio_encoder"]),
                timestep: try XCTUnwrap(arrays["timestep"]), audioTimestep: try XCTUnwrap(arrays["audio_timestep"]),
                sigma: try XCTUnwrap(arrays["sigma"]), frames: 2, height: 2, width: 3, audioFrames: 4,
                perturbedBlocks: [1], perturbationMask: mask)
        }
        let masked = try run(try XCTUnwrap(arrays["mask"]))
        let videoSimilarity = compare("ltx2-stg-mask video", masked.video, arrays["masked.video"])
        compare("ltx2-stg-mask audio", masked.audio, arrays["masked.audio"])
        let all = try run(nil)
        compare("ltx2-stg-all video", all.video, arrays["all.video"])
        let referenceAll = try XCTUnwrap(arrays["all.video"]), referenceMasked = try XCTUnwrap(arrays["masked.video"])
        XCTAssertLessThan(cosine(referenceAll[1], referenceMasked[1]), 0.9999, "the control differs in the attended example")
        XCTAssertGreaterThan(cosine(masked.video[1], referenceMasked[1]), 0.99999)
        print("VALIDATION PARITY ltx2-stg-mask: video velocity cosine \(videoSimilarity)")
    }
}

extension NFKMLXLTX2StageTests {

    // LTX-2.5's duration head: the seconds it predicts from both connector streams and from each alone, and the
    // frame count the pipeline derives from a duration, over the reference's own sweep of windows.
    func testLTX2DurationHeadMatchesTheReference() throws {
        let arrays = try record("IK_PARITY_LTX2_DURATION_HEAD", oracle: "ltx2_duration_head")
        let head = NFKMLXLTX2DurationHeadNet(.tiny)
        try NFKMLXWeights.apply(arrays.compactMap { key, value in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }, to: head, verifyShapes: true)
        let video = try XCTUnwrap(arrays["video"]), audio = try XCTUnwrap(arrays["audio"])
        let similarity = compare("ltx2-duration both", head(video: video, audio: audio), arrays["both"])
        compare("ltx2-duration video", head(video: video, audio: nil), arrays["video_only"])
        compare("ltx2-duration audio", head(video: nil, audio: audio), arrays["audio_only"])
        let table = try XCTUnwrap(arrays["frames.table"]).asArray(Float.self)
        for row in stride(from: 0, to: table.count, by: 5) {
            let (seconds, fps, low, high) = (table[row], table[row + 1], table[row + 2], table[row + 3])
            // The record stores the sweep at float32; the reference computed it from the doubles these name.
            func exact(_ value: Float) -> Double { Double(String(format: "%.4g", value))! }
            XCTAssertEqual(NFKMLXLTX2DurationHeadNet.frames(forSeconds: exact(seconds), frameRate: exact(fps),
                                                            minimumSeconds: exact(low), maximumSeconds: exact(high)),
                           Int(table[row + 4]), "\(seconds) s at \(fps) fps in [\(low), \(high)]")
        }
        print("VALIDATION PARITY ltx2-duration-head: seconds cosine \(similarity), \(table.count / 5) frame counts")
    }

    // The whole pipeline at tiny configurations of every stage, from the record's starting noise: the
    // text states from token ids, the connectors, three steps of the guided loop (the guided pair,
    // spatio-temporal guidance, modality isolation, and the rescale), both decodes, and the vocoder.
    // A disagreement localizes to the text front end, the loop, or a decode.
    func testLTX2PipelineMatchesTheReference() throws {
        try assertPipelineParity(key: "IK_PARITY_LTX2_PIPELINE", oracle: "ltx2_pipeline", label: "ltx2-pipeline",
                                 transformerSwitches: { _ in }, schedule: .ltxVideoPipeline, sigmas: nil,
                                 videoGuidance: .video, audioGuidance: .audio)
    }

    // LTX-2.5's arrangement as its release ships it: the transformer without the video feed-forward's bias
    // and with the keyframe embedding, the static schedule without the terminal stretch, a caller's own
    // sigmas, and no guidance pass, so each step runs the transformer once.
    func testLTX25PipelineMatchesTheReference() throws {
        let unguided = NFKMLXLTX2Guidance(textScale: 1, spatioTemporalScale: 0, modalityScale: 1, rescale: 0.7)
        var schedule = NFKMLXFlowMatchConfiguration(baseShift: 1, shiftTerminal: nil, useDynamicShifting: false)
        schedule.rampEndsAtStepFraction = true
        try assertPipelineParity(key: "IK_PARITY_LTX2_PIPELINE25", oracle: "ltx2_pipeline25", label: "ltx2.5-pipeline",
                                 transformerSwitches: { $0.feedForwardBias = false; $0.usesKeyframeEmbedding = true },
                                 schedule: schedule, sigmas: [1.0, 0.909375, 0.421875], videoGuidance: unguided,
                                 audioGuidance: unguided)
    }

    // LTX-2.5's distilled sampling under ltx-pipelines' Euler-ancestral loop at eta 1 (`ltx2_ancestral`): the
    // `ltx2_pipeline25` models and starting latents, the reference's connector streams, and every renoise the
    // reference drew, replayed in its draw order.
    func testLTX25AncestralSamplingMatchesLTXPipelines() throws {
        let arrays = try record("IK_PARITY_LTX2_ANCESTRAL", oracle: "ltx2_ancestral")
        let pipeline = try tinyPipeline(arrays) { $0.feedForwardBias = false; $0.usesKeyframeEmbedding = true }
        let startAudio = try XCTUnwrap(arrays["ancestral.start.audio"])
        compare("ltx2.5-ancestral start audio", pipeline.normalizedAudio(try XCTUnwrap(arrays["audio_latents"])),
                startAudio)
        var draws = 0
        let ancestral = NFKMLXLTX2AncestralSampling(eta: 1) { shape in
            defer { draws += 1 }
            guard let noise = arrays["ancestral.noise.\(draws)"] else {
                XCTFail("the record has no renoise \(draws)")
                return MLXArray.zeros(shape)
            }
            XCTAssertEqual(noise.shape, shape, "renoise \(draws) shape")
            return noise
        }
        let unguided = NFKMLXLTX2Guidance(textScale: 1, spatioTemporalScale: 0, modalityScale: 1, rescale: 0.7)
        var schedule = NFKMLXFlowMatchConfiguration(baseShift: 1, shiftTerminal: nil, useDynamicShifting: false)
        schedule.rampEndsAtStepFraction = true
        let (video, audio) = try pipeline.denoise(
            video: try XCTUnwrap(arrays["ancestral.start.video"]), audio: startAudio,
            text: try XCTUnwrap(arrays["seam.connector_video"]), audioText: try XCTUnwrap(arrays["seam.connector_audio"]),
            frames: 2, height: 2, width: 3, audioFrames: 9, frameRate: 24, steps: 3, videoGuidance: unguided,
            audioGuidance: unguided, perturbedBlocks: [1], schedule: schedule, sigmas: [1.0, 0.909375, 0.421875],
            ancestral: ancestral)
        XCTAssertEqual(draws, 4, "a video and an audio renoise at each step before the terminal sigma")
        let videoSimilarity = compare("ltx2.5-ancestral final video latent", video, arrays["ancestral.step2.video"])
        let audioSimilarity = compare("ltx2.5-ancestral final audio latent", audio, arrays["ancestral.step2.audio"])
        print("VALIDATION PARITY ltx2.5-ancestral: final video latent cosine \(videoSimilarity), "
              + "final audio latent \(audioSimilarity)")
    }

    /// The record's tiny transformer, decoders, and vocoder, the transformer in the arrangement `transformerSwitches`
    /// sets.
    private func tinyPipeline(_ arrays: [String: MLXArray],
                              transformerSwitches: (inout NFKMLXLTX2Configuration) -> Void) throws -> NFKMLXLTX2Pipeline {
        var transformerConfiguration = NFKMLXLTX2Configuration.tiny
        transformerConfiguration.audioInChannels = 8
        transformerConfiguration.audioOutChannels = 8
        transformerSwitches(&transformerConfiguration)
        let transformer = NFKMLXLTX2TransformerNet(transformerConfiguration)
        try NFKMLXWeights.apply(weights(arrays, prefix: "transformer"), to: transformer)
        let videoDecoder = NFKMLXLTX2VideoDecoderNet(.tiny)
        let videoStatistics = try NFKMLXLTX2VideoVAE.apply(weights(arrays, prefix: "vae").map { key, value in
            (key, value.ndim == 5 ? value.transposed(0, 2, 3, 4, 1) : value)
        }, to: videoDecoder)
        let audioDecoder = NFKMLXLTX2AudioDecoderNet(.tiny)
        let audioStatistics = try NFKMLXLTX2AudioVAE.apply(weights(arrays, prefix: "audio_vae").map { key, value in
            (key, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }, to: audioDecoder)
        var vocoderConfiguration = NFKMLXLTX2VocoderConfiguration.tiny
        vocoderConfiguration.vocoder.inChannels = 32
        let vocoder = NFKMLXLTX2VocoderNet(vocoderConfiguration)
        try NFKMLXWeights.apply(weights(arrays, prefix: "vocoder").compactMap(NFKMLXLTX2Vocoder.mapped), to: vocoder)
        return NFKMLXLTX2Pipeline(transformer: transformer, videoDecoder: videoDecoder,
                                          videoStatistics: videoStatistics, audioDecoder: audioDecoder,
                                          audioStatistics: audioStatistics, vocoder: vocoder)
    }

    private func assertPipelineParity(key: String, oracle: String, label: String,
                                      transformerSwitches: (inout NFKMLXLTX2Configuration) -> Void,
                                      schedule: NFKMLXFlowMatchConfiguration, sigmas: [Float]?,
                                      videoGuidance: NFKMLXLTX2Guidance, audioGuidance: NFKMLXLTX2Guidance) throws {
        let arrays = try record(key, oracle: oracle)
        let guided = videoGuidance.textScale > 1 || audioGuidance.textScale > 1

        let gemma = NFKMLXGemma3Net(try NFKMLXGemma3Language.configuration(fromJSON: [
            "model_type": "gemma3_text", "vocab_size": 64, "hidden_size": 12, "intermediate_size": 24,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
            "query_pre_attn_scalar": 8, "sliding_window": 4, "layer_types": ["sliding_attention", "full_attention"],
            "rope_theta": 10000, "rope_local_base_freq": 10000, "rms_norm_eps": 1e-6]))
        try NFKMLXWeights.apply(weights(arrays, prefix: "text").compactMap { key, value in
            NFKMLXGemma3Language.decoderName(of: key).map { ($0, value) }
        }, to: gemma)

        var connectorConfiguration = NFKMLXLTX2ConnectorConfiguration.tiny
        connectorConfiguration.videoHeadDim = 16
        connectorConfiguration.videoWidth = 32
        connectorConfiguration.audioHeadDim = 8
        connectorConfiguration.audioWidth = 16
        let connectors = NFKMLXLTX2ConnectorsNet(connectorConfiguration)
        try NFKMLXWeights.apply(weights(arrays, prefix: "connectors"), to: connectors)

        let ids = try XCTUnwrap(arrays["ids"]).asArray(Int32.self)
        let mask = try XCTUnwrap(arrays["mask"]).asArray(Int32.self)
        let embeds = try XCTUnwrap(arrays["embeds"])
        let length = 8
        var videoStreams = [MLXArray](), audioStreams = [MLXArray]()
        for row in 0 ..< 2 {
            let valid = (0 ..< length).filter { mask[row * length + $0] != 0 }
            let states = NFKMLXLTX2Pipeline.textStates(gemma, tokens: valid.map { Int(ids[row * length + $0]) })
            compare("\(label) text states row \(row)", states,
                    embeds[row].take(MLXArray(valid.map(Int32.init)), axis: 0).expandedDimensions(axis: 0))
            let (video, audio) = connectors(validStates: states, length: length)
            videoStreams.append(video)
            audioStreams.append(audio)
        }
        let text = concatenated(videoStreams, axis: 0), audioText = concatenated(audioStreams, axis: 0)
        compare("\(label) connector video", guided ? text : text[1 ..< 2], arrays["seam.connector_video"])
        compare("\(label) connector audio", guided ? audioText : audioText[1 ..< 2], arrays["seam.connector_audio"])

        let pipeline = try tinyPipeline(arrays, transformerSwitches: transformerSwitches)
        let (videoStatistics, audioStatistics) = (pipeline.videoStatistics, pipeline.audioStatistics)

        let grid = try NFKMLXLTX2Pipeline.grid(frames: 9, width: 96, height: 64, frameRate: 24, video: .tiny,
                                               audio: .tiny)
        XCTAssertEqual([grid.frames, grid.height, grid.width, grid.audioFrames], [2, 2, 3, 9])
        var scheduler = NFKMLXFlowMatchScheduler(schedule)
        if let sigmas {
            try scheduler.setTimesteps(sigmas: sigmas, sequenceLength: 12)
        } else {
            try scheduler.setTimesteps(3, sequenceLength: 12)
        }
        compare("\(label) sigmas", MLXArray(scheduler.sigmas), arrays["sigmas"])

        // Unguided, the reference conditions on the positive prompt alone.
        let (video, audio) = try pipeline.denoise(
            video: try XCTUnwrap(arrays["latents"]), audio: pipeline.normalizedAudio(try XCTUnwrap(arrays["audio_latents"])),
            text: guided ? text : text[1 ..< 2], audioText: guided ? audioText : audioText[1 ..< 2], frames: grid.frames,
            height: grid.height, width: grid.width, audioFrames: grid.audioFrames, frameRate: 24, steps: 3,
            videoGuidance: videoGuidance, audioGuidance: audioGuidance, perturbedBlocks: [1], schedule: schedule,
            sigmas: sigmas)
        let unpackedVideo = video.reshaped([1, 2, 2, 3, 8]) * videoStatistics.std + videoStatistics.mean
        let videoLatent = compare("\(label) final video latent", channelsFirst(unpackedVideo),
                                  arrays["seam.video_latent"])
        let unpackedAudio = (audio * audioStatistics.std + audioStatistics.mean).reshaped([1, 9, 2, 4])
        compare("\(label) final audio latent", unpackedAudio.transposed(0, 2, 1, 3), arrays["seam.audio_latent"])

        let clip = clip(pipeline.decodeVideo(video, frames: 2, height: 2, width: 3) / 2 + 0.5, min: 0, max: 1)
        let videoSimilarity = compare("\(label) video", clip.transposed(0, 1, 4, 2, 3), arrays["video"])
        compare("\(label) mel", pipeline.decodeMel(audio).transposed(0, 3, 1, 2), arrays["seam.mel"])
        let audioSimilarity = compare("\(label) audio", pipeline.decodeAudio(audio).transposed(0, 2, 1),
                                      arrays["audio"])
        print("VALIDATION PARITY \(label): final video latent cosine \(videoLatent), clip \(videoSimilarity), "
              + "waveform \(audioSimilarity)")
    }
}

// MARK: - A tiny release directory

extension NFKMLXLTX2StageTests {

    /// A release directory in the diffusers layout holding the pipeline record's tiny stages, written in
    /// the release's own tensor layout so the factories' readers and loaders run as they do on a download.
    private func tinyRelease(_ arrays: [String: MLXArray]) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ltx2-tiny-\(UUID().uuidString)")
        func write(_ json: [String: Any], _ path: String) throws {
            let url = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: url)
        }
        func weights(_ prefix: String, _ path: String, rename: (String) -> String? = { $0 }) throws {
            var selected = [String: MLXArray]()
            for (key, value) in arrays where key.hasPrefix("w::\(prefix).") {
                if let name = rename(String(key.dropFirst(3 + prefix.count + 1))) { selected[name] = value }
            }
            try MLX.save(arrays: selected, url: root.appendingPathComponent(path))
        }
        try write(["_class_name": "LTX2Pipeline"], "model_index.json")
        try write(["_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 1024, "base_shift": 0.95,
                   "max_image_seq_len": 4096, "max_shift": 2.05, "shift": 1.0, "shift_terminal": 0.1,
                   "use_dynamic_shifting": true], "scheduler/scheduler_config.json")
        try write(["model_type": "gemma3_text", "vocab_size": 64, "hidden_size": 12, "intermediate_size": 24,
                   "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                   "query_pre_attn_scalar": 8, "sliding_window": 4,
                   "layer_types": ["sliding_attention", "full_attention"], "rope_theta": 10000,
                   "rope_local_base_freq": 10000, "rms_norm_eps": 1e-6], "text_encoder/config.json")
        try weights("text", "text_encoder/model.safetensors") { $0.hasSuffix("lm_head.weight") ? nil : $0 }
        var vocabulary: [String: Int] = ["<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "\u{2581}": 4]
        for (offset, scalar) in "abcdefghijklmnopqrstuvwxyz".unicodeScalars.enumerated() {
            vocabulary[String(scalar)] = 5 + offset
        }
        try write(["model": ["type": "BPE", "vocab": vocabulary, "merges": [String](), "unk_token": "<unk>"],
                   "added_tokens": [["id": 2, "content": "<bos>", "special": true]]], "tokenizer/tokenizer.json")
        try write(["_class_name": "LTX2TextConnectors", "caption_channels": 12, "text_proj_in_factor": 3,
                   "video_connector_num_attention_heads": 2, "video_connector_attention_head_dim": 16,
                   "video_connector_num_layers": 2, "video_connector_num_learnable_registers": 4,
                   "audio_connector_num_attention_heads": 2, "audio_connector_attention_head_dim": 8,
                   "audio_connector_num_layers": 2, "audio_connector_num_learnable_registers": 4,
                   "per_modality_projections": true, "proj_bias": true, "rope_type": "split",
                   "video_gated_attn": true, "audio_gated_attn": true, "video_hidden_dim": 32,
                   "audio_hidden_dim": 16], "connectors/config.json")
        try weights("connectors", "connectors/diffusion_pytorch_model.safetensors")
        try write(["_class_name": "LTX2VideoTransformer3DModel", "in_channels": 8, "out_channels": 8,
                   "num_attention_heads": 2, "attention_head_dim": 16, "cross_attention_dim": 32, "base_height": 64,
                   "base_width": 64, "audio_in_channels": 8, "audio_out_channels": 8, "audio_num_attention_heads": 2,
                   "audio_attention_head_dim": 8, "audio_cross_attention_dim": 16, "num_layers": 2,
                   "caption_channels": 14], "transformer/config.json")
        try weights("transformer", "transformer/diffusion_pytorch_model.safetensors")
        try write(["_class_name": "AutoencoderKLLTX2Video", "latent_channels": 8,
                   "block_out_channels": [8, 16, 32, 32], "layers_per_block": [1, 1, 1, 1, 1],
                   "downsample_type": ["spatial", "temporal", "spatiotemporal", "spatiotemporal"],
                   "spatio_temporal_scaling": [true, true, true, true], "encoder_causal": true,
                   "decoder_block_out_channels": [8, 16, 16, 32], "decoder_layers_per_block": [1, 2, 1, 1, 1],
                   "decoder_spatio_temporal_scaling": [true, true, true, true],
                   "upsample_type": ["spatiotemporal", "spatiotemporal", "temporal", "spatial"],
                   "upsample_residual": [false, false, false, false], "upsample_factor": [2, 2, 1, 2],
                   "decoder_causal": false, "decoder_inject_noise": [false, false, false, false, false],
                   "timestep_conditioning": false], "vae/config.json")
        try weights("vae", "vae/diffusion_pytorch_model.safetensors")
        try write(["_class_name": "AutoencoderKLLTX2Audio", "base_channels": 8, "latent_channels": 2, "mel_bins": 16,
                   "norm_type": "pixel", "causality_axis": "height"], "audio_vae/config.json")
        try weights("audio_vae", "audio_vae/diffusion_pytorch_model.safetensors")
        try write(["_class_name": "LTX2VocoderWithBWE", "in_channels": 32, "hidden_channels": 32,
                   "upsample_kernel_sizes": [11, 4], "upsample_factors": [5, 2], "bwe_in_channels": 16,
                   "bwe_hidden_channels": 16, "bwe_upsample_kernel_sizes": [12, 11], "bwe_upsample_factors": [6, 5],
                   "filter_length": 32, "hop_length": 10, "window_length": 32, "num_mel_channels": 8],
                  "vocoder/config.json")
        try weights("vocoder", "vocoder/diffusion_pytorch_model.safetensors")
        return root
    }

    /// ``tinyRelease(_:)`` in LTX-2.5's arrangement: the transformer's two switches and the distilled release's
    /// static scheduler.
    private func tinyLTX25Release(_ arrays: [String: MLXArray]) throws -> URL {
        let release = try tinyRelease(arrays)
        let transformerConfig = release.appendingPathComponent("transformer/config.json")
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: transformerConfig)) as? [String: Any])
        json["ff_bias"] = false
        json["use_keyframes_abs_pos_embedding"] = true
        try JSONSerialization.data(withJSONObject: json).write(to: transformerConfig)
        try JSONSerialization.data(withJSONObject: [
            "_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 1024, "base_shift": 0.95,
            "max_image_seq_len": 4096, "max_shift": 2.05, "shift": 1.0, "use_dynamic_shifting": false,
        ]).write(to: release.appendingPathComponent("scheduler/scheduler_config.json"))
        return release
    }

    // The Euler-ancestral sampler through the public generator and backend on a tiny LTX-2.5 release: off by
    // default, a fixed seed repeats the clip, the seed moves the renoise, and the request key applies to its
    // request only and refuses a value that names no sampler.
    func testTheAncestralSamplerIsAGeneratorAndRequestOption() throws {
        let release = try tinyLTX25Release(try record("IK_PARITY_LTX2_PIPELINE25", oracle: "ltx2_pipeline25"))
        defer { try? FileManager.default.removeItem(at: release) }
        let generator = try NFKMLXLTX2Generator.generator(directoryURL: release, residency: .resident)
        XCTAssertEqual(generator.variant, .ltx25)
        XCTAssertEqual(generator.sampler, .euler)
        generator.sigmas = [1.0, 0.909375, 0.421875].map { NSNumber(value: $0) }
        func clip(seed: UInt64) throws -> MLXArray {
            try generator.clip(forPrompt: "a red fox", frames: 9, width: 96, height: 64, seed: seed).video
        }
        let euler = try clip(seed: 4)
        generator.sampler = .eulerAncestral
        let ancestral = try clip(seed: 4)
        XCTAssertEqual(ancestral.shape, euler.shape)
        XCTAssertGreaterThan(abs(ancestral - euler).max().item(Float.self), 1e-4, "the renoise moves the clip")
        XCTAssertEqual(abs(try clip(seed: 4) - ancestral).max().item(Float.self), 0, "a seed repeats its clip")
        XCTAssertGreaterThan(abs(try clip(seed: 5) - ancestral).max().item(Float.self), 1e-4)
        XCTAssertEqual(generator.ancestralSampling(seed: 4, pass: .stageOne)?.eta, 1)

        generator.sampler = .euler
        XCTAssertNil(generator.ancestralSampling(seed: 4, pass: .stageOne), "the Euler sampler draws no renoise")
        let backend = generator.inferenceBackend()
        XCTAssertTrue(backend.supportedParameterKeys?.contains(NFKMLXLTX2ParameterKey.sampler) == true)
        let parameters: [String: Any] = [NFKParameterFrameCount: 9, NFKParameterWidth: 96, NFKParameterHeight: 64,
                                         NFKMLXLTX2ParameterKey.sampler: NFKMLXLTX2Sampler.eulerAncestral.rawValue]
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "a red fox"],
                                                                       parameters: parameters))
        let movie = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        let wave = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        movie.fileURL.map { try? FileManager.default.removeItem(at: $0) }
        wave.fileURL.map { try? FileManager.default.removeItem(at: $0) }
        XCTAssertEqual(generator.sampler, .euler, "a request's sampler applies to that request only")
        var unknown = parameters
        unknown[NFKMLXLTX2ParameterKey.sampler] = 7
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "a red fox"],
                                                                               parameters: unknown)))
    }

    // A release that ships a duration head: a clip without a frame count takes the length the head predicts
    // for its prompt, which is the head's own prediction over the prompt's connector streams.
    func testAReleaseWithADurationHeadPredictsTheClipLength() throws {
        let arrays = try record("IK_PARITY_LTX2_PIPELINE", oracle: "ltx2_pipeline")
        let headRecord = try record("IK_PARITY_LTX2_DURATION_HEAD", oracle: "ltx2_duration_head")
        let release = try tinyRelease(arrays)
        defer { try? FileManager.default.removeItem(at: release) }
        let headDirectory = release.appendingPathComponent("duration_head")
        try FileManager.default.createDirectory(at: headDirectory, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: [
            "_class_name": "LTX2DurationHead", "video_cross_attention_dim": 32, "audio_cross_attention_dim": 16,
            "pooler_hidden_dim": 16, "num_queries": 2, "num_pooler_heads": 2, "mlp_hidden_dim": 16,
        ]).write(to: headDirectory.appendingPathComponent("config.json"))
        try MLX.save(arrays: headRecord.reduce(into: [String: MLXArray]()) { stored, entry in
            if entry.key.hasPrefix("w::") { stored[String(entry.key.dropFirst(3))] = entry.value }
        }, url: headDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors"))

        let generator = try NFKMLXLTX2Generator.generator(directoryURL: release, residency: .resident)
        XCTAssertTrue(generator.predictsDuration)
        generator.frameRate = 24
        generator.minimumSeconds = 0.3
        generator.maximumSeconds = 2
        let text = try generator.connectorStates(generator.tokens("a red fox"))
        let head = NFKMLXLTX2DurationHeadNet(.tiny)
        try NFKMLXLTX2DurationHead.loadWeights(into: head, from: headDirectory)
        let seconds = Double(head(video: text.video, audio: text.audio).item(Float.self))
        let expected = NFKMLXLTX2DurationHeadNet.frames(forSeconds: seconds, frameRate: 24, minimumSeconds: 0.3,
                                                        maximumSeconds: 2)
        XCTAssertEqual(try generator.predictedFrameCount(forPrompt: "a red fox").intValue, expected)
        generator.steps = 2
        XCTAssertEqual(try generator.clip(forPrompt: "a red fox", width: 96, height: 64, seed: 4).video.dim(0), expected)
        XCTAssertEqual(try generator.clip(forPrompt: "a red fox", frames: 9, width: 96, height: 64, seed: 4).video.dim(0),
                       9, "a given frame count wins")

        let headless = try tinyRelease(arrays)
        defer { try? FileManager.default.removeItem(at: headless) }
        let plain = try NFKMLXLTX2Generator.generator(directoryURL: headless, residency: .staged)
        XCTAssertFalse(plain.predictsDuration)
        XCTAssertEqual(try plain.predictedFrameCount(forPrompt: "a red fox").intValue, 121)
    }

    // LTX-2.5's full transformer: the variant factory reads `transformer_full/`, samples it guided over the
    // dynamically shifted schedule the distilled release's static scheduler turns off, refuses the directory
    // under another release's name, and downloads the full folder in place of the distilled one.
    func testTheFullTransformerVariantReadsItsOwnFolder() throws {
        let release = try tinyLTX25Release(try record("IK_PARITY_LTX2_PIPELINE25", oracle: "ltx2_pipeline25"))
        defer { try? FileManager.default.removeItem(at: release) }
        try FileManager.default.copyItem(at: release.appendingPathComponent("transformer"),
                                         to: release.appendingPathComponent("transformer_full"))

        let distilled = try NFKMLXLTX2Generator.generator(directoryURL: release, residency: .staged)
        XCTAssertEqual(distilled.variant, .ltx25)
        XCTAssertNotNil(distilled.sigmas)
        XCTAssertFalse(distilled.schedule.useDynamicShifting)

        let full = try NFKMLXLTX2Generator.generator(directoryURL: release, variant: .ltx25Full, residency: .staged)
        XCTAssertEqual(full.variant, .ltx25Full)
        XCTAssertEqual(full.modelName, "ltx-2.5-full")
        XCTAssertNil(full.sigmas, "the full transformer samples the schedule rather than the distilled sigmas")
        XCTAssertEqual(full.guidance, 3)
        XCTAssertEqual(full.spatioTemporalGuidance, 1)
        XCTAssertTrue(full.schedule.useDynamicShifting)
        XCTAssertEqual(full.schedule.baseShift, 0.95)
        XCTAssertEqual(full.schedule.shiftTerminal, 0.1)
        full.steps = 1
        XCTAssertEqual(try full.clip(forPrompt: "a red fox", frames: 9, width: 96, height: 64, seed: 4).video.shape,
                       [9, 64, 96, 3])

        XCTAssertThrowsError(try NFKMLXLTX2Generator.generator(directoryURL: release, variant: .ltx23, residency: .staged))
        let folders = NFKMLXLTX2Generator.releaseComponents(for: .ltx25Full).flatMap(\.required)
        XCTAssertTrue(folders.contains("transformer_full/config.json"))
        XCTAssertFalse(folders.contains("transformer/config.json"))
        let network = try NFKMLXLTX2Generator.network(directoryURL: release, variant: .ltx25Full)
        XCTAssertTrue(network.config.usesKeyframeEmbedding)
    }

    // The customization path on a release written to disk: the data adapter encodes a clip, its soundtrack,
    // and its prompt, the training builder reads the release, a short fine-tune moves only the adapters, the saved adapters reapply through the generator's own factory and
    // give the trained transformer's velocities, and an 8-bit build trains its adapters over the packed base.
    func testAFineTuneSavesAdaptersTheGeneratorApplies() throws {
        let arrays = try record("IK_PARITY_LTX2_PIPELINE", oracle: "ltx2_pipeline")
        let release = try tinyRelease(arrays)
        defer { try? FileManager.default.removeItem(at: release) }
        let generator = try NFKMLXLTX2Generator.generator(directoryURL: release, residency: .resident)
        let example = try generator.trainingExample(
            video: MLXRandom.uniform(low: 0, high: 1, [9, 64, 96, 3], key: MLXRandom.key(5)), frameRate: 24,
            audio: MLXRandom.uniform(low: -0.5, high: 0.5, [9000, 1], key: MLXRandom.key(6)), sampleRate: 24000,
            prompt: "a red fox")
        XCTAssertEqual(example.video.shape, [2 * 2 * 3, 8], "two latent frames of 2×3, eight channels")
        XCTAssertEqual(example.audio.shape, [10, 8], "a quarter of the 38 mel frames, packed two by four")
        XCTAssertEqual(example.text.shape, [1024, 32])
        XCTAssertEqual(example.audioText.shape, [1024, 16])
        XCTAssertEqual([example.frames, example.height, example.width], [2, 2, 3])
        XCTAssertThrowsError(try generator.trainingExample(
            video: MLXArray.zeros([8, 64, 96, 3]), frameRate: 24, audio: MLXArray.zeros([100, 2]), sampleRate: 16000,
            prompt: "x"), "eight frames is not 8k + 1")

        let net = try NFKMLXLTX2Generator.network(directoryURL: release)
        // A copy, since a run writes its updates into the arrays the network holds.
        let frozen = net.projIn.weight * 1
        let losses = try NFKMLXLTX2Generator.fineTune(net, examples: { _ in [example] }, trainable: .lora(rank: 4, alpha: 4),
                                                      learningRate: 1e-2, steps: 3, seed: 1)
        XCTAssertEqual(losses.count, 3)
        XCTAssertTrue(losses.allSatisfy(\.isFinite))
        XCTAssertTrue(arrayEqual(net.projIn.weight, frozen).item(Bool.self), "the base stays frozen")
        let adapters = NFKMLXLoRA.adapterArrays(of: net)
        XCTAssertEqual(adapters.count, 2 * 2 * 6 * 4)
        XCTAssertTrue(adapters.filter { $0.key.hasSuffix(".lora_b") }.contains { $0.value.abs().max().item(Float.self) > 0 },
                      "the adapters moved")

        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ltx2-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXLTX2Generator.saveAdapters(of: net, to: url)
        try generator.applyAdapters(at: url)
        net.train(false)
        let inputs = NFKMLXLTX2Objective.inputs(
            video: example.video[.newAxis], audio: example.audio[.newAxis], sigma: MLXArray([Float(0.6)]),
            audioSigma: MLXArray([Float(0.4)]), noise: MLXRandom.normal([1, 12, 8], key: MLXRandom.key(9)),
            audioNoise: MLXRandom.normal([1, 10, 8], key: MLXRandom.key(10)), conditioned: MLXArray([Float(1)]),
            tokensPerFrame: 6)
        func velocities(_ transformer: NFKMLXLTX2TransformerNet) -> (video: MLXArray, audio: MLXArray) {
            NFKMLXLTX2Objective.predictions(transformer, inputs: inputs, text: example.text[.newAxis],
                                            audioText: example.audioText[.newAxis], frames: 2, height: 2, width: 3,
                                            frameRate: 24)
        }
        let trained = velocities(net)
        let reloaded = try generator.withTransformer { velocities($0) }
        XCTAssertEqual(cosine(reloaded.video, trained.video), 1, accuracy: 1e-12)
        XCTAssertEqual(cosine(reloaded.audio, trained.audio), 1, accuracy: 1e-12)

        let packed = try NFKMLXLTX2Generator.network(directoryURL: release, quantizationBits: 8, quantizationGroupSize: 32)
        XCTAssertTrue(packed.transformerBlocks[0].attn1.toQ is QuantizedLinear, "the blocks load packed")
        XCTAssertFalse(packed.projIn is QuantizedLinear, "the layers outside the blocks keep the stored type")
        let packedLosses = try NFKMLXLTX2Generator.fineTune(packed, examples: { _ in [example] },
                                                            trainable: .lora(rank: 4, alpha: 4), steps: 2, seed: 1)
        XCTAssertTrue(packedLosses.allSatisfy(\.isFinite))
        XCTAssertTrue(packed.transformerBlocks[0].attn1.toQ is NFKMLXQuantizedLoRALinear, "QLoRA over the packed base")
    }

    // A LoRA in Lightricks' key format over a transformer whose blocks stream from the release adapts them as it
    // adapts held ones: a streamed block's empty placeholders take adapters sized from the release, held at the
    // transformer's type, which stay resident while the stream reads the block's weights in their turn.
    func testALoRAAdaptsStreamedBlocksAsItAdaptsHeldOnes() throws {
        let arrays = try record("IK_PARITY_LTX2_PIPELINE", oracle: "ltx2_pipeline")
        let release = try tinyRelease(arrays)
        defer { try? FileManager.default.removeItem(at: release) }
        let folder = release.appendingPathComponent("transformer")
        let configuration = try NFKMLXLTX2TransformerNet.configuration(
            fromHuggingFace: folder.appendingPathComponent("config.json"))
        let held = NFKMLXLTX2TransformerNet(configuration), streamed = NFKMLXLTX2TransformerNet(configuration)
        try NFKMLXLTX2TransformerNet.loadWeights(into: held, from: folder, precision: .checkpoint, streamed: [])
        try NFKMLXLTX2TransformerNet.loadWeights(into: streamed, from: folder, precision: .checkpoint, streamed: [0, 1])

        let targets = ["attn1.to_q", "attn1.to_out.0", "attn2.to_q", "ff.net.0.proj", "ff.net.2"]
        var lora = [String: MLXArray]()
        var seed: UInt64 = 10
        for (path, module) in held.leafModules().flattened() {
            guard let layer = module as? Linear, targets.contains(where: { path.hasSuffix("." + $0) }) else { continue }
            let (outputs, inputs) = layer.shape
            seed += 2
            lora["diffusion_model.\(path).lora_A.weight"] = MLXRandom.normal([4, inputs], key: MLXRandom.key(seed)) * 0.3
            lora["diffusion_model.\(path).lora_B.weight"] = MLXRandom.normal([outputs, 4], key: MLXRandom.key(seed + 1)) * 0.3
        }
        XCTAssertEqual(lora.count, 20, "five layers in each of two blocks")

        let pass = NFKMLXLTX2Pass(video: MLXRandom.normal([1, 12, 8], key: MLXRandom.key(3)),
                                  audio: MLXRandom.normal([1, 9, 8], key: MLXRandom.key(4)),
                                  text: MLXRandom.normal([1, 8, 32], key: MLXRandom.key(1)),
                                  audioText: MLXRandom.normal([1, 8, 16], key: MLXRandom.key(2)),
                                  timestep: MLXArray([Float(700)]), audioTimestep: MLXArray([Float(700)]),
                                  sigma: MLXArray([Float(700)]))
        func predict(_ net: NFKMLXLTX2TransformerNet) throws -> (video: MLXArray, audio: MLXArray) {
            let output = net.predictions([pass], frames: 2, height: 2, width: 3, audioFrames: 9, crossTimestep: true)[0]
            eval(output.video, output.audio)
            try net.verifyStream()
            return output
        }
        let base = try predict(held)
        XCTAssertEqual(try NFKMLXLTX2LoRA.apply(lora, to: held, strength: 0.5), 10)
        XCTAssertEqual(try NFKMLXLTX2LoRA.apply(lora, to: streamed, strength: 0.5), 10)
        let adapters = streamed.leafModules().flattened().compactMap { $0.1 as? NFKMLXLoRALinear }
        XCTAssertEqual(adapters.count, 10)
        XCTAssertTrue(adapters.allSatisfy { $0.loraA.dtype == streamed.computeType && $0.resultType == streamed.computeType })
        let heldOutput = try predict(held), streamedOutput = try predict(streamed)
        XCTAssertEqual(cosine(streamedOutput.video, heldOutput.video), 1, accuracy: 1e-12)
        XCTAssertEqual(cosine(streamedOutput.audio, heldOutput.audio), 1, accuracy: 1e-12)
        XCTAssertLessThan(cosine(heldOutput.video, base.video), 0.9999, "the adapters change the prediction")
        NFKMLXLTX2LoRA.setStrength(0, in: streamed)
        let off = try predict(streamed)
        XCTAssertEqual(cosine(off.video, base.video), 1, accuracy: 1e-12)
        XCTAssertThrowsError(try NFKMLXLTX2LoRA.apply(lora, to: streamed), "a layer takes one IC-LoRA")
    }

    // The public directory factory on a release written to disk: the clip and its soundtrack come back at
    // their shapes, a transformer whose blocks stream from the release gives the held one's velocities, the
    // backend writes the movie with its audio track and the soundtrack beside it, and the registry refuses
    // the directory under the other release's name.
    func testATinyReleaseGeneratesAClipWithItsSoundtrack() throws {
        let arrays = try record("IK_PARITY_LTX2_PIPELINE", oracle: "ltx2_pipeline")
        let release = try tinyRelease(arrays)
        defer { try? FileManager.default.removeItem(at: release) }

        let resident = try NFKMLXLTX2Generator.generator(directoryURL: release, residency: .resident)
        XCTAssertEqual(resident.variant, .ltx23)
        XCTAssertTrue(resident.holdsStagesResident)
        XCTAssertEqual(resident.perturbedBlocks, [1], "spatio-temporal guidance perturbs the last block of two")
        resident.steps = 2
        let (video, audio) = try resident.clip(forPrompt: "a red fox", frames: 9, width: 96, height: 64, seed: 4)
        XCTAssertEqual(video.shape, [9, 64, 96, 3])
        XCTAssertEqual(audio.shape, [990, 2])

        // Both blocks read from the release in their turn give the held transformer's velocities.
        let configuration = try NFKMLXLTX2TransformerNet.configuration(
            fromHuggingFace: release.appendingPathComponent("transformer/config.json"))
        let held = NFKMLXLTX2TransformerNet(configuration), streamed = NFKMLXLTX2TransformerNet(configuration)
        try NFKMLXLTX2TransformerNet.loadWeights(into: held, from: release.appendingPathComponent("transformer"),
                                                 precision: .checkpoint, streamed: [])
        try NFKMLXLTX2TransformerNet.loadWeights(into: streamed, from: release.appendingPathComponent("transformer"),
                                                 precision: .checkpoint, streamed: [0, 1])
        let text = MLXRandom.normal([1, 8, 32], key: MLXRandom.key(1))
        let audioText = MLXRandom.normal([1, 8, 16], key: MLXRandom.key(2))
        let pass = NFKMLXLTX2Pass(video: MLXRandom.normal([1, 12, 8], key: MLXRandom.key(3)),
                                  audio: MLXRandom.normal([1, 9, 8], key: MLXRandom.key(4)), text: text,
                                  audioText: audioText, timestep: MLXArray([Float(700)]),
                                  audioTimestep: MLXArray([Float(700)]), sigma: MLXArray([Float(700)]))
        let perturbedPass = NFKMLXLTX2Pass(video: pass.video, audio: pass.audio, text: text, audioText: audioText,
                                           timestep: pass.timestep, audioTimestep: pass.timestep, sigma: pass.sigma,
                                           perturbedBlocks: [1])
        let heldOutputs = held.predictions([pass, perturbedPass], frames: 2, height: 2, width: 3, audioFrames: 9,
                                           crossTimestep: true)
        let streamedOutputs = streamed.predictions([pass, perturbedPass], frames: 2, height: 2, width: 3,
                                                   audioFrames: 9, crossTimestep: true)
        try streamed.verifyStream()
        for (heldOutput, streamedOutput) in zip(heldOutputs, streamedOutputs) {
            XCTAssertEqual(cosine(streamedOutput.video, heldOutput.video), 1, accuracy: 1e-12)
            XCTAssertEqual(cosine(streamedOutput.audio, heldOutput.audio), 1, accuracy: 1e-12)
        }

        let backend = resident.inferenceBackend()
        XCTAssertEqual(backend.backendIdentifier, "ltx-2.3")
        let result = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "a red fox"],
            parameters: [NFKParameterFrameCount: 9, NFKParameterWidth: 96, NFKParameterHeight: 64, NFKParameterSteps: 3,
                         NFKMLXLTX2ParameterKey.spatioTemporalGuidanceScale: 0]))
        let movie = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        let wave = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        defer {
            movie.fileURL.map { try? FileManager.default.removeItem(at: $0) }
            wave.fileURL.map { try? FileManager.default.removeItem(at: $0) }
        }
        XCTAssertEqual(movie.dimensions, CGSize(width: 96, height: 64))
        XCTAssertEqual(try NFKMLXVideoFile.read(try XCTUnwrap(movie.fileURL)).frames.count, 9)
        let movieURL = try XCTUnwrap(movie.fileURL)
        let audioTracks = try NFKMLXVideoFile.blocking {
            try await AVURLAsset(url: movieURL).loadTracks(withMediaType: .audio).count
        }
        XCTAssertEqual(audioTracks, 1, "the movie carries the soundtrack")
        XCTAssertEqual(wave.sampleRate, 48000)
        XCTAssertEqual(wave.channelCount, 2)
        XCTAssertEqual(resident.steps, 2, "the request's steps apply to that request only")
        XCTAssertEqual(resident.spatioTemporalGuidance, 1)

        NFKMLXLTX2Generator.register()
        XCTAssertThrowsError(try NFKMLXModelRegistry.backend(named: "ltx-2.5", weightsURL: release),
                             "the LTX-2.5 name refuses an LTX-2.3 directory")
        XCTAssertThrowsError(try NFKMLXModelRegistry.backend(named: "ltx-2.3", weightsURL: nil))
    }
}

// MARK: - The released headers

extension NFKMLXLTX2StageTests {

    /// A release component's `config.json` and its `name → shape` inventory from `IK_SHAPES_ROOT/<name>`.
    private func releasedShapes(_ name: String) throws -> (config: URL, shapes: [String: [Int]]) {
        guard let root = config["IK_SHAPES_ROOT"] else { throw XCTSkip("set IK_SHAPES_ROOT (shapes.py)") }
        let directory = URL(fileURLWithPath: root).appendingPathComponent(name)
        let url = directory.appendingPathComponent("shapes.json")
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw XCTSkip("run shapes.py diffusers/LTX-2.3-Diffusers \(directory.path) <component>")
        }
        let shapes = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: [Int]])
        return (directory.appendingPathComponent("config.json"), shapes)
    }

    /// Every parameter of `module` against the released inventory under `prefix`, in the release's layout:
    /// nothing missing, nothing mismatched, and every released tensor under `prefix` accounted for except
    /// the ones `unread` names.
    private func assertMatches(_ label: String, _ module: Module, released: [String: [Int]], prefix: String = "",
                               unread: (String) -> Bool = { _ in false },
                               layout: (String, [Int]) -> [Int]) {
        var built = [String: [Int]]()
        for (key, value) in module.parameters().flattened() { built[prefix + key] = layout(prefix + key, value.shape) }
        let missing = built.keys.filter { released[$0] == nil }.sorted()
        let mismatched = built.keys.filter { released[$0] != nil && released[$0] != built[$0] }.sorted()
        let unaccounted = released.keys.filter { $0.hasPrefix(prefix) && built[$0] == nil && !unread($0) }.sorted()
        print("STRUCTURE \(label): \(built.count) built, \(missing.count) missing, \(mismatched.count) mismatched, "
              + "\(unaccounted.count) unaccounted")
        XCTAssertEqual(missing, [], "\(label): built tensors the release lacks")
        XCTAssertEqual(mismatched.map { "\($0) \(built[$0]!) vs \(released[$0]!)" }, [], "\(label): shapes")
        XCTAssertEqual(unaccounted, [], "\(label): released tensors nothing reads")
    }

    // The four LTX-2.3 stages beside the transformer, built from the released configurations and held to
    // the released headers. The autoencoders' encoders are not built: generation decodes only.
    func testLTX2StagesMatchTheReleasedShapes() throws {
        let vae = try releasedShapes("ltx2-23-vae")
        let videoConfiguration = try NFKMLXLTX2VideoVAE.configuration(fromHuggingFace: vae.config)
        assertMatches("ltx2-23-vae", NFKMLXLTX2VideoDecoderNet(videoConfiguration), released: vae.shapes,
                      prefix: "decoder.") { _, shape in
            shape.count == 5 ? [shape[0], shape[4], shape[1], shape[2], shape[3]] : shape
        }
        XCTAssertEqual(vae.shapes["latents_mean"], [videoConfiguration.latentChannels])

        let audioVAE = try releasedShapes("ltx2-23-audio_vae")
        let audioConfiguration = try NFKMLXLTX2AudioVAE.configuration(fromHuggingFace: audioVAE.config)
        assertMatches("ltx2-23-audio_vae", NFKMLXLTX2AudioDecoderNet(audioConfiguration), released: audioVAE.shapes,
                      prefix: "decoder.") { _, shape in
            shape.count == 4 ? [shape[0], shape[3], shape[1], shape[2]] : shape
        }
        XCTAssertEqual(audioVAE.shapes["latents_std"],
                       [audioConfiguration.latentChannels * audioConfiguration.latentMelBins])

        let vocoder = try releasedShapes("ltx2-23-vocoder")
        let vocoderConfiguration = try NFKMLXLTX2Vocoder.configuration(fromHuggingFace: vocoder.config)
        assertMatches("ltx2-23-vocoder", NFKMLXLTX2VocoderNet(vocoderConfiguration), released: vocoder.shapes,
                      unread: { $0.hasSuffix("inverse_basis") }) { key, shape in
            guard shape.count == 3, !key.hasSuffix(".filter") else { return shape }
            // MLX holds a convolution `[out, kernel, in]`; the release a convolution `[out, in, kernel]` and a
            // transposed convolution `[in, out, kernel]`.
            return key.contains(".upsamplers.") ? [shape[2], shape[0], shape[1]] : [shape[0], shape[2], shape[1]]
        }

        let connectors = try releasedShapes("ltx2-23-connectors")
        assertMatches("ltx2-23-connectors",
                      NFKMLXLTX2ConnectorsNet(try NFKMLXLTX2Connectors.configuration(fromHuggingFace: connectors.config)),
                      released: connectors.shapes) { _, shape in shape }
    }
}

// MARK: - The released weights

extension NFKMLXLTX2StageTests {

    private func release() throws -> URL {
        guard let path = config["IK_VAL_LTX2_3"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_LTX2_3 (diffusers/LTX-2.3-Diffusers without its transformer and text encoder weights)")
        }
        return URL(fileURLWithPath: path)
    }

    // The released LTX-2.3 decoders and vocoder through their public loaders at float32, against
    // diffusers at float32 over the same stored bfloat16 weights: the inputs are drawn in the latents' own
    // distribution, and the vocoder vocodes the audio decoder's own mel spectrogram.
    func testLTX2DecodersAndVocoderMatchTheReferenceOnReleasedWeights() throws {
        let arrays = try record("IK_PARITY_LTX2_REAL_DECODERS", oracle: "ltx2_real_decoders --checkpoint <release>")
        let directory = try release()

        let videoDecoder = NFKMLXLTX2VideoDecoderNet(try NFKMLXLTX2VideoVAE.configuration(
            fromHuggingFace: directory.appendingPathComponent("vae/config.json")))
        try NFKMLXLTX2VideoVAE.loadWeights(into: videoDecoder, from: directory.appendingPathComponent("vae"))
        let latent = try XCTUnwrap(arrays["video_latent"]).transposed(0, 2, 3, 4, 1)
        let video = compare("ltx2-23-real video decode", channelsFirst(videoDecoder(latent)), arrays["video"])

        let audioDecoder = NFKMLXLTX2AudioDecoderNet(try NFKMLXLTX2AudioVAE.configuration(
            fromHuggingFace: directory.appendingPathComponent("audio_vae/config.json")))
        try NFKMLXLTX2AudioVAE.loadWeights(into: audioDecoder, from: directory.appendingPathComponent("audio_vae"))
        let mel = audioDecoder(try XCTUnwrap(arrays["audio_latent"]).transposed(0, 2, 3, 1))
        let melSimilarity = compare("ltx2-23-real mel", mel.transposed(0, 3, 1, 2), arrays["mel"])

        let vocoder = NFKMLXLTX2VocoderNet(try NFKMLXLTX2Vocoder.configuration(
            fromHuggingFace: directory.appendingPathComponent("vocoder/config.json")))
        try NFKMLXLTX2Vocoder.loadWeights(into: vocoder, from: directory.appendingPathComponent("vocoder"))
        let referenceMel = try XCTUnwrap(arrays["mel"]).transposed(0, 2, 3, 1)
        let waveform = compare("ltx2-23-real waveform", vocoder(referenceMel).transposed(0, 2, 1), arrays["waveform"])
        print("VALIDATION PARITY ltx2-23-real: video decode cosine \(video), mel \(melSimilarity), waveform \(waveform)")
    }

    // The released LTX-2.3 connectors at float32 over 128 left-padded tokens, 32 of them real.
    func testLTX2ConnectorsMatchTheReferenceOnReleasedWeights() throws {
        let arrays = try record("IK_PARITY_LTX2_REAL_CONNECTORS", oracle: "ltx2_real_connectors --checkpoint <release>")
        let directory = try release()
        let net = NFKMLXLTX2ConnectorsNet(try NFKMLXLTX2Connectors.configuration(
            fromHuggingFace: directory.appendingPathComponent("connectors/config.json")))
        try NFKMLXLTX2Connectors.loadWeights(into: net, from: directory.appendingPathComponent("connectors"),
                                             precision: .float32)
        let (video, audio) = net(validStates: try XCTUnwrap(arrays["valid_hidden"]), length: 128)
        let videoSimilarity = compare("ltx2-23-real connectors video", video, arrays["video"])
        let audioSimilarity = compare("ltx2-23-real connectors audio", audio, arrays["audio"])
        print("VALIDATION PARITY ltx2-23-real-connectors: video text cosine \(videoSimilarity), audio \(audioSimilarity)")
    }

    // LTX-2.5's released prompt enhancer against diffusers' own `enhance_prompt`. The input ids equal the
    // chat template's (the reference left-pads to a multiple of eight under a zero attention mask, which changes
    // nothing it computes), and the cleaning matches on every character it maps. At float32, teacher-forced
    // along the reference's float32 reply, every step's processed scores (the repeated 5-grams at -inf) agree
    // with the reference's top five and the choice is the reference's. The bfloat16 greedy reply departs from
    // the float32 one no further than the reference's own bfloat16 reply does: torch's bfloat16 run departs at
    // a float32 gap past one bfloat16 spacing, so that gap is the bar.
    func testLTX25PromptEnhancerMatchesTheReferenceOnReleasedWeights() throws {
        let arrays = try record("IK_PARITY_LTX2_REAL_PROMPT_ENHANCER",
                                oracle: "ltx2_real_prompt_enhancer --checkpoint <prompt enhancer parent>")
        guard let path = config["IK_VAL_LTX2_5_PROMPT_ENHANCER"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_LTX2_5_PROMPT_ENHANCER to the directory holding prompt_enhancer/ and processor/")
        }
        func text(_ key: String) throws -> String {
            String(decoding: try XCTUnwrap(arrays[key]).asArray(UInt8.self), as: UTF8.self)
        }
        func ints(_ key: String) throws -> [Int] { try XCTUnwrap(arrays[key]).asArray(Int32.self).map(Int.init) }
        for index in 0 ..< 4 {
            XCTAssertEqual(NFKMLXLTX2PromptEnhancer.cleaned(try text("cleaning.\(index).in")),
                           try text("cleaning.\(index).out"), "cleaning case \(index)")
        }
        let requests = [("fox", "a red fox walking through a snowy forest at dawn"),
                        ("cafe", "Two friends laugh over coffee in a busy cafe; rain taps on the window.")]
        let root = URL(fileURLWithPath: path)

        // The f32 reference's first departure from itself at bf16, and the float32 gap it departs at.
        func departure(_ generated: [Int], name: String) throws -> (step: Int, gap: Float)? {
            let reference = try ints("\(name).f32.reply")
            let step = zip(generated, reference).prefix { $0 == $1 }.count
            guard step < min(generated.count, reference.count) else { return nil }
            let ids = try XCTUnwrap(arrays["\(name).f32.step_top_ids"])[step].asArray(Int32.self).map(Int.init)
            let scores = try XCTUnwrap(arrays["\(name).f32.step_top_scores"])[step].asArray(Float.self)
            let index = try XCTUnwrap(ids.firstIndex(of: generated[step]),
                                      "\(name) step \(step): \(generated[step]) is not among the reference's top five")
            return (step, scores[0] - scores[index])
        }

        // Float32, teacher-forced: one pass over the prompt and the reference's whole float32 reply.
        do {
            // The prompt's ids need only the tokenizer and template; the float32 decoder is held alone.
            let processor = root.appendingPathComponent("processor")
            let enhancer = NFKMLXLTX2PromptEnhancer(
                logits: { _ in MLXArray(0) }, tokenizer: try XCTUnwrap(NFKMLXGemmaTokenizer(directoryURL: processor)),
                template: try String(contentsOf: processor.appendingPathComponent("chat_template.jinja"), encoding: .utf8))
            // At float32 the decoder outgrows a 32 GB machine's budget, so its layers stream where they must;
            // one teacher-forced pass reads each once.
            let decoder = try NFKMLXGemmaLanguage.textDecoder(
                directoryURL: root.appendingPathComponent("prompt_enhancer"), precision: .float32,
                residency: .automatic, streams: true)
            for (name, request) in requests {
                let ids = try enhancer.tokens(for: request)
                let padding = try XCTUnwrap(arrays["\(name).pad"]).item(Int.self)
                XCTAssertEqual(ids, Array(try ints("\(name).input_ids").dropFirst(padding)), "\(name) prompt ids")
                let reply = try ints("\(name).f32.reply")
                let sequence = ids + reply
                let logits = decoder.logits(MLXArray(sequence.map(Int32.init)).reshaped([1, sequence.count]))[0]
                let topIds = try XCTUnwrap(arrays["\(name).f32.step_top_ids"])
                let topScores = try XCTUnwrap(arrays["\(name).f32.step_top_scores"])
                var worst: Float = 0, mismatched = 0
                for step in 0 ..< reply.count {
                    let banned = NFKMLXSeq2SeqDecoder.repeatedNgramCompletions(
                        Array(sequence.prefix(ids.count + step)), size: NFKMLXLTX2PromptEnhancer.repeatedNgramSize)
                    let row = logits[ids.count + step - 1].asType(.float32)
                    let referenceIds = topIds[step].asArray(Int32.self).map(Int.init)
                    let referenceScores = topScores[step].asArray(Float.self)
                    let mine = row.take(MLXArray(referenceIds.map(Int32.init))).asArray(Float.self)
                    for (k, id) in referenceIds.enumerated() where !banned.contains(id) && referenceScores[k].isFinite {
                        worst = max(worst, abs(mine[k] - referenceScores[k]))
                    }
                    var masked = row
                    if !banned.isEmpty {
                        var mask = [Float](repeating: 0, count: row.dim(0))
                        for token in banned { mask[token] = -Float.infinity }
                        masked = row + MLXArray(mask)
                    }
                    if masked.argMax().item(Int.self) != reply[step] { mismatched += 1 }
                }
                print("VALIDATION PARITY ltx2-25-real-prompt-enhancer-f32 \(name): \(reply.count - mismatched) of "
                      + "\(reply.count) teacher-forced choices equal, largest top-five score difference \(worst)")
                XCTAssertEqual(mismatched, 0, "\(name) float32 choices")
                XCTAssertLessThan(worst, 1e-2, "\(name) float32 scores")
            }
        }
        NFKMLXGPU.clearCache()

        // Bfloat16 greedy, against the reference's own bfloat16 departure.
        let enhancer = try NFKMLXLTX2PromptEnhancer.enhancer(directoryURL: root)
        for (name, request) in requests {
            let reply = enhancer.reply(to: try enhancer.tokens(for: request))
            let referenceBF16 = try ints("\(name).bf16.reply").filter { !NFKMLXLTX2PromptEnhancer.endTokens.contains($0) }
            let ours = try departure(reply, name: name)
            let torch = try departure(referenceBF16, name: name)
            print("VALIDATION BF16 ltx2-25-real-prompt-enhancer \(name): departs from the float32 reply at step "
                  + "\(ours.map { "\($0.step), gap \($0.gap)" } ?? "none"); torch's bfloat16 at "
                  + "\(torch.map { "\($0.step), gap \($0.gap)" } ?? "none")")
            if let ours {
                XCTAssertLessThanOrEqual(ours.gap, max(torch?.gap ?? 0, Float(pow(2.0, -4))),
                                         "\(name): the bfloat16 reply departs past the reference's own bfloat16 gap")
            }
        }
    }

    // LTX-2.5's released duration head at float32, over connector-shaped inputs.
    func testLTX25DurationHeadMatchesTheReferenceOnReleasedWeights() throws {
        let arrays = try record("IK_PARITY_LTX2_REAL_DURATION_HEAD",
                                oracle: "ltx2_real_duration_head --checkpoint <duration_head>")
        guard let path = config["IK_VAL_LTX2_5_DURATION_HEAD"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_LTX2_5_DURATION_HEAD to LTX-2.5's duration_head directory")
        }
        let directory = URL(fileURLWithPath: path)
        let head = NFKMLXLTX2DurationHeadNet(try NFKMLXLTX2DurationHead.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXLTX2DurationHead.loadWeights(into: head, from: directory)
        let video = try XCTUnwrap(arrays["video"]), audio = try XCTUnwrap(arrays["audio"])
        for (name, mine, key) in [("both", head(video: video, audio: audio), "both"),
                                  ("video", head(video: video, audio: nil), "video_only"),
                                  ("audio", head(video: nil, audio: audio), "audio_only")] {
            let reference = try XCTUnwrap(arrays[key]).item(Float.self), seconds = mine.item(Float.self)
            print("VALIDATION PARITY ltx2-25-real-duration-head \(name): \(seconds) s against \(reference) s")
            XCTAssertEqual(seconds, reference, accuracy: 1e-5 * reference)
        }
    }
}

extension NFKMLXLTX2StageTests {

    // LTX-2.5 (`Lightricks/LTX-2.5-Diffusers`): the transformer built from the released configuration is
    // `.ltx25` and the generator reads it as LTX-2.5; it, the Gemma 4 unified text decoder, and the
    // connectors are held to the released headers. The autoencoders and the vocoder are LTX-2.3's files,
    // byte for byte.
    func testLTX25StagesMatchTheReleasedShapes() throws {
        let transformer = try releasedShapes("ltx2-25-transformer")
        let configuration = try NFKMLXLTX2TransformerNet.configuration(fromHuggingFace: transformer.config)
        XCTAssertEqual(NFKMLXLTX2Generator.variant(of: configuration), .ltx25)
        XCTAssertFalse(configuration.feedForwardBias)
        XCTAssertTrue(configuration.usesKeyframeEmbedding)
        XCTAssertTrue(configuration.usesPromptAdaptiveNorm, "LTX-2.5 keeps the timestep-dependent prompt modulation")
        for keyPath in [\NFKMLXLTX2Configuration.numLayers, \.numAttentionHeads, \.attentionHeadDim,
                        \.audioNumAttentionHeads, \.audioAttentionHeadDim, \.crossAttentionDim, \.inChannels] {
            XCTAssertEqual(configuration[keyPath: keyPath], NFKMLXLTX2Configuration.ltx25[keyPath: keyPath])
        }
        XCTAssertEqual(configuration.feedForwardBias, NFKMLXLTX2Configuration.ltx25.feedForwardBias)
        XCTAssertEqual(configuration.usesPromptAdaptiveNorm, NFKMLXLTX2Configuration.ltx25.usesPromptAdaptiveNorm)
        XCTAssertEqual(transformer.shapes.count, 4091, "LTX-2.3's 4186 less the 96 feed-forward biases, plus the keyframe embedding")
        assertMatches("ltx2-25-transformer", NFKMLXLTX2TransformerNet(configuration), released: transformer.shapes) { _, shape in shape }

        let text = try releasedShapes("ltx2-25-text_encoder")
        guard case .gemma4Unified(let textConfiguration) = try NFKLTX2TextEncoder.reading(text.config) else {
            return XCTFail("LTX-2.5's text encoder is Gemma 4 unified")
        }
        XCTAssertEqual(textConfiguration.layerCount + 1, 49, "the connectors read 49 hidden states")
        assertMatches("ltx2-25-text_encoder", NFKMLXGemma4UnifiedNet(textConfiguration), released: text.shapes,
                      prefix: "model.language_model.") { _, shape in shape }

        let connectors = try releasedShapes("ltx2-25-connectors")
        assertMatches("ltx2-25-connectors",
                      NFKMLXLTX2ConnectorsNet(try NFKMLXLTX2Connectors.configuration(fromHuggingFace: connectors.config)),
                      released: connectors.shapes) { _, shape in shape }
    }
}

// MARK: - LTX-2.3 1.1

extension NFKMLXLTX2StageTests {

    // LTX-2.3's distilled 1.1 single file: its `model.diffusion_model.` tensors, renamed as Lightricks' LoRAs are,
    // are the dev transformer's every tensor at its shape; the embeddings connectors, the autoencoders, the vocoder,
    // and the text projection are left to the release's own folders.
    func testTheDistilled11TransformerMatchesTheLoader() throws {
        let dev = try releasedShapes("ltx2-23-22b")
        let distilled = try releasedShapes("ltx2-23-distilled-1.1")
        let configuration = try NFKMLXLTX2TransformerNet.configuration(fromHuggingFace: dev.config)
        XCTAssertEqual(NFKMLXLTX2Generator.variant(of: configuration), .ltx23)
        var mapped = [String: [Int]](), skipped = 0
        for (key, shape) in distilled.shapes {
            guard let module = NFKMLXLTX2TransformerNet.singleFileModuleKey(key) else {
                skipped += 1
                continue
            }
            XCTAssertNil(mapped[module], "two tensors map to \(module)")
            mapped[module] = shape
        }
        XCTAssertEqual(distilled.shapes.count, 5947)
        XCTAssertEqual(mapped.count, 4186, "the transformer's tensors, the 258 connector tensors left out")
        XCTAssertEqual(skipped, 5947 - 4186)
        assertMatches("ltx2-23-distilled-1.1", NFKMLXLTX2TransformerNet(configuration), released: mapped) { _, shape in shape }
    }

    // LTX-2.3's distilled LoRA 1.1 over the dev transformer: every one of its 1660 adapted layers is a linear layer
    // of the transformer whose halves fit its weight, at rank min(384, in, out). It carries no alpha tensor, and
    // Lightricks' ltx-core fuses `B · strength @ A` with no alpha over rank, as a missing alpha reads here.
    func testTheDistilledLoRA11FitsTheDevTransformer() throws {
        guard let root = config["IK_VAL_LTX2_3_1_1_FILES"] else { throw XCTSkip("set IK_VAL_LTX2_3_1_1_FILES") }
        let dev = try releasedShapes("ltx2-23-22b")
        let url = URL(fileURLWithPath: root).appendingPathComponent("ltx-2.3-22b-distilled-lora-384-1.1.safetensors")
        let entries = try NFKMLXSafetensors.entries(inFile: url)
        let net = NFKMLXLTX2TransformerNet(try NFKMLXLTX2TransformerNet.configuration(fromHuggingFace: dev.config))
        let layers = Dictionary(net.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        var adapted = 0
        var ranks = [Int: Int]()
        for (key, down) in entries where key.hasSuffix(".lora_A.weight") {
            let stem = String(key.dropLast(".lora_A.weight".count))
            let path = try XCTUnwrap(NFKMLXLTX2LoRA.modulePath(stem), key)
            let up = try XCTUnwrap(entries[stem + ".lora_B.weight"], "\(key)'s up half")
            guard let linear = layers[path] as? Linear else {
                XCTFail("\(path) is not a linear layer of the transformer")
                continue
            }
            let rank = min(384, linear.weight.dim(0), linear.weight.dim(1))
            XCTAssertEqual(down.shape, [rank, linear.weight.dim(1)], path)
            XCTAssertEqual(up.shape, [linear.weight.dim(0), rank], path)
            ranks[rank, default: 0] += 1
            adapted += 1
        }
        print("STRUCTURE ltx2-23-distilled-lora-384-1.1: \(adapted) layers adapted, \(entries.count) tensors")
        XCTAssertEqual(adapted, 1660)
        XCTAssertEqual(ranks, [384: 1360, 32: 288, 256: 8, 128: 4], "the gates, the timestep embedders, and the patch projections at their widths")
        XCTAssertEqual(entries.count, 2 * adapted, "no alpha tensor")
        let (_, metadata) = try MLX.loadArraysAndMetadata(url: url)
        XCTAssertEqual(metadata["lora_rank"], "384")
        XCTAssertEqual(metadata["lora_alpha"], "384")
    }

    // LTX-2.3's distilled LoRA 1.1 fused into three of the transformer's layers (rank 384, 32, and 256) over seeded
    // bfloat16 bases, against ltx-core's `apply_loras` under its Apple-GPU rule (the delta in float32, the sum cast to
    // bfloat16); its CPU rule, which forms the delta in bfloat16, is reported beside it.
    func testTheDistilledLoRA11FusesAsLTXCoreDoes() throws {
        let arrays = try record("IK_PARITY_LTX23_LORA_FUSE", oracle: "ltx23_lora_fuse")
        let layers = ["diffusion_model.transformer_blocks.7.attn1.to_q",
                      "diffusion_model.transformer_blocks.7.attn1.to_gate_logits",
                      "diffusion_model.adaln_single.emb.timestep_embedder.linear_1"]
        for layer in layers {
            func value(_ name: String) throws -> MLXArray { try XCTUnwrap(arrays["\(layer).\(name)"]).asType(.bfloat16) }
            let fused = NFKMLXLTX2LoRA.fusedWeight(try value("weight"), down: try value("lora_A"), up: try value("lora_B"),
                                                   strength: 0.8)
            XCTAssertEqual(fused.dtype, .bfloat16)
            let reference = try value("mps"), cpuRule = try value("bf16")
            let equal = (fused .== reference).asType(.float32).mean().item(Float.self)
            let largest = (fused.asType(.float32) - reference.asType(.float32)).abs().max().item(Float.self)
            let spacing = reference.asType(.float32).abs().max().item(Float.self) / 128
            let similarity = cosine(fused, reference)
            print("VALIDATION PARITY ltx2-23-lora-fuse \(layer): \(similarity), \(equal) of elements equal, largest gap "
                  + "\(largest); the CPU rule \(cosine(fused, cpuRule))")
            XCTAssertGreaterThan(similarity, 0.99999999, layer)
            XCTAssertGreaterThan(equal, 0.99999, "the float32 delta rounds to ltx-core's bfloat16 sum, every element as measured")
            XCTAssertLessThanOrEqual(largest, spacing, "a disagreement is one bfloat16 step at the weight's scale")
        }
    }

    // A LoRA in Lightricks' format fused through the generator: the transformer's weights become `W + (B · s) @ A`,
    // reload with it, and return to the release's once the LoRA is removed; a streamed transformer refuses one.
    func testAFusedLoRAChangesTheWeightsAndIsRemoved() throws {
        let arrays = try record("IK_PARITY_LTX2_PIPELINE", oracle: "ltx2_pipeline")
        let release = try tinyRelease(arrays)
        defer { try? FileManager.default.removeItem(at: release) }
        let generator = try NFKMLXLTX2Generator.generator(directoryURL: release, variant: .ltx23, residency: .resident)
        let base = Dictionary(try generator.withTransformer { $0.parameters().flattened() }, uniquingKeysWith: { a, _ in a })
        let target = "transformer_blocks.0.attn1.to_q.weight"
        let weight = try XCTUnwrap(base[target])
        MLXRandom.seed(41)
        let down = MLXRandom.normal([4, weight.dim(1)]) * 0.1, up = MLXRandom.normal([weight.dim(0), 4]) * 0.1
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("ltx2-lora-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try MLX.save(arrays: ["diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": down,
                              "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": up], url: url)
        try generator.fuseLoRA(at: url, strength: 0.5)
        XCTAssertEqual(generator.fusedLoRACount, 1)
        let fused = try generator.withTransformer { $0.parameters().flattened() }
        let expected = (matmul(up * 0.5, down) + weight.asType(.float32)).asType(weight.dtype)
        for (key, value) in fused {
            let reference = key == target ? expected : base[key]!
            XCTAssertEqual(value.asType(.float32).asArray(Float.self), reference.asType(.float32).asArray(Float.self), key)
        }
        try generator.removeFusedLoRAs()
        XCTAssertEqual(generator.fusedLoRACount, 0)
        let restored = try generator.withTransformer { $0.parameters().flattened() }
        for (key, value) in restored {
            XCTAssertEqual(value.asType(.float32).asArray(Float.self), base[key]!.asType(.float32).asArray(Float.self), key)
        }
        try MLX.save(arrays: ["diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": down,
                              "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": up[0..., 0 ..< 3]], url: url)
        XCTAssertThrowsError(try generator.fuseLoRA(at: url, strength: 1), "halves that do not fit")
        XCTAssertEqual(generator.fusedLoRACount, 0, "a LoRA that fails to fuse is not kept")
    }

    // LTX-2.3's three released upscalers, each read from its single file, its geometry from the file's metadata,
    // against Lightricks' own ltx-core `LatentUpsampler` at float32.
    func testTheReleasedUpscalersMatchLTXCore() throws {
        guard let root = config["IK_VAL_LTX2_3_1_1_FILES"] else { throw XCTSkip("set IK_VAL_LTX2_3_1_1_FILES") }
        let arrays = try record("IK_PARITY_LTX23_UPSCALERS", oracle: "ltx23_upscalers")
        let cases: [(String, String, [Int])] = [
            ("x2", "ltx-2.3-spatial-upscaler-x2-1.1.safetensors", [128, 3, 16, 24]),
            ("x1_5", "ltx-2.3-spatial-upscaler-x1.5-1.0.safetensors", [128, 3, 12, 18]),
            ("temporal", "ltx-2.3-temporal-upscaler-x2-1.0.safetensors", [128, 5, 8, 12]),
        ]
        for (name, file, shape) in cases {
            let net = try NFKMLXLTX2LatentUpsamplers.load(fileURL: URL(fileURLWithPath: root).appendingPathComponent(file))
            let input = try XCTUnwrap(arrays["\(name).input"])
            let output = net(input.transposed(1, 2, 3, 0).expandedDimensions(axis: 0))[0].transposed(3, 0, 1, 2)
            let reference = try XCTUnwrap(arrays["\(name).output"])
            XCTAssertEqual(output.shape, reference.shape, name)
            XCTAssertEqual(reference.shape, shape, name)
            let similarity = cosine(output, reference)
            print("VALIDATION PARITY ltx2-23-upscaler-\(name): \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999999, name)
        }
    }

    // The distilled 1.1 variant reads its transformer from the single file at the release's root, in Lightricks'
    // names under `model.diffusion_model.`, and leaves the file's other tensors to the release's folders; it samples
    // the distilled sigmas unguided, refuses a directory without the file, and downloads the transformer's
    // configuration alone beside the single files.
    func testTheDistilled11VariantReadsTheSingleFile() throws {
        let arrays = try record("IK_PARITY_LTX2_PIPELINE", oracle: "ltx2_pipeline")
        let release = try tinyRelease(arrays)
        defer { try? FileManager.default.removeItem(at: release) }
        XCTAssertThrowsError(try NFKMLXLTX2Generator.generator(directoryURL: release, variant: .ltx23Distilled11,
                                                               residency: .staged), "no single file")
        var single = [String: MLXArray]()
        for (key, value) in arrays where key.hasPrefix("w::transformer.") {
            single["model.diffusion_model." + key.dropFirst("w::transformer.".count)] = value
        }
        single["model.diffusion_model.video_embeddings_connector.learnable_registers"] = MLXArray.zeros([4, 32])
        single["vae.per_channel_statistics.mean-of-means"] = MLXArray.zeros([8])
        try MLX.save(arrays: single, url: release.appendingPathComponent(NFKMLXLTX2Variant.ltx23Distilled11.transformerFile!))

        let dev = try NFKMLXLTX2Generator.generator(directoryURL: release, variant: .ltx23, residency: .resident)
        try FileManager.default.removeItem(at: release.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors"))
        let distilled = try NFKMLXLTX2Generator.generator(directoryURL: release, variant: .ltx23Distilled11,
                                                          residency: .resident)
        XCTAssertEqual(distilled.variant, .ltx23Distilled11)
        XCTAssertEqual(distilled.modelName, "ltx-2.3-distilled-1.1")
        XCTAssertEqual(distilled.sigmas?.map(\.floatValue), NFKMLXLTX2Generator.distilledSigmas)
        XCTAssertEqual(distilled.guidance, 1)
        XCTAssertEqual(distilled.spatioTemporalGuidance, 0)
        let devWeights = Dictionary(try dev.withTransformer { $0.parameters().flattened() }, uniquingKeysWith: { a, _ in a })
        let read = try distilled.withTransformer { $0.parameters().flattened() }
        XCTAssertEqual(read.count, devWeights.count)
        for (key, value) in read {
            XCTAssertEqual(value.asType(.float32).asArray(Float.self), devWeights[key]!.asType(.float32).asArray(Float.self), key)
        }
        distilled.steps = 1
        distilled.sigmas = [1, 0.5]
        XCTAssertEqual(try distilled.clip(forPrompt: "a red fox", frames: 9, width: 96, height: 64, seed: 4).video.shape,
                       [9, 64, 96, 3])

        let components = NFKMLXLTX2Generator.releaseComponents(for: .ltx23Distilled11)
        XCTAssertTrue(components.contains { $0.required == ["transformer/config.json"] && $0.weights.isEmpty })
        XCTAssertEqual(NFKMLXLTX2Generator.fileComponents(for: .ltx23Distilled11).flatMap(\.required),
                       ["ltx-2.3-22b-distilled-1.1.safetensors", "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
                        "ltx-2.3-temporal-upscaler-x2-1.0.safetensors"])
        XCTAssertEqual(NFKMLXLTX2Variant.ltx23Distilled11.transformerFileRepo, "Lightricks/LTX-2.3")

        // The training builder reads the same single file, whole or packed.
        let network = try NFKMLXLTX2Generator.network(directoryURL: release, variant: .ltx23Distilled11)
        let built = Dictionary(network.parameters().flattened(), uniquingKeysWith: { a, _ in a })
        XCTAssertEqual(built.count, devWeights.count)
        XCTAssertEqual(built["proj_in.weight"]?.asType(.float32).asArray(Float.self),
                       devWeights["proj_in.weight"]?.asType(.float32).asArray(Float.self))
        XCTAssertNoThrow(try NFKMLXLTX2Generator.network(directoryURL: release, variant: .ltx23Distilled11,
                                                         quantizationBits: 8, quantizationGroupSize: 32))
    }

    // LTX-2.3's distilled 1.1 transformer at its released weights, read from the single file with every block streamed,
    // against Lightricks' own ltx-core `LTXModel` over the same file (`run_reference.py ltx23_distilled11_real`): one
    // call of the distilled sampler over a text-to-video row and a row whose first latent frame is an image condition
    // (its timesteps 0 there). ltx-core's cross-modal arrangement reads each modality's own timesteps for the cross-modal
    // scale and shift and the other modality's sigma for the gate (`gatesReadCrossSigma`). ltx-core's float64 run is the
    // truth each precision is measured against:
    // - float32 is held to ltx-core's float32 inside ltx-core's own float32-against-float64 gap, the order floor: the
    //   condition tokens amplify a block-0 difference of 1e-9 by five orders over the late blocks in either framework;
    // - bfloat16 is held to the float64 truth inside ltx-core's own bfloat16 gap to it, and on the text-to-video row to
    //   diffusers' float32 inside diffusers' own bfloat16 gap to it (`run_reference.py ltx23_distilled11_diffusers`).
    //   The two references round bfloat16 at different places and sit 0.0069 apart on video, so neither one's
    //   bfloat16 is a target: each precision's rounding error is independent, and the gaps between two of them add.
    func testTheDistilled11TransformerMatchesLTXCoreAtItsReleasedWeights() throws {
        guard let dev = config["IK_VAL_LTX2_3"], let root = config["IK_VAL_LTX2_3_1_1_FILES"] else {
            throw XCTSkip("set IK_VAL_LTX2_3 and IK_VAL_LTX2_3_1_1_FILES")
        }
        let file = URL(fileURLWithPath: root).appendingPathComponent(NFKMLXLTX2Variant.ltx23Distilled11.transformerFile!)
        guard FileManager.default.fileExists(atPath: file.path) else { throw XCTSkip("\(file.lastPathComponent) is not downloaded") }
        let r = try record("IK_PARITY_LTX23_DISTILLED11_REAL", oracle: "ltx23_distilled11_real --checkpoint <IK_VAL_LTX2_3_1_1_FILES>")
        let d = try record("IK_PARITY_LTX23_DISTILLED11_DIFFUSERS",
                           oracle: "ltx23_distilled11_diffusers --checkpoint <IK_VAL_LTX2_3_1_1_FILES>")
        let configuration = try NFKMLXLTX2TransformerNet.configuration(
            fromHuggingFace: URL(fileURLWithPath: dev).appendingPathComponent("transformer/config.json"))
        XCTAssertEqual(try XCTUnwrap(r["foreign"]).item(Int32.self), 258, "the embeddings connectors, which connectors/ holds")
        let grid = try XCTUnwrap(r["grid"]).asArray(Int32.self).map(Int.init)
        let video = try XCTUnwrap(r["video"]), audio = try XCTUnwrap(r["audio"])
        let timestep = try XCTUnwrap(r["timestep"]) * 1000, audioTimestep = try XCTUnwrap(r["audio_timestep"]) * 1000
        let sigma = try XCTUnwrap(r["sigma"]) * 1000
        let text = try XCTUnwrap(r["text"]), audioText = try XCTUnwrap(r["audio_text"])
        func row(_ key: String, _ row: Int) throws -> MLXArray { try XCTUnwrap(r[key])[row ..< row + 1] }
        func gap(_ a: MLXArray, _ b: MLXArray) -> Double { 1 - cosine(a, b) }
        let names = ["text-to-video", "image-conditioned"]

        for (tag, precision) in [("f32", NFKMLXWeightPrecision.float32), ("bf16", .checkpoint)] {
            let net = NFKMLXLTX2TransformerNet(configuration)
            try NFKMLXLTX2TransformerNet.loadWeights(into: net, from: file, precision: precision,
                                                     streamed: Set(0 ..< configuration.numLayers),
                                                     rename: NFKMLXLTX2TransformerNet.singleFileModuleKey)
            let dtype = net.computeType
            XCTAssertEqual(dtype, tag == "f32" ? .float32 : .bfloat16)
            // The observer sees the first pass, so the image-conditioned row runs first.
            let order = [1, 0]
            let passes = order.map { row in
                NFKMLXLTX2Pass(video: video[row ..< row + 1].asType(dtype), audio: audio[row ..< row + 1].asType(dtype),
                               text: text[row ..< row + 1].asType(dtype), audioText: audioText[row ..< row + 1].asType(dtype),
                               timestep: timestep[row ..< row + 1], audioTimestep: audioTimestep[row ..< row + 1],
                               sigma: sigma[row ..< row + 1])
            }
            var blocks = [String]()
            if tag == "f32" {
                net.blockObserver = { [self] index, video, audio in
                    guard let expected = r["block\(index).video"], let expectedAudio = r["block\(index).audio"] else { return }
                    blocks.append("\(index) \(cosine(video, expected[1 ..< 2])) / \(cosine(audio, expectedAudio[1 ..< 2]))")
                }
            }
            let outputs = net.predictions(passes, frames: grid[0], height: grid[1], width: grid[2],
                                          audioFrames: audio.dim(1), fps: 24, gatesReadCrossSigma: true)
            eval(outputs.flatMap { [$0.video, $0.audio] })
            try net.verifyStream()
            net.blockObserver = nil
            if !blocks.isEmpty {
                print("VALIDATION PARITY ltx2-23-distilled-1.1-real-blocks image-conditioned (video / audio): "
                      + blocks.joined(separator: "; "))
            }
            for (index, name) in names.enumerated() {
                let output = outputs[order.firstIndex(of: index)!]
                for (stream, mine) in [("video", output.video), ("audio", output.audio)] {
                    let reference = try row("\(tag).\(stream)", index), truth = try row("f64.\(stream)", index)
                    let floor = gap(reference, truth)
                    let ours = (reference: gap(mine, reference), truth: gap(mine, truth))
                    print("VALIDATION PARITY ltx2-23-distilled-1.1-real-\(tag) \(name) \(stream): \(1 - ours.reference) "
                          + "against ltx-core, \(1 - ours.truth) against float64; ltx-core's own \(1 - floor)")
                    if tag == "f32" {
                        XCTAssertLessThan(ours.reference, floor, "\(name) \(stream): inside ltx-core's float32 order floor")
                    } else {
                        XCTAssertLessThan(ours.truth, floor, "\(name) \(stream): at least as close to float64 as ltx-core's bfloat16")
                    }
                }
            }
            if tag == "bf16" {
                for stream in ["video", "audio"] {
                    let mine = stream == "video" ? outputs[order.firstIndex(of: 0)!].video : outputs[order.firstIndex(of: 0)!].audio
                    let diffusers = try XCTUnwrap(d["diffusers.bf16.\(stream)"])
                    let diffusersTruth = try XCTUnwrap(d["diffusers.f32.\(stream)"])
                    let diffusersFloor = gap(diffusers, diffusersTruth)
                    let referencesApart = gap(diffusers, try row("bf16.\(stream)", 0))
                    print("VALIDATION PARITY ltx2-23-distilled-1.1-real-bf16 text-to-video \(stream): \(1 - gap(mine, diffusersTruth)) "
                          + "against diffusers' float32, diffusers' bfloat16 \(1 - diffusersFloor); \(1 - gap(mine, diffusers)) "
                          + "against diffusers' bfloat16; diffusers against ltx-core \(1 - referencesApart)")
                    XCTAssertLessThan(gap(mine, diffusersTruth), diffusersFloor,
                                      "\(stream): at least as close to diffusers' float32 as diffusers' bfloat16")
                }
            } else {
                for stream in ["video", "audio"] {
                    let diffusers = try XCTUnwrap(d["diffusers.f32.\(stream)"])
                    print("VALIDATION PARITY ltx2-23-distilled-1.1-real-f32 diffusers against ltx-core, text-to-video \(stream): "
                          + "\(cosine(diffusers, try row("f32.\(stream)", 0)))")
                }
            }
            NFKMLXGPU.clearCache()
        }
    }
}
