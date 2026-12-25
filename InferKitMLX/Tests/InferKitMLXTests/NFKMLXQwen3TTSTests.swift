//
//  NFKMLXQwen3TTSTests.swift
//  InferKitMLXTests
//
//  Qwen3-TTS 12 Hz (QwenLM/Qwen3-TTS @022e286b). The talker, the code predictor, the speaker encoder, and
//  the prompt the reference's `generate` assembles are measured at a tiny random configuration
//  (`run_reference.py qwen3tts`): each prompt branch's prefill and trailing text rows, a greedy run's codes
//  and logits, and a sampled run replayed by teacher forcing. The 12 Hz speech tokenizer is measured at
//  its released float32 weights (`run_reference.py qwen3tts_codec`).
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXQwen3TTSTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func cosine(_ mine: MLXArray, _ reference: MLXArray) -> Double {
        eval(mine)
        let a = mine.asType(.float32).reshaped([-1]).asArray(Float.self)
        let b = reference.asType(.float32).reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(a.count, b.count, "element counts differ")
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0 ..< min(a.count, b.count) {
            let x = Double(a[i]), y = Double(b[i])
            dot += x * y; na += x * x; nb += y * y
        }
        return dot / ((na * nb).squareRoot() + 1e-300)
    }

    private func rows(_ codes: MLXArray) -> [[Int32]] {
        (0 ..< codes.dim(0)).map { codes[$0].asType(.int32).asArray(Int32.self) }
    }

    private func ids(_ array: MLXArray?) -> [Int32]? {
        array.map { $0.asType(.int32).asArray(Int32.self) }
    }

    // MARK: Configuration and sampling

    func testConfigurationReadsTheReleaseLayout() throws {
        try requireMLXRuntime()
        let json: [String: Any] = [
            "tts_model_type": "custom_voice", "im_start_token_id": 151644, "tts_pad_token_id": 151671,
            "talker_config": [
                "hidden_size": 2048, "num_hidden_layers": 28, "num_attention_heads": 16, "num_key_value_heads": 8,
                "head_dim": 128, "intermediate_size": 6144, "vocab_size": 3072, "text_hidden_size": 2048,
                "text_vocab_size": 151936, "num_code_groups": 16, "rope_theta": 1_000_000, "rms_norm_eps": 1e-6,
                "rope_scaling": ["interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default"],
                "codec_language_id": ["Chinese": 2055, "beijing_dialect": 2074],
                "spk_id": ["Dylan": 2878, "ryan": 3061], "spk_is_dialect": ["dylan": "beijing_dialect", "ryan": false],
                "code_predictor_config": ["hidden_size": 1024, "num_hidden_layers": 5, "num_attention_heads": 16,
                                          "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 3072,
                                          "vocab_size": 2048],
            ],
        ]
        let c = try NFKMLXQwen3TTSConfiguration.configuration(data: JSONSerialization.data(withJSONObject: json))
        XCTAssertEqual(c.variant, .customVoice)
        XCTAssertNil(c.speakerEncoder)
        XCTAssertEqual(c.talker.hiddenSize, 2048)
        XCTAssertTrue(c.talker.normalizesQueryAndKey)
        XCTAssertEqual(c.codePredictor.layerCount, 5)
        XCTAssertEqual(c.speakers["dylan"], 2878)
        XCTAssertEqual(c.languages["chinese"], 2055)
        XCTAssertEqual(c.speakerDialects, ["dylan": "beijing_dialect"])
        let net = NFKMLXQwen3TTSNet(c)
        XCTAssertNotNil(net.talker.codePredictor.projection, "a narrower predictor reads through a projection")

        var scaled = json
        var talker = json["talker_config"] as! [String: Any]
        talker["rope_scaling"] = ["rope_type": "yarn", "factor": 4]
        scaled["talker_config"] = talker
        XCTAssertThrowsError(try NFKMLXQwen3TTSConfiguration.configuration(data: JSONSerialization.data(withJSONObject: scaled)))
    }

    /// The configuration of a published release: its variant and size tag.
    private static func releaseConfiguration(_ release: NFKMLXQwen3TTSRelease) -> NFKMLXQwen3TTSConfiguration {
        var configuration = NFKMLXQwen3TTSConfiguration()
        switch release {
        case .base0_6B, .base1_7B: configuration.variant = .base
        case .customVoice0_6B, .customVoice1_7B: configuration.variant = .customVoice
        case .voiceDesign1_7B: configuration.variant = .voiceDesign
        }
        configuration.modelSize = release == .base0_6B || release == .customVoice0_6B ? "0b6" : "1b7"
        return configuration
    }

    // Each release's catalog entry lists the parameters and inputs its backend declares.
    func testEachReleaseDeclaresWhatItReadsAndItsCatalogEntryListsIt() throws {
        for release in NFKMLXQwen3TTSRelease.allCases {
            let configuration = Self.releaseConfiguration(release)
            let parameters = NFKMLXQwen3TTS.requestParameterKeys(for: configuration).union([NFKParameterSampleRate])
            let inputs = NFKMLXQwen3TTS.requestInputKeys(for: configuration).union([NFKInputPrompt, NFKInputMessages])
            let entry = try XCTUnwrap(NFKMLXCatalogAudio.entries.first { $0.identifier == release.modelName })
            XCTAssertEqual(Set(entry.parameters.map(\.key)), parameters, release.modelName)
            XCTAssertEqual(Set(entry.inputs.map(\.key)), inputs, release.modelName)
            XCTAssertEqual(Set(entry.outputs.map(\.key)), [NFKOutputAudio, NFKOutputFinishReason], release.modelName)
        }
        let base = NFKMLXQwen3TTS.requestParameterKeys(for: Self.releaseConfiguration(.base0_6B))
        XCTAssertFalse(base.contains(NFKParameterVoice))
        XCTAssertFalse(base.contains(NFKMLXQwen3TTSParameterKey.instruction))
        let small = NFKMLXQwen3TTS.requestParameterKeys(for: Self.releaseConfiguration(.customVoice0_6B))
        XCTAssertTrue(small.contains(NFKParameterVoice))
        XCTAssertFalse(small.contains(NFKMLXQwen3TTSParameterKey.instruction), "the 0.6B release drops an instruction")
        XCTAssertFalse(small.contains(NFKMLXQwen3TTSParameterKey.referenceTranscript))
    }

    func testACustomVoiceRequestWithoutASpeakerTakesTheCatalogsDefault() throws {
        let names = NFKMLXCatalogAudio.qwen3TTSSpeakers.map(\.name).sorted()
        let entry = try XCTUnwrap(NFKMLXCatalogAudio.entries.first {
            $0.identifier == NFKMLXQwen3TTSRelease.customVoice0_6B.modelName
        })
        let voice = try XCTUnwrap(entry.parameters.first { $0.key == NFKParameterVoice })
        XCTAssertEqual(NFKMLXQwen3TTS.speakerName(requested: nil, among: names), voice.defaultValue as? String)
        XCTAssertEqual(NFKMLXQwen3TTS.speakerName(requested: "ryan", among: names), "ryan")
        XCTAssertEqual(NFKMLXQwen3TTS.speakerName(requested: nil, among: ["tester"]), "tester",
                       "a fine-tuned release has its own speaker")
        XCTAssertNil(NFKMLXQwen3TTS.speakerName(requested: nil, among: []))
    }

    func testATopPOutsideItsRangeIsRefused() throws {
        func options(_ topP: Double) throws -> NFKMLXQwen3TTSGenerationOptions {
            let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "hi"], parameters: [NFKParameterTopP: topP])
            return try NFKMLXQwen3TTS.options(for: request, over: NFKMLXQwen3TTSGenerationOptions())
        }
        for value in [0, -0.5, 1.5, Double.nan] {
            XCTAssertThrowsError(try options(value), "\(value)") { error in
                XCTAssertTrue(error.localizedDescription.contains(NFKParameterTopP), error.localizedDescription)
            }
        }
        XCTAssertEqual(try options(0.8).topP, 0.8, accuracy: 1e-6)
        XCTAssertEqual(try options(1).topP, 1)
    }

    // With a head of zeros every first code scores alike, so greedy sampling draws the lowest code it may.
    // The end marker is held back for two frames.
    func testTheTalkerReportsWhetherItReachedItsTokenLimit() throws {
        try requireMLXRuntime()
        let data = try JSONSerialization.data(withJSONObject: tinyConfigJSON)
        func run(endMarker: Int32, limit: Int) throws -> (frames: [[Int32]], reachedLimit: Bool) {
            var configuration = try NFKMLXQwen3TTSConfiguration.configuration(data: data)
            configuration.codecEos = endMarker
            let net = NFKMLXQwen3TTSNet(configuration)
            let head = MLXArray.zeros([configuration.talker.vocabularySize, configuration.talker.hiddenSize])
            net.talker.update(parameters: ModuleParameters.unflattened([("codec_head.weight", head)]))
            let voice = NFKMLXQwen3TTSVoice(embedding: MLXArray.zeros([configuration.talker.hiddenSize]))
            let prompt = try net.prompt(role: [151644, 77091, 198], tokens: [9707, 1879], language: "auto", speaker: nil,
                                        instruction: nil, voice: voice, reference: nil, nonStreaming: false)
            var options = NFKMLXQwen3TTSGenerationOptions()
            options.sampling = false
            options.predictorSampling = false
            options.maximumTokens = limit
            return net.frames(prompt, options: options)
        }
        let cut = try run(endMarker: 2150, limit: 3)
        XCTAssertEqual(cut.frames.count, 2)
        XCTAssertTrue(cut.reachedLimit)

        let ended = try run(endMarker: 0, limit: 8)
        XCTAssertEqual(ended.frames.count, 2)
        XCTAssertFalse(ended.reachedLimit)
        XCTAssertFalse(try run(endMarker: 0, limit: 3).reachedLimit, "an end marker on the last step ends the speech")
    }

    func testSamplerFollowsTheTransformersProcessorOrder() {
        var logits = [Float](repeating: 0, count: 8)
        logits[1] = 2; logits[2] = -1; logits[5] = 3; logits[7] = 4
        let penalized = NFKMLXQwen3TTSSampler.processed(logits, history: [1, 2, 1], repetitionPenalty: 2, blocked: [7],
                                                         temperature: nil, topK: 0, topP: 1)
        XCTAssertEqual(penalized[1], 1, "a positive logit is divided")
        XCTAssertEqual(penalized[2], -2, "a negative logit is multiplied")
        XCTAssertEqual(penalized[7], -.infinity)
        var sampler = NFKMLXQwen3TTSSampler(seed: 1)
        XCTAssertEqual(sampler.draw(penalized, sampling: false), 5)
        let narrowed = NFKMLXQwen3TTSSampler.processed(logits, history: [], repetitionPenalty: 1, blocked: [],
                                                        temperature: 0.5, topK: 2, topP: 1)
        XCTAssertEqual(narrowed.filter { $0 > -.infinity }.count, 2)
        XCTAssertEqual(narrowed[7], 8)
        let nucleus = NFKMLXQwen3TTSSampler.processed(logits, history: [], repetitionPenalty: 1, blocked: [],
                                                       temperature: 1, topK: 0, topP: 0.5)
        XCTAssertEqual(nucleus.filter { $0 > -.infinity }.count, 1, "the top token alone holds over half the mass")
        for _ in 0 ..< 20 {
            XCTAssertTrue([5, 7].contains(sampler.draw(narrowed, sampling: true)))
        }
    }

    func testSanitizedRenamesTheSpeakerEncoderBlocks() throws {
        try requireMLXRuntime()
        let weights: [String: MLXArray] = [
            "speaker_encoder.blocks.0.conv.weight": MLXArray.zeros([32, 128, 5]),
            "speaker_encoder.blocks.2.tdnn1.conv.weight": MLXArray.zeros([32, 32, 1]),
            "speaker_encoder.fc.bias": MLXArray.zeros([64]),
            "talker.codec_head.weight": MLXArray.zeros([3072, 64]),
        ]
        let renamed = Dictionary(uniqueKeysWithValues: NFKMLXQwen3TTSNet.sanitized(weights))
        XCTAssertEqual(renamed["speaker_encoder.input_block.conv.weight"]?.shape, [32, 5, 128])
        XCTAssertEqual(renamed["speaker_encoder.blocks.1.tdnn1.conv.weight"]?.shape, [32, 1, 32])
        XCTAssertNotNil(renamed["speaker_encoder.fc.bias"])
        XCTAssertEqual(renamed["talker.codec_head.weight"]?.shape, [3072, 64])
    }

    func testReflectPaddingRepeatsNoEdgeFrame() throws {
        try requireMLXRuntime()
        let x = MLXArray((0 ..< 5).map { Float($0) }).reshaped([1, 5, 1])
        let padded = nfkQwen3TTSReflected(x, pad: 2).reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(padded, [2, 1, 0, 1, 2, 3, 4, 3, 2])
    }

    // MARK: Tiny parity

    private struct Scenario {
        let name: String
        let language: String
        var speaker: String?
        var xvector = false
        var icl = false
        let nonStreaming: Bool
    }

    private let scenarios = [
        Scenario(name: "voice", language: "chinese", speaker: "beta", nonStreaming: true),
        Scenario(name: "xvector", language: "english", xvector: true, nonStreaming: false),
        Scenario(name: "icl", language: "english", icl: true, nonStreaming: false),
        Scenario(name: "icl_pad", language: "auto", icl: true, nonStreaming: false),
        Scenario(name: "icl_ns", language: "english", icl: true, nonStreaming: true),
    ]

    private func prompt(_ net: NFKMLXQwen3TTSNet, _ s: Scenario, record: [String: MLXArray],
                        speaker: String?? = nil) throws -> NFKMLXQwen3TTSPrompt {
        let input = ids(record["\(s.name).input_ids"])!
        var voice: NFKMLXQwen3TTSVoice?
        if s.xvector || s.icl {
            voice = NFKMLXQwen3TTSVoice(embedding: record["speaker.xvector"]!,
                                        codes: s.icl ? record["\(s.name).ref_code"] : nil, transcript: s.icl ? "-" : nil)
        }
        let reference = ids(record["\(s.name).ref_ids"]).map { Array($0[3 ..< ($0.count - 2)]) }
        return try net.prompt(role: Array(input[0 ..< 3]), tokens: Array(input[3 ..< (input.count - 5)]),
                              language: s.language, speaker: speaker ?? s.speaker,
                              instruction: ids(record["\(s.name).instruct_ids"]), voice: voice, reference: reference,
                              nonStreaming: s.nonStreaming)
    }

    func testTinyPromptGenerationAndSpeakerParityAgainstTheReference() throws {
        try requireMLXRuntime()
        guard let recordPath = NFKMLXValidationConfig.environment["IK_PARITY_QWEN3TTS_TINY"] else {
            throw XCTSkip("set IK_PARITY_QWEN3TTS_TINY (run_reference.py qwen3tts)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: recordPath)).arrays
        let configJSON = Data(record["config_json"]!.asArray(UInt8.self))
        let configuration = try NFKMLXQwen3TTSConfiguration.configuration(data: configJSON)
        XCTAssertNotNil(configuration.speakerEncoder)
        let net = NFKMLXQwen3TTSNet(configuration)
        var released = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix("w::") {
            released[String(key.dropFirst(3))] = value
        }
        try NFKMLXWeights.apply(NFKMLXQwen3TTSNet.sanitized(released), to: net)
        eval(net)

        let bar = 0.9999999999
        func check(_ mine: MLXArray, _ key: String) {
            let similarity = cosine(mine, record[key]!)
            print("SEAM qwen3tts \(key): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, bar, "\(key) diverges")
        }

        let wave = record["speaker.wave"]!.asArray(Float.self)
        check(NFKMLXQwen3TTSSpeakerMel.features(wave), "speaker.mel")
        check(try net.speakerEmbedding(samples: wave), "speaker.xvector")

        var greedy = NFKMLXQwen3TTSGenerationOptions()
        greedy.sampling = false
        greedy.predictorSampling = false
        greedy.maximumTokens = 6
        for s in scenarios {
            let p = try prompt(net, s, record: record)
            check(p.prefill[0], "\(s.name).prefill")
            check(p.trailing[0], "\(s.name).trailing")

            let produced = net.generateCodes(p, options: greedy)
            XCTAssertEqual(produced, rows(record["\(s.name).greedy.codes"]!), "\(s.name) greedy codes")
            check(net.talkerLogits(p, frames: rows(record["\(s.name).greedy.codes"]!)), "\(s.name).greedy.logits")

            let sampled = rows(record["\(s.name).sampled.codes"]!)
            check(net.talkerLogits(p, frames: sampled), "\(s.name).sampled.logits")
            let hidden = net.emittingHidden(p, frames: sampled)
            check(net.predictorLogits(hidden: hidden, frames: sampled), "\(s.name).sampled.predictor")
        }

        // Controls: each mechanism the record depends on, removed, falls below the bar.
        let voice = scenarios[0]
        let undialected = try prompt(net, voice, record: record, speaker: .some("alpha"))
        let control1 = cosine(undialected.prefill[0], record["voice.prefill"]!)
        print("CONTROL qwen3tts another speaker without a dialect: cosine \(control1)")
        XCTAssertLessThan(control1, bar)

        let streaming = scenarios[1]
        let p = try prompt(net, streaming, record: record)
        let sampled = rows(record["xvector.sampled.codes"]!)
        let untrailed = NFKMLXQwen3TTSPrompt(prefill: p.prefill, trailing: p.pad, pad: p.pad)
        let control2 = cosine(net.talkerLogits(untrailed, frames: sampled), record["xvector.sampled.logits"]!)
        print("CONTROL qwen3tts streaming text left out of the frames: cosine \(control2)")
        XCTAssertLessThan(control2, bar)

        let firstOnly = sampled.map { [$0[0]] + Array(repeating: Int32(0), count: 15) }
        let control3 = cosine(net.talkerLogits(p, frames: firstOnly)[1...], record["xvector.sampled.logits"]![1...])
        print("CONTROL qwen3tts frames embedded with other residual codes: cosine \(control3)")
        XCTAssertLessThan(control3, bar)
    }

    // MARK: Fine-tuning

    /// A tiny Base configuration in the release's `config.json` layout.
    private let tinyConfigJSON: [String: Any] = [
        "tts_model_type": "base", "tts_model_size": "tiny",
        "speaker_encoder_config": ["enc_dim": 64, "enc_channels": [32, 32, 32, 32, 96], "enc_attention_channels": 16,
                                   "enc_res2net_scale": 4, "enc_se_channels": 16],
        "talker_config": [
            "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "intermediate_size": 128, "vocab_size": 3072, "text_vocab_size": 151936,
            "text_hidden_size": 32, "num_code_groups": 16,
            "code_predictor_config": ["hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
                                      "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 64,
                                      "vocab_size": 2048],
        ],
    ]

    func testFineTuneObjectiveMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let recordPath = NFKMLXValidationConfig.environment["IK_PARITY_QWEN3TTS_LOSS"] else {
            throw XCTSkip("set IK_PARITY_QWEN3TTS_LOSS (run_reference.py qwen3tts_loss)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: recordPath)).arrays
        let configuration = try NFKMLXQwen3TTSConfiguration.configuration(data: Data(record["config_json"]!.asArray(UInt8.self)))
        let net = NFKMLXQwen3TTSNet(configuration)
        var released = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix("w::") {
            released[String(key.dropFirst(3))] = value
        }
        try NFKMLXWeights.apply(NFKMLXQwen3TTSNet.sanitized(released), to: net)

        let example = NFKMLXQwen3TTSTrainingExample(tokens: ids(record["tokens"])!, codes: record["codes"]!,
                                                    speaker: record["speaker"]!)
        let arrays = example.arrays(configuration)
        XCTAssertEqual(ids(arrays[0]), ids(record["layout.text_ids"]), "the text channel is the dataset's")
        let codec = ids(arrays[1])!, expected = ids(record["layout.codec_ids"])!
        XCTAssertEqual(codec, expected, "the codec channel is the dataset's")

        let loss = net.fineTuneLoss(arrays).item(Float.self)
        let reference = record["loss"]!.item(Float.self)
        let shipped = record["shipped.loss"]!.item(Float.self)
        print("SEAM qwen3tts-loss: \(loss) against \(reference); shipped \(shipped)")
        XCTAssertEqual(loss, reference, accuracy: 1e-5 * abs(reference))
        XCTAssertGreaterThan(abs(shipped - reference), 1e-2, "the shipped objective is a distinguishable control")
    }

    func testFineTuneSavesACustomVoiceReleaseThatReloads() throws {
        try requireMLXRuntime()
        let configData = try JSONSerialization.data(withJSONObject: tinyConfigJSON)
        let configuration = try NFKMLXQwen3TTSConfiguration.configuration(data: configData)
        let net = NFKMLXQwen3TTSNet(configuration)
        MLXRandom.seed(3)
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("qwen3tts-base-\(UUID().uuidString)")
        let output = FileManager.default.temporaryDirectory.appendingPathComponent("qwen3tts-voice-\(UUID().uuidString)")
        defer {
            try? FileManager.default.removeItem(at: base)
            try? FileManager.default.removeItem(at: output)
        }
        try FileManager.default.createDirectory(at: base.appendingPathComponent("speech_tokenizer"),
                                                withIntermediateDirectories: true)
        try configData.write(to: base.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: base.appendingPathComponent("speech_tokenizer/config.json"))

        let speaker = MLXRandom.normal([64])
        let example = NFKMLXQwen3TTSTrainingExample(tokens: [151644, 77091, 198, 1200, 1300, 1400],
                                                    codes: MLXRandom.randInt(low: 0, high: 2048, [4, 16]).asType(.int32),
                                                    speaker: speaker)
        let before = net.fineTuneLoss(example.arrays(configuration)).item(Float.self)
        let frozen = try XCTUnwrap(net.speakerEncoder).parameters().flattened().map { ($0.0, $0.1 + 0) }
        let firstLayer = net.talker.parameters().flattened().filter { $0.0.hasPrefix("model.layers.0.") }.map { ($0.0, $0.1 + 0) }
        eval(frozen.map(\.1) + firstLayer.map(\.1))
        let losses = try NFKMLXQwen3TTS.fineTune(net, examples: { _ in example }, steps: 6, learningRate: 1e-3,
                                                 accumulationSteps: 1)
        XCTAssertEqual(losses.count, 6)
        let after = net.fineTuneLoss(example.arrays(configuration)).item(Float.self)
        XCTAssertLessThan(after, before, "training lowers the objective on its own utterance")
        let encoderNow = Dictionary(uniqueKeysWithValues: net.speakerEncoder!.parameters().flattened())
        for (key, value) in frozen {
            XCTAssertEqual(abs(encoderNow[key]! - value).max().item(Float.self), 0, "the frozen speaker encoder's \(key) moved")
        }
        let talkerNow = Dictionary(uniqueKeysWithValues: net.talker.parameters().flattened())
        XCTAssertTrue(firstLayer.allSatisfy { abs(talkerNow[$0.0]! - $0.1).max().item(Float.self) > 0 },
                      "every weight of the talker's first layer moves")

        try NFKMLXQwen3TTS.saveCustomVoice(net, speakerName: "tester", speaker: speaker, baseDirectoryURL: base,
                                           to: output)
        XCTAssertTrue(FileManager.default.fileExists(atPath: output.appendingPathComponent("speech_tokenizer/config.json").path))
        let reloadedConfiguration = try NFKMLXQwen3TTSConfiguration.configuration(
            contentsOf: output.appendingPathComponent("config.json"))
        XCTAssertEqual(reloadedConfiguration.variant, .customVoice)
        XCTAssertEqual(reloadedConfiguration.speakers["tester"], Int32(NFKMLXQwen3TTS.fineTunedSpeakerRow))
        let saved = try NFKMLXWeights.loadCheckpoint(url: output.appendingPathComponent("model.safetensors")).arrays
        XCTAssertFalse(saved.keys.contains { $0.hasPrefix("speaker_encoder") })
        let reloaded = try NFKMLXQwen3TTS.network(directoryURL: output)
        XCTAssertNil(reloaded.speakerEncoder)

        let row = reloaded.talker.model.codecEmbedding.weight[NFKMLXQwen3TTS.fineTunedSpeakerRow]
        XCTAssertEqual(abs(row - speaker).max().item(Float.self), 0, "the speaker's x-vector is its codec row")
        let prompt = try reloaded.prompt(role: [151644, 77091, 198], tokens: [1200, 1300], language: "auto",
                                         speaker: "tester", instruction: nil, voice: nil, reference: nil, nonStreaming: true)
        let trained = try net.prompt(role: [151644, 77091, 198], tokens: [1200, 1300], language: "auto", speaker: nil,
                                     instruction: nil, voice: NFKMLXQwen3TTSVoice(embedding: speaker), reference: nil,
                                     nonStreaming: true)
        XCTAssertEqual(abs(prompt.prefill - trained.prefill).max().item(Float.self), 0,
                       "the named speaker reads as the cloned x-vector did")
        let frames = [[Int32]](repeating: Array(repeating: 7, count: 16), count: 2)
        XCTAssertEqual(abs(reloaded.talkerLogits(prompt, frames: frames) - net.talkerLogits(trained, frames: frames))
                        .max().item(Float.self), 0, "the reloaded talker computes what the trained one does")
    }

    func testACustomVoiceSaveInsideItsBaseIsRefusedAndASaveIntoTheBaseReplacesItInPlace() throws {
        try requireMLXRuntime()
        let configData = try JSONSerialization.data(withJSONObject: tinyConfigJSON)
        let net = NFKMLXQwen3TTSNet(try NFKMLXQwen3TTSConfiguration.configuration(data: configData))
        let manager = FileManager.default
        let base = manager.temporaryDirectory.appendingPathComponent("qwen3tts-base-\(UUID().uuidString)")
        addTeardownBlock { try? manager.removeItem(at: base) }
        try manager.createDirectory(at: base.appendingPathComponent("speech_tokenizer"), withIntermediateDirectories: true)
        try configData.write(to: base.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: base.appendingPathComponent("speech_tokenizer/config.json"))
        let before = try manager.subpathsOfDirectory(atPath: base.path).sorted()
        let speaker = MLXRandom.normal([64])

        for directory in [base.appendingPathComponent("voice"), base.appendingPathComponent("speech_tokenizer/voice")] {
            XCTAssertThrowsError(try NFKMLXQwen3TTS.saveCustomVoice(net, speakerName: "tester", speaker: speaker,
                                                                    baseDirectoryURL: base, to: directory)) { error in
                guard case NFKMLXError.checkpointNotWritable = error else {
                    return XCTFail("\(error)")
                }
            }
        }
        XCTAssertEqual(try manager.subpathsOfDirectory(atPath: base.path).sorted(), before)
        XCTAssertEqual(try Data(contentsOf: base.appendingPathComponent("config.json")), configData)

        try NFKMLXQwen3TTS.saveCustomVoice(net, speakerName: "tester", speaker: speaker, baseDirectoryURL: base, to: base)
        XCTAssertEqual(try manager.subpathsOfDirectory(atPath: base.path).sorted(), (before + ["model.safetensors"]).sorted())
        let saved = try NFKMLXQwen3TTSConfiguration.configuration(contentsOf: base.appendingPathComponent("config.json"))
        XCTAssertEqual(saved.variant, .customVoice)
        XCTAssertEqual(saved.speakers["tester"], Int32(NFKMLXQwen3TTS.fineTunedSpeakerRow))
        let reloaded = try NFKMLXQwen3TTS.network(directoryURL: base)
        XCTAssertNil(reloaded.speakerEncoder)
        let row = reloaded.talker.model.codecEmbedding.weight[NFKMLXQwen3TTS.fineTunedSpeakerRow]
        XCTAssertEqual(abs(row - speaker).max().item(Float.self), 0, "the speaker's x-vector is its codec row")
    }

    func testReleasedFineTuneSavesACustomVoiceTheFactoryRuns() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        guard let release = env["IK_VAL_QWEN3TTS_06B_BASE"], let audio = env["IK_VAL_AUDIO"] ?? env["IK_SPEECH_WAV"] else {
            throw XCTSkip("set IK_VAL_QWEN3TTS_06B_BASE and IK_VAL_AUDIO")
        }
        let baseURL = URL(fileURLWithPath: release)
        let model = try NFKMLXQwen3TTS.load(directoryURL: baseURL, precision: .float32)
        let wave = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: URL(fileURLWithPath: audio))))
        let samples = NFKMLXQwen3TTS.resampled(wave.samples, from: wave.sampleRate)
        let speaker = try model.net.speakerEmbedding(samples: samples)
        let example = try model.trainingExample(text: "The quick brown fox jumps over the lazy dog.", samples: samples,
                                                speaker: speaker)
        let losses = try NFKMLXQwen3TTS.fineTune(model.net, examples: { _ in example }, steps: 1, accumulationSteps: 1)
        XCTAssertTrue(losses.allSatisfy(\.isFinite))

        let output = FileManager.default.temporaryDirectory.appendingPathComponent("qwen3tts-voice-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: output) }
        try NFKMLXQwen3TTS.saveCustomVoice(model.net, speakerName: "tester", speaker: speaker, baseDirectoryURL: baseURL,
                                           to: output)
        let backend = try NFKMLXQwen3TTS.backend(directoryURL: output)
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "Hello there."],
                                          parameters: [NFKParameterVoice: "tester", NFKParameterTemperature: 0,
                                                       NFKParameterMaxTokens: 8])
        let result = try backend.runInference(for: request)
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        XCTAssertGreaterThan(asset.durationSeconds, 0)
        XCTAssertEqual(asset.sampleRate, 24000)
    }

    // MARK: Released voice clone

    func testReleasedVoiceCloneAtFloat32MatchesTheFloat32Reference() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        guard let recordPath = env["IK_PARITY_QWEN3TTS_RELEASE_F32"], let release = env["IK_VAL_QWEN3TTS_06B_BASE"] else {
            throw XCTSkip("set IK_PARITY_QWEN3TTS_RELEASE_F32 (run_reference.py qwen3tts_release) and IK_VAL_QWEN3TTS_06B_BASE")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: recordPath)).arrays
        let model = try NFKMLXQwen3TTS.load(directoryURL: URL(fileURLWithPath: release), precision: .float32)
        let net = model.net

        let input = ids(record["text.input_ids"])!
        let (role, tokens) = try model.assistantTokens("A gentle breeze carried the scent of rain across the quiet harbor.")
        XCTAssertEqual(role + tokens, Array(input[0 ..< (input.count - 5)]), "the assistant turn tokenizes as the processor does")
        let referenceIds = ids(record["ref.ref_ids"])!
        let reference = try model.referenceTokens("The quick brown fox jumps over the lazy dog.")
        XCTAssertEqual(reference, Array(referenceIds[3 ..< (referenceIds.count - 2)]))

        let bar = 0.99999
        func check(_ mine: MLXArray, _ key: String) {
            let similarity = cosine(mine, record[key]!)
            print("SEAM qwen3tts-release \(key): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, bar, "\(key) diverges")
        }
        let wave = record["ref.wave24"]!.asArray(Float.self)
        check(try net.speakerEmbedding(samples: wave), "ref.xvector")
        let encoded = model.codec.encoder(MLXArray(wave).reshaped([1, -1]))[0].transposed(1, 0).asType(.int32)
        let expected = record["ref.codes"]!.asType(.int32)
        XCTAssertEqual(encoded.shape, expected.shape)
        let agreement = (encoded .== expected).asType(.float32).mean().item(Float.self)
        print("SEAM qwen3tts-release ref.codes: agreement \(agreement)")
        XCTAssertGreaterThan(agreement, 0.99)

        var greedy = NFKMLXQwen3TTSGenerationOptions()
        greedy.sampling = false
        greedy.predictorSampling = false
        greedy.maximumTokens = 24
        for (name, icl) in [("icl", true), ("xvector", false)] {
            let voice = NFKMLXQwen3TTSVoice(embedding: record["ref.xvector"]!, codes: icl ? record["ref.codes"] : nil,
                                            transcript: icl ? "-" : nil)
            let p = try net.prompt(role: role, tokens: tokens, language: "english", speaker: nil, instruction: nil,
                                   voice: voice, reference: icl ? reference : nil, nonStreaming: false)
            check(p.prefill[0], "\(name).prefill")
            check(p.trailing[0], "\(name).trailing")
            let greedyCodes = rows(record["\(name).greedy.codes"]!)
            XCTAssertEqual(net.generateCodes(p, options: greedy), greedyCodes, "\(name) greedy codes")
            check(net.talkerLogits(p, frames: greedyCodes), "\(name).greedy.logits")
            let sampled = rows(record["\(name).sampled.codes"]!)
            check(net.talkerLogits(p, frames: sampled), "\(name).sampled.logits")
            check(net.predictorLogits(hidden: net.emittingHidden(p, frames: sampled), frames: sampled),
                  "\(name).sampled.predictor")
        }
    }

    // MARK: Released codec

    func testReleasedCodecMatchesTheFloat32Reference() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        guard let recordPath = env["IK_PARITY_QWEN3TTS_CODEC"], let release = env["IK_VAL_QWEN3TTS_06B_BASE"] else {
            throw XCTSkip("set IK_PARITY_QWEN3TTS_CODEC (run_reference.py qwen3tts_codec) and IK_VAL_QWEN3TTS_06B_BASE")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: recordPath)).arrays
        let codec = try NFKMLXQwen3TTSCodec.load(
            directoryURL: URL(fileURLWithPath: release).appendingPathComponent("speech_tokenizer"))

        func check(_ mine: MLXArray, _ key: String, bar: Double) {
            let similarity = cosine(mine, record[key]!)
            print("SEAM qwen3tts-codec \(key): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, bar, "\(key) diverges")
        }
        let codes = record["decode.codes"]!.asType(.int32).expandedDimensions(axis: 0)
        let decoder = codec.decoder
        check(decoder.inputConvolution(decoder.semantic(codes[0..., 0 ..< 1]) + decoder.acoustic(codes[0..., 1...]))[0],
              "decode.convolved", bar: 0.99999)
        check(decoder.latent(codes)[0], "decode.latent", bar: 0.99999)
        check(codec.decoder(codes)[0], "decode.wave", bar: 0.9999)
        check(codec.decoder.chunkedDecode(codes, chunk: 16, context: 5)[0], "chunked.wave", bar: 0.9999)

        let wave = record["encode.wave"]!.reshaped([1, -1])
        let encoded = codec.encoder(wave)[0].transposed(1, 0).asType(.int32)
        let expected = record["encode.codes"]!.asType(.int32)
        XCTAssertEqual(encoded.shape, expected.shape)
        let agreement = (encoded .== expected).asType(.float32).mean().item(Float.self)
        print("SEAM qwen3tts-codec encode.codes: agreement \(agreement)")
        XCTAssertEqual(rows(encoded.transposed(1, 0))[0], rows(expected.transposed(1, 0))[0],
                       "the first codebook matches exactly")
        XCTAssertGreaterThan(agreement, 0.99)
    }
}
