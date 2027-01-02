//
//  NFKMLXChatterboxTrainingTests.swift
//  InferKitMLXTests
//
//  The T3 recipe of Chatterbox's English and multilingual releases: the objective and every gradient against the
//  reference's `T3.forward` on a tiny random Llama T3 (`run_reference.py chatterbox_loss`,
//  IK_PARITY_CHATTERBOX_LOSS), with the reference's own `T3.loss` as a control; the freezing policy; the release
//  directory a save writes; and the released English T3 trained, saved, and reloaded through the package's factories.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
@testable import InferKitMLX

final class NFKMLXChatterboxTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        for directory in directories {
            try? FileManager.default.removeItem(at: directory)
        }
        directories = []
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: - Fixtures

    private let english = "t3_cfg.safetensors"
    private let multilingual = "t3_mtl23ls_v3.safetensors"

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("chatterbox-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    /// A directory holding `files`, each with its own name as its content.
    private func release(_ files: [String]) throws -> URL {
        let directory = try scratchDirectory()
        for file in files {
            try Data(file.utf8).write(to: directory.appendingPathComponent(file))
        }
        return directory
    }

    private func exists(_ name: String, in directory: URL) -> Bool {
        FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path)
    }

    private func ints(_ array: MLXArray) -> [Int] {
        array.asType(.int32).asArray(Int32.self).map(Int.init)
    }

    private func tinyNet(seed: UInt64 = 5) -> NFKMLXT3Net {
        NFKMLXRandom.seed(seed)
        let net = NFKMLXT3Net(.tiny)
        // `flattened` is sorted; a dictionary's own order differs between two equal networks, and the draws with it.
        net.update(parameters: ModuleParameters.unflattened(net.parameters().flattened().map {
            ($0.0, 0.1 * MLXRandom.normal($0.1.shape))
        }))
        eval(net.parameters())
        return net
    }

    private func example(speech: [Int] = [300, 301, 4299, 12, 6000]) -> NFKMLXChatterboxTrainingExample {
        let speaker = MLXArray((0 ..< 8).map { Float($0) / 8 - 0.4 })
        return NFKMLXChatterboxTrainingExample(speakerEmbedding: speaker, promptTokens: [5, 900, 17],
                                               textTokens: [255, 12, 40, 7, 99, 0], speechTokens: speech)
    }

    private func loss(_ net: NFKMLXT3Net, _ example: NFKMLXChatterboxTrainingExample) -> Float {
        net.fineTuneLoss(example.arrays(net.configuration)).item(Float.self)
    }

    // MARK: - The example

    func testAnExampleFramesItsSpeechCodes() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXT3Configuration.tiny
        configuration.speechPromptLength = 2
        let arrays = example().arrays(configuration)
        XCTAssertEqual(arrays[0].shape, [8])
        XCTAssertEqual(ints(arrays[1]), [5, 900], "the prompt is cut to the length T3 reads")
        XCTAssertEqual(arrays[2].asArray(Float.self), [0.5])
        XCTAssertEqual(ints(arrays[3]), [255, 12, 40, 7, 99, 0])
        XCTAssertEqual(ints(arrays[4]), [6561, 300, 301, 4299, 12, 6000, 6562])
    }

    /// The training pass embeds an utterance as generation does: the condition, the text, and each code at its position.
    func testTheObjectiveReadsTheSequenceGenerationBuilds() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let example = example()
        let condition = net.conditionEmbedding(NFKMLXT3Condition(
            speakerEmbedding: example.speakerEmbedding, promptTokens: example.promptTokens, exaggeration: example.exaggeration))
        var pieces = [net.inputEmbeddings(condition: condition, textTokens: example.textTokens, guidance: false)]
        for (index, code) in example.speechTokens.enumerated() {
            pieces.append(net.speechTokenEmbedding(code, position: index + 1))
        }
        let logits = net.speechLogits(embeddings: concatenated(pieces, axis: 1))[0]
        let first = condition.dim(1) + example.textTokens.count
        let targets = (example.speechTokens + [6562]).map(Int32.init)
        let expected = crossEntropy(logits: logits[first...], targets: MLXArray(targets), reduction: .mean).item(Float.self)
        XCTAssertEqual(loss(net, example), expected, accuracy: 1e-5 * expected)
    }

    // MARK: - The objective

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_CHATTERBOX_LOSS"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_CHATTERBOX_LOSS (run_reference.py chatterbox_loss)")
        }
        return try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
    }

    private func referenceNet(_ record: [String: MLXArray]) throws -> (net: NFKMLXT3Net, arrays: [MLXArray]) {
        var weights = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix("w::") {
            weights[String(key.dropFirst(3))] = value
        }
        let directory = try scratchDirectory()
        let url = directory.appendingPathComponent("tiny.safetensors")
        try MLX.save(arrays: weights, metadata: ["format": "pt"], url: url)
        let net = NFKMLXT3Net(.tiny)
        try NFKMLXChatterbox.loadT3Weights(into: net, from: url)
        let speech = ints(try XCTUnwrap(record["speech"]))
        let example = NFKMLXChatterboxTrainingExample(
            speakerEmbedding: try XCTUnwrap(record["speaker"]), promptTokens: ints(try XCTUnwrap(record["prompt"])),
            exaggeration: try XCTUnwrap(record["exaggeration"]).item(Float.self),
            textTokens: ints(try XCTUnwrap(record["text"])), speechTokens: Array(speech.dropFirst().dropLast()))
        let arrays = example.arrays(net.configuration)
        XCTAssertEqual(ints(arrays[4]), speech, "the framed codes are the reference's")
        return (net, arrays)
    }

    func testTheObjectiveMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        let (net, arrays) = try referenceNet(record)
        func value(_ key: String) throws -> Float { try XCTUnwrap(record[key]).item(Float.self) }

        let (text, speech) = net.losses(arrays, shifted: true)
        let (controlText, controlSpeech) = net.losses(arrays, shifted: false)
        let measured = [("loss_speech", speech), ("loss_text", text), ("control.loss_speech", controlSpeech),
                        ("control.loss_text", controlText)]
        for (key, mine) in measured {
            let theirs = try value(key)
            print("VALIDATION PARITY chatterbox loss: \(key) \(mine.item(Float.self)) against \(theirs)")
            XCTAssertEqual(mine.item(Float.self), theirs, accuracy: 1e-5 * abs(theirs), "\(key) matches the reference")
        }
        XCTAssertGreaterThan(abs(try value("control.loss_speech") - (try value("loss_speech"))), 1e-2,
                             "the unshifted loss is a distinguishable control")
        let both = try value("loss_speech") + 0.5 * (try value("loss_text"))
        XCTAssertEqual(net.fineTuneLoss(arrays, textWeight: 0.5).item(Float.self), both, accuracy: 1e-5 * both)
    }

    func testEveryGradientMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        let (net, arrays) = try referenceNet(record)
        net.unfreeze()
        NFKMLXTrainer.freezeHeldState(of: net)
        for (label, weight) in [("speech", Float(0)), ("both", Float(0.5))] {
            let step = valueAndGrad(model: net) { (net: NFKMLXT3Net, arrays: [MLXArray]) in
                [net.fineTuneLoss(arrays, textWeight: weight)]
            }
            let (_, gradients) = step(net, arrays)
            var compared = 0, floor = 1.0, ratio = 0.0
            for (path, gradient) in gradients.flattened() {
                let name = path.replacingOccurrences(of: "tfmr.model.", with: "tfmr.")
                let mine = gradient.reshaped([-1]).asArray(Float.self).map(Double.init)
                if let idle = record["idle.\(label)::\(name)"] {
                    let bound = 2 * Double(idle.item(Float.self))
                    XCTAssertLessThanOrEqual(mine.map(abs).max() ?? 0, bound, "\(name) is zero up to rounding")
                    compared += 1
                } else if let reference = record["grad.\(label)::\(name)"] {
                    XCTAssertEqual(gradient.shape, reference.shape, name)
                    let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
                    let (dot, a, b) = zip(mine, theirs).reduce((0.0, 0.0, 0.0)) {
                        ($0.0 + $1.0 * $1.1, $0.1 + $1.0 * $1.0, $0.2 + $1.1 * $1.1)
                    }
                    let cosine = dot / (a * b).squareRoot()
                    XCTAssertGreaterThan(cosine, 0.99999, "\(label) \(name)")
                    XCTAssertEqual((a / b).squareRoot(), 1, accuracy: 1e-4, "\(label) \(name) norm")
                    (floor, ratio) = (min(floor, cosine), max(ratio, abs((a / b).squareRoot() - 1)))
                    compared += 1
                } else {
                    XCTAssertEqual(mine.map(abs).max() ?? 0, 0, "the reference's loss does not reach \(name)")
                }
            }
            let recorded = record.keys.filter { $0.hasPrefix("grad.\(label)::") || $0.hasPrefix("idle.\(label)::") }.count
            XCTAssertGreaterThan(recorded, 0)
            XCTAssertEqual(compared, recorded, "every recorded gradient is compared")
            print("VALIDATION PARITY chatterbox loss \(label): \(compared) gradients, cosine floor \(floor), norms within \(ratio)")
        }
    }

    func testThePromptDropoutActsOnTheVoicePromptAlone() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let example = example()
        let arrays = example.arrays(net.configuration)
        func dropped(_ seed: UInt64) -> Float {
            withRandomState(MLXRandom.RandomState(seed: seed)) {
                net.fineTuneLoss(arrays, promptDropout: 0.5).item(Float.self)
            }
        }
        XCTAssertEqual(dropped(3), dropped(3), "one seed draws one mask")
        XCTAssertNotEqual(dropped(3), net.fineTuneLoss(arrays).item(Float.self))

        // With the Perceiver's output projection at zero its attention reaches nothing, so no mask changes the loss.
        let projection = net.conditionEncoder.perceiver.attention.projection
        projection.update(parameters: projection.mapParameters { MLXArray.zeros(like: $0) })
        XCTAssertEqual(dropped(3), net.fineTuneLoss(arrays).item(Float.self))
    }

    // MARK: - Training

    func testLoRATrainsTheDecodersAttentionAloneAndLowersTheLoss() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let sample = example()
        let before = loss(net, sample)
        let snapshot = net.parameters().flattened().map { ($0.0, $0.1 + 0) }
        eval(snapshot.map(\.1))
        let losses = try NFKMLXChatterbox.fineTuneT3(net, examples: { _ in sample }, rank: 4, alpha: 8, promptDropout: 0,
                                                     optimizer: Adam(learningRate: 1e-2), steps: 8, seed: 3)
        XCTAssertEqual(losses.count, 8)
        XCTAssertEqual(losses[0], before, accuracy: 1e-5 * before, "fresh adapters change nothing")
        XCTAssertLessThan(loss(net, sample), before)

        let trainable = net.trainableParameters().flattened().map(\.0)
        XCTAssertEqual(trainable.count, 2 * 2 * net.configuration.decoder.layerCount, "A and B on q and v of each layer")
        XCTAssertTrue(trainable.allSatisfy { $0.hasPrefix("tfmr.model.layers.") && $0.contains(".self_attn.") }, "\(trainable)")
        let now = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, value) in snapshot {
            let current = try XCTUnwrap(now[key], "\(key) is still in the network")
            XCTAssertEqual(abs(current - value).max().item(Float.self), 0, "the frozen \(key) moved")
        }
    }

    func testANilRankTrainsEveryWeightInHalfPrecision() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let sample = example()
        let before = loss(net, sample)
        let speech = net.speechHead.weight + 0
        let speaker = net.conditionEncoder.speaker.weight + 0
        eval(speech, speaker)
        try NFKMLXChatterbox.fineTuneT3(net, examples: { _ in sample }, rank: nil, textWeight: 0.1,
                                        optimizer: Adam(learningRate: 1e-3), steps: 6, precision: .bfloat16, seed: 3)
        XCTAssertLessThan(loss(net, sample), before)
        XCTAssertGreaterThan(abs(net.speechHead.weight - speech).max().item(Float.self), 0)
        XCTAssertGreaterThan(abs(net.conditionEncoder.speaker.weight - speaker).max().item(Float.self), 0)
        XCTAssertEqual(net.speechHead.weight.dtype, .float32)
    }

    func testOneSeedRepeatsARun() throws {
        try requireMLXRuntime()
        let sample = example()
        // At a tenth of their size the norms and the Perceiver's projection leave the prompt too faint to move the loss.
        func net() -> NFKMLXT3Net {
            let net = tinyNet()
            net.update(parameters: ModuleParameters.unflattened(net.parameters().flattened().map { key, value in
                if value.ndim == 1, key.hasSuffix("weight") {
                    return (key, MLXArray.ones(like: value))
                }
                return (key, key.hasSuffix("perceiver.attn.proj_out.weight") ? value * 30 : value)
            }))
            eval(net.parameters())
            return net
        }
        func first(_ seed: UInt64, dropout: Float = NFKMLXChatterbox.referencePromptDropout) throws -> Float {
            try NFKMLXChatterbox.fineTuneT3(net(), examples: { _ in sample }, rank: 4, promptDropout: dropout,
                                            optimizer: Adam(learningRate: 1e-2), steps: 4, seed: seed)[0]
        }
        let (one, again, two) = try (first(1), first(1), first(2))
        let (still, alsoStill) = try (first(1, dropout: 0), first(2, dropout: 0))
        print("chatterbox seeds: \(one), \(again), \(two), without dropout \(still), \(alsoStill)")
        XCTAssertEqual(again, one, accuracy: 1e-5 * one)
        XCTAssertGreaterThan(abs(two - one), 1e-4 * one, "the prompt's dropout is drawn from the seed")
        XCTAssertEqual(alsoStill, still, accuracy: 1e-5 * still, "an adapter starts at nothing, so the dropout alone differs")
    }

    // MARK: - Saving

    func testASavedReleaseReadsBackInTheReferencesLayout() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let names = Set(net.parameters().flattened().map { $0.0.replacingOccurrences(of: "tfmr.model.", with: "tfmr.") })
        let sample = example()
        try NFKMLXChatterbox.fineTuneT3(net, examples: { _ in sample }, rank: 4, optimizer: Adam(learningRate: 1e-2),
                                        steps: 2, seed: 3)
        let trained = loss(net, sample)
        let base = try release(["ve.safetensors", "tokenizer.json", "conds.pt", english, ".hidden"])
        try FileManager.default.createDirectory(at: base.appendingPathComponent("folder"), withIntermediateDirectories: true)
        let output = try scratchDirectory()

        try NFKMLXChatterbox.saveRelease(net, baseDirectoryURL: base, to: output)
        XCTAssertFalse(net.leafModules().flattened().contains { $0.1 is NFKMLXLoRALinear }, "the adapters merged")
        XCTAssertEqual(try String(contentsOf: output.appendingPathComponent("tokenizer.json"), encoding: .utf8), "tokenizer.json")
        XCTAssertTrue(exists("conds.pt", in: output))
        XCTAssertFalse(exists(".hidden", in: output))
        XCTAssertFalse(exists("folder", in: output))
        let saved = output.appendingPathComponent(english)
        XCTAssertEqual(Set(try NFKMLXWeights.loadCheckpoint(url: saved).arrays.keys), names, "the checkpoint's own names")
        XCTAssertEqual(try Data(contentsOf: base.appendingPathComponent(english)), Data(english.utf8), "the base is untouched")

        let reloaded = NFKMLXT3Net(.tiny)
        try NFKMLXChatterbox.loadT3Weights(into: reloaded, from: saved)
        XCTAssertEqual(loss(reloaded, sample), trained, accuracy: 1e-5 * trained)

        try NFKMLXChatterbox.saveRelease(net, baseDirectoryURL: output, to: output)
        try NFKMLXChatterbox.loadT3Weights(into: reloaded, from: saved)
        XCTAssertEqual(loss(reloaded, sample), trained, accuracy: 1e-5 * trained, "a save in place replaces the T3")
    }

    func testASaveRefusesADirectoryTheLoaderWouldMisread() throws {
        try requireMLXRuntime()
        let net = tinyNet()
        let output = try scratchDirectory()
        XCTAssertThrowsError(try NFKMLXChatterbox.saveRelease(net, baseDirectoryURL: try release(["ve.safetensors"]), to: output))
        XCTAssertThrowsError(try NFKMLXChatterbox.saveRelease(net, baseDirectoryURL: try release([multilingual, english]), to: output),
                             "the loader reads the multilingual T3 of a directory that holds both")
        XCTAssertThrowsError(try NFKMLXChatterbox.saveRelease(net, baseDirectoryURL: try release([english]),
                                                              to: try release([multilingual])))
        XCTAssertTrue(try FileManager.default.contentsOfDirectory(atPath: output.path).isEmpty, "a refused save writes nothing")

        var configuration = NFKMLXT3Configuration.tiny
        configuration.textVocabulary = NFKMLXChatterboxTTS.multilingualTextVocabulary
        try NFKMLXChatterbox.saveRelease(NFKMLXT3Net(configuration), baseDirectoryURL: try release([multilingual, english]), to: output)
        XCTAssertTrue(exists(multilingual, in: output))
        XCTAssertFalse(exists(english, in: output))
    }

    func testTheObjectiveCEntryRefusesUnpairedRecordings() throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let options = NFKMLXChatterboxFineTuneOptions()
        for (audio, texts) in [([Data()], [String]()), ([Data](), [String]())] {
            XCTAssertThrowsError(try NFKMLXChatterboxFineTuning.fineTune(
                directoryURL: missing, voice: nil, audio: audio, texts: texts, options: options, outputDirectoryURL: missing)) {
                guard case NFKMLXError.trainingDataMismatch = $0 else {
                    return XCTFail("\($0)")
                }
            }
        }
    }

    // MARK: - The released English T3

    private func releasedDirectory() throws -> URL {
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_CHATTERBOX"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_CHATTERBOX (the release directory)")
        }
        return URL(fileURLWithPath: path)
    }

    /// The release scores the reference's own sampled codes far better one position ahead than in place, so it was
    /// trained on the next token.
    func testTheReleasedT3PredictsTheNextCode() throws {
        try requireMLXRuntime()
        let directory = try releasedDirectory()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_CHATTERBOX_T3"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_CHATTERBOX_T3 (run_reference.py chatterbox_t3)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
        let net = try NFKMLXChatterbox.makeT3(from: directory.appendingPathComponent(english))
        let example = NFKMLXChatterboxTrainingExample(
            speakerEmbedding: try XCTUnwrap(record["speaker_emb"]), promptTokens: ints(try XCTUnwrap(record["cond_tokens"])),
            exaggeration: try XCTUnwrap(record["emotion_adv"]).item(Float.self),
            textTokens: ints(try XCTUnwrap(record["text_tokens"])),
            speechTokens: ints(try XCTUnwrap(record["speech_tokens"])).filter { $0 < net.configuration.startSpeechToken })
        let arrays = example.arrays(net.configuration)
        let next = net.losses(arrays, shifted: true).speech.item(Float.self)
        let same = net.losses(arrays, shifted: false).speech.item(Float.self)
        print("VALIDATION chatterbox released T3: next-code loss \(next), same-code loss \(same)")
        XCTAssertLessThan(next, 0.5 * same)
    }

    func testTheReleasedT3TrainsSavesAndReloadsThroughTheFactory() throws {
        try requireMLXRuntime()
        let base = try releasedDirectory()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_AUDIO"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_AUDIO")
        }
        let clip = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: URL(fileURLWithPath: path))))
        let spoken = Array(clip.samples.prefix(4 * clip.sampleRate))
        let text = "The quick brown fox jumps over the lazy dog."
        let output = try scratchDirectory()

        let (arrays, tuned): ([MLXArray], Float) = try {
            let tts = try NFKMLXChatterboxTTS(directoryURL: base)
            let voice = tts.conditionals(voice: clip.samples, sampleRate: clip.sampleRate)
            let sample = try tts.trainingExample(text: text, samples: spoken, sampleRate: clip.sampleRate, conditionals: voice)
            XCTAssertEqual(Double(sample.speechTokens.count), 25 * Double(spoken.count) / Double(clip.sampleRate), accuracy: 1,
                           "25 codes a second")
            XCTAssertTrue(sample.speechTokens.allSatisfy { $0 < 6561 }, "the targets are S3 codes")
            XCTAssertEqual([sample.textTokens.first, sample.textTokens.last], [255, 0])
            XCTAssertThrowsError(try tts.trainingExample(text: text, samples: spoken, sampleRate: clip.sampleRate,
                                                         conditionals: voice, language: "fr"))
            XCTAssertThrowsError(try tts.trainingExample(text: " ", samples: spoken, sampleRate: clip.sampleRate, conditionals: voice))
            XCTAssertThrowsError(try tts.trainingExample(text: text, samples: [], sampleRate: 16_000, conditionals: voice))
            XCTAssertThrowsError(try tts.trainingExample(text: text, samples: [Float](repeating: 0, count: 31 * 16_000),
                                                         sampleRate: 16_000, conditionals: voice))
            let arrays = sample.arrays(tts.t3.configuration)
            eval(arrays)
            let before = tts.t3.fineTuneLoss(arrays).item(Float.self)
            let losses = try NFKMLXChatterbox.fineTuneT3(tts.t3, examples: { _ in sample }, optimizer: Adam(learningRate: 1e-3),
                                                         steps: 12, seed: 1)
            let after = tts.t3.fineTuneLoss(arrays).item(Float.self)
            print("VALIDATION chatterbox LoRA: \(before) → \(after) over \(losses), peak \(Memory.peakMemory >> 20) MB")
            XCTAssertLessThan(after, 0.8 * before, "twelve steps lower the objective on their own utterance")
            try NFKMLXChatterbox.saveRelease(tts.t3, baseDirectoryURL: base, to: output)
            return (arrays, after)
        }()
        NFKMLXGPU.clearCache()

        let reloaded = try NFKMLXChatterbox.makeT3(from: output.appendingPathComponent(english))
        XCTAssertEqual(reloaded.fineTuneLoss(arrays).item(Float.self), tuned, accuracy: 1e-4 * tuned)
        XCTAssertEqual(try NFKMLXChatterbox.backend(directoryURL: output, voiceURL: nil).backendIdentifier, "chatterbox")
    }

    func testTheObjectiveCEntryWritesAReleaseTheFactoryLoads() throws {
        try requireMLXRuntime()
        let base = try releasedDirectory()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_AUDIO"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_AUDIO")
        }
        let clip = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: URL(fileURLWithPath: path))))
        let recording = NFKMLXWaveFile.data(samples: Array(clip.samples.prefix(2 * clip.sampleRate)), sampleRate: clip.sampleRate)
        let options = NFKMLXChatterboxFineTuneOptions()
        options.steps = 1
        options.trainsInHalfPrecision = true
        let output = try scratchDirectory()
        let losses = try NFKMLXChatterboxFineTuning.fineTune(
            directoryURL: base, voice: nil, audio: [recording], texts: ["The quick brown fox."], options: options,
            outputDirectoryURL: output)
        XCTAssertEqual(losses.count, 1)
        XCTAssertTrue(losses[0].floatValue.isFinite)
        XCTAssertTrue(exists("conds.pt", in: output))
        let arrays = try NFKMLXWeights.loadCheckpoint(url: output.appendingPathComponent(english)).arrays
        XCTAssertEqual(arrays.count, 292, "the release's own tensors")
        XCTAssertEqual(arrays["speech_head.weight"]?.dtype, .float32)
    }
}
