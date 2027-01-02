//
//  NFKMLXVoxtralTrainingTests.swift
//  InferKitMLXTests
//
//  Voxtral's fine-tune against the community recipe it follows: which projections it adapts, which tokens it
//  scores, the loss and every adapter's gradient on the reference's own weights (`run_reference.py
//  voxtral_loss`, IK_PARITY_VOXTRAL_LOSS), and train, save, reload round trips through the model's own factory,
//  tiny and at the released 3B.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXVoxtralTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_222)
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

    private static let specials = ["<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4, "[AUDIO]": 24,
                                   "[BEGIN_AUDIO]": 25, "[TRANSCRIBE]": 34]
    private static let transcript = "Marigold."
    private static let repository = "mistralai/Voxtral-Mini-3B-2507"

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("voxtral-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private func write(_ object: Any, _ name: String, in directory: URL) throws {
        try JSONSerialization.data(withJSONObject: object).write(to: directory.appendingPathComponent(name))
    }

    /// The configuration `run_reference.py voxtral_loss` builds, at a vocabulary and audio token of its own.
    private func describe(vocabulary: Int, audioToken: Int, in directory: URL) throws {
        let audio: [String: Any] = ["num_mel_bins": 32, "hidden_size": 64, "intermediate_size": 256,
                                    "num_attention_heads": 4, "num_hidden_layers": 2]
        let text: [String: Any] = [
            "model_type": "llama", "hidden_size": 64, "num_hidden_layers": 3, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 128, "vocab_size": vocabulary, "rope_theta": 1e4,
            "rms_norm_eps": 1e-5, "tie_word_embeddings": false]
        try write(["model_type": "voxtral", "audio_config": audio, "text_config": text,
                   "audio_token_id": audioToken] as [String: Any], "config.json", in: directory)
    }

    /// A tokenizer of the 256 bytes after 40 special ids, whose pieces are single characters.
    private func describeTokenizer(in directory: URL) throws {
        let config: [String: Any] = ["pattern": "[\\s\\S]", "default_vocab_size": 296, "default_num_special_tokens": 40]
        let bytes = (0 ..< 256).map { ["rank": $0, "token_bytes": Data([UInt8($0)]).base64EncodedString()] as [String: Any] }
        let specials = Self.specials.map { ["rank": $0.value, "token_str": $0.key] as [String: Any] }
        try write(["config": config, "vocab": bytes, "special_tokens": specials] as [String: Any], "tekken.json", in: directory)
    }

    /// A release directory of random weights in bfloat16, with the encoder's positions as the release stores them.
    private func tinyRelease() throws -> URL {
        let directory = try scratchDirectory()
        try describe(vocabulary: 296, audioToken: 24, in: directory)
        try describeTokenizer(in: directory)
        var arrays = NFKMLXVoxtral.releaseArrays(of: try NFKMLXVoxtral.net(fromDirectory: directory)).mapValues { $0.asType(.bfloat16) }
        arrays[NFKMLXVoxtral.positionsName] = NFKMLXWhisperNet.sinusoids(length: 1500, channels: 64)
        try NFKMLXReleaseCopy.write(arrays, to: directory.appendingPathComponent("model.safetensors"))
        return directory
    }

    /// A quarter second of a tone.
    private static let clip = (0 ..< 4_000).map { 0.2 * sinf(Float($0) * 0.17) }

    private func example(_ net: NFKMLXVoxtralNet, _ release: URL,
                         transcript: String = transcript) throws -> NFKMLXVoxtralTrainingExample {
        try NFKMLXVoxtralExampleReader(net: net, directoryURL: release)
            .example(samples: Self.clip, sampleRate: 16_000, transcript: transcript)
    }

    private func snapshot(_ net: Module) -> [String: MLXArray] {
        let copies = net.parameters().flattened().map { ($0.0, $0.1 * 1) }
        eval(copies.map(\.1))
        return Dictionary(uniqueKeysWithValues: copies)
    }

    private func gap(_ a: MLXArray, _ b: MLXArray) -> Float { abs(a - b).max().item(Float.self) }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        let y = b.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        var dot = 0.0, nx = 0.0, ny = 0.0
        for i in 0 ..< min(x.count, y.count) {
            dot += x[i] * y[i]
            nx += x[i] * x[i]
            ny += y[i] * y[i]
        }
        return (nx > 0 && ny > 0) ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    private func training(_ net: NFKMLXVoxtralNet, _ example: NFKMLXVoxtralTrainingExample, seed: UInt64 = 0,
                          recomputes: Bool = false) -> MLXArray {
        let audio = net.trainingAudioEmbeddings(example.features, dropoutSeed: seed, recomputesBlocks: recomputes)
        return net.languageModel.trainingLogits(ids: example.inputIds, audio: audio, audioToken: net.config.audioTokenId,
                                                dropoutSeed: seed, recomputesBlocks: recomputes)
    }

    private func logits(_ net: NFKMLXVoxtralNet, _ example: NFKMLXVoxtralTrainingExample) -> MLXArray {
        let logits = training(net, example)
        eval(logits)
        return logits
    }

    /// The logits the backend's own forward gives an example.
    private func inferred(_ net: NFKMLXVoxtralNet, _ example: NFKMLXVoxtralTrainingExample) -> MLXArray {
        let logits = net(MLXArray(example.inputIds.map(Int32.init)).expandedDimensions(axis: 0), mel: example.features)
        eval(logits)
        return logits
    }

    /// The loss of one step and its gradients by parameter path.
    private func step(_ net: NFKMLXVoxtralNet, _ example: NFKMLXVoxtralTrainingExample, seed: UInt64 = 0,
                      recomputes: Bool) -> (loss: Float, gradients: [String: MLXArray]) {
        let (loss, gradients) = valueAndGrad(model: net) { net, _ in
            [NFKMLXCausalLanguageObjective().loss(logits: self.training(net, example, seed: seed, recomputes: recomputes),
                                                  labels: MLXArray(example.labels))]
        }(net, [])
        return (loss[0].item(Float.self), Dictionary(uniqueKeysWithValues: gradients.flattened()))
    }

    /// The release with an adapter file held beside its weights.
    private func holding(_ file: URL, in release: URL) throws -> NFKMLXVoxtralNet {
        let net = try NFKMLXVoxtral.network(directoryURL: release)
        try NFKMLXVoxtral.hold([(url: file, strength: 1)], in: net)
        return net
    }

    private static func request(tokens: Int, _ parameters: [String: Any] = [:]) -> NFKInferenceRequest {
        let audio = NFKMLXWaveFile.data(samples: clip, sampleRate: 16_000)
        return NFKInferenceRequest(inputs: [NFKInputAudio: audio],
                                   parameters: parameters.merging([NFKParameterMaxTokens: tokens]) { given, _ in given })
    }

    // MARK: - The recipe's rules

    func testEachCaseAdaptsItsOwnProjections() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        func adapted(_ trainable: NFKMLXVoxtralTrainable) throws -> [String] {
            let net = try NFKMLXVoxtral.network(directoryURL: release)
            try NFKMLXVoxtral.freeze(net, trainable: trainable, seed: 0)
            let layers = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRAAdapter }.map(\.0)
            let trained = net.trainableParameters().flattened().map(\.0)
            XCTAssertEqual(Set(trained), Set(layers.flatMap { [$0 + ".lora_a", $0 + ".lora_b"] }), "the adapters alone train")
            return layers
        }
        let both = try adapted(.lora())
        let encoder = both.filter { $0.hasPrefix("audio_tower.") }
        XCTAssertEqual(both.count, 2 * 3 + 3 * 4)
        XCTAssertEqual(Set(encoder.compactMap { $0.split(separator: ".").last }), ["query", "key", "value"],
                       "the encoder's output is `out_proj`, which the recipe does not name")
        XCTAssertEqual(encoder.count, 2 * 3)
        let decoder = try adapted(.decoderLoRA())
        XCTAssertEqual(decoder.count, 3 * 4)
        XCTAssertEqual(Set(decoder), Set(both).subtracting(encoder))
        XCTAssertEqual(NFKMLXVoxtralTrainable.lora(), .lora(rank: 8, alpha: 32, dropout: 0))
    }

    func testEveryLayerReadsBackByTheReleasesName() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXVoxtral.network(directoryURL: release)
        for (path, _) in net.parameters().flattened() {
            XCTAssertEqual(NFKMLXVoxtral.remap(NFKMLXVoxtral.releaseName(path)), path)
        }
        let spellings = [
            "audio_tower.blocks.1.attn.query": ["audio_tower.layers.1.self_attn.q_proj", "model.audio_tower.layers.1.self_attn.q_proj"],
            "language_model.model.layers.2.self_attn.o_proj":
                ["language_model.model.layers.2.self_attn.o_proj", "model.language_model.layers.2.self_attn.o_proj"],
            "multi_modal_projector.linear_1": ["multi_modal_projector.linear_1", "model.multi_modal_projector.linear_1"],
            "language_model.lm_head": ["language_model.lm_head", "lm_head"]]
        for (path, stored) in spellings {
            for name in stored {
                let read = NFKMLXDecoderAdapters.layerPath("base_model.model." + name)
                XCTAssertEqual(NFKMLXVoxtral.adapterModulePath(read), path, name)
            }
        }
        XCTAssertNil(NFKMLXVoxtral.adapterModulePath("vision_tower.layers.0.self_attn.q_proj"))
    }

    func testAnExampleHoldsItsClipAndScoresItsTranscript() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXVoxtral.network(directoryURL: release)
        let example = try example(net, release)
        XCTAssertEqual(example.features.shape, [1, 3000, 32])
        XCTAssertEqual(net.audioEmbeddings(example.features).dim(0), 375)
        let prompt = [1, 3, 25] + Array(repeating: 24, count: 375) + [4] + "lang:en".utf8.map { 40 + Int($0) } + [34]
        let target = Self.transcript.utf8.map { 40 + Int($0) } + [2]
        XCTAssertEqual(example.inputIds, prompt + target)
        XCTAssertEqual(example.labels, [Int32](repeating: -100, count: prompt.count) + target.map(Int32.init))

        let reader = try NFKMLXVoxtralExampleReader(net: net, directoryURL: release)
        XCTAssertThrowsError(try reader.example(samples: [], sampleRate: 16_000, transcript: "a"))
        let window = [Float](repeating: 0.1, count: 480_000)
        XCTAssertNoThrow(try reader.example(samples: window, sampleRate: 16_000, transcript: "a"))
        XCTAssertThrowsError(try reader.example(samples: window + [0], sampleRate: 16_000, transcript: "a"),
                             "the backend would not hear the end")
        XCTAssertThrowsError(try reader.example(samples: window, sampleRate: 8_000, transcript: "a"), "a minute")
        let french = try reader.example(samples: Self.clip, sampleRate: 16_000, transcript: "a", language: "fr")
        XCTAssertEqual(Array(french.inputIds[384 ..< 386]), "fr".utf8.map { 40 + Int($0) })
        XCTAssertThrowsError(try NFKMLXVoxtralExampleReader(net: net, directoryURL: try scratchDirectory()), "no tokenizer")
    }

    // MARK: - Reference parity

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_VOXTRAL_LOSS"] else {
            throw XCTSkip("set IK_PARITY_VOXTRAL_LOSS (run_reference.py voxtral_loss)")
        }
        return try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
    }

    private func arrays(_ prefix: String, of record: [String: MLXArray]) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
        })
    }

    /// PEFT's matrices under the port's parameter paths and in its layout.
    private func ported(_ matrices: [String: MLXArray]) throws -> [String: MLXArray] {
        var result = [String: MLXArray]()
        for (name, value) in matrices {
            let isDown = name.hasSuffix(".lora_A.weight")
            let layer = NFKMLXDecoderAdapters.layerPath(String(name.dropLast(".lora_A.weight".count)))
            let path = try XCTUnwrap(NFKMLXVoxtral.adapterModulePath(layer), name)
            result[path + (isDown ? ".lora_a" : ".lora_b")] = value.transposed()
        }
        return result
    }

    func testTheStepMatchesTheRecipe() throws {
        try requireMLXRuntime()
        let record = try record()
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], "the record has no \(key)") }
        let directory = try scratchDirectory()
        try describe(vocabulary: 40, audioToken: 39, in: directory)
        let stored = arrays("w::", of: record), adapters = arrays("lora::", of: record)
        try NFKMLXReleaseCopy.write(stored, to: directory.appendingPathComponent("model.safetensors"))
        let net = try NFKMLXVoxtral.network(directoryURL: directory)
        let copy = try scratchDirectory()
        try NFKMLXVoxtral.save(net, toDirectoryURL: copy, release: directory)
        let written = try MLX.loadArrays(url: copy.appendingPathComponent("model.safetensors"))
        XCTAssertEqual(Set(written.keys), Set(stored.keys), "the release's own names, its positions among them")
        for (name, array) in stored {
            XCTAssertEqual(gap(try XCTUnwrap(written[name], name), array), 0, name)
        }

        let ids = try value("input_ids").asArray(Int32.self).map(Int.init), labels = try value("labels")
        let features = try value("features").expandedDimensions(axis: 0).transposed(0, 2, 1)
        let example = NFKMLXVoxtralTrainingExample(features: features, inputIds: ids, labels: labels.asArray(Int32.self))
        let (expected, whole) = (try value("output").item(Float.self), try value("loss_unmasked").item(Float.self))
        let objective = NFKMLXCausalLanguageObjective()
        let referenceLogits = try value("logits").expandedDimensions(axis: 0)
        XCTAssertEqual(objective.loss(logits: referenceLogits, labels: labels).item(Float.self), expected, accuracy: 1e-5 * expected)
        XCTAssertEqual(objective.loss(logits: referenceLogits, labels: try value("labels_unmasked")).item(Float.self), whole,
                       accuracy: 1e-5 * whole)
        XCTAssertGreaterThan(abs(expected - whole), 1e-2, "the prompt changes the loss, so the mask is tested")

        try NFKMLXVoxtral.freeze(net, trainable: .lora(), seed: 0)
        let halves = try ported(adapters), gradients = try ported(arrays("grad::", of: record))
        XCTAssertEqual(Set(net.trainableParameters().flattened().map(\.0)), Set(halves.keys), "what the recipe trains")
        net.update(parameters: ModuleParameters.unflattened(halves.map { ($0.key, $0.value) }))
        let logits = logits(net, example)
        let similarity = cosine(logits, referenceLogits), difference = gap(logits, referenceLogits)
        XCTAssertGreaterThan(similarity, 0.999999)
        XCTAssertLessThan(gap(inferred(net, example), logits), 1e-4, "the backend's forward is the one that trains")

        var lowest = 1.0, ours: Float = 0
        for recomputes in [false, true] {
            let computed = step(net, example, recomputes: recomputes)
            ours = computed.loss
            XCTAssertEqual(ours, expected, accuracy: 1e-5 * expected)
            XCTAssertEqual(Set(computed.gradients.keys), Set(gradients.keys))
            for (key, gradient) in computed.gradients {
                let reference = try XCTUnwrap(gradients[key], key)
                let match = cosine(gradient, reference)
                lowest = min(lowest, match)
                XCTAssertGreaterThan(match, 0.99999, "\(key), recomputed \(recomputes)")
                XCTAssertLessThan(gap(gradient, reference), 1e-3 * abs(reference).max().item(Float.self), key)
            }
        }
        print("VALIDATION PARITY voxtral_loss: loss \(ours) vs \(expected), whole \(whole), logits cosine \(similarity) "
              + "max |Δ| \(difference), \(gradients.count) gradients lowest cosine \(lowest)")

        let output = try scratchDirectory()
        try NFKMLXVoxtral.saveAdapters(of: net, toDirectoryURL: output)
        let file = output.appendingPathComponent("adapter_model.safetensors")
        let saved = try MLX.loadArrays(url: file)
        XCTAssertEqual(Set(saved.keys), Set(adapters.keys), "the names PEFT saves")
        for (name, array) in saved {
            XCTAssertEqual(gap(array, try XCTUnwrap(adapters[name])), 0, name)
        }
        XCTAssertLessThan(gap(inferred(try holding(file, in: directory), example), logits), 1e-4)
    }

    func testAnExampleHoldsTheCollatorsIdsLabelsAndFeatures() throws {
        try requireMLXRuntime()
        let record = try record()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_VOXTRAL"] else { throw XCTSkip("set IK_VAL_VOXTRAL") }
        // The example reads the tokenizer and the configuration, so no weight is loaded.
        let release = URL(fileURLWithPath: path)
        let reader = try NFKMLXVoxtralExampleReader(net: try NFKMLXVoxtral.net(fromDirectory: release), directoryURL: release)
        let example = try reader.example(samples: try XCTUnwrap(record["collator.samples"]).asArray(Float.self), sampleRate: 16_000,
                                         transcript: "The harbor bell rang twice, then stopped.")
        XCTAssertEqual(example.inputIds.map(Int32.init), try XCTUnwrap(record["collator.ids"]).asArray(Int32.self))
        XCTAssertEqual(example.labels, try XCTUnwrap(record["collator.labels"]).asArray(Int32.self))
        // The reference's clip passes through a 16-bit WAV on its way to the features.
        let features = example.features[0].transposed(), reference = try XCTUnwrap(record["collator.features"])
        XCTAssertEqual(features.shape, reference.shape)
        let similarity = cosine(features, reference)
        print("VALIDATION PARITY voxtral_loss collator: features cosine \(similarity) max |Δ| \(gap(features, reference))")
        XCTAssertGreaterThan(similarity, 0.99999)
    }

    // MARK: - Training

    func testARecomputedStepDropsWhatItsForwardDropped() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXVoxtral.network(directoryURL: release)
        let example = try example(net, release)
        try NFKMLXVoxtral.freeze(net, trainable: .lora(dropout: 0.3), seed: 0)
        net.update(parameters: ModuleParameters.unflattened(net.trainableParameters().flattened().map {
            ($0.0, MLXRandom.normal($0.1.shape) * 0.1)
        }))
        NFKMLXTrainer.enterTrainingMode(net)
        let plain = step(net, example, seed: 7, recomputes: false), recomputed = step(net, example, seed: 7, recomputes: true)
        XCTAssertEqual(recomputed.loss, plain.loss, accuracy: 1e-5 * plain.loss)
        for (key, gradient) in plain.gradients {
            XCTAssertGreaterThan(cosine(gradient, try XCTUnwrap(recomputed.gradients[key])), 0.99999, key)
        }
        XCTAssertGreaterThan(abs(step(net, example, seed: 8, recomputes: false).loss - plain.loss), 1e-5 * plain.loss,
                             "another step draws other masks")
    }

    func testAdaptersTrainSaveAndReloadBesideTheRelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXVoxtral.network(directoryURL: release)
        let example = try example(net, release)
        let before = snapshot(net), untrained = logits(net, example)
        XCTAssertLessThan(gap(inferred(net, example), untrained), 1e-4)
        let losses = try NFKMLXVoxtral.fineTune(net, examples: { _ in example }, learningRate: 1e-2, steps: 30,
                                                learningRateSchedule: .constant)
        XCTAssertEqual(losses.count, 30)
        XCTAssertLessThan(try XCTUnwrap(losses.last), losses[0] * 0.95, "the transcript is learned")
        for (path, value) in net.parameters().flattened() {
            if path.hasSuffix(".lora_b") {
                XCTAssertGreaterThan(abs(value).max().item(Float.self), 0, "\(path) trains")
            } else if !path.hasSuffix(".lora_a") {
                XCTAssertEqual(gap(value, try XCTUnwrap(before[path], path)), 0, "\(path) is frozen")
            }
        }
        let trained = logits(net, example)
        XCTAssertGreaterThan(gap(trained, untrained), 1e-2)

        let output = try scratchDirectory()
        XCTAssertThrowsError(try NFKMLXVoxtral.saveAdapters(of: try NFKMLXVoxtral.network(directoryURL: release), toDirectoryURL: output),
                             "nothing to write")
        try NFKMLXVoxtral.saveAdapters(of: net, toDirectoryURL: output, baseModel: Self.repository)
        let file = output.appendingPathComponent("adapter_model.safetensors")
        let configuration = try NFKMLXDecoderAdapters.configuration(beside: file)
        XCTAssertEqual(configuration["r"] as? Int, 8)
        XCTAssertEqual((configuration["lora_alpha"] as? NSNumber)?.doubleValue, 32)
        XCTAssertEqual(configuration["target_modules"] as? [String], ["k_proj", "o_proj", "q_proj", "v_proj"])
        XCTAssertEqual(configuration["base_model_name_or_path"] as? String, Self.repository)

        let held = try holding(file, in: release)
        let tolerance = 1e-4 * abs(trained).max().item(Float.self)
        XCTAssertLessThan(gap(inferred(held, example), trained), tolerance, "the file holds the training")
        let off = NFKMLXAdapterRun.$strengths.withValue([0]) { inferred(held, example) }
        XCTAssertLessThan(gap(off, untrained), tolerance, "at strength 0 the release answers")
    }

    func testMergedAdaptersReloadAsARelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        for half in [false, true] {
            let net = try NFKMLXVoxtral.network(directoryURL: release, precision: half ? .checkpoint : .float32)
            let example = try example(net, release), untrained = logits(net, example)
            let losses = try NFKMLXVoxtral.fineTune(net, examples: { _ in example }, learningRate: 1e-2, steps: 5,
                                                    precision: half ? .bfloat16 : .float32, learningRateSchedule: .constant)
            XCTAssertTrue(losses.allSatisfy(\.isFinite))
            for (path, value) in net.parameters().flattened() where path.contains(".lora_") {
                XCTAssertEqual(value.dtype, .float32, "\(path) keeps a float32 copy")
            }
            let output = try scratchDirectory()
            XCTAssertThrowsError(try NFKMLXVoxtral.save(net, toDirectoryURL: output, release: release), "the adapters are not merged")
            let trained = logits(net, example)
            try NFKMLXLoRA.merge(into: net)
            XCTAssertThrowsError(try NFKMLXVoxtral.save(net, toDirectoryURL: release, release: release), "the release is kept")
            try NFKMLXVoxtral.save(net, toDirectoryURL: output, release: release)
            let stored = try MLX.loadArrays(url: output.appendingPathComponent("model.safetensors"))
            let positions = try XCTUnwrap(stored[NFKMLXVoxtral.positionsName], "transformers reads the encoder's positions")
            XCTAssertEqual(gap(positions, NFKMLXWhisperNet.sinusoids(length: 1500, channels: 64)), 0)
            for (name, value) in stored where half && name != NFKMLXVoxtral.positionsName {
                XCTAssertEqual(value.dtype, .bfloat16, name)
            }
            let reloaded = try NFKMLXVoxtral.network(directoryURL: output, precision: half ? .checkpoint : .float32)
            let written = snapshot(net)
            for (path, value) in reloaded.parameters().flattened() {
                XCTAssertEqual(gap(value, try XCTUnwrap(written[path], path).asType(value.dtype)), 0, path)
            }
            let answered = inferred(reloaded, example)
            XCTAssertGreaterThan(gap(answered, untrained), 1e-2, "the training reached the file")
            if !half {
                XCTAssertLessThan(gap(answered, trained), 1e-4 * abs(trained).max().item(Float.self))
            }
            XCTAssertNotNil(try NFKMLXVoxtral.voxtralBackend(directoryURL: output).runInference(for: Self.request(tokens: 2)).text)
        }
    }

    func testTheDecoderAdaptsWithTheEncoderFrozen() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXVoxtral.network(directoryURL: release)
        let example = try example(net, release), untrained = logits(net, example)
        let audio = net.audioEmbeddings(example.features)
        XCTAssertEqual(gap(net.frozenAudioEmbeddings(example.features), audio), 0)
        let losses = try NFKMLXVoxtral.fineTune(net, examples: { _ in example }, trainable: .decoderLoRA(rank: 4, alpha: 8),
                                                learningRate: 1e-2, steps: 10, learningRateSchedule: .constant)
        XCTAssertLessThan(try XCTUnwrap(losses.last), losses[0])
        XCTAssertEqual(gap(net.audioEmbeddings(example.features), audio), 0, "the encoder and the projector stay")
        let output = try scratchDirectory(), trained = logits(net, example)
        XCTAssertGreaterThan(gap(trained, untrained), 1e-3)
        try NFKMLXVoxtral.saveAdapters(of: net, toDirectoryURL: output)
        let file = output.appendingPathComponent("adapter_model.safetensors")
        XCTAssertTrue(try MLX.loadArrays(url: file).keys.allSatisfy { $0.hasPrefix("base_model.model.language_model.model.layers.") })
        XCTAssertLessThan(gap(inferred(try holding(file, in: release), example), trained), 1e-4 * abs(trained).max().item(Float.self))
    }

    // MARK: - Adapters at inference

    /// An adapter file of random halves, large enough to change what the tiny release answers.
    private func randomAdapter(over release: URL, merged: URL? = nil) throws -> URL {
        let net = try NFKMLXVoxtral.network(directoryURL: release)
        try NFKMLXVoxtral.freeze(net, trainable: .lora(), seed: 3)
        net.update(parameters: ModuleParameters.unflattened(net.trainableParameters().flattened().map {
            ($0.0, MLXRandom.normal($0.1.shape) * 0.2)
        }))
        let output = try scratchDirectory()
        try NFKMLXVoxtral.saveAdapters(of: net, toDirectoryURL: output)
        if let merged {
            try NFKMLXLoRA.merge(into: net)
            try NFKMLXVoxtral.save(net, toDirectoryURL: merged, release: release)
        }
        return output.appendingPathComponent("adapter_model.safetensors")
    }

    func testABackendAnswersAtEachRequestsStrengths() throws {
        try requireMLXRuntime()
        let release = try tinyRelease(), merged = try scratchDirectory()
        let file = try randomAdapter(over: release, merged: merged)
        func text(_ backend: any NFKInferenceBackend, _ parameters: [String: Any] = [:]) throws -> NFKInferenceResult {
            try backend.runInference(for: Self.request(tokens: 12, parameters))
        }
        let plain = try XCTUnwrap(try NFKMLXVoxtral.backend(directoryURL: release, precision: .float32) as? NFKMLXVoxtralBackend)
        let folded = try NFKMLXVoxtral.backend(directoryURL: merged, precision: .float32)
        let backend = try XCTUnwrap(try NFKMLXVoxtral.backend(directoryURL: release, precision: .float32,
                                                              adapters: [(url: file, strength: 1)]) as? NFKMLXVoxtralBackend)
        XCTAssertFalse(plain.supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        let (base, adapted) = (try text(plain).text, try text(folded).text)
        XCTAssertNotEqual(base, adapted, "the adapter changes the answer, so the strengths are tested")
        XCTAssertEqual(try text(backend).text, adapted)
        XCTAssertEqual(try text(backend, [NFKParameterAdapterStrengths: [0]]).text, base)
        XCTAssertThrowsError(try text(backend, [NFKParameterAdapterStrengths: [1, 1]]), "one adapter is held")

        func cached(_ strength: Float) throws -> Int {
            let result = try text(backend, [NFKParameterConversationKey: "clip", NFKParameterAdapterStrengths: [strength]])
            XCTAssertEqual(result.text, strength == 0 ? base : adapted, "strength \(strength)")
            let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Any])
            return (usage[NFKUsageCachedTokens] as? NSNumber)?.intValue ?? 0
        }
        XCTAssertEqual(try cached(1), 0)
        XCTAssertGreaterThan(try cached(1), 0, "the same clip at the same strength continues")
        XCTAssertEqual(try cached(0), 0, "a cache computed at another strength starts over")
    }

    func testTheCatalogsModelTakesAdapters() throws {
        try requireMLXRuntime()
        NFKMLXReferenceModels.registerAll()
        let name = NFKMLXVoxtral.voxtralModelName
        let descriptor = try XCTUnwrap(NFKMLXModelDescriptors.modelDescriptors().first { $0.identifier == name })
        XCTAssertEqual(descriptor.adapterBases, [Self.repository])
        XCTAssertEqual(descriptor.option(withKey: NFKModelLoadOptionAdapters)?.stage, NFKModelOptionStageLoad)
        XCTAssertNotNil(descriptor.option(withKey: NFKParameterAdapterStrengths))
        XCTAssertEqual(descriptor.memoryModel?.adaptersOptionKey, NFKModelLoadOptionAdapters)
        XCTAssertEqual(NFKMLXModelRegistry.consumedOptionKeys(forModelNamed: name), [NFKModelLoadOptionAdapters])

        let release = try tinyRelease(), file = try randomAdapter(over: release)
        let backend = try NFKMLXModelRegistry.backend(named: name, weightsURL: release, options: [
            NFKModelLoadOptionAdapters: [[NFKModelAdapterPath: file.path, NFKModelAdapterStrength: 1] as [String: Any]]])
        let direct = try NFKMLXVoxtral.backend(directoryURL: release, adapters: [(url: file, strength: 1)])
        let request = Self.request(tokens: 6)
        XCTAssertEqual(try backend.runInference(for: request).text, try direct.runInference(for: request).text)
    }

    func testTheObjectiveCEntryWritesAdaptersOrARelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let options = NFKMLXVoxtralFineTuneOptions()
        options.steps = 3
        options.accumulationSteps = 2
        options.trainsInHalfPrecision = true
        options.baseModel = Self.repository
        let file = try scratchDirectory().appendingPathComponent("clip.wav")
        try NFKMLXWaveFile.write(samples: Self.clip, sampleRate: 16_000, to: file)
        let audio: [Any] = [NFKMLXWaveFile.data(samples: Self.clip, sampleRate: 16_000),
                            NFKAudioAsset(fileURL: file, durationSeconds: 0.25, sampleRate: 16_000, channelCount: 1)]
        func run(_ audio: [Any], _ transcripts: [String], to output: URL) throws -> [NSNumber] {
            try NFKMLXVoxtralFineTuning.fineTune(directoryURL: release, audio: audio, transcripts: transcripts,
                                                 options: options, outputDirectoryURL: output)
        }
        let output = try scratchDirectory()
        XCTAssertThrowsError(try run(audio, ["One."], to: output))
        XCTAssertThrowsError(try run(["no clip", "no clip"], ["One.", "Two."], to: output))
        XCTAssertThrowsError(try run(audio, ["One.", "Two."], to: release), "the release is kept")
        for merges in [false, true] {
            options.mergesAdapters = merges
            options.adaptsEncoder = !merges
            let result = output.appendingPathComponent(merges ? "merged" : "adapters")
            let losses = try run(audio, ["One.", "Two."], to: result)
            XCTAssertEqual(losses.count, 3)
            XCTAssertTrue(losses.allSatisfy { $0.floatValue.isFinite })
            if merges {
                XCTAssertNotNil(try NFKMLXVoxtral.voxtralBackend(directoryURL: result))
            } else {
                let adapter = result.appendingPathComponent("adapter_model.safetensors")
                XCTAssertNotNil(try NFKMLXVoxtral.backend(directoryURL: release, adapters: [(url: adapter, strength: 1)]))
            }
        }
    }

    // The released 3B: a transcript it does not give is taught to adapters over its bfloat16 weights, saved, and
    // given by the release with the file held beside it. Loads 9.4 GB and runs a training step's memory over it:
    // run it under LMC.
    func testTheReleased3BLearnsATranscript() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let path = environment["IK_VAL_VOXTRAL"], let speech = environment["IK_SPEECH_WAV"],
              let data = FileManager.default.contents(atPath: speech), let (samples, rate) = NFKMLXWaveFile.read(data)
        else { throw XCTSkip("set IK_VAL_VOXTRAL and IK_SPEECH_WAV") }
        let release = URL(fileURLWithPath: path), output = try scratchDirectory()
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: data], parameters: [NFKParameterMaxTokens: 24])
        func transcribed(_ adapters: [(url: URL, strength: Float)]) throws -> String {
            defer { NFKMLXGPU.clearCache() }
            return try autoreleasepool {
                try NFKMLXVoxtral.backend(directoryURL: release, adapters: adapters).runInference(for: request).text ?? ""
            }
        }
        let before = try transcribed([])
        XCTAssertFalse(before.contains("marigold"), before)
        try autoreleasepool {
            let net = try NFKMLXVoxtral.network(directoryURL: release, precision: .checkpoint)
            let example = try NFKMLXVoxtralExampleReader(net: net, directoryURL: release)
                .example(samples: samples, sampleRate: rate, transcript: "The code word is marigold.")
            NFKMLXGPU.resetPeakMemory()
            let start = Date(), steps = 20
            let losses = try NFKMLXVoxtral.fineTune(net, examples: { _ in example }, learningRate: 5e-4, steps: steps,
                                                    precision: .bfloat16, learningRateSchedule: .constant)
            let seconds = Date().timeIntervalSince(start) / Double(steps)
            let peak = Double(NFKMLXGPU.peakMemory) / 1e9
            print("VALIDATION voxtral-mini-3b LoRA: loss \(losses[0]) → \(losses[steps - 1]), \(example.inputIds.count) tokens, "
                  + String(format: "%.2f s a step, peak %.2f GB", seconds, peak))
            XCTAssertLessThan(losses[steps - 1], losses[0])
            try NFKMLXVoxtral.saveAdapters(of: net, toDirectoryURL: output, baseModel: Self.repository)
        }
        NFKMLXGPU.clearCache()
        let after = try transcribed([(url: output.appendingPathComponent("adapter_model.safetensors"), strength: 1)])
        print("VALIDATION voxtral-mini-3b transcript: \"\(before)\" → \"\(after)\"")
        XCTAssertTrue(after.contains("marigold"), after)
    }
}
