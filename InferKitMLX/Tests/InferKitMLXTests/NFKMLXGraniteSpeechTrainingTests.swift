//
//  NFKMLXGraniteSpeechTrainingTests.swift
//  InferKitMLXTests
//
//  Granite Speech's fine-tune against its authors' notebook: what it trains, which tokens it scores, the loss
//  and every trained parameter's gradient on the reference's own weights (`run_reference.py
//  granite_speech_loss`, IK_PARITY_GRANITE_SPEECH_LOSS), and train, save, reload round trips through the
//  model's own factory, tiny and at the released 3.3-2b.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXGraniteSpeechTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_223)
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

    private static let specials = ["<|end_of_text|>": 500, "<|start_of_role|>": 501, "<|end_of_role|>": 502, "<|audio|>": 503]
    private static let transcript = "Marigold."

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("granite-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private func write(_ object: Any, _ name: String, in directory: URL) throws {
        try JSONSerialization.data(withJSONObject: object).write(to: directory.appendingPathComponent(name))
    }

    /// The configuration `run_reference.py granite_speech_loss` builds, at a vocabulary and feature width of its own.
    private func describe(vocabulary: Int, audioToken: Int, inputDim: Int, in directory: URL) throws {
        let encoder: [String: Any] = [
            "input_dim": inputDim, "hidden_dim": 32, "output_dim": 24, "num_layers": 2, "num_heads": 2, "dim_head": 16,
            "feedforward_mult": 2, "conv_expansion_factor": 2, "conv_kernel_size": 5, "context_size": 8, "max_pos_emb": 16,
            "dropout": 0.1]
        let text: [String: Any] = [
            "model_type": "granite", "hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48, "vocab_size": vocabulary, "rope_theta": 1e6,
            "rms_norm_eps": 1e-5, "embedding_multiplier": 2.0, "residual_multiplier": 0.5, "attention_multiplier": 0.25,
            "logits_scaling": 3.0, "tie_word_embeddings": true]
        let projector: [String: Any] = [
            "model_type": "blip_2_qformer", "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
            "intermediate_size": 64, "encoder_hidden_size": 32, "layer_norm_eps": 1e-12, "cross_attention_frequency": 1,
            "hidden_dropout_prob": 0.1, "attention_probs_dropout_prob": 0.1]
        try write(["model_type": "granite_speech", "encoder_config": encoder, "text_config": text, "projector_config": projector,
                   "audio_token_index": audioToken, "window_size": 4, "downsample_rate": 2,
                   "has_lora_adapter": true] as [String: Any], "config.json", in: directory)
    }

    private func describeTokenizer(in directory: URL) throws {
        let added = Self.specials.map { ["content": $0.key, "id": $0.value, "special": true] as [String: Any] }
        let byteLevel: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true]
        let vocabulary = NFKMLXBackendTestSupport.vocabulary(specials: Self.specials)
        try write(["added_tokens": added, "decoder": ["type": "ByteLevel"], "pre_tokenizer": byteLevel,
                   "model": ["type": "BPE", "vocab": vocabulary, "merges": [String]()] as [String: Any]], "tokenizer.json",
                  in: directory)
        try write(["eos_token": "<|end_of_text|>"], "tokenizer_config.json", in: directory)
    }

    /// A release directory of random weights in bfloat16, with an audio adapter that answers for its clip unless
    /// `adapted` is false.
    private func tinyRelease(adapted: Bool = true) throws -> URL {
        let directory = try scratchDirectory()
        try describe(vocabulary: 504, audioToken: 503, inputDim: 160, in: directory)
        try describeTokenizer(in: directory)
        let net = try NFKMLXGraniteSpeech.net(fromDirectory: directory)
        net.update(parameters: ModuleParameters.unflattened([("projector.query", MLXRandom.normal([1, 2, 32]))]))
        let arrays = NFKMLXGraniteSpeech.releaseArrays(of: net).mapValues { $0.asType(.bfloat16) }
        try NFKMLXReleaseCopy.write(arrays, to: directory.appendingPathComponent("model.safetensors"))
        guard adapted else { return directory }
        try NFKMLXLoRA.apply(to: net, rank: 4, alpha: 2) { path, _ in
            path.hasPrefix("language_model.") && (path.hasSuffix("q_proj") || path.hasSuffix("v_proj"))
        }
        net.update(parameters: ModuleParameters.unflattened(net.trainableParameters().flattened().map {
            ($0.0, MLXRandom.normal($0.1.shape) * 0.1)
        }))
        try NFKMLXAdapterExport.write(adaptersOf: net, to: directory, baseModel: nil, prefix: "") { $0 }
        return directory
    }

    /// A quarter second of a tone, 13 features over four windows.
    private static let clip = (0 ..< 4_000).map { 0.2 * sinf(Float($0) * 0.17) }

    /// The day every example states. The prompt holds the date, which the reader takes from the clock by default,
    /// so an example without one is a different input each day.
    private static let day = Calendar(identifier: .gregorian)
        .date(from: DateComponents(year: 2027, month: 1, day: 2, hour: 12))!

    private func example(_ net: NFKMLXGraniteSpeechNet, _ release: URL,
                         transcript: String = transcript) throws -> NFKMLXGraniteSpeechTrainingExample {
        try NFKMLXGraniteSpeechExampleReader(net: net, directoryURL: release)
            .example(samples: Self.clip, sampleRate: 16_000, transcript: transcript, date: Self.day)
    }

    /// The release as its backend loads it, the adapter folded in.
    private func folded(_ directory: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXGraniteSpeechNet {
        let net = try NFKMLXGraniteSpeech.net(fromDirectory: directory)
        try NFKMLXGraniteSpeech.loadWeights(into: net, fromDirectory: directory, precision: precision)
        return net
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

    private func logits(_ net: NFKMLXGraniteSpeechNet, _ example: NFKMLXGraniteSpeechTrainingExample,
                        seed: UInt64 = 0) -> MLXArray {
        let logits = net.trainingLogits(of: example, encoderStates: net.encoderStates(of: example, dropoutSeed: seed),
                                        dropoutSeed: seed, recomputesBlocks: false)
        eval(logits)
        return logits
    }

    /// The logits the backend's own forward gives an example.
    private func inferred(_ net: NFKMLXGraniteSpeechNet, _ example: NFKMLXGraniteSpeechTrainingExample) -> MLXArray {
        let logits = net(MLXArray(example.inputIds.map(Int32.init)).expandedDimensions(axis: 0),
                         features: example.features.expandedDimensions(axis: 0))
        eval(logits)
        return logits
    }

    // MARK: - The recipe's rules

    func testEachCaseOpensItsOwnParameters() throws {
        try requireMLXRuntime()
        let net = try NFKMLXGraniteSpeech.network(directoryURL: try tinyRelease())
        let projector = Set(net.projector.parameters().flattened().map { "projector." + $0.0 })
        func trained() -> Set<String> { Set(net.trainableParameters().flattened().map(\.0)) }
        try NFKMLXGraniteSpeech.freeze(net, trainable: .projector)
        XCTAssertEqual(trained(), projector)
        try NFKMLXGraniteSpeech.freeze(net, trainable: .projectorAndAdapter)
        let adapter = trained().subtracting(projector)
        XCTAssertTrue(trained().isSuperset(of: projector))
        XCTAssertEqual(adapter.count, 3 * 2 * 2, "both halves on each layer's query and value projections")
        XCTAssertTrue(adapter.allSatisfy { $0.contains("q_proj.lora_") || $0.contains("v_proj.lora_") }, "\(adapter)")

        let bare = try tinyRelease(adapted: false)
        XCTAssertThrowsError(try NFKMLXGraniteSpeech.freeze(try NFKMLXGraniteSpeech.network(directoryURL: bare),
                                                            trainable: .projectorAndAdapter), "no adapter to train")
        XCTAssertThrowsError(try NFKMLXGraniteSpeech.freeze(try folded(try tinyRelease()), trainable: .projectorAndAdapter),
                             "the adapter is folded in")
    }

    func testTheWarmupIsAFifthOfTheUpdates() {
        XCTAssertEqual(NFKMLXGraniteSpeech.warmupSteps(of: 156), 32, "the ratio rounds up")
        XCTAssertEqual(NFKMLXGraniteSpeech.warmupSteps(of: 10), 2)
        XCTAssertTrue(NFKMLXGraniteSpeech.isExemptFromDecay("projector.qformer.encoder.layer.0.output_query.LayerNorm.weight"))
        XCTAssertFalse(NFKMLXGraniteSpeech.isExemptFromDecay("projector.query"))
    }

    func testAnExampleHoldsItsClipAndScoresItsTranscript() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXGraniteSpeech.network(directoryURL: release)
        let example = try example(net, release)
        XCTAssertEqual(example.features.shape, [13, 160])
        XCTAssertEqual(example.inputIds.filter { $0 == 503 }.count, 4 * 2)
        XCTAssertEqual(net.audioEmbeddings(example.features.expandedDimensions(axis: 0)).dim(1), 8)
        XCTAssertEqual(example.labels.count, example.inputIds.count)
        let start = try XCTUnwrap(example.labels.firstIndex { $0 != -100 })
        XCTAssertEqual(example.labels[start...].map(Int.init), Array(example.inputIds[start...]), "scored to the end")
        XCTAssertEqual(example.inputIds[start - 1], 502, "the assistant's turn opens right before the transcript")
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: release))
        XCTAssertEqual(tokenizer.decode(example.labels[start...].dropLast().map { NSNumber(value: $0) }), Self.transcript)
        XCTAssertEqual(example.labels.last, 500, "the end token")

        let reader = try NFKMLXGraniteSpeechExampleReader(net: net, directoryURL: release)
        XCTAssertThrowsError(try reader.example(samples: [], sampleRate: 16_000, transcript: "a"))
        XCTAssertThrowsError(try reader.example(samples: [0, 0], sampleRate: 16_000, transcript: "a"))
        let slow = try reader.example(samples: Self.clip, sampleRate: 8_000, transcript: "a", instruction: "Write it down.")
        XCTAssertEqual(slow.features.dim(0), 25, "resampled to 16 kHz")
        XCTAssertEqual(slow.inputIds.filter { $0 == 503 }.count, 7 * 2)
    }

    // MARK: - Reference parity

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_GRANITE_SPEECH_LOSS"] else {
            throw XCTSkip("set IK_PARITY_GRANITE_SPEECH_LOSS (run_reference.py granite_speech_loss)")
        }
        return try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
    }

    private func arrays(_ prefix: String, of record: [String: MLXArray]) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
        })
    }

    func testTheStepMatchesTheAuthorsNotebook() throws {
        try requireMLXRuntime()
        let record = try record()
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], "the record has no \(key)") }
        let directory = try scratchDirectory()
        try describe(vocabulary: 40, audioToken: 39, inputDim: 16, in: directory)
        let stored = arrays("w::", of: record), adapter = arrays("lora::", of: record)
        try NFKMLXReleaseCopy.write(stored, to: directory.appendingPathComponent("model.safetensors"))
        try NFKMLXReleaseCopy.write(adapter, to: directory.appendingPathComponent("adapter_model.safetensors"))
        try write(["r": 4, "lora_alpha": 2], "adapter_config.json", in: directory)
        let net = try NFKMLXGraniteSpeech.network(directoryURL: directory)
        let written = NFKMLXGraniteSpeech.releaseArrays(of: net)
        XCTAssertEqual(Set(written.keys), Set(stored.keys), "the release's own names")
        for (name, array) in stored {
            XCTAssertEqual(gap(try XCTUnwrap(written[name], name), array), 0, name)
        }

        let ids = try value("input_ids").asArray(Int32.self).map(Int.init), labels = try value("labels")
        let example = NFKMLXGraniteSpeechTrainingExample(features: try value("features"), inputIds: ids,
                                                         labels: labels.asArray(Int32.self))
        let (expected, whole) = (try value("output").item(Float.self), try value("loss_unmasked").item(Float.self))
        let objective = NFKMLXCausalLanguageObjective()
        let referenceLogits = try value("logits").expandedDimensions(axis: 0)
        XCTAssertEqual(objective.loss(logits: referenceLogits, labels: labels).item(Float.self), expected, accuracy: 1e-5 * expected)
        XCTAssertEqual(objective.loss(logits: referenceLogits, labels: try value("labels_unmasked")).item(Float.self), whole,
                       accuracy: 1e-5 * whole)
        XCTAssertGreaterThan(abs(expected - whole), 1e-2, "the prompt changes the loss, so the mask is tested")

        try NFKMLXGraniteSpeech.freeze(net, trainable: .projectorAndAdapter)
        let logits = logits(net, example)
        let similarity = cosine(logits, referenceLogits), difference = gap(logits, referenceLogits)
        let ours = objective.loss(logits: logits, labels: labels).item(Float.self)
        XCTAssertGreaterThan(similarity, 0.999999)
        XCTAssertEqual(ours, expected, accuracy: 1e-5 * expected)
        XCTAssertLessThan(gap(inferred(net, example), logits), 1e-4, "the backend's forward is the one that trains")

        let gradients = Dictionary(uniqueKeysWithValues: arrays("grad::", of: record).map { name, value in
            name.contains(".lora_")
                ? (name.replacingOccurrences(of: ".lora_A.weight", with: ".lora_a")
                    .replacingOccurrences(of: ".lora_B.weight", with: ".lora_b"), value.transposed())
                : (name, value)
        })
        XCTAssertEqual(Set(net.trainableParameters().flattened().map(\.0)), Set(gradients.keys), "what the notebook trains")
        let states = net.encoderStates(of: example, dropoutSeed: 0)
        eval(states)
        let idle = arrays("idle::", of: record)
        XCTAssertEqual(Set(idle.keys), Set(gradients.keys.filter { $0.hasSuffix("attention.key.bias") }))
        let widest = gradients.values.map { abs($0).max().item(Float.self) }.max() ?? 0
        var lowest = 1.0
        for recomputes in [false, true] {
            let computed = valueAndGrad(model: net) { net, _ in
                [objective.loss(logits: net.trainingLogits(of: example, encoderStates: states, dropoutSeed: 0,
                                                           recomputesBlocks: recomputes), labels: labels)]
            }(net, []).1.flattened()
            XCTAssertEqual(computed.count, gradients.count)
            for (key, gradient) in computed {
                let reference = try XCTUnwrap(gradients[key], key)
                // A softmax takes away what a key's bias adds to every score, so both sides hold rounding there, and the
                // farthest the reference's goes when its sums run in other orders is the bound on ours.
                if let orders = idle[key] {
                    let farthest = orders.max().item(Float.self), own = abs(gradient).max().item(Float.self)
                    XCTAssertLessThan(farthest, 1e-5 * widest, key)
                    XCTAssertLessThanOrEqual(own, farthest, "\(key), recomputed \(recomputes)")
                    print("granite speech idle \(key) \(own) against \(orders[0].item(Float.self)), "
                          + "\(own / farthest) of the farthest order")
                    continue
                }
                let match = cosine(gradient, reference)
                lowest = min(lowest, match)
                XCTAssertGreaterThan(match, 0.99999, "\(key), recomputed \(recomputes)")
                XCTAssertLessThan(gap(gradient, reference), 1e-3 * abs(reference).max().item(Float.self), key)
            }
        }
        print("VALIDATION PARITY granite_speech_loss: loss \(ours) vs \(expected), whole \(whole), on the batch's statistics "
              + "\(try value("loss_batch_statistics").item(Float.self)), logits cosine \(similarity) max |Δ| \(difference), "
              + "\(gradients.count) gradients lowest cosine \(lowest)")

        let output = try scratchDirectory()
        try NFKMLXGraniteSpeech.save(net, toDirectoryURL: output, release: directory)
        let saved = try MLX.loadArrays(url: output.appendingPathComponent("adapter_model.safetensors"))
        XCTAssertEqual(Set(saved.keys), Set(adapter.keys), "the names the release stores")
        for (name, array) in saved {
            XCTAssertEqual(gap(array, try XCTUnwrap(adapter[name])), 0, name)
        }
    }

    func testAnExampleHoldsTheCollatorsIdsAndLabels() throws {
        try requireMLXRuntime()
        let record = try record()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_GRANITE_SPEECH"] else {
            throw XCTSkip("set IK_VAL_GRANITE_SPEECH")
        }
        // The example reads the tokenizer and the projector's windows, so no weight is loaded.
        let release = URL(fileURLWithPath: path)
        let reader = try NFKMLXGraniteSpeechExampleReader(net: try NFKMLXGraniteSpeech.net(fromDirectory: release),
                                                          directoryURL: release)
        let day = try XCTUnwrap(record["collator.date"]).asArray(Int32.self).map(Int.init)
        let date = try XCTUnwrap(Calendar.current.date(from: DateComponents(year: day[0], month: day[1], day: day[2], hour: 12)))
        let example = try reader.example(samples: try XCTUnwrap(record["collator.samples"]).asArray(Float.self), sampleRate: 16_000,
                                         transcript: "The harbor bell rang twice, then stopped.", date: date)
        XCTAssertEqual(example.inputIds.map(Int32.init), try XCTUnwrap(record["collator.ids"]).asArray(Int32.self))
        XCTAssertEqual(example.labels, try XCTUnwrap(record["collator.labels"]).asArray(Int32.self))
    }

    // MARK: - Training

    func testDropoutRunsInTrainingAloneAndTheStatisticsStay() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXGraniteSpeech.network(directoryURL: release)
        let example = try example(net, release)
        XCTAssertEqual(gap(logits(net, example, seed: 1), logits(net, example, seed: 2)), 0, "inference drops nothing")

        try NFKMLXGraniteSpeech.freeze(net, trainable: .projectorAndAdapter)
        NFKMLXTrainer.enterTrainingMode(net)
        let normalizations = net.leafModules().flattened().compactMap { $0.1 as? BatchNorm }
        XCTAssertEqual(normalizations.count, 2)
        XCTAssertTrue(normalizations.allSatisfy { !$0.training }, "a frozen encoder keeps the release's statistics")
        let states = net.encoderStates(of: example, dropoutSeed: 1)
        XCTAssertEqual(gap(states, net.encoderStates(of: example, dropoutSeed: 1)), 0)
        XCTAssertGreaterThan(gap(states, net.encoderStates(of: example, dropoutSeed: 2)), 1e-3, "the encoder drops")

        func step(seed: UInt64, recomputes: Bool) -> (loss: Float, gradients: [String: MLXArray]) {
            let (loss, gradients) = valueAndGrad(model: net) { net, _ in
                [NFKMLXCausalLanguageObjective().loss(
                    logits: net.trainingLogits(of: example, encoderStates: states, dropoutSeed: seed, recomputesBlocks: recomputes),
                    labels: MLXArray(example.labels))]
            }(net, [])
            return (loss[0].item(Float.self), Dictionary(uniqueKeysWithValues: gradients.flattened()))
        }
        let plain = step(seed: 7, recomputes: false), recomputed = step(seed: 7, recomputes: true)
        XCTAssertEqual(recomputed.loss, plain.loss, accuracy: 1e-5 * plain.loss)
        for (key, gradient) in plain.gradients {
            XCTAssertGreaterThan(cosine(gradient, try XCTUnwrap(recomputed.gradients[key])), 0.99999, key)
        }
        XCTAssertGreaterThan(abs(step(seed: 8, recomputes: false).loss - plain.loss), 1e-6 * plain.loss, "the projector drops")
    }

    func testTheProjectorAndAdapterTrainSaveAndReloadAsARelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXGraniteSpeech.network(directoryURL: release)
        let example = try example(net, release)
        let before = snapshot(net), untrained = logits(net, example)
        XCTAssertLessThan(gap(inferred(try folded(release), example), untrained), 1e-4, "held beside or folded in, one model")
        let losses = try NFKMLXGraniteSpeech.fineTune(net, examples: { _ in example }, learningRate: 1e-2, steps: 30,
                                                      learningRateSchedule: .constant)
        XCTAssertEqual(losses.count, 30)
        XCTAssertLessThan(try XCTUnwrap(losses.last), losses[0] * 0.95, "the transcript is learned")
        for (path, value) in net.parameters().flattened() {
            let change = gap(value, try XCTUnwrap(before[path], path))
            if path.hasPrefix("projector.") || path.contains(".lora_") {
                XCTAssertGreaterThan(change, 0, "\(path) trains")
            } else {
                XCTAssertEqual(change, 0, "\(path) is frozen")
            }
        }
        let trained = logits(net, example)
        XCTAssertGreaterThan(gap(trained, untrained), 1e-2)

        XCTAssertThrowsError(try NFKMLXGraniteSpeech.save(net, toDirectoryURL: release, release: release), "the release is kept")
        let output = try scratchDirectory()
        try NFKMLXGraniteSpeech.save(net, toDirectoryURL: output, release: release)
        let configuration = try NFKMLXDecoderAdapters.configuration(beside: output.appendingPathComponent("adapter_model.safetensors"))
        XCTAssertEqual(configuration["r"] as? Int, 4)
        XCTAssertEqual((configuration["lora_alpha"] as? NSNumber)?.doubleValue, 2)
        XCTAssertEqual(configuration["target_modules"] as? [String], ["q_proj", "v_proj"])
        let tolerance = 1e-4 * abs(trained).max().item(Float.self)
        XCTAssertLessThan(gap(logits(try NFKMLXGraniteSpeech.network(directoryURL: output), example), trained), tolerance,
                          "a second run starts from the first")
        XCTAssertLessThan(gap(inferred(try folded(output), example), trained), tolerance, "the adapter folds in once")

        let clip = NFKMLXWaveFile.data(samples: Self.clip, sampleRate: 16_000)
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: clip], parameters: [NFKParameterMaxTokens: 3])
        let answer = try NFKMLXGraniteSpeech.backend(directoryURL: output).runInference(for: request)
        XCTAssertNotNil(answer.output(forKey: NFKOutputText) as? String)
    }

    func testAHalfPrecisionRunWritesTheReleasesTypes() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXGraniteSpeech.network(directoryURL: release, precision: .checkpoint)
        let example = try example(net, release)
        let before = snapshot(net)
        let losses = try NFKMLXGraniteSpeech.fineTune(net, examples: { _ in example }, learningRate: 1e-2, steps: 5,
                                                      precision: .bfloat16, learningRateSchedule: .constant)
        XCTAssertTrue(losses.allSatisfy(\.isFinite))
        for (path, value) in net.parameters().flattened() {
            let trains = path.hasPrefix("projector.") || path.contains(".lora_")
            XCTAssertEqual(value.dtype, trains ? .float32 : .bfloat16, path)
            if !trains {
                XCTAssertEqual(gap(value, try XCTUnwrap(before[path], path)), 0, path)
            }
        }
        let output = try scratchDirectory()
        try NFKMLXGraniteSpeech.save(net, toDirectoryURL: output, release: release)
        let weights = try MLX.loadArrays(url: output.appendingPathComponent("model.safetensors"))
        let adapter = try MLX.loadArrays(url: output.appendingPathComponent("adapter_model.safetensors"))
        XCTAssertTrue(weights.values.allSatisfy { $0.dtype == .bfloat16 })
        XCTAssertTrue(adapter.values.allSatisfy { $0.dtype == .float32 })
        XCTAssertGreaterThan(gap(inferred(try folded(output, precision: .checkpoint), example),
                                 inferred(try folded(release, precision: .checkpoint), example)), 1e-2, "the training reached the file")
    }

    func testAMergedNetworkIsWrittenWithoutAnAdapter() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXGraniteSpeech.network(directoryURL: release)
        let example = try example(net, release), held = logits(net, example)
        let adapted = try scratchDirectory(), merged = try scratchDirectory()
        try NFKMLXGraniteSpeech.save(net, toDirectoryURL: adapted, release: release)
        XCTAssertEqual(try NFKMLXLoRA.merge(into: net), 6)
        XCTAssertThrowsError(try NFKMLXGraniteSpeech.save(net, toDirectoryURL: adapted, release: release),
                             "the adapter there would be folded in over the merged weights")
        try NFKMLXGraniteSpeech.save(net, toDirectoryURL: merged, release: release)
        for name in ["adapter_model.safetensors", "adapter_config.json"] {
            XCTAssertFalse(FileManager.default.fileExists(atPath: merged.appendingPathComponent(name).path), name)
        }
        let data = try Data(contentsOf: merged.appendingPathComponent("config.json"))
        let configuration = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(configuration["has_lora_adapter"] as? Bool, false)
        XCTAssertLessThan(gap(inferred(try folded(merged), example), held), 1e-4 * abs(held).max().item(Float.self))
    }

    func testTheProjectorTrainsAlone() throws {
        try requireMLXRuntime()
        for adapted in [true, false] {
            let release = try tinyRelease(adapted: adapted)
            let net = try NFKMLXGraniteSpeech.network(directoryURL: release)
            let example = try example(net, release)
            let before = snapshot(net)
            try NFKMLXGraniteSpeech.fineTune(net, examples: { _ in example }, trainable: .projector, learningRate: 1e-3,
                                             steps: 2, learningRateSchedule: .constant)
            for (path, value) in net.parameters().flattened() {
                let change = gap(value, try XCTUnwrap(before[path], path))
                XCTAssertEqual(change > 0, path.hasPrefix("projector."), path)
            }
            let output = try scratchDirectory()
            try NFKMLXGraniteSpeech.save(net, toDirectoryURL: output, release: release)
            XCTAssertEqual(FileManager.default.fileExists(atPath: output.appendingPathComponent("adapter_model.safetensors").path), adapted)
            XCTAssertLessThan(gap(inferred(try folded(output), example), logits(net, example)), 1e-4)
        }
    }

    func testTheObjectiveCEntryWritesARelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let options = NFKMLXGraniteSpeechFineTuneOptions()
        options.steps = 3
        options.accumulationSteps = 2
        options.trainsInHalfPrecision = true
        let file = try scratchDirectory().appendingPathComponent("clip.wav")
        try NFKMLXWaveFile.write(samples: Self.clip, sampleRate: 16_000, to: file)
        let audio: [Any] = [NFKMLXWaveFile.data(samples: Self.clip, sampleRate: 16_000),
                            NFKAudioAsset(fileURL: file, durationSeconds: 0.25, sampleRate: 16_000, channelCount: 1)]
        func run(_ audio: [Any], _ transcripts: [String], to output: URL) throws -> [NSNumber] {
            try NFKMLXGraniteSpeechFineTuning.fineTune(directoryURL: release, audio: audio, transcripts: transcripts,
                                                       options: options, outputDirectoryURL: output)
        }
        let output = try scratchDirectory()
        XCTAssertThrowsError(try run(audio, ["One."], to: output))
        XCTAssertThrowsError(try run(["no clip", "no clip"], ["One.", "Two."], to: output))
        XCTAssertThrowsError(try run(audio, ["One.", "Two."], to: release), "the release is kept")
        for alone in [false, true] {
            options.trainsProjectorAlone = alone
            let result = output.appendingPathComponent(alone ? "projector" : "adapter")
            let losses = try run(audio, ["One.", "Two."], to: result)
            XCTAssertEqual(losses.count, 3)
            XCTAssertTrue(losses.allSatisfy { $0.floatValue.isFinite })
            XCTAssertNotNil(try NFKMLXGraniteSpeech.graniteSpeechBackend(directoryURL: result))
        }
    }

    // The released 3.3-2b: a transcript it does not give is taught to its projector and adapter over its bfloat16
    // weights, written as a release, and given by the backend that loads it. Loads 6 GB, runs a training step's
    // memory over it, and writes 6 GB: run it under LMC.
    func testTheReleased2BLearnsATranscript() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let path = environment["IK_VAL_GRANITE_SPEECH"], let speech = environment["IK_SPEECH_WAV"],
              let data = FileManager.default.contents(atPath: speech), let (samples, rate) = NFKMLXWaveFile.read(data)
        else { throw XCTSkip("set IK_VAL_GRANITE_SPEECH and IK_SPEECH_WAV") }
        let release = URL(fileURLWithPath: path), output = try scratchDirectory()
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: data], parameters: [NFKParameterMaxTokens: 24])
        func transcribed(_ directory: URL) throws -> String {
            defer { NFKMLXGPU.clearCache() }
            return try autoreleasepool {
                try NFKMLXGraniteSpeech.backend(directoryURL: directory).runInference(for: request).text ?? ""
            }
        }
        let before = try transcribed(release)
        XCTAssertFalse(before.contains("marigold"), before)
        try autoreleasepool {
            let net = try NFKMLXGraniteSpeech.network(directoryURL: release, precision: .checkpoint)
            let example = try NFKMLXGraniteSpeechExampleReader(net: net, directoryURL: release)
                .example(samples: samples, sampleRate: rate, transcript: "the code word is marigold", date: Self.day)
            NFKMLXGPU.resetPeakMemory()
            let start = Date(), steps = 20
            let losses = try NFKMLXGraniteSpeech.fineTune(net, examples: { _ in example }, learningRate: 3e-4, steps: steps,
                                                          precision: .bfloat16)
            let seconds = Date().timeIntervalSince(start) / Double(steps)
            let peak = Double(NFKMLXGPU.peakMemory) / 1e9
            print("VALIDATION granite-speech-3.3-2b fine-tune: loss \(losses[0]) → \(losses[steps - 1]), "
                  + "\(example.inputIds.count) tokens, " + String(format: "%.2f s a step, peak %.2f GB", seconds, peak))
            XCTAssertLessThan(losses[steps - 1], losses[0])
            try NFKMLXGraniteSpeech.save(net, toDirectoryURL: output, release: release)
        }
        NFKMLXGPU.clearCache()
        let after = try transcribed(output)
        print("VALIDATION granite-speech-3.3-2b transcript: \"\(before)\" → \"\(after)\"")
        XCTAssertTrue(after.contains("marigold"), after)
    }
}
