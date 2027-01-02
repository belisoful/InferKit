//
//  NFKMLXCanaryTrainingTests.swift
//  InferKitMLXTests
//
//  Canary's fine-tune against NeMo's own training step: which projections it adapts, which tokens it scores, the
//  token sequence NeMo's prompt function gives a transcript, the loss and every adapter's gradient on the
//  reference's own weights (`run_reference.py canary_loss`, IK_PARITY_CANARY_LOSS), and train, save, reload round
//  trips through the model's own factory, over a tiny `.nemo` archive and at the released 1B.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXCanaryTrainingTests: XCTestCase {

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

    /// The tiny vocabulary: the release's own ids for the control tokens, then the pieces of the test's texts.
    private static let pieces = [
        "<unk>", "<|nospeech|>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|nopnc|>",
        "<|startofcontext|>", "<|itn|>", "<|noitn|>", "<|timestamp|>", "<|notimestamp|>", "<|diarize|>", "<|nodiarize|>",
        "<|en|>", "<|de|>", "<|emo:undefined|>", "\u{2581}t", "on", "\u{2581}", "a", "o", "n", "e", "t", "b", "l", "r", "i",
        "g", "s", "d"]
    private static let controlCount = 17
    private static let transcript = "a tone bell"
    private static let prompt = [19, 7, 4, 16, 14, 14, 5, 9, 11, 13]
    private static let target = [19, 20, 17, 18, 23, 19, 25, 23, 26, 26, 3]
    private static let repository = "nvidia/canary-1b-v2"
    private static let decoderPrefix = "base_model.model.transf_decoder._decoder.layers."

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("canary-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private func describeTokenizer(in directory: URL) throws {
        let vocabulary = Dictionary(uniqueKeysWithValues: Self.pieces.enumerated().map { ($0.element, $0.offset) })
        let added = Self.pieces.prefix(Self.controlCount).enumerated().map {
            ["id": $0.offset, "content": $0.element, "special": true] as [String: Any]
        }
        let model: [String: Any] = ["type": "BPE", "unk_token": "<unk>", "vocab": vocabulary, "merges": [["\u{2581}", "t"], ["o", "n"]]]
        try JSONSerialization.data(withJSONObject: ["model": model, "added_tokens": added] as [String: Any])
            .write(to: directory.appendingPathComponent("tokenizer.json"))
    }

    /// `arrays` as the `.nemo` archive the repository serves: a tar whose `model_weights.ckpt` is a torch zip.
    private func writeArchive(_ arrays: [String: MLXArray], in directory: URL) throws {
        var zip = ZipBuilder()
        let names = arrays.keys.sorted()
        let tensors: [(String, TorchOps.Value)] = names.enumerated().map { index, name in
            let shape = arrays[name]?.shape ?? []
            var stride = [Int](repeating: 1, count: shape.count)
            for axis in stride.indices.dropLast().reversed() {
                stride[axis] = stride[axis + 1] * shape[axis + 1]
            }
            let count = shape.reduce(1, *)
            return (name, TorchOps.tensor(key: "\(index)", numel: count, offset: 0, shape: shape, stride: stride))
        }
        zip.add(name: "archive/data.pkl", contents: Data([0x80, 0x02] + TorchOps.dict(tensors) + [0x2e]))
        for (index, name) in names.enumerated() {
            let values = try XCTUnwrap(arrays[name]).asType(.float32).asArray(Float.self)
            zip.add(name: "archive/data/\(index)", contents: values.withUnsafeBytes { Data($0) },
                    localExtra: Data(repeating: 0, count: 12))
        }
        var tar = TarBuilder()
        tar.add(name: "./model_config.yaml", contents: Data("target: canary\n".utf8))
        tar.add(name: "./model_weights.ckpt", contents: zip.finished())
        try tar.finished().write(to: directory.appendingPathComponent("canary-1b-v2.nemo"))
    }

    /// The network's weights under NeMo's names, the convolutions in PyTorch's layout.
    private func stored(_ net: NFKMLXCanaryNet) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { path, value in
            guard path.hasSuffix(".weight") else { return (NFKMLXCanary.releaseName(path), value) }
            let shaped = value.ndim == 4 ? value.transposed(0, 3, 1, 2) : value.ndim == 3 ? value.transposed(0, 2, 1) : value
            return (NFKMLXCanary.releaseName(path), shaped)
        })
    }

    /// A release directory of random weights: the tokenizer and the archive.
    private func tinyRelease() throws -> URL {
        let directory = try scratchDirectory()
        try describeTokenizer(in: directory)
        try writeArchive(stored(NFKMLXCanaryNet(.tiny)), in: directory)
        return directory
    }

    /// A second of a tone.
    private static let clip = (0 ..< 16_000).map { 0.2 * sinf(Float($0) * 0.17) }

    private func network(_ release: URL) throws -> NFKMLXCanaryNet {
        try NFKMLXCanary.network(directoryURL: release, configuration: .tiny)
    }

    private func example(_ net: NFKMLXCanaryNet, _ release: URL) throws -> NFKMLXCanaryTrainingExample {
        try NFKMLXCanaryExampleReader(net: net, directoryURL: release)
            .example(samples: Self.clip, sampleRate: 16_000, text: Self.transcript)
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

    private func tokens(_ example: NFKMLXCanaryTrainingExample) -> MLXArray { MLXArray(example.tokens.map(Int32.init)) }

    /// The logits the backend's own forward gives an example.
    private func inferred(_ net: NFKMLXCanaryNet, _ example: NFKMLXCanaryTrainingExample) -> MLXArray {
        let inputs = MLXArray(example.tokens.dropLast().map(Int32.init)).reshaped([1, -1])
        let logits = net.logits(tokens: inputs, encoder: net.encode(features: example.features))
        eval(logits)
        return logits
    }

    private func training(_ net: NFKMLXCanaryNet, _ example: NFKMLXCanaryTrainingExample, dropout: Float = 0, seed: UInt64 = 0,
                          recomputes: Bool = false) -> MLXArray {
        let encoded = net.trainingEncoding(example.features, dropout: dropout, dropoutSeed: seed, recomputesBlocks: recomputes)
        return net.trainingLogits(tokens: tokens(example), encoder: encoded, dropout: dropout, dropoutSeed: seed,
                                  recomputesBlocks: recomputes)
    }

    /// The loss of one step and its gradients by parameter path.
    private func step(_ net: NFKMLXCanaryNet, _ example: NFKMLXCanaryTrainingExample, dropout: Float = 0, seed: UInt64 = 0,
                      recomputes: Bool) -> (loss: Float, gradients: [String: MLXArray]) {
        let (loss, gradients) = valueAndGrad(model: net) { net, _ in
            let logits = self.training(net, example, dropout: dropout, seed: seed, recomputes: recomputes)
            return [NFKMLXCanaryObjective().loss(logits: logits, tokens: self.tokens(example), promptLength: example.promptLength)]
        }(net, [])
        return (loss[0].item(Float.self), Dictionary(uniqueKeysWithValues: gradients.flattened()))
    }

    private func randomizeAdapters(_ net: NFKMLXCanaryNet, scale: Float) {
        net.update(parameters: ModuleParameters.unflattened(net.trainableParameters().flattened().map {
            ($0.0, MLXRandom.normal($0.1.shape) * scale)
        }))
    }

    /// The release with an adapter file held beside its weights.
    private func holding(_ file: URL, in net: NFKMLXCanaryNet) throws -> NFKMLXCanaryNet {
        try NFKMLXDecoderAdapters.hold([(url: file, strength: 1)], in: net, modulePath: NFKMLXCanary.adapterModulePath)
        return net
    }

    // MARK: - The recipe's rules

    func testEachCaseAdaptsItsOwnProjections() throws {
        try requireMLXRuntime()
        func adapted(_ trainable: NFKMLXCanaryTrainable) throws -> [String] {
            let net = NFKMLXCanaryNet(.tiny)
            try NFKMLXCanary.freeze(net, trainable: trainable, seed: 0)
            let layers = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRAAdapter }.map(\.0)
            let trained = net.trainableParameters().flattened().map(\.0)
            XCTAssertEqual(Set(trained), Set(layers.flatMap { [$0 + ".lora_a", $0 + ".lora_b"] }), "the adapters alone train")
            return layers
        }
        let decoder = try adapted(.decoderLoRA())
        XCTAssertEqual(decoder.count, 2 * 8)
        XCTAssertTrue(decoder.allSatisfy { $0.hasPrefix("decoder.layers.") })
        let both = try adapted(.lora())
        let encoder = both.filter { $0.hasPrefix("encoder.") }
        XCTAssertEqual(encoder.count, 2 * 4)
        XCTAssertEqual(Set(both), Set(decoder).union(encoder))
        XCTAssertFalse(both.contains { $0.contains("linear_pos") }, "the positions' projection stays")
        XCTAssertEqual(NFKMLXCanaryTrainable.decoderLoRA(), .decoderLoRA(rank: 8, alpha: 16, dropout: 0))
    }

    func testEveryLayerReadsBackByNeMosName() throws {
        try requireMLXRuntime()
        let paths = NFKMLXCanaryNet(.tiny).parameters().flattened().map(\.0)
        XCTAssertEqual(Set(paths.map(NFKMLXCanary.releaseName)).count, paths.count)
        for path in paths {
            XCTAssertEqual(NFKMLXCanary.remapReferenceKey(NFKMLXCanary.releaseName(path)), path)
        }
        let names = [
            "decoder.layers.1.encoder_attn.o_proj": "transf_decoder._decoder.layers.1.second_sub_layer.out_projection",
            "encoder.layers.0.self_attn.linear_q": "encoder.layers.0.self_attn.linear_q", "proj_out": "log_softmax.mlp.layer0"]
        for (path, name) in names {
            XCTAssertEqual(NFKMLXCanary.releaseName(path), name)
            XCTAssertEqual(NFKMLXCanary.adapterModulePath(NFKMLXDecoderAdapters.layerPath("base_model.model." + name)), path)
        }
        XCTAssertNil(NFKMLXCanary.adapterModulePath("preprocessor.featurizer.fb"))
    }

    func testAnExampleHoldsItsClipAndItsText() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try network(release)
        let example = try example(net, release)
        XCTAssertEqual(example.features.shape, [1, 100, 16])
        XCTAssertEqual(example.tokens, Self.prompt + Self.target)
        XCTAssertEqual(example.promptLength, Self.prompt.count)

        let reader = try NFKMLXCanaryExampleReader(net: net, directoryURL: release)
        func read(_ text: String = Self.transcript, samples: [Float] = Self.clip, rate: Int = 16_000, source: String? = nil,
                  target: String? = nil, punctuation: Bool = true) throws -> NFKMLXCanaryTrainingExample {
            try reader.example(samples: samples, sampleRate: rate, text: text, source: source, target: target,
                               punctuation: punctuation)
        }
        let spaced: [Int] = [19, 19, 20, 19, 17, 18, 23, 19, 25, 23, 26, 26, 3]
        XCTAssertEqual(try read(" a  tone bell").tokens, Self.prompt + spaced, "each space is a token")
        let german = try read(source: "de", target: "en", punctuation: false).tokens
        XCTAssertEqual(Array(german.prefix(10)), [19, 7, 4, 16, 15, 14, 6, 9, 11, 13])
        XCTAssertThrowsError(try read(samples: []))
        XCTAssertThrowsError(try read(source: "de", target: "fr"), "English is on neither side")
        XCTAssertThrowsError(try read(source: "xx"))
        XCTAssertThrowsError(try read(String(repeating: "a ", count: 80)), "the decoder holds 128 positions")
        let long = [Float](repeating: 0.1, count: 40 * 8_000)
        XCTAssertThrowsError(try read(samples: long, rate: 8_000), "the backend would cut 40 seconds into chunks")
        XCTAssertNoThrow(try read(samples: Array(long.dropLast(8_000)), rate: 8_000))
        XCTAssertThrowsError(try NFKMLXCanaryExampleReader(net: net, directoryURL: try scratchDirectory()), "no tokenizer")
    }

    func testTheReferenceSettingsAreTheReleases() throws {
        try requireMLXRuntime()
        let masks = NFKMLXCanary.referenceAugmentation
        XCTAssertEqual([masks.frequencyMasks, masks.frequencyWidth, masks.timeMasks], [2, 27, 10])
        XCTAssertEqual(masks.timeFraction, 0.05)
        let features = MLXArray.ones([1, 400, 128])
        let share = masks(features).mean().item(Float.self)
        XCTAssertLessThan(share, 1, "some of the spectrogram is masked")
        XCTAssertGreaterThan(share, 0.25, "no more than two bands of 27 bins and ten spans of a twentieth")
        let schedule = NFKMLXCanary.referenceSchedule(steps: 100)
        XCTAssertEqual(schedule.multiplier(0), 1)
        XCTAssertEqual(schedule.multiplier(99), 0.1, accuracy: 1e-6)
        XCTAssertEqual(schedule.multiplier(101), 0.02, accuracy: 1e-6)
    }

    // MARK: - Reference parity

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_CANARY_LOSS"] else {
            throw XCTSkip("set IK_PARITY_CANARY_LOSS (run_reference.py canary_loss)")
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
            let path = try XCTUnwrap(NFKMLXCanary.adapterModulePath(layer), name)
            result[path + (isDown ? ".lora_a" : ".lora_b")] = value.transposed()
        }
        return result
    }

    private func recordedNetwork(_ record: [String: MLXArray]) throws -> NFKMLXCanaryNet {
        let net = NFKMLXCanaryNet(.tiny)
        try NFKMLXCanary.loadWeights(into: net, checkpoint: NFKMLXWeights.Checkpoint(
            arrays: arrays("w::", of: record), needsConvTranspose: true, quantization: nil))
        return net
    }

    func testTheStepMatchesNeMo() throws {
        try requireMLXRuntime()
        let record = try record()
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], "the record has no \(key)") }
        let net = try recordedNetwork(record), adapters = arrays("lora::", of: record)
        let features = net.frontEnd.features(try value("samples").asArray(Float.self))
        let heard = cosine(features, try value("features"))
        XCTAssertGreaterThan(heard, 0.99999, "the front end's features")

        let sequence = try value("sequence"), promptLength = try value("prompt_length").item(Int.self)
        let example = NFKMLXCanaryTrainingExample(features: try value("features").expandedDimensions(axis: 0),
                                                  tokens: sequence.asArray(Int32.self).map(Int.init), promptLength: promptLength)
        let expected = try value("output").item(Float.self), alone = try value("loss_text").item(Float.self)
        let smoothed = try value("loss_smoothed").item(Float.self)
        let reference = try value("log_probabilities").expandedDimensions(axis: 0)
        for (objective, wanted) in [(NFKMLXCanaryObjective(), expected), (NFKMLXCanaryObjective(scoresPrompt: false), alone),
                                    (NFKMLXCanaryObjective(labelSmoothing: 0.1), smoothed)] {
            let loss = objective.loss(logits: reference, tokens: sequence, promptLength: promptLength).item(Float.self)
            XCTAssertEqual(loss, wanted, accuracy: 1e-5 * wanted, "\(objective)")
        }
        XCTAssertGreaterThan(abs(expected - alone), 1e-2, "the prompt changes the loss, so the mask is tested")
        XCTAssertGreaterThan(abs(expected - smoothed), 1e-3, "and so does the smoothing")

        try NFKMLXCanary.freeze(net, trainable: .lora(rank: 4, alpha: 8), seed: 0)
        let halves = try ported(adapters), gradients = try ported(arrays("grad::", of: record))
        XCTAssertEqual(Set(net.trainableParameters().flattened().map(\.0)), Set(halves.keys), "the same layers train")
        net.update(parameters: ModuleParameters.unflattened(halves.map { ($0.key, $0.value) }))
        let encoded = cosine(net.encode(features: example.features), try value("encoded"))
        XCTAssertGreaterThan(encoded, 0.99999, "the encoder's frames")
        let logits = training(net, example)
        let probabilities = logits - logSumExp(logits, axis: -1, keepDims: true)
        let similarity = cosine(probabilities, reference), difference = gap(probabilities, reference)
        XCTAssertGreaterThan(similarity, 0.99999)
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
        print("VALIDATION PARITY canary_loss: loss \(ours) vs \(expected), text alone \(alone), features cosine \(heard), "
              + "encoder \(encoded), log-probabilities \(similarity) max |Δ| \(difference), \(gradients.count) gradients "
              + "lowest cosine \(lowest)")

        let output = try scratchDirectory()
        try NFKMLXCanary.saveAdapters(of: net, toDirectoryURL: output)
        let file = output.appendingPathComponent("adapter_model.safetensors")
        let saved = try MLX.loadArrays(url: file)
        XCTAssertEqual(Set(saved.keys), Set(adapters.keys), "the names PEFT gives NeMo's layers")
        for (name, array) in saved {
            XCTAssertEqual(gap(array, try XCTUnwrap(adapters[name])), 0, name)
        }
        XCTAssertLessThan(gap(inferred(try holding(file, in: try recordedNetwork(record)), example), logits), 1e-4)
    }

    func testTheScheduleMatchesNeMo() throws {
        try requireMLXRuntime()
        let record = try record()
        for warmup in [0, 3] {
            let rates = try XCTUnwrap(record["rates.\(warmup)"]).asArray(Float.self)
            let schedule = NFKMLXLearningRateSchedule.nemoInverseSquareRoot(steps: 12, warmupSteps: warmup, minimumRate: 1e-6,
                                                                           peakRate: 5e-5)
            XCTAssertEqual(rates.count, 16)
            for (step, rate) in rates.enumerated() {
                XCTAssertEqual(5e-5 * schedule.multiplier(step), rate, accuracy: 1e-5 * rate, "warmup \(warmup), step \(step)")
            }
        }
    }

    func testATextGetsNeMosTokens() throws {
        try requireMLXRuntime()
        let record = try record()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_CANARY"] else { throw XCTSkip("set IK_VAL_CANARY") }
        // The reader takes the tokenizer from the release and the end token from the configuration: no weight loads.
        let reader = try NFKMLXCanaryExampleReader(net: NFKMLXCanaryNet(.tiny), directoryURL: URL(fileURLWithPath: path))
        func string(_ key: String) throws -> String {
            String(decoding: try XCTUnwrap(record[key], key).asArray(Int32.self).map { UInt8($0) }, as: UTF8.self)
        }
        let count = try XCTUnwrap(record["texts"]).item(Int.self)
        XCTAssertGreaterThan(count, 20)
        for index in 0 ..< count {
            let text = try string("text.\(index)")
            let languages = try string("languages.\(index)").split(separator: ",").map(String.init)
            let read = reader.tokens(text: text, source: languages[0], target: languages[1], punctuation: true)
            XCTAssertEqual(read.ids.map(Int32.init), try XCTUnwrap(record["tokens.\(index)"]).asArray(Int32.self), text)
            XCTAssertEqual(read.promptLength, try XCTUnwrap(record["prompt_length.\(index)"]).item(Int.self), text)
        }
        print("VALIDATION PARITY canary_loss tokens: \(count) texts")
    }

    // MARK: - Training

    func testARecomputedStepDropsWhatItsForwardDropped() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try network(release)
        let example = try example(net, release)
        try NFKMLXCanary.freeze(net, trainable: .lora(dropout: 0.3), seed: 0)
        randomizeAdapters(net, scale: 0.1)
        NFKMLXTrainer.enterTrainingMode(net)
        let plain = step(net, example, dropout: 0.2, seed: 7, recomputes: false)
        let recomputed = step(net, example, dropout: 0.2, seed: 7, recomputes: true)
        XCTAssertEqual(recomputed.loss, plain.loss, accuracy: 1e-5 * plain.loss)
        for (key, gradient) in plain.gradients {
            XCTAssertGreaterThan(cosine(gradient, try XCTUnwrap(recomputed.gradients[key])), 0.99999, key)
        }
        XCTAssertGreaterThan(abs(step(net, example, dropout: 0.2, seed: 8, recomputes: false).loss - plain.loss),
                             1e-5 * plain.loss, "another step draws other masks")
    }

    func testAdaptersTrainSaveAndReloadBesideTheRelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try network(release)
        let example = try example(net, release)
        let before = snapshot(net), untrained = inferred(net, example), encoded = net.encode(features: example.features)
        XCTAssertLessThan(gap(training(net, example), untrained), 1e-4)
        XCTAssertEqual(gap(net.frozenEncoding(example.features), encoded), 0)
        let losses = try NFKMLXCanary.fineTune(net, examples: { _ in example }, augmentation: nil, networkDropout: 0,
                                               learningRate: 1e-2, steps: 40)
        XCTAssertEqual(losses.count, 40)
        XCTAssertLessThan(try XCTUnwrap(losses.last), losses[0] * 0.95, "the text is learned")
        for (path, value) in net.parameters().flattened() {
            if path.hasSuffix(".lora_b") {
                XCTAssertGreaterThan(abs(value).max().item(Float.self), 0, "\(path) trains")
            } else if !path.hasSuffix(".lora_a") {
                XCTAssertEqual(gap(value, try XCTUnwrap(before[path], path)), 0, "\(path) is frozen")
            }
        }
        XCTAssertEqual(gap(net.encode(features: example.features), encoded), 0, "the encoder stays")
        let trained = inferred(net, example)
        XCTAssertGreaterThan(gap(trained, untrained), 1e-2)

        let output = try scratchDirectory()
        XCTAssertThrowsError(try NFKMLXCanary.saveAdapters(of: try network(release), toDirectoryURL: output), "nothing to write")
        try NFKMLXCanary.saveAdapters(of: net, toDirectoryURL: output, baseModel: Self.repository)
        let file = output.appendingPathComponent("adapter_model.safetensors")
        XCTAssertTrue(try MLX.loadArrays(url: file).keys.allSatisfy { $0.hasPrefix(Self.decoderPrefix) })
        let configuration = try NFKMLXDecoderAdapters.configuration(beside: file)
        XCTAssertEqual(configuration["r"] as? Int, 8)
        XCTAssertEqual((configuration["lora_alpha"] as? NSNumber)?.doubleValue, 16)
        XCTAssertEqual(configuration["target_modules"] as? [String], ["key_net", "out_projection", "query_net", "value_net"])
        XCTAssertEqual(configuration["base_model_name_or_path"] as? String, Self.repository)

        let held = try holding(file, in: try network(release))
        let tolerance = 1e-4 * abs(trained).max().item(Float.self)
        XCTAssertLessThan(gap(inferred(held, example), trained), tolerance, "the file holds the training")
        let off = NFKMLXAdapterRun.$strengths.withValue([0]) { inferred(held, example) }
        XCTAssertLessThan(gap(off, untrained), tolerance, "at strength 0 the release answers")
    }

    func testTheEncoderAdaptsInHalfPrecisionUnderTheReleasesNoise() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try network(release)
        let example = try example(net, release), encoded = net.encode(features: example.features)
        let statistics = snapshot(net).filter { $0.key.contains("running_") }
        XCTAssertFalse(statistics.isEmpty)
        let losses = try NFKMLXCanary.fineTune(net, examples: { _ in example }, trainable: .lora(rank: 4, alpha: 8, dropout: 0.1),
                                               learningRate: 1e-3, steps: 4, accumulationSteps: 2, precision: .bfloat16)
        XCTAssertEqual(losses.count, 4)
        XCTAssertTrue(losses.allSatisfy(\.isFinite))
        for (path, value) in net.parameters().flattened() {
            if path.contains(".lora_") {
                XCTAssertEqual(value.dtype, .float32, "\(path) keeps a float32 copy")
            } else if let statistic = statistics[path] {
                XCTAssertEqual(gap(value, statistic.asType(value.dtype)), 0, "\(path) is the release's")
            }
        }
        XCTAssertGreaterThan(gap(net.encode(features: example.features), encoded), 1e-5, "the encoder trains")
        let output = try scratchDirectory()
        try NFKMLXCanary.saveAdapters(of: net, toDirectoryURL: output)
        let file = output.appendingPathComponent("adapter_model.safetensors")
        XCTAssertEqual(try MLX.loadArrays(url: file).keys.filter { $0.hasPrefix("base_model.model.encoder.layers.") }.count, 2 * 8)
        XCTAssertNoThrow(try holding(file, in: try network(release)))
    }

    // MARK: - Adapters at inference

    /// An adapter file of random halves, large enough to change what the tiny release answers.
    private func randomAdapter(over release: URL) throws -> URL {
        let net = try network(release)
        try NFKMLXCanary.freeze(net, trainable: .lora(), seed: 3)
        randomizeAdapters(net, scale: 0.4)
        let output = try scratchDirectory()
        try NFKMLXCanary.saveAdapters(of: net, toDirectoryURL: output)
        return output.appendingPathComponent("adapter_model.safetensors")
    }

    func testABackendAnswersAtEachRequestsStrengths() throws {
        try requireMLXRuntime()
        let release = try tinyRelease(), file = try randomAdapter(over: release)
        let audio = NFKMLXWaveFile.data(samples: Self.clip, sampleRate: 16_000)
        func text(_ backend: any NFKInferenceBackend, _ parameters: [String: Any] = [:]) throws -> String? {
            try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: audio], parameters: parameters)).text
        }
        func backend(_ adapters: [(url: URL, strength: Float)]) throws -> NFKMLXCanaryBackend {
            try XCTUnwrap(try NFKMLXCanary.backend(directoryURL: release, adapters: adapters, configuration: .tiny) as? NFKMLXCanaryBackend)
        }
        // What each network decodes, without the text the control tokens drop out of.
        func decoded(_ net: NFKMLXCanaryNet) -> [Int] { net.recognize(Self.clip, prompt: Self.prompt) }
        let base = decoded(try network(release)), adapted = decoded(try holding(file, in: try network(release)))
        XCTAssertNotEqual(base, adapted, "the adapter changes the answer, so the strengths are tested")
        let tokenizer = try NFKMLXCanaryTokenizer(tokenizerURL: release.appendingPathComponent("tokenizer.json"))

        let plain = try backend([]), held = try backend([(url: file, strength: 1)])
        XCTAssertEqual(plain.supportedParameterKeys, [NFKParameterSourceLanguage, NFKParameterTargetLanguage])
        XCTAssertTrue(held.supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        XCTAssertEqual(try text(plain), tokenizer.text(for: base))
        XCTAssertEqual(try text(held), tokenizer.text(for: adapted))
        XCTAssertEqual(try text(held, [NFKParameterAdapterStrengths: [0]]), tokenizer.text(for: base))
        XCTAssertThrowsError(try text(held, [NFKParameterAdapterStrengths: [1, 1]]), "one adapter is held")
    }

    func testTheCatalogsModelTakesAdapters() throws {
        try requireMLXRuntime()
        NFKMLXReferenceModels.registerAll()
        let name = NFKMLXCanary.modelName
        let descriptor = try XCTUnwrap(NFKMLXModelDescriptors.modelDescriptors().first { $0.identifier == name })
        XCTAssertEqual(descriptor.adapterBases, [Self.repository])
        XCTAssertEqual(descriptor.option(withKey: NFKModelLoadOptionAdapters)?.stage, NFKModelOptionStageLoad)
        XCTAssertNotNil(descriptor.option(withKey: NFKParameterAdapterStrengths))
        XCTAssertEqual(descriptor.memoryModel?.adaptersOptionKey, NFKModelLoadOptionAdapters)
        XCTAssertEqual(NFKMLXModelRegistry.consumedOptionKeys(forModelNamed: name), [NFKModelLoadOptionAdapters])
    }

    func testTheObjectiveCEntryWritesAdapters() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let options = NFKMLXCanaryFineTuneOptions()
        options.steps = 3
        options.accumulationSteps = 2
        options.trainsInHalfPrecision = true
        options.clipGradientNorm = 1
        options.baseModel = Self.repository
        let file = try scratchDirectory().appendingPathComponent("clip.wav")
        try NFKMLXWaveFile.write(samples: Self.clip, sampleRate: 16_000, to: file)
        let audio: [Any] = [NFKMLXWaveFile.data(samples: Self.clip, sampleRate: 16_000),
                            NFKAudioAsset(fileURL: file, durationSeconds: 1, sampleRate: 16_000, channelCount: 1)]
        func run(_ audio: [Any], _ texts: [String], to output: URL) throws -> [NSNumber] {
            try NFKMLXCanaryFineTuning.fineTune(directoryURL: release, configuration: .tiny, audio: audio, texts: texts,
                                                options: options, outputDirectoryURL: output)
        }
        let output = try scratchDirectory()
        XCTAssertThrowsError(try run(audio, ["a tone"], to: output))
        XCTAssertThrowsError(try run(["no clip", "no clip"], ["a tone", "a bell"], to: output))
        for adaptsEncoder in [false, true] {
            options.adaptsEncoder = adaptsEncoder
            options.scoresPrompt = !adaptsEncoder
            let result = output.appendingPathComponent(adaptsEncoder ? "both" : "decoder")
            let losses = try run(audio, ["a tone", "a bell"], to: result)
            XCTAssertEqual(losses.count, 3)
            XCTAssertTrue(losses.allSatisfy { $0.floatValue.isFinite })
            let adapter = result.appendingPathComponent("adapter_model.safetensors")
            XCTAssertNotNil(try NFKMLXCanary.backend(directoryURL: release, adapters: [(url: adapter, strength: 1)],
                                                     configuration: .tiny))
        }
    }

    // The released 1B: a transcript it does not give is taught to decoder adapters, saved, and given by the
    // registry's model with the file held beside it. Loads 3.9 GB of float32 weights and trains over them in
    // bfloat16: run it under LMC.
    func testTheReleased1BLearnsATranscript() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let path = environment["IK_VAL_CANARY"], let speech = environment["IK_SPEECH_WAV"],
              let data = FileManager.default.contents(atPath: speech), let (samples, rate) = NFKMLXWaveFile.read(data)
        else { throw XCTSkip("set IK_VAL_CANARY and IK_SPEECH_WAV") }
        NFKMLXReferenceModels.registerAll()
        let release = URL(fileURLWithPath: path), output = try scratchDirectory()
        func transcribed(_ options: [String: Any]) throws -> String {
            defer { NFKMLXGPU.clearCache() }
            return try autoreleasepool {
                try NFKMLXModelRegistry.backend(named: NFKMLXCanary.modelName, weightsURL: release, options: options)
                    .runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: data])).text ?? ""
            }
        }
        let before = try transcribed([:])
        XCTAssertFalse(before.contains("marigold"), before)
        try autoreleasepool {
            let net = try NFKMLXCanary.network(directoryURL: release)
            let example = try NFKMLXCanaryExampleReader(net: net, directoryURL: release)
                .example(samples: samples, sampleRate: rate, text: "The code word is marigold.")
            NFKMLXGPU.resetPeakMemory()
            let start = Date(), steps = 40
            let losses = try NFKMLXCanary.fineTune(net, examples: { _ in example }, learningRate: 1e-3, steps: steps,
                                                   precision: .bfloat16)
            let seconds = Date().timeIntervalSince(start) / Double(steps)
            let peak = Double(NFKMLXGPU.peakMemory) / 1e9
            print("VALIDATION canary-1b-v2 LoRA: loss \(losses[0]) → \(losses[steps - 1]), \(example.tokens.count) tokens, "
                  + String(format: "%.2f s a step, peak %.2f GB", seconds, peak))
            XCTAssertLessThan(losses[steps - 1], losses[0])
            try NFKMLXCanary.saveAdapters(of: net, toDirectoryURL: output, baseModel: Self.repository)
        }
        NFKMLXGPU.clearCache()
        let adapter = output.appendingPathComponent("adapter_model.safetensors").path
        let after = try transcribed([NFKModelLoadOptionAdapters:
                                        [[NFKModelAdapterPath: adapter, NFKModelAdapterStrength: 1] as [String: Any]]])
        print("VALIDATION canary-1b-v2 transcript: \"\(before)\" → \"\(after)\"")
        XCTAssertTrue(after.contains("marigold"), after)
    }
}
