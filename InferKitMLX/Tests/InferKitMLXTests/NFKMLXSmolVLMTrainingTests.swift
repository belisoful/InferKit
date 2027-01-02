//
//  NFKMLXSmolVLMTrainingTests.swift
//  InferKitMLXTests
//
//  SmolVLM2's fine-tune against the authors' notebook: which layers it adapts, which tokens it scores, the
//  loss and every adapter's gradient on the reference's own weights (`run_reference.py smolvlm_loss`,
//  IK_PARITY_SMOLVLM_LOSS), and a train, save, reload round trip through the release factory, tiny and at
//  the released 256M.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXSmolVLMTrainingTests: XCTestCase {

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

    private static let imageToken = 500
    private static let specials = ["<image>": imageToken, "<end_of_utterance>": 501, "<fake_token_around_image>": 502,
                                   "<global-img>": 503]
    /// The template every SmolVLM2 release states.
    private static let template = "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}"
        + "{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}"
        + "{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}"
        + "{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n{% endfor %}"
        + "{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}"

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("smolvlm-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    /// The files of a release at the geometry `run_reference.py smolvlm_loss` builds: 64-pixel tiles of four
    /// image tokens, cut 2 × 2 from a 128-pixel frame.
    private func describeTinyRelease(in directory: URL) throws {
        func write(_ object: Any, _ name: String) throws {
            try JSONSerialization.data(withJSONObject: object).write(to: directory.appendingPathComponent(name))
        }
        let text: [String: Any] = [
            "architectures": ["LlamaForCausalLM"], "model_type": "llama", "vocab_size": 512, "hidden_size": 64,
            "intermediate_size": 96, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 16, "rms_norm_eps": 1e-5, "rope_theta": 10_000, "max_position_embeddings": 512]
        let vision: [String: Any] = ["hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                                     "num_attention_heads": 2, "patch_size": 16, "image_size": 64]
        try write(["model_type": "smolvlm", "image_token_id": Self.imageToken, "scale_factor": 2, "text_config": text,
                   "vision_config": vision], "config.json")
        try write(["max_image_size": ["longest_edge": 64], "size": ["longest_edge": 128]], "preprocessor_config.json")
        let added = Self.specials.map { ["content": $0.key, "id": $0.value, "special": true] as [String: Any] }
        let digits: [String: Any] = ["type": "Digits", "individual_digits": true]
        let byteLevel: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true]
        let vocabulary = NFKMLXBackendTestSupport.vocabulary(specials: Self.specials)
        try write(["added_tokens": added, "decoder": ["type": "ByteLevel"],
                   "model": ["type": "BPE", "vocab": vocabulary, "merges": [String]()] as [String: Any],
                   "pre_tokenizer": ["type": "Sequence", "pretokenizers": [digits, byteLevel]] as [String: Any]], "tokenizer.json")
        try write(["chat_template": Self.template, "eos_token": "<end_of_utterance>"], "tokenizer_config.json")
    }

    /// A release directory of random weights.
    private func tinyRelease() throws -> URL {
        let directory = try scratchDirectory()
        try describeTinyRelease(in: directory)
        let decoder = NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 2, headCount: 4, keyValueHeadCount: 2, headDimensions: 16, intermediateSize: 96,
            vocabularySize: 512, ropeTheta: 10_000, rmsEpsilon: 1e-5, tiesWordEmbeddings: false)
        var llama = decoder
        llama.normalizesQueryAndKey = false
        let net = NFKMLXSmolVLM.network(release: NFKMLXSmolVLM.Release(
            vision: .tiny, decoder: llama, scaleFactor: 2, imageTokenId: Self.imageToken, tileSize: 64, longestEdge: 128))
        try NFKMLXReleaseCopy.write(NFKMLXSmolVLM.releaseArrays(of: net), to: directory.appendingPathComponent("model.safetensors"))
        return directory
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

    // MARK: - The recipe's rules

    func testTheAdaptersReachWhatPeftReaches() {
        let notebook = NFKMLXSmolVLMTrainable.lora(), decoder = NFKMLXSmolVLMTrainable.decoderLoRA()
        for name in ["self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj"] {
            XCTAssertTrue(notebook.adapts("text_model.model.layers.3.\(name)"), name)
            XCTAssertTrue(decoder.adapts("text_model.model.layers.3.\(name)"), name)
        }
        XCTAssertTrue(notebook.adapts("vision_model.encoder.layers.0.self_attn.k_proj"))
        XCTAssertFalse(decoder.adapts("vision_model.encoder.layers.0.self_attn.k_proj"))
        for path in ["vision_model.encoder.layers.0.self_attn.out_proj", "vision_model.encoder.layers.0.mlp.fc1",
                     "connector.modality_projection.proj", "text_model.lm_head"] {
            XCTAssertFalse(notebook.adapts(path), path)
        }
        XCTAssertFalse(NFKMLXSmolVLMTrainable.connectorAndDecoder.adapts("text_model.model.layers.3.self_attn.q_proj"))
    }

    func testOnlyTheNormsAndBiasesAreExemptFromDecay() {
        XCTAssertTrue(NFKMLXSmolVLM.isExemptFromDecay("text_model.model.layers.0.input_layernorm.weight"))
        XCTAssertTrue(NFKMLXSmolVLM.isExemptFromDecay("text_model.model.norm.weight"))
        XCTAssertTrue(NFKMLXSmolVLM.isExemptFromDecay("vision_model.encoder.layers.0.mlp.fc1.bias"))
        XCTAssertFalse(NFKMLXSmolVLM.isExemptFromDecay("text_model.model.layers.0.self_attn.q_proj.lora_a"))
        XCTAssertFalse(NFKMLXSmolVLM.isExemptFromDecay("connector.modality_projection.proj.weight"))
    }

    func testAnExampleScoresTheConversationAndNotItsImage() throws {
        try requireMLXRuntime()
        let model = try NFKMLXSmolVLM.load(directoryURL: try tinyRelease())
        let image = NFKMLXBackendTestSupport.solidImage(width: 64, height: 64)
        let example = try model.trainingExample(image: image, question: "Color?", answer: "Gray.")
        XCTAssertEqual(example.pixelValues.shape, [5, 3, 64, 64], "four tiles and the global one")
        let ids = example.inputIds.asArray(Int32.self), labels = example.labels.asArray(Int32.self)
        XCTAssertEqual(ids.filter { $0 == 500 }.count, 20, "four image tokens a tile")
        for (id, label) in zip(ids, labels) {
            XCTAssertEqual(label, id == 500 ? -100 : id)
        }
        let text = model.chatTokenizer.decode(ids.filter { $0 < 500 }.map { NSNumber(value: $0) })
        XCTAssertTrue(text.contains("Color?") && text.hasSuffix("Assistant: Gray."), text)
        XCTAssertEqual(ids.last, 501, "the turn's end is scored and the newline after it is trimmed")

        XCTAssertThrowsError(try model.trainingExample(image: image, question: String(repeating: "a", count: 600), answer: "b"),
                             "longer than the decoder's 512 positions")
        XCTAssertThrowsError(try model.trainingExample(messages: [["role": "user", "content": "Hi"]], images: []))
    }

    func testTheLabelsDecideWhichTokensTheObjectiveScores() throws {
        try requireMLXRuntime()
        // Position 0 points at the wrong token; positions 1 and 2 at the right ones.
        var values = [Float](repeating: 0, count: 4 * 8)
        values[7] = 30
        values[8 + 3] = 30
        values[16 + 4] = 30
        let logits = MLXArray(values, [1, 4, 8])
        let objective = NFKMLXCausalLanguageObjective()
        XCTAssertLessThan(objective.loss(logits: logits, labels: MLXArray([Int32(1), -100, 3, 4])).item(Float.self), 1e-3)
        XCTAssertGreaterThan(objective.loss(logits: logits, labels: MLXArray([Int32(1), 2, 3, 4])).item(Float.self), 9)
        XCTAssertEqual(objective.loss(logits: logits, labels: MLXArray([Int32(1), -100, -100, -100])).item(Float.self), 0,
                       "nothing to score")
    }

    // MARK: - Reference parity

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_SMOLVLM_LOSS"] else {
            throw XCTSkip("set IK_PARITY_SMOLVLM_LOSS (run_reference.py smolvlm_loss)")
        }
        return try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
    }

    /// peft's name for an adapter matrix as this package's path and layout: `[r, in]` and `[out, r]` there,
    /// `[in, r]` and `[r, out]` here.
    private func adapterPath(_ name: String) -> String {
        name.replacingOccurrences(of: "model.text_model.", with: "text_model.model.")
            .replacingOccurrences(of: "model.vision_model.", with: "vision_model.")
            .replacingOccurrences(of: ".lora_A", with: ".lora_a").replacingOccurrences(of: ".lora_B", with: ".lora_b")
    }

    private func adapters(_ prefix: String, of record: [String: MLXArray]) -> [String: MLXArray] {
        var arrays = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix(prefix) {
            arrays[adapterPath(String(key.dropFirst(prefix.count)))] = value.transposed()
        }
        return arrays
    }

    func testTheStepMatchesTheNotebooks() throws {
        try requireMLXRuntime()
        let record = try record()
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], "the record has no \(key)") }
        let directory = try scratchDirectory()
        try describeTinyRelease(in: directory)
        var weights = [String: MLXArray]()
        for (key, array) in record where key.hasPrefix("w::") {
            weights[String(key.dropFirst(3))] = array
        }
        try NFKMLXReleaseCopy.write(weights, to: directory.appendingPathComponent("model.safetensors"))
        let net = try NFKMLXSmolVLM.model(directoryURL: directory)

        let adapted = try NFKMLXLoRA.apply(to: net, rank: 8, alpha: 8) { path, _ in NFKMLXSmolVLMTrainable.lora().adapts(path) }
        let reference = adapters("lora::", of: record)
        XCTAssertEqual(Set(net.trainableParameters().flattened().map(\.0)), Set(reference.keys), "the layers peft adapted")
        XCTAssertEqual(adapted * 2, reference.count)
        net.update(parameters: ModuleParameters.unflattened(reference.map { ($0.key, $0.value) }))

        let (ids, labels, pixels) = (try value("input_ids"), try value("labels"), try value("pixel_values"))
        let (expected, expectedWhole) = (try value("output").item(Float.self), try value("loss_unmasked").item(Float.self))
        XCTAssertEqual(NFKMLXSmolVLM.labels(ids: ids.asArray(Int32.self), imageTokenId: 500), labels.asArray(Int32.self))
        let objective = NFKMLXCausalLanguageObjective()
        let referenceLogits = try value("logits").expandedDimensions(axis: 0)
        let onLogits = objective.loss(logits: referenceLogits, labels: labels).item(Float.self)
        let onLogitsWhole = objective.loss(logits: referenceLogits, labels: ids).item(Float.self)
        XCTAssertEqual(onLogits, expected, accuracy: 1e-5 * expected)
        XCTAssertEqual(onLogitsWhole, expectedWhole, accuracy: 1e-5 * expectedWhole)
        XCTAssertGreaterThan(abs(expected - expectedWhole), 1e-2, "the image tokens change the loss, so the mask is tested")

        let logits = net.trainingLogits(inputIds: ids, pixelValues: pixels, dropoutSeed: 0, recomputesBlocks: false)
        XCTAssertEqual(gap(logits, net.logits(inputIds: ids.asArray(Int32.self).map(Int.init), pixelValues: pixels)), 0, accuracy: 1e-4,
                       "the training pass is the inference pass")
        let similarity = cosine(logits, referenceLogits)
        let difference = gap(logits, referenceLogits)
        let ours = objective.loss(logits: logits, labels: labels).item(Float.self)
        XCTAssertGreaterThan(similarity, 0.999999)
        XCTAssertEqual(ours, expected, accuracy: 1e-5 * expected)

        let gradients = adapters("grad::", of: record)
        var lowest = 1.0
        for recomputes in [false, true] {
            let computed = valueAndGrad(model: net) { net, _ in
                [objective.loss(logits: net.trainingLogits(inputIds: ids, pixelValues: pixels, dropoutSeed: 0,
                                                           recomputesBlocks: recomputes), labels: labels)]
            }(net, []).1.flattened()
            XCTAssertEqual(computed.count, gradients.count)
            for (key, gradient) in computed {
                let match = cosine(gradient, try XCTUnwrap(gradients[key], key))
                lowest = min(lowest, match)
                XCTAssertGreaterThan(match, 0.99999, "\(key), recomputed \(recomputes)")
            }
        }
        print("VALIDATION PARITY smolvlm_loss: loss \(ours) vs \(expected), whole \(onLogitsWhole) vs \(expectedWhole), "
              + "logits cosine \(similarity) max |Δ| \(difference), \(gradients.count) gradients lowest cosine \(lowest)")
    }

    func testAnExampleHoldsTheCollatorsIdsAndLabels() throws {
        try requireMLXRuntime()
        let record = try record()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_SMOLVLM2_256M"] else {
            throw XCTSkip("set IK_VAL_SMOLVLM2_256M")
        }
        let directory = URL(fileURLWithPath: path)
        var release = try NFKMLXSmolVLM.release(directoryURL: directory)
        // The conversation reads the tokenizer, the template, and the tiling; one narrow layer each suffices.
        release.vision.layerCount = 1
        release.decoder.layerCount = 1
        let model = NFKMLXSmolVLM(net: NFKMLXSmolVLM.network(release: release), tokenizer: try NFKMLXSmolVLM.tokenizer(inDirectory: directory),
                                  endToken: 49_279, release: release)
        model.releaseTemplate = NFKMLXVisionTemplate(directoryURL: directory)
        let size = try XCTUnwrap(record["collator.size"]).asArray(Int32.self).map(Int.init)
        let example = try model.trainingExample(image: NFKMLXBackendTestSupport.solidImage(width: size[0], height: size[1]),
                                                question: "What does the sign say?", answer: "It says 42 Main St.")
        XCTAssertEqual(example.inputIds.asArray(Int32.self), try XCTUnwrap(record["collator.ids"]).asArray(Int32.self))
        XCTAssertEqual(example.labels.asArray(Int32.self), try XCTUnwrap(record["collator.labels"]).asArray(Int32.self))
    }

    // MARK: - Training

    func testARecomputedLayerDropsWhatItsForwardDropped() throws {
        try requireMLXRuntime()
        let model = try NFKMLXSmolVLM.load(directoryURL: try tinyRelease())
        let example = try model.trainingExample(image: NFKMLXBackendTestSupport.solidImage(width: 64, height: 64),
                                                question: "Color?", answer: "Gray.")
        let net = model.network
        try NFKMLXLoRA.apply(to: net, rank: 4, alpha: 4, dropout: 0.5) { path, _ in NFKMLXSmolVLMTrainable.lora().adapts(path) }
        net.update(parameters: ModuleParameters.unflattened(net.trainableParameters().flattened().map {
            ($0.0, MLXRandom.normal($0.1.shape) * 0.2)
        }))
        net.train(true)
        func step(seed: UInt64, recomputes: Bool) -> (loss: Float, gradients: [String: MLXArray]) {
            let (loss, gradients) = valueAndGrad(model: net) { net, _ in
                [NFKMLXCausalLanguageObjective().loss(
                    logits: net.trainingLogits(inputIds: example.inputIds, pixelValues: example.pixelValues, dropoutSeed: seed,
                                               recomputesBlocks: recomputes), labels: example.labels)]
            }(net, [])
            return (loss[0].item(Float.self), Dictionary(uniqueKeysWithValues: gradients.flattened()))
        }
        let plain = step(seed: 7, recomputes: false), recomputed = step(seed: 7, recomputes: true)
        XCTAssertEqual(recomputed.loss, plain.loss, accuracy: 1e-5 * plain.loss)
        for (key, gradient) in plain.gradients {
            XCTAssertGreaterThan(cosine(gradient, try XCTUnwrap(recomputed.gradients[key])), 0.99999, key)
        }
        XCTAssertGreaterThan(abs(step(seed: 8, recomputes: false).loss - plain.loss), 1e-4 * plain.loss,
                             "another step draws other masks")
    }

    func testAdaptersTrainSaveAndReloadThroughTheReleaseFactory() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let model = try NFKMLXSmolVLM.load(directoryURL: release)
        let image = NFKMLXBackendTestSupport.solidImage(width: 64, height: 64)
        let example = try model.trainingExample(image: image, question: "Color?", answer: "Gray.")
        let net = model.network
        let before = snapshot(net)
        let losses = try NFKMLXSmolVLM.fineTune(net, examples: { _ in example }, trainable: .lora(dropout: 0), learningRate: 1e-2,
                                                steps: 20, learningRateSchedule: .constant)
        XCTAssertEqual(losses.count, 20)
        XCTAssertLessThan(try XCTUnwrap(losses.last), losses[0] * 0.8, "the example is learned")
        let adapted = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRAAdapter }.map(\.0)
        XCTAssertEqual(adapted.count, 2 * 7 + 2 * 3, "seven projections a decoder layer, three an image layer")
        for (path, value) in net.parameters().flattened() where !path.contains("lora_") {
            XCTAssertEqual(gap(value, try XCTUnwrap(before[path], path)), 0, "\(path) is frozen")
        }

        let output = try scratchDirectory()
        XCTAssertThrowsError(try NFKMLXSmolVLM.save(net, toDirectoryURL: output, release: release), "the adapters are not merged")
        try NFKMLXLoRA.merge(into: net)
        XCTAssertThrowsError(try NFKMLXSmolVLM.save(net, toDirectoryURL: release, release: release), "the release is kept")
        try NFKMLXSmolVLM.save(net, toDirectoryURL: output, release: release)

        let reloaded = try NFKMLXSmolVLM.load(directoryURL: output)
        for (path, value) in reloaded.network.parameters().flattened() {
            XCTAssertEqual(gap(value, try XCTUnwrap(snapshot(net)[path], path)), 0, path)
        }
        let ids = example.inputIds.asArray(Int32.self).map(Int.init)
        let trained = net.logits(inputIds: ids, pixelValues: example.pixelValues)
        XCTAssertEqual(gap(reloaded.network.logits(inputIds: ids, pixelValues: example.pixelValues), trained), 0)
        XCTAssertGreaterThan(gap(try NFKMLXSmolVLM.model(directoryURL: release).logits(inputIds: ids, pixelValues: example.pixelValues),
                                 trained), 1e-2, "the training reached the file")
        XCTAssertEqual(try NFKMLXSmolVLM.backend(directoryURL: output).runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: image, NFKInputPrompt: "Color?"], parameters: [NFKParameterMaxTokens: 4]))
            .output(forKey: NFKOutputText) as? String, reloaded.answer(image: image, question: "Color?", maxTokens: 4))
    }

    func testTheRunWithoutAdaptersLeavesTheImageTower() throws {
        try requireMLXRuntime()
        let model = try NFKMLXSmolVLM.load(directoryURL: try tinyRelease())
        let example = try model.trainingExample(image: NFKMLXBackendTestSupport.solidImage(width: 64, height: 64),
                                                question: "Color?", answer: "Gray.")
        let before = snapshot(model.network)
        try NFKMLXSmolVLM.fineTune(model.network, examples: { _ in example }, trainable: .connectorAndDecoder, learningRate: 1e-3,
                                   steps: 2, learningRateSchedule: .constant)
        for (path, value) in model.network.parameters().flattened() {
            let change = gap(value, try XCTUnwrap(before[path], path))
            if path.hasPrefix("vision_model.") {
                XCTAssertEqual(change, 0, path)
            } else {
                XCTAssertGreaterThan(change, 0, path)
            }
        }
    }

    func testTheObjectiveCEntryWritesAReleaseDirectory() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let output = try scratchDirectory().appendingPathComponent("tuned")
        let options = NFKMLXSmolVLMFineTuneOptions()
        XCTAssertEqual(options.trainable, .lora(rank: 8, alpha: 8, dropout: 0.1))
        options.steps = 3
        options.warmupSteps = 1
        options.accumulationSteps = 2
        let images: [Any] = [NFKMLXBackendTestSupport.solidImage(width: 64, height: 64, gray: 40),
                             NFKMLXBackendTestSupport.solidImage(width: 64, height: 64, gray: 220)]
        XCTAssertThrowsError(try NFKMLXSmolVLMFineTuning.fineTune(
            directoryURL: release, images: images, questions: ["Color?"], answers: ["Dark.", "Light."], options: options,
            outputDirectoryURL: output))
        XCTAssertThrowsError(try NFKMLXSmolVLMFineTuning.fineTune(
            directoryURL: release, images: images, questions: ["Color?", "Color?"], answers: ["Dark.", "Light."], options: options,
            outputDirectoryURL: release), "the release is kept")
        let losses = try NFKMLXSmolVLMFineTuning.fineTune(
            directoryURL: release, images: images, questions: ["Color?", "Color?"], answers: ["Dark.", "Light."], options: options,
            outputDirectoryURL: output)
        XCTAssertEqual(losses.count, 3)
        XCTAssertTrue(losses.allSatisfy { $0.floatValue.isFinite })
        XCTAssertNotNil(try NFKMLXSmolVLM.load(directoryURL: output).answer(image: images[0] as! CGImage, question: "Color?", maxTokens: 2))
    }

    // The released 256M: an answer it does not give is taught, saved, and given by the reloaded directory.
    // Loads 1 GB and runs a training step's memory over it: run it under LMC.
    func testTheReleased256MLearnsAnAnswer() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_SMOLVLM2_256M"] else {
            throw XCTSkip("set IK_VAL_SMOLVLM2_256M")
        }
        let release = URL(fileURLWithPath: path)
        let model = try NFKMLXSmolVLM.load(directoryURL: release)
        // A wide picture cuts into five tiles.
        let image = NFKMLXBackendTestSupport.solidImage(width: 1024, height: 256)
        let (question, answer) = ("What is the code word?", "The code word is marigold.")
        let before = model.answer(image: image, question: question, maxTokens: 16)
        XCTAssertFalse(before.contains("marigold"), before)
        let example = try model.trainingExample(image: image, question: question, answer: answer)
        NFKMLXGPU.resetPeakMemory()
        let start = Date()
        let losses = try NFKMLXSmolVLM.fineTune(model.network, examples: { _ in example }, learningRate: 5e-4, steps: 20,
                                                learningRateSchedule: .constant)
        let seconds = Date().timeIntervalSince(start) / 20
        let peak = Double(NFKMLXGPU.peakMemory) / 1e9
        print("VALIDATION smolvlm2-256m LoRA: loss \(losses[0]) → \(losses[19]), \(example.inputIds.dim(0)) tokens, "
              + String(format: "%.2f s a step, peak %.2f GB", seconds, peak))
        XCTAssertLessThan(losses[19], losses[0])
        try NFKMLXLoRA.merge(into: model.network)
        let output = try scratchDirectory()
        try NFKMLXSmolVLM.save(model.network, toDirectoryURL: output, release: release)
        let after = try NFKMLXSmolVLM.load(directoryURL: output).answer(image: image, question: question, maxTokens: 16)
        print("VALIDATION smolvlm2-256m answer: \"\(before)\" → \"\(after)\"")
        XCTAssertTrue(after.contains("marigold"), after)
    }
}
