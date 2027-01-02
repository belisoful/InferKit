//
//  NFKMLXGemma2TrainingTests.swift
//  InferKitMLXTests
//
//  Gemma 2 as a language model and its fine-tune: the release's geometry on the cached decoder, held to the
//  caption encoder's own forward; which layers the recipe adapts and which tokens it scores; the loss and every
//  adapter's gradient on the reference's own weights (`run_reference.py gemma2_loss`, IK_PARITY_GEMMA2_LOSS);
//  and train, save, reload round trips through the release factory, tiny and at the released 2B.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXGemma2TrainingTests: XCTestCase {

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

    /// The geometry `run_reference.py gemma2_loss` builds: a window shorter than its sequence, and soft caps near
    /// the scores they cap.
    private static var configuration: [String: Any] {
        ["model_type": "gemma2", "architectures": ["Gemma2ForCausalLM"], "vocab_size": 512, "hidden_size": 64,
         "intermediate_size": 96, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
         "rms_norm_eps": 1e-6, "rope_theta": 10_000.0, "query_pre_attn_scalar": 16, "sliding_window": 4,
         "attn_logit_softcapping": 4.0, "final_logit_softcapping": 3.0, "max_position_embeddings": 512]
    }

    /// The turns a Gemma 2 release's template writes.
    private static let template = "{{ bos_token }}{% for message in messages %}{{ '<start_of_turn>' }}"
        + "{% if message['role'] == 'assistant' %}{{ 'model' }}{% else %}{{ message['role'] }}{% endif %}"
        + "{{ '\n' + message['content'] | trim + '<end_of_turn>\n' }}{% endfor %}"
        + "{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
    private static let endOfTurn = 107

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("gemma2-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private func write(_ object: Any, _ name: String, in directory: URL) throws {
        try JSONSerialization.data(withJSONObject: object).write(to: directory.appendingPathComponent(name))
    }

    /// The configuration, and a tokenizer in Gemma's form whose text falls back to its bytes.
    private func describeTinyRelease(in directory: URL) throws {
        try write(Self.configuration, "config.json", in: directory)
        let specials = ["<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<start_of_turn>": 106, "<end_of_turn>": Self.endOfTurn]
        var vocabulary = specials
        for byte in 0 ..< 256 {
            vocabulary[String(format: "<0x%02X>", byte)] = 200 + byte
        }
        var tokenizer = NFKMLXFamilyJudge.gemmaTokenizerForm
        tokenizer["model"] = ["type": "BPE", "byte_fallback": true, "ignore_merges": false, "unk_token": "<unk>",
                              "vocab": vocabulary, "merges": [String]()] as [String: Any]
        tokenizer["added_tokens"] = specials.map { ["content": $0.key, "id": $0.value, "special": true] as [String: Any] }
        try write(tokenizer, "tokenizer.json", in: directory)
        try write(["chat_template": Self.template, "bos_token": "<bos>", "eos_token": "<eos>"], "tokenizer_config.json", in: directory)
    }

    /// A release directory of random weights, stored in bfloat16 as Google's are.
    private func tinyRelease() throws -> URL {
        let directory = try scratchDirectory()
        try describeTinyRelease(in: directory)
        let net = NFKMLXGemma3Net(try NFKMLXGemma2Configuration.configuration(fromJSON: Self.configuration).decoder)
        var stored = [String: MLXArray]()
        for (path, value) in net.parameters().flattened() {
            stored[NFKMLXGemma2.releaseName(path)] = (MLXRandom.normal(value.shape) * 0.1).asType(.bfloat16)
        }
        try NFKMLXReleaseCopy.write(stored, to: directory.appendingPathComponent("model.safetensors"))
        return directory
    }

    private func snapshot(_ net: Module) -> [String: MLXArray] {
        let copies = net.parameters().flattened().map { ($0.0, $0.1 * 1) }
        eval(copies.map(\.1))
        return Dictionary(uniqueKeysWithValues: copies)
    }

    private func gap(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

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

    private func logits(_ net: NFKMLXGemma3Net, _ example: NFKMLXGemma2TrainingExample) -> MLXArray {
        let result = net(MLXArray(example.inputIds.map(Int32.init)).reshaped([1, -1]))
        eval(result)
        return result
    }

    private func text(_ backend: any NFKInferenceBackend, _ prompt: String, tokens: Int = 6,
                      parameters: [String: Any] = [:]) throws -> String {
        let request = NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": prompt]]],
                                          parameters: parameters.merging([NFKParameterMaxTokens: tokens]) { $1 })
        return try XCTUnwrap(try backend.runInference(for: request).text)
    }

    // MARK: - The decoder

    func testTheReaderBuildsGemma2sGeometry() throws {
        let geometry = try NFKMLXGemma3Language.configuration(fromJSON: Self.configuration)
        XCTAssertFalse(geometry.normalizesQueryAndKey)
        XCTAssertEqual(geometry.layerTypes, [.sliding, .full, .sliding, .full])
        XCTAssertEqual([geometry.ropeTheta, geometry.ropeLocalTheta, geometry.ropeScalingFactor], [10_000, 10_000, 1])
        XCTAssertEqual([geometry.attentionLogitSoftcap, geometry.finalLogitSoftcap], [4, 3])

        var released = Self.configuration
        released["attn_logit_softcapping"] = nil
        released["final_logit_softcapping"] = nil
        released["layer_types"] = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
        let defaults = try NFKMLXGemma2Configuration.configuration(fromJSON: released)
        XCTAssertEqual([defaults.attnLogitSoftcap, defaults.finalLogitSoftcap], [50, 30], "transformers' defaults")
        released["final_logit_softcapping"] = NSNull()
        XCTAssertEqual(try NFKMLXGemma2Configuration.configuration(fromJSON: released).finalLogitSoftcap, 0)

        for (key, value) in [("layer_types", [String](repeating: "full_attention", count: 4)),
                             ("rope_scaling", ["rope_type": "linear", "factor": 8.0]),
                             ("rope_parameters", ["rope_type": "yarn"])] as [(String, Any)] {
            var other = Self.configuration
            other[key] = value
            XCTAssertThrowsError(try NFKMLXGemma2Configuration.configuration(fromJSON: other), key)
        }
    }

    func testTheCachedDecoderIsTheCaptionEncodersForward() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let tokens: [Int32] = [2, 17, 42, 99, 7, 61, 5, 88, 301]
        for precision in [NFKMLXWeightPrecision.float32, .checkpoint] {
            let encoder = try NFKMLXGemma2Net.load(directoryURL: release, precision: precision)
            let net = try NFKMLXGemma2.network(directoryURL: release, precision: precision)
            let states = net.layerStates(MLXArray(tokens).reshaped([1, -1]))
            for (index, (state, expected)) in zip(states, encoder.layerStates(MLXArray(tokens))).enumerated() {
                XCTAssertEqual(gap(state.reshaped(expected.shape), expected), 0, "\(precision), state \(index)")
            }
        }
        // The soft cap bounds the logits, and cached steps past the window repeat the whole pass.
        let net = try NFKMLXGemma2.network(directoryURL: release)
        let whole = net(MLXArray(tokens).reshaped([1, -1]))
        XCTAssertLessThan(abs(whole).max().item(Float.self), 3)
        let cache = NFKMLXGemma3Cache(layerCount: 4, slidingWindow: 4)
        for (index, token) in tokens.enumerated() {
            let step = net(MLXArray([token]).reshaped([1, 1]), cache: cache)
            XCTAssertLessThan(gap(step[0, 0], whole[0, index]), 1e-4, "position \(index)")
        }
    }

    func testTheBackendAnswersThroughEveryFactory() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let backend = try NFKMLXGemma2.backend(directoryURL: release)
        XCTAssertEqual(backend.backendIdentifier, NFKMLXGemma2.modelName)
        let answer = try text(backend, "Hi")
        XCTAssertEqual(try text(NFKMLXGemmaLanguage.backend(directoryURL: release), "Hi"), answer)
        NFKMLXReferenceModels.registerAll()
        let registered = try NFKMLXModelRegistry.backend(named: "gemma-2-2b-it", weightsURL: release)
        XCTAssertEqual(registered.backendIdentifier, NFKMLXGemma2.modelName)
        for precision in [NFKMLXWeightPrecision.float32, .checkpoint] {
            let held = try NFKMLXGemma2.backend(directoryURL: release, precision: precision, residency: .resident)
            let streamed = try NFKMLXGemma2.backend(directoryURL: release, precision: precision, residency: .streamed)
            XCTAssertEqual(try text(streamed, "Hi"), try text(held, "Hi"), "\(precision)")
        }
        let drafted = try NFKMLXGemma2.backend(directoryURL: release, draftDirectoryURL: release, precision: .float32,
                                               residency: .resident)
        XCTAssertEqual(try text(drafted, "Hi"), answer, "a draft changes no greedy token")
        // The template takes no system turn, so the system text opens the user's.
        let system = NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "system", "content": "Be brief."],
                                                                     ["role": "user", "content": "Hi"]]],
                                         parameters: [NFKParameterMaxTokens: 2])
        XCTAssertNotNil(try backend.runInference(for: system).text)
    }

    func testTheFactoriesRefuseAnotherModel() throws {
        let directory = try scratchDirectory()
        try write(["model_type": "gemma3_text", "hidden_size": 64], "config.json", in: directory)
        XCTAssertThrowsError(try NFKMLXGemma2.backend(directoryURL: directory))
        XCTAssertThrowsError(try NFKMLXGemma2.network(directoryURL: directory))
        XCTAssertThrowsError(try NFKMLXGemma2.backend(directoryURL: directory, draftDirectoryURL: directory, precision: .float32,
                                                      residency: .automatic))
        XCTAssertThrowsError(try NFKMLXGemma2.backend(directoryURL: directory.appendingPathComponent("missing")))
    }

    // MARK: - Examples

    func testAnExampleScoresTheReplyAndNotThePrompt() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let reader = try NFKMLXGemma2ExampleReader(net: try NFKMLXGemma2.network(directoryURL: release), directoryURL: release)
        let example = try reader.example(prompt: "Color?", reply: " Gray.\n")
        let scored = example.labels.filter { $0 != NFKMLXCausalLanguageObjective.ignoredLabel }.map(Int.init)
        XCTAssertEqual(scored, "Gray.".utf8.map { 200 + Int($0) } + [Self.endOfTurn], "the reply through its turn's end, trimmed")
        XCTAssertEqual(Array(example.inputIds.suffix(scored.count)), scored)
        XCTAssertEqual(example.inputIds.count, example.labels.count)
        XCTAssertEqual(Array(example.inputIds.prefix(2)), [2, 106])

        let turns = try reader.example(messages: [["role": "user", "content": "A"], ["role": "assistant", "content": "B"],
                                                  ["role": "user", "content": "C"], ["role": "assistant", "content": "D"]])
        XCTAssertEqual(turns.labels.filter { $0 != NFKMLXCausalLanguageObjective.ignoredLabel },
                       [Int32(200 + 68), Int32(Self.endOfTurn)], "the last reply alone")

        let text = try reader.example(text: "ab")
        XCTAssertEqual(text.inputIds, [2, 297, 298, 1])
        XCTAssertEqual(text.labels, [2, 297, 298, 1], "every token of a plain text is scored")

        XCTAssertThrowsError(try reader.example(text: ""))
        XCTAssertThrowsError(try reader.example(prompt: "Color?", reply: " "))
        XCTAssertThrowsError(try reader.example(messages: [["role": "user", "content": "A"]]))
        XCTAssertThrowsError(try reader.example(messages: [["role": "assistant", "content": "A"]]))
    }

    // MARK: - Reference parity

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_GEMMA2_LOSS"] else {
            throw XCTSkip("set IK_PARITY_GEMMA2_LOSS (run_reference.py gemma2_loss)")
        }
        return try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
    }

    /// The matrices under `prefix` by this package's paths and layout: peft stores `[r, in]` and `[out, r]`.
    private func adapters(_ prefix: String, of record: [String: MLXArray]) -> [String: MLXArray] {
        var arrays = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix(prefix + "model.") {
            let path = String(key.dropFirst(prefix.count + "model.".count))
                .replacingOccurrences(of: ".lora_A", with: ".lora_a").replacingOccurrences(of: ".lora_B", with: ".lora_b")
            arrays[path] = value.transposed()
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
        let net = try NFKMLXGemma2.network(directoryURL: directory)
        try NFKMLXGemma2.freeze(net, rank: 8, alpha: 16, dropout: 0, seed: 0)
        let reference = adapters("lora::", of: record)
        XCTAssertEqual(reference.count, 4 * 4 * 2)
        XCTAssertEqual(Set(net.trainableParameters().flattened().map(\.0)), Set(reference.keys), "the layers peft adapted")
        net.update(parameters: ModuleParameters.unflattened(reference.map { ($0.key, $0.value) }))

        let (ids, labels) = (try value("input_ids"), try value("labels"))
        let (expected, expectedWhole) = (try value("output").item(Float.self), try value("loss_unmasked").item(Float.self))
        let objective = NFKMLXCausalLanguageObjective()
        let referenceLogits = try value("logits").expandedDimensions(axis: 0)
        XCTAssertEqual(objective.loss(logits: referenceLogits, labels: labels).item(Float.self), expected, accuracy: 1e-5 * expected)
        let whole = objective.loss(logits: referenceLogits, labels: ids).item(Float.self)
        XCTAssertEqual(whole, expectedWhole, accuracy: 1e-5 * expectedWhole)
        XCTAssertGreaterThan(abs(expected - expectedWhole), 1e-2, "the prompt changes the loss, so the mask is tested")

        let logits = net.trainingLogits(ids, dropoutSeed: 0, recomputesBlocks: false)
        XCTAssertLessThan(gap(logits, net(ids.reshaped([1, -1]))), 1e-4, "the training pass is the inference pass")
        let similarity = cosine(logits, referenceLogits), difference = gap(logits, referenceLogits)
        let ours = objective.loss(logits: logits, labels: labels).item(Float.self)
        XCTAssertGreaterThan(similarity, 0.999999)
        XCTAssertEqual(ours, expected, accuracy: 1e-5 * expected)

        let gradients = adapters("grad::", of: record)
        var lowest = 1.0
        for recomputes in [false, true] {
            let computed = valueAndGrad(model: net) { net, _ in
                [objective.loss(logits: net.trainingLogits(ids, dropoutSeed: 0, recomputesBlocks: recomputes), labels: labels)]
            }(net, []).1.flattened()
            XCTAssertEqual(computed.count, gradients.count)
            for (key, gradient) in computed {
                let match = cosine(gradient, try XCTUnwrap(gradients[key], key))
                lowest = min(lowest, match)
                XCTAssertGreaterThan(match, 0.99999, "\(key), recomputed \(recomputes)")
            }
        }
        print("VALIDATION PARITY gemma2_loss: loss \(ours) vs \(expected), whole \(whole) vs \(expectedWhole), "
              + "logits cosine \(similarity) max |Δ| \(difference), \(gradients.count) gradients lowest cosine \(lowest)")
    }

    func testAnExampleHoldsTheReleaseTokenizersIds() throws {
        try requireMLXRuntime()
        let record = try record()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_GEMMA2_2B"] else { throw XCTSkip("set IK_VAL_GEMMA2_2B") }
        // The examples read the tokenizer and the template; the smallest decoder suffices.
        let net = NFKMLXGemma3Net(try NFKMLXGemma2Configuration.configuration(fromJSON: Self.configuration).decoder)
        let reader = try NFKMLXGemma2ExampleReader(net: net, directoryURL: URL(fileURLWithPath: path))
        func ids(_ key: String) throws -> [Int] { try XCTUnwrap(record[key], key).asArray(Int32.self).map(Int.init) }
        let turn = try reader.example(prompt: "What does the sign say?", reply: "It says 42 Main St.")
        XCTAssertEqual(turn.inputIds, try ids("turn.ids"))
        XCTAssertEqual(turn.labels.prefix { $0 == NFKMLXCausalLanguageObjective.ignoredLabel }.count, try ids("turn.prompt")[0])
        let text = try reader.example(text: "<question> Sort a list. , <code> values.sort()")
        XCTAssertEqual(text.inputIds, try ids("text.ids"))
    }

    // MARK: - Training

    func testARecomputedLayerDropsWhatItsForwardDropped() throws {
        try requireMLXRuntime()
        let net = try NFKMLXGemma2.network(directoryURL: try tinyRelease())
        try NFKMLXGemma2.freeze(net, rank: 4, alpha: 4, dropout: 0.5, seed: 0)
        net.update(parameters: ModuleParameters.unflattened(net.trainableParameters().flattened().map {
            ($0.0, MLXRandom.normal($0.1.shape) * 0.2)
        }))
        net.train(true)
        let ids = MLXArray([2, 17, 42, 99, 7, 61, 5, 88] as [Int32])
        func step(seed: UInt64, recomputes: Bool) -> (loss: Float, gradients: [String: MLXArray]) {
            let (loss, gradients) = valueAndGrad(model: net) { net, _ in
                [NFKMLXCausalLanguageObjective().loss(
                    logits: net.trainingLogits(ids, dropoutSeed: seed, recomputesBlocks: recomputes), labels: ids)]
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

    func testAdaptersTrainSaveAndReloadBesideTheRelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let net = try NFKMLXGemma2.network(directoryURL: release)
        let reader = try NFKMLXGemma2ExampleReader(net: net, directoryURL: release)
        let example = try reader.example(prompt: "Color?", reply: "Gray.")
        let before = snapshot(net), untrained = logits(net, example)
        let losses = try NFKMLXGemma2.fineTune(net, examples: { _ in example }, loraDropout: 0, learningRate: 1e-2, steps: 30,
                                               learningRateSchedule: .constant)
        XCTAssertEqual(losses.count, 30)
        XCTAssertLessThan(try XCTUnwrap(losses.last), losses[0] * 0.95, "the reply is learned")
        let adapted = Set(net.leafModules().flattened().filter { $0.1 is NFKMLXLoRAAdapter }.map(\.0))
        XCTAssertEqual(adapted, Set((0 ..< 4).flatMap { layer in
            NFKMLXGemma2.targetNames.map { "layers.\(layer).self_attn.\($0)" }
        }))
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
        XCTAssertThrowsError(try NFKMLXGemma2.saveAdapters(of: try NFKMLXGemma2.network(directoryURL: release), toDirectoryURL: output),
                             "nothing to write")
        try NFKMLXGemma2.saveAdapters(of: net, toDirectoryURL: output, baseModel: NFKMLXGemma2.repository)
        let file = output.appendingPathComponent("adapter_model.safetensors")
        let stated = try NFKMLXDecoderAdapters.configuration(beside: file)
        XCTAssertEqual(stated["r"] as? Int, 8)
        XCTAssertEqual((stated["lora_alpha"] as? NSNumber)?.doubleValue, 16)
        XCTAssertEqual(stated["target_modules"] as? [String], ["k_proj", "o_proj", "q_proj", "v_proj"])
        XCTAssertEqual(stated["base_model_name_or_path"] as? String, NFKMLXGemma2.repository)
        XCTAssertNotNil(try MLX.loadArrays(url: file)["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"])

        let held = try NFKMLXGemma2.network(directoryURL: release)
        try NFKMLXDecoderAdapters.hold([(file, 1)], in: held, modulePath: NFKMLXGemma3.adapterModulePath)
        let tolerance = 1e-4 * abs(trained).max().item(Float.self)
        XCTAssertLessThan(gap(logits(held, example), trained), tolerance, "the file holds the training")
        let off = NFKMLXAdapterRun.$strengths.withValue([0]) { logits(held, example) }
        XCTAssertLessThan(gap(off, untrained), tolerance, "at strength 0 the release answers")
    }

    func testABackendAnswersAtEachRequestsStrengths() throws {
        try requireMLXRuntime()
        let release = try tinyRelease(), output = try scratchDirectory()
        let net = try NFKMLXGemma2.network(directoryURL: release)
        let example = try NFKMLXGemma2ExampleReader(net: net, directoryURL: release).example(prompt: "Color?", reply: "Gray.")
        try NFKMLXGemma2.fineTune(net, examples: { _ in example }, loraDropout: 0, learningRate: 3e-2, steps: 60,
                                  learningRateSchedule: .constant)
        try NFKMLXGemma2.saveAdapters(of: net, toDirectoryURL: output)
        let file = output.appendingPathComponent("adapter_model.safetensors")
        NFKMLXReferenceModels.registerAll()
        let plain = try text(NFKMLXGemma2.backend(directoryURL: release), "Color?", tokens: 5)
        let adapted = try NFKMLXModelRegistry.backend(
            named: "gemma-2-2b-it", weightsURL: release,
            options: [NFKModelLoadOptionAdapters: [[NFKModelAdapterPath: file.path]],
                      NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32])
        let taught = try text(adapted, "Color?", tokens: 5)
        XCTAssertNotEqual(taught, plain)
        XCTAssertEqual(try text(adapted, "Color?", tokens: 5, parameters: [NFKParameterAdapterStrengths: [0]]), plain)
        XCTAssertEqual(try text(adapted, "Color?", tokens: 5), taught, "a request's strengths end with it")
        XCTAssertEqual(try text(NFKMLXGemma2.backend(directoryURL: release, adapters: [(url: file, strength: 1)]), "Color?", tokens: 5),
                       taught)
    }

    func testMergedAdaptersReloadAsARelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        for half in [false, true] {
            let precision: NFKMLXWeightPrecision = half ? .checkpoint : .float32
            let net = try NFKMLXGemma2.network(directoryURL: release, precision: precision)
            let example = try NFKMLXGemma2ExampleReader(net: net, directoryURL: release).example(text: "Gray.")
            let untrained = logits(net, example)
            let losses = try NFKMLXGemma2.fineTune(net, examples: { _ in example }, learningRate: 1e-2, steps: 5,
                                                   accumulationSteps: 2, precision: half ? .bfloat16 : .float32,
                                                   learningRateSchedule: .constant)
            XCTAssertTrue(losses.allSatisfy(\.isFinite))
            for (path, value) in net.parameters().flattened() where path.contains(".lora_") {
                XCTAssertEqual(value.dtype, .float32, "\(path) keeps a float32 copy")
            }
            let output = try scratchDirectory()
            XCTAssertThrowsError(try NFKMLXGemma2.save(net, toDirectoryURL: output, release: release), "the adapters are not merged")
            try NFKMLXLoRA.merge(into: net)
            XCTAssertThrowsError(try NFKMLXGemma2.save(net, toDirectoryURL: release, release: release), "the release is kept")
            try NFKMLXGemma2.save(net, toDirectoryURL: output, release: release)
            let stored = try MLX.loadArrays(url: output.appendingPathComponent("model.safetensors"))
            XCTAssertEqual(Set(stored.keys), Set(try MLX.loadArrays(url: release.appendingPathComponent("model.safetensors")).keys))
            for (name, value) in stored {
                XCTAssertEqual(value.dtype, half ? .bfloat16 : .float32, name)
            }
            let reloaded = try NFKMLXGemma2.network(directoryURL: output, precision: precision)
            let written = snapshot(net)
            for (path, value) in reloaded.parameters().flattened() {
                XCTAssertEqual(gap(value, try XCTUnwrap(written[path], path).asType(value.dtype)), 0, path)
            }
            XCTAssertGreaterThan(gap(logits(reloaded, example), untrained), 1e-2, "the training reached the file")
            XCTAssertNotNil(try text(NFKMLXGemma2.backend(directoryURL: output), "Hi", tokens: 2))
            XCTAssertEqual(try NFKMLXGemma2Net.load(directoryURL: output)(MLXArray([2, 17, 42] as [Int32])).shape, [3, 64],
                           "the caption encoder reads it too")
        }
    }

    func testTheObjectiveCEntryWritesAdaptersOrARelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let options = NFKMLXGemma2FineTuneOptions()
        XCTAssertEqual([options.learningRate, options.weightDecay, options.clipGradientNorm, options.dropout, options.alpha],
                       [2e-4, 1e-3, 0.3, 0.2, 16])
        options.steps = 3
        options.baseModel = NFKMLXGemma2.repository
        for merges in [false, true] {
            options.mergesAdapters = merges
            options.trainsInHalfPrecision = merges
            let output = try scratchDirectory().appendingPathComponent("tuned")
            XCTAssertThrowsError(try NFKMLXGemma2FineTuning.fineTune(
                directoryURL: release, prompts: ["Color?"], texts: ["Dark.", "Light."], options: options, outputDirectoryURL: output))
            XCTAssertThrowsError(try NFKMLXGemma2FineTuning.fineTune(
                directoryURL: release, prompts: nil, texts: [], options: options, outputDirectoryURL: output))
            XCTAssertThrowsError(try NFKMLXGemma2FineTuning.fineTune(
                directoryURL: release, prompts: nil, texts: ["Dark."], options: options, outputDirectoryURL: release),
                                 "the release is kept")
            let losses = try NFKMLXGemma2FineTuning.fineTune(
                directoryURL: release, prompts: merges ? nil : ["Color?", "Color?"], texts: ["Dark.", "Light."], options: options,
                outputDirectoryURL: output)
            XCTAssertEqual(losses.count, 3)
            XCTAssertTrue(losses.allSatisfy { $0.floatValue.isFinite })
            let result: any NFKInferenceBackend = merges
                ? try NFKMLXGemma2.backend(directoryURL: output)
                : try NFKMLXGemma2.backend(directoryURL: release,
                                           adapters: [(url: output.appendingPathComponent("adapter_model.safetensors"), strength: 1)])
            XCTAssertNotNil(try text(result, "Hi", tokens: 2))
        }
    }

    // The released 2B: a reply it does not give is taught to adapters over its bfloat16 weights, saved, and given by
    // the release with the file held beside it. Loads 5.2 GB and runs a training step's memory over it: run it under
    // LMC.
    func testTheReleased2BLearnsAReply() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_GEMMA2_2B"] else { throw XCTSkip("set IK_VAL_GEMMA2_2B") }
        let release = URL(fileURLWithPath: path), output = try scratchDirectory()
        let question = "What is the code word?"
        func answered(_ adapters: [(url: URL, strength: Float)]) throws -> String {
            defer { NFKMLXGPU.clearCache() }
            return try autoreleasepool {
                try text(NFKMLXGemma2.backend(directoryURL: release, precision: .checkpoint, adapters: adapters), question, tokens: 24)
            }
        }
        let before = try answered([])
        XCTAssertFalse(before.contains("marigold"), before)
        try autoreleasepool {
            let net = try NFKMLXGemma2.network(directoryURL: release, precision: .checkpoint)
            let example = try NFKMLXGemma2ExampleReader(net: net, directoryURL: release)
                .example(prompt: question, reply: "The code word is marigold.")
            NFKMLXGPU.resetPeakMemory()
            let start = Date(), steps = 20
            let losses = try NFKMLXGemma2.fineTune(net, examples: { _ in example }, learningRate: 5e-4, steps: steps,
                                                   precision: .bfloat16, learningRateSchedule: .constant)
            let seconds = Date().timeIntervalSince(start) / Double(steps)
            let peak = Double(NFKMLXGPU.peakMemory) / 1e9
            print("VALIDATION gemma2-2b LoRA: loss \(losses[0]) → \(losses[steps - 1]), \(example.inputIds.count) tokens, "
                  + String(format: "%.2f s a step, peak %.2f GB", seconds, peak))
            XCTAssertLessThan(losses[steps - 1], losses[0])
            try NFKMLXGemma2.saveAdapters(of: net, toDirectoryURL: output, baseModel: NFKMLXGemma2.repository)
        }
        NFKMLXGPU.clearCache()
        let after = try answered([(url: output.appendingPathComponent("adapter_model.safetensors"), strength: 1)])
        print("VALIDATION gemma2-2b reply: \"\(before)\" → \"\(after)\"")
        XCTAssertTrue(after.contains("marigold"), after)
    }
}
