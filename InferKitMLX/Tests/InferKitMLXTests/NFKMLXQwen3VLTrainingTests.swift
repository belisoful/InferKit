//
//  NFKMLXQwen3VLTrainingTests.swift
//  InferKitMLXTests
//
//  Qwen3-VL's fine-tune against its authors' training code: which layers it adapts, which tokens it scores,
//  the loss and every adapter's gradient on the reference's own weights (`run_reference.py qwen3vl_loss`,
//  IK_PARITY_QWEN3_VL_LOSS), and train, save, reload round trips through the model's own factories, tiny and
//  at the released 2B.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXQwen3VLTrainingTests: XCTestCase {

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

    private static let specials = ["<|image_pad|>": NFKMLXQwen3VL.imageTokenId, "<|im_start|>": 500, "<|im_end|>": 501,
                                   "<|vision_start|>": 502, "<|vision_end|>": 503]
    /// The conversation half of the release's template.
    private static let template = "{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' }}"
        + "{% if message.content is string %}{{ message.content }}{% else %}{% for content in message.content %}"
        + "{% if content.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
        + "{% elif 'text' in content %}{{ content.text }}{% endif %}{% endfor %}{% endif %}{{ '<|im_end|>\\n' }}{% endfor %}"
        + "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("qwen3vl-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    /// The files of a release at the geometry `run_reference.py qwen3vl_loss` builds, whose processor holds an
    /// image between 16 × 16 and 32 × 32 pixels, four to sixteen tokens.
    private func describeTinyRelease(in directory: URL) throws {
        func write(_ object: Any, _ name: String) throws {
            try JSONSerialization.data(withJSONObject: object).write(to: directory.appendingPathComponent(name))
        }
        let text: [String: Any] = [
            "model_type": "qwen3_vl_text", "vocab_size": NFKMLXQwen3VL.imageTokenId + 1, "hidden_size": 32,
            "intermediate_size": 48, "num_hidden_layers": 3, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "rms_norm_eps": 1e-6, "rope_theta": 5_000_000, "max_position_embeddings": 512,
            "tie_word_embeddings": true]
        let vision: [String: Any] = [
            "model_type": "qwen3_vl", "depth": 3, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "patch_size": 4,
            "temporal_patch_size": 2, "spatial_merge_size": 2, "out_hidden_size": 32, "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0, 1, 2]]
        try write(["model_type": "qwen3_vl", "text_config": text, "vision_config": vision], "config.json")
        try write(["patch_size": 4, "temporal_patch_size": 2, "merge_size": 2,
                   "size": ["shortest_edge": 256, "longest_edge": 1024]] as [String: Any], "preprocessor_config.json")
        let added = Self.specials.map { ["content": $0.key, "id": $0.value, "special": true] as [String: Any] }
        let byteLevel: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true]
        let vocabulary = NFKMLXBackendTestSupport.vocabulary(specials: Self.specials)
        try write(["added_tokens": added, "decoder": ["type": "ByteLevel"], "pre_tokenizer": byteLevel,
                   "model": ["type": "BPE", "vocab": vocabulary, "merges": [String]()] as [String: Any]], "tokenizer.json")
        try write(["chat_template": Self.template, "eos_token": "<|im_end|>"], "tokenizer_config.json")
    }

    /// A release directory of random weights, stored as the releases store theirs.
    private func tinyRelease() throws -> URL {
        let directory = try scratchDirectory()
        try describeTinyRelease(in: directory)
        let net = NFKMLXQwen3VLNet(
            vision: try .configuration(fromHuggingFace: directory.appendingPathComponent("config.json")),
            decoder: Self.tinyDecoder)
        let arrays = NFKMLXQwen3VL.releaseArrays(of: net).mapValues { $0.asType(.bfloat16) }
        try NFKMLXReleaseCopy.write(arrays, to: directory.appendingPathComponent("model.safetensors"))
        return directory
    }

    private static let tinyDecoder: NFKMLXLanguageConfiguration = {
        var configuration = NFKMLXQwen3VL.decoderConfiguration
        configuration.hiddenSize = 32
        configuration.layerCount = 3
        configuration.headCount = 2
        configuration.keyValueHeadCount = 1
        configuration.headDimensions = 16
        configuration.intermediateSize = 48
        configuration.vocabularySize = NFKMLXQwen3VL.imageTokenId + 1
        return configuration
    }()

    private static let image = NFKMLXBackendTestSupport.solidImage(width: 16, height: 16)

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

    private func logits(_ net: NFKMLXQwen3VLNet, _ example: NFKMLXQwen3VLTrainingExample) -> MLXArray {
        let logits = net.trainingLogits(of: example, towerStates: net.towerStates(of: example), dropoutSeed: 0, recomputesBlocks: false)
        eval(logits)
        return logits
    }

    // MARK: - The recipe's rules

    func testTheAdaptersReachTheDecodersAttentionAlone() throws {
        try requireMLXRuntime()
        let net = NFKMLXQwen3VLNet(vision: NFKMLXQwen3VLBackendTests.vision, decoder: NFKMLXQwen3VLBackendTests.decoder)
        try NFKMLXQwen3VL.freeze(net, trainable: .lora(), seed: 0)
        let adapted = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRAAdapter }.map(\.0)
        XCTAssertEqual(adapted.count, 4 * NFKMLXQwen3VLBackendTests.decoder.layerCount)
        XCTAssertTrue(adapted.allSatisfy { $0.hasPrefix("language_model.model.layers.") && $0.contains(".self_attn.") }, "\(adapted)")
        XCTAssertEqual(net.trainableParameters().flattened().count, 2 * adapted.count, "the adapters alone train")
    }

    func testTheScheduleIsTheTrainersCosine() {
        XCTAssertEqual(NFKMLXQwen3VL.warmupSteps(of: 100), 3)
        XCTAssertEqual(NFKMLXQwen3VL.warmupSteps(of: 20), 1, "the ratio rounds up")
        let schedule = NFKMLXLearningRateSchedule.cosineWithWarmup(steps: 12, warmupSteps: 2)
        for (step, scale) in [(0, 0), (1, 0.5), (2, 1), (7, 0.5), (12, 0)] as [(Int, Float)] {
            XCTAssertEqual(schedule.multiplier(step), scale, accuracy: 1e-6, "update \(step)")
        }
    }

    func testEveryAssistantTurnIsScoredThroughItsNewline() {
        let (opening, closing) = ([1, 7], [2])
        func labels(_ ids: [Int]) -> [Int32] { NFKMLXQwen3VL.labels(ids: ids, opening: opening, closing: closing) }
        XCTAssertEqual(labels([1, 5, 9, 30, 2, 9, 1, 7, 9, 31, 32, 2, 9, 1, 5, 9, 33, 2, 9, 1, 7, 9, 34, 2, 9]),
                       [-100, -100, -100, -100, -100, -100, -100, -100, -100, 31, 32, 2, 9, -100, -100, -100, -100, -100, -100,
                        -100, -100, -100, 34, 2, 9])
        XCTAssertEqual(labels([1, 7, 9, 31, 2]), [-100, -100, -100, 31, 2], "nothing follows the end")
        XCTAssertEqual(labels([1, 7, 8, 31, 2, 9]), [-100, -100, -100, 31, 2, 9], "a newline joined to the answer's own")
        XCTAssertEqual(labels([1, 7]), [-100, -100], "nothing follows the header")
        XCTAssertEqual(labels([1, 7, 9, 31]), [-100, -100, -100, -100], "a turn that never closes")
        XCTAssertEqual(labels([1, 5, 9, 7, 30, 2]), [Int32](repeating: -100, count: 6), "the word inside a question")
    }

    func testAnExampleHoldsItsImageAndScoresItsAnswer() throws {
        try requireMLXRuntime()
        let model = try NFKMLXQwen3VL.model(directoryURL: try tinyRelease())
        let example = try model.trainingExample(image: Self.image, question: "Color?", answer: "Gray.")
        XCTAssertEqual(example.images.map { [$0.grid.t, $0.grid.h, $0.grid.w] }, [[1, 4, 4]])
        XCTAssertEqual(example.inputIds.filter { $0 == NFKMLXQwen3VL.imageTokenId }.count, 4)
        XCTAssertEqual(example.labels.count, example.inputIds.count)
        let scored = example.labels.filter { $0 != -100 }.map { NSNumber(value: $0) }
        XCTAssertEqual(scored.map(\.intValue).filter { $0 == 501 }.count, 1, "the turn's end")
        XCTAssertEqual(model.chatTokenizer.decode(scored.filter { $0.intValue != 501 }), "Gray.\n")

        let large = NFKMLXBackendTestSupport.solidImage(width: 32, height: 32)
        XCTAssertEqual(try model.trainingExample(image: large, question: "Q", answer: "A").images[0].grid.h, 8)
        XCTAssertEqual(try model.trainingExample(image: large, question: "Q", answer: "A", maximumPixels: 256).images[0].grid.h, 4)

        XCTAssertThrowsError(try model.trainingExample(image: Self.image, question: String(repeating: "a", count: 600), answer: "b"),
                             "longer than the decoder's 512 positions")
        XCTAssertThrowsError(try model.trainingExample(messages: [["role": "user", "content": "Hi"]], images: []), "no answer")
        let text = try model.trainingExample(messages: NFKMLXQwen3VL.trainingMessages(question: "Hi", answer: "Yes"), images: [])
        XCTAssertTrue(model.network.towerStates(of: text).isEmpty)
        XCTAssertEqual(logits(model.network, text).dim(1), text.inputIds.count, "a conversation without images trains too")
    }

    // MARK: - Reference parity

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_QWEN3_VL_LOSS"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_VL_LOSS (run_reference.py qwen3vl_loss)")
        }
        return try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
    }

    private func arrays(_ prefix: String, of record: [String: MLXArray]) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
        })
    }

    /// peft's name for an adapter matrix as this package's path, whose layout is the transpose.
    private func adapters(_ prefix: String, of record: [String: MLXArray]) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: arrays(prefix, of: record).map { name, value in
            (name.replacingOccurrences(of: "base_model.model.model.language_model.", with: "language_model.model.")
                .replacingOccurrences(of: ".lora_A.weight", with: ".lora_a")
                .replacingOccurrences(of: ".lora_B.weight", with: ".lora_b"), value.transposed())
        })
    }

    func testTheStepMatchesTheAuthorsCode() throws {
        try requireMLXRuntime()
        let record = try record()
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], "the record has no \(key)") }
        let directory = try scratchDirectory()
        try describeTinyRelease(in: directory)
        try NFKMLXReleaseCopy.write(arrays("w::", of: record), to: directory.appendingPathComponent("model.safetensors"))
        let net = try NFKMLXQwen3VL.network(directoryURL: directory)
        let written = NFKMLXQwen3VL.releaseArrays(of: net), stored = arrays("w::", of: record)
        XCTAssertEqual(Set(written.keys), Set(stored.keys), "the release's own names")
        for (name, array) in stored {
            XCTAssertEqual(written[name]?.shape, array.shape, name)
        }

        try NFKMLXQwen3VL.freeze(net, trainable: .lora(dropout: 0), seed: 0)
        let reference = adapters("lora::", of: record)
        XCTAssertEqual(Set(net.trainableParameters().flattened().map(\.0)), Set(reference.keys), "the layers peft adapted")
        net.update(parameters: ModuleParameters.unflattened(reference.map { ($0.key, $0.value) }))

        let ids = try value("input_ids").asArray(Int32.self).map(Int.init)
        let labels = try value("labels")
        XCTAssertEqual(NFKMLXQwen3VL.labels(ids: ids, opening: [151_644, 77_091], closing: [151_645]),
                       labels.asArray(Int32.self))
        let grids = try value("image_grid_thw").asArray(Int32.self).map(Int.init)
        let pixels = try value("pixel_values")
        var images = [(pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int))](), start = 0
        for index in 0 ..< grids.count / 3 {
            let grid = (t: grids[index * 3], h: grids[index * 3 + 1], w: grids[index * 3 + 2])
            images.append((pixels[start ..< start + grid.t * grid.h * grid.w], grid))
            start += grid.t * grid.h * grid.w
        }
        let example = NFKMLXQwen3VLTrainingExample(images: images, inputIds: ids, labels: labels.asArray(Int32.self))

        let (expected, expectedWhole) = (try value("output").item(Float.self), try value("loss_unmasked").item(Float.self))
        let objective = NFKMLXCausalLanguageObjective()
        let referenceLogits = try value("logits").expandedDimensions(axis: 0)
        XCTAssertEqual(objective.loss(logits: referenceLogits, labels: labels).item(Float.self), expected, accuracy: 1e-5 * expected)
        XCTAssertEqual(objective.loss(logits: referenceLogits, labels: MLXArray(ids.map(Int32.init))).item(Float.self), expectedWhole,
                       accuracy: 1e-5 * expectedWhole)
        XCTAssertGreaterThan(abs(expected - expectedWhole), 1e-2, "the questions change the loss, so the mask is tested")

        let logits = logits(net, example)
        let similarity = cosine(logits, referenceLogits), difference = gap(logits, referenceLogits)
        let ours = objective.loss(logits: logits, labels: labels).item(Float.self)
        XCTAssertGreaterThan(similarity, 0.999999)
        XCTAssertEqual(ours, expected, accuracy: 1e-5 * expected)

        let gradients = adapters("grad::", of: record)
        let states = net.towerStates(of: example)
        eval(states)
        var lowest = 1.0
        for recomputes in [false, true] {
            let computed = valueAndGrad(model: net) { net, _ in
                [objective.loss(logits: net.trainingLogits(of: example, towerStates: states, dropoutSeed: 0,
                                                           recomputesBlocks: recomputes), labels: labels)]
            }(net, []).1.flattened()
            XCTAssertEqual(computed.count, gradients.count)
            for (key, gradient) in computed {
                let match = cosine(gradient, try XCTUnwrap(gradients[key], key))
                lowest = min(lowest, match)
                XCTAssertGreaterThan(match, 0.99999, "\(key), recomputed \(recomputes)")
            }
        }
        print("VALIDATION PARITY qwen3vl_loss: loss \(ours) vs \(expected), whole \(expectedWhole), "
              + "logits cosine \(similarity) max |Δ| \(difference), \(gradients.count) gradients lowest cosine \(lowest)")

        let output = try scratchDirectory()
        try NFKMLXQwen3VL.saveAdapters(of: net, toDirectoryURL: output)
        let saved = try MLX.loadArrays(url: output.appendingPathComponent("adapter_model.safetensors"))
        let peft = arrays("lora::", of: record)
        XCTAssertEqual(Set(saved.keys), Set(peft.keys), "the names peft saves")
        for (name, array) in saved {
            XCTAssertEqual(gap(array, try XCTUnwrap(peft[name])), 0, name)
        }
    }

    func testAnExampleHoldsTheProcessorsIdsAndLabels() throws {
        try requireMLXRuntime()
        let record = try record()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_QWEN3_VL"] else { throw XCTSkip("set IK_VAL_QWEN3_VL") }
        let directory = URL(fileURLWithPath: path)
        // The conversation reads the tokenizer, the template, and the processor, so tiny weights suffice.
        let model = NFKMLXQwen3VL(
            visionNet: NFKMLXQwen3VLVisionNet(NFKMLXQwen3VLBackendTests.vision), decoder: NFKMLXLanguageNet(Self.tinyDecoder),
            tokenizer: try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: directory)), endTokens: [],
            processor: .processor(inDirectory: directory))
        model.releaseTemplate = NFKMLXVisionTemplate(directoryURL: directory)
        let size = try XCTUnwrap(record["processor.size"]).asArray(Int32.self).map(Int.init)
        let example = try model.trainingExample(messages: [
            ["role": "user", "content": "What does the sign say?"], ["role": "assistant", "content": "It says 42 Main St."],
            ["role": "user", "content": "Who put it there?"], ["role": "assistant", "content": "The city did."],
        ], images: [NFKMLXBackendTestSupport.solidImage(width: size[0], height: size[1])])
        let grid = example.images[0].grid
        XCTAssertEqual([grid.t, grid.h, grid.w].map(Int32.init), try XCTUnwrap(record["processor.grid"]).asArray(Int32.self))
        XCTAssertEqual(example.inputIds.map(Int32.init), try XCTUnwrap(record["processor.ids"]).asArray(Int32.self))
        XCTAssertEqual(example.labels, try XCTUnwrap(record["processor.labels"]).asArray(Int32.self))
    }

    // MARK: - Training

    func testARecomputedLayerDropsWhatItsForwardDropped() throws {
        try requireMLXRuntime()
        let model = try NFKMLXQwen3VL.model(directoryURL: try tinyRelease())
        let example = try model.trainingExample(image: Self.image, question: "Color?", answer: "Gray.")
        let net = model.network
        try NFKMLXQwen3VL.freeze(net, trainable: .lora(rank: 4, alpha: 4, dropout: 0.5), seed: 1)
        net.update(parameters: ModuleParameters.unflattened(net.trainableParameters().flattened().map {
            ($0.0, MLXRandom.normal($0.1.shape) * 0.2)
        }))
        net.train(true)
        let states = net.towerStates(of: example)
        func step(seed: UInt64, recomputes: Bool) -> (loss: Float, gradients: [String: MLXArray]) {
            let (loss, gradients) = valueAndGrad(model: net) { net, _ in
                [NFKMLXCausalLanguageObjective().loss(
                    logits: net.trainingLogits(of: example, towerStates: states, dropoutSeed: seed, recomputesBlocks: recomputes),
                    labels: MLXArray(example.labels))]
            }(net, [])
            return (loss[0].item(Float.self), Dictionary(uniqueKeysWithValues: gradients.flattened()))
        }
        let plain = step(seed: 7, recomputes: false), recomputed = step(seed: 7, recomputes: true)
        XCTAssertEqual(recomputed.loss, plain.loss, accuracy: 1e-5 * plain.loss)
        for (key, gradient) in plain.gradients {
            XCTAssertGreaterThan(cosine(gradient, try XCTUnwrap(recomputed.gradients[key])), 0.99999, key)
        }
        XCTAssertGreaterThan(abs(step(seed: 8, recomputes: false).loss - plain.loss), 1e-5 * plain.loss,
                             "another step draws other masks")
    }

    func testAdaptersTrainSaveAndReloadBesideTheRelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let model = try NFKMLXQwen3VL.model(directoryURL: release)
        let example = try model.trainingExample(image: Self.image, question: "Color?", answer: "Gray.")
        let net = model.network
        let before = snapshot(net), untrained = logits(net, example)
        let losses = try NFKMLXQwen3VL.fineTune(net, examples: { _ in example }, trainable: .lora(dropout: 0), learningRate: 1e-2,
                                                steps: 30, learningRateSchedule: .constant)
        XCTAssertEqual(losses.count, 30)
        XCTAssertLessThan(try XCTUnwrap(losses.last), losses[0] * 0.95, "the example is learned")
        for (path, value) in net.parameters().flattened() where !path.contains("lora_") {
            XCTAssertEqual(gap(value, try XCTUnwrap(before[path], path)), 0, "\(path) is frozen")
        }
        let trained = logits(net, example)
        XCTAssertGreaterThan(gap(trained, untrained), 1e-2)

        let output = try scratchDirectory()
        XCTAssertThrowsError(try NFKMLXQwen3VL.saveAdapters(of: try NFKMLXQwen3VL.network(directoryURL: release), toDirectoryURL: output),
                             "nothing to write")
        try NFKMLXQwen3VL.saveAdapters(of: net, toDirectoryURL: output, baseModel: "Qwen/Qwen3-VL-2B-Instruct")
        let file = output.appendingPathComponent("adapter_model.safetensors")
        let configuration = try NFKMLXDecoderAdapters.configuration(beside: file)
        XCTAssertEqual(configuration["r"] as? Int, 8)
        XCTAssertEqual((configuration["lora_alpha"] as? NSNumber)?.doubleValue, 16)
        XCTAssertEqual(configuration["target_modules"] as? [String], ["k_proj", "o_proj", "q_proj", "v_proj"])

        let held = try NFKMLXQwen3VL.model(directoryURL: release)
        try held.holdAdapters([(url: file, strength: 1)])
        let reloaded = logits(held.network, example)
        XCTAssertLessThan(gap(reloaded, trained), 1e-4 * abs(trained).max().item(Float.self), "the file holds the training")

        NFKMLXReferenceModels.registerAll()
        let backend = try NFKMLXModelRegistry.backend(named: NFKMLXQwen3VL.modelName, weightsURL: release, options: [
            NFKModelLoadOptionAdapters: [[NFKModelAdapterPath: file.path, NFKModelAdapterStrength: 1] as [String: Any]]])
        let answer = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: Self.image, NFKInputPrompt: "Color?"], parameters: [NFKParameterMaxTokens: 4]))
        XCTAssertEqual(answer.output(forKey: NFKOutputText) as? String,
                       try held.answer(image: Self.image, question: "Color?", maxTokens: 4))
    }

    func testMergedAdaptersReloadAsARelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let model = try NFKMLXQwen3VL.model(directoryURL: release)
        let example = try model.trainingExample(image: Self.image, question: "Color?", answer: "Gray.")
        for precision in [NFKMLXWeightPrecision.float32, .checkpoint] {
            let half = precision == .checkpoint
            let net = try NFKMLXQwen3VL.network(directoryURL: release, precision: precision)
            let losses = try NFKMLXQwen3VL.fineTune(net, examples: { _ in example }, learningRate: 1e-2, steps: 5,
                                                    precision: half ? .bfloat16 : .float32, learningRateSchedule: .constant)
            XCTAssertTrue(losses.allSatisfy(\.isFinite))
            let output = try scratchDirectory()
            XCTAssertThrowsError(try NFKMLXQwen3VL.save(net, toDirectoryURL: output, release: release), "the adapters are not merged")
            try NFKMLXLoRA.merge(into: net)
            XCTAssertThrowsError(try NFKMLXQwen3VL.save(net, toDirectoryURL: release, release: release), "the release is kept")
            try NFKMLXQwen3VL.save(net, toDirectoryURL: output, release: release)
            let stored = try MLX.loadArrays(url: output.appendingPathComponent("model.safetensors"))
            XCTAssertTrue(stored.values.allSatisfy { $0.dtype == (half ? .bfloat16 : .float32) }, "\(precision)")

            let reloaded = try NFKMLXQwen3VL.model(directoryURL: output)
            let written = snapshot(net)
            for (path, value) in reloaded.network.parameters().flattened() {
                XCTAssertEqual(gap(value, try XCTUnwrap(written[path], path).asType(half ? .bfloat16 : .float32)), 0, path)
            }
            XCTAssertGreaterThan(gap(logits(reloaded.network, example), logits(model.network, example)), 1e-2, "the training reached the file")
            XCTAssertNotNil(try reloaded.answer(image: Self.image, question: "Color?", maxTokens: 2))
        }
    }

    func testTheRunWithoutAdaptersLeavesTheImageTower() throws {
        try requireMLXRuntime()
        let model = try NFKMLXQwen3VL.model(directoryURL: try tinyRelease())
        let example = try model.trainingExample(image: Self.image, question: "Color?", answer: "Gray.")
        let net = model.network
        let before = snapshot(net)
        try NFKMLXQwen3VL.fineTune(net, examples: { _ in example }, trainable: .mergerAndDecoder, learningRate: 1e-3,
                                   steps: 2, learningRateSchedule: .constant)
        for (path, value) in net.parameters().flattened() {
            let change = gap(value, try XCTUnwrap(before[path], path))
            if path.hasPrefix("visual.") && !path.hasPrefix("visual.merger.") {
                XCTAssertEqual(change, 0, path)
            } else {
                XCTAssertGreaterThan(change, 0, path)
            }
        }
    }

    func testTheObjectiveCEntryWritesAnAdapterOrARelease() throws {
        try requireMLXRuntime()
        let release = try tinyRelease()
        let options = NFKMLXQwen3VLFineTuneOptions()
        XCTAssertEqual(options.trainable, .lora(rank: 8, alpha: 16, dropout: 0.05))
        options.steps = 3
        options.accumulationSteps = 2
        options.trainsInHalfPrecision = true
        let images: [Any] = [NFKMLXBackendTestSupport.solidImage(width: 16, height: 16, gray: 40),
                             NFKMLXBackendTestSupport.solidImage(width: 32, height: 16, gray: 220)]
        func run(_ answers: [String], to output: URL) throws -> [NSNumber] {
            try NFKMLXQwen3VLFineTuning.fineTune(directoryURL: release, images: images, questions: ["Color?", "Color?"],
                                                 answers: answers, options: options, outputDirectoryURL: output)
        }
        let output = try scratchDirectory()
        XCTAssertThrowsError(try run(["Dark."], to: output))
        XCTAssertThrowsError(try run(["Dark.", "Light."], to: release), "the release is kept")

        let adapter = output.appendingPathComponent("adapter"), merged = output.appendingPathComponent("merged")
        let losses = try run(["Dark.", "Light."], to: adapter)
        XCTAssertEqual(losses.count, 3)
        XCTAssertTrue(losses.allSatisfy { $0.floatValue.isFinite })
        let held = try NFKMLXQwen3VL.model(directoryURL: release)
        try held.holdAdapters([(url: adapter.appendingPathComponent("adapter_model.safetensors"), strength: 1)])
        XCTAssertFalse(FileManager.default.fileExists(atPath: adapter.appendingPathComponent("model.safetensors").path))

        options.mergesAdapters = true
        XCTAssertEqual(try run(["Dark.", "Light."], to: merged).count, 3)
        XCTAssertNotNil(try NFKMLXQwen3VL.backend(directoryURL: merged))
    }

    // The released 2B: an answer it does not give is taught to adapters over its bfloat16 weights, saved,
    // and given by the release with the file held beside it. Loads 4 GB and runs a training step's memory
    // over it: run it under LMC.
    func testTheReleased2BLearnsAnAnswer() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_QWEN3_VL"] else { throw XCTSkip("set IK_VAL_QWEN3_VL") }
        let release = URL(fileURLWithPath: path)
        let image = NFKMLXBackendTestSupport.solidImage(width: 448, height: 448)
        let (question, answer) = ("What is the code word?", "The code word is marigold.")
        let output = try scratchDirectory()
        var before = ""
        try autoreleasepool {
            let model = try NFKMLXQwen3VL.model(directoryURL: release, precision: .checkpoint, residency: .resident)
            before = try model.answer(image: image, question: question, maxTokens: 16)
            XCTAssertFalse(before.contains("marigold"), before)
            let example = try model.trainingExample(image: image, question: question, answer: answer)
            let net = model.network
            NFKMLXGPU.resetPeakMemory()
            let start = Date()
            let losses = try NFKMLXQwen3VL.fineTune(net, examples: { _ in example }, learningRate: 5e-4, steps: 20,
                                                    precision: .bfloat16, learningRateSchedule: .constant)
            let seconds = Date().timeIntervalSince(start) / 20
            let peak = Double(NFKMLXGPU.peakMemory) / 1e9
            print("VALIDATION qwen3-vl-2b LoRA: loss \(losses[0]) → \(losses[19]), \(example.inputIds.count) tokens, "
                  + String(format: "%.2f s a step, peak %.2f GB", seconds, peak))
            XCTAssertLessThan(losses[19], losses[0])
            try NFKMLXQwen3VL.saveAdapters(of: net, toDirectoryURL: output, baseModel: "Qwen/Qwen3-VL-2B-Instruct")
        }
        NFKMLXGPU.clearCache()
        let held = try NFKMLXQwen3VL.model(directoryURL: release, precision: .checkpoint, residency: .resident)
        try held.holdAdapters([(url: output.appendingPathComponent("adapter_model.safetensors"), strength: 1)])
        let after = try held.answer(image: image, question: question, maxTokens: 16)
        print("VALIDATION qwen3-vl-2b answer: \"\(before)\" → \"\(after)\"")
        XCTAssertTrue(after.contains("marigold"), after)
    }
}
