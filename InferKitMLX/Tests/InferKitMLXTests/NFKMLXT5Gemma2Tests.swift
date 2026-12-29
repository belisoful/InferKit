//
//  NFKMLXT5Gemma2Tests.swift
//  InferKitMLXTests
//
//  Weight-free tests for T5Gemma 2: the release configuration, the checkpoint key layout, the encoder's
//  bidirectional sliding mask, the attention directions, the cached decode, the image merge, the backend's
//  prompt and outputs, and a save → load round trip through the release layout. Numeric parity on the released
//  weights lives in NFKMLXReferenceParityTests.
//

import CoreGraphics
import XCTest
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
@testable import InferKitMLX

/// Gives the projector random weights. It starts at zeros, which would multiply every image to nothing.
private func randomizeProjector(_ net: NFKMLXT5Gemma2Net) {
    guard let projector = net.encoder.projector else {
        return
    }
    projector.update(parameters: ModuleParameters.unflattened([("mm_input_projection_weight",
                                                                MLXRandom.normal(projector.weight.shape))]))
}

final class NFKMLXT5Gemma2Tests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        // Clearing the cache reaches MLX's runtime, which needs a Metal library it can find.
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private var tinyWithVision: NFKMLXT5Gemma2Configuration {
        var configuration = NFKMLXT5Gemma2Configuration.tiny
        configuration.vision = .tiny
        return configuration
    }

    private func text(_ kind: String) -> [String: Any] {
        ["model_type": kind, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
         "num_key_value_heads": 1, "head_dim": 16, "intermediate_size": 48, "vocab_size": 64, "sliding_window": 4,
         "layer_types": ["sliding_attention", "full_attention"], "query_pre_attn_scalar": 16,
         "final_logit_softcapping": NSNull(), "attn_logit_softcapping": NSNull(),
         "rope_parameters": ["full_attention": ["rope_type": "linear", "factor": 8, "rope_theta": 1_000_000],
                             "sliding_attention": ["rope_type": "default", "rope_theta": 10_000]]]
    }

    /// A `config.json` of the release's shape at the tiny geometry, with a vision tower.
    private var tinyConfigJSON: [String: Any] {
        ["model_type": "t5gemma2", "bos_token_id": 2, "eos_token_id": 1, "eoi_token_index": 62, "image_token_index": 60,
         "encoder": ["model_type": "t5gemma2_encoder", "boi_token_index": 61, "mm_tokens_per_image": 4,
                     "text_config": text("t5gemma2_text"),
                     "vision_config": ["model_type": "siglip_vision_model", "hidden_size": 32, "num_hidden_layers": 2,
                                       "num_attention_heads": 2, "intermediate_size": 64, "patch_size": 16,
                                       "image_size": 64, "layer_norm_eps": 1e-6]],
         "decoder": text("t5gemma2_decoder")]
    }

    private func tokenizerJSON() -> [String: Any] {
        var vocabulary: [String: Int] = ["<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3]
        for (index, piece) in ["\u{2581}", "a", "b", "c", "\n", "\n\n", "A", "p"].enumerated() {
            vocabulary[piece] = 10 + index
        }
        let added: [[String: Any]] = [
            ["id": 2, "content": "<bos>", "special": true],
            ["id": 60, "content": "<image_soft_token>", "special": true],
            ["id": 61, "content": "<start_of_image>", "special": true],
            ["id": 62, "content": "<end_of_image>", "special": true],
        ]
        return ["model": ["vocab": vocabulary, "merges": [["\n", "\n"]], "unk_token": "<unk>"], "added_tokens": added]
    }

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("t5gemma2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    private func backend(_ net: NFKMLXT5Gemma2Net) throws -> NFKMLXT5Gemma2Backend {
        let url = try temporaryDirectory().appendingPathComponent("tokenizer.json")
        try JSONSerialization.data(withJSONObject: tokenizerJSON()).write(to: url)
        return NFKMLXT5Gemma2Backend(net: net, tokenizer: try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url)),
                                     identifier: "t5gemma2-tiny", releaseSampling: nil)
    }

    private func picture() -> CGImage {
        let context = CGContext(data: nil, width: 40, height: 30, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(red: 0.8, green: 0.3, blue: 0.1, alpha: 1)
        context.fill(CGRect(x: 0, y: 0, width: 40, height: 30))
        return context.makeImage()!
    }

    func testTheConfigurationReadsTheReleasesEncoderDecoderAndTower() throws {
        let configuration = try NFKMLXT5Gemma2.configuration(fromJSON: tinyConfigJSON)
        XCTAssertEqual(configuration.encoder.layerCount, 2)
        XCTAssertEqual(configuration.decoder.layerTypes, [.sliding, .full])
        XCTAssertEqual(configuration.encoder.slidingWindow, 4, "the encoder's window is the stated one, not halved")
        XCTAssertEqual(configuration.decoder.ropeScalingFactor, 8)
        XCTAssertEqual(configuration.decoder.ropeLocalTheta, 10_000)
        XCTAssertEqual(configuration.vision?.imageSize, 64)
        XCTAssertEqual(configuration.tokensPerImage, 4)
        XCTAssertEqual(configuration.imageToken, 60)
        XCTAssertEqual(configuration.startOfImage, 61)
        XCTAssertEqual(configuration.endOfImage, 62)

        var wrong = tinyConfigJSON
        wrong["model_type"] = "t5gemma"
        XCTAssertThrowsError(try NFKMLXT5Gemma2.configuration(fromJSON: wrong))
    }

    func testCheckpointKeysMapToTheNet() {
        XCTAssertEqual(NFKMLXT5Gemma2.moduleName(of: "model.encoder.layers.3.pre_self_attn_layernorm.weight"),
                       "encoder.layers.3.input_layernorm.weight")
        XCTAssertEqual(NFKMLXT5Gemma2.moduleName(of: "model.encoder.layers.3.post_self_attn_layernorm.weight"),
                       "encoder.layers.3.post_attention_layernorm.weight")
        XCTAssertEqual(NFKMLXT5Gemma2.moduleName(of: "model.decoder.layers.0.pre_self_attn_layernorm.weight"),
                       "decoder.layers.0.pre_self_attn_layernorm.weight")
        XCTAssertEqual(NFKMLXT5Gemma2.moduleName(of: "model.encoder.vision_tower.vision_model.post_layernorm.bias"),
                       "encoder.vision_tower.post_layernorm.bias")
        XCTAssertEqual(NFKMLXT5Gemma2.moduleName(of: "model.encoder.embed_tokens.eoi_embedding"),
                       "encoder.embed_tokens.eoi_embedding")
        XCTAssertNil(NFKMLXT5Gemma2.moduleName(of: "model.decoder.embed_tokens.weight"), "tied to the encoder's table")
        XCTAssertNil(NFKMLXT5Gemma2.moduleName(of: "lm_head.out_proj.weight"), "tied to the encoder's table")
    }

    func testTheEncoderSlidingMaskReadsHalfTheWindowEachWay() throws {
        try requireMLXRuntime()
        let mask = NFKMLXT5Gemma2Masks.encoderSliding(length: 6, window: 4)
        let open = (mask .== Float(0)).asArray(Bool.self)
        // Window 4: the position and one before it, and two after it.
        for row in 0 ..< 6 {
            for column in 0 ..< 6 {
                let distance = row - column
                XCTAssertEqual(open[row * 6 + column], distance >= 0 ? distance < 2 : -distance < 3, "\(row),\(column)")
            }
        }
    }

    func testTheEncoderReadsBothWaysAndTheDecoderOnlyBack() throws {
        try requireMLXRuntime()
        MLXRandom.seed(5)
        let net = NFKMLXT5Gemma2Net(.tiny)
        let first = try net.encoderStates([2, 10, 11, 12])
        let changed = try net.encoderStates([2, 10, 11, 13])
        XCTAssertGreaterThan(abs(first[0, 0] - changed[0, 0]).max().item(Float.self), 0,
                             "a later token reaches the first encoder position")

        let encoding = try net.encode([2, 10, 11, 12])
        let decoded = net.decode([2, 14, 15], encoding: encoding)
        let altered = net.decode([2, 14, 16], encoding: encoding)
        XCTAssertEqual(abs(decoded[0, 0 ..< 2] - altered[0, 0 ..< 2]).max().item(Float.self), 0, accuracy: 1e-6,
                       "a later decoder token does not reach an earlier position")
        let otherEncoding = try net.encode([2, 10, 11, 13])
        XCTAssertGreaterThan(abs(decoded[0, 0] - net.decode([2, 14, 15], encoding: otherEncoding)[0, 0]).max()
            .item(Float.self), 0, "the decoder's first position reads the encoder")
    }

    func testTheCachedDecodeMatchesTheFullPass() throws {
        try requireMLXRuntime()
        MLXRandom.seed(7)
        let net = NFKMLXT5Gemma2Net(.tiny)
        let encoding = try net.encode([2, 10, 11, 12, 13])
        let ids = [2, 14, 15, 16, 17, 18, 19]
        let full = net.decode(ids, encoding: encoding)
        let cache = net.makeCache()
        var steps = [net.decode(Array(ids[0 ..< 3]), encoding: encoding, cache: cache)]
        for id in ids[3...] {
            steps.append(net.decode([id], encoding: encoding, cache: cache))
        }
        let stepped = concatenated(steps, axis: 1)
        XCTAssertEqual(stepped.shape, full.shape)
        XCTAssertLessThan(abs(stepped - full).max().item(Float.self), 1e-4,
                          "past the window of 4, the sliding cache keeps what the full pass reads")
    }

    func testTheEndOfImageTokenTakesItsLearnedVector() throws {
        try requireMLXRuntime()
        MLXRandom.seed(9)
        let net = NFKMLXT5Gemma2Net(.tiny)
        let vector = MLXRandom.normal([32])
        net.encoder.embedTokens.update(parameters: ModuleParameters.unflattened([("eoi_embedding", vector)]))
        let embedded = net.encoder.embedTokens.embed([10, 62, 11], endOfImageToken: 62)
        XCTAssertEqual(abs(embedded[0, 1] - vector).max().item(Float.self), 0, accuracy: 1e-6, "the vector, unscaled")
        let row = net.encoder.embedTokens.weight[10] * sqrt(Float(32))
        XCTAssertEqual(abs(embedded[0, 0] - row).max().item(Float.self), 0, accuracy: 1e-5)
    }

    func testImagesFillThePlaceholdersInOrder() throws {
        try requireMLXRuntime()
        MLXRandom.seed(11)
        let net = NFKMLXT5Gemma2Net(tinyWithVision)
        randomizeProjector(net)
        let ids = [2, 61] + Array(repeating: 60, count: 4) + [62, 10]
        let black = MLXArray.zeros([1, 64, 64, 3]) - 1
        let white = MLXArray.ones([1, 64, 64, 3])
        let withBlack = try net.encoderStates(ids, pixels: [black])
        let withWhite = try net.encoderStates(ids, pixels: [white])
        XCTAssertGreaterThan(abs(withBlack - withWhite).max().item(Float.self), 0, "the image reaches the encoder")
        XCTAssertThrowsError(try net.encoderStates(ids, pixels: [black, white]), "two images for one placeholder run")
        XCTAssertThrowsError(try NFKMLXT5Gemma2Net(.tiny).encoderStates(ids, pixels: [black]), "no tower")
    }

    func testTheBackendExpandsTheImageAndAnswers() throws {
        try requireMLXRuntime()
        MLXRandom.seed(13)
        let visionNet = NFKMLXT5Gemma2Net(tinyWithVision)
        randomizeProjector(visionNet)
        let backend = try backend(visionNet)
        XCTAssertEqual(backend.promptTokens("ab", imageCount: 1),
                       [2, 15, 61, 60, 60, 60, 60, 62, 15] + backend.tokenizer.encode("ab"),
                       "an image with no marker goes before the text, expanded as the processor expands it")
        XCTAssertEqual(backend.promptTokens("ab", imageCount: 0), [2] + backend.tokenizer.encode("ab"))
        XCTAssertEqual(backend.supportedInputKeys, [NFKInputPrompt, NFKInputImage, NFKInputImages])

        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "ab", NFKInputImage: picture()],
                                          parameters: [NFKParameterMaxTokens: 3, NFKParameterTemperature: 0])
        let result = try backend.runInference(for: request)
        XCTAssertNotNil(result.output(forKey: NFKOutputText) as? String)
        let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
        XCTAssertEqual(usage[NFKUsageInputTokens], backend.promptTokens("ab", imageCount: 1).count)
        XCTAssertLessThanOrEqual(usage[NFKUsageOutputTokens] ?? 99, 3)
        XCTAssertNotNil(result.output(forKey: NFKOutputFinishReason) as? String)
        let quantized = NFKInferenceRequest(inputs: [NFKInputPrompt: "ab"],
                                            parameters: [NFKParameterMaxTokens: 1,
                                                         NFKMLXGenerationParameterKey.cacheQuantizationBits: 8,
                                                         NFKMLXGenerationParameterKey.cacheQuantizationGroupSize: 32])
        XCTAssertThrowsError(try backend.runInference(for: quantized), "a group of 32 does not divide a head dimension of 16")

        let textOnly = try self.backend(NFKMLXT5Gemma2Net(.tiny))
        XCTAssertEqual(textOnly.supportedInputKeys, [NFKInputPrompt])
        XCTAssertThrowsError(try textOnly.runInference(for: request), "a release without a tower refuses an image")
    }

    func testTheBackendTakesStopSequencesAndARepetitionPenalty() throws {
        try requireMLXRuntime()
        MLXRandom.seed(19)
        let backend = try backend(NFKMLXT5Gemma2Net(.tiny))
        let inputs: [String: Any] = [NFKInputPrompt: "ab"]
        try NFKMLXReplyControlTestSupport.checkStopSequences("t5gemma 2", backend, inputs, length: 96)
        try NFKMLXReplyControlTestSupport.checkRepetitionPenaltyValues("t5gemma 2", backend, inputs)
    }

    func testTheBackendsJobReportsTheReplyAndEndsWhenCancelled() throws {
        try requireMLXRuntime()
        MLXRandom.seed(19)
        let backend = try backend(NFKMLXT5Gemma2Net(.tiny))
        let inputs: [String: Any] = [NFKInputPrompt: "ab"]
        let parameters = try NFKMLXReplyControlTestSupport.steadyRun("t5gemma 2", backend, inputs, length: 96)
        try NFKMLXReplyControlTestSupport.checkJob("t5gemma 2", backend, inputs, parameters)
        try NFKMLXReplyControlTestSupport.checkCancellation("t5gemma 2", backend, inputs, parameters)
    }

    func testAReleaseLayoutRoundTripsThroughTheFactory() throws {
        try requireMLXRuntime()
        MLXRandom.seed(17)
        let net = NFKMLXT5Gemma2Net(tinyWithVision)
        randomizeProjector(net)
        net.encoder.embedTokens.update(parameters: ModuleParameters.unflattened([("eoi_embedding", MLXRandom.normal([32]))]))
        var arrays = [String: MLXArray]()
        for (key, value) in net.parameters().flattened() {
            if key.hasPrefix("encoder.vision_tower.") {
                let checkpoint = "model.encoder.vision_tower.vision_model." + key.dropFirst("encoder.vision_tower.".count)
                arrays[checkpoint] = value.ndim == 4 ? value.transposed(0, 3, 1, 2) : value
            } else if key.hasPrefix("encoder.layers.") {
                arrays["model." + key.replacingOccurrences(of: ".input_layernorm.", with: ".pre_self_attn_layernorm.")
                    .replacingOccurrences(of: ".post_attention_layernorm.", with: ".post_self_attn_layernorm.")] = value
            } else {
                arrays["model." + key] = value
            }
        }
        let directory = try temporaryDirectory()
        try save(arrays: arrays, url: directory.appendingPathComponent("model.safetensors"))
        try JSONSerialization.data(withJSONObject: tinyConfigJSON).write(to: directory.appendingPathComponent("config.json"))
        try JSONSerialization.data(withJSONObject: tokenizerJSON()).write(to: directory.appendingPathComponent("tokenizer.json"))

        let loaded = try NFKMLXT5Gemma2.backend(directoryURL: directory, precision: .float32)
        let ids = [2, 61] + Array(repeating: 60, count: 4) + [62, 10, 11]
        let pixels = MLXRandom.uniform(low: -1, high: 1, [1, 64, 64, 3])
        let expected = net.decode([2, 12, 13], encoding: try net.encode(ids, pixels: [pixels]))
        let actual = loaded.net.decode([2, 12, 13], encoding: try loaded.net.encode(ids, pixels: [pixels]))
        XCTAssertLessThan(abs(expected - actual).max().item(Float.self), 1e-5,
                          "every tensor, the patch convolution's layout included, loads where it was saved")
    }
}

/// The T5Gemma 2 customization path: the `labels=` loss against the reference, the LoRA recipe, and the save →
/// reload round trip through the factories.
final class NFKMLXT5Gemma2TrainingTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private var configuration: NFKMLXT5Gemma2Configuration {
        var configuration = NFKMLXT5Gemma2Configuration.tiny
        configuration.vision = .tiny
        return configuration
    }

    private let input = [2, 61, 60, 60, 60, 60, 62, 17, 42, 9, 33, 5]
    private let labels = [12, 7, 55, 21, 3, 40, 18, 26, 1]

    func testTheObjectiveMatchesTheReferenceLoss() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_T5GEMMA2_LOSS"] else {
            throw XCTSkip("set IK_PARITY_T5GEMMA2_LOSS (run_reference.py t5gemma2_loss)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
        XCTAssertEqual(try XCTUnwrap(record["tokens"]).asArray(Int32.self).map(Int.init), input)
        XCTAssertEqual(try XCTUnwrap(record["labels"]).asArray(Int32.self).map(Int.init), labels)
        let net = NFKMLXT5Gemma2Net(configuration)
        let weights = record.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::"), let name = NFKMLXT5Gemma2.moduleName(of: String(key.dropFirst(3))) else {
                return nil
            }
            return (name, name.hasPrefix("encoder.vision_tower.") && value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net, verifyShapes: true)
        let pixels = try XCTUnwrap(record["pixel_values"]).expandedDimensions(axis: 0).transposed(0, 2, 3, 1)

        let logits = net.decode([2] + labels.dropLast(), encoding: try net.encode(input, pixels: [pixels]))
        let referenceLogits = try XCTUnwrap(record["output"])
        let difference = abs(logits[0] - referenceLogits).max().item(Float.self)
        let loss = try NFKMLXT5Gemma2.loss(net, input: input, labels: labels, pixels: [pixels]).item(Float.self)
        let reference = try XCTUnwrap(record["loss"]).asArray(Float.self)[0]
        print("VALIDATION PARITY t5gemma2_loss: logits max |Δ| \(difference), loss \(loss) vs \(reference)")
        XCTAssertLessThan(difference, 1e-4, "the forward on the reference's weights reproduces its logits")
        XCTAssertEqual(loss, reference, accuracy: 1e-5, "the labels= loss")
    }

    func testFineTuningAdaptsBothStacksAndRoundTripsThroughTheFactories() throws {
        try requireMLXRuntime()
        MLXRandom.seed(31)
        let net = try NFKMLXT5Gemma2.network(weightsURL: nil, configuration: configuration)
        randomizeProjector(net)
        let pixels = MLXRandom.uniform(low: -1, high: 1, [1, 64, 64, 3])
        // Copies, since a run writes its updates into the arrays the network holds.
        let towerBefore = net.encoder.vision!.parameters().flattened()[0].1 * 1
        let feedForwardBefore = net.decoder.layers[0].feedForward.parameters().flattened()[0].1 * 1
        eval(towerBefore, feedForwardBefore)
        let before = try NFKMLXT5Gemma2.loss(net, input: input, labels: labels, pixels: [pixels]).item(Float.self)
        let losses = try NFKMLXT5Gemma2.fineTune(net, examples: { _ in (self.input, self.labels, [pixels]) }, rank: 4,
                                                 optimizer: Adam(learningRate: 1e-2), steps: 10)
        XCTAssertEqual(losses.count, 10)
        XCTAssertLessThan(losses.last!, before, "the loss falls on the pair it trains on")
        XCTAssertEqual(abs(net.encoder.vision!.parameters().flattened()[0].1 - towerBefore).max().item(Float.self), 0,
                       "the vision tower stays frozen")
        XCTAssertEqual(abs(net.decoder.layers[0].feedForward.parameters().flattened()[0].1 - feedForwardBefore).max()
            .item(Float.self), 0, "the feed-forward stays frozen")
        let adapted = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRALinear }.map(\.0)
        XCTAssertEqual(adapted.count, 2 * 2 + 2 * 2, "query and value in every encoder and decoder layer")
        XCTAssertFalse(adapted.contains { $0.contains("vision_tower") })

        XCTAssertEqual(try NFKMLXLoRA.merge(into: net), adapted.count)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("t5gemma2-tune-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("tuned.safetensors")
        try NFKMLXWeights.save(net, to: url)
        let reloaded = try NFKMLXT5Gemma2.network(weightsURL: url, configuration: configuration)
        let expected = net.decode([2, 12, 7], encoding: try net.encode(input, pixels: [pixels]))
        let actual = reloaded.decode([2, 12, 7], encoding: try reloaded.encode(input, pixels: [pixels]))
        XCTAssertLessThan(abs(expected - actual).max().item(Float.self), 1e-5, "the merged checkpoint reloads through the factory")
    }

    func testAnExampleTheEncoderRefusesEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        MLXRandom.seed(37)
        let net = NFKMLXT5Gemma2Net(configuration)
        XCTAssertThrowsError(try NFKMLXT5Gemma2.fineTune(net, examples: { _ in (self.input, self.labels, []) }, rank: 4,
                                                         steps: 2)) { error in
            XCTAssertFalse("\(error)".contains("diverged"), "the encoder's refusal, not a divergence: \(error)")
        }
    }
}
