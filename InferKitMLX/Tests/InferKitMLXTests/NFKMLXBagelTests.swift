//
//  NFKMLXBagelTests.swift
//  InferKitMLXTests
//
//  BAGEL-7B-MoT (ByteDance Seed). Numeric parity is measured at a tiny random configuration against the
//  reference repository's own modules and `InterleaveInferencer` paths (`run_reference.py bagel`): the
//  key-value cache after an image enters through the autoencoder and SigLIP, after a prompt, and in the
//  image-free context; three generated latents (unguided, the editing guidance, and text-to-image
//  guidance over an interval); and a greedy text continuation with its logits. The release itself is held
//  at float32 here against the reference's float32 run (`run_reference.py bagel_release`), and at its
//  published bf16 in `NFKMLXBFloat16ParityTests`.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXBagelTests: XCTestCase {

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

    /// The geometry `run_reference.py bagel` records.
    private var tinyConfiguration: NFKMLXBagelConfiguration {
        var language = NFKMLXLanguageConfiguration()
        language.hiddenSize = 64
        language.layerCount = 2
        language.headCount = 4
        language.keyValueHeadCount = 2
        language.headDimensions = 16
        language.intermediateSize = 96
        language.vocabularySize = 160
        language.ropeTheta = 10_000
        language.rmsEpsilon = 1e-6
        language.attentionBias = true
        language.normalizesQueryAndKey = true
        language.tiesWordEmbeddings = false
        let vision = NFKMLXSigLIPConfiguration(hiddenSize: 32, layerCount: 2, headCount: 2, intermediateSize: 48,
                                               patchSize: 14, imageSize: 112)
        return NFKMLXBagelConfiguration(language: language, vision: vision, visionPatchesPerSide: 8,
                                        latentChannels: 4, autoencoderDownsample: 8, latentPatchSize: 2,
                                        latentPatchesPerSide: 8)
    }

    private let start: Int32 = 152, end: Int32 = 153, bos: Int32 = 150, eos: Int32 = 151

    func testScheduleFollowsTorchLinspaceAndShift() {
        var options = NFKMLXBagelImageOptions()
        options.timestepCount = 4
        options.timestepShift = 3
        let (timesteps, steps) = options.schedule()
        XCTAssertEqual(timesteps.count, 3)
        XCTAssertEqual(timesteps[0], 1, accuracy: 1e-7)
        XCTAssertEqual(timesteps[1], 6 / 7, accuracy: 1e-6)
        XCTAssertEqual(timesteps[2], 0.6, accuracy: 1e-6)
        XCTAssertEqual(steps.reduce(0, +), 1, accuracy: 1e-6)
    }

    func testTaskFollowsTheRequestOrItsInputs() throws {
        let plain = NFKInferenceRequest(inputs: [NFKInputPrompt: "a cat"])
        XCTAssertEqual(try NFKMLXBagel.task(plain, hasImage: false), NFKMLXBagelParameterKey.taskGenerate)
        XCTAssertEqual(try NFKMLXBagel.task(plain, hasImage: true), NFKMLXBagelParameterKey.taskAnswer)
        let edit = NFKInferenceRequest(inputs: [NFKInputPrompt: "make it blue"],
                                       parameters: [NFKMLXBagelParameterKey.task: NFKMLXBagelParameterKey.taskEdit])
        XCTAssertEqual(try NFKMLXBagel.task(edit, hasImage: true), NFKMLXBagelParameterKey.taskEdit)
        let unknown = NFKInferenceRequest(inputs: [NFKInputPrompt: "a cat"],
                                          parameters: [NFKMLXBagelParameterKey.task: "caption"])
        XCTAssertThrowsError(try NFKMLXBagel.task(unknown, hasImage: false))
    }

    func testImageOptionsReadTheRequestOverTheTaskDefaults() throws {
        let generating = try NFKMLXBagel.imageOptions(NFKInferenceRequest(inputs: [:]), editing: false)
        XCTAssertEqual(generating.imageGuidanceScale, 1.5)
        XCTAssertEqual(generating.renormalization, .global)
        let editing = try NFKMLXBagel.imageOptions(NFKInferenceRequest(inputs: [:]), editing: true)
        XCTAssertEqual(editing.imageGuidanceScale, 2)
        XCTAssertEqual(editing.renormalization, .textChannel)
        XCTAssertEqual(editing.guidanceInterval.lowerBound, 0)
        let parameters: [String: Any] = [
            NFKParameterSteps: 12, NFKParameterGuidanceScale: 5, NFKMLXBagelParameterKey.imageGuidanceScale: 1.25,
            NFKMLXBagelParameterKey.timestepShift: 2,
            NFKMLXBagelParameterKey.guidanceRenormalization: NFKMLXBagelGuidanceRenormalization.channel.rawValue,
        ]
        let set = try NFKMLXBagel.imageOptions(NFKInferenceRequest(inputs: [:], parameters: parameters), editing: true)
        XCTAssertEqual(set.timestepCount, 12)
        XCTAssertEqual(set.textGuidanceScale, 5)
        XCTAssertEqual(set.imageGuidanceScale, 1.25)
        XCTAssertEqual(set.timestepShift, 2)
        XCTAssertEqual(set.renormalization, .channel)
        let single = NFKInferenceRequest(inputs: [:], parameters: [NFKParameterSteps: 1])
        XCTAssertThrowsError(try NFKMLXBagel.imageOptions(single, editing: false))
    }

    func testConfigurationReadsTheReleaseWithTheLoaderOverrides() throws {
        let llm: [String: Any] = ["hidden_size": 3584, "num_hidden_layers": 28, "num_attention_heads": 28,
                                  "num_key_value_heads": 4, "intermediate_size": 18944, "vocab_size": 152064,
                                  "rope_theta": 1_000_000.0, "rms_norm_eps": 1e-6]
        let vit: [String: Any] = ["hidden_size": 1152, "num_hidden_layers": 27, "num_attention_heads": 16,
                                  "intermediate_size": 4304, "patch_size": 14, "image_size": 980]
        let root: [String: Any] = ["vae_config": ["z_channels": 16, "downsample": 8], "latent_patch_size": 2,
                                   "vit_max_num_patch_per_side": 70]
        let c = NFKMLXBagelConfiguration.configuration(llm: llm, vit: vit, root: root)
        XCTAssertEqual(c.language.headDimensions, 128)
        XCTAssertTrue(c.language.normalizesQueryAndKey)
        XCTAssertTrue(c.language.attentionBias)
        XCTAssertFalse(c.language.tiesWordEmbeddings)
        XCTAssertEqual(c.vision.layerCount, 26)
        XCTAssertEqual(c.vision.positionCount, 4900)
        XCTAssertEqual(c.latentTokenChannels, 64)
        XCTAssertEqual(c.latentStride, 16)
    }

    func testSanitizedRenamesTheEmbedderAndFlattensAConvolutionalPatchEmbedding() throws {
        try requireMLXRuntime()
        let weights: [String: MLXArray] = [
            "time_embedder.mlp.0.weight": MLXArray.zeros([4, 256]),
            "time_embedder.mlp.2.bias": MLXArray.zeros([4]),
            "vit_model.vision_model.embeddings.patch_embedding.weight": MLXArray(0 ..< 24).reshaped([2, 3, 2, 2]),
            "language_model.model.layers.0.mlp_moe_gen.up_proj.weight": MLXArray.zeros([2, 2]),
        ]
        let full = NFKMLXBagelNet.sanitized(weights, includesGeneration: true)
        XCTAssertNotNil(full["time_embedder.fc1.weight"])
        XCTAssertNotNil(full["time_embedder.fc2.bias"])
        let patch = full["vit_model.vision_model.embeddings.patch_embedding.weight"]!
        XCTAssertEqual(patch.shape, [2, 12])
        // Row 0 is ordered patch row, patch column, channel: (0,0,c) for c = 0…2 reads input 0, 4, 8.
        XCTAssertEqual(patch[0, 0 ..< 3].asArray(Int32.self), [0, 4, 8])
        let understanding = NFKMLXBagelNet.sanitized(weights, includesGeneration: false)
        XCTAssertNil(understanding["language_model.model.layers.0.mlp_moe_gen.up_proj.weight"])
        XCTAssertNil(understanding["time_embedder.fc1.weight"])
    }

    /// The tiny configuration with four decoder layers: a streamed load holds the two largest beside
    /// everything else at the least, so two layers would always load whole.
    private var streamingConfiguration: NFKMLXBagelConfiguration {
        var configuration = tinyConfiguration
        configuration.language.layerCount = 4
        return configuration
    }

    /// A random tiny BAGEL written as `ema.safetensors` beside a stand-in `ae.safetensors`, in a new directory.
    private func release() throws -> (directory: URL, weights: URL) {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("bagel-stream-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        NFKMLXRandom.seed(23)
        let net = NFKMLXBagelNet(streamingConfiguration)
        let stored = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        let weights = directory.appendingPathComponent("ema.safetensors")
        try save(arrays: stored, url: weights)
        try save(arrays: ["decoder.conv_in.weight": MLXArray.zeros([4, 3, 3, 4])],
                 url: directory.appendingPathComponent("ae.safetensors"))
        return (directory, weights)
    }

    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    func testAStreamedDecoderComputesWhatAHeldOneDoes() throws {
        try requireMLXRuntime()
        let (directory, weights) = try release()
        defer { try? FileManager.default.removeItem(at: directory) }
        let footprint = try NFKMLXBagel.footprint(directoryURL: directory, includesGeneration: true, precision: .checkpoint)
        let budget = NFKMLXResidencyBudget.leastBudget(holding: footprint.streamedMinimumBytes + footprint.layerBytes[0])
        let streamed = try NFKMLXBagel.streamedLayers(directoryURL: directory, includesGeneration: true,
                                                      precision: .checkpoint, residency: .streamed, budget: budget)
        XCTAssertEqual(streamed, [1, 2, 3])
        let held = try NFKMLXBagel.network(streamingConfiguration, weightsURL: weights, precision: .checkpoint, streamed: [])
        let stream = try NFKMLXBagel.network(streamingConfiguration, weightsURL: weights, precision: .checkpoint,
                                             streamed: streamed)
        XCTAssertNil(held.layerStream)
        XCTAssertEqual(stream.layerStream?.layers, [1, 2, 3])

        MLXRandom.seed(5)
        let latent = MLXRandom.normal([4, 6, 4])
        let picture = MLXRandom.uniform(low: -1, high: 1, [28, 42, 3])
        let noise = MLXRandom.normal([6, 16])
        var options = NFKMLXBagelImageOptions()
        options.timestepCount = 3
        func run(_ net: NFKMLXBagelNet) throws -> (context: NFKMLXBagelContext, latent: MLXArray, logits: MLXArray) {
            var context = net.emptyContext()
            try net.append(latentImage: NFKMLXBagelNet.patchify(latent, patch: 2), rows: 2, columns: 3, to: &context,
                           start: start, end: end)
            try net.append(visionImage: picture, to: &context, start: start, end: end)
            let textFree = context
            net.append(tokens: [bos, 7, 19, 33, eos], to: &context)
            let generated = try net.generateLatent(noise: noise, rows: 2, columns: 3, context: context,
                                                   textFreeContext: textFree, imageFreeContext: nil, options: options,
                                                   start: start, end: end)
            var reading = context
            let logits = net.logits(appending: [bos], to: &reading)
            try net.verifyStream()
            return (context, generated, logits)
        }
        let whole = try run(held)
        let streaming = try run(stream)
        for layer in 0 ..< streamingConfiguration.language.layerCount {
            XCTAssertEqual(maxDifference(streaming.context.keys[layer]!, whole.context.keys[layer]!), 0, "keys \(layer)")
            XCTAssertEqual(maxDifference(streaming.context.values[layer]!, whole.context.values[layer]!), 0,
                           "values \(layer)")
        }
        XCTAssertEqual(maxDifference(streaming.latent, whole.latent), 0)
        XCTAssertEqual(maxDifference(streaming.logits, whole.logits), 0)
        XCTAssertGreaterThan(stream.layerStream?.readStatistics.bytes ?? 0, 0)
    }

    func testAQuantizedReadPacksWhatAQuantizedHeldNetworkHolds() throws {
        try requireMLXRuntime()
        let (directory, weights) = try release()
        defer { try? FileManager.default.removeItem(at: directory) }
        let packed = try NFKMLXBagel.network(streamingConfiguration, weightsURL: weights, precision: .checkpoint,
                                             streamed: [], quantization: (bits: 4, groupSize: 32))
        let held = try NFKMLXBagel.network(streamingConfiguration, weightsURL: weights, precision: .checkpoint, streamed: [])
        try NFKMLXQuantization.quantize(module: held.languageModel, bits: 4, groupSize: 32)
        XCTAssertNil(packed.layerStream)
        let quantized = packed.languageModel.leafModules().flattened().filter { $0.1 is QuantizedLinear }.map(\.0)
        XCTAssertEqual(quantized.count,
                       held.languageModel.leafModules().flattened().filter { $0.1 is QuantizedLinear }.count)
        XCTAssertTrue(quantized.contains("model.layers.0.mlp_moe_gen.down_proj"), "the generation set packs")
        XCTAssertTrue(quantized.contains("lm_head"), "the head packs")
        XCTAssertFalse(packed.vision.leafModules().flattened().contains { $0.1 is QuantizedLinear },
                       "the SigLIP tower stays as read")

        MLXRandom.seed(9)
        let picture = MLXRandom.uniform(low: -1, high: 1, [28, 42, 3])
        func logits(_ net: NFKMLXBagelNet) throws -> MLXArray {
            var context = net.emptyContext()
            try net.append(visionImage: picture, to: &context, start: start, end: end)
            net.append(tokens: [bos, 7, 19, 33, eos], to: &context)
            return net.logits(appending: [bos], to: &context)
        }
        XCTAssertEqual(maxDifference(try logits(packed), try logits(held)), 0)
    }

    func testAutomaticHoldsWhatFitsAndTheUnderstandingHalfLeavesTheGenerationWeights() throws {
        try requireMLXRuntime()
        let (directory, _) = try release()
        defer { try? FileManager.default.removeItem(at: directory) }
        XCTAssertEqual(try NFKMLXBagel.streamedLayers(directoryURL: directory, includesGeneration: true,
                                                      precision: .checkpoint, residency: .automatic,
                                                      budget: NFKMLXResidencyBudget.current()), [],
                       "a release that fits loads whole")
        XCTAssertEqual(try NFKMLXBagel.streamedLayers(directoryURL: directory, includesGeneration: true,
                                                      precision: .checkpoint, residency: .streamed, budget: 1 << 40), [],
                       "streamed where everything fits, nothing streams")
        let whole = try NFKMLXBagel.footprint(directoryURL: directory, includesGeneration: true, precision: .checkpoint)
        let understanding = try NFKMLXBagel.footprint(directoryURL: directory, includesGeneration: false,
                                                      precision: .checkpoint)
        XCTAssertEqual(whole.layerBytes.count, 4)
        XCTAssertEqual(understanding.layerBytes.count, 4)
        XCTAssertLessThan(understanding.layerBytes[0] * 3, whole.layerBytes[0] * 2,
                          "a layer's generation set is about half its bytes")
        XCTAssertEqual(whole.bytes, whole.unstreamableBytes + whole.layerBytes.reduce(0, +))
        XCTAssertEqual(try NFKMLXBagel.footprint(directoryURL: directory, includesGeneration: true, precision: .float32).bytes,
                       whole.bytes, "a float32 file holds its size at float32")
    }

    func testTinyContextGenerationAndTextParityAgainstTheReference() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        guard let recordPath = env["IK_PARITY_BAGEL_TINY"] else {
            throw XCTSkip("set IK_PARITY_BAGEL_TINY (run_reference.py bagel)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: recordPath)).arrays
        let configuration = tinyConfiguration
        let net = NFKMLXBagelNet(configuration)
        var released = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix("w::") {
            released[String(key.dropFirst(3))] = value
        }
        let weights = NFKMLXBagelNet.sanitized(released, includesGeneration: true)
        try NFKMLXWeights.apply(Array(weights), to: net)

        // Every seam measures above 0.99999999999997 against the float32 reference.
        let bar = 0.9999999999
        func compareCache(_ context: NFKMLXBagelContext, _ prefix: String) {
            for layer in 0 ..< configuration.language.layerCount {
                for (name, mine) in [("k", context.keys[layer]!), ("v", context.values[layer]!)] {
                    let similarity = cosine(mine.squeezed(axis: 0).transposed(1, 0, 2), record["\(prefix).\(name).\(layer)"]!)
                    print("SEAM bagel \(prefix).\(name).\(layer): cosine \(similarity)")
                    XCTAssertGreaterThan(similarity, bar, "\(prefix).\(name).\(layer) diverges")
                }
            }
        }

        // An image enters through the autoencoder, then through SigLIP.
        let latentIn = record["vae_latent_in"]!.transposed(1, 2, 0)                  // [h, w, z]
        let latentTokens = NFKMLXBagelNet.patchify(latentIn, patch: configuration.latentPatchSize)
        var context = net.emptyContext()
        try net.append(latentImage: latentTokens, rows: 2, columns: 3, to: &context, start: start, end: end)
        try net.append(visionImage: record["vit_image"]!, to: &context, start: start, end: end)
        XCTAssertEqual(context.position, 2)
        compareCache(context, "context.image")

        // Each control decodes the latent chunk through one plausible wrong mechanism; the record must
        // tell it apart, or the agreement above says nothing about that mechanism.
        func control(_ name: String, layer: Int, routing: NFKBagelRouting, causal: Bool,
                     advancesPositions: Bool) throws {
            var wrong = net.emptyContext()
            let chunk = net.framed(try net.latentTokens(latentTokens, rows: 2, columns: 3, timestep: 0),
                                   start: start, end: end)
            let positions = (0 ..< chunk.dim(0)).map { Int32(advancesPositions ? $0 : 0) }
            _ = net.decode(chunk, positions: positions, routing: routing, context: &wrong, causal: causal, update: true)
            wrong.position = advancesPositions ? chunk.dim(0) : 1
            try net.append(visionImage: record["vit_image"]!, to: &wrong, start: start, end: end)
            let similarity = cosine(wrong.keys[layer]!.squeezed(axis: 0).transposed(1, 0, 2),
                                    record["context.image.k.\(layer)"]!)
            print("CONTROL bagel \(name) context.image.k.\(layer): cosine \(similarity)")
            XCTAssertLessThan(similarity, 0.99, "the record does not separate \(name)")
        }
        let latentRows = 1 ..< latentTokens.dim(0) + 1
        try control("understanding routing", layer: 0, routing: .understanding, causal: false, advancesPositions: false)
        try control("causal image chunk", layer: 1, routing: .generation(latentRows: latentRows), causal: true,
                    advancesPositions: false)
        try control("per-token positions", layer: 0, routing: .generation(latentRows: latentRows), causal: false,
                    advancesPositions: true)

        let textFree = context
        let editTokens = [bos] + record["tokens.edit"]!.asArray(Int32.self) + [eos]
        net.append(tokens: editTokens, to: &context)
        compareCache(context, "context.edit")
        var imageFree = net.emptyContext()
        net.append(tokens: editTokens, to: &imageFree)
        compareCache(imageFree, "context.image_free")

        func latentImage(_ tokens: MLXArray) -> MLXArray {
            NFKMLXBagelNet.unpatchify(tokens, rows: 2, columns: 3, patch: 2, channels: 4).transposed(2, 0, 1)
        }
        func generate(_ name: String, context: NFKMLXBagelContext, textFree: NFKMLXBagelContext,
                      imageFree: NFKMLXBagelContext, options: NFKMLXBagelImageOptions) throws {
            let latent = try net.generateLatent(noise: record["\(name).noise"]!, rows: 2, columns: 3, context: context,
                                                textFreeContext: textFree, imageFreeContext: imageFree,
                                                options: options, start: start, end: end)
            let similarity = cosine(latentImage(latent), record["\(name).latent"]!)
            print("VALIDATION PARITY bagel \(name) latent: cosine \(similarity)")
            XCTAssertGreaterThan(similarity, bar, "\(name) latent diverges")
        }

        var plain = NFKMLXBagelImageOptions()
        plain.timestepCount = 4
        plain.textGuidanceScale = 1
        plain.imageGuidanceScale = 1
        plain.guidanceInterval = 0 ... 1
        try generate("plain", context: context, textFree: textFree, imageFree: imageFree, options: plain)

        var editing = NFKMLXBagelImageOptions.editing
        editing.timestepCount = 4
        try generate("edit", context: context, textFree: textFree, imageFree: imageFree, options: editing)

        var textToImage = net.emptyContext()
        net.append(tokens: [bos] + record["tokens.t2i"]!.asArray(Int32.self) + [eos], to: &textToImage)
        var guided = NFKMLXBagelImageOptions()
        guided.timestepCount = 4
        try generate("t2i", context: textToImage, textFree: net.emptyContext(), imageFree: textToImage,
                     options: guided)

        // The reference decodes from <|im_start|>; its record holds the start token, then each token it kept.
        var reading = context
        let firstLogits = net.logits(appending: [bos], to: &reading)
        let logitSimilarity = cosine(firstLogits, record["text.logits"]![0 ..< 1])
        print("VALIDATION PARITY bagel text logits.0: cosine \(logitSimilarity)")
        XCTAssertGreaterThan(logitSimilarity, bar, "first text logits diverge")
        let expected = Array(record["text.tokens"]!.asArray(Int32.self).dropFirst())
        let produced = net.generateText(from: context, startToken: bos, endToken: eos, maxLength: expected.count + 1)
        XCTAssertEqual(Array(produced.prefix(expected.count)), expected, "greedy text continuation differs")
    }

    /// PARITY: the release's understanding half streamed at float32 against the reference's float32 run
    /// (`run_reference.py bagel_release` at `IK_BAGEL_DTYPE=float32`, `<records>/bagel_release_f32.safetensors`):
    /// the SigLIP tower on the validation photo, every layer's cached keys and values after the image and
    /// after the question, and the answer's first logits and token.
    func testReleasedWeightsAtFloat32MatchTheFloat32Reference() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        guard let directory = env["IK_VAL_BAGEL"] else { throw XCTSkip("set IK_VAL_BAGEL") }
        let records = env["IK_VALIDATION_RECORDS"] ?? NFKMLXValidationConfig.root.appendingPathComponent("records").path
        let recordURL = URL(fileURLWithPath: records).appendingPathComponent("bagel_release_f32.safetensors")
        guard FileManager.default.fileExists(atPath: recordURL.path) else {
            throw XCTSkip("no bagel_release_f32.safetensors (run_reference.py bagel_release)")
        }
        let record = try NFKMLXWeights.loadCheckpoint(url: recordURL).arrays
        let net = try NFKMLXBagel.load(directoryURL: URL(fileURLWithPath: directory), includesGeneration: false,
                                       precision: .float32).net
        let special = try XCTUnwrap(record["tokens.special"]).asArray(Int32.self)
        let (bos, eos, start, end) = (special[0], special[1], special[2], special[3])
        let bar = 0.9999

        let image = try XCTUnwrap(record["vit_image"])
        let patch = net.configuration.vision.patchSize
        let ids = NFKMLXBagelNet.flattenedPositions(rows: image.dim(0) / patch, columns: image.dim(1) / patch,
                                                    side: net.configuration.visionPatchesPerSide)
        let features = net.vision.visionModel(NFKMLXBagelNet.patchify(image, patch: patch), positionIds: ids)
        let visionCosine = cosine(features, try XCTUnwrap(record["vit.out"]))

        func worstCache(_ context: NFKMLXBagelContext, _ prefix: String) throws -> (cosine: Double, seam: String) {
            var worst = (cosine: 1.0, seam: "")
            for layer in 0 ..< net.configuration.language.layerCount {
                for (name, mine) in [("k", context.keys[layer]!), ("v", context.values[layer]!)] {
                    let key = "\(prefix).\(name).\(layer)"
                    let measured = cosine(mine.squeezed(axis: 0).transposed(1, 0, 2), try XCTUnwrap(record[key]))
                    if measured < worst.cosine { worst = (measured, key) }
                }
            }
            return worst
        }
        var context = net.emptyContext()
        try net.append(visionImage: image, to: &context, start: start, end: end)
        let imageCache = try worstCache(context, "context.image")
        net.append(tokens: [bos] + (try XCTUnwrap(record["tokens.question"]).asArray(Int32.self)) + [eos], to: &context)
        let questionCache = try worstCache(context, "context.question")
        var reading = context
        let logits = net.logits(appending: [bos], to: &reading)
        try net.verifyStream()
        let referenceLogits = try XCTUnwrap(record["answer.logits"])[0 ..< 1]
        let logitCosine = cosine(logits, referenceLogits)
        let token = argMax(logits.reshaped([-1])).item(Int32.self)
        let referenceToken = argMax(referenceLogits.reshaped([-1])).item(Int32.self)
        print("VALIDATION PARITY bagel-7b-mot float32: vit.out \(visionCosine), worst image cache \(imageCache.cosine) "
              + "at \(imageCache.seam), worst question cache \(questionCache.cosine) at \(questionCache.seam), "
              + "first logits \(logitCosine), first token \(token) (reference \(referenceToken))")
        XCTAssertGreaterThan(visionCosine, bar, "the SigLIP tower")
        XCTAssertGreaterThan(imageCache.cosine, bar, "\(imageCache.seam)")
        XCTAssertGreaterThan(questionCache.cosine, bar, "\(questionCache.seam)")
        XCTAssertGreaterThan(logitCosine, bar, "the first answer logits")
        XCTAssertEqual(token, referenceToken, "the first answer token")
    }
}
