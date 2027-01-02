//
//  NFKMLXSANATrainingTests.swift
//  InferKitMLXTests
//
//  SANA's LoRA recipe against NVlabs' trainer at a tiny random configuration (`run_reference.py sana_lora_loss`,
//  IK_PARITY_SANA_LORA_LOSS): the sigma table and draws, the loss of a batch of two captions, every gradient, three clipped
//  updates, and the saved file; how pictures and captions become examples; a train, save, reload round trip; and the released
//  transformer (IK_VAL_SANA) against diffusers (`run_reference.py sana_release`, IK_PARITY_SANA_RELEASE).
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXSANATrainingTests: XCTestCase {

    private let config = NFKMLXValidationConfig.environment
    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_225)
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

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("sana-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self), y = b.reshaped([-1]).asType(.float32).asArray(Float.self)
        guard x.count == y.count else { return 0 }
        var dot = 0.0, nx = 0.0, ny = 0.0
        for index in x.indices {
            let (left, right) = (Double(x[index]), Double(y[index]))
            dot += left * right
            nx += left * left
            ny += right * right
        }
        return nx > 0 && ny > 0 ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    private func record(_ key: String, _ mode: String) throws -> [String: MLXArray] {
        guard let path = config[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key) (run_reference.py \(mode))")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func section(_ prefix: String, of record: [String: MLXArray]) -> [String: MLXArray] {
        var found = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix(prefix) {
            found[String(key.dropFirst(prefix.count))] = value
        }
        return found
    }

    private func baseNetwork(_ record: [String: MLXArray]) throws -> NFKMLXSANATransformerNet {
        let net = NFKMLXSANATransformerNet(.tiny)
        let weights = section("w::", of: record).map { ($0.key, $0.value.ndim == 4 ? $0.value.transposed(0, 2, 3, 1) : $0.value) }
        try NFKMLXWeights.apply(weights, to: net, verifyShapes: true)
        return net
    }

    /// The record's network with the record's adapters on it.
    private func adaptedNetwork(_ record: [String: MLXArray]) throws -> NFKMLXSANATransformerNet {
        let net = try baseNetwork(record)
        let count = try NFKMLXLoRA.apply(to: net, rank: 2, alpha: 2) { path, _ in NFKMLXSANATrainable.targets(path) }
        let adapters = section("lora::", of: record)
        XCTAssertEqual(count * 2, adapters.count, "one adapter per targeted projection")
        net.update(parameters: ModuleParameters.unflattened(adapters.map { ($0.key, $0.value) }))
        return net
    }

    /// The batch in the recipe's order, each caption cut to its own length.
    private func batch(_ record: [String: MLXArray]) throws -> [MLXArray] {
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        let lengths = try value("lengths").asArray(Int32.self).map(Int.init)
        var arrays = [MLXArray]()
        for (index, length) in lengths.enumerated() {
            arrays.append(try value("latents")[index])
            arrays.append(try value("captions")[index, ..<length])
            arrays.append(try value("sigma")[index])
            arrays.append(try value("noise")[index])
        }
        return arrays
    }

    private func texture(width: Int, height: Int, seed: UInt64 = 5) throws -> CGImage {
        let values = MLXRandom.uniform(low: 0, high: 1, [height, width, 3], key: MLXRandom.key(seed))
        return try NFKMLXImageBridge.cgImage(from: values, options: NFKMLXImageOptions())
    }

    /// A Gemma tokenizer over the lowercase letters, the metaspace, and the markers.
    private func tokenizer() throws -> NFKMLXGemmaTokenizer {
        var vocabulary: [String: Int] = ["<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "\u{2581}": 4]
        for (index, letter) in "abcdefghijklmnopqrstuvwxyz".enumerated() {
            vocabulary[String(letter)] = 5 + index
        }
        let markers: [[String: Any]] = [["content": "<bos>", "id": 2, "special": true], ["content": "<eos>", "id": 1, "special": true]]
        let model: [String: Any] = ["type": "BPE", "vocab": vocabulary, "merges": [] as [Any], "unk_token": "<unk>"]
        let json: [String: Any] = ["model": model, "added_tokens": markers]
        let url = try scratchDirectory().appendingPathComponent("tokenizer.json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        return try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
    }

    // MARK: - The objective

    func testTheTrainerTargetsBothAttentions() {
        XCTAssertTrue(NFKMLXSANATrainable.targets("transformer_blocks.0.attn1.to_q"))
        XCTAssertTrue(NFKMLXSANATrainable.targets("transformer_blocks.27.attn2.to_v"))
        XCTAssertFalse(NFKMLXSANATrainable.targets("transformer_blocks.0.attn1.to_out.0"))
        XCTAssertFalse(NFKMLXSANATrainable.targets("caption_projection.linear_1"))
    }

    func testTheObjectiveMatchesTheTrainer() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_SANA_LORA_LOSS", "sana_lora_loss")
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        let table = MLXArray(NFKMLXFlux3Objective.sigmaTable(shift: NFKMLXSANAObjective.referenceShift))
        XCTAssertLessThan(largest(table - (try value("sampler.table"))), 1e-6, "the scheduler's table")
        XCTAssertLessThan(largest(NFKMLXSANAObjective.sigmas(uniform: try value("sampler.u")) - (try value("sampler.sigma"))), 1e-6)
        XCTAssertLessThan(largest(try value("sigma") * 1000 - (try value("timesteps"))), 1e-3, "the transformer reads a thousand sigma")

        let net = try adaptedNetwork(record), arrays = try batch(record)
        let expected = try value("loss").item(Float.self), reference = section("grad::", of: record)
        var lowest = 1.0
        for recomputes in [false, true] {
            net.recomputesBlocksInBackward = recomputes
            let (losses, gradients) = valueAndGrad(model: net) { net, arrays in [NFKMLXSANAGenerator.loss(net, arrays)] }(net, arrays)
            XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 1e-5 * max(expected, 1))
            let flat = gradients.flattened()
            XCTAssertEqual(flat.count, reference.count)
            for (key, gradient) in flat {
                let theirs = try XCTUnwrap(reference[key], key), similarity = cosine(gradient, theirs)
                lowest = min(lowest, similarity)
                XCTAssertGreaterThan(similarity, 0.99999, "\(key), recomputed \(recomputes)")
                XCTAssertEqual(largest(gradient), largest(theirs), accuracy: largest(theirs) * 0.001 + 1e-9, key)
            }
        }
        print("sana lora loss: against \(expected), gradient cosine \(lowest) over \(reference.count) tensors")
    }

    func testThreeUpdatesMatchTheTrainer() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_SANA_LORA_LOSS", "sana_lora_loss"), arrays = try batch(record)
        let net = try adaptedNetwork(record)
        _ = try NFKMLXFineTune.run(
            net, freezing: {}, optimizer: nil,
            reference: { NFKMLXReferenceOptimizers.adamW(learningRate: 1e-2, weightDecay: NFKMLXSANAGenerator.referenceWeightDecay) },
            referenceSchedule: { .constant }, steps: 3, arrays: { _ in arrays }, loss: { NFKMLXSANAGenerator.loss($0, $1) },
            clipGradientNorm: NFKMLXSANAGenerator.referenceGradientNorm)
        let start = section("lora::", of: record), end = section("updated::", of: record)
        var lowest = 1.0
        for (key, value) in net.trainableParameters().flattened() {
            let origin = try XCTUnwrap(start[key], key), moved = try XCTUnwrap(end[key], key) - origin
            let similarity = cosine(value - origin, moved)
            lowest = min(lowest, similarity)
            XCTAssertGreaterThan(similarity, 0.999, key)
        }
        print("sana updates: movement cosine \(lowest)")
    }

    func testTheSavedFileIsTheTrainers() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_SANA_LORA_LOSS", "sana_lora_loss")
        let net = try adaptedNetwork(record), url = try scratchDirectory().appendingPathComponent("pytorch_lora_weights.safetensors")
        try NFKMLXSANAGenerator.saveAdapters(of: net, to: url)
        let saved = try MLX.loadArrays(url: url), theirs = section("file::", of: record)
        XCTAssertEqual(Set(saved.keys), Set(theirs.keys))
        for (key, value) in saved {
            XCTAssertLessThan(largest(value - (try XCTUnwrap(theirs[key], key))), 1e-7, key)
        }
        XCTAssertThrowsError(try NFKMLXSANAGenerator.saveAdapters(of: NFKMLXSANATransformerNet(.tiny), to: url), "no adapter to write")
    }

    func testEachExampleDrawsItsOwnNoiseLevel() throws {
        try requireMLXRuntime()
        let example = NFKMLXSANATrainingExample(latent: MLXArray.zeros([8, 2, 2]), caption: MLXArray.zeros([3, 12]))
        let batch = [NFKMLXSANATrainingExample](repeating: example, count: 200), net = NFKMLXSANATransformerNet(.tiny)
        func levels(shift: Float) throws -> [Float] {
            let arrays = try NFKMLXSANAGenerator.arrays(batch, net: net, shift: shift, seed: 4)
            return Swift.stride(from: 2, to: arrays.count, by: 4).map { arrays[$0].item(Float.self) }
        }
        let uniform = try levels(shift: 1), shifted = try levels(shift: 3)
        XCTAssertEqual(uniform, try levels(shift: 1), "a seed repeats")
        XCTAssertGreaterThan(Set(uniform).count, 150)
        XCTAssertTrue(uniform.allSatisfy { $0 > 0 && $0 <= 1 })
        XCTAssertEqual(uniform.reduce(0, +) / 200, 0.5, accuracy: 0.1)
        XCTAssertGreaterThan(shifted.reduce(0, +) / 200, 0.6)
    }

    // MARK: - Examples

    private func examples(_ images: [CGImage], _ captions: [String], cropSeed: UInt64? = nil, mirrors: Bool = false,
                          instructed: Bool = false, vae: NFKMLXDCAutoencoderNet? = nil) throws -> [NFKMLXSANATrainingExample] {
        let text = NFKMLXGemma2Configuration(hiddenSize: 12, layerCount: 2, headCount: 2, kvHeadCount: 1, headDim: 4,
                                             intermediateSize: 24, vocabularySize: 64, queryPreAttnScalar: 4, slidingWindow: 8)
        let stride = 1 << (NFKMLXDCAEConfiguration.tiny.blockOutChannels.count - 1)
        return try NFKMLXSANAGenerator.trainingExamples(
            images: images, captions: captions, resolution: 4 * stride, cropSeed: cropSeed, mirrors: mirrors,
            followsHumanInstruction: instructed, tokenizer: tokenizer(), loadTextEncoder: { NFKMLXGemma2Net(text) },
            loadAutoencoder: { vae ?? NFKMLXDCAutoencoderNet(.tiny) })
    }

    func testPicturesAndCaptionsBecomeExamples() throws {
        try requireMLXRuntime()
        let vae = NFKMLXDCAutoencoderNet(.tiny), side = 4 << (NFKMLXDCAEConfiguration.tiny.blockOutChannels.count - 1)
        let picture = try texture(width: 2 * side, height: side)
        let made = try examples([picture, picture], ["a red fox", "fox"], mirrors: true, vae: vae)
        XCTAssertEqual(made.count, 4)
        XCTAssertEqual(made[0].latent.shape, [vae.configuration.latentChannels, 4, 4])
        XCTAssertEqual(made.map { $0.caption.dim(1) }, [12, 12, 12, 12])
        XCTAssertGreaterThan(made[0].caption.dim(0), made[2].caption.dim(0), "a caption keeps its own length")
        XCTAssertTrue(arrayEqual(made[0].caption, made[1].caption).item(Bool.self))

        // The center square, in the autoencoder's range and scale.
        let plate = try NFKMLXTrainingData.tensor(picture)[0..., (side / 2) ..< (side / 2 + side)] * 2 - 1
        let latent = vae.encode(plate.expandedDimensions(axis: 0))[0].transposed(2, 0, 1) * vae.configuration.scaleFactor
        XCTAssertLessThan(largest(made[0].latent - latent), 1e-5)
        XCTAssertTrue(arrayEqual(made[0].latent, made[2].latent).item(Bool.self))
        let places = try (0 ..< 8).map { seed -> Float in
            try examples([picture], ["fox"], cropSeed: UInt64(seed), vae: vae)[0].latent.sum().item(Float.self)
        }
        XCTAssertGreaterThan(Set(places).count, 2, "a seeded cut moves")
        XCTAssertThrowsError(try examples([picture], []), "each picture has a caption")
        XCTAssertThrowsError(try examples([], []))
    }

    func testAPictureIsResizedByItsShorterSide() throws {
        try requireMLXRuntime()
        let picture = try texture(width: 48, height: 36)
        let whole = try NFKMLXTrainingData.tensor(picture).expandedDimensions(axis: 0)
        let square = try NFKMLXSANAGenerator.square(picture, side: 24, seed: nil)
        XCTAssertEqual(square.shape, [1, 24, 24, 3])
        let sized = NFKMLXResample.resizeAntialiased(whole, height: 24, width: 32)
        XCTAssertLessThan(largest(square - sized[0..., 0..., 4 ..< 28, 0...]), 1e-6)
    }

    // MARK: - The recipe

    private func example(_ seed: UInt64, tokens: Int, width: Int) -> NFKMLXSANATrainingExample {
        NFKMLXSANATrainingExample(latent: MLXRandom.normal([8, 4, width], key: MLXRandom.key(seed)),
                                  caption: MLXRandom.normal([tokens, 12], key: MLXRandom.key(seed + 50)))
    }

    func testTheRecipeTrainsSavesAndReloadsBesideTheRelease() throws {
        try requireMLXRuntime()
        let net = NFKMLXSANATransformerNet(.tiny)
        // Copies, since a run writes its updates into the arrays the network holds.
        let original = net.parameters().flattened().map { ($0.0, $0.1 * 1) }
        eval(net, original.map(\.1))
        // One batch holds two sizes and two caption lengths.
        let batch = [example(1, tokens: 5, width: 4), example(2, tokens: 3, width: 6)]
        let held = try NFKMLXSANAGenerator.arrays(batch, net: net, shift: 1, seed: 501)
        let before = NFKMLXSANAGenerator.loss(net, held).item(Float.self)
        let losses = try NFKMLXSANAGenerator.fineTune(net, examples: { _ in batch }, learningRate: 1e-2, steps: 40, seed: 3)
        XCTAssertEqual(losses.count, 40)
        XCTAssertLessThan(NFKMLXSANAGenerator.loss(net, held).item(Float.self), 0.9 * before)
        XCTAssertFalse(net.recomputesBlocksInBackward, "the flag returns to its value")
        let adapters = net.leafModules().flattened().compactMap { $0.1 as? NFKMLXLoRAAdapter }
        XCTAssertEqual(adapters.count, 12, "three projections in each of two attentions of two blocks")
        let frozen = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, value) in original where frozen[key] != nil {
            XCTAssertTrue(arrayEqual(value, frozen[key]!).item(Bool.self), "\(key) stays frozen")
        }

        let url = try scratchDirectory().appendingPathComponent("adapter.safetensors")
        try NFKMLXSANAGenerator.saveAdapters(of: net, to: url)
        let fresh = NFKMLXSANATransformerNet(.tiny)
        try NFKMLXWeights.apply(original, to: fresh)
        let strengths = try NFKMLXDiTAdapters.hold([(url: url, strength: 1)], in: fresh)
        func predict(_ net: NFKMLXSANATransformerNet) -> MLXArray {
            net(batch[0].latent, capFeats: batch[0].caption, t: MLXArray([Float(500)]))
        }
        let reloaded = NFKMLXAdapterRun.$strengths.withValue(strengths) { predict(fresh) }
        let base = NFKMLXAdapterRun.$strengths.withValue([0]) { predict(fresh) }
        eval(reloaded, base)
        XCTAssertLessThan(largest(reloaded - predict(net)), 1e-4)
        XCTAssertGreaterThan(largest(reloaded - base), 1e-3)
    }

    func testASecondRunGoesOnFromTheAdapters() throws {
        try requireMLXRuntime()
        let net = NFKMLXSANATransformerNet(.tiny), batch = [example(1, tokens: 5, width: 4)]
        try NFKMLXSANAGenerator.fineTune(net, examples: { _ in batch }, learningRate: 1e-2, steps: 4)
        let learned = NFKMLXLoRA.adapterArrays(of: net)
        try NFKMLXSANAGenerator.fineTune(net, examples: { _ in batch }, learningRate: 0, weightDecay: 0, steps: 1)
        for (key, value) in NFKMLXLoRA.adapterArrays(of: net) {
            XCTAssertTrue(arrayEqual(value, try XCTUnwrap(learned[key], key)).item(Bool.self), key)
        }
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = NFKMLXSANATransformerNet(.tiny), good = example(1, tokens: 5, width: 4)
        XCTAssertThrowsError(try NFKMLXSANAGenerator.fineTune(net, examples: { _ in [] }, steps: 1))
        XCTAssertFalse(net.leafModules().flattened().contains { $0.1 is NFKMLXLoRAAdapter }, "a refused run changes nothing")
        var wide = good
        wide.caption = MLXArray.zeros([5, 2304])
        var steps = 0
        XCTAssertThrowsError(try NFKMLXSANAGenerator.fineTune(net, examples: { $0 < 2 ? [good] : [wide] }, steps: 6,
                                                              observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("12 wide"), "\(error)")
        }
        XCTAssertEqual(steps, 2, "a bad batch trains nothing")
    }

    // MARK: - The release

    func testTheReleasedTransformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_VAL_SANA"] else {
            throw XCTSkip("set IK_VAL_SANA to a SANA release directory")
        }
        let record = try record("IK_PARITY_SANA_RELEASE", "sana_release")
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        let table = MLXArray(NFKMLXFlux3Objective.sigmaTable(shift: NFKMLXSANAObjective.referenceShift))
        XCTAssertLessThan(largest(table - (try value("trainer.table"))), 1e-6, "the trainer reads the release at shift 1")
        let net = try NFKMLXSANAGenerator.network(directoryURL: URL(fileURLWithPath: path))
        let output = net(try value("latent"), capFeats: try value("cap_feats"), t: try value("timestep"))
        eval(output)
        let similarity = cosine(output, try value("output")), precise = cosine(output, try value("output_f64"))
        print("VALIDATION PARITY sana-release: velocity cosine \(similarity), against float64 \(precise), "
              + "largest difference \(largest(output - (try value("output"))))")
        XCTAssertGreaterThan(similarity, 0.99999)
    }

    func testTheReleasedTransformerLearnsAPicture() throws {
        try requireMLXRuntime()
        guard let path = config["IK_VAL_SANA"] else {
            throw XCTSkip("set IK_VAL_SANA to a SANA release directory")
        }
        let net = try NFKMLXSANAGenerator.network(directoryURL: URL(fileURLWithPath: path))
        let coarse = MLXRandom.normal([1, 4, 4, 32], key: MLXRandom.key(1))
        let latent = NFKMLXResample.resizeBilinear(coarse, height: 32, width: 32)[0].transposed(2, 0, 1)
        let example = NFKMLXSANATrainingExample(latent: latent, caption: MLXRandom.normal([40, 2304], key: MLXRandom.key(2)))
        let held = try NFKMLXSANAGenerator.arrays([example, example], net: net, shift: 1, seed: 501)
        let before = NFKMLXSANAGenerator.loss(net, held).item(Float.self)
        NFKMLXGPU.resetPeakMemory()
        let start = Date()
        try NFKMLXSANAGenerator.fineTune(net, examples: { _ in [example] }, learningRate: 1e-3, steps: 16)
        let seconds = Date().timeIntervalSince(start) / 16, peak = Double(NFKMLXGPU.peakMemory) / 1e9
        let after = NFKMLXSANAGenerator.loss(net, held).item(Float.self)
        print("sana release fine-tune: held-out loss \(before) → \(after), \(seconds) s a step, peak \(peak) GB")
        XCTAssertLessThan(after, 0.9 * before)
    }
}
