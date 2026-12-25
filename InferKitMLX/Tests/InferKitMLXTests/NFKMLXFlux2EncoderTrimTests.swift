//
//  NFKMLXFlux2EncoderTrimTests.swift
//  InferKitMLXTests
//
//  FLUX.2's text encoder built only up to the deepest layer its conditioning reads. A random Qwen3 written as
//  a sharded bfloat16 release encodes the same conditioning trimmed as whole, element for element, held and
//  streamed. The trim reads no output projection and no layer past the deepest read one, and leaves a
//  quantized or mixture-of-experts encoder whole. The catalog weighs a trimmed directory as the load reads
//  it. On released klein 4B, the trimmed encoder encodes a prompt as the whole one does, and the catalog
//  weighs its encoder stage as the load does (`IK_VAL_FLUX2_KLEIN_4B_ROOT`).
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXFlux2EncoderTrimTests: XCTestCase {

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

    /// A six-layer untied Qwen3 the conditioning reads at layers 1, 3, and 4.
    private var geometry: NFKMLXLanguageConfiguration {
        var geometry = NFKMLXLanguageConfiguration.tiny
        geometry.hiddenSize = 16
        geometry.headCount = 2
        geometry.keyValueHeadCount = 1
        geometry.headDimensions = 8
        geometry.intermediateSize = 32
        geometry.vocabularySize = 64
        geometry.layerCount = 6
        geometry.tiesWordEmbeddings = false
        return geometry
    }

    private let read = [1, 3, 4]

    private func release() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("flux2-trim-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let geometry = geometry
        let config: [String: Any] = [
            "model_type": "qwen3", "hidden_size": geometry.hiddenSize, "num_hidden_layers": geometry.layerCount,
            "num_attention_heads": geometry.headCount, "num_key_value_heads": geometry.keyValueHeadCount,
            "head_dim": geometry.headDimensions, "intermediate_size": geometry.intermediateSize,
            "vocab_size": geometry.vocabularySize, "rope_theta": geometry.ropeTheta,
            "tie_word_embeddings": geometry.tiesWordEmbeddings,
        ]
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
        MLXRandom.seed(11)
        let net = NFKMLXLanguage.makeNet(geometry)
        let stored = net.parameters().flattened().map { key, value in
            (key, (key.hasSuffix("norm.weight") ? 1 + MLXRandom.normal(value.shape) * 0.1 : value).asType(.bfloat16))
        }.sorted { $0.0 < $1.0 }
        var weightMap = [String: String]()
        for (shard, half) in [stored.prefix(stored.count / 2), stored.dropFirst(stored.count / 2)].enumerated() {
            let name = "model-0000\(shard + 1)-of-00002.safetensors"
            try save(arrays: Dictionary(half.map { $0 }, uniquingKeysWith: { first, _ in first }),
                     url: directory.appendingPathComponent(name))
            half.forEach { weightMap[$0.0] = name }
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
        return directory
    }

    private func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    func testTheTrimReadsTheLayersUpToTheDeepestReadOneAndNoOutputProjection() throws {
        try requireMLXRuntime()
        let directory = try release()
        let load = try NFKMLXFlux2.encoderLoad(directory: directory, configuration: geometry, layers: read)
        XCTAssertTrue(load.isTrimmed)
        XCTAssertEqual(load.configuration.layerCount, 4)
        XCTAssertTrue(load.configuration.tiesWordEmbeddings, "the trimmed decoder builds no output projection")
        XCTAssertNil(load.moduleKey("lm_head.weight"))
        XCTAssertNil(load.moduleKey("model.layers.4.mlp.up_proj.weight"))
        XCTAssertNil(load.moduleKey("model.layers.5.self_attn.q_proj.weight"))
        XCTAssertEqual(load.moduleKey("model.layers.3.mlp.up_proj.weight"), "model.layers.3.mlp.up_proj.weight")
        XCTAssertEqual(load.moduleKey("model.embed_tokens.weight"), "model.embed_tokens.weight")
        XCTAssertEqual(load.moduleKey("model.norm.weight"), "model.norm.weight")

        let whole = try NFKMLXFlux2.encoderLoad(directory: directory, configuration: geometry, layers: [2, 4, 6])
        XCTAssertFalse(whole.isTrimmed, "a conditioning that reads the last layer loads the whole encoder")
        XCTAssertEqual(whole.configuration.layerCount, 6)
        XCTAssertEqual(whole.moduleKey("lm_head.weight"), "lm_head.weight", "an untied whole encoder keeps its projection")
        var mixture = geometry
        mixture.expertCount = 4
        mixture.activeExpertCount = 2
        mixture.expertIntermediateSize = 16
        XCTAssertFalse(try NFKMLXFlux2.encoderLoad(directory: directory, configuration: mixture, layers: read).isTrimmed,
                       "a mixture-of-experts encoder loads whole")
    }

    func testATrimmedEncoderEncodesWhatTheWholeOneDoesHeldAndStreamed() throws {
        try requireMLXRuntime()
        let directory = try release()
        let tokens = [3, 17, 42, 9, 7, 61, 12]
        for precision in [NFKMLXWeightPrecision.checkpoint, .float32] {
            let (wholeDecoder, _) = try NFKMLXLanguage.loadedRelease(at: directory, precision: precision)
            let whole = NFKMLXFlux2TextEncoder(decoder: wholeDecoder, layers: read, contextLength: 10, padToken: 0)
            let expected = whole.encode(tokens: tokens)
            eval(expected)
            XCTAssertEqual(expected.shape, [1, 10, 3 * geometry.hiddenSize])
            let load = try NFKMLXFlux2.encoderLoad(directory: directory, configuration: geometry, layers: read)
            for streamed in [Set<Int>(), [2, 3], [0, 1, 2, 3]] {
                let label = "\(precision) streaming \(streamed.sorted())"
                let decoder = NFKMLXLanguage.makeNet(load.configuration)
                try NFKMLXLanguage.loadStreamedWeights(into: decoder, fromDirectory: directory, precision: precision,
                                                       streamed: streamed, moduleKey: load.moduleKey)
                XCTAssertEqual(decoder.model.layers.count, 4, label)
                XCTAssertNil(decoder.lmHead, label)
                let encoder = NFKMLXFlux2TextEncoder(decoder: decoder, layers: read, contextLength: 10, padToken: 0)
                encoder.normalizesLastState = load.normalizesLastState
                for pass in 0 ..< 2 {
                    let encoded = encoder.encode(tokens: tokens)
                    eval(encoded)
                    XCTAssertEqual(maxDifference(encoded, expected), 0, "\(label) pass \(pass)")
                }
                try encoder.verifyStream()
            }
            // The last state built is the reference's state at that index, before any norm.
            let normalized = NFKMLXFlux2TextEncoder(decoder: {
                let decoder = NFKMLXLanguage.makeNet(load.configuration)
                try? NFKMLXLanguage.loadStreamedWeights(into: decoder, fromDirectory: directory, precision: precision,
                                                        streamed: [], moduleKey: load.moduleKey)
                return decoder
            }(), layers: read, contextLength: 10, padToken: 0)
            XCTAssertGreaterThan(maxDifference(normalized.encode(tokens: tokens), expected), 0,
                                 "\(precision): a trimmed decoder that normalized its last state would read wrong")
        }
    }

    // MARK: The catalog

    func testTheCatalogWeighsATrimmedDirectoryAsTheLoadReadsIt() {
        let measured = NFKMLXMeasuredVariant(
            model: "m", variant: "v", status: .measured, note: nil, commit: nil, downloadBytes: 1000, parameterCount: 10,
            tensorBytes: ["text_encoder": ["BF16": 1000], "transformer": ["BF16": 500]], opaqueBytes: [:],
            layers: ["text_encoder": NFKMLXMeasuredLayers(count: 6, largestBytes: ["BF16": 100], totalBytes: ["BF16": 600]),
                     "transformer": NFKMLXMeasuredLayers(count: 4, largestBytes: ["BF16": 80], totalBytes: ["BF16": 320])],
            headBytes: ["text_encoder": ["BF16": 150]])
        let trimmed = measured.reading(leadingLayers: ["text_encoder": 4, "vae": 2])
        XCTAssertEqual(trimmed.tensorBytes["text_encoder"], ["BF16": 650], "two layers and the head leave the directory")
        XCTAssertEqual(trimmed.layers["text_encoder"]?.count, 4)
        XCTAssertEqual(trimmed.layers["text_encoder"]?.totalBytes, ["BF16": 400])
        XCTAssertNil(trimmed.headBytes["text_encoder"])
        XCTAssertEqual(trimmed.tensorBytes["transformer"], ["BF16": 500], "an unnamed directory is read whole")
        XCTAssertEqual(trimmed.layers["transformer"]?.count, 4)
        XCTAssertEqual(trimmed.downloadBytes, 1000, "the download stays as measured")
        let whole = measured.reading(leadingLayers: ["text_encoder": 6])
        XCTAssertEqual(whole.tensorBytes["text_encoder"], ["BF16": 1000], "a directory read to its last layer is whole")
        XCTAssertEqual(whole.headBytes["text_encoder"], ["BF16": 150])
    }

    func testEveryFluxTwoReleaseHasTheEncoderDepthItsReadLayerCountAssumes() throws {
        let profile = try XCTUnwrap(NFKMLXLoadProfile.familyProfiles["flux2"]?.first)
        let read = try XCTUnwrap(profile.readLayerCounts["text_encoder"])
        let names = NFKMLXCatalogImage.flux2Entries.map(\.identifier)
        XCTAssertEqual(names.count, 5)
        for name in names {
            let measured = try XCTUnwrap(NFKMLXCatalogMeasurements.measuredVariants.first { $0.model == name }, name)
            let layers = try XCTUnwrap(measured.layers["text_encoder"], name)
            XCTAssertEqual(read, layers.count * 3 / 4, "\(name): the deepest of three evenly spaced layers")
            let stage = try XCTUnwrap(try XCTUnwrap(NFKMLXModelDescriptors.modelDescriptors().first { $0.identifier == name })
                .defaultVariant?.memoryFacts?.stages.first { $0.identifier == "text_encoder" }, name)
            XCTAssertEqual(stage.layerCount, read, name)
            let stored = measured.tensorBytes["text_encoder"]?.values.reduce(0, +) ?? 0
            let unread = Int64(layers.count - read) * (layers.largestBytes.values.reduce(0, +))
                + (measured.headBytes["text_encoder"]?.values.reduce(0, +) ?? 0)
            XCTAssertEqual(stage.byteCountByPrecision[NFKModelPrecisionCheckpoint]?.int64Value, stored - unread, name)
        }
    }

    // MARK: Released weights

    private lazy var validation: [String: String] = {
        var merged = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { merged[$0.key] = $0.value }
        }
        return merged
    }()

    private func klein4B() throws -> URL {
        guard let path = validation["IK_VAL_FLUX2_KLEIN_4B_ROOT"],
              FileManager.default.fileExists(atPath: path + "/text_encoder/config.json") else {
            throw XCTSkip("set IK_VAL_FLUX2_KLEIN_4B_ROOT to a full klein 4B release directory")
        }
        return URL(fileURLWithPath: path)
    }

    func testTheCatalogWeighsKlein4BsEncoderStageAsTheLoadReadsIt() throws {
        let root = try klein4B()
        let configuration = try NFKMLXFlux2TransformerNet.configuration(
            fromHuggingFace: root.appendingPathComponent("transformer/config.json"))
        let placement = try NFKMLXFlux2.plan(directoryURL: root, configuration: configuration, heldBesideTransformer: 0,
                                             residency: .staged, budget: 0)
        XCTAssertFalse(placement.plan.holdsStagesResident)
        let encoderDirectory = root.appendingPathComponent("text_encoder")
        let encoderConfiguration = try NFKMLXLanguage.configuration(
            fromHuggingFace: encoderDirectory.appendingPathComponent("config.json"))
        let load = try NFKMLXFlux2.encoderLoad(
            directory: encoderDirectory, configuration: encoderConfiguration,
            layers: try NFKMLXFlux2.conditioningLayers(transformer: configuration, encoder: encoderConfiguration))
        XCTAssertTrue(load.isTrimmed)
        XCTAssertEqual(load.configuration.layerCount, 27)
        let footprint = try NFKMLXLayerStream.footprint(
            directory: encoderDirectory, precision: .checkpoint, includes: { load.moduleKey($0) != nil },
            layerOf: { load.moduleKey($0).flatMap(NFKMLXLanguage.streamedLayer(ofModuleKey:))?.layer })
        let descriptor = try XCTUnwrap(NFKMLXModelDescriptors.modelDescriptors().first { $0.identifier == "flux.2-klein-4b" })
        let stage = try XCTUnwrap(descriptor.defaultVariant?.memoryFacts?.stages.first { $0.identifier == "text_encoder" })
        XCTAssertEqual(stage.byteCountByPrecision[NFKModelPrecisionCheckpoint]?.intValue, footprint.bytes,
                       "the catalog's encoder stage is what the trimmed load reads")
        XCTAssertEqual(stage.layerCount, footprint.layerBytes.count)
        print("VALIDATION flux2-klein-4b trimmed encoder: \(footprint.bytes) bytes in \(footprint.layerBytes.count) layers, "
              + "of \(try NFKMLXReleaseWeights.weightBytes(inDirectory: encoderDirectory)) stored")
    }

    func testKlein4BsTrimmedEncoderEncodesAPromptAsTheWholeOneDoes() throws {
        try requireMLXRuntime()
        let root = try klein4B()
        let encoderDirectory = root.appendingPathComponent("text_encoder")
        let configuration = try NFKMLXFlux2TransformerNet.configuration(
            fromHuggingFace: root.appendingPathComponent("transformer/config.json"))
        let encoderConfiguration = try NFKMLXLanguage.configuration(
            fromHuggingFace: encoderDirectory.appendingPathComponent("config.json"))
        let layers = try NFKMLXFlux2.conditioningLayers(transformer: configuration, encoder: encoderConfiguration)
        XCTAssertEqual(layers, [9, 18, 27])
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: root.appendingPathComponent("tokenizer")))
        let tokens = tokenizer.encode("a red fox in the snow, watercolor").map(\.intValue)

        let expected: MLXArray = try autoreleasepool {
            let (decoder, _) = try NFKMLXLanguage.loadedRelease(at: encoderDirectory, precision: .checkpoint)
            let encoded = NFKMLXFlux2TextEncoder(decoder: decoder, layers: layers).encode(tokens: tokens)
            eval(encoded)
            return encoded
        }
        NFKMLXGPU.clearCache()
        let load = try NFKMLXFlux2.encoderLoad(directory: encoderDirectory, configuration: encoderConfiguration, layers: layers)
        let decoder = NFKMLXLanguage.makeNet(load.configuration)
        try NFKMLXLanguage.loadStreamedWeights(into: decoder, fromDirectory: encoderDirectory, precision: .checkpoint,
                                               streamed: [], moduleKey: load.moduleKey)
        let encoder = NFKMLXFlux2TextEncoder(decoder: decoder, layers: layers)
        encoder.normalizesLastState = load.normalizesLastState
        let encoded = encoder.encode(tokens: tokens)
        eval(encoded)
        XCTAssertEqual(encoded.shape, expected.shape)
        XCTAssertEqual(maxDifference(encoded, expected), 0, "the trimmed encoder computes the whole one's conditioning")
        NFKMLXGPU.clearCache()
    }
}
