//
//  NFKMLXSa2VAStreamingTests.swift
//  InferKitMLXTests
//
//  Streaming the decoder of a Sa2VA Qwen-VL or LLaVA release. A random decoder written as a float32 release
//  under each family's names loads at bfloat16 with its layers held and with them streamed, and both
//  compute the same logits, element for element, through a prefill and cached tokens. The plan streams the
//  layers past those a budget holds beside the rest of the release, and refuses a resident load that does
//  not fit. On released weights, Sa2VA Qwen3-VL 4B (SAM 3) and the four-layer LLaVA cut answer and segment
//  through a streamed backend as through a held one (`IK_VAL_SA2VA_QWEN3_VL_4B_SAM3`,
//  `IK_VAL_SA2VA_LLAVA_CUT4`).
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXSa2VAStreamingTests: XCTestCase {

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

    /// A six-layer untied decoder.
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

    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("sa2va-stream-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        return directory
    }

    /// A random decoder's float32 tensors under the release's names, with `extra` beside them, written as a
    /// two-shard release.
    private func writeRelease(named name: (String) -> String, extra: [(String, MLXArray)] = []) throws -> URL {
        let directory = try temporaryDirectory()
        MLXRandom.seed(17)
        let net = NFKMLXLanguage.makeNet(geometry)
        let stored = (net.parameters().flattened().map { key, value in
            (name(key), (key.hasSuffix("norm.weight") ? 1 + MLXRandom.normal(value.shape) * 0.1 : value)
                .asType(.float32))
        } + extra).sorted { $0.0 < $1.0 }
        var weightMap = [String: String]()
        for (shard, half) in [stored.prefix(stored.count / 2), stored.dropFirst(stored.count / 2)].enumerated() {
            let file = "model-0000\(shard + 1)-of-00002.safetensors"
            try save(arrays: Dictionary(half.map { $0 }, uniquingKeysWith: { first, _ in first }),
                     url: directory.appendingPathComponent(file))
            half.forEach { weightMap[$0.0] = file }
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: directory.appendingPathComponent("model.safetensors.index.json"))
        return directory
    }

    private static func qwenName(_ key: String) -> String {
        key.hasPrefix("model.") ? "model.model.language_model." + key.dropFirst("model.".count) : "model." + key
    }

    private static func llavaName(_ key: String) -> String {
        key.hasPrefix("model.") ? NFKMLXSa2VALLaVANet.languagePrefix + key.dropFirst("model.".count) : "model." + key
    }

    /// The logits of a prefill and three cached tokens.
    private func logits(_ decoder: NFKMLXLanguageNet) -> [MLXArray] {
        let cache = NFKMLXKeyValueCache(layerCount: decoder.configuration.layerCount)
        var hidden = decoder.hiddenStates(fromEmbeddings: decoder.embed(MLXArray([Int32(3), 17, 42, 9, 61])
            .reshaped([1, 5])), cache: cache)
        var result = [decoder.logits(fromHidden: hidden)]
        for token in [7, 12, 30] {
            hidden = decoder.hiddenStates(fromEmbeddings: decoder.embed(MLXArray([Int32(token)]).reshaped([1, 1])),
                                          cache: cache)
            result.append(decoder.logits(fromHidden: hidden))
        }
        eval(result)
        return result
    }

    private func maxDifference(_ a: [MLXArray], _ b: [MLXArray]) -> Float {
        zip(a, b).map { abs($0.asType(.float32) - $1.asType(.float32)).max().item(Float.self) }.max() ?? .infinity
    }

    func testAStreamedQwenDecoderComputesWhatAHeldOneDoesAtBFloat16() throws {
        try requireMLXRuntime()
        let directory = try writeRelease(named: Self.qwenName)
        let held = NFKMLXLanguage.makeNet(geometry)
        try NFKMLXQwen3VL.loadDecoderWeights(into: held, fromDirectory: directory, precision: .float32,
                                             residency: .automatic, outerPrefix: "model.", dtype: .bfloat16,
                                             streams: false)
        XCTAssertEqual(held.lmHead?.weight.dtype, .bfloat16)
        let expected = logits(held)
        let moduleKey = NFKMLXQwen3VL.decoderModuleKey(outerPrefix: "model.", tied: false)
        for streamed in [Set([5]), [2, 3, 4, 5], Set(0 ..< 6)] {
            let decoder = NFKMLXLanguage.makeNet(geometry)
            try NFKMLXLanguage.loadStreamedWeights(into: decoder, fromDirectory: directory, precision: .float32,
                                                   streamed: streamed, converting: .bfloat16, moduleKey: moduleKey)
            XCTAssertEqual(decoder.layerStream?.layers, streamed.sorted())
            XCTAssertEqual(maxDifference(logits(decoder), expected), 0, "streaming \(streamed.sorted())")
            try decoder.verifyStream()
        }
    }

    func testAStreamedLLaVADecoderComputesWhatAHeldOneDoesAtBFloat16() throws {
        try requireMLXRuntime()
        let directory = try writeRelease(named: Self.llavaName,
                                         extra: [("model.model.multi_modal_projector.linear_1.weight", MLXArray.ones([16, 8]))])
        let held = NFKMLXLanguage.makeNet(geometry)
        try NFKMLXWeights.apply(try NFKMLXReleaseWeights.arrays(inDirectory: directory, converting: .bfloat16,
                                                                 remap: NFKMLXSa2VALLaVANet.languageModuleKey), to: held)
        let expected = logits(held)
        let decoder = NFKMLXLanguage.makeNet(geometry)
        try NFKMLXLanguage.loadStreamedWeights(into: decoder, fromDirectory: directory, precision: .float32,
                                               streamed: [1, 2, 3, 4, 5], converting: .bfloat16,
                                               moduleKey: NFKMLXSa2VALLaVANet.languageModuleKey)
        XCTAssertEqual(maxDifference(logits(decoder), expected), 0)
        try decoder.verifyStream()
        XCTAssertNil(NFKMLXSa2VALLaVANet.languageModuleKey("model.model.multi_modal_projector.linear_1.weight"))
        XCTAssertEqual(NFKMLXSa2VA.llavaLayer("model.model.language_model.layers.4.mlp.up_proj.weight"), 4)
        XCTAssertNil(NFKMLXSa2VA.llavaLayer("model.model.vision_tower.vision_model.encoder.layers.4.mlp.fc1.weight"))
        XCTAssertEqual(NFKMLXSa2VA.qwenLayer("model.model.language_model.layers.4.mlp.up_proj.weight"), 4)
        XCTAssertNil(NFKMLXSa2VA.qwenLayer("model.model.visual.blocks.4.mlp.linear_fc1.weight"))
    }

    // MARK: Planning

    func testThePlanStreamsTheDecoderLayersPastThoseTheBudgetHolds() throws {
        try requireMLXRuntime()
        let directory = try writeRelease(named: Self.qwenName,
                                         extra: [("grounding_encoder.sam2_model.weight", MLXArray.ones([4096]))])
        let stage = try NFKMLXLayerStream.footprint(directory: directory, precision: .float32, converting: .bfloat16,
                                                    includes: { _ in true }, layerOf: NFKMLXSa2VA.qwenLayer)
        XCTAssertEqual(stage.layerBytes.count, 6)
        XCTAssertGreaterThan(stage.bytes - stage.layerBytes.reduce(0, +), 2 * 4096, "the grounding counts at bfloat16")
        func streamed(_ residency: NFKMLXResidency, _ budget: Int) throws -> Set<Int> {
            try NFKMLXSa2VA.streamedLayers(directoryURL: directory, layerOf: NFKMLXSa2VA.qwenLayer,
                                           residency: residency, budget: budget)
        }
        let roomy = NFKMLXResidencyBudget.leastBudget(holding: stage.bytes)
        XCTAssertEqual(try streamed(.automatic, roomy), [])
        XCTAssertEqual(try streamed(.resident, roomy), [])
        let tight = NFKMLXResidencyBudget.leastBudget(holding: stage.streamedMinimumBytes + stage.layerBytes[0])
        XCTAssertEqual(try streamed(.automatic, tight), [1, 2, 3, 4, 5])
        XCTAssertEqual(try streamed(.streamed, tight), [1, 2, 3, 4, 5])
        XCTAssertThrowsError(try streamed(.resident, tight), "a resident load that does not fit is refused")
        XCTAssertThrowsError(try streamed(.streamed, NFKMLXResidencyBudget.leastBudget(holding: stage.streamedMinimumBytes) / 2),
                             "a budget below the streamed minimum is refused")

        let saved = try writeRelease(named: { "decoder." + $0 })
        XCTAssertEqual(try NFKMLXSa2VA.streamedLayers(directoryURL: saved, layerOf: NFKMLXSa2VA.qwenLayer,
                                                      residency: .streamed, budget: tight), [],
                       "a directory holding no decoder layer under the release's names loads whole")
    }

    // MARK: The catalog

    func testTheQwenVLAndLLaVAReleasesListTheStreamedResidency() throws {
        let descriptors = NFKMLXModelDescriptors.modelDescriptors()
        for entry in NFKMLXModelDescriptors.entries where entry.family == "sa2va" {
            let streams = entry.residencies.contains(NFKModelResidencyStreamed)
            let release = try XCTUnwrap(NFKMLXCatalogImage.sa2VAReleases.first { $0.name == entry.identifier })
            XCTAssertEqual(streams, release.repository.contains("Qwen") || release.repository.contains("LLaVA"),
                           entry.identifier)
            let stage = try XCTUnwrap(descriptors.first { $0.identifier == entry.identifier }?
                .defaultVariant?.memoryFacts?.stages.first, entry.identifier)
            XCTAssertEqual(stage.layerCount > 0, streams, "\(entry.identifier) counts its decoder layers where it streams")
        }
    }

    // MARK: Released weights

    /// The answer and the mask's bytes of one request, the answer at most `maxTokens` long where given.
    private func answer(_ backend: NFKMLXSa2VABackend, maxTokens: Int?) throws -> (text: String, mask: Data?) {
        let inputs: [String: Any] = [NFKInputImage: NFKMLXSa2VATests.plate(),
                                     NFKInputPrompt: "<image>Please segment the bright object."]
        var parameters = [String: Any]()
        if let maxTokens {
            parameters[NFKParameterMaxTokens] = maxTokens
        }
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: inputs, parameters: parameters))
        let text = try XCTUnwrap(result.output(forKey: NFKOutputText) as? String)
        let mask = (result.output(forKey: NFKOutputMask) as! CGImage?).flatMap { $0.dataProvider?.data as Data? }
        return (text, mask)
    }

    func testTheReleasesAnswerThroughAStreamedDecoderAsThroughAHeldOne() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        var measured = [String]()
        // The four-layer cut writes no end token, so uncapped it runs to the backend's 2,048-token default.
        let releases: [(name: String, layerOf: (String) -> Int?, maxTokens: Int?)] = [
            ("QWEN3_VL_4B_SAM3", NFKMLXSa2VA.qwenLayer, nil),
            ("LLAVA_CUT4", NFKMLXSa2VA.llavaLayer, 16),
        ]
        for (name, layerOf, maxTokens) in releases {
            guard let path = env["IK_VAL_SA2VA_\(name)"],
                  FileManager.default.fileExists(atPath: path + "/config.json") else { continue }
            let url = URL(fileURLWithPath: path)
            let stage = try NFKMLXLayerStream.footprint(directory: url, precision: .float32, converting: .bfloat16,
                                                        includes: { _ in true }, layerOf: layerOf)
            let held = try autoreleasepool { () throws -> (text: String, mask: Data?) in
                let backend = try NFKMLXSa2VA.backend(directoryURL: url, residency: .resident, budget: Int.max / 4)
                XCTAssertEqual(backend.streamedLayerCount, 0, name)
                return try answer(backend, maxTokens: maxTokens)
            }
            NFKMLXGPU.clearCache()
            // The minimum already holds the two layers in flight, so a 4-layer cut holds one more and streams three.
            let heldLayers = min(stage.layerBytes.count / 2, stage.layerBytes.count - 3)
            let budget = NFKMLXResidencyBudget.leastBudget(
                holding: stage.streamedMinimumBytes + stage.layerBytes.prefix(heldLayers).reduce(0, +))
            let started = Date()
            let streamed = try autoreleasepool { () throws -> (text: String, mask: Data?, layers: Int, bytes: Int) in
                let backend = try NFKMLXSa2VA.backend(directoryURL: url, residency: .streamed, budget: budget)
                let result = try answer(backend, maxTokens: maxTokens)
                return (result.text, result.mask, backend.streamedLayerCount, backend.streamedBytesPerPass)
            }
            let seconds = Date().timeIntervalSince(started)
            XCTAssertGreaterThan(streamed.layers, 0, "\(name) streams")
            XCTAssertEqual(streamed.text, held.text, "\(name) answers as held")
            XCTAssertEqual(streamed.mask, held.mask, "\(name) segments as held")
            print("VALIDATION sa2va \(name) streamed: \(streamed.layers) of \(stage.layerBytes.count) decoder layers, "
                  + "\(streamed.bytes >> 20) MB a token, " + String(format: "%.0f s", seconds)
                  + ", answer \(streamed.text.debugDescription)")
            NFKMLXGPU.clearCache()
            measured.append(name)
        }
        try XCTSkipIf(measured.isEmpty, "set IK_VAL_SA2VA_QWEN3_VL_4B_SAM3 or IK_VAL_SA2VA_LLAVA_CUT4")
    }
}
