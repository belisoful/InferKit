//
//  NFKMLXGemmaTests.swift
//  InferKitMLXTests
//
//  The Gemma 4 text decoder. No weights are loaded and no numerics are measured: Gemma 4 is in no
//  released `transformers` (4.57.6 is the newest on PyPI and stops at gemma3n), and the version that
//  supports it needs Python 3.10 while this machine has 3.9.6, so there is no oracle to compare
//  against. The verification is structural — and exact, because this checkpoint is bf16 and a float
//  module's parameters correspond one-to-one with it.
//

import XCTest
import MLX
@testable import InferKitMLX

final class NFKMLXGemmaTests: XCTestCase {

    private lazy var config: [String: String] = {
        var merged = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { merged[$0.key] = $0.value }
        }
        return merged
    }()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func released() throws -> (NFKMLXGemmaConfiguration, [String: [Int]]) {
        guard let shapesPath = config["IK_SHAPES_GEMMA4"], let configPath = config["IK_CONFIG_GEMMA4"],
              let data = FileManager.default.contents(atPath: shapesPath),
              let shapes = try JSONSerialization.jsonObject(with: data) as? [String: [Int]]
        else { throw XCTSkip("set IK_SHAPES_GEMMA4 and IK_CONFIG_GEMMA4") }
        return (try NFKMLXGemmaLanguage.configuration(fromHuggingFace: URL(fileURLWithPath: configPath)),
                shapes)
    }

    private var small: NFKMLXGemmaConfiguration {
        NFKMLXGemmaConfiguration(hiddenSize: 64, layerCount: 4, intermediateSize: 128,
                                 vocabularySize: 128, headCount: 4, keyValueHeadCount: 1,
                                 headDimensions: 16, slidingWindow: 4, perLayerInputSize: 8,
                                 sharedKeyValueLayers: 2, finalLogitSoftcap: 30)
    }

    // MARK: Configuration

    // The ids are the tokenizers library's (0.23.1) on each release's tokenizer.json at its measured commit,
    // which drops the merges behind Google's glitch tokens; the earlier file encodes each text differently.
    func testTheGemma4TokenizersEncodeTheGlitchTokenWordsAsTheReference() throws {
        let cases: [(key: String, text: String, ids: [Int])] = [
            ("IK_VAL_GEMMA4",
             "Glitch words: AWSJavaScript AdxRtList AllFilesInMkvDir CYCLONEDB CaseMissense CasePTV CollinToDO ConsecHtIdx ControlPTV CustomGlare.",
             [22297, 2694, 4171, 236787, 30365, 44195, 2341, 117022, 2343, 151685, 147845, 9547, 32931, 5094, 183870,
              15316, 98508, 15316, 42732, 169524, 165099, 1700, 4706, 61262, 9463, 42732, 13287, 60212, 236761]),
            ("IK_VAL_GEMMA4_E4B",
             "Glitch words: AWSJavaScript AllFilesInMkvDir CYCLONEDB CaseMissense CasePTV CollinToDO ConsecHtIdx ControlPTV CustomGlare CustomGlareDef.",
             [22297, 2694, 4171, 236787, 30365, 44195, 2343, 151685, 147845, 9547, 32931, 5094, 183870, 15316, 98508,
              15316, 42732, 169524, 165099, 1700, 4706, 61262, 9463, 42732, 13287, 60212, 13287, 60212, 4222, 236761]),
            ("IK_VAL_GEMMA4_12B",
             "Glitch words: AllFilesInMkvDir CBCPksc CYCLONEDB CaseMissense CasePTV CollinToDO ConsecHtIdx ControlPTV CustomGlare CustomGlareDef.",
             [22297, 2694, 4171, 236787, 2343, 151685, 147845, 9547, 87134, 187998, 32931, 5094, 183870, 15316, 98508,
              15316, 42732, 169524, 165099, 1700, 4706, 61262, 9463, 42732, 13287, 60212, 13287, 60212, 4222, 236761]),
        ]
        var checked = 0
        for (key, text, ids) in cases {
            guard let path = config[key] else { continue }
            let tokenizer = try XCTUnwrap(NFKMLXGemmaTokenizer(directoryURL: URL(fileURLWithPath: path)), key)
            XCTAssertEqual(tokenizer.encode(text), ids, "\(key) holds the measured commit's tokenizer.json")
            checked += 1
        }
        try XCTSkipIf(checked == 0, "set IK_VAL_GEMMA4, IK_VAL_GEMMA4_E4B, or IK_VAL_GEMMA4_12B")
    }

    func testTheReleasedConfigurationIsRead() throws {
        let (geometry, _) = try released()
        XCTAssertEqual(geometry.hiddenSize, 1536)
        XCTAssertEqual(geometry.layerCount, 35)
        XCTAssertEqual(geometry.headCount, 8)
        XCTAssertEqual(geometry.keyValueHeadCount, 1)
        XCTAssertEqual(geometry.headDimensions, 256)
        XCTAssertEqual(geometry.perLayerInputSize, 256)
        XCTAssertEqual(geometry.slidingWindow, 512)
        XCTAssertEqual(geometry.finalLogitSoftcap, 30)
    }

    // The wide second embedding holds one slice per layer, which is what its width has to be.
    /// The reader takes exactly the architecture it implements. `gemma4_unified_text` (the 12B)
    /// satisfies a `gemma4` PREFIX, which is how a wrong checkpoint would load cleanly and produce
    /// fluent nonsense — so the guard is exact, not a prefix. The 26B-A4B mixture is the same
    /// decoder with a routed branch, distinguished by `enable_moe_block`, and is accepted.
    func testTheConfigurationRejectsTheArchitecturesItDoesNotImplement() throws {
        func write(_ json: [String: Any]) throws -> URL {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("gemma-guard-\(UUID().uuidString).json")
            try JSONSerialization.data(withJSONObject: json).write(to: url)
            return url
        }
        let unified = try write(["model_type": "gemma4_unified",
                                 "text_config": ["model_type": "gemma4_unified_text"]])
        defer { try? FileManager.default.removeItem(at: unified) }
        XCTAssertThrowsError(try NFKMLXGemmaLanguage.configuration(fromHuggingFace: unified))

        let mixture = try write(["model_type": "gemma4",
                                 "text_config": ["model_type": "gemma4_text", "enable_moe_block": true,
                                                 "num_experts": 128, "top_k_experts": 8,
                                                 "moe_intermediate_size": 1024]])
        defer { try? FileManager.default.removeItem(at: mixture) }
        let routed = try NFKMLXGemmaLanguage.configuration(fromHuggingFace: mixture)
        XCTAssertEqual(routed.expertCount, 128)
        XCTAssertEqual(routed.activeExpertCount, 8)
        XCTAssertTrue(routed.isMixtureOfExperts)

        let dense = try write(["model_type": "gemma4",
                               "text_config": ["model_type": "gemma4_text", "num_experts": 128]])
        defer { try? FileManager.default.removeItem(at: dense) }
        let plain = try NFKMLXGemmaLanguage.configuration(fromHuggingFace: dense)
        XCTAssertFalse(plain.isMixtureOfExperts, "without `enable_moe_block` the expert fields are inert")
    }

    /// `per_layer_config` sets the full-attention layers' head width and, in MedGemma 2 26B-A4B, their
    /// key-value head count, which transformers 5.16 reads in place of `num_global_key_value_heads`. The
    /// E-series and mixture reader and the unified (12B) reader apply the same overrides.
    func testThePerLayerOverridesSetTheFullAttentionGeometry() throws {
        func read(_ perLayer: [String: Any], unified: Bool) throws -> NFKMLXGemmaConfiguration {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("gemma-per-layer-\(UUID().uuidString).json")
            defer { try? FileManager.default.removeItem(at: url) }
            let text: [String: Any] = ["model_type": unified ? "gemma4_unified_text" : "gemma4_text",
                                       "num_hidden_layers": 6,
                                       "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                                                       "sliding_attention", "sliding_attention", "full_attention"],
                                       "num_key_value_heads": 8, "num_global_key_value_heads": 4,
                                       "per_layer_config": perLayer]
            let model = unified ? "gemma4_unified" : "gemma4"
            try JSONSerialization.data(withJSONObject: ["model_type": model, "text_config": text]).write(to: url)
            return unified ? try NFKMLXGemmaLanguage.unifiedConfiguration(fromHuggingFace: url)
                : try NFKMLXGemmaLanguage.configuration(fromHuggingFace: url)
        }
        for unified in [false, true] {
            let both = try read(["05": ["head_dim": 384, "num_key_value_heads": 2]], unified: unified)
            XCTAssertEqual(both.globalHeadDimensions, 384)
            XCTAssertEqual(both.globalKeyValueHeadCount, 2)

            let widthOnly = try read(["05": ["head_dim": 384]], unified: unified)
            XCTAssertEqual(widthOnly.globalHeadDimensions, 384)
            XCTAssertEqual(widthOnly.globalKeyValueHeadCount, 4)

            XCTAssertThrowsError(try read(["05": ["head_dim": 384, "sliding_window": 128]], unified: unified))
            XCTAssertThrowsError(try read(["04": ["head_dim": 384], "05": ["head_dim": 384]], unified: unified))
        }
    }

    func testThePerLayerEmbeddingIsOneSlicePerLayer() throws {
        let (geometry, shapes) = try released()
        XCTAssertEqual(geometry.perLayerEmbeddingWidth, 35 * 256)
        XCTAssertEqual(shapes["model.language_model.embed_tokens_per_layer.weight"],
                       [geometry.vocabularySize, geometry.perLayerEmbeddingWidth])
    }

    /// A position past the precomputed rotary table turns as a longer table would have turned it, so a
    /// sequence runs past 4096 positions.
    func testTheRotaryTurnsPositionsPastItsTable() throws {
        try requireMLXRuntime()
        let short = NFKGemmaRotary(width: 8, theta: 10_000, proportion: 1, maximumPositions: 4)
        let long = NFKGemmaRotary(width: 8, theta: 10_000, proportion: 1, maximumPositions: 16)
        let x = MLXRandom.normal([1, 2, 3, 8])
        for offset in [2, 6] {
            XCTAssertEqual(abs(short(x, offset: offset) - long(x, offset: offset)).max().item(Float.self), 0,
                           "offset \(offset)")
        }
    }

    // MARK: Structure against the released checkpoint

    func testEveryParameterMatchesTheReleasedCheckpoint() throws {
        try requireMLXRuntime()
        let (geometry, shapes) = try released()
        let net = NFKMLXGemmaLanguage.makeNet(geometry)

        var checked = 0
        var missing = [String]()
        var mismatched = [String]()
        for (name, value) in net.parameters().flattened() {
            let key = NFKMLXGemmaLanguage.referenceKey(for: name)
            guard let expected = shapes[key] else { missing.append(key); continue }
            checked += 1
            if value.shape != expected {
                mismatched.append("\(key): built \(value.shape), released \(expected)")
            }
        }
        print("VALIDATION structure gemma4-e2b: \(checked) parameters checked, "
              + "\(missing.count) missing, \(mismatched.count) mismatched")
        XCTAssertTrue(mismatched.isEmpty, "shape mismatches:\n" + mismatched.prefix(8).joined(separator: "\n"))
        XCTAssertTrue(missing.isEmpty, "declared but absent from the release:\n"
                      + missing.prefix(8).joined(separator: "\n"))
        XCTAssertGreaterThan(checked, 590, "the decoder's parameters are all accounted for")
    }

    // What the release carries that this does not: it is tri-modal.
    func testTheOtherTowersAreNamed() throws {
        let (_, shapes) = try released()
        let text = shapes.keys.filter { $0.hasPrefix("model.language_model.") }
        let vision = shapes.keys.filter { $0.hasPrefix("model.vision_tower.") || $0.hasPrefix("model.embed_vision.") }
        let audio = shapes.keys.filter { $0.hasPrefix("model.audio_tower.") || $0.hasPrefix("model.embed_audio.") }
        print("VALIDATION structure gemma4-e2b: text \(text.count), vision \(vision.count), audio \(audio.count)")
        XCTAssertGreaterThan(vision.count, 0, "the release carries a vision tower")
        XCTAssertGreaterThan(audio.count, 0, "and an audio Conformer")
        XCTAssertEqual(text.count + vision.count + audio.count, shapes.count,
                       "every tensor is the decoder's or a named tower's")
    }

    // MARK: Behavior

    // Gemma 4 normalizes with a PLAIN scale, `x · w`, and initializes the weight to one — unlike
    // Gemma 3, whose weight is an offset from one. Assuming the Gemma 3 convention is what first made
    // this port wrong, so the difference is pinned here rather than left to memory.
    func testTheNormalizationIsAPlainScale() throws {
        try requireMLXRuntime()
        let norm = NFKGemmaNorm(dimensions: 8, eps: 1e-6)
        let x = MLXArray((0 ..< 8).map { Float($0 + 1) }).reshaped([1, 8])
        let out = norm(x)
        eval(out)

        // With a weight of one the result is the RMS-normalized input itself.
        let values = x.reshaped([-1]).asArray(Float.self)
        let meanSquare = values.reduce(0) { $0 + $1 * $1 } / Float(values.count)
        let expected = values[7] / (meanSquare + 1e-6).squareRoot()
        XCTAssertEqual(Double(out[0, 7].item(Float.self)), Double(expected), accuracy: 1e-4)
    }

    func testTheWindowMaskForbidsOlderPositions() throws {
        try requireMLXRuntime()
        let mask = NFKMLXGemmaLanguage.windowMask(6, window: 3)
        eval(mask)
        let values = mask.asArray(Float.self)
        XCTAssertEqual(values[5 * 6 + 5], 0, "a position sees itself")
        XCTAssertEqual(values[5 * 6 + 3], 0, "and two back, inside the window")
        XCTAssertLessThan(values[5 * 6 + 2], -1e8, "but not three back, outside it")
        XCTAssertLessThan(values[0 * 6 + 1], -1e8, "and never the future")
    }

    func testASmallConfigurationRunsEndToEnd() throws {
        try requireMLXRuntime()
        let net = NFKMLXGemmaLanguage.makeNet(small)
        let logits = net(MLXArray([Int32(1), 2, 3, 4]).reshaped([1, 4]))
        eval(logits)
        XCTAssertEqual(logits.shape, [1, 4, small.vocabularySize])
        // The soft cap bounds the logits by construction.
        let peak = logits.abs().max().item(Float.self)
        XCTAssertLessThanOrEqual(Double(peak), Double(small.finalLogitSoftcap) + 1e-3,
                                 "the final soft cap bounds every logit")
    }
}
