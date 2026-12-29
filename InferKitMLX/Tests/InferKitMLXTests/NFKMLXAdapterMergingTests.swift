//
//  NFKMLXAdapterMergingTests.swift
//  InferKitMLXTests
//
//  A tiny Stable Diffusion release in diffusers' layout, written again with adapters merged into it.
//

import InferKit
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXAdapterMergingTests: XCTestCase {
    private var directory: URL!
    private var model: URL { directory.appendingPathComponent("model", isDirectory: true) }
    private var output: URL { directory.appendingPathComponent("merged", isDirectory: true) }

    private static let configuration = NFKMLXSDTextToImageConfiguration.tiny
    private static let unetFile = "unet/diffusion_pytorch_model.safetensors"
    private static let textFile = "text_encoder/model.safetensors"
    private static let query = "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"
    private static let textQuery = "text_model.encoder.layers.1.self_attn.q_proj"

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: directory)
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
    }

    // MARK: Fixtures

    private func write(_ contents: String, to path: String) throws {
        let file = model.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(contents.utf8).write(to: file)
    }

    /// The tiny networks under diffusers' names and layout, with the other files a release carries.
    private func writeRelease() throws {
        try write(#"{"layers_per_block": 1, "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"]}"#, to: "unet/config.json")
        for path in ["model_index.json", "LICENSE.md", "tokenizer/vocab.json", "vae/diffusion_pytorch_model.safetensors",
                     "v1-5-pruned.ckpt", "v1-5-pruned-emaonly.safetensors", "unet/diffusion_pytorch_model.fp16.safetensors",
                     "unet/diffusion_pytorch_model.bin", ".cache/state"] {
            try write(path, to: path)
        }
        let unet = withRandomState(MLXRandom.RandomState(seed: 2)) { NFKMLXSDUNet(configuration: Self.configuration.unet) }
        var arrays = [String: MLXArray]()
        for (key, value) in unet.parameters().flattened() {
            arrays[NFKMLXSDLoRA.diffusersPath(key)] = value.ndim == 4 ? value.transposed(0, 3, 1, 2) : value
        }
        try save(arrays: arrays, metadata: ["format": "pt"], url: model.appendingPathComponent(Self.unetFile))

        try write("{}", to: "text_encoder/config.json")
        let text = [Self.textQuery + ".weight": MLXRandom.normal([32, 32], key: MLXRandom.key(7)).asType(.float16),
                    Self.textQuery + ".bias": MLXArray.ones([32]),
                    "text_model.embeddings.token_embedding.weight": MLXArray.ones([64, 32])]
        try save(arrays: text, metadata: ["format": "pt"], url: model.appendingPathComponent(Self.textFile))
    }

    private func adapter(_ arrays: [String: MLXArray], named name: String) throws -> URL {
        let url = directory.appendingPathComponent(name + ".safetensors")
        try save(arrays: arrays, url: url)
        return url
    }

    /// A rank-2 pair for a linear layer of `width`.
    private func pair(_ width: Int, seed: UInt64) -> (down: MLXArray, up: MLXArray) {
        (MLXRandom.normal([2, width], key: MLXRandom.key(seed)), MLXRandom.normal([width, 2], key: MLXRandom.key(seed + 1)))
    }

    /// A kohya adapter with an alpha over a linear layer, a 3×3 convolution, and a projection.
    private func kohyaAdapter() throws -> URL {
        let (down, up) = pair(32, seed: 10)
        let name = "lora_unet_" + Self.query.replacingOccurrences(of: ".", with: "_")
        return try adapter([
            name + ".lora_down.weight": down, name + ".lora_up.weight": up, name + ".alpha": MLXArray(Float(1)),
            "lora_unet_down_blocks_0_resnets_0_conv1.lora_down.weight": MLXRandom.normal([2, 32, 3, 3], key: MLXRandom.key(12)),
            "lora_unet_down_blocks_0_resnets_0_conv1.lora_up.weight": MLXRandom.normal([32, 2, 1, 1], key: MLXRandom.key(13)),
            "lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight": MLXRandom.normal([2, 32, 1, 1], key: MLXRandom.key(14)),
            "lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight": MLXRandom.normal([32, 2, 1, 1], key: MLXRandom.key(15)),
        ], named: "kohya")
    }

    private func peftAdapter() throws -> URL {
        let (down, up) = pair(32, seed: 20)
        return try adapter(["unet.\(Self.query).lora_A.weight": down, "unet.\(Self.query).lora_B.weight": up], named: "peft")
    }

    private func network(_ release: URL) throws -> NFKMLXSDUNet {
        let unet = NFKMLXSDUNet(configuration: Self.configuration.unet)
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: unet, from: release.appendingPathComponent(Self.unetFile))
        return unet
    }

    private func contents(of folder: URL) throws -> Set<String> {
        Set(try FileManager.default.subpathsOfDirectory(atPath: folder.path).filter {
            var isDirectory: ObjCBool = false
            _ = FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path, isDirectory: &isDirectory)
            return !isDirectory.boolValue
        })
    }

    // MARK: The merge

    func testAMergedReleaseHoldsWhatAMergeInMemoryGives() throws {
        try requireMLXRuntime()
        try writeRelease()
        let adapters = [try kohyaAdapter(), try peftAdapter()]
        try NFKMLXAdapterMerging.merge(adapterURLs: adapters, strengths: [0.8, -0.5], intoModelAt: model, outputURL: output)

        let expected = try network(model)
        try NFKMLXSDLoRA.merge(adapterURL: adapters[0], into: expected, scale: 0.8)
        try NFKMLXSDLoRA.merge(adapterURL: adapters[1], into: expected, scale: -0.5)
        let before = Dictionary(uniqueKeysWithValues: try network(model).parameters().flattened())
        let merged = Dictionary(uniqueKeysWithValues: try network(output).parameters().flattened())
        XCTAssertEqual(Set(merged.keys), Set(before.keys))
        var changed = 0
        for (key, value) in expected.parameters().flattened() {
            let found = try XCTUnwrap(merged[key])
            XCTAssertTrue(allClose(found, value, atol: 1e-6).item(Bool.self), key)
            changed += arrayEqual(found, try XCTUnwrap(before[key])).item(Bool.self) ? 0 : 1
        }
        XCTAssertEqual(changed, 3)
    }

    func testTheOutputIsACompleteReleaseAndTheModelIsUnchanged() throws {
        try requireMLXRuntime()
        try writeRelease()
        let file = model.appendingPathComponent(Self.unetFile)
        let original = try Data(contentsOf: file)
        try NFKMLXAdapterMerging.merge(adapterURLs: [try peftAdapter()], strengths: [1], intoModelAt: model, outputURL: output)

        XCTAssertEqual(try contents(of: output),
                       ["model_index.json", "LICENSE.md", "tokenizer/vocab.json", "vae/diffusion_pytorch_model.safetensors",
                        "unet/config.json", Self.unetFile, "text_encoder/config.json", Self.textFile])
        XCTAssertEqual(try Data(contentsOf: file), original)
        let (before, _) = try loadArraysAndMetadata(url: file)
        let (after, metadata) = try loadArraysAndMetadata(url: output.appendingPathComponent(Self.unetFile))
        XCTAssertEqual(before.mapValues(\.shape), after.mapValues(\.shape))
        XCTAssertEqual(metadata["format"], "pt")
    }

    func testATextEncoderAdapterMergesAtTheStoredType() throws {
        try requireMLXRuntime()
        try writeRelease()
        let (down, up) = pair(32, seed: 30)
        let name = "lora_te_" + Self.textQuery.replacingOccurrences(of: ".", with: "_")
        let url = try adapter([name + ".lora_down.weight": down, name + ".lora_up.weight": up, name + ".alpha": MLXArray(Float(4))],
                              named: "text")
        try NFKMLXAdapterMerging.merge(adapterURLs: [url], strengths: [0.5], intoModelAt: model, outputURL: output)

        let key = Self.textQuery + ".weight"
        let before = try XCTUnwrap(try loadArrays(url: model.appendingPathComponent(Self.textFile))[key])
        let after = try XCTUnwrap(try loadArrays(url: output.appendingPathComponent(Self.textFile))[key])
        let expected = (before.asType(.float32) + matmul(up, down)).asType(.float16)
        XCTAssertEqual(after.dtype, .float16)
        XCTAssertTrue(allClose(after, expected, atol: 1e-3).item(Bool.self))
        XCTAssertFalse(arrayEqual(after, before).item(Bool.self))
    }

    func testOriginalBlockNamesReachTheSameWeight() throws {
        try requireMLXRuntime()
        try writeRelease()
        let (down, up) = pair(32, seed: 40)
        let original = "lora_unet_input_blocks_1_1_transformer_blocks_0_attn1_to_q"
        let named = try adapter(["unet.\(Self.query).lora_A.weight": down, "unet.\(Self.query).lora_B.weight": up], named: "new")
        let numbered = try adapter([original + ".lora_down.weight": down, original + ".lora_up.weight": up], named: "old")
        let other = directory.appendingPathComponent("other", isDirectory: true)
        try NFKMLXAdapterMerging.merge(adapterURLs: [named], strengths: [1], intoModelAt: model, outputURL: output)
        try NFKMLXAdapterMerging.merge(adapterURLs: [numbered], strengths: [1], intoModelAt: model, outputURL: other)
        let first = try XCTUnwrap(try loadArrays(url: output.appendingPathComponent(Self.unetFile))[Self.query + ".weight"])
        let second = try XCTUnwrap(try loadArrays(url: other.appendingPathComponent(Self.unetFile))[Self.query + ".weight"])
        XCTAssertTrue(arrayEqual(first, second).item(Bool.self))
    }

    /// A download cache keeps a release's files elsewhere and links them.
    func testAReleaseOfLinkedFilesMergesIntoRealOnes() throws {
        try requireMLXRuntime()
        try writeRelease()
        let blob = directory.appendingPathComponent("blob")
        let link = model.appendingPathComponent("tokenizer/vocab.json")
        try FileManager.default.moveItem(at: link, to: blob)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: blob)
        let folder = directory.appendingPathComponent("scheduler-elsewhere", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data("s".utf8).write(to: folder.appendingPathComponent("scheduler_config.json"))
        try FileManager.default.createSymbolicLink(at: model.appendingPathComponent("scheduler"), withDestinationURL: folder)
        try NFKMLXAdapterMerging.merge(adapterURLs: [try peftAdapter()], strengths: [1], intoModelAt: model, outputURL: output)
        let copy = output.appendingPathComponent("tokenizer/vocab.json")
        XCTAssertEqual(try String(contentsOf: copy, encoding: .utf8), "tokenizer/vocab.json")
        XCTAssertEqual(try copy.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink, false)
        XCTAssertTrue(try contents(of: output).contains("scheduler/scheduler_config.json"))
    }

    // MARK: Refusals

    func testAMergeThatCannotRunLeavesNothingBehind() throws {
        try requireMLXRuntime()
        try writeRelease()
        let fitting = try peftAdapter()
        let (down, up) = pair(16, seed: 50)
        let narrow = try adapter(["unet.\(Self.query).lora_A.weight": down, "unet.\(Self.query).lora_B.weight": up], named: "narrow")
        let elsewhere = try adapter(["unet.down_blocks.3.conv.lora_A.weight": down, "unet.down_blocks.3.conv.lora_B.weight": up],
                                    named: "elsewhere")
        let second = try adapter(["text_encoder_2.x.lora_A.weight": down, "text_encoder_2.x.lora_B.weight": up], named: "second")
        let files = try contents(of: directory)
        func refuses(_ adapters: [URL], _ strengths: [NSNumber], into model: URL, at output: URL, line: UInt = #line) {
            XCTAssertThrowsError(try NFKMLXAdapterMerging.merge(adapterURLs: adapters, strengths: strengths, intoModelAt: model,
                                                                outputURL: output), line: line) {
                XCTAssertTrue($0 is NFKMLXError, "\($0)", line: line)
            }
        }
        refuses([], [], into: model, at: output)
        refuses([fitting], [1, 1], into: model, at: output)
        refuses([fitting], [NSNumber(value: Double.nan)], into: model, at: output)
        refuses([fitting, narrow], [1, 1], into: model, at: output)
        refuses([elsewhere], [1], into: model, at: output)
        refuses([second], [1], into: model, at: output)
        refuses([fitting], [1], into: directory, at: output)
        refuses([fitting], [1], into: model, at: model)
        refuses([fitting], [1], into: model, at: model.appendingPathComponent("merged"))
        XCTAssertEqual(try contents(of: directory), files)
    }

    // MARK: The released model

    /// Stable Diffusion 1.5 written again with an adapter on one layer: every other tensor is kept exactly.
    func testAReleasedModelKeepsEveryTensorTheAdapterLeavesAlone() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_SD15_DIR"] else {
            throw XCTSkip("set IK_VAL_SD15_DIR to the stable-diffusion-v1-5 directory")
        }
        let released = URL(fileURLWithPath: path, isDirectory: true)
        let layer = "mid_block.attentions.0.transformer_blocks.0.attn2.to_k"
        let down = MLXRandom.normal([4, 768], key: MLXRandom.key(1)) * 0.01
        let up = MLXRandom.normal([1280, 4], key: MLXRandom.key(2)) * 0.01
        let url = try adapter(["unet.\(layer).lora_A.weight": down, "unet.\(layer).lora_B.weight": up], named: "one")
        NFKMLXGPU.clearCache()
        NFKMLXGPU.resetPeakMemory()
        try NFKMLXAdapterMerging.merge(adapterURLs: [url], strengths: [1], intoModelAt: released, outputURL: output)
        print("MEMORY merge into stable diffusion 1.5: peak \(NFKMLXGPU.peakMemory) bytes")

        var before = try loadArrays(url: released.appendingPathComponent(Self.unetFile))
        var after = try loadArrays(url: output.appendingPathComponent(Self.unetFile))
        XCTAssertEqual(Set(before.keys), Set(after.keys))
        var changed = [String]()
        for key in before.keys.sorted() {
            // Each pair leaves memory once it is compared: the two networks together are 7 GB.
            let (first, second) = (try XCTUnwrap(before.removeValue(forKey: key)), try XCTUnwrap(after.removeValue(forKey: key)))
            if !arrayEqual(first, second).item(Bool.self) {
                changed.append(key)
            }
        }
        XCTAssertEqual(changed, [layer + ".weight"])
        NFKMLXGPU.clearCache()
        XCTAssertNoThrow(try NFKMLXTextToImage.network(directoryURL: output))
    }
}
