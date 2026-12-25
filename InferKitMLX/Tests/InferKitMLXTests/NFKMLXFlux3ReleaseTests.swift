//
//  NFKMLXFlux3ReleaseTests.swift
//  InferKitMLXTests
//
//  FLUX 3 Image Klein on its released weights: each transformer at bfloat16 against diffusers at bfloat16
//  (`run_reference.py flux3_real`), the distilled transformer cut to 2+2+2 blocks at float32
//  (`flux3_real_truncated`), the text conditioning against the LoRA trainer's own encoder call
//  (`flux3_text_real`), the autoencoder and latent codec (`flux2_vae_real` on the release's `vae/`), and the
//  facade and prompt upsampler end to end. Runs where the validation store holds the releases
//  (IK_VAL_FLUX3_KLEIN_ROOT, IK_VAL_FLUX3_KLEIN_BASE_ROOT, IK_VAL_FLUX3_KLEIN_PUP) and their records.
//

import CoreGraphics
import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXFlux3ReleaseTests: XCTestCase {

    private let config = NFKMLXValidationConfig.environment

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        let y = b.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        var dot = 0.0, nx = 0.0, ny = 0.0
        for i in 0 ..< min(x.count, y.count) {
            dot += x[i] * y[i]; nx += x[i] * x[i]; ny += y[i] * y[i]
        }
        return (nx > 0 && ny > 0) ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    private func release(_ key: String) throws -> URL {
        guard let path = config[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key)")
        }
        return URL(fileURLWithPath: path)
    }

    private func record(_ key: String, _ oracle: String) throws -> [String: MLXArray] {
        guard let path = config[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key) (run_reference.py \(oracle))")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func velocity(_ net: NFKMLXFlux3TransformerNet, _ arrays: [String: MLXArray], _ dtype: DType) throws -> MLXArray {
        func input(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], "the record has no \(key)") }
        let output = net(try input("hidden_states").asType(dtype), encoderHidden: try input("encoder_hidden_states").asType(dtype),
                         timestep: try input("timestep").asType(dtype), imageIds: try input("img_ids"),
                         textIds: try input("txt_ids"), conditionHidden: try input("image_cond_hidden_states").asType(dtype),
                         conditionIds: try input("image_cond_ids"),
                         targetTimestep: arrays["target_timestep"].map { $0.asType(dtype) }).asType(.float32)
        eval(output)
        return output
    }

    private func assertTransformerMatches(recordKey: String, releaseKey: String, name: String, flowMap: Bool) throws {
        try requireMLXRuntime()
        let arrays = try record(recordKey, "flux3_real --checkpoint <transformer dir>")
        let directory = try release(releaseKey).appendingPathComponent("transformer")
        let configuration = try NFKMLXFlux3TransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        XCTAssertEqual(configuration.flowMap, flowMap)
        XCTAssertEqual(arrays["target_timestep"] != nil, flowMap)
        let net = NFKMLXFlux3TransformerNet(configuration)
        try NFKMLXFlux3TransformerNet.loadWeights(into: net, from: directory, precision: .checkpoint)
        let similarity = cosine(try velocity(net, arrays, .bfloat16), try XCTUnwrap(arrays["output"]))
        print("VALIDATION PARITY \(name): velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the released transformer matches the reference at bfloat16")
    }

    func testDistilledTransformerMatchesTheReferenceOnReleasedWeights() throws {
        try assertTransformerMatches(recordKey: "IK_PARITY_FLUX3_REAL", releaseKey: "IK_VAL_FLUX3_KLEIN_ROOT",
                                     name: "flux3-klein-real", flowMap: true)
    }

    func testBaseTransformerMatchesTheReferenceOnReleasedWeights() throws {
        try assertTransformerMatches(recordKey: "IK_PARITY_FLUX3_BASE_REAL", releaseKey: "IK_VAL_FLUX3_KLEIN_BASE_ROOT",
                                     name: "flux3-klein-base-real", flowMap: false)
    }

    /// The distilled transformer cut to two blocks of each mode and two single blocks, at float32, where the whole
    /// transformer's 22 GB does not fit beside the reference. The cut keeps every tensor the geometry adds and
    /// drops repeated depth.
    func testDistilledCutMatchesTheReferenceAtFloat32OnReleasedWeights() throws {
        try requireMLXRuntime()
        let arrays = try record("IK_PARITY_FLUX3_REAL_TRUNCATED", "flux3_real_truncated --checkpoint <transformer dir>")
        let directory = try release("IK_VAL_FLUX3_KLEIN_ROOT").appendingPathComponent("transformer")
        var configuration = try NFKMLXFlux3TransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        configuration.numLayers = 2
        configuration.numSingleLayers = 2
        func kept(_ key: String) -> String? {
            var rest = Substring(key)
            if rest.hasPrefix("mode_blocks.") {
                rest = rest.dropFirst("mode_blocks.".count).drop { $0 != "." }.dropFirst()
            } else if rest.hasPrefix("txt_mode_blocks.") {
                rest = rest.dropFirst("txt_mode_blocks.".count)
            } else if rest.hasPrefix("single_transformer_blocks.") {
                rest = rest.dropFirst("single_transformer_blocks.".count)
            } else {
                return key
            }
            return (Int(rest.prefix { $0.isNumber }) ?? .max) < 2 ? key : nil
        }
        func output(_ precision: NFKMLXWeightPrecision, _ dtype: DType) throws -> MLXArray {
            let net = NFKMLXFlux3TransformerNet(configuration)
            try NFKMLXWeights.apply(try NFKMLXReleaseWeights.materializedArrays(
                inDirectory: directory, precision: precision, remap: kept), to: net, verifyShapes: true)
            defer { NFKMLXGPU.clearCache() }
            return try velocity(net, arrays, dtype)
        }
        let referenceF32 = try XCTUnwrap(arrays["output"]), referenceBF16 = try XCTUnwrap(arrays["output_bf16"])
        let float32 = cosine(try output(.float32, .float32), referenceF32)
        let mineBF16 = try output(.checkpoint, .bfloat16)
        let bf16AgainstBF16 = cosine(mineBF16, referenceBF16)
        let bf16AgainstF32 = cosine(mineBF16, referenceF32)
        let referenceFloor = cosine(referenceBF16, referenceF32)
        print("VALIDATION PARITY flux3-klein-cut (2+2+2 blocks, released weights): float32 \(float32); bfloat16 "
              + "against the reference's bfloat16 \(bf16AgainstBF16), against its float32 \(bf16AgainstF32); the "
              + "reference's own bfloat16 against its float32 \(referenceFloor)")
        XCTAssertGreaterThan(float32, 0.9999, "at float32 the released geometry matches the reference")
        XCTAssertLessThanOrEqual(1 - bf16AgainstF32, 2 * (1 - referenceFloor),
                                 "the bfloat16 run stays within twice the reference's own bfloat16 distance")
    }

    func testAutoencoderMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        let arrays = try record("IK_PARITY_FLUX3_VAE_REAL", "flux2_vae_real --checkpoint <flux3 vae dir>")
        let directory = try release("IK_VAL_FLUX3_KLEIN_ROOT").appendingPathComponent("vae")
        func channelsLast(_ x: MLXArray) -> MLXArray { x.transposed(0, 2, 3, 1) }
        let vae = NFKMLXSDAutoencoder(configuration: .flux2)
        try NFKMLXStableDiffusionModels.loadVAEWeights(
            into: vae, from: directory.appendingPathComponent("diffusion_pytorch_model.safetensors"), precision: .checkpoint)
        let codec = try NFKMLXFlux2LatentCodec.codec(fromReleaseDirectory: directory, precision: .checkpoint)
        func compare(_ name: String, _ mine: MLXArray, _ key: String, channelsLast last: Bool = true) throws -> Double {
            eval(mine)
            let reference = try XCTUnwrap(arrays[key])
            let similarity = cosine(mine, last ? channelsLast(reference) : reference)
            print("SEAM flux3-vae-real \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "\(name) matches the reference")
            return similarity
        }
        let (mean, _) = vae.encode(channelsLast(try XCTUnwrap(arrays["pixels"])))
        let latent = try compare("latent", mean, "latent")
        _ = try compare("whitened latent", codec.whiten(codec.patchify(mean)), "whitened")
        let tokens = codec.encode(latent: mean)
        _ = try compare("packed tokens", tokens, "packed", channelsLast: false)
        let restored = codec.decode(tokens: tokens, height: mean.dim(1) / codec.patch, width: mean.dim(2) / codec.patch)
        let decoded = try compare("decoded image", vae.decode(restored), "decoded")
        print("VALIDATION PARITY flux3-vae-real: latent cosine \(latent), decode cosine \(decoded)")
    }

    /// The prompt path on the released Qwen3-VL 4B: the facade's own template, tokenizer, padding, and layer
    /// read, against the trainer's `get_qwen3vl_prompt_embeds`, at float32 and at the bfloat16 the release
    /// ships and the pipeline loads.
    func testTextConditioningMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        let arrays = try record("IK_PARITY_FLUX3_TEXT_REAL", "flux3_text_real --checkpoint <release root>")
        let encoderDirectory = try release("IK_VAL_FLUX3_KLEIN_ROOT").appendingPathComponent("text_encoder")
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: encoderDirectory))
        let template = NFKMLXFlux3.chatTemplate(inDirectory: encoderDirectory)
        XCTAssertNotNil(template, "the release carries a chat template")
        func facade(_ precision: NFKMLXWeightPrecision) -> NFKMLXFlux3 {
            NFKMLXFlux3(resident: false, loadTextEncoder: {
                NFKMLXFlux3TextEncoder(decoder: try NFKMLXQwen3VL.decoder(directoryURL: encoderDirectory, precision: precision,
                                                                         residency: .resident, streams: false))
            }, loadPipeline: { throw NFKMLXError.unsupportedConfiguration("the text path reads no transformer") },
            tokenizer: tokenizer, chatTemplate: template, isFlowMap: true, steps: 16, guidance: 1, alpha: 6.93)
        }
        var lowest = (float32: 1.0, bfloat16: 1.0)
        var wholeEncoder = [String: [Float]]()
        for (precision, label) in [(NFKMLXWeightPrecision.float32, "float32"), (.checkpoint, "bfloat16")] {
            let flux = facade(precision)
            var index = 0
            while let promptBytes = arrays["prompt.\(index)"] {
                let prompt = String(decoding: promptBytes.asArray(UInt8.self), as: UTF8.self)
                let referenceIds = try XCTUnwrap(arrays["input_ids.\(index)"]).asArray(Int32.self).map(Int.init)
                let real = try XCTUnwrap(arrays["attention_mask.\(index)"]).asArray(Int32.self).filter { $0 != 0 }.count
                XCTAssertEqual(try flux.tokens(forPrompt: prompt), Array(referenceIds.prefix(real)), "prompt \(index)")
                let embedding = try flux.encode(prompt: prompt)
                let reference = try XCTUnwrap(arrays["embedding_\(label).\(index)"])
                XCTAssertEqual(embedding.dim(1), reference.dim(0), "padded to the reference's window")
                let similarity = cosine(embedding, reference)
                print("VALIDATION PARITY flux3-text-real \(label) prompt \(index) (\(real) tokens): cosine \(similarity)")
                if label == "float32" {
                    lowest.float32 = min(lowest.float32, similarity)
                    XCTAssertGreaterThan(similarity, 0.9999, "prompt \(index) at float32")
                } else {
                    lowest.bfloat16 = min(lowest.bfloat16, similarity)
                    wholeEncoder[prompt] = embedding.asType(.float32).asArray(Float.self)
                    let floor = cosine(reference, try XCTUnwrap(arrays["embedding_float32.\(index)"]))
                    let againstF32 = cosine(embedding, try XCTUnwrap(arrays["embedding_float32.\(index)"]))
                    print("  the reference's own bfloat16 against its float32 \(floor); ours against its float32 \(againstF32)")
                    XCTAssertLessThanOrEqual(1 - againstF32, 2 * (1 - floor), "prompt \(index) at bfloat16")
                }
                index += 1
            }
            XCTAssertGreaterThan(index, 0, "the record carries prompts")
            NFKMLXGPU.clearCache()
        }
        // The factory reads the encoder only up to its deepest read layer; its conditioning is the whole encoder's.
        let load = try NFKMLXFlux3.encoderLoad(directory: encoderDirectory, layers: [4, 8, 12, 16, 20, 24, 28, 32])
        let trimmed = NFKMLXFlux3(resident: false, loadTextEncoder: {
            let encoder = NFKMLXFlux3TextEncoder(decoder: try load.decoder(directory: encoderDirectory, streamed: []))
            encoder.normalizesLastState = !load.isTrimmed
            return encoder
        }, loadPipeline: { throw NFKMLXError.unsupportedConfiguration("the text path reads no transformer") },
        tokenizer: tokenizer, chatTemplate: template, isFlowMap: true, steps: 16, guidance: 1, alpha: 6.93)
        for (prompt, expected) in wholeEncoder {
            XCTAssertEqual(try trimmed.encode(prompt: prompt).asType(.float32).asArray(Float.self), expected,
                           "the trimmed encoder's conditioning for \(prompt.prefix(24))")
        }
        print("VALIDATION PARITY flux3-text-real: lowest float32 \(lowest.float32), lowest bfloat16 \(lowest.bfloat16)")
    }

    /// The distilled transformer on its released weights with half its blocks streamed, and with its linear layers
    /// packed to 8 and to 4 bits, on the `flux3_real` inputs. Streaming changes no value. Each packing is held to
    /// the reference run on the same weights packed and unpacked as MLX packs them (`flux3_real_packed`), within
    /// twice the distance between that reference's bfloat16 and float32 runs, and a packed layer reads back the
    /// reference's weights exactly.
    func testTheReleasedTransformerStreamsAndPacks() throws {
        try requireMLXRuntime()
        let arrays = try record("IK_PARITY_FLUX3_REAL_PACKED", "flux3_real_packed --checkpoint <transformer dir>")
        let directory = try release("IK_VAL_FLUX3_KLEIN_ROOT").appendingPathComponent("transformer")
        let configuration = try NFKMLXFlux3TransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        let reference = try XCTUnwrap(arrays["output"])
        var packedLayers = 0
        var probeWorst = [Int: Float]()
        func measured(streamed: Set<Int> = [], bits: Int? = nil) throws -> MLXArray {
            let net = NFKMLXFlux3TransformerNet(configuration)
            try NFKMLXFlux3TransformerNet.loadWeights(into: net, from: directory, precision: .checkpoint,
                                                      streamed: streamed, bits: bits)
            if let bits {
                let layers = net.leafModules().flattened().compactMap { path, module in
                    (module as? QuantizedLinear).map { (path, $0) }
                }
                packedLayers = layers.count
                let probe = try XCTUnwrap(layers.first { $0.0 == "single_transformer_blocks.0.attn.to_q" }?.1)
                let readBack = dequantized(probe.weight, scales: probe.scales.asType(.float32),
                                           biases: probe.biases?.asType(.float32), groupSize: probe.groupSize,
                                           bits: probe.bits)
                probeWorst[bits] = abs(readBack - (try XCTUnwrap(arrays["dequantized_\(bits)"]))).max().item(Float.self)
            }
            let output = try velocity(net, arrays, .bfloat16)
            try net.verifyStream()
            NFKMLXGPU.clearCache()
            return output
        }
        let held = try measured()
        let heldSimilarity = cosine(held, reference)
        let blocks = 3 * configuration.numLayers + configuration.numSingleLayers
        let streamed = try measured(streamed: Set(stride(from: 1, to: blocks, by: 2)))
        XCTAssertEqual(streamed.asArray(Float.self), held.asArray(Float.self), "streaming changes no value")
        let unpackedFloor = cosine(reference, try XCTUnwrap(arrays["output_f32"]))
        var figures = [String]()
        for bits in [8, 4] {
            let packed = try measured(bits: bits)
            let expected = try XCTUnwrap(arrays["output_\(bits)"])
            let floor = cosine(expected, try XCTUnwrap(arrays["output_\(bits)_f32"]))
            let similarity = cosine(packed, expected)
            figures.append("\(bits)-bit \(similarity) against the reference's \(bits)-bit (its floor \(floor)), "
                           + "\(cosine(packed, reference)) against its unpacked, probe layer worst \(probeWorst[bits] ?? -1)")
            XCTAssertEqual(probeWorst[bits], 0, "the \(bits)-bit layer reads back the reference's weights")
            XCTAssertGreaterThan(similarity, 1 - 2 * (1 - floor),
                                 "the \(bits)-bit transformer within twice the reference's floor")
        }
        XCTAssertEqual(packedLayers, try XCTUnwrap(arrays["packed_layers"]).item(Int.self), "the same layers pack")
        print("VALIDATION PARITY flux3-klein-real packed: unpacked \(heldSimilarity) (the reference's floor "
              + "\(unpackedFloor)); " + figures.joined(separator: "; "))
    }

    /// The encoder load the factory makes reads the first 32 of the 36 Qwen3-VL layers, no output projection, and
    /// no vision tower.
    func testTheFactoryReadsTheEncoderUpToItsDeepestReadLayer() throws {
        let directory = try release("IK_VAL_FLUX3_KLEIN_ROOT").appendingPathComponent("text_encoder")
        let load = try NFKMLXFlux3.encoderLoad(directory: directory, layers: [4, 8, 12, 16, 20, 24, 28, 32])
        XCTAssertTrue(load.isTrimmed)
        XCTAssertEqual(load.configuration.layerCount, 32)
        XCTAssertEqual(load.moduleKey("model.language_model.layers.31.mlp.up_proj.weight"), "model.layers.31.mlp.up_proj.weight")
        XCTAssertNil(load.moduleKey("model.language_model.layers.32.mlp.up_proj.weight"))
        XCTAssertNil(load.moduleKey("lm_head.weight"))
        XCTAssertNil(load.moduleKey("model.visual.patch_embed.proj.weight"))
        XCTAssertEqual(load.moduleKey("model.language_model.norm.weight"), "model.norm.weight")
    }

    /// The distilled release through its public factory with both stages streamed under an 8 GiB plan draws the
    /// held release's image exactly, and with its transformer packed to 4 bits draws a picture.
    func testTheDistilledReleaseStreamsAndPacksThroughItsFactory() throws {
        try requireMLXRuntime()
        let root = try release("IK_VAL_FLUX3_KLEIN_ROOT")
        func draw(_ flux: NFKMLXFlux3) throws -> MLXArray {
            let image = try flux.image(forPrompt: "a red fox in the snow", negativePrompt: nil, width: 256, height: 256,
                                       seed: 0, references: [], referenceImages: [], boxes: []).asType(.float32)
            eval(image)
            NFKMLXGPU.clearCache()
            return image
        }
        let held = try draw(try NFKMLXFlux3.flux3(directoryURL: root, residency: .staged))
        let streamedFlux = try NFKMLXFlux3.flux3(directoryURL: root, residency: .streamed, adapters: [],
                                                 budget: 8 << 30)
        print("VALIDATION RELEASE flux3-klein streamed: \(streamedFlux.streamedLayerCount) blocks "
              + "(\(streamedFlux.streamedBytesPerPass) bytes a pass), \(streamedFlux.streamedTextEncoderLayerCount) encoder layers")
        XCTAssertGreaterThan(streamedFlux.streamedLayerCount, 0)
        XCTAssertGreaterThan(streamedFlux.streamedTextEncoderLayerCount, 0)
        XCTAssertEqual(try draw(streamedFlux).asArray(Float.self), held.asArray(Float.self), "streaming changes no value")

        let packedFlux = try NFKMLXFlux3.flux3(directoryURL: root, residency: .staged, precision: .checkpoint,
                                               quantizationBits: 4)
        XCTAssertEqual(packedFlux.quantizationBits, 4)
        let packed = try draw(packedFlux)
        XCTAssertFalse(isNaN(packed).any().item(Bool.self), "no NaN")
        let spread = packed.variance().item(Float.self)
        print("VALIDATION RELEASE flux3-klein 4-bit 256px: pixel variance \(spread), "
              + "mean absolute difference from the unpacked image \(abs(packed - held).mean().item(Float.self))")
        XCTAssertGreaterThan(spread, 1e-3, "a picture, not a flat field")
    }

    /// The distilled release end to end through its public factory, staged: a 256-pixel image in its 16 steps.
    func testTheDistilledReleaseDrawsAnImage() throws {
        try requireMLXRuntime()
        let flux = try NFKMLXFlux3.flux3(directoryURL: try release("IK_VAL_FLUX3_KLEIN_ROOT"))
        XCTAssertTrue(flux.isFlowMap)
        XCTAssertEqual(flux.steps, 16)
        let image = try flux.image(forPrompt: "a red fox in the snow", negativePrompt: nil, width: 256, height: 256,
                                   seed: 0, references: [], referenceImages: [], boxes: [])
        eval(image)
        XCTAssertEqual(image.shape, [1, 256, 256, 3])
        let values = image.asType(.float32)
        XCTAssertFalse(isNaN(values).any().item(Bool.self), "no NaN")
        let spread = values.variance().item(Float.self)
        print("VALIDATION RELEASE flux3-klein 256px: pixel variance \(spread)")
        XCTAssertGreaterThan(spread, 1e-3, "a picture, not a flat field")
    }

    /// The release's prompt upsampler captions a text-to-image request and stops on the release's own end of turn.
    func testThePromptUpsamplerCaptionsARequest() throws {
        try requireMLXRuntime()
        let directory = try release("IK_VAL_FLUX3_KLEIN_PUP")
        let upsampler = try NFKMLXFlux3PromptUpsampling(directoryURL: directory)
        defer { upsampler.releaseResources() }
        let caption = try upsampler.upsampledPrompt(task: "t2i", text: "a red fox in the snow", references: [])
        print("VALIDATION RELEASE flux3-pup caption (\(caption.count) characters): \(caption.prefix(400))")
        XCTAssertFalse(caption.isEmpty)
        XCTAssertFalse(caption.contains("<|im_end|>") || caption.contains("<|endoftext|>"), "the stop is not emitted")
        XCTAssertFalse(caption.contains("<think>"), "thinking is off")
    }

    private func picture(_ array: MLXArray) throws -> CGImage {
        let (height, width, channels) = (array.dim(0), array.dim(1), array.dim(2))
        let values = array.asType(.float32).asArray(Float.self).map { UInt8($0) }
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for pixel in 0 ..< width * height {
            for channel in 0 ..< channels { rgba[pixel * 4 + channel] = values[pixel * channels + channel] }
        }
        return try NFKMLXImageBridge.cgImage(rgba: rgba, width: width, height: height, options: NFKMLXImageOptions())
    }

    private func rgb(_ image: CGImage) -> MLXArray {
        let read = NFKMLXImageBridge.rgbaBytes(from: image, colorSpace: CGColorSpaceCreateDeviceRGB())
        return MLXArray(read.bytes.map(Float.init)).reshaped([read.height, read.width, 4])[0..., 0..., 0 ..< 3]
    }

    /// An edit through the release's prompt upsampler against diffusers' `prepare_reference` and
    /// `upsample_prompt` at bfloat16: the reference's preparation, the prompt's ids, the vision tower, the 3-D
    /// rotary positions, and the logits of the first greedy tokens, each step fed the reference's token.
    func testThePromptUpsamplerReadsAnEditAsTheReferenceDoes() throws {
        try requireMLXRuntime()
        let arrays = try record("IK_PARITY_FLUX3_PUP_I2I", "flux3_pup_i2i --checkpoint <pup dir>")
        let directory = try release("IK_VAL_FLUX3_KLEIN_PUP")
        func input(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], "the record has no \(key)") }

        let source = try input("source")
        let resized = rgb(try NFKMLXFlux3PromptUpsampling.resizedReference(
            rgba: source.asType(.float32).asArray(Float.self).map { UInt8($0) }, width: source.dim(1),
            height: source.dim(0), referenceCount: 1))
        let resizeWorst = abs(resized - (try input("resized"))).max().item(Float.self)
        let reference = try picture(try input("resized"))
        let jpeg = abs(rgb(try NFKMLXFlux3PromptUpsampling.jpegRoundTrip(reference, quality: 0.92)) - (try input("prepared")))
        print("VALIDATION|SEAM flux3-pup preparation: resize worst \(resizeWorst), ImageIO JPEG against PIL's worst "
              + "\(jpeg.max().item(Float.self)) mean \(jpeg.mean().item(Float.self))")
        XCTAssertLessThanOrEqual(resizeWorst, 1, "the composite and Lanczos resize are PIL's within a level")

        let upsampler = try NFKMLXFlux3PromptUpsampling(directoryURL: directory)
        let system = try XCTUnwrap(upsampler.systemPrompts["i2i"])
        // The 9B decoder holds at most 12 GiB and streams its other layers, so the test runs beside a gate's
        // other processes on a 32 GB machine; a streamed pass computes the held one's values.
        let budget = NFKMLXResidencyBudget.current()
        let overhead = max(0, budget - NFKMLXResidencyBudget.reserve(forBudget: budget) - (12 << 30))
        let editor = try NFKMLXResidencyBudget.holdingLoadOverhead(overhead) {
            try NFKMLXFlux3EditUpsampler(directoryURL: directory, residency: .automatic)
        }
        let user = NFKMLXFlux3PromptUpsampling.editScaffold(task: "i2i", request: "make the sky a deep orange sunset")
        let (ids, images) = try editor.prompt(system: system, user: user, images: [try picture(try input("prepared"))])
        XCTAssertEqual(ids, try input("input_ids").asArray(Int32.self).map(Int.init), "the prompt's ids")
        let grid = try input("grid").asArray(Int32.self).map(Int.init)
        XCTAssertEqual([images[0].grid.t, images[0].grid.h, images[0].grid.w], grid)
        let pixels = try input("pixel_values")
        print("VALIDATION|SEAM flux3-pup patches worst \(abs(images[0].pixelValues - pixels).max().item(Float.self))")

        let (vision, _) = editor.tower(pixels, grid: images[0].grid)
        let visionCosine = cosine(vision, try input("vision"))
        let towerFloor = cosine(try input("vision"), try input("vision_f32"))
        print("VALIDATION|SEAM flux3-pup tower cosine against bf16 \(visionCosine), against f32 "
              + "\(cosine(vision, try input("vision_f32"))), the reference's own bf16 against its f32 \(towerFloor)")

        let positions = NFKMLXQwen3VL.ropePositionIds(inputIds: ids, imageTokenId: editor.imageTokenId,
                                                      spatialMergeSize: editor.processor.mergeSize) { _ in images[0].grid }
        XCTAssertEqual(positions.flatMap { $0 }, try input("positions").asArray(Int32.self).map(Int.init))
        let fed = editor.input(ids: ids, images: [(pixelValues: pixels, grid: images[0].grid)])
        XCTAssertEqual(fed.delta, try input("rope_delta").item(Int.self))

        let expected = try input("output")
        let continuation = try input("continuation").asArray(Int32.self).map(Int.init)
        let cache = NFKMLXHybridCache(configuration: editor.net.configuration)
        var logits = editor.net.prefill(embeddings: fed.embeddings, rope: fed.rope, cache: cache)
        cache.ropeDelta = fed.delta
        var worstCosine = 1.0, agreed = 0
        for (step, token) in continuation.enumerated() {
            let c = cosine(logits, expected[step])
            worstCosine = min(worstCosine, c)
            if argMax(logits, axis: -1).item(Int.self) == token && agreed == step { agreed += 1 }
            logits = editor.net.lastLogits(MLXArray([Int32(token)]).reshaped([1, 1]), cache: cache)[0]
        }
        try editor.net.verifyStream()
        print("VALIDATION|SEAM flux3-pup logits worst cosine over \(continuation.count) steps \(worstCosine), "
              + "greedy agrees for \(agreed) tokens")
        let spreadBar = try towerSpreadBar()
        XCTAssertGreaterThanOrEqual(cosine(vision, try input("vision_f32")), spreadBar,
                                    "the bf16 tower inside the reference's own spread against its float32")
        XCTAssertGreaterThan(worstCosine, 0.9996)
        XCTAssertEqual(agreed, continuation.count, "the greedy tokens are the reference's")
    }

    /// The release's vision tower at bfloat16 against transformers' own, block by block: each block's output after
    /// the whole tower's run, and each block fed the reference's input to it, beside the reference's own bfloat16
    /// against its float32 at that block.
    func testThePromptUpsamplersTowerFollowsTheReferenceBlockByBlock() throws {
        try requireMLXRuntime()
        let blocks = try record("IK_PARITY_FLUX3_PUP_TOWER", "flux3_pup_tower --checkpoint <pup dir>")
        let edit = try record("IK_PARITY_FLUX3_PUP_I2I", "flux3_pup_i2i --checkpoint <pup dir>")
        let directory = try release("IK_VAL_FLUX3_KLEIN_PUP")
        func input(_ arrays: [String: MLXArray], _ key: String) throws -> MLXArray {
            try XCTUnwrap(arrays[key], "the record has no \(key)")
        }
        let configuration = try NFKMLXQwen3VLVisionConfiguration.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        let tower = NFKMLXQwen3VLVisionNet(configuration)
        try NFKMLXQwen3VL.loadVisionWeights(into: tower, directoryURL: directory, dtype: .bfloat16)
        let gridValues = try input(edit, "grid").asArray(Int32.self).map(Int.init)
        let grid = (t: gridValues[0], h: gridValues[1], w: gridValues[2])
        let pixels = try input(edit, "pixel_values").asType(.bfloat16)
        do {
            let wideTower = NFKMLXQwen3VLVisionNet(configuration)
            try NFKMLXQwen3VL.loadVisionWeights(into: wideTower, directoryURL: directory, dtype: .float32)
            let wide = cosine(wideTower(try input(edit, "pixel_values"), grid: grid).output, try input(edit, "vision_f32"))
            print("VALIDATION|SEAM flux3-pup-tower float32 tower against f32 \(wide)")
            XCTAssertGreaterThan(wide, 0.99999, "at float32 the tower is the reference's")
        }
        NFKMLXGPU.clearCache()

        let patches = tower.patchEmbed(pixels)
        print("VALIDATION|SEAM flux3-pup-tower patches \(cosine(patches, try input(blocks, "patches"))) "
              + "(the reference's floor \(cosine(try input(blocks, "patches"), try input(blocks, "patches_f32"))))")
        // The worst token's cosine and its index: the merger normalizes each token, so a few tokens' error
        // reaches its output undiluted by the rest.
        func worstToken(_ a: MLXArray, _ b: MLXArray) -> (Double, Int) {
            let a = a.asType(.float32).reshaped([-1, a.dim(-1)]), b = b.asType(.float32).reshaped([-1, a.dim(-1)])
            let rows = (a * b).sum(axis: -1) / (sqrt((a * a).sum(axis: -1)) * sqrt((b * b).sum(axis: -1)))
            let index = argMin(rows).item(Int.self)
            return (Double(rows[index].item(Float.self)), index)
        }
        var hidden = patches + tower.interpolatedPositionEmbedding(grid: grid)
        let (cos, sin) = tower.rotaryEmbedding(grid: grid)
        var worstRatio = 0.0
        var accumulatedOutputs = [MLXArray](), isolatedOutputs = [MLXArray?]()
        for (index, block) in tower.blocks.enumerated() {
            let expected = try input(blocks, "block.\(index)")
            let floor = cosine(expected, try input(blocks, "block_f32.\(index)"))
            hidden = block(hidden, cos: cos, sin: sin)
            let accumulated = cosine(hidden, expected)
            let previous = index == 0 ? nil : try input(blocks, "block.\(index - 1)").asType(.bfloat16)
            let isolatedOutput = previous.map { block($0, cos: cos, sin: sin) }
            let isolated = isolatedOutput.map { cosine($0, expected) }
            accumulatedOutputs.append(hidden)
            isolatedOutputs.append(isolatedOutput)
            worstRatio = max(worstRatio, (1 - accumulated) / max(1 - floor, 1e-12))
            let token = worstToken(hidden, expected)
            let tokenFloor = worstToken(expected, try input(blocks, "block_f32.\(index)"))
            print("VALIDATION|SEAM flux3-pup-tower block \(index): accumulated \(accumulated), isolated "
                  + "\(isolated.map { "\($0)" } ?? "-"), the reference's floor \(floor); worst token \(token.0) at "
                  + "\(token.1), the reference's worst token \(tokenFloor.0) at \(tokenFloor.1)")
        }
        // The worst token's residual block by block in absolute terms: its largest channel difference against the
        // reference, accumulated and with the block fed the reference's input, the channel, and the reference's
        // value there, beside the reference's own difference from float32.
        let traced = worstToken(hidden, try input(blocks, "block.\(tower.blocks.count - 1)")).1
        for index in tower.blocks.indices {
            let expected = try input(blocks, "block.\(index)").reshaped([-1, hidden.dim(-1)])[traced]
            let wide = try input(blocks, "block_f32.\(index)").reshaped([-1, hidden.dim(-1)])[traced]
            func largest(_ ours: MLXArray?) -> String {
                guard let ours else { return "-" }
                let difference = abs(ours.reshaped([-1, hidden.dim(-1)])[traced].asType(.float32) - expected)
                let channel = argMax(difference).item(Int.self)
                return "\(difference[channel].item(Float.self)) at channel \(channel) (reference \(expected[channel].item(Float.self)))"
            }
            let own = abs(expected - wide)
            let ownChannel = argMax(own).item(Int.self)
            print("VALIDATION|SEAM flux3-pup-tower token \(traced) block \(index): accumulated \(largest(accumulatedOutputs[index])); "
                  + "isolated \(largest(isolatedOutputs[index])); the reference's own against f32 \(own[ownChannel].item(Float.self)) "
                  + "at channel \(ownChannel) (f32 \(wide[ownChannel].item(Float.self))); row max \(abs(expected).max().item(Float.self))")
        }
        // How far the last block and the merger carry a bfloat16 input as faithful as the reference's own: the
        // reference's float32 block-25 output with Gaussian noise of the size of the reference's own bfloat16 drift,
        // rounded to bfloat16, over 16 draws, and the float32 output rounded alone; each merged against the float32
        // truth, with the traced token's largest channel.
        do {
            let wideEntering = try input(blocks, "block_f32.\(tower.blocks.count - 2)")
            let drift = try input(blocks, "block.\(tower.blocks.count - 2)") - wideEntering
            let spread = sqrt((drift * drift).mean()).item(Float.self)
            let truth = try input(blocks, "merged_f32")
            let lastExpected = try input(blocks, "block_f32.\(tower.blocks.count - 1)").reshaped([-1, hidden.dim(-1)])[traced]
            let channel = argMax(abs(lastExpected)).item(Int.self)
            func carried(_ entering: MLXArray) -> (Double, Float) {
                let out = tower.blocks[tower.blocks.count - 1](entering, cos: cos, sin: sin)
                let value = out.reshaped([-1, hidden.dim(-1)])[traced, channel].asType(.float32).item(Float.self)
                return (cosine(tower.merger(out), truth), value)
            }
            let rounded = carried(wideEntering.asType(.bfloat16))
            var draws = [(Double, Float)]()
            for seed in 0 ..< 16 {
                let noise = MLXRandom.normal(wideEntering.shape, key: MLXRandom.key(UInt64(100 + seed))) * spread
                draws.append(carried((wideEntering + noise).asType(.bfloat16)))
            }
            let sims = draws.map(\.0).sorted()
            print("VALIDATION|SEAM flux3-pup-tower faithful inputs (drift rms \(spread)): merged against the f32 truth "
                  + "min \(sims.first!), median \(sims[sims.count / 2]), max \(sims.last!); token \(traced) channel "
                  + "\(channel) (f32 \(lastExpected[channel].item(Float.self))) values \(draws.map(\.1)); the f32 input "
                  + "rounded: merged \(rounded.0), channel \(rounded.1)")
        }
        // Where the error the last block amplifies enters: the reference's bfloat16 state after block k handed to our
        // blocks k+1 through the last and the merger, for every k (k = -1 starts from our own embedding), each merged
        // against the float32 truth with the traced token's largest channel.
        do {
            let truth = try input(blocks, "merged_f32")
            let channel = argMax(abs(try input(blocks, "block_f32.\(tower.blocks.count - 1)")
                .reshaped([-1, hidden.dim(-1)])[traced])).item(Int.self)
            var entering = patches + tower.interpolatedPositionEmbedding(grid: grid)
            let referenceEntry = try input(blocks, "entry")
            let entryDifference = abs(entering.asType(.float32) - referenceEntry)
            let firstIsolated = tower.blocks[0](referenceEntry.asType(.bfloat16), cos: cos, sin: sin)
            var fromEntry = referenceEntry.asType(.bfloat16)
            for block in tower.blocks { fromEntry = block(fromEntry, cos: cos, sin: sin) }
            print("VALIDATION|SEAM flux3-pup-tower entry: ours against the reference worst "
                  + "\(entryDifference.max().item(Float.self)), \((entryDifference .> 0).sum().item(Int.self)) of "
                  + "\(entryDifference.size) differ; the reference's entry against its f32 "
                  + "\(cosine(referenceEntry, try input(blocks, "entry_f32"))); block 0 on the reference's entry "
                  + "\(cosine(firstIsolated, try input(blocks, "block.0"))), worst "
                  + "\(abs(firstIsolated.asType(.float32) - (try input(blocks, "block.0"))).max().item(Float.self)); "
                  + "from the reference's entry, merged against the f32 truth \(cosine(tower.merger(fromEntry), truth))")
            // The same chain from inputs as faithful as the reference's own at the entry and at early depths: the
            // reference's float32 state there with Gaussian noise of the size of its own bfloat16 drift, rounded to
            // bfloat16, over 16 draws.
            for start in [-1, 0, 1, 2, 5] {
                let key = start < 0 ? "entry" : "block.\(start)"
                let wideState = start < 0 ? try input(blocks, "entry_f32") : try input(blocks, "block_f32.\(start)")
                let drift = try input(blocks, key) - wideState
                let spread = sqrt((drift * drift).mean()).item(Float.self)
                var draws = [Double](), values = [Float]()
                for seed in 0 ..< 16 {
                    let noise = MLXRandom.normal(wideState.shape, key: MLXRandom.key(UInt64(500 + seed))) * spread
                    var state = (wideState + noise).asType(.bfloat16)
                    for block in tower.blocks[(start + 1)...] { state = block(state, cos: cos, sin: sin) }
                    values.append(state.reshaped([-1, hidden.dim(-1)])[traced, channel].asType(.float32).item(Float.self))
                    draws.append(cosine(tower.merger(state), truth))
                }
                let sorted = draws.sorted()
                print("VALIDATION|SEAM flux3-pup-tower faithful from \(start < 0 ? "entry" : "block \(start)") (drift rms "
                      + "\(spread)): merged against the f32 truth min \(sorted.first!), median \(sorted[8]), max "
                      + "\(sorted.last!); token \(traced) channel \(channel) values \(values)")
            }
            var figures = [String]()
            for start in -1 ..< tower.blocks.count - 1 {
                if start >= 0 { entering = try input(blocks, "block.\(start)").asType(.bfloat16) }
                var state = entering
                for block in tower.blocks[(start + 1)...] { state = block(state, cos: cos, sin: sin) }
                let value = state.reshaped([-1, hidden.dim(-1)])[traced, channel].asType(.float32).item(Float.self)
                eval(state)
                figures.append("from \(start): \(cosine(tower.merger(state), truth)) (\(value))")
            }
            print("VALIDATION|SEAM flux3-pup-tower handoff, merged against the f32 truth (token \(traced) channel "
                  + "\(channel)): " + figures.joined(separator: "; "))
        }
        // The last block by step, each step fed the reference's own input, at its worst token and at the token
        // the accumulated run puts furthest from the reference.
        let lastIndex = tower.blocks.count - 1
        let lastBlock = tower.blocks[lastIndex]
        let enteringLast = try input(blocks, "block.\(lastIndex - 1)").asType(.bfloat16)
        let token = worstToken(hidden, try input(blocks, "block.\(lastIndex)")).1
        func reference(_ key: String) throws -> MLXArray { try input(blocks, key).asType(.bfloat16) }
        let midway = enteringLast + (try reference("last_attn"))
        let lastSteps: [(String, MLXArray, String)] = [
            ("norm1", lastBlock.norm1(enteringLast), "last_norm1"),
            ("attn", lastBlock.attention(try reference("last_norm1"), cos: cos, sin: sin), "last_attn"),
            ("norm2", lastBlock.norm2(midway), "last_norm2"),
            ("fc1", lastBlock.mlp.fc1(try reference("last_norm2")), "last_fc1"),
            ("mlp", lastBlock.mlp(try reference("last_norm2")), "last_mlp"),
            ("block", midway + (try reference("last_mlp")), "block.\(lastIndex)"),
        ]
        func row(_ x: MLXArray, _ index: Int) -> MLXArray { x.reshaped([-1, x.dim(-1)])[index].asType(.float32) }
        func norm(_ x: MLXArray) -> Double { Double(sqrt((x * x).sum()).item(Float.self)) }
        for (name, ours, key) in lastSteps {
            let expected = try input(blocks, key)
            let wideKey = key.hasPrefix("block.") ? "block_f32.\(lastIndex)" : key + "_f32"
            let wide = try input(blocks, wideKey)
            let worst = worstToken(ours, expected)
            let rowNorms = sqrt((expected.reshaped([-1, expected.dim(-1)]) ** 2).sum(axis: -1))
            let median = Double(sorted(rowNorms)[rowNorms.dim(0) / 2].item(Float.self))
            print("VALIDATION|SEAM flux3-pup-tower last block \(name) isolated \(cosine(ours, expected)); worst token "
                  + "\(worst.0) at \(worst.1); token \(token): ours \(cosine(row(ours, token), row(expected, token))) "
                  + "against the reference, \(cosine(row(ours, token), row(wide, token))) against its f32, the reference's "
                  + "own \(cosine(row(expected, token), row(wide, token))), norm \(norm(row(expected, token))) against the "
                  + "median \(median)")
        }
        let merged = tower.merger(hidden)
        let last = try input(blocks, "block.\(tower.blocks.count - 1)").asType(.bfloat16)
        let norm = try input(blocks, "merger_norm").asType(.bfloat16)
        let fc1 = try input(blocks, "merger_fc1").asType(.bfloat16)
        let act = try input(blocks, "merger_act").asType(.bfloat16)
        let mergedSize = tower.configuration.mergedSize
        let steps: [(String, MLXArray, String)] = [
            ("norm", tower.merger.norm(last), "merger_norm"),
            ("fc1", tower.merger.fc1(norm.reshaped([-1, mergedSize])), "merger_fc1"),
            ("gelu", NFKReferenceRounding.gelu(fc1), "merger_act"),
            ("fc2", tower.merger.fc2(act), "output"),
            ("merger", tower.merger(last), "output"),
        ]
        for (name, ours, key) in steps {
            let expected = try input(blocks, key)
            let wideKey = key == "output" ? "merged_f32" : key + "_f32"
            print("VALIDATION|SEAM flux3-pup-tower merger \(name) isolated \(cosine(ours, expected)), worst "
                  + "\(abs(ours.asType(.float32) - expected.reshaped(ours.shape)).max().item(Float.self)), the reference's floor "
                  + "\(cosine(expected, try input(blocks, wideKey)))")
        }
        let floor = cosine(try input(blocks, "output"), try input(blocks, "merged_f32"))
        let similarity = cosine(merged, try input(blocks, "output"))
        print("VALIDATION|SEAM flux3-pup-tower merged against the f32 truth: ours \(cosine(merged, try input(blocks, "merged_f32"))), "
              + "the reference's bf16 \(cosine(try input(blocks, "output"), try input(blocks, "merged_f32")))")
        let mergedToken = worstToken(merged, try input(blocks, "output"))
        let mergedTokenFloor = worstToken(try input(blocks, "output"), try input(blocks, "merged_f32"))
        let normed = tower.merger.norm(hidden)
        print("VALIDATION|SEAM flux3-pup-tower merged worst token \(mergedToken.0) at \(mergedToken.1), the reference's "
              + "\(mergedTokenFloor.0) at \(mergedTokenFloor.1); our block-26 output through the merger's norm "
              + "\(cosine(normed, try input(blocks, "merger_norm"))), worst token \(worstToken(normed, try input(blocks, "merger_norm")).0)")
        let againstTruth = cosine(merged, try input(blocks, "merged_f32"))
        let spreadBar = try towerSpreadBar()
        print("VALIDATION|SEAM flux3-pup-tower merged \(similarity), the reference's floor \(floor), worst block "
              + "ratio \(worstRatio); against the f32 truth \(againstTruth), the reference's own spread's least \(spreadBar)")
        XCTAssertGreaterThanOrEqual(againstTruth, spreadBar,
                                    "the bf16 tower inside the reference's own spread against its float32")
    }

    /// The least of the reference's own merged-against-float32 cosines over its 16 faithful entries
    /// (`faithful_entry_merged`), truncated to five places. The tower's bfloat16 chain amplifies an input
    /// difference of one rounding into a spread of 0.992 to 0.9993, so the reference's single unperturbed run is
    /// one draw from that spread and a port is held to the spread.
    private func towerSpreadBar() throws -> Double {
        let blocks = try record("IK_PARITY_FLUX3_PUP_TOWER", "flux3_pup_tower --checkpoint <pup dir>")
        let draws = try XCTUnwrap(blocks["faithful_entry_merged"], "the record has no faithful_entry_merged")
            .asType(.float32).asArray(Float.self).map(Double.init)
        XCTAssertEqual(draws.count, 16, "the reference's spread has its 16 draws")
        return (try XCTUnwrap(draws.min()) * 1e5).rounded(.down) / 1e5
    }

    /// The release's prompt upsampler captions an edit end to end, from a picture the caller hands it.
    func testThePromptUpsamplerCaptionsAnEdit() throws {
        try requireMLXRuntime()
        let arrays = try record("IK_PARITY_FLUX3_PUP_I2I", "flux3_pup_i2i --checkpoint <pup dir>")
        let directory = try release("IK_VAL_FLUX3_KLEIN_PUP")
        let upsampler = try NFKMLXFlux3PromptUpsampling(directoryURL: directory)
        defer { upsampler.releaseResources() }
        let source = try picture(try XCTUnwrap(arrays["source"]))
        let caption = try upsampler.upsampledPrompt(task: "i2i", text: "make the sky a deep orange sunset",
                                                    references: [source])
        print("VALIDATION RELEASE flux3-pup edit caption (\(caption.count) characters): \(caption.prefix(400))")
        XCTAssertFalse(caption.isEmpty)
        XCTAssertFalse(caption.contains("<|im_end|>") || caption.contains("<think>"))
    }
}
