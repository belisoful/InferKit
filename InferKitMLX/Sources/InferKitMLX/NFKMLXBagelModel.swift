//
//  NFKMLXBagelModel.swift
//  InferKitMLX
//
//  The BAGEL model over a release directory: the network, the FLUX.1 autoencoder, the tokenizer, and the
//  reference inferencer's three tasks (answer about an image, generate an image, edit an image).
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXRandom

/// BAGEL loaded from a release directory.
///
/// @discussion The directory holds `ema.safetensors` (the network, bfloat16), `ae.safetensors` (FLUX.1's
/// autoencoder in Black Forest Labs' layout), `config.json` (or `llm_config.json` and `vit_config.json`),
/// and the Qwen2 tokenizer files. An understanding-only load leaves out the decoder's generation weights
/// and the autoencoder.
///
/// - Since: InferKit 0.4.0
public final class NFKMLXBagel: NSObject, @unchecked Sendable {
    public let net: NFKMLXBagelNet
    let autoencoder: NFKMLXSDAutoencoder?
    let tokenizer: NFKTokenizer
    let markers: Markers

    /// The four special tokens the reference reads by name.
    struct Markers {
        let messageStart: Int32
        let messageEnd: Int32
        let imageStart: Int32
        let imageEnd: Int32
    }

    /// The autoencoder's input resize: longest side at most 1024, shortest at least 512, multiples of 16.
    static let autoencoderResize = Resize(maximum: 1024, minimum: 512, stride: 16)
    /// SigLIP's input resize: longest side at most 980, shortest at least 224, multiples of 14.
    static let visionResize = Resize(maximum: 980, minimum: 224, stride: 14)

    init(net: NFKMLXBagelNet, autoencoder: NFKMLXSDAutoencoder?, tokenizer: NFKTokenizer, markers: Markers) {
        self.net = net
        self.autoencoder = autoencoder
        self.tokenizer = tokenizer
        self.markers = markers
        super.init()
    }

    /// Loads a release directory. `includesGeneration` false loads the understanding half only.
    ///
    /// @discussion `residency` places the decoder as the shared layer-stream planner
    /// says: `.automatic` holds it whole where it fits the machine and streams its last layers from
    /// `ema.safetensors` where it does not, and `.streamed` always plans a stream. A streamed layer holds
    /// both weight sets, since a generation chunk's markers take the base set. `budget` is the planned share
    /// of the machine's working set where nil.
    ///
    /// `quantization` packs the decoder's linear layers, both weight sets and the head, to `bits` at
    /// `groupSize` as they are read (`NFKMLXReadQuantization`), so the release's own precision is never held
    /// whole; the SigLIP tower, the connector, and the latent projections stay at `precision`. A quantized
    /// load holds every layer, so `.streamed` refuses it, and it reads at the release's precision or float32.
    public static func load(directoryURL: URL, includesGeneration: Bool = true,
                            precision: NFKMLXWeightPrecision = .checkpoint,
                            residency: NFKMLXResidency = .automatic, budget: Int? = nil,
                            quantization: (bits: Int, groupSize: Int)? = nil) throws -> NFKMLXBagel {
        var configuration = try NFKMLXBagelConfiguration.configuration(directoryURL: directoryURL)
        configuration.includesGeneration = includesGeneration
        let weightsURL = directoryURL.appendingPathComponent("ema.safetensors")
        guard FileManager.default.fileExists(atPath: weightsURL.path) else {
            throw NFKMLXBagelError.missingWeights(directoryURL.path)
        }
        if includesGeneration, let table = try NFKMLXSafetensors.entries(inFile: weightsURL)["latent_pos_embed.pos_embed"],
           let rows = table.shape.first {
            configuration.latentPatchesPerSide = Int(Double(rows).squareRoot().rounded())
        }
        if quantization != nil, residency == .streamed {
            throw NFKMLXError.unsupportedConfiguration(
                "a streamed decoder does not quantize at load; load it with a residency that holds every layer")
        }
        let streamed = quantization != nil ? [] : try streamedLayers(
            directoryURL: directoryURL, includesGeneration: includesGeneration, precision: precision,
            residency: residency, budget: budget ?? NFKMLXResidencyBudget.current())
        let net = try network(configuration, weightsURL: weightsURL, precision: precision, streamed: streamed,
                              quantization: quantization)

        var autoencoder: NFKMLXSDAutoencoder?
        if includesGeneration {
            let model = NFKMLXSDAutoencoder(configuration: .flux)
            try loadAutoencoder(into: model, from: directoryURL.appendingPathComponent("ae.safetensors"))
            autoencoder = model
        }
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: directoryURL) else {
            throw NFKMLXError.weightsMismatch("the BAGEL release carries no tokenizer files")
        }
        let ids = try specialTokenIds(directoryURL: directoryURL)
        func id(_ token: String) throws -> Int32 {
            guard let value = ids[token] else {
                throw NFKMLXError.weightsMismatch("the BAGEL tokenizer has no \(token)")
            }
            return value
        }
        let markers = Markers(messageStart: try id("<|im_start|>"), messageEnd: try id("<|im_end|>"),
                              imageStart: try id("<|vision_start|>"), imageEnd: try id("<|vision_end|>"))
        return NFKMLXBagel(net: net, autoencoder: autoencoder, tokenizer: tokenizer, markers: markers)
    }

    /// The added tokens of `tokenizer.json`, by content.
    static func specialTokenIds(directoryURL: URL) throws -> [String: Int32] {
        let data = try Data(contentsOf: directoryURL.appendingPathComponent("tokenizer.json"))
        let json = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        var ids = [String: Int32]()
        for entry in (json?["added_tokens"] as? [[String: Any]]) ?? [] {
            if let content = entry["content"] as? String, let id = (entry["id"] as? NSNumber)?.int32Value {
                ids[content] = id
            }
        }
        return ids
    }

    // MARK: Residency

    /// The checkpoint prefix of the decoder's repeated layers.
    static let decoderLayersPrefix = "language_model.model.layers."

    /// A checkpoint key's decoder layer and its name inside the layer, or nil outside the layers.
    static func decoderLayer(of key: String) -> (layer: Int, name: String)? {
        guard key.hasPrefix("language_model.model.") else { return nil }
        return NFKMLXLayerStream.layer(ofDecoderName: String(key.dropFirst("language_model.model.".count)))
    }

    /// The weights a load holds, read from the shard headers: every tensor of `ema.safetensors` the load
    /// takes, the decoder layers counted per layer, and `ae.safetensors` where it takes the generation half.
    static func footprint(directoryURL: URL, includesGeneration: Bool,
                          precision: NFKMLXWeightPrecision) throws -> NFKMLXStageFootprint {
        let network = try NFKMLXLayerStream.footprint(
            directory: directoryURL.appendingPathComponent("ema.safetensors"), precision: precision,
            includes: { includesGeneration || !NFKMLXBagelNet.isGenerationKey($0) },
            layerOf: { decoderLayer(of: $0)?.layer })
        guard includesGeneration else { return network }
        let autoencoder = try NFKMLXSafetensors.entries(inFile: directoryURL.appendingPathComponent("ae.safetensors"))
            .values.reduce(0) { $0 + $1.byteCount }
        return NFKMLXStageFootprint(bytes: network.bytes + autoencoder, layerBytes: network.layerBytes)
    }

    /// The network of `configuration` from `weightsURL`, its `streamed` decoder layers left in the file and
    /// read in their turn on every pass. The streamed layers are vacated before anything evaluates the
    /// network, so the random weights they were built with are never materialized.
    static func network(_ configuration: NFKMLXBagelConfiguration, weightsURL: URL, precision: NFKMLXWeightPrecision,
                        streamed: Set<Int>, quantization: (bits: Int, groupSize: Int)? = nil) throws -> NFKMLXBagelNet {
        let includesGeneration = configuration.includesGeneration
        let wanted: (String) -> Bool = { includesGeneration || !NFKMLXBagelNet.isGenerationKey($0) }
        let net = NFKMLXBagelNet(configuration)
        if let quantization {
            try readPacked(into: net, weightsURL: weightsURL, precision: precision, quantization: quantization,
                           wanted: wanted)
            return net
        }
        var placeholders = [(String, MLXArray)]()
        if let vacated = try NFKMLXLayerStream.vacating(streamed, of: net.languageModel.model.layers,
                                                        prefix: decoderLayersPrefix, directory: weightsURL,
                                                        precision: precision,
                                                        layerOf: { wanted($0) ? decoderLayer(of: $0) : nil }) {
            net.layerStream = vacated.stream
            placeholders = vacated.placeholders
        }
        let held: (String) -> Bool = { key in
            wanted(key) && decoderLayer(of: key).map { !streamed.contains($0.layer) } ?? true
        }
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: weightsURL, reading: held)
        var released = [String: MLXArray]()
        for (key, value) in NFKMLXWeights.converted(checkpoint.arrays.filter { held($0.key) }.map { ($0.key, $0.value) },
                                                    to: precision) {
            released[key] = value
        }
        try NFKMLXWeights.apply(Array(NFKMLXBagelNet.sanitized(released, includesGeneration: includesGeneration))
                                    + placeholders, to: net)
        net.layerStream?.prime()
        return net
    }

    /// Reads every tensor `wanted` names into `net`, in evaluated groups, with the language model's
    /// eligible linear layers packed as they are read.
    private static func readPacked(into net: NFKMLXBagelNet, weightsURL: URL, precision: NFKMLXWeightPrecision,
                                   quantization: (bits: Int, groupSize: Int), wanted: @escaping (String) -> Bool) throws {
        guard precision == .checkpoint || precision == .float32 else {
            throw NFKMLXError.unsupportedConfiguration("a quantized load reads at the release's precision or float32")
        }
        let packing = try NFKMLXReadQuantization.prepare(net.languageModel, bits: quantization.bits,
                                                         groupSize: quantization.groupSize)
        let prefix = "language_model."
        let includesGeneration = net.configuration.includesGeneration
        let arrays = try NFKMLXReleaseWeights.materializedArrays(
            inDirectory: weightsURL, precision: precision, remap: { wanted($0) ? $0 : nil },
            transform: { name, value in
                NFKMLXBagelNet.sanitized([name: value], includesGeneration: includesGeneration).first.map { ($0.key, $0.value) }
            },
            expand: { name, value in
                packing.expand(name, value, moduleKey: { $0.hasPrefix(prefix) ? String($0.dropFirst(prefix.count)) : $0 })
            })
        try NFKMLXWeights.apply(arrays, to: net)
    }

    /// The decoder layers a load leaves in the release under `residency`; empty where it holds them all.
    static func streamedLayers(directoryURL: URL, includesGeneration: Bool, precision: NFKMLXWeightPrecision,
                               residency: NFKMLXResidency, budget: Int) throws -> Set<Int> {
        let measure = { try footprint(directoryURL: directoryURL, includesGeneration: includesGeneration,
                                      precision: precision) }
        return try NFKMLXLayerStream.plannedLayers(residency: residency, budget: budget, footprint: measure,
                                                   fitsWhole: {
            let bytes = try measure().bytes
            let workingSet = NFKMLXGPU.recommendedWorkingSetSize
            guard workingSet > 0, bytes > workingSet else { return }
            throw NFKMLXError.unsupportedConfiguration(
                "BAGEL needs about \(NFKMLXResidencyBudget.gib(bytes)) resident, but the machine's working set is "
                + "\(NFKMLXResidencyBudget.gib(workingSet)); load it with .streamed residency"
                + (includesGeneration ? " or without the generation half" : ""))
        })
    }

    /// The decoder layers read from the release on every pass; 0 where every layer is held. Introduced
    /// in InferKit 0.4.0.
    @objc public var streamedLayerCount: Int { net.layerStream?.layers.count ?? 0 }

    /// The bytes one pass reads for its streamed layers; 0 where every layer is held. Introduced in
    /// InferKit 0.4.0.
    @objc public var streamedBytesPerPass: Int { net.layerStream?.bytesPerPass ?? 0 }

    // MARK: Autoencoder

    /// Black Forest Labs' autoencoder key, as the diffusers module tree names it.
    static func diffusersAutoencoderKey(_ key: String, upBlockCount: Int = 4) -> String {
        var parts = key.split(separator: ".").map(String.init)
        guard parts.count >= 2 else { return key }
        var result = [parts[0]]
        parts.removeFirst()
        switch parts[0] {
        case "down" where parts.count >= 3:
            result += ["down_blocks", parts[1]]
            if parts[2] == "block" {
                result += ["resnets"] + Array(parts[3...])
            } else {
                result += ["downsamplers", "0"] + Array(parts[3...])
            }
        case "up" where parts.count >= 3:
            let block = upBlockCount - 1 - (Int(parts[1]) ?? 0)
            result += ["up_blocks", String(block)]
            if parts[2] == "block" {
                result += ["resnets"] + Array(parts[3...])
            } else {
                result += ["upsamplers", "0"] + Array(parts[3...])
            }
        case "mid" where parts.count >= 2:
            result.append("mid_block")
            switch parts[1] {
            case "block_1": result += ["resnets", "0"] + Array(parts[2...])
            case "block_2": result += ["resnets", "1"] + Array(parts[2...])
            default:
                let names = ["norm": "group_norm", "q": "to_q", "k": "to_k", "v": "to_v", "proj_out": "to_out.0"]
                result += ["attentions", "0", names[parts[2]] ?? parts[2]] + Array(parts[3...])
            }
        case "norm_out":
            result += ["conv_norm_out"] + Array(parts[1...])
        default:
            result += parts
        }
        return result.joined(separator: ".").replacingOccurrences(of: ".nin_shortcut.", with: ".conv_shortcut.")
    }

    /// Loads `ae.safetensors` into `autoencoder`: keys renamed to the diffusers tree, convolutions channels
    /// last, and the attention's 1×1 convolutions flattened to linear maps.
    static func loadAutoencoder(into autoencoder: NFKMLXSDAutoencoder, from url: URL) throws {
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: url)
        let mapped = checkpoint.arrays.map { key, value -> (String, MLXArray) in
            let name = NFKMLXStableDiffusionModels.remapVAEKey(diffusersAutoencoderKey(key))
            guard value.ndim == 4 else { return (name, value) }
            if name.contains(".attentions.0.") {
                return (name, value.reshaped([value.dim(0), value.dim(1)]))
            }
            return (name, value.transposed(0, 2, 3, 1))
        }
        try NFKMLXWeights.apply(NFKMLXWeights.converted(mapped, to: .float32), to: autoencoder)
    }

    // MARK: Images

    /// The reference's `MaxLongEdgeMinShortEdgeResize`: scale down to fit the longest side, up to reach
    /// the shortest, cap the pixel count, round each side to the nearest stride multiple.
    struct Resize: Sendable {
        let maximum: Int
        let minimum: Int
        let stride: Int
        var maximumPixels = 14 * 14 * 9 * 1024

        /// Python's `round` (half to even) of `value`.
        static func pythonRound(_ value: Double) -> Int { Int(value.rounded(.toNearestOrEven)) }

        func apply(width: Int, height: Int, scale: Double) -> (width: Int, height: Int) {
            func divisible(_ value: Int) -> Int {
                max(stride, Self.pythonRound(Double(value) / Double(stride)) * stride)
            }
            return (divisible(Self.pythonRound(Double(width) * scale)),
                    divisible(Self.pythonRound(Double(height) * scale)))
        }

        func size(width: Int, height: Int) -> (width: Int, height: Int) {
            var scale = min(Double(maximum) / Double(max(width, height)), 1)
            scale = max(scale, Double(minimum) / Double(min(width, height)))
            var size = apply(width: width, height: height, scale: scale)
            if size.width * size.height > maximumPixels {
                size = apply(width: size.width, height: size.height,
                             scale: Double(maximumPixels) / Double(size.width * size.height))
            }
            if max(size.width, size.height) > maximum {
                size = apply(width: size.width, height: size.height,
                             scale: Double(maximum) / Double(max(size.width, size.height)))
            }
            return size
        }
    }

    /// The 8-bit RGB bytes of `image` composited on white where it has alpha, as `pil_img2rgb` reads it.
    static func rgbBytes(_ image: CGImage) -> (bytes: [UInt8], width: Int, height: Int) {
        let opaque = NFKMLXImageBridge.hasAlpha(image) ? NFKMLXImageBridge.compositedOnWhite(image) : image
        let source = NFKMLXImageBridge.rgbaBytes(from: opaque, colorSpace: CGColorSpaceCreateDeviceRGB())
        var rgb = [UInt8](repeating: 0, count: source.width * source.height * 3)
        for pixel in 0 ..< source.width * source.height {
            for channel in 0 ..< 3 { rgb[pixel * 3 + channel] = source.bytes[pixel * 4 + channel] }
        }
        return (rgb, source.width, source.height)
    }

    /// `bytes` resized by PIL's bicubic to `resize`'s size.
    static func resized(_ bytes: (bytes: [UInt8], width: Int, height: Int), _ resize: Resize)
        -> (bytes: [UInt8], width: Int, height: Int) {
        let size = resize.size(width: bytes.width, height: bytes.height)
        guard size.width != bytes.width || size.height != bytes.height else { return bytes }
        let resampled = NFKMLXPILResample.resampled(bytes.bytes, width: bytes.width, height: bytes.height,
                                                    toWidth: size.width, toHeight: size.height,
                                                    filter: .bicubic, precision: .pil)
        return (resampled, size.width, size.height)
    }

    /// `[height, width, 3]` pixels in `[-1, 1]`.
    static func normalized(_ bytes: (bytes: [UInt8], width: Int, height: Int)) -> MLXArray {
        let values = bytes.bytes.map { Float($0) / 255 * 2 - 1 }
        return MLXArray(values).reshaped([bytes.height, bytes.width, 3])
    }

    // MARK: Contexts

    /// `<|im_start|> text <|im_end|>`.
    func messageTokens(_ text: String) -> [Int32] {
        [markers.messageStart] + tokenizer.encode(text).map { Int32(truncating: $0) } + [markers.messageEnd]
    }

    /// Appends an image as the reference's `update_context_image` does: resized for the autoencoder, its
    /// latent (when `autoencoderLatent`), then its SigLIP tokens. Returns the autoencoder-sized side lengths.
    @discardableResult
    func append(image: CGImage, to context: inout NFKMLXBagelContext, autoencoderLatent: Bool,
                noiseKey: MLXArray? = nil) throws -> (width: Int, height: Int) {
        let source = Self.resized(Self.rgbBytes(image), Self.autoencoderResize)
        if autoencoderLatent {
            guard let autoencoder else { throw NFKMLXBagelError.missingGenerationWeights }
            let pixels = Self.normalized(source).expandedDimensions(axis: 0)
            let moments = autoencoder.encode(pixels)
            let draw = MLXRandom.normal(moments.mean.shape, key: noiseKey)
            let sampled = NFKMLXSDAutoencoder.latentSample(mean: moments.mean, logVariance: moments.logVariance,
                                                           noise: draw)
            let configuration = autoencoder.configuration
            let latent = ((sampled - configuration.shiftFactor) * configuration.scaleFactor).squeezed(axis: 0)
            let stride = net.configuration.latentStride
            let (rows, columns) = (source.height / stride, source.width / stride)
            let patch = net.configuration.latentPatchSize
            let cropped = latent[0 ..< rows * patch, 0 ..< columns * patch]
            try net.append(latentImage: NFKMLXBagelNet.patchify(cropped, patch: patch), rows: rows, columns: columns,
                           to: &context, start: markers.imageStart, end: markers.imageEnd)
        }
        let vision = Self.resized(source, Self.visionResize)
        try net.append(visionImage: Self.normalized(vision), to: &context, start: markers.imageStart,
                       end: markers.imageEnd)
        return (source.width, source.height)
    }

    // MARK: Tasks

    /// Answers `question` about `image` (or about nothing), as `interleave_inference` with
    /// `understanding_output` does: the image enters through SigLIP only, the question follows, and the
    /// answer decodes greedily where `temperature` is zero.
    public func answer(question: String, image: CGImage?, maxTokens: Int = 500, temperature: Float = 0,
                       onToken: ((String) -> Bool)? = nil) throws -> String {
        try answer(question: question, image: image, maxTokens: maxTokens, temperature: temperature,
                   repetitionPenalty: 1, onToken: onToken)
    }

    /// ``answer(question:image:maxTokens:temperature:onToken:)`` with a repetition penalty on the question's
    /// tokens and the answer's.
    func answer(question: String, image: CGImage?, maxTokens: Int, temperature: Float, repetitionPenalty: Float,
                onToken: ((String) -> Bool)?) throws -> String {
        var context = net.emptyContext()
        if let image {
            try append(image: image, to: &context, autoencoderLatent: false)
        }
        let questionTokens = messageTokens(question)
        net.append(tokens: questionTokens, to: &context)
        try net.verifyStream()
        let penalty = NFKMLXRepetitionPenalty(repetitionPenalty,
                                              prompt: questionTokens.map(Int.init))
        var produced = [Int32]()
        let tokens = net.generateText(from: context, startToken: markers.messageStart, endToken: markers.messageEnd,
                                      maxLength: maxTokens, temperature: temperature, penalty: penalty) { token in
            guard !self.net.streamFailed else { return false }
            produced.append(token)
            return onToken?(self.tokenizer.decode(produced.map { NSNumber(value: $0) })) ?? true
        }
        try net.verifyStream()
        return tokenizer.decode(tokens.map { NSNumber(value: $0) })
    }

    /// Generates an image from `prompt`, or edits `image` by it, as `interleave_inference` does. A generated
    /// image is `width × height` (multiples of 16); an edited one keeps the input's autoencoder size.
    /// Returns `[height, width, 3]` pixels in `[0, 1]`.
    public func image(prompt: String, editing image: CGImage?, width: Int = 1024, height: Int = 1024,
                      seed: UInt64 = 0, options: NFKMLXBagelImageOptions? = nil,
                      onStep: ((Int, Int) -> Bool)? = nil) throws -> MLXArray {
        guard let autoencoder else { throw NFKMLXBagelError.missingGenerationWeights }
        let key = MLXRandom.key(seed)
        let (latentKey, noiseKey) = MLXRandom.split(key: key)
        var context = net.emptyContext()
        var imageFree = net.emptyContext()
        var size = (width: width, height: height)
        if let image {
            size = try append(image: image, to: &context, autoencoderLatent: true, noiseKey: latentKey)
        }
        let stride = net.configuration.latentStride
        guard size.width > 0, size.height > 0, size.width % stride == 0, size.height % stride == 0 else {
            throw NFKMLXBagelError.invalidImageSize(width: size.width, height: size.height, stride: stride)
        }
        let textFree = context
        let message = messageTokens(prompt)
        net.append(tokens: message, to: &context)
        net.append(tokens: message, to: &imageFree)
        try net.verifyStream()

        let (rows, columns) = (size.height / stride, size.width / stride)
        let noise = MLXRandom.normal([rows * columns, net.configuration.latentTokenChannels], key: noiseKey)
        let settings = options ?? (image == nil ? NFKMLXBagelImageOptions() : .editing)
        let latent = try net.generateLatent(noise: noise, rows: rows, columns: columns, context: context,
                                            textFreeContext: textFree, imageFreeContext: imageFree,
                                            options: settings, start: markers.imageStart, end: markers.imageEnd) {
            !self.net.streamFailed && (onStep?($0, $1) ?? true)
        }
        try net.verifyStream()
        let patch = net.configuration.latentPatchSize
        let unfolded = NFKMLXBagelNet.unpatchify(latent.asType(.float32), rows: rows, columns: columns, patch: patch,
                                                 channels: net.configuration.latentChannels)
        let configuration = autoencoder.configuration
        let scaled = unfolded / configuration.scaleFactor + configuration.shiftFactor
        let decoded = autoencoder.decode(scaled.expandedDimensions(axis: 0)).squeezed(axis: 0)
        return clip(decoded * 0.5 + 0.5, min: 0, max: 1)
    }
}
