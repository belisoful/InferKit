//
//  NFKMLXCLIP.swift
//  InferKitMLX
//

import Foundation
import CoreGraphics
import InferKit
import MLX
import MLXNN

// CLIP encodes an image and a text string into a shared embedding space, so their similarity is a dot
// product. The image encoder is a Vision Transformer (patch-embedding convolution, class token,
// transformer blocks); the text encoder is a causal Transformer over byte-level-BPE tokens. Both
// project to a common dimension and L2-normalize.
//
// Module structure and parameter names mirror the reference OpenAI CLIP (`visual.*` for the image
// tower, `token_embedding` / `transformer` / `ln_final` / `text_projection` for the text tower), so a
// converted checkpoint loads by name. Attention keeps the reference's fused `in_proj_weight` /
// `in_proj_bias` and `out_proj`. Tensors flow in NHWC for the convolution and `[batch, tokens, width]`
// for the transformers.

/// CLIP dimensions. The defaults size the ViT-B/32 model; `tiny` keeps tests fast.
public struct NFKMLXCLIPConfiguration: Sendable {
    public var imageResolution: Int
    public var patchSize: Int
    public var visionWidth: Int
    public var visionLayers: Int
    public var visionHeads: Int
    public var embedDimensions: Int
    public var vocabularySize: Int
    public var contextLength: Int
    public var textWidth: Int
    public var textLayers: Int
    public var textHeads: Int

    public init(imageResolution: Int = 224, patchSize: Int = 32, visionWidth: Int = 768,
                visionLayers: Int = 12, visionHeads: Int = 12, embedDimensions: Int = 512,
                vocabularySize: Int = 49408, contextLength: Int = 77, textWidth: Int = 512,
                textLayers: Int = 12, textHeads: Int = 8) {
        self.imageResolution = imageResolution
        self.patchSize = patchSize
        self.visionWidth = visionWidth
        self.visionLayers = visionLayers
        self.visionHeads = visionHeads
        self.embedDimensions = embedDimensions
        self.vocabularySize = vocabularySize
        self.contextLength = contextLength
        self.textWidth = textWidth
        self.textLayers = textLayers
        self.textHeads = textHeads
    }

    /// ViT-B/32, the common base model.
    public static let base = NFKMLXCLIPConfiguration()

    /// ViT-B/16: the base towers over 16-pixel patches, so four times the patches at 224.
    public static let vitB16 = NFKMLXCLIPConfiguration(patchSize: 16)

    /// ViT-L/14: a 1024-wide, 24-layer, 16-head image tower over 14-pixel patches and a 768-wide,
    /// 12-layer, 12-head text tower, meeting in a 768-wide embedding.
    public static let vitL14 = NFKMLXCLIPConfiguration(
        patchSize: 14, visionWidth: 1024, visionLayers: 24, visionHeads: 16, embedDimensions: 768,
        textWidth: 768, textLayers: 12, textHeads: 12)

    /// ViT-L/14@336px: the ViT-L/14 towers fine-tuned at 336 pixels (576 patches).
    public static let vitL14At336 = NFKMLXCLIPConfiguration(
        imageResolution: 336, patchSize: 14, visionWidth: 1024, visionLayers: 24, visionHeads: 16,
        embedDimensions: 768, textWidth: 768, textLayers: 12, textHeads: 12)

    /// A small configuration for offline structure and round-trip tests.
    public static let tiny = NFKMLXCLIPConfiguration(imageResolution: 16, patchSize: 8, visionWidth: 16,
                                                     visionLayers: 1, visionHeads: 2, embedDimensions: 8,
                                                     vocabularySize: 64, contextLength: 12, textWidth: 16,
                                                     textLayers: 1, textHeads: 2)
}

/// Multi-head attention with the reference's fused input projection: a single `in_proj_weight`
/// (`[3·dim, dim]`) and `in_proj_bias`, then a separate `out_proj`.
final class NFKCLIPAttention: Module {

    @ModuleInfo(key: "in_proj_weight") var inProjWeight: MLXArray
    @ModuleInfo(key: "in_proj_bias") var inProjBias: MLXArray
    @ModuleInfo(key: "out_proj") var outProj: Linear
    private let heads: Int
    /// The detours of adapters held beside the query, key, and value parts of the fused projection.
    let projectionDetours = NFKMLXFusedDetours(parts: 3)

    init(dimensions: Int, heads: Int) {
        self.heads = heads
        _inProjWeight.wrappedValue = NFKCLIPInit.parameter([3 * dimensions, dimensions])
        _inProjBias.wrappedValue = MLXArray.zeros([3 * dimensions])
        _outProj.wrappedValue = NFKTrainingLinear(dimensions, dimensions)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?) -> MLXArray {
        let (batch, tokens, dimensions) = (x.shape[0], x.shape[1], x.shape[2])
        let headDim = dimensions / heads
        let scale = 1.0 / sqrtf(Float(headDim))

        // In half precision each projection rounds once, as transformers' `q_proj`, `k_proj`, and `v_proj` do.
        let projected = NFKReferenceRounding.isReduced(x)
            ? (x.asType(.float32).matmul(inProjWeight.asType(.float32).transposed(1, 0))
                + inProjBias.asType(.float32)).asType(x.dtype)
            : x.matmul(inProjWeight.transposed(1, 0)) + inProjBias               // [B, L, 3D]
        var parts = split(projected, parts: 3, axis: -1)
        if !projectionDetours.isEmpty {
            parts = projectionDetours.adding(to: parts, input: x)
        }
        let shaped = { (t: MLXArray) in
            t.reshaped([batch, tokens, self.heads, headDim]).transposed(0, 2, 1, 3)
                .reshaped([batch * self.heads, tokens, headDim])
        }
        let q = shaped(parts[0])
        let k = shaped(parts[1])
        let v = shaped(parts[2])

        let attention: MLXArray
        if NFKReferenceRounding.isReduced(x) {
            func heads(_ t: MLXArray) -> MLXArray { t.reshaped([batch, self.heads, tokens, headDim]) }
            attention = NFKReferenceRounding.attention(queries: heads(q), keys: heads(k), values: heads(v),
                                                       scale: scale, mask: mask)
        } else {
            var scores = q.matmul(k.transposed(0, 2, 1)) * scale
            if let mask { scores = scores + mask }
            attention = softmax(scores, axis: -1).matmul(v)
        }
        let attended = attention.reshaped([batch, heads, tokens, headDim]).transposed(0, 2, 1, 3)
            .reshaped([batch, tokens, dimensions])
        return outProj(attended)
    }
}

/// The activation inside a CLIP residual block. OpenAI's CLIP and the Stable Diffusion 1.x text
/// encoder use QuickGELU; the OpenCLIP towers SD 2.x and SDXL condition on use plain GELU.
public enum NFKCLIPActivation: Sendable {
    case quickGELU
    case gelu

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch self {
        case .quickGELU: return NFKCLIPInit.quickGELU(x)
        // The reference's `gelu` is the exact error-function form, not the tanh approximation its
        // neighbour `gelu_new` selects.
        case .gelu: return NFKReferenceRounding.gelu(x)
        }
    }
}

/// The MLP inside a residual block: `c_fc` up to the intermediate width, an activation, `c_proj` back.
final class NFKCLIPMLP: Module {
    @ModuleInfo(key: "c_fc") var cFc: Linear
    @ModuleInfo(key: "c_proj") var cProj: Linear
    let activation: NFKCLIPActivation

    init(dimensions: Int, intermediate: Int? = nil, activation: NFKCLIPActivation = .quickGELU) {
        self.activation = activation
        _cFc.wrappedValue = NFKTrainingLinear(dimensions, intermediate ?? dimensions * 4)
        _cProj.wrappedValue = NFKTrainingLinear(intermediate ?? dimensions * 4, dimensions)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        cProj(activation(cFc(x)))
    }
}

/// A residual attention block: pre-norm self-attention, then pre-norm MLP.
final class NFKCLIPResidualAttentionBlock: Module {
    @ModuleInfo(key: "ln_1") var ln1: LayerNorm
    @ModuleInfo(key: "attn") var attn: NFKCLIPAttention
    @ModuleInfo(key: "ln_2") var ln2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: NFKCLIPMLP

    init(dimensions: Int, heads: Int, intermediate: Int? = nil,
         activation: NFKCLIPActivation = .quickGELU) {
        _ln1.wrappedValue = NFKLayerNorm(dimensions: dimensions)
        _attn.wrappedValue = NFKCLIPAttention(dimensions: dimensions, heads: heads)
        _ln2.wrappedValue = NFKLayerNorm(dimensions: dimensions)
        _mlp.wrappedValue = NFKCLIPMLP(dimensions: dimensions, intermediate: intermediate, activation: activation)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?) -> MLXArray {
        let h = x + attn(ln1(x), mask: mask)
        return h + mlp(ln2(h))
    }
}

/// A stack of residual attention blocks, named `resblocks` to match the reference.
final class NFKCLIPTransformer: Module {
    @ModuleInfo(key: "resblocks") var resblocks: [NFKCLIPResidualAttentionBlock]

    init(width: Int, layers: Int, heads: Int, intermediate: Int? = nil,
         activation: NFKCLIPActivation = .quickGELU) {
        _resblocks.wrappedValue = (0 ..< layers).map { _ in
            NFKCLIPResidualAttentionBlock(dimensions: width, heads: heads, intermediate: intermediate,
                                          activation: activation)
        }
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray?) -> MLXArray {
        var h = x
        for block in resblocks {
            h = block(h, mask: mask)
        }
        return h
    }
}

/// The image tower: patch-embedding convolution, class token, positional embedding, transformer, and
/// a final projection to the shared embedding dimension.
final class NFKCLIPVisionTransformer: Module {
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "class_embedding") var classEmbedding: MLXArray
    @ModuleInfo(key: "positional_embedding") var positionalEmbedding: MLXArray
    @ModuleInfo(key: "ln_pre") var lnPre: LayerNorm
    @ModuleInfo(key: "transformer") var transformer: NFKCLIPTransformer
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm
    @ModuleInfo(key: "proj") var proj: MLXArray

    private let resolution: Int

    /// The tower at `c`, its residual blocks using `activation`: OpenAI's QuickGELU, or the plain GELU of
    /// an OpenCLIP tower built without `quick_gelu`.
    init(_ c: NFKMLXCLIPConfiguration, activation: NFKCLIPActivation = .quickGELU) {
        resolution = c.imageResolution
        let grid = c.imageResolution / c.patchSize
        _conv1.wrappedValue = NFKConv2d(inputChannels: 3, outputChannels: c.visionWidth,
                                        kernelSize: IntOrPair(c.patchSize), stride: IntOrPair(c.patchSize), bias: false)
        _classEmbedding.wrappedValue = NFKCLIPInit.parameter([c.visionWidth])
        _positionalEmbedding.wrappedValue = NFKCLIPInit.parameter([grid * grid + 1, c.visionWidth])
        _lnPre.wrappedValue = NFKLayerNorm(dimensions: c.visionWidth)
        _transformer.wrappedValue = NFKCLIPTransformer(width: c.visionWidth, layers: c.visionLayers, heads: c.visionHeads,
                                                       activation: activation)
        _lnPost.wrappedValue = NFKLayerNorm(dimensions: c.visionWidth)
        _proj.wrappedValue = NFKCLIPInit.parameter([c.visionWidth, c.embedDimensions])
    }

    /// `image` (`[1, H, W, 3]` in `0...1`) at the tower's square input, by the release processor's
    /// geometry (`CLIPImageProcessor`, `resample` 3).
    ///
    /// @discussion
    /// - The shortest side resizes to `resolution` by an antialiased bicubic, and the longest to
    ///   `resolution · longest / shortest`, truncated.
    /// - The central `resolution` square is kept, its origin at half the excess, truncated.
    /// - An image already at the square passes through.
    static func resizedAndCropped(_ image: MLXArray, resolution: Int) -> MLXArray {
        let (height, width) = (image.shape[1], image.shape[2])
        let (shortest, longest) = (min(height, width), max(height, width))
        let scaledLongest = Int(Double(resolution) * Double(longest) / Double(shortest))
        let scaledHeight = height <= width ? resolution : scaledLongest
        let scaledWidth = height <= width ? scaledLongest : resolution
        let resized = NFKMLXResample.resizeAntialiased(image, height: scaledHeight, width: scaledWidth,
                                                       filter: .bicubic)
        let top = (scaledHeight - resolution) / 2
        let left = (scaledWidth - resolution) / 2
        return resized[0..., top ..< (top + resolution), left ..< (left + resolution), 0...]
    }

    /// Encodes a bridged image `[H, W, 3]` (`0...1`) into an L2-normalized embedding `[embedDimensions]`.
    func encode(_ image: MLXArray) -> MLXArray {
        let batched = image.reshaped([1, image.shape[0], image.shape[1], image.shape[2]])
        let resized = Self.resizedAndCropped(batched, resolution: resolution)
        // The pixels take the tower's parameter type, as the reference's patch embedding casts them.
        let normalized = ((resized - NFKCLIPInit.imageMean) / NFKCLIPInit.imageStd)
            .asType(NFKReferenceRounding.parameterType(of: conv1))

        let patches = conv1(normalized)                                     // [1, grid, grid, width]
        let width = patches.shape[3]
        var x = patches.reshaped([1, patches.shape[1] * patches.shape[2], width])
        let classToken = classEmbedding.reshaped([1, 1, width])
        x = concatenated([classToken, x], axis: 1)                          // prepend the class token
        x = x + positionalEmbedding
        x = lnPre(x)
        x = transformer(x, mask: nil)
        let pooled = lnPost(x[0..., 0])                                     // the class token
        let embedding = pooled.matmul(proj)
        return NFKCLIPInit.l2Normalize(embedding).reshaped([proj.shape[1]])
    }
}

/// The full CLIP model: the image tower under `visual`, and the text tower at the top level.
///
/// Both towers stay frozen for a linear probe, so a consumer's own classifier trains on cached
/// embeddings from ``NFKMLXCLIP/embeddings(for:using:colorSpace:)``.
public final class NFKMLXCLIPNet: Module {
    @ModuleInfo(key: "visual") var visual: NFKCLIPVisionTransformer
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ModuleInfo(key: "positional_embedding") var positionalEmbedding: MLXArray
    @ModuleInfo(key: "transformer") var transformer: NFKCLIPTransformer
    @ModuleInfo(key: "ln_final") var lnFinal: LayerNorm
    @ModuleInfo(key: "text_projection") var textProjection: MLXArray
    @ModuleInfo(key: "logit_scale") var logitScale: MLXArray

    let configuration: NFKMLXCLIPConfiguration

    init(_ configuration: NFKMLXCLIPConfiguration) {
        self.configuration = configuration
        _visual.wrappedValue = NFKCLIPVisionTransformer(configuration)
        _tokenEmbedding.wrappedValue = Embedding(embeddingCount: configuration.vocabularySize, dimensions: configuration.textWidth)
        _positionalEmbedding.wrappedValue = NFKCLIPInit.parameter([configuration.contextLength, configuration.textWidth])
        _transformer.wrappedValue = NFKCLIPTransformer(width: configuration.textWidth, layers: configuration.textLayers, heads: configuration.textHeads)
        _lnFinal.wrappedValue = NFKLayerNorm(dimensions: configuration.textWidth)
        _textProjection.wrappedValue = NFKCLIPInit.parameter([configuration.textWidth, configuration.embedDimensions])
        _logitScale.wrappedValue = MLXArray(logf(1.0 / 0.07))
    }

    /// Encodes an image `[H, W, 3]` in `0...1` into an L2-normalized embedding. An image off the tower's
    /// resolution is resized on its shortest side by an antialiased bicubic and cropped to its central
    /// square, as the release's image processor prepares it.
    public func encodeImage(_ image: MLXArray) -> MLXArray {
        visual.encode(image)
    }

    /// Encodes token ids into an L2-normalized embedding. The pooled feature is the position of the
    /// highest token id (the end-of-text token, the reference's pooling rule).
    func encodeText(_ tokenIds: [Int]) -> MLXArray {
        let length = tokenIds.count
        let tokens = MLXArray(tokenIds.map { Int32($0) }).reshaped([1, length])
        var x = tokenEmbedding(tokens) + positionalEmbedding[0 ..< length]
        x = transformer(x, mask: NFKCLIPInit.causalMask(length))
        x = lnFinal(x)
        let endIndex = tokenIds.firstIndex(of: tokenIds.max() ?? 0) ?? (length - 1)
        let pooled = x[0, endIndex].reshaped([1, configuration.textWidth])
        let embedding = pooled.matmul(textProjection)
        return NFKCLIPInit.l2Normalize(embedding).reshaped([textProjection.shape[1]])
    }
}

/// Shared initialization, normalization, and small building blocks for CLIP.
enum NFKCLIPInit {

    /// CLIP's image normalization constants, shaped for NHWC broadcasting.
    static let imageMean: MLXArray = [Float(0.48145466), 0.4578275, 0.40821073]
        .withUnsafeBufferPointer { MLXArray($0, [1, 1, 1, 3]) }
    static let imageStd: MLXArray = [Float(0.26862954), 0.26130258, 0.27577711]
        .withUnsafeBufferPointer { MLXArray($0, [1, 1, 1, 3]) }

    /// A deterministic small-magnitude parameter, so a random-weights model runs without a non-zero
    /// requirement on a random source. A loaded checkpoint overwrites it.
    ///
    /// The value at index `i` depends on `i` only through `i % 2003`, so one period of 2003 values fills the
    /// array by block copies. A loop over every element takes about 2.7 s per 20 million elements in the
    /// debug build `swift test` runs, and a CLIP tower holds tens of millions.
    static func parameter(_ shape: [Int]) -> MLXArray {
        let count = shape.reduce(1, *)
        let period: [Float] = (0 ..< 2003).map { (index: Int) -> Float in
            (Float((index * 733) % 2003) / 2003.0 - 0.5) * 0.04   // roughly ±0.02
        }
        let values = [Float](unsafeUninitializedCapacity: count) { buffer, initialized in
            period.withUnsafeBufferPointer { period in
                var start = 0
                while start < count {
                    let length = min(period.count, count - start)
                    (buffer.baseAddress! + start).initialize(from: period.baseAddress!, count: length)
                    start += length
                }
            }
            initialized = count
        }
        return values.withUnsafeBufferPointer { MLXArray($0, shape) }
    }

    /// `x · sigmoid(1.702 · x)`. In half precision the constant stays float32 and each of the three
    /// operations rounds, as transformers' `QuickGELUActivation` does.
    static func quickGELU(_ x: MLXArray) -> MLXArray {
        guard NFKReferenceRounding.isReduced(x) else { return x * sigmoid(x * 1.702) }
        return x * NFKReferenceRounding.sigmoid(NFKReferenceRounding.scaled(x, by: 1.702))
    }

    /// `x / ‖x‖`, the norm accumulated in float32 and rounded once in half precision, as torch's `norm` is.
    static func l2Normalize(_ x: MLXArray) -> MLXArray {
        x / NFKReferenceRounding.wide(x) { sqrt(sum($0 * $0, axis: -1, keepDims: true)) }
    }

    static func causalMask(_ length: Int) -> MLXArray {
        var values = [Float](repeating: 0, count: length * length)
        for i in 0 ..< length {
            for j in (i + 1) ..< length {
                values[i * length + j] = -1e9
            }
        }
        return values.withUnsafeBufferPointer { MLXArray($0, [length, length]) }
    }
}

/// Holds the network for capture in the backend's `@Sendable` closures.
private final class NFKCLIPHolder: @unchecked Sendable {
    let net: NFKMLXCLIPNet
    init(_ net: NFKMLXCLIPNet) { self.net = net }
}

/// A CLIP embedding backend. An image under `NFKInputImage` encodes to an embedding under
/// `NFKOutputEmbedding`. A prompt under `NFKInputPrompt` encodes into the same space when the backend
/// holds a tokenizer: a release directory's `vocab.json` and `merges.txt`, or the byte stand-in a build
/// on initial weights reads. A request that carries both embeds the image.
@objc(NFKMLXCLIPBackend)
public final class NFKMLXCLIPBackend: NSObject, NFKInferenceBackend {

    private let holder: NFKCLIPHolder
    private let tokenizer: (@Sendable (String) -> [Int])?
    private let identifier: String

    init(net: NFKMLXCLIPNet, identifier: String, tokenizer: (@Sendable (String) -> [Int])? = nil) {
        holder = NFKCLIPHolder(net)
        self.identifier = identifier
        self.tokenizer = tokenizer
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { [] }

    /// The request inputs the backend reads: the image, and the prompt when the backend holds a tokenizer.
    /// Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> {
        tokenizer == nil ? [NFKInputImage] : [NFKInputImage, NFKInputPrompt]
    }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputEmbedding] }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        let job = submitInferenceJob(for: request)
        let semaphore = DispatchSemaphore(value: 0)
        job.completionHandler = { _ in semaphore.signal() }
        semaphore.wait()
        if let result = job.result {
            return result
        }
        if let error = job.error {
            throw error
        }
        throw NFKMLXError.noOutput
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        let job = NFKInferenceJob()
        let holder = self.holder
        let tokenizer = self.tokenizer
        Task.detached(priority: .userInitiated) {
            do {
                let embedding = try NFKMLXCLIPBackend.embed(request, net: holder.net, tokenizer: tokenizer)
                job.finish(with: NFKInferenceResult(outputs: [NFKOutputEmbedding: embedding]))
            } catch {
                job.finish(withError: error as NSError)
            }
        }
        return job
    }

    private static func embed(_ request: NFKInferenceRequest, net: NFKMLXCLIPNet,
                              tokenizer: (@Sendable (String) -> [Int])?) throws -> [NSNumber] {
        if let value = request.input(forKey: NFKInputImage) {
            let image = try NFKMLXImageBridge.rgbTensor(from: value, opaque: .stored,
                                                        colorSpace: CGColorSpaceCreateDeviceRGB())
            return numbers(net.encodeImage(image))
        }
        if let prompt = request.prompt, let tokenizer {
            return numbers(net.encodeText(tokenizer(prompt)))
        }
        throw NFKMLXError.unsupportedInput
    }

    private static func numbers(_ embedding: MLXArray) -> [NSNumber] {
        eval(embedding)
        return embedding.asArray(Float.self).map { NSNumber(value: $0) }
    }
}

/// CLIP as an InferKit backend, and its registration for the Objective-C path.
///
/// `NFKMLXCLIPNet` is the real CLIP model, not a stand-in. Random weights run (proving the pipeline);
/// a trained checkpoint makes the embeddings meaningful. Load a **safetensors** checkpoint whose
/// parameter names match the reference OpenAI CLIP (`visual.conv1.weight`, `visual.transformer.resblocks.N.*`,
/// `token_embedding.weight`, `text_projection`); the loader transposes the 4-D patch-embedding
/// convolution weight `[out, in, kH, kW]` to MLX's `[out, kH, kW, in]`.
/// The released OpenAI CLIP vision-transformer size to build, for the Objective-C factory. A checkpoint
/// fits only its own; the ResNet releases (RN50, RN101, RN50x4/16/64) are a different image tower and
/// are not read.
@objc(NFKMLXCLIPVariant)
public enum NFKMLXCLIPVariant: Int {
    case vitB32
    case vitB16
    case vitL14
    case vitL14At336
}

@objc(NFKMLXCLIP)
public final class NFKMLXCLIP: NSObject {

    /// The registry name the model builds under.
    @objc public static let modelName = "clip-vit-b-32"

    static func specs(for variant: NFKMLXCLIPVariant) -> (name: String, configuration: NFKMLXCLIPConfiguration) {
        switch variant {
        case .vitB32: return (modelName, .base)
        case .vitB16: return ("clip-vit-b-16", .vitB16)
        case .vitL14: return ("clip-vit-l-14", .vitL14)
        case .vitL14At336: return ("clip-vit-l-14-336", .vitL14At336)
        }
    }

    /// Builds a CLIP ViT-B/32 backend directly from optional local weights — no registry required.
    /// A checkpoint file builds an image embedder; ``backend(variant:directoryURL:)`` and
    /// ``backend(variant:weightsURL:tokenizerDirectoryURL:)`` add the tokenizer that embeds a prompt. A nil
    /// `weightsURL` builds initial weights, which embed an image, and a prompt read one token per UTF-8
    /// byte. Run inference off the render thread.
    @objc(backendWithWeightsURL:error:)
    public static func backend(weightsURL: URL?) throws -> any NFKInferenceBackend {
        try backend(variant: .vitB32, weightsURL: weightsURL)
    }

    /// Builds one of the released vision-transformer sizes from optional local weights.
    ///
    /// - Since: InferKit 0.3.1
    @objc(backendWithVariant:weightsURL:error:)
    public static func backend(variant: NFKMLXCLIPVariant, weightsURL: URL?) throws -> any NFKInferenceBackend {
        try build(variant: variant, weightsURL: weightsURL, tokenizer: nil)
    }

    /// Builds a released size from local weights and the tokenizer files in `tokenizerDirectoryURL`
    /// (`vocab.json` and `merges.txt`, as each `openai/clip-vit-*` Hugging Face repository serves them),
    /// so the backend embeds a prompt under `NFKInputPrompt` into the space it embeds an image in. A nil
    /// `weightsURL` builds initial weights.
    ///
    /// - Since: InferKit 0.4.0
    @objc(backendWithVariant:weightsURL:tokenizerDirectoryURL:error:)
    public static func backend(variant: NFKMLXCLIPVariant, weightsURL: URL?,
                               tokenizerDirectoryURL: URL) throws -> any NFKInferenceBackend {
        try build(variant: variant, weightsURL: weightsURL, tokenizer: tokenizer(in: tokenizerDirectoryURL))
    }

    /// Builds a released size from a release directory: its checkpoint (OpenAI's `.pt`, or a
    /// `.safetensors` conversion of it) and its tokenizer (`vocab.json` and `merges.txt`). The backend
    /// embeds an image and a prompt.
    ///
    /// - Since: InferKit 0.4.0
    @objc(backendWithVariant:directoryURL:error:)
    public static func backend(variant: NFKMLXCLIPVariant, directoryURL: URL) throws -> any NFKInferenceBackend {
        guard let weights = checkpoint(in: directoryURL) else {
            throw NFKMLXError.weightsMismatch("no CLIP checkpoint in \(directoryURL.path)")
        }
        return try build(variant: variant, weightsURL: weights, tokenizer: tokenizer(in: directoryURL))
    }

    /// Builds a released size as the registry does from what `location` holds.
    ///
    /// - A directory reads its tokenizer, and OpenAI's checkpoint by its release name: in the directory,
    ///   else where the model cache holding the directory keeps the download, else where the default cache
    ///   keeps it. The catalog's source is the release's Hugging Face repository with the checkpoint as a
    ///   URL file, so the build finds both. The name matters because the repository's snapshot can also
    ///   hold the transformers `model.safetensors` another model downloads, whose names this net does not
    ///   read.
    /// - A file is the checkpoint, without a tokenizer.
    /// - nil builds initial weights.
    static func catalogBackend(variant: NFKMLXCLIPVariant, location: URL?) throws -> any NFKInferenceBackend {
        guard let location else {
            return try build(variant: variant, weightsURL: nil, tokenizer: nil)
        }
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: location.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            return try build(variant: variant, weightsURL: location, tokenizer: nil)
        }
        let published = release(for: variant)
        let named = location.appendingPathComponent(published.checkpointName)
        let local = FileManager.default.fileExists(atPath: named.path) ? named : nil
        guard let weights = local ?? NFKMLXDownload.cachedURLFile(published.download, besideSnapshot: location,
                                                                  repository: published.repository) else {
            throw NFKMLXError.weightsMismatch("the CLIP checkpoint \(published.checkpointName) is not downloaded")
        }
        return try build(variant: variant, weightsURL: weights, tokenizer: tokenizer(in: location))
    }

    /// The backend of a released size over `weightsURL`, or initial weights when nil. A tokenizer embeds
    /// prompts; without one, initial weights read a prompt through ``byteTokens(_:configuration:)`` and a
    /// checkpoint embeds images alone.
    static func build(variant: NFKMLXCLIPVariant, weightsURL: URL?,
                      tokenizer: NFKMLXSDPromptTokenizer?) throws -> NFKMLXCLIPBackend {
        let spec = specs(for: variant)
        let net = NFKMLXCLIPNet(spec.configuration)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        let configuration = spec.configuration
        let contextLength = configuration.contextLength
        var tokens: (@Sendable (String) -> [Int])?
        if let tokenizer {
            tokens = { tokenizer.tokens(for: $0, contextLength: contextLength) }
        } else if weightsURL == nil {
            tokens = { NFKMLXCLIP.byteTokens($0, configuration: configuration) }
        }
        return NFKMLXCLIPBackend(net: net, identifier: spec.name, tokenizer: tokens)
    }

    /// The tokenizer files a release directory holds beside its checkpoint.
    static let tokenizerFiles = ["vocab.json", "merges.txt"]

    /// The CLIP tokenizer `directory`'s `vocab.json` and `merges.txt` spell.
    static func tokenizer(in directory: URL) throws -> NFKMLXSDPromptTokenizer {
        for name in tokenizerFiles where !FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path) {
            throw NFKMLXError.weightsMismatch("no CLIP tokenizer \(name) in \(directory.path)")
        }
        return try NFKMLXSDPromptTokenizer(directoryURL: directory)
    }

    /// The checkpoint a release directory holds: a `.pt` or a `.safetensors` file, the first by name.
    static func checkpoint(in directory: URL) -> URL? {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names.sorted().first { $0.hasSuffix(".pt") || $0.hasSuffix(".safetensors") }
            .map { directory.appendingPathComponent($0) }
    }

    /// The token ids a build on initial weights reads a prompt as: the vocabulary's second-to-last id as
    /// the start marker, each UTF-8 byte as its own id below it, then the last id as the end marker,
    /// padded with it to the context length. Initial weights hold no trained vocabulary, so the mapping
    /// only has to run the text tower as a release's tokenizer does.
    static func byteTokens(_ prompt: String, configuration: NFKMLXCLIPConfiguration) -> [Int] {
        let end = configuration.vocabularySize - 1
        let start = end - 1
        let body = prompt.utf8.prefix(configuration.contextLength - 2).map { Int($0) % start }
        let ids = [start] + body + [end]
        return ids + Array(repeating: end, count: configuration.contextLength - ids.count)
    }

    /// A released checkpoint: OpenAI's download, and the Hugging Face repository and commit whose
    /// tokenizer files read its prompts.
    struct Release {
        let displayName: String
        let download: URL
        let repository: String
        let revision: String
        var checkpointName: String { download.lastPathComponent }
    }

    /// The release a size builds.
    static func release(for variant: NFKMLXCLIPVariant) -> Release {
        func make(_ displayName: String, _ address: String, _ repository: String, _ revision: String) -> Release {
            Release(displayName: displayName, download: URL(string: address)!, repository: repository, revision: revision)
        }
        switch variant {
        case .vitB32:
            return make("CLIP ViT-B/32", "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
                        "openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")
        case .vitB16:
            return make("CLIP ViT-B/16", "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
                        "openai/clip-vit-base-patch16", "57c216476eefef5ab752ec549e440a49ae4ae5f3")
        case .vitL14:
            return make("CLIP ViT-L/14", "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
                        "openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41")
        case .vitL14At336:
            return make("CLIP ViT-L/14@336px", "https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt",
                        "openai/clip-vit-large-patch14-336", "ce19dc912ca5cd21c8a653c79e251e808ccabcd1")
        }
    }

    /// Downloads the checkpoint from Hugging Face, then builds the backend — no registry required.
    /// Blocking on the network; run off the render thread.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try backend(variant: .vitB32, repo: repo, weightsPath: weightsPath, revision: revision,
                        cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// The download factory at a chosen size.
    ///
    /// - Since: InferKit 0.3.1
    @objc(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(variant: NFKMLXCLIPVariant, repo: String, weightsPath: String, revision: String?,
                               cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(variant: variant, weightsURL: url)
        }
    }

    /// The asynchronous form of the download factory: downloads on a background queue, then builds and
    /// delivers the backend (or an error) to `completionHandler`.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        backend(variant: .vitB32, repo: repo, weightsPath: weightsPath, revision: revision,
                cacheDirectoryURL: cacheDirectoryURL, completionHandler: completionHandler)
    }

    /// The asynchronous download factory at a chosen size.
    ///
    /// - Since: InferKit 0.3.1
    @objc(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(variant: NFKMLXCLIPVariant, repo: String, weightsPath: String, revision: String?,
                               cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try backend(variant: variant, weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    /// Registers every vision-transformer size (`clip-vit-b-32`, `clip-vit-b-16`, `clip-vit-l-14`,
    /// `clip-vit-l-14-336`) with `NFKMLXModelRegistry`. The registry URL is a release directory (the
    /// catalog's download, which embeds images and prompts), a checkpoint file (images), or nil (initial
    /// weights).
    @objc public static func register() {
        for variant in [NFKMLXCLIPVariant.vitB32, .vitB16, .vitL14, .vitL14At336] {
            NFKMLXModelRegistry.register(name: specs(for: variant).name) { location in
                try catalogBackend(variant: variant, location: location)
            }
        }
    }

    /// Loads a safetensors checkpoint into `net`, transposing the 4-D patch-embedding convolution
    /// weight from PyTorch's `[out, in, kH, kW]` to MLX's channels-last `[out, kH, kW, in]`.
    static func loadWeights(into net: NFKMLXCLIPNet, from url: URL) throws {
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: url)
        let raw = checkpoint.arrays
        let mapped = raw.map { key, value in
            (key, checkpoint.needsConvTranspose && value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(mapped, to: net)
    }
}
