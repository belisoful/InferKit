//
//  NFKMLXSigLIP2.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXFast
import MLXNN

// SigLIP 2: a contrastive image-text model, the CLIP upgrade, and the vision tower a VLM reads. The
// vision and text towers are the same transformer the SmolVLM SigLIP encoder uses (`NFKSigLIPLayer` and
// friends are reused); SigLIP 2 adds an attention-pooling head over the vision patches, a text tower over
// a 256k multilingual vocabulary, and a learned logit scale and bias for the sigmoid similarity.
//
// The image embedding is the pooling head's output; the text embedding is the last token's hidden state
// through a projection. Both are L2-normalized, and `logit = scale·(text·image) + bias`.

/// Text-tower dimensions for SigLIP 2.
public struct NFKMLXSigLIP2TextConfiguration: Sendable {
    public var hiddenSize: Int
    public var layerCount: Int
    public var headCount: Int
    public var intermediateSize: Int
    public var vocabularySize: Int
    public var maxPositions: Int
    public var layerNormEpsilon: Float
    /// The width the `head` projects the last token to (`projection_size`): the hidden width in every
    /// release but giant-opt, whose 1152-wide text tower projects to its 1536-wide image embedding.
    public var projectionSize: Int

    public init(hiddenSize: Int = 768, layerCount: Int = 12, headCount: Int = 12, intermediateSize: Int = 3072,
                vocabularySize: Int = 256000, maxPositions: Int = 64, layerNormEpsilon: Float = 1e-6,
                projectionSize: Int? = nil) {
        self.hiddenSize = hiddenSize
        self.layerCount = layerCount
        self.headCount = headCount
        self.intermediateSize = intermediateSize
        self.vocabularySize = vocabularySize
        self.maxPositions = maxPositions
        self.layerNormEpsilon = layerNormEpsilon
        self.projectionSize = projectionSize ?? hiddenSize
    }

    /// The `NFKMLXSigLIPConfiguration` the shared encoder layers take (the text tower has no patches).
    var encoderConfiguration: NFKMLXSigLIPConfiguration {
        NFKMLXSigLIPConfiguration(hiddenSize: hiddenSize, layerCount: layerCount, headCount: headCount,
                                  intermediateSize: intermediateSize, layerNormEpsilon: layerNormEpsilon)
    }
}

/// The tower geometry a SigLIP 2 release is built from.
public enum NFKMLXSigLIP2Family: Sendable {
    case base, large, so400m, giantOpt
}

/// SigLIP 2 geometry: the vision configuration, the text configuration, and the image resolution.
public struct NFKMLXSigLIP2Configuration: Sendable {
    public var vision: NFKMLXSigLIPConfiguration
    public var text: NFKMLXSigLIP2TextConfiguration

    public init(vision: NFKMLXSigLIPConfiguration = NFKMLXSigLIPConfiguration(imageSize: 224),
                text: NFKMLXSigLIP2TextConfiguration = NFKMLXSigLIP2TextConfiguration()) {
        self.vision = vision
        self.text = text
    }

    /// The released `siglip2-base-patch16-224`.
    public static let base = NFKMLXSigLIP2Configuration()

    /// The three tower geometries the releases are built from; each release pairs one with a patch
    /// size and a resolution. The text tower matches the vision tower in every family but giant-opt,
    /// which keeps the so400m text tower and projects it to the giant image width.
    static func towers(_ family: NFKMLXSigLIP2Family, patchSize: Int, imageSize: Int) -> NFKMLXSigLIP2Configuration {
        switch family {
        case .base:
            return NFKMLXSigLIP2Configuration(
                vision: NFKMLXSigLIPConfiguration(patchSize: patchSize, imageSize: imageSize),
                text: NFKMLXSigLIP2TextConfiguration())
        case .large:
            return NFKMLXSigLIP2Configuration(
                vision: NFKMLXSigLIPConfiguration(hiddenSize: 1024, layerCount: 24, headCount: 16,
                                                  intermediateSize: 4096, patchSize: patchSize, imageSize: imageSize),
                text: NFKMLXSigLIP2TextConfiguration(hiddenSize: 1024, layerCount: 24, headCount: 16,
                                                     intermediateSize: 4096))
        case .so400m:
            return NFKMLXSigLIP2Configuration(
                vision: NFKMLXSigLIPConfiguration(hiddenSize: 1152, layerCount: 27, headCount: 16,
                                                  intermediateSize: 4304, patchSize: patchSize, imageSize: imageSize),
                text: NFKMLXSigLIP2TextConfiguration(hiddenSize: 1152, layerCount: 27, headCount: 16,
                                                     intermediateSize: 4304))
        case .giantOpt:
            return NFKMLXSigLIP2Configuration(
                vision: NFKMLXSigLIPConfiguration(hiddenSize: 1536, layerCount: 40, headCount: 16,
                                                  intermediateSize: 6144, patchSize: patchSize, imageSize: imageSize),
                text: NFKMLXSigLIP2TextConfiguration(hiddenSize: 1152, layerCount: 27, headCount: 16,
                                                     intermediateSize: 4304, projectionSize: 1536))
        }
    }

    public static let basePatch16At256 = towers(.base, patchSize: 16, imageSize: 256)
    public static let basePatch16At384 = towers(.base, patchSize: 16, imageSize: 384)
    public static let basePatch16At512 = towers(.base, patchSize: 16, imageSize: 512)
    public static let basePatch32At256 = towers(.base, patchSize: 32, imageSize: 256)
    public static let largePatch16At256 = towers(.large, patchSize: 16, imageSize: 256)
    public static let largePatch16At384 = towers(.large, patchSize: 16, imageSize: 384)
    public static let largePatch16At512 = towers(.large, patchSize: 16, imageSize: 512)
    public static let so400mPatch14At224 = towers(.so400m, patchSize: 14, imageSize: 224)
    public static let so400mPatch14At384 = towers(.so400m, patchSize: 14, imageSize: 384)
    public static let so400mPatch16At256 = towers(.so400m, patchSize: 16, imageSize: 256)
    public static let so400mPatch16At384 = towers(.so400m, patchSize: 16, imageSize: 384)
    public static let so400mPatch16At512 = towers(.so400m, patchSize: 16, imageSize: 512)
    public static let giantOptPatch16At256 = towers(.giantOpt, patchSize: 16, imageSize: 256)
    public static let giantOptPatch16At384 = towers(.giantOpt, patchSize: 16, imageSize: 384)

    /// A small configuration for weight-free tests.
    public static let tiny = NFKMLXSigLIP2Configuration(
        vision: NFKMLXSigLIPConfiguration(hiddenSize: 32, layerCount: 2, headCount: 2, intermediateSize: 64,
                                          patchSize: 16, imageSize: 64),
        text: NFKMLXSigLIP2TextConfiguration(hiddenSize: 32, layerCount: 2, headCount: 2, intermediateSize: 64,
                                             vocabularySize: 128, maxPositions: 16))
}

/// SigLIP 2's vision patch embedding: a patch convolution plus a learned position embedding read in
/// row-major order (SigLIP 2 does not use SmolVLM's fractional position buckets).
final class NFKSigLIP2VisionEmbeddings: Module {
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    let positionCount: Int

    init(_ c: NFKMLXSigLIPConfiguration) {
        positionCount = c.positionCount
        _patchEmbedding.wrappedValue = NFKConv2d(inputChannels: 3, outputChannels: c.hiddenSize,
                                                 kernelSize: IntOrPair(c.patchSize), stride: IntOrPair(c.patchSize),
                                                 bias: true)
        _positionEmbedding.wrappedValue = Embedding(embeddingCount: c.positionCount, dimensions: c.hiddenSize)
    }

    /// `[tiles, H, W, 3]` → `[tiles, patches, hidden]`.
    func callAsFunction(_ pixelValues: MLXArray) -> MLXArray {
        let patches = patchEmbedding(pixelValues)
        let tiles = patches.dim(0)
        let embedded = patches.reshaped([tiles, positionCount, patches.dim(3)])
        return embedded + positionEmbedding.weight
    }
}

/// `nn.MultiheadAttention` with a fused query/key/value projection: a probe query attends over the patch
/// features. `attention` is a real submodule so the checkpoint's dotted keys (`attention.in_proj_weight`,
/// `attention.out_proj.*`) nest correctly.
final class NFKSigLIP2ProbeAttention: Module {
    @ParameterInfo(key: "in_proj_weight") var inProjWeight: MLXArray
    @ParameterInfo(key: "in_proj_bias") var inProjBias: MLXArray
    @ModuleInfo(key: "out_proj") var outProj: Linear

    let heads: Int
    let headDimensions: Int

    init(_ c: NFKMLXSigLIPConfiguration) {
        heads = c.headCount
        headDimensions = c.headDimensions
        _inProjWeight.wrappedValue = MLXArray.zeros([3 * c.hiddenSize, c.hiddenSize])
        _inProjBias.wrappedValue = MLXArray.zeros([3 * c.hiddenSize])
        _outProj.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.hiddenSize, bias: true)
    }

    /// Query `[B, 1, hidden]`, key/value `[B, N, hidden]` → `[B, 1, hidden]`.
    ///
    /// @discussion In half precision this is torch's `multi_head_attention_forward` with its weights
    /// returned, as `nn.MultiheadAttention` runs by default: each projection rounds once, the queries are
    /// scaled and rounded before the scores, the scores round, the softmax forms in float32 and rounds,
    /// and the weighted sum rounds.
    func callAsFunction(_ query: MLXArray, _ keyValue: MLXArray) -> MLXArray {
        let (batch, length, hidden) = (keyValue.shape[0], keyValue.shape[1], keyValue.shape[2])
        func project(_ x: MLXArray, _ rows: Range<Int>) -> MLXArray {
            let weight = inProjWeight[rows, 0...].transposed(1, 0), bias = inProjBias[rows]
            guard NFKReferenceRounding.isReduced(x) else { return matmul(x, weight) + bias }
            return (matmul(x.asType(.float32), weight.asType(.float32)) + bias.asType(.float32)).asType(x.dtype)
        }
        let q = project(query, 0 ..< hidden)
        let k = project(keyValue, hidden ..< 2 * hidden)
        let v = project(keyValue, 2 * hidden ..< 3 * hidden)

        func split(_ t: MLXArray, _ len: Int) -> MLXArray {
            t.reshaped([batch, len, self.heads, headDimensions]).transposed(0, 2, 1, 3)
        }
        let scale = 1 / sqrt(Float(headDimensions))
        let attended: MLXArray
        if NFKReferenceRounding.isReduced(q) {
            let scores = matmul(NFKReferenceRounding.scaled(split(q, 1), by: scale), split(k, length).transposed(0, 1, 3, 2))
            attended = matmul(NFKReferenceRounding.halfSoftmax(scores, fast: softmax(scores, axis: -1, precise: true)),
                              split(v, length))
        } else {
            attended = MLXFast.scaledDotProductAttention(
                queries: split(q, 1), keys: split(k, length), values: split(v, length), scale: scale, mask: nil)
        }
        return outProj(attended.transposed(0, 2, 1, 3).reshaped([batch, 1, hidden]))
    }
}

/// The multi-head attention pooling head: a learned probe token attends over the patch features, then a
/// residual layer-norm and feed-forward. Its pooled output is the image embedding.
final class NFKSigLIP2PoolingHead: Module {
    @ParameterInfo(key: "probe") var probe: MLXArray
    @ModuleInfo(key: "attention") var attention: NFKSigLIP2ProbeAttention
    @ModuleInfo(key: "layernorm") var layerNorm: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: NFKSigLIPMLP

    init(_ c: NFKMLXSigLIPConfiguration) {
        _probe.wrappedValue = MLXArray.zeros([1, 1, c.hiddenSize])
        _attention.wrappedValue = NFKSigLIP2ProbeAttention(c)
        _layerNorm.wrappedValue = NFKLayerNorm(dimensions: c.hiddenSize, eps: c.layerNormEpsilon)
        _mlp.wrappedValue = NFKSigLIPMLP(c)
    }

    /// Patch features `[B, N, hidden]` → the pooled embedding `[B, hidden]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let pooled = attention(broadcast(probe, to: [x.shape[0], 1, x.shape[2]]), x)
        return (pooled + mlp(layerNorm(pooled)))[0..., 0, 0...]                     // [B, hidden]
    }
}

/// The SigLIP 2 vision tower: patch embedding, the shared encoder, a post layer-norm, and the pooling
/// head. Returns the pooled image embedding.
final class NFKSigLIP2VisionNet: Module {
    @ModuleInfo(key: "embeddings") var embeddings: NFKSigLIP2VisionEmbeddings
    @ModuleInfo(key: "encoder") var encoder: NFKSigLIPEncoder
    @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm
    @ModuleInfo(key: "head") var head: NFKSigLIP2PoolingHead

    init(_ c: NFKMLXSigLIPConfiguration) {
        _embeddings.wrappedValue = NFKSigLIP2VisionEmbeddings(c)
        _encoder.wrappedValue = NFKSigLIPEncoder(c)
        _postLayerNorm.wrappedValue = NFKLayerNorm(dimensions: c.hiddenSize, eps: c.layerNormEpsilon)
        _head.wrappedValue = NFKSigLIP2PoolingHead(c)
    }

    /// The pixels take the tower's parameter type, as the reference's patch embedding casts them.
    func callAsFunction(_ pixelValues: MLXArray) -> MLXArray {
        var hidden = embeddings(pixelValues.asType(NFKReferenceRounding.parameterType(of: embeddings)))
        for layer in encoder.layers { hidden = layer(hidden) }
        return head(postLayerNorm(hidden))
    }
}

/// The SigLIP 2 text tower: token and position embeddings, the shared encoder, a final layer-norm, and a
/// projection over the last token. Returns the text embedding.
final class NFKSigLIP2TextNet: Module {
    @ModuleInfo(key: "embeddings") var embeddings: NFKSigLIP2TextEmbeddings
    @ModuleInfo(key: "encoder") var encoder: NFKSigLIPEncoder
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm
    @ModuleInfo(key: "head") var head: Linear

    init(_ c: NFKMLXSigLIP2TextConfiguration) {
        _embeddings.wrappedValue = NFKSigLIP2TextEmbeddings(c)
        _encoder.wrappedValue = NFKSigLIPEncoder(c.encoderConfiguration)
        _finalLayerNorm.wrappedValue = NFKLayerNorm(dimensions: c.hiddenSize, eps: c.layerNormEpsilon)
        _head.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.projectionSize, bias: true)
    }

    /// Token ids `[B, T]` → the text embedding `[B, hidden]`. SigLIP pools the LAST position.
    func callAsFunction(_ tokens: MLXArray) -> MLXArray {
        var hidden = embeddings(tokens)
        for layer in encoder.layers { hidden = layer(hidden) }
        hidden = finalLayerNorm(hidden)
        return head(hidden[0..., -1, 0...])
    }
}

/// SigLIP 2's text embedding: a token embedding plus a learned position embedding.
final class NFKSigLIP2TextEmbeddings: Module {
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    init(_ c: NFKMLXSigLIP2TextConfiguration) {
        _tokenEmbedding.wrappedValue = Embedding(embeddingCount: c.vocabularySize, dimensions: c.hiddenSize)
        _positionEmbedding.wrappedValue = Embedding(embeddingCount: c.maxPositions, dimensions: c.hiddenSize)
    }

    func callAsFunction(_ tokens: MLXArray) -> MLXArray {
        tokenEmbedding(tokens) + positionEmbedding.weight[0 ..< tokens.shape[1]]
    }
}

/// The SigLIP 2 model: the vision and text towers and the learned logit scale and bias.
final class NFKMLXSigLIP2Net: Module {
    @ModuleInfo(key: "vision") var vision: NFKSigLIP2VisionNet
    @ModuleInfo(key: "text") var text: NFKSigLIP2TextNet
    @ParameterInfo(key: "logit_scale") var logitScale: MLXArray
    @ParameterInfo(key: "logit_bias") var logitBias: MLXArray

    let configuration: NFKMLXSigLIP2Configuration

    init(_ c: NFKMLXSigLIP2Configuration) {
        configuration = c
        _vision.wrappedValue = NFKSigLIP2VisionNet(c.vision)
        _text.wrappedValue = NFKSigLIP2TextNet(c.text)
        _logitScale.wrappedValue = MLXArray.zeros([1])
        _logitBias.wrappedValue = MLXArray.zeros([1])
    }

    /// The L2-normalized image embedding for `[tiles, H, W, 3]` pixel values.
    func imageEmbedding(_ pixelValues: MLXArray) -> MLXArray {
        Self.normalized(vision(pixelValues))
    }

    /// The L2-normalized text embedding for token ids `[B, T]`.
    func textEmbedding(_ tokens: MLXArray) -> MLXArray {
        Self.normalized(text(tokens))
    }

    /// `x / ‖x‖`, the norm accumulated in float32 and rounded once in half precision, as torch's `norm` is.
    static func normalized(_ x: MLXArray) -> MLXArray {
        x / NFKReferenceRounding.wide(x) { sqrt($0.square().sum(axis: -1, keepDims: true)) }
    }

    /// The sigmoid-similarity logits per text: `scale·(text · image) + bias`.
    func logits(image: MLXArray, text tokens: MLXArray) -> MLXArray {
        let imageEmbeds = imageEmbedding(image)
        let textEmbeds = textEmbedding(tokens)
        return matmul(textEmbeds, imageEmbeds.transposed(1, 0)) * exp(logitScale) + logitBias
    }
}

/// Holds the network for capture in the backend's `@Sendable` closure.
final class NFKSigLIP2Holder: @unchecked Sendable {
    let net: NFKMLXSigLIP2Net
    init(_ net: NFKMLXSigLIP2Net) { self.net = net }
}

/// SigLIP 2 image embedding as an InferKit backend: reads `NFKInputImage`, returns the L2-normalized
/// image embedding under `NFKOutputEmbedding`. Text embeddings are reached through `NFKMLXSigLIP2`.
@objc(NFKMLXSigLIP2Backend)
public final class NFKMLXSigLIP2Backend: NSObject, NFKInferenceBackend {

    private let holder: NFKSigLIP2Holder
    private let identifier: String

    init(net: NFKMLXSigLIP2Net, identifier: String) {
        holder = NFKSigLIP2Holder(net)
        self.identifier = identifier
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { [] }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { [NFKInputImage] }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputEmbedding] }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        guard let value = request.input(forKey: NFKInputImage),
              let image = try? NFKMLXImageBridge.cgImage(fromValue: value) else {
            throw NFKMLXError.unsupportedInput
        }
        let pixels = try NFKMLXSigLIP2.pixelValues(from: image, imageSize: holder.net.configuration.vision.imageSize)
        let embedding = holder.net.imageEmbedding(pixels)
        eval(embedding)
        let numbers = embedding.reshaped([-1]).asArray(Float.self).map { NSNumber(value: $0) }
        return NFKInferenceResult(outputs: [NFKOutputEmbedding: numbers])
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        let job = NFKInferenceJob()
        Task.detached(priority: .userInitiated) {
            do {
                job.finish(with: try self.runInference(for: request))
            } catch {
                job.finish(withError: error as NSError)
            }
        }
        return job
    }
}

/// Registration, embeddings, and weight loading for SigLIP 2.
/// The released SigLIP 2 size to build, for the Objective-C factory. A checkpoint fits only its own.
/// The NaFlex releases (`siglip2-*-naflex`, dynamic resolution) are a different input path and are not
/// read.
@objc(NFKMLXSigLIP2Variant)
public enum NFKMLXSigLIP2Variant: Int {
    case basePatch16At224
    case basePatch16At256
    case basePatch16At384
    case basePatch16At512
    case basePatch32At256
    case largePatch16At256
    case largePatch16At384
    case largePatch16At512
    case so400mPatch14At224
    case so400mPatch14At384
    case so400mPatch16At256
    case so400mPatch16At384
    case so400mPatch16At512
    case giantOptPatch16At256
    case giantOptPatch16At384
}

@objc(NFKMLXSigLIP2)
public final class NFKMLXSigLIP2: NSObject {

    /// The registry name the model builds under.
    @objc public static let modelName = "siglip2-base-patch16-224"

    static func specs(for variant: NFKMLXSigLIP2Variant) -> (name: String, configuration: NFKMLXSigLIP2Configuration) {
        switch variant {
        case .basePatch16At224: return (modelName, .base)
        case .basePatch16At256: return ("siglip2-base-patch16-256", .basePatch16At256)
        case .basePatch16At384: return ("siglip2-base-patch16-384", .basePatch16At384)
        case .basePatch16At512: return ("siglip2-base-patch16-512", .basePatch16At512)
        case .basePatch32At256: return ("siglip2-base-patch32-256", .basePatch32At256)
        case .largePatch16At256: return ("siglip2-large-patch16-256", .largePatch16At256)
        case .largePatch16At384: return ("siglip2-large-patch16-384", .largePatch16At384)
        case .largePatch16At512: return ("siglip2-large-patch16-512", .largePatch16At512)
        case .so400mPatch14At224: return ("siglip2-so400m-patch14-224", .so400mPatch14At224)
        case .so400mPatch14At384: return ("siglip2-so400m-patch14-384", .so400mPatch14At384)
        case .so400mPatch16At256: return ("siglip2-so400m-patch16-256", .so400mPatch16At256)
        case .so400mPatch16At384: return ("siglip2-so400m-patch16-384", .so400mPatch16At384)
        case .so400mPatch16At512: return ("siglip2-so400m-patch16-512", .so400mPatch16At512)
        case .giantOptPatch16At256: return ("siglip2-giant-opt-patch16-256", .giantOptPatch16At256)
        case .giantOptPatch16At384: return ("siglip2-giant-opt-patch16-384", .giantOptPatch16At384)
        }
    }

    static let allVariants: [NFKMLXSigLIP2Variant] = [
        .basePatch16At224, .basePatch16At256, .basePatch16At384, .basePatch16At512, .basePatch32At256,
        .largePatch16At256, .largePatch16At384, .largePatch16At512,
        .so400mPatch14At224, .so400mPatch14At384, .so400mPatch16At256, .so400mPatch16At384, .so400mPatch16At512,
        .giantOptPatch16At256, .giantOptPatch16At384,
    ]

    /// Builds one of the released sizes from optional local weights.
    ///
    /// - Since: InferKit 0.3.1
    @objc(backendWithVariant:weightsURL:error:)
    public static func backend(variant: NFKMLXSigLIP2Variant, weightsURL: URL?) throws -> any NFKInferenceBackend {
        try backend(variant: variant, weightsURL: weightsURL, castingTo: nil)
    }

    /// The local factory at a chosen size, its floating weights converted to `dtype` as they load, or held
    /// as stored (float32) when `dtype` is nil. `NFKMLXBFloat16ParityTests` holds the bfloat16 cast to the
    /// reference's own bfloat16 run.
    static func backend(variant: NFKMLXSigLIP2Variant, weightsURL: URL?, castingTo dtype: DType?) throws -> any NFKInferenceBackend {
        let spec = specs(for: variant)
        return NFKMLXSigLIP2Backend(net: try loadedNet(spec.configuration, weightsURL: weightsURL, castingTo: dtype),
                                    identifier: spec.name)
    }

    /// The download factory at a chosen size.
    ///
    /// - Since: InferKit 0.3.1
    @objc(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(variant: NFKMLXSigLIP2Variant, repo: String, weightsPath: String, revision: String?,
                               cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(variant: variant, weightsURL: url)
        }
    }

    /// The asynchronous download factory at a chosen size.
    ///
    /// - Since: InferKit 0.3.1
    @objc(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(variant: NFKMLXSigLIP2Variant, repo: String, weightsPath: String, revision: String?,
                               cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try backend(variant: variant, weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    let holder: NFKSigLIP2Holder

    init(net: NFKMLXSigLIP2Net) { holder = NFKSigLIP2Holder(net) }

    static func makeNet(_ configuration: NFKMLXSigLIP2Configuration = .base) -> NFKMLXSigLIP2Net {
        NFKMLXSigLIP2Net(configuration)
    }

    /// The L2-normalized image embedding for a `CGImage`.
    public func imageEmbedding(_ image: CGImage) throws -> [Float] {
        let pixels = try Self.pixelValues(from: image, imageSize: holder.net.configuration.vision.imageSize)
        let embedding = holder.net.imageEmbedding(pixels)
        eval(embedding)
        return embedding.reshaped([-1]).asArray(Float.self)
    }

    /// The L2-normalized text embedding for token ids (padded to the tower's context length by the
    /// caller, as SigLIP's tokenizer does).
    public func textEmbedding(tokens: [Int]) -> [Float] {
        let ids = tokens.map(Int32.init).withUnsafeBufferPointer { MLXArray($0, [1, tokens.count]) }
        let embedding = holder.net.textEmbedding(ids)
        eval(embedding)
        return embedding.reshaped([-1]).asArray(Float.self)
    }

    /// `CGImage` → `[1, imageSize, imageSize, 3]` pixel values in `-1…1`, SigLIP's normalization.
    ///
    /// @discussion The steps are the release processor's (`SiglipImageProcessor`, every SigLIP 2
    /// release's `preprocessor_config.json`): the stored color where the image is transparent
    /// (`convert("RGB")`), a bilinear antialiased resize to the square (`resample` 2), and mean and
    /// standard deviation 0.5.
    static func pixelValues(from image: CGImage, imageSize: Int) throws -> MLXArray {
        let rgb = try NFKMLXImageBridge.rgbTensor(from: image, opaque: .stored,
                                                  colorSpace: CGColorSpaceCreateDeviceRGB())
        let batched = rgb.reshaped([1, rgb.shape[0], rgb.shape[1], rgb.shape[2]])                // [1, H, W, 3] in 0…1
        let resized = NFKMLXResample.resizeAntialiased(batched, height: imageSize, width: imageSize)
        return resized * 2 - 1
    }

    /// Builds a SigLIP 2 backend directly from optional local weights — no registry required.
    ///
    /// - Since: InferKit 0.3.1
    @objc(backendWithWeightsURL:error:)
    public static func backend(weightsURL: URL?) throws -> any NFKInferenceBackend {
        NFKMLXSigLIP2Backend(net: try loadedNet(.base, weightsURL: weightsURL), identifier: modelName)
    }

    /// Builds a SigLIP 2 model object (with `imageEmbedding`/`textEmbedding`) from optional local weights.
    public static func model(configuration: NFKMLXSigLIP2Configuration = .base, weightsURL: URL?) throws -> NFKMLXSigLIP2 {
        NFKMLXSigLIP2(net: try loadedNet(configuration, weightsURL: weightsURL))
    }

    private static func loadedNet(_ configuration: NFKMLXSigLIP2Configuration, weightsURL: URL?,
                                  castingTo dtype: DType? = nil) throws -> NFKMLXSigLIP2Net {
        let net = makeNet(configuration)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL, castingTo: dtype)
        }
        return net
    }

    /// Downloads the checkpoint from Hugging Face, then builds — no registry required.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(weightsURL: url)
        }
    }

    /// The asynchronous form of the download factory.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try backend(weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    /// Registers every released size with `NFKMLXModelRegistry`, each under its release name
    /// (`siglip2-base-patch16-224`, `siglip2-so400m-patch14-384`, …). `NFKModelLoadOptionPrecision`
    /// `bfloat16` converts the float32 release to bfloat16 as it loads, `checkpoint` keeps it as stored, and
    /// any other precision is refused.
    @objc public static func register() {
        for variant in allVariants {
            let name = specs(for: variant).name
            NFKMLXModelRegistry.register(name: name, consumes: [NFKModelLoadOptionPrecision]) { weightsURL, options in
                try backend(variant: variant, weightsURL: weightsURL, castingTo: try options.bfloat16Cast(of: name))
            }
        }
    }

    /// Loads a checkpoint, transposing 4-D Conv2d weights `[out, in, kH, kW]` → MLX's `[out, kH, kW, in]`
    /// and mapping the reference's `vision_model.`/`text_model.` prefixes onto the module's `vision`/`text`.
    /// Linear and embedding weights and the pooling head's fused projection are 2-D and pass through. A
    /// `dtype` converts every floating tensor to it.
    static func loadWeights(into net: NFKMLXSigLIP2Net, from url: URL, castingTo dtype: DType? = nil) throws {
        // `stored` alone holds the read arrays, so each stored tensor is freed once it converts.
        var stored: [String: MLXArray]
        let transpose: Bool
        do {
            let checkpoint = dtype == nil ? try NFKMLXWeights.materializedCheckpoint(url: url)
                : try NFKMLXWeights.loadCheckpoint(url: url)
            transpose = checkpoint.needsConvTranspose
            stored = checkpoint.arrays
        }
        let read = dtype.map { NFKMLXReleaseWeights.converting(&stored, to: $0) } ?? stored.map { ($0.key, $0.value) }
        let mapped = read.map { key, value -> (String, MLXArray) in
            (remapReferenceKey(key), transpose && value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(mapped, to: net)
    }

    /// Maps the reference's `vision_model.`/`text_model.` prefixes onto the module's `vision`/`text`; the
    /// top-level `logit_scale`/`logit_bias` already match.
    static func remapReferenceKey(_ key: String) -> String {
        if key.hasPrefix("vision_model.") { return "vision." + key.dropFirst("vision_model.".count) }
        if key.hasPrefix("text_model.") { return "text." + key.dropFirst("text_model.".count) }
        return key
    }
}
