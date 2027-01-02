//
//  NFKMLXRFDetrSegmentation.swift
//  InferKit
//
//  RF-DETR instance segmentation (`RfDetrForInstanceSegmentation`): the detector this package already
//  carries, with a mask head over the projected spatial features. The head is the only new network;
//  the backbone, the encoder, and the decoder are the detector's, at a geometry the configuration
//  already expresses (patch 12, one window, four decoder layers, a hundred queries).
//

import Foundation
import CoreGraphics
import InferKit
import MLX
import MLXNN

/// One block of the mask head: a depthwise convolution, a channels-last normalization, a pointwise
/// projection and the activation, added back to the input.
///
/// The activation is the EXACT error-function gelu, which is what the config's `gelu` names; the
/// tanh approximation is a different function here (`gelu_pytorch_tanh`) and would cost real digits.
///
/// The reference keeps the channels-last form because it is faster in PyTorch; the arithmetic is the
/// same either way, and MLX is channels-last already, so no permutation is needed here.
final class NFKRFDetrSegmentationBlock: Module {
    @ModuleInfo(key: "dwconv") var depthwise: Conv2d
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "pwconv1") var pointwise: Linear

    init(_ width: Int) {
        _depthwise.wrappedValue = Conv2d(inputChannels: width, outputChannels: width,
                                         kernelSize: 3, padding: 1, groups: width)
        _norm.wrappedValue = LayerNorm(dimensions: width, eps: 1e-6)
        _pointwise.wrappedValue = NFKTrainingLinear(width, width)
        super.init()
    }

    /// - Parameter x: `[1, H, W, C]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + NFKReferenceRounding.gelu(pointwise(norm(depthwise(x))))
    }
}

/// The query side of the head: a normalized feed-forward added back to the queries.
final class NFKRFDetrSegmentationMLPBlock: Module {
    @ModuleInfo(key: "norm_in") var norm: LayerNorm
    @ModuleInfo(key: "layers") var layers: [Linear]

    init(_ width: Int, intermediateSize: Int) {
        _norm.wrappedValue = LayerNorm(dimensions: width)
        _layers.wrappedValue = [NFKTrainingLinear(width, intermediateSize), NFKTrainingLinear(intermediateSize, width)]
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + layers[1](NFKReferenceRounding.gelu(layers[0](norm(x))))
    }
}

/// The mask head: the spatial features are resampled to the mask resolution and then walked through
/// one block per decoder layer, and each layer's queries are projected and multiplied against that
/// block's output to give that layer's masks.
public final class NFKMLXRFDetrSegmentationHead: Module {
    @ModuleInfo(key: "blocks") var blocks: [NFKRFDetrSegmentationBlock]
    @ModuleInfo(key: "spatial_features_proj") var spatialProjection: Conv2d
    @ModuleInfo(key: "query_features_block") var queryBlock: NFKRFDetrSegmentationMLPBlock
    @ModuleInfo(key: "query_features_proj") var queryProjection: Linear
    @ParameterInfo(key: "bias") var bias: MLXArray

    let downsampleRatio: Int

    public init(width: Int, blockCount: Int, intermediateSize: Int, downsampleRatio: Int) {
        _blocks.wrappedValue = (0 ..< blockCount).map { _ in NFKRFDetrSegmentationBlock(width) }
        _spatialProjection.wrappedValue = Conv2d(inputChannels: width, outputChannels: width, kernelSize: 1)
        _queryBlock.wrappedValue = NFKRFDetrSegmentationMLPBlock(width, intermediateSize: intermediateSize)
        _queryProjection.wrappedValue = NFKTrainingLinear(width, width)
        _bias.wrappedValue = MLXArray.zeros([1])
        self.downsampleRatio = downsampleRatio
        super.init()
    }

    /// The masks one layer's queries give over already-projected spatial features.
    ///
    /// - Parameters:
    ///   - queries: `[1, Q, C]`.
    ///   - spatial: `[1, H, W, C]`.
    /// - Returns: `[Q, H, W]`.
    func masks(queries: MLXArray, spatial: MLXArray) -> MLXArray {
        let (height, width) = (spatial.dim(1), spatial.dim(2))
        let projected = queryProjection(queryBlock(queries))                    // [1, Q, C]
        let flattened = spatial.reshaped([1, height * width, spatial.dim(3)])   // [1, HW, C]
        let logits = matmul(projected, flattened.transposed(0, 2, 1))           // [1, Q, HW]
        return logits.reshaped([-1, height, width]) + bias
    }

    /// One set of masks per decoder layer, the last being the model's own.
    ///
    /// - Parameters:
    ///   - spatial: the projected feature map, `[1, H, W, C]`.
    ///   - queries: each decoder layer's normalized output, `[1, Q, C]`.
    ///   - imageSize: the input's height and width, which the mask resolution divides.
    public func callAsFunction(spatial: MLXArray, queries: [MLXArray],
                               imageSize: (height: Int, width: Int)) -> [MLXArray] {
        var features = NFKMLXResample.resizeBilinear(
            spatial, height: imageSize.height / downsampleRatio,
            width: imageSize.width / downsampleRatio)
        var output = [MLXArray]()
        for (block, layerQueries) in zip(blocks, queries) {
            features = block(features)
            output.append(masks(queries: layerQueries, spatial: spatialProjection(features)))
        }
        return output
    }

    /// A training pass's masks as their factors: one set per decoder layer, and one for the first stage's
    /// proposals, whose features skip the blocks.
    ///
    /// - Parameters:
    ///   - spatial: the projected feature map, `[B, H, W, C]`.
    ///   - queries: each decoder layer's normalized output, `[B, Q, C]`.
    ///   - proposals: the selected proposals' features, `[B, Q, C]`.
    ///   - imageSize: the input's height and width.
    func factors(spatial: MLXArray, queries: [MLXArray], proposals: MLXArray, imageSize: (height: Int, width: Int))
        -> (layers: [NFKMLXRFDetrMaskFactors], proposals: NFKMLXRFDetrMaskFactors) {
        func factors(_ features: MLXArray, _ queries: MLXArray) -> NFKMLXRFDetrMaskFactors {
            NFKMLXRFDetrMaskFactors(spatial: spatialProjection(features), queries: queryProjection(queryBlock(queries)),
                                    bias: bias)
        }
        let resized = NFKMLXResample.resizeBilinear(spatial, height: imageSize.height / downsampleRatio,
                                                    width: imageSize.width / downsampleRatio)
        var features = resized
        var layers = [NFKMLXRFDetrMaskFactors]()
        for (block, layerQueries) in zip(blocks, queries) {
            features = block(features)
            layers.append(factors(features, layerQueries))
        }
        return (layers, factors(resized, proposals))
    }
}

/// `RfDetrForInstanceSegmentation`: the detector's own stack, with the mask head reading the
/// projector's output and every decoder layer's queries.
///
/// The key paths match the detector's, so the released checkpoint's names reach this module through
/// the same remap, and the head's own names (`segmentation_head.…`) need none.
public final class NFKMLXRFDetrSegmentationNet: Module {
    @ModuleInfo(key: "model") var model: NFKRFDetrModel
    @ModuleInfo(key: "class_embed") var classEmbed: Linear
    @ModuleInfo(key: "bbox_embed") var bboxEmbed: NFKRFDetrMLP
    @ModuleInfo(key: "segmentation_head") var segmentationHead: NFKMLXRFDetrSegmentationHead

    public let config: NFKMLXRFDetrConfiguration

    public init(_ config: NFKMLXRFDetrConfiguration) {
        self.config = config
        _model.wrappedValue = NFKRFDetrModel(config)
        _classEmbed.wrappedValue = NFKTrainingLinear(config.dModel, config.numLabels)
        _bboxEmbed.wrappedValue = NFKRFDetrMLP(inputDim: config.dModel, hiddenDim: config.dModel,
                                               outputDim: 4, numLayers: 3)
        _segmentationHead.wrappedValue = NFKMLXRFDetrSegmentationHead(
            width: config.dModel, blockCount: config.decoderLayers,
            intermediateSize: config.segmentationIntermediateSize,
            downsampleRatio: config.maskDownsampleRatio)
        super.init()
        // A module starts in training mode, which would normalize with each batch's statistics at
        // inference; the trainer switches training on for a run and restores this.
        train(false)
    }

    /// The staged segmentation, for parity localization and post-processing.
    public struct Segmentation {
        /// `[Q, numLabels]`.
        public let logits: MLXArray
        /// `[Q, 4]`, centre-width-height.
        public let boxes: MLXArray
        /// One set per decoder layer, each `[Q, H / ratio, W / ratio]`. The reference's prediction is
        /// the last.
        public let masksPerLayer: [MLXArray]
        /// The reference's own masks, `[Q, H / ratio, W / ratio]`.
        public var masks: MLXArray { masksPerLayer[masksPerLayer.count - 1] }
    }

    public func callAsFunction(_ pixels: MLXArray) -> Segmentation {
        let selection = model.select(pixels)
        let states = model.decodeStates(selection)
        let last = states[config.decoderLayers - 1]
        let logits = classEmbed(last[0])
        let delta = bboxEmbed(last[0])
        let boxes = nfkRFDetrRefineBboxes(reference: selection.initReference, deltas: delta)
        // The reference's `backbone_features` is the projector's output, the tensor whose flatten
        // becomes the encoder's source, which is what `projected` holds.
        let masks = segmentationHead(spatial: selection.projected, queries: states,
                                     imageSize: (pixels.dim(1), pixels.dim(2)))
        return Segmentation(logits: logits, boxes: boxes, masksPerLayer: masks)
    }
}

extension NFKMLXRFDetrSegmentationNet {
    /// Instances in a bridged image `[H, W, 3]` (`0...1`): the detector's own post-processing, with
    /// each surviving query's mask alongside it.
    ///
    /// The preprocessing is the detector's — square resize, ImageNet normalization, sigmoid, a
    /// per-query threshold, no non-max suppression — so the boxes and labels are the detector's. The
    /// resize is `NFKMLXRFDetrNet.resized(_:resolution:antialias:)`'s.
    ///
    /// - Returns: the detections, and their masks `[K, h, w]` as probabilities at the mask resolution.
    public func segment(_ image: MLXArray, labels: [String]?, confidenceThreshold: Float? = nil,
                        antialias: Bool = false) -> (detections: [NFKDetection], masks: MLXArray) {
        let found = instances(image, labels: labels, confidenceThreshold: confidenceThreshold, antialias: antialias)
        let masks = sigmoid(found.maskLogits)
        eval(masks)
        return (found.detections, masks)
    }

    /// The objects in a bridged image `[H, W, 3]` (`0...1`), each with its mask at the image's size.
    ///
    /// @discussion The masks are the reference's (`post_process_instance_segmentation` with
    /// `return_binary_maps`, the `rfdetr` package's own output):
    /// - Each object's mask logits resize to the image's height and width by bilinear interpolation
    ///   (`align_corners=False`).
    /// - A pixel belongs to the object where its resized logit exceeds `maskThreshold`. Zero is
    ///   probability one half.
    /// - An object whose mask holds no pixel is not returned.
    /// - Objects may overlap.
    ///
    /// Introduced in InferKit 0.4.0.
    public func maskedDetections(_ image: MLXArray, labels: [String]?, confidenceThreshold: Float? = nil,
                                 maskThreshold: Float = 0, antialias: Bool = false) throws -> [NFKMLXMaskedDetection] {
        let found = instances(image, labels: labels, confidenceThreshold: confidenceThreshold, antialias: antialias)
        let (height, width) = image.ndim == 3 ? (image.dim(0), image.dim(1)) : (image.dim(1), image.dim(2))
        guard !found.detections.isEmpty else {
            return []
        }
        var objects = [NFKMLXMaskedDetection]()
        // One object at a time, so a large image never holds every lifted mask at once.
        for (index, detection) in found.detections.enumerated() {
            let resized = NFKMLXResample.resizeBilinear(found.maskLogits[index ..< (index + 1)].expandedDimensions(axis: 3),
                                                        height: height, width: width)    // [1, H, W, 1]
            let binary = (resized .> maskThreshold).asType(.uint8) * UInt8(255)
            eval(binary)
            let gray = binary.asArray(UInt8.self)
            guard gray.contains(255) else {
                continue
            }
            let mask = try NFKMLXImageBridge.grayImage(gray, width: width, height: height)
            objects.append(NFKMLXMaskedDetection(detection: detection, mask: mask))
        }
        return objects
    }

    /// The detections above the confidence threshold and their mask logits `[K, h, w]` at the mask
    /// resolution.
    func instances(_ image: MLXArray, labels: [String]?, confidenceThreshold: Float?,
                   antialias: Bool = false) -> (detections: [NFKDetection], maskLogits: MLXArray) {
        let confidenceThreshold = confidenceThreshold ?? config.confidenceThreshold
        let batched = image.ndim == 3
            ? image.reshaped([1, image.shape[0], image.shape[1], image.shape[2]]) : image
        let resized = NFKMLXRFDetrNet.resized(batched, resolution: config.inputResolution, antialias: antialias)
        let mean = MLXArray([Float(0.485), 0.456, 0.406]).reshaped([1, 1, 1, 3])
        let std = MLXArray([Float(0.229), 0.224, 0.225]).reshaped([1, 1, 1, 3])
        let out = self((resized - mean) / std)

        let scores = sigmoid(out.logits)
        let boxes = out.boxes
        eval(scores, boxes, out.masks)
        let scoreValues = scores.asArray(Float.self)
        let boxValues = boxes.asArray(Float.self)
        let classes = config.numLabels

        var results = [NFKDetection]()
        var kept = [Int]()
        for query in 0 ..< out.logits.dim(0) {
            var bestClass = 0
            var bestScore: Float = 0
            for k in 0 ..< classes {
                let score = scoreValues[query * classes + k]
                if score > bestScore { bestScore = score; bestClass = k }
            }
            if bestScore < confidenceThreshold { continue }
            let cx = boxValues[query * 4], cy = boxValues[query * 4 + 1]
            let w = boxValues[query * 4 + 2], h = boxValues[query * 4 + 3]
            let minX = min(max(cx - w / 2, 0), 1), maxX = min(max(cx + w / 2, 0), 1)
            let minY = min(max(cy - h / 2, 0), 1), maxY = min(max(cy + h / 2, 0), 1)
            results.append(NFKDetection(
                label: labels.flatMap { bestClass < $0.count ? $0[bestClass] : nil },
                classIndex: bestClass, confidence: Double(bestScore),
                boundingBox: CGRect(x: CGFloat(minX), y: CGFloat(minY),
                                    width: CGFloat(maxX - minX), height: CGFloat(maxY - minY))))
            kept.append(query)
        }
        let masks = kept.isEmpty
            ? MLXArray.zeros([0, out.masks.dim(1), out.masks.dim(2)])
            : out.masks[MLXArray(kept.map { Int32($0) })]
        eval(masks)
        return (results, masks)
    }
}

/// The result keys RF-DETR segmentation writes beside the core's.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXRFDetrSegmentationOutputKey)
public final class NFKMLXRFDetrSegmentationOutputKey: NSObject {
    /// One mask per detection under `NFKOutputDetections`, in the same order (NSArray of CGImage).
    /// Each is 8-bit gray without alpha at the input image's size: 255 on the object's pixels and 0
    /// elsewhere. Absent when nothing is found. `NFKMLXMaskedDetection.maskedDetections(in:)` pairs the
    /// two. Introduced in InferKit 0.4.0.
    @objc public static let objectMasks = "NFKMLXOutputObjectMasks"
}

/// One segmented object: its detection and its mask.
///
/// @discussion A segmentation result carries the detections and the masks under two keys, each holding
/// values the core codes for another process. ``maskedDetections(in:)`` pairs them.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXMaskedDetection)
public final class NFKMLXMaskedDetection: NSObject {
    /// The object's class, score, and box.
    @objc public let detection: NFKDetection

    /// The object's mask at the input image's size: 8-bit gray without alpha, 255 on the object's
    /// pixels and 0 elsewhere.
    @objc public let mask: CGImage

    @objc public init(detection: NFKDetection, mask: CGImage) {
        self.detection = detection
        self.mask = mask
        super.init()
    }

    /// The objects of `result`: each detection under `NFKOutputDetections` with the mask at its index
    /// under ``NFKMLXRFDetrSegmentationOutputKey/objectMasks``. Empty when the result holds no masks.
    @objc(maskedDetectionsInResult:)
    public static func maskedDetections(in result: NFKInferenceResult) -> [NFKMLXMaskedDetection] {
        guard let detections = result.output(forKey: NFKOutputDetections) as? [NFKDetection],
              let masks = result.output(forKey: NFKMLXRFDetrSegmentationOutputKey.objectMasks) as? [Any],
              masks.count == detections.count else {
            return []
        }
        var objects = [NFKMLXMaskedDetection]()
        for (detection, value) in zip(detections, masks) {
            guard let mask = try? NFKMLXImageBridge.cgImage(fromValue: value) else {
                return []
            }
            objects.append(NFKMLXMaskedDetection(detection: detection, mask: mask))
        }
        return objects
    }
}

/// The released RF-DETR segmentation size to build, for the Objective-C factory. A checkpoint fits
/// only its own.
@objc(NFKMLXRFDetrSegmentationVariant)
public enum NFKMLXRFDetrSegmentationVariant: Int {
    case nano
    case small
    case preview
    case medium
    case large
    case extraLarge
    case extraExtraLarge
}

/// RF-DETR instance segmentation as an InferKit backend: an image under `NFKInputImage` → the
/// objects under `NFKOutputDetections`, each one's mask under
/// `NFKMLXRFDetrSegmentationOutputKey.objectMasks`, and their union under `NFKOutputMask`.
///
/// @discussion Every mask is at the input image's size and binary, as the reference's post-processing makes
/// it (``NFKMLXRFDetrSegmentationNet/maskedDetections(_:labels:confidenceThreshold:maskThreshold:antialias:)``).
/// The union is the foreground the model found. An object whose mask holds no pixel is not returned.
/// `NFKMLXMaskedDetection.maskedDetections(in:)` reads a result as objects with their masks.
@objc(NFKMLXRFDetrSegmentationBackend)
public final class NFKMLXRFDetrSegmentationBackend: NSObject, NFKInferenceBackend {
    private final class Holder: @unchecked Sendable {
        let net: NFKMLXRFDetrSegmentationNet
        let labels: [String]?
        init(_ net: NFKMLXRFDetrSegmentationNet, labels: [String]?) {
            self.net = net
            self.labels = labels
        }
    }

    private let holder: Holder
    private let name: String

    init(net: NFKMLXRFDetrSegmentationNet, identifier: String, labels: [String]?) {
        holder = Holder(net, labels: labels)
        name = identifier
        super.init()
    }

    /// The class names the backend gives its detections, indexed by class id.
    var labels: [String]? { holder.labels }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { name }

    /// The request inputs the backend reads.
    @objc public var supportedInputKeys: Set<String> { [NFKInputImage] }

    /// The result keys the backend writes: the detections, and each one's mask and their union when there
    /// are any. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> {
        [NFKOutputDetections, NFKOutputMask, NFKMLXRFDetrSegmentationOutputKey.objectMasks]
    }

    /// The request parameters the backend reads.
    @objc public var supportedParameterKeys: Set<String> {
        [NFKMLXDetectionParameterKey.confidenceThreshold, NFKMLXDetectionParameterKey.antialiasedResize]
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        let job = submitInferenceJob(for: request)
        let semaphore = DispatchSemaphore(value: 0)
        job.completionHandler = { _ in semaphore.signal() }
        semaphore.wait()
        if let result = job.result { return result }
        if let error = job.error { throw error }
        throw NFKMLXError.noOutput
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        let holder = self.holder
        return NFKMLXRunScope.submit {
            guard let value = request.input(forKey: NFKInputImage) else {
                throw NFKMLXError.unsupportedInput
            }
            let image = try NFKMLXImageBridge.rgbTensor(from: value, opaque: .stored,
                                                        colorSpace: CGColorSpaceCreateDeviceRGB())
            let threshold = try NFKMLXDetectionParameterKey.finiteThreshold(
                request, NFKMLXDetectionParameterKey.confidenceThreshold, default: holder.net.config.confidenceThreshold)
            let antialias = NFKMLXDetectionParameterKey.flag(request, NFKMLXDetectionParameterKey.antialiasedResize)
            let objects = try holder.net.maskedDetections(image, labels: holder.labels,
                                                          confidenceThreshold: threshold, antialias: antialias)
            var outputs: [String: Any] = [NFKOutputDetections: objects.map(\.detection)]
            if !objects.isEmpty {
                outputs[NFKMLXRFDetrSegmentationOutputKey.objectMasks] = objects.map(\.mask)
                outputs[NFKOutputMask] = try Self.union(of: objects.map(\.mask))
            }
            return NFKInferenceResult(outputs: outputs)
        }
    }

    /// The per-pixel maximum of gray masks of one size, as the opaque gray image `NFKOutputMask` holds.
    static func union(of masks: [CGImage]) throws -> CGImage {
        let (width, height) = (masks[0].width, masks[0].height)
        var combined = [UInt8](repeating: 0, count: width * height)
        for mask in masks {
            guard let data = mask.dataProvider?.data, CFDataGetLength(data) >= width * height,
                  let bytes = CFDataGetBytePtr(data) else {
                throw NFKMLXImageBridge.BridgeError.imageCreationFailed
            }
            for pixel in 0 ..< (width * height) where bytes[pixel] > combined[pixel] {
                combined[pixel] = bytes[pixel]
            }
        }
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for pixel in 0 ..< (width * height) {
            rgba[pixel * 4] = combined[pixel]
            rgba[pixel * 4 + 1] = combined[pixel]
            rgba[pixel * 4 + 2] = combined[pixel]
        }
        return try NFKMLXImageBridge.cgImage(rgba: rgba, width: width, height: height, options: NFKMLXImageOptions())
    }
}

@objc(NFKMLXRFDetrSegmentation)
public final class NFKMLXRFDetrSegmentation: NSObject {
    /// The registry name the model builds under.
    @objc public static let modelName = "rf-detr-seg"

    static func specs(for variant: NFKMLXRFDetrSegmentationVariant)
        -> (name: String, configuration: NFKMLXRFDetrConfiguration) {
        switch variant {
        case .nano: return (modelName, .segNano)
        case .small: return ("rf-detr-seg-small", .segSmall)
        case .preview: return ("rf-detr-seg-preview", .segPreview)
        case .medium: return ("rf-detr-seg-medium", .segMedium)
        case .large: return ("rf-detr-seg-large", .segLarge)
        case .extraLarge: return ("rf-detr-seg-xlarge", .segXLarge)
        case .extraExtraLarge: return ("rf-detr-seg-xxlarge", .segXXLarge)
        }
    }

    /// The segmentation backend at the nano geometry. Nil weights build a randomly initialized net.
    @objc(backendWithWeightsURL:labels:error:)
    public static func backend(weightsURL: URL?, labels: [String]?) throws -> any NFKInferenceBackend {
        try backend(variant: .nano, weightsURL: weightsURL, labels: labels)
    }

    /// The segmentation backend at `variant`'s geometry, from a released `model.safetensors` or a file a
    /// fine-tune saved, whose class count its head gives.
    @objc(backendWithVariant:weightsURL:labels:error:)
    public static func backend(variant: NFKMLXRFDetrSegmentationVariant, weightsURL: URL?,
                               labels: [String]?) throws -> any NFKInferenceBackend {
        let spec = specs(for: variant)
        let weights = try weightsURL.map { try NFKMLXRFDetr.releaseWeights(from: $0) }
        let net = NFKMLXRFDetrSegmentationNet(NFKMLXRFDetr.configuration(spec.configuration, reading: weights))
        if let weights {
            try NFKMLXWeights.apply(weights, to: net)
        }
        net.train(false)
        let names = NFKMLXRFDetr.resolvedLabels(labels, classCount: net.config.numLabels,
                                                weightsURL: weightsURL)
        return NFKMLXRFDetrSegmentationBackend(net: net, identifier: spec.name, labels: names)
    }

    /// Downloads the weights and builds the nano backend. Blocking; run off the render thread.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:labels:error:)
    public static func backend(repo: String, weightsPath: String, revision: String?,
                               cacheDirectoryURL: URL?, labels: [String]?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try backend(variant: .nano, repo: repo, weightsPath: weightsPath, revision: revision,
                        cacheDirectoryURL: cacheDirectoryURL, labels: labels)
        }
    }

    /// Downloads the weights and builds `variant`'s backend. Blocking; run off the render thread.
    @objc(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:labels:error:)
    public static func backend(variant: NFKMLXRFDetrSegmentationVariant, repo: String, weightsPath: String,
                               revision: String?, cacheDirectoryURL: URL?,
                               labels: [String]?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath, revision: revision,
                                                    cacheDirectoryURL: cacheDirectoryURL)
            return try backend(variant: variant, weightsURL: url, labels: labels)
        }
    }

    /// The asynchronous peer of the download factory, at the nano geometry.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:labels:completionHandler:)
    public static func backend(repo: String, weightsPath: String, revision: String?,
                               cacheDirectoryURL: URL?, labels: [String]?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        backend(variant: .nano, repo: repo, weightsPath: weightsPath, revision: revision,
                cacheDirectoryURL: cacheDirectoryURL, labels: labels, completionHandler: completionHandler)
    }

    /// Registers every released size under its own name, so the registry reaches them by name.
    @objc public static func register() {
        for variant in [NFKMLXRFDetrSegmentationVariant.nano, .small, .preview, .medium, .large,
                        .extraLarge, .extraExtraLarge] {
            NFKMLXModelRegistry.register(name: specs(for: variant).name) { weightsURL in
                try backend(variant: variant, weightsURL: weightsURL, labels: nil)
            }
        }
    }

    /// The asynchronous peer of the download factory, honoring the variant.
    @objc(backendWithVariant:repo:weightsPath:revision:cacheDirectoryURL:labels:completionHandler:)
    public static func backend(variant: NFKMLXRFDetrSegmentationVariant, repo: String, weightsPath: String,
                               revision: String?, cacheDirectoryURL: URL?, labels: [String]?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        Task.detached(priority: .userInitiated) {
            do {
                completionHandler(try backend(variant: variant, repo: repo, weightsPath: weightsPath,
                                              revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                                              labels: labels), nil)
            } catch {
                completionHandler(nil, error)
            }
        }
    }
}
