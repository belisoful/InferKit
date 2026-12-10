//
//  NFKMLXDeepLab.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXNN

// DeepLabV3 assigns a class to every pixel with a convolutional backbone and an Atrous Spatial Pyramid
// Pooling (ASPP) head. ASPP looks at several receptive fields in parallel — a 1×1 convolution, three
// dilated 3×3 convolutions at increasing rates, and a global image-pooling branch — then fuses them, so
// context at multiple scales informs each pixel's label. The argmax over classes is a label map,
// emitted as a grayscale image whose pixel value encodes the class index (matching `NFKMLXSegFormer`).
//
// The backbone is `NFKMLXResNetBackbone` with its last two stages dilated, so the features reaching the
// head are at stride 8 rather than 32 — the substitution DeepLab is built around. Tensors flow in NHWC.

/// DeepLab dimensions. Defaults are the released model; `tiny` keeps tests fast.
public struct NFKMLXDeepLabConfiguration: Sendable {
    public var backbone: NFKMLXResNetConfiguration
    public var asppChannels: Int
    public var dilations: [Int]
    public var classCount: Int

    public init(backbone: NFKMLXResNetConfiguration = .deepLab, asppChannels: Int = 256,
                dilations: [Int] = [12, 24, 36], classCount: Int = 21) {
        self.backbone = backbone
        self.asppChannels = asppChannels
        self.dilations = dilations
        self.classCount = classCount
    }

    public static let base = NFKMLXDeepLabConfiguration()

    public static let tiny = NFKMLXDeepLabConfiguration(backbone: .tiny, asppChannels: 8,
                                                        dilations: [1, 2, 3], classCount: 4)
}

/// One ASPP branch: a convolution at the branch's dilation, normalized and activated.
final class NFKDeepLabBranch: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d
    @ModuleInfo(key: "norm") var norm: BatchNorm

    init(_ inChannels: Int, _ outChannels: Int, dilation: Int?) {
        _conv.wrappedValue = dilation.map {
            Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 3,
                   padding: IntOrPair($0), dilation: IntOrPair($0), bias: false)
        } ?? Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 1, bias: false)
        _norm.wrappedValue = NFKTorchBatchNorm(featureCount: outChannels)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { relu(norm(conv(x))) }
}

/// The ASPP head: a 1×1 branch, dilated 3×3 branches, a global-pooling branch, and a fusion projection
/// whose output the reference drops at 0.5 while training.
final class NFKDeepLabASPP: Module {
    @ModuleInfo(key: "convs") var convs: [NFKDeepLabBranch]
    @ModuleInfo(key: "pool") var pool: NFKDeepLabBranch
    @ModuleInfo(key: "project") var project: NFKDeepLabBranch

    init(inChannels: Int, outChannels: Int, dilations: [Int]) {
        var branches = [NFKDeepLabBranch(inChannels, outChannels, dilation: nil)]
        branches += dilations.map { NFKDeepLabBranch(inChannels, outChannels, dilation: $0) }
        _convs.wrappedValue = branches
        _pool.wrappedValue = NFKDeepLabBranch(inChannels, outChannels, dilation: nil)
        // The branches plus the pooled one concatenate before the projection.
        _project.wrappedValue = NFKDeepLabBranch(outChannels * (branches.count + 1), outChannels, dilation: nil)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var branches = convs.map { $0(x) }
        let pooled = pool(mean(x, axes: [1, 2], keepDims: true))    // global context
        branches.append(NFKMLXResample.resizeBilinear(pooled, height: x.shape[1], width: x.shape[2]))
        return NFKDropout.apply(project(concatenated(branches, axis: 3)), rate: 0.5, active: training)
    }
}

/// torchvision's `FCNHead` over the backbone's third stage: a 3×3 convolution to a quarter of its
/// channels, dropped at 0.1 while training, then a 1×1 classifier. It supervises the backbone during
/// training and inference never reads it.
final class NFKDeepLabAuxiliary: Module {
    @ModuleInfo(key: "conv") var conv: NFKDeepLabBranch
    @ModuleInfo(key: "classifier") var classifier: Conv2d

    init(inChannels: Int, classCount: Int) {
        _conv.wrappedValue = NFKDeepLabBranch(inChannels, inChannels / 4, dilation: 1)
        _classifier.wrappedValue = Conv2d(inputChannels: inChannels / 4, outputChannels: classCount, kernelSize: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        classifier(NFKDropout.apply(conv(x), rate: 0.1, active: training))
    }
}

/// The DeepLabV3 network: a dilated residual backbone, an ASPP head, and a per-pixel classifier.
///
/// Introduced as public in InferKit 0.4.0, for fine-tuning.
public final class NFKMLXDeepLabNet: Module {
    @ModuleInfo(key: "backbone") var backbone: NFKMLXResNetBackbone
    @ModuleInfo(key: "aspp") var aspp: NFKDeepLabASPP
    @ModuleInfo(key: "head") var head: NFKDeepLabBranch
    @ModuleInfo(key: "classifier") var classifier: Conv2d
    @ModuleInfo(key: "auxiliary") var auxiliary: NFKDeepLabAuxiliary

    let configuration: NFKMLXDeepLabConfiguration

    init(_ c: NFKMLXDeepLabConfiguration) {
        configuration = c
        _backbone.wrappedValue = NFKMLXResNetBackbone(c.backbone)
        _aspp.wrappedValue = NFKDeepLabASPP(inChannels: c.backbone.outputChannels,
                                            outChannels: c.asppChannels, dilations: c.dilations)
        // The reference follows ASPP with one 3×3 convolution before the 1×1 classifier.
        _head.wrappedValue = NFKDeepLabBranch(c.asppChannels, c.asppChannels, dilation: 1)
        _classifier.wrappedValue = Conv2d(inputChannels: c.asppChannels, outputChannels: c.classCount, kernelSize: 1)
        _auxiliary.wrappedValue = NFKDeepLabAuxiliary(inChannels: c.backbone.outputChannels / 2,
                                                      classCount: c.classCount)
        super.init()
        // A module starts in training mode, which would normalize with each image's statistics and drop
        // features at inference; the trainer switches training on for a run and restores this.
        train(false)
    }

    /// Produces class logits `[1, h, w, classCount]` at the backbone's output stride (8).
    func logits(_ image: MLXArray) -> MLXArray {
        classifier(head(aspp(backbone(image))))
    }

    /// The class logits and the auxiliary head's, both `[1, h, w, classCount]` at stride 8, from one
    /// pass through the backbone.
    func trainingLogits(_ image: MLXArray) -> (main: MLXArray, auxiliary: MLXArray) {
        let (third, fourth) = backbone.lastTwoStages(image)
        return (classifier(head(aspp(fourth))), auxiliary(third))
    }

    /// The shorter side the release's `SemanticSegmentation` preset resizes every image to.
    static let presetSize = 520

    /// Segments a bridged image `[H, W, 3]` (`0...1`), returning a grayscale label map `[H, W, 1]` whose
    /// value is the class index scaled to `0...1`.
    ///
    /// @discussion The release's preset resizes the image with Pillow's bilinear filter until its
    /// shorter side is 520, and the network resizes its logits to that input bilinearly. The logits then
    /// resize to the image's own size before each pixel takes its label, so no label is interpolated.
    /// `shorterSide` is the preset's 520 unless a caller names another.
    func segment(_ image: MLXArray, shorterSide: Int = presetSize) -> MLXArray {
        let (height, width) = (image.shape[0], image.shape[1])
        let (presetHeight, presetWidth) = Self.presetShape(height: height, width: width, shorterSide: shorterSide)
        let resized = NFKMLXImagePreparation.pillowResized(image, height: presetHeight, width: presetWidth,
                                                           filter: .bilinear)
        let scores = logits(Self.normalized(resized).reshaped([1, presetHeight, presetWidth, 3]))
        var full = NFKMLXResample.resizeBilinear(scores, height: presetHeight, width: presetWidth)
        if presetHeight != height || presetWidth != width {
            full = NFKMLXResample.resizeBilinear(full, height: height, width: width)
        }
        // The classifier's own width, which a retargeted checkpoint sets when a factory loads it.
        let normalized = full.argMax(axis: -1).asType(.float32) / Float(max(full.dim(-1) - 1, 1))
        return normalized.reshaped([height, width, 1])
    }

    /// The size the preset resizes a `height` × `width` image to: the shorter side becomes
    /// `shorterSide` and the longer side keeps the aspect, truncated.
    static func presetShape(height: Int, width: Int, shorterSide: Int = presetSize) -> (height: Int, width: Int) {
        let shorter = min(height, width), longer = max(height, width)
        let scaledLonger = max(Int(Double(shorterSide) * Double(longer) / Double(shorter)), 1)
        return height <= width ? (shorterSide, scaledLonger) : (scaledLonger, shorterSide)
    }

    /// The ImageNet statistics the backbone is trained on.
    static func normalized(_ image: MLXArray) -> MLXArray {
        (image - MLXArray([Float(0.485), 0.456, 0.406])) / MLXArray([Float(0.229), 0.224, 0.225])
    }
}

/// Holds the network for capture in the backend's `@Sendable` closure.
private final class NFKDeepLabHolder: @unchecked Sendable {
    let net: NFKMLXDeepLabNet
    init(_ net: NFKMLXDeepLabNet) { self.net = net }
}

/// DeepLabV3 semantic segmentation as an InferKit backend, and its registration for the Objective-C path.
///
/// `NFKMLXDeepLabNet` is the real ASPP-based segmenter. Random weights run (proving the pipeline); a
/// trained checkpoint segments accurately. The output is a grayscale label map under `NFKOutputImage`;
/// recover the class index as `round(gray·(classCount−1))`. Load a **safetensors** checkpoint; the
/// loader transposes 4-D convolution weights `[out, in, kH, kW]` to MLX's `[out, kH, kW, in]`.
@objc(NFKMLXDeepLab)
public final class NFKMLXDeepLab: NSObject {

    /// The registry name the model builds under.
    @objc public static let modelName = "deeplabv3"

    static func makeNet(_ configuration: NFKMLXDeepLabConfiguration = .base) -> NFKMLXDeepLabNet {
        NFKMLXDeepLabNet(configuration)
    }

    /// Builds a segmentation backend directly from optional local weights — no registry required. A nil
    /// `weightsURL` builds random weights (`isReady` is true). Run
    /// inference off the render thread.
    @objc(backendWithWeightsURL:error:)
    public static func backend(weightsURL: URL?) throws -> any NFKInferenceBackend {
        let net = makeNet()
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        let holder = NFKDeepLabHolder(net)
        return NFKMLXModuleBackend(identifier: modelName, isReady: true) { image in holder.net.segment(image) }
    }

    /// Downloads the checkpoint from Hugging Face, then builds the backend — no registry required.
    /// Blocking on the network; run off the render thread.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(weightsURL: url)
        }
    }

    /// The asynchronous form of the download factory: downloads on a background queue, then builds and
    /// delivers the backend (or an error) to `completionHandler`.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try backend(weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    /// Registers DeepLabV3 (`deeplabv3`) with `NFKMLXModelRegistry`, delegating to `backend(weightsURL:)`.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName) { weightsURL in
            try backend(weightsURL: weightsURL)
        }
    }

    /// The reference builds its head from `nn.Sequential`s, so its keys are positional: `classifier.0`
    /// is ASPP (whose branches nest a convolution at `.0` and a normalization at `.1`, the pooling
    /// branch one slot later because the pool itself occupies `.0`), `classifier.1`/`.2` are the 3×3
    /// convolution and its normalization, and `classifier.4` is the classifier. The auxiliary head
    /// follows the same layout: `aux_classifier.0`/`.1` its convolution and normalization, `.4` its
    /// classifier. Map those onto the module's names.
    static func remapReferenceKey(_ key: String, poolBranch: Int) -> String {
        if key.hasPrefix("backbone.") {
            return "backbone." + NFKMLXResNetBackbone.remapReferenceKey(String(key.dropFirst("backbone.".count)))
        }
        if key.hasPrefix("aux_classifier.") {
            let parts = key.split(separator: ".").map(String.init)
            let tail = parts.dropFirst(2).joined(separator: ".")
            switch parts[1] {
            case "0": return "auxiliary.conv.conv.\(tail)"
            case "1": return "auxiliary.conv.norm.\(tail)"
            case "4": return "auxiliary.classifier.\(tail)"
            default: return key
            }
        }
        guard key.hasPrefix("classifier.") else { return key }
        let parts = key.split(separator: ".").map(String.init)
        let tail = { (dropped: Int) in parts[dropped...].joined(separator: ".") }
        switch parts[1] {
        case "0" where parts.count >= 5 && parts[2] == "convs":
            // The pooling branch opens with the pool itself, so its convolution and normalization sit
            // one slot later than every other branch's.
            let branch = Int(parts[3]) ?? 0
            let convSlot = branch == poolBranch ? "1" : "0"
            let name = parts[4] == convSlot ? "conv" : "norm"
            return branch == poolBranch ? "aspp.pool.\(name).\(tail(5))"
                                        : "aspp.convs.\(branch).\(name).\(tail(5))"
        case "0" where parts.count >= 4 && parts[2] == "project":
            return "aspp.project.\(parts[3] == "0" ? "conv" : "norm").\(tail(4))"
        case "1": return "head.conv.\(tail(2))"
        case "2": return "head.norm.\(tail(2))"
        case "4": return "classifier.\(tail(2))"
        default: return key
        }
    }

    /// Loads a safetensors checkpoint into `net`, transposing 4-D convolution weights from PyTorch's
    /// `[out, in, kH, kW]` to MLX's channels-last `[out, kH, kW, in]`.
    ///
    /// `retargeting` leaves both classifiers at their random initialization when the checkpoint's class
    /// count differs from `net`'s. MLX's `update(parameters:)` adopts a checkpoint's shapes wholesale, so
    /// loading them would silently restore the old class set.
    static func loadWeights(into net: NFKMLXDeepLabNet, from url: URL, retargeting: Bool = false) throws {
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: url)
        let raw = checkpoint.arrays
        let poolBranch = net.configuration.dilations.count + 1
        let mapped = raw.map { key, value in
            (remapReferenceKey(key, poolBranch: poolBranch),
             checkpoint.needsConvTranspose && value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        let classes = mapped.first { $0.0 == "classifier.weight" }?.1.dim(0)
        guard retargeting, let classes, classes != net.configuration.classCount else {
            try NFKMLXWeights.apply(mapped, to: net)
            return
        }
        let heads = ["classifier.", "auxiliary.classifier."]
        try NFKMLXWeights.apply(mapped.filter { key, _ in !heads.contains { key.hasPrefix($0) } }, to: net,
                                strict: false)
    }
}
