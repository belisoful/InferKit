import Foundation
import CoreGraphics
import InferKit
import MLX
import MLXNN

// The weight loader, the V-JEPA 2 video processor, mean-pooled feature extraction, an @objc directory
// factory, and an NFKInferenceBackend that embeds an image or a video clip.

extension NFKMLXVJEPA2Net {
    /// Loads the released `model.safetensors`, transposing the 5-D tubelet convolution weight from
    /// PyTorch's `[out, in, kT, kH, kW]` to MLX's channels-last `[out, kT, kH, kW, in]` and dropping the
    /// pretraining predictor. The module keys mirror an encoder release's `encoder.*`; a classification
    /// release nests the encoder under `vjepa2.` beside its `pooler.*` and `classifier.*`.
    public func loadWeights(fromDirectory directory: URL) throws {
        try loadWeights(fromDirectory: directory, leavingFresh: [])
    }

    /// Loads every parameter but those under `fresh` (module-name prefixes such as `classifier.`), which
    /// keep their initialization; the checkpoint's tensors under them are skipped. Every other parameter
    /// must be supplied.
    func loadWeights(fromDirectory directory: URL, leavingFresh fresh: [String]) throws {
        let url = directory.appendingPathComponent("model.safetensors")
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: url, reading: { key in
            !(key.hasPrefix("vjepa2.") ? String(key.dropFirst("vjepa2.".count)) : key).hasPrefix("predictor.")
        })
        let mapped = checkpoint.arrays.compactMap { key, value -> (String, MLXArray)? in
            let key = key.hasPrefix("vjepa2.") ? String(key.dropFirst("vjepa2.".count)) : key
            if key.hasPrefix("predictor.") { return nil }
            if key.hasSuffix("num_batches_tracked") { return nil }
            if fresh.contains(where: { key.hasPrefix($0) }) { return nil }
            if checkpoint.needsConvTranspose && value.ndim == 5 {
                return (key, value.transposed(0, 2, 3, 4, 1))
            }
            return (key, value)
        }
        guard !fresh.isEmpty else {
            try NFKMLXWeights.apply(mapped, to: self)
            return
        }
        let supplied = Set(mapped.map(\.0))
        let missing = parameters().flattened().map(\.0).filter { name in
            !supplied.contains(name) && !fresh.contains { name.hasPrefix($0) }
        }
        guard missing.isEmpty else {
            throw NFKMLXError.weightsMismatch("V-JEPA 2 checkpoint lacks \(missing.count) parameters, "
                                              + "starting with \(missing.prefix(3).joined(separator: ", "))")
        }
        let owned = Set(parameters().flattened().map(\.0))
        try NFKMLXWeights.apply(mapped.filter { owned.contains($0.0) }, to: self, strict: false)
    }
}

/// The V-JEPA 2 video processor: resize the shortest edge to the release's `shortest_edge` (292 for a
/// 256 crop, 438 for 384) by torchvision's 8-bit antialiased bilinear filter, the long side truncated as
/// transformers' `get_resize_output_image_size` truncates it, center-crop to `cropSize`, rescale to `0…1`,
/// and apply the ImageNet normalization. A clip is assembled as `[1, frames, cropSize, cropSize, 3]` in the NDHWC layout the
/// encoder's 3D convolution consumes.
public enum NFKMLXVJEPA2Processor {
    static let imageNetMean: [Float] = [0.485, 0.456, 0.406]
    static let imageNetStd: [Float] = [0.229, 0.224, 0.225]

    /// Resizes a single `[H, W, 3]` frame (already in `0…1`, read as 8-bit values) to a `cropSize × cropSize`
    /// center crop and normalizes it. The shortest edge is scaled to `shortestEdge` by torchvision's 8-bit
    /// antialiased bilinear resize (``resizedSize(height:width:shortestEdge:)``), then the center `cropSize`
    /// square is taken.
    static func normalizedFrame(_ frame: MLXArray, cropSize: Int, shortestEdge: Int) -> MLXArray {
        let (height, width) = (frame.dim(0), frame.dim(1))
        let size = resizedSize(height: height, width: width, shortestEdge: shortestEdge)
        let (newHeight, newWidth) = (max(cropSize, size.height), max(cropSize, size.width))
        let bytes = MLX.round(MLX.clip(frame * 255, min: 0, max: 255)).asType(.uint8).asArray(UInt8.self)
        let resized = newHeight == height && newWidth == width ? bytes
            : NFKMLXPILResample.resampled(bytes, width: width, height: height, toWidth: newWidth, toHeight: newHeight,
                                          filter: .bilinear, precision: .torchvision, channels: 3)
        let pixels = MLXArray(resized).asType(.float32).reshaped([newHeight, newWidth, 3]) / 255
        let top = (newHeight - cropSize) / 2
        let left = (newWidth - cropSize) / 2
        let cropped = pixels[top ..< (top + cropSize), left ..< (left + cropSize), 0...]
        let mean = MLXArray(imageNetMean).reshaped([1, 1, 3])
        let std = MLXArray(imageNetStd).reshaped([1, 1, 3])
        return (cropped - mean) / std
    }

    /// The `(height, width)` transformers' `get_resize_output_image_size` scales a frame to: the shorter side
    /// to `shortestEdge`, the longer side to `shortestEdge · long / short` truncated.
    static func resizedSize(height: Int, width: Int, shortestEdge: Int) -> (height: Int, width: Int) {
        guard height > 0, width > 0 else { return (shortestEdge, shortestEdge) }
        return height <= width
            ? (shortestEdge, Int(Double(shortestEdge) * Double(width) / Double(height)))
            : (Int(Double(shortestEdge) * Double(height) / Double(width)), shortestEdge)
    }

    /// Assembles a normalized clip `[1, frames, cropSize, cropSize, 3]` from raw `[H, W, 3]` frames in
    /// `0…1`. The clip is the first `frameCount` frames (``sampleIndices(available:want:tubeletSize:)``); a
    /// shorter clip is padded by repeating its last frame to a whole tubelet, matching the reference's frame
    /// duplication for still images.
    public static func clip(from frames: [MLXArray], frameCount: Int, cropSize: Int, tubeletSize: Int,
                            shortestEdge: Int? = nil) -> MLXArray {
        precondition(!frames.isEmpty, "a clip needs at least one frame")
        let indices = sampleIndices(available: frames.count, want: frameCount, tubeletSize: tubeletSize)
        let edge = shortestEdge ?? cropSize * 256 / 224
        let normalized = indices.map { normalizedFrame(frames[$0], cropSize: cropSize, shortestEdge: edge) }
        let stacked = MLX.stacked(normalized, axis: 0)                       // [T, cropSize, cropSize, 3]
        return stacked.reshaped([1, normalized.count, cropSize, cropSize, 3])
    }

    /// The frames a clip takes: the first `want` in order, as each release's model card reads its video
    /// (`np.arange(0, frames_per_clip)`), the last repeated to a whole tubelet where fewer are available. A
    /// single frame (a still image) is repeated to the tubelet size so the 3D convolution has a full tubelet.
    static func sampleIndices(available: Int, want: Int, tubeletSize: Int) -> [Int] {
        guard available > 0 else { return [] }
        var indices = Array(0 ..< max(min(want, available), 1))
        while indices.count % max(tubeletSize, 1) != 0 { indices.append(indices[indices.count - 1]) }
        return indices
    }
}

extension NFKMLXVJEPA2Net {
    /// A classification release's classes for `clip`, most confident first: the softmax of the class
    /// logits, labeled from the release's `id2label`. Empty for an encoder release.
    public func classifications(_ clip: MLXArray) -> [NFKClassification] {
        classifications(features: self(clip))
    }

    /// The ranked classes from already-computed encoder features `[1, tokens, hidden]`.
    func classifications(features: MLXArray) -> [NFKClassification] {
        guard let pooled = pooled(features), let classifier else { return [] }
        let probabilities = softmax(classifier(pooled)[0], axis: -1)
        eval(probabilities)
        return probabilities.asArray(Float.self).enumerated()
            .sorted { $0.element > $1.element }
            .map { NFKClassification(label: configuration.labels[$0.offset], classIndex: $0.offset,
                                     confidence: Double($0.element)) }
    }

    /// The clip-level embedding: the encoder's per-token features mean-pooled over the token axis, the
    /// pooling a retrieval or classification consumer applies to `get_vision_features`.
    public func embedding(_ clip: MLXArray) -> [Float] {
        embedding(features: self(clip))
    }

    /// The mean-pooled embedding of already-computed encoder features `[1, tokens, hidden]`.
    func embedding(features: MLXArray) -> [Float] {
        let pooled = features.mean(axis: 1)[0]                               // [hidden]
        eval(pooled)
        return pooled.asArray(Float.self)
    }
}

// MARK: - Factory

/// V-JEPA 2 (`facebook/vjepa2-*`, MIT), a self-supervised video ViT ported into `MLXNN` at reference
/// parity: the ViT-L, ViT-H, and ViT-g encoders, and the video-classification releases, whose attentive
/// pooler and classifier rank Something-Something v2 or Diving48 classes. Produces a mean-pooled feature
/// embedding from a video or image, and ranked classes from a classification release.
@objc(NFKMLXVJEPA2)
public final class NFKMLXVJEPA2: NSObject {
    @objc public static let modelName = "vjepa2-vitl-fpc64-256"
    static let requiredFiles = ["config.json"]
    static let optionalFiles = ["video_preprocessor_config.json"]
    static let weightFiles = ["model.safetensors"]

    /// Builds a backend from a released V-JEPA 2 directory (`model.safetensors` + `config.json`, and
    /// `video_preprocessor_config.json` when the release ships one). Run inference off the render thread.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> NFKMLXVJEPA2Backend {
        let net = try NFKMLXVJEPA2Net(configurationURL: directoryURL.appendingPathComponent("config.json"))
        try net.loadWeights(fromDirectory: directoryURL)
        return NFKMLXVJEPA2Backend(net: net, configuration: net.configuration)
    }

    /// The asynchronous form of the directory factory. Blocking work runs at user-initiated quality of
    /// service off the calling thread.
    @objc(backendWithDirectoryURL:completionHandler:)
    public static func backend(directoryURL: URL,
                               completionHandler: @escaping (NFKMLXVJEPA2Backend?, Error?) -> Void) {
        Task.detached(priority: .userInitiated) {
            do { completionHandler(try backend(directoryURL: directoryURL), nil) }
            catch { completionHandler(nil, error) }
        }
    }

    /// Downloads a release into the hub cache and builds the backend.
    ///
    /// @discussion The download fetches `config.json`, `video_preprocessor_config.json`, and
    /// `model.safetensors`; the repo's `original/model.pth` is not fetched. A file the cache already
    /// holds is not fetched again. The call blocks on the network; call it off the render thread. The
    /// public releases are the encoders `facebook/vjepa2-vitl-fpc64-256`, `-vith-fpc64-256`,
    /// `-vitg-fpc64-256`, and `-vitg-fpc64-384`, and the classifiers `-vitl-fpc16-256-ssv2`,
    /// `-vitl-fpc32-256-diving48`, `-vitg-fpc64-384-ssv2`, and `-vitg-fpc32-384-diving48`; none is gated.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> NFKMLXVJEPA2Backend {
        try NFKMLXBuildHolds.keeping {
            try backend(directoryURL: try NFKMLXReleaseDownload.directory(
                repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                required: requiredFiles, optional: optionalFiles, weights: weightFiles))
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:)``. The download and the
    /// build run at user-initiated quality of service off the calling thread.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping (NFKMLXVJEPA2Backend?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }
}

// MARK: - Backend

/// The V-JEPA 2 inference backend: a video (`NFKInputVideo`) or an image (`NFKInputImage`) in, a
/// mean-pooled feature embedding (`NFKOutputEmbedding`, `[NSNumber]`) out, and from a classification
/// release the ranked classes (`NFKOutputClassifications`, `NSArray<NFKClassification *>`) too.
@objc(NFKMLXVJEPA2Backend)
public final class NFKMLXVJEPA2Backend: NSObject, NFKInferenceBackend {
    private let holder: Holder
    private let frameCount: Int
    private let cropSize: Int
    private let tubeletSize: Int
    private let shortestEdge: Int

    final class Holder: @unchecked Sendable {
        let net: NFKMLXVJEPA2Net
        init(_ net: NFKMLXVJEPA2Net) { self.net = net }
    }

    /// The most frames decoded from a video clip, 900 by default. The backend decodes the clip's first frames
    /// up to the release's frames per clip (64 for an encoder release, 16 for a classifier), and at most
    /// `frameLimit` of them; the rest of the clip is not read.
    @objc public var frameLimit: Int = 900

    init(net: NFKMLXVJEPA2Net, configuration: NFKMLXVJEPA2Configuration) {
        self.holder = Holder(net)
        self.frameCount = configuration.framesPerClip
        self.cropSize = configuration.cropSize
        self.tubeletSize = configuration.tubeletSize
        self.shortestEdge = configuration.shortestEdge
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { NFKMLXVJEPA2.modelName }
    @objc public var supportedParameterKeys: Set<String> { [] }
    @objc public var supportedInputKeys: Set<String> { [NFKInputVideo, NFKInputImage] }

    /// The result keys the backend writes: the embedding, and the classes when the release carries a
    /// classifier head. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputEmbedding, NFKOutputClassifications] }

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
        let job = NFKInferenceJob()
        let holder = self.holder
        let frameCount = self.frameCount
        let cropSize = self.cropSize
        let tubeletSize = self.tubeletSize
        let shortestEdge = self.shortestEdge
        let frameLimit = self.frameLimit
        Task.detached(priority: .userInitiated) {
            do {
                let frames = try Self.frames(from: request, frameLimit: max(1, min(frameLimit, frameCount)))
                let clip = NFKMLXVJEPA2Processor.clip(from: frames, frameCount: frameCount, cropSize: cropSize,
                                                      tubeletSize: tubeletSize, shortestEdge: shortestEdge)
                let features = holder.net(clip)
                var outputs: [String: Any] = [NFKOutputEmbedding: holder.net.embedding(features: features).map { NSNumber(value: $0) }]
                if holder.net.classifies {
                    outputs[NFKOutputClassifications] = holder.net.classifications(features: features)
                }
                job.finish(with: NFKInferenceResult(outputs: outputs))
            } catch {
                job.finish(withError: error as NSError)
            }
        }
        return job
    }

    /// Decodes the request's video's first `frameLimit` frames into `[H, W, 3]` frames in `0…1`, or bridges a
    /// single image into a one-frame clip.
    private static func frames(from request: NFKInferenceRequest, frameLimit: Int) throws -> [MLXArray] {
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        if let asset = request.input(forKey: NFKInputVideo) as? NFKVideoAsset, let url = asset.fileURL {
            let clip = try NFKMLXVideoFile.read(url, frameLimit: frameLimit, truncating: true)
            return clip.frames.map { frame in
                let (bytes, width, height) = NFKMLXImageBridge.rgbaBytes(from: frame, colorSpace: colorSpace)
                return NFKMLXImageBridge.tensor(rgba: bytes, width: width, height: height, channels: 3)
            }
        }
        if let value = request.input(forKey: NFKInputImage) {
            return [try NFKMLXImageBridge.tensor(from: value, channels: 3, colorSpace: colorSpace)]
        }
        throw NFKMLXError.unsupportedInput
    }
}
