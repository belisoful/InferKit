//
//  NFKMLXGroundedSegmentation.swift
//  InferKitMLX
//
//  MIDI-3D's grounded segmentation (`scripts/grounding_sam.py`): Grounding DINO boxes what each phrase names, SAM
//  segments each box, the masks are refined to their largest outer polygon, and the detections paint a palette
//  label map in score order. The map is the segmentation MIDI-3D reads.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// One detection of a grounded segmentation: the phrase it answers, its score, its box in the image's pixels,
/// and its refined mask.
struct NFKMLXGroundedDetection {
    let phrase: Int
    let score: Float
    /// `xmin, ymin, xmax, ymax`, each truncated toward zero as the detection pipeline truncates them.
    let box: [Int]
    /// 255 inside the refined polygon, 0 elsewhere; all 0 where SAM's masks set no pixel.
    let mask: [UInt8]
}

/// Open-vocabulary segmentation as MIDI-3D's `scripts/grounding_sam.py` runs it: Grounding DINO with SAM ViT-B.
///
/// @discussion
/// - Grounding DINO runs once per phrase with a trailing period and keeps every query whose score exceeds the
///   threshold (0.3), most confident first. A box's corners scale to the image's pixels and truncate toward zero.
/// - SAM's processor resizes the image with Pillow's bilinear filter until its longer side is 1024, rescales by
///   1/255, normalizes with the ImageNet statistics, and pads the bottom and right with zeros. Each box scales
///   by the same ratios and prompts the mask decoder alone.
/// - Each box's three multimask logits resize to the 1024 square, crop to the resized image, and resize to the
///   image (PyTorch's CPU bilinear arithmetic); a pixel is in the mask where any of the three exceeds zero.
/// - A mask is replaced by its largest outer polygon, filled (`NFKMLXMaskPolygon`). The reference stops on
///   a mask with no pixel; here such a detection paints nothing.
/// - Detection k paints palette index k + 1 over its mask, later detections over earlier ones. Index 24 and
///   above are black, so at most 23 detections can show.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXGroundedSegmentation)
public final class NFKMLXGroundedSegmentation: NSObject {
    let detector: NFKMLXGroundingDINO
    let segmenter: NFKMLXSAMNet
    let resize = NFKMLXTorchBilinear.reference
    private let lock = NSLock()

    init(detector: NFKMLXGroundingDINO, segmenter: NFKMLXSAMNet) {
        self.detector = detector
        self.segmenter = segmenter
    }

    /// The registry name over the tiny detector, the one MIDI-3D's demo loads. Introduced in InferKit 0.4.0.
    @objc public static let modelName = "grounded-sam"
    /// The registry name over the base detector, the script's command-line default. Introduced in InferKit 0.4.0.
    @objc public static let baseModelName = "grounded-sam-base"
    /// The segmenter's repository. Introduced in InferKit 0.4.0.
    @objc public static let segmenterRepo = "facebook/sam-vit-base"
    /// The segmenter's pinned revision. Introduced in InferKit 0.4.0.
    @objc public static let segmenterRevision = "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f"
    /// The score a detection exceeds where the request names none.
    static let defaultThreshold: Float = 0.3
    /// The segmenter's input square.
    static let segmenterSide = 1024

    /// The registry name over a detector variant: ``modelName`` or ``baseModelName``. Introduced in InferKit 0.4.0.
    @objc public static func modelName(variant: NFKMLXGroundingDINOVariant) -> String {
        variant == .base ? baseModelName : modelName
    }

    // MARK: Palette

    /// The script's 24 palette colors; every later index is black.
    static let palette: [(UInt8, UInt8, UInt8)] = [
        (0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255), (128, 0, 0),
        (0, 128, 0), (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128), (64, 0, 0), (0, 64, 0), (0, 0, 64),
        (64, 64, 0), (64, 0, 64), (0, 64, 64), (192, 192, 192), (128, 128, 128), (255, 165, 0), (75, 0, 130),
        (238, 130, 238),
    ]

    /// The color of a palette index.
    static func color(_ index: UInt8) -> (UInt8, UInt8, UInt8) {
        Int(index) < palette.count ? palette[Int(index)] : (0, 0, 0)
    }

    // MARK: Stages

    /// The detections of `phrases`, most confident first, with their pixel boxes and no masks yet.
    func detections(rgb: [UInt8], width: Int, height: Int, phrases: [String], threshold: Float,
                    cancelled: () -> Bool) -> [(phrase: Int, score: Float, box: [Int])] {
        let pixels = NFKMLXGroundingDINOImageProcessing.pixels(rgb: rgb, width: width, height: height)
        let size = [Float(width), Float(height), Float(width), Float(height)]
        return detector.detect(pixels: pixels, phrases: phrases, threshold: threshold, cancelled: cancelled).map { entry in
            (entry.phrase, entry.found.score, (0 ..< 4).map { Int(entry.found.corners[$0] * size[$0]) })
        }
    }

    /// SAM's processor output: the normalized, padded `[1, 1024, 1024, 3]` input and the resized image's size.
    static func segmenterPixels(rgb: [UInt8], width: Int, height: Int) -> (pixels: MLXArray, height: Int, width: Int) {
        let side = segmenterSide
        let fitted = NFKMLXSAMHolder.preprocessSize(height: height, width: width, longest: side)
        let resized = fitted.width == width && fitted.height == height ? rgb
            : NFKMLXPillowLanczos.resize(rgb, width: width, height: height, outWidth: fitted.width, outHeight: fitted.height,
                                         channels: 3, filter: .bilinear)
        let mean: [Float] = [0.485, 0.456, 0.406], deviation: [Float] = [0.229, 0.224, 0.225]
        var values = [Float](repeating: 0, count: side * side * 3)
        for y in 0 ..< fitted.height {
            for x in 0 ..< fitted.width {
                for channel in 0 ..< 3 {
                    let scaled = Float(Double(resized[(y * fitted.width + x) * 3 + channel]) * 0.00392156862745098)
                    values[(y * side + x) * 3 + channel] = (scaled - mean[channel]) / deviation[channel]
                }
            }
        }
        return (MLXArray(values, [1, side, side, 3]), fitted.height, fitted.width)
    }

    /// A pixel box in the segmenter's input square, scaled in float64 and rounded once, as the processor does.
    static func segmenterBox(_ box: [Int], width: Int, height: Int, fittedWidth: Int, fittedHeight: Int) -> (Float, Float, Float, Float) {
        let (x, y) = (Double(fittedWidth) / Double(width), Double(fittedHeight) / Double(height))
        return (Float(Double(box[0]) * x), Float(Double(box[1]) * y), Float(Double(box[2]) * x), Float(Double(box[3]) * y))
    }

    /// The union of a box's three mask logits `[3, 256, 256]` resized to the image: 1 where any exceeds zero.
    func unionMask(_ logits: [Float], grid: Int, fittedHeight: Int, fittedWidth: Int, width: Int, height: Int) -> [UInt8] {
        Self.union(Self.resizedLogits(logits, grid: grid, fittedHeight: fittedHeight, fittedWidth: fittedWidth, width: width,
                                      height: height, resize: resize), planes: 3)
    }

    /// Planes of a mask's logits, each 1 where any of the planes exceeds zero.
    static func union(_ planes: [Float], planes count: Int) -> [UInt8] {
        let size = planes.count / count
        return (0 ..< size).map { pixel in (0 ..< count).contains { planes[$0 * size + pixel] > 0 } ? 1 : 0 }
    }

    /// A box's three mask logits `[3, grid, grid]` resized to the 1024 square, cropped to the resized image, and
    /// resized to the image, `[3, height, width]`.
    static func resizedLogits(_ logits: [Float], grid: Int, fittedHeight: Int, fittedWidth: Int, width: Int, height: Int,
                              resize: NFKMLXTorchBilinear = .reference) -> [Float] {
        let side = segmenterSide
        let square = resize.resized(logits, planes: 3, height: grid, width: grid, toHeight: side, toWidth: side)
        var cropped = [Float](repeating: 0, count: 3 * fittedHeight * fittedWidth)
        for plane in 0 ..< 3 {
            for y in 0 ..< fittedHeight {
                let from = (plane * side + y) * side, to = (plane * fittedHeight + y) * fittedWidth
                cropped[to ..< to + fittedWidth] = square[from ..< from + fittedWidth]
            }
        }
        return resize.resized(cropped, planes: 3, height: fittedHeight, width: fittedWidth, toHeight: height, toWidth: width)
    }

    /// The detections of `phrases` with their refined masks, most confident first.
    func segmented(rgb: [UInt8], width: Int, height: Int, phrases: [String], threshold: Float,
                   cancelled: () -> Bool = { false }) throws -> [NFKMLXGroundedDetection] {
        let found = detections(rgb: rgb, width: width, height: height, phrases: phrases, threshold: threshold, cancelled: cancelled)
        guard !found.isEmpty, !cancelled() else {
            return []
        }
        let prepared = Self.segmenterPixels(rgb: rgb, width: width, height: height)
        let context = segmenter.boxContext(prepared.pixels)
        var results = [NFKMLXGroundedDetection]()
        for entry in found {
            if cancelled() {
                return []
            }
            let box = Self.segmenterBox(entry.box, width: width, height: height, fittedWidth: prepared.width,
                                        fittedHeight: prepared.height)
            let logits = segmenter.multimaskLogits(context, box: box)
            let grid = logits.dim(1)
            let planes = logits[0].transposed(2, 0, 1).asType(.float32)
            eval(planes)
            let union = unionMask(planes.asArray(Float.self), grid: grid, fittedHeight: prepared.height,
                                  fittedWidth: prepared.width, width: width, height: height)
            let mask = NFKMLXMaskPolygon.refined(union, width: width, height: height)
                ?? [UInt8](repeating: 0, count: width * height)
            results.append(NFKMLXGroundedDetection(phrase: entry.phrase, score: entry.score, box: entry.box, mask: mask))
        }
        return results
    }

    /// The palette indices the detections paint, detection k as k + 1 in order. Detections past 255 paint nothing.
    static func labelIndices(_ detections: [NFKMLXGroundedDetection], width: Int, height: Int) -> [UInt8] {
        var indices = [UInt8](repeating: 0, count: width * height)
        for (order, detection) in detections.prefix(255).enumerated() {
            for pixel in indices.indices where detection.mask[pixel] > 0 {
                indices[pixel] = UInt8(order + 1)
            }
        }
        return indices
    }

    /// The label map's palette colors as RGB bytes.
    static func labelColors(_ indices: [UInt8]) -> [UInt8] {
        var rgb = [UInt8](repeating: 0, count: indices.count * 3)
        for (pixel, index) in indices.enumerated() {
            let (r, g, b) = color(index)
            (rgb[pixel * 3], rgb[pixel * 3 + 1], rgb[pixel * 3 + 2]) = (r, g, b)
        }
        return rgb
    }

    /// The label map's luminance as MIDI-3D reads it (Pillow's `L`): the objects in ascending order of the
    /// value of each detection's color.
    static func labelLuminance(_ indices: [UInt8]) -> [UInt8] {
        NFKMLXMIDI3DFactory.luminance(labelColors(indices))
    }

    /// An 8-bit RGB `CGImage` of the label map, in sRGB.
    static func labelImage(_ indices: [UInt8], width: Int, height: Int) throws -> CGImage {
        let rgb = labelColors(indices)
        guard let provider = CGDataProvider(data: Data(rgb) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: width * 3,
                                  space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
            throw NFKMLXError.noOutput
        }
        return image
    }

    /// The phrases of a prompt as the script splits them: an `NSArray` of strings, or one string split at commas.
    /// Blank phrases are dropped.
    static func phrases(_ value: Any?) throws -> [String] {
        let phrases: [String]
        if let list = value as? [String] {
            phrases = list
        } else if let text = value as? String {
            phrases = text.split(separator: ",", omittingEmptySubsequences: false).map(String.init)
        } else {
            throw NFKMLXError.unsupportedInput
        }
        let kept = phrases.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        guard !kept.isEmpty else {
            throw NFKMLXError.unsupportedInput
        }
        return kept
    }

    /// The label map MIDI-3D reads for `phrases` in an RGB image: each pixel's luminance.
    func luminanceLabels(rgb: [UInt8], width: Int, height: Int, phrases: [String], threshold: Float = defaultThreshold) throws -> [UInt8] {
        try lock.withLock {
            let detections = try segmented(rgb: rgb, width: width, height: height, phrases: phrases, threshold: threshold)
            return Self.labelLuminance(Self.labelIndices(detections, width: width, height: height))
        }
    }

    // MARK: Backend

    /// The segmentation behind the InferKit contract.
    ///
    /// @discussion The backend reads a `CGImage` or texture under `NFKInputImage` and the phrases under
    /// `NFKInputPrompt`, as an array of strings or as one string split at commas. It returns the label map under
    /// `NFKOutputMask`, an RGB image of the input's size painted in the script's palette, which MIDI-3D reads as
    /// its segmentation, and each detection under `NFKOutputDetections` as an `NFKDetection` labeled with its
    /// phrase, its `classIndex` the phrase's position, and its pixel box in `0...1` of the image.
    /// ``NFKMLXGroundingDINOParameterKey/boxThreshold`` sets the score a detection exceeds (0.3 when absent).
    /// Introduced in InferKit 0.4.0.
    @objc public func inferenceBackend() -> any NFKInferenceBackend {
        let identifier = detector.net.configuration == .base ? Self.baseModelName : Self.modelName
        return NFKMLXGenerationBackend(identifier: identifier, inputKeys: [NFKInputImage, NFKInputPrompt],
                                       parameterKeys: [NFKMLXGroundingDINOParameterKey.boxThreshold],
                                       outputKeys: [NFKOutputMask, NFKOutputDetections]) { [self] request, job in
            let phrases = try Self.phrases(request.input(forKey: NFKInputPrompt))
            guard let value = request.input(forKey: NFKInputImage) else { throw NFKMLXError.unsupportedInput }
            let rgb = try NFKMLXImageBridge.rgbBytes(from: value, colorSpace: CGColorSpaceCreateDeviceRGB())
            let threshold = NFKMLXGenerationBackend.number(request, NFKMLXGroundingDINOParameterKey.boxThreshold)?.floatValue
                ?? Self.defaultThreshold
            job.reportProgress(0)
            let detections = try lock.withLock {
                try segmented(rgb: rgb.bytes, width: rgb.width, height: rgb.height, phrases: phrases, threshold: threshold) {
                    job.status == .cancelled
                }
            }
            if job.status == .cancelled { return nil }
            let indices = Self.labelIndices(detections, width: rgb.width, height: rgb.height)
            let (width, height) = (CGFloat(rgb.width), CGFloat(rgb.height))
            let boxes = detections.map { detection -> NFKDetection in
                let box = detection.box.map(CGFloat.init)
                let (minX, minY) = (min(max(box[0] / width, 0), 1), min(max(box[1] / height, 0), 1))
                let (maxX, maxY) = (min(max(box[2] / width, 0), 1), min(max(box[3] / height, 0), 1))
                return NFKDetection(label: phrases[detection.phrase], classIndex: detection.phrase,
                                    confidence: Double(detection.score),
                                    boundingBox: CGRect(x: minX, y: minY, width: max(maxX - minX, 0), height: max(maxY - minY, 0)))
            }
            job.reportProgress(1)
            return NFKInferenceResult(outputs: [NFKOutputMask: try Self.labelImage(indices, width: rgb.width, height: rgb.height),
                                                NFKOutputDetections: boxes])
        }
    }

    // MARK: Factories

    /// The segmentation from a Grounding DINO release directory and a transformers SAM release directory
    /// (`config.json` and `model.safetensors`, as `facebook/sam-vit-base` serves them), at float32.
    /// Introduced in InferKit 0.4.0.
    @objc(segmentationWithDetectorDirectoryURL:segmenterDirectoryURL:error:)
    public static func segmentation(detectorDirectoryURL: URL, segmenterDirectoryURL: URL) throws -> NFKMLXGroundedSegmentation {
        NFKMLXGroundedSegmentation(detector: try NFKMLXGroundingDINO.load(directoryURL: detectorDirectoryURL),
                                   segmenter: try NFKMLXSAM.net(transformersDirectoryURL: segmenterDirectoryURL))
    }

    /// The segmentation with a fine-tuned detector: the Grounding DINO release directory with the weights its
    /// recipe saved (`NFKMLXGroundingDINO.save(to:)`), and a transformers SAM release directory. Introduced in
    /// InferKit 0.4.0.
    @objc(segmentationWithDetectorDirectoryURL:detectorWeightsURL:segmenterDirectoryURL:error:)
    public static func segmentation(detectorDirectoryURL: URL, detectorWeightsURL: URL,
                                    segmenterDirectoryURL: URL) throws -> NFKMLXGroundedSegmentation {
        NFKMLXGroundedSegmentation(detector: try NFKMLXGroundingDINO.model(directoryURL: detectorDirectoryURL,
                                                                           weightsURL: detectorWeightsURL),
                                   segmenter: try NFKMLXSAM.net(transformersDirectoryURL: segmenterDirectoryURL))
    }

    /// ``segmentation(detectorDirectoryURL:segmenterDirectoryURL:)`` behind the InferKit contract.
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithDetectorDirectoryURL:segmenterDirectoryURL:error:)
    public static func backend(detectorDirectoryURL: URL, segmenterDirectoryURL: URL) throws -> any NFKInferenceBackend {
        try segmentation(detectorDirectoryURL: detectorDirectoryURL, segmenterDirectoryURL: segmenterDirectoryURL).inferenceBackend()
    }

    /// The files the segmenter's download fetches.
    static let segmenterComponents = [NFKMLXReleaseComponent(required: ["config.json"], optional: ["preprocessor_config.json"],
                                                             weights: ["model.safetensors"])]

    /// Downloads the segmenter at its pinned revision into `cacheDirectoryURL` (nil for the default cache).
    static func downloadedSegmenter(cacheDirectoryURL: URL?) throws -> URL {
        try NFKMLXReleaseDownload.directory(repo: segmenterRepo, revision: segmenterRevision, cacheDirectoryURL: cacheDirectoryURL,
                                            components: segmenterComponents)
    }

    /// Downloads the detector variant and the segmenter into `cacheDirectoryURL` (nil for the default cache) and
    /// builds the segmentation. A file already in the cache is not fetched again. The call blocks on the network,
    /// so run it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(segmentationWithVariant:cacheDirectoryURL:error:)
    public static func segmentation(variant: NFKMLXGroundingDINOVariant, cacheDirectoryURL: URL?) throws -> NFKMLXGroundedSegmentation {
        try NFKMLXBuildHolds.keeping {
            let detector = try NFKMLXReleaseDownload.directory(repo: NFKMLXGroundingDINO.releaseRepo(variant: variant), revision: nil,
                                                               cacheDirectoryURL: cacheDirectoryURL,
                                                               components: NFKMLXGroundingDINO.releaseComponents)
            return try segmentation(detectorDirectoryURL: detector,
                                    segmenterDirectoryURL: try downloadedSegmenter(cacheDirectoryURL: cacheDirectoryURL))
        }
    }

    /// ``segmentation(variant:cacheDirectoryURL:)`` behind the InferKit contract. Introduced in InferKit 0.4.0.
    @objc(backendWithVariant:cacheDirectoryURL:error:)
    public static func backend(variant: NFKMLXGroundingDINOVariant, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try segmentation(variant: variant, cacheDirectoryURL: cacheDirectoryURL).inferenceBackend()
    }

    /// The asynchronous form of ``backend(variant:cacheDirectoryURL:)``. The handler runs on a background queue.
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithVariant:cacheDirectoryURL:completionHandler:)
    public static func backend(variant: NFKMLXGroundingDINOVariant, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(variant: variant, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Registers ``modelName`` and ``baseModelName``. The registry's URL is the detector's release directory; the
    /// segmenter comes from the cache, downloaded when missing. Introduced in InferKit 0.4.0.
    @objc public static func register() {
        for name in [modelName, baseModelName] {
            NFKMLXGenerationBackend.registerDirectoryModel(name) { directory in
                try backend(detectorDirectoryURL: directory, segmenterDirectoryURL: try downloadedSegmenter(cacheDirectoryURL: nil))
            }
        }
    }
}
