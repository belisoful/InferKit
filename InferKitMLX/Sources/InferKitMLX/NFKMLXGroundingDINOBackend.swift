//
//  NFKMLXGroundingDINOBackend.swift
//  InferKitMLX
//
//  Grounding DINO behind the InferKit contract: an image and a list of phrases in, every box a phrase
//  names out. The file holds the BERT tokenizer, the release processor's resize and normalization, the
//  public model type, and its factories.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

// MARK: - Tokenizer

/// BERT's uncased WordPiece tokenizer as the release's `tokenizer.json` configures it: text cleaning,
/// spaced CJK characters, lowercasing with accents stripped, whitespace and punctuation splitting, and a
/// greedy longest-match WordPiece with `##` continuations, framed by `[CLS]` and `[SEP]`.
struct NFKMLXGroundingDINOTokenizer {
    let vocabulary: [String: Int]
    let unknown: Int
    let classify: Int
    let separator: Int

    init(vocabularyURL: URL) throws {
        let text = try String(contentsOf: vocabularyURL, encoding: .utf8)
        var vocabulary = [String: Int]()
        for (index, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
            let token = String(line.hasSuffix("\r") ? line.dropLast() : line)
            if !token.isEmpty, vocabulary[token] == nil {
                vocabulary[token] = index
            }
        }
        guard let unknown = vocabulary["[UNK]"], let classify = vocabulary["[CLS]"],
              let separator = vocabulary["[SEP]"] else {
            throw NFKMLXError.unsupportedConfiguration("vocab.txt lacks [UNK], [CLS], or [SEP]")
        }
        self.vocabulary = vocabulary
        self.unknown = unknown
        self.classify = classify
        self.separator = separator
    }

    /// The ids of `text` between `[CLS]` and `[SEP]`.
    func encode(_ text: String) -> [Int] {
        [classify] + Self.words(text).flatMap(pieces) + [separator]
    }

    /// The normalized, pre-tokenized words of `text`.
    static func words(_ text: String) -> [String] {
        var cleaned = ""
        for scalar in text.unicodeScalars {
            if scalar.value == 0 || scalar.value == 0xFFFD || isControl(scalar) {
                continue
            }
            if isWhitespace(scalar) {
                cleaned.unicodeScalars.append(" ")
            } else if isCJK(scalar) {
                cleaned += " \(Character(scalar)) "
            } else {
                cleaned.unicodeScalars.append(scalar)
            }
        }
        let lowered = cleaned.lowercased().decomposedStringWithCanonicalMapping
        var words = [String]()
        var current = String.UnicodeScalarView()
        func flush() {
            if !current.isEmpty {
                words.append(String(current))
                current = String.UnicodeScalarView()
            }
        }
        for scalar in lowered.unicodeScalars where scalar.properties.generalCategory != .nonspacingMark {
            if isWhitespace(scalar) {
                flush()
            } else if isPunctuation(scalar) {
                flush()
                words.append(String(Character(scalar)))
            } else {
                current.append(scalar)
            }
        }
        flush()
        return words
    }

    /// The greedy longest-match pieces of one word, or `[UNK]` when the word has no segmentation.
    func pieces(_ word: String) -> [Int] {
        let characters = Array(word)
        guard characters.count <= 100 else { return [unknown] }
        var ids = [Int]()
        var start = 0
        while start < characters.count {
            var end = characters.count
            var found: Int?
            while start < end {
                let piece = (start > 0 ? "##" : "") + String(characters[start ..< end])
                if let id = vocabulary[piece] {
                    found = id
                    break
                }
                end -= 1
            }
            guard let found else { return [unknown] }
            ids.append(found)
            start = end
        }
        return ids
    }

    static func isWhitespace(_ scalar: Unicode.Scalar) -> Bool {
        scalar == " " || scalar == "\t" || scalar == "\n" || scalar == "\r"
            || scalar.properties.generalCategory == .spaceSeparator
    }

    static func isControl(_ scalar: Unicode.Scalar) -> Bool {
        if scalar == "\t" || scalar == "\n" || scalar == "\r" {
            return false
        }
        switch scalar.properties.generalCategory {
        case .control, .format, .privateUse, .surrogate, .unassigned: return true
        default: return false
        }
    }

    static func isPunctuation(_ scalar: Unicode.Scalar) -> Bool {
        let value = scalar.value
        if (33 ... 47).contains(value) || (58 ... 64).contains(value) || (91 ... 96).contains(value)
            || (123 ... 126).contains(value) {
            return true
        }
        switch scalar.properties.generalCategory {
        case .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation, .initialPunctuation,
             .finalPunctuation, .otherPunctuation:
            return true
        default:
            return false
        }
    }

    static func isCJK(_ scalar: Unicode.Scalar) -> Bool {
        let ranges: [ClosedRange<UInt32>] = [0x4E00 ... 0x9FFF, 0x3400 ... 0x4DBF, 0x20000 ... 0x2A6DF,
                                             0x2A700 ... 0x2B73F, 0x2B740 ... 0x2B81F, 0x2B820 ... 0x2CEAF,
                                             0xF900 ... 0xFAFF, 0x2F800 ... 0x2FA1F]
        return ranges.contains { $0.contains(scalar.value) }
    }
}

// MARK: - Image processing

/// The release processor's image path: the shorter side to 800 and the longer to at most 1333 by
/// Pillow's bilinear filter on the 8-bit image, then rescaling by 1/255 and ImageNet normalization.
enum NFKMLXGroundingDINOImageProcessing {
    static let mean: [Float] = [0.485, 0.456, 0.406]
    static let deviation: [Float] = [0.229, 0.224, 0.225]

    /// `get_size_with_aspect_ratio` for `(width, height)`, returning the resized `(width, height)`.
    static func resizedSize(width: Int, height: Int, shortest: Int = 800, longest: Int = 1333) -> (width: Int, height: Int) {
        var size = shortest
        var raw: Double?
        let (small, large) = (Double(min(width, height)), Double(max(width, height)))
        if large / small * Double(size) > Double(longest) {
            raw = Double(longest) * small / large
            size = Int(raw!.rounded(.toNearestOrEven))
        }
        if (height <= width && height == size) || (width <= height && width == size) {
            return (width, height)
        }
        if width < height {
            return (size, Int((raw ?? Double(size)) * Double(height) / Double(width)))
        }
        return (Int((raw ?? Double(size)) * Double(width) / Double(height)), size)
    }

    /// The image's 8-bit RGB bytes. A transparent pixel keeps its stored color, as `convert("RGB")` keeps it.
    static func rgbBytes(from value: Any) throws -> (bytes: [UInt8], width: Int, height: Int) {
        try NFKMLXImageBridge.rgbBytes(from: value, opaque: .stored, colorSpace: CGColorSpaceCreateDeviceRGB())
    }

    /// Refuses an image so narrow that its shorter side rounds to nothing once its longer side is `longest`.
    static func verifyShape(width: Int, height: Int, longest: Int = 1333) throws {
        let target = resizedSize(width: width, height: height, longest: longest)
        guard target.width > 0, target.height > 0 else {
            let minimum = max(width, height) / (2 * longest) + 1
            throw NFKMLXError.unsupportedConfiguration(
                "Grounding DINO fits an image's longer side to \(longest) pixels, so the shorter side of a \(width) × "
                    + "\(height) image must be at least \(minimum) pixels")
        }
    }

    /// The normalized pixels `[1, H, W, 3]` of an RGB byte image.
    static func pixels(rgb: [UInt8], width: Int, height: Int) -> MLXArray {
        let target = resizedSize(width: width, height: height)
        let resized = NFKMLXPillowLanczos.resize(rgb, width: width, height: height, outWidth: target.width,
                                                 outHeight: target.height, channels: 3, filter: .bilinear)
        var values = [Float](repeating: 0, count: resized.count)
        for index in resized.indices {
            let channel = index % 3
            let scaled = Float(Double(resized[index]) * 0.00392156862745098)
            values[index] = (scaled - mean[channel]) / deviation[channel]
        }
        return MLXArray(values, [1, target.height, target.width, 3])
    }
}

// MARK: - Public model

/// The Grounding DINO release to build.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXGroundingDINOVariant)
public enum NFKMLXGroundingDINOVariant: Int {
    /// `IDEA-Research/grounding-dino-tiny`: Swin-T, 172 M parameters.
    case tiny
    /// `IDEA-Research/grounding-dino-base`: Swin-B, 233 M parameters.
    case base
}

/// The request parameters a Grounding DINO backend reads beyond the core keys.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXGroundingDINOParameterKey)
public final class NFKMLXGroundingDINOParameterKey: NSObject {
    /// The score a box must exceed, as an `NSNumber` in `0...1` (default 0.3). A box's score is the
    /// sigmoid of its largest logit over the phrase's tokens. Introduced in InferKit 0.4.0.
    @objc public static let boxThreshold = "NFKMLXParameterGroundingDINOBoxThreshold"
}

/// A loaded Grounding DINO detector: an open-vocabulary detector that boxes what a phrase names.
///
/// @discussion Each phrase runs its own pass over image features computed once, which is how the
/// transformers zero-shot detection pipeline runs a list of labels. A phrase is sent with a trailing
/// period, as the release's processor expects. Introduced in InferKit 0.4.0.
@objc(NFKMLXGroundingDINO)
public final class NFKMLXGroundingDINO: NSObject {
    /// The network, for a consumer's own training loop or forward.
    public let net: NFKMLXGroundingDINONet
    let tokenizer: NFKMLXGroundingDINOTokenizer

    init(net: NFKMLXGroundingDINONet, tokenizer: NFKMLXGroundingDINOTokenizer) {
        self.net = net
        self.tokenizer = tokenizer
    }

    /// The registry name of the tiny release. Introduced in InferKit 0.4.0.
    @objc public static let tinyModelName = "grounding-dino-tiny"
    /// The registry name of the base release. Introduced in InferKit 0.4.0.
    @objc public static let baseModelName = "grounding-dino-base"

    /// The Hugging Face repository a variant downloads from. Introduced in InferKit 0.4.0.
    /// The registry name of a variant: ``tinyModelName`` or ``baseModelName``.
    @objc public static func modelName(variant: NFKMLXGroundingDINOVariant) -> String {
        variant == .base ? baseModelName : tinyModelName
    }

    @objc public static func releaseRepo(variant: NFKMLXGroundingDINOVariant) -> String {
        variant == .tiny ? "IDEA-Research/grounding-dino-tiny" : "IDEA-Research/grounding-dino-base"
    }

    /// The configuration a variant builds.
    static func configuration(_ variant: NFKMLXGroundingDINOVariant) -> NFKMLXGroundingDINOConfiguration {
        variant == .tiny ? .tiny : .base
    }

    /// The phrase as the processor receives it: trimmed, with a trailing period.
    static func query(_ phrase: String) -> String {
        let trimmed = phrase.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.hasSuffix(".") ? trimmed : trimmed + "."
    }

    /// The prepared text of a phrase.
    func text(_ phrase: String) -> NFKMLXGroundingDINOText {
        NFKMLXGroundingDINOText(ids: tokenizer.encode(Self.query(phrase)), maxLength: net.configuration.maxTextLength)
    }

    /// Reads a release directory: `config.json`, `model.safetensors`, and `vocab.txt`.
    static func load(directoryURL: URL) throws -> NFKMLXGroundingDINO {
        let configuration = try NFKMLXGroundingDINOConfiguration.read(
            configURL: directoryURL.appendingPathComponent("config.json"))
        for (file, verify) in [("preprocessor_config.json", NFKMLXGroundingDINOConfiguration.verifyProcessor(json:)),
                               ("tokenizer_config.json", NFKMLXGroundingDINOConfiguration.verifyTokenizer(json:))] {
            let url = directoryURL.appendingPathComponent(file)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
                throw NFKMLXError.unsupportedConfiguration("Grounding DINO's \(file) is not an object")
            }
            try verify(json)
        }
        let net = NFKMLXGroundingDINONet(configuration)
        try net.load(weightsURL: directoryURL.appendingPathComponent("model.safetensors"))
        let tokenizer = try NFKMLXGroundingDINOTokenizer(vocabularyURL: directoryURL.appendingPathComponent("vocab.txt"))
        return NFKMLXGroundingDINO(net: net, tokenizer: tokenizer)
    }

    /// One phrase's boxes above `threshold`, in normalized corners, with their scores and query indices.
    struct Found {
        let query: Int
        let score: Float
        let corners: [Float]
    }

    /// Every box of every phrase above `threshold`, as the zero-shot pipeline orders them: by score,
    /// highest first, ties keeping phrase and query order.
    func detect(pixels: MLXArray, phrases: [String], threshold: Float,
                cancelled: () -> Bool = { false }) -> [(phrase: Int, found: Found)] {
        let image = net.imageFeatures(pixels)
        var results = [(phrase: Int, found: Found)]()
        for (index, phrase) in phrases.enumerated() {
            if cancelled() {
                break
            }
            let output = net.detect(image, text: text(phrase))
            let scores = sigmoid(output.logits.max(axis: -1))
            let boxes = output.boxes
            eval(scores, boxes)
            let scoreValues = scores.asArray(Float.self)
            let boxValues = boxes.asArray(Float.self)
            for query in scoreValues.indices where scoreValues[query] > threshold {
                let (cx, cy, w, h) = (boxValues[query * 4], boxValues[query * 4 + 1], boxValues[query * 4 + 2],
                                      boxValues[query * 4 + 3])
                let corners = [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h]
                results.append((index, Found(query: query, score: scoreValues[query], corners: corners)))
            }
            NFKMLXGPU.clearCache()
        }
        return results.enumerated().sorted {
            $0.element.found.score != $1.element.found.score
                ? $0.element.found.score > $1.element.found.score : $0.offset < $1.offset
        }.map(\.element)
    }

    /// The request inputs the backend reads.
    static let backendInputKeys: Set<String> = [NFKInputImage, NFKInputPrompt]

    /// The phrases of a prompt: an `NSArray` of strings, or one string whose phrases end at periods.
    static func phrases(_ request: NFKInferenceRequest) throws -> [String] {
        let value = request.input(forKey: NFKInputPrompt)
        let phrases: [String]
        if let list = value as? [String] {
            phrases = list
        } else if let text = value as? String {
            phrases = text.split(separator: ".").map(String.init)
        } else {
            throw NFKMLXError.unsupportedInput
        }
        let cleaned = phrases.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        guard !cleaned.isEmpty else { throw NFKMLXError.unsupportedInput }
        return cleaned
    }

    /// The model behind the InferKit contract.
    ///
    /// @discussion The backend reads a `CGImage` or texture under `NFKInputImage` and the phrases under
    /// `NFKInputPrompt`, as an array of strings or as one string whose phrases end at periods. It
    /// returns each box whose score exceeds ``NFKMLXGroundingDINOParameterKey/boxThreshold`` as an
    /// `NFKDetection` under `NFKOutputDetections`, labeled with its phrase, its `classIndex` the phrase's
    /// position, and its box in `0...1` of the input image, most confident first.
    func inferenceBackend(identifier: String) -> any NFKInferenceBackend {
        NFKMLXGenerationBackend(identifier: identifier, inputKeys: Self.backendInputKeys,
                                parameterKeys: [NFKMLXGroundingDINOParameterKey.boxThreshold],
                                outputKeys: [NFKOutputDetections]) { [self] request, job in
            let phrases = try Self.phrases(request)
            guard let value = request.input(forKey: NFKInputImage) else { throw NFKMLXError.unsupportedInput }
            let rgb = try NFKMLXGroundingDINOImageProcessing.rgbBytes(from: value)
            try NFKMLXGroundingDINOImageProcessing.verifyShape(width: rgb.width, height: rgb.height)
            let threshold = try NFKMLXDetectionParameterKey.finiteThreshold(
                request, NFKMLXGroundingDINOParameterKey.boxThreshold, default: 0.3)
            job.reportProgress(0)
            let found = detect(pixels: NFKMLXGroundingDINOImageProcessing.pixels(rgb: rgb.bytes, width: rgb.width,
                                                                                  height: rgb.height),
                               phrases: phrases, threshold: threshold) { job.status == .cancelled }
            if job.status == .cancelled { return nil }
            let detections = found.map { entry -> NFKDetection in
                func coordinate(_ index: Int) -> CGFloat { CGFloat(min(max(entry.found.corners[index], 0), 1)) }
                let (minX, minY, maxX, maxY) = (coordinate(0), coordinate(1), coordinate(2), coordinate(3))
                return NFKDetection(label: phrases[entry.phrase], classIndex: entry.phrase,
                                    confidence: Double(entry.found.score),
                                    boundingBox: CGRect(x: minX, y: minY, width: max(maxX - minX, 0),
                                                        height: max(maxY - minY, 0)))
            }
            job.reportProgress(1)
            return NFKInferenceResult(outputs: [NFKOutputDetections: detections])
        }
    }

    /// Builds the detector from a release directory, which holds `config.json`, the transformers
    /// `model.safetensors`, and `vocab.txt`, and returns it behind the InferKit contract.
    ///
    /// @discussion The configuration names the variant, so one factory reads either release. The tiny
    /// release is 689 MB and the base release 933 MB, both float32. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        let model = try load(directoryURL: directoryURL)
        let name = model.net.configuration == .base ? baseModelName : tinyModelName
        return model.inferenceBackend(identifier: name)
    }

    /// Builds the detector from a release directory with the weights a fine-tune saved
    /// (``save(to:)``), and returns it behind the InferKit contract. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:weightsURL:error:)
    public static func backend(directoryURL: URL, weightsURL: URL) throws -> any NFKInferenceBackend {
        let model = try model(directoryURL: directoryURL, weightsURL: weightsURL)
        let name = model.net.configuration == .base ? baseModelName : tinyModelName
        return model.inferenceBackend(identifier: name)
    }

    /// The files a download fetches.
    static let releaseComponents = [
        NFKMLXReleaseComponent(required: ["config.json", "vocab.txt"],
                               optional: ["tokenizer_config.json", "special_tokens_map.json", "preprocessor_config.json"],
                               weights: ["model.safetensors"]),
    ]

    /// Downloads a release (the variant's ``releaseRepo(variant:)`` when `repo` is nil) and returns it
    /// behind the InferKit contract.
    ///
    /// @discussion A file already in the cache is not fetched again. The call blocks on the network, so
    /// run it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(backendWithVariant:repo:revision:cacheDirectoryURL:error:)
    public static func backend(variant: NFKMLXGroundingDINOVariant, repo: String?, revision: String?,
                               cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try backend(directoryURL: try NFKMLXReleaseDownload.directory(
                repo: repo ?? releaseRepo(variant: variant), revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                components: releaseComponents))
        }
    }

    /// The asynchronous form of ``backend(variant:repo:revision:cacheDirectoryURL:)``. The handler runs
    /// on a background queue. Introduced in InferKit 0.4.0.
    @objc(backendWithVariant:repo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(variant: NFKMLXGroundingDINOVariant, repo: String?, revision: String?,
                               cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(variant: variant, repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Registers both releases under ``tinyModelName`` and ``baseModelName``. The registry's URL is the
    /// release directory; nil is refused. Introduced in InferKit 0.4.0.
    @objc public static func register() {
        for name in [tinyModelName, baseModelName] {
            NFKMLXGenerationBackend.registerDirectoryModel(name) { try backend(directoryURL: $0) }
        }
    }
}
