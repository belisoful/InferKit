//
//  NFKMLXFlux3PromptUpsampling.swift
//  InferKitMLX
//
//  `flux-3-image-klein-pup`, Black Forest Labs' prompt upsampler for FLUX 3 Image Klein: a Qwen3.5 9B decoder
//  that rewrites a request into the caption the transformer was trained on, under one of four system prompts
//  the release ships in `system_prompts.json`. Decoding is greedy, at most 3584 tokens, thinking off, with a
//  presence penalty of 1.5 for text-to-image and none for an edit. An edit's reference images run through the
//  release's vision tower and splice into the decoder's input. The decoder loads for a request and is released
//  after it, so a staged FLUX 3 release never holds it beside the transformer.
//

import CoreGraphics
import Foundation
import ImageIO
import InferKit
import MLX

/// FLUX 3 Image Klein's prompt upsampler, `black-forest-labs/flux-3-image-klein-pup`.
///
/// @discussion Set an instance as ``NFKMLXFlux3/promptUpsampler``. The decoder loads on the first request
/// and ``releaseResources()`` releases it, which ``NFKMLXFlux3`` calls after each caption. A text-to-image
/// request (`t2i`, `t2i_bbox`) runs through the decoder's text backend. An edit (`i2i`, `i2i_bbox`) carries up
/// to 10 reference images, each a `CGImage` or an `MTLTexture`: each is composited over white, resized with
/// Lanczos to sides of a multiple of 32 under a pixel budget set by the reference count, and re-encoded as a
/// JPEG at quality 92, as the release's own preparation does. The release's vision tower (Qwen3-VL's, without
/// the deepstack) encodes them, and their features take the image tokens' places in the decoder's input under
/// the 3-D rotary positions. The JPEG round trip runs through ImageIO, whose encoder is not PIL's, so the
/// pixels an edit reads differ from the reference's by the two encoders' rounding. Introduced in InferKit 0.4.0.
@objc(NFKMLXFlux3PromptUpsampling)
public final class NFKMLXFlux3PromptUpsampling: NSObject, NFKMLXFlux3PromptUpsampler {
    /// The release's repository.
    @objc public static let repo = "black-forest-labs/flux-3-image-klein-pup"
    /// The most tokens a caption takes.
    static let maximumTokens = 3584
    /// The presence penalty of each task family: the text-to-image prompts take 1.5 and the edits none.
    static func presencePenalty(forTask task: String) -> Float {
        task.hasPrefix("t2i") ? 1.5 : 0
    }

    /// The release directory.
    @objc public let directoryURL: URL
    /// How the decoder is held while it runs.
    @objc public let residency: NFKMLXResidency
    /// The system prompt of each task: `t2i`, `i2i`, `t2i_bbox`, `i2i_bbox`.
    @objc public let systemPrompts: [String: String]

    private var backend: (any NFKInferenceBackend)?
    private var editor: NFKMLXFlux3EditUpsampler?
    private let lock = NSLock()

    /// The upsampler over a release directory, read for its `system_prompts.json`; the decoder loads on the
    /// first request.
    @objc(initWithDirectoryURL:residency:error:)
    public init(directoryURL: URL, residency: NFKMLXResidency) throws {
        let url = directoryURL.appendingPathComponent("system_prompts.json")
        guard let prompts = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: String],
              ["t2i", "t2i_bbox"].allSatisfy({ prompts[$0] != nil }) else {
            throw NFKMLXError.unsupportedConfiguration("\(url.path) holds no t2i and t2i_bbox system prompts")
        }
        self.directoryURL = directoryURL
        self.residency = residency
        systemPrompts = prompts
    }

    /// ``init(directoryURL:residency:)`` under ``NFKMLXResidency/automatic``.
    @objc(initWithDirectoryURL:error:)
    public convenience init(directoryURL: URL) throws {
        try self.init(directoryURL: directoryURL, residency: .automatic)
    }

    static let requiredFiles = NFKMLXHybridLanguage.requiredFiles + ["system_prompts.json"]

    /// Downloads the release (about 18.8 GB) into the hub cache under `cacheDirectoryURL` (the default cache
    /// when nil) and builds the upsampler. A cached file is not fetched again. The call blocks on the network.
    @objc(upsamplerWithRepo:revision:cacheDirectoryURL:error:)
    public static func upsampler(repo: String, revision: String?, cacheDirectoryURL: URL?) throws
        -> NFKMLXFlux3PromptUpsampling {
        try NFKMLXFlux3PromptUpsampling(directoryURL: try NFKMLXReleaseDownload.directory(
            repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
            required: requiredFiles, optional: NFKMLXHybridLanguage.optionalFiles,
            weights: NFKMLXHybridLanguage.weightFiles))
    }

    /// The asynchronous form of ``upsampler(repo:revision:cacheDirectoryURL:)``. The handler runs on a
    /// background queue.
    @objc(upsamplerWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func upsampler(repo: String, revision: String?, cacheDirectoryURL: URL?,
                                 completionHandler: @escaping (NFKMLXFlux3PromptUpsampling?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try upsampler(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// The request the decoder answers for one caption.
    func request(task: String, text: String) throws -> NFKInferenceRequest {
        guard let system = systemPrompts[task] else {
            throw NFKMLXError.unsupportedConfiguration("the upsampler has no system prompt for \(task)")
        }
        return NFKInferenceRequest(
            inputs: [NFKInputMessages: [["role": "system", "content": system], ["role": "user", "content": text]]],
            parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: Self.maximumTokens,
                         NFKParameterReasoningEffort: NFKReasoningEffortLight,
                         NFKMLXGenerationParameterKey.presencePenalty: Self.presencePenalty(forTask: task),
                         NFKMLXGenerationParameterKey.reusesPromptCache: false])
    }

    @objc(upsampledPromptForTask:text:references:error:)
    public func upsampledPrompt(task: String, text: String, references: [Any]) throws -> String {
        guard task.hasPrefix("i2i") == !references.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration(
                "an edit (i2i, i2i_bbox) carries reference images and a text-to-image request carries none")
        }
        guard references.isEmpty else {
            guard references.count <= Self.maximumReferences else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the FLUX 3 prompt upsampler takes at most \(Self.maximumReferences) reference images")
            }
            let prepared = try references.map { try Self.preparedReference($0, referenceCount: references.count) }
            return try upsampledPrompt(task: task, text: text, preparedReferences: prepared)
        }
        let request = try request(task: task, text: text)
        lock.lock(); defer { lock.unlock() }
        editor = nil
        if backend == nil {
            backend = try NFKMLXHybridLanguage.backend(directoryURL: directoryURL, precision: .checkpoint,
                                                       residency: residency)
        }
        let result = try backend!.runInference(for: request)
        guard let caption = result.output(forKey: NFKOutputText) as? String else { throw NFKMLXError.noOutput }
        return caption.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    @objc public func releaseResources() {
        lock.lock(); defer { lock.unlock() }
        guard backend != nil || editor != nil else { return }
        backend = nil
        editor = nil
        NFKMLXGPU.clearCache()
    }

    // MARK: Edits

    /// The most reference images an edit takes.
    static let maximumReferences = 10

    /// The user turn of an edit after its reference images, the release's scaffold around the request. The
    /// layout mode (`i2i_bbox`) asks for the annotation record.
    static func editScaffold(task: String, request: String) -> String {
        task.hasSuffix("_bbox")
            ? "Reference images follow in attachment order: ref_image_0, ref_image_1, ...\n"
                + "User editing instruction: \(request)\n"
                + "Decide the edit, imagine the target image, and output the annotation record."
            : "Reference images follow in order (the first image, the second image, ...).\n"
                + "User request: \(request)\n"
                + "Output the caption."
    }

    /// The size a reference is resized to: each side rounded to a multiple of 32, then, over the pixel budget of
    /// `referenceCount` references (1024², 724² for two, 512² for three to ten), scaled to fit it with each side
    /// floored to a multiple of 32. The release's `reference_size`.
    static func referenceSize(width: Int, height: Int, referenceCount: Int) throws -> (width: Int, height: Int) {
        guard width > 0, height > 0, Double(max(width, height)) / Double(min(width, height)) <= 200 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a \(width)×\(height) reference image is empty or wider than 200:1")
        }
        let multiple = 32
        let budget = referenceCount <= 1 ? 1024 * 1024 : referenceCount == 2 ? 724 * 724 : 512 * 512
        func floor(_ value: Double) -> Int { max(multiple, Int((value / Double(multiple)).rounded(.down)) * multiple) }
        func nearest(_ value: Int) -> Int {
            max(multiple, Int((Double(value) / Double(multiple)).rounded(.toNearestOrEven)) * multiple)
        }
        var (w, h) = (nearest(width), nearest(height))
        if w * h > budget {
            let scale = (Double(width * height) / Double(budget)).squareRoot()
            (w, h) = (floor(Double(width) / scale), floor(Double(height) / scale))
        }
        if w * h > budget {
            if w == multiple {
                h = floor(Double(budget) / Double(w))
            } else {
                w = floor(Double(budget) / Double(h))
            }
        }
        return (w, h)
    }

    /// A reference as the upsampler reads it: composited over white, resized with PIL's Lanczos to
    /// ``referenceSize(width:height:referenceCount:)``, and re-encoded as a JPEG at quality 92.
    static func preparedReference(_ image: Any, referenceCount: Int) throws -> CGImage {
        try jpegRoundTrip(try resizedReference(image, referenceCount: referenceCount), quality: 0.92)
    }

    /// A reference composited over white and resized, before its JPEG round trip.
    static func resizedReference(_ image: Any, referenceCount: Int) throws -> CGImage {
        let read = try NFKMLXImageBridge.rgbaBytes(from: image, colorSpace: CGColorSpaceCreateDeviceRGB())
        return try resizedReference(rgba: read.bytes, width: read.width, height: read.height,
                                    referenceCount: referenceCount)
    }

    /// ``resizedReference(_:referenceCount:)`` over straight RGBA8 bytes.
    static func resizedReference(rgba: [UInt8], width: Int, height: Int, referenceCount: Int) throws -> CGImage {
        let opaque = NFKMLXImageBridge.compositedOnWhite(rgba: rgba)
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for pixel in 0 ..< width * height {
            for channel in 0 ..< 3 { rgb[pixel * 3 + channel] = opaque[pixel * 4 + channel] }
        }
        let size = try referenceSize(width: width, height: height, referenceCount: referenceCount)
        let resized = size == (width, height) ? rgb
            : NFKMLXPILResample.resampled(rgb, width: width, height: height, toWidth: size.width,
                                          toHeight: size.height, filter: .lanczos, precision: .pil)
        var rgba = [UInt8](repeating: 255, count: size.width * size.height * 4)
        for pixel in 0 ..< size.width * size.height {
            for channel in 0 ..< 3 { rgba[pixel * 4 + channel] = resized[pixel * 3 + channel] }
        }
        return try NFKMLXImageBridge.cgImage(rgba: rgba, width: size.width, height: size.height,
                                             options: NFKMLXImageOptions())
    }

    /// `image` encoded as a JPEG at `quality` and decoded again.
    static func jpegRoundTrip(_ image: CGImage, quality: Double) throws -> CGImage {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, "public.jpeg" as CFString, 1, nil) else {
            throw NFKMLXError.unsupportedConfiguration("ImageIO cannot encode a JPEG here")
        }
        CGImageDestinationAddImage(destination, NFKMLXImageBridge.droppingAlpha(image),
                                   [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        guard CGImageDestinationFinalize(destination),
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let decoded = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw NFKMLXError.unsupportedConfiguration("the reference's JPEG round trip failed")
        }
        return decoded
    }

    /// The caption of an edit over references already prepared as the release prepares them.
    func upsampledPrompt(task: String, text: String, preparedReferences: [CGImage]) throws -> String {
        guard let system = systemPrompts[task] else {
            throw NFKMLXError.unsupportedConfiguration("the upsampler has no system prompt for \(task)")
        }
        lock.lock(); defer { lock.unlock() }
        backend = nil
        if editor == nil {
            NFKMLXGPU.clearCache()
            editor = try NFKMLXFlux3EditUpsampler(directoryURL: directoryURL, residency: residency)
        }
        return try editor!.caption(system: system, user: Self.editScaffold(task: task, request: text),
                                   images: preparedReferences, maximumTokens: Self.maximumTokens)
    }
}

/// The parts an edit reads: the Qwen3.5 decoder, the release's vision tower, its tokenizer, chat template, and
/// image processor.
final class NFKMLXFlux3EditUpsampler {
    let net: NFKMLXHybridLanguageNet
    let tower: NFKMLXQwen3VLVisionNet
    let tokenizer: NFKTokenizer
    let template: String
    let processor: NFKMLXQwen3VLImageProcessor
    let imageTokenId: Int
    let stops: Set<Int>

    init(directoryURL: URL, residency: NFKMLXResidency) throws {
        let configURL = directoryURL.appendingPathComponent("config.json")
        guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any],
              let imageToken = (json["image_token_id"] as? NSNumber)?.intValue else {
            throw NFKMLXError.unsupportedConfiguration("the upsampler's config.json names no image_token_id")
        }
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: directoryURL),
              let template = NFKMLXFlux3.chatTemplate(inDirectory: directoryURL) else {
            throw NFKMLXError.unsupportedConfiguration("the upsampler's tokenizer or chat template could not be read")
        }
        let visionConfiguration = try NFKMLXQwen3VLVisionConfiguration.configuration(fromHuggingFace: configURL)
        let tower = NFKMLXQwen3VLVisionNet(visionConfiguration)
        let stored = try NFKMLXHybridLanguage.releasedType(inDirectory: directoryURL)
        try NFKMLXQwen3VL.loadVisionWeights(into: tower, directoryURL: directoryURL,
                                            dtype: stored == .float32 ? nil : stored)
        let net = NFKMLXHybridLanguage.makeNet(try NFKMLXHybridLanguage.configuration(fromHuggingFace: configURL))
        try NFKMLXHybridLanguage.loadWeights(into: net, fromDirectory: directoryURL, precision: .checkpoint,
                                             residency: residency, reserving: NFKMLXLanguage.heldBytes(of: tower))
        self.net = net
        self.tower = tower
        self.tokenizer = tokenizer
        self.template = template
        processor = NFKMLXQwen3VLImageProcessor.processor(inDirectory: directoryURL)
        imageTokenId = imageToken
        stops = Set(["<|im_end|>", "<|endoftext|>"].compactMap { marker -> Int? in
            let ids = tokenizer.encode(marker)
            return ids.count == 1 ? ids[0].intValue : nil
        })
    }

    /// The prompt's token ids with each image's one image token widened to its merged patch count, and each
    /// image's patches and grid.
    func prompt(system: String, user: String, images: [CGImage])
        throws -> (ids: [Int], images: [(pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int))]) {
        let content: [[String: Any]] = images.map { _ in ["type": "image"] } + [["type": "text", "text": user]]
        let rendered = try NFKMLXChatTemplateRenderer.render(
            template, messages: [["role": "system", "content": [["type": "text", "text": system]]],
                                 ["role": "user", "content": content]],
            addGenerationPrompt: true, variables: ["enable_thinking": false])
        let processed = images.map { processor.process($0) }
        var ids = [Int](), image = 0
        for id in tokenizer.encode(rendered).map(\.intValue) {
            guard id == imageTokenId, image < processed.count else {
                ids.append(id)
                continue
            }
            let grid = processed[image].grid
            ids += Array(repeating: id, count: grid.t * (grid.h / processor.mergeSize) * (grid.w / processor.mergeSize))
            image += 1
        }
        guard image == processed.count else {
            throw NFKMLXError.unsupportedConfiguration(
                "the chat template wrote \(image) image tokens for \(processed.count) reference images")
        }
        return (ids, processed)
    }

    /// The decoder's input for `ids`: the token embeddings with the images' features in the image tokens' places,
    /// the M-RoPE tables of their positions, and the rotary shift the text after the prompt takes.
    func input(ids: [Int], images: [(pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int))])
        -> (embeddings: MLXArray, rope: (cos: MLXArray, sin: MLXArray), delta: Int) {
        let configuration = net.configuration
        var embeddings = net.model.embedTokens(MLXArray(ids.map(Int32.init)).reshaped([1, ids.count]))[0]
        let features = concatenated(images.map { tower($0.pixelValues, grid: $0.grid).output }, axis: 0)
        var featureIndex = [Int32](repeating: 0, count: ids.count)
        var isImage = [Bool](repeating: false, count: ids.count)
        var counter: Int32 = 0
        for position in ids.indices where ids[position] == imageTokenId {
            featureIndex[position] = counter
            counter += 1
            isImage[position] = true
        }
        let gathered = features.take(MLXArray(featureIndex), axis: 0).asType(embeddings.dtype)
        embeddings = MLX.where(MLXArray(isImage).reshaped([ids.count, 1]), gathered, embeddings)
        let positions = NFKMLXQwen3VL.ropePositionIds(inputIds: ids, imageTokenId: imageTokenId,
                                                      spatialMergeSize: processor.mergeSize) { images[$0].grid }
        let rope = NFKMLXQwen3VL.mropeCosSin(positionIds: positions, headDimensions: configuration.rotaryDimensions,
                                             theta: configuration.ropeTheta, section: configuration.mropeSection)
        let delta = (positions.flatMap { $0 }.max() ?? -1) + 1 - ids.count
        return (embeddings.reshaped([1, ids.count, configuration.hiddenSize]), rope, delta)
    }

    /// The greedy continuation's token ids, through the decoder's cache: the prompt's prefill under its M-RoPE
    /// tables, then one token a pass at its index plus the prompt's rotary shift, to a stop or `maximumTokens`.
    func generate(ids: [Int], images: [(pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int))],
                  maximumTokens: Int) throws -> [Int] {
        let (embeddings, rope, delta) = input(ids: ids, images: images)
        let cache = NFKMLXHybridCache(configuration: net.configuration)
        var logits = net.prefill(embeddings: embeddings, rope: rope, cache: cache)
        try net.verifyStream()
        cache.ropeDelta = delta
        var produced = [Int]()
        while produced.count < maximumTokens {
            let next = argMax(logits, axis: -1).item(Int.self)
            if stops.contains(next) {
                break
            }
            produced.append(next)
            logits = net.lastLogits(MLXArray([Int32(next)]).reshaped([1, 1]), cache: cache)[0]
        }
        try net.verifyStream()
        return produced
    }

    /// The caption the decoder writes for an edit.
    func caption(system: String, user: String, images: [CGImage], maximumTokens: Int) throws -> String {
        let (ids, processed) = try prompt(system: system, user: user, images: images)
        let produced = try generate(ids: ids, images: processed, maximumTokens: maximumTokens)
        let caption = tokenizer.decode(produced.map { NSNumber(value: $0) })
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !caption.isEmpty else { throw NFKMLXError.noOutput }
        return caption
    }
}
