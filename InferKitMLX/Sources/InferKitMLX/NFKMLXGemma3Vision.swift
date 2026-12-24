//
//  NFKMLXGemma3Vision.swift
//  InferKitMLX
//
//  The vision side of the multimodal Gemma 3 releases (4B, 12B, 27B): a SigLIP so400m vision tower at
//  896×896, a projector that average-pools its 4096 patch features to the 256 soft tokens the decoder
//  reads, and the image processor and prompt expansion that put them in front of the text.
//
//  The tower is the same SigLIP transformer SmolVLM and SigLIP 2 run (`NFKSigLIPEncoder` and its layers
//  are reused), read with row-major position ids; nothing in it is new. The projector is Gemma's:
//  an average pool over the 64×64 patch grid in 4×4 cells, a Gemma `(1 + w)` RMS norm over the pooled
//  features, and one bias-free matrix into the decoder's width.
//
//  Introduced in InferKit 0.3.1.
//

import Foundation
import CoreGraphics
import InferKit
import MLX
import MLXNN
import MLXRandom

public extension NFKMLXSigLIPConfiguration {
    /// The released Gemma 3 vision tower: SigLIP so400m at 896×896 with 14-pixel patches, 27 layers of
    /// 16 heads over 1152 channels, no pooling head.
    static let gemma3 = NFKMLXSigLIPConfiguration(
        hiddenSize: 1152, layerCount: 27, headCount: 16, intermediateSize: 4304, patchSize: 14,
        imageSize: 896)
}

/// The Gemma 3 vision tower: the SigLIP patch embedding read row-major, the shared encoder, and the
/// post layer-norm. Returns the patch features `[images, patches, hidden]`.
public final class NFKMLXGemma3VisionNet: Module {
    @ModuleInfo(key: "embeddings") var embeddings: NFKSigLIP2VisionEmbeddings
    @ModuleInfo(key: "encoder") var encoder: NFKSigLIPEncoder
    @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm

    public let configuration: NFKMLXSigLIPConfiguration

    public init(_ c: NFKMLXSigLIPConfiguration = .gemma3) {
        configuration = c
        _embeddings.wrappedValue = NFKSigLIP2VisionEmbeddings(c)
        _encoder.wrappedValue = NFKSigLIPEncoder(c)
        _postLayerNorm.wrappedValue = NFKLayerNorm(dimensions: c.hiddenSize, eps: c.layerNormEpsilon)
        super.init()
    }

    /// `pixelValues` is `[images, height, width, 3]` (channels last) in `-1 … 1`. The pixels take the
    /// tower's parameter type, as the reference's patch embedding casts them.
    public func callAsFunction(_ pixelValues: MLXArray) -> MLXArray {
        var hidden = embeddings(pixelValues.asType(NFKReferenceRounding.parameterType(of: embeddings)))
        for layer in encoder.layers { hidden = layer(hidden) }
        return postLayerNorm(hidden)
    }
}

/// Gemma 3's multimodal projector: the patch features are average-pooled from the `side × side` patch
/// grid to `tokensPerSide × tokensPerSide` cells, normalized by a Gemma RMS norm, and multiplied into
/// the decoder's width.
public final class NFKMLXGemma3MultimodalProjector: Module {
    @ModuleInfo(key: "mm_soft_emb_norm") var norm: NFKGemma3Norm
    /// `[visionHidden, textHidden]`, applied as `x · W` (the reference's `matmul`, not a `Linear`).
    @ParameterInfo(key: "mm_input_projection_weight") var weight: MLXArray

    /// Patches along one side of the image (64 for 896 / 14).
    public let patchesPerSide: Int
    /// Soft tokens along one side (16 for the 256 tokens per image).
    public let tokensPerSide: Int

    public init(visionHidden: Int, textHidden: Int, patchesPerSide: Int, tokensPerImage: Int = 256,
                eps: Float = 1e-6) {
        _norm.wrappedValue = NFKGemma3Norm(dimensions: visionHidden, eps: eps)
        _weight.wrappedValue = MLXArray.zeros([visionHidden, textHidden])
        self.patchesPerSide = patchesPerSide
        tokensPerSide = Int(Double(tokensPerImage).squareRoot())
        super.init()
    }

    /// `[images, patches, visionHidden]` → `[images, tokens, textHidden]`.
    public func callAsFunction(_ features: MLXArray) -> MLXArray {
        let (images, hidden) = (features.shape[0], features.shape[2])
        let kernel = patchesPerSide / tokensPerSide
        // The reference reshapes to a `[side, side]` grid and average-pools in `kernel × kernel` cells,
        // accumulating in float32; the pooled grid then flattens row-major into the token order.
        let grid = features.reshaped([images, tokensPerSide, kernel, tokensPerSide, kernel, hidden])
        let pooled = NFKReferenceRounding.wide(grid) { $0.mean(axes: [2, 4]) }
            .reshaped([images, tokensPerSide * tokensPerSide, hidden])
        return matmul(norm(pooled), weight)
    }
}

/// Gemma 3's image processor: a picture becomes one `[1, 896, 896, 3]` tile in `-1 … 1`
/// (`rescale 1/255`, mean 0.5, std 0.5), the aspect ratio squashed to the square.
///
/// @discussion The resize is the release processor's: torchvision's antialiased bilinear filter on the
/// 8-bit pixels (`resample` 2), so a large picture is averaged down, not point-sampled. An image with
/// alpha has it dropped and its stored color kept, as the processor's `convert_to_rgb` converts it.
/// Pan-and-scan (the optional crops the reference processor can add) is off in every release and is
/// not reproduced.
public enum NFKMLXGemma3ImageProcessor {
    /// `image` is a `CGImage`, `CVPixelBuffer`, or `MTLTexture` — what `NFKInputImage` carries.
    public static func pixelValues(from image: Any, imageSize: Int = 896) throws -> MLXArray {
        let bytes = try NFKMLXPILResample.rgbResampled(from: image, toWidth: imageSize, toHeight: imageSize,
                                                       filter: .bilinear, precision: .torchvision)
        return normalized(bytes, imageSize: imageSize)
    }

    /// The image's pixels, then each pan-and-scan crop's, as the tower reads them: the whole image resized,
    /// then the crops `panAndScan` cuts from the image at its own resolution, each resized the same way, in
    /// row-major order. An image whose shape `panAndScan` leaves whole yields its pixels alone.
    public static func pixelValues(from image: Any, imageSize: Int = 896,
                                   panAndScan: NFKMLXGemma3PanAndScan) throws -> [MLXArray] {
        let opaque = NFKMLXImageBridge.droppingAlpha(try NFKMLXImageBridge.cgImage(fromValue: image))
        let source = try NFKMLXImageBridge.rgbBytes(from: opaque, colorSpace: CGColorSpaceCreateDeviceRGB())
        func resized(_ bytes: [UInt8], width: Int, height: Int) -> MLXArray {
            normalized(NFKMLXPILResample.resampled(bytes, width: width, height: height, toWidth: imageSize,
                                                   toHeight: imageSize, filter: .bilinear, precision: .torchvision),
                       imageSize: imageSize)
        }
        let whole = resized(source.bytes, width: source.width, height: source.height)
        let crops = panAndScan.crops(width: source.width, height: source.height).map { crop -> MLXArray in
            var bytes = [UInt8]()
            bytes.reserveCapacity(crop.width * crop.height * 3)
            for row in crop.y ..< crop.y + crop.height {
                let start = (row * source.width + crop.x) * 3
                bytes += source.bytes[start ..< start + crop.width * 3]
            }
            return resized(bytes, width: crop.width, height: crop.height)
        }
        return [whole] + crops
    }

    /// The processor folds the rescale into the normalization: (byte − 127.5) / 127.5.
    private static func normalized(_ bytes: [UInt8], imageSize: Int) -> MLXArray {
        MLXArray(bytes.map { (Float($0) - 127.5) / 127.5 }).reshaped([1, imageSize, imageSize, 3])
    }
}

/// Gemma 3's pan and scan: an image much wider than tall (or taller than wide) is also cut into crops across
/// its long side, each read as an image of its own beside the whole, so its detail survives the square resize.
///
/// @discussion The reference processor's `pan_and_scan`, off in every release's processor configuration and
/// switched on per request (`NFKMLXGenerationParameterKey.panAndScan`). An image whose long side is under
/// `minimumRatio` times its short side is left whole. Otherwise the crop count is the aspect ratio rounded half
/// up, at most the long side over `minimumCropSize`, then held to 2 … `maximumCrops`; each crop spans the long
/// side divided by the count, rounded up, and the whole short side. Crops narrower than `minimumCropSize` leave
/// the image whole. Introduced in InferKit 0.4.0.
public struct NFKMLXGemma3PanAndScan: Sendable, Equatable {
    public var minimumCropSize: Int
    public var maximumCrops: Int
    public var minimumRatio: Double

    /// The reference processor's defaults: crops of at least 256 pixels, at most 4 of them, from a ratio of 1.2.
    public init(minimumCropSize: Int = 256, maximumCrops: Int = 4, minimumRatio: Double = 1.2) {
        self.minimumCropSize = minimumCropSize
        self.maximumCrops = maximumCrops
        self.minimumRatio = minimumRatio
    }

    /// The crops of a `width` × `height` image, in row-major order; empty where the image stays whole.
    public func crops(width: Int, height: Int) -> [(x: Int, y: Int, width: Int, height: Int)] {
        guard width > 0, height > 0 else { return [] }
        let landscape = width >= height
        let long = Double(landscape ? width : height), short = Double(landscape ? height : width)
        guard long / short >= minimumRatio else { return [] }
        var count = Int((long / short + 0.5).rounded(.down))
        count = Swift.min(Int((long / Double(minimumCropSize)).rounded(.down)), count)
        count = Swift.min(maximumCrops, Swift.max(2, count))
        let across = landscape ? count : 1, down = landscape ? 1 : count
        let cropWidth = Int((Double(width) / Double(across)).rounded(.up))
        let cropHeight = Int((Double(height) / Double(down)).rounded(.up))
        guard Swift.min(cropWidth, cropHeight) >= minimumCropSize else { return [] }
        return (0 ..< down).flatMap { row in
            (0 ..< across).map { column in
                let x = column * cropWidth, y = row * cropHeight
                return (x, y, Swift.min(cropWidth, width - x), Swift.min(cropHeight, height - y))
            }
        }
    }
}

/// The token ids a Gemma 3 release names for its markers.
public struct NFKMLXGemma3Tokens: Sendable {
    public var beginOfSequence: Int
    public var endOfSequence: Int
    public var startOfTurn: Int
    public var endOfTurn: Int
    public var startOfImage: Int
    public var endOfImage: Int
    public var imageSoftToken: Int
    public var padToken: Int
    /// Soft tokens the processor expands one image into (`mm_tokens_per_image`).
    public var tokensPerImage: Int

    public init(beginOfSequence: Int = 2, endOfSequence: Int = 1, startOfTurn: Int = 105, endOfTurn: Int = 106,
                startOfImage: Int = 255_999, endOfImage: Int = 256_000, imageSoftToken: Int = 262_144,
                padToken: Int = 0, tokensPerImage: Int = 256) {
        self.beginOfSequence = beginOfSequence
        self.endOfSequence = endOfSequence
        self.startOfTurn = startOfTurn
        self.endOfTurn = endOfTurn
        self.startOfImage = startOfImage
        self.endOfImage = endOfImage
        self.imageSoftToken = imageSoftToken
        self.padToken = padToken
        self.tokensPerImage = tokensPerImage
    }

    /// The ids one image occupies in a prompt: the reference processor's
    /// `\n\n<start_of_image>` + 256 × `<image_soft_token>` + `<end_of_image>\n\n`, with the two
    /// double-newlines supplied as `newlineIds` (what the tokenizer encodes `"\n\n"` to).
    public func imageSequence(newlineIds: [Int]) -> [Int] {
        newlineIds + [startOfImage] + Array(repeating: imageSoftToken, count: tokensPerImage)
            + [endOfImage] + newlineIds
    }
}

/// A Gemma 3 release as one model: the decoder, the tokenizer, the chat template, and — in a
/// multimodal release — the vision tower and projector, with the fusion that puts an image's soft
/// tokens in front of a question and the bidirectional attention among them.
///
/// @discussion Text runs through ``generate(tokens:image:options:onToken:)``: the prompt (with the
/// image's soft tokens spliced at its placeholders) is prefilled through a hybrid cache, then one
/// token at a time decodes against it. An image's placeholder run attends to itself in both
/// directions, the reference's blockwise rule, which the prefill masks carry; the decode steps are
/// plain causal, as the reference's are.
public final class NFKMLXGemma3Model {
    public let decoder: NFKMLXGemma3Net
    public let vision: NFKMLXGemma3VisionNet?
    public let projector: NFKMLXGemma3MultimodalProjector?
    let tokenizer: NFKMLXGemmaTokenizer
    public let tokens: NFKMLXGemma3Tokens
    /// The release's own Jinja chat template, or nil to build Gemma's turns by hand.
    let chatTemplate: String?

    init(decoder: NFKMLXGemma3Net, vision: NFKMLXGemma3VisionNet?, projector: NFKMLXGemma3MultimodalProjector?,
         tokenizer: NFKMLXGemmaTokenizer, tokens: NFKMLXGemma3Tokens, chatTemplate: String?) {
        self.decoder = decoder
        self.vision = vision
        self.projector = projector
        self.tokenizer = tokenizer
        self.tokens = tokens
        self.chatTemplate = chatTemplate
    }

    /// Whether the release carries a vision tower, so an image can be asked about.
    public var acceptsImages: Bool { vision != nil && projector != nil }

    /// A smaller Gemma 3 of the same vocabulary that proposes tokens for generation to verify, several
    /// in one pass of this model; nil decodes one token a pass. Set it with ``useDraft(_:)``.
    /// Introduced in InferKit 0.4.0.
    public private(set) var draft: NFKMLXGemma3Model?

    /// What the last generation that drafted did: its verifying passes and its kept proposals.
    /// Introduced in InferKit 0.4.0.
    public private(set) var lastSpeculativeReport = NFKMLXSpeculativeReport()

    /// Makes `draft` propose tokens for generation, or stops drafting with nil.
    ///
    /// @discussion Each pass of this model costs about the same whether it scores one position or a
    /// few, and a streamed decoder pays a read of every layer it does not hold on each one. The draft
    /// proposes ``NFKMLXGenerationOptions/draftTokens`` tokens a round, this model scores them in one
    /// pass, and the leading proposals it agrees with are kept, so a round yields up to that many plus
    /// one tokens for one pass. At temperature 0 every kept token is this model's own argmax given the
    /// tokens before it, so the output is the greedy output; above 0 the acceptance test leaves the
    /// distribution this model's own. A prompt with an image decodes without the draft. The draft must
    /// share this model's vocabulary, which is checked here. Introduced in InferKit 0.4.0.
    public func useDraft(_ draft: NFKMLXGemma3Model?) throws {
        if let draft, draft.decoder.configuration.vocabularySize != decoder.configuration.vocabularySize {
            throw NFKMLXError.unsupportedConfiguration(
                "the draft's vocabulary has \(draft.decoder.configuration.vocabularySize) entries where the "
                + "model's has \(decoder.configuration.vocabularySize); a draft must share the model's vocabulary")
        }
        self.draft = draft
    }

    // MARK: Prompts

    /// The reference processor's spelling of one image in a prompt: `\n\n<start_of_image>`, the soft
    /// token repeated `tokensPerImage` times, `<end_of_image>\n\n`.
    ///
    /// @discussion The expansion happens in the TEXT, before tokenizing, as the processor does it —
    /// the newlines around the markers merge with the neighbouring text's (`user\n` + `\n\n` is ONE
    /// token, 109), so expanding after tokenizing would read a different sentence.
    public var imageSequenceText: String {
        "\n\n<start_of_image>" + String(repeating: "<image_soft_token>", count: tokens.tokensPerImage)
            + "<end_of_image>\n\n"
    }

    /// The processor's spelling of an image read with `crops` pan-and-scan crops: the image sequence alone
    /// where there are none, else the whole image's sequence introduced as the original and each crop's
    /// sequence after it, the reference processor's `replace_image_token`.
    func imageText(crops: Int) -> String {
        guard crops > 0 else { return imageSequenceText }
        return "Here is the original image \(imageSequenceText) and here are some crops to help you see better "
            + Array(repeating: imageSequenceText, count: crops).joined(separator: " ")
    }

    /// Every lone `<start_of_image>` in `text` replaced by the full image sequence; a marker already
    /// followed by a soft token is left as it is. The `n`th lone marker takes `crops[n]` pan-and-scan crops,
    /// none where `crops` names no count for it.
    public func expandingImageMarkers(in text: String, crops: [Int] = []) -> String {
        let marker = "<start_of_image>"
        guard text.contains(marker) else { return text }
        var result = ""
        var rest = Substring(text)
        var image = 0
        while let range = rest.range(of: marker) {
            result += rest[..<range.lowerBound]
            let after = rest[range.upperBound...]
            if after.hasPrefix("<image_soft_token>") {
                result += marker
            } else {
                result += imageText(crops: image < crops.count ? crops[image] : 0)
                image += 1
            }
            rest = after
        }
        return result + rest
    }

    /// The ids of a raw prompt: BOS, then the text. With an image attached, the prompt's own
    /// `<start_of_image>` marks where the image goes; a prompt without one gets the image before its
    /// text, as the reference processor places a leading image.
    public func promptTokens(_ prompt: String, withImage: Bool = false) -> [Int] {
        promptTokens(prompt, imageCount: withImage ? 1 : 0)
    }

    /// The ids of a raw prompt with `imageCount` images, the `n`th read with `crops[n]` pan-and-scan crops. A
    /// prompt that spells fewer `<start_of_image>` markers than it has images gets the rest before its text.
    func promptTokens(_ prompt: String, imageCount: Int, crops: [Int] = []) -> [Int] {
        let marker = "<start_of_image>"
        let spelled = prompt.components(separatedBy: marker).count - 1
        let text = String(repeating: marker, count: Swift.max(imageCount - spelled, 0)) + prompt
        return [tokens.beginOfSequence] + tokenizer.encode(expandingImageMarkers(in: text, crops: crops))
    }

    /// The ids of a chat: the release's template rendered over the messages with the assistant turn
    /// opened, the image markers expanded, then tokenized with the markers as ids. An attached image
    /// goes where the LAST user message spells `<start_of_image>`, or at the start of its content
    /// when it spells none (the reference processor's image-then-text order). Empty for messages the
    /// template refuses or whose content holds a part that is not text.
    public func chatTokens(messages: [[AnyHashable: Any]], withImage: Bool = false) -> [Int] {
        let lastUser = messages.lastIndex { ($0["role"] as? String ?? "user") == "user" }
        let counts = messages.indices.map { withImage && $0 == lastUser ? 1 : 0 }
        let rendered = messages.map { message -> [String: Any] in
            ["role": message["role"] as? String ?? "user", "content": message["content"].flatMap { $0 is NSNull ? nil : $0 } ?? ""]
        }
        return (try? chatTokens(messages: NFKMLXMessageContent.flattened(rendered), imageCounts: counts)) ?? []
    }

    /// The ids of a chat whose `n`th message carries `imageCounts[n]` images, each placed where the message
    /// spells `<start_of_image>`, or before its text for the images it spells no marker for. `crops` gives each
    /// image's pan-and-scan crop count, in order. `template` replaces the release's chat template, and `tools`
    /// are the declarations it renders. A release without a template takes ``handRenderedChat(_:)``.
    ///
    /// - Throws: the renderer's error for a template that does not render over the messages.
    func chatTokens(messages: [[String: Any]], imageCounts: [Int], crops: [Int] = [],
                    template: String? = nil, tools: [[String: Any]]? = nil) throws -> [Int] {
        let marker = "<start_of_image>"
        var rendered = messages
        for index in rendered.indices where index < imageCounts.count && imageCounts[index] > 0 {
            let content = (rendered[index]["content"] as? String) ?? ""
            let spelled = content.components(separatedBy: marker).count - 1
            rendered[index]["content"] = String(repeating: marker, count: Swift.max(imageCounts[index] - spelled, 0)) + content
            rendered[index]["role"] = rendered[index]["role"] ?? "user"
        }
        let text: String
        if let source = template ?? chatTemplate {
            text = try NFKMLXChatTemplateRenderer.render(source, messages: rendered, addGenerationPrompt: true,
                                                         bosToken: "<bos>", eosToken: "<eos>", tools: tools)
        } else {
            text = Self.handRenderedChat(rendered)
        }
        var ids = tokenizer.encode(expandingImageMarkers(in: text, crops: crops))
        if ids.first != tokens.beginOfSequence { ids.insert(tokens.beginOfSequence, at: 0) }
        return ids
    }

    /// Gemma's turn format, for a release without a template: `<bos>`, then each turn as
    /// `<start_of_turn>role\ncontent<end_of_turn>\n` (assistant spelled `model`), then the model turn opened.
    static func handRenderedChat(_ messages: [[String: Any]]) -> String {
        var text = "<bos>"
        var firstUserPrefix = ""
        var turns = messages
        if let first = turns.first, (first["role"] as? String) == "system" {
            firstUserPrefix = ((first["content"] as? String) ?? "") + "\n\n"
            turns.removeFirst()
        }
        for (index, message) in turns.enumerated() {
            let role = (message["role"] as? String) == "assistant" ? "model" : (message["role"] as? String ?? "user")
            let content = ((message["content"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            text += "<start_of_turn>\(role)\n" + (index == 0 ? firstUserPrefix : "") + content + "<end_of_turn>\n"
        }
        return text + "<start_of_turn>model\n"
    }

    /// Each position's image index, or -1 for text: consecutive soft tokens form one block, a new
    /// block beginning wherever a soft token follows a non-soft one — the reference's
    /// `get_block_sequence_ids_for_mask`.
    public func blockIds(for ids: [Int]) -> [Int]? {
        guard ids.contains(tokens.imageSoftToken) else { return nil }
        var blocks = [Int](repeating: -1, count: ids.count)
        var current = -1
        for (index, id) in ids.enumerated() where id == tokens.imageSoftToken {
            if index == 0 || ids[index - 1] != tokens.imageSoftToken { current += 1 }
            blocks[index] = current
        }
        return blocks
    }

    // MARK: Fusion

    /// The projected soft tokens for an image, `[1, tokensPerImage, hidden]`.
    public func softTokens(for image: Any) throws -> MLXArray {
        try softTokens(pixels: try preparedImage(image).pixels)
    }

    /// The image's pixels as the tower reads them, and their digest, which keys the image's positions in a kept
    /// conversation.
    func preparedImage(_ image: Any) throws -> (pixels: MLXArray, digest: UInt64) {
        guard let vision else { throw NFKMLXError.unsupportedInput }
        let pixels = try NFKMLXGemma3ImageProcessor.pixelValues(from: image, imageSize: vision.configuration.imageSize)
        return (pixels, NFKMLXVisionImage.digest(of: pixels))
    }

    /// Each image's pixels and digest, as ``preparedImage(_:)`` prepares one, followed by its pan-and-scan crops'
    /// where `panAndScan` is set, in prompt order, and how many crops each image took.
    func preparedImages(_ images: [Any], panAndScan: NFKMLXGemma3PanAndScan?) throws
        -> (images: [(pixels: MLXArray, digest: UInt64)], crops: [Int]) {
        guard let panAndScan else { return (try images.map(preparedImage), images.map { _ in 0 }) }
        guard let vision else { throw NFKMLXError.unsupportedInput }
        var prepared = [(pixels: MLXArray, digest: UInt64)]()
        var crops = [Int]()
        for image in images {
            let pieces = try NFKMLXGemma3ImageProcessor.pixelValues(from: image, imageSize: vision.configuration.imageSize,
                                                                    panAndScan: panAndScan)
            prepared += pieces.map { ($0, NFKMLXVisionImage.digest(of: $0)) }
            crops.append(pieces.count - 1)
        }
        return (prepared, crops)
    }

    /// The projected soft tokens for prepared pixels.
    func softTokens(pixels: MLXArray) throws -> MLXArray {
        guard let vision, let projector else { throw NFKMLXError.unsupportedInput }
        return projector(vision(pixels))
    }

    /// The key a conversation keeps `ids` under: the ids, with the image's soft-token positions keyed by the
    /// digest of its pixels, so a prompt with another image shares nothing past the image's first position.
    func conversationKey(tokens ids: [Int], digest: UInt64?) throws -> [Int] {
        guard let digest else { return ids }
        let soft = tokens.imageSoftToken
        return try NFKMLXVisionChat.mediaKey(inputIds: ids, isMedia: { $0 == soft },
                                             media: [(digest: digest, tokenCount: ids.filter { $0 == soft }.count)])
    }

    /// ``conversationKey(tokens:digest:)`` for a prompt holding one soft-token run per digest, in order.
    func conversationKey(tokens ids: [Int], digests: [UInt64]) throws -> [Int] {
        guard !digests.isEmpty else { return ids }
        let soft = tokens.imageSoftToken
        return try NFKMLXVisionChat.mediaKey(inputIds: ids, isMedia: { $0 == soft },
                                             media: digests.map { (digest: $0, tokenCount: tokens.tokensPerImage) })
    }

    /// The decoder's input embeddings with the soft tokens spliced at the placeholder positions.
    public func fusedEmbeddings(tokens ids: [Int], softTokens: MLXArray?) -> MLXArray {
        // A placeholder id past the embedding table (the 262144 image token against a 262144-row
        // table, as the text-only sizes carry) embeds as the pad token, as the reference substitutes.
        let rows = decoder.configuration.vocabularySize
        let embedded = ids.map { $0 == tokens.imageSoftToken && $0 >= rows ? tokens.padToken : $0 }
        let embeddings = decoder.embed(MLXArray(embedded.map(Int32.init)).reshaped([1, ids.count]))
        guard let softTokens else { return embeddings }
        return NFKMLXGemma4Fusion.fuse(textEmbeddings: embeddings, softTokens: softTokens,
                                       isPlaceholder: ids.map { $0 == tokens.imageSoftToken })
    }

    /// The logits over a whole fused sequence, `[1, length, vocabulary]` — the prefill with no cache,
    /// which is what a parity record compares against.
    public func logits(tokens ids: [Int], softTokens: MLXArray?) -> MLXArray {
        let hidden = decoder.hiddenStates(fromEmbeddings: fusedEmbeddings(tokens: ids, softTokens: softTokens),
                                          blockIds: blockIds(for: ids))
        return decoder.logits(fromHidden: hidden)
    }

    // MARK: Generation

    /// Generates a continuation of `ids` (with `image`'s soft tokens at its placeholders), one token
    /// at a time through a hybrid cache, reporting each token to `onToken` and stopping at
    /// `maxTokens`, a stop token, or when `onToken` returns false.
    @discardableResult
    public func generate(tokens ids: [Int], image: Any? = nil,
                         options: NFKMLXGenerationOptions = NFKMLXGenerationOptions(),
                         onToken: (Int) -> Bool = { _ in true }) throws -> [Int] {
        try generate(tokens: ids, images: try image.map { [try preparedImage($0)] } ?? [], options: options,
                     promptCache: nil, onToken: onToken)
    }

    @discardableResult
    func generate(tokens ids: [Int], image: (pixels: MLXArray, digest: UInt64)?, options: NFKMLXGenerationOptions,
                  promptCache: NFKMLXGemma3PromptCache?, onToken: (Int) -> Bool) throws -> [Int] {
        try generate(tokens: ids, images: image.map { [$0] } ?? [], options: options, promptCache: promptCache,
                     onToken: onToken)
    }

    /// ``generate(tokens:image:options:onToken:)`` continuing from `promptCache`, which prefills only
    /// what `ids` adds to the tokens it holds and records what this run feeds.
    ///
    /// @discussion The cache holds the prompt's key (``conversationKey(tokens:digest:)``), so a prompt with the
    /// same image continues past it and one with another image stops at its first position. The tokens of one
    /// image attend to each other in both directions, so a resume inside the image starts at its first token.
    /// The vision tower runs only where the positions to prefill reach the image.
    /// ``generate(tokens:image:options:onToken:)`` over a prompt holding one soft-token run per prepared image
    /// (``preparedImages(_:panAndScan:)``), continuing from `promptCache`, which prefills only what `ids` adds to
    /// the tokens it holds and records what this run feeds.
    ///
    /// @discussion The cache holds the prompt's key (``conversationKey(tokens:digests:)``), so a prompt with the
    /// same images continues past them and one with another image stops at its first position. The tokens of one
    /// image attend to each other in both directions, so a resume inside an image starts at its first token, and a
    /// chunked prefill (``NFKMLXGenerationOptions/prefillChunkSize``) never ends a chunk inside one. The vision
    /// tower runs only for the images whose positions are still to prefill. A constraint
    /// (``NFKMLXGenerationOptions/constraint``) masks every step, and a constrained run, a run with images, and a
    /// looped run decode without the draft. The cache stores under ``NFKMLXGenerationOptions/cacheQuantization``.
    @discardableResult
    func generate(tokens ids: [Int], images: [(pixels: MLXArray, digest: UInt64)], options: NFKMLXGenerationOptions,
                  promptCache: NFKMLXGemma3PromptCache?, onToken: (Int) -> Bool) throws -> [Int] {
        let key = try conversationKey(tokens: ids, digests: images.map(\.digest))
        let blocks = blockIds(for: ids)
        var start = promptCache?.align(to: key) ?? 0
        if let blocks, start > 0, start < ids.count, blocks[start] >= 0, blocks[start - 1] == blocks[start] {
            let first = blocks[..<start].lastIndex { $0 != blocks[start] }.map { $0 + 1 } ?? 0
            start = promptCache?.rollback(by: start - first) ?? 0
        }
        let cache = promptCache?.cache ?? decoder.makeCache(quantization: options.cacheQuantization)
        if let seed = options.seed { MLXRandom.seed(seed) }
        let stops = options.stopTokens.isEmpty ? Set([tokens.endOfSequence, tokens.endOfTurn]) : options.stopTokens

        var hidden = try prefill(ids, from: start, images: images, blocks: blocks, cache: cache,
                                 chunkSize: options.prefillChunkSize, promptCache: promptCache)
        let continued = promptCache
        continued?.record(Array(key[start...]))
        let cursor = options.constraint?.makeCursor()
        let penalty = NFKMLXRepetitionPenalty(options.repetitionPenalty, prompt: ids)
        if let draft, images.isEmpty, cursor == nil, decoder.activeLoopedDepth == nil, options.draftTokens > 0 {
            return try speculate(after: hidden, prompt: ids, cache: cache, promptCache: continued, draft: draft,
                                 options: options, penalty: penalty, stops: stops, onToken: onToken)
        }
        var produced = [Int]()
        for _ in 0 ..< Swift.max(options.maxTokens, 0) {
            var last = decoder.logits(fromHidden: hidden[0..., (hidden.dim(1) - 1)...]).reshaped([-1])
            if let cursor {
                if cursor.isExhausted { break }
                last = last + cursor.allowedTokenMask().asType(last.dtype)
            }
            last = penalty?.penalized(last) ?? last
            let next = NFKMLXLanguageNet.sample(last, options: options)
            if stops.contains(next) || (cursor != nil && next == cursor?.endToken) { break }
            produced.append(next)
            cursor?.accept(next)
            penalty?.append(next)
            if !onToken(next) { break }
            hidden = decoder.hiddenStates(
                fromEmbeddings: decoder.embed(MLXArray([Int32(next)]).reshaped([1, 1])), cache: cache)
            try verifyStream(clearing: promptCache)
            continued?.record([next])
        }
        return produced
    }

    /// The logits at the last position of `ids`, each image's soft tokens spliced at its placeholders, from an
    /// empty cache.
    func lastLogits(tokens ids: [Int], images: [(pixels: MLXArray, digest: UInt64)]) throws -> MLXArray {
        let hidden = try prefill(ids, from: 0, images: images, blocks: blockIds(for: ids), cache: decoder.makeCache(),
                                 chunkSize: nil, promptCache: nil)
        return decoder.logits(fromHidden: hidden[0..., (hidden.dim(1) - 1)...]).reshaped([-1])
    }

    /// The hidden states after prefilling `ids` from `start` through `cache`: one pass, or passes of at most
    /// `chunkSize` positions where it is positive, each ending outside an image's soft-token run so the run's
    /// bidirectional attention stays whole. Each image's soft tokens are spliced at its placeholders.
    private func prefill(_ ids: [Int], from start: Int, images: [(pixels: MLXArray, digest: UInt64)], blocks: [Int]?,
                         cache: NFKMLXGemma3Cache, chunkSize: Int?, promptCache: NFKMLXGemma3PromptCache?) throws -> MLXArray {
        let soft = tokens.imageSoftToken
        var heldImages = ids[..<start].filter { $0 == soft }.count / Swift.max(tokens.tokensPerImage, 1)
        var position = start
        var hidden: MLXArray?
        repeat {
            var end = ids.count
            if let chunkSize, chunkSize > 0, position + chunkSize < ids.count {
                end = position + chunkSize
                if let blocks {
                    while end < ids.count, end > position, blocks[end] >= 0, blocks[end - 1] == blocks[end] { end += 1 }
                }
            }
            let fed = Array(ids[position ..< end])
            let runs = fed.filter { $0 == soft }.count / Swift.max(tokens.tokensPerImage, 1)
            let pieces = try images[heldImages ..< Swift.min(heldImages + runs, images.count)].map { try softTokens(pixels: $0.pixels) }
            heldImages += runs
            let spliced = pieces.isEmpty ? nil : (pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 1))
            let state = decoder.hiddenStates(fromEmbeddings: fusedEmbeddings(tokens: fed, softTokens: spliced),
                                             cache: cache, blockIds: blocks)
            try verifyStream(clearing: promptCache)
            hidden = state
            if end < ids.count { eval(state) }
            position = end
        } while position < ids.count
        return hidden!
    }

    /// The best continuation of the text prompt `ids` a `decoding.beams`-wide beam search finds, without
    /// the end token that closed it, searched as transformers' `generate(num_beams:)` searches it; see
    /// ``NFKMLXLanguageNet/beamSearch(prompt:decoding:)``. The prompt runs once through a hybrid cache whose
    /// rows are copied to every beam. Throws a failed read of a streamed layer. Introduced in InferKit 0.4.0.
    public func beamSearch(tokens ids: [Int], decoding: NFKMLXSeq2SeqDecoding) throws -> [Int] {
        try beamHypothesis(tokens: ids, decoding: decoding)?.tokens ?? []
    }

    /// ``beamSearch(tokens:decoding:)``'s best hypothesis with its score, or nil where none was scored.
    func beamHypothesis(tokens ids: [Int], decoding: NFKMLXSeq2SeqDecoding) throws -> NFKMLXSeq2SeqDecoder.Hypothesis? {
        guard !ids.isEmpty, decoding.maxTokens > 0 else { return nil }
        var search = decoding
        search.beams = Swift.max(decoding.beams, 1)
        let cache = decoder.makeCache()
        let hidden = decoder.hiddenStates(fromEmbeddings: fusedEmbeddings(tokens: ids, softTokens: nil),
                                          cache: cache, blockIds: blockIds(for: ids))
        try decoder.verifyStream()
        let last = decoder.logits(fromHidden: hidden[0..., (hidden.dim(1) - 1)...])
        cache.reorder(MLXArray.zeros([search.beams], dtype: .int32))
        return try NFKMLXSeq2SeqDecoder.beamSearch(prefix: ids, logits: broadcast(last, to: [search.beams, 1, last.dim(-1)]),
                                                   decoding: search) { rows, tokens in
            cache.reorder(rows)
            let state = decoder.hiddenStates(fromEmbeddings: decoder.embed(tokens), cache: cache)
            try decoder.verifyStream()
            return decoder.logits(fromHidden: state)
        }
    }

    /// The rest of a generation whose prompt `hidden` ends, with `draft` proposing each round's tokens
    /// and one pass of this model verifying them.
    ///
    /// @discussion A verifying pass appends the round's first token and every proposal, and the
    /// rejected proposals are rolled back. That rollback always succeeds: the sliding cache trims to its
    /// window before it appends, so it holds every row the rollback removes. The draft fed itself every
    /// proposal but the last, one token a pass, so it is rolled back one fewer, or fed the last where all
    /// were kept. Past its window a single-token cache keeps too few rows to roll back more than one, and
    /// the draft then starts over from every token this model holds rows for.
    private func speculate(after hidden: MLXArray, prompt ids: [Int], cache: NFKMLXGemma3Cache,
                           promptCache: NFKMLXGemma3PromptCache?, draft: NFKMLXGemma3Model,
                           options: NFKMLXGenerationOptions, penalty: NFKMLXRepetitionPenalty?, stops: Set<Int>,
                           onToken: (Int) -> Bool) throws -> [Int] {
        let proposalsPerRound = Swift.max(options.draftTokens, 1)
        let drafter = draft.decoder
        var draftCache = NFKMLXGemma3Cache(layerCount: drafter.configuration.layerCount,
                                           slidingWindow: drafter.configuration.slidingWindow)
        func prefillDraft(_ tokens: [Int]) {
            draftCache = NFKMLXGemma3Cache(layerCount: drafter.configuration.layerCount,
                                           slidingWindow: drafter.configuration.slidingWindow)
            let embedded = drafter.embed(MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count]))
            eval(drafter.hiddenStates(fromEmbeddings: embedded, cache: draftCache))
        }
        var held = ids
        prefillDraft(held)
        func draftRow(after token: Int) -> MLXArray {
            let state = drafter.hiddenStates(fromEmbeddings: drafter.embed(MLXArray([Int32(token)]).reshaped([1, 1])),
                                             cache: draftCache)
            return drafter.logits(fromHidden: state).reshaped([-1])
        }

        var report = NFKMLXSpeculativeReport()
        defer { lastSpeculativeReport = report }
        var produced = [Int]()
        func emit(_ token: Int) -> Bool {
            guard produced.count < options.maxTokens, !stops.contains(token) else { return false }
            produced.append(token)
            penalty?.append(token)
            return onToken(token)
        }

        let first = decoder.logits(fromHidden: hidden[0..., (hidden.dim(1) - 1)...]).reshaped([-1])
        var next = NFKMLXLanguageNet.sample(penalty?.penalized(first) ?? first, options: options)
        guard emit(next) else { return produced }
        while produced.count < options.maxTokens {
            var proposals = [Int]()
            var distributions = [MLXArray]()
            var fed = next
            for _ in 0 ..< proposalsPerRound {
                var row = draftRow(after: fed)
                row = penalty?.penalized(row, after: proposals) ?? row
                if options.temperature > 0 {
                    let distribution = NFKMLXLanguageNet.probabilities(of: row, options: options)
                    distributions.append(distribution)
                    fed = MLXRandom.categorical(log(distribution)).item(Int.self)
                } else {
                    fed = row.argMax().item(Int.self)
                }
                proposals.append(fed)
            }

            // Row j predicts what follows the j-th input, so row j judges proposal j and the last row
            // predicts what follows the final proposal.
            let batch = [next] + proposals
            let verified = decoder.hiddenStates(
                fromEmbeddings: decoder.embed(MLXArray(batch.map { Int32($0) }).reshaped([1, batch.count])), cache: cache)
            try verifyStream(clearing: promptCache)
            var rows = decoder.logits(fromHidden: verified)[0]
            rows = penalty?.penalized(rows: rows, proposals: proposals) ?? rows
            let (accepted, following) = options.temperature > 0
                ? NFKMLXLanguageNet.verifyBySampling(rows: rows, proposals: proposals,
                                                     proposalDistributions: distributions, options: options)
                : NFKMLXLanguageNet.verifyGreedily(rows: rows, proposals: proposals)
            report.rounds += 1
            report.proposed += proposals.count
            report.accepted += accepted

            let rejected = proposals.count - accepted
            guard cache.rollback(by: rejected, kinds: decoder.slotKinds) else {
                promptCache?.reset()
                throw NFKMLXError.unsupportedConfiguration("the cache could not roll back \(rejected) rejected proposals")
            }
            promptCache?.record(Array(batch.prefix(1 + accepted)))
            held += batch.prefix(1 + accepted)
            if rejected == 0 {
                eval(draftRow(after: proposals[proposals.count - 1]))
            } else if !draftCache.rollback(by: rejected - 1, kinds: drafter.configuration.layerTypes) {
                prefillDraft(held)
            }

            for token in proposals.prefix(accepted) {
                guard emit(token) else { return produced }
            }
            guard emit(following) else { return produced }
            next = following
        }
        return produced
    }

    /// Throws a streamed decoder's failed read, emptying `promptCache`, whose cache the failed pass
    /// left holding a skipped layer's positions.
    private func verifyStream(clearing promptCache: NFKMLXGemma3PromptCache?) throws {
        do {
            try decoder.verifyStream()
        } catch {
            promptCache?.reset()
            throw error
        }
    }

    /// The text of a token sequence, the markers left out.
    public func decode(_ ids: [Int]) -> String { tokenizer.decode(ids, skipSpecial: true) }

    /// Answers a question about an image (or, with no image, a plain question) through the chat
    /// template, greedily.
    public func answer(image: Any?, question: String, maxTokens: Int = 64) throws -> String {
        var options = NFKMLXGenerationOptions()
        options.maxTokens = maxTokens
        options.temperature = 0
        let ids = chatTokens(messages: [["role": "user", "content": question]], withImage: image != nil)
        return decode(try generate(tokens: ids, image: image, options: options))
    }
}
