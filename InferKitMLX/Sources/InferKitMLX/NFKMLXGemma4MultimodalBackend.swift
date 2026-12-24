//
//  NFKMLXGemma4MultimodalBackend.swift
//  InferKitMLX
//
//  Text generation from a Gemma 4 release with a picture, a video, or a recording in the prompt: the release's vision
//  and audio paths (the towers, or the 12B's block and frame embedders), their embedders, and the
//  decoder, joined through `NFKMLXGemma4ConditionalGeneration`.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXRandom

/// A Gemma 4 release's towers and decoder, assembled for the multimodal backend.
final class NFKGemma4MultimodalModel: @unchecked Sendable {
    let chain: NFKMLXGemma4ConditionalGeneration
    let decoder: any NFKGemma4SplicingDecoder
    let tokenizer: NFKMLXGemmaTokenizer
    /// The release's chat template, or nil to build Gemma 4's turns without one.
    let chatTemplate: String?
    /// The positions the release's text configuration states, which bound a prompt and its reply.
    let contextLength: Int?
    /// The sampling the release's generation config sets: step 3 of ``NFKMLXGenerationOptions``' sampling order.
    let releaseSampling: NFKMLXReleaseSampling?

    convenience init(decoder: NFKMLXGemmaNet, vision: (tower: NFKMLXGemma4VisionNet, embedder: NFKMLXGemma4MultimodalEmbedder)?,
                     audio: (tower: NFKMLXGemma4AudioNet, embedder: NFKMLXGemma4MultimodalEmbedder)?,
                     imageProcessor: NFKMLXGemma4ImageProcessor, tokenizer: NFKMLXGemmaTokenizer,
                     imageTokenId: Int, audioTokenId: Int, videoTokenId: Int? = nil, chatTemplate: String? = nil,
                     contextLength: Int? = nil, releaseSampling: NFKMLXReleaseSampling? = nil) {
        self.init(splicing: decoder, visionPath: vision.map { .tower($0.tower, $0.embedder) },
                  audioPath: audio.map { .tower($0.tower, $0.embedder) }, imageProcessor: imageProcessor,
                  tokenizer: tokenizer, imageTokenId: imageTokenId, audioTokenId: audioTokenId, videoTokenId: videoTokenId,
                  chatTemplate: chatTemplate, contextLength: contextLength, releaseSampling: releaseSampling)
    }

    /// A model over any Gemma 4 decoder and media path, the 12B unified release's included. `videoTokenId` is the
    /// placeholder a video's frames take, or nil where the model reads no video.
    init(splicing decoder: any NFKGemma4SplicingDecoder, visionPath: NFKGemma4VisionPath?, audioPath: NFKGemma4AudioPath?,
         imageProcessor: NFKMLXGemma4ImageProcessor, tokenizer: NFKMLXGemmaTokenizer,
         imageTokenId: Int, audioTokenId: Int, videoTokenId: Int? = nil, chatTemplate: String? = nil,
         contextLength: Int? = nil, releaseSampling: NFKMLXReleaseSampling? = nil) {
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.chatTemplate = chatTemplate
        self.contextLength = contextLength
        self.releaseSampling = releaseSampling
        chain = NFKMLXGemma4ConditionalGeneration(
            splicing: decoder, vision: visionPath, audio: audioPath, imageProcessor: imageProcessor,
            imageTokenId: imageTokenId, audioTokenId: audioTokenId, videoTokenId: videoTokenId,
            padTokenId: tokenizer.id(forToken: "<pad>") ?? 0)
    }

    /// The projected soft tokens of `image`, `[count, hidden]`, one per real pooled cell of the resized
    /// image. See ``NFKMLXGemma4ConditionalGeneration/visionSoftTokens(for:)``.
    func visionSoftTokens(_ image: CGImage) throws -> MLXArray {
        guard let soft = chain.visionSoftTokens(for: image) else {
            throw NFKMLXError.unsupportedConfiguration("the release reads no pictures")
        }
        return soft
    }

    /// The projected soft tokens of a 16 kHz waveform, `[count, hidden]`.
    func audioSoftTokens(_ waveform: [Float]) throws -> MLXArray {
        guard let soft = chain.audioSoftTokens(for: waveform) else {
            throw NFKMLXError.unsupportedConfiguration("the release reads no recordings")
        }
        return soft
    }

    /// The modules whose weights the model holds.
    var modules: [Module] { [decoder] + chain.towerModules }

    /// An image prepared for the tower at `softTokenBudget` soft tokens (the release's budget where nil), with
    /// its soft-token count and pixel digest.
    func preparedImage(_ image: CGImage, softTokenBudget: Int? = nil) throws -> NFKGemma4PreparedImage {
        guard let prepared = try chain.preparedImage(image, softTokenBudget: softTokenBudget) else {
            throw NFKMLXError.unsupportedConfiguration("the release reads no pictures")
        }
        return prepared
    }

    /// A video's sampled frames prepared for the vision path.
    func preparedVideo(_ clip: NFKGemma4Clip) throws -> NFKGemma4PreparedVideo {
        guard chain.placeholderIds.video != nil, let prepared = try chain.preparedVideo(clip) else {
            throw NFKMLXError.unsupportedConfiguration("the release reads no video")
        }
        return prepared
    }

    /// A recording's soft tokens and the digest of its features.
    func preparedAudio(_ waveform: [Float]) throws -> (soft: MLXArray, digest: UInt64) {
        guard let prepared = chain.preparedAudio(waveform) else {
            throw NFKMLXError.unsupportedConfiguration("the release reads no recordings")
        }
        return prepared
    }

    /// The key a conversation keeps `tokens` under: the ids, with each image's and the clip's placeholder
    /// positions keyed by their digests, in prompt order.
    func conversationKey(_ tokens: [Int], images: [NFKGemma4PreparedImage], audio: UInt64?,
                         video: NFKGemma4PreparedVideo? = nil) throws -> [Int] {
        var key = tokens
        if !images.isEmpty {
            let token = chain.placeholderIds.image
            key = try NFKMLXVisionChat.mediaKey(inputIds: key, isMedia: { $0 == token },
                                                media: images.map { ($0.digest, $0.count) })
        }
        if let video, let token = chain.placeholderIds.video {
            key = try NFKMLXVisionChat.mediaKey(inputIds: key, isMedia: { $0 == token },
                                                media: video.frames.map { ($0.digest, $0.count) })
        }
        if let audio {
            let token = chain.placeholderIds.audio
            key = try NFKMLXVisionChat.mediaKey(inputIds: key, isMedia: { $0 == token },
                                                media: [(audio, key.filter { $0 == token }.count)])
        }
        return key
    }

    /// The prompt with each image's expansion, `<|image>`, one `<|image|>` per soft token, and `<image|>`, at
    /// the start of the user turn it belongs to; a video's frames after the first user turn's images, each as its
    /// timestamp, `<|image>`, one `<|video|>` per soft token, and `<image|>`, spaced apart; and the recording's
    /// `<|audio>`, one `<|audio|>` per soft token, and `<audio|>`, after the text of the first user turn, where the
    /// model cards place audio.
    ///
    /// @discussion `imageTokens` holds each image's soft-token count in request order. A message states how many
    /// of the images it carries under its `NFKMessageMetadataKey` `imageCount`; where no message does, they all
    /// open the first user turn. A raw prompt is the one user turn. `thinking` is the template's thinking
    /// switch, as `NFKMLXGemmaLanguage.conversationText(_:template:mediaPrefix:thinking:)` takes it. A request that
    /// offers tools renders them through the release's template.
    func promptText(_ request: NFKInferenceRequest, imageTokens: [Int], audioTokens: Int?,
                    video: NFKGemma4PreparedVideo? = nil, thinking: Bool? = nil) throws -> String {
        let messages: [[String: Any]]
        if let conversation = try NFKMLXMessageContent.messages(of: request) {
            messages = conversation
        } else if let prompt = request.prompt {
            messages = [["role": "user", "content": prompt]]
        } else {
            throw NFKMLXError.unsupportedInput
        }
        let counts = try NFKMLXVisionPrompt.imageCounts(of: messages, total: imageTokens.count)
        var prefixes = [Int: String]()
        var next = 0
        for (index, count) in counts.enumerated() where count > 0 {
            prefixes[index] = imageTokens[next ..< next + count].map {
                "<|image>" + String(repeating: "<|image|>", count: $0) + "<image|>"
            }.joined()
            next += count
        }
        var suffixes = [Int: String]()
        let firstUser = messages.firstIndex { $0["role"] as? String == "user" }
        if video != nil || audioTokens != nil, firstUser == nil {
            throw NFKMLXError.unsupportedConfiguration("the messages carry no user turn to place the media in")
        }
        if let video, let first = firstUser {
            prefixes[first, default: ""] += video.expansion
        }
        if let audioTokens, let first = firstUser {
            suffixes[first] = "<|audio>" + String(repeating: "<|audio|>", count: audioTokens) + "<audio|>"
        }
        return try NFKMLXGemmaLanguage.conversationText(
            messages, template: chatTemplate, mediaPrefixes: prefixes, mediaSuffixes: suffixes, thinking: thinking,
            tools: try NFKGemmaToolRendering(request: request, template: chatTemplate,
                                         source: NFKMLXGemmaLanguage.gemmaMultimodalModelName))
    }
}

extension NFKMLXGemmaLanguage {

    /// The registry name the multimodal Gemma 4 backend builds under. Introduced in InferKit 0.4.0.
    @objc public static let gemmaMultimodalModelName = "gemma4-multimodal"

    /// The request inputs the multimodal backend reads.
    static let multimodalInputKeys: Set<String> = [NFKInputPrompt, NFKInputMessages, NFKInputImage, NFKInputImages,
                                                    NFKInputAudio, NFKInputVideo]

    /// The request parameters the multimodal backend reads, the loop keys among them.
    static let multimodalParameterKeys: Set<String> = Set([NFKParameterTemperature, NFKParameterTopP, NFKParameterTopK,
                                                           NFKParameterMaxTokens, NFKParameterSeed,
                                                           NFKParameterRepetitionPenalty, NFKParameterStopSequences,
                                                           NFKParameterConversationKey, NFKParameterReasoningEffort,
                                                           NFKMLXGenerationParameterKey.reusesPromptCache,
                                                           NFKParameterTools, NFKMLXGenerationParameterKey.toolCallFormat,
                                                           NFKMLXGenerationParameterKey.imageTokenBudget,
                                                           NFKParameterVideoFrameCount])
        .union(NFKMLXLoopedDepth.parameterKeys)

    /// The samples an `NFKAudioAsset` or raw WAV bytes carry, resampled to 16 kHz, the rate the audio
    /// tower is trained at.
    static func waveform(_ request: NFKInferenceRequest) -> [Float]? {
        request.input(forKey: NFKInputAudio).flatMap(waveform(of:))
    }

    /// The samples of an `NFKAudioAsset` or WAV bytes at 16 kHz.
    static func waveform(of value: Any) -> [Float]? {
        var clip: (samples: [Float], sampleRate: Int)?
        if let asset = value as? NFKAudioAsset, let url = asset.fileURL, let data = try? Data(contentsOf: url) {
            clip = NFKMLXWaveFile.read(data)
        } else if let data = value as? Data {
            clip = NFKMLXWaveFile.read(data)
        }
        return clip.map { NFKMLXAudioRate.matched($0.samples, from: $0.sampleRate, to: 16_000) }
    }

    /// The multimodal model behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` or `NFKInputMessages`, a `CGImage` or texture under
    /// `NFKInputImage` and more under `NFKInputImages`, and an `NFKAudioAsset` or WAV bytes under
    /// `NFKInputAudio`; an image or a clip needs a release that carries the matching tower. It returns the
    /// reply under `NFKOutputText`, the thinking it showed under `NFKOutputReasoning`, and the token counts
    /// under `NFKOutputUsage`. Parameters:
    /// `NFKParameterTemperature` (0, greedy), `NFKParameterMaxTokens` (unset, the room the context leaves),
    /// `NFKParameterSeed`, `NFKParameterReasoningEffort` (unset or light, no thinking), and
    /// `NFKMLXGenerationParameterKey.imageTokenBudget`. The prompt, its soft tokens
    /// spliced in, prefills the decoder's key-value cache, and each new token runs alone.
    static func multimodalBackend(_ model: NFKGemma4MultimodalModel, releaseDirectoryURL: URL? = nil) -> NFKMLXGemma4MultimodalBackend {
        NFKMLXGemma4MultimodalBackend(model: model, releaseDirectoryURL: releaseDirectoryURL)
    }

    static func visionConfiguration(_ json: [String: Any]) -> NFKMLXGemma4VisionConfiguration {
        let base = NFKMLXGemma4VisionConfiguration()
        func integer(_ key: String, _ fallback: Int) -> Int { (json[key] as? NSNumber)?.intValue ?? fallback }
        let rope = (json["rope_parameters"] as? [String: Any])?["rope_theta"] as? NSNumber
        return NFKMLXGemma4VisionConfiguration(
            hiddenSize: integer("hidden_size", base.hiddenSize), layerCount: integer("num_hidden_layers", base.layerCount),
            headCount: integer("num_attention_heads", base.headCount),
            keyValueHeadCount: integer("num_key_value_heads", base.keyValueHeadCount),
            headDimensions: integer("head_dim", base.headDimensions),
            intermediateSize: integer("intermediate_size", base.intermediateSize),
            patchSize: integer("patch_size", base.patchSize),
            positionEmbeddingSize: integer("position_embedding_size", base.positionEmbeddingSize),
            poolingKernelSize: integer("pooling_kernel_size", base.poolingKernelSize),
            rmsEpsilon: (json["rms_norm_eps"] as? NSNumber)?.floatValue ?? base.rmsEpsilon,
            ropeTheta: rope?.floatValue ?? base.ropeTheta,
            useClippedLinears: (json["use_clipped_linears"] as? NSNumber)?.boolValue ?? false,
            standardize: (json["standardize"] as? NSNumber)?.boolValue ?? false)
    }

    /// The audio tower geometry a release's `audio_config` states.
    static func audioConfiguration(_ json: [String: Any]) -> NFKMLXGemma4AudioConfiguration {
        let base = NFKMLXGemma4AudioConfiguration()
        func integer(_ key: String, _ fallback: Int) -> Int { (json[key] as? NSNumber)?.intValue ?? fallback }
        func float(_ key: String, _ fallback: Float) -> Float { (json[key] as? NSNumber)?.floatValue ?? fallback }
        return NFKMLXGemma4AudioConfiguration(
            hiddenSize: integer("hidden_size", base.hiddenSize), layerCount: integer("num_hidden_layers", base.layerCount),
            headCount: integer("num_attention_heads", base.headCount),
            convKernelSize: integer("conv_kernel_size", base.convKernelSize),
            chunkSize: integer("attention_chunk_size", base.chunkSize),
            contextLeft: integer("attention_context_left", base.contextLeft),
            contextRight: integer("attention_context_right", base.contextRight),
            residualWeight: float("residual_weight", base.residualWeight),
            gradientClipping: float("gradient_clipping", base.gradientClipping),
            attentionLogitCap: float("attention_logit_cap", base.attentionLogitCap),
            rmsEpsilon: float("rms_norm_eps", base.rmsEpsilon),
            subsampleChannels: (json["subsampling_conv_channels"] as? [Int]) ?? base.subsampleChannels,
            outputProjDims: integer("output_proj_dims", base.outputProjDims),
            useClippedLinears: (json["use_clipped_linears"] as? NSNumber)?.boolValue ?? false)
    }

    /// The release's arrays under `prefix`, renamed by `rename`.
    private static func arrays(inDirectory directory: URL, prefix: String,
                               rename: @escaping (String) -> String = { $0 }) throws -> [(String, MLXArray)] {
        try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, remap: { key in
            key.hasPrefix(prefix) ? rename(String(key.dropFirst(prefix.count))) : nil
        })
    }

    /// Builds the multimodal backend from a Gemma 4 release directory: the decoder, and every tower the
    /// release's `config.json` describes (`vision_config`, `audio_config`) with its embedder.
    ///
    /// @discussion A release without a tower answers a request that needs it with an error. The 12B unified
    /// release carries no towers: its pictures pass through its block embedder and its recordings through
    /// its frame embedder. The mixture's routed experts are held as `residency` says. The prompt renders through the release's chat
    /// template where it ships one. The towers and the decoder load at float32. Run
    /// inference off the render thread. Introduced in InferKit 0.4.0.
    @objc(gemmaMultimodalBackendWithDirectoryURL:residency:error:)
    public static func gemmaMultimodalBackend(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXGemma4MultimodalBackend {
        try gemmaMultimodalBackend(directoryURL: directoryURL, precision: .float32, residency: residency)
    }

    /// ``gemmaMultimodalBackend(directoryURL:residency:)`` with the decoder at `precision`.
    ///
    /// @discussion A dense decoder (the E-series and the 31B) that does not fit beside the towers streams
    /// the layers it cannot hold under ``NFKMLXResidency/automatic`` and ``NFKMLXResidency/streamed``,
    /// read in their turn on every pass; the plan counts the towers, which load first and stay held. A
    /// release larger than memory loads at its own precision (``NFKMLXWeightPrecision/checkpoint``). The
    /// release directory has to stay in place for the life of a paged or streamed backend. Introduced in
    /// InferKit 0.4.0.
    @objc(gemmaMultimodalBackendWithDirectoryURL:precision:residency:error:)
    public static func gemmaMultimodalBackend(directoryURL: URL, precision: NFKMLXWeightPrecision,
                                              residency: NFKMLXResidency) throws -> NFKMLXGemma4MultimodalBackend {
        let configURL = directoryURL.appendingPathComponent("config.json")
        guard let json = try JSONSerialization.jsonObject(with: Data(contentsOf: configURL)) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("config.json is not a JSON object")
        }
        guard let tokenizer = NFKMLXGemmaTokenizer(directoryURL: directoryURL) else {
            throw NFKMLXError.unsupportedConfiguration("the Gemma release has no readable tokenizer.json")
        }
        if try isUnified(configURL) {
            return try unifiedMultimodalBackend(directoryURL: directoryURL, json: json, tokenizer: tokenizer,
                                                precision: precision, residency: residency)
        }
        let decoder = makeNet(try configuration(fromHuggingFace: configURL))
        let hidden = decoder.configuration.hiddenSize

        var vision: (tower: NFKMLXGemma4VisionNet, embedder: NFKMLXGemma4MultimodalEmbedder)?
        var imageProcessor = NFKMLXGemma4ImageProcessor()
        if let visionJSON = json["vision_config"] as? [String: Any] {
            let geometry = visionConfiguration(visionJSON)
            let tower = makeVisionNet(geometry)
            try NFKMLXWeights.apply(arrays(inDirectory: directoryURL, prefix: "model.vision_tower.") {
                $0.replacingOccurrences(of: "encoder.layers.", with: "encoder_layers.")
            }, to: tower)
            let embedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: geometry.hiddenSize, textHidden: hidden,
                                                          eps: geometry.rmsEpsilon)
            try NFKMLXWeights.apply(arrays(inDirectory: directoryURL, prefix: "model.embed_vision."), to: embedder)
            vision = (tower, embedder)
            imageProcessor = NFKMLXGemma4ImageProcessor(
                patchSize: geometry.patchSize, poolingKernelSize: geometry.poolingKernelSize,
                maxSoftTokens: (json["vision_soft_tokens_per_image"] as? NSNumber)?.intValue ?? 280)
        }
        var audio: (tower: NFKMLXGemma4AudioNet, embedder: NFKMLXGemma4MultimodalEmbedder)?
        if let audioJSON = json["audio_config"] as? [String: Any] {
            let geometry = audioConfiguration(audioJSON)
            let tower = makeAudioNet(geometry)
            try loadAudioWeights(arrays(inDirectory: directoryURL, prefix: "model.audio_tower."), into: tower)
            let embedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: geometry.outputProjDims, textHidden: hidden,
                                                          eps: geometry.rmsEpsilon)
            try NFKMLXWeights.apply(arrays(inDirectory: directoryURL, prefix: "model.embed_audio."), to: embedder)
            audio = (tower, embedder)
        }
        let towers: [Module] = [vision?.tower, vision?.embedder, audio?.tower, audio?.embedder].compactMap { $0 }
        try loadWeights(into: decoder, fromDirectory: directoryURL, precision: precision, residency: residency,
                        streams: true, besides: towers.reduce(0) { $0 + NFKMLXLanguage.heldBytes(of: $1) })
        let model = NFKGemma4MultimodalModel(
            decoder: decoder, vision: vision, audio: audio, imageProcessor: imageProcessor, tokenizer: tokenizer,
            imageTokenId: (json["image_token_id"] as? NSNumber)?.intValue ?? tokenizer.id(forToken: "<|image|>") ?? 258_880,
            audioTokenId: (json["audio_token_id"] as? NSNumber)?.intValue ?? tokenizer.id(forToken: "<|audio|>") ?? 258_881,
            videoTokenId: (json["video_token_id"] as? NSNumber)?.intValue ?? tokenizer.id(forToken: "<|video|>"),
            chatTemplate: NFKMLXLanguage.chatTemplate(inDirectory: directoryURL),
            contextLength: ((json["text_config"] as? [String: Any])?["max_position_embeddings"] as? NSNumber)?.intValue,
            releaseSampling: NFKMLXReleaseSampling(directoryURL: directoryURL))
        return multimodalBackend(model, releaseDirectoryURL: directoryURL)
    }

    /// The multimodal backend over the 12B unified release: its decoder, the block embedder its `vision_config`
    /// describes (`model.vision_embedder`, `model.embed_vision`), and the frame embedder its `audio_config`
    /// describes (`model.embed_audio`).
    private static func unifiedMultimodalBackend(directoryURL: URL, json: [String: Any], tokenizer: NFKMLXGemmaTokenizer,
                                                 precision: NFKMLXWeightPrecision,
                                                 residency: NFKMLXResidency) throws -> NFKMLXGemma4MultimodalBackend {
        let decoder = makeUnifiedNet(try unifiedConfiguration(fromHuggingFace: directoryURL.appendingPathComponent("config.json")))
        let hidden = decoder.configuration.hiddenSize
        func integer(_ object: [String: Any], _ key: String) -> Int? { (object[key] as? NSNumber)?.intValue }
        func epsilon(_ object: [String: Any]) -> Float { (object["rms_norm_eps"] as? NSNumber)?.floatValue ?? 1e-6 }

        var vision: NFKGemma4VisionPath?
        var imageProcessor = NFKMLXGemma4ImageProcessor()
        if let visionJSON = json["vision_config"] as? [String: Any] {
            let side = integer(visionJSON, "model_patch_size")
                ?? (integer(visionJSON, "patch_size") ?? 16) * (integer(visionJSON, "pooling_kernel_size") ?? 3)
            let width = integer(visionJSON, "mm_embed_dim") ?? hidden
            let blocks = NFKMLXGemma4UnifiedVisionEmbedder(blockWidth: 3 * side * side, hidden: width,
                                                           positions: integer(visionJSON, "mm_posemb_size") ?? 1120)
            try NFKMLXWeights.apply(arrays(inDirectory: directoryURL, prefix: "model.vision_embedder."), to: blocks)
            let embedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: integer(visionJSON, "output_proj_dims") ?? width,
                                                          textHidden: hidden, eps: epsilon(visionJSON))
            try NFKMLXWeights.apply(arrays(inDirectory: directoryURL, prefix: "model.embed_vision."), to: embedder)
            vision = .blocks(blocks, embedder)
            imageProcessor = NFKMLXGemma4ImageProcessor(
                patchSize: side, poolingKernelSize: 1,
                maxSoftTokens: integer(json, "vision_soft_tokens_per_image") ?? integer(visionJSON, "num_soft_tokens") ?? 280)
        }
        var audio: NFKGemma4AudioPath?
        if let audioJSON = json["audio_config"] as? [String: Any] {
            let samples = integer(audioJSON, "audio_samples_per_token") ?? NFKMLXGemma4UnifiedAudio.samplesPerToken
            let embedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: integer(audioJSON, "output_proj_dims") ?? samples,
                                                          textHidden: hidden, eps: epsilon(audioJSON))
            try NFKMLXWeights.apply(arrays(inDirectory: directoryURL, prefix: "model.embed_audio."), to: embedder)
            audio = .frames(samplesPerToken: samples, embedder)
        }
        let media = (vision?.modules ?? []) + (audio?.modules ?? [])
        try loadUnifiedWeights(into: decoder, fromDirectory: directoryURL, precision: precision, residency: residency,
                               streams: true, reserving: media.reduce(0) { $0 + NFKMLXLanguage.heldBytes(of: $1) })
        let model = NFKGemma4MultimodalModel(
            splicing: decoder, visionPath: vision, audioPath: audio, imageProcessor: imageProcessor, tokenizer: tokenizer,
            imageTokenId: integer(json, "image_token_id") ?? tokenizer.id(forToken: "<|image|>") ?? 258_880,
            audioTokenId: integer(json, "audio_token_id") ?? tokenizer.id(forToken: "<|audio|>") ?? 258_881,
            videoTokenId: integer(json, "video_token_id") ?? tokenizer.id(forToken: "<|video|>"),
            chatTemplate: NFKMLXLanguage.chatTemplate(inDirectory: directoryURL),
            contextLength: ((json["text_config"] as? [String: Any]).flatMap { integer($0, "max_position_embeddings") }),
            releaseSampling: NFKMLXReleaseSampling(directoryURL: directoryURL))
        return multimodalBackend(model, releaseDirectoryURL: directoryURL)
    }

    /// ``gemmaMultimodalBackend(directoryURL:residency:)`` under ``NFKMLXResidency/automatic``.
    /// Introduced in InferKit 0.4.0.
    @objc(gemmaMultimodalBackendWithDirectoryURL:error:)
    public static func gemmaMultimodalBackend(directoryURL: URL) throws -> NFKMLXGemma4MultimodalBackend {
        try gemmaMultimodalBackend(directoryURL: directoryURL, residency: .automatic)
    }

    /// Downloads a Gemma 4 release, such as `google/gemma-4-E2B-it`, and builds its multimodal backend.
    ///
    /// @discussion The download is the one ``gemmaBackend(repo:revision:cacheDirectoryURL:)`` fetches, at
    /// the same revision; the towers sit in the same weights. A cached file is not fetched again. The call
    /// blocks on the network; call it off the render thread. Introduced in InferKit 0.4.0.
    @objc(gemmaMultimodalBackendWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func gemmaMultimodalBackend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                                              residency: NFKMLXResidency) throws -> NFKMLXGemma4MultimodalBackend {
        try NFKMLXBuildHolds.keeping {
            try gemmaMultimodalBackend(directoryURL: try NFKMLXReleaseDownload.directory(
                repo: repo, revision: downloadRevision(repo: repo, revision: revision), cacheDirectoryURL: cacheDirectoryURL,
                required: requiredFiles, optional: optionalFiles, weights: weightFiles), residency: residency)
        }
    }

    /// The asynchronous form of ``gemmaMultimodalBackend(repo:revision:cacheDirectoryURL:residency:)``.
    /// The handler runs on a background queue. Introduced in InferKit 0.4.0.
    @objc(gemmaMultimodalBackendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func gemmaMultimodalBackend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                                              residency: NFKMLXResidency,
                                              completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try gemmaMultimodalBackend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                                       residency: residency)
        }
    }

    /// Registers the multimodal backend under ``gemmaMultimodalModelName``. The registry's URL is the
    /// release directory; nil is refused. Introduced in InferKit 0.4.0.
    @objc public static func registerMultimodal() {
        NFKMLXGenerationBackend.registerDirectoryModel(gemmaMultimodalModelName) {
            try gemmaMultimodalBackend(directoryURL: $0)
        }
    }
}

/// Text generation from a Gemma 4 release with a picture, a video, or a recording in the prompt.
///
/// @discussion The backend reads `NFKInputPrompt` or `NFKInputMessages`, a `CGImage` or texture under
/// `NFKInputImage`, more under `NFKInputImages`, and a recording under `NFKInputAudio`.
/// A lone `NFKInputPrompt` is one user turn in the release's chat format. The images open the user turns that carry them,
/// as each message's `NFKMessageMetadataKey` `imageCount` states, or the first user turn where none states one;
/// the clip follows the first user turn's text, where the model cards place audio. Each image takes up to the soft tokens
/// `NFKMLXGenerationParameterKey.imageTokenBudget` sets, or the release's budget without it.
/// An `NFKParameterReasoningEffort` other than light and `none` turns the release's thinking on, and the reply's thinking channel
/// comes back under `NFKOutputReasoning`, apart from the answer. `NFKParameterTools` offers functions through the
/// release's template, and a call comes back under `NFKOutputToolCalls` with the turn under
/// `NFKOutputAssistantMessage`.
/// The prompt, its soft tokens spliced in, prefills the decoder's cache, and each new token runs alone. A request
/// continues the conversation its `NFKParameterConversationKey` names, or, naming none, the kept conversation its
/// prompt continues furthest, and prefills only what it adds. The images' and the clip's positions are kept under
/// digests of their pixels and features, so a follow-up about the same pictures does not run the vision tower
/// again (a clip's tower runs, since its soft-token count comes from it), and one with other media continues
/// nothing past the first position where they differ. A video under `NFKInputVideo` is read as
/// `NFKParameterVideoFrameCount` frames (32 by default) at 70 soft tokens each, in the first user turn after its
/// pictures (``NFKMLXGemma4Video``). Introduced in InferKit 0.4.0.
public final class NFKMLXGemma4MultimodalBackend: NSObject, NFKInferenceBackend {
    let model: NFKGemma4MultimodalModel
    private let releaseDirectoryURL: URL?
    private let modelInfoCache = NFKMLXModelInfoCache()
    /// One generation at a time: a run moves a conversation's cache through the shared decoder.
    private let generationLock = NSLock()
    /// The conversations' caches, read and written under `generationLock`.
    private let conversations = NFKMLXConversationKeeper<NFKMLXGemma4Conversation>(byteBudget: 0)

    init(model: NFKGemma4MultimodalModel, releaseDirectoryURL: URL? = nil) {
        self.model = model
        self.releaseDirectoryURL = releaseDirectoryURL
        super.init()
    }

    public var isReady: Bool { true }
    public var backendIdentifier: String { NFKMLXGemmaLanguage.gemmaMultimodalModelName }
    private var identifier: String { backendIdentifier }
    /// The model holds no adapters.
    private var adapterStrengths: [Float] { [] }

    /// The model's parameter count, weight bytes, precision, and quantization, with the bytes its release
    /// directory occupies on disk, the context length, and the residency (`NFKModelInfo*` keys).
    /// Introduced in InferKit 0.4.0.
    @objc public var modelInfo: [String: Any] {
        modelInfoCache.value {
            var info = NFKMLXModelDescription.info(of: model.modules, releaseDirectoryURL: releaseDirectoryURL)
            info[NFKModelInfoResidency] = model.decoder.layerStream != nil ? NFKModelResidencyStreamed : NFKModelResidencyResident
            info[NFKModelInfoContextLength] = info[NFKModelInfoContextLength] ?? model.contextLength
            return info
        }
    }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { NFKMLXGemmaLanguage.multimodalParameterKeys }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { NFKMLXGemmaLanguage.multimodalInputKeys }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> {
        NFKMLXToolCalling.outputKeys.union([NFKOutputReasoning, NFKOutputUsage, NFKOutputFinishReason])
    }

    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    /// The shortest time between two partial results a job reports.
    var partialResultInterval: TimeInterval = 0.05

    /// Runs the request as a job that reports the reply as it generates.
    ///
    /// @discussion Each partial result holds the answer so far under `NFKOutputText` and the thinking so far
    /// under `NFKOutputReasoning`, split as the finished result is split, and the progress is the share of the
    /// token limit produced. Cancelling the job ends generation at the next token and drops the conversation
    /// the run continued. Introduced in InferKit 0.4.0.
    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        NFKMLXGenerationJob.submit(partialResultInterval: partialResultInterval) { [self] job in
            try compute(request, job: job)
        }
    }

    private func compute(_ request: NFKInferenceRequest, job: NFKMLXGenerationJob? = nil) throws -> NFKInferenceResult {
        let depth = try model.decoder.cachedGeneration.loopedDepth(for: request)
        // The decoder reads the run's depth as each pass builds its graph.
        return try NFKMLXLoopRun.$depth.withValue(.some(depth)) {
            try respond(to: request, clip: try Self.clip(of: request), job: job)
        }
    }

    /// The frames of the video under `NFKInputVideo` (an `NFKVideoAsset` with a file) at the indices
    /// ``NFKMLXGemma4Video/frameIndices(total:count:)`` picks for `NFKParameterVideoFrameCount` frames, the
    /// release's 32 where the request names none; nil without a video.
    static func clip(of request: NFKInferenceRequest) throws -> NFKGemma4Clip? {
        guard let value = request.input(forKey: NFKInputVideo) else { return nil }
        guard let url = (value as? NFKVideoAsset)?.fileURL ?? (value as? URL) else {
            throw NFKMLXError.unsupportedInput
        }
        let count = NFKMLXGenerationBackend.number(request, NFKParameterVideoFrameCount)?.intValue
            ?? NFKMLXGemma4Video.defaultFrameCount
        guard count > 0 else {
            throw NFKMLXError.unsupportedConfiguration("a video takes at least one frame; the request asks for \(count)")
        }
        return try NFKMLXGemma4Video.frames(of: url) { NFKMLXGemma4Video.frameIndices(total: $0, count: count) }
    }

    /// The reply to `request` with the video's frames, `clip`, in its first user turn.
    func respond(to request: NFKInferenceRequest, clip: NFKGemma4Clip?,
                 job: NFKMLXGenerationJob? = nil) throws -> NFKInferenceResult {
        let thinking = try NFKMLXGemmaLanguage.thinking(for: request)
        var sampling = NFKMLXStepSampling(release: model.releaseSampling)
        try sampling.read(request)
        let maximumTokens = NFKMLXGenerationBackend.number(request, NFKParameterMaxTokens)?.intValue
        let seed = NFKMLXGenerationBackend.number(request, NFKParameterSeed)?.uint64Value

        let budget = NFKMLXGenerationBackend.number(request, NFKMLXGenerationParameterKey.imageTokenBudget)?.intValue
        let images = try NFKMLXVisionPrompt.images(of: request).map { try model.preparedImage($0, softTokenBudget: budget) }
        let waveform = NFKMLXGemmaLanguage.waveform(request)
        if request.input(forKey: NFKInputAudio) != nil, waveform == nil {
            throw NFKMLXError.unsupportedInput
        }
        let audio = try waveform.map { try model.preparedAudio($0) }
        let video = try clip.map { try model.preparedVideo($0) }
        let text = try model.promptText(request, imageTokens: images.map(\.count), audioTokens: audio?.soft.dim(0),
                                        video: video, thinking: thinking)
        let promptTokens = model.tokenizer.encode(text)
        try sampling.readRepetitionPenalty(request, prompt: promptTokens)
        let tools = try NFKGemmaToolRendering(request: request, template: model.chatTemplate, source: identifier)
        let callMarkers = NFKMLXToolCalling.callMarkers(for: request, format: tools?.format)
        let stopSequences = try NFKMLXStopSequences(request: request, format: .gemmaChannels, callMarkers: callMarkers)
        let key = try model.conversationKey(promptTokens, images: images, audio: audio?.digest, video: video)
        let stops = Set([model.tokenizer.id(forToken: "<turn|>"), model.tokenizer.id(forToken: "<eos>"),
                         model.tokenizer.id(forToken: "<|tool_response>")].compactMap { $0 })
            .union(NFKMLXToolCalling.generationConfigStops(directoryURL: releaseDirectoryURL))
        let limit = try NFKMLXContextRoom.bounded(maximumTokens, promptTokens: promptTokens.count,
                                                  contextLength: model.contextLength, source: identifier)
        let answerStops = NFKMLXStopSequences(stopSequences?.strings ?? [], callMarkers: callMarkers)
        var produced = [Int]()
        var cached = 0
        if limit > 0 {
            var reported = [Int]()
            let report: ((Int) -> Bool)? = job.map { job in
                { [model] token in
                    reported.append(token)
                    return job.proceed(produced: reported.count, limit: limit) {
                        Self.partialReply(reported, tokenizer: model.tokenizer, keepsSpecialTokens: tools != nil,
                                          callMarkers: callMarkers, stops: stopSequences, answerStops: answerStops)
                    }
                }
            }
            generationLock.lock(); defer { generationLock.unlock() }
            try NFKMLXRunScope.verify()
            (produced, cached) = try generate(promptTokens, key: key, images: images, audio: audio?.soft,
                                              frames: video?.frames ?? [], request: request,
                                              sampling: sampling, limit: limit, seed: seed, stops: stops,
                                              onToken: Self.watching(stopSequences, answerStops: answerStops,
                                                                     tokenizer: model.tokenizer,
                                                                     keepsSpecialTokens: tools != nil, onToken: report))
        }
        let (reasoning, whole, reasoningTokens) = Self.openReply(produced, tokenizer: model.tokenizer,
                                                                 keepsSpecialTokens: tools != nil)
        let (cut, stopped) = NFKMLXStopSequences.cut(whole, at: answerStops)
        let answer = reasoningTokens > 0 ? cut.trimmingCharacters(in: .whitespacesAndNewlines) : cut
        var outputs = NFKMLXToolCalling.outputs(answer: answer, reasoning: reasoning, request: request,
                                                format: tools?.format, source: identifier)
        if !reasoning.isEmpty {
            outputs[NFKOutputReasoning] = reasoning
        }
        outputs[NFKOutputFinishReason] = NFKMLXContextRoom.finishReason(produced: produced.count, limit: limit, outputs: outputs,
                                                                        stopped: stopped)
        outputs[NFKOutputUsage] = NFKMLXUsage.outputs(inputTokens: promptTokens.count, cachedTokens: cached,
                                                      outputTokens: produced.count, reasoningTokens: reasoningTokens)
        return NFKInferenceResult(outputs: outputs)
    }

    /// A reply as the thinking it showed, its answer without the special tokens, and the thinking's token
    /// count.
    ///
    /// @discussion The thinking channel's markers are special tokens, so the thinking is split off before
    /// the answer's are skipped. An answer that follows a channel is trimmed, as the release's response
    /// schema reads it. A reply to a tool request (`keepsSpecialTokens`) keeps them, since Gemma 4's call
    /// markers are special tokens the call reader needs.
    static func reply(_ produced: [Int], tokenizer: NFKMLXGemmaTokenizer,
                      keepsSpecialTokens: Bool = false) -> (reasoning: String, answer: String, reasoningTokens: Int) {
        let (reasoning, answer, thought) = openReply(produced, tokenizer: tokenizer, keepsSpecialTokens: keepsSpecialTokens)
        return (reasoning, thought > 0 ? answer.trimmingCharacters(in: .whitespacesAndNewlines) : answer, thought)
    }

    /// ``reply(_:tokenizer:keepsSpecialTokens:)`` with the answer's trailing whitespace, which a stop sequence may
    /// end in.
    private static func openReply(_ produced: [Int], tokenizer: NFKMLXGemmaTokenizer, keepsSpecialTokens: Bool)
        -> (reasoning: String, answer: String, reasoningTokens: Int) {
        let decode: ([Int]) -> String = { tokenizer.decode($0) }
        let split = NFKMLXUsage.split(decode(produced), format: .gemmaChannels, produced: produced, decode: decode)
        let thought = split.reasoningTokens ?? 0
        let answer = tokenizer.decode(Array(produced[thought...]), skipSpecial: !keepsSpecialTokens)
        return (split.reasoning, thought > 0 ? String(answer.drop { $0.isWhitespace }) : answer, thought)
    }

    /// `onToken` for a run that also ends where its answer reaches one of `stops`, as ``NFKMLXStopSequences``
    /// watches a run.
    ///
    /// @discussion The stop sequences are looked for in the answer the reply returns. Without
    /// `keepsSpecialTokens` that answer leaves its special tokens out, so a match spans one that stands inside
    /// it, and a special token's own text holds no match.
    static func watching(_ stops: NFKMLXStopSequences?, answerStops: NFKMLXStopSequences?, tokenizer: NFKMLXGemmaTokenizer,
                         keepsSpecialTokens: Bool, onToken: ((Int) -> Bool)? = nil) -> ((Int) -> Bool)? {
        guard !keepsSpecialTokens, let stops, let answerStops else {
            return NFKMLXStopSequences.watching(stops, decode: { tokenizer.decode($0) }, onToken: onToken)
        }
        let reached: ([Int]) -> Bool = { produced in
            guard stops.standsInAnswer(tokenizer.decode(produced)) else { return false }
            return answerStops.reached(in: openReply(produced, tokenizer: tokenizer, keepsSpecialTokens: false).answer)
        }
        return NFKMLXStopSequences.watching(stops, decode: { tokenizer.decode($0, skipSpecial: true) }, onToken: onToken,
                                            reached: reached)
    }

    /// The partial outputs of a growing reply, as ``reply(_:tokenizer:keepsSpecialTokens:)`` splits the finished one.
    ///
    /// @discussion ``NFKMLXPartialReply`` splits and holds back the text with its special tokens, which the
    /// channel's markers are. An answer it lets through is then read again without them.
    static func partialReply(_ produced: [Int], tokenizer: NFKMLXGemmaTokenizer, keepsSpecialTokens: Bool,
                             callMarkers: [String], stops: NFKMLXStopSequences?,
                             answerStops: NFKMLXStopSequences?) -> [String: Any] {
        let text = tokenizer.decode(produced)
        let shown = keepsSpecialTokens ? stops?.settled(text) ?? text : text
        var outputs = NFKMLXPartialReply.outputs(shown, format: .gemmaChannels, opensChain: false, callMarkers: callMarkers)
        guard !keepsSpecialTokens, (outputs[NFKOutputText] as? String)?.isEmpty == false else { return outputs }
        let (_, whole, thought) = reply(produced, tokenizer: tokenizer)
        let channel = NFKMLXReasoningFormat.gemmaChannels
        let settled = NFKMLXPartialReply.withoutPendingMarker(answerStops?.settled(whole) ?? whole,
                                                              markers: [channel.opening, channel.closing])
        outputs[NFKOutputText] = thought > 0 ? settled.trimmingCharacters(in: .whitespacesAndNewlines) : settled
        return outputs
    }

    /// Generation through the conversation `request` names or `key` continues: the cache resumes as far as the
    /// conversation reaches, the rest of the prompt prefills with the soft tokens of the media whose positions it
    /// holds, from the first of them it holds, pausing to snapshot the sliding rows at the last turn's start and
    /// the prompt's end, and each new token runs alone. The vision tower runs only for the images whose positions
    /// the rest holds. Runs under `generationLock`. Answers the tokens produced and how many prompt positions the
    /// cache already held.
    private func generate(_ promptTokens: [Int], key: [Int], images: [NFKGemma4PreparedImage], audio: MLXArray?,
                          frames: [NFKGemma4PreparedImage], request: NFKInferenceRequest, sampling: NFKMLXStepSampling, limit: Int, seed: UInt64?,
                          stops: Set<Int>, onToken: ((Int) -> Bool)?) throws -> (produced: [Int], cached: Int) {
        let cached = model.decoder.cachedGeneration
        let c = cached.configuration
        let depth = NFKMLXLoopRun.active(over: cached.loopedDepth())
        conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
        // A conversation's cache computed at another looped depth starts over.
        let (name, state) = conversations.conversation(
            named: NFKMLXConversation.name(of: request), reuses: NFKMLXConversation.reuses(request), prompt: key,
            signature: NFKMLXGemma4Conversation.optionsSignature(slidingWindow: c.slidingWindow, loopedDepth: depth),
            usable: { $0.loopedDepth == depth },
            make: { NFKMLXGemma4Conversation(layerTypes: c.layerTypes, slidingWindow: c.slidingWindow,
                                             storingLayers: c.firstSharedLayer, loopedDepth: depth) },
            read: { url, record in
                try NFKMLXGemma4Conversation.load(from: url, tokens: record.tokens, layerTypes: c.layerTypes,
                                                  slidingWindow: c.slidingWindow, storingLayers: c.firstSharedLayer,
                                                  loopedDepth: depth)
            })
        var failed = true
        defer {
            conversations.finish(name, failed: failed, afforded: NFKMLXConversationBudget.afforded(
                info: modelInfo, runBytes: Self.keyValueBytes(c, positions: model.contextLength, depth: depth)), spills: true)
        }
        let blocks = model.chain.mediaBlocks(of: promptTokens)
        let start = state.resume(for: key) { NFKMLXGemmaCachedPass.opening(of: $0, blocks: blocks) }
        let fresh = Array(promptTokens[start...])
        let ids = model.chain.placeholderIds
        // A medium's positions the cache already holds.
        func held(_ token: Int) -> Int { promptTokens[..<start].filter { $0 == token }.count }
        let visionSoft = fresh.contains(ids.image) ? Self.softTokens(of: images, after: held(ids.image)) {
            model.chain.visionSoftTokens(prepared: $0)
        } : nil
        let audioSoft: MLXArray? = fresh.contains(ids.audio) ? audio.map { whole in
            let before = held(ids.audio)
            return before > 0 ? whole[before...] : whole
        } : nil
        let videoSoft = ids.video.flatMap { token in
            fresh.contains(token) ? Self.softTokens(of: frames, after: held(token)) { model.chain.visionSoftTokens(prepared: $0) } : nil
        }
        let (embeddings, padded) = model.chain.fusedEmbeddings(tokens: fresh, visionSoftTokens: visionSoft,
                                                               audioSoftTokens: audioSoft, videoSoftTokens: videoSoft)
        let turnStart = model.tokenizer.id(forToken: "<|turn>").flatMap { promptTokens.lastIndex(of: $0) }
        let snapshotAt = name == nil ? [] : NFKMLXGemma4Conversation.snapshotPositions(
            start: start, end: promptTokens.count, turnStart: turnStart)
        var logits = cached.prefill(padded.asArray(Int32.self).map(Int.init), embeddings: embeddings,
                                    blocks: blocks.map { Array($0[start...]) }, cache: state.cache,
                                    stops: snapshotAt) { _ in state.snapshot() }
        try verify()
        var produced = [Int]()
        var fed = [Int]()
        for step in 0 ..< limit {
            let next = sampling.next(logits, seed: seed, step: step)
            try verify()
            if stops.contains(next) || NFKMLXErrorScope.hasFailed { break }
            produced.append(next)
            if let onToken, !onToken(next) { break }
            guard step + 1 < limit else { break }
            logits = cached.step(MLXArray(Int32(next)), cache: state.cache)
            fed.append(next)
        }
        guard !NFKMLXRunScope.wasInterrupted else { return (produced, start) }
        state.record(Array(key[start...]) + fed)
        failed = false
        return (produced, start)
    }

    /// The soft tokens of `images` past the first `held` of their positions, in prompt order: the tower runs for
    /// the image holding the first position not held and every image after it, and that first image's soft
    /// tokens start where the held ones end. Nil where the images hold no positions past `held`.
    static func softTokens(of images: [NFKGemma4PreparedImage], after held: Int,
                           tower: (NFKGemma4PreparedImage) -> MLXArray?) -> MLXArray? {
        var skipped = 0
        var pieces = [MLXArray]()
        for image in images {
            if skipped + image.count <= held {
                skipped += image.count
                continue
            }
            guard let soft = tower(image) else { return nil }
            let within = held - skipped
            pieces.append(within > 0 && pieces.isEmpty ? soft[within...] : soft)
            skipped = held
        }
        guard !pieces.isEmpty else { return nil }
        return pieces.count == 1 ? pieces[0] : concatenated(pieces, axis: 0)
    }

    /// Throws a failed read of a streamed layer.
    private func verify() throws {
        if let stream = model.decoder.layerStream, let failure = stream.readFailure {
            stream.clearFailure()
            throw failure
        }
    }

    /// The bytes one run's keys and values take over `positions` positions at `depth`, at four bytes each.
    static func keyValueBytes(_ c: NFKMLXGemmaConfiguration, positions: Int?, depth: NFKMLXLoopedDepth?) -> Int {
        NFKGemmaCachedGeneration.keyValueBytes(c, positions: positions, elementBytes: 4, depth: depth)
    }

    // MARK: Conversation caches

    /// The bytes the conversations' caches may hold together.
    ///
    /// @discussion A request continues the conversation its `NFKParameterConversationKey` names, or, naming
    /// none, the kept conversation its prompt continues furthest, so a follow-up turn prefills only what it
    /// adds. When the caches outgrow the budget, the least recently used conversations are written to
    /// ``conversationSpillDirectoryURL`` and dropped, never the one a request just ran. Until it is set, the
    /// budget is what the memory planned beside the model affords after one run's cache at the context
    /// length, recomputed each run; setting it fixes it, and lowering it drops down to it at once. Introduced
    /// in InferKit 0.4.0.
    @objc public var conversationCacheByteBudget: Int {
        get {
            generationLock.lock(); defer { generationLock.unlock() }
            return conversations.states.byteBudget
        }
        set {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.fixBudget(newValue)
        }
    }

    /// How many conversations hold a cache. Introduced in InferKit 0.4.0.
    @objc public var conversationCacheCount: Int {
        generationLock.lock(); defer { generationLock.unlock() }
        return conversations.states.count
    }

    /// The bytes the conversations' caches occupy. Introduced in InferKit 0.4.0.
    @objc public var conversationCacheBytes: Int {
        generationLock.lock(); defer { generationLock.unlock() }
        return conversations.states.heldBytes
    }

    /// Drops one named conversation's cache, in memory and on disk. Introduced in InferKit 0.4.0.
    @objc(resetPromptCacheForConversation:)
    public func resetPromptCache(forConversation conversation: String) {
        generationLock.lock(); defer { generationLock.unlock() }
        conversations.states.remove(conversation)
        conversations.spill?.remove(named: conversation)
        conversations.refresh()
    }

    /// Drops every conversation's cache in memory; spilled ones stay on disk. Introduced in InferKit 0.4.0.
    @objc public func resetPromptCache() {
        generationLock.lock(); defer { generationLock.unlock() }
        conversations.states.removeAll()
        conversations.refresh()
    }

    /// Writes every conversation's cache to the spill directory and drops it from memory when no run is in
    /// progress, and returns the bytes they held; returns 0 at once while a run holds them.
    /// `NFKInferenceServer` calls it to relieve memory, and the reloadable backend before it unloads the model.
    /// Introduced in InferKit 0.4.0.
    @objc public func releaseIdleConversationCaches() -> Int {
        guard generationLock.try() else { return 0 }
        defer { generationLock.unlock() }
        return conversations.releaseAll(spills: adapterStrengths.isEmpty)
    }

    /// The directory conversations the memory budget lets go are written to, so a later request continues one
    /// without its prefill, after an unload or a restart too; nil writes none. A backend over a release
    /// directory defaults to a directory under the user's caches that only the same release and weights read.
    /// A model that holds adapters writes none. Introduced in InferKit 0.4.0.
    @objc public var conversationSpillDirectoryURL: URL? {
        get {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
            return conversations.spill?.directory
        }
        set {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.setSpillDirectory(newValue)
        }
    }

    /// The bytes the spilled conversations may take on disk; the least recently written go first past it.
    /// Defaults to 8 GiB. Introduced in InferKit 0.4.0.
    @objc public var conversationSpillByteBudget: Int {
        get {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
            return conversations.spill?.byteBudget ?? NFKMLXConversationSpill.defaultByteBudget
        }
        set {
            generationLock.lock(); defer { generationLock.unlock() }
            conversations.resolveSpill(release: releaseDirectoryURL, identifier: identifier) { modelInfo }
            conversations.spill?.byteBudget = newValue
        }
    }

    /// The conversation caches as of the last run or change: `conversation_caches`,
    /// `conversation_cache_bytes`, and `conversation_cache_byte_budget`. `NFKInferenceServer` serves it under
    /// the model's "status". It never waits on a run in progress. Introduced in InferKit 0.4.0.
    @objc public var backendStatus: [String: Any] { conversations.status }
}
