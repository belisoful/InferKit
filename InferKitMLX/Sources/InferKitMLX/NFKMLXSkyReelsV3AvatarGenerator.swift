//
//  NFKMLXSkyReelsV3AvatarGenerator.swift
//  InferKitMLX
//
//  SkyReels V3 talking avatar (Skywork/SkyReels-V3-A2V-19B, Skywork Community License): a portrait that speaks a track,
//  as long as the track, from its release directory.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// SkyReels V3 talking avatar, assembled from its release directory.
///
/// @discussion The release is the original Wan layout at its root: `config.json` and four safetensors shards (the 19B
/// transformer at bfloat16, a Wan 2.1 14B image-to-video transformer with an audio cross-attention in every block),
/// `Wan2.1_VAE.pth`, umT5 as `models_t5_umt5-xxl-enc-bf16.pth` with `google/umt5-xxl/`, open-clip's ViT-H/14 as
/// `models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth`, and `chinese-wav2vec2-base/`.
///
/// The sampler is SkyReels-V3's `TalkingAvatarPipeline` with `generate_video.py`'s settings: 81-frame clips at 25 frames
/// a second, 4 Euler steps over the schedule shifted by 11, text and audio guidance 1. The portrait is resized and
/// center-cropped to the closest of the release's sizes for ``resolution``. A track shorter than a clip makes one clip.
/// A longer one first makes a reference clip of its opening, whose frames at the track's segment boundaries become the
/// later clips' pseudo last frames; then clip after clip continues the last 5 frames of the one before (their latents
/// held to each step's noise level), each heard over its stretch of the track and prompted with ``connectionPrompt``,
/// the last 12 frames of all but the last dropped. Every clip's colors are matched to the portrait's in L*a*b*. The
/// result has a frame for each 40 ms of speech.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSkyReelsV3AvatarGenerator)
public final class NFKMLXSkyReelsV3AvatarGenerator: NSObject {

    /// The registry name.
    @objc public static let modelName = "skyreels-v3-a2v-19b"
    /// The repository the download factories read.
    @objc public static let releaseRepo = "Skywork/SkyReels-V3-A2V-19B"
    static let imageEncoderFile = "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
    static let wav2vec2Directory = "chinese-wav2vec2-base"
    /// The negative prompt the pipeline reads when none is given (`talking_avatar_19B.sample_neg_prompt`).
    @objc public static let defaultNegativePrompt = "bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"

    private let staging: NFKMLXStagedModel
    private let textStage: NFKMLXStage<NFKMLXT5EncoderNet>
    private let audioStage: NFKMLXStage<NFKMLXWav2Vec2Net>
    /// The transformer, the autoencoder, and the CLIP vision tower, which every clip reads.
    private let pipelineStage: NFKMLXStage<NFKMLXSkyReelsV3AvatarPipeline>
    private let segmenter: NFKMLXSentencePieceSegmenter
    private let adapters: NFKWanAdapterList
    private let mergesOnLoad: Bool

    /// The Euler steps of each clip, 4 as `generate_video.py` runs the release.
    @objc public var steps = 4
    /// The schedule's shift, 11 as `generate_video.py` sets it.
    @objc public var shift: Float = 11
    /// The text guidance scale; 1, the release's, runs one pass a step.
    @objc public var textGuidance: Float = 1
    /// The audio guidance scale; 1, the release's, runs one pass a step.
    @objc public var audioGuidance: Float = 1
    /// The frames of each clip (`frame_num`), `4k + 1`.
    @objc public var framesPerClip = 81
    /// The frames a clip continues from the one before (`motion_frame`).
    @objc public var motionFrames = 5
    /// The frames dropped from the end of every clip but the last (`drop_frame`).
    @objc public var droppedFrames = 12
    /// The most frames a video holds (`max_frames_num`).
    @objc public var maximumFrames = 5000
    /// The size table the portrait's size is picked from: `480P` or `720P` (the default).
    @objc public var resolution = "720P"
    /// The prompt every clip after the reference clip reads (`connection_prompt`).
    @objc public var connectionPrompt = "a person is talking"
    /// The frame rate the video is written at, 25.
    @objc public var framesPerSecond: Double { Double(NFKMLXSkyReelsV3AvatarAudio.framesPerSecond) }
    /// The size tables, by resolution, each `(height ÷ width, height, width)` in the reference's order.
    var sizes = NFKMLXSkyReelsV3AvatarGenerator.releasedSizes

    /// The bits the transformer's block weights are packed to, or 0.
    @objc public internal(set) var quantizationBits = 0
    /// The transformer blocks a streamed load reads from the release on every pass.
    @objc public internal(set) var streamedLayerCount = 0
    /// Whether the encoders and the transformer stay loaded together between videos.
    @objc public var holdsStagesResident: Bool { staging.resident }

    init(resident: Bool, segmenter: NFKMLXSentencePieceSegmenter, adapters: NFKWanAdapterList, mergesOnLoad: Bool,
         loadTextEncoder: @escaping () throws -> NFKMLXT5EncoderNet,
         loadAudioEncoder: @escaping () throws -> NFKMLXWav2Vec2Net,
         loadPipeline: @escaping () throws -> NFKMLXSkyReelsV3AvatarPipeline) {
        staging = NFKMLXStagedModel(resident: resident)
        textStage = NFKMLXStage(loadTextEncoder)
        audioStage = NFKMLXStage(loadAudioEncoder)
        pipelineStage = NFKMLXStage(loadPipeline)
        self.segmenter = segmenter
        self.adapters = adapters
        self.mergesOnLoad = mergesOnLoad
        super.init()
    }

    func loadResident() throws {
        try staging.use(textStage) { _ in }
        try staging.use(audioStage) { _ in }
        NFKMLXGPU.clearCache()
        try staging.use(pipelineStage) { _ in }
    }

    var isHoldingTextEncoder: Bool { staging.exclusively { textStage.isHeld } }
    var isHoldingAudioEncoder: Bool { staging.exclusively { audioStage.isHeld } }
    var isHoldingPipeline: Bool { staging.exclusively { pipelineStage.isHeld } }

    /// Runs `body` with the pipeline stage (the transformer, the autoencoder, and the CLIP vision tower).
    func withPipeline<T>(_ body: (NFKMLXSkyReelsV3AvatarPipeline) throws -> T) throws -> T {
        try staging.exclusively { try staging.use(pipelineStage, body) }
    }

    /// The text features of `prompts` from one load of umT5, each cleaned as the official tokenizer cleans it.
    func encodedFeatures(_ prompts: [String]) throws -> [MLXArray] {
        try staging.exclusively {
            try staging.with(textStage) { encoder in
                prompts.map {
                    NFKMLXWanFunRelease.features(NFKMLXWanPromptCleaning.cleaned($0), encoder: encoder, segmenter: segmenter)
                }
            }
        }
    }

    /// The speech features `[frames, 12, 768]` of 16 kHz mono `samples`, loudness-normalized first.
    func encodedSpeech(_ samples: [Float]) throws -> MLXArray {
        guard Double(samples.count) / Double(NFKMLXSkyReelsV3AvatarAudio.sampleRate) >= NFKMLXSkyReelsV3AvatarAudio.minimumSeconds else {
            throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 avatar speaks at least 0.4 s of speech")
        }
        let normalized = NFKMLXSkyReelsV3AvatarAudio.loudnessNormalized(samples)
        return try staging.exclusively {
            try staging.with(audioStage) { NFKMLXSkyReelsV3AvatarAudio.embedding(normalized, wav2vec2: $0) }
        }
    }

    // MARK: Factories

    /// Assembles the model from a downloaded release directory, holding it as ``NFKMLXResidency/automatic`` decides.
    @objc(generatorWithDirectoryURL:error:)
    public static func generator(directoryURL: URL) throws -> NFKMLXSkyReelsV3AvatarGenerator {
        try generator(directoryURL: directoryURL, residency: .automatic)
    }

    /// Assembles the model from a downloaded release directory, holding it as `residency` says.
    ///
    /// @discussion umT5-XXL is stored at bfloat16 (11.4 GB) and runs at float32 where the plan affords it; wav2vec2 is
    /// 0.4 GB at float32. The transformer is 37.8 GB at bfloat16 and shares its stage with the autoencoder and the CLIP
    /// vision tower (4.8 GB at float16), so a 32 GB machine packs it
    /// (``generator(directoryURL:residency:precision:quantizationBits:)``) or streams its blocks. The release has no
    /// routed experts, so ``NFKMLXResidency/paged`` holds it as ``NFKMLXResidency/staged`` does.
    @objc(generatorWithDirectoryURL:residency:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV3AvatarGenerator {
        try generator(directoryURL: directoryURL, residency: residency, precision: .checkpoint, bits: nil)
    }

    /// Assembles the model holding it as `residency` says, the transformer and the CLIP tower at `precision`, and the
    /// transformer's block weights packed to `quantizationBits` (2 to 8; 0 packs nothing) as each block loads.
    @objc(generatorWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                                 quantizationBits: Int) throws -> NFKMLXSkyReelsV3AvatarGenerator {
        try generator(directoryURL: directoryURL, residency: residency, precision: precision,
                      bits: quantizationBits == 0 ? nil : quantizationBits)
    }

    static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                          bits: Int?, groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize,
                          budget: Int? = nil, streamedBlocks: Set<Int>? = nil) throws -> NFKMLXSkyReelsV3AvatarGenerator {
        if let bits, !(2 ... 8).contains(bits) {
            throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 avatar transformer packs to 2 to 8 bits, not \(bits)")
        }
        let configuration = try NFKMLXSkyReelsV3AvatarConfiguration.reading(directoryURL.appendingPathComponent("config.json"))
        let segmenter = try NFKMLXWanFunRelease.segmenter(directoryURL)
        let textURL = directoryURL.appendingPathComponent(NFKMLXWanOriginalRelease.textEncoderFile)
        let vaeURL = directoryURL.appendingPathComponent(NFKMLXWanOriginalRelease.wan21AutoencoderFile)
        let imageURL = directoryURL.appendingPathComponent(imageEncoderFile)
        let audioDirectory = directoryURL.appendingPathComponent(wav2vec2Directory)
        let audioURL = try NFKMLXWav2Vec2Net.weightsURL(inDirectory: audioDirectory)

        let textBytes = try fileBytes(textURL)
        let transformer = try bits.map { bits in
            NFKMLXStageFootprint(bytes: try NFKMLXWanBlockedLoad.quantizedFootprint(
                directory: directoryURL, precision: precision, bits: bits, groupSize: groupSize).bytes)
        } ?? NFKMLXWanBlockedLoad.footprint(directory: directoryURL, precision: precision)
        let imageBytes = try fileBytes(imageURL) * (precision == .float32 ? 2 : 1)
        let stages = [NFKMLXStageFootprint(bytes: textBytes, widenedBytes: 2 * textBytes),
                      NFKMLXStageFootprint(bytes: try fileBytes(audioURL)),
                      NFKMLXStageFootprint(bytes: transformer.bytes + (try fileBytes(vaeURL)) + imageBytes,
                                           layerBytes: transformer.layerBytes)]
        let plan = try NFKMLXResidencyBudget.plan(stages, residency: residency,
                                                  budget: budget ?? NFKMLXResidencyBudget.current())
        let streamed = streamedBlocks ?? (plan.streams(2)
            ? Set(plan.heldLayers(2, of: stages[2]).upperBound ..< transformer.layerBytes.count) : [])
        let textInFloat32 = plan.widens(0)
        let adapters = NFKWanAdapterList()
        let generator = NFKMLXSkyReelsV3AvatarGenerator(
            resident: plan.holdsStagesResident, segmenter: segmenter, adapters: adapters,
            mergesOnLoad: bits != nil || !streamed.isEmpty,
            loadTextEncoder: {
                try NFKMLXWanOriginalRelease.textEncoder(from: textURL, precision: textInFloat32 ? .float32 : .checkpoint)
            },
            loadAudioEncoder: {
                let net = try NFKMLXWav2Vec2Net(configurationURL: audioDirectory.appendingPathComponent("config.json"))
                try net.loadWeights(fromDirectory: audioDirectory)
                return net
            },
            loadPipeline: {
                let net = NFKMLXSkyReelsV3AvatarNet(configuration)
                let deltas = try adapters.deltas(naming: { $0 })
                if bits != nil || !streamed.isEmpty {
                    net.layerStream = try NFKMLXWanBlockedLoad.load(
                        into: net, blocks: net.blocks, fromDirectory: directoryURL, precision: precision,
                        streamed: streamed, bits: bits, groupSize: groupSize, adapters: deltas,
                        adapt: NFKMLXWanDancerNet.adapted)
                } else {
                    try NFKMLXSkyReelsV3AvatarNet.loadWeights(into: net, fromDirectory: directoryURL, precision: precision)
                    for delta in deltas {
                        try NFKMLXWanLoRA.apply(delta, to: net)
                    }
                }
                // The autoencoder is stored at float32 and runs at it, as the reference runs it.
                let autoencoder = try NFKMLXWanOriginalRelease.autoencoder(from: vaeURL)
                let imageEncoder = try NFKMLXWanAnimateImageEncoderNet.fromOpenCLIP(imageURL, precision: precision)
                return NFKMLXSkyReelsV3AvatarPipeline(net: net, vae: autoencoder.net, latentsMean: autoencoder.mean,
                                                      latentsStd: autoencoder.std, imageEncoder: imageEncoder)
            })
        generator.quantizationBits = bits ?? 0
        generator.streamedLayerCount = streamed.count
        if plan.holdsStagesResident {
            try generator.loadResident()
        }
        return generator
    }

    private static func fileBytes(_ url: URL) throws -> Int {
        (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.intValue ?? 0
    }

    /// The files a download fetches.
    static let releaseComponents: [NFKMLXReleaseComponent] = [
        NFKMLXReleaseComponent(required: [NFKMLXWanOriginalRelease.textEncoderFile]),
        NFKMLXReleaseComponent(required: ["google/umt5-xxl/spiece.model"],
                               optional: ["google/umt5-xxl/tokenizer.json", "google/umt5-xxl/tokenizer_config.json",
                                          "google/umt5-xxl/special_tokens_map.json"]),
        NFKMLXReleaseComponent(required: ["config.json", NFKMLXWanOriginalRelease.wan21AutoencoderFile, imageEncoderFile],
                               weights: ["diffusion_pytorch_model.safetensors.index.json"]),
        NFKMLXReleaseComponent(required: ["\(wav2vec2Directory)/config.json", "\(wav2vec2Directory)/preprocessor_config.json"],
                               weights: ["\(wav2vec2Directory)/pytorch_model.bin"]),
    ]

    /// Downloads the release (``releaseRepo``, or `repo` where given) and assembles the model, holding it as `residency`
    /// says.
    ///
    /// @discussion The files the generator reads are about 55 GB. A file already in the cache is not fetched again. The
    /// call blocks on the network, so run it off the main and render threads.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                                 residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV3AvatarGenerator {
        try NFKMLXBuildHolds.keeping {
            let directory = try NFKMLXReleaseDownload.directory(repo: repo ?? releaseRepo, revision: revision,
                                                                cacheDirectoryURL: cacheDirectoryURL,
                                                                components: releaseComponents)
            return try generator(directoryURL: directory, residency: residency)
        }
    }

    /// The asynchronous form of ``generator(repo:revision:cacheDirectoryURL:residency:)``. The handler runs on a background
    /// queue.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                                 completionHandler: @escaping (NFKMLXSkyReelsV3AvatarGenerator?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try generator(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: residency)
        }
    }

    // MARK: Adapters

    /// Merges a released LoRA (DiffSynth-Studio's layout over the original Wan names) into the transformer at `scale`,
    /// now where it is loaded and on every later load. A packed or streamed transformer merges an adapter only as it
    /// loads, so a loaded one is released and loads again with it.
    @objc(addAdapterAtURL:scale:error:)
    public func addAdapter(at url: URL, scale: Float) throws {
        try staging.exclusively {
            let deltas = try NFKMLXWanLoRA.deltas(adapterURL: url, naming: { $0 }, scale: scale).deltas
            let held = pipelineStage.isHeld
            if held && mergesOnLoad {
                pipelineStage.release()
                NFKMLXGPU.clearCache()
            } else if held {
                _ = try staging.use(pipelineStage) { try NFKMLXWanLoRA.apply(deltas, to: $0.net) }
            }
            adapters.add(url, scale: scale)
            if held && mergesOnLoad && staging.resident {
                try loadResident()
            }
        }
    }

    /// Removes every adapter. A loaded transformer is released and loads again without them.
    @objc public func removeAdapters() {
        staging.exclusively {
            adapters.removeAll()
            pipelineStage.release()
            NFKMLXGPU.clearCache()
        }
    }

    /// The adapters ``addAdapter(at:scale:)`` added.
    @objc public var adapterCount: Int { staging.exclusively { adapters.entries.count } }

    // MARK: Sizes

    /// The release's sizes (`ASPECT_RATIO_627` for 480P and `ASPECT_RATIO_960` for 720P): height ÷ width, height, width.
    static let releasedSizes: [String: [(ratio: String, height: Int, width: Int)]] = [
        "480P": [("0.26", 320, 1216), ("0.38", 384, 1024), ("0.50", 448, 896), ("0.577", 480, 832), ("0.67", 512, 768),
                 ("0.82", 576, 704), ("1.00", 640, 640), ("1.22", 704, 576), ("1.50", 768, 512), ("1.86", 832, 448),
                 ("1.73", 832, 480), ("2.00", 896, 448), ("2.50", 960, 384), ("2.83", 1088, 384), ("3.60", 1152, 320),
                 ("3.80", 1216, 320), ("4.00", 1280, 320)],
        "720P": [("0.22", 448, 2048), ("0.29", 512, 1792), ("0.36", 576, 1600), ("0.45", 640, 1408), ("0.55", 704, 1280),
                 ("0.56", 720, 1280), ("0.63", 768, 1216), ("0.76", 832, 1088), ("0.88", 896, 1024), ("1.00", 960, 960),
                 ("1.14", 1024, 896), ("1.31", 1088, 832), ("1.50", 1152, 768), ("1.58", 1216, 768), ("1.82", 1280, 704),
                 ("1.78", 1280, 720), ("1.91", 1344, 704), ("2.20", 1408, 640), ("2.30", 1472, 640), ("2.67", 1536, 576),
                 ("2.89", 1664, 576), ("3.62", 1856, 512), ("3.75", 1920, 512)],
    ]

    /// The video's (height, width) for a portrait of `width` × `height`: the entry whose ratio is closest to
    /// `height / width`, the first of a tie in the table's order.
    func size(width: Int, height: Int) throws -> (height: Int, width: Int) {
        guard let table = sizes[resolution] else {
            throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 avatar is sized at 480P or 720P, not \(resolution)")
        }
        let aspect = Double(height) / Double(width)
        var best = table[0]
        for entry in table where abs(Double(entry.ratio)! - aspect) < abs(Double(best.ratio)! - aspect) {
            best = entry
        }
        return (best.height, best.width)
    }

    /// `image` resized by PIL's bilinear filter to cover `width` × `height` with its aspect kept (`ceil` of each side) and
    /// center-cropped to it (`resize_and_centercrop`), in −1…1 `[height, width, 3]`.
    static func portrait(_ image: CGImage, width: Int, height: Int) throws -> MLXArray {
        let (rgb, sourceWidth, sourceHeight) = try NFKMLXImageBridge.rgbBytes(
            from: image, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
        let scale = max(Double(height) / Double(sourceHeight), Double(width) / Double(sourceWidth))
        let coverWidth = Int((scale * Double(sourceWidth)).rounded(.up)), coverHeight = Int((scale * Double(sourceHeight)).rounded(.up))
        let resized = coverWidth == sourceWidth && coverHeight == sourceHeight ? rgb
            : NFKMLXPILResample.resampled(rgb, width: sourceWidth, height: sourceHeight, toWidth: coverWidth,
                                          toHeight: coverHeight, filter: .bilinear)
        let top = Int((Double(coverHeight - height) / 2).rounded(.toNearestOrEven))
        let left = Int((Double(coverWidth - width) / 2).rounded(.toNearestOrEven))
        var pixels = [Float](repeating: 0, count: width * height * 3)
        for y in 0 ..< height {
            for x in 0 ..< width {
                for channel in 0 ..< 3 {
                    let byte = resized[((y + top) * coverWidth + x + left) * 3 + channel]
                    pixels[(y * width + x) * 3 + channel] = (Float(byte) / 255 - 0.5) * 2
                }
            }
        }
        return MLXArray(pixels).reshaped([height, width, 3])
    }

    // MARK: Generation

    /// The portrait `image` speaking `speech` (16 kHz mono samples), `[frames, height, width, 3]` in `[0, 1]` with a frame
    /// for each 40 ms of speech, at most ``maximumFrames``.
    public func video(forPrompt prompt: String, image: CGImage, speech: [Float], negativePrompt: String? = nil,
                      seed: UInt64 = 0) throws -> MLXArray {
        let size = try self.size(width: image.width, height: image.height)
        let picture = try Self.portrait(image, width: size.width, height: size.height)
        return try generate(prompt: prompt, portrait: picture, embedding: try encodedSpeech(speech),
                            negativePrompt: negativePrompt, noise: Self.seededNoise(seed),
                            motionNoise: Self.seededMotionNoise(seed), observer: nil)
    }

    /// ``video(forPrompt:image:speech:negativePrompt:seed:)`` as one `CGImage` per frame; `speech` holds `NSNumber`
    /// samples at 16 kHz. Objective-C reads each element as `(__bridge CGImageRef)`.
    @objc(framesForPrompt:image:speech:negativePrompt:seed:error:)
    public func frames(forPrompt prompt: String, image: Any, speech: [NSNumber], negativePrompt: String?,
                       seed: UInt64) throws -> [Any] {
        try NFKMLXSkyReelsV2Generator.images(video(forPrompt: prompt, image: try NFKMLXGenerationBackend.cgImage(fromInput: image),
                                                   speech: speech.map(\.floatValue), negativePrompt: negativePrompt,
                                                   seed: seed))
    }

    /// The sampling behind the public calls, from a prepared portrait (`[H, W, 3]` in −1…1) and speech features
    /// (`[frames, 12, 768]`), with injected noise so a test reads the reference's draws: `noise(clip, shape)` the starting
    /// latent of each clip (clip 0 the reference clip), `motionNoise(clip, draw, shape)` each draw that holds the motion
    /// frames to a step's noise level.
    func generate(prompt: String, portrait: MLXArray, embedding: MLXArray, negativePrompt: String?,
                  noise: (Int, [Int]) -> MLXArray, motionNoise: (Int, Int, [Int]) -> MLXArray,
                  observer: ((String, MLXArray) -> Void)?) throws -> MLXArray {
        try NFKMLXRunLimits.verify(steps: steps)
        let frames = framesPerClip, motion = motionFrames, dropped = droppedFrames
        guard frames > 1, (frames - 1) % 4 == 0, motion >= 1, (motion - 1) % 4 == 0, frames > motion + dropped + 5,
              portrait.dim(0) % 16 == 0, portrait.dim(1) % 16 == 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a SkyReels V3 avatar clip is 4k + 1 frames longer than its motion, dropped, and pseudo frames, at sides that are multiples of 16")
        }
        let texts = try encodedFeatures([prompt, negativePrompt.flatMap { $0.isEmpty ? nil : $0 } ?? Self.defaultNegativePrompt,
                                         connectionPrompt])
        let realLength = min(maximumFrames, embedding.dim(0))
        let isClip = realLength < frames
        var speech = embedding, length = frames
        if !isClip {
            let remainder = (realLength - frames) % (frames - motion - dropped)
            length = remainder == 0 ? realLength : realLength + (frames - motion - dropped) - remainder
            speech = NFKMLXSkyReelsV3AvatarAudio.padded(embedding, to: length)
        }
        let steps = self.steps, shift = self.shift, textGuidance = self.textGuidance, audioGuidance = self.audioGuidance
        let maximumFrames = self.maximumFrames
        let timesteps = NFKMLXSkyReelsV3AvatarPipeline.timesteps(steps: steps, shift: shift)
        let (h, w) = (portrait.dim(0) / 8, portrait.dim(1) / 8)
        let latentShape = [16, (frames - 1) / 4 + 1, h, w]
        // The reference clip, then the clips the speech takes.
        let clips = isClip ? 1 : 2 + (maximumFrames <= frames ? 0 : (length - frames) / (frames - motion - dropped))
        return try withPipeline { pipeline in
            func run(_ clip: Int, leading: MLXArray, trailing: MLXArray?, start: Int, text: MLXArray,
                     injectsMotion: Bool) throws -> MLXArray {
                let condition = pipeline.condition(leading: leading, trailing: trailing, frames: frames)
                observer?("clip\(clip)condition", condition)
                // The motion frames' latents are the condition's leading latents (`y[:, :, :latent_motion]`).
                let motion = injectsMotion ? condition[4..., 0 ..< ((leading.dim(0) - 1) / 4 + 1)] : nil
                let features = pipeline.imageEncoder.features(leading[0])
                let audio = NFKMLXSkyReelsV3AvatarAudio.windows(speech, start: start, count: frames)
                observer?("clip\(clip)features", features)
                observer?("clip\(clip)audio", audio)
                let latent = try NFKMLXRunScope.part(clip, of: clips) {
                    try pipeline.denoise(
                        noise(clip, latentShape), condition: condition, features: features, audio: audio, text: text,
                        negative: texts[1], timesteps: timesteps, textGuidance: textGuidance, audioGuidance: audioGuidance,
                        motion: motion, motionNoise: { draw in motionNoise(clip, draw, motion?.shape ?? []) },
                        observer: { observer?("clip\(clip)\($0)", $1) })
                }
                observer?("clip\(clip)latent", latent)
                return pipeline.decoded(latent)
            }
            let reference = try run(0, leading: portrait.expandedDimensions(axis: 0), trailing: nil, start: 0,
                                    text: texts[0], injectsMotion: false)
            let referenceVideo = NFKMLXSkyReelsV3AvatarPipeline.colorMatched(reference, to: portrait)
            if isClip {
                let clip = NFKMLXSkyReelsV3AvatarPipeline.quantized(referenceVideo[0 ..< realLength])
                eval(clip)
                return clip
            }
            // `generate_idx` reads the speech's length after it is padded to whole segments.
            let marks = NFKMLXSkyReelsV3AvatarPipeline.keyframes(audioFrames: min(maximumFrames, length), framesPerClip: frames,
                                                                 interval: frames - motion - dropped)
            var pieces = [MLXArray](), condition = portrait.expandedDimensions(axis: 0)
            var start = 0, keyframe = 0, clip = 1
            while true {
                let arrivesLast = start + frames == length
                let pseudo = broadcast(referenceVideo[marks[min(keyframe, marks.count - 1)]].expandedDimensions(axis: 0),
                                       to: [5, portrait.dim(0), portrait.dim(1), 3])
                keyframe += 1
                var video = try run(clip, leading: condition, trailing: pseudo, start: start, text: texts[2],
                                    injectsMotion: clip > 1)
                if !arrivesLast {
                    video = video[0 ..< (video.dim(0) - dropped)]
                }
                video = NFKMLXSkyReelsV3AvatarPipeline.colorMatched(video, to: portrait)
                let bytes = NFKMLXSkyReelsV3AvatarPipeline.quantized(video)
                pieces.append(clip == 1 ? bytes : bytes[condition.dim(0)...])
                eval(pieces[pieces.count - 1])
                if arrivesLast || maximumFrames <= frames {
                    break
                }
                condition = video[(video.dim(0) - motion)...]
                start += frames - motion - dropped
                clip += 1
            }
            let video = concatenated(pieces, axis: 0)
            let clipped = video[0 ..< min(min(maximumFrames, video.dim(0)), realLength)]
            eval(clipped)
            return clipped
        }
    }

    /// The default starting noise of each clip from `seed`.
    static func seededNoise(_ seed: UInt64) -> (Int, [Int]) -> MLXArray {
        { clip, shape in MLXRandom.normal(shape, key: MLXRandom.split(key: MLXRandom.key(seed), into: clip + 1)[clip]) }
    }

    /// The default motion-frame noise of each clip's draws from `seed`.
    static func seededMotionNoise(_ seed: UInt64) -> (Int, Int, [Int]) -> MLXArray {
        { clip, draw, shape in
            MLXRandom.normal(shape, key: MLXRandom.key(seed &+ 0x5EED &+ UInt64(clip) &* 1000 &+ UInt64(draw)))
        }
    }
}
