//
//  NFKMLXKreaRealtimeGenerator.swift
//  InferKitMLX
//
//  Krea Realtime 14B (krea/krea-realtime-video, Apache-2.0) end to end: the causal Wan 2.1 14B transformer Krea
//  distilled with Self-Forcing, over Wan 2.1's umT5 and autoencoder, sampled a block of latent frames at a time with a
//  key-value cache rebuilt before each block, from text or from a video.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// Where a Krea Realtime release's files lie.
struct NFKKreaRealtimeFiles {
    /// The release's own files: `modular_model_index.json` and `transformer/`.
    let release: URL
    /// `Wan-AI/Wan2.1-T2V-14B-Diffusers`'s `text_encoder/`, `tokenizer/`, and `vae/`.
    let base: URL
    /// The transformer's weights: the `transformer/` shards, or the release's single file.
    let transformer: URL
    /// Whether the weights name each tensor under `model.`, as the single file does.
    let prefixed: Bool

    /// The files of `directory`: the release beside the base components (as a catalog download places them), or
    /// `krea-realtime-video/` beside `Wan2.1-T2V-14B-Diffusers/`.
    static func resolve(_ directory: URL) throws -> NFKKreaRealtimeFiles {
        let nested = directory.appendingPathComponent(NFKMLXKreaRealtimeGenerator.releaseFolder)
        guard FileManager.default.fileExists(atPath: nested.path) else {
            return try resolve(release: directory, base: directory)
        }
        return try resolve(release: nested, base: directory.appendingPathComponent(NFKMLXKreaRealtimeGenerator.baseFolder))
    }

    /// The files of a release directory and a base directory, each as its repository lays it out.
    static func resolve(release: URL, base: URL) throws -> NFKKreaRealtimeFiles {
        let manager = FileManager.default
        let shards = release.appendingPathComponent("transformer")
        let holdsShards = ["diffusion_pytorch_model.safetensors.index.json", "diffusion_pytorch_model.safetensors"]
            .contains { manager.fileExists(atPath: shards.appendingPathComponent($0).path) }
        let single = release.appendingPathComponent(NFKMLXKreaRealtimeGenerator.singleFile)
        guard holdsShards || manager.fileExists(atPath: single.path) else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(release.lastPathComponent) holds neither transformer/'s weights nor \(NFKMLXKreaRealtimeGenerator.singleFile)")
        }
        return NFKKreaRealtimeFiles(release: release, base: base, transformer: holdsShards ? shards : single,
                                    prefixed: !holdsShards)
    }

    /// The module key of a stored transformer key.
    func moduleKey(_ stored: String) -> String {
        let name = prefixed && stored.hasPrefix(NFKMLXKreaRealtimeGenerator.singleFilePrefix)
            ? String(stored.dropFirst(NFKMLXKreaRealtimeGenerator.singleFilePrefix.count)) : stored
        return NFKMLXWanOriginalRelease.transformerModuleKey(forRelease: name)
    }

    /// The pipeline's block and cache sizes, as `modular_model_index.json` states them (3 and 3 where it states none).
    func blockSizes() throws -> (framesPerBlock: Int, contextFrames: Int) {
        let url = release.appendingPathComponent("modular_model_index.json")
        let json = FileManager.default.fileExists(atPath: url.path) ? try NFKMLXWanRelease.json(url) : [:]
        let framesPerBlock = json["num_frames_per_block"] as? Int ?? 3
        let contextFrames = json["kv_cache_num_frames"] as? Int ?? 3
        guard (2 ... framesPerBlock).contains(contextFrames) else {
            throw NFKMLXError.unsupportedConfiguration(
                "a Krea Realtime cache rebuilt from \(contextFrames) frames of \(framesPerBlock)-frame blocks is not implemented")
        }
        return (framesPerBlock, contextFrames)
    }
}

/// Krea Realtime 14B's streaming text-to-video and video-to-video generator.
///
/// @discussion The release is `krea/krea-realtime-video`'s `transformer/` (the causal Wan 2.1 14B transformer in the
/// original Wan names, three shards at float16) or its single file `krea-realtime-video-14b.safetensors` (the same
/// weights under `model.`), and its `modular_model_index.json`, over `Wan-AI/Wan2.1-T2V-14B-Diffusers`'s umT5-XXL,
/// tokenizer, and autoencoder.
///
/// The sampler is the release's own modular pipeline (`WanRTBlocks`), called once per block: each block holds
/// ``framesPerBlock`` latent frames, denoised over ``inferenceSteps`` steps of the flow schedule at a shift of 5 with
/// no guidance. Before every block after the first, the cache is rebuilt from the latest ``contextFrames`` latent
/// frames by a pass at timestep 0; once a block's worth has been generated, the first of them is the oldest decoded
/// frame kept, encoded again as an image's latent. Each block decodes as it is denoised, so its frames are ready
/// before the next block starts, and a stream has no length bound.
///
/// - Text to video: ``video(forPrompt:frames:width:height:seed:)``, the defaults 81 frames at 832 × 480;
/// - video to video: ``video(forPrompt:transforming:strength:seed:)``, the source encoded and noised to `strength`;
/// - streaming: ``session(width:height:seed:)``, a block at a time, each with its own prompt and, for streamed video
///   to video, the frames that arrived since the last.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXKreaRealtimeGenerator)
public final class NFKMLXKreaRealtimeGenerator: NSObject {

    /// The registry name.
    @objc public static let modelName = "krea-realtime-14b"
    /// The repository holding the transformer.
    @objc public static let releaseRepo = "krea/krea-realtime-video"
    /// The repository holding the text encoder, the tokenizer, and the autoencoder.
    @objc public static let baseRepo = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
    /// The release's single-file form of the transformer.
    @objc public static let singleFile = "krea-realtime-video-14b.safetensors"
    static let singleFilePrefix = "model."
    static let releaseFolder = "krea-realtime-video"
    static let baseFolder = "Wan2.1-T2V-14B-Diffusers"
    /// The input frames a streamed video-to-video clip encodes before each block (`input_frames_cache`'s length).
    static let inputWindow = 24

    private let staging: NFKMLXStagedModel
    private let textStage: NFKMLXStage<NFKWanTextStage>
    private let pipelineStage: NFKMLXStage<NFKMLXWanPipeline>
    private let segmenter: NFKMLXSentencePieceSegmenter
    let adapters: NFKWanAdapterList
    private let mergesOnLoad: Bool

    /// The denoising steps of each block (`num_inference_steps`), 4 by the pipeline's default.
    @objc public var inferenceSteps = 4
    /// The flow shift of the schedule, 5 as the pipeline fixes it.
    @objc public var shift: Float = 5
    /// The latent frames of a block (`num_frames_per_block`), as the release states it.
    @objc public let framesPerBlock: Int
    /// The latent frames the cache is rebuilt from before each block (`kv_cache_num_frames`), as the release states it.
    @objc public let contextFrames: Int
    /// The frame rate the clip is written at, 24 as the release's examples write it.
    @objc public var framesPerSecond: Double = 24

    /// The bits the transformer's block weights are packed to, or 0.
    @objc public internal(set) var quantizationBits = 0
    /// The transformer blocks left in the release and read in their turn on every pass.
    @objc public internal(set) var streamedLayerCount = 0
    /// Whether the text encoder and the transformer stay loaded together between clips.
    @objc public var holdsStagesResident: Bool { staging.resident }

    init(resident: Bool, segmenter: NFKMLXSentencePieceSegmenter, framesPerBlock: Int, contextFrames: Int,
         adapters: NFKWanAdapterList, mergesOnLoad: Bool,
         loadTextEncoder: @escaping () throws -> NFKMLXT5EncoderNet,
         loadPipeline: @escaping () throws -> NFKMLXWanPipeline) {
        staging = NFKMLXStagedModel(resident: resident)
        textStage = NFKMLXStage { NFKWanTextStage(try loadTextEncoder()) }
        pipelineStage = NFKMLXStage(loadPipeline)
        self.segmenter = segmenter
        self.framesPerBlock = framesPerBlock
        self.contextFrames = contextFrames
        self.adapters = adapters
        self.mergesOnLoad = mergesOnLoad
        super.init()
    }

    func loadResident() throws {
        try staging.use(textStage) { _ in }
        NFKMLXGPU.clearCache()
        try staging.use(pipelineStage) { _ in }
    }

    var isHoldingTextEncoder: Bool { staging.exclusively { textStage.isHeld } }
    var isHoldingPipeline: Bool { staging.exclusively { pipelineStage.isHeld } }

    /// Runs `body` with the pipeline stage (the transformer and the autoencoder).
    func withPipeline<T>(_ body: (NFKMLXWanPipeline) throws -> T) throws -> T {
        try staging.exclusively { try staging.use(pipelineStage, body) }
    }

    /// The text features of `prompts` (`[512, textDim]` each) from one load of umT5, each cleaned as the pipeline's
    /// `prompt_clean` cleans it. Introduced in InferKit 0.4.0.
    public func encodedFeatures(_ prompts: [String]) throws -> [MLXArray] {
        let tokens = prompts.map {
            NFKMLXT5Prompt(NFKMLXWanPromptCleaning.cleaned($0), segmenter: segmenter,
                           length: NFKMLXWanVideoGenerator.maximumSequenceLength)
        }
        return try staging.exclusively {
            try staging.with(textStage) { stage in tokens.map { stage.features($0) } }
        }
    }

    // MARK: Adapters

    /// Merges a released LoRA (DiffSynth-Studio's layout over the original Wan names, or diffusers', as
    /// ``NFKMLXWanLoRA`` reads it) into the transformer at `scale`. A packed or streamed transformer merges an adapter
    /// only as it loads, so a loaded one is released and loads again with it. Introduced in InferKit 0.4.0.
    @objc(addAdapterAtURL:scale:error:)
    public func addAdapter(at url: URL, scale: Float) throws {
        try staging.exclusively {
            let deltas = try NFKMLXWanLoRA.deltas(adapterURL: url, naming: NFKMLXWanLoRA.textToVideoPath(original:),
                                                  scale: scale).deltas
            let held = pipelineStage.isHeld
            if held && mergesOnLoad {
                pipelineStage.release()
                NFKMLXGPU.clearCache()
            } else if held {
                try staging.use(pipelineStage) { pipeline in
                    guard let transformer = pipeline.transformer else { return }
                    try NFKMLXWanLoRA.apply(deltas, to: transformer)
                }
            }
            adapters.add(url, scale: scale)
            if held && mergesOnLoad && staging.resident {
                try staging.use(pipelineStage) { _ in }
            }
        }
    }

    /// Removes every adapter. A loaded transformer is released and loads again without them. Introduced in
    /// InferKit 0.4.0.
    @objc public func removeAdapters() {
        staging.exclusively {
            adapters.removeAll()
            pipelineStage.release()
            NFKMLXGPU.clearCache()
        }
    }

    /// The adapters ``addAdapter(at:scale:)`` added. Introduced in InferKit 0.4.0.
    @objc public var adapterCount: Int { staging.exclusively { adapters.entries.count } }

    // MARK: Factories

    /// Assembles the model from a release directory, holding it as ``NFKMLXResidency/automatic`` decides.
    ///
    /// @discussion The directory holds the release's files beside ``baseRepo``'s `text_encoder/`, `tokenizer/`, and
    /// `vae/` (as a catalog download places them), or `krea-realtime-video/` beside `Wan2.1-T2V-14B-Diffusers/`. The
    /// transformer is read from `transformer/` where its shards are present, otherwise from ``singleFile``; either way
    /// `transformer/config.json` states its geometry.
    @objc(generatorWithDirectoryURL:error:)
    public static func generator(directoryURL: URL) throws -> NFKMLXKreaRealtimeGenerator {
        try generator(directoryURL: directoryURL, residency: .automatic)
    }

    /// Assembles the model from a release directory, holding it as `residency` says.
    ///
    /// @discussion umT5-XXL is stored at float32 (22.7 GB) and runs at bfloat16, or at float32 where the plan affords
    /// it. The transformer is 28.6 GB at float16 and shares its stage with the autoencoder, so a 32 GB machine packs it
    /// (``generator(directoryURL:residency:precision:quantizationBits:)``) or streams its blocks. The release has no
    /// routed experts, so ``NFKMLXResidency/paged`` holds it as ``NFKMLXResidency/staged`` does.
    @objc(generatorWithDirectoryURL:residency:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXKreaRealtimeGenerator {
        try generator(directoryURL: directoryURL, residency: residency, precision: .checkpoint, bits: nil)
    }

    /// Assembles the model holding it as `residency` says, the transformer's weights at `precision`, and its block
    /// weights packed to `quantizationBits` (2 to 8; 0 packs nothing) as each block loads.
    @objc(generatorWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                                 quantizationBits: Int) throws -> NFKMLXKreaRealtimeGenerator {
        try generator(directoryURL: directoryURL, residency: residency, precision: precision,
                      bits: quantizationBits == 0 ? nil : quantizationBits)
    }

    static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                          bits: Int?, groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize,
                          budget: Int? = nil, streamedBlocks: Set<Int>? = nil) throws -> NFKMLXKreaRealtimeGenerator {
        try generator(files: try NFKKreaRealtimeFiles.resolve(directoryURL), residency: residency, precision: precision,
                      bits: bits, groupSize: groupSize, budget: budget, streamedBlocks: streamedBlocks)
    }

    static func generator(files: NFKKreaRealtimeFiles, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                          bits: Int?, groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize,
                          budget: Int? = nil, streamedBlocks: Set<Int>? = nil) throws -> NFKMLXKreaRealtimeGenerator {
        if let bits, !(2 ... 8).contains(bits) {
            throw NFKMLXError.unsupportedConfiguration("a Krea Realtime transformer packs to 2 to 8 bits, not \(bits)")
        }
        let sizes = try files.blockSizes()
        let configuration = try NFKMLXWanOriginalRelease.transformerConfiguration(
            fromConfigURL: files.release.appendingPathComponent("transformer/config.json"))
        let textDirectory = files.base.appendingPathComponent("text_encoder")
        let vaeDirectory = files.base.appendingPathComponent("vae")
        let segmenter = NFKMLXSentencePieceSegmenter(model: try NFKMLXSentencePieceModel(
            contentsOf: files.base.appendingPathComponent("tokenizer/spiece.model")))
        let textConfiguration = try NFKMLXT5Encoder.configuration(
            fromHuggingFace: textDirectory.appendingPathComponent("config.json"))
        let vae = try NFKMLXWanRelease.vaeConfiguration(fromHuggingFace: vaeDirectory.appendingPathComponent("config.json"))

        let rename = files.moduleKey
        let text = NFKMLXStageFootprint(
            bytes: try NFKMLXStageWeights.bytes(inDirectory: textDirectory, holding: .bfloat16),
            widenedBytes: try NFKMLXStageWeights.bytes(inDirectory: textDirectory, holding: .float32))
        let vaeBytes = try NFKMLXStageWeights.bytes(inDirectory: vaeDirectory, precision: .float32)
        let transformer = try bits.map { bits in
            NFKMLXStageFootprint(bytes: try NFKMLXWanBlockedLoad.quantizedFootprint(
                directory: files.transformer, precision: precision, bits: bits, groupSize: groupSize, rename: rename).bytes)
        } ?? NFKMLXWanBlockedLoad.footprint(directory: files.transformer, precision: precision, rename: rename)
        let stages = [text, NFKMLXStageFootprint(bytes: transformer.bytes + vaeBytes, layerBytes: transformer.layerBytes)]
        let plan = try NFKMLXResidencyBudget.plan(stages, residency: residency,
                                                  budget: budget ?? NFKMLXResidencyBudget.current())
        let streamed = streamedBlocks ?? (plan.streams(1)
            ? Set(plan.heldLayers(1, of: stages[1]).upperBound ..< transformer.layerBytes.count) : [])
        let textInFloat32 = plan.widens(0)
        let adapters = NFKWanAdapterList()
        let generator = NFKMLXKreaRealtimeGenerator(
            resident: plan.holdsStagesResident, segmenter: segmenter, framesPerBlock: sizes.framesPerBlock,
            contextFrames: sizes.contextFrames, adapters: adapters, mergesOnLoad: bits != nil || !streamed.isEmpty,
            loadTextEncoder: {
                let encoder = NFKMLXT5Encoder.makeNet(textConfiguration)
                try NFKMLXT5Encoder.loadWeights(into: encoder, from: textDirectory, dtype: textInFloat32 ? nil : .bfloat16)
                return encoder
            },
            loadPipeline: {
                let net = NFKMLXWanTransformerNet(configuration)
                net.layerStream = try NFKMLXWanBlockedLoad.load(
                    into: net, blocks: net.blocks, fromDirectory: files.transformer, precision: precision,
                    streamed: streamed, bits: bits, groupSize: groupSize,
                    adapters: try adapters.deltas(naming: NFKMLXWanLoRA.textToVideoPath(original:)),
                    rename: rename, adapt: NFKMLXWanOriginalRelease.adaptedTransformer)
                // The autoencoder is stored at float32 and runs at it.
                let autoencoder = NFKMLXWanVideoVAENet(vae.configuration)
                try NFKMLXWanRelease.loadVAE(into: autoencoder, fromDirectory: vaeDirectory)
                return NFKMLXWanPipeline(transformer: net, vae: autoencoder, latentsMean: vae.mean, latentsStd: vae.std)
            })
        generator.quantizationBits = bits ?? 0
        generator.streamedLayerCount = streamed.count
        if plan.holdsStagesResident {
            try generator.loadResident()
        }
        return generator
    }

    /// The files a download fetches from ``releaseRepo``.
    static let releaseComponents: [NFKMLXReleaseComponent] = [
        NFKMLXReleaseComponent(required: ["modular_model_index.json", "transformer/config.json"],
                               weights: ["transformer/diffusion_pytorch_model.safetensors.index.json"]),
    ]

    /// The files a download fetches from ``baseRepo``.
    static let baseComponents: [NFKMLXReleaseComponent] = [
        NFKMLXReleaseComponent(required: ["text_encoder/config.json"],
                               weights: ["text_encoder/model.safetensors.index.json"]),
        NFKMLXReleaseComponent(required: ["tokenizer/spiece.model"],
                               optional: ["tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
                                          "tokenizer/special_tokens_map.json"]),
        NFKMLXReleaseComponent(required: ["vae/config.json"], weights: ["vae/diffusion_pytorch_model.safetensors"]),
    ]

    /// Downloads the release (``releaseRepo``, or `repo` where given) and ``baseRepo``'s text encoder, tokenizer, and
    /// autoencoder, and assembles the model, holding it as `residency` says.
    ///
    /// @discussion The download is about 52 GB (the transformer 28.6 GB, umT5-XXL 22.7 GB). A file already in the
    /// cache is not fetched again. The call blocks on the network, so run it off the main and render threads.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                                 residency: NFKMLXResidency) throws -> NFKMLXKreaRealtimeGenerator {
        try NFKMLXBuildHolds.keeping {
            let release = try NFKMLXReleaseDownload.directory(repo: repo ?? releaseRepo, revision: revision,
                                                              cacheDirectoryURL: cacheDirectoryURL,
                                                              components: releaseComponents)
            let base = try NFKMLXReleaseDownload.directory(repo: baseRepo, revision: nil,
                                                           cacheDirectoryURL: cacheDirectoryURL, components: baseComponents)
            return try generator(releaseDirectoryURL: release, baseDirectoryURL: base, residency: residency)
        }
    }

    /// Assembles the model from the release's directory and ``baseRepo``'s, each as its repository lays it out.
    /// Introduced in InferKit 0.4.0.
    @objc(generatorWithReleaseDirectoryURL:baseDirectoryURL:residency:error:)
    public static func generator(releaseDirectoryURL: URL, baseDirectoryURL: URL,
                                 residency: NFKMLXResidency) throws -> NFKMLXKreaRealtimeGenerator {
        try generator(files: try NFKKreaRealtimeFiles.resolve(release: releaseDirectoryURL, base: baseDirectoryURL),
                      residency: residency, precision: .checkpoint, bits: nil)
    }

    /// The asynchronous form of ``generator(repo:revision:cacheDirectoryURL:residency:)``. The handler runs on a
    /// background queue.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                                 completionHandler: @escaping (NFKMLXKreaRealtimeGenerator?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try generator(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: residency)
        }
    }

    // MARK: Generation

    /// Generates a clip `[frames, height, width, 3]` in `[0, 1]` from `prompt`.
    ///
    /// - Parameters:
    ///   - prompt: what to film.
    ///   - frames: the frame count, `4k + 1` with `k + 1` latent frames a whole number of ``framesPerBlock`` blocks
    ///     (81 by default, 7 blocks).
    ///   - width: the width in pixels, a multiple of 16 (832 by default).
    ///   - height: the height in pixels, a multiple of 16 (480 by default).
    ///   - seed: the seed of the clip's noise and of each step's.
    public func video(forPrompt prompt: String, frames: Int = 81, width: Int = 832, height: Int = 480,
                      seed: UInt64 = 0) throws -> MLXArray {
        guard frames > 0, (frames - 1) % 4 == 0, ((frames - 1) / 4 + 1) % framesPerBlock == 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a Krea Realtime clip holds 4k + 1 frames of whole \(framesPerBlock)-latent-frame blocks, not \(frames)")
        }
        return try generate(prompt: prompt, blocks: ((frames - 1) / 4 + 1) / framesPerBlock, width: width, height: height,
                            source: nil, strength: 1, noise: Self.seededNoise(seed), stepNoise: Self.seededStepNoise(seed),
                            observer: nil).clip
    }

    /// Regenerates `clip` (`[T, height, width, 3]` in `[0, 1]`) toward `prompt` at `strength` (0.3 in the release's
    /// example; 1 regenerates from noise), as the pipeline does from a `video`: the clip is encoded, noised to the
    /// first denoising timestep, and denoised a block at a time. The result holds the blocks the clip's latent frames
    /// fill, `[12·b − 3, height, width, 3]` for `b` blocks, at the clip's size (sides multiples of 16).
    public func video(forPrompt prompt: String, transforming clip: MLXArray, strength: Float = 0.3,
                      seed: UInt64 = 0) throws -> MLXArray {
        guard clip.ndim == 4, clip.dim(3) == 3 else {
            throw NFKMLXError.unsupportedConfiguration("a source clip is [frames, height, width, 3], not \(clip.shape)")
        }
        let blocks = (1 + (clip.dim(0) - 1) / 4) / framesPerBlock
        guard blocks > 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a source clip fills at least one block, \(1 + 4 * (framesPerBlock - 1)) frames, not \(clip.dim(0))")
        }
        return try generate(prompt: prompt, blocks: blocks, width: clip.dim(2), height: clip.dim(1),
                            source: clip * 2 - 1, strength: strength, noise: Self.seededSourceNoise(seed),
                            stepNoise: Self.seededStepNoise(seed), observer: nil).clip
    }

    /// The clip of ``video(forPrompt:frames:width:height:seed:)`` as one `CGImage` per frame.
    @objc(framesForPrompt:frames:width:height:seed:error:)
    public func frames(forPrompt prompt: String, frames: Int, width: Int, height: Int, seed: UInt64) throws -> [Any] {
        try NFKMLXSkyReelsV2Generator.images(video(forPrompt: prompt, frames: frames, width: width, height: height, seed: seed))
    }

    /// ``video(forPrompt:transforming:strength:seed:)`` over `sourceFrames` (each a `CGImage`, `CVPixelBuffer`, or
    /// texture, of one size), as `CGImage`s.
    @objc(framesForPrompt:transformingFrames:strength:seed:error:)
    public func frames(forPrompt prompt: String, transformingFrames sourceFrames: [Any], strength: Float,
                       seed: UInt64) throws -> [Any] {
        try NFKMLXSkyReelsV2Generator.images(video(forPrompt: prompt, transforming: NFKMLXSkyReelsV2Generator.clip(sourceFrames),
                                                   strength: strength, seed: seed))
    }

    /// A stream of blocks at `width` × `height` (multiples of 16), each block's noise drawn from `seed`.
    @objc(sessionWithWidth:height:seed:error:)
    public func session(width: Int = 832, height: Int = 480, seed: UInt64 = 0) throws -> NFKMLXKreaRealtimeSession {
        try Self.checkSize(width: width, height: height)
        return NFKMLXKreaRealtimeSession(generator: self, width: width, height: height, seed: seed)
    }

    static func checkSize(width: Int, height: Int) throws {
        guard width > 0, height > 0, width % 16 == 0, height % 16 == 0 else {
            throw NFKMLXError.unsupportedConfiguration("a Krea Realtime clip's sides are multiples of 16, not \(width) × \(height)")
        }
    }

    /// The sampler over `pipeline` at `strength`.
    func sampler(_ pipeline: NFKMLXWanPipeline, strength: Float, stepNoise: @escaping (Int, Int, [Int]) -> MLXArray,
                 observer: ((String, MLXArray) -> Void)?) throws -> NFKKreaRealtimeSampler {
        guard let transformer = pipeline.transformer else {
            throw NFKMLXError.unsupportedConfiguration("the Krea Realtime pipeline holds no transformer")
        }
        let schedule = NFKSelfForcingSchedule(shift: shift)
        let type = NFKReferenceRounding.parameterType(of: transformer)
        return NFKKreaRealtimeSampler(
            pipeline: pipeline, transformer: transformer, schedule: schedule,
            timesteps: try schedule.streamingTimesteps(steps: inferenceSteps, strength: strength),
            framesPerBlock: framesPerBlock, contextFrames: contextFrames,
            stepNoise: { stepNoise($0, $1, $2).asType(type) }, observer: observer)
    }

    /// `latent` noised to the first denoising timestep, as the video-to-video steps noise an encoded clip:
    /// `latent · (1 − s) + noise · s` with `s` the first timestep over 1000.
    static func noised(_ latent: MLXArray, noise: MLXArray, firstTimestep: Float) -> MLXArray {
        let strength = firstTimestep / 1000
        return latent * (1 - strength) + noise * strength
    }

    /// The sampling behind the whole-clip calls, with the noise injected so a test reads the reference's draws.
    /// `source` (`[T, height, width, 3]` in −1…1), where given, is encoded and noised; otherwise `noise` is the clip's
    /// starting latent.
    func generate(prompt: String, blocks: Int, width: Int, height: Int, source: MLXArray?, strength: Float,
                  noise: ([Int]) -> MLXArray, stepNoise: @escaping (Int, Int, [Int]) -> MLXArray,
                  observer: ((String, MLXArray) -> Void)?) throws -> (clip: MLXArray, latents: [MLXArray]) {
        try Self.checkSize(width: width, height: height)
        let text = try encodedFeatures([prompt])[0]
        return try withPipeline { pipeline in
            let sampler = try sampler(pipeline, strength: strength, stepNoise: stepNoise, observer: observer)
            let type = NFKReferenceRounding.parameterType(of: sampler.transformer)
            let frames = blocks * framesPerBlock
            let start: MLXArray
            if let source {
                let latent = sampler.encoded(source)
                observer?("source", latent)
                start = Self.noised(latent, noise: noise(latent.shape), firstTimestep: sampler.timesteps[0])
            } else {
                start = noise([pipeline.latentChannels, frames, height / 8, width / 8])
            }
            let stream = NFKKreaRealtimeStream()
            var latents = [MLXArray](), clips = [MLXArray]()
            for block in 0 ..< blocks {
                let slice = start[0..., (block * framesPerBlock) ..< ((block + 1) * framesPerBlock)].asType(type)
                let (latent, decoded) = try NFKMLXRunScope.part(block, of: blocks) {
                    try sampler.next(slice, text: text.asType(type), stream: stream)
                }
                latents.append(latent)
                clips.append(decoded)
            }
            try sampler.transformer.verifyStream()
            let clip = Self.clip01(concatenated(clips, axis: 0))
            observer?("video", clip)
            return (clip, latents)
        }
    }

    /// The decoder's `[-1, 1]` output as the pipeline postprocesses it: `0.5·v + 0.5` clamped to `[0, 1]`.
    static func clip01(_ decoded: MLXArray) -> MLXArray {
        clip(decoded * 0.5 + 0.5, min: 0, max: 1)
    }

    /// The default starting noise from `seed`.
    static func seededNoise(_ seed: UInt64) -> ([Int]) -> MLXArray {
        { shape in MLXRandom.normal(shape, key: MLXRandom.key(seed)) }
    }

    /// The default noise of a source clip's latent from `seed`.
    static func seededSourceNoise(_ seed: UInt64) -> ([Int]) -> MLXArray {
        { shape in MLXRandom.normal(shape, key: MLXRandom.key(seed &+ 0x50_0CE)) }
    }

    /// The default noise of each block's steps: one draw per block and step from `seed`.
    static func seededStepNoise(_ seed: UInt64) -> (Int, Int, [Int]) -> MLXArray {
        NFKMLXSelfForcingGenerator.seededStepNoise(seed)
    }
}

/// A Krea Realtime stream: one block after another, each with its own prompt and, for streamed video to video, the
/// frames that arrived since the last.
///
/// @discussion The session carries the key-value cache's context, the decoder's causal cache, and the latest decoded
/// and input frames from one block to the next, so its blocks join into one clip. A new prompt applies from the next
/// block on, the cache rebuilt under it. Each block holds ``NFKMLXKreaRealtimeGenerator/framesPerBlock`` latent
/// frames: the first decodes to `4·n − 3` frames and every later one to `4·n`. Introduced in InferKit 0.4.0.
@objc(NFKMLXKreaRealtimeSession)
public final class NFKMLXKreaRealtimeSession: NSObject {
    private let generator: NFKMLXKreaRealtimeGenerator
    let stream = NFKKreaRealtimeStream()
    /// The clip's width in pixels.
    @objc public let width: Int
    /// The clip's height in pixels.
    @objc public let height: Int
    private let seed: UInt64
    private var encoded: (prompt: String, features: MLXArray)?
    /// The strength a streamed video-to-video block regenerates its frames at, 0.3 by default.
    @objc public var strength: Float = 0.3

    /// The blocks generated so far.
    @objc public var blockCount: Int { stream.blocks }

    init(generator: NFKMLXKreaRealtimeGenerator, width: Int, height: Int, seed: UInt64) {
        self.generator = generator
        self.width = width
        self.height = height
        self.seed = seed
        super.init()
    }

    private func features(_ prompt: String) throws -> MLXArray {
        if let encoded, encoded.prompt == prompt {
            return encoded.features
        }
        let features = try generator.encodedFeatures([prompt])[0]
        encoded = (prompt, features)
        return features
    }

    /// The next block's frames `[T, height, width, 3]` in `[0, 1]`, generated from `prompt`.
    public func nextBlock(prompt: String) throws -> MLXArray {
        let block = stream.blocks
        return try next(prompt: prompt, strength: 1, stepNoise: NFKMLXKreaRealtimeGenerator.seededStepNoise(seed),
                        observer: nil) { _, shape in
            MLXRandom.normal(shape, key: MLXRandom.split(key: MLXRandom.key(self.seed), into: block + 1)[block])
        }
    }

    /// The next block's frames `[T, height, width, 3]` in `[0, 1]`, regenerated at ``strength`` from the latest input
    /// frames: `inputFrames` (`[N, height, width, 3]` in `[0, 1]`, the frames that arrived since the last block) join
    /// the last 24, which are encoded together; the block reads their last latent frames, noised to the first
    /// timestep. The first block needs `4·n − 3` input frames for its `n` latent frames.
    public func nextBlock(prompt: String, inputFrames: MLXArray) throws -> MLXArray {
        guard inputFrames.ndim == 4, inputFrames.dim(1) == height, inputFrames.dim(2) == width, inputFrames.dim(3) == 3 else {
            throw NFKMLXError.unsupportedConfiguration(
                "input frames are [frames, \(height), \(width), 3], not \(inputFrames.shape)")
        }
        let block = stream.blocks
        return try next(prompt: prompt, strength: strength, stepNoise: NFKMLXKreaRealtimeGenerator.seededStepNoise(seed),
                        observer: nil, input: inputFrames * 2 - 1) { _, shape in
            MLXRandom.normal(shape, key: MLXRandom.split(key: MLXRandom.key(self.seed &+ 0x50_0CE), into: block + 1)[block])
        }
    }

    /// ``nextBlock(prompt:)`` as one `CGImage` per frame.
    @objc(framesForNextBlockWithPrompt:error:)
    public func frames(forNextBlockWithPrompt prompt: String) throws -> [Any] {
        try NFKMLXSkyReelsV2Generator.images(nextBlock(prompt: prompt))
    }

    /// ``nextBlock(prompt:inputFrames:)`` over `inputFrames` (each a `CGImage`, `CVPixelBuffer`, or texture, at the
    /// session's size), as one `CGImage` per frame.
    @objc(framesForNextBlockWithPrompt:inputFrames:error:)
    public func frames(forNextBlockWithPrompt prompt: String, inputFrames: [Any]) throws -> [Any] {
        try NFKMLXSkyReelsV2Generator.images(nextBlock(prompt: prompt, inputFrames: NFKMLXSkyReelsV2Generator.clip(inputFrames)))
    }

    /// One block: its starting latent from `noise` (text to video), or from `input` (`[N, height, width, 3]` in −1…1,
    /// streamed video to video) noised by `noise`.
    func next(prompt: String, strength: Float, stepNoise: @escaping (Int, Int, [Int]) -> MLXArray,
              observer: ((String, MLXArray) -> Void)?, input: MLXArray? = nil,
              noise: (_ block: Int, _ shape: [Int]) -> MLXArray) throws -> MLXArray {
        let text = try features(prompt)
        let generator = self.generator, stream = self.stream, width = self.width, height = self.height
        return try generator.withPipeline { pipeline in
            let sampler = try generator.sampler(pipeline, strength: strength, stepNoise: stepNoise, observer: observer)
            let type = NFKReferenceRounding.parameterType(of: sampler.transformer)
            let block = stream.blocks, frames = generator.framesPerBlock
            let start: MLXArray
            if let input {
                stream.inputFrames = Array((stream.inputFrames + (0 ..< input.dim(0)).map { input[$0 ..< $0 + 1] })
                    .suffix(NFKMLXKreaRealtimeGenerator.inputWindow))
                let latent = sampler.encoded(concatenated(stream.inputFrames, axis: 0))
                guard latent.dim(1) >= frames else {
                    throw NFKMLXError.unsupportedConfiguration(
                        "a streamed block reads \(frames) latent frames, \(1 + 4 * (frames - 1)) input frames; "
                        + "the stream holds \(stream.inputFrames.count)")
                }
                let tail = latent[0..., (latent.dim(1) - frames)...]
                observer?("source\(block)", tail)
                start = NFKMLXKreaRealtimeGenerator.noised(tail, noise: noise(block, tail.shape),
                                                           firstTimestep: sampler.timesteps[0])
            } else {
                start = noise(block, [pipeline.latentChannels, frames, height / 8, width / 8])
            }
            let (_, decoded) = try sampler.next(start.asType(type), text: text.asType(type), stream: stream)
            try sampler.transformer.verifyStream()
            return NFKMLXKreaRealtimeGenerator.clip01(decoded)
        }
    }
}
