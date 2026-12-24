//
//  NFKMLXSkyReelsV3ExtensionGenerator.swift
//  InferKitMLX
//
//  SkyReels V3 video extension (Skywork/SkyReels-V3-V2V-14B, Skywork Community License): two Wan 2.1 14B
//  transformers that continue a video, one within its shot and one across a cut to a new shot.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// How a SkyReels V3 extension continues its source. Introduced in InferKit 0.4.0.
@objc(NFKMLXSkyReelsV3ExtensionMode)
public enum NFKMLXSkyReelsV3ExtensionMode: Int, CaseIterable, Sendable {
    /// The source's shot continues for 5 to 30 seconds (`single_shot_extension`, `transformer/`).
    case singleShot = 0
    /// A cut to a new shot of 2 to 5 seconds (`shot_switching_extension`, `shot_transformer/`), which a prompt prefix
    /// such as `[ZOOM_IN_CUT]` names.
    case shotSwitching = 1

    /// The release's directory of the mode's transformer.
    var transformerDirectory: String { self == .singleShot ? "transformer" : "shot_transformer" }
}

/// SkyReels V3 video extension, assembled from its release directory.
///
/// @discussion The release is the original Wan layout (`NFKMLXWanOriginalRelease`): umT5 as
/// `models_t5_umt5-xxl-enc-bf16.pth` with its tokenizer under `google/umt5-xxl/`, the autoencoder as `Wan2.1_VAE.pth`,
/// and two Wan 2.1 14B text-to-video transformers at bfloat16, `transformer/` and `shot_transformer/`. Each transformer
/// shares a stage with the autoencoder, and a clip loads the one its mode reads.
///
/// The samplers are SkyReels-V3's `SingleShotExtensionPipeline` and `ShotSwitchingExtensionPipeline`, distilled to 8
/// steps of the original flow UniPC at a shift of 8 without guidance. The source's last frames are resized (nearest)
/// to the closest of SkyReels' sizes for ``resolution`` and encoded as a clean condition at timestep 0:
///
/// - single shot: the last 25 frames ahead of the new latent frames, in rolls of up to 5 seconds, each roll continuing
///   the last 25 frames of the one before; the result is the new frames alone;
/// - shot switching: the last 9, 17, 25, or 33 frames (for 2 to 5 seconds) after the new latent frames, at rotary
///   frames from 1024 on; the result is the new shot's `24 · seconds + 1` frames.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSkyReelsV3ExtensionGenerator)
public final class NFKMLXSkyReelsV3ExtensionGenerator: NSObject {

    /// The registry name.
    @objc public static let modelName = "skyreels-v3-v2v-14b"
    /// The repository the download factories read.
    @objc public static let releaseRepo = "Skywork/SkyReels-V3-V2V-14B"
    /// The source frames a single-shot roll continues (`num_condition_frames`).
    @objc public static let conditionFrames = 25
    /// The seconds a single-shot roll generates at most.
    static let rollSeconds = 5
    /// The source frames a shot switch reads for each length in seconds (`SHOT_NUM_CONDITION_FRAMES_MAP`).
    static let shotConditionFrames = [2: 9, 3: 17, 4: 25, 5: 33]

    private let staging: NFKMLXStagedModel
    private let textStage: NFKMLXStage<NFKMLXT5EncoderNet>
    /// Each mode's transformer with the autoencoder, single shot first.
    private let pipelineStages: [NFKMLXStage<NFKMLXWanFunPipeline>]
    private let segmenter: NFKMLXSentencePieceSegmenter
    /// Each mode's adapters, single shot first.
    private let adapters: [NFKWanAdapterList]
    private let mergesOnLoad: Bool

    /// The denoising steps, 8 as the release runs.
    @objc public var steps = 8
    /// The classifier-free guidance scale; 1, the release's, runs one pass a step. Above 1 each step also runs the
    /// negative prompt.
    @objc public var guidance: Float = 1
    /// The schedule's flow shift, 8 as both pipelines set it.
    @objc public var flowShift: Float = 8
    /// The size table the clip's size is chosen from: `480P`, `540P`, or `720P` (the default).
    @objc public var resolution = "720P"
    /// The frame rate the clip is written at, 24.
    @objc public var framesPerSecond: Double = 24
    /// The size table ``resolution`` names an entry of, SkyReels-V3's `ASPECT_RATIO_CONFIG`; a test reads a smaller one.
    var sizes = NFKMLXSkyReelsV3ReferenceGenerator.sizes

    /// The bits the transformers' block weights are packed to, or 0.
    @objc public internal(set) var quantizationBits = 0
    /// The transformer blocks a streamed load reads from the release on every pass.
    @objc public internal(set) var streamedLayerCount = 0
    /// Whether the text encoder and the transformers stay loaded together between clips.
    @objc public var holdsStagesResident: Bool { staging.resident }

    init(resident: Bool, segmenter: NFKMLXSentencePieceSegmenter, adapters: [NFKWanAdapterList], mergesOnLoad: Bool,
         loadTextEncoder: @escaping () throws -> NFKMLXT5EncoderNet,
         loadPipelines: [() throws -> NFKMLXWanFunPipeline]) {
        staging = NFKMLXStagedModel(resident: resident)
        textStage = NFKMLXStage(loadTextEncoder)
        pipelineStages = loadPipelines.map { NFKMLXStage($0) }
        self.segmenter = segmenter
        self.adapters = adapters
        self.mergesOnLoad = mergesOnLoad
        super.init()
    }

    func loadResident() throws {
        try staging.use(textStage) { _ in }
        NFKMLXGPU.clearCache()
        for stage in pipelineStages {
            try staging.use(stage) { _ in }
        }
    }

    var isHoldingTextEncoder: Bool { staging.exclusively { textStage.isHeld } }
    func isHoldingPipeline(_ mode: NFKMLXSkyReelsV3ExtensionMode) -> Bool {
        staging.exclusively { pipelineStages[mode.rawValue].isHeld }
    }

    /// Runs `body` with `mode`'s pipeline stage (its transformer and the autoencoder).
    func withPipeline<T>(_ mode: NFKMLXSkyReelsV3ExtensionMode, _ body: (NFKMLXWanFunPipeline) throws -> T) throws -> T {
        try staging.exclusively { try staging.use(pipelineStages[mode.rawValue], body) }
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

    // MARK: Factories

    /// Assembles the model from a downloaded release directory, holding it as ``NFKMLXResidency/automatic`` decides.
    @objc(generatorWithDirectoryURL:error:)
    public static func generator(directoryURL: URL) throws -> NFKMLXSkyReelsV3ExtensionGenerator {
        try generator(directoryURL: directoryURL, residency: .automatic)
    }

    /// Assembles the model from a downloaded release directory, holding it as `residency` says.
    ///
    /// @discussion umT5-XXL is stored at bfloat16 (11.4 GB) and runs at float32 where the plan affords it. Each
    /// transformer is 28.6 GB at bfloat16 and shares its stage with the autoencoder, so a 32 GB machine packs it
    /// (``generator(directoryURL:residency:precision:quantizationBits:)``) or streams its blocks. The release has no
    /// routed experts, so ``NFKMLXResidency/paged`` holds it as ``NFKMLXResidency/staged`` does.
    @objc(generatorWithDirectoryURL:residency:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV3ExtensionGenerator {
        try generator(directoryURL: directoryURL, residency: residency, precision: .checkpoint, bits: nil)
    }

    /// Assembles the model holding it as `residency` says, the transformers' weights at `precision`, and their block
    /// weights packed to `quantizationBits` (2 to 8; 0 packs nothing) as each block loads.
    @objc(generatorWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                                 quantizationBits: Int) throws -> NFKMLXSkyReelsV3ExtensionGenerator {
        try generator(directoryURL: directoryURL, residency: residency, precision: precision,
                      bits: quantizationBits == 0 ? nil : quantizationBits)
    }

    /// The configuration of a mode's transformer: the original Wan geometry with SkyReels V3's float32 rotary angles.
    static func transformerConfiguration(directoryURL: URL, mode: NFKMLXSkyReelsV3ExtensionMode) throws -> NFKMLXWanConfiguration {
        var configuration = try NFKMLXWanOriginalRelease.transformerConfiguration(
            fromConfigURL: directoryURL.appendingPathComponent(mode.transformerDirectory).appendingPathComponent("config.json"))
        guard configuration.referenceChannels == nil, configuration.controlAdapterChannels == nil,
              configuration.vaceLayers == nil, configuration.inChannels == configuration.outChannels else {
            throw NFKMLXError.unsupportedConfiguration("SkyReels V3's \(mode.transformerDirectory) is a text-to-video transformer")
        }
        configuration.formsRotaryAnglesInFloat64 = false
        return configuration
    }

    static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                          bits: Int?, groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize,
                          budget: Int? = nil, streamedBlocks: Set<Int>? = nil) throws -> NFKMLXSkyReelsV3ExtensionGenerator {
        if let bits, !(2 ... 8).contains(bits) {
            throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 transformer packs to 2 to 8 bits, not \(bits)")
        }
        let modes = NFKMLXSkyReelsV3ExtensionMode.allCases
        let configurations = try modes.map { try transformerConfiguration(directoryURL: directoryURL, mode: $0) }
        let directories = modes.map { directoryURL.appendingPathComponent($0.transformerDirectory) }
        let segmenter = try NFKMLXWanFunRelease.segmenter(directoryURL)
        let textURL = directoryURL.appendingPathComponent(NFKMLXWanOriginalRelease.textEncoderFile)
        let vaeURL = directoryURL.appendingPathComponent(NFKMLXWanOriginalRelease.wan21AutoencoderFile)

        let textBytes = try fileBytes(textURL)
        let vaeBytes = try fileBytes(vaeURL)
        let transformers = try directories.map { directory -> NFKMLXStageFootprint in
            if let bits {
                return NFKMLXStageFootprint(bytes: try NFKMLXWanBlockedLoad.quantizedFootprint(
                    directory: directory, precision: precision, bits: bits, groupSize: groupSize).bytes)
            }
            return try NFKMLXWanBlockedLoad.footprint(directory: directory, precision: precision)
        }
        let stages = [NFKMLXStageFootprint(bytes: textBytes, widenedBytes: 2 * textBytes)]
            + transformers.map { NFKMLXStageFootprint(bytes: $0.bytes + vaeBytes, layerBytes: $0.layerBytes) }
        let plan = try NFKMLXResidencyBudget.plan(stages, residency: residency,
                                                  budget: budget ?? NFKMLXResidencyBudget.current())
        let streamed = modes.map { mode -> Set<Int> in
            if let streamedBlocks { return streamedBlocks }
            let stage = 1 + mode.rawValue
            guard plan.streams(stage) else { return [] }
            return Set(plan.heldLayers(stage, of: stages[stage]).upperBound ..< transformers[mode.rawValue].layerBytes.count)
        }
        let textInFloat32 = plan.widens(0)
        let adapters = modes.map { _ in NFKWanAdapterList() }
        func loadPipeline(_ index: Int) throws -> NFKMLXWanFunPipeline {
            let net = NFKMLXWanTransformerNet(configurations[index])
            let deltas = try adapters[index].deltas(naming: NFKMLXWanLoRA.textToVideoPath(original:))
            if bits != nil || !streamed[index].isEmpty {
                net.layerStream = try NFKMLXWanBlockedLoad.load(
                    into: net, blocks: net.blocks, fromDirectory: directories[index], precision: precision,
                    streamed: streamed[index], bits: bits, groupSize: groupSize, adapters: deltas,
                    rename: NFKMLXWanOriginalRelease.transformerModuleKey(forRelease:),
                    adapt: NFKMLXWanOriginalRelease.adaptedTransformer)
            } else {
                try NFKMLXWanOriginalRelease.loadTransformer(into: net, fromDirectory: directories[index], precision: precision)
                for delta in deltas {
                    try NFKMLXWanLoRA.apply(delta, to: net)
                }
            }
            // The autoencoder is stored at float32 and runs at it, as the reference runs it.
            let autoencoder = try NFKMLXWanOriginalRelease.autoencoder(from: vaeURL)
            return NFKMLXWanFunPipeline(transformer: net, highNoiseTransformer: nil, vae: autoencoder.net,
                                        latentsMean: autoencoder.mean, latentsStd: autoencoder.std)
        }
        let generator = NFKMLXSkyReelsV3ExtensionGenerator(
            resident: plan.holdsStagesResident, segmenter: segmenter, adapters: adapters,
            mergesOnLoad: bits != nil || streamed.contains { !$0.isEmpty },
            loadTextEncoder: {
                try NFKMLXWanOriginalRelease.textEncoder(from: textURL, precision: textInFloat32 ? .float32 : .checkpoint)
            },
            loadPipelines: modes.map { mode in { try loadPipeline(mode.rawValue) } })
        generator.quantizationBits = bits ?? 0
        generator.streamedLayerCount = streamed.reduce(0) { $0 + $1.count }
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
        NFKMLXReleaseComponent(required: [NFKMLXWanOriginalRelease.textEncoderFile, NFKMLXWanOriginalRelease.wan21AutoencoderFile]),
        NFKMLXReleaseComponent(required: ["google/umt5-xxl/spiece.model"],
                               optional: ["google/umt5-xxl/tokenizer.json", "google/umt5-xxl/tokenizer_config.json",
                                          "google/umt5-xxl/special_tokens_map.json"]),
        NFKMLXReleaseComponent(required: ["transformer/config.json"], weights: ["transformer/diffusion_pytorch_model.safetensors"]),
        NFKMLXReleaseComponent(required: ["shot_transformer/config.json"],
                               weights: ["shot_transformer/diffusion_pytorch_model.safetensors"]),
    ]

    /// Downloads the release (``releaseRepo``, or `repo` where given) and assembles the model, holding it as
    /// `residency` says.
    ///
    /// @discussion The release is about 69 GB. A file already in the cache is not fetched again. The call blocks on the
    /// network, so run it off the main and render threads.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                                 residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV3ExtensionGenerator {
        try NFKMLXBuildHolds.keeping {
            let directory = try NFKMLXReleaseDownload.directory(repo: repo ?? releaseRepo, revision: revision,
                                                                cacheDirectoryURL: cacheDirectoryURL,
                                                                components: releaseComponents)
            return try generator(directoryURL: directory, residency: residency)
        }
    }

    /// The asynchronous form of ``generator(repo:revision:cacheDirectoryURL:residency:)``. The handler runs on a
    /// background queue.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                                 completionHandler: @escaping (NFKMLXSkyReelsV3ExtensionGenerator?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try generator(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: residency)
        }
    }

    // MARK: Adapters

    /// Merges a released LoRA (``NFKMLXWanLoRA``) into `mode`'s transformer at `scale`, now where it is loaded and on
    /// every later load. A packed or streamed transformer merges an adapter only as it loads, so a loaded one is
    /// released and loads again with it.
    @objc(addAdapterAtURL:scale:mode:error:)
    public func addAdapter(at url: URL, scale: Float, mode: NFKMLXSkyReelsV3ExtensionMode) throws {
        try staging.exclusively {
            let deltas = try NFKMLXWanLoRA.deltas(adapterURL: url, naming: NFKMLXWanLoRA.textToVideoPath(original:),
                                                  scale: scale).deltas
            let stage = pipelineStages[mode.rawValue]
            let held = stage.isHeld
            if held && mergesOnLoad {
                stage.release()
                NFKMLXGPU.clearCache()
            } else if held {
                try staging.use(stage) { pipeline in
                    guard let transformer = pipeline.transformer else { return }
                    try NFKMLXWanLoRA.apply(deltas, to: transformer)
                }
            }
            adapters[mode.rawValue].add(url, scale: scale)
            if held && mergesOnLoad && staging.resident {
                try staging.use(stage) { _ in }
            }
        }
    }

    /// Removes every adapter. A loaded transformer is released and loads again without them.
    @objc public func removeAdapters() {
        staging.exclusively {
            for (index, stage) in pipelineStages.enumerated() {
                adapters[index].removeAll()
                stage.release()
            }
            NFKMLXGPU.clearCache()
        }
    }

    /// The adapters ``addAdapter(at:scale:mode:)`` added to `mode`'s transformer.
    @objc(adapterCountForMode:)
    public func adapterCount(for mode: NFKMLXSkyReelsV3ExtensionMode) -> Int {
        staging.exclusively { adapters[mode.rawValue].entries.count }
    }

    // MARK: Preparation

    /// The rolls a single-shot extension of `seconds` runs (`split_m_n`): whole 5-second rolls, then the remainder.
    static func rolls(seconds: Int) -> [Int] {
        Array(repeating: rollSeconds, count: seconds / rollSeconds) + (seconds % rollSeconds > 0 ? [seconds % rollSeconds] : [])
    }

    /// The source rows or columns a nearest resize from `input` to `output` reads, as torch's `nearest` interpolation
    /// picks them: `⌊i · (input / output)⌋` in float32, at most `input − 1`.
    static func nearestIndices(from input: Int, to output: Int) -> [Int32] {
        let scale = Float(input) / Float(output)
        return (0 ..< output).map { Int32(min(Int(Foundation.floor(Float($0) * scale)), input - 1)) }
    }

    /// The last `count` frames of `video` (`[T, H, W, 3]` in `[0, 1]`, 8-bit values) as the pipelines prepare them
    /// (`get_video_info`): each value `u / 127.5 − 1` from its byte `u`, resized (nearest) to `height` × `width`.
    static func conditionFrames(_ video: MLXArray, count: Int, height: Int, width: Int) -> MLXArray {
        let frames = video.dim(0)
        let tail = video[max(0, frames - count)...]
        let bytes = MLX.round(tail * 255)
        let rows = MLXArray(nearestIndices(from: video.dim(1), to: height))
        let columns = MLXArray(nearestIndices(from: video.dim(2), to: width))
        let resized = take(take(bytes, rows, axis: 1), columns, axis: 2)
        return resized / Float(127.5) - 1
    }

    /// A decoded clip in `[0, 1]` as the pipelines write it: `⌊255 · x⌋` of each value, as numpy's `uint8` cast
    /// truncates, over 255.
    static func quantized(_ clip: MLXArray) -> MLXArray {
        MLX.floor(clip * 255) / 255
    }

    /// The latent frames a single-shot roll of `seconds` generates after `conditionLatentFrames` condition frames, and
    /// the padding the next roll starts from, as `extend_video` keeps the condition and the new frames a whole number
    /// of 8 latent frames.
    static func rollLatentFrames(seconds: Int, conditionLatentFrames: Int, padding: Int) -> (frames: Int, padding: Int) {
        let frames = 6 * seconds
        let rest = (frames + conditionLatentFrames) % 8
        if rest > padding {
            return (frames - rest + 8, padding + 8 - rest)
        }
        return (frames - rest, padding - rest)
    }

    // MARK: Generation

    /// Continues `video` (`[T, H, W, 3]` in `[0, 1]`) for `seconds` as `mode` does, at the size ``resolution`` and the
    /// video's shape give. A single-shot extension runs 5 to 30 seconds over a source of more than 25 frames and returns
    /// the new frames; a shot switch runs 2 to 5 seconds over a source of more than the frames it reads and returns the
    /// new shot's `24 · seconds + 1` frames.
    public func video(forPrompt prompt: String, extending video: MLXArray, mode: NFKMLXSkyReelsV3ExtensionMode,
                      seconds: Int = 5, negativePrompt: String? = nil, seed: UInt64 = 0) throws -> MLXArray {
        guard video.ndim == 4, video.dim(0) > 0, video.dim(3) == 3 else {
            throw NFKMLXError.unsupportedConfiguration("a source video is [frames, height, width, 3], not \(video.shape)")
        }
        let size = try NFKMLXSkyReelsV3ReferenceGenerator.size(width: video.dim(2), height: video.dim(1),
                                                               resolution: resolution, sizes: sizes)
        return try generate(prompt: prompt, video: video, mode: mode, seconds: seconds, negativePrompt: negativePrompt,
                            width: size.width, height: size.height, noise: Self.seededNoise(seed), observer: nil).clip
    }

    /// ``video(forPrompt:extending:mode:seconds:negativePrompt:seed:)`` over `sourceFrames` (each a `CGImage`,
    /// `CVPixelBuffer`, or texture, of one size), as one `CGImage` per frame. Objective-C reads each element as
    /// `(__bridge CGImageRef)`.
    @objc(framesForPrompt:extendingFrames:mode:seconds:negativePrompt:seed:error:)
    public func frames(forPrompt prompt: String, extendingFrames sourceFrames: [Any], mode: NFKMLXSkyReelsV3ExtensionMode,
                       seconds: Int, negativePrompt: String?, seed: UInt64) throws -> [Any] {
        try NFKMLXSkyReelsV2Generator.images(video(forPrompt: prompt, extending: NFKMLXSkyReelsV2Generator.clip(sourceFrames),
                                                   mode: mode, seconds: seconds, negativePrompt: negativePrompt, seed: seed))
    }

    /// The sampling behind the public calls at a chosen size, with injected noise so a test reads the reference's
    /// draws: `noise(roll, shape)` the starting latent of each roll (a shot switch runs one).
    func generate(prompt: String, video: MLXArray, mode: NFKMLXSkyReelsV3ExtensionMode, seconds: Int,
                  negativePrompt: String?, width: Int, height: Int, noise: (Int, [Int]) -> MLXArray,
                  observer: ((String, MLXArray) -> Void)?) throws -> (clip: MLXArray, latents: [MLXArray]) {
        try NFKMLXRunLimits.verify(steps: steps)
        guard width % 16 == 0, height % 16 == 0 else {
            throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 clip's sides are multiples of 16, not \(width) × \(height)")
        }
        switch mode {
        case .singleShot:
            guard (5 ... 30).contains(seconds) else {
                throw NFKMLXError.unsupportedConfiguration("a single-shot SkyReels V3 extension runs 5 to 30 seconds, not \(seconds)")
            }
        case .shotSwitching:
            guard Self.shotConditionFrames[seconds] != nil else {
                throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 shot switch runs 2 to 5 seconds, not \(seconds)")
            }
        }
        let reads = mode == .singleShot ? Self.conditionFrames : Self.shotConditionFrames[seconds]!
        guard video.dim(0) > reads else {
            // `get_prefix_and_raw_video` stacks the frames before the condition, which an empty list cannot.
            throw NFKMLXError.unsupportedConfiguration(
                "a SkyReels V3 extension reads a source of more than \(reads) frames, not \(video.dim(0))")
        }
        let guides = guidance > 1
        let features = try encodedFeatures([prompt] + (guides ? [negativePrompt ?? ""] : []))
        let steps = self.steps, guidance = self.guidance, shift = Double(flowShift)
        return try withPipeline(mode) { pipeline in
            guard let transformer = pipeline.transformer else {
                throw NFKMLXError.unsupportedConfiguration("the SkyReels V3 stage holds no transformer")
            }
            let type = NFKReferenceRounding.parameterType(of: transformer)
            let text = features.map { $0.asType(type) }
            let (h, w) = (height / 8, width / 8)

            /// Denoises `frames` latent frames from `start` beside `condition`, the condition's frames at timestep 0 and
            /// ahead of the clip's (single shot) or after them as a rotary context (shot switch).
            func denoised(_ start: MLXArray, condition: MLXArray, label: String) throws -> MLXArray {
                let frames = start.dim(1), conditionFrames = condition.dim(1)
                let leading = mode == .singleShot
                var latent = start
                var scheduler = NFKMLXUniPCScheduler(NFKMLXUniPCConfiguration(flowShift: Float(shift)))
                try scheduler.setOriginalTimesteps(steps, shift: shift)
                for (index, timestep) in scheduler.timesteps.enumerated() {
                    let t = Double(timestep)
                    func predicted(_ context: MLXArray) -> MLXArray {
                        if leading {
                            let input = concatenated([condition, latent], axis: 1).asType(type)
                            let times = Array(repeating: 0.0, count: conditionFrames) + Array(repeating: t, count: frames)
                            return transformer(input, text: context, frameTimesteps: times)[0..., conditionFrames...]
                        }
                        let input = concatenated([latent, condition], axis: 1).asType(type)
                        let times = Array(repeating: t, count: frames) + Array(repeating: 0.0, count: conditionFrames)
                        return transformer(input, text: context, frameTimesteps: times, contextFrames: conditionFrames)
                    }
                    var velocity = predicted(text[0])
                    if guides {
                        let unconditioned = predicted(text[1])
                        velocity = unconditioned + guidance * (velocity - unconditioned)
                    }
                    observer?("\(label)step\(index)", velocity)
                    latent = scheduler.step(velocity: velocity.asType(.float32), sample: latent, index: index)
                    eval(latent)
                    try NFKMLXRunScope.finished(index + 1, of: scheduler.timesteps.count)
                }
                try transformer.verifyStream()
                observer?("\(label)latent", latent)
                return latent
            }

            switch mode {
            case .singleShot:
                var prefix = Self.conditionFrames(video, count: Self.conditionFrames, height: height, width: width)
                var padding = 0
                var pieces = [MLXArray](), latents = [MLXArray]()
                let rolls = Self.rolls(seconds: seconds)
                for (roll, rollSeconds) in rolls.enumerated() {
                    let condition = pipeline.encoded(prefix)
                    observer?("roll\(roll)condition", condition)
                    let plan = Self.rollLatentFrames(seconds: rollSeconds, conditionLatentFrames: condition.dim(1),
                                                     padding: padding)
                    padding = plan.padding
                    let latent = try NFKMLXRunScope.part(roll, of: rolls.count) {
                        try denoised(noise(roll, [pipeline.latentChannels, plan.frames, h, w]), condition: condition,
                                     label: "roll\(roll)")
                    }
                    latents.append(latent)
                    let decoded = Self.quantized(pipeline.decode(concatenated([condition, latent], axis: 1)))
                    pieces.append(decoded[Self.conditionFrames...])
                    prefix = MLX.round(decoded[(decoded.dim(0) - Self.conditionFrames)...] * 255) / Float(127.5) - 1
                    eval(pieces[roll], prefix)
                }
                let clip = concatenated(pieces, axis: 0)
                eval(clip)
                return (clip, latents)
            case .shotSwitching:
                let count = Self.shotConditionFrames[seconds]!
                let condition = pipeline.encoded(Self.conditionFrames(video, count: count, height: height, width: width))
                observer?("roll0condition", condition)
                let frames = 24 * seconds + 1
                let latent = try denoised(noise(0, [pipeline.latentChannels, (frames - 1) / 4 + 1, h, w]),
                                          condition: condition, label: "roll0")
                let clip = Self.quantized(pipeline.decode(latent))
                eval(clip)
                return (clip, [latent])
            }
        }
    }

    /// The default starting noise of each roll from `seed`; every roll draws from the same seed, as each roll's
    /// generator is seeded anew.
    static func seededNoise(_ seed: UInt64) -> (Int, [Int]) -> MLXArray {
        { _, shape in MLXRandom.normal(shape, key: MLXRandom.key(seed)) }
    }
}
