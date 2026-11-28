//
//  NFKMLXSelfForcingGenerator.swift
//  InferKitMLX
//
//  Self-Forcing (guandeh17/Self-Forcing, Apache-2.0) end to end: the causal Wan 2.1 T2V 1.3B generator its
//  distillation trains, over Wan 2.1's umT5 and autoencoder, sampled a block of latent frames at a time with a
//  key-value cache.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// Self-Forcing's text-to-video generator, assembled from the reference's own working directory.
///
/// @discussion The release is `gdhe17/Self-Forcing`'s `checkpoints/self_forcing_dmd.pt`, the causal generator's EMA
/// weights (`generator_ema`, the original Wan names under `model.`, at float32), over `Wan-AI/Wan2.1-T2V-1.3B` in its
/// original layout (`config.json`, umT5 as `models_t5_umt5-xxl-enc-bf16.pth` with its tokenizer under
/// `google/umt5-xxl/`, the autoencoder as `Wan2.1_VAE.pth`), which the reference reads from
/// `wan_models/Wan2.1-T2V-1.3B/`. The 1.3B transformer's own weights are not read.
///
/// ``video(forPrompt:frames:width:height:seed:)`` samples as `CausalInferencePipeline.inference` does with the
/// release's `self_forcing_dmd.yaml`: blocks of 3 latent frames, each denoised over the timesteps 1000, 750, 500,
/// and 250 warped onto the flow schedule at a shift of 5, with no guidance; after each block a pass over its
/// denoised frames at timestep 0 writes their keys and values into the cache the later blocks read. The defaults
/// are 81 frames (21 latent frames) at 832 × 480, written at 16 frames per second.
///
/// The reference holds positions for 480 × 832 alone (`frame_seq_length` 1560); this port places every frame by its
/// own token count, so another size of multiples of 16 runs. The cache holds 32,760 tokens, as the reference's does,
/// which bounds a clip at 21 latent frames at 832 × 480.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSelfForcingGenerator)
public final class NFKMLXSelfForcingGenerator: NSObject {

    /// The registry name.
    @objc public static let modelName = "self-forcing-dmd"
    /// The repository holding the generator checkpoint.
    @objc public static let releaseRepo = "gdhe17/Self-Forcing"
    /// The repository holding the text encoder, the autoencoder, and the transformer's configuration.
    @objc public static let baseRepo = "Wan-AI/Wan2.1-T2V-1.3B"
    /// The checkpoint's path in ``releaseRepo`` and in a release directory.
    @objc public static let checkpointPath = "checkpoints/self_forcing_dmd.pt"
    /// Where a release directory holds ``baseRepo``'s files, as the reference's working directory does.
    @objc public static let baseDirectoryPath = "wan_models/Wan2.1-T2V-1.3B"
    /// A checkpoint's prefixes for the averaged and the live generator weights.
    static let emaPrefix = "generator_ema.model."
    static let livePrefix = "generator.model."
    /// The tokens the key-value cache holds (`kv_cache_size`, 21 frames of 1560 tokens).
    static let cacheTokens = 32_760

    private let staging: NFKMLXStagedModel
    private let textStage: NFKMLXStage<NFKMLXT5EncoderNet>
    private let pipelineStage: NFKMLXStage<NFKMLXWanPipeline>
    private let segmenter: NFKMLXSentencePieceSegmenter

    /// The denoising steps each block runs, on the 0…1000 scale before the warp (`denoising_step_list`).
    @objc public var denoisingSteps: [NSNumber] = [1000, 750, 500, 250]
    /// The flow shift of the schedule (`timestep_shift`), 5 by the release's configuration.
    @objc public var shift: Float = 5
    /// The latent frames of a causal block (`num_frame_per_block`), 3 by the release's configuration.
    @objc public var framesPerBlock: Int = 3
    /// The timestep of the pass that writes a denoised block into the cache (`context_noise`), 0.
    @objc public var contextTimestep: Float = 0
    /// The frame rate the clip is written at, 16 as the reference writes it.
    @objc public var framesPerSecond: Double = 16

    /// The bits the transformer's block weights are packed to, or 0.
    @objc public internal(set) var quantizationBits = 0

    /// Whether the text encoder and the transformer stay loaded together between clips.
    @objc public var holdsStagesResident: Bool { staging.resident }

    init(resident: Bool, segmenter: NFKMLXSentencePieceSegmenter,
         loadTextEncoder: @escaping () throws -> NFKMLXT5EncoderNet,
         loadPipeline: @escaping () throws -> NFKMLXWanPipeline) {
        staging = NFKMLXStagedModel(resident: resident)
        textStage = NFKMLXStage(loadTextEncoder)
        pipelineStage = NFKMLXStage(loadPipeline)
        self.segmenter = segmenter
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

    /// The text features of `prompts` (`[512, textDim]` each) from one load of umT5, each cleaned as the reference's
    /// tokenizer cleans it (`clean='whitespace'`), as a distillation reads them. Introduced in InferKit 0.4.0.
    public func encodedFeatures(_ prompts: [String]) throws -> [MLXArray] {
        try staging.exclusively {
            try staging.with(textStage) { encoder in
                prompts.map {
                    NFKMLXWanFunRelease.features(NFKMLXWanPromptCleaning.cleaned($0), encoder: encoder, segmenter: segmenter)
                }
            }
        }
    }

    // MARK: Factories

    /// Assembles the model from a release directory, holding it as ``NFKMLXResidency/automatic`` decides.
    ///
    /// @discussion The directory holds ``checkpointPath`` and ``baseRepo``'s files, either under ``baseDirectoryPath``
    /// (the reference's layout) or beside `checkpoints/` (as a catalog download places them).
    @objc(generatorWithDirectoryURL:error:)
    public static func generator(directoryURL: URL) throws -> NFKMLXSelfForcingGenerator {
        try generator(directoryURL: directoryURL, residency: .automatic)
    }

    /// Assembles the model from a release directory in the reference's layout, holding it as `residency` says.
    ///
    /// @discussion umT5-XXL is stored at bfloat16 (11.4 GB) and runs at float32 where the plan affords it. The
    /// generator is 5.7 GB at float32 and shares its stage with the autoencoder. The checkpoint is a pickle archive,
    /// which the layer stream does not read, so ``NFKMLXResidency/streamed`` holds the transformer whole; the release
    /// has no routed experts, so ``NFKMLXResidency/paged`` holds it as ``NFKMLXResidency/staged`` does.
    @objc(generatorWithDirectoryURL:residency:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXSelfForcingGenerator {
        try generator(directoryURL: directoryURL, residency: residency, precision: .checkpoint, quantizationBits: 0)
    }

    /// Assembles the model holding it as `residency` says, the transformer's weights at `precision`, and its block
    /// weights packed to `quantizationBits` (2 to 8; 0 packs nothing) once it loads.
    @objc(generatorWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                                 quantizationBits: Int) throws -> NFKMLXSelfForcingGenerator {
        try generator(checkpointURL: directoryURL.appendingPathComponent(checkpointPath),
                      baseDirectoryURL: baseDirectory(in: directoryURL), residency: residency,
                      precision: precision, quantizationBits: quantizationBits)
    }

    /// The directory of ``baseRepo``'s files in a release directory: ``baseDirectoryPath`` where it holds a
    /// configuration, the release directory itself otherwise.
    static func baseDirectory(in directoryURL: URL) -> URL {
        let nested = directoryURL.appendingPathComponent(baseDirectoryPath)
        return FileManager.default.fileExists(atPath: nested.appendingPathComponent("config.json").path) ? nested : directoryURL
    }

    /// Assembles the model from a generator checkpoint in Self-Forcing's format (`generator_ema` or `generator`, as a
    /// PyTorch archive or as the safetensors ``saveCheckpoint(generator:ema:to:)`` writes) and
    /// a ``baseRepo`` directory, so a checkpoint trained by the reference or by
    /// ``distill(generator:critic:teacher:prompts:negativePrompt:configuration:steps:draws:ema:observer:)`` runs.
    /// Introduced in InferKit 0.4.0.
    @objc(generatorWithCheckpointURL:baseDirectoryURL:residency:precision:quantizationBits:error:)
    public static func generator(checkpointURL: URL, baseDirectoryURL: URL, residency: NFKMLXResidency,
                                 precision: NFKMLXWeightPrecision, quantizationBits: Int) throws -> NFKMLXSelfForcingGenerator {
        try generator(checkpointURL: checkpointURL, baseDirectoryURL: baseDirectoryURL, residency: residency,
                      precision: precision, bits: quantizationBits == 0 ? nil : quantizationBits)
    }

    static func generator(checkpointURL: URL, baseDirectoryURL: URL, residency: NFKMLXResidency,
                          precision: NFKMLXWeightPrecision, bits: Int?, transformerType: DType? = nil,
                          groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize,
                          budget: Int? = nil) throws -> NFKMLXSelfForcingGenerator {
        if let bits, !(2 ... 8).contains(bits) {
            throw NFKMLXError.unsupportedConfiguration("a Self-Forcing transformer packs to 2 to 8 bits, not \(bits)")
        }
        let configuration = try NFKMLXWanOriginalRelease.transformerConfiguration(
            fromConfigURL: baseDirectoryURL.appendingPathComponent("config.json"))
        let segmenter = try NFKMLXWanFunRelease.segmenter(baseDirectoryURL)
        let textURL = baseDirectoryURL.appendingPathComponent(NFKMLXWanOriginalRelease.textEncoderFile)
        let vaeURL = baseDirectoryURL.appendingPathComponent(NFKMLXWanOriginalRelease.wan21AutoencoderFile)
        let textBytes = try fileBytes(textURL)
        let transformerBytes = try transformerFootprint(checkpointURL, elementSize: transformerType?.size, bits: bits,
                                                        groupSize: groupSize)
        let stages = [NFKMLXStageFootprint(bytes: textBytes, widenedBytes: 2 * textBytes),
                      NFKMLXStageFootprint(bytes: transformerBytes + (try fileBytes(vaeURL)))]
        let plan = try NFKMLXResidencyBudget.plan(stages, residency: residency,
                                                  budget: budget ?? NFKMLXResidencyBudget.current())
        let textInFloat32 = plan.widens(0)
        let generator = NFKMLXSelfForcingGenerator(
            resident: plan.holdsStagesResident, segmenter: segmenter,
            loadTextEncoder: {
                try NFKMLXWanOriginalRelease.textEncoder(from: textURL, precision: textInFloat32 ? .float32 : .checkpoint)
            },
            loadPipeline: {
                let net = try network(checkpointURL: checkpointURL, configuration: configuration,
                                      type: transformerType ?? (precision == .float32 ? .float32 : nil))
                if let bits {
                    for block in net.blocks {
                        try NFKMLXQuantization.quantize(module: block, bits: bits, groupSize: groupSize)
                    }
                    eval(net)
                    NFKMLXGPU.clearCache()
                }
                // The autoencoder is stored at float32 and runs at it, as the reference runs it.
                let autoencoder = try NFKMLXWanOriginalRelease.autoencoder(from: vaeURL)
                return NFKMLXWanPipeline(transformer: net, vae: autoencoder.net, latentsMean: autoencoder.mean,
                                         latentsStd: autoencoder.std)
            })
        generator.quantizationBits = bits ?? 0
        if plan.holdsStagesResident {
            try generator.loadResident()
        }
        return generator
    }

    /// The causal generator a Self-Forcing checkpoint holds, over the transformer `configuration` names, its floating
    /// weights at `type` (nil keeps the stored float32).
    static func network(checkpointURL: URL, configuration: NFKMLXWanConfiguration,
                        type: DType? = nil) throws -> NFKMLXWanTransformerNet {
        let stored = try NFKMLXWeights.materializedCheckpoint(url: checkpointURL).arrays
        let net = NFKMLXWanTransformerNet(configuration)
        // A training checkpoint holds the live weights beside their average; the average is what the reference runs.
        let prefix = stored.keys.contains { $0.hasPrefix(emaPrefix) } ? emaPrefix : livePrefix
        let arrays = try stored.filter { $0.key.hasPrefix(prefix) }.map { key, value -> (String, MLXArray) in
            guard let name = generatorName(key) else {
                throw NFKMLXError.unsupportedConfiguration("\(checkpointURL.lastPathComponent) holds \(key), not a Self-Forcing generator")
            }
            var typed = value
            if let type, value.dtype.isFloatingPoint {
                typed = value.asType(type)
            }
            return NFKMLXWanOriginalRelease.adaptedTransformer(key: NFKMLXWanOriginalRelease.transformerModuleKey(forRelease: name),
                                                               value: typed)
        }
        try NFKMLXWeights.apply(arrays, to: net, verifyShapes: true)
        return net
    }

    /// The original Wan name of a checkpoint key: `generator_ema.model.<name>` (the released EMA weights) or
    /// `generator.model.<name>` (a training checkpoint's live weights).
    static func generatorName(_ key: String) -> String? {
        for prefix in [emaPrefix, livePrefix] where key.hasPrefix(prefix) {
            return String(key.dropFirst(prefix.count))
        }
        return nil
    }

    /// The bytes the transformer holds: every tensor of the entry the loader reads at `elementSize` bytes (nil keeps
    /// the stored size), the blocks' linear weights packed where `bits` is given, read from the checkpoint's index
    /// without materializing it.
    static func transformerFootprint(_ url: URL, elementSize: Int?, bits: Int?, groupSize: Int) throws -> Int {
        let tensors: [(key: String, shape: [Int], element: Int)]
        if url.pathExtension == "safetensors" {
            tensors = try NFKMLXWeights.loadCheckpoint(url: url).arrays.map { ($0.key, $0.value.shape, $0.value.dtype.size) }
        } else {
            tensors = try NFKMLXTorchFormat.read(url: url).tensors.map { ($0.key, $0.value.shape, $0.value.scalarType.elementSize) }
        }
        let prefix = tensors.contains { $0.key.hasPrefix(emaPrefix) } ? emaPrefix : livePrefix
        return tensors.filter { $0.key.hasPrefix(prefix) }.reduce(0) { total, tensor in
            let count = tensor.shape.reduce(1, *)
            let element = elementSize ?? tensor.element
            let isBlockLinear = (generatorName(tensor.key) ?? "").hasPrefix("blocks.") && tensor.shape.count == 2
                && tensor.key.hasSuffix(".weight") && tensor.shape[1] % groupSize == 0
            guard let bits, isBlockLinear else { return total + count * element }
            return total + count * bits / 8 + (count / groupSize) * 2 * element
        }
    }

    private static func fileBytes(_ url: URL) throws -> Int {
        (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.intValue ?? 0
    }

    /// The files a download fetches from ``baseRepo``.
    static let baseComponents: [NFKMLXReleaseComponent] = [
        NFKMLXReleaseComponent(required: [NFKMLXWanOriginalRelease.textEncoderFile]),
        NFKMLXReleaseComponent(required: ["google/umt5-xxl/spiece.model"],
                               optional: ["google/umt5-xxl/tokenizer.json", "google/umt5-xxl/tokenizer_config.json",
                                          "google/umt5-xxl/special_tokens_map.json"]),
        NFKMLXReleaseComponent(required: ["config.json", NFKMLXWanOriginalRelease.wan21AutoencoderFile]),
    ]

    /// Downloads the checkpoint (``releaseRepo``, or `repo` where given) and ``baseRepo``'s text encoder,
    /// autoencoder, and configuration, and assembles the model, holding it as `residency` says.
    ///
    /// @discussion The download is about 17.5 GB. A file already in the cache is not fetched again. The call blocks
    /// on the network, so run it off the main and render threads.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                                 residency: NFKMLXResidency) throws -> NFKMLXSelfForcingGenerator {
        try NFKMLXBuildHolds.keeping {
            let checkpoint = try NFKMLXReleaseDownload.directory(
                repo: repo ?? releaseRepo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                components: [NFKMLXReleaseComponent(required: [checkpointPath])])
            let base = try NFKMLXReleaseDownload.directory(repo: baseRepo, revision: nil,
                                                           cacheDirectoryURL: cacheDirectoryURL, components: baseComponents)
            return try generator(checkpointURL: checkpoint.appendingPathComponent(checkpointPath), baseDirectoryURL: base,
                                 residency: residency, precision: .checkpoint, quantizationBits: 0)
        }
    }

    /// The asynchronous form of ``generator(repo:revision:cacheDirectoryURL:residency:)``. The handler runs on a
    /// background queue.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                                 completionHandler: @escaping (NFKMLXSelfForcingGenerator?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try generator(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: residency)
        }
    }

    // MARK: Generation

    /// The largest number of latent frames a clip of `width` × `height` holds within the cache.
    @objc(maximumLatentFramesForWidth:height:)
    public static func maximumLatentFrames(width: Int, height: Int) -> Int {
        cacheTokens / max(1, (width / 16) * (height / 16))
    }

    /// Generates a clip `[frames, height, width, 3]` in `[0, 1]` from `prompt`.
    ///
    /// - Parameters:
    ///   - prompt: what to film.
    ///   - frames: the frame count, `4k + 1` with `k + 1` latent frames a whole number of ``framesPerBlock`` blocks
    ///     (81 by default).
    ///   - width: the width in pixels, a multiple of 16 (832 by default).
    ///   - height: the height in pixels, a multiple of 16 (480 by default).
    ///   - seed: the seed of the clip's noise and of each step's.
    public func video(forPrompt prompt: String, frames: Int = 81, width: Int = 832, height: Int = 480,
                      seed: UInt64 = 0) throws -> MLXArray {
        try generate(prompt: prompt, frames: frames, width: width, height: height,
                     noise: Self.seededNoise(seed), stepNoise: Self.seededStepNoise(seed), observer: nil).clip
    }

    /// The clip of ``video(forPrompt:frames:width:height:seed:)`` as one `CGImage` per frame.
    @objc(framesForPrompt:frames:width:height:seed:error:)
    public func frames(forPrompt prompt: String, frames: Int, width: Int, height: Int, seed: UInt64) throws -> [Any] {
        try NFKMLXSkyReelsV2Generator.images(video(forPrompt: prompt, frames: frames, width: width, height: height, seed: seed))
    }

    /// The sampling behind the public calls, with the noise injected so a test reads the reference's draws.
    func generate(prompt: String, frames: Int, width: Int, height: Int, noise: ([Int]) -> MLXArray,
                  stepNoise: @escaping (Int, Int, [Int]) -> MLXArray,
                  observer: ((String, MLXArray) -> Void)?) throws -> (clip: MLXArray, latent: MLXArray) {
        guard frames > 0, (frames - 1) % 4 == 0 else {
            throw NFKMLXError.unsupportedConfiguration("a Self-Forcing clip holds 4k + 1 frames, not \(frames)")
        }
        guard width > 0, height > 0, width % 16 == 0, height % 16 == 0 else {
            throw NFKMLXError.unsupportedConfiguration("a Self-Forcing clip's sides are multiples of 16, not \(width) × \(height)")
        }
        let latentFrames = (frames - 1) / 4 + 1
        guard latentFrames <= Self.maximumLatentFrames(width: width, height: height) else {
            throw NFKMLXError.unsupportedConfiguration(
                "the cache holds \(Self.maximumLatentFrames(width: width, height: height)) latent frames at \(width) × \(height), not \(latentFrames)")
        }
        let schedule = NFKSelfForcingSchedule(shift: shift)
        let timesteps = try schedule.warped(denoisingSteps.map(\.intValue))
        let text = try encodedFeatures([prompt])[0]
        let blockFrames = framesPerBlock, context = contextTimestep
        return try withPipeline { pipeline in
            guard let transformer = pipeline.transformer else {
                throw NFKMLXError.unsupportedConfiguration("the Self-Forcing pipeline holds no transformer")
            }
            let dtype = NFKReferenceRounding.parameterType(of: transformer)
            let start = noise([pipeline.latentChannels, latentFrames, height / 8, width / 8]).asType(dtype)
            let sampler = NFKSelfForcingSampler(
                transformer: transformer, text: text.asType(dtype), schedule: schedule, timesteps: timesteps,
                framesPerBlock: blockFrames, contextTimestep: context,
                stepNoise: { stepNoise($0, $1, $2).asType(dtype) }, observer: observer)
            let latent = try sampler.sample(start)
            try transformer.verifyStream()
            let decoded = pipeline.decode(latent.asType(.float32))[0]
            let clip = clip01(decoded)
            observer?("video", clip)
            return (clip, latent)
        }
    }

    /// The decoder's `[-1, 1]` output as the reference writes it: clamped, then `0.5·v + 0.5` clamped to `[0, 1]`.
    private func clip01(_ decoded: MLXArray) -> MLXArray {
        clip(clip(decoded, min: -1, max: 1) * 0.5 + 0.5, min: 0, max: 1)
    }

    /// The default starting noise from `seed`.
    static func seededNoise(_ seed: UInt64) -> ([Int]) -> MLXArray {
        { shape in MLXRandom.normal(shape, key: MLXRandom.key(seed)) }
    }

    /// The default noise of each block's steps: one draw per block and step from `seed`.
    static func seededStepNoise(_ seed: UInt64) -> (Int, Int, [Int]) -> MLXArray {
        { block, step, shape in
            let key = MLXRandom.split(key: MLXRandom.key(seed &+ 0x5EED), into: block + 1)[block]
            return MLXRandom.normal(shape, key: MLXRandom.split(key: key, into: step + 1)[step])
        }
    }
}
