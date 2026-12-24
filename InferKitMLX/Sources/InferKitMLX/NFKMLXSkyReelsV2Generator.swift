//
//  NFKMLXSkyReelsV2Generator.swift
//  InferKitMLX
//
//  SkyReels V2 diffusion forcing (the DF 1.3B-540P, 14B-540P, and 14B-720P releases): text-to-video,
//  image-to-video, and video extension over the Wan geometry, assembled from a diffusers release directory.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import MLX

/// The resolution a SkyReels V2 release is trained at, which sets a clip's default size, length, and window.
///
/// @discussion The 540P and 720P releases store the same configuration, so a release directory does not state its
/// resolution; a factory takes it. The defaults are the official `generate_video_df.py`'s `--resolution` sizes and the
/// README's `base_num_frames`. Introduced in InferKit 0.4.0.
@objc(NFKMLXSkyReelsV2Variant)
public enum NFKMLXSkyReelsV2Variant: Int, CaseIterable, Sendable {
    /// The 540P releases (DF 1.3B and DF 14B): 960 × 544, 97 frames, 97-frame windows.
    case resolution540P = 0
    /// The 720P release (DF 14B): 1280 × 720, 121 frames, 121-frame windows.
    case resolution720P = 1

    /// The clip width where a request names none.
    public var width: Int { self == .resolution720P ? 1280 : 960 }
    /// The clip height where a request names none.
    public var height: Int { self == .resolution720P ? 720 : 544 }
    /// The clip's frames where a request names none, and the frames one window holds (`base_num_frames`).
    public var frameCount: Int { self == .resolution720P ? 121 : 97 }
    /// The release the download factories read when none is named.
    public var releaseRepo: String {
        self == .resolution720P ? NFKMLXSkyReelsV2Generator.highResolutionReleaseRepo : NFKMLXSkyReelsV2Generator.releaseRepo
    }
}

/// SkyReels V2 diffusion forcing, assembled from a diffusers release directory.
///
/// @discussion A release is the diffusers Wan layout (`text_encoder/` umT5-XXL, `tokenizer/`, `transformer/`
/// `SkyReelsV2Transformer3DModel`, `vae/` the Wan 2.1 autoencoder, `scheduler/`), every weight stored at float32.
/// The 1.3B transformer reads the clip's frame rate (`inject_sample_info`); the 14B ones do not. The generator holds
/// the release as ``NFKMLXWanVideoGenerator`` holds a single-transformer Wan release: the same residencies, the
/// precision ladder and block packing, streamed blocks, adapters, and umT5 release. Each latent frame denoises on its
/// own UniPC schedule:
/// - ``arStep`` 0 → every frame steps together;
/// - ``arStep`` above 0 → the frames step in a staggered wave of ``causalBlockSize``-frame blocks, each attending
///   its own block and the earlier ones;
/// - a clip longer than ``baseFrames`` with an ``overlapHistory`` → it grows window by window, each window reading
///   the last ``overlapHistory`` frames of the one before as a clean prefix, optionally noised to
///   ``addNoiseCondition``.
///
/// ``video(forPrompt:negativePrompt:frames:width:height:seed:)`` runs text to video,
/// ``video(forPrompt:image:lastImage:negativePrompt:frames:width:height:seed:)`` starts at an image (and ends at
/// another), and ``video(forPrompt:extending:negativePrompt:frames:width:height:seed:)`` continues a video. Measured
/// against diffusers' `SkyReelsV2DiffusionForcingPipeline`, `…ImageToVideoPipeline`, and `…VideoToVideoPipeline`.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSkyReelsV2Generator)
public final class NFKMLXSkyReelsV2Generator: NSObject {

    /// A name for the model the factories produce.
    @objc public static let modelName = "skyreels-v2-df"

    /// The release the download factories read when none is named: DF 1.3B at 540P, about 29 GB.
    @objc public static let releaseRepo = "Skywork/SkyReels-V2-DF-1.3B-540P-Diffusers"
    /// The 14B release at 540P, about 80 GB.
    @objc public static let largeReleaseRepo = "Skywork/SkyReels-V2-DF-14B-540P-Diffusers"
    /// The 14B release at 720P, about 80 GB.
    @objc public static let highResolutionReleaseRepo = "Skywork/SkyReels-V2-DF-14B-720P-Diffusers"

    /// The registry names of the releases with each one's repository and resolution.
    static let releases: [(name: String, repository: String, variant: NFKMLXSkyReelsV2Variant)] = [
        (modelName, releaseRepo, .resolution540P),
        ("skyreels-v2-df-14b-540p", largeReleaseRepo, .resolution540P),
        ("skyreels-v2-df-14b-720p", highResolutionReleaseRepo, .resolution720P),
    ]

    /// The resolution of the release registered as `name`; ``NFKMLXSkyReelsV2Variant/resolution540P`` for a name no
    /// release has. Introduced in InferKit 0.4.0.
    @objc(variantForModelName:)
    public static func variant(forModelName name: String) -> NFKMLXSkyReelsV2Variant {
        releases.first { $0.name == name }?.variant ?? .resolution540P
    }

    /// The resolution of the release in `repo`; ``NFKMLXSkyReelsV2Variant/resolution540P`` for nil or a repository no
    /// release has.
    static func variant(forRepo repo: String?) -> NFKMLXSkyReelsV2Variant {
        releases.first { $0.repository == repo }?.variant ?? .resolution540P
    }

    /// The release `variant`'s download factories read when none is named, ``NFKMLXSkyReelsV2Variant/releaseRepo`` for
    /// Objective-C. Introduced in InferKit 0.4.0.
    @objc(releaseRepoForVariant:)
    public static func releaseRepo(for variant: NFKMLXSkyReelsV2Variant) -> String { variant.releaseRepo }

    /// The resolution the generator's defaults follow: a clip's size and frames where a request names none, and
    /// ``baseFrames``.
    @objc public let variant: NFKMLXSkyReelsV2Variant

    /// The Wan release machinery that holds the stages.
    let base: NFKMLXWanVideoGenerator

    /// The denoising steps, 50 by the reference's default.
    @objc public var steps: Int = 50
    /// The classifier-free guidance scale of text-to-video and video extension, 6 by the reference's default.
    @objc public var guidance: Float = 6
    /// The classifier-free guidance scale of image-to-video, 5 by the reference's default.
    @objc public var imageGuidance: Float = 5
    /// The flow shift of text-to-video and video extension, 8 as SkyReels recommends. The release's scheduler states
    /// 1, which its pipelines replace.
    @objc public var flowShift: Float = 8
    /// The flow shift of image-to-video, 5 as SkyReels recommends.
    @objc public var imageFlowShift: Float = 5
    /// The iterations each causal block trails the one before it (`ar_step`); 0 steps every frame together.
    @objc public var arStep: Int = 0
    /// The latent frames of a causal block (`causal_block_size`), 1 by default. Above 1 the self-attention is
    /// block-causal.
    @objc public var causalBlockSize: Int = 1
    /// The frames one window holds (`base_num_frames`), the ``variant``'s ``NFKMLXSkyReelsV2Variant/frameCount`` by
    /// default: 97 at 540P, 121 at 720P.
    @objc public var baseFrames: Int
    /// The frames each later window reads back from the one before (`overlap_history`); 0 runs a clip in one
    /// window. A clip longer than ``baseFrames`` needs one, and video extension always reads one.
    @objc public var overlapHistory: Int = 0
    /// The timestep a clean prefix reads under a matching blend of noise (`addnoise_condition`), 0 for none.
    /// SkyReels suggests 20 for long clips.
    @objc public var addNoiseCondition: Int = 0
    /// The frame rate the 1.3B transformer reads (`fps`), 24 by default: 16 reads one class, every other rate the
    /// other.
    @objc public var framesPerSecond: Int = 24

    /// Whether the transformer reads the clip's frame rate (the 1.3B releases).
    @objc public let readsFrameRate: Bool

    /// The bits the transformer's block weights are packed to, or 0.
    @objc public var quantizationBits: Int { base.quantizationBits }
    /// How many transformer blocks are read from the release on every pass.
    @objc public var streamedLayerCount: Int { base.streamedLayerCount }
    /// Whether the text encoder and the transformer stay loaded together between clips.
    @objc public var holdsStagesResident: Bool { base.holdsStagesResident }
    /// Whether umT5 is released once a clip's prompts are encoded (``NFKMLXWanVideoGenerator/releasesTextEncoderAfterEncoding``).
    @objc public var releasesTextEncoderAfterEncoding: Bool {
        get { base.releasesTextEncoderAfterEncoding }
        set { base.releasesTextEncoderAfterEncoding = newValue }
    }

    init(base: NFKMLXWanVideoGenerator, readsFrameRate: Bool, variant: NFKMLXSkyReelsV2Variant) {
        self.base = base
        self.readsFrameRate = readsFrameRate
        self.variant = variant
        self.baseFrames = variant.frameCount
        super.init()
    }

    // MARK: Factories

    /// Assembles the model from a downloaded 540P release directory, holding it as ``NFKMLXResidency/automatic``
    /// decides. ``generator(directoryURL:variant:residency:)`` reads a 720P release.
    @objc(generatorWithDirectoryURL:error:)
    public static func generator(directoryURL: URL) throws -> NFKMLXSkyReelsV2Generator {
        try generator(directoryURL: directoryURL, residency: .automatic)
    }

    /// Assembles the model from a downloaded 540P release directory, holding it as `residency` says.
    ///
    /// @discussion The releases store umT5-XXL (22.7 GB) and the transformer at float32: 5.7 GB for 1.3B, 57 GB for
    /// 14B. umT5 runs at float32 where the plan affords it and at bfloat16 otherwise; the transformer and the
    /// autoencoder load as stored. ``generator(directoryURL:residency:precision:quantizationBits:)`` converts or packs
    /// a 14B transformer. The release has no routed experts, so ``NFKMLXResidency/paged`` holds it as
    /// ``NFKMLXResidency/staged`` does.
    @objc(generatorWithDirectoryURL:residency:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV2Generator {
        try generator(directoryURL: directoryURL, variant: .resolution540P, residency: residency)
    }

    /// ``generator(directoryURL:residency:)`` for a release at `variant`'s resolution, whose defaults the generator
    /// takes. Introduced in InferKit 0.4.0.
    @objc(generatorWithDirectoryURL:variant:residency:error:)
    public static func generator(directoryURL: URL, variant: NFKMLXSkyReelsV2Variant,
                                 residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV2Generator {
        try generator(directoryURL: directoryURL, residency: residency, transformerType: nil, variant: variant)
    }

    /// Assembles the model holding it as `residency` says, the transformer's weights at `precision` and its block
    /// weights packed to `quantizationBits` (2 to 8; 0 packs nothing) as each block loads. Where an unpacked
    /// transformer and the autoencoder do not fit, the plan holds the first blocks that fit and reads the others from
    /// the release on every pass (``streamedLayerCount``).
    @objc(generatorWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                                 quantizationBits: Int) throws -> NFKMLXSkyReelsV2Generator {
        try generator(directoryURL: directoryURL, variant: .resolution540P, residency: residency, precision: precision,
                      quantizationBits: quantizationBits)
    }

    /// ``generator(directoryURL:residency:precision:quantizationBits:)`` for a release at `variant`'s resolution.
    /// Introduced in InferKit 0.4.0.
    @objc(generatorWithDirectoryURL:variant:residency:precision:quantizationBits:error:)
    public static func generator(directoryURL: URL, variant: NFKMLXSkyReelsV2Variant, residency: NFKMLXResidency,
                                 precision: NFKMLXWeightPrecision, quantizationBits: Int) throws -> NFKMLXSkyReelsV2Generator {
        try generator(directoryURL: directoryURL, residency: residency, transformerType: nil, variant: variant,
                      precision: precision, bits: quantizationBits == 0 ? nil : quantizationBits)
    }

    /// The factories' common path, as ``NFKMLXWanVideoGenerator``'s reads a release.
    static func generator(directoryURL: URL, residency: NFKMLXResidency, transformerType: DType?,
                          variant: NFKMLXSkyReelsV2Variant = .resolution540P, precision: NFKMLXWeightPrecision = .checkpoint, bits: Int? = nil, budget: Int? = nil,
                          groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize,
                          streamedBlocks: Set<Int>? = nil) throws -> NFKMLXSkyReelsV2Generator {
        let json = try NFKMLXWanRelease.json(directoryURL.appendingPathComponent("transformer/config.json"))
        guard NFKMLXWanRelease.isSkyReels(json) else {
            throw NFKMLXError.unsupportedConfiguration("the release's transformer is not SkyReelsV2Transformer3DModel")
        }
        let base = try NFKMLXWanVideoGenerator.generator(
            directoryURL: directoryURL, residency: residency, transformerType: transformerType, precision: precision,
            bits: bits, budget: budget, groupSize: groupSize, streamedBlocks: streamedBlocks)
        return NFKMLXSkyReelsV2Generator(base: base, readsFrameRate: (json["inject_sample_info"] as? Bool) ?? false,
                                         variant: variant)
    }

    /// Downloads a release (``releaseRepo`` when `repo` is nil, ``largeReleaseRepo``, or
    /// ``highResolutionReleaseRepo``) and assembles the model, holding it as `residency` says. The generator takes the
    /// resolution of the release `repo` names, 540P for any other. A file already in the cache is not fetched again.
    /// The call blocks on the network; run it off the main and render threads.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                                 residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV2Generator {
        try generator(variant: variant(forRepo: repo), repo: repo, revision: revision,
                      cacheDirectoryURL: cacheDirectoryURL, residency: residency)
    }

    /// Downloads a release at `variant`'s resolution (its ``NFKMLXSkyReelsV2Variant/releaseRepo`` when `repo` is nil)
    /// and assembles the model with that resolution's defaults, holding it as `residency` says. A file already in the
    /// cache is not fetched again. The call blocks on the network; run it off the main and render threads. Introduced
    /// in InferKit 0.4.0.
    @objc(generatorWithVariant:repo:revision:cacheDirectoryURL:residency:error:)
    public static func generator(variant: NFKMLXSkyReelsV2Variant, repo: String?, revision: String?,
                                 cacheDirectoryURL: URL?, residency: NFKMLXResidency) throws -> NFKMLXSkyReelsV2Generator {
        try NFKMLXBuildHolds.keeping {
            let directory = try NFKMLXReleaseDownload.directory(
                repo: repo ?? variant.releaseRepo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                components: NFKMLXWanVideoGenerator.releaseComponents)
            return try generator(directoryURL: directory, variant: variant, residency: residency)
        }
    }

    /// The asynchronous form of ``generator(repo:revision:cacheDirectoryURL:residency:)``. The handler runs on a
    /// background queue.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                                 completionHandler: @escaping (NFKMLXSkyReelsV2Generator?, Error?) -> Void) {
        generator(variant: variant(forRepo: repo), repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                  residency: residency, completionHandler: completionHandler)
    }

    /// The asynchronous form of ``generator(variant:repo:revision:cacheDirectoryURL:residency:)``. The handler runs on
    /// a background queue. Introduced in InferKit 0.4.0.
    @objc(generatorWithVariant:repo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func generator(variant: NFKMLXSkyReelsV2Variant, repo: String?, revision: String?,
                                 cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                                 completionHandler: @escaping (NFKMLXSkyReelsV2Generator?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try generator(variant: variant, repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                          residency: residency)
        }
    }

    // MARK: Adapters

    /// Merges a LoRA file (finetrainers', diffusers', or the original Wan layout, as
    /// ``NFKMLXWanVideoGenerator/addAdapter(at:scale:)`` reads it) into the transformer at `scale`.
    @objc(addAdapterAtURL:scale:error:)
    public func addAdapter(at url: URL, scale: Float) throws {
        try base.addAdapter(at: url, scale: scale)
    }

    /// Removes every adapter.
    @objc public func removeAdapters() {
        base.removeAdapters()
    }

    /// How many adapters the transformer carries.
    @objc public var adapterCount: Int { base.adapterCount }

    // MARK: Generation

    /// The clip's frame count and sides as the pipeline reads them: whole latent frames of 16-pixel tiles.
    func clipSize(frames: Int, width: Int, height: Int) throws -> (frames: Int, width: Int, height: Int) {
        guard frames >= 1, width >= 16, height >= 16 else {
            throw NFKMLXError.unsupportedConfiguration("a clip is at least one frame of 16 × 16 pixels")
        }
        return ((frames - 1) / 4 * 4 + 1, width / 16 * 16, height / 16 * 16)
    }

    /// The run's settings for a clip of `frames`, under `guidance` and `shift`.
    func run(frames: Int, guidance: Float, shift: Float, overlapRequired: Bool = false) throws -> NFKSkyReelsRun {
        guard causalBlockSize >= 1, arStep >= 0, baseFrames >= 1 else {
            throw NFKMLXError.unsupportedConfiguration("the causal block, the autoregressive step, and the window are positive")
        }
        if (frames > baseFrames || overlapRequired), overlapHistory <= 0 {
            throw NFKMLXError.unsupportedConfiguration(overlapRequired
                ? "a video extension reads an overlap history" : "a clip longer than the base window needs an overlap history")
        }
        let latent = { (pixels: Int) in (pixels - 1) / 4 + 1 }
        let overlap = overlapHistory > 0 ? latent(overlapHistory) : nil
        if let overlap, overlap >= latent(baseFrames) {
            throw NFKMLXError.unsupportedConfiguration("the overlap history is shorter than the base window")
        }
        return NFKSkyReelsRun(latentFrames: latent(frames), baseLatentFrames: overlap == nil ? nil : latent(baseFrames),
                              overlapLatentFrames: overlap, steps: steps, guidance: guidance, shift: shift,
                              arStep: arStep, causalBlock: causalBlockSize, addNoiseCondition: addNoiseCondition,
                              sampleInfo: framesPerSecond == 16 ? 0 : 1)
    }

    /// The default starting noise: window `iteration`'s, drawn from `seed`.
    static func seededNoise(_ seed: UInt64) -> (Int, [Int]) -> MLXArray {
        { iteration, shape in MLXRandom.normal(shape, key: MLXRandom.split(key: MLXRandom.key(seed), into: iteration + 1)[iteration]) }
    }

    /// The default prefix noise: one draw per window and step from `seed`.
    static func seededPrefixNoise(_ seed: UInt64) -> (Int, Int, [Int]) -> MLXArray {
        { iteration, step, shape in
            let key = MLXRandom.split(key: MLXRandom.key(seed &+ 0x5EED), into: iteration + 1)[iteration]
            return MLXRandom.normal(shape, key: MLXRandom.split(key: key, into: step + 1)[step])
        }
    }

    /// Generates a clip for `prompt`, `[frames, height, width, 3]` in `[0, 1]`. `frames`, `width`, and `height` are
    /// the ``variant``'s where nil. `frames` rounds down to one more than a multiple of 4, and `width` and `height`
    /// down to multiples of 16. The prompt and the negative prompt (empty where none is given) encode from one load
    /// of umT5.
    public func video(forPrompt prompt: String, negativePrompt: String? = nil, frames: Int? = nil, width: Int? = nil,
                      height: Int? = nil, seed: UInt64 = 0) throws -> MLXArray {
        try generate(prompt: prompt, negativePrompt: negativePrompt, source: .text, frames: frames ?? variant.frameCount,
                     width: width ?? variant.width, height: height ?? variant.height, seed: seed).clip
    }

    /// Generates a clip for `prompt` that starts at `image` (and ends at `lastImage`, where given), `[frames, height,
    /// width, 3]` in `[0, 1]`, under ``imageGuidance`` and ``imageFlowShift``.
    ///
    /// @discussion `frames` is the ``variant``'s where nil. The clip size is `width` × `height`, each the ``variant``'s
    /// side where absent (960 × 544 at 540P, 1280 × 720 at 720P); where neither is given, its sides are swapped for a
    /// portrait image, as the official `generate_video_df.py` swaps them. Each image is cropped at its center to the
    /// clip's aspect ratio (the script's `resizecrop`), resized to the clip by PIL's 8-bit Lanczos filter, and encoded
    /// alone; its latent is the first latent frame's clean prefix. A last image's latent joins the window's end at
    /// timestep 0 and leaves the result. A clip with a last image runs as one window: diffusers' long-clip path counts
    /// the window's prefix where it appends the one end frame.
    public func video(forPrompt prompt: String, image: CGImage, lastImage: CGImage? = nil, negativePrompt: String? = nil,
                      frames: Int? = nil, width: Int? = nil, height: Int? = nil, seed: UInt64 = 0) throws -> MLXArray {
        let size = Self.imageClipSize(imageWidth: image.width, imageHeight: image.height, width: width, height: height,
                                      variant: variant)
        let first = try Self.croppedToAspect(image, width: size.width, height: size.height)
        let last = try lastImage.map { try Self.croppedToAspect($0, width: size.width, height: size.height) }
        return try generate(prompt: prompt, negativePrompt: negativePrompt, source: .image(first, last: last),
                            frames: frames ?? variant.frameCount, width: size.width, height: size.height, seed: seed).clip
    }

    /// The clip size an image-to-video request takes: `width` × `height`, each `variant`'s side where absent, and
    /// where neither is given the two swapped for an image taller than it is wide.
    static func imageClipSize(imageWidth: Int, imageHeight: Int, width: Int?, height: Int?,
                              variant: NFKMLXSkyReelsV2Variant) -> (width: Int, height: Int) {
        let size = (width: width ?? variant.width, height: height ?? variant.height)
        guard width == nil, height == nil, imageHeight > imageWidth else { return size }
        return (size.height, size.width)
    }

    /// `image` cropped at its center to the aspect ratio of `width` × `height`, as SkyReels V2's `resizecrop` crops
    /// it: the side that is too long cut to `int(other · ratio)`, the box's edges rounded as Pillow rounds them.
    static func croppedToAspect(_ image: CGImage, width: Int, height: Int) throws -> CGImage {
        let (w, h) = (image.width, image.height)
        guard width > 0, height > 0, w != width || h != height else { return image }
        let (cropWidth, cropHeight) = Double(h) / Double(w) > Double(height) / Double(width)
            ? (w, Int(Double(w) * Double(height) / Double(width)))
            : (Int(Double(h) * Double(width) / Double(height)), h)
        let left = (Double(w - cropWidth) / 2).rounded(.toNearestOrEven)
        let top = (Double(h - cropHeight) / 2).rounded(.toNearestOrEven)
        let right = (Double(w + cropWidth) / 2).rounded(.toNearestOrEven)
        let bottom = (Double(h + cropHeight) / 2).rounded(.toNearestOrEven)
        guard right > left, bottom > top,
              let cropped = image.cropping(to: CGRect(x: left, y: top, width: right - left, height: bottom - top)) else {
            throw NFKMLXError.unsupportedConfiguration("a \(w) × \(h) image cannot be cropped to \(width) × \(height)'s shape")
        }
        return cropped
    }

    /// Continues `video` (`[T, H, W, 3]` frames in `[0, 1]`, any size) for `prompt`, returning the video resized to the
    /// clip followed by the generated frames, `[T + frames′, height, width, 3]` in `[0, 1]`. `width` and `height` are
    /// the ``variant``'s where nil.
    ///
    /// @discussion The video's last ``overlapHistory`` frames encode as the first window's clean prefix, cut to a
    /// whole number of causal blocks; `frames` counts the generated part with that overlap, as the reference's
    /// `num_frames` does, and the generated part decodes with it, so the overlap shows twice.
    public func video(forPrompt prompt: String, extending video: MLXArray, negativePrompt: String? = nil,
                      frames: Int = 120, width: Int? = nil, height: Int? = nil, seed: UInt64 = 0) throws -> MLXArray {
        try generate(prompt: prompt, negativePrompt: negativePrompt, source: .video(video), frames: frames,
                     width: width ?? variant.width, height: height ?? variant.height, seed: seed).clip
    }

    /// A clip's source before encoding.
    enum Source {
        case text
        case image(CGImage, last: CGImage?)
        /// Frames `[T, H, W, 3]` in `[0, 1]`.
        case video(MLXArray)

        var isImage: Bool {
            if case .image = self { return true }
            return false
        }

        var isVideo: Bool {
            if case .video = self { return true }
            return false
        }
    }

    /// A clip and its final latent, from `noise` and `prefixNoise` in place of the seeded draws where given.
    func generate(prompt: String, negativePrompt: String?, source: Source, frames: Int, width: Int, height: Int,
                  seed: UInt64, noise: ((Int, [Int]) -> MLXArray)? = nil,
                  prefixNoise: ((Int, Int, [Int]) -> MLXArray)? = nil,
                  observer: ((Int, Int, MLXArray) -> Void)? = nil) throws -> (clip: MLXArray, latent: MLXArray) {
        try NFKMLXRunLimits.verify(steps: steps)
        let size = try clipSize(frames: frames, width: width, height: height)
        let settings = try run(frames: size.frames, guidance: source.isImage ? imageGuidance : guidance,
                               shift: source.isImage ? imageFlowShift : flowShift, overlapRequired: source.isVideo)
        var pictures = [MLXArray]()
        var original: MLXArray?
        switch source {
        case .text: break
        case let .image(first, last):
            pictures = try ([first] + (last.map { [$0] } ?? [])).map {
                try NFKMLXWanVideoGenerator.preparedImage($0, width: size.width, height: size.height)
            }
        case let .video(clip):
            original = try Self.resized(clip, width: size.width, height: size.height)
        }
        let guides = settings.guidance > 1
        let prompts = [prompt] + (guides ? [negativePrompt ?? ""] : [])
        return try base.withEncodedPrompts(prompts) { features, pipeline, transformer in
            let start: NFKSkyReelsSource
            switch source {
            case .text: start = .text
            case .image:
                start = .image(first: pipeline.firstFrameLatent(pictures[0]),
                               last: pictures.count > 1 ? pipeline.firstFrameLatent(pictures[1]) : nil)
            case .video:
                let tail = original![max(original!.dim(0) - overlapHistory, 0)...]
                start = .video(tail: pipeline.standardizedLatent(tail))
            }
            var sampler = NFKSkyReelsSampler(transformer: transformer, text: features[0],
                                             negative: guides ? features[1] : nil, run: settings,
                                             noise: noise ?? Self.seededNoise(seed),
                                             prefixNoise: prefixNoise ?? Self.seededPrefixNoise(seed))
            sampler.observer = observer
            let latent = try sampler.sample(start, height: size.height / 8, width: size.width / 8)
            var clip = pipeline.decode(latent)[0]
            if let original {
                clip = concatenated([original.asType(clip.dtype), clip], axis: 0)
            }
            let result = MLX.clip(clip / 2 + 0.5, min: 0, max: 1)
            eval(result)
            return (result, latent)
        }
    }

    /// Frames `[T, H, W, 3]` in `[0, 1]` resized to `width` × `height` by PIL's 8-bit Lanczos filter, in −1…1, as the
    /// reference's video processor reads a list of pictures.
    static func resized(_ clip: MLXArray, width: Int, height: Int) throws -> MLXArray {
        stacked(try (0 ..< clip.dim(0)).map { index in
            let image = try NFKMLXImageBridge.cgImage(from: clip[index], options: NFKMLXImageOptions())
            return try NFKMLXWanVideoGenerator.preparedImage(image, width: width, height: height)
        })
    }

    // MARK: Objective-C

    /// ``video(forPrompt:negativePrompt:frames:width:height:seed:)`` as `CGImage`s. Objective-C reads each element as
    /// `(__bridge CGImageRef)`.
    @objc(framesForPrompt:negativePrompt:frames:width:height:seed:error:)
    public func frames(forPrompt prompt: String, negativePrompt: String?, frames: Int, width: Int, height: Int,
                       seed: UInt64) throws -> [Any] {
        try Self.images(video(forPrompt: prompt, negativePrompt: negativePrompt, frames: frames, width: width,
                              height: height, seed: seed))
    }

    /// ``video(forPrompt:image:lastImage:negativePrompt:frames:width:height:seed:)`` as `CGImage`s.
    @objc(framesForPrompt:image:lastImage:negativePrompt:frames:width:height:seed:error:)
    public func frames(forPrompt prompt: String, image: CGImage, lastImage: CGImage?, negativePrompt: String?,
                       frames: Int, width: Int, height: Int, seed: UInt64) throws -> [Any] {
        try Self.images(video(forPrompt: prompt, image: image, lastImage: lastImage, negativePrompt: negativePrompt,
                              frames: frames, width: width, height: height, seed: seed))
    }

    /// ``video(forPrompt:extending:negativePrompt:frames:width:height:seed:)`` over the frames of `sourceFrames`
    /// (each a `CGImage`, `CVPixelBuffer`, or texture), as `CGImage`s.
    @objc(framesForPrompt:extendingFrames:negativePrompt:frames:width:height:seed:error:)
    public func frames(forPrompt prompt: String, extendingFrames sourceFrames: [Any], negativePrompt: String?,
                       frames: Int, width: Int, height: Int, seed: UInt64) throws -> [Any] {
        let clip = try Self.clip(sourceFrames)
        return try Self.images(video(forPrompt: prompt, extending: clip, negativePrompt: negativePrompt, frames: frames,
                                     width: width, height: height, seed: seed))
    }

    /// Pictures of one size as frames `[T, H, W, 3]` in `[0, 1]`.
    static func clip(_ pictures: [Any]) throws -> MLXArray {
        guard !pictures.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration("a video extension reads at least one frame")
        }
        let frames = try pictures.map { value -> MLXArray in
            let image = try NFKMLXGenerationBackend.cgImage(fromInput: value)
            let (rgb, width, height) = try NFKMLXImageBridge.rgbBytes(from: image, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
            return MLXArray(rgb.map { Float($0) / 255 }).reshaped([height, width, 3])
        }
        guard Set(frames.map(\.shape)).count == 1 else {
            throw NFKMLXError.unsupportedConfiguration("a video's frames share one size")
        }
        return stacked(frames)
    }

    static func images(_ clip: MLXArray) throws -> [Any] {
        try (0 ..< clip.dim(0)).map { try NFKMLXImageBridge.cgImage(from: clip[$0], options: NFKMLXImageOptions()) }
    }
}
