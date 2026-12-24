//
//  NFKMLXSkyReelsV3ReferenceGenerator.swift
//  InferKitMLX
//
//  SkyReels V3 reference-to-video (Skywork/SkyReels-V3-R2V-14B, Skywork Community License): a Wan 2.1 14B
//  transformer that films a clip of the subjects in up to four reference images, each image read as a latent frame
//  after the clip's own.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// SkyReels V3 reference-to-video, assembled from a diffusers release directory.
///
/// @discussion The release is the diffusers Wan layout (`text_encoder/` umT5-XXL, `tokenizer/`, `transformer/` a
/// Wan 2.1 14B text-to-video transformer under the class name `SkyReelsC1WanI2v3DModel`, `vae/` the Wan 2.1
/// autoencoder), held as NFKMLXWanVideoGenerator holds a single-transformer Wan release: the same residencies,
/// precision ladder, block packing, streamed blocks, adapters, and umT5 release.
///
/// The sampler is SkyReels-V3's `ReferenceToVideoPipeline`: each reference image is letterboxed onto white at the
/// clip's size, encoded as one latent frame (a sample of the autoencoder's posterior), and the four reference frames
/// (the images, then zeros) follow the clip's latent frames into the transformer, whose prediction for the clip's
/// frames steps UniPC at a flow shift of 5. The release is distilled: 8 steps without guidance by default. With
/// guidance above 1, a pass without the prompt and one without the prompt or the references join the guided one,
/// `u₀ + imageGuidance · (u₁ − u₀) + guidance · (c − u₁)`. The clip's size is the closest of SkyReels' sizes for
/// resolution to the first image's shape, and its length `24 · seconds + 1` frames.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSkyReelsV3ReferenceGenerator)
public final class NFKMLXSkyReelsV3ReferenceGenerator: NSObject {

    /// The registry name.
    @objc public static let modelName = "skyreels-v3-r2v-14b"
    /// The repository the download factories read.
    @objc public static let releaseRepo = "Skywork/SkyReels-V3-R2V-14B"
    /// The reference images a clip reads at most (`MAX_ALLOWED_REF_IMG_LENGTH`).
    @objc public static let maximumReferences = 4

    let base: NFKMLXWanVideoGenerator

    /// The denoising steps, 8 as the release runs.
    @objc public var steps = 8
    /// The text guidance scale; 1, the release's, runs one pass a step.
    @objc public var guidance: Float = 1
    /// The reference guidance scale, read where guidance is above 1; 1 by the release.
    @objc public var imageGuidance: Float = 1
    /// The schedule's flow shift, 5 as the pipeline sets it.
    @objc public var flowShift: Float = 5
    /// The size table a clip's size is chosen from: `480P`, `540P`, or `720P` (the default).
    @objc public var resolution = "720P"
    /// The frame rate the clip is written at, 24.
    @objc public var framesPerSecond: Double = 24

    /// Whether the text encoder and the transformer stay loaded together between clips.
    @objc public var holdsStagesResident: Bool { base.holdsStagesResident }
    /// The bits the transformer's block weights are packed to, or 0.
    @objc public var quantizationBits: Int { base.quantizationBits }
    /// The transformer blocks a streamed load reads from the release on every pass.
    @objc public var streamedLayerCount: Int { base.streamedLayerCount }

    init(base: NFKMLXWanVideoGenerator) {
        self.base = base
        super.init()
    }

    // MARK: Sizes

    /// SkyReels-V3's sizes (`ASPECT_RATIO_CONFIG`): for each resolution, (height ÷ width, height, width) in its order.
    static let sizes: [String: [(ratio: String, height: Int, width: Int)]] = [
        "480P": [("0.38", 392, 1046), ("0.43", 420, 980), ("0.48", 444, 925), ("0.50", 452, 904), ("0.53", 466, 880), ("0.54", 470, 870), ("0.56", 480, 854), ("0.62", 506, 810), ("0.67", 522, 784), ("0.75", 554, 738), ("1.00", 640, 640), ("1.33", 740, 555), ("1.50", 784, 522), ("1.78", 854, 480), ("1.89", 880, 466), ("2.00", 906, 454), ("2.08", 924, 444)],
        "540P": [("0.34", 416, 1216), ("0.38", 464, 1216), ("0.40", 464, 1152), ("0.43", 496, 1152), ("0.48", 496, 1024), ("0.50", 512, 1024), ("0.53", 512, 960), ("0.57", 544, 960), ("0.60", 544, 912), ("0.63", 576, 912), ("0.67", 576, 864), ("0.72", 624, 864), ("0.75", 624, 832), ("0.79", 656, 832), ("0.84", 656, 784), ("0.92", 720, 784), ("1.00", 720, 720), ("1.09", 784, 720), ("1.26", 784, 624), ("1.33", 832, 624), ("1.40", 832, 592), ("1.49", 880, 592), ("1.62", 880, 544), ("1.78", 960, 544), ("1.88", 960, 512), ("2.00", 1024, 512), ("2.13", 1024, 480)],
        "720P": [("0.38", 588, 1568), ("0.43", 628, 1466), ("0.48", 666, 1388), ("0.50", 678, 1356), ("0.53", 698, 1318), ("0.54", 706, 1306), ("0.56", 720, 1280), ("0.62", 758, 1212), ("0.67", 784, 1176), ("0.75", 832, 1110), ("1.00", 960, 960), ("1.33", 1108, 832), ("1.50", 1176, 784), ("1.78", 1280, 720), ("1.89", 1320, 698), ("2.00", 1358, 680), ("2.08", 1386, 666)],
    ]

    /// The clip's (height, width) for a first reference of `width` × `height` (`get_height_width_from_image`): the
    /// entry whose ratio is closest to `height / width`, the first of a tie, each side rounded down to a multiple of 16.
    static func size(width: Int, height: Int, resolution: String) throws -> (height: Int, width: Int) {
        try size(width: width, height: height, resolution: resolution, sizes: sizes)
    }

    /// ``size(width:height:resolution:)`` over another size table.
    static func size(width: Int, height: Int, resolution: String,
                     sizes: [String: [(ratio: String, height: Int, width: Int)]]) throws -> (height: Int, width: Int) {
        guard let table = sizes[resolution] else {
            throw NFKMLXError.unsupportedConfiguration("SkyReels V3 sizes clips at 480P, 540P, or 720P, not \(resolution)")
        }
        let aspect = Double(height) / Double(width)
        var best = table[0]
        for entry in table where abs(Double(entry.ratio)! - aspect) < abs(Double(best.ratio)! - aspect) {
            best = entry
        }
        return (best.height / 16 * 16, best.width / 16 * 16)
    }

    /// `image` letterboxed onto white at `width` × `height` (`resize_ref_images`): resized by PIL's Lanczos filter to
    /// fit with its aspect kept, then centered, in −1…1 `[height, width, 3]`.
    static func letterboxed(_ image: CGImage, width: Int, height: Int) throws -> MLXArray {
        let (rgb, sourceWidth, sourceHeight) = try NFKMLXImageBridge.rgbBytes(
            from: image, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
        let ratio = Double(sourceWidth) / Double(sourceHeight)
        let (fitWidth, fitHeight) = ratio > Double(width) / Double(height)
            ? (width, Int(Double(width) / ratio)) : (Int(Double(height) * ratio), height)
        let resized = fitWidth == sourceWidth && fitHeight == sourceHeight ? rgb
            : NFKMLXPILResample.resampled(rgb, width: sourceWidth, height: sourceHeight, toWidth: fitWidth,
                                          toHeight: fitHeight, filter: .lanczos)
        var canvas = [UInt8](repeating: 255, count: width * height * 3)
        let left = (width - fitWidth) / 2, top = (height - fitHeight) / 2
        for row in 0 ..< fitHeight {
            let source = row * fitWidth * 3, target = ((row + top) * width + left) * 3
            canvas.replaceSubrange(target ..< target + fitWidth * 3, with: resized[source ..< source + fitWidth * 3])
        }
        return MLXArray(canvas.map { Float($0) / 255 * 2 - 1 }).reshaped([height, width, 3])
    }

    // MARK: Generation

    /// Films the subjects of `references` (1 to 4 images) for `seconds` at the size resolution and the first
    /// image give, `[24 · seconds + 1, height, width, 3]` in `[0, 1]`.
    public func video(forPrompt prompt: String, references: [CGImage], negativePrompt: String? = nil,
                      seconds: Int = 5, seed: UInt64 = 0) throws -> MLXArray {
        guard let first = references.first else {
            throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 reference clip reads at least one image")
        }
        let size = try Self.size(width: first.width, height: first.height, resolution: resolution)
        let pictures = try references.map { try Self.letterboxed($0, width: size.width, height: size.height) }
        return try generate(prompt: prompt, references: pictures, negativePrompt: negativePrompt,
                            frames: 24 * seconds + 1, width: size.width, height: size.height,
                            noise: Self.seededNoise(seed), referenceNoise: Self.seededReferenceNoise(seed),
                            observer: nil).clip
    }

    /// video(forPrompt:references:negativePrompt:seconds:seed:) as one `CGImage` per frame. Objective-C reads each
    /// element as `(__bridge CGImageRef)`.
    @objc(framesForPrompt:references:negativePrompt:seconds:seed:error:)
    public func frames(forPrompt prompt: String, references: [Any], negativePrompt: String?, seconds: Int,
                       seed: UInt64) throws -> [Any] {
        let images = try references.map { try NFKMLXGenerationBackend.cgImage(fromInput: $0) }
        return try NFKMLXSkyReelsV2Generator.images(video(forPrompt: prompt, references: images,
                                                          negativePrompt: negativePrompt, seconds: seconds, seed: seed))
    }

    /// The sampling behind the public calls, from prepared references (`[height, width, 3]` in −1…1) and injected
    /// noise, so a test reads the reference's draws: `noise` the clip's starting latent, `referenceNoise(k)` the
    /// posterior draw of reference `k`.
    func generate(prompt: String, references: [MLXArray], negativePrompt: String?, frames: Int, width: Int,
                  height: Int, noise: ([Int]) -> MLXArray, referenceNoise: (Int, [Int]) -> MLXArray,
                  observer: ((String, MLXArray) -> Void)?) throws -> (clip: MLXArray, latent: MLXArray) {
        try NFKMLXRunLimits.verify(steps: steps)
        guard (1 ... Self.maximumReferences).contains(references.count) else {
            throw NFKMLXError.unsupportedConfiguration(
                "a SkyReels V3 reference clip reads 1 to \(Self.maximumReferences) images, not \(references.count)")
        }
        guard frames > 0, (frames - 1) % 4 == 0, width % 16 == 0, height % 16 == 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a SkyReels V3 clip is 4k + 1 frames at sides that are multiples of 16, not \(frames) at \(width) × \(height)")
        }
        let guides = guidance > 1
        let prompts = [prompt] + (guides ? [negativePrompt ?? ""] : [])
        let (latentFrames, h, w) = ((frames - 1) / 4 + 1, height / 8, width / 8)
        let steps = self.steps, guidance = self.guidance, imageGuidance = self.imageGuidance, shift = flowShift
        return try base.withEncodedPrompts(prompts) { features, pipeline, transformer in
            let type = NFKReferenceRounding.parameterType(of: transformer)
            var latent = noise([pipeline.latentChannels, latentFrames, h, w])
            var condition = references.enumerated().map { index, picture in
                pipeline.sampledLatent(picture.expandedDimensions(axis: 0),
                                       noise: referenceNoise(index, [pipeline.latentChannels, 1, h, w]))
            }
            condition += Array(repeating: MLXArray.zeros([pipeline.latentChannels, 1, h, w]),
                               count: Self.maximumReferences - references.count)
            let conditioned = concatenated(condition, axis: 1)
            observer?("condition", conditioned)
            let blank = MLXArray.zeros(like: conditioned)
            var scheduler = NFKMLXUniPCScheduler(NFKMLXUniPCConfiguration(flowShift: shift))
            try scheduler.setTimesteps(steps)
            for (index, timestep) in scheduler.timesteps.enumerated() {
                func predicted(_ text: MLXArray, _ references: MLXArray) -> MLXArray {
                    let input = concatenated([latent, references], axis: 1).asType(type)
                    return transformer(input, text: text.asType(type), t: MLXArray(timestep))[0..., 0 ..< latentFrames]
                }
                var velocity = predicted(features[0], conditioned)
                if guides {
                    let withoutText = predicted(features[1], conditioned)
                    let withoutEither = predicted(features[1], blank)
                    velocity = withoutEither + imageGuidance * (withoutText - withoutEither) + guidance * (velocity - withoutText)
                }
                observer?("step\(index)", velocity)
                latent = scheduler.step(velocity: velocity.asType(.float32), sample: latent, index: index)
                eval(latent)
                try NFKMLXRunScope.finished(index + 1, of: scheduler.timesteps.count)
            }
            try transformer.verifyStream()
            observer?("latent", latent)
            let clip = MLX.clip(pipeline.decode(latent)[0] / 2 + 0.5, min: 0, max: 1)
            eval(clip)
            return (clip, latent)
        }
    }

    /// The default starting noise from `seed`.
    static func seededNoise(_ seed: UInt64) -> ([Int]) -> MLXArray {
        { shape in MLXRandom.normal(shape, key: MLXRandom.key(seed)) }
    }

    /// The default posterior draw of each reference from `seed`.
    static func seededReferenceNoise(_ seed: UInt64) -> (Int, [Int]) -> MLXArray {
        { index, shape in
            MLXRandom.normal(shape, key: MLXRandom.split(key: MLXRandom.key(seed &+ 0x2EF), into: index + 1)[index])
        }
    }
}
