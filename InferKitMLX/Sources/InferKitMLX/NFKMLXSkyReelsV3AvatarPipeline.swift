//
//  NFKMLXSkyReelsV3AvatarPipeline.swift
//  InferKitMLX
//
//  The SkyReels V3 talking-avatar sampler (`TalkingAvatarPipeline`): the transformer, the Wan 2.1 autoencoder, and the
//  CLIP vision tower that one clip reads, with the clip's conditions, the Euler steps over the shifted schedule, the
//  motion frames held to the noise level of each step, and the color match to the reference picture.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

/// The stage a talking-avatar clip reads: the transformer, the autoencoder, and the CLIP vision tower.
final class NFKMLXSkyReelsV3AvatarPipeline {
    let net: NFKMLXSkyReelsV3AvatarNet
    let vae: NFKMLXWanVideoVAENet
    let latentsMean: MLXArray
    let latentsStd: MLXArray
    let imageEncoder: NFKMLXWanAnimateImageEncoderNet

    init(net: NFKMLXSkyReelsV3AvatarNet, vae: NFKMLXWanVideoVAENet, latentsMean: MLXArray, latentsStd: MLXArray,
         imageEncoder: NFKMLXWanAnimateImageEncoderNet) {
        self.net = net
        self.vae = vae
        self.latentsMean = latentsMean
        self.latentsStd = latentsStd
        self.imageEncoder = imageEncoder
    }

    /// The autoencoder's normalized mean of a clip `[F, H, W, 3]` in −1…1, `[16, F', h, w]` (`WanVAE.encode`).
    func encoded(_ clip: MLXArray) -> MLXArray {
        let latent = vae.encode(clip.expandedDimensions(axis: 0).asType(NFKReferenceRounding.parameterType(of: vae)))[0]
            .asType(.float32)
        let standardized = ((latent - latentsMean) * (1 / latentsStd)).transposed(3, 0, 1, 2)
        eval(standardized)
        return standardized
    }

    /// The clip `[F, H, W, 3]` in −1…1 the latents `[16, F', h, w]` decode to (`WanVAE.decode`, clamped).
    func decoded(_ latents: MLXArray) -> MLXArray {
        let channelsLast = latents.transposed(1, 2, 3, 0).expandedDimensions(axis: 0)
        let unstandardized = channelsLast / (1 / latentsStd.reshaped([1, 1, 1, 1, -1])) + latentsMean.reshaped([1, 1, 1, 1, -1])
        let video = MLX.clip(vae.decode(unstandardized.asType(NFKReferenceRounding.parameterType(of: vae)))[0]
            .asType(.float32), min: -1, max: 1)
        eval(video)
        return video
    }

    /// The condition `[4 + 16, F', h, w]` of a clip of `frames` frames: the mask, 1 over the `leading` condition frames
    /// and the `trailing` pseudo frames, beside the latents of those frames with zeros between them (`y`).
    func condition(leading: MLXArray, trailing: MLXArray?, frames: Int) -> MLXArray {
        let h = leading.dim(1), w = leading.dim(2)
        let trailingCount = trailing?.dim(0) ?? 0
        let gap = MLXArray.zeros([frames - leading.dim(0) - trailingCount, h, w, 3])
        let latents = encoded(concatenated([leading, gap] + (trailing.map { [$0] } ?? []), axis: 0))
        let latentFrames = latents.dim(1), lh = latents.dim(2), lw = latents.dim(3)
        var marked = [Float](repeating: 0, count: frames)
        for index in 0 ..< leading.dim(0) { marked[index] = 1 }
        for index in (frames - trailingCount) ..< frames { marked[index] = 1 }
        // The first frame stands for four mask rows, each later frame for one, grouped four to a latent frame.
        let expanded = Array(repeating: marked[0], count: 4) + marked[1...]
        let mask = MLXArray(expanded).reshaped([latentFrames, 4]).transposed(1, 0).reshaped([4, latentFrames, 1, 1])
        return concatenated([broadcast(mask, to: [4, latentFrames, lh, lw]), latents], axis: 0)
    }

    /// The shifted schedule (`timestep_transform` over `linspace(1000, 1, steps)` and a final 0), in float32.
    static func timesteps(steps: Int, shift: Float) -> [Float] {
        // NumPy's linspace forms the ramp in float64, its last entry the stop itself, then casts it to float32.
        let step = (1.0 - 1000.0) / Double(max(steps - 1, 1))
        let ramp = (0 ..< steps).map { index -> Float in
            steps > 1 && index == steps - 1 ? 1 : Float(1000.0 + Double(index) * step)
        } + [0]
        return ramp.map { t in
            let fraction = t / 1000
            return shift * fraction / (1 + (shift - 1) * fraction) * 1000
        }
    }

    /// The text features a pass reads and whether it hears the audio.
    struct Pass {
        let text: MLXArray
        let hearsAudio: Bool
    }

    /// Denoises `latent` `[16, F', h, w]` over `timesteps` beside `condition` and the CLIP `features`, `audio` the
    /// clip's windows: each step's velocity from the conditioned pass, guided where `textGuidance` or `audioGuidance`
    /// is above 1 (`noise_pred_uncond + s_t · (c − u_t) + s_a · (u_t − u)`), stepped by Euler. Where `motion` is given,
    /// its latent frames replace the latent's first ones at each step's noise level, drawn by `motionNoise(step)`.
    func denoise(_ start: MLXArray, condition: MLXArray, features: MLXArray, audio: MLXArray, text: MLXArray,
                 negative: MLXArray, timesteps: [Float], textGuidance: Float, audioGuidance: Float,
                 motion: MLXArray?, motionNoise: (Int) -> MLXArray, observer: ((String, MLXArray) -> Void)?) throws -> MLXArray {
        let type = NFKReferenceRounding.parameterType(of: net)
        let silence = MLXArray.zeros(audio.shape)
        let inputs = NFKMLXSkyReelsV3AvatarInputs(condition: condition, imageFeatures: features, audio: audio)
        func predicted(_ latent: MLXArray, t: Float, text: MLXArray, hearsAudio: Bool) -> MLXArray {
            var passInputs = inputs
            if !hearsAudio { passInputs.audio = silence }
            return net(latent.asType(type), text: text, t: Double(t), inputs: passInputs).asType(.float32)
        }
        func injected(_ latent: MLXArray, at t: Float, draw: Int) -> MLXArray {
            guard let motion else { return latent }
            let level = t / 1000
            let noisy = (1 - level) * motion + level * motionNoise(draw)
            return concatenated([noisy, latent[0..., motion.dim(1)...]], axis: 1)
        }
        var latent = injected(start, at: timesteps[0], draw: 0)
        for index in 0 ..< timesteps.count - 1 {
            let t = timesteps[index]
            let conditioned = predicted(latent, t: t, text: text, hearsAudio: true)
            var velocity = conditioned
            if textGuidance > 1 && audioGuidance > 1 {
                let withoutText = predicted(latent, t: t, text: negative, hearsAudio: true)
                let without = predicted(latent, t: t, text: negative, hearsAudio: false)
                velocity = without + textGuidance * (conditioned - withoutText) + audioGuidance * (withoutText - without)
            } else if textGuidance > 1 {
                let withoutText = predicted(latent, t: t, text: negative, hearsAudio: true)
                velocity = withoutText + textGuidance * (conditioned - withoutText)
            } else if audioGuidance > 1 {
                let withoutAudio = predicted(latent, t: t, text: text, hearsAudio: false)
                velocity = withoutAudio + audioGuidance * (conditioned - withoutAudio)
            }
            observer?("step\(index)", velocity)
            let dt = (t - timesteps[index + 1]) / 1000
            latent = injected(latent - velocity * dt, at: timesteps[index + 1], draw: index + 1)
            eval(latent)
            try NFKMLXRunScope.finished(index + 1, of: timesteps.count - 1)
        }
        try net.verifyStream()
        return latent
    }

    // MARK: Long clips

    /// The reference clip's frames a long clip's pseudo frames follow (`generate_idx`): the first frame and every
    /// `interval` frames after the clip's last one up to the track's end, spread over the reference clip's frames and
    /// rounded half to even, the first dropped.
    static func keyframes(audioFrames: Int, framesPerClip: Int, interval: Int) -> [Int] {
        var marks = [0]
        if audioFrames <= framesPerClip {
            marks.append(audioFrames - 1)
        } else {
            var current = framesPerClip - 1
            while current < audioFrames - 1 {
                marks.append(current)
                current += interval
            }
            if marks.last != audioFrames - 1 {
                marks.append(audioFrames - 1)
            }
        }
        // `generate_idx` is an int16 array before it is spread.
        let stored = marks.map { Int(Int16(truncatingIfNeeded: $0)) }
        let low = stored.first!, high = stored.last!
        guard high > low else { return Array(stored.dropFirst()) }
        return stored.dropFirst().map { mark in
            let spread = Double(mark - low) * Double(framesPerClip - 1) / Double(high - low)
            return min(max(Int(spread.rounded(.toNearestOrEven)), 0), framesPerClip - 1)
        }
    }

    // MARK: Color

    /// `rgb` `[..., 3]` in 0…1 in CIE L*a*b* under D65, as kornia's `rgb_to_lab` forms it.
    static func lab(_ rgb: MLXArray) -> MLXArray {
        let linear = MLX.where(rgb .> 0.04045, MLX.pow((rgb + 0.055) / 1.055, 2.4), rgb / 12.92)
        let r = linear[.ellipsis, 0], g = linear[.ellipsis, 1], b = linear[.ellipsis, 2]
        let x = (0.412453 * r + 0.357580 * g + 0.180423 * b) / 0.95047
        let y = 0.212671 * r + 0.715160 * g + 0.072169 * b
        let z = (0.019334 * r + 0.119193 * g + 0.950227 * b) / 1.08883
        func f(_ v: MLXArray) -> MLXArray {
            MLX.where(v .> 0.008856, MLX.pow(MLX.maximum(v, 0.008856), 1 / Float(3)), 7.787 * v + 4 / Float(29))
        }
        let fx = f(x), fy = f(y), fz = f(z)
        return stacked([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], axis: -1)
    }

    /// `lab` `[..., 3]` back to sRGB in 0…1, as kornia's `lab_to_rgb` forms it and clips it.
    static func rgb(_ lab: MLXArray) -> MLXArray {
        let fy = (lab[.ellipsis, 0] + 16) / 116
        let fx = lab[.ellipsis, 1] / 500 + fy
        let fz = MLX.maximum(fy - lab[.ellipsis, 2] / 200, 0)
        func inverse(_ v: MLXArray) -> MLXArray { MLX.where(v .> 0.2068966, MLX.pow(v, 3), (v - 4 / Float(29)) / 7.787) }
        let x = inverse(fx) * 0.95047, y = inverse(fy), z = inverse(fz) * 1.08883
        let r = 3.2404813432005266 * x + -1.5371515162713185 * y + -0.4985363261688878 * z
        let g = -0.9692549499965682 * x + 1.8759900014898907 * y + 0.0415559265582928 * z
        let b = 0.0556466391351772 * x + -0.2040413383665112 * y + 1.0573110696453443 * z
        let linear = stacked([r, g, b], axis: -1)
        let encoded = MLX.where(linear .> 0.0031308, 1.055 * MLX.pow(MLX.maximum(linear, 0.0031308), 1 / Float(2.4)) - 0.055,
                                12.92 * linear)
        return MLX.clip(encoded, min: 0, max: 1)
    }

    /// `frames` `[F, H, W, 3]` in −1…1 with each frame's L*a*b* channels moved to the mean and deviation of `reference`'s
    /// (`match_and_blend_colors` at strength 1).
    static func colorMatched(_ frames: MLXArray, to reference: MLXArray) -> MLXArray {
        let source = lab((frames + 1) * 0.5), target = lab((reference + 1) * 0.5)
        let sourceMean = source.mean(axes: [1, 2], keepDims: true)
        let sourceStd = MLX.maximum(sqrt(((source - sourceMean) * (source - sourceMean)).mean(axes: [1, 2], keepDims: true)), 1e-6)
        let targetMean = target.mean(axes: [0, 1], keepDims: true)
        let targetStd = sqrt(((target - targetMean) * (target - targetMean)).mean(axes: [0, 1], keepDims: true))
        let corrected = (source - sourceMean) * (targetStd / sourceStd) + targetMean
        let matched = rgb(corrected) * 2 - 1
        eval(matched)
        return matched
    }

    /// Frames in −1…1 as bytes over 255 (`process_video_samples`: `(x + 1) · 127.5` clamped and truncated to 8 bits).
    static func quantized(_ frames: MLXArray) -> MLXArray {
        MLX.floor(MLX.clip((frames + 1) * 127.5, min: 0, max: 255)) / 255
    }
}
