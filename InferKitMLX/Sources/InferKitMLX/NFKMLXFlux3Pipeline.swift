//
//  NFKMLXFlux3Pipeline.swift
//  InferKitMLX
//

import Foundation
import CoreGraphics
import InferKit
import MLX
import MLXNN
import MLXRandom

// FLUX 3 Image Klein from a prompt string to an image. The stages are the transformer
// (`NFKMLXFlux3TransformerNet`), FLUX.2's autoencoder and latent codec (`NFKMLXSDAutoencoder` in its
// `.flux2` preset with `NFKMLXFlux2LatentCodec`; the release stores FLUX.2's architecture at float32),
// the Qwen3-VL text conditioning (`NFKMLXFlux3TextEncoder`), and a static-shift flow schedule. The
// step-distilled release is a flow map, which also takes the timestep each step lands on and samples
// without guidance; the base release samples with classifier-free guidance.

/// FLUX 3's text conditioning: eight hidden states of a Qwen3-VL decoder, concatenated per token.
///
/// @discussion The prompt is right-padded to a multiple of 80 tokens, and the whole padded sequence is
/// encoded under a key-padding mask. The pad positions take rotary position 1, as the reference sets
/// them, and their states reach the transformer. The hidden states read are the reference's
/// `hidden_states[k]` for `k` in 4, 8, …, 32: index 0 is the embeddings, so `k` is the output of layer
/// `k`, and none of them is the final, normalized one.
public final class NFKMLXFlux3TextEncoder {
    public let decoder: NFKMLXLanguageNet
    public let layers: [Int]
    public let padMultiple: Int
    public let maxLength: Int
    public let padId: Int
    /// Whether the decoder's last state takes the final norm. False for a decoder built only up to the deepest
    /// layer read, whose last state the reference reads before any norm.
    var normalizesLastState = true

    public init(decoder: NFKMLXLanguageNet, layers: [Int] = [4, 8, 12, 16, 20, 24, 28, 32],
                padMultiple: Int = 80, maxLength: Int = 8192, padId: Int = 151643) {
        self.decoder = decoder
        self.layers = layers
        self.padMultiple = padMultiple
        self.maxLength = maxLength
        self.padId = padId
    }

    /// The padded length of a prompt of `count` tokens: truncated to ``maxLength``, then rounded up to a
    /// multiple of ``padMultiple`` and capped at ``maxLength``.
    public func paddedLength(forTokenCount count: Int) -> Int {
        let real = min(count, maxLength)
        return min((real + padMultiple - 1) / padMultiple * padMultiple, maxLength)
    }

    /// The conditioning `[1, paddedLength, layers.count · hidden]` for the chat-templated token ids.
    public func encode(tokens: [Int]) -> MLXArray {
        let real = Array(tokens.prefix(maxLength))
        let length = paddedLength(forTokenCount: real.count)
        let ids = real + Array(repeating: padId, count: length - real.count)
        let keep = (0 ..< length).map { $0 < real.count }
        let positions = (0 ..< length).map { $0 < real.count ? $0 : 1 }
        let rope = NFKMLXQwen3VL.mropeCosSin(positionIds: [positions, positions, positions],
                                             headDimensions: decoder.configuration.headDimensions,
                                             theta: decoder.configuration.ropeTheta)
        let embeddings = decoder.embed(MLXArray(ids.map(Int32.init)).reshaped([1, length]))
        let states = decoder.layerStates(fromEmbeddings: embeddings, keyPadding: MLXArray(keep), rope: rope,
                                         normalizesLast: normalizesLastState)
        return concatenated(layers.map { states[$0] }, axis: -1)
    }

    /// Throws the first failed read of a streamed decoder layer. An encoding after a failed read skips every
    /// layer, so a caller holding a streamed encoder checks after each prompt. Nothing is thrown where every
    /// layer is held. Introduced in InferKit 0.4.0.
    public func verifyStream() throws {
        try decoder.verifyStream()
    }
}

/// FLUX 3's denoising loop over packed latent tokens.
public final class NFKMLXFlux3Pipeline {
    public let transformer: NFKMLXFlux3TransformerNet
    public let autoencoder: NFKMLXSDAutoencoder
    public let codec: NFKMLXFlux2LatentCodec
    /// The schedule's shift α, `α·s / (1 + (α − 1)·s)` over a linear ramp. The release states 6.93.
    public var alpha: Float
    /// The scale on the row and column rotary ids. The release states 0.5.
    public var imageRopeScale: Float

    public init(transformer: NFKMLXFlux3TransformerNet, autoencoder: NFKMLXSDAutoencoder,
                codec: NFKMLXFlux2LatentCodec, alpha: Float = 6.93, imageRopeScale: Float = 0.5) {
        self.transformer = transformer
        self.autoencoder = autoencoder
        self.codec = codec
        self.alpha = alpha
        self.imageRopeScale = imageRopeScale
    }

    /// Throws the first failed read of a streamed transformer block since the last check, and clears it. A
    /// denoising loop that met one returns an image that is not the prompt's. Introduced in InferKit 0.4.0.
    public func verifyStream() throws {
        try transformer.verifyStream()
    }

    /// The schedule of `steps` steps: the timesteps on the thousand scale, and the sigmas with a final 0.
    /// The ramp is `linspace(1, 1/steps, steps)`, shifted by `alpha`.
    ///
    /// - Throws: `kNFKError_InferenceUnsupported` for a step count outside 1 to 1000, or a shift that leaves a level
    ///   that is not finite.
    public static func schedule(steps: Int, alpha: Float) throws -> (timesteps: [Float], sigmas: [Float]) {
        try NFKMLXRunLimits.verify(steps: steps)
        var scheduler = NFKMLXFlowMatchScheduler(NFKMLXFlowMatchConfiguration(
            baseShift: alpha, shiftTerminal: nil, useDynamicShifting: false))
        let ramp = (0 ..< steps).map { 1 - (1 - 1 / Float(steps)) * Float($0) / Float(max(steps - 1, 1)) }
        try scheduler.setTimesteps(sigmas: ramp, sequenceLength: 0)
        return (scheduler.timesteps, scheduler.sigmas)
    }

    /// The type the reference runs the latents and the conditioning in: the transformer's.
    var latentType: DType { NFKReferenceRounding.parameterType(of: transformer) }

    /// Generates from a conditioning sequence and returns `[1, H, W, 3]` in `[0, 1]`.
    ///
    /// - Parameters:
    ///   - promptEmbeds: `[1, textTokens, jointAttentionDim]`.
    ///   - negativeEmbeds: the unconditional sequence, for classifier-free guidance on a release that is not a
    ///     flow map; a flow map ignores it.
    ///   - latentHeight: the pixel height divided by 16 (the autoencoder's 8 and the codec's 2×2 patch).
    ///   - latentWidth: the pixel width divided by 16.
    ///   - steps: how many sampler steps to run.
    ///   - guidanceScale: the classifier-free guidance scale on a release that is not a flow map; a flow map
    ///     ignores it.
    ///   - seed: seeds the starting noise when `noise` is nil.
    ///   - references: autoencoder latent means `[1, h, w, 32]` of the reference images, each conditioning the
    ///     generation as its own run of tokens.
    ///   - noise: the starting tokens `[1, latentHeight · latentWidth, 128]`; drawn from `seed` when nil.
    public func generate(promptEmbeds: MLXArray, negativeEmbeds: MLXArray? = nil, latentHeight: Int,
                         latentWidth: Int, steps: Int, guidanceScale: Float = 3.5, seed: UInt64 = 0,
                         references: [MLXArray] = [], noise: MLXArray? = nil) throws -> MLXArray {
        let latents = try denoise(promptEmbeds: promptEmbeds, negativeEmbeds: negativeEmbeds, latentHeight: latentHeight,
                                  latentWidth: latentWidth, steps: steps, guidanceScale: guidanceScale, seed: seed,
                                  references: references, noise: noise)
        return decode(latents: latents, latentHeight: latentHeight, latentWidth: latentWidth)
    }

    /// ``generate(promptEmbeds:negativeEmbeds:latentHeight:latentWidth:steps:guidanceScale:seed:references:noise:)``
    /// up to the denoised tokens, before the decode.
    public func denoise(promptEmbeds: MLXArray, negativeEmbeds: MLXArray? = nil, latentHeight: Int,
                        latentWidth: Int, steps: Int, guidanceScale: Float = 3.5, seed: UInt64 = 0,
                        references: [MLXArray] = [], noise: MLXArray? = nil) throws -> MLXArray {
        let dtype = latentType
        var latents: MLXArray
        if let noise {
            latents = noise.asType(dtype)
        } else {
            MLXRandom.seed(seed)
            latents = MLXRandom.normal([1, latentHeight * latentWidth, transformer.config.inChannels]).asType(dtype)
        }
        let imageIds = NFKMLXFlux3TransformerNet.imageIds(height: latentHeight, width: latentWidth,
                                                          scale: imageRopeScale)
        let conditioning = referenceConditioning(references)
        let (timesteps, sigmas) = try Self.schedule(steps: steps, alpha: alpha)
        let prompt = promptEmbeds.asType(dtype)
        let negative = transformer.config.flowMap ? nil : negativeEmbeds?.asType(dtype)

        for step in 0 ..< steps {
            let timestep = Self.fraction(timesteps[step], dtype: dtype)
            let target = transformer.config.flowMap
                ? Self.fraction(step + 1 < steps ? timesteps[step + 1] : 0, dtype: dtype) : nil
            func predict(_ embeds: MLXArray) -> MLXArray {
                transformer(latents, encoderHidden: embeds, timestep: timestep, imageIds: imageIds,
                            textIds: NFKMLXFlux3TransformerNet.textIds(length: embeds.dim(1)),
                            conditionHidden: conditioning?.tokens.asType(dtype), conditionIds: conditioning?.ids,
                            targetTimestep: target)
            }
            var velocity = predict(prompt)
            if let negative {
                velocity = NFKReferenceRounding.guided(predict(negative), velocity, scale: guidanceScale)
            }
            latents = NFKReferenceRounding.eulerStep(latents, velocity: velocity, dt: sigmas[step + 1] - sigmas[step])
            eval(latents)
            guard NFKMLXRunScope.continues(after: step + 1, of: steps) else { break }
        }
        return latents
    }

    /// A timestep on the thousand scale as the reference passes it: divided by 1000 in float32, then
    /// rounded to the latents' type.
    static func fraction(_ timestep: Float, dtype: DType) -> MLXArray {
        MLXArray([timestep / 1000]).asType(dtype)
    }

    /// The reference images' tokens and rotary ids, the references in order along the sequence and told
    /// apart on the ids' last axis.
    private func referenceConditioning(_ latents: [MLXArray]) -> (tokens: MLXArray, ids: MLXArray)? {
        guard !latents.isEmpty else { return nil }
        var tokens = [MLXArray](), ids = [MLXArray]()
        for (index, latent) in latents.enumerated() {
            tokens.append(codec.encode(latent: latent))
            ids.append(NFKMLXFlux3TransformerNet.referenceImageIds(
                height: latent.dim(1) / codec.patch, width: latent.dim(2) / codec.patch, index: index,
                scale: imageRopeScale))
        }
        return (concatenated(tokens, axis: 1), concatenated(ids, axis: 0))
    }

    /// The autoencoder's latent mean of `image` `[1, H, W, 3]` in `[-1, 1]`, the mode the reference encodes
    /// a reference image to, at the autoencoder's type.
    public func encodedMean(_ image: MLXArray) -> MLXArray {
        autoencoder.encode(image.asType(NFKReferenceRounding.parameterType(of: autoencoder))).mean
    }

    /// The denoised tokens back to pixels: unpack, unwhiten, unpatchify, decode, and map `[-1, 1]` to
    /// `[0, 1]`.
    public func decode(latents: MLXArray, latentHeight: Int, latentWidth: Int) -> MLXArray {
        let latent = codec.decode(tokens: latents, height: latentHeight, width: latentWidth)
        let image = autoencoder.decode(latent.asType(NFKReferenceRounding.parameterType(of: autoencoder)))
        return clip((image + 1) / 2, min: 0, max: 1)
    }
}
