//
//  NFKMLXSANAPipeline.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXRandom

// The SANA text-to-image pipeline: it chains the linear-attention DiT (denoised over a flow schedule
// with classifier-free guidance) and the Deep-Compression Autoencoder into an image. Each stage is
// validated at reference parity on its own; the pipeline is the glue.
//
// The caller supplies the caption embedding (the Gemma text encoder's last hidden state), as the SD
// pipeline takes a text context. The sampler is SANA's released `DPMSolverMultistepScheduler` in its
// flow-prediction configuration (`NFKMLXDPMSolverScheduler`, at reference parity against diffusers).

/// Holds the pipeline stages for capture across an async boundary.
private final class NFKSANAPipelineHolder: @unchecked Sendable {
    let transformer: NFKMLXSANATransformerNet
    let vae: NFKMLXDCAutoencoderNet
    init(_ transformer: NFKMLXSANATransformerNet, _ vae: NFKMLXDCAutoencoderNet) {
        self.transformer = transformer
        self.vae = vae
    }
}

/// The SANA text-to-image pipeline.
public final class NFKMLXSANAPipeline {

    private let holder: NFKSANAPipelineHolder
    private let inChannels: Int
    private let scaleFactor: Float

    /// Chains a transformer and an autoencoder the caller built and loaded. Introduced in InferKit 0.4.0.
    public init(transformer: NFKMLXSANATransformerNet, vae: NFKMLXDCAutoencoderNet) {
        holder = NFKSANAPipelineHolder(transformer, vae)
        self.inChannels = transformer.config.inChannels
        self.scaleFactor = vae.configuration.scaleFactor
    }

    /// Builds the pipeline from a diffusers SANA release directory: the transformer from
    /// `transformer/` at the geometry its `config.json` declares, and the Deep-Compression Autoencoder
    /// from `vae/` at the released ``NFKMLXDCAEConfiguration/sana`` geometry. The caller supplies the
    /// caption embedding from the release's Gemma 2 text encoder (``NFKMLXGemma2Net``). Blocking on
    /// the load; run it off the render thread. Introduced in InferKit 0.4.0.
    public static func pipeline(directoryURL: URL) throws -> NFKMLXSANAPipeline {
        try pipeline(directoryURL: directoryURL, adapters: [])
    }

    /// ``pipeline(directoryURL:)`` with `adapters` held beside the transformer at their strengths, read by
    /// ``NFKMLXDiTAdapters``.
    static func pipeline(directoryURL: URL, adapters: [(url: URL, strength: Float)]) throws -> NFKMLXSANAPipeline {
        let transformerDirectory = directoryURL.appendingPathComponent("transformer")
        let transformer = NFKMLXSANATransformerNet(try NFKMLXSANATransformerNet.configuration(
            fromHuggingFace: transformerDirectory.appendingPathComponent("config.json")))
        try NFKMLXSANATransformerNet.loadWeights(into: transformer, fromDirectory: transformerDirectory)
        try NFKMLXDiTAdapters.hold(adapters, in: transformer)
        let vae = NFKMLXDCAutoencoderNet(.sana)
        try NFKMLXDCAutoencoderNet.loadWeights(into: vae, from: try NFKMLXReleaseWeights.files(
            inDirectory: directoryURL.appendingPathComponent("vae"))[0])
        return NFKMLXSANAPipeline(transformer: transformer, vae: vae)
    }

    /// Generates an image from a caption embedding. `latentHeight`/`latentWidth` are the LATENT grid
    /// dimensions (the DC-AE upsamples them by 32×). `negativeEmbeds` enable classifier-free guidance.
    public func generate(promptEmbeds: MLXArray, negativeEmbeds: MLXArray?, latentHeight: Int,
                         latentWidth: Int, steps: Int = 20, guidance: Float = 4.5, seed: UInt64 = 0) throws -> MLXArray {
        MLXRandom.seed(seed)
        var latent = MLXRandom.normal([inChannels, latentHeight, latentWidth])
        var scheduler = NFKMLXDPMSolverScheduler(.sana)
        try scheduler.setTimesteps(steps)

        for index in 0 ..< scheduler.timesteps.count {
            let step = MLXArray([scheduler.timesteps[index]])              // flow timestep (σ · 1000)
            let conditioned = holder.transformer(latent, capFeats: promptEmbeds, t: step)
            var velocity = conditioned
            if let negativeEmbeds {
                let unconditioned = holder.transformer(latent, capFeats: negativeEmbeds, t: step)
                velocity = NFKReferenceRounding.guided(unconditioned, conditioned, scale: guidance)
            }
            latent = scheduler.step(velocity: velocity, sample: latent, index: index)
            eval(latent)
            guard NFKMLXRunScope.continues(after: index + 1, of: scheduler.timesteps.count) else { break }
        }

        let nhwc = NFKReferenceRounding.divided(latent, by: scaleFactor).transposed(1, 2, 0).expandedDimensions(axis: 0) // [1, h, w, C]
        let image = holder.vae.decode(nhwc)
        eval(image)
        return image
    }
}
