//
//  NFKMLXSkyReelsV2Training.swift
//  InferKitMLX
//
//  LoRA fine-tuning of a SkyReels V2 transformer: finetrainers' Wan recipe over the release's own forward, the
//  clip's frame-rate class included.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXOptimizers

extension NFKMLXSkyReelsV2Generator {

    /// The recipe SkyReels V2 trains with: finetrainers' Wan text-to-video LoRA recipe
    /// (``NFKMLXWanTrainingPreset/finetrainers``: `σ` from a logit-normal draw over the unshifted table, the posterior
    /// sampled, rank and alpha 32 on the attention projections, AdamW at 5e-5), run on the release's
    /// `SkyReelsV2Transformer3DModel` with the clip's frame-rate class.
    ///
    /// @discussion SkyReels publishes no training code, and no community trainer reads a SkyReels V2 release. Its
    /// diffusion-forcing training, which draws a noise level per latent frame, has no reference implementation to
    /// hold a recipe to; this recipe draws one level per clip, as every Wan trainer does. Introduced in InferKit 0.4.0.
    public static var finetrainersPreset: NFKMLXWanTrainingPreset { .finetrainers }

    /// Builds a release's transformer, ready to fine-tune, at its stored type (float32). A `quantizationBits` of 2 to 8
    /// packs the blocks' linear layers as each loads, so the adapters train over a packed base; 0 keeps the stored
    /// type. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, quantizationBits: Int = 0) throws -> NFKMLXWanTransformerNet {
        let json = try NFKMLXWanRelease.json(directoryURL.appendingPathComponent("transformer/config.json"))
        guard NFKMLXWanRelease.isSkyReels(json) else {
            throw NFKMLXError.unsupportedConfiguration("the release's transformer is not SkyReelsV2Transformer3DModel")
        }
        return try NFKMLXWanVideoGenerator.network(directoryURL: directoryURL, expert: .highNoise,
                                                   quantizationBits: quantizationBits)
    }

    /// Encodes one clip as finetrainers prepares it: the frames (`[4k + 1, H, W, 3]` in `[0, 1]`, sides multiples of
    /// 16) through the autoencoder to the normalized posterior, the caption through umT5 as `preset` reads it, and
    /// the clip's frame-rate class from `framesPerSecond` (16 reads class 0, any other rate class 1). Introduced in
    /// InferKit 0.4.0.
    public func trainingExample(video: MLXArray, prompt: String, framesPerSecond: Int = 24,
                                preset: NFKMLXWanTrainingPreset = finetrainersPreset) throws -> NFKMLXWanTrainingExample {
        guard video.ndim == 4, video.dim(1) % 16 == 0, video.dim(2) % 16 == 0 else {
            throw NFKMLXError.unsupportedConfiguration("a training clip's sides are multiples of 16, not \(video.shape)")
        }
        var example = try base.trainingExample(video: video, prompt: prompt, preset: preset)
        if readsFrameRate {
            example.sampleInfo = framesPerSecond == 16 ? 0 : 1
        }
        return example
    }

    /// Fine-tunes the transformer with LoRA as `preset`'s trainer does, returning each step's loss.
    ///
    /// @discussion The customization path is four calls: ``trainingExample(video:prompt:framesPerSecond:preset:)``
    /// for each clip, ``network(directoryURL:quantizationBits:)`` to build, this to train, and
    /// ``saveAdapters(of:to:preset:)`` to write the adapters in finetrainers' layout, which a generator applies with
    /// ``addAdapter(at:scale:)``. The run is ``NFKMLXWanVideoGenerator/fineTune(_:examples:preset:optimizer:steps:seed:accumulationSteps:learningRateSchedule:checkpoint:observer:recomputesBlocksInBackward:)``'s:
    /// each step draws its level, noise, and posterior sample from `seed`. A step is multi-second; call it off the
    /// render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(_ net: NFKMLXWanTransformerNet, examples: (Int) -> [NFKMLXWanTrainingExample],
                                preset: NFKMLXWanTrainingPreset = finetrainersPreset, optimizer: Optimizer? = nil,
                                steps: Int, seed: UInt64 = 0, accumulationSteps: Int = 1,
                                learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
                                checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil,
                                recomputesBlocksInBackward: Bool = true) throws -> [Float] {
        try NFKMLXWanVideoGenerator.fineTune(net, examples: examples, preset: preset, optimizer: optimizer, steps: steps,
                                             seed: seed, accumulationSteps: accumulationSteps,
                                             learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
                                             observer: observer, recomputesBlocksInBackward: recomputesBlocksInBackward)
    }

    /// Writes the adapters `net` carries in `preset`'s trainer's layout (finetrainers': `transformer.<path>.lora_A`
    /// and `lora_B` with its `lora_config` metadata). Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXWanTransformerNet, to url: URL,
                                    preset: NFKMLXWanTrainingPreset = finetrainersPreset) throws {
        try NFKMLXWanVideoGenerator.saveAdapters(of: net, to: url, preset: preset)
    }
}
