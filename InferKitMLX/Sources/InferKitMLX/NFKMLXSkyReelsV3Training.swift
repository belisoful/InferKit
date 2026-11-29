//
//  NFKMLXSkyReelsV3Training.swift
//  InferKitMLX
//
//  LoRA fine-tuning of SkyReels V3's reference transformer: finetrainers' Wan text-to-video recipe over the release's
//  Wan 2.1 transformer.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXOptimizers

extension NFKMLXSkyReelsV3ReferenceGenerator {

    /// The recipe SkyReels V3's reference transformer trains with: finetrainers' Wan text-to-video LoRA recipe
    /// (``NFKMLXWanTrainingPreset/finetrainers``: `σ` from a logit-normal draw over the unshifted table, the posterior
    /// sampled, rank and alpha 32 on the attention projections, AdamW at 5e-5).
    ///
    /// @discussion SkyReels publishes no training code for V3, and no community trainer reads a SkyReels V3 release.
    /// The transformer is diffusers' Wan 2.1 transformer, so finetrainers' Wan objective holds it; the clips train
    /// without reference frames, since no published recipe defines the loss over them. Introduced in InferKit 0.4.0.
    public static var finetrainersPreset: NFKMLXWanTrainingPreset { .finetrainers }

    /// Builds the release's transformer, ready to fine-tune, at its stored bfloat16. A `quantizationBits` of 2 to 8 packs
    /// the blocks' linear layers as each loads, so the adapters train over a packed base; 0 packs nothing. Introduced in
    /// InferKit 0.4.0.
    public static func network(directoryURL: URL, quantizationBits: Int = 0) throws -> NFKMLXWanTransformerNet {
        let json = try NFKMLXWanRelease.json(directoryURL.appendingPathComponent("transformer/config.json"))
        guard (json["_class_name"] as? String) == "SkyReelsC1WanI2v3DModel" else {
            throw NFKMLXError.unsupportedConfiguration("the release's transformer is not SkyReels V3's reference transformer")
        }
        return try NFKMLXWanVideoGenerator.network(directoryURL: directoryURL, expert: .highNoise,
                                                   quantizationBits: quantizationBits)
    }

    /// Encodes one clip as finetrainers prepares it: the frames (`[4k + 1, H, W, 3]` in `[0, 1]`, sides multiples of
    /// 16) through the autoencoder to the normalized posterior, and the caption through umT5 as `preset` reads it.
    /// Introduced in InferKit 0.4.0.
    public func trainingExample(video: MLXArray, prompt: String,
                                preset: NFKMLXWanTrainingPreset = finetrainersPreset) throws -> NFKMLXWanTrainingExample {
        guard video.ndim == 4, video.dim(1) % 16 == 0, video.dim(2) % 16 == 0 else {
            throw NFKMLXError.unsupportedConfiguration("a training clip's sides are multiples of 16, not \(video.shape)")
        }
        return try base.trainingExample(video: video, prompt: prompt, preset: preset)
    }

    /// Fine-tunes the transformer with LoRA as `preset`'s trainer does, returning each step's loss.
    ///
    /// @discussion The customization path is four calls: ``trainingExample(video:prompt:preset:)`` for each clip,
    /// ``network(directoryURL:quantizationBits:)`` to build, this to train, and ``saveAdapters(of:to:preset:)`` to write
    /// the adapters in finetrainers' layout, which a generator applies with ``addAdapter(at:scale:)``. A step is
    /// multi-second; call it off the render thread. Introduced in InferKit 0.4.0.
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

    /// Writes the adapters `net` carries in `preset`'s trainer's layout. Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXWanTransformerNet, to url: URL,
                                    preset: NFKMLXWanTrainingPreset = finetrainersPreset) throws {
        try NFKMLXWanVideoGenerator.saveAdapters(of: net, to: url, preset: preset)
    }
}
