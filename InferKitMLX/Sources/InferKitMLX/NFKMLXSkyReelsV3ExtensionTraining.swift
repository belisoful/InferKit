//
//  NFKMLXSkyReelsV3ExtensionTraining.swift
//  InferKitMLX
//
//  LoRA fine-tuning of SkyReels V3's extension transformers: DiffSynth-Studio's Wan 2.1 text-to-video recipe over
//  either of the release's original-layout transformers.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXOptimizers

extension NFKMLXSkyReelsV3ExtensionGenerator {

    /// The recipe SkyReels V3's extension transformers train with: DiffSynth-Studio's Wan 2.1 text-to-video LoRA recipe
    /// (``NFKMLXWanTrainingPreset/diffSynth``: an index uniform over the shift-5 table, its Gaussian loss weight, the
    /// posterior mean, rank and alpha 32 on `q,k,v,o,ffn.0,ffn.2`, AdamW at 1e-4).
    ///
    /// @discussion SkyReels publishes no training code for V3. Each transformer is the original Wan `WanModel`, which
    /// DiffSynth-Studio trains under the original names; the clips train without condition frames, since no published
    /// recipe defines the loss over them. Introduced in InferKit 0.4.0.
    public static var diffSynthPreset: NFKMLXWanTrainingPreset { .diffSynth }

    /// Builds `mode`'s transformer, ready to fine-tune, at `precision` (the stored bfloat16 by default). A
    /// `quantizationBits` of 2 to 8 packs the blocks' linear layers as each loads, so the adapters train over a packed
    /// base; 0 packs nothing. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, mode: NFKMLXSkyReelsV3ExtensionMode, quantizationBits: Int = 0,
                               precision: NFKMLXWeightPrecision = .checkpoint) throws -> NFKMLXWanTransformerNet {
        let net = NFKMLXWanTransformerNet(try transformerConfiguration(directoryURL: directoryURL, mode: mode))
        net.layerStream = try NFKMLXWanBlockedLoad.load(
            into: net, blocks: net.blocks, fromDirectory: directoryURL.appendingPathComponent(mode.transformerDirectory),
            precision: precision, bits: quantizationBits == 0 ? nil : quantizationBits,
            rename: NFKMLXWanOriginalRelease.transformerModuleKey(forRelease:),
            adapt: NFKMLXWanOriginalRelease.adaptedTransformer)
        return net
    }

    /// Encodes one clip as DiffSynth-Studio prepares it for training: the frames (`[4k + 1, H, W, 3]` in `[0, 1]`,
    /// sides multiples of 16) through the autoencoder to the normalized mean and log-variance, and the caption through
    /// umT5, cleaned and padded to 512 tokens. The autoencoder loads beside `mode`'s transformer. Introduced in
    /// InferKit 0.4.0.
    public func trainingExample(video: MLXArray, prompt: String,
                                mode: NFKMLXSkyReelsV3ExtensionMode = .singleShot) throws -> NFKMLXWanTrainingExample {
        guard video.ndim == 4, video.dim(0) % 4 == 1, video.dim(1) % 16 == 0, video.dim(2) % 16 == 0, video.dim(3) == 3 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a training clip is 4k + 1 frames at sides that are multiples of 16, not \(video.shape)")
        }
        let text = try encodedFeatures([prompt])[0]
        let moments = try withPipeline(mode) { pipeline in
            NFKMLXWanPipeline(vae: pipeline.vae, latentsMean: pipeline.latentsMean, latentsStd: pipeline.latentsStd,
                              schedule: .wan).normalizedMoments(video * 2 - 1)
        }
        return NFKMLXWanTrainingExample(latent: moments.mean, logVariance: moments.logVariance, text: text)
    }

    /// Fine-tunes a transformer with LoRA as `preset`'s trainer does, returning each step's loss.
    ///
    /// @discussion The customization path is four calls: ``trainingExample(video:prompt:mode:)`` for each clip,
    /// ``network(directoryURL:mode:quantizationBits:precision:)`` to build, this to train, and ``saveAdapters(of:to:preset:)`` to
    /// write the adapters in DiffSynth-Studio's layout, which a generator applies with ``addAdapter(at:scale:mode:)``.
    /// The run is ``NFKMLXWanVideoGenerator/fineTune(_:examples:preset:optimizer:steps:seed:accumulationSteps:learningRateSchedule:checkpoint:observer:recomputesBlocksInBackward:)``'s.
    /// A step is multi-second; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(_ net: NFKMLXWanTransformerNet, examples: (Int) -> [NFKMLXWanTrainingExample],
                                preset: NFKMLXWanTrainingPreset = diffSynthPreset, optimizer: Optimizer? = nil,
                                steps: Int, seed: UInt64 = 0, accumulationSteps: Int = 1,
                                learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
                                checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil,
                                recomputesBlocksInBackward: Bool = true) throws -> [Float] {
        try NFKMLXWanVideoGenerator.fineTune(net, examples: examples, preset: preset, optimizer: optimizer, steps: steps,
                                             seed: seed, accumulationSteps: accumulationSteps,
                                             learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
                                             observer: observer, recomputesBlocksInBackward: recomputesBlocksInBackward)
    }

    /// Writes the adapters `net` carries in `preset`'s trainer's layout (DiffSynth-Studio's: the original Wan names with
    /// PEFT's `.default` level, the scaling folded into the up weight). Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXWanTransformerNet, to url: URL,
                                    preset: NFKMLXWanTrainingPreset = diffSynthPreset) throws {
        try NFKMLXWanVideoGenerator.saveAdapters(of: net, to: url, preset: preset)
    }
}
