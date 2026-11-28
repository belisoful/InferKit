//
//  NFKMLXKreaRealtimeTraining.swift
//  InferKitMLX
//
//  LoRA fine-tuning of Krea Realtime 14B: DiffSynth-Studio's recipe (`lora/krea-realtime-video.sh`), which trains the
//  release's transformer as a Wan 2.1 text-to-video transformer over whole clips.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXOptimizers

extension NFKMLXKreaRealtimeGenerator {

    /// DiffSynth-Studio's Krea Realtime LoRA recipe (`lora/krea-realtime-video.sh` at 1e8ae1d):
    /// ``NFKMLXWanTrainingPreset/diffSynth`` (an index uniform over the shift-5 table, its Gaussian loss weight, the
    /// posterior mean, AdamW at 1e-4), rank 32 at alpha 32 on `q,k,v,o,ffn.0,ffn.2`.
    ///
    /// @discussion DiffSynth trains the transformer as a Wan 2.1 `WanModel` over the clip's every latent frame at once,
    /// with no causal mask and no cache, and the adapters it saves load into the causal sampler unchanged. Krea's own
    /// Self-Forcing distillation code (krea-ai/realtime-video) is CC BY-NC-SA 4.0 and is not the reference here.
    /// Introduced in InferKit 0.4.0.
    public static var diffSynthPreset: NFKMLXWanTrainingPreset { .diffSynth }

    /// Builds a release's transformer, ready to fine-tune, at `precision` (the stored float16 by default), from the
    /// directory ``generator(directoryURL:)`` reads. A `quantizationBits` of 2 to 8 packs the blocks' linear layers as
    /// each loads, so the adapters train over a packed base (QLoRA); 0 packs nothing. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, quantizationBits: Int = 0,
                               precision: NFKMLXWeightPrecision = .checkpoint) throws -> NFKMLXWanTransformerNet {
        let files = try NFKKreaRealtimeFiles.resolve(directoryURL)
        let net = NFKMLXWanTransformerNet(try NFKMLXWanOriginalRelease.transformerConfiguration(
            fromConfigURL: files.release.appendingPathComponent("transformer/config.json")))
        net.layerStream = try NFKMLXWanBlockedLoad.load(
            into: net, blocks: net.blocks, fromDirectory: files.transformer, precision: precision,
            bits: quantizationBits == 0 ? nil : quantizationBits, rename: files.moduleKey,
            adapt: NFKMLXWanOriginalRelease.adaptedTransformer)
        return net
    }

    /// Encodes one clip as DiffSynth-Studio prepares it for training: the frames (`[4k + 1, H, W, 3]` in `[0, 1]`,
    /// sides multiples of 16) through the autoencoder to the normalized mean and log-variance, and the caption
    /// through umT5, cleaned and padded to 512 tokens. Introduced in InferKit 0.4.0.
    public func trainingExample(video: MLXArray, prompt: String) throws -> NFKMLXWanTrainingExample {
        guard video.ndim == 4, video.dim(0) % 4 == 1, video.dim(1) % 16 == 0, video.dim(2) % 16 == 0, video.dim(3) == 3 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a training clip is 4k + 1 frames at sides that are multiples of 16, not \(video.shape)")
        }
        let text = try encodedFeatures([prompt])[0]
        let moments = try withPipeline { $0.normalizedMoments(video * 2 - 1) }
        return NFKMLXWanTrainingExample(latent: moments.mean, logVariance: moments.logVariance, text: text)
    }

    /// Fine-tunes the transformer with LoRA as `preset`'s trainer does, returning each step's loss.
    ///
    /// @discussion The customization path is four calls: ``trainingExample(video:prompt:)`` for each clip,
    /// ``network(directoryURL:quantizationBits:precision:)`` to build, this to train, and ``saveAdapters(of:to:preset:)``
    /// to write the adapters in DiffSynth-Studio's layout, which a generator applies with ``addAdapter(at:scale:)``.
    /// The run is ``NFKMLXWanVideoGenerator/fineTune(_:examples:preset:optimizer:steps:seed:accumulationSteps:learningRateSchedule:checkpoint:observer:recomputesBlocksInBackward:)``'s:
    /// each step draws its index and noise from `seed`. The trainer runs bfloat16 weights under autocast; this runs in
    /// the type the weights load at. A step is multi-second; call it off the render thread. Introduced in InferKit 0.4.0.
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

    /// Writes the adapters `net` carries in `preset`'s trainer's layout (DiffSynth-Studio's: the original Wan names
    /// with PEFT's `.default` level, the scaling folded into the up weight). Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXWanTransformerNet, to url: URL,
                                    preset: NFKMLXWanTrainingPreset = diffSynthPreset) throws {
        try NFKMLXWanVideoGenerator.saveAdapters(of: net, to: url, preset: preset)
    }
}
