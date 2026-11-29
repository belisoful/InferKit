//
//  NFKMLXSkyReelsV3AvatarTraining.swift
//  InferKitMLX
//
//  LoRA fine-tuning of the SkyReels V3 talking-avatar transformer: DiffSynth-Studio's Wan 2.1 recipe over the
//  transformer's own forward, each clip conditioned on its first frame and its speech.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXOptimizers

/// One talking-avatar training clip: its latent, its prompt features, and the pass conditions.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXSkyReelsV3AvatarTrainingExample {
    /// The clip's standardized latent mean `[16, F', h, w]`.
    public var latent: MLXArray
    /// The text features `[512, textDim]`, zeros past the prompt.
    public var text: MLXArray
    /// The first frame's condition, its CLIP features, and the clip's speech windows.
    public var inputs: NFKMLXSkyReelsV3AvatarInputs

    public init(latent: MLXArray, text: MLXArray, inputs: NFKMLXSkyReelsV3AvatarInputs) {
        self.latent = latent
        self.text = text
        self.inputs = inputs
    }
}

extension NFKMLXSkyReelsV3AvatarGenerator {

    /// The recipe the talking-avatar transformer trains with: DiffSynth-Studio's Wan 2.1 LoRA recipe
    /// (``NFKMLXWanTrainingPreset/diffSynth``: an index uniform over the shift-5 table, its Gaussian loss weight, AdamW
    /// at 1e-4) at rank 32 and alpha 32 on `q,k,v,o,ffn.0,ffn.2`, which reaches both attentions and the feed-forward of
    /// every block.
    ///
    /// @discussion SkyReels publishes no training code for V3. The transformer is the original Wan 2.1 image-to-video
    /// `WanModel` with an audio cross-attention in each block, and the objective is DiffSynth's over the transformer's own
    /// forward, each clip conditioned as its first clip is sampled: its first frame as the image condition and CLIP
    /// features, its speech as the audio windows. Introduced in InferKit 0.4.0.
    public static var diffSynthPreset: NFKMLXWanTrainingPreset { .diffSynth }

    /// Whether the recipe adapts the layer at `path`: a block's `q`, `k`, `v`, `o`, `ffn.0`, or `ffn.2`, as peft matches
    /// the module names' last components.
    static func adapts(_ path: String) -> Bool {
        let parts = path.split(separator: ".").map(String.init)
        guard parts.first == "blocks" else { return false }
        return ["q", "k", "v", "o"].contains(parts.last!) || ["ffn.0", "ffn.2"].contains(parts.suffix(2).joined(separator: "."))
    }

    /// Builds the release's transformer, ready to fine-tune, its weights at `precision` (the stored bfloat16 by default).
    /// Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .checkpoint) throws -> NFKMLXSkyReelsV3AvatarNet {
        let net = NFKMLXSkyReelsV3AvatarNet(try NFKMLXSkyReelsV3AvatarConfiguration.reading(
            directoryURL.appendingPathComponent("config.json")))
        try NFKMLXSkyReelsV3AvatarNet.loadWeights(into: net, fromDirectory: directoryURL, precision: precision)
        return net
    }

    /// Encodes one clip for training: the frames (`[4k + 1, H, W, 3]` in `[0, 1]`, sides multiples of 16) through the
    /// autoencoder to the standardized mean, the first frame through the condition and CLIP, the prompt through umT5,
    /// and `speech` (16 kHz mono samples covering the clip) through the loudness normalization and wav2vec2.
    /// Introduced in InferKit 0.4.0.
    public func trainingExample(video: MLXArray, prompt: String, speech: [Float]) throws -> NFKMLXSkyReelsV3AvatarTrainingExample {
        guard video.ndim == 4, video.dim(0) % 4 == 1, video.dim(1) % 16 == 0, video.dim(2) % 16 == 0, video.dim(3) == 3 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a training clip is 4k + 1 frames at sides that are multiples of 16, not \(video.shape)")
        }
        let text = try encodedFeatures([prompt])[0]
        let embedding = try encodedSpeech(speech)
        let frames = video.dim(0)
        return try withPipeline { pipeline in
            let clip = video * 2 - 1
            let inputs = NFKMLXSkyReelsV3AvatarInputs(
                condition: pipeline.condition(leading: clip[0 ..< 1], trailing: nil, frames: frames),
                imageFeatures: pipeline.imageEncoder.features(clip[0]),
                audio: NFKMLXSkyReelsV3AvatarAudio.windows(embedding, start: 0, count: frames))
            return NFKMLXSkyReelsV3AvatarTrainingExample(latent: pipeline.encoded(clip), text: text, inputs: inputs)
        }
    }

    /// The velocity `net` predicts for an example at `draw` with `noise`.
    static func prediction(_ net: NFKMLXSkyReelsV3AvatarNet, example: NFKMLXSkyReelsV3AvatarTrainingExample,
                           draw: NFKMLXWanTrainingDraw, noise: MLXArray) -> MLXArray {
        let dtype = NFKReferenceRounding.parameterType(of: net)
        let noisy = (1 - draw.sigma) * example.latent + draw.sigma * noise
        return net(noisy.asType(dtype), text: example.text.asType(dtype), t: Double(draw.timestep), inputs: example.inputs)
    }

    /// The loss of one example: `weight · mean((prediction − (noise − clean))²)`.
    static func loss(_ net: NFKMLXSkyReelsV3AvatarNet, example: NFKMLXSkyReelsV3AvatarTrainingExample,
                     draw: NFKMLXWanTrainingDraw, noise: MLXArray) -> MLXArray {
        NFKMLXWanObjective.loss(prediction: prediction(net, example: example, draw: draw, noise: noise),
                                clean: example.latent, noise: noise, weight: draw.weight)
    }

    /// Fine-tunes the transformer with LoRA as `preset`'s trainer does, returning each step's loss.
    ///
    /// @discussion The customization path is four calls: ``trainingExample(video:prompt:speech:)`` for each clip,
    /// ``network(directoryURL:precision:)`` to build, this to train, and ``saveAdapters(of:to:preset:)`` to write the
    /// adapters, which a generator applies with ``addAdapter(at:scale:)``. Each step draws its index and noise from
    /// `seed`. A step is multi-second; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(_ net: NFKMLXSkyReelsV3AvatarNet, examples: (Int) -> [NFKMLXSkyReelsV3AvatarTrainingExample],
                                preset: NFKMLXWanTrainingPreset = diffSynthPreset, optimizer: Optimizer? = nil,
                                steps: Int, seed: UInt64 = 0, accumulationSteps: Int = 1,
                                learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
                                checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil,
                                recomputesBlocksInBackward: Bool = true) throws -> [Float] {
        let recomputed = net.recomputesBlocksInBackward
        net.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { net.recomputesBlocksInBackward = recomputed }
        var key = MLXRandom.key(seed)
        var batch = [NFKMLXSkyReelsV3AvatarTrainingExample]()
        var draws = [NFKMLXWanTrainingDraw]()
        let objective = preset.objective
        let dtype = NFKReferenceRounding.parameterType(of: net)
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: {
                    try NFKMLXLoRA.apply(to: net, rank: preset.rank, alpha: preset.alpha) { path, _ in adapts(path) }
                },
                optimizer: optimizer,
                reference: {
                    NFKMLXReferenceOptimizers.adamW(learningRate: preset.learningRate, betas: preset.betas,
                                                    eps: preset.epsilon, weightDecay: preset.weightDecay)
                },
                referenceSchedule: { preset.schedule },
                steps: steps,
                arrays: { step in
                    batch = examples(step)
                    let keys = MLXRandom.split(key: key, into: 3)
                    key = keys[0]
                    draws = objective.sampler.raw(count: batch.count, key: keys[1]).map {
                        objective.sampler.draw($0, weighting: objective.weighting, dtype: dtype)
                    }
                    let noiseKeys = MLXRandom.split(key: keys[2], into: batch.count)
                    return batch.enumerated().map { index, example in
                        MLXRandom.normal(example.latent.shape, key: noiseKeys[index])
                    }
                },
                loss: { net, noise in
                    MLX.stacked((0 ..< batch.count).map { index in
                        loss(net, example: batch[index], draw: draws[index], noise: noise[index])
                    }).mean()
                },
                clipGradientNorm: preset.clipGradientNorm, accumulationSteps: accumulationSteps,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
        }
    }

    /// Writes the adapters `net` carries in DiffSynth-Studio's layout: the release's layer names, `lora_A` and `lora_B`
    /// under `.default`, the up projection carrying the scale. Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXSkyReelsV3AvatarNet, to url: URL,
                                    preset: NFKMLXWanTrainingPreset = diffSynthPreset) throws {
        guard preset.format == .diffSynth else {
            throw NFKMLXError.unsupportedConfiguration("SkyReels V3 avatar adapters are written in DiffSynth-Studio's layout")
        }
        var arrays = [String: MLXArray]()
        for (path, layer) in net.leafModules().flattened() {
            guard let adapter = layer as? NFKMLXLoRALinear else { continue }
            arrays["\(path).lora_A.default.weight"] = adapter.loraA.transposed(1, 0)
            arrays["\(path).lora_B.default.weight"] = adapter.loraB.transposed(1, 0) * adapter.scale
        }
        try MLX.save(arrays: arrays, url: url)
    }
}
