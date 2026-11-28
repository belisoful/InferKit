//
//  NFKMLXSelfForcingTraining.swift
//  InferKitMLX
//
//  Self-Forcing's distribution-matching distillation (guandeh17/Self-Forcing's `model/dmd.py` and
//  `pipeline/self_forcing_training.py`, run by `trainer/distillation.py`): the causal generator trained on its own
//  key-value-cached rollouts against a teacher's guided prediction and a critic that tracks the generator's own.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// The random draws a Self-Forcing distillation takes, in the reference's order: `torch.randint` and `torch.randn`
/// (`randn_like`). ``NFKMLXSelfForcingSeededDraws`` draws them from a seed; a test replays the reference's.
/// Introduced in InferKit 0.4.0.
public protocol NFKMLXSelfForcingDrawing: AnyObject {
    /// `count` integers in `low ..< high`.
    func integers(low: Int, high: Int, count: Int) -> [Int]
    /// A standard normal draw of `shape`.
    func normal(_ shape: [Int]) -> MLXArray
}

/// Draws from a seed. Introduced in InferKit 0.4.0.
public final class NFKMLXSelfForcingSeededDraws: NFKMLXSelfForcingDrawing {
    private var key: MLXArray

    /// Draws from `seed`. Introduced in InferKit 0.4.0.
    public init(seed: UInt64) {
        key = MLXRandom.key(seed)
    }

    private func nextKey() -> MLXArray {
        let keys = MLXRandom.split(key: key, into: 2)
        key = keys[0]
        return keys[1]
    }

    public func integers(low: Int, high: Int, count: Int) -> [Int] {
        MLXRandom.randInt(low ..< high, [count], key: nextKey()).asArray(Int32.self).map(Int.init)
    }

    public func normal(_ shape: [Int]) -> MLXArray {
        MLXRandom.normal(shape, key: nextKey())
    }
}

/// The settings of a Self-Forcing distillation, `configs/self_forcing_dmd.yaml` over `default_config.yaml` by
/// default. Introduced in InferKit 0.4.0.
public struct NFKMLXSelfForcingDistillation {
    /// The generator's denoising steps before the warp (`denoising_step_list`).
    public var denoisingSteps = [1000, 750, 500, 250]
    /// The flow shift of the generator's schedule and of the score timesteps (`timestep_shift`).
    public var shift: Float = 5
    /// The flow shift of the teacher's and the critic's own schedules, on which each turns its prediction into x0
    /// (`WanDiffusionWrapper`'s default `timestep_shift`, which the reference leaves for both).
    public var scoreShift: Float = 8
    /// The latent frames of a causal block (`num_frame_per_block`).
    public var framesPerBlock = 3
    /// The latent frames of a rollout (`num_training_frames`; the reference generates no fewer than 21).
    public var latentFrames = 21
    /// The latent height and width of a rollout (`image_or_video_shape`, 60 × 104 for 480 × 832).
    public var latentHeight = 60
    public var latentWidth = 104
    /// The timestep at which a denoised block is noised before the pass that caches it (`context_noise`).
    public var contextNoise: Float = 0
    /// The teacher's classifier-free guidance scale (`guidance_scale`, the `real_guidance_scale`).
    public var guidance: Float = 3
    /// The range a score timestep is drawn from before its shift (`min_score_timestep`, `num_train_timestep`).
    public var timestepRange = 0 ..< 1000
    /// The bounds a shifted score timestep is clamped to (`0.02` and `0.98` of 1000).
    public var minimumStep: Float = 20
    public var maximumStep: Float = 980
    /// The critic updates per generator update (`dfake_gen_update_ratio`).
    public var criticUpdatesPerGeneratorUpdate = 5
    /// The generator's and the critic's AdamW rates (`lr`, `lr_critic`).
    public var generatorLearningRate: Float = 2e-6
    public var criticLearningRate: Float = 4e-7
    /// Both optimizers' betas (`beta1`, `beta2`; the critic's are the same) and weight decay.
    public var betas: (Float, Float) = (0, 0.999)
    public var weightDecay: Float = 0.01
    /// The gradient norm each update is clipped to (`max_grad_norm_generator`, `max_grad_norm_critic`).
    public var maximumGradientNorm: Float = 10
    /// The decay of the generator's exponential moving average (`ema_weight`; 0 keeps none), started once this
    /// many iterations have run (`ema_start_step`).
    public var emaDecay: Float = 0.99
    public var emaStartStep = 200

    /// The negative prompt the teacher's unconditioned pass reads (`negative_prompt`).
    public static let negativePrompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

    public init() {}
}

/// One distillation iteration's losses: the generator's where it updated, and the critic's.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXSelfForcingStep {
    public let generatorLoss: Float?
    public let criticLoss: Float
}

/// The generator's exponential moving average (`EMA_FSDP`), each parameter kept at float32: `shadow · d + p · (1 − d)`
/// after every generator update. The released checkpoint holds these weights. Introduced in InferKit 0.4.0.
public final class NFKMLXSelfForcingEMA {
    /// The averaged parameters by module path.
    public private(set) var shadow: [String: MLXArray]
    let decay: Float

    /// An average starting at `net`'s parameters. Introduced in InferKit 0.4.0.
    public init(_ net: NFKMLXWanTransformerNet, decay: Float) {
        self.decay = decay
        shadow = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1.asType(.float32)) })
        eval(Array(shadow.values))
    }

    /// Folds `net`'s parameters into the average.
    func update(_ net: NFKMLXWanTransformerNet) {
        for (path, value) in net.parameters().flattened() {
            guard let held = shadow[path] else { continue }
            shadow[path] = held * decay + value.asType(.float32) * (1 - decay)
        }
        eval(Array(shadow.values))
    }
}

/// The draws one rollout takes.
struct NFKSelfForcingRolloutDraws {
    /// The starting noise `[channels, frames, height, width]`.
    let noise: MLXArray
    /// The step whose prediction is the block's output (one index for every block, `same_step_across_blocks`).
    let exit: Int
    /// Each block's `add_noise` draws before its exit, `[channels, framesPerBlock, height, width]`.
    let stepNoise: [[MLXArray]]
    /// Each block's draw before the pass that caches it.
    let contextNoise: [MLXArray]
}

extension NFKMLXSelfForcingGenerator {

    /// The distillation's three transformers: the causal generator from `checkpointURL` over `baseDirectoryURL`'s
    /// configuration, the critic (`fake_score`) from `criticDirectoryURL`, and the teacher (`real_score`) from
    /// `teacherDirectoryURL`, each at its stored type. A critic or teacher directory is either an original Wan
    /// release (`config.json` and its safetensors, as the reference reads `wan_models/<name>/`) or a Diffusers
    /// release (`transformer/`). The reference starts the critic from Wan 2.1 T2V 1.3B and reads Wan 2.1 T2V 14B as
    /// the teacher. Introduced in InferKit 0.4.0.
    public static func distillationNetworks(checkpointURL: URL, baseDirectoryURL: URL, criticDirectoryURL: URL,
                                            teacherDirectoryURL: URL) throws
        -> (generator: NFKMLXWanTransformerNet, critic: NFKMLXWanTransformerNet, teacher: NFKMLXWanTransformerNet) {
        let configuration = try NFKMLXWanOriginalRelease.transformerConfiguration(
            fromConfigURL: baseDirectoryURL.appendingPathComponent("config.json"))
        let generator = try network(checkpointURL: checkpointURL, configuration: configuration)
        return (generator, try scoreNetwork(criticDirectoryURL), try scoreNetwork(teacherDirectoryURL))
    }

    /// A bidirectional Wan transformer from an original or a Diffusers release directory.
    static func scoreNetwork(_ directory: URL) throws -> NFKMLXWanTransformerNet {
        if FileManager.default.fileExists(atPath: directory.appendingPathComponent("transformer/config.json").path) {
            return try NFKMLXWanVideoGenerator.network(directoryURL: directory)
        }
        let net = NFKMLXWanTransformerNet(try NFKMLXWanOriginalRelease.transformerConfiguration(
            fromConfigURL: directory.appendingPathComponent("config.json")))
        try NFKMLXWanOriginalRelease.loadTransformer(into: net, fromDirectory: directory, precision: .checkpoint)
        return net
    }

    /// Distills `generator` as `trainer/distillation.py` does with the DMD objective, returning each iteration's
    /// losses.
    ///
    /// @discussion Each iteration reads `prompts(iteration)` (umT5 features, ``encodedFeatures(_:)``):
    /// - every ``NFKMLXSelfForcingDistillation/criticUpdatesPerGeneratorUpdate``-th iteration, starting with the
    ///   first, the generator updates: it rolls out a clip through its key-value cache from noise, every block's
    ///   steps outside the gradient but the one a draw names; the rollout is noised at a shifted score timestep;
    ///   the DMD gradient is the critic's x0 less the teacher's guided x0 over the teacher's mean distance to the
    ///   rollout; the loss is `0.5 · mean((x − sg(x − grad))²)`;
    /// - every iteration, the critic updates on another rollout, outside the gradient, with the flow loss at another
    ///   score timestep.
    ///
    /// A generator update whose exit step is not the first leaves the text embedding and the cross-attention keys,
    /// values, and key norms untouched, as the reference's cached cross-attention leaves them without a gradient.
    ///
    /// Both optimizers are torch's AdamW at the configuration's rates, betas, and weight decay, and every update is
    /// clipped to ``NFKMLXSelfForcingDistillation/maximumGradientNorm``. Where `ema` is nil and the configuration's
    /// decay is above 0, the average starts once ``NFKMLXSelfForcingDistillation/emaStartStep`` iterations have run;
    /// it is returned, and ``saveCheckpoint(generator:ema:to:)`` writes it. A step is multi-second at the released
    /// size; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func distill(generator: NFKMLXWanTransformerNet, critic: NFKMLXWanTransformerNet,
                               teacher: NFKMLXWanTransformerNet, prompts: (Int) -> MLXArray, negativePrompt: MLXArray,
                               configuration: NFKMLXSelfForcingDistillation = NFKMLXSelfForcingDistillation(),
                               steps: Int, draws: NFKMLXSelfForcingDrawing, ema: NFKMLXSelfForcingEMA? = nil,
                               observer: ((Int, NFKMLXSelfForcingStep) -> Bool)? = nil) throws
        -> (steps: [NFKMLXSelfForcingStep], ema: NFKMLXSelfForcingEMA?) {
        let schedule = NFKSelfForcingSchedule(shift: configuration.shift)
        var timesteps = try schedule.warped(configuration.denoisingSteps)
        if timesteps.last == 0 {
            timesteps.removeLast()
        }
        guard configuration.latentFrames % configuration.framesPerBlock == 0, !timesteps.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration(
                "a Self-Forcing rollout holds whole blocks of \(configuration.framesPerBlock) latent frames and a step")
        }
        let optimizers = (
            generator: NFKMLXReferenceOptimizers.adamW(learningRate: configuration.generatorLearningRate,
                                                       betas: configuration.betas, weightDecay: configuration.weightDecay),
            critic: NFKMLXReferenceOptimizers.adamW(learningRate: configuration.criticLearningRate,
                                                    betas: configuration.betas, weightDecay: configuration.weightDecay))
        let objective = NFKSelfForcingObjective(schedule: schedule, scoreSchedule: NFKSelfForcingSchedule(shift: configuration.scoreShift),
                                                timesteps: timesteps, configuration: configuration,
                                                teacher: teacher, critic: critic, negative: negativePrompt)
        var average = ema
        if average == nil, configuration.emaDecay > 0, configuration.emaStartStep <= 0 {
            average = NFKMLXSelfForcingEMA(generator, decay: configuration.emaDecay)
        }
        var outcomes = [NFKMLXSelfForcingStep]()
        try NFKMLXBlockedAttention.training {
            for iteration in 0 ..< steps {
                let text = prompts(iteration)
                var generatorLoss: Float?
                if iteration % max(1, configuration.criticUpdatesPerGeneratorUpdate) == 0 {
                    let rollout = objective.rolloutDraws(draws)
                    let scoreTimestep = objective.scoreTimestep(draws)
                    let scoreNoise = objective.latentNoise(draws)
                    defer { generator.unfreeze() }
                    generatorLoss = try NFKMLXFineTune.run(
                        generator,
                        freezing: {
                            generator.unfreeze()
                            if rollout.exit != 0 {
                                for (_, module) in textContextModules(generator) {
                                    module.freeze()
                                }
                            }
                        },
                        optimizer: optimizers.generator, reference: { optimizers.generator },
                        referenceSchedule: { .constant }, steps: 1, arrays: { _ in [] },
                        loss: { net, _ in
                            objective.generatorLoss(net, text: text, rollout: rollout, timestep: scoreTimestep,
                                                    noise: scoreNoise)
                        },
                        clipGradientNorm: configuration.maximumGradientNorm).last
                    average?.update(generator)
                }
                let rollout = objective.rolloutDraws(draws)
                let generated = stopGradient(objective.rollout(generator, text: text, draws: rollout, gradient: false))
                eval(generated)
                let criticTimestep = objective.scoreTimestep(draws)
                let criticNoise = objective.latentNoise(draws)
                let criticLoss = try NFKMLXFineTune.run(
                    critic, freezing: {}, optimizer: optimizers.critic, reference: { optimizers.critic },
                    referenceSchedule: { .constant }, steps: 1, arrays: { _ in [] },
                    loss: { net, _ in
                        objective.criticLoss(net, text: text, generated: generated, timestep: criticTimestep,
                                             noise: criticNoise)
                    },
                    clipGradientNorm: configuration.maximumGradientNorm).last ?? .nan
                let outcome = NFKMLXSelfForcingStep(generatorLoss: generatorLoss, criticLoss: criticLoss)
                outcomes.append(outcome)
                if average == nil, configuration.emaDecay > 0, iteration + 1 >= configuration.emaStartStep {
                    average = NFKMLXSelfForcingEMA(generator, decay: configuration.emaDecay)
                }
                if let observer, !observer(iteration, outcome) {
                    break
                }
            }
        }
        return (outcomes, average)
    }

    /// The generator modules that read only the prompt: the text embedding and every block's cross-attention key,
    /// value, and key norm.
    ///
    /// @discussion The reference's rollout computes the cross-attention keys and values on its first call and reuses
    /// them for the rest of the rollout (`crossattn_cache`). Where that call is outside the gradient (the exit step
    /// is not the first), these modules take no gradient, and torch's AdamW leaves them untouched: no update, no
    /// decay, no step. The distillation freezes them for that update.
    static func textContextModules(_ net: NFKMLXWanTransformerNet) -> [(String, Module)] {
        net.namedModules().filter { path, _ in
            path == "condition_embedder.text_embedder"
                || [".attn2.to_k", ".attn2.to_v", ".attn2.norm_k"].contains { path.hasPrefix("blocks.") && path.hasSuffix($0) }
        }
    }

    /// Writes a checkpoint the generator factories and the reference read: `generator.model.<name>` for `generator`'s
    /// parameters and, where `ema` is given, `generator_ema.model.<name>` for its average, each under its original
    /// Wan name and layout, as safetensors. Introduced in InferKit 0.4.0.
    public static func saveCheckpoint(generator: NFKMLXWanTransformerNet, ema: NFKMLXSelfForcingEMA?, to url: URL) throws {
        var arrays = [String: MLXArray]()
        for (path, value) in generator.parameters().flattened() {
            let (name, released) = NFKMLXWanOriginalRelease.releasedTransformer(key: path, value: value)
            arrays["generator.model." + name] = released
        }
        for (path, value) in ema?.shadow ?? [:] {
            let (name, released) = NFKMLXWanOriginalRelease.releasedTransformer(key: path, value: value)
            arrays["generator_ema.model." + name] = released
        }
        try MLX.save(arrays: arrays, url: url)
    }
}

/// The DMD objective's pieces, over one configuration.
struct NFKSelfForcingObjective {
    /// The generator's schedule: its x0, every `add_noise`, and the critic's flow target read it.
    let schedule: NFKSelfForcingSchedule
    /// The teacher's and the critic's own schedule, on which each turns its prediction into x0.
    let scoreSchedule: NFKSelfForcingSchedule
    let timesteps: [Float]
    let configuration: NFKMLXSelfForcingDistillation
    let teacher: NFKMLXWanTransformerNet
    let critic: NFKMLXWanTransformerNet
    let negative: MLXArray

    var blocks: Int { configuration.latentFrames / configuration.framesPerBlock }

    /// A latent-shaped draw, `[channels, frames, height, width]`, drawn in the reference's `[frames, channels, …]`.
    func latentNoise(_ draws: NFKMLXSelfForcingDrawing, frames: Int? = nil) -> MLXArray {
        let channels = critic.config.inChannels
        return draws.normal([frames ?? configuration.latentFrames, channels, configuration.latentHeight,
                             configuration.latentWidth]).transposed(1, 0, 2, 3)
    }

    /// A rollout's draws in the reference's order: the block count (`_run_generator`), the noise, every block's exit
    /// step (`generate_and_sync_list`), then each block's step draws and its context draw.
    func rolloutDraws(_ draws: NFKMLXSelfForcingDrawing) -> NFKSelfForcingRolloutDraws {
        _ = draws.integers(low: blocks, high: blocks + 1, count: 1)
        let noise = latentNoise(draws)
        let exit = draws.integers(low: 0, high: timesteps.count, count: blocks)[0]
        var steps = [[MLXArray]](), context = [MLXArray]()
        for _ in 0 ..< blocks {
            steps.append((0 ..< exit).map { _ in latentNoise(draws, frames: configuration.framesPerBlock) })
            context.append(latentNoise(draws, frames: configuration.framesPerBlock))
        }
        return NFKSelfForcingRolloutDraws(noise: noise, exit: exit, stepNoise: steps, contextNoise: context)
    }

    /// A score timestep (`_get_timestep`, shifted, clamped).
    func scoreTimestep(_ draws: NFKMLXSelfForcingDrawing) -> Float {
        let drawn = Float(draws.integers(low: configuration.timestepRange.lowerBound,
                                         high: configuration.timestepRange.upperBound, count: 1)[0])
        var timestep = drawn
        if configuration.shift > 1 {
            let fraction = drawn / 1000
            timestep = configuration.shift * fraction / (1 + (configuration.shift - 1) * fraction) * 1000
        }
        return min(max(timestep, configuration.minimumStep), configuration.maximumStep)
    }

    /// `add_noise`: `(1 − σ)·x + σ·noise` at the sigma of the training timestep nearest `timestep`.
    func noised(_ x: MLXArray, _ noise: MLXArray, at timestep: Float) -> MLXArray {
        let sigma = schedule.sigma(at: timestep)
        return (1 - sigma) * x + sigma * noise
    }

    /// The x0 the teacher or the critic predicts for `x` at `timestep`, on its own schedule (`_convert_flow_pred_to_x0`).
    func predicted(_ net: NFKMLXWanTransformerNet, _ x: MLXArray, text: MLXArray, at timestep: Float) -> MLXArray {
        x - scoreSchedule.sigma(at: timestep) * net(x, text: text, t: Double(timestep), conditioning: NFKWanConditioning())
    }

    /// `inference_with_trajectory`: the clip a generator rolls out, block by block through its cache, its exit step
    /// inside the gradient where `gradient` is set.
    func rollout(_ net: NFKMLXWanTransformerNet, text: MLXArray, draws: NFKSelfForcingRolloutDraws,
                 gradient: Bool) -> MLXArray {
        let cache = NFKMLXWanKeyValueCache()
        let size = configuration.framesPerBlock
        var outputs = [MLXArray]()
        for block in 0 ..< blocks {
            var x = draws.noise[0..., (block * size) ..< ((block + 1) * size)]
            var denoised = x
            for (step, timestep) in timesteps.enumerated() {
                let velocity = net(x, text: text, timestep: Double(timestep), cache: cache)
                denoised = x - schedule.sigma(at: timestep) * velocity
                if step == draws.exit {
                    break
                }
                denoised = stopGradient(denoised)
                x = noised(denoised, draws.stepNoise[block][step], at: timesteps[step + 1])
            }
            if !gradient {
                denoised = stopGradient(denoised)
            }
            outputs.append(denoised)
            let context = stopGradient(noised(denoised, draws.contextNoise[block], at: configuration.contextNoise))
            cache.recordsContext = true
            _ = net(context, text: text, timestep: Double(configuration.contextNoise), cache: cache)
            cache.recordsContext = false
        }
        return concatenated(outputs, axis: 1)
    }

    /// The generator's DMD loss on its rollout.
    func generatorLoss(_ net: NFKMLXWanTransformerNet, text: MLXArray, rollout draws: NFKSelfForcingRolloutDraws,
                       timestep: Float, noise: MLXArray) -> MLXArray {
        let x = rollout(net, text: text, draws: draws, gradient: true)
        let clean = stopGradient(x)
        let noisy = noised(clean, noise, at: timestep)
        let fake = predicted(critic, noisy, text: text, at: timestep)
        let conditioned = predicted(teacher, noisy, text: text, at: timestep)
        let unconditioned = predicted(teacher, noisy, text: negative, at: timestep)
        let real = conditioned + (conditioned - unconditioned) * configuration.guidance
        let normalizer = abs(clean - real).mean()
        let grad = stopGradient(nanToNum((fake - real) / normalizer, nan: 0))
        return 0.5 * ((x - stopGradient(clean - grad)) ** 2).mean()
    }

    /// The critic's flow loss on a rollout.
    func criticLoss(_ net: NFKMLXWanTransformerNet, text: MLXArray, generated: MLXArray, timestep: Float,
                    noise: MLXArray) -> MLXArray {
        let noisy = noised(generated, noise, at: timestep)
        // The critic's x0 turns back into a flow on the generator's schedule (`_convert_x0_to_flow_pred`).
        let x0 = predicted(net, noisy, text: text, at: timestep)
        let flow = (noisy - x0) / schedule.sigma(at: timestep)
        return ((flow - (noise - generated)) ** 2).mean()
    }
}
