//
//  NFKMLXWanTraining.swift
//  InferKitMLX
//
//  Fine-tuning the Wan text-to-video transformer with LoRA as three community trainers do: finetrainers
//  (huggingface/finetrainers at 684c0db), DiffSynth-Studio (modelscope/DiffSynth-Studio at 1e8ae1d), and
//  musubi-tuner (kohya-ss/musubi-tuner at f8a1b03). Neither Wan-Video nor diffusers publishes a training
//  recipe for Wan, so each trainer is a reference of its own. The three share one objective — the
//  velocity target `noise − clean` at a noise level `σ`, the input `(1 − σ)·clean + σ·noise`, and a mean
//  squared error over every element in float32 — and differ in how they draw `σ`, the timestep the
//  transformer reads, the loss weight, the clean latent, the text features, the adapted layers, and the
//  optimizer. ``NFKMLXWanTrainingPreset`` names each trainer's settings.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// torch's float32 `linspace` on the CPU: the first half counts up from `start` and the second half down
/// from `end` by the same float32 step, each entry one fused multiply-add.
enum NFKTorchLinspace {
    static func float32(from start: Float, to end: Float, count: Int) -> [Float] {
        guard count > 1 else { return [start] }
        let step = (end - start) / Float(count - 1)
        let halfway = count / 2
        return (0 ..< count).map { index in
            index < halfway ? start.addingProduct(step, Float(index)) : end.addingProduct(-step, Float(count - index - 1))
        }
    }
}

/// How a trainer draws the `u` on `[0, 1)` its table index or shift starts from.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXWanSigmaDensity: Sendable, Equatable {
    /// `u` uniform on `[0, 1)`.
    case uniform
    /// `u = sigmoid(n)` for `n` normal with this mean and standard deviation.
    case logitNormal(mean: Float, std: Float)
    /// SD3's mode density: `u = 1 − v − scale·(cos²(πv/2) − 1 + v)` for `v` uniform.
    case mode(scale: Float)

    /// `u` for the raw draw `raw`: the normal draw for ``logitNormal(mean:std:)`` (already scaled and
    /// shifted), the uniform draw otherwise.
    func u(_ raw: Float) -> Float {
        switch self {
        case .uniform: return raw
        case .logitNormal: return 1 / (1 + exp(-raw))
        case .mode(let scale):
            let c = cos(Float.pi * raw / 2)
            return 1 - raw - scale * (c * c - 1 + raw)
        }
    }

    func raw(count: Int, key: MLXArray) -> MLXArray {
        switch self {
        case .logitNormal(let mean, let std): return MLXRandom.normal([count], key: key) * std + mean
        case .uniform, .mode: return MLXRandom.uniform(low: 0, high: 1, [count], key: key)
        }
    }
}

/// One training draw: the noise level, the timestep the transformer reads, and the loss weight.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXWanTrainingDraw: Sendable, Equatable {
    public var sigma: Float
    public var timestep: Float
    public var weight: Float
}

/// How a trainer turns one random draw into ``NFKMLXWanTrainingDraw``.
///
/// @discussion Each case documents what its raw draw is, so a caller can replay a trainer's own draws.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXWanSigmaSampler: Sendable, Equatable {
    /// finetrainers: `u` from `density`, the index `⌊1000u⌋` into the unshifted table `σᵢ = (1000 − i)/1000`
    /// (diffusers' `FlowMatchEulerDiscreteScheduler`, float32), and the timestep `⌊σ·1000⌋` in float32,
    /// so `σ = 0.999` reads 998. The raw draw is the density's.
    case finetrainers(NFKMLXWanSigmaDensity)
    /// DiffSynth-Studio: an index uniform on `[⌊1000·lower⌋, ⌊1000·upper⌋)` into the Wan table
    /// `σ = shift·s/(1 + (shift − 1)s)` over `s = linspace(1, 0, 1001)[:-1]` (torch, float32), the timestep
    /// `1000σ` rounded to the transformer's type, and `σ` and the loss weight read back at the table entry
    /// nearest that timestep. The raw draw is the index. Wan 2.2 A14B's experts train on their side of a
    /// boundary (``NFKMLXWanTrainingPreset/diffSynth(expert:imageToVideo:)``). The bounds are fractions in
    /// float64, as the trainer's arguments are, so `⌊1000 · 0.417⌋` is 417.
    case diffSynth(shift: Float, lower: Double, upper: Double)
    /// musubi-tuner's `sigma` sampling: `u` from `density`, the index `⌊u·(maximum − minimum) + minimum⌋`
    /// into the unshifted table `linspace(1, 0, 1001)[:-1]·1000` (float32), `σ` the table's entry at that
    /// index. `minimum` and `maximum` count table positions, so a range of 900–1000 reaches timesteps 100–1.
    /// The raw draw is the density's.
    case musubiTable(NFKMLXWanSigmaDensity, minimum: Float, maximum: Float)
    /// musubi-tuner's `shift` sampling: `t = sigmoid(scale·n)` for `n` standard normal, shifted to
    /// `shift·t/(1 + (shift − 1)t)`, stretched onto `[minimum, maximum]` (fractions), `σ = t`, and the
    /// timestep `1000t + 1`. The raw draw is `n`.
    case musubiShift(shift: Float, sigmoidScale: Float, minimum: Float, maximum: Float)
    /// VideoX-Fun's `--uniform_sampling`: an index uniform on `[low, high)` into the table diffusers'
    /// `FlowMatchEulerDiscreteScheduler` builds at construction (`videoXFunTable(shift:)`), the timestep and
    /// `σ` the table's entries at that index. The raw draw is the index. An A14B expert trains on its side of
    /// the table entry nearest timestep `1000 · boundary` (``videoXFunBoundaryIndex(shift:boundary:)``).
    /// Introduced in InferKit 0.4.0.
    case videoXFun(shift: Float, low: Int, high: Int)

    /// The DiffSynth-Studio Wan table and its loss weights.
    static func diffSynthTable(shift: Float) -> (sigmas: [Float], timesteps: [Float], weights: [Float]) {
        let s = Array(NFKTorchLinspace.float32(from: 1, to: 0, count: 1001).dropLast())
        let sigmas = s.map { shift * $0 / (1 + (shift - 1) * $0) }
        let timesteps = sigmas.map { $0 * 1000 }
        // `exp(−2·((x − 500)/1000)²)`, shifted to a minimum of 0 and scaled to a mean of 1, with torch's float32
        // exponential and sum.
        let centered = timesteps.map { ($0 - 500) / 1000 }
        let y = NFKReferenceRounding.torchExp(MLXArray(centered.map { -2 * ($0 * $0) })).asArray(Float.self)
        let floor = y.min() ?? 0
        let shifted = y.map { $0 - floor }
        let total = NFKReferenceRounding.torchLastAxisSum(MLXArray(shifted)).item(Float.self)
        return (sigmas, timesteps, shifted.map { $0 * (1000 / total) })
    }

    /// The table diffusers' `FlowMatchEulerDiscreteScheduler` holds after construction, VideoX-Fun's training
    /// table: `timesteps = linspace(1, 1000, 1000)[::-1]` (NumPy, float32), `σ = shift·s/(1 + (shift − 1)s)` for
    /// `s = timesteps/1000`, and the timestep `1000σ`, in float32.
    static func videoXFunTable(shift: Float) -> (sigmas: [Float], timesteps: [Float]) {
        let s = (0 ..< 1000).map { Float(1000 - $0) / 1000 }
        let sigmas = s.map { shift * $0 / (1 + (shift - 1) * $0) }
        return (sigmas, sigmas.map { $0 * 1000 })
    }

    /// The table index VideoX-Fun splits an A14B release's experts at: the entry nearest `1000 · boundary`.
    public static func videoXFunBoundaryIndex(shift: Float, boundary: Double) -> Int {
        let timesteps = videoXFunTable(shift: shift).timesteps
        let target = Float(1000 * boundary)
        return timesteps.indices.min { abs(timesteps[$0] - target) < abs(timesteps[$1] - target) }!
    }

    /// The musubi-tuner and finetrainers unshifted table, float32.
    static let musubiTimesteps = Array(NFKTorchLinspace.float32(from: 1, to: 0, count: 1001).dropLast()).map { $0 * 1000 }
    static let musubiSigmas = NFKTorchLinspace.float32(from: 1, to: 0, count: 1001)

    /// The draw for `raw`, with the timestep rounded to `dtype` where the trainer rounds it.
    public func draw(_ raw: Float, weighting: NFKMLXWanLossWeighting = .none, dtype: DType = .float32) -> NFKMLXWanTrainingDraw {
        switch self {
        case .finetrainers(let density):
            let index = min(max(Int(density.u(raw) * 1000), 0), 999)
            let sigma = Float(Double(1000 - index) / 1000)
            let timestep = Float(Int(sigma * 1000))
            return NFKMLXWanTrainingDraw(sigma: sigma, timestep: timestep, weight: weighting.weight(sigma))
        case .diffSynth(let shift, _, _):
            let table = Self.diffSynthTable(shift: shift)
            let index = min(max(Int(raw), 0), 999)
            let timestep = MLXArray(table.timesteps[index]).asType(dtype).asType(.float32).item(Float.self)
            let nearest = table.timesteps.indices.min { abs(table.timesteps[$0] - timestep) < abs(table.timesteps[$1] - timestep) }!
            return NFKMLXWanTrainingDraw(sigma: table.sigmas[nearest], timestep: timestep,
                                         weight: weighting == .diffSynth ? table.weights[nearest] : weighting.weight(table.sigmas[nearest]))
        case .musubiTable(let density, let minimum, let maximum):
            let index = min(max(Int(density.u(raw) * (maximum - minimum) + minimum), 0), 999)
            let timestep = Self.musubiTimesteps[index]
            let sigma = Self.musubiSigmas[index]
            return NFKMLXWanTrainingDraw(sigma: sigma, timestep: timestep, weight: weighting.weight(sigma))
        case .musubiShift(let shift, let sigmoidScale, let minimum, let maximum):
            var t = 1 / (1 + exp(-raw * sigmoidScale))
            t = t * shift / (1 + (shift - 1) * t)
            t = t * (maximum - minimum) + minimum
            return NFKMLXWanTrainingDraw(sigma: t, timestep: t * 1000 + 1, weight: weighting.weight(t))
        case .videoXFun(let shift, _, _):
            let table = Self.videoXFunTable(shift: shift)
            let index = min(max(Int(raw), 0), 999)
            return NFKMLXWanTrainingDraw(sigma: table.sigmas[index], timestep: table.timesteps[index],
                                         weight: weighting.weight(table.sigmas[index]))
        }
    }

    /// The table indices DiffSynth-Studio draws from, `[⌊1000 · lower⌋, ⌊1000 · upper⌋)`.
    static func indexRange(lower: Double, upper: Double) -> (low: Int, high: Int) {
        (Int(lower * 1000), Int(upper * 1000))
    }

    /// `count` raw draws from `key`, each what ``draw(_:weighting:dtype:)`` reads.
    public func raw(count: Int, key: MLXArray) -> [Float] {
        let values: MLXArray
        switch self {
        case .finetrainers(let density), .musubiTable(let density, _, _):
            values = density.raw(count: count, key: key)
        case .diffSynth(_, let lower, let upper):
            let (low, high) = Self.indexRange(lower: lower, upper: upper)
            values = MLXRandom.randInt(low: low, high: max(high, low + 1), [count], key: key).asType(.float32)
        case .musubiShift:
            values = MLXRandom.normal([count], key: key)
        case .videoXFun(_, let low, let high):
            values = MLXRandom.randInt(low: low, high: max(high, low + 1), [count], key: key).asType(.float32)
        }
        return values.asArray(Float.self)
    }
}

/// A trainer's loss weight for a noise level.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXWanLossWeighting: Sendable, Equatable {
    case none
    /// `σ⁻²`.
    case sigmaSqrt
    /// `2 / (π(1 − 2σ + 2σ²))`.
    case cosmap
    /// DiffSynth-Studio's Gaussian over the timestep, read from its table (``NFKMLXWanSigmaSampler/diffSynth(shift:lower:upper:)``).
    case diffSynth

    func weight(_ sigma: Float) -> Float {
        switch self {
        case .none, .diffSynth: return 1
        case .sigmaSqrt: return 1 / (sigma * sigma)
        case .cosmap: return 2 / (Float.pi * (1 - 2 * sigma + 2 * sigma * sigma))
        }
    }
}

/// One training example: a clip's latents and its prompt's text features.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXWanTrainingExample {
    /// The normalized latent mean `[16, frames, height, width]`.
    public var latent: MLXArray
    /// The normalized latent log-variance, the same shape, for a trainer that samples the posterior.
    public var logVariance: MLXArray?
    /// The text features `[tokens, textDim]`.
    public var text: MLXArray
    /// The channels an image-to-video transformer reads beside the noised latent: a mask and the first
    /// frame's latents, `[4 + zDim, frames, height, width]`. Introduced in InferKit 0.4.0.
    public var condition: MLXArray?
    /// A Wan 2.2 Fun Control release's reference image latent `[zDim, height, width]`, read through `ref_conv`.
    /// Introduced in InferKit 0.4.0.
    public var reference: MLXArray?
    /// A Wan 2.2 Fun Control-Camera release's camera embedding regrouped by latent frame,
    /// `[24, frames, H, W]` at the pixel size. Introduced in InferKit 0.4.0.
    public var camera: MLXArray?
    /// A Wan 2.2 Fun 5B release's latent mask `[frames, height, width]`, 1 where the clip is generated. VideoX-Fun's
    /// trainer reads its first frame: where that frame is wholly kept, the noised latent keeps the masked video's
    /// latents there and those tokens read timestep 0; every later frame is generated. Introduced in InferKit 0.4.0.
    public var latentMask: MLXArray?
    /// A Wan 2.2 VACE-Fun release's context `[96, R + F', h, w]`, read by its VACE blocks; the latent then leads
    /// with the `R` subject images' latents. Introduced in InferKit 0.4.0.
    public var vaceContext: MLXArray?
    /// The frame-rate class a SkyReels V2 1.3B transformer reads: 0 for a clip at 16 frames per second, 1 for any
    /// other rate; nil for a transformer that reads none. Introduced in InferKit 0.4.0.
    public var sampleInfo: Int?

    public init(latent: MLXArray, logVariance: MLXArray? = nil, text: MLXArray, condition: MLXArray? = nil,
                reference: MLXArray? = nil, camera: MLXArray? = nil, latentMask: MLXArray? = nil,
                vaceContext: MLXArray? = nil, sampleInfo: Int? = nil) {
        self.sampleInfo = sampleInfo
        self.vaceContext = vaceContext
        self.latentMask = latentMask
        self.latent = latent
        self.logVariance = logVariance
        self.text = text
        self.condition = condition
        self.reference = reference
        self.camera = camera
    }
}

/// The objective a trainer trains Wan with.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXWanObjective: Sendable {
    public var sampler: NFKMLXWanSigmaSampler
    public var weighting: NFKMLXWanLossWeighting
    /// Whether the clean latent is a sample of the encoder's posterior, `μ + exp(½·clamp(logσ², −30, 20))·ε`
    /// (finetrainers), rather than its mean.
    public var samplesPosterior: Bool
    /// The error past which an element leaves the loss (VideoX-Fun's `custom_mse_loss` drops every element
    /// whose `|prediction − target|` exceeds 50); nil keeps every element. Introduced in InferKit 0.4.0.
    public var lossThreshold: Float?

    public init(sampler: NFKMLXWanSigmaSampler, weighting: NFKMLXWanLossWeighting, samplesPosterior: Bool,
                lossThreshold: Float? = nil) {
        self.lossThreshold = lossThreshold
        self.sampler = sampler
        self.weighting = weighting
        self.samplesPosterior = samplesPosterior
    }

    /// The clean latent of `example` for the posterior draw `epsilon`.
    public func clean(_ example: NFKMLXWanTrainingExample, epsilon: MLXArray?) -> MLXArray {
        guard samplesPosterior, let logVariance = example.logVariance, let epsilon else { return example.latent }
        return example.latent + exp(0.5 * clip(logVariance, min: -30, max: 20)) * epsilon
    }

    /// The loss of one example: `weight · mean((prediction − (noise − clean))²)` in float32.
    public static func loss(prediction: MLXArray, clean: MLXArray, noise: MLXArray, weight: Float,
                            threshold: Float? = nil) -> MLXArray {
        let target = noise.asType(.float32) - clean.asType(.float32)
        let difference = prediction.asType(.float32) - target
        guard let threshold else { return difference.square().mean() * weight }
        return (difference.square() * (abs(difference) .<= threshold).asType(.float32) * weight).mean()
    }

    /// The loss of `net` on one example at `draw`, with `noise` and the posterior draw `epsilon`.
    public func score(_ net: NFKMLXWanTransformerNet, example: NFKMLXWanTrainingExample, draw: NFKMLXWanTrainingDraw,
                      noise: MLXArray, epsilon: MLXArray?) -> MLXArray {
        let x0 = clean(example, epsilon: epsilon)
        let predicted = prediction(net, example: example, draw: draw, noise: noise, epsilon: epsilon)
        return Self.loss(prediction: predicted, clean: x0, noise: noise, weight: draw.weight, threshold: lossThreshold)
    }

    /// The prediction ``score(_:example:draw:noise:epsilon:)`` scores: `net` on the noised latent at `draw`,
    /// read beside the example's conditions. Introduced in InferKit 0.4.0.
    public func prediction(_ net: NFKMLXWanTransformerNet, example: NFKMLXWanTrainingExample, draw: NFKMLXWanTrainingDraw,
                           noise: MLXArray, epsilon: MLXArray?) -> MLXArray {
        let dtype = NFKReferenceRounding.parameterType(of: net)
        let x0 = clean(example, epsilon: epsilon)
        var noisy = (1 - draw.sigma) * x0 + draw.sigma * noise
        var conditioning = NFKWanConditioning(reference: example.reference?.asType(dtype),
                                              cameraControl: example.camera?.asType(dtype),
                                              vaceContext: example.vaceContext?.asType(dtype))
        conditioning.sampleInfo = example.sampleInfo
        if let mask = example.latentMask, let condition = example.condition, !(mask[0] .!= 0).any().item(Bool.self) {
            let z = x0.dim(0)
            let kept = concatenated([mask[0 ..< 1], MLXArray.ones([mask.dim(0) - 1, mask.dim(1), mask.dim(2)])], axis: 0)
            noisy = (1 - kept) * condition[(condition.dim(0) - z)...] + kept * noisy
            let ph = net.config.patchSize[1], pw = net.config.patchSize[2]
            let scale = NFKMLXWanFunPipeline.distinct(kept[0..., .stride(by: ph), .stride(by: pw)].reshaped([-1]))
            conditioning.tokenTimesteps = (scale.values.map { Double($0 * draw.timestep) }, scale.index)
        }
        let input = (example.condition.map { concatenated([noisy, $0], axis: 0) } ?? noisy).asType(dtype)
        // A transformer read from the original layout runs the original forward, as DiffSynth-Studio's and
        // VideoX-Fun's do.
        return net.config.formsSinusoidsInFloat64 || example.reference != nil || example.camera != nil
            || example.vaceContext != nil
            ? net(input, text: example.text.asType(dtype), t: Double(draw.timestep), conditioning: conditioning)
            : net(input, text: example.text.asType(dtype), t: MLXArray([draw.timestep]))
    }
}

/// The layers a trainer adapts by default, over the text-to-video transformer's names.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXWanLoRATargets: Sendable, Equatable {
    /// The query, key, value, and output projections of both attentions in every block (finetrainers'
    /// Wan examples: `blocks.*(to_q|to_k|to_v|to_out.0)`).
    case attention
    /// Those and both feed-forward projections (DiffSynth-Studio's `q,k,v,o,ffn.0,ffn.2`; musubi-tuner's every
    /// linear layer of a block, which for text-to-video is the same set).
    case attentionAndFeedForward
    /// The query, key, and value projections of both attentions and both feed-forward projections, no output
    /// projection (VideoX-Fun's Wan 2.2 Fun recipes: `q,k,v,ffn.0,ffn.2`). Introduced in InferKit 0.4.0.
    case queryKeyValueAndFeedForward
    /// The attention and feed-forward projections of a VACE transformer's control blocks alone
    /// (DiffSynth-Studio's VACE-Fun recipe: `q,k,v,o,ffn.0,ffn.2` over `--lora_base_model vace`). Introduced in
    /// InferKit 0.4.0.
    case vaceAttentionAndFeedForward

    func contains(_ path: String) -> Bool {
        let vace = path.hasPrefix("vace_blocks.")
        guard path.hasPrefix("blocks.") || vace else { return false }
        let projections = ["to_q", "to_k", "to_v"].contains { path.hasSuffix(".\($0)") }
        let attention = projections || path.hasSuffix(".to_out.0")
        let feedForward = path.hasSuffix(".ffn.net.0.proj") || path.hasSuffix(".ffn.net.2")
        switch self {
        case .attention: return !vace && attention
        case .attentionAndFeedForward: return !vace && (attention || feedForward)
        case .queryKeyValueAndFeedForward: return !vace && (projections || feedForward)
        case .vaceAttentionAndFeedForward: return vace && (attention || feedForward)
        }
    }
}

/// A trainer's settings for a Wan LoRA fine-tune: the objective, the adapted layers, and the optimizer.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXWanTrainingPreset: Sendable {
    public var objective: NFKMLXWanObjective
    public var targets: NFKMLXWanLoRATargets
    public var rank: Int
    public var alpha: Float
    /// Whether the text features keep the encoder's outputs at the padded positions (finetrainers encodes
    /// the padded prompt with no mask); otherwise they are zeros past the prompt, as the pipeline reads them.
    public var keepsPaddedText: Bool
    public var learningRate: Float
    public var betas: (Float, Float)
    public var weightDecay: Float
    public var warmupSteps: Int
    /// Whether the warm-up's first update runs at a rate of 0 (`step / warmup`) rather than `1 / warmup`
    /// (`(step + 1) / warmup`).
    public var warmupStartsAtZero: Bool
    public var clipGradientNorm: Float?
    /// AdamW's epsilon. Introduced in InferKit 0.4.0.
    public var epsilon: Float = 1e-8
    /// The file layout ``NFKMLXWanVideoGenerator/saveAdapters(of:to:preset:)`` writes.
    public var format: NFKMLXWanLoRAFormat

    /// finetrainers' Wan 2.1 text-to-video example (`examples/training/sft/wan/crush_smol_lora`): `σ` from a
    /// logit-normal (0, 1) over the unshifted table, no loss weight, the posterior sampled, rank and alpha 32
    /// on the attention projections, AdamW at 5e-5 with betas (0.9, 0.99) and weight decay 1e-4, a 1000-step
    /// warm-up from 0, and the gradient norm clipped to 1.
    public static let finetrainers = NFKMLXWanTrainingPreset(
        objective: .init(sampler: .finetrainers(.logitNormal(mean: 0, std: 1)), weighting: .none, samplesPosterior: true),
        targets: .attention, rank: 32, alpha: 32, keepsPaddedText: true, learningRate: 5e-5, betas: (0.9, 0.99),
        weightDecay: 1e-4, warmupSteps: 1000, warmupStartsAtZero: true, clipGradientNorm: 1, format: .diffusers)

    /// DiffSynth-Studio's Wan LoRA scripts: an index uniform over the whole shift-5 table, its Gaussian loss
    /// weight, the posterior mean, rank and alpha 32 on the attention and feed-forward projections, AdamW at
    /// 1e-4 with weight decay 0.01, a 5-step warm-up, and no clipping.
    public static let diffSynth = NFKMLXWanTrainingPreset(
        objective: .init(sampler: .diffSynth(shift: 5, lower: 0, upper: 1), weighting: .diffSynth, samplesPosterior: false),
        targets: .attentionAndFeedForward, rank: 32, alpha: 32, keepsPaddedText: false, learningRate: 1e-4,
        betas: (0.9, 0.999), weightDecay: 0.01, warmupSteps: 5, warmupStartsAtZero: false, clipGradientNorm: nil,
        format: .diffSynth)

    /// DiffSynth-Studio's Wan 2.2 A14B LoRA scripts for one expert: ``diffSynth`` with the index drawn from
    /// the expert's side of the boundary, `[0, 0.417)` for T2V-A14B's high-noise expert and `[0.417, 1)` for
    /// its low-noise one (timesteps 875 and above, and below; 0.358 and timestep 900 for I2V-A14B).
    /// Introduced in InferKit 0.4.0.
    public static func diffSynth(expert: NFKMLXWanExpert, imageToVideo: Bool) -> NFKMLXWanTrainingPreset {
        let boundary = imageToVideo ? 0.358 : 0.417
        var preset = diffSynth
        preset.objective.sampler = expert == .highNoise
            ? .diffSynth(shift: 5, lower: 0, upper: boundary)
            : .diffSynth(shift: 5, lower: boundary, upper: 1)
        return preset
    }

    /// musubi-tuner's documented Wan recipe (`docs/wan.md`): `shift` sampling at 3.0, no loss weight, the
    /// posterior mean, rank 32 at alpha 1 on every linear layer of the blocks, AdamW at 2e-4 (the recipe
    /// names `adamw8bit`; this runs float32 AdamW with torch's defaults), a constant rate, and the gradient
    /// norm clipped to 1.
    public static let musubi = NFKMLXWanTrainingPreset(
        objective: .init(sampler: .musubiShift(shift: 3, sigmoidScale: 1, minimum: 0, maximum: 1), weighting: .none,
                         samplesPosterior: false),
        targets: .attentionAndFeedForward, rank: 32, alpha: 1, keepsPaddedText: false, learningRate: 2e-4,
        betas: (0.9, 0.999), weightDecay: 0.01, warmupSteps: 0, warmupStartsAtZero: false, clipGradientNorm: 1,
        format: .musubi)

    /// VideoX-Fun's Wan 2.2 Fun LoRA recipe (`scripts/wan2.2_fun/train_control_lora.sh` at 98fffa9): an index
    /// uniform over the scheduler's shift-5 table (``NFKMLXWanSigmaSampler/videoXFun(shift:low:high:)``), on an
    /// A14B expert's side of the entry nearest timestep 900 where `expert` is given; no loss weight, every
    /// element past an error of 50 dropped; the posterior mean; rank 64 at alpha 32 on `q,k,v,ffn.0,ffn.2`;
    /// AdamW at 1e-4 with weight decay 0.03 and epsilon 1e-10; a constant rate; the gradient norm clipped to
    /// 0.05. The adapters save in the kohya layout VideoX-Fun writes beside its PEFT file
    /// (`lora_diffusion_pytorch_model_compatible_with_comfyui.safetensors`). Introduced in InferKit 0.4.0.
    public static func videoXFun(expert: NFKMLXWanExpert? = nil) -> NFKMLXWanTrainingPreset {
        let split = NFKMLXWanSigmaSampler.videoXFunBoundaryIndex(shift: 5, boundary: 0.9)
        let range = expert.map { $0 == .highNoise ? (0, split) : (split, 1000) } ?? (0, 1000)
        var preset = NFKMLXWanTrainingPreset(
            objective: .init(sampler: .videoXFun(shift: 5, low: range.0, high: range.1), weighting: .none,
                             samplesPosterior: false, lossThreshold: 50),
            targets: .queryKeyValueAndFeedForward, rank: 64, alpha: 32, keepsPaddedText: false, learningRate: 1e-4,
            betas: (0.9, 0.999), weightDecay: 0.03, warmupSteps: 0, warmupStartsAtZero: false, clipGradientNorm: 0.05,
            format: .musubi)
        preset.epsilon = 1e-10
        return preset
    }

    public init(objective: NFKMLXWanObjective, targets: NFKMLXWanLoRATargets, rank: Int, alpha: Float,
                keepsPaddedText: Bool, learningRate: Float, betas: (Float, Float), weightDecay: Float, warmupSteps: Int,
                warmupStartsAtZero: Bool, clipGradientNorm: Float?, format: NFKMLXWanLoRAFormat) {
        self.objective = objective
        self.targets = targets
        self.rank = rank
        self.alpha = alpha
        self.keepsPaddedText = keepsPaddedText
        self.learningRate = learningRate
        self.betas = betas
        self.weightDecay = weightDecay
        self.warmupSteps = warmupSteps
        self.warmupStartsAtZero = warmupStartsAtZero
        self.clipGradientNorm = clipGradientNorm
        self.format = format
    }

    /// The preset's learning-rate multiplier for a zero-based update.
    var schedule: NFKMLXLearningRateSchedule {
        let warmup = warmupSteps, fromZero = warmupStartsAtZero
        guard warmup > 0 else { return .constant }
        return NFKMLXLearningRateSchedule { step in
            min(1, Float(fromZero ? step : step + 1) / Float(warmup))
        }
    }
}

/// The layout a trainer saves its adapters in. Each loads back through ``NFKMLXWanLoRA``.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXWanLoRAFormat: Sendable, Equatable {
    /// diffusers' PEFT keys (`transformer.<path>.lora_A.weight`), the rank and alpha under `lora_config`,
    /// as finetrainers saves them.
    case diffusers
    /// The original Wan names under PEFT's adapter level, `blocks.<n>.self_attn.q.lora_A.default.weight`,
    /// the scaling folded into the up weight, as DiffSynth-Studio saves them.
    case diffSynth
    /// musubi-tuner's `lora_unet_<name>.lora_down.weight` / `.lora_up.weight` with a scalar `.alpha`.
    case musubi
}

extension NFKMLXWanVideoGenerator {

    /// Builds the transformer of a text-to-video release directory, ready to fine-tune, at its stored type.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL) throws -> NFKMLXWanTransformerNet {
        try network(directoryURL: directoryURL, expert: .highNoise, quantizationBits: 0)
    }

    /// Builds one expert of a release directory, ready to fine-tune: ``NFKMLXWanExpert/highNoise`` is
    /// `transformer/` (a single-transformer release's only one), ``NFKMLXWanExpert/lowNoise`` an A14B release's
    /// `transformer_2/`. A `quantizationBits` of 2 to 8 packs the blocks' linear layers as each loads, so the
    /// adapters train over a packed base (QLoRA); 0 keeps the stored type. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, expert: NFKMLXWanExpert,
                               quantizationBits: Int) throws -> NFKMLXWanTransformerNet {
        let directory = directoryURL.appendingPathComponent(expert.folder)
        return try loadTransformer(
            try NFKMLXWanRelease.transformerConfiguration(fromHuggingFace: directory.appendingPathComponent("config.json")),
            directory: directory, transformerType: nil, precision: .checkpoint,
            bits: quantizationBits == 0 ? nil : quantizationBits,
            groupSize: NFKMLXLoadOptions.defaultQuantizationGroupSize, streamed: [], adapters: [])
    }

    /// Fine-tunes the text-to-video transformer with LoRA as `preset`'s trainer does, returning each step's
    /// loss.
    ///
    /// The customization path is four calls: ``trainingExample(video:prompt:preset:)`` for each clip,
    /// ``network(directoryURL:)`` to build, this to train, and ``saveAdapters(of:to:preset:)`` to write the
    /// adapters in the trainer's own layout, which a generator applies with ``addAdapter(at:scale:)``.
    ///
    /// - Parameters:
    ///   - net: the transformer to train; the adapters persist on it.
    ///   - examples: one batch per step; the batch's loss is the mean of its examples' losses.
    ///   - preset: the trainer whose objective, targets, and optimizer the run follows.
    ///   - optimizer: nil uses torch's AdamW at the preset's rate, betas, and weight decay.
    ///   - steps: how many updates to run.
    ///   - seed: seeds the draws, the noise, the posterior samples, and the adapters' initialization.
    ///   - accumulationSteps: how many batches each update averages.
    ///   - learningRateSchedule: nil uses the preset's warm-up with the reference optimizer.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///   - recomputesBlocksInBackward: recomputes each block's activations in the backward pass (gradient
    ///     checkpointing), as the trainers' recipes enable it; the gradients are those of the plain backward.
    ///
    /// The trainers run bfloat16 weights under autocast; this runs in the type the weights load at. A step is
    /// multi-second; call it off the render thread.
    ///
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXWanTransformerNet,
        examples: (Int) -> [NFKMLXWanTrainingExample],
        preset: NFKMLXWanTrainingPreset = .finetrainers,
        optimizer: Optimizer? = nil,
        steps: Int,
        seed: UInt64 = 0,
        accumulationSteps: Int = 1,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil,
        recomputesBlocksInBackward: Bool = true
    ) throws -> [Float] {
        let recomputed = net.recomputesBlocksInBackward
        net.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { net.recomputesBlocksInBackward = recomputed }
        var key = MLXRandom.key(seed)
        var batch = [NFKMLXWanTrainingExample]()
        var draws = [NFKMLXWanTrainingDraw]()
        let objective = preset.objective
        let dtype = NFKReferenceRounding.parameterType(of: net)
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: {
                    try NFKMLXLoRA.apply(to: net, rank: preset.rank, alpha: preset.alpha) { path, _ in
                        preset.targets.contains(path)
                    }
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
                    let keys = MLXRandom.split(key: key, into: 4)
                    key = keys[0]
                    draws = objective.sampler.raw(count: batch.count, key: keys[1]).map {
                        objective.sampler.draw($0, weighting: objective.weighting, dtype: dtype)
                    }
                    let noise = batch.enumerated().map { index, example in
                        MLXRandom.normal(example.latent.shape, key: MLXRandom.split(key: keys[2], into: batch.count)[index])
                    }
                    let epsilon = batch.enumerated().map { index, example in
                        MLXRandom.normal(example.latent.shape, key: MLXRandom.split(key: keys[3], into: batch.count)[index])
                    }
                    return noise + epsilon
                },
                loss: { net, arrays in
                    let count = batch.count
                    let losses = (0 ..< count).map { index in
                        objective.score(net, example: batch[index], draw: draws[index], noise: arrays[index],
                                        epsilon: arrays[count + index])
                    }
                    return MLX.stacked(losses).mean()
                },
                clipGradientNorm: preset.clipGradientNorm, accumulationSteps: accumulationSteps,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
        }
    }

    /// Writes the adapters `net` carries in `preset`'s trainer's layout.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXWanTransformerNet, to url: URL,
                                    preset: NFKMLXWanTrainingPreset = .finetrainers) throws {
        var arrays = [String: MLXArray]()
        var metadata = [String: String]()
        var rank = 0
        for (path, layer) in net.leafModules().flattened() {
            guard let adapter = layer as? NFKMLXLoRALinear else { continue }
            // Module `[in, rank]` and `[rank, out]` are PEFT's `lora_A [rank, in]` and `lora_B [out, rank]`.
            let down = adapter.loraA.transposed(1, 0), up = adapter.loraB.transposed(1, 0)
            rank = down.dim(0)
            switch preset.format {
            case .diffusers:
                arrays["transformer.\(path).lora_A.weight"] = down
                arrays["transformer.\(path).lora_B.weight"] = up
            case .diffSynth:
                let name = try originalName(path)
                arrays["\(name).lora_A.default.weight"] = down
                arrays["\(name).lora_B.default.weight"] = up * adapter.scale
            case .musubi:
                let name = "lora_unet_" + (try originalName(path)).replacingOccurrences(of: ".", with: "_")
                arrays["\(name).lora_down.weight"] = down
                arrays["\(name).lora_up.weight"] = up
                arrays["\(name).alpha"] = MLXArray(adapter.scale * Float(down.dim(0)))
            }
        }
        if preset.format == .diffusers {
            let configuration: [String: Any] = ["r": rank, "lora_alpha": preset.alpha, "init_lora_weights": true]
            metadata["lora_config"] = String(decoding: try JSONSerialization.data(withJSONObject: configuration,
                                                                                    options: [.sortedKeys]), as: UTF8.self)
            metadata["format"] = "pt"
        }
        try MLX.save(arrays: arrays, metadata: metadata, url: url)
    }

    /// The original Wan name of a text-to-video module path, ``NFKMLXWanLoRA/textToVideoPath(original:)``
    /// inverted for the blocks' layers.
    static func originalName(_ path: String) throws -> String {
        let parts = path.split(separator: ".").map(String.init)
        guard parts.count >= 4, parts[0] == "blocks" || parts[0] == "vace_blocks" else {
            throw NFKMLXError.unsupportedConfiguration("\(path) is not a block layer a trainer's layout names")
        }
        let block = "\(parts[0]).\(parts[1])"
        let rest = parts[2...].joined(separator: ".")
        let names = ["attn1.to_q": "self_attn.q", "attn1.to_k": "self_attn.k", "attn1.to_v": "self_attn.v",
                     "attn1.to_out.0": "self_attn.o", "attn2.to_q": "cross_attn.q", "attn2.to_k": "cross_attn.k",
                     "attn2.to_v": "cross_attn.v", "attn2.to_out.0": "cross_attn.o", "ffn.net.0.proj": "ffn.0",
                     "ffn.net.2": "ffn.2"]
        guard let name = names[rest] else {
            throw NFKMLXError.unsupportedConfiguration("\(path) has no original Wan name")
        }
        return "\(block).\(name)"
    }
}
