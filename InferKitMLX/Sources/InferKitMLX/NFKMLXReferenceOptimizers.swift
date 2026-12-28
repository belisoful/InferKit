//
//  NFKMLXReferenceOptimizers.swift
//  InferKitMLX
//
//  The optimizers the fine-tuning recipes default to, built the way PyTorch builds them.
//
//  mlx-swift's `Adam` and `AdamW` leave the bias correction of the moment estimates out unless asked
//  for it, and every PyTorch Adam applies it. Without it each update is `(1 − β1ᵗ) / √(1 − β2ᵗ)` times
//  the reference's: with betas 0.9 and 0.999 that is 3.2 at step one, about 6.5 near step ten, and
//  still 1.3 at step one thousand, so a short on-device run takes steps several times larger than the
//  recipe it ports (with β1 0.5, sixteen times at step one). The training configurations the recipes
//  port also name parameter groups: SAM 2, SAM 3, and SegFormer give biases and normalization weights
//  no weight decay, SegFormer trains its decode head at ten times the base rate, and SAM 2 trains its
//  image encoder at a lower rate that falls further per trunk layer.
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers

enum NFKMLXReferenceOptimizers {

    /// `torch.optim.AdamW`: bias-corrected, with the weight decay applied to the parameter rather than
    /// the gradient. Its state can be checkpointed and resumed.
    static func adamW(learningRate: Float, betas: (Float, Float) = (0.9, 0.999), eps: Float = 1e-8,
                      weightDecay: Float) -> NFKMLXAdam {
        NFKMLXAdam(learningRate: learningRate, betas: betas, eps: eps, weightDecay: weightDecay, biasCorrection: true)
    }

    /// `torch.optim.Adam` with its `weight_decay` as L2 regularization: the decay joins the gradient
    /// before the moment estimates. Bias-corrected, as torch's is.
    static func l2Adam(learningRate: Float, weightDecay: Float) -> NFKMLXAdam {
        NFKMLXAdam(learningRate: learningRate, l2: weightDecay, biasCorrection: true)
    }

    /// `torch.optim.Adam` with L2 weight decay over two parameter groups: `weightDecay` on every
    /// parameter the predicate does not exempt, none on the ones it does.
    static func l2Adam(learningRate: Float, weightDecay: Float,
                       exempting exempt: @escaping (String) -> Bool) -> Optimizer {
        MultiOptimizer(optimizers: [l2Adam(learningRate: learningRate, weightDecay: 0),
                                    l2Adam(learningRate: learningRate, weightDecay: weightDecay)],
                       filters: [{ key, _ in exempt(key) }])
    }

    /// speculators' optimizer pair: `torch.optim.Muon` over every trainable matrix (two dimensions, each
    /// above one) whose path names no part in `adamWParts`, and `torch.optim.AdamW` over the rest. Both
    /// take `learningRate`; Muon scales it to match AdamW's update size.
    static func muonAdamW(learningRate: Float, weightDecay: Float, muonWeightDecay: Float,
                          adamWParts: [String]) -> Optimizer {
        let muon = NFKMLXMuon(learningRate: learningRate, weightDecay: muonWeightDecay, rateAdjustment: .matchRMSAdamW)
        return MultiOptimizer(optimizers: [muon, adamW(learningRate: learningRate, weightDecay: weightDecay)],
                              filters: [{ key, gradient in
                                  gradient.ndim == 2 && Swift.min(gradient.dim(0), gradient.dim(1)) > 1
                                      && !adamWParts.contains { key.contains($0) }
                              }])
    }

    /// `torch.optim.AdamW` over two parameter groups: `weightDecay` on every parameter the predicate
    /// does not exempt, none on the ones it does.
    static func adamW(learningRate: Float, weightDecay: Float,
                      exempting exempt: @escaping (String) -> Bool) -> Optimizer {
        MultiOptimizer(optimizers: [adamW(learningRate: learningRate, weightDecay: 0),
                                    adamW(learningRate: learningRate, weightDecay: weightDecay)],
                       filters: [{ key, _ in exempt(key) }])
    }

    /// `torch.optim.AdamW` over the parameter groups a configuration names: `group` gives each of
    /// `module`'s trainable parameters its rate (as a multiple of `learningRate`) and its weight decay,
    /// and the parameters that agree on both share one optimizer. Build it after freezing.
    static func adamW(learningRate: Float, betas: (Float, Float) = (0.9, 0.999), over module: Module,
                      group: (String) -> (rateScale: Float, weightDecay: Float)) -> Optimizer {
        var settings = [(rateScale: Float, weightDecay: Float)]()
        var members = [Set<String>]()
        for (key, _) in module.trainableParameters().flattened() {
            let setting = group(key)
            if let index = settings.firstIndex(where: { $0 == setting }) {
                members[index].insert(key)
            } else {
                settings.append(setting)
                members.append([key])
            }
        }
        let optimizers = settings.map {
            adamW(learningRate: learningRate * $0.rateScale, betas: betas, weightDecay: $0.weightDecay)
        }
        guard optimizers.count > 1 else {
            return optimizers.first ?? adamW(learningRate: learningRate, betas: betas, weightDecay: 0)
        }
        let filters = members.dropLast().map { keys in { (key: String, _: MLXArray) in keys.contains(key) } }
        return MultiOptimizer(optimizers: optimizers, filters: Array(filters))
    }

    /// fairseq's `adam` (`fairseq/optim/adam.py`, v0.12.2), with its decoupled weight decay on every
    /// parameter, as the TrOCR recipes train.
    static func fairseqAdam(learningRate: Float, betas: (Double, Double) = (0.9, 0.999), eps: Float = 1e-8,
                            weightDecay: Float) -> NFKMLXFairseqAdam {
        NFKMLXFairseqAdam(learningRate: learningRate, betas: betas, eps: eps, weightDecay: weightDecay)
    }

    /// timm's `RAdam` as `create_optimizer_v2` builds it: two groups, with no weight decay on a
    /// parameter of one dimension or fewer or one whose name ends in `.bias` (timm's
    /// `param_groups_weight_decay`), and `weightDecay` on the rest.
    static func rAdam(learningRate: Float, weightDecay: Float) -> Optimizer {
        MultiOptimizer(optimizers: [NFKMLXRAdam(learningRate: learningRate, weightDecay: 0),
                                    NFKMLXRAdam(learningRate: learningRate, weightDecay: weightDecay)],
                       filters: [{ key, parameter in parameter.ndim <= 1 || key.hasSuffix(".bias") }])
    }

    /// The paths of the `LayerNorm`s under `module`, each with a trailing `.`, for a configuration that
    /// exempts `torch.nn.LayerNorm` by class. `excluding` names the ones that are another class in the
    /// reference (a channel-wise `LayerNorm2d`, built here as a `LayerNorm`), matched as path suffixes.
    static func layerNormPrefixes(in module: Module, excluding: [String] = []) -> [String] {
        module.leafModules().flattened().compactMap { path, leaf in
            guard leaf is LayerNorm, !excluding.contains(where: { path.hasSuffix($0) }) else { return nil }
            return path + "."
        }
    }

    /// The SAM configurations' no-decay group: a parameter whose name contains `bias`, and every
    /// parameter of a `torch.nn.LayerNorm`.
    static func biasOrLayerNorm(_ layerNorms: [String]) -> (String) -> Bool {
        { key in key.contains("bias") || layerNorms.contains(where: { key.hasPrefix($0) }) }
    }

    /// `torch.optim.SGD` over the parameter groups a configuration names: `group` gives each of
    /// `module`'s trainable parameters its rate (as a multiple of `learningRate`) and its weight decay,
    /// which joins the gradient, and the parameters that agree on both share one optimizer. Build it
    /// after freezing.
    static func sgd(learningRate: Float, momentum: Float, over module: Module,
                    group: (String) -> (rateScale: Float, weightDecay: Float)) -> Optimizer {
        var settings = [(rateScale: Float, weightDecay: Float)]()
        var members = [Set<String>]()
        for (key, _) in module.trainableParameters().flattened() {
            let setting = group(key)
            if let index = settings.firstIndex(where: { $0 == setting }) {
                members[index].insert(key)
            } else {
                settings.append(setting)
                members.append([key])
            }
        }
        let optimizers = settings.map {
            NFKMLXSGD(learningRate: learningRate * $0.rateScale, momentum: momentum, weightDecay: $0.weightDecay)
        }
        guard optimizers.count > 1 else {
            return optimizers.first ?? NFKMLXSGD(learningRate: learningRate, momentum: momentum)
        }
        let filters = members.dropLast().map { keys in { (key: String, _: MLXArray) in keys.contains(key) } }
        return MultiOptimizer(optimizers: optimizers, filters: Array(filters))
    }
}

/// Keras's `Adam` (`keras/src/optimizers/adam.py`, TensorFlow 2.15), which places epsilon differently
/// from PyTorch's.
///
/// Keras folds both bias corrections into the step size and adds epsilon to the square root of the
/// uncorrected second moment: `α = lr·√(1 − β₂ᵗ)/(1 − β₁ᵗ)`, then `θ −= α·m/(√v + ε)`. PyTorch adds
/// epsilon to the corrected one, `√(v/(1 − β₂ᵗ)) + ε`, so the two agree only when epsilon is negligible
/// against the gradient. The moments update in Keras's own form, `m += (g − m)(1 − β₁)`, and every
/// per-step scalar is a single-precision value, as the reference computes them for a float32 variable.
/// Epsilon defaults to Keras's 1e-7. A variable's constraint is not the optimizer's business here; the
/// trainer applies it after the update, as `apply_gradients` does. Caffe's `AdamSolver` takes the same
/// form, its weight decay joining the gradient first (`l2`).
///
/// It adopts `Optimizer` directly for the reason ``NFKMLXRAdam`` does.
final class NFKMLXKerasAdam: Optimizer, NFKMLXRateScheduled {
    var learningRate: Float
    let beta1: Float
    let beta2: Float
    let epsilon: Float
    /// The L2 weight decay added to each gradient before the moments.
    let l2: Float

    /// Each parameter's moments and step, keyed by its flattened path.
    var moments = [String: (m: MLXArray, v: MLXArray, step: Int)]()

    init(learningRate: Float, beta1: Float = 0.9, beta2: Float = 0.999, epsilon: Float = 1e-7, l2: Float = 0) {
        self.learningRate = learningRate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.l2 = l2
    }

    func update(model: Module, gradients: ModuleParameters) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var updated = [(String, MLXArray)]()
        for (key, raw) in gradients.flattened() {
            guard let parameter = parameters[key] else { continue }
            let gradient = l2 == 0 ? raw : raw + l2 * parameter
            let previous = moments[key] ?? (MLXArray.zeros(like: parameter), MLXArray.zeros(like: parameter), 0)
            let step = previous.step + 1
            let m = previous.m + (gradient - previous.m) * (1 - beta1)
            let v = previous.v + (square(gradient) - previous.v) * (1 - beta2)
            moments[key] = (m, v, step)

            let beta1Power = Foundation.powf(beta1, Float(step))
            let beta2Power = Foundation.powf(beta2, Float(step))
            let alpha = learningRate * (1 - beta2Power).squareRoot() / (1 - beta1Power)
            updated.append((key, parameter - (m * alpha) / (sqrt(v) + epsilon)))
        }
        model.update(parameters: ModuleParameters.unflattened(updated))
    }

    func innerState() -> [MLXArray] {
        moments.values.flatMap { [$0.m, $0.v] }
    }
}

/// fairseq's `adam` (`fairseq/optim/adam.py`, v0.12.2), the optimizer microsoft/unilm's TrOCR recipes
/// train with.
///
/// Its update is the Keras form with PyTorch's moments: `m = β₁m + (1 − β₁)g`, `v = β₂v + (1 − β₂)g²`,
/// then `θ −= lr·√(1 − β₂ᵗ)/(1 − β₁ᵗ) · m/(√v + ε)`, so epsilon joins the square root of the
/// uncorrected second moment where `torch.optim.AdamW` adds it after the correction. The weight decay
/// shrinks the parameter by `weightDecay · lr` before that step, decoupled from the gradient, on every
/// parameter. The step size is computed in double precision, as the reference computes it in Python.
///
/// It adopts `Optimizer` directly for the reason ``NFKMLXRAdam`` does.
final class NFKMLXFairseqAdam: Optimizer, NFKMLXRateScheduled {
    var learningRate: Float
    let betas: (Double, Double)
    let eps: Float
    let weightDecay: Float

    /// Each parameter's moments and step, keyed by its flattened path.
    var moments = [String: (m: MLXArray, v: MLXArray, step: Int)]()

    init(learningRate: Float, betas: (Double, Double) = (0.9, 0.999), eps: Float = 1e-8, weightDecay: Float = 0) {
        self.learningRate = learningRate
        self.betas = betas
        self.eps = eps
        self.weightDecay = weightDecay
    }

    func update(model: Module, gradients: ModuleParameters) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let (b1, b2) = betas
        var updated = [(String, MLXArray)]()
        for (key, gradient) in gradients.flattened() {
            guard let parameter = parameters[key] else { continue }
            let previous = moments[key] ?? (MLXArray.zeros(like: parameter), MLXArray.zeros(like: parameter), 0)
            let step = previous.step + 1
            let m = Float(b1) * previous.m + Float(1 - b1) * gradient
            let v = Float(b2) * previous.v + Float(1 - b2) * square(gradient)
            moments[key] = (m, v, step)

            let rate = Double(learningRate)
            let stepSize: Double = rate * (1 - Foundation.pow(b2, Double(step))).squareRoot()
                / (1 - Foundation.pow(b1, Double(step)))
            var next = parameter
            if weightDecay != 0 {
                next = next - Float(Double(weightDecay) * rate) * next
            }
            updated.append((key, next - Float(stepSize) * (m / (sqrt(v) + eps))))
        }
        model.update(parameters: ModuleParameters.unflattened(updated))
    }

    func innerState() -> [MLXArray] {
        moments.values.flatMap { [$0.m, $0.v] }
    }
}

/// timm's `RAdam` (`timm/optim/radam.py`, unchanged through timm 0.9): Adam with the variance of the
/// adaptive rate rectified. While the length of the approximated simple moving average is under 5 the
/// step is the bias-corrected momentum alone, unnormalized; from there on it is the bias-corrected
/// Adam step scaled by the rectification term. The weight decay shrinks the parameter directly by
/// `weightDecay · learningRate`, decoupled from the gradient, on every step.
///
/// It adopts `Optimizer` directly because mlx-swift's `OptimizerBase` and `AdamState` expose no
/// initializer outside their module. The per-step scalars are computed in double precision, as the
/// reference computes them in Python.
final class NFKMLXRAdam: Optimizer, NFKMLXRateScheduled {
    var learningRate: Float
    let betas: (Double, Double)
    let eps: Float
    let weightDecay: Float

    /// Each parameter's moments and step, keyed by its flattened path.
    var moments = [String: (m: MLXArray, v: MLXArray, step: Int)]()

    init(learningRate: Float, betas: (Double, Double) = (0.9, 0.999), eps: Float = 1e-8, weightDecay: Float = 0) {
        self.learningRate = learningRate
        self.betas = betas
        self.eps = eps
        self.weightDecay = weightDecay
    }

    func update(model: Module, gradients: ModuleParameters) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let (b1, b2) = betas
        var updated = [(String, MLXArray)]()
        for (key, gradient) in gradients.flattened() {
            guard let parameter = parameters[key] else { continue }
            let previous = moments[key] ?? (MLXArray.zeros(like: parameter), MLXArray.zeros(like: parameter), 0)
            let step = previous.step + 1
            let m = Float(b1) * previous.m + Float(1 - b1) * gradient
            let v = Float(b2) * previous.v + Float(1 - b2) * square(gradient)
            moments[key] = (m, v, step)

            let b2t: Double = Foundation.pow(b2, Double(step))
            let momentumCorrection: Double = 1 - Foundation.pow(b1, Double(step))
            let smaMaximum: Double = 2 / (1 - b2) - 1
            let sma: Double = smaMaximum - 2 * Double(step) * b2t / (1 - b2t)
            let rate = Double(learningRate)
            let stepSize: Double
            if sma >= 5 {
                let variance: Double = (1 - b2t) * (sma - 4) / (smaMaximum - 4)
                let rectification: Double = (variance * (sma - 2) / sma * smaMaximum / (smaMaximum - 2)).squareRoot()
                stepSize = rate * rectification / momentumCorrection
            } else {
                stepSize = rate / momentumCorrection
            }
            var next = parameter
            if weightDecay != 0 {
                next = next - Float(Double(weightDecay) * rate) * next
            }
            let direction = sma >= 5 ? m / (sqrt(v) + eps) : m
            updated.append((key, next - Float(stepSize) * direction))
        }
        model.update(parameters: ModuleParameters.unflattened(updated))
    }

    func innerState() -> [MLXArray] {
        moments.values.flatMap { [$0.m, $0.v] }
    }
}

/// The Keras, timm, and fairseq forms keep the same state, each parameter's two moments and its step.
protocol NFKMLXMomentOptimizer: NFKMLXResumableOptimizer, AnyObject {
    var moments: [String: (m: MLXArray, v: MLXArray, step: Int)] { get set }
}

extension NFKMLXMomentOptimizer {
    func stateArrays() -> [String: MLXArray] {
        var arrays = [String: MLXArray]()
        for (key, state) in moments {
            arrays["\(key).m"] = state.m
            arrays["\(key).v"] = state.v
            arrays["\(key).step"] = MLXArray(Int32(state.step))
        }
        return arrays
    }

    func restore(stateArrays: [String: MLXArray]) throws {
        var restored = [String: (m: MLXArray, v: MLXArray, step: Int)]()
        for (key, value) in stateArrays where key.hasSuffix(".step") {
            let path = String(key.dropLast(".step".count))
            guard let m = stateArrays["\(path).m"], let v = stateArrays["\(path).v"] else {
                throw NFKMLXError.checkpointNotReadable("optimizer state for \(path) is missing a moment")
            }
            restored[path] = (m, v, Int(value.item(Int32.self)))
        }
        moments = restored
    }
}

extension NFKMLXKerasAdam: NFKMLXMomentOptimizer {}
extension NFKMLXRAdam: NFKMLXMomentOptimizer {}
extension NFKMLXFairseqAdam: NFKMLXMomentOptimizer {}

/// `torch.optim.Adam` with `amsgrad=True`, as PANNs trains: the second-moment estimate in the denominator
/// is the running maximum of every estimate so far, which keeps a parameter's step from growing when its
/// gradients shrink. Bias-corrected, with the moments updated as torch's `lerp_` and `addcmul_` write
/// them and the per-step scalars in double precision, as the reference computes them in Python.
///
/// A weight decay makes it `torch.optim.AdamW(amsgrad=True)`: the decay shrinks the parameter before the step.
final class NFKMLXAMSGrad: Optimizer, NFKMLXRateScheduled {
    var learningRate: Float
    let betas: (Double, Double)
    let eps: Float
    /// The weight decay at each update, counted from zero. Nil decays nothing.
    let weightDecay: ((Int) -> Double)?
    /// What of the step a parameter takes, element by element, for the ones that take another than the whole of it.
    let rateScales: [String: MLXArray]

    /// Each parameter's moments, the running maximum of its second moment, and its step, keyed by its
    /// flattened path.
    var moments = [String: (m: MLXArray, v: MLXArray, maximumV: MLXArray, step: Int)]()

    init(learningRate: Float, betas: (Double, Double) = (0.9, 0.999), eps: Float = 1e-8,
         weightDecay: ((Int) -> Double)? = nil, rateScales: [String: MLXArray] = [:]) {
        self.learningRate = learningRate
        self.betas = betas
        self.eps = eps
        self.weightDecay = weightDecay
        self.rateScales = rateScales
    }

    func update(model: Module, gradients: ModuleParameters) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let (b1, b2) = betas
        var updated = [(String, MLXArray)]()
        for (key, gradient) in gradients.flattened() {
            guard var parameter = parameters[key] else { continue }
            let zeros = MLXArray.zeros(like: parameter)
            let previous = moments[key] ?? (zeros, zeros, zeros, 0)
            if let weightDecay {
                parameter = parameter * Float(1 - Double(learningRate) * weightDecay(previous.step))
            }
            let step = previous.step + 1
            let m = previous.m + Float(1 - b1) * (gradient - previous.m)
            let v = Float(b2) * previous.v + Float(1 - b2) * square(gradient)
            let maximumV = maximum(previous.maximumV, v)
            moments[key] = (m, v, maximumV, step)

            let stepSize = Double(learningRate) / (1 - Foundation.pow(b1, Double(step)))
            let correction = (1 - Foundation.pow(b2, Double(step))).squareRoot()
            let denominator = sqrt(maximumV) / Float(correction) + eps
            let change = Float(stepSize) * (m / denominator)
            updated.append((key, parameter - (rateScales[key].map { $0 * change } ?? change)))
        }
        model.update(parameters: ModuleParameters.unflattened(updated))
    }

    func innerState() -> [MLXArray] {
        moments.values.flatMap { [$0.m, $0.v, $0.maximumV] }
    }
}

extension NFKMLXAMSGrad: NFKMLXResumableOptimizer {
    func stateArrays() -> [String: MLXArray] {
        var arrays = [String: MLXArray]()
        for (key, state) in moments {
            arrays["\(key).m"] = state.m
            arrays["\(key).v"] = state.v
            arrays["\(key).maximumV"] = state.maximumV
            arrays["\(key).step"] = MLXArray(Int32(state.step))
        }
        return arrays
    }

    func restore(stateArrays: [String: MLXArray]) throws {
        var restored = [String: (m: MLXArray, v: MLXArray, maximumV: MLXArray, step: Int)]()
        for (key, value) in stateArrays where key.hasSuffix(".step") {
            let path = String(key.dropLast(".step".count))
            guard let m = stateArrays["\(path).m"], let v = stateArrays["\(path).v"],
                  let maximumV = stateArrays["\(path).maximumV"] else {
                throw NFKMLXError.checkpointNotReadable("optimizer state for \(path) is missing a moment")
            }
            restored[path] = (m, v, maximumV, Int(value.item(Int32.self)))
        }
        moments = restored
    }
}
