//
//  NFKMLXResumableOptimizers.swift
//  InferKitMLX
//
//  Optimizers whose per-parameter state a training checkpoint writes and a resumed run restores.
//
//  mlx-swift's `OptimizerBase` keeps its state in internal storage keyed by the parameter tree, with
//  no way to read it by parameter name or to set it, so a run resumed from a weights-only checkpoint
//  restarts Adam's moments at zero and takes its first steps several times too large. These types
//  compute exactly what mlx-swift's `Adam`, `AdamW`, and `SGD` compute, operation for operation, and
//  keep their state by parameter path where a checkpoint can reach it.
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// An optimizer whose state a training checkpoint can write and a resumed run can restore.
///
/// Introduced in InferKit 0.4.0.
public protocol NFKMLXResumableOptimizer: Optimizer {

    /// The optimizer's state, keyed by parameter path and slot.
    func stateArrays() -> [String: MLXArray]

    /// Replaces the optimizer's state with arrays ``stateArrays()`` produced.
    func restore(stateArrays: [String: MLXArray]) throws
}

/// Reads and writes the state of an optimizer, including each group of a `MultiOptimizer`.
enum NFKMLXOptimizerState {

    /// The state of `optimizer`, each `MultiOptimizer` group under its index.
    static func arrays(of optimizer: Optimizer) throws -> [String: MLXArray] {
        if let resumable = optimizer as? NFKMLXResumableOptimizer {
            return resumable.stateArrays()
        }
        if let groups = optimizer as? MultiOptimizer {
            var arrays = [String: MLXArray]()
            for (index, group) in groups.optimizers.enumerated() {
                for (key, value) in try Self.arrays(of: group) {
                    arrays["\(index)/\(key)"] = value
                }
            }
            return arrays
        }
        throw NFKMLXError.unsupportedConfiguration(
            "\(type(of: optimizer)) keeps its state where a checkpoint cannot read it; use a "
            + "recipe's reference optimizer or an NFKMLXResumableOptimizer such as NFKMLXAdam")
    }

    /// Restores `arrays` into `optimizer`, each `MultiOptimizer` group from its index.
    static func restore(_ arrays: [String: MLXArray], into optimizer: Optimizer) throws {
        if let resumable = optimizer as? NFKMLXResumableOptimizer {
            try resumable.restore(stateArrays: arrays)
            return
        }
        if let groups = optimizer as? MultiOptimizer {
            for (index, group) in groups.optimizers.enumerated() {
                let prefix = "\(index)/"
                let own = arrays.filter { $0.key.hasPrefix(prefix) }
                try restore(Dictionary(uniqueKeysWithValues: own.map { (String($0.key.dropFirst(prefix.count)), $0.value) }),
                            into: group)
            }
            return
        }
        _ = try Self.arrays(of: optimizer)
    }

    /// Writes `optimizer`'s state, the state a seeded run draws from, what the recipe carries between steps, and the
    /// number of completed updates to `url`, through a scratch file so a process killed mid-write leaves the previous
    /// file whole.
    static func save(_ optimizer: Optimizer, randomState: MLXRandom.RandomState? = nil, carrying: [NFKMLXCarriedState] = [],
                     completedSteps: Int, to url: URL) throws {
        var arrays = try Self.arrays(of: optimizer)
        arrays.merge(NFKMLXCarriedState.arrays(of: carrying)) { $1 }
        arrays[randomStateKey] = randomState?.innerState().first
        eval(Array(arrays.values))
        let scratch = url.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).safetensors")
        try MLX.save(arrays: arrays, metadata: [completedStepsKey: "\(completedSteps)"], url: scratch)
        _ = try FileManager.default.replaceItemAt(url, withItemAt: scratch)
    }

    /// Reads a state file ``save(_:randomState:carrying:completedSteps:to:)`` wrote, returning the optimizer's arrays, the
    /// step count, the run's random state, which is nil in a file that holds none, and what the recipe carried.
    static func load(from url: URL) throws -> (arrays: [String: MLXArray], completedSteps: Int, randomState: MLXArray?,
                                               carried: [String: MLXArray]) {
        var (arrays, metadata) = try loadArraysAndMetadata(url: url)
        guard let steps = metadata[completedStepsKey].flatMap(Int.init) else {
            throw NFKMLXError.checkpointNotReadable("\(url.path) is not an optimizer-state file")
        }
        let randomState = arrays.removeValue(forKey: randomStateKey)
        let carried = NFKMLXCarriedState.remove(from: &arrays)
        return (arrays, steps, randomState, carried)
    }

    /// Continues `randomState` from a stored state. Either is nil for a run or a file without one.
    ///
    /// @discussion A state is a key, the two halves of the 64-bit seed that makes it. Seeding takes the state's lock, which
    /// MLX's global state needs: another thread may draw from it.
    static func restore(_ stored: MLXArray?, into randomState: MLXRandom.RandomState?) {
        guard let halves = stored?.asArray(UInt32.self), halves.count == 2 else { return }
        randomState?.seed(UInt64(halves[0]) << 32 | UInt64(halves[1]))
    }

    static let completedStepsKey = "inferkit.completed_steps"
    static let randomStateKey = "inferkit.random_state"
}

/// Per-parameter state keyed by path, shared by the resumable optimizers.
private func restoredSlots(_ arrays: [String: MLXArray], slots: [String]) throws -> [String: [MLXArray]] {
    var grouped = [String: [String: MLXArray]]()
    for (key, value) in arrays {
        guard let dot = key.lastIndex(of: "."), slots.contains(String(key[key.index(after: dot)...])) else {
            throw NFKMLXError.checkpointNotReadable("optimizer state key \(key) names no slot of \(slots)")
        }
        grouped[String(key[..<dot]), default: [:]][String(key[key.index(after: dot)...])] = value
    }
    return try grouped.mapValues { values in
        try slots.map { slot in
            guard let value = values[slot] else {
                throw NFKMLXError.checkpointNotReadable("optimizer state is missing the \(slot) slot")
            }
            return value
        }
    }
}

/// Adam, AdamW, and Adam with L2 regularization, computing what mlx-swift's `Adam` and `AdamW`
/// compute, with state a checkpoint can carry.
///
/// - `weightDecay` shrinks the parameter by `learningRate · weightDecay` before the step, as
///   `torch.optim.AdamW` and mlx-swift's `AdamW` do.
/// - `l2` joins the gradient as `l2 · θ` before the moments, as `torch.optim.Adam`'s `weight_decay` does.
/// - `biasCorrection` applies PyTorch's correction of both moments; mlx-swift leaves it off by default.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXAdam: NFKMLXResumableOptimizer, NFKMLXRateScheduled {
    public var learningRate: Float
    public let betas: (Float, Float)
    public let eps: Float
    public let weightDecay: Float
    public let l2: Float
    public let biasCorrection: Bool

    private var moments = [String: (m: MLXArray, v: MLXArray, step: MLXArray)]()

    public init(learningRate: Float, betas: (Float, Float) = (0.9, 0.999), eps: Float = 1e-8,
                weightDecay: Float = 0, l2: Float = 0, biasCorrection: Bool = true) {
        self.learningRate = learningRate
        self.betas = betas
        self.eps = eps
        self.weightDecay = weightDecay
        self.l2 = l2
        self.biasCorrection = biasCorrection
    }

    public func update(model: Module, gradients: ModuleParameters) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let (b1, b2) = betas
        var updated = [(String, MLXArray)]()
        for (key, gradient) in gradients.flattened() {
            guard var parameter = parameters[key] else { continue }
            var gradient = gradient
            if l2 != 0 {
                gradient = gradient + l2 * parameter
            }
            if weightDecay != 0 {
                parameter = parameter * (1 - learningRate * weightDecay)
            }
            let previous = moments[key]
                ?? (MLXArray.zeros(like: parameter), MLXArray.zeros(like: parameter), MLXArray(0))
            let step = previous.step + 1
            let m = b1 * previous.m + (1 - b1) * gradient
            let v = b2 * previous.v + (1 - b2) * square(gradient)
            let change: MLXArray
            if biasCorrection {
                let c1 = learningRate / (1 - pow(b1, step))
                let c2 = rsqrt(1 - pow(b2, step))
                change = (c1 * m) / (sqrt(v) * c2 + eps)
            } else {
                change = learningRate * m / (sqrt(v) + eps)
            }
            moments[key] = (m, v, step)
            updated.append((key, parameter - change))
        }
        model.update(parameters: ModuleParameters.unflattened(updated))
    }

    public func innerState() -> [MLXArray] {
        moments.values.flatMap { [$0.m, $0.v, $0.step] }
    }

    public func stateArrays() -> [String: MLXArray] {
        var arrays = [String: MLXArray]()
        for (key, state) in moments {
            arrays["\(key).m"] = state.m
            arrays["\(key).v"] = state.v
            arrays["\(key).step"] = state.step
        }
        return arrays
    }

    public func restore(stateArrays: [String: MLXArray]) throws {
        moments = try restoredSlots(stateArrays, slots: ["m", "v", "step"]).mapValues { ($0[0], $0[1], $0[2]) }
    }
}

/// Stochastic gradient descent with momentum, computing what mlx-swift's `SGD` computes, with state a
/// checkpoint can carry. `weightDecay` joins the gradient (L2), as in `torch.optim.SGD`.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXSGD: NFKMLXResumableOptimizer, NFKMLXRateScheduled {
    public var learningRate: Float
    public let momentum: Float
    public let weightDecay: Float
    public let dampening: Float
    public let nesterov: Bool

    private var velocities = [String: MLXArray]()

    public init(learningRate: Float, momentum: Float = 0, weightDecay: Float = 0, dampening: Float = 0,
                nesterov: Bool = false) {
        self.learningRate = learningRate
        self.momentum = momentum
        self.weightDecay = weightDecay
        self.dampening = dampening
        self.nesterov = nesterov
    }

    public func update(model: Module, gradients: ModuleParameters) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var updated = [(String, MLXArray)]()
        for (key, gradient) in gradients.flattened() {
            guard let parameter = parameters[key] else { continue }
            var gradient = gradient
            if weightDecay != 0 {
                gradient = gradient + weightDecay * parameter
            }
            guard momentum > 0 else {
                updated.append((key, parameter - learningRate * gradient))
                continue
            }
            var v = (velocities[key] ?? MLXArray.zeros(like: parameter)) * momentum
            v = dampening > 0 ? v + (1 - dampening) * gradient : v + gradient
            velocities[key] = v
            updated.append((key, parameter - learningRate * (nesterov ? gradient + momentum * v : v)))
        }
        model.update(parameters: ModuleParameters.unflattened(updated))
    }

    public func innerState() -> [MLXArray] {
        Array(velocities.values)
    }

    public func stateArrays() -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: velocities.map { ("\($0.key).velocity", $0.value) })
    }

    public func restore(stateArrays: [String: MLXArray]) throws {
        velocities = try restoredSlots(stateArrays, slots: ["velocity"]).mapValues { $0[0] }
    }
}

/// `torch.optim.Muon`: Nesterov momentum on each matrix's gradient, orthogonalized by Newton–Schulz steps in
/// bfloat16, with the weight decay applied to the parameter at the base rate and the update at a rate the
/// matrix's shape adjusts. Every parameter it updates is two-dimensional.
///
/// @discussion mlx-swift's `Muon` adds the weight decay to the gradient before the momentum, orthogonalizes
/// in the gradient's own type, and always scales the rate by `√max(1, rows / columns)`. This type follows
/// PyTorch 2.9 and later in all three, which is what a recipe porting a `torch.optim.Muon` run needs.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXMuon: NFKMLXResumableOptimizer, NFKMLXRateScheduled {

    /// How the rate scales with a matrix's shape `[rows, columns]`, torch's `adjust_lr_fn`.
    public enum RateAdjustment: Sendable {
        /// `√max(1, rows / columns)`, torch's default.
        case original
        /// `0.2 · √max(rows, columns)`, which matches the update's root mean square to AdamW's.
        case matchRMSAdamW
        /// `√(rows / columns)`.
        case spectralUnclamped
    }

    public var learningRate: Float
    public let momentum: Float
    public let weightDecay: Float
    public let nesterov: Bool
    public let coefficients: (Float, Float, Float)
    public let eps: Float
    public let newtonSchulzSteps: Int
    public let rateAdjustment: RateAdjustment

    private var buffers = [String: MLXArray]()

    public init(learningRate: Float = 1e-3, momentum: Float = 0.95, weightDecay: Float = 0.1, nesterov: Bool = true,
                coefficients: (Float, Float, Float) = (3.4445, -4.775, 2.0315), eps: Float = 1e-7,
                newtonSchulzSteps: Int = 5, rateAdjustment: RateAdjustment = .original) {
        self.learningRate = learningRate
        self.momentum = momentum
        self.weightDecay = weightDecay
        self.nesterov = nesterov
        self.coefficients = coefficients
        self.eps = eps
        self.newtonSchulzSteps = newtonSchulzSteps
        self.rateAdjustment = rateAdjustment
    }

    public func update(model: Module, gradients: ModuleParameters) {
        let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var updated = [(String, MLXArray)]()
        for (key, gradient) in gradients.flattened() {
            guard let parameter = parameters[key] else { continue }
            precondition(parameter.ndim == 2, "Muon updates matrices; \(key) has \(parameter.ndim) dimensions")
            let previous = buffers[key] ?? MLXArray.zeros(like: parameter)
            let buffer = previous + (gradient - previous) * (1 - momentum)
            buffers[key] = buffer
            let direction = nesterov ? gradient + (buffer - gradient) * momentum : buffer
            let orthogonal = orthogonalized(direction).asType(parameter.dtype)
            let decayed = parameter * (1 - learningRate * weightDecay)
            updated.append((key, decayed - adjustedRate(rows: parameter.dim(0), columns: parameter.dim(1)) * orthogonal))
        }
        model.update(parameters: ModuleParameters.unflattened(updated))
    }

    /// The rate an update to a `[rows, columns]` matrix takes.
    func adjustedRate(rows: Int, columns: Int) -> Float {
        let (a, b) = (Float(rows), Float(columns))
        switch rateAdjustment {
        case .original: return learningRate * Swift.max(1, a / b).squareRoot()
        case .matchRMSAdamW: return learningRate * 0.2 * Swift.max(a, b).squareRoot()
        case .spectralUnclamped: return learningRate * (a / b).squareRoot()
        }
    }

    /// The quintic Newton–Schulz iteration over `matrix` in bfloat16, on its wide orientation, after dividing
    /// by its Frobenius norm (at least `eps`).
    func orthogonalized(_ matrix: MLXArray) -> MLXArray {
        let (a, b, c) = coefficients
        let tall = matrix.dim(0) > matrix.dim(1)
        var x = (tall ? matrix.transposed() : matrix).asType(.bfloat16)
        let norm = MLX.sqrt(x.asType(.float32).square().sum()).asType(.bfloat16)
        x = x / MLX.maximum(norm, MLXArray(eps).asType(.bfloat16))
        for _ in 0 ..< newtonSchulzSteps {
            let gram = matmul(x, x.transposed())
            let update = addMM(gram, gram, gram, alpha: c, beta: b)
            x = addMM(x, update, x, alpha: 1, beta: a)
        }
        return tall ? x.transposed() : x
    }

    public func innerState() -> [MLXArray] {
        Array(buffers.values)
    }

    public func stateArrays() -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: buffers.map { ("\($0.key).momentum_buffer", $0.value) })
    }

    public func restore(stateArrays: [String: MLXArray]) throws {
        buffers = try restoredSlots(stateArrays, slots: ["momentum_buffer"]).mapValues { $0[0] }
    }
}
