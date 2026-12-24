//
//  NFKMLXSelfForcingPipeline.swift
//  InferKitMLX
//
//  Self-Forcing's sampler (guandeh17/Self-Forcing, Apache-2.0): a clip generated a causal block of latent frames at a
//  time, each block denoised over a few fixed timesteps while every block's self-attention reads the cached keys
//  and values of the blocks before it.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

/// Self-Forcing's flow schedule: `FlowMatchScheduler(shift, sigma_min=0, extra_one_step=True)` over 1000 training
/// steps, as `WanDiffusionWrapper` builds it, every value formed in float32 as torch forms it.
struct NFKSelfForcingSchedule {
    let sigmas: [Float]
    let timesteps: [Float]

    init(shift: Float, trainingSteps: Int = 1000) {
        let linear = Self.linspace(from: 1, to: 0, count: trainingSteps + 1).dropLast()
        sigmas = linear.map { sigma -> Float in
            let numerator = shift * sigma
            let denominator = 1 + (shift - 1) * sigma
            return numerator / denominator
        }
        timesteps = sigmas.map { $0 * Float(trainingSteps) }
    }

    /// torch's float32 `linspace(start, end, count)` on the CPU: the first half counted from `start`, the second from
    /// `end`, each a fused multiply-add over the float32 step, rounded once.
    static func linspace(from start: Float, to end: Float, count: Int) -> [Float] {
        guard count > 1 else { return count == 1 ? [start] : [] }
        let step = Double((end - start) / Float(count - 1))
        let halfway = count / 2
        return (0 ..< count).map { index -> Float in
            index < halfway ? Float(step * Double(index) + Double(start))
                            : Float(Double(end) - step * Double(count - index - 1))
        }
    }

    /// The denoising timesteps `warp_denoising_step` reads: entry `1000 − s` of the timesteps with 0 appended.
    func warped(_ steps: [Int]) throws -> [Float] {
        let table = timesteps + [0]
        return try steps.map { step in
            let index = timesteps.count - step
            guard table.indices.contains(index) else {
                throw NFKMLXError.unsupportedConfiguration("a Self-Forcing denoising step lies in 0...1000, not \(step)")
            }
            return table[index]
        }
    }

    /// The sigma of the training timestep nearest `timestep` (`argmin |timesteps − t|`, the first of a tie).
    func sigma(at timestep: Float) -> Float {
        var best = 0
        var distance = Float.infinity
        for (index, value) in timesteps.enumerated() where abs(value - timestep) < distance {
            distance = abs(value - timestep)
            best = index
        }
        return sigmas[best]
    }
}

/// One Self-Forcing clip, sampled as `CausalInferencePipeline.inference` samples it.
struct NFKSelfForcingSampler {
    let transformer: NFKMLXWanTransformerNet
    /// The prompt's features `[512, textDim]`.
    let text: MLXArray
    let schedule: NFKSelfForcingSchedule
    /// The timesteps each block is denoised over, the last giving the block's output.
    let timesteps: [Float]
    /// The latent frames of a causal block (`num_frame_per_block`).
    let framesPerBlock: Int
    /// The timestep of the pass that writes a denoised block into the cache (`context_noise`).
    let contextTimestep: Float
    /// The noise `add_noise` draws after step `step` of block `block`, in the shape of the block's latent.
    let stepNoise: (_ block: Int, _ step: Int, _ shape: [Int]) -> MLXArray
    /// Each named intermediate, for parity tests.
    var observer: ((String, MLXArray) -> Void)?

    /// Denoises `noise` (`[channels, frames, height, width]`, a whole number of blocks) into the clip's latent.
    func sample(_ noise: MLXArray) throws -> MLXArray {
        let frames = noise.dim(1)
        guard framesPerBlock > 0, frames % framesPerBlock == 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "a Self-Forcing clip holds whole blocks of \(framesPerBlock) latent frames, not \(frames)")
        }
        guard !timesteps.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration("a Self-Forcing clip needs at least one denoising step")
        }
        let cache = NFKMLXWanKeyValueCache()
        var blocks = [MLXArray]()
        let count = frames / framesPerBlock
        for block in 0 ..< count {
            let start = block * framesPerBlock
            var x = noise[0..., start ..< start + framesPerBlock]
            var denoised = x
            for (step, timestep) in timesteps.enumerated() {
                let velocity = transformer(x, text: text, timestep: Double(timestep), cache: cache)
                denoised = x - schedule.sigma(at: timestep) * velocity
                observer?("block\(block).step\(step)", denoised)
                if step + 1 < timesteps.count {
                    let sigma = schedule.sigma(at: timesteps[step + 1])
                    x = (1 - sigma) * denoised + sigma * stepNoise(block, step, denoised.shape)
                }
                eval(x, denoised)
                try NFKMLXRunScope.finished(block * timesteps.count + step + 1, of: count * timesteps.count)
            }
            blocks.append(denoised)
            cache.recordsContext = true
            _ = transformer(denoised, text: text, timestep: Double(contextTimestep), cache: cache)
            cache.recordsContext = false
            cache.materialize()
        }
        let latent = concatenated(blocks, axis: 1)
        observer?("latent", latent)
        return latent
    }
}

extension NFKMLXWanKeyValueCache {
    /// Evaluates the cached arrays, so a later pass reads them rather than the graph that formed them.
    func materialize() {
        eval(Array(keys.values) + Array(values.values))
    }
}
