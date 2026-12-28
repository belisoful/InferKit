//
//  NFKMLXLatentDiffusionTraining.swift
//  InferKitMLX
//
//  What the image-conditioned latent-diffusion fine-tunes share: Marigold depth (`NFKMLXMarigoldTraining.swift`) and the ×4
//  upscaler (`NFKMLXSDUpscalerTraining.swift`) both train a velocity-predicting UNet, as adapters or whole.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// Which parameters a Marigold or ×4 upscaler fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXLatentTrainable: Sendable, Equatable {
    /// LoRA adapters on the query, key, value, and output projections of every attention in the UNet, which fits a device. The
    /// authors of neither model publish adapter training; the targets and the default rank are diffusers' for Stable Diffusion.
    case lora(rank: Int, alpha: Float)
    /// The whole UNet, as the authors of both models train it. The run holds the weights, their gradients, and two moments of
    /// each before any activation: about 14 GB for Marigold and 8 GB for the upscaler.
    case everything

    /// Rank 4, alpha 4.
    public static let adapters = NFKMLXLatentTrainable.lora(rank: 4, alpha: 4)
}

/// A noise schedule's signal ratios, as a velocity-predicting UNet trains on them.
struct NFKVelocitySchedule: Sendable {
    let ratios: [Float]

    init(_ scheduler: NFKDDIMScheduler) {
        ratios = (0 ..< scheduler.trainingSteps).map { scheduler.alphaBar(at: $0) }
    }

    /// The signal ratio at each of `timesteps` `[B]`, as `[B, 1, 1, 1]`.
    private func ratio(at timesteps: MLXArray) -> MLXArray {
        MLXArray(ratios).take(timesteps, axis: 0).reshaped([-1, 1, 1, 1])
    }

    func noised(_ clean: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        let ratio = ratio(at: timesteps)
        return sqrt(ratio) * clean + sqrt(1 - ratio) * noise
    }

    func velocity(_ clean: MLXArray, noise: MLXArray, timesteps: MLXArray) -> MLXArray {
        let ratio = ratio(at: timesteps)
        return sqrt(ratio) * noise - sqrt(1 - ratio) * clean
    }
}

/// The run both fine-tunes make.
struct NFKLatentRecipe {
    var trainable: NFKMLXLatentTrainable
    var optimizer: Optimizer?
    var steps: Int
    var seed: UInt64
    var recomputesBlocksInBackward: Bool
    var clipGradientNorm: Float?
    var accumulationSteps: Int
    var precision: NFKMLXTrainingPrecision
    var learningRateSchedule: NFKMLXLearningRateSchedule?
    var checkpoint: NFKMLXTrainingCheckpoint?
    var observer: NFKMLXTrainer.Observer?

    /// Trains `unet` on what `batch` returns for each step. An error it throws ends the run.
    func run(_ unet: NFKMLXSDUNet, reference: @escaping () -> Optimizer,
             referenceSchedule: @escaping () -> NFKMLXLearningRateSchedule, batch: @escaping (Int) throws -> [MLXArray],
             loss: @escaping (NFKMLXSDUNet, [MLXArray]) -> MLXArray) throws -> [Float] {
        let first = try batch(0)
        let recomputed = unet.recomputesBlocksInBackward
        unet.recomputesBlocksInBackward = recomputesBlocksInBackward
        defer { unet.recomputesBlocksInBackward = recomputed }
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                unet,
                freezing: { try freeze(unet) },
                optimizer: optimizer,
                reference: reference,
                referenceSchedule: referenceSchedule,
                steps: steps,
                arrays: { index in index == 0 ? first : try batch(index) },
                loss: loss,
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
                observer: observer)
        }
    }

    private func freeze(_ unet: NFKMLXSDUNet) throws {
        switch trainable {
        case .lora(let rank, let alpha):
            try NFKSDRecipe.freeze(.lora(rank: rank, alpha: alpha), in: unet, seed: seed)
        case .everything:
            unet.unfreeze()
        }
    }

    /// Writes what a run trained: its adapters, or the whole UNet as `diffusion_pytorch_model.safetensors`.
    static func save(_ unet: NFKMLXSDUNet, trainable: NFKMLXLatentTrainable, toDirectoryURL directory: URL) throws -> URL {
        guard trainable == .everything else {
            return try NFKMLXTextToImage.saveAdapters(of: unet, toDirectoryURL: directory)
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appendingPathComponent("diffusion_pytorch_model.safetensors")
        try NFKMLXWeights.save(unet, to: file)
        return file
    }
}
