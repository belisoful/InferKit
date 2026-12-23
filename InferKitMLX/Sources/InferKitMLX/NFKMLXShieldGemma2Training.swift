//
//  NFKMLXShieldGemma2Training.swift
//  InferKitMLX
//
//  Adapting ShieldGemma 2 to a consumer's own policies and judgments with LoRA. An example is an image, a policy
//  text, and whether the image violates it; the prompt is the release's own, and the answer is its "Yes" or "No"
//  token. The loss is the one `labels=` computes in the Gemma 3 model ShieldGemma2ForImageClassification wraps,
//  with every prompt position masked: the causal language-model loss of the answer token over the whole
//  vocabulary. LoRA adapts the decoder's query and value projections, `gemma3_text`'s PEFT default; the vision
//  tower and projector freeze.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

public extension NFKMLXShieldGemma2Backend {

    /// The loss of one judgment: `pixels` (from `NFKMLXGemma3ImageProcessor.pixelValues(from:)`) judged against
    /// `policy`'s text, the answer "Yes" where `violates`, scored over the whole vocabulary at the prompt's last
    /// position. Introduced in InferKit 0.4.0.
    func loss(pixels: MLXArray, policy: String, violates: Bool,
              objective: NFKMLXCausalLanguageObjective = NFKMLXCausalLanguageObjective()) throws -> MLXArray {
        let prompt = try promptTokens(policy: policy)
        let ids = prompt + [violates ? yesToken : noToken]
        let embeddings = model.fusedEmbeddings(tokens: ids, softTokens: try model.softTokens(pixels: pixels))
        let hidden = model.decoder.hiddenStates(fromEmbeddings: embeddings, blockIds: model.blockIds(for: ids))
        return objective.loss(logits: model.decoder.logits(fromHidden: hidden), tokens: MLXArray(ids.map(Int32.init)),
                              promptLength: prompt.count)
    }

    /// Adapts the decoder with LoRA and trains it on judgments, in place: the backend answers with the adapted
    /// decoder as soon as the run returns.
    ///
    /// - Parameters:
    ///   - examples: supplies one judgment per step: the image's pixels, the policy text (a policy name the release
    ///     defines reads that policy's text), and whether the image violates it.
    ///   - rank: the LoRA width. Nil trains every decoder parameter.
    ///   - alpha: the adapter's strength, applied as `alpha / rank`.
    ///   - loraDropout: the dropout on each adapter's input while training, PEFT's `lora_dropout`.
    ///   - optimizer: the update rule. Nil uses transformers' `Trainer` default, `torch.optim.AdamW` with no weight
    ///     decay, at a learning rate of this package's choice; Google publishes no training script.
    ///   - steps: how many updates to train for.
    ///   - clipGradientNorm: bounds the global gradient norm before the update.
    ///   - accumulationSteps: how many examples each update averages.
    ///   - precision: the precision the passes compute in.
    ///   - learningRateSchedule: the schedule over the run. Nil is the constant rate.
    ///   - checkpoint: writes the decoder periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Load the backend at `.float32` to train. Call `NFKMLXLoRA.merge(into:)` on `decoder` before
    /// `NFKMLXWeights.save(_:to:)`, so the result is one checkpoint `backendWithDirectoryURL:decoderWeightsURL:error:`
    /// reads back. A run is minutes; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    func fineTune(
        examples: (Int) -> (pixels: MLXArray, policy: String, violates: Bool),
        rank: Int? = 8,
        alpha: Float = 16,
        loraDropout: Float = 0,
        optimizer: Optimizer? = nil,
        steps: Int,
        clipGradientNorm: Float? = 1.0,
        accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        let decoder = model.decoder
        try decoder.requireHeldLayers()
        guard let vision = model.vision, let projector = model.projector else { throw NFKMLXError.unsupportedInput }
        lock.lock()
        defer { lock.unlock() }
        let model = self.model
        // The trainer's batch and loss cannot throw: a policy the template cannot render yields an empty batch,
        // which scores NaN and ends the run, and the refusal replaces the trainer's divergence report.
        var refusal: Error?
        do {
            return try run(decoder, rank: rank, alpha: alpha, loraDropout: loraDropout, optimizer: optimizer, steps: steps,
                           arrays: { index in
                               let judgment = examples(index)
                               let text = self.policies.first { $0.name == judgment.policy }?.text ?? judgment.policy
                               do {
                                   let prompt = try self.promptTokens(policy: text)
                                   let ids = prompt + [judgment.violates ? self.yesToken : self.noToken]
                                   // The tower does not train, so its soft tokens enter the pass as constants.
                                   let soft = stopGradient(projector(vision(judgment.pixels)))
                                   return [MLXArray(ids.map(Int32.init)), MLXArray(Int32(prompt.count)), soft]
                               } catch {
                                   refusal = refusal ?? error
                                   return []
                               }
                           },
                           loss: { decoder, arrays in
                               guard arrays.count == 3 else { return MLXArray(Float.nan) }
                               let ids = arrays[0].asArray(Int32.self).map(Int.init)
                               let embeddings = model.fusedEmbeddings(tokens: ids, softTokens: arrays[2])
                               let hidden = decoder.hiddenStates(fromEmbeddings: embeddings, blockIds: model.blockIds(for: ids))
                               return NFKMLXCausalLanguageObjective().loss(logits: decoder.logits(fromHidden: hidden),
                                                                           tokens: arrays[0], scoredFrom: arrays[1])
                           },
                           clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps,
                           precision: precision, learningRateSchedule: learningRateSchedule, checkpoint: checkpoint,
                           observer: observer)
        } catch {
            throw refusal ?? error
        }
    }

    private func run(
        _ decoder: NFKMLXGemma3Net, rank: Int?, alpha: Float, loraDropout: Float, optimizer: Optimizer?, steps: Int,
        arrays: (Int) -> [MLXArray], loss: @escaping (NFKMLXGemma3Net, [MLXArray]) -> MLXArray,
        clipGradientNorm: Float?, accumulationSteps: Int, precision: NFKMLXTrainingPrecision,
        learningRateSchedule: NFKMLXLearningRateSchedule?, checkpoint: NFKMLXTrainingCheckpoint?,
        observer: NFKMLXTrainer.Observer?
    ) throws -> [Float] {
        return try NFKMLXFineTune.run(
            decoder,
            freezing: {
                guard let rank else {
                    return
                }
                let adapted = try NFKMLXLoRA.apply(to: decoder, rank: rank, alpha: alpha, dropout: loraDropout) { path, _ in
                    NFKMLXGemma3Language.isAttentionProjection(path)
                }
                guard adapted > 0 else {
                    throw NFKMLXError.trainingDataMismatch("no attention projections were found to adapt, so nothing would train")
                }
            },
            optimizer: optimizer,
            reference: { NFKMLXReferenceOptimizers.adamW(learningRate: 1e-4, weightDecay: 0) },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: arrays,
            loss: loss,
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, observer: observer)
    }
}

public extension NFKMLXShieldGemma2 {

    /// The Objective-C entry for a fine-tuned decoder: the release directory's tower, projector, template, and
    /// policies at float32, with the decoder weights of the merged checkpoint at `decoderWeightsURL`. Introduced
    /// in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:decoderWeightsURL:error:)
    static func backend(directoryURL: URL, decoderWeightsURL: URL) throws -> NFKMLXShieldGemma2Backend {
        let backend = try NFKMLXShieldGemma2Backend.backend(directoryURL: directoryURL, precision: .float32)
        try NFKMLXGemma3Language.loadWeights(into: backend.model.decoder, from: decoderWeightsURL)
        return backend
    }
}
