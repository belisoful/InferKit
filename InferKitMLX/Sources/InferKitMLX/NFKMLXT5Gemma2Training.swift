//
//  NFKMLXT5Gemma2Training.swift
//  InferKitMLX
//
//  Adapting T5Gemma 2 to a consumer's own input → output pairs with LoRA, under the sequence-to-sequence loss
//  transformers computes from `labels=`: the decoder reads the labels shifted right behind its start token, and
//  each position is scored against the next label. LoRA adapts the query and value projections of both stacks'
//  attention; the vision tower, the projector, the embedding, the feed-forwards, and the norms freeze.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

public extension NFKMLXT5Gemma2 {

    /// A T5Gemma 2 network for fine-tuning or for reloading a fine-tuned checkpoint. With a `weightsURL` the
    /// single-file checkpoint `NFKMLXWeights` wrote loads at float32; without one the net is randomly
    /// initialized. Introduced in InferKit 0.4.0.
    static func network(weightsURL: URL?, configuration: NFKMLXT5Gemma2Configuration) throws -> NFKMLXT5Gemma2Net {
        let net = NFKMLXT5Gemma2Net(configuration)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        return net
    }

    /// A T5Gemma 2 network from a release directory, at float32 by default, the precision a fine-tune adapts.
    /// Introduced in InferKit 0.4.0.
    static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXT5Gemma2Net {
        try load(directoryURL: directoryURL, precision: precision).net
    }

    /// Loads one checkpoint file `NFKMLXWeights` wrote from this module, at float32. Introduced in InferKit 0.4.0.
    static func loadWeights(into net: NFKMLXT5Gemma2Net, from url: URL) throws {
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: url)
        let mapped = checkpoint.arrays.map { ($0.key, $0.value.dtype.isFloatingPoint ? $0.value.asType(.float32) : $0.value) }
        try NFKMLXWeights.apply(mapped, to: net, verifyShapes: true)
    }

    /// The sequence-to-sequence loss of `labels` given the encoder's `input` ids and the prepared `pixels`, the
    /// reference's `labels=` loss: the decoder reads the start token and the labels but the last, and each
    /// position is scored against the next label, averaged. Introduced in InferKit 0.4.0.
    static func loss(_ net: NFKMLXT5Gemma2Net, input: [Int], labels: [Int], pixels: [MLXArray] = [],
                     objective: NFKMLXCausalLanguageObjective = NFKMLXCausalLanguageObjective()) throws -> MLXArray {
        let decoderTokens = [net.configuration.beginOfSequence] + labels
        let logits = net.decode(decoderTokens, encoding: try net.encode(input, pixels: pixels))
        return objective.loss(logits: logits, tokens: MLXArray(decoderTokens.map(Int32.init)), promptLength: 0)
    }

    /// The projections LoRA adapts: the query and value of every encoder and decoder attention layer. The
    /// releases name no PEFT target set, so this is `gemma3_text`'s, which these blocks are.
    internal static func isAttentionProjection(_ path: String) -> Bool {
        (path.hasPrefix("encoder.layers.") || path.hasPrefix("decoder.layers."))
            && (path.hasSuffix(".self_attn.q_proj") || path.hasSuffix(".self_attn.v_proj"))
    }

    /// Adapts a T5Gemma 2 network's attention with LoRA and trains it on input → output pairs.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(directoryURL:precision:)`` at `.float32`.
    ///   - examples: supplies one example per step: the encoder ids (from `NFKMLXT5Gemma2Backend.promptTokens`),
    ///     the label ids the decoder learns to write (end them with `<eos>` to teach it to stop), and the
    ///     images the encoder ids hold placeholders for, prepared by `NFKMLXGemma3ImageProcessor`.
    ///   - rank: the LoRA width. Nil trains every parameter.
    ///   - alpha: the adapter's strength, applied as `alpha / rank`.
    ///   - loraDropout: the dropout on each adapter's input while training, PEFT's `lora_dropout`.
    ///   - objective: the token loss.
    ///   - optimizer: the update rule. Nil uses transformers' `Trainer` default, `torch.optim.AdamW` with no
    ///     weight decay, at a learning rate of this package's choice; Google publishes no training script.
    ///   - steps: how many updates to train for.
    ///   - clipGradientNorm: bounds the global gradient norm before the update.
    ///   - accumulationSteps: how many examples each update averages.
    ///   - precision: the precision the passes compute in.
    ///   - learningRateSchedule: the schedule over the run. Nil is the constant rate.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Call `NFKMLXLoRA.merge(into:)` before saving, so the result is one checkpoint
    /// ``network(weightsURL:configuration:)`` and `backendWithDirectoryURL:weightsURL:error:` read back. A run is
    /// minutes; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    static func fineTune(
        _ net: NFKMLXT5Gemma2Net,
        examples: (Int) -> (input: [Int], labels: [Int], pixels: [MLXArray]),
        rank: Int? = 8,
        alpha: Float = 16,
        loraDropout: Float = 0,
        objective: NFKMLXCausalLanguageObjective = NFKMLXCausalLanguageObjective(),
        optimizer: Optimizer? = nil,
        steps: Int,
        clipGradientNorm: Float? = 1.0,
        accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        // The trainer's loss cannot throw: an example the encoder refuses scores NaN, which ends the run, and the
        // refusal replaces the trainer's divergence report.
        var refusal: Error?
        do {
            return try run(net, rank: rank, alpha: alpha, loraDropout: loraDropout, optimizer: optimizer, steps: steps,
                           arrays: { index in
                               let example = examples(index)
                               return [MLXArray(example.input.map(Int32.init)), MLXArray(example.labels.map(Int32.init))]
                                   + example.pixels
                           },
                           loss: { net, arrays in
                               do {
                                   return try loss(net, input: arrays[0].asArray(Int32.self).map(Int.init),
                                                   labels: arrays[1].asArray(Int32.self).map(Int.init),
                                                   pixels: Array(arrays.dropFirst(2)), objective: objective)
                               } catch {
                                   refusal = refusal ?? error
                                   return MLXArray(Float.nan)
                               }
                           },
                           clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
                           learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, observer: observer)
        } catch {
            throw refusal ?? error
        }
    }

    private static func run(
        _ net: NFKMLXT5Gemma2Net, rank: Int?, alpha: Float, loraDropout: Float, optimizer: Optimizer?, steps: Int,
        arrays: (Int) -> [MLXArray], loss: @escaping (NFKMLXT5Gemma2Net, [MLXArray]) -> MLXArray,
        clipGradientNorm: Float?, accumulationSteps: Int, precision: NFKMLXTrainingPrecision,
        learningRateSchedule: NFKMLXLearningRateSchedule?, checkpoint: NFKMLXTrainingCheckpoint?,
        observer: NFKMLXTrainer.Observer?
    ) throws -> [Float] {
        try NFKMLXFineTune.run(
            net,
            freezing: {
                guard let rank else {
                    return
                }
                net.encoder.vision?.freeze()
                net.encoder.projector?.freeze()
                let adapted = try NFKMLXLoRA.apply(to: net, rank: rank, alpha: alpha, dropout: loraDropout) { path, _ in
                    isAttentionProjection(path)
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

    /// A backend over `net`, a network the caller adapted or reloaded, with the tokenizer and sampling of the
    /// release directory it came from. Introduced in InferKit 0.4.0.
    static func backend(net: NFKMLXT5Gemma2Net, directoryURL directory: URL,
                        identifier: String = modelName) throws -> NFKMLXT5Gemma2Backend {
        guard let tokenizer = NFKMLXGemmaTokenizer(directoryURL: directory) else {
            throw NFKMLXError.unsupportedConfiguration("the T5Gemma 2 release has no readable tokenizer.json")
        }
        return NFKMLXT5Gemma2Backend(net: net, tokenizer: tokenizer, identifier: identifier,
                                     releaseSampling: NFKMLXReleaseSampling(directoryURL: directory))
    }

    /// The Objective-C entry for a fine-tuned network: the release directory's configuration, tokenizer, and
    /// sampling, with the weights of the merged checkpoint at `weightsURL`. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:weightsURL:error:)
    static func backend(directoryURL: URL, weightsURL: URL) throws -> NFKMLXT5Gemma2Backend {
        let data = try Data(contentsOf: directoryURL.appendingPathComponent("config.json"))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("config.json is not a JSON object")
        }
        let net = try network(weightsURL: weightsURL, configuration: try configuration(fromJSON: json))
        return try backend(net: net, directoryURL: directoryURL)
    }
}
