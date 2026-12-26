//
//  NFKMLXEagle3Training.swift
//  InferKitMLX
//
//  Training an EAGLE-3 draft against its target, the recipe the speculators release trains with.
//
//  A training pass unrolls the draft over a few steps on one sequence the target scored. Draft position i
//  reads the target's states at position i and, at step s, the token at position i + 1 + s. Step 0 reads the
//  projected target states; each later step reads the state the previous step carried out of the same
//  position, as a chained proposal does at inference. A query at step s attends causally over step 0's
//  keys and to its own position's key at each of steps 1 to s, which is the key set a chained proposal at
//  that depth sees. Each step's draft distribution is scored against the target's own next-token
//  distribution over the draft vocabulary by a forward KL divergence.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// The parameters an EAGLE-3 draft's fine-tune trains.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXEagle3Trainable: Sendable {
    /// The reference's: the state projection, every norm, every decoder layer, and a P-EAGLE draft's
    /// `mask_hidden`. The embedding and the output projection, a copy of the target's rows for the draft
    /// vocabulary, stay frozen.
    case reference
    /// The decoder layers alone.
    case layers
}

/// The objective an EAGLE-3 draft trains on, speculators' `kl_div` loss over the unrolled steps.
///
/// @discussion At step s, draft position i is scored against the target's distribution at sequence position
/// i + 1 + s, over the draft vocabulary, where the loss mask admits that position:
/// `KL(p_target ‖ p_draft) = Σ p_target · (log p_target − log p_draft)` in float32. Step s's sum is weighted by
/// `stepLossDecay^s`, the steps are summed, and the total is divided by the sequence's draft positions. The
/// reference divides each packed row by its length, so a row holding this sequence alone matches.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXEagle3Objective: Sendable {
    /// The unrolled steps a pass trains, speculators' `ttt_steps`.
    public var steps: Int
    /// The weight of step s is `stepLossDecay^s`, speculators' `ttt_step_loss_decay`.
    public var stepLossDecay: Float

    public init(steps: Int = 3, stepLossDecay: Float = 1) {
        self.steps = steps
        self.stepLossDecay = stepLossDecay
    }

    /// The loss of one sequence.
    ///
    /// - Parameters:
    ///   - stepLogits: the draft's logits at each step, `[1, L, draftVocabulary]`, from
    ///     ``NFKMLXEagle3Draft/unrolledLogits(tokens:states:steps:)``.
    ///   - targetLogits: the target's logits over the draft vocabulary at sequence positions 1 through L,
    ///     `[1, L, draftVocabulary]`.
    ///   - lossMask: 1 where the target's distribution at sequence positions 1 through L is scored, `[1, L]`.
    public func loss(stepLogits: [MLXArray], targetLogits: MLXArray, lossMask: MLXArray) -> MLXArray {
        let length = targetLogits.dim(1)
        let target = logSoftmax(targetLogits.asType(.float32), axis: -1)
        let mask = lossMask.asType(.float32)
        var total = MLXArray(Float(0))
        for (step, logits) in stepLogits.enumerated() where step < length {
            let draft = logSoftmax(logits[0..., 0 ..< (length - step)].asType(.float32), axis: -1)
            let reference = target[0..., step...]
            let divergence = (exp(reference) * (reference - draft)).sum(axis: -1)
            total = total + (divergence * mask[0..., step...]).sum() * Foundation.pow(stepLossDecay, Float(step))
        }
        return total / Float(length)
    }
}

/// The keys and values an unrolled pass has made for one draft layer: step 0's at every position, and each
/// later step's, which a query reads at its own position only.
final class NFKEagle3UnrolledKeys {
    var opening: (keys: MLXArray, values: MLXArray)?
    var later = [(keys: MLXArray, values: MLXArray)]()
}

extension NFKLMAttention {

    /// Attention for step `step` of an unrolled pass over `x` `[1, L, width]`, at positions `step` to
    /// `step + L − 1`: causal over step 0's keys within the layer's window, plus each query's own position at
    /// steps 1 through `step`. Records this step's keys in `unrolled`.
    func unrolled(_ x: MLXArray, step: Int, keys unrolled: NFKEagle3UnrolledKeys) -> MLXArray {
        precondition(sinks == nil, "an unrolled pass has no slot for attention sinks")
        let (batch, length) = (x.dim(0), x.dim(1))
        let projected = rotatedProjections(x, offset: step)
        if step == 0 {
            unrolled.opening = (projected.keys, projected.values)
        } else {
            unrolled.later.append((projected.keys, projected.values))
        }
        guard let opening = unrolled.opening else {
            preconditionFailure("an unrolled pass starts at step 0")
        }
        let groups = heads / keyValueHeads
        func spread(_ x: MLXArray) -> MLXArray {
            guard groups > 1 else { return x }
            return broadcast(x.expandedDimensions(axis: 2), to: [batch, keyValueHeads, groups, x.dim(2), headDimensions])
                .reshaped([batch, heads, x.dim(2), headDimensions])
        }
        let queries = projected.queries
        let rows = MLXArray(Int32(0) ..< Int32(length)).reshaped([length, 1])
        let columns = MLXArray(Int32(0) ..< Int32(length)).reshaped([1, length])
        var admitted = columns .<= rows
        if let slidingWindow {
            admitted = admitted .&& (rows - columns .< Int32(slidingWindow))
        }
        let blocked = MLX.where(admitted, MLXArray(Float(0)), MLXArray(-Float.infinity)).asType(queries.dtype)
        let causal = matmul(queries, spread(opening.keys).transposed(0, 1, 3, 2)) * scale + blocked
        let own = unrolled.later.map { (queries * spread($0.keys)).sum(axis: -1, keepDims: true) * scale }
        let weights = softmax(concatenated([causal] + own, axis: -1).asType(.float32), axis: -1, precise: true)
            .asType(queries.dtype)
        var attended = matmul(weights[.ellipsis, 0 ..< length], spread(opening.values))
        for (index, later) in unrolled.later.enumerated() {
            attended = attended + weights[.ellipsis, (length + index) ..< (length + index + 1)] * spread(later.values)
        }
        return outputProjection(attended.transposed(0, 2, 1, 3).reshaped([batch, length, heads * headDimensions]))
    }
}

public extension NFKMLXEagle3Draft {

    /// The draft's logits at each of `steps` unrolled steps over one sequence the target scored, the
    /// training-time pass. Introduced in InferKit 0.4.0.
    ///
    /// @discussion `tokens` `[1, T]` are target ids and `states` `[1, T, 3 · targetHidden]` the target's
    /// auxiliary states at each position. Draft position i, for i below L = T − 1, reads the state of
    /// position i and, at step s, the token at position i + 1 + s, or token 0 past the sequence's end. Step 0
    /// reads the projected target states and each later step the state step s − 1 carried out of position i.
    /// Returns `steps` arrays of logits, each `[1, L, draftVocabulary]`.
    func unrolledLogits(tokens: MLXArray, states: MLXArray, steps: Int) -> [MLXArray] {
        let length = tokens.dim(1) - 1
        precondition(length >= 1, "an unrolled pass needs at least two tokens")
        guard let embedding = embedTokens ?? sharedEmbedding else {
            preconditionFailure("an EAGLE-3 draft without its own embedding reads its target's")
        }
        let keys = (0 ..< layerCount).map { _ in NFKEagle3UnrolledKeys() }
        var hidden = fused(states[0..., 0 ..< length])
        var logits = [MLXArray]()
        for step in 0 ..< steps {
            let available = Swift.max(0, length - step)
            var stepTokens = tokens[0..., (1 + step) ..< (1 + step + available)]
            if available < length {
                stepTokens = concatenated([stepTokens, MLXArray.zeros([1, length - available], dtype: tokens.dtype)],
                                          axis: 1)
            }
            let embeddings = stopGradient(embedding(stepTokens)).asType(fusion.weight.dtype)
            var output = firstLayer(embeddings: embeddings, hidden: hidden) { attention, input in
                attention.unrolled(input, step: step, keys: keys[0])
            }
            for (index, layer) in layers.enumerated() {
                output = layer(output) { attention, input in
                    attention.unrolled(input, step: step, keys: keys[index + 1])
                }
            }
            let normalized = norm(output)
            logits.append(lmHead(normalized))
            hidden = configuration.carriesNormalizedState ? normalized : output
        }
        return logits
    }

    /// What `target` hands this draft's training for one sequence `tokens` `[T]`: its auxiliary states
    /// `[1, T, 3 · targetHidden]`, and its logits over the draft vocabulary at positions 1 through T − 1,
    /// `[1, T − 1, draftVocabulary]` in float32. Both carry no gradient. Introduced in InferKit 0.4.0.
    func supervision(of tokens: MLXArray, target: NFKMLXLanguageNet) -> (states: MLXArray, targetLogits: MLXArray) {
        let layers = configuration.auxiliaryLayers(targetLayerCount: target.configuration.layerCount)
        let input = target.embed(tokens.reshaped([1, tokens.dim(0)]))
        let pass = target.hiddenStates(fromEmbeddings: input, cache: nil, capturing: layers)
        let states = stopGradient(concatenated(pass.captured, axis: -1))
        let logits = target.logits(fromHidden: pass.hidden[0..., 1...])
        let targetLogits = stopGradient(logits.take(vocabulary.targetIds, axis: -1).asType(.float32))
        eval(states, targetLogits)
        return (states, targetLogits)
    }

    /// Fine-tunes `draft` against `target` on token sequences, speculators' EAGLE-3 recipe.
    ///
    /// - Parameters:
    ///   - draft: the draft to train, loaded at `.float32` for float32 master weights.
    ///   - target: the model the draft proposes for, which scores every sequence and stays frozen.
    ///   - examples: the sequence for step k and the length of its prompt. The target's distribution at a
    ///     position is scored where the position is at or past the prompt, as speculators' loss mask scores
    ///     the reply of a rendered conversation.
    ///   - steps: the optimizer updates to run.
    ///   - trainable: the parameters that train, ``NFKMLXEagle3Trainable/reference`` by default.
    ///   - objective: the unrolled steps and their weights, speculators' defaults by default.
    ///   - parallelObjective: a P-EAGLE draft's sampling (``NFKMLXPEagleObjective``), speculators' defaults by
    ///     default. A P-EAGLE draft trains on it in place of `objective`.
    ///   - optimizer: nil for the reference's: `torch.optim.Muon` (``NFKMLXMuon``, momentum 0.95, weight decay
    ///     0.1, the rate matched to AdamW's) over the matrices and `torch.optim.AdamW` (weight decay 0.01) over
    ///     the norms, both at `learningRate`.
    ///   - learningRate: the reference optimizers' rate, 1e-3.
    ///   - warmupSteps: the reference schedule's warm-up, nil for speculators' one in a hundred of `steps`.
    ///     The schedule rises linearly over it and falls linearly to zero at `steps`.
    ///   - clipGradientNorm: the global gradient-norm bound, the reference's 1.
    ///   - accumulationSteps: the sequences each update averages.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: the caller's schedule, nil to resolve one.
    ///   - checkpoint: writes the draft periodically.
    ///   - seed: seeds the run's draws.
    ///   - observer: receives each step and can end the run early.
    ///
    /// - Returns: the loss from each completed step.
    ///
    /// @discussion Each step runs `target` over its sequence to read the states and the logits, then trains
    /// the draft's unrolled pass on them, or a P-EAGLE draft's parallel pass over rows sampled from them. ``save(to:dtype:)`` writes the result as a release that
    /// ``load(directoryURL:precision:target:)`` and the language backend's draft factories read. A run is
    /// minutes; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    static func fineTune(
        _ draft: NFKMLXEagle3Draft,
        target: NFKMLXLanguageNet,
        examples: @escaping (Int) -> (tokens: MLXArray, promptLength: Int),
        steps: Int,
        trainable: NFKMLXEagle3Trainable = .reference,
        objective: NFKMLXEagle3Objective = NFKMLXEagle3Objective(),
        parallelObjective: NFKMLXPEagleObjective = NFKMLXPEagleObjective(),
        optimizer: Optimizer? = nil,
        learningRate: Float = 1e-3,
        warmupSteps: Int? = nil,
        clipGradientNorm: Float? = 1,
        accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try draft.verifyFits(target)
        return try NFKMLXFineTune.run(
            draft,
            freezing: { draft.freeze(for: trainable) },
            optimizer: optimizer,
            reference: {
                NFKMLXReferenceOptimizers.muonAdamW(learningRate: learningRate, weightDecay: 0.01, muonWeightDecay: 0.1,
                                                    adamWParts: ["embed_tokens", "lm_head"])
            },
            referenceSchedule: { .linearWithWarmup(steps: steps, warmupSteps: warmupSteps ?? steps / 100) },
            steps: steps,
            arrays: { index in
                let example = examples(index)
                let tokens = example.tokens.asType(.int32)
                let count = tokens.dim(0)
                precondition(count >= 2, "an EAGLE-3 training sequence needs at least two tokens")
                let supervision = draft.supervision(of: tokens, target: target)
                let mask = (MLXArray(Int32(1) ..< Int32(count)) .>= Int32(example.promptLength)).asType(.float32)
                var arrays = [tokens.reshaped([1, count]), supervision.states, supervision.targetLogits,
                              mask.reshaped([1, count - 1])]
                if draft.configuration.parallelDraftToken != nil {
                    let admitted = (0 ..< count - 1).filter { $0 + 1 >= example.promptLength }
                    let rows = parallelObjective.sample(admitted: admitted, length: count - 1)
                    arrays += [MLXArray(rows.anchors.map(Int32.init)), MLXArray(rows.depths.map(Int32.init))]
                }
                return arrays
            },
            loss: { draft, arrays in
                guard arrays.count == 6 else {
                    return objective.loss(stepLogits: draft.unrolledLogits(tokens: arrays[0], states: arrays[1],
                                                                           steps: objective.steps),
                                          targetLogits: arrays[2], lossMask: arrays[3])
                }
                let anchors = arrays[4].asArray(Int32.self).map(Int.init)
                let depths = arrays[5].asArray(Int32.self).map(Int.init)
                return parallelObjective.loss(
                    logits: draft.parallelLogits(tokens: arrays[0], states: arrays[1], anchors: anchors, depths: depths),
                    targetLogits: arrays[2], lossMask: arrays[3], anchors: anchors, depths: depths)
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
    }

    /// Freezes everything `trainable` leaves out, the target's shared embedding among it.
    /// Introduced in InferKit 0.4.0.
    func freeze(for trainable: NFKMLXEagle3Trainable) {
        freeze()
        switch trainable {
        case .reference:
            if maskHidden != nil {
                unfreeze(recursive: false, keys: ["mask_hidden"])
            }
            fusion.unfreeze()
            fusionNorm?.unfreeze()
            fusedStateNorms?.forEach { $0.unfreeze() }
            firstLayer.unfreeze()
            layers.forEach { $0.unfreeze() }
            norm.unfreeze()
        case .layers:
            firstLayer.unfreeze()
            layers.forEach { $0.unfreeze() }
        }
    }

    /// Writes the draft as a speculators release in `directory`: `config.json` and `model.safetensors` with
    /// its weights under the release's keys and its vocabulary maps, `d2t` (each draft id's offset to its
    /// target id) and `t2d` (which target ids the draft vocabulary holds). `dtype` converts the floating
    /// weights, nil keeps their own type. A shared target embedding is not written. Introduced in InferKit 0.4.0.
    func save(to directory: URL, dtype: DType? = nil) throws {
        guard !releaseConfiguration.isEmpty else {
            throw NFKMLXError.checkpointNotWritable("this EAGLE-3 draft has no release configuration to write")
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        eval(self)
        var arrays = [String: MLXArray]()
        for (key, value) in parameters().flattened() {
            guard let releaseKey = releaseKey(ofModuleKey: key) else { continue }
            arrays[releaseKey] = dtype.map { value.dtype.isFloatingPoint ? value.asType($0) : value } ?? value
        }
        let draftIds = MLXArray(Int64(0) ..< Int64(configuration.draftVocabularySize))
        arrays["d2t"] = vocabulary.targetIds.asType(.int64) - draftIds
        arrays["t2d"] = vocabulary.draftIds .>= 0
        try MLX.save(arrays: arrays, metadata: ["format": "pt"], url: directory.appendingPathComponent("model.safetensors"))
        try releaseConfiguration.write(to: directory.appendingPathComponent("config.json"))
    }

    /// A new draft for `target` at the geometry of a speculators `config.json`, its decoder initialized as the
    /// reference initializes it (normal with the configuration's `initializer_range`, 0.02 by default, and a
    /// P-EAGLE draft's `mask_hidden` standard normal) and
    /// its output projection copied from the target's rows for the draft vocabulary, which stays frozen. The
    /// draft reads the target's embedding. `draftVocabulary` lists the target ids the draft scores
    /// (``draftVocabulary(tokenCounts:size:)``), nil for the target's whole vocabulary.
    /// Introduced in InferKit 0.4.0.
    static func network(configurationJSON data: Data, target: NFKMLXLanguageNet,
                        draftVocabulary: [Int]? = nil) throws -> NFKMLXEagle3Draft {
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("the draft's config.json is not an object")
        }
        var configuration = try configuration(fromJSON: json)
        let targetIds = (draftVocabulary ?? Array(0 ..< target.configuration.vocabularySize)).map { Int32($0) }
        configuration.draftVocabularySize = targetIds.count
        let draft = NFKMLXEagle3Draft(configuration, targetIds: targetIds, ownsEmbedding: false)
        try draft.verifyFits(target)
        draft.shareEmbedding(of: target)
        let layerJSON = (json["transformer_layer_config"] as? [String: Any]) ?? json
        let range = (layerJSON["initializer_range"] as? NSNumber)?.floatValue ?? 0.02
        var initialized = [(String, MLXArray)]()
        for (key, value) in draft.parameters().flattened() where value.ndim == 2 && key != "lm_head.weight"
            && !key.hasPrefix("sharedEmbedding") {
            initialized.append((key, MLXRandom.normal(value.shape) * range))
        }
        initialized.append(("lm_head.weight", outputRows(of: target, ids: draft.vocabulary.targetIds)))
        if let mask = draft.maskHidden {
            initialized.append(("mask_hidden", MLXRandom.normal(mask.shape)))
        }
        draft.update(parameters: ModuleParameters.unflattened(initialized))
        var written = json
        written["draft_vocab_size"] = targetIds.count
        draft.releaseConfiguration = try JSONSerialization.data(withJSONObject: written, options: [.sortedKeys])
        return draft
    }

    /// speculators' draft vocabulary from token counts: the `size` most frequent target ids, a tie going to
    /// the lower id, filled with the lowest ids that did not appear when fewer than `size` did, in ascending
    /// order. Introduced in InferKit 0.4.0.
    static func draftVocabulary(tokenCounts: [Int: Int], size: Int) -> [Int] {
        let ranked = tokenCounts.filter { $0.value > 0 }.sorted { ($1.value, $0.key) < ($0.value, $1.key) }
        var chosen = Set(ranked.prefix(size).map(\.key))
        var candidate = 0
        while chosen.count < size {
            if !chosen.contains(candidate) {
                chosen.insert(candidate)
            }
            candidate += 1
        }
        return chosen.sorted()
    }
}

extension NFKMLXEagle3Draft {

    /// The release key for a module key, nil for what a release does not carry.
    func releaseKey(ofModuleKey key: String) -> String? {
        if key.hasPrefix("sharedEmbedding") {
            return nil
        }
        if key.hasPrefix("first_layer.") {
            return firstLayerReleasePrefix + key.dropFirst("first_layer.".count)
        }
        if key.hasPrefix("layers."), let (layer, name) = NFKMLXLayerStream.layer(ofDecoderName: key) {
            return "layers.\(layer + 1).\(name)"
        }
        return key
    }

    /// The rows of `target`'s output projection for `ids`, dequantized, in the projection's type.
    static func outputRows(of target: NFKMLXLanguageNet, ids: MLXArray) -> MLXArray {
        if let head = target.lmHead {
            if let quantized = head as? QuantizedLinear {
                return dequantized(quantized.weight.take(ids, axis: 0), scales: quantized.scales.take(ids, axis: 0),
                                   biases: quantized.biases?.take(ids, axis: 0), groupSize: quantized.groupSize,
                                   bits: quantized.bits, mode: quantized.mode)
            }
            return head.weight.take(ids, axis: 0)
        }
        let embedding = target.model.embedTokens
        if let quantized = embedding as? QuantizedEmbedding {
            return dequantized(quantized.weight.take(ids, axis: 0), scales: quantized.scales.take(ids, axis: 0),
                               biases: quantized.biases?.take(ids, axis: 0), groupSize: quantized.groupSize,
                               bits: quantized.bits, mode: quantized.mode)
        }
        return embedding.weight.take(ids, axis: 0)
    }
}
