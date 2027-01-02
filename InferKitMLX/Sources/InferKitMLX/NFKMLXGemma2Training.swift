//
//  NFKMLXGemma2Training.swift
//  InferKitMLX
//
//  Fine-tunes a Gemma 2 release on a consumer's own text. The recipe is the Gemma cookbook's
//  `[Gemma_2]Finetune_with_LORA.ipynb` at 51a01b8: LoRA on the attention projections under transformers' own
//  loss. The notebook holds the base in 4-bit NF4; this run holds it in float32 or bfloat16.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// One sequence a Gemma 2 fine-tune learns from. ``NFKMLXGemma2ExampleReader`` builds one with a release's
/// tokenizer. Introduced in InferKit 0.4.0.
public struct NFKMLXGemma2TrainingExample {
    /// The sequence's token ids.
    public var inputIds: [Int]
    /// The ids to score, ``NFKMLXCausalLanguageObjective/ignoredLabel`` where a position is not scored.
    public var labels: [Int32]

    public init(inputIds: [Int], labels: [Int32]) {
        self.inputIds = inputIds
        self.labels = labels
    }
}

/// Builds training examples with a Gemma 2 release's tokenizer and chat template. Introduced in InferKit 0.4.0.
public struct NFKMLXGemma2ExampleReader {
    private let model: NFKMLXGemma3Model

    /// A reader for `net`, from ``NFKMLXGemma2/network(directoryURL:precision:)``, with the tokenizer and the
    /// template of the release at `directoryURL`.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a release without a readable `tokenizer.json`.
    public init(net: NFKMLXGemma3Net, directoryURL: URL) throws {
        model = try NFKMLXGemma3.model(decoder: net, directoryURL: directoryURL)
    }

    /// An example of plain text, every token of it scored, through the end token: what the notebook's trainer reads.
    /// `NFKInputPrompt` asks for a continuation of such text.
    public func example(text: String) throws -> NFKMLXGemma2TrainingExample {
        let ids = model.promptTokens(text)
        guard ids.count > 1 else { throw NFKMLXError.trainingDataMismatch("the text holds no tokens") }
        let sequence = ids + [model.tokens.endOfSequence]
        return NFKMLXGemma2TrainingExample(inputIds: sequence, labels: sequence.map(Int32.init))
    }

    /// An example that teaches the model to answer `prompt` with `reply`. The reply is scored through the end of
    /// its turn; the prompt is not.
    public func example(prompt: String, reply: String) throws -> NFKMLXGemma2TrainingExample {
        try example(messages: [["role": "user", "content": prompt], ["role": "assistant", "content": reply]])
    }

    /// An example of a conversation, written as `NFKInputMessages` writes one and ending in the assistant's
    /// message. That last message is scored through the end of its turn; what comes before it is not.
    ///
    /// - Throws: `NFKMLXError.trainingDataMismatch` for a conversation that does not end in an assistant's message
    ///   with text.
    public func example(messages: [[AnyHashable: Any]]) throws -> NFKMLXGemma2TrainingExample {
        let last = messages.last
        // The template trims every message.
        let reply = ((last?["content"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard messages.count > 1, last?["role"] as? String == "assistant", !reply.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a conversation to learn from ends in an assistant's message with text")
        }
        let prompt = model.chatTokens(messages: Array(messages.dropLast()))
        let target = model.tokenizer.encode(reply) + [model.tokens.endOfTurn]
        let ignored = [Int32](repeating: NFKMLXCausalLanguageObjective.ignoredLabel, count: prompt.count)
        return NFKMLXGemma2TrainingExample(inputIds: prompt + target, labels: ignored + target.map(Int32.init))
    }
}

extension NFKMLXGemma2 {

    /// AdamW's rate and decoupled decay, the gradient norm's bound, and the dropout on each adapter's input, as the
    /// notebook sets them. Introduced in InferKit 0.4.0.
    @objc public static let referenceLearningRate: Float = 2e-4
    @objc public static let referenceWeightDecay: Float = 1e-3
    @objc public static let referenceGradientNorm: Float = 0.3
    @objc public static let referenceDropout: Float = 0.2

    // MARK: - Training

    /// Adapts a Gemma 2 decoder's attention with LoRA and trains it on token sequences, returning each step's loss.
    ///
    /// @discussion The adapters sit on the query, key, value, and output projections of every layer; everything else
    /// stays frozen. The rate falls to zero over the run along half a cosine with no warmup, and each update reads one
    /// sequence, as the notebook's do.
    ///
    /// A network from ``network(directoryURL:precision:)`` at `.checkpoint`, trained with `precision: .bfloat16`,
    /// holds the 2B in 5.2 GB where float32 takes 10.5, and the adapters keep a float32 copy.
    ///
    /// ``saveAdapters(of:toDirectoryURL:baseModel:)`` writes the adapters for `NFKModelLoadOptionAdapters`.
    /// `NFKMLXLoRA.merge(into:)`, then ``save(_:toDirectoryURL:release:)``, writes a release directory instead.
    ///
    /// - Parameters:
    ///   - net: the decoder, from ``network(directoryURL:precision:)``. It is adapted in place.
    ///   - examples: supplies one example for each index, from ``NFKMLXGemma2ExampleReader``.
    ///   - rank: the adapters' rank.
    ///   - alpha: the adapters' strength, applied as `alpha / rank`.
    ///   - loraDropout: the dropout on each adapter's input.
    ///   - objective: the loss over the logits and the example's labels.
    ///   - learningRate: AdamW's rate. Read when `optimizer` is nil.
    ///   - weightDecay: AdamW's decoupled decay.
    ///   - optimizer: replaces AdamW; its rate then stays constant unless `learningRateSchedule` is set.
    ///   - steps: how many updates.
    ///   - seed: seeds the adapters' initialization and the dropout.
    ///   - clipGradientNorm: the global gradient norm's bound; nil clips nothing.
    ///   - recomputesBlocksInBackward: recomputes each layer in the backward pass, as the notebook does, which holds
    ///     one layer's activations at a time.
    ///   - accumulationSteps: how many examples each update averages.
    ///   - precision: the precision the passes compute in.
    ///   - learningRateSchedule: replaces the schedule over the run.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Minutes long; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXGemma3Net,
        examples: (Int) -> NFKMLXGemma2TrainingExample,
        rank: Int = 8,
        alpha: Float = 16,
        loraDropout: Float = referenceDropout,
        objective: NFKMLXCausalLanguageObjective = NFKMLXCausalLanguageObjective(),
        learningRate: Float = referenceLearningRate,
        weightDecay: Float = referenceWeightDecay,
        optimizer: Optimizer? = nil,
        steps: Int,
        seed: UInt64 = 0,
        clipGradientNorm: Float? = referenceGradientNorm,
        recomputesBlocksInBackward: Bool = true,
        accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try net.requireHeldLayers()
        var dropoutSeed = seed
        return try NFKMLXFineTune.run(
            net,
            freezing: { try freeze(net, rank: rank, alpha: alpha, dropout: loraDropout, seed: seed) },
            optimizer: optimizer,
            reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay) },
            referenceSchedule: { .cosineWithWarmup(steps: steps, warmupSteps: 0) },
            steps: steps,
            arrays: { index in
                dropoutSeed = NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index))
                let example = examples(index)
                return [MLXArray(example.inputIds.map(Int32.init)), MLXArray(example.labels)]
            },
            loss: { net, arrays in
                objective.loss(logits: net.trainingLogits(arrays[0], dropoutSeed: dropoutSeed,
                                                          recomputesBlocks: recomputesBlocksInBackward), labels: arrays[1])
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
    }

    static let targetNames = ["q_proj", "k_proj", "v_proj", "o_proj"]

    static func freeze(_ net: NFKMLXGemma3Net, rank: Int, alpha: Float, dropout: Float, seed: UInt64) throws {
        let adapted = try withRandomState(MLXRandom.RandomState(seed: seed &+ 1)) {
            try NFKMLXLoRA.apply(to: net, rank: rank, alpha: alpha, dropout: dropout) { path, _ in
                targetNames.contains { path.hasSuffix(".self_attn.\($0)") }
            }
        }
        guard adapted > 0 else {
            throw NFKMLXError.trainingDataMismatch("no attention projections were found to adapt, so nothing would train")
        }
    }

    // MARK: - Loading and saving

    /// The decoder of a downloaded release, every layer held, without the tokenizer ``NFKMLXGemma2ExampleReader``
    /// reads. `precision` `.checkpoint` keeps the weights in the release's bfloat16.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a directory that holds another model.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXGemma3Net {
        try requireGemma2(directoryURL)
        return try NFKMLXGemma3Language.network(directoryURL: directoryURL, precision: precision, residency: .resident)
    }

    /// Writes the decoder's adapters as PEFT writes them, `adapter_model.safetensors` and `adapter_config.json`.
    ///
    /// @discussion ``backend(directoryURL:precision:residency:adapters:)`` holds them beside the release's weights, and
    /// so does `NFKMLXModelRegistry.backend(named:weightsURL:options:)` with `NFKModelLoadOptionAdapters` naming the
    /// first file.
    ///
    /// - Parameters:
    ///   - net: the trained decoder, with its adapters still held.
    ///   - directory: where the two files go.
    ///   - baseModel: the repository to state as the base, such as ``repository``.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a decoder that holds no adapter.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXGemma3Net, toDirectoryURL directory: URL, baseModel: String? = nil) throws {
        try NFKMLXAdapterExport.write(adaptersOf: net, to: directory, baseModel: baseModel, storedName: releaseName)
    }

    /// Writes a trained decoder as a release directory: the weights under the release's own tensor names, beside the
    /// configuration and tokenizer files of `release`, the directory the decoder came from.
    /// ``backend(directoryURL:precision:residency:adapters:)`` reads it as it reads the release, and
    /// `NFKMLXGemma2Net.load(directoryURL:precision:)` reads it as a caption encoder.
    ///
    /// @discussion A decoder loaded at `.checkpoint` is written in its bfloat16, which rounds the merged projections,
    /// as PEFT's merge does.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a decoder that still holds adapters, which
    ///   `NFKMLXLoRA.merge(into:)` folds in, and for a directory that is `release` or holds a sharded checkpoint's index.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func save(_ net: NFKMLXGemma3Net, toDirectoryURL directory: URL, release: URL) throws {
        guard !net.leafModules().flattened().contains(where: { $0.1 is NFKMLXLoRAAdapter }) else {
            throw NFKMLXError.checkpointNotWritable(
                "the network still holds LoRA adapters; NFKMLXLoRA.merge(into:) folds them into its weights first")
        }
        try NFKMLXSmolVLM.requireWritable(directory, release: release)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try NFKMLXReleaseCopy.write(releaseArrays(of: net), to: directory.appendingPathComponent("model.safetensors"))
        try NFKMLXReleaseCopy.describe(directory, as: release)
    }

    /// A decoder path under the release's names.
    static func releaseName(_ path: String) -> String { "model." + path }

    /// The decoder's parameters under the release's names, in the type the decoder was loaded at. The output
    /// projection is the embedding, which the release stores once.
    static func releaseArrays(of net: NFKMLXGemma3Net) -> [String: MLXArray] {
        let type = net.embedTokens.weight.dtype
        return Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { path, value in
            (releaseName(path), value.dtype == .float32 ? value.asType(type) : value)
        })
    }
}

extension NFKMLXGemma3Net {

    /// The logits `[1, T, vocabulary]` of a training pass over the token sequence `[T]`, each layer's dropout under its
    /// own seed and its activations recomputed in the backward pass where asked.
    func trainingLogits(_ tokens: MLXArray, dropoutSeed: UInt64, recomputesBlocks: Bool) -> MLXArray {
        let masks = NFKMLXGemma3Masks.make(length: tokens.dim(0), offset: 0, window: configuration.slidingWindow,
                                           blockIds: nil, bidirectional: configuration.isBidirectional)
        var hidden = embed(tokens.reshaped([1, -1]))
        for (index, layer) in layers.enumerated() {
            let mask = configuration.isFullAttention(layer: index) ? masks.full : masks.sliding
            hidden = NFKMLXSmolVLMNet.run(layer, on: hidden, dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(dropoutSeed, UInt64(index)),
                                          recomputes: recomputesBlocks) { layer($0, mask: mask, cache: nil, layer: index) }
        }
        return logits(fromHidden: norm(hidden))
    }
}

/// The settings of an Objective-C Gemma 2 fine-tune (``NFKMLXGemma2FineTuning``). The defaults are the notebook's.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXGemma2FineTuneOptions)
public final class NFKMLXGemma2FineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// The adapters' rank, their alpha, and the dropout on their input.
    @objc public var rank = 8
    @objc public var alpha: Float = 16
    @objc public var dropout = NFKMLXGemma2.referenceDropout
    /// Writes a release directory with the adapters merged into its weights, in place of an adapter directory.
    @objc public var mergesAdapters = false
    /// The repository an adapter directory states as its base, such as `google/gemma-2-2b-it`.
    @objc public var baseModel: String?
    /// AdamW's rate and decoupled weight decay.
    @objc public var learningRate = NFKMLXGemma2.referenceLearningRate
    @objc public var weightDecay = NFKMLXGemma2.referenceWeightDecay
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm = NFKMLXGemma2.referenceGradientNorm
    /// How many texts each update averages.
    @objc public var accumulationSteps = 1
    /// Seeds the adapters' initialization and the dropout.
    @objc public var seed: UInt64 = 0
    /// Recomputes each layer in the backward pass, which holds one layer's activations at a time.
    @objc public var recomputesBlocksInBackward = true
    /// Holds the release in its own bfloat16 and computes the passes in it. The adapters keep a float32 copy.
    @objc public var trainsInHalfPrecision = false
}

/// Gemma 2's fine-tune from Objective-C: texts in, an adapter directory or a release directory out. Introduced in
/// InferKit 0.4.0.
@objc(NFKMLXGemma2FineTuning)
public final class NFKMLXGemma2FineTuning: NSObject {

    /// Fine-tunes a release on one reply per prompt, or on plain texts, and writes the result to
    /// `outputDirectoryURL`, returning each step's loss.
    ///
    /// @discussion The result is `adapter_model.safetensors` and its `adapter_config.json`, which
    /// `+[NFKMLXModelRegistry backendNamed:weightsURL:options:error:]` loads beside the release under
    /// `NFKModelLoadOptionAdapters`. With ``NFKMLXGemma2FineTuneOptions/mergesAdapters`` it is a release directory,
    /// which `+[NFKMLXGemma2 backendWithDirectoryURL:error:]` loads.
    ///
    /// The run reads the texts in order and starts over after the last one; shuffle them beforehand. Blocking and
    /// minutes long; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - prompts: what each reply answers, as a user's message; nil trains on `texts` as plain text, every token
    ///     scored.
    ///   - texts: the reply each prompt teaches, or the plain texts.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneWithDirectoryURL:prompts:texts:options:outputDirectoryURL:error:)
    public static func fineTune(directoryURL: URL, prompts: [String]?, texts: [String],
                                options: NFKMLXGemma2FineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !texts.isEmpty, prompts.map({ $0.count == texts.count }) ?? true else {
            throw NFKMLXError.trainingDataMismatch(
                "a fine-tune reads one reply per prompt: \(prompts?.count ?? 0) prompts, \(texts.count) texts")
        }
        try NFKMLXSmolVLM.requireWritable(outputDirectoryURL, release: directoryURL)
        let net = try NFKMLXGemma2.network(directoryURL: directoryURL,
                                           precision: options.trainsInHalfPrecision ? .checkpoint : .float32)
        let reader = try NFKMLXGemma2ExampleReader(net: net, directoryURL: directoryURL)
        let examples = try prompts.map { try zip($0, texts).map { try reader.example(prompt: $0, reply: $1) } }
            ?? texts.map { try reader.example(text: $0) }
        let losses = try NFKMLXGemma2.fineTune(
            net, examples: { examples[$0 % examples.count] }, rank: options.rank, alpha: options.alpha,
            loraDropout: options.dropout, learningRate: options.learningRate, weightDecay: options.weightDecay,
            steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward,
            accumulationSteps: options.accumulationSteps, precision: options.trainsInHalfPrecision ? .bfloat16 : .float32)
        if options.mergesAdapters {
            try NFKMLXLoRA.merge(into: net)
            try NFKMLXGemma2.save(net, toDirectoryURL: outputDirectoryURL, release: directoryURL)
        } else {
            try NFKMLXGemma2.saveAdapters(of: net, toDirectoryURL: outputDirectoryURL, baseModel: options.baseModel)
        }
        return losses.map { NSNumber(value: $0) }
    }
}
