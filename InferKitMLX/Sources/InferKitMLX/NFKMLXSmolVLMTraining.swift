//
//  NFKMLXSmolVLMTraining.swift
//  InferKitMLX
//
//  Fine-tunes a SmolVLM2 release on images, questions, and answers, by the notebooks its authors publish
//  (huggingface/smollm, `vision/finetuning/Smol_VLM_FT.ipynb` and `SmolVLM2_Video_FT.ipynb`): LoRA over
//  every projection of the decoder and the image tower's queries, keys, and values, or the whole model with
//  the image tower frozen, scored by transformers' causal language-model loss over the text.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// What a SmolVLM fine-tune trains. Introduced in InferKit 0.4.0.
public enum NFKMLXSmolVLMTrainable: Sendable, Equatable {

    /// The notebooks' LoRA: adapters on every attention and feed-forward projection of the decoder, and on
    /// the query, key, and value projections of the image tower. The defaults are the notebooks' values.
    case lora(rank: Int = 8, alpha: Float = 8, dropout: Float = 0.1)

    /// The same adapters on the decoder alone. The image tower takes no gradient, so a step runs it once
    /// and holds none of its activations.
    case decoderLoRA(rank: Int = 8, alpha: Float = 8, dropout: Float = 0.1)

    /// Every weight of the connector and the decoder, the image tower frozen: the notebooks' run without
    /// LoRA.
    case connectorAndDecoder

    /// The names the notebooks give peft. peft adapts every linear layer whose last path component is one of
    /// them, which reaches the image tower's `q_proj`, `k_proj`, and `v_proj` beside the decoder's.
    static let targetNames: Set<String> = ["down_proj", "o_proj", "k_proj", "q_proj", "gate_proj", "up_proj", "v_proj"]

    func adapts(_ path: String) -> Bool {
        guard let name = path.split(separator: ".").last, Self.targetNames.contains(String(name)) else { return false }
        switch self {
        case .lora: return true
        case .decoderLoRA: return path.hasPrefix("text_model.")
        case .connectorAndDecoder: return false
        }
    }
}

/// One conversation and its images, as a SmolVLM fine-tune reads them. ``NFKMLXSmolVLM/trainingExample(image:question:answer:)``
/// builds one with a release's processor. Introduced in InferKit 0.4.0.
public struct NFKMLXSmolVLMTrainingExample {
    /// The images' tiles in order, `[tiles, 3, tile, tile]` in `-1 … 1`.
    public var pixelValues: MLXArray
    /// The expanded prompt's ids `[T]`, holding one image token for each token the tiles become.
    public var inputIds: MLXArray
    /// The ids to score `[T]`, ``NFKMLXCausalLanguageObjective/ignoredLabel`` where a position is not scored.
    public var labels: MLXArray

    public init(pixelValues: MLXArray, inputIds: MLXArray, labels: MLXArray) {
        self.pixelValues = pixelValues
        self.inputIds = inputIds
        self.labels = labels
    }
}

extension NFKMLXSmolVLM {

    /// AdamW's rate and decoupled weight decay, the gradient norm's bound, and the warm-up, as the notebooks
    /// and transformers' `Trainer` set them. Introduced in InferKit 0.4.0.
    @objc public static let referenceLearningRate: Float = 1e-4
    @objc public static let referenceWeightDecay: Float = 0.01
    @objc public static let referenceGradientNorm: Float = 1
    @objc public static let referenceWarmupSteps = 50
    /// The examples an update averages in the image notebook, batches of 4 accumulated 4 times.
    /// Introduced in InferKit 0.4.0.
    @objc public static let referenceAccumulationSteps = 16

    /// An example that teaches the model to give `answer` to `question` about `image`. Introduced in
    /// InferKit 0.4.0.
    public func trainingExample(image: CGImage, question: String, answer: String) throws -> NFKMLXSmolVLMTrainingExample {
        try trainingExample(messages: Self.trainingMessages(question: question, answer: answer), images: [image])
    }

    /// An example from a conversation in the form `NFKInputMessages` takes, its images in order.
    ///
    /// @discussion The text is the release's chat template over the conversation with no generation prompt,
    /// trimmed as the notebooks trim it. Every token is scored but the image tokens, the questions among them,
    /// which is the notebooks' collator.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a release without a chat template, or messages
    ///   whose images do not match `images`; `NFKMLXError.trainingDataMismatch` for a conversation longer
    ///   than the decoder's positions.
    ///
    /// Introduced in InferKit 0.4.0.
    public func trainingExample(messages: [[String: Any]], images: [CGImage]) throws -> NFKMLXSmolVLMTrainingExample {
        guard !images.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a SmolVLM example reads at least one image")
        }
        let prepared = images.map { prepareChatImage($0) }
        let ids = try trainingIds(messages: messages, images: prepared)
        return NFKMLXSmolVLMTrainingExample(
            pixelValues: concatenated(prepared.map(\.pixels), axis: 0), inputIds: MLXArray(ids),
            labels: MLXArray(Self.labels(ids: ids, imageTokenId: network.imageTokenId)))
    }

    static func trainingMessages(question: String, answer: String) -> [[String: Any]] {
        [["role": "user", "content": question], ["role": "assistant", "content": answer]]
    }

    func trainingIds(messages: [[String: Any]], images: [NFKMLXVisionImage]) throws -> [Int32] {
        let text = try NFKMLXVisionPrompt.render(messages, images: images, model: self, addGenerationPrompt: false)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let ids = chatTokenizer.encode(text).map(\.int32Value)
        let imageTokens = ids.reduce(0) { $0 + (Int($1) == network.imageTokenId ? 1 : 0) }
        let expected = images.reduce(0) { $0 + $1.tokenCount }
        guard imageTokens == expected else {
            throw NFKMLXError.trainingDataMismatch("the conversation holds \(imageTokens) image tokens for \(expected) image features")
        }
        if let positions = network.decoder.configuration.contextLength, ids.count > positions {
            throw NFKMLXError.trainingDataMismatch("the conversation is \(ids.count) tokens and the decoder has \(positions) positions")
        }
        return ids
    }

    /// The notebooks' label rule: the ids, with the image tokens not scored.
    static func labels(ids: [Int32], imageTokenId: Int) -> [Int32] {
        ids.map { Int($0) == imageTokenId ? NFKMLXCausalLanguageObjective.ignoredLabel : $0 }
    }

    // MARK: - Training

    /// Trains a SmolVLM network on images and conversations, returning each step's loss.
    ///
    /// @discussion The rate warms up over ``referenceWarmupSteps`` updates and falls to zero at `steps`, the
    /// `Trainer`'s default schedule, so a run shorter than the warm-up never reaches `learningRate`: pass a
    /// `learningRateSchedule` for one.
    ///
    /// The adapters start from peft's `init_lora_weights="gaussian"`, as the notebooks set. Two of the
    /// notebooks' settings are not followed: their plain LoRA run also sets `use_dora`, and their QLoRA run
    /// packs the base to 4 bits. Neither changes the objective or the adapted layers.
    ///
    /// Call `NFKMLXLoRA.merge(into:)`, then ``save(_:toDirectoryURL:release:)``, to write a release directory
    /// ``load(directoryURL:)`` reads.
    ///
    /// - Parameters:
    ///   - net: the network, from ``model(directoryURL:)`` or ``network``. It is adapted in place.
    ///   - examples: supplies one example for each index, from ``trainingExample(image:question:answer:)``.
    ///   - trainable: what the run trains.
    ///   - objective: the loss over the logits and the example's labels.
    ///   - learningRate: AdamW's rate. Read when `optimizer` is nil.
    ///   - weightDecay: AdamW's decoupled decay. The norms take none, as the `Trainer` exempts them.
    ///   - optimizer: replaces AdamW; its rate then stays constant unless `learningRateSchedule` is set.
    ///   - steps: how many updates.
    ///   - seed: seeds the adapters' initialization and the dropout.
    ///   - clipGradientNorm: the global gradient norm's bound; nil clips nothing.
    ///   - recomputesBlocksInBackward: recomputes each layer in the backward pass, the notebooks'
    ///     `gradient_checkpointing`, which holds one layer's activations at a time.
    ///   - accumulationSteps: how many examples each update averages; see ``referenceAccumulationSteps``.
    ///   - precision: the precision the passes compute in. The notebooks train in bfloat16.
    ///   - learningRateSchedule: replaces the schedule over the run.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Minutes long; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXSmolVLMNet,
        examples: (Int) -> NFKMLXSmolVLMTrainingExample,
        trainable: NFKMLXSmolVLMTrainable = .lora(),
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
        try net.decoder.requireHeldLayers(for: "train")
        var dropoutSeed = seed
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: { try freeze(net, trainable: trainable, seed: seed) },
                optimizer: optimizer,
                reference: {
                    NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay,
                                                    exempting: isExemptFromDecay)
                },
                referenceSchedule: { .linearWithWarmup(steps: steps, warmupSteps: referenceWarmupSteps) },
                steps: steps,
                arrays: { index in
                    dropoutSeed = NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index))
                    let example = examples(index)
                    return [example.pixelValues, example.inputIds, example.labels]
                },
                loss: { net, arrays in
                    objective.loss(logits: net.trainingLogits(inputIds: arrays[1], pixelValues: arrays[0], dropoutSeed: dropoutSeed,
                                                              recomputesBlocks: recomputesBlocksInBackward),
                                   labels: arrays[2])
                },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
        }
    }

    static func freeze(_ net: NFKMLXSmolVLMNet, trainable: NFKMLXSmolVLMTrainable, seed: UInt64) throws {
        switch trainable {
        case .lora(let rank, let alpha, let dropout), .decoderLoRA(let rank, let alpha, let dropout):
            let adapted = try NFKMLXLoRA.apply(to: net, rank: rank, alpha: alpha, dropout: dropout) { path, _ in
                trainable.adapts(path)
            }
            guard adapted > 0 else {
                throw NFKMLXError.trainingDataMismatch("no projections were found to adapt, so nothing would train")
            }
            NFKTransformerAdapters.initializeGaussian(net, rank: rank, key: MLXRandom.key(seed &+ 1))
        case .connectorAndDecoder:
            net.vision.freeze()
        }
    }

    /// The parameters transformers' `Trainer` decays none of: biases and normalization layers.
    static func isExemptFromDecay(_ path: String) -> Bool {
        path.hasSuffix("bias") || path.contains("norm")
    }

    // MARK: - Writing a release

    /// Writes a trained network as a release directory: the weights under the release's own tensor names,
    /// beside the configuration, tokenizer, and processor files of `release`, the directory the network
    /// came from. ``load(directoryURL:)`` and the backend factories read it as they read a release.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a network that still holds adapters, which
    ///   `NFKMLXLoRA.merge(into:)` folds in, and for a directory that is `release` or holds a sharded
    ///   checkpoint's index.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func save(_ net: NFKMLXSmolVLMNet, toDirectoryURL directory: URL, release: URL) throws {
        guard !net.leafModules().flattened().contains(where: { $0.1 is NFKMLXLoRAAdapter }) else {
            throw NFKMLXError.checkpointNotWritable(
                "the network still holds LoRA adapters; NFKMLXLoRA.merge(into:) folds them into its weights first")
        }
        try requireWritable(directory, release: release)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try NFKMLXReleaseCopy.write(releaseArrays(of: net), to: directory.appendingPathComponent("model.safetensors"))
        try NFKMLXReleaseCopy.describe(directory, as: release)
    }

    static func requireWritable(_ directory: URL, release: URL) throws {
        try NFKMLXSaveDirectory.requireApart(directory, from: release)
        let index = directory.appendingPathComponent("model.safetensors.index.json")
        guard !FileManager.default.fileExists(atPath: index.path) else {
            throw NFKMLXError.checkpointNotWritable(
                "\(directory.lastPathComponent) holds a sharded checkpoint, whose index a reader would follow; name another directory")
        }
    }

    /// The network's parameters under the release's tensor names, the patch convolution in PyTorch's layout:
    /// the inverse of ``loadWeights(vision:connector:decoder:directoryURL:)``.
    static func releaseArrays(of net: NFKMLXSmolVLMNet) -> [String: MLXArray] {
        var arrays = [String: MLXArray]()
        for (path, value) in net.parameters().flattened() {
            if path.hasPrefix("text_model.model.") {
                arrays["model.text_model." + path.dropFirst("text_model.model.".count)] = value
            } else if path.hasPrefix("text_model.") {
                arrays[String(path.dropFirst("text_model.".count))] = value
            } else {
                arrays["model." + path] = value.ndim == 4 ? value.transposed(0, 3, 1, 2) : value
            }
        }
        return arrays
    }
}

extension NFKMLXSmolVLMNet {

    /// The logits `[1, T, vocabulary]` a training step scores. `dropoutSeed` seeds each layer's dropout
    /// apart, so the layer's rerun in the backward pass drops what its forward dropped.
    func trainingLogits(inputIds: MLXArray, pixelValues: MLXArray, dropoutSeed seed: UInt64,
                        recomputesBlocks: Bool) -> MLXArray {
        var hidden = vision.embeddings(pixelValues.transposed(0, 2, 3, 1))
        // A tower that trains nothing takes no gradient, so a recomputed layer would only run it again.
        let recomputesVision = recomputesBlocks && !vision.trainableParameters().flattened().isEmpty
        for (index, layer) in vision.encoder.layers.enumerated() {
            hidden = Self.run(layer, on: hidden, dropoutSeed: Self.dropoutSeed(seed, 1 << 32 + UInt64(index)),
                              recomputes: recomputesVision) { layer($0) }
        }
        let features = connector(vision.postLayerNorm(hidden))
        let embeddings = fusedEmbeddings(inputIds: inputIds, imageFeatures: features)
        return decoder.logits(fromHidden: decoder.trainingHiddenStates(fromEmbeddings: embeddings, dropoutSeed: seed,
                                                                       recomputesBlocks: recomputesBlocks))
    }

    /// ``fusedEmbeddings(inputIds:imageFeatures:)`` over ids `[T]` held as an array.
    func fusedEmbeddings(inputIds: MLXArray, imageFeatures features: MLXArray) -> MLXArray {
        let flat = features.reshaped([-1, features.dim(-1)])
        let text = decoder.embed(inputIds.reshaped([1, -1]))
        let isImage = inputIds .== MLXArray(Int32(imageTokenId))
        let order = cumsum(isImage.asType(.int32)) - 1
        let gathered = flat.take(clip(order, min: 0, max: flat.dim(0) - 1), axis: 0).asType(text.dtype)
        return MLX.where(isImage.reshaped([1, -1, 1]), gathered.expandedDimensions(axis: 0), text)
    }

    /// Runs one layer under its own random state, recomputed in the backward pass or plainly.
    static func run(_ layer: Module, on hidden: MLXArray, dropoutSeed: UInt64, recomputes: Bool,
                    _ body: @escaping (MLXArray) -> MLXArray) -> MLXArray {
        let seeded: ([MLXArray]) -> [MLXArray] = { arrays in
            withRandomState(MLXRandom.RandomState(seed: dropoutSeed)) { [body(arrays[0])] }
        }
        return (recomputes ? NFKMLXCustomFunction.recomputed(layer, seeded) : seeded)([hidden])[0]
    }

    /// ``run(_:on:dropoutSeed:recomputes:_:)`` for a layer that also reads `other`, which receives its gradient too.
    static func run(_ layer: Module, on hidden: MLXArray, other: MLXArray, dropoutSeed: UInt64, recomputes: Bool,
                    _ body: @escaping (MLXArray, MLXArray) -> MLXArray) -> MLXArray {
        let seeded: ([MLXArray]) -> [MLXArray] = { arrays in
            withRandomState(MLXRandom.RandomState(seed: dropoutSeed)) { [body(arrays[0], arrays[1])] }
        }
        return (recomputes ? NFKMLXCustomFunction.recomputed(layer, seeded) : seeded)([hidden, other])[0]
    }

    /// A seed for one draw of a run, apart from the seeds of every other index.
    static func dropoutSeed(_ seed: UInt64, _ index: UInt64) -> UInt64 {
        (seed ^ (index &+ 1) &* 0x9E37_79B9_7F4A_7C15) &* 0xBF58_476D_1CE4_E5B9
    }
}

extension NFKMLXLanguageNet {

    /// The normalized hidden states of a training pass over embeddings `[1, T, hidden]`, with no cache, each
    /// layer's dropout under its own seed and its activations recomputed in the backward pass where asked.
    /// `multimodal` is the rotary and the deepstack ``hiddenStates(fromEmbeddings:cache:multimodal:applyFinalNorm:)`` takes.
    func trainingHiddenStates(fromEmbeddings embeddings: MLXArray, multimodal: NFKLMMultimodal? = nil,
                              dropoutSeed seed: UInt64, recomputesBlocks: Bool) -> MLXArray {
        let mask = NFKMLXLanguageNet.causalMask(embeddings.dim(1), offset: 0)
        var hidden = embeddings
        for (index, layer) in model.layers.enumerated() {
            hidden = NFKMLXSmolVLMNet.run(layer, on: hidden, dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index)),
                                          recomputes: recomputesBlocks) {
                layer($0, mask: mask, cache: nil, layer: index, rope: multimodal?.rope, maskIsCausal: true)
            }
            if let multimodal, index < multimodal.features.count {
                let gathered = multimodal.features[index].take(multimodal.featureIndex, axis: 0)
                    .expandedDimensions(axis: 0).asType(hidden.dtype)
                hidden = hidden + MLX.where(multimodal.mask, gathered, MLXArray(Float(0)).asType(hidden.dtype))
            }
        }
        return model.norm(hidden)
    }
}

/// The settings of an Objective-C SmolVLM fine-tune (``NFKMLXSmolVLMFineTuning``). The defaults are the
/// authors' notebooks'. Introduced in InferKit 0.4.0.
@objc(NFKMLXSmolVLMFineTuneOptions)
public final class NFKMLXSmolVLMFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// The adapters' rank, their alpha, and the dropout on their input.
    @objc public var rank = 8
    @objc public var alpha: Float = 8
    @objc public var dropout: Float = 0.1
    /// Whether the image tower's queries, keys, and values take adapters beside the decoder's projections.
    @objc public var adaptsVision = true
    /// Trains every weight of the connector and the decoder in place of adapters.
    @objc public var trainsEveryWeight = false
    /// AdamW's rate and decoupled weight decay.
    @objc public var learningRate = NFKMLXSmolVLM.referenceLearningRate
    @objc public var weightDecay = NFKMLXSmolVLM.referenceWeightDecay
    /// The updates the rate rises over before it falls linearly to zero at ``steps``. A run of fewer updates
    /// than this never reaches ``learningRate``.
    @objc public var warmupSteps = NFKMLXSmolVLM.referenceWarmupSteps
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm = NFKMLXSmolVLM.referenceGradientNorm
    /// How many examples each update averages. The image notebook averages
    /// ``NFKMLXSmolVLM/referenceAccumulationSteps``.
    @objc public var accumulationSteps = 1
    /// Seeds the adapters' initialization and the dropout.
    @objc public var seed: UInt64 = 0
    /// Recomputes each layer in the backward pass, which holds one layer's activations at a time.
    @objc public var recomputesBlocksInBackward = true
    /// Computes the passes in bfloat16, as the notebooks do, over float32 weights.
    @objc public var trainsInHalfPrecision = false

    var trainable: NFKMLXSmolVLMTrainable {
        if trainsEveryWeight { return .connectorAndDecoder }
        return adaptsVision ? .lora(rank: rank, alpha: alpha, dropout: dropout)
            : .decoderLoRA(rank: rank, alpha: alpha, dropout: dropout)
    }
}

/// SmolVLM's fine-tune from Objective-C: images, questions, and answers in, a release directory out, which
/// `+[NFKMLXSmolVLM backendWithDirectoryURL:error:]` loads. Introduced in InferKit 0.4.0.
@objc(NFKMLXSmolVLMFineTuning)
public final class NFKMLXSmolVLMFineTuning: NSObject {

    /// Fine-tunes a release on one question and answer per image and writes the result to
    /// `outputDirectoryURL`, returning each step's loss.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - images: each example's image, a `CGImage`, a `CVPixelBuffer`, or an `MTLTexture`.
    ///   - questions: each example's question.
    ///   - answers: the answer each example teaches.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing. The adapters are merged
    ///     into the weights written there.
    ///
    /// The run reads the examples in order and starts over after the last one; shuffle them beforehand.
    /// Blocking and minutes long; call it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(fineTuneWithDirectoryURL:images:questions:answers:options:outputDirectoryURL:error:)
    public static func fineTune(directoryURL: URL, images: [Any], questions: [String], answers: [String],
                                options: NFKMLXSmolVLMFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !images.isEmpty, images.count == questions.count, images.count == answers.count else {
            throw NFKMLXError.trainingDataMismatch(
                "a fine-tune reads one question and one answer per image: \(images.count) images, "
                + "\(questions.count) questions, \(answers.count) answers")
        }
        try NFKMLXSmolVLM.requireWritable(outputDirectoryURL, release: directoryURL)
        let model = try NFKMLXSmolVLM.load(directoryURL: directoryURL)
        // The tiles are cut again at each step, so a long set holds one example's pixels at a time.
        let examples = try zip(images, zip(questions, answers)).map { value, pair -> (image: CGImage, ids: [Int32]) in
            let image = try NFKMLXImageBridge.cgImage(fromValue: value)
            return (image, try model.trainingIds(messages: NFKMLXSmolVLM.trainingMessages(question: pair.0, answer: pair.1),
                                                 images: [model.prepareChatImage(image)]))
        }
        let net = model.network
        let losses = try NFKMLXSmolVLM.fineTune(
            net, examples: { index in
                let example = examples[index % examples.count]
                return NFKMLXSmolVLMTrainingExample(
                    pixelValues: model.prepareChatImage(example.image).pixels, inputIds: MLXArray(example.ids),
                    labels: MLXArray(NFKMLXSmolVLM.labels(ids: example.ids, imageTokenId: net.imageTokenId)))
            },
            trainable: options.trainable, learningRate: options.learningRate, weightDecay: options.weightDecay,
            steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward,
            accumulationSteps: options.accumulationSteps, precision: options.trainsInHalfPrecision ? .bfloat16 : .float32,
            learningRateSchedule: .linearWithWarmup(steps: options.steps, warmupSteps: options.warmupSteps))
        if !options.trainsEveryWeight {
            try NFKMLXLoRA.merge(into: net)
        }
        try NFKMLXSmolVLM.save(net, toDirectoryURL: outputDirectoryURL, release: directoryURL)
        return losses.map { NSNumber(value: $0) }
    }
}
