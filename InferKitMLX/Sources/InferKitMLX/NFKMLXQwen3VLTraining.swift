//
//  NFKMLXQwen3VLTraining.swift
//  InferKitMLX
//
//  Fine-tunes a Qwen3-VL release on images and conversations, by the training code its authors publish
//  (QwenLM/Qwen3-VL at 96588727, `qwen-vl-finetune`): LoRA over the decoder's attention projections, or the
//  image merger and the whole decoder with the image tower frozen, scored by transformers' causal
//  language-model loss over the assistant's turns.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// What a Qwen3-VL fine-tune trains. Introduced in InferKit 0.4.0.
public enum NFKMLXQwen3VLTrainable: Sendable, Equatable {

    /// `train_qwen.py`'s LoRA: adapters on the query, key, value, and output projections of the decoder's
    /// attention, everything else frozen. The image tower holds its queries, keys, and values in one
    /// layer, `qkv`, which the script's names do not reach.
    ///
    /// @discussion The rank and the alpha are the README's example. The script reads the dropout as
    /// `lora_dropout or 0.05`, so the 0.0 of that example trains at 0.05.
    case lora(rank: Int = 8, alpha: Float = 16, dropout: Float = 0.05)

    /// Every weight of the image merger and the decoder, the image tower and its deepstack mergers frozen:
    /// the `tune_mm_mlp` and `tune_mm_llm` run of `scripts/sft_qwen3_4b.sh`.
    case mergerAndDecoder

    static let targetNames: Set<String> = ["q_proj", "k_proj", "v_proj", "o_proj"]

    static func adapts(_ path: String) -> Bool {
        path.split(separator: ".").last.map { targetNames.contains(String($0)) } ?? false
    }
}

/// The two halves of a Qwen3-VL model as one trainable network: `visual`, the image tower, and
/// `language_model`, the decoder. ``NFKMLXQwen3VL/network`` gives a loaded model's, which shares its layers.
/// Introduced in InferKit 0.4.0.
public final class NFKMLXQwen3VLNet: Module {
    @ModuleInfo(key: "visual") public var visual: NFKMLXQwen3VLVisionNet
    @ModuleInfo(key: "language_model") public var decoder: NFKMLXLanguageNet

    init(visual: NFKMLXQwen3VLVisionNet, decoder: NFKMLXLanguageNet) {
        _visual.wrappedValue = visual
        _decoder.wrappedValue = decoder
        super.init()
    }

    /// A network of random weights at a geometry, which ``NFKMLXQwen3VLVisionConfiguration/configuration(fromHuggingFace:)``
    /// and ``NFKMLXQwen3VL/decoderConfiguration(directoryURL:)`` read from a release.
    public convenience init(vision: NFKMLXQwen3VLVisionConfiguration, decoder: NFKMLXLanguageConfiguration) {
        self.init(visual: NFKMLXQwen3VLVisionNet(vision), decoder: NFKMLXLanguageNet(decoder))
    }
}

/// One conversation and its images, as a Qwen3-VL fine-tune reads them.
/// ``NFKMLXQwen3VL/trainingExample(image:question:answer:maximumPixels:)`` builds one with a release's processor.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXQwen3VLTrainingExample {
    /// Each image's flattened patches and patch grid, as ``NFKMLXQwen3VLImageProcessor/process(_:)`` returns
    /// them, in the conversation's order. Empty for a conversation without images.
    public var images: [(pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int))]
    /// The expanded conversation's ids, holding one image token for each merged patch.
    public var inputIds: [Int]
    /// The ids to score, ``NFKMLXCausalLanguageObjective/ignoredLabel`` where a position is not scored.
    public var labels: [Int32]

    public init(images: [(pixelValues: MLXArray, grid: (t: Int, h: Int, w: Int))], inputIds: [Int], labels: [Int32]) {
        self.images = images
        self.inputIds = inputIds
        self.labels = labels
    }
}

extension NFKMLXQwen3VL {

    /// AdamW's rate and decoupled weight decay, the gradient norm's bound, and the share of the updates the
    /// rate warms up over: `scripts/sft_qwen3_4b.sh`, the authors' script for Qwen3-VL. The README's general
    /// example runs a rate of 2e-7 and a decay of 0.01. Introduced in InferKit 0.4.0.
    @objc public static let referenceLearningRate: Float = 1e-5
    @objc public static let referenceWeightDecay: Float = 0
    @objc public static let referenceGradientNorm: Float = 1
    @objc public static let referenceWarmupRatio: Double = 0.03
    /// The examples an update averages in that script, batches of 4 accumulated 4 times. Introduced in
    /// InferKit 0.4.0.
    @objc public static let referenceAccumulationSteps = 16
    /// The most pixels an example's image keeps, `argument.py`'s `max_pixels`: 576 patches of 28 × 28.
    /// Introduced in InferKit 0.4.0.
    @objc public static let referenceMaximumPixels = 576 * 28 * 28

    /// The model's network, which a fine-tune trains in place. Introduced in InferKit 0.4.0.
    public var network: NFKMLXQwen3VLNet { NFKMLXQwen3VLNet(visual: visionNet, decoder: textDecoder) }

    // MARK: - Examples

    /// An example that teaches the model to give `answer` to `question` about `image`. `maximumPixels` is
    /// as in ``trainingExample(messages:images:maximumPixels:)``. Introduced in InferKit 0.4.0.
    public func trainingExample(image: CGImage, question: String, answer: String,
                                maximumPixels: Int = referenceMaximumPixels) throws -> NFKMLXQwen3VLTrainingExample {
        try trainingExample(messages: Self.trainingMessages(question: question, answer: answer), images: [image],
                            maximumPixels: maximumPixels)
    }

    /// An example from a conversation in the form `NFKInputMessages` takes, its images in order.
    ///
    /// @discussion The text is the release's chat template over the conversation with no generation prompt.
    /// Every assistant turn is scored, through the end of the turn and the newline after it; nothing else is.
    ///
    /// - Parameters:
    ///   - messages: the conversation, holding at least one assistant turn.
    ///   - images: the pictures its image parts stand for, in order.
    ///   - maximumPixels: the most pixels an image keeps, which sets how many tokens it becomes, one per
    ///     32 × 32. Inference reads an image at the release's own bound, so an image past this one is trained
    ///     smaller than it is later read.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a release without a chat template, or messages
    ///   whose images do not match `images`; `NFKMLXError.trainingDataMismatch` for a conversation with no
    ///   assistant turn, or one longer than the decoder's positions.
    ///
    /// Introduced in InferKit 0.4.0.
    public func trainingExample(messages: [[String: Any]], images: [CGImage],
                                maximumPixels: Int = referenceMaximumPixels) throws -> NFKMLXQwen3VLTrainingExample {
        let prepared = images.map { trainingImage($0, maximumPixels: maximumPixels) }
        let (ids, labels) = try trainingIds(messages: messages, images: prepared)
        return NFKMLXQwen3VLTrainingExample(images: prepared.map { ($0.pixels, $0.grid) }, inputIds: ids, labels: labels)
    }

    static func trainingMessages(question: String, answer: String) -> [[String: Any]] {
        [["role": "user", "content": question], ["role": "assistant", "content": answer]]
    }

    /// The image under the release's processor with its upper pixel bound lowered. The lower bound stays the
    /// release's, which inference scales a small image up to.
    func trainingImage(_ image: CGImage, maximumPixels: Int) -> NFKMLXVisionImage {
        prepareChatImage(image, processor: NFKMLXQwen3VLImageProcessor(
            patchSize: processor.patchSize, temporalPatchSize: processor.temporalPatchSize, mergeSize: processor.mergeSize,
            minPixels: processor.minPixels, maxPixels: max(processor.minPixels, min(processor.maxPixels, maximumPixels)),
            mean: processor.mean, std: processor.std))
    }

    func trainingIds(messages: [[String: Any]], images: [NFKMLXVisionImage]) throws -> (ids: [Int], labels: [Int32]) {
        let text = try NFKMLXVisionPrompt.render(messages, images: images, model: self, addGenerationPrompt: false)
        let ids = chatTokenizer.encode(text).map(\.intValue)
        if let positions = textDecoder.configuration.contextLength, ids.count > positions {
            throw NFKMLXError.trainingDataMismatch("the conversation is \(ids.count) tokens and the decoder has \(positions) positions")
        }
        let labels = Self.labels(ids: ids, opening: chatTokenizer.encode("<|im_start|>assistant").map(\.intValue),
                                 closing: chatTokenizer.encode("<|im_end|>").map(\.intValue))
        guard labels.contains(where: { $0 != NFKMLXCausalLanguageObjective.ignoredLabel }) else {
            throw NFKMLXError.trainingDataMismatch("the conversation has no assistant turn to score")
        }
        return (ids, labels)
    }

    /// `preprocess_qwen_visual`'s label rule: past each `opening` and the one token after it, the header's
    /// newline, through the next `closing` and the one token that follows. A turn that never closes is not
    /// scored.
    ///
    /// @discussion The script finds a turn by the word `assistant` alone. This takes the turn's marker with
    /// it, so a question that holds the word is not scored as an answer. The newline is counted and not
    /// matched, since the tokenizer joins it to one the answer starts with.
    static func labels(ids: [Int], opening: [Int], closing: [Int]) -> [Int32] {
        var labels = [Int32](repeating: NFKMLXCausalLanguageObjective.ignoredLabel, count: ids.count)
        func holds(_ run: [Int], at position: Int) -> Bool {
            !run.isEmpty && position + run.count <= ids.count && ids[position ..< position + run.count].elementsEqual(run)
        }
        var position = 0
        while position < ids.count {
            guard holds(opening, at: position) else {
                position += 1
                continue
            }
            let start = position + opening.count + 1
            guard let end = (start ..< max(start, ids.count)).first(where: { holds(closing, at: $0) }) else { break }
            position = end + closing.count
            for index in start ..< min(position + 1, ids.count) {
                labels[index] = Int32(ids[index])
            }
        }
        return labels
    }

    // MARK: - Training

    /// Trains a Qwen3-VL network on images and conversations, returning each step's loss.
    ///
    /// @discussion The image tower never trains, so each step runs it once, outside the pass the gradient
    /// takes. The rate warms up over ``referenceWarmupRatio`` of the updates and falls to zero along half a
    /// cosine. The adapters start from PEFT's default initialization, as the script leaves it.
    ///
    /// The script trains in bfloat16 over a base held in bfloat16. A network from
    /// ``network(directoryURL:precision:)`` at `.checkpoint`, trained with `precision: .bfloat16`, does
    /// the same: the base takes half the memory and the adapters keep a float32 copy.
    ///
    /// ``saveAdapters(of:toDirectoryURL:baseModel:)`` writes the adapters as the script's run does, for
    /// `NFKModelLoadOptionAdapters`. `NFKMLXLoRA.merge(into:)`, then ``save(_:toDirectoryURL:release:)``,
    /// writes a release directory instead.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(directoryURL:precision:)`` or ``network``. It is adapted in place.
    ///   - examples: supplies one example for each index, from ``trainingExample(image:question:answer:maximumPixels:)``.
    ///   - trainable: what the run trains.
    ///   - objective: the loss over the logits and the example's labels.
    ///   - learningRate: AdamW's rate. Read when `optimizer` is nil.
    ///   - weightDecay: AdamW's decoupled decay. Biases and norms take none, as the `Trainer` exempts them.
    ///   - optimizer: replaces AdamW; its rate then stays constant unless `learningRateSchedule` is set.
    ///   - steps: how many updates.
    ///   - seed: seeds the adapters' initialization and the dropout.
    ///   - clipGradientNorm: the global gradient norm's bound; nil clips nothing.
    ///   - recomputesBlocksInBackward: recomputes each layer in the backward pass, the script's
    ///     `gradient_checkpointing`, which holds one layer's activations at a time.
    ///   - accumulationSteps: how many examples each update averages; see ``referenceAccumulationSteps``.
    ///   - precision: the precision the passes compute in.
    ///   - learningRateSchedule: replaces the schedule over the run.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Minutes long; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXQwen3VLNet,
        examples: (Int) -> NFKMLXQwen3VLTrainingExample,
        trainable: NFKMLXQwen3VLTrainable = .lora(),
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
        var example = NFKMLXQwen3VLTrainingExample(images: [], inputIds: [], labels: [])
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: { try freeze(net, trainable: trainable, seed: seed) },
                optimizer: optimizer,
                reference: {
                    NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay,
                                                    exempting: isExemptFromDecay)
                },
                referenceSchedule: { .cosineWithWarmup(steps: steps, warmupSteps: warmupSteps(of: steps)) },
                steps: steps,
                arrays: { index in
                    dropoutSeed = NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index))
                    example = examples(index)
                    return [MLXArray(example.labels)] + net.towerStates(of: example)
                },
                loss: { net, arrays in
                    objective.loss(logits: net.trainingLogits(of: example, towerStates: Array(arrays.dropFirst()),
                                                              dropoutSeed: dropoutSeed,
                                                              recomputesBlocks: recomputesBlocksInBackward),
                                   labels: arrays[0])
                },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
        }
    }

    /// The updates the rate warms up over, as transformers' `get_warmup_steps` rounds the ratio.
    static func warmupSteps(of steps: Int, ratio: Double = referenceWarmupRatio) -> Int {
        Int((Double(steps) * ratio).rounded(.up))
    }

    static func freeze(_ net: NFKMLXQwen3VLNet, trainable: NFKMLXQwen3VLTrainable, seed: UInt64) throws {
        switch trainable {
        case .lora(let rank, let alpha, let dropout):
            let adapted = try withRandomState(MLXRandom.RandomState(seed: seed &+ 1)) {
                try NFKMLXLoRA.apply(to: net, rank: rank, alpha: alpha, dropout: dropout) { path, _ in
                    NFKMLXQwen3VLTrainable.adapts(path)
                }
            }
            guard adapted > 0 else {
                throw NFKMLXError.trainingDataMismatch("no projections were found to adapt, so nothing would train")
            }
        case .mergerAndDecoder:
            net.visual.freeze()
            net.visual.merger.unfreeze()
        }
    }

    /// The parameters transformers' `Trainer` decays none of: biases and normalization layers.
    static func isExemptFromDecay(_ path: String) -> Bool {
        path.hasSuffix("bias") || path.contains("norm")
    }

    // MARK: - Loading and saving

    /// The network of a downloaded release, without the tokenizer and the processor an example reads.
    /// `precision` `.checkpoint` keeps the decoder in the release's bfloat16. The decoder is held whole,
    /// which training needs. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXQwen3VLNet {
        try NFKMLXQwen3VLNet(visual: visionNet(directoryURL: directoryURL),
                             decoder: decoder(directoryURL: directoryURL, precision: precision, residency: .resident))
    }

    /// Writes the network's adapters as PEFT writes them, `adapter_model.safetensors` and
    /// `adapter_config.json`, under transformers' names for the model.
    ///
    /// @discussion A release loads them beside its own weights through
    /// `NFKMLXModelRegistry.backend(named:weightsURL:options:)` with `NFKModelLoadOptionAdapters` naming the
    /// first file. PEFT loads them over the published model.
    ///
    /// - Parameters:
    ///   - net: the trained network, with its adapters still held.
    ///   - directory: where the two files go.
    ///   - baseModel: the repository to state as the base, such as `Qwen/Qwen3-VL-2B-Instruct`.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a network that holds no adapter.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXQwen3VLNet, toDirectoryURL directory: URL, baseModel: String? = nil) throws {
        try NFKMLXAdapterExport.write(adaptersOf: net, to: directory, baseModel: baseModel, storedName: releaseName)
    }

    /// Writes a trained network as a release directory: the weights under the release's own tensor names,
    /// beside the configuration, tokenizer, and processor files of `release`, the directory the network
    /// came from. ``model(directoryURL:)`` and the backend factories read it as they read a release.
    ///
    /// @discussion The weights are written in the type the decoder was loaded at. A decoder held in bfloat16
    /// rounds its merged adapters to it, as PEFT's merge does; ``saveAdapters(of:toDirectoryURL:baseModel:)``
    /// keeps them whole.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a network that still holds adapters, which
    ///   `NFKMLXLoRA.merge(into:)` folds in; for a mixture-of-experts release, whose experts the
    ///   release stores fused; and for a directory that is `release` or holds a sharded checkpoint's index.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func save(_ net: NFKMLXQwen3VLNet, toDirectoryURL directory: URL, release: URL) throws {
        guard !net.leafModules().flattened().contains(where: { $0.1 is NFKMLXLoRAAdapter }) else {
            throw NFKMLXError.checkpointNotWritable(
                "the network still holds LoRA adapters; NFKMLXLoRA.merge(into:) folds them into its weights first")
        }
        guard !net.decoder.configuration.isMixtureOfExperts else {
            throw NFKMLXError.checkpointNotWritable(
                "a mixture-of-experts release is not written whole; save its adapters with saveAdapters(of:toDirectoryURL:baseModel:)")
        }
        try NFKMLXSmolVLM.requireWritable(directory, release: release)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try NFKMLXReleaseCopy.write(releaseArrays(of: net), to: directory.appendingPathComponent("model.safetensors"))
        try NFKMLXReleaseCopy.describe(directory, as: release)
    }

    /// A network path under transformers' names: the inverse of ``decoderModuleKey(outerPrefix:tied:)`` for the
    /// decoder, and `model.visual.` for the image tower.
    static func releaseName(_ path: String) -> String {
        if path.hasPrefix("language_model.model.") {
            return "model.language_model." + path.dropFirst("language_model.model.".count)
        }
        return path.hasPrefix("language_model.") ? String(path.dropFirst("language_model.".count)) : "model." + path
    }

    /// The network's parameters under the release's tensor names, the patch embedding as the convolution the
    /// release stores.
    static func releaseArrays(of net: NFKMLXQwen3VLNet) -> [String: MLXArray] {
        let vision = net.visual.configuration
        let type = net.decoder.model.embedTokens.weight.dtype
        var arrays = [String: MLXArray]()
        for (path, value) in net.parameters().flattened() {
            let shaped = path == "visual.patch_embed.proj.weight"
                ? value.reshaped([value.dim(0), 3, vision.temporalPatchSize, vision.patchSize, vision.patchSize]) : value
            arrays[releaseName(path)] = shaped.dtype.isFloatingPoint ? shaped.asType(type) : shaped
        }
        return arrays
    }
}

extension NFKMLXQwen3VLNet {

    /// What the frozen image tower makes of an example's images: its last states before the merger, then
    /// each deepstack level, each over every image in order. Empty for an example without images.
    func towerStates(of example: NFKMLXQwen3VLTrainingExample) -> [MLXArray] {
        guard !example.images.isEmpty else { return [] }
        let passes = example.images.map { image in
            let (hidden, deepstack) = visual.unmerged(image.pixelValues, grid: image.grid)
            return [hidden] + deepstack
        }
        return passes[0].indices.map { level in concatenated(passes.map { $0[level] }, axis: 0) }
    }

    /// The logits `[1, T, vocabulary]` a training step scores, from ``towerStates(of:)``. `dropoutSeed` seeds
    /// each layer's dropout apart, so a layer's rerun in the backward pass drops what its forward dropped.
    func trainingLogits(of example: NFKMLXQwen3VLTrainingExample, towerStates: [MLXArray], dropoutSeed: UInt64,
                        recomputesBlocks: Bool) -> MLXArray {
        let input = NFKMLXQwen3VL.decoderInput(
            decoder: decoder, inputIds: example.inputIds, visionFeatures: towerStates.first.map { visual.merger($0) },
            deepstack: Array(towerStates.dropFirst()), layout: .interleaved) { example.images[$0].grid }
        return decoder.logits(fromHidden: decoder.trainingHiddenStates(
            fromEmbeddings: input.embeddings, multimodal: input.multimodal, dropoutSeed: dropoutSeed,
            recomputesBlocks: recomputesBlocks))
    }
}

/// The settings of an Objective-C Qwen3-VL fine-tune (``NFKMLXQwen3VLFineTuning``). The defaults are the
/// authors' script's. Introduced in InferKit 0.4.0.
@objc(NFKMLXQwen3VLFineTuneOptions)
public final class NFKMLXQwen3VLFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// The adapters' rank, their alpha, and the dropout on their input.
    @objc public var rank = 8
    @objc public var alpha: Float = 16
    @objc public var dropout: Float = 0.05
    /// Trains every weight of the image merger and the decoder in place of adapters.
    @objc public var trainsEveryWeight = false
    /// Writes a release directory with the adapters merged into its weights, in place of an adapter
    /// directory. A run of ``trainsEveryWeight`` always writes a release directory.
    @objc public var mergesAdapters = false
    /// The repository an adapter directory states as its base, such as `Qwen/Qwen3-VL-2B-Instruct`.
    @objc public var baseModel: String?
    /// AdamW's rate and decoupled weight decay.
    @objc public var learningRate = NFKMLXQwen3VL.referenceLearningRate
    @objc public var weightDecay = NFKMLXQwen3VL.referenceWeightDecay
    /// The share of the updates the rate rises over before it falls to zero at ``steps``.
    @objc public var warmupRatio = NFKMLXQwen3VL.referenceWarmupRatio
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm = NFKMLXQwen3VL.referenceGradientNorm
    /// How many examples each update averages. The script averages
    /// ``NFKMLXQwen3VL/referenceAccumulationSteps``.
    @objc public var accumulationSteps = 1
    /// The most pixels an example's image keeps.
    @objc public var maximumPixels = NFKMLXQwen3VL.referenceMaximumPixels
    /// Seeds the adapters' initialization and the dropout.
    @objc public var seed: UInt64 = 0
    /// Recomputes each layer in the backward pass, which holds one layer's activations at a time.
    @objc public var recomputesBlocksInBackward = true
    /// Computes the passes in bfloat16, as the script does. A run of adapters then holds the decoder in the
    /// release's bfloat16 too, half the memory.
    @objc public var trainsInHalfPrecision = false

    var trainable: NFKMLXQwen3VLTrainable {
        trainsEveryWeight ? .mergerAndDecoder : .lora(rank: rank, alpha: alpha, dropout: dropout)
    }
}

/// Qwen3-VL's fine-tune from Objective-C: images, questions, and answers in, an adapter directory or a
/// release directory out. Introduced in InferKit 0.4.0.
@objc(NFKMLXQwen3VLFineTuning)
public final class NFKMLXQwen3VLFineTuning: NSObject {

    /// Fine-tunes a release on one question and answer per image and writes the result to
    /// `outputDirectoryURL`, returning each step's loss.
    ///
    /// @discussion The result is `adapter_model.safetensors` and its `adapter_config.json`, which
    /// `+[NFKMLXModelRegistry backendNamed:weightsURL:options:error:]` loads beside the release under
    /// `NFKModelLoadOptionAdapters`. With ``NFKMLXQwen3VLFineTuneOptions/mergesAdapters`` or
    /// ``NFKMLXQwen3VLFineTuneOptions/trainsEveryWeight`` it is a release directory, which
    /// `+[NFKMLXQwen3VL backendWithDirectoryURL:error:]` loads.
    ///
    /// The run reads the examples in order and starts over after the last one; shuffle them beforehand.
    /// Blocking and minutes long; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - images: each example's image, a `CGImage`, a `CVPixelBuffer`, or an `MTLTexture`.
    ///   - questions: each example's question.
    ///   - answers: the answer each example teaches.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneWithDirectoryURL:images:questions:answers:options:outputDirectoryURL:error:)
    public static func fineTune(directoryURL: URL, images: [Any], questions: [String], answers: [String],
                                options: NFKMLXQwen3VLFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !images.isEmpty, images.count == questions.count, images.count == answers.count else {
            throw NFKMLXError.trainingDataMismatch(
                "a fine-tune reads one question and one answer per image: \(images.count) images, "
                + "\(questions.count) questions, \(answers.count) answers")
        }
        try NFKMLXSmolVLM.requireWritable(outputDirectoryURL, release: directoryURL)
        let holdsHalf = options.trainsInHalfPrecision && !options.trainsEveryWeight
        let model = try NFKMLXQwen3VL.model(directoryURL: directoryURL, precision: holdsHalf ? .checkpoint : .float32,
                                            residency: .resident)
        // The patches are cut again at each step, so a long set holds one example's pixels at a time.
        let examples = try zip(images, zip(questions, answers)).map { value, pair in
            let image = try NFKMLXImageBridge.cgImage(fromValue: value)
            let messages = NFKMLXQwen3VL.trainingMessages(question: pair.0, answer: pair.1)
            return (image: image, text: try model.trainingIds(messages: messages, images: [
                model.trainingImage(image, maximumPixels: options.maximumPixels)]))
        }
        let net = model.network
        let losses = try NFKMLXQwen3VL.fineTune(
            net, examples: { index in
                let example = examples[index % examples.count]
                let image = model.trainingImage(example.image, maximumPixels: options.maximumPixels)
                return NFKMLXQwen3VLTrainingExample(images: [(image.pixels, image.grid)], inputIds: example.text.ids,
                                                    labels: example.text.labels)
            },
            trainable: options.trainable, learningRate: options.learningRate, weightDecay: options.weightDecay,
            steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward,
            accumulationSteps: options.accumulationSteps, precision: options.trainsInHalfPrecision ? .bfloat16 : .float32,
            learningRateSchedule: .cosineWithWarmup(
                steps: options.steps, warmupSteps: NFKMLXQwen3VL.warmupSteps(of: options.steps, ratio: options.warmupRatio)))
        if !options.trainsEveryWeight && !options.mergesAdapters {
            try NFKMLXQwen3VL.saveAdapters(of: net, toDirectoryURL: outputDirectoryURL, baseModel: options.baseModel)
        } else {
            if !options.trainsEveryWeight {
                try NFKMLXLoRA.merge(into: net)
            }
            try NFKMLXQwen3VL.save(net, toDirectoryURL: outputDirectoryURL, release: directoryURL)
        }
        return losses.map { NSNumber(value: $0) }
    }
}
