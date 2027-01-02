//
//  NFKMLXVoxtralTraining.swift
//  InferKitMLX
//
//  Fine-tunes a Voxtral release on clips and transcripts. Mistral publishes no training code for it; this
//  follows the community recipe Deep-unlearning/Finetune-Voxtral-ASR at fff34515, `train_lora.py`: LoRA on the
//  attention projections, scored on the transcript by transformers' own loss.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// What a Voxtral fine-tune trains: adapters, everything else frozen. Introduced in InferKit 0.4.0.
public enum NFKMLXVoxtralTrainable: Sendable, Equatable {

    /// Adapters on the query, key, value, and output projections of the decoder's attention, and on the query, key,
    /// and value projections of the audio encoder's, whose output projection the recipe's names do not reach.
    ///
    /// @discussion The recipe freezes the encoder and then adds its adapters, which PEFT leaves open wherever a name
    /// matches, so a run of the script trains the encoder's. A comment in the script calls the encoder frozen;
    /// ``decoderLoRA(rank:alpha:dropout:)`` is that reading.
    case lora(rank: Int = 8, alpha: Float = 32, dropout: Float = 0)

    /// Adapters on the decoder's projections alone. The encoder and the projector then run once a step outside the
    /// pass the gradient takes.
    case decoderLoRA(rank: Int = 8, alpha: Float = 32, dropout: Float = 0)

    static let targetNames: Set<String> = ["q_proj", "k_proj", "v_proj", "o_proj"]

    var reachesEncoder: Bool {
        if case .lora = self { return true }
        return false
    }

    /// Whether the run adapts the layer at `path`, by the last part of its name in transformers.
    func adapts(_ path: String) -> Bool {
        guard reachesEncoder || !path.hasPrefix("audio_tower.") else { return false }
        return NFKMLXVoxtral.releaseName(path).split(separator: ".").last.map { Self.targetNames.contains(String($0)) } ?? false
    }
}

/// One clip and its transcript, as a Voxtral fine-tune reads them. ``NFKMLXVoxtralExampleReader`` builds one with a
/// release's tokenizer. Introduced in InferKit 0.4.0.
public struct NFKMLXVoxtralTrainingExample {
    /// The clip's log-mel features `[1, frames, mels]` over the 30 seconds the encoder reads.
    public var features: MLXArray
    /// The prompt's and the transcript's ids, holding the audio token once for each of the clip's embeddings.
    public var inputIds: [Int]
    /// The ids to score, ``NFKMLXCausalLanguageObjective/ignoredLabel`` where a position is not scored.
    public var labels: [Int32]

    public init(features: MLXArray, inputIds: [Int], labels: [Int32]) {
        self.features = features
        self.inputIds = inputIds
        self.labels = labels
    }
}

/// Builds training examples with a Voxtral release's tokenizer and the transcription request its backend writes.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXVoxtralExampleReader {
    private let tokenizer: NFKMLXTekkenTokenizer
    private let config: NFKMLXVoxtralConfiguration

    /// A reader for `net`, from ``NFKMLXVoxtral/network(directoryURL:precision:)``, with the `tekken.json` of the
    /// release at `directoryURL`.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a release without a readable `tekken.json`.
    public init(net: NFKMLXVoxtralNet, directoryURL: URL) throws {
        guard let tokenizer = NFKMLXTekkenTokenizer(tekkenURL: directoryURL.appendingPathComponent("tekken.json")) else {
            throw NFKMLXError.unsupportedConfiguration("the Voxtral release has no readable tekken.json")
        }
        self.init(config: net.config, tokenizer: tokenizer)
    }

    init(config: NFKMLXVoxtralConfiguration, tokenizer: NFKMLXTekkenTokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    /// An example that teaches the model to answer `transcript` for a mono clip of up to 30 seconds. The transcript
    /// is scored through the end token; the prompt is not.
    ///
    /// - Parameters:
    ///   - samples: the clip, resampled from `sampleRate` to 16 kHz.
    ///   - sampleRate: the rate `samples` was recorded at, in hertz.
    ///   - transcript: the text to teach, written the way the model is to write it.
    ///   - language: the code of the language spoken, which inference states under `NFKInputPrompt`; nil is `en`.
    ///
    /// - Throws: `NFKMLXError.trainingDataMismatch` for an empty clip, or one longer than the 30 seconds the backend
    ///   reads, whose transcript would cover speech the model does not hear.
    public func example(samples: [Float], sampleRate: Int, transcript: String,
                        language: String? = nil) throws -> NFKMLXVoxtralTrainingExample {
        let matched = NFKMLXAudioRate.matched(samples, from: sampleRate, to: NFKMLXVoxtralBackend.sampleRate)
        guard !matched.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("the clip holds no samples")
        }
        guard matched.count <= NFKMLXVoxtralBackend.windowSamples else {
            let seconds = matched.count / NFKMLXVoxtralBackend.sampleRate
            throw NFKMLXError.trainingDataMismatch("the clip lasts \(seconds) seconds and the encoder reads 30; cut it with its transcript")
        }
        let features = NFKMLXVoxtralBackend.features(matched, mels: config.audioMels)
        let (ids, labels) = text(audioCount: audioCount(frames: features.dim(1)), transcript: transcript, language: language)
        return NFKMLXVoxtralTrainingExample(features: features, inputIds: ids, labels: labels)
    }

    /// The embeddings a clip of `frames` features becomes: the encoder halves the frames, and the projector groups them.
    func audioCount(frames: Int) -> Int { (frames + 1) / 2 * config.audioState / config.projectorInputSize }

    /// The recipe's collator: the prompt, the transcript encoded on its own, and the end token, the prompt's labels ignored.
    func text(audioCount: Int, transcript: String, language: String?) -> (ids: [Int], labels: [Int32]) {
        let prompt = NFKMLXVoxtralBackend.promptTokens(language: language ?? NFKMLXVoxtralBackend.defaultLanguage,
                                                       audioCount: audioCount, audioToken: config.audioTokenId,
                                                       tokenizer: tokenizer)
        let target = tokenizer.encode(transcript).map(\.intValue) + [tokenizer.eosTokenId]
        let ignored = [Int32](repeating: NFKMLXCausalLanguageObjective.ignoredLabel, count: prompt.count)
        return (prompt + target, ignored + target.map(Int32.init))
    }
}

extension NFKMLXVoxtral {

    /// AdamW's rate, as the recipe sets it; its decoupled decay and the gradient norm's bound, transformers'
    /// `Trainer` defaults, which the recipe leaves. Introduced in InferKit 0.4.0.
    @objc public static let referenceLearningRate: Float = 5e-5
    @objc public static let referenceWeightDecay: Float = 0
    @objc public static let referenceGradientNorm: Float = 1
    /// The clips an update averages in the recipe, batches of 2 accumulated 4 times. Introduced in InferKit 0.4.0.
    @objc public static let referenceAccumulationSteps = 8

    // MARK: - Training

    /// Trains a Voxtral network on clips and transcripts, returning each step's loss.
    ///
    /// @discussion The rate falls linearly to zero over the run with no warmup, the `Trainer`'s default. The adapters
    /// start from PEFT's default initialization, as the recipe leaves it.
    ///
    /// The recipe trains in bfloat16 over a base held in bfloat16. A network from ``network(directoryURL:precision:)``
    /// at `.checkpoint`, trained with `precision: .bfloat16`, does the same, and the adapters keep a float32 copy.
    ///
    /// ``saveAdapters(of:toDirectoryURL:baseModel:)`` writes the adapters as the recipe's run does, for
    /// `NFKModelLoadOptionAdapters`. `NFKMLXLoRA.merge(into:)`, then ``save(_:toDirectoryURL:release:)``, writes a
    /// release directory instead.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(directoryURL:precision:)``. It is adapted in place.
    ///   - examples: supplies one example for each index, from ``NFKMLXVoxtralExampleReader``.
    ///   - trainable: what the run trains.
    ///   - objective: the loss over the logits and the example's labels.
    ///   - learningRate: AdamW's rate. Read when `optimizer` is nil.
    ///   - weightDecay: AdamW's decoupled decay.
    ///   - optimizer: replaces AdamW; its rate then stays constant unless `learningRateSchedule` is set.
    ///   - steps: how many updates.
    ///   - seed: seeds the adapters' initialization and the dropout.
    ///   - clipGradientNorm: the global gradient norm's bound; nil clips nothing.
    ///   - recomputesBlocksInBackward: recomputes each layer in the backward pass, which holds one layer's
    ///     activations at a time. The recipe holds them all.
    ///   - accumulationSteps: how many examples each update averages; see ``referenceAccumulationSteps``. Each
    ///     example counts once, where the `Trainer` counts each scored token once.
    ///   - precision: the precision the passes compute in.
    ///   - learningRateSchedule: replaces the schedule over the run.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Minutes long; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXVoxtralNet,
        examples: (Int) -> NFKMLXVoxtralTrainingExample,
        trainable: NFKMLXVoxtralTrainable = .lora(),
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
        var dropoutSeed = seed
        var ids = [Int]()
        let trainsEncoder = trainable.reachesEncoder
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: { try freeze(net, trainable: trainable, seed: seed) },
                optimizer: optimizer,
                reference: {
                    NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay,
                                                    exempting: NFKMLXGraniteSpeech.isExemptFromDecay)
                },
                referenceSchedule: { .linearWithWarmup(steps: steps, warmupSteps: 0) },
                steps: steps,
                arrays: { index in
                    dropoutSeed = NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index))
                    let example = examples(index)
                    ids = example.inputIds
                    return [MLXArray(example.labels), trainsEncoder ? example.features : net.frozenAudioEmbeddings(example.features)]
                },
                loss: { net, arrays in
                    let audio = trainsEncoder
                        ? net.trainingAudioEmbeddings(arrays[1], dropoutSeed: dropoutSeed, recomputesBlocks: recomputesBlocksInBackward)
                        : arrays[1]
                    let logits = net.languageModel.trainingLogits(
                        ids: ids, audio: audio, audioToken: net.config.audioTokenId, dropoutSeed: dropoutSeed,
                        recomputesBlocks: recomputesBlocksInBackward)
                    return objective.loss(logits: logits, labels: arrays[0])
                },
                clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
                learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
        }
    }

    static func freeze(_ net: NFKMLXVoxtralNet, trainable: NFKMLXVoxtralTrainable, seed: UInt64) throws {
        let (rank, alpha, dropout): (Int, Float, Float)
        switch trainable {
        case .lora(let r, let a, let d), .decoderLoRA(let r, let a, let d):
            (rank, alpha, dropout) = (r, a, d)
        }
        let adapted = try withRandomState(MLXRandom.RandomState(seed: seed &+ 1)) {
            try NFKMLXLoRA.apply(to: net, rank: rank, alpha: alpha, dropout: dropout) { path, _ in trainable.adapts(path) }
        }
        guard adapted > 0 else {
            throw NFKMLXError.trainingDataMismatch("no projections were found to adapt, so nothing would train")
        }
    }

    // MARK: - Loading and saving

    /// The network of a downloaded release, without the tokenizer ``NFKMLXVoxtralExampleReader`` reads. `precision`
    /// `.checkpoint` keeps the weights in the release's bfloat16. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXVoxtralNet {
        let net = try net(fromDirectory: directoryURL)
        try loadWeights(into: net, fromDirectory: directoryURL, precision: precision)
        return net
    }

    /// Writes the network's adapters as PEFT writes them, `adapter_model.safetensors` and `adapter_config.json`,
    /// under the release's own names, which transformers 4 names the model's layers by.
    ///
    /// @discussion ``backend(directoryURL:precision:adapters:)`` holds them beside the release's weights, and so does
    /// `NFKMLXModelRegistry.backend(named:weightsURL:options:)` with `NFKModelLoadOptionAdapters` naming the first file.
    ///
    /// - Parameters:
    ///   - net: the trained network, with its adapters still held.
    ///   - directory: where the two files go.
    ///   - baseModel: the repository to state as the base, such as `mistralai/Voxtral-Mini-3B-2507`.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a network that holds no adapter.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXVoxtralNet, toDirectoryURL directory: URL, baseModel: String? = nil) throws {
        try NFKMLXAdapterExport.write(adaptersOf: net, to: directory, baseModel: baseModel, storedName: releaseName)
    }

    /// Writes a trained network as a release directory: the weights under the release's own tensor names, beside the
    /// configuration and tokenizer files of `release`, the directory the network came from.
    /// ``backend(directoryURL:precision:adapters:)`` reads it as it reads the release.
    ///
    /// @discussion A network loaded at `.checkpoint` is written in its bfloat16, which rounds the merged projections,
    /// as PEFT's merge does. One loaded at `.float32` keeps in float32 what that load widened and what a merge
    /// changed. ``saveAdapters(of:toDirectoryURL:baseModel:)`` keeps the adapters whole.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a network that still holds adapters, which
    ///   `NFKMLXLoRA.merge(into:)` folds in, and for a directory that is `release` or holds a sharded checkpoint's index.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func save(_ net: NFKMLXVoxtralNet, toDirectoryURL directory: URL, release: URL) throws {
        guard !net.leafModules().flattened().contains(where: { $0.1 is NFKMLXLoRAAdapter }) else {
            throw NFKMLXError.checkpointNotWritable(
                "the network still holds LoRA adapters; NFKMLXLoRA.merge(into:) folds them into its weights first")
        }
        try NFKMLXSmolVLM.requireWritable(directory, release: release)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // The network computes the encoder's positions, and transformers reads them from the file.
        let positions = try NFKMLXReleaseWeights.materializedArrays(inDirectory: release, precision: .checkpoint,
                                                                    remap: { $0 == positionsName ? $0 : nil })
        let arrays = releaseArrays(of: net).merging(positions) { trained, _ in trained }
        try NFKMLXReleaseCopy.write(arrays, to: directory.appendingPathComponent("model.safetensors"))
        try NFKMLXReleaseCopy.describe(directory, as: release)
    }

    static let positionsName = "audio_tower.embed_positions.weight"

    /// A network path under the release's names: the inverse of ``remap(_:)``.
    static func releaseName(_ path: String) -> String {
        guard path.hasPrefix("audio_tower.") else { return path }
        let names = [(".blocks.", ".layers."), (".attn.query", ".self_attn.q_proj"), (".attn.key", ".self_attn.k_proj"),
                     (".attn.value", ".self_attn.v_proj"), (".attn.out", ".self_attn.out_proj"),
                     (".attn_ln", ".self_attn_layer_norm"), (".mlp_ln", ".final_layer_norm"), (".mlp.0", ".fc1"),
                     (".mlp.2", ".fc2"), (".ln_post", ".layer_norm")]
        return names.reduce(path) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
    }

    /// The network's parameters under the release's tensor names, the encoder's convolutions in PyTorch's layout: the
    /// inverse of ``loadWeights(into:fromDirectory:precision:)``. A float32 array takes the type the network was loaded at.
    static func releaseArrays(of net: NFKMLXVoxtralNet) -> [String: MLXArray] {
        let type = net.languageModel.model.embedTokens.weight.dtype
        var arrays = [String: MLXArray]()
        for (path, value) in net.parameters().flattened() {
            let shaped = value.ndim == 3 && path.hasSuffix(".weight") ? value.transposed(0, 2, 1) : value
            arrays[releaseName(path)] = shaped.dtype == .float32 ? shaped.asType(type) : shaped
        }
        return arrays
    }
}

extension NFKMLXVoxtralNet {

    /// The clip's embeddings from an encoder and a projector that do not train, computed in the encoder's type.
    func frozenAudioEmbeddings(_ features: MLXArray) -> MLXArray {
        audioEmbeddings(features.asType(audioTower.conv1.weight.dtype))
    }

    /// ``audioEmbeddings(_:)`` in a training step, each encoder layer's dropout under its own seed and its activations
    /// recomputed in the backward pass where asked.
    func trainingAudioEmbeddings(_ features: MLXArray, dropoutSeed: UInt64, recomputesBlocks: Bool) -> MLXArray {
        let seed = NFKMLXSmolVLMNet.dropoutSeed(dropoutSeed, .max)
        var states = audioTower.positioned(features)
        for (index, block) in audioTower.blocks.enumerated() {
            states = NFKMLXSmolVLMNet.run(block, on: states, dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index)),
                                          recomputes: recomputesBlocks) { block($0, audio: nil, mask: nil) }
        }
        return projector(audioTower.lnPost(states).reshaped([-1, config.projectorInputSize]))
    }
}

/// The settings of an Objective-C Voxtral fine-tune (``NFKMLXVoxtralFineTuning``). The defaults are the recipe's.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXVoxtralFineTuneOptions)
public final class NFKMLXVoxtralFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// The adapters' rank, their alpha, and the dropout on their input.
    @objc public var rank = 8
    @objc public var alpha: Float = 32
    @objc public var dropout: Float = 0
    /// Adapts the audio encoder beside the decoder, as a run of the recipe does.
    @objc public var adaptsEncoder = true
    /// Writes a release directory with the adapters merged into its weights, in place of an adapter directory.
    @objc public var mergesAdapters = false
    /// The repository an adapter directory states as its base, such as `mistralai/Voxtral-Mini-3B-2507`.
    @objc public var baseModel: String?
    /// The code of the language the clips are spoken in; nil is `en`. Inference states it under `NFKInputPrompt`.
    @objc public var language: String?
    /// AdamW's rate and decoupled weight decay.
    @objc public var learningRate = NFKMLXVoxtral.referenceLearningRate
    @objc public var weightDecay = NFKMLXVoxtral.referenceWeightDecay
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm = NFKMLXVoxtral.referenceGradientNorm
    /// How many clips each update averages. The recipe averages ``NFKMLXVoxtral/referenceAccumulationSteps``.
    @objc public var accumulationSteps = 1
    /// Seeds the adapters' initialization and the dropout.
    @objc public var seed: UInt64 = 0
    /// Recomputes each layer in the backward pass, which holds one layer's activations at a time.
    @objc public var recomputesBlocksInBackward = true
    /// Holds the release in its own bfloat16 and computes the passes in it, as the recipe does. The adapters keep a
    /// float32 copy.
    @objc public var trainsInHalfPrecision = false

    var trainable: NFKMLXVoxtralTrainable {
        adaptsEncoder ? .lora(rank: rank, alpha: alpha, dropout: dropout) : .decoderLoRA(rank: rank, alpha: alpha, dropout: dropout)
    }
}

/// Voxtral's fine-tune from Objective-C: clips and transcripts in, an adapter directory or a release directory out.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXVoxtralFineTuning)
public final class NFKMLXVoxtralFineTuning: NSObject {

    /// Fine-tunes a release on one transcript per clip and writes the result to `outputDirectoryURL`, returning each
    /// step's loss.
    ///
    /// @discussion The result is `adapter_model.safetensors` and its `adapter_config.json`, which
    /// `+[NFKMLXModelRegistry backendNamed:weightsURL:options:error:]` loads beside the release under
    /// `NFKModelLoadOptionAdapters`. With ``NFKMLXVoxtralFineTuneOptions/mergesAdapters`` it is a release directory,
    /// which `+[NFKMLXVoxtral voxtralBackendWithDirectoryURL:error:]` loads.
    ///
    /// The run reads the clips in order and starts over after the last one; shuffle them beforehand. It holds every
    /// clip's features, 1.5 MB each. Blocking and minutes long; call it off the main and render threads. Introduced
    /// in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - audio: each example's clip of up to 30 seconds, an `NFKAudioAsset` with a WAV file or WAV data.
    ///   - transcripts: the text each clip teaches.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneWithDirectoryURL:audio:transcripts:options:outputDirectoryURL:error:)
    public static func fineTune(directoryURL: URL, audio: [Any], transcripts: [String],
                                options: NFKMLXVoxtralFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !audio.isEmpty, audio.count == transcripts.count else {
            throw NFKMLXError.trainingDataMismatch(
                "a fine-tune reads one transcript per clip: \(audio.count) clips, \(transcripts.count) transcripts")
        }
        try NFKMLXSmolVLM.requireWritable(outputDirectoryURL, release: directoryURL)
        let net = try NFKMLXVoxtral.network(directoryURL: directoryURL,
                                            precision: options.trainsInHalfPrecision ? .checkpoint : .float32)
        let reader = try NFKMLXVoxtralExampleReader(net: net, directoryURL: directoryURL)
        let examples = try zip(audio, transcripts).enumerated().map { index, pair in
            let clip = try NFKMLXAudioInput.clip(of: pair.0, key: "audio[\(index)]")
            let example = try reader.example(samples: clip.mono, sampleRate: clip.sampleRate, transcript: pair.1, language: options.language)
            eval(example.features)
            return example
        }
        let losses = try NFKMLXVoxtral.fineTune(
            net, examples: { examples[$0 % examples.count] }, trainable: options.trainable,
            learningRate: options.learningRate, weightDecay: options.weightDecay, steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward,
            accumulationSteps: options.accumulationSteps, precision: options.trainsInHalfPrecision ? .bfloat16 : .float32)
        if options.mergesAdapters {
            try NFKMLXLoRA.merge(into: net)
            try NFKMLXVoxtral.save(net, toDirectoryURL: outputDirectoryURL, release: directoryURL)
        } else {
            try NFKMLXVoxtral.saveAdapters(of: net, toDirectoryURL: outputDirectoryURL, baseModel: options.baseModel)
        }
        return losses.map { NSNumber(value: $0) }
    }
}
