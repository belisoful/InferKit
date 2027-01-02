//
//  NFKMLXGraniteSpeechTraining.swift
//  InferKitMLX
//
//  Fine-tunes a Granite Speech release on clips and transcripts, by the notebook its authors publish
//  (ibm-granite/granite-speech-models, `notebooks/fine_tuning_granite_speech.ipynb`): the projector and the
//  release's own audio adapter at 19d8590, or the projector alone at 4afa725, scored on the transcript by
//  transformers' own loss.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// What a Granite Speech fine-tune trains. The encoder and the decoder's own weights stay frozen in both.
/// Introduced in InferKit 0.4.0.
public enum NFKMLXGraniteSpeechTrainable: Sendable, Equatable {

    /// The projector and the audio adapter the release ships on the decoder's query and value projections: the
    /// notebook at 19d8590, written for `granite-speech-3.3-2b`.
    case projectorAndAdapter

    /// The projector alone: the notebook at 4afa725, written for `granite-speech-5.0-2b`, which ships no adapter.
    case projector
}

/// One clip and its transcript, as a Granite Speech fine-tune reads them. ``NFKMLXGraniteSpeechExampleReader``
/// builds one with a release's tokenizer. Introduced in InferKit 0.4.0.
public struct NFKMLXGraniteSpeechTrainingExample {
    /// The clip's stacked log-mel features `[frames, inputDim]`, from ``NFKMLXGraniteSpeechFeatures``.
    public var features: MLXArray
    /// The prompt's and the transcript's ids, holding the audio token once for each of the clip's positions.
    public var inputIds: [Int]
    /// The ids to score, ``NFKMLXCausalLanguageObjective/ignoredLabel`` where a position is not scored.
    public var labels: [Int32]

    public init(features: MLXArray, inputIds: [Int], labels: [Int32]) {
        self.features = features
        self.inputIds = inputIds
        self.labels = labels
    }
}

/// Builds training examples with a Granite Speech release's tokenizer and the prompt its backend writes.
///
/// @discussion The notebook asks with its own instruction and puts the clip after it. The backend puts the clip
/// first, as the release's card does, and a fine-tuned model answers best the prompt it trained on, so an
/// example takes the backend's.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXGraniteSpeechExampleReader {
    private let tokenizer: NFKTokenizer
    private let extractor = NFKMLXGraniteSpeechFeatures()
    private let audioToken: Int
    private let windowSize: Int
    private let queryCount: Int

    /// A reader for `net`, from ``NFKMLXGraniteSpeech/network(directoryURL:precision:)``, with the tokenizer of
    /// the release at `directoryURL`.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a release without a readable tokenizer.
    public init(net: NFKMLXGraniteSpeechNet, directoryURL: URL) throws {
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: directoryURL) else {
            throw NFKMLXError.unsupportedConfiguration("the Granite Speech release has no readable tokenizer")
        }
        self.init(net: net, tokenizer: tokenizer)
    }

    init(net: NFKMLXGraniteSpeechNet, tokenizer: NFKTokenizer) {
        self.tokenizer = tokenizer
        audioToken = net.audioTokenId
        windowSize = net.projectorConfiguration.windowSize
        queryCount = net.projectorConfiguration.queryCount
    }

    /// An example that teaches the model to answer `transcript` for a mono clip. The transcript is scored
    /// through the end token; the prompt is not.
    ///
    /// @discussion Write transcripts the way the model is to write them. The notebook lowercases its set's and
    /// replaces the set's punctuation tags.
    ///
    /// - Parameters:
    ///   - samples: the clip, resampled from `sampleRate` to 16 kHz.
    ///   - sampleRate: the rate `samples` was recorded at, in hertz.
    ///   - transcript: the text to teach.
    ///   - instruction: the request beside the clip; nil is the backend's default. Inference asks with it under
    ///     `NFKInputPrompt`.
    ///   - date: the date the system turn states, which the backend takes from the clock.
    ///
    /// - Throws: `NFKMLXError.trainingDataMismatch` for a clip shorter than one feature, 10 ms.
    public func example(samples: [Float], sampleRate: Int, transcript: String, instruction: String? = nil,
                        date: Date = Date()) throws -> NFKMLXGraniteSpeechTrainingExample {
        let matched = NFKMLXAudioRate.matched(samples, from: sampleRate, to: extractor.sampleRate)
        guard matched.count >= extractor.hop else {
            throw NFKMLXError.trainingDataMismatch("the clip holds \(samples.count) samples, too few for one feature")
        }
        let features = extractor(matched)
        let (ids, labels) = text(audioCount: audioCount(frames: features.dim(0)), transcript: transcript,
                                 instruction: instruction, date: date)
        return NFKMLXGraniteSpeechTrainingExample(features: features, inputIds: ids, labels: labels)
    }

    /// The positions a clip of `frames` features fills: the projector's queries for each window it touches.
    func audioCount(frames: Int) -> Int { (frames + windowSize - 1) / windowSize * queryCount }

    /// The notebook's `GraniteCollator`: the prompt, the transcript encoded on its own, and the end token, the
    /// prompt's labels ignored.
    func text(audioCount: Int, transcript: String, instruction: String?, date: Date) -> (ids: [Int], labels: [Int32]) {
        func encode(_ text: String) -> [Int] { tokenizer.encode(text).map(\.intValue) }
        let end = tokenizer.eosTokenId
        let prompt = NFKMLXGraniteSpeechBackend.promptTokens(
            system: NFKMLXGraniteSpeechBackend.systemPrompt(on: date),
            instruction: instruction ?? NFKMLXGraniteSpeechBackend.defaultInstruction,
            audioCount: audioCount, audioToken: audioToken, startOfRole: encode("<|start_of_role|>")[0],
            endOfRole: encode("<|end_of_role|>")[0], endOfText: end, encode: encode)
        let target = encode(transcript) + [end]
        let ignored = [Int32](repeating: NFKMLXCausalLanguageObjective.ignoredLabel, count: prompt.count)
        return (prompt + target, ignored + target.map(Int32.init))
    }
}

extension NFKMLXGraniteSpeech {

    /// AdamW's rate and the share of the updates it warms up over, as the notebook sets them; its decoupled
    /// decay and the gradient norm's bound, transformers' `Trainer` defaults, which the notebook leaves.
    /// Introduced in InferKit 0.4.0.
    @objc public static let referenceLearningRate: Float = 3e-5
    @objc public static let referenceWarmupRatio: Double = 0.2
    @objc public static let referenceWeightDecay: Float = 0
    @objc public static let referenceGradientNorm: Float = 1
    /// The clips an update averages in the notebook, batches of 16 accumulated twice. Introduced in
    /// InferKit 0.4.0.
    @objc public static let referenceAccumulationSteps = 32

    // MARK: - Training

    /// Trains a Granite Speech network on clips and transcripts, returning each step's loss.
    ///
    /// @discussion The encoder never trains, so each step runs it once, outside the pass the gradient takes. The
    /// rate warms up over ``referenceWarmupRatio`` of the updates and falls linearly to zero.
    ///
    /// Dropout runs at the release's rates in the encoder and the projector, as the `Trainer`'s training mode
    /// runs it. The encoder's batch normalizations keep the release's statistics. The `Trainer` normalizes with
    /// each batch's own there and moves the stored ones, although nothing else in the encoder trains; one clip a
    /// step gives no batch to normalize over.
    ///
    /// The notebook trains in bfloat16 and holds the projector it trains in bfloat16. A network from
    /// ``network(directoryURL:precision:)`` at `.checkpoint`, trained with `precision: .bfloat16`, holds the
    /// frozen weights the same way and keeps what trains in float32.
    ///
    /// ``save(_:toDirectoryURL:release:)`` writes the result for ``backend(directoryURL:precision:)``.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(directoryURL:precision:)``. It trains in place.
    ///   - examples: supplies one example for each index, from ``NFKMLXGraniteSpeechExampleReader``.
    ///   - trainable: what the run trains.
    ///   - objective: the loss over the logits and the example's labels.
    ///   - learningRate: AdamW's rate. Read when `optimizer` is nil.
    ///   - weightDecay: AdamW's decoupled decay. Biases and norms take none, as the `Trainer` exempts them.
    ///   - optimizer: replaces AdamW; its rate then stays constant unless `learningRateSchedule` is set.
    ///   - steps: how many updates.
    ///   - seed: seeds the dropout.
    ///   - clipGradientNorm: the global gradient norm's bound; nil clips nothing.
    ///   - recomputesBlocksInBackward: recomputes each decoder layer in the backward pass, which holds one
    ///     layer's activations at a time. The notebook holds them all.
    ///   - accumulationSteps: how many examples each update averages; see ``referenceAccumulationSteps``.
    ///   - precision: the precision the passes compute in.
    ///   - learningRateSchedule: replaces the schedule over the run.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// - Throws: `NFKMLXError.trainingDataMismatch` when the run is to train an adapter and the network holds
    ///   none, which ``loadWeights(into:fromDirectory:precision:mergeAudioAdapter:)`` leaves folded into its base.
    ///
    /// Minutes long; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXGraniteSpeechNet,
        examples: (Int) -> NFKMLXGraniteSpeechTrainingExample,
        trainable: NFKMLXGraniteSpeechTrainable = .projectorAndAdapter,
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
        var example = NFKMLXGraniteSpeechTrainingExample(features: MLXArray(0), inputIds: [], labels: [])
        return try NFKMLXBlockedAttention.training {
            try NFKMLXFineTune.run(
                net,
                freezing: { try freeze(net, trainable: trainable) },
                optimizer: optimizer,
                reference: {
                    NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: weightDecay,
                                                    exempting: isExemptFromDecay)
                },
                referenceSchedule: { .linearWithWarmup(steps: steps, warmupSteps: warmupSteps(of: steps)) },
                steps: steps,
                arrays: { index in
                    dropoutSeed = NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index))
                    example = examples(index)
                    return [MLXArray(example.labels), net.encoderStates(of: example, dropoutSeed: dropoutSeed)]
                },
                loss: { net, arrays in
                    objective.loss(logits: net.trainingLogits(of: example, encoderStates: arrays[1],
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

    /// Opens what a run trains and freezes the rest. What trains is held in float32, whatever the network's type,
    /// since an update at the notebook's rate rounds away against a bfloat16 weight.
    static func freeze(_ net: NFKMLXGraniteSpeechNet, trainable: NFKMLXGraniteSpeechTrainable) throws {
        net.freeze()
        net.projector.unfreeze()
        if trainable == .projectorAndAdapter {
            guard holdsAdapter(net) else {
                throw NFKMLXError.trainingDataMismatch(
                    "the network holds no audio adapter to train: load it with network(directoryURL:precision:), "
                    + "or train the projector alone")
            }
            net.languageModel.unfreeze(keys: ["lora_a", "lora_b"])
        }
        let narrow = net.trainableParameters().flattened().filter { $0.1.dtype.isFloatingPoint && $0.1.dtype != .float32 }
        net.update(parameters: ModuleParameters.unflattened(narrow.map { ($0.0, $0.1.asType(.float32)) }))
    }

    /// The parameters transformers' `Trainer` decays none of: biases and normalization layers.
    static func isExemptFromDecay(_ path: String) -> Bool {
        path.hasSuffix("bias") || path.lowercased().contains("norm")
    }

    static func holdsAdapter(_ net: NFKMLXGraniteSpeechNet) -> Bool {
        net.languageModel.leafModules().flattened().contains { $0.1 is NFKMLXLoRAAdapter }
    }

    // MARK: - Loading and saving

    /// The network of a downloaded release with its audio adapter held beside the decoder's weights, where a
    /// fine-tune trains it, and not folded into them. `precision` `.checkpoint` keeps the weights in the
    /// release's bfloat16. Introduced in InferKit 0.4.0.
    ///
    /// - Throws: `NFKMLXError.loRANotApplicable` for an adapter that does not fit the decoder.
    public static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .float32) throws -> NFKMLXGraniteSpeechNet {
        let net = try net(fromDirectory: directoryURL)
        try loadWeights(into: net, fromDirectory: directoryURL, precision: precision, mergeAudioAdapter: false)
        let adapter = directoryURL.appendingPathComponent(NFKMLXAdapterExport.weightsName)
        if FileManager.default.fileExists(atPath: adapter.path) {
            try holdAdapter(adapter, in: net)
        }
        return net
    }

    private static func holdAdapter(_ url: URL, in net: NFKMLXGraniteSpeechNet) throws {
        let configuration = try NFKMLXDecoderAdapters.configuration(beside: url)
        guard let alpha = (configuration["lora_alpha"] as? NSNumber)?.floatValue else {
            throw NFKMLXError.loRANotApplicable("the adapter_config.json beside \(url.lastPathComponent) states no lora_alpha")
        }
        let stored = try NFKMLXWeights.materializedCheckpoint(url: url).arrays
        let layers = Dictionary(uniqueKeysWithValues: net.leafModules().flattened())
        let (downName, upName) = (".lora_A.weight", ".lora_B.weight")
        var held = [(String, Module)]()
        for (key, down) in stored where key.hasSuffix(downName) {
            let path = String(key.dropLast(downName.count))
            guard let base = layers[path] as? Linear, let up = stored[path + upName], down.ndim == 2, up.ndim == 2,
                  [up.dim(0), down.dim(1)] == base.weight.shape, up.dim(1) == down.dim(0) else {
                throw NFKMLXError.loRANotApplicable("\(url.lastPathComponent) adapts \(path), which does not fit this decoder")
            }
            held.append((path, NFKMLXLoRALinear(base: base, down: down.asType(.float32), up: up.asType(.float32), alpha: alpha)))
        }
        guard !held.isEmpty, held.count * 2 == stored.count else {
            throw NFKMLXError.loRANotApplicable("\(url.lastPathComponent) holds tensors that are not pairs of LoRA halves")
        }
        try NFKMLXModuleReplacement.place(held, in: net)
        net.train(false)
    }

    /// Writes a trained network as a release directory: the weights under the release's own tensor names, the
    /// audio adapter in its own two files, and the configuration and tokenizer files of `release`, the directory
    /// the network came from. ``backend(directoryURL:precision:)`` reads it as it reads the release, and so does
    /// transformers.
    ///
    /// @discussion The weights are written in the type the decoder was loaded at, the projector's included, and
    /// the adapter in float32, as the release stores both.
    ///
    /// A network whose adapter `NFKMLXLoRA.merge(into:)` folded in is written without one, and its `config.json`
    /// says so (`has_lora_adapter`).
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a directory that is `release`, that holds a sharded
    ///   checkpoint's index, or that holds an adapter file when the network holds no adapter, since a reader
    ///   would fold that file in.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func save(_ net: NFKMLXGraniteSpeechNet, toDirectoryURL directory: URL, release: URL) throws {
        try NFKMLXSmolVLM.requireWritable(directory, release: release)
        let adapted = holdsAdapter(net)
        let adapter = directory.appendingPathComponent(NFKMLXAdapterExport.weightsName)
        guard adapted || !FileManager.default.fileExists(atPath: adapter.path) else {
            throw NFKMLXError.checkpointNotWritable(
                "\(directory.lastPathComponent) holds an adapter that is not this network's; name another directory")
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try NFKMLXReleaseCopy.write(releaseArrays(of: net), to: directory.appendingPathComponent("model.safetensors"))
        try NFKMLXReleaseCopy.describe(directory, as: release, omitting: [NFKMLXAdapterExport.configurationName, "config.json"])
        try writeConfiguration(of: release, holdingAdapter: adapted, to: directory)
        if adapted {
            try NFKMLXAdapterExport.write(adaptersOf: net, to: directory, baseModel: nil, prefix: "") { $0 }
        }
    }

    private static func writeConfiguration(of release: URL, holdingAdapter: Bool, to directory: URL) throws {
        let data = try Data(contentsOf: release.appendingPathComponent("config.json"))
        guard var json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.checkpointNotWritable("the config.json of \(release.lastPathComponent) is not an object")
        }
        json["has_lora_adapter"] = holdingAdapter
        try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appendingPathComponent("config.json"), options: .atomic)
    }

    /// The network's own weights under the release's tensor names, without an adapter's, its one-dimensional
    /// convolutions in PyTorch's layout: the inverse of
    /// ``loadWeights(into:fromDirectory:precision:mergeAudioAdapter:)``.
    static func releaseArrays(of net: NFKMLXGraniteSpeechNet) -> [String: MLXArray] {
        let type = net.languageModel.model.embedTokens.weight.dtype
        var arrays = [String: MLXArray]()
        for (path, value) in net.parameters().flattened() where !path.hasSuffix(".lora_a") && !path.hasSuffix(".lora_b") {
            let isConvolution = value.ndim == 3 && path.hasSuffix(".weight")
            arrays[path] = (isConvolution ? value.transposed(0, 2, 1) : value).asType(type)
        }
        return arrays
    }
}

extension NFKMLXGraniteSpeechNet {

    /// What the frozen encoder makes of an example's clip, `[1, frames, hidden]`, its dropout under a seed of
    /// its own while the network trains.
    func encoderStates(of example: NFKMLXGraniteSpeechTrainingExample, dropoutSeed: UInt64) -> MLXArray {
        let features = example.features.expandedDimensions(axis: 0).asType(encoder.inputLinear.weight.dtype)
        return withRandomState(MLXRandom.RandomState(seed: dropoutSeed)) { encoder(features) }
    }

    /// The logits `[1, T, vocabulary]` a training step scores, from ``encoderStates(of:dropoutSeed:)``.
    func trainingLogits(of example: NFKMLXGraniteSpeechTrainingExample, encoderStates: MLXArray, dropoutSeed: UInt64,
                        recomputesBlocks: Bool) -> MLXArray {
        let audio = withRandomState(MLXRandom.RandomState(seed: NFKMLXSmolVLMNet.dropoutSeed(dropoutSeed, 0))) {
            projector(encoderStates)
        }
        return languageModel.trainingLogits(ids: example.inputIds, audio: audio, audioToken: audioTokenId,
                                            dropoutSeed: dropoutSeed, recomputesBlocks: recomputesBlocks)
    }
}

extension NFKMLXGraniteTextNet {

    /// The logits `[1, T, vocabulary]` a speech model's training step scores: the prompt and the transcript with
    /// `audio`'s rows at the audio tokens, each layer's dropout under its own seed and its activations recomputed in
    /// the backward pass where asked.
    func trainingLogits(ids: [Int], audio: MLXArray, audioToken: Int, dropoutSeed: UInt64, recomputesBlocks: Bool) -> MLXArray {
        var hidden = trainingEmbeddings(ids: ids, audio: audio, audioToken: audioToken) * config.embeddingMultiplier
        for (index, layer) in model.layers.enumerated() {
            hidden = NFKMLXSmolVLMNet.run(layer, on: hidden, dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(dropoutSeed, UInt64(index + 1)),
                                          recomputes: recomputesBlocks) { layer($0) }
        }
        return logits(fromHidden: model.norm(hidden))
    }

    /// `NFKMLXGraniteSpeechNet.fusedEmbeddings` as one gather, which keeps the gradient's graph from growing with
    /// the prompt.
    private func trainingEmbeddings(ids: [Int], audio: MLXArray, audioToken: Int) -> MLXArray {
        let text = tokenEmbeddings(MLXArray(ids.map { Int32($0 == audioToken ? 0 : $0) }))
        let rows = audio.reshaped([-1, text.dim(1)])
        var next = ids.count
        let order = ids.enumerated().map { position, id -> Int32 in
            guard id == audioToken else { return Int32(position) }
            defer { next += 1 }
            return Int32(next)
        }
        precondition(next - ids.count == rows.dim(0),
                     "the example holds \(next - ids.count) audio tokens and its clip fills \(rows.dim(0)) positions")
        return concatenated([text, rows.asType(text.dtype)], axis: 0).take(MLXArray(order), axis: 0).expandedDimensions(axis: 0)
    }
}

/// The settings of an Objective-C Granite Speech fine-tune (``NFKMLXGraniteSpeechFineTuning``). The defaults are
/// the authors' notebook's. Introduced in InferKit 0.4.0.
@objc(NFKMLXGraniteSpeechFineTuneOptions)
public final class NFKMLXGraniteSpeechFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// Trains the projector alone and leaves the release's audio adapter as it is.
    @objc public var trainsProjectorAlone = false
    /// The request beside each clip; nil is the backend's default. Inference asks with it under `NFKInputPrompt`.
    @objc public var instruction: String?
    /// AdamW's rate and decoupled weight decay.
    @objc public var learningRate = NFKMLXGraniteSpeech.referenceLearningRate
    @objc public var weightDecay = NFKMLXGraniteSpeech.referenceWeightDecay
    /// The share of the updates the rate rises over before it falls to zero at ``steps``.
    @objc public var warmupRatio = NFKMLXGraniteSpeech.referenceWarmupRatio
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm = NFKMLXGraniteSpeech.referenceGradientNorm
    /// How many clips each update averages. The notebook averages
    /// ``NFKMLXGraniteSpeech/referenceAccumulationSteps``.
    @objc public var accumulationSteps = 1
    /// Seeds the dropout.
    @objc public var seed: UInt64 = 0
    /// Recomputes each decoder layer in the backward pass, which holds one layer's activations at a time.
    @objc public var recomputesBlocksInBackward = true
    /// Holds the release in its own bfloat16 and computes the passes in it, as the notebook does, in half the
    /// memory. What trains keeps a float32 copy.
    @objc public var trainsInHalfPrecision = false
}

/// Granite Speech's fine-tune from Objective-C: clips and transcripts in, a release directory out.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXGraniteSpeechFineTuning)
public final class NFKMLXGraniteSpeechFineTuning: NSObject {

    /// Fine-tunes a release on one transcript per clip and writes the result to `outputDirectoryURL`, returning
    /// each step's loss. `+[NFKMLXGraniteSpeech graniteSpeechBackendWithDirectoryURL:error:]` loads the result.
    ///
    /// @discussion The run reads the clips in order and starts over after the last one; shuffle them beforehand.
    /// Blocking and minutes long; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - audio: each example's clip, an `NFKAudioAsset` with a file or WAV data.
    ///   - transcripts: the text each clip teaches.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneWithDirectoryURL:audio:transcripts:options:outputDirectoryURL:error:)
    public static func fineTune(directoryURL: URL, audio: [Any], transcripts: [String],
                                options: NFKMLXGraniteSpeechFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !audio.isEmpty, audio.count == transcripts.count else {
            throw NFKMLXError.trainingDataMismatch(
                "a fine-tune reads one transcript per clip: \(audio.count) clips, \(transcripts.count) transcripts")
        }
        try NFKMLXSmolVLM.requireWritable(outputDirectoryURL, release: directoryURL)
        let net = try NFKMLXGraniteSpeech.network(directoryURL: directoryURL,
                                                  precision: options.trainsInHalfPrecision ? .checkpoint : .float32)
        let reader = try NFKMLXGraniteSpeechExampleReader(net: net, directoryURL: directoryURL)
        let examples = try zip(audio, transcripts).enumerated().map { index, pair in
            let clip = try NFKMLXAudioInput.clip(of: pair.0, key: "audio[\(index)]")
            let example = try reader.example(samples: clip.mono, sampleRate: clip.sampleRate, transcript: pair.1,
                                             instruction: options.instruction)
            eval(example.features)
            return example
        }
        let losses = try NFKMLXGraniteSpeech.fineTune(
            net, examples: { examples[$0 % examples.count] },
            trainable: options.trainsProjectorAlone ? .projector : .projectorAndAdapter,
            learningRate: options.learningRate, weightDecay: options.weightDecay, steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward,
            accumulationSteps: options.accumulationSteps, precision: options.trainsInHalfPrecision ? .bfloat16 : .float32,
            learningRateSchedule: .linearWithWarmup(
                steps: options.steps,
                warmupSteps: NFKMLXGraniteSpeech.warmupSteps(of: options.steps, ratio: options.warmupRatio)))
        try NFKMLXGraniteSpeech.save(net, toDirectoryURL: outputDirectoryURL, release: directoryURL)
        return losses.map { NSNumber(value: $0) }
    }
}
