//
//  NFKMLXCanaryTraining.swift
//  InferKitMLX
//
//  Fine-tunes Canary-1B-v2 on clips and their transcripts or translations. The objective, the token sequence, the
//  masks on the spectrogram, and the dropout are NeMo's `EncDecMultiTaskModel.training_step` under the release's own
//  `model_config.yaml`. NVIDIA trains every weight; a run here trains LoRA adapters, whose rank and rate are this
//  package's choice.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// What a Canary fine-tune trains: adapters, everything else frozen. Introduced in InferKit 0.4.0.
public enum NFKMLXCanaryTrainable: Sendable, Equatable {

    /// Adapters on the query, key, value, and output projections of the decoder's self-attention and
    /// cross-attention. The encoder runs once a step outside the pass the gradient takes, in evaluation mode, where
    /// NeMo's `encoder.freeze()` puts it.
    case decoderLoRA(rank: Int = 8, alpha: Float = 16, dropout: Float = 0)

    /// The decoder's adapters and the same four projections of the encoder's attention, for recordings that sound
    /// unlike the ones the release was trained on. The encoder's batch normalization keeps the release's statistics.
    case lora(rank: Int = 8, alpha: Float = 16, dropout: Float = 0)

    static let decoderNames: Set<String> = ["q_proj", "k_proj", "v_proj", "o_proj"]
    static let encoderNames: Set<String> = ["linear_q", "linear_k", "linear_v", "linear_out"]

    var reachesEncoder: Bool {
        if case .lora = self { return true }
        return false
    }

    /// Whether the run adapts the layer at `path`.
    func adapts(_ path: String) -> Bool {
        guard let name = path.split(separator: ".").last.map(String.init) else { return false }
        return path.hasPrefix("decoder.") ? Self.decoderNames.contains(name)
            : reachesEncoder && path.hasPrefix("encoder.") && Self.encoderNames.contains(name)
    }
}

/// NeMo's `SmoothedCrossEntropyLoss` as Canary trains with it: the negative log-likelihood of each token given the
/// ones before it, summed over the scored positions and divided by their count. Introduced in InferKit 0.4.0.
public struct NFKMLXCanaryObjective: Sendable {

    /// The share of the target spread over the vocabulary. The release trains without any.
    public var labelSmoothing: Float
    /// Scores the prompt's tokens beside the text's, as the release's configuration does. False is NeMo's
    /// `use_loss_mask_for_prompt`, which scores the text and the end token alone.
    public var scoresPrompt: Bool

    public init(labelSmoothing: Float = 0, scoresPrompt: Bool = true) {
        self.labelSmoothing = labelSmoothing
        self.scoresPrompt = scoresPrompt
    }

    /// The loss of the logits `[1, T − 1, vocabulary]` a decoder gives for the first `T − 1` of `tokens` `[T]`, whose
    /// first `promptLength` are the prompt.
    public func loss(logits: MLXArray, tokens: MLXArray, promptLength: Int) -> MLXArray {
        let scores = logits[0].asType(.float32)
        let logProbabilities = scores - logSumExp(scores, axis: -1, keepDims: true)
        let targets = tokens[1...].reshaped([-1, 1]).asType(.int32)
        var likelihood = takeAlong(logProbabilities, targets, axis: 1)[0..., 0]
        if labelSmoothing > 0 {
            let vocabulary = Float(scores.dim(-1))
            let smoothing = vocabulary * labelSmoothing / (vocabulary - 1)
            likelihood = (1 - smoothing) * likelihood + smoothing * logProbabilities.mean(axis: -1)
        }
        // A target sits one position after the token that predicts it, so the prompt covers one target fewer.
        let first = scoresPrompt ? 0 : max(promptLength - 1, 0)
        let scored = likelihood[first...]
        return -scored.sum() / (Float(scored.dim(0)) + 1e-6)
    }
}

/// One clip and the tokens that answer it, as a Canary fine-tune reads them. ``NFKMLXCanaryExampleReader`` builds one
/// with a release's tokenizer. Introduced in InferKit 0.4.0.
public struct NFKMLXCanaryTrainingExample {
    /// The clip's normalized log-mel features `[1, frames, mels]`.
    public var features: MLXArray
    /// The prompt's ids, the text's, and the end token's.
    public var tokens: [Int]
    /// How many of the ids are the prompt's.
    public var promptLength: Int

    public init(features: MLXArray, tokens: [Int], promptLength: Int) {
        self.features = features
        self.tokens = tokens
        self.promptLength = promptLength
    }
}

/// Builds training examples with a Canary release's tokenizer, front end, and task prompt.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXCanaryExampleReader {
    private let net: NFKMLXCanaryNet
    private let prompts: NFKMLXCanaryTokenizer
    private let text: NFKMLXNemotronASRTokenizer

    /// A reader for `net`, from ``NFKMLXCanary/network(directoryURL:configuration:)``, with the `tokenizer.json` of the
    /// release at `directoryURL`.
    public init(net: NFKMLXCanaryNet, directoryURL: URL) throws {
        let url = directoryURL.appendingPathComponent("tokenizer.json")
        self.net = net
        prompts = try NFKMLXCanaryTokenizer(tokenizerURL: url)
        text = try NFKMLXNemotronASRTokenizer(tokenizerURL: url)
    }

    /// An example that teaches the model to answer `text` for a mono clip under 40 seconds.
    ///
    /// - Parameters:
    ///   - samples: the clip, resampled from `sampleRate` to 16 kHz.
    ///   - sampleRate: the rate `samples` was recorded at, in hertz.
    ///   - text: the transcript, or the translation where `target` is another language, written the way the model is
    ///     to write it. Every space is a token, as NeMo reads them, so trim the text.
    ///   - source: the code of the language spoken, one of ``NFKMLXCanary/supportedLanguages``; nil is `en`.
    ///   - target: the code of the language written; nil is the source.
    ///   - punctuation: whether the prompt asks for punctuation and capitals, as the backend's does.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for languages the backend refuses, and
    ///   `NFKMLXError.trainingDataMismatch` for an empty clip, one the backend would cut into chunks, or a text longer
    ///   than the decoder's positions.
    public func example(samples: [Float], sampleRate: Int, text: String, source: String? = nil, target: String? = nil,
                        punctuation: Bool = true) throws -> NFKMLXCanaryTrainingExample {
        let configuration = net.configuration
        let languages = try NFKMLXCanaryBackend.languages(source: source, target: target)
        let matched = NFKMLXAudioRate.matched(samples, from: sampleRate, to: configuration.sampleRate)
        guard matched.count > configuration.sampleRate / 100 else {
            throw NFKMLXError.trainingDataMismatch("the clip holds no audio frame")
        }
        guard matched.count < NFKMLXCanaryChunking.maximumChunkSeconds * configuration.sampleRate else {
            throw NFKMLXError.trainingDataMismatch(
                "the clip lasts \(matched.count / configuration.sampleRate) seconds and the model reads under "
                + "\(NFKMLXCanaryChunking.maximumChunkSeconds) at once; cut it with its transcript")
        }
        let tokens = self.tokens(text: text, source: languages.source, target: languages.target, punctuation: punctuation)
        guard tokens.ids.count <= configuration.maxDecoderPositions else {
            throw NFKMLXError.trainingDataMismatch(
                "the text and its prompt are \(tokens.ids.count) tokens and the decoder holds \(configuration.maxDecoderPositions)")
        }
        return NFKMLXCanaryTrainingExample(features: net.frontEnd.features(matched), tokens: tokens.ids,
                                           promptLength: tokens.promptLength)
    }

    /// NeMo's `canary2` sequence: the prompt, the text encoded on its own, and the end token.
    func tokens(text: String, source: String, target: String, punctuation: Bool) -> (ids: [Int], promptLength: Int) {
        let prompt = prompts.transcriptionPrompt(source: source, target: target, punctuation: punctuation)
        return (prompt + self.text.encode(text) + [net.configuration.eos], prompt.count)
    }
}

extension NFKMLXCanary {

    /// The release's optimizer, `model_config.yaml`'s `optim`: AdamW at 5e-5 with betas (0.9, 0.98) and a decoupled
    /// decay of 0.001, which NVIDIA sets for training every weight. Introduced in InferKit 0.4.0.
    @objc public static let referenceLearningRate: Float = 5e-5
    @objc public static let referenceWeightDecay: Float = 1e-3
    /// The dropout the release's configuration sets throughout the encoder and the decoder. Introduced in InferKit 0.4.0.
    @objc public static let referenceDropout: Float = 0.1
    /// The adapters' rate: ``fineTune(_:examples:trainable:objective:augmentation:networkDropout:learningRate:weightDecay:optimizer:steps:seed:clipGradientNorm:recomputesBlocksInBackward:accumulationSteps:precision:learningRateSchedule:checkpoint:observer:)``'s
    /// default, this package's choice. Introduced in InferKit 0.4.0.
    @objc public static let adapterLearningRate: Float = 1e-4

    /// The release's schedule over a run of `steps`: ``NFKMLXLearningRateSchedule/nemoInverseSquareRoot(steps:warmupSteps:minimumRate:peakRate:)``
    /// with no warmup and a floor of 1e-6. Introduced in InferKit 0.4.0.
    public static func referenceSchedule(steps: Int) -> NFKMLXLearningRateSchedule {
        .nemoInverseSquareRoot(steps: steps, warmupSteps: 0, minimumRate: 1e-6, peakRate: referenceLearningRate)
    }

    /// The release's `spec_augment`: two bands of up to 27 mel bins and ten spans of up to 5% of the clip, set to zero.
    /// Introduced in InferKit 0.4.0.
    public static var referenceAugmentation: NFKMLXVADSpecAugment {
        var masks = NFKMLXVADSpecAugment()
        masks.frequencyMasks = 2
        masks.frequencyWidth = 27
        masks.timeMasks = 10
        return masks
    }

    // MARK: - Training

    /// Trains a Canary network on clips and their texts, returning each step's loss.
    ///
    /// @discussion The masks on the spectrogram, the dropout, the scored tokens, and AdamW's betas and decay are the
    /// release's. The rate is constant at ``adapterLearningRate``. ``referenceLearningRate`` and
    /// ``referenceSchedule(steps:)`` are NVIDIA's for training every weight, and their rate falls to a tenth within a
    /// hundred updates, which moves fresh adapters little. The front end adds no dither, which NeMo's adds at 1e-5.
    ///
    /// ``saveAdapters(of:toDirectoryURL:baseModel:)`` writes the adapters for `NFKModelLoadOptionAdapters`.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(directoryURL:configuration:)``. It is adapted in place.
    ///   - examples: supplies one example for each index, from ``NFKMLXCanaryExampleReader``.
    ///   - trainable: what the run trains.
    ///   - objective: the loss over the logits and the example's tokens.
    ///   - augmentation: the masks drawn on each example's features; nil trains on them unmasked.
    ///   - networkDropout: the dropout inside the decoder, and inside the encoder where it trains.
    ///   - learningRate: AdamW's rate. Read when `optimizer` is nil.
    ///   - weightDecay: AdamW's decoupled decay.
    ///   - optimizer: replaces AdamW.
    ///   - steps: how many updates.
    ///   - seed: seeds the adapters' initialization, the masks, and the dropout.
    ///   - clipGradientNorm: the global gradient norm's bound; nil, the release's setting, clips nothing.
    ///   - recomputesBlocksInBackward: recomputes each layer in the backward pass, which holds one layer's
    ///     activations at a time.
    ///   - accumulationSteps: how many examples each update averages. Each example counts once, where NeMo's batch
    ///     counts each scored token once.
    ///   - precision: the precision the passes compute in.
    ///   - learningRateSchedule: multiplies the rate at each step. Nil holds it constant.
    ///   - checkpoint: writes the network periodically.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Minutes long; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXCanaryNet,
        examples: (Int) -> NFKMLXCanaryTrainingExample,
        trainable: NFKMLXCanaryTrainable = .decoderLoRA(),
        objective: NFKMLXCanaryObjective = NFKMLXCanaryObjective(),
        augmentation: NFKMLXVADSpecAugment? = referenceAugmentation,
        networkDropout: Float = referenceDropout,
        learningRate: Float = adapterLearningRate,
        weightDecay: Float = referenceWeightDecay,
        optimizer: Optimizer? = nil,
        steps: Int,
        seed: UInt64 = 0,
        clipGradientNorm: Float? = nil,
        recomputesBlocksInBackward: Bool = true,
        accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        var stepSeed = seed, promptLength = 0
        let trainsEncoder = trainable.reachesEncoder
        return try NFKMLXFineTune.run(
            net,
            freezing: { try freeze(net, trainable: trainable, seed: seed) },
            optimizer: optimizer,
            reference: {
                NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, betas: (0.9, 0.98), weightDecay: weightDecay)
            },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { index in
                stepSeed = NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index))
                let example = examples(index)
                promptLength = example.promptLength
                let features = withRandomState(MLXRandom.RandomState(seed: stepSeed)) {
                    let masked = augmentation?(example.features) ?? example.features
                    eval(masked)
                    return masked
                }
                return [MLXArray(example.tokens.map(Int32.init)), trainsEncoder ? features : net.frozenEncoding(features)]
            },
            loss: { net, arrays in
                let encoded = trainsEncoder
                    ? net.trainingEncoding(arrays[1], dropout: networkDropout, dropoutSeed: stepSeed,
                                           recomputesBlocks: recomputesBlocksInBackward)
                    : arrays[1]
                let logits = net.trainingLogits(tokens: arrays[0], encoder: encoded, dropout: networkDropout,
                                                dropoutSeed: stepSeed, recomputesBlocks: recomputesBlocksInBackward)
                return objective.loss(logits: logits, tokens: arrays[0], promptLength: promptLength)
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
    }

    static func freeze(_ net: NFKMLXCanaryNet, trainable: NFKMLXCanaryTrainable, seed: UInt64) throws {
        let (rank, alpha, dropout): (Int, Float, Float)
        switch trainable {
        case .lora(let r, let a, let d), .decoderLoRA(let r, let a, let d):
            (rank, alpha, dropout) = (r, a, d)
        }
        let adapted = try withRandomState(MLXRandom.RandomState(seed: seed &+ 1)) {
            try NFKMLXLoRA.apply(to: net, rank: rank, alpha: alpha, dropout: dropout) { path, _ in trainable.adapts(path) }
        }
        guard adapted > 0 else {
            throw NFKMLXError.trainingDataMismatch("no attention projections were found to adapt, so nothing would train")
        }
    }

    // MARK: - Loading and saving

    /// The network of a release directory, ready to fine-tune, without the tokenizer ``NFKMLXCanaryExampleReader``
    /// reads. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, configuration: NFKMLXCanaryConfiguration = .v2) throws -> NFKMLXCanaryNet {
        let net = NFKMLXCanaryNet(configuration)
        try loadWeights(into: net, checkpoint: try releaseCheckpoint(inDirectory: directoryURL))
        return net
    }

    /// Writes the network's adapters in PEFT's layout, `adapter_model.safetensors` and `adapter_config.json`, under the
    /// names NeMo's model gives the layers.
    ///
    /// @discussion ``backend(directoryURL:adapters:configuration:)`` holds them beside the release's weights, and so
    /// does `NFKMLXModelRegistry.backend(named:weightsURL:options:)` with `NFKModelLoadOptionAdapters` naming the first
    /// file.
    ///
    /// - Parameters:
    ///   - net: the trained network, with its adapters still held.
    ///   - directory: where the two files go.
    ///   - baseModel: the repository to state as the base, such as `nvidia/canary-1b-v2`.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a network that holds no adapter.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func saveAdapters(of net: NFKMLXCanaryNet, toDirectoryURL directory: URL, baseModel: String? = nil) throws {
        try NFKMLXAdapterExport.write(adaptersOf: net, to: directory, baseModel: baseModel, storedName: releaseName)
    }

    /// A network path under NeMo's names: the inverse of ``remapReferenceKey(_:)``.
    static func releaseName(_ path: String) -> String {
        guard !path.hasPrefix("encoder.") else { return path }
        let names = [("decoder.embed_tokens", "transf_decoder._embedding.token_embedding"),
                     ("decoder.embedding_layernorm", "transf_decoder._embedding.layer_norm"),
                     ("decoder.norm", "transf_decoder._decoder.final_layer_norm"),
                     ("decoder.layers.", "transf_decoder._decoder.layers."),
                     (".input_layernorm", ".layer_norm_1"), (".post_attention_layernorm", ".layer_norm_2"),
                     (".final_layernorm", ".layer_norm_3"), (".self_attn.", ".first_sub_layer."),
                     (".encoder_attn.", ".second_sub_layer."), (".fc1", ".third_sub_layer.dense_in"),
                     (".fc2", ".third_sub_layer.dense_out"), (".q_proj", ".query_net"), (".k_proj", ".key_net"),
                     (".v_proj", ".value_net"), (".o_proj", ".out_projection"), ("proj_out", "log_softmax.mlp.layer0")]
        return names.reduce(path) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
    }

    /// The network's module path of a layer an adapter names by NeMo's module path.
    static func adapterModulePath(_ path: String) -> String? {
        remapReferenceKey(path + ".weight").map { String($0.dropLast(".weight".count)) }
    }
}

extension NFKParakeetEncoder {

    /// The encoder's pass while it trains, each layer's dropout under its own seed and its activations recomputed in
    /// the backward pass where asked. The dropout acts on the subsampled features as well, as NeMo's does.
    func trainingStates(_ features: MLXArray, dropout: Float, dropoutSeed seed: UInt64, recomputesBlocks: Bool) -> MLXArray {
        var states = withRandomState(MLXRandom.RandomState(seed: NFKMLXSmolVLMNet.dropoutSeed(seed, .max))) {
            NFKDropout.apply(preEncode(features), rate: dropout, active: dropout > 0)
        }
        let posEmb = positionEmbedding(length: states.dim(1)).asType(states.dtype)
        for (index, layer) in layers.enumerated() {
            states = NFKMLXSmolVLMNet.run(layer, on: states, dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index)),
                                          recomputes: recomputesBlocks) { layer($0, posEmb: posEmb, dropout: dropout) }
        }
        return states
    }
}

extension NFKMLXCanaryNet {

    /// The clip's encoder frames from an encoder that does not train, computed in its own type.
    func frozenEncoding(_ features: MLXArray) -> MLXArray {
        encode(features: features.asType(encoder.preEncode.out.weight.dtype))
    }

    /// The clip's encoder frames in a training step.
    func trainingEncoding(_ features: MLXArray, dropout: Float, dropoutSeed: UInt64, recomputesBlocks: Bool) -> MLXArray {
        encoder.trainingStates(features, dropout: dropout, dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(dropoutSeed, 1 << 32),
                               recomputesBlocks: recomputesBlocks)
    }

    /// The logits `[1, T − 1, vocabulary]` a training step scores: the decoder over all of `tokens` `[T]` but the last,
    /// each layer's dropout under its own seed and its activations recomputed in the backward pass where asked.
    func trainingLogits(tokens: MLXArray, encoder encoded: MLXArray, dropout: Float, dropoutSeed seed: UInt64,
                        recomputesBlocks: Bool) -> MLXArray {
        let inputs = tokens[0 ..< (tokens.dim(0) - 1)].reshaped([1, -1])
        var states = withRandomState(MLXRandom.RandomState(seed: NFKMLXSmolVLMNet.dropoutSeed(seed, .max))) {
            NFKDropout.apply(decoder.embedded(inputs), rate: dropout, active: dropout > 0)
        }
        for (index, layer) in decoder.layers.enumerated() {
            states = NFKMLXSmolVLMNet.run(
                layer, on: states, other: encoded, dropoutSeed: NFKMLXSmolVLMNet.dropoutSeed(seed, UInt64(index)),
                recomputes: recomputesBlocks) { layer($0, encoder: $1, dropout: dropout) }
        }
        return projOut(decoder.norm(states))
    }
}

/// The settings of an Objective-C Canary fine-tune (``NFKMLXCanaryFineTuning``).
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXCanaryFineTuneOptions)
public final class NFKMLXCanaryFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// The adapters' rank, their alpha, and the dropout on their input.
    @objc public var rank = 8
    @objc public var alpha: Float = 16
    @objc public var dropout: Float = 0
    /// Adapts the encoder's attention beside the decoder's.
    @objc public var adaptsEncoder = false
    /// The repository the adapter directory states as its base, such as `nvidia/canary-1b-v2`.
    @objc public var baseModel: String?
    /// The code of the language the clips are spoken in; nil is `en`. Inference states it under
    /// `NFKParameterSourceLanguage`.
    @objc public var sourceLanguage: String?
    /// The code of the language the texts are written in; nil is the source. Inference states it under
    /// `NFKParameterTargetLanguage`.
    @objc public var targetLanguage: String?
    /// Scores the prompt's tokens beside the text's, as the release's configuration does.
    @objc public var scoresPrompt = true
    /// Masks bands and spans of each clip's spectrogram, as the release's configuration does.
    @objc public var masksSpectrogram = true
    /// The dropout inside the decoder, and inside the encoder where it trains.
    @objc public var networkDropout = NFKMLXCanary.referenceDropout
    /// AdamW's rate and decoupled weight decay.
    @objc public var learningRate = NFKMLXCanary.adapterLearningRate
    @objc public var weightDecay = NFKMLXCanary.referenceWeightDecay
    /// The global gradient norm's bound; 0 or less, the default, clips nothing.
    @objc public var clipGradientNorm: Float = 0
    /// How many clips each update averages.
    @objc public var accumulationSteps = 1
    /// Seeds the adapters' initialization, the masks, and the dropout.
    @objc public var seed: UInt64 = 0
    /// Recomputes each layer in the backward pass, which holds one layer's activations at a time.
    @objc public var recomputesBlocksInBackward = true
    /// Computes the passes in bfloat16. The adapters keep a float32 copy.
    @objc public var trainsInHalfPrecision = false

    var trainable: NFKMLXCanaryTrainable {
        adaptsEncoder ? .lora(rank: rank, alpha: alpha, dropout: dropout) : .decoderLoRA(rank: rank, alpha: alpha, dropout: dropout)
    }
}

/// Canary's fine-tune from Objective-C: clips and texts in, an adapter directory out. Introduced in InferKit 0.4.0.
@objc(NFKMLXCanaryFineTuning)
public final class NFKMLXCanaryFineTuning: NSObject {

    /// Fine-tunes a release on one text per clip and writes the adapters to `outputDirectoryURL`, returning each
    /// step's loss.
    ///
    /// @discussion The result is `adapter_model.safetensors` and its `adapter_config.json`, which
    /// `+[NFKMLXModelRegistry backendNamed:weightsURL:options:error:]` loads beside the release under
    /// `NFKModelLoadOptionAdapters`.
    ///
    /// The run reads the clips in order and starts over after the last one; shuffle them beforehand. It holds every
    /// clip's features, 51 KB a second. Blocking and minutes long; call it off the main and render threads. Introduced
    /// in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - audio: each example's clip under 40 seconds, an `NFKAudioAsset` with a WAV file or WAV data.
    ///   - texts: the transcript or the translation each clip teaches.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneWithDirectoryURL:audio:texts:options:outputDirectoryURL:error:)
    public static func fineTune(directoryURL: URL, audio: [Any], texts: [String],
                                options: NFKMLXCanaryFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        try fineTune(directoryURL: directoryURL, configuration: .v2, audio: audio, texts: texts, options: options,
                     outputDirectoryURL: outputDirectoryURL)
    }

    static func fineTune(directoryURL: URL, configuration: NFKMLXCanaryConfiguration, audio: [Any], texts: [String],
                         options: NFKMLXCanaryFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !audio.isEmpty, audio.count == texts.count else {
            throw NFKMLXError.trainingDataMismatch("a fine-tune reads one text per clip: \(audio.count) clips, \(texts.count) texts")
        }
        let net = try NFKMLXCanary.network(directoryURL: directoryURL, configuration: configuration)
        let reader = try NFKMLXCanaryExampleReader(net: net, directoryURL: directoryURL)
        let examples = try zip(audio, texts).enumerated().map { index, pair in
            let clip = try NFKMLXAudioInput.clip(of: pair.0, key: "audio[\(index)]")
            let example = try reader.example(samples: clip.mono, sampleRate: clip.sampleRate, text: pair.1, source: options.sourceLanguage,
                                             target: options.targetLanguage)
            eval(example.features)
            return example
        }
        let losses = try NFKMLXCanary.fineTune(
            net, examples: { examples[$0 % examples.count] }, trainable: options.trainable,
            objective: NFKMLXCanaryObjective(scoresPrompt: options.scoresPrompt),
            augmentation: options.masksSpectrogram ? NFKMLXCanary.referenceAugmentation : nil,
            networkDropout: options.networkDropout, learningRate: options.learningRate, weightDecay: options.weightDecay,
            steps: options.steps, seed: options.seed,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            recomputesBlocksInBackward: options.recomputesBlocksInBackward,
            accumulationSteps: options.accumulationSteps, precision: options.trainsInHalfPrecision ? .bfloat16 : .float32)
        try NFKMLXCanary.saveAdapters(of: net, toDirectoryURL: outputDirectoryURL, baseModel: options.baseModel)
        return losses.map { NSNumber(value: $0) }
    }
}
