//
//  NFKMLXChatterboxTraining.swift
//  InferKitMLX
//
//  Adapting Chatterbox's T3, English or multilingual, to a consumer's own recordings with LoRA, under the
//  teacher-forced cross-entropy of the speech codes, and writing the result as a release directory the
//  package's own factories load.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

/// One training utterance for Chatterbox's T3: the voice it conditions on, the text, and the speech codes that
/// speak it. Introduced in InferKit 0.4.0.
public struct NFKMLXChatterboxTrainingExample: @unchecked Sendable {
    /// The voice encoder's embedding of the speaker, `[speakerEmbeddingSize]`.
    public var speakerEmbedding: MLXArray
    /// The voice prompt's S3 codes, of which the first ``NFKMLXT3Configuration/speechPromptLength`` are read.
    public var promptTokens: [Int]
    /// How expressive the utterance is, the scalar synthesis reads as its exaggeration.
    public var exaggeration: Float
    /// The text's tokens with the start and stop tokens, as `encodeForSynthesis` returns them.
    public var textTokens: [Int]
    /// The utterance's S3 codes, without the start and stop tokens.
    public var speechTokens: [Int]

    public init(speakerEmbedding: MLXArray, promptTokens: [Int], exaggeration: Float = 0.5, textTokens: [Int],
                speechTokens: [Int]) {
        self.speakerEmbedding = speakerEmbedding
        self.promptTokens = promptTokens
        self.exaggeration = exaggeration
        self.textTokens = textTokens
        self.speechTokens = speechTokens
    }

    /// The arrays the objective reads: the speaker embedding, the prompt codes `[P]`, the exaggeration `[1]`, the
    /// text tokens `[T]`, and the speech codes framed by the start and stop tokens `[S + 2]`.
    public func arrays(_ configuration: NFKMLXT3Configuration) -> [MLXArray] {
        let prompt = promptTokens.prefix(configuration.speechPromptLength).map(Int32.init)
        let speech = [configuration.startSpeechToken] + speechTokens + [configuration.stopSpeechToken]
        return [speakerEmbedding.reshaped([-1]), MLXArray(prompt), MLXArray([exaggeration]),
                MLXArray(textTokens.map(Int32.init)), MLXArray(speech.map(Int32.init))]
    }
}

extension NFKMLXT3Net {

    /// The fine-tuning objective over ``NFKMLXChatterboxTrainingExample``'s arrays: the speech head's cross-entropy
    /// on each next speech code, the stop token included, plus `textWeight` times the text head's cross-entropy on
    /// each next text token.
    ///
    /// @discussion One pass runs the decoder over the condition, the text, and the framed speech codes, as
    /// `T3.forward` does, and each position's logits score the next position's token, the pairing generation uses.
    /// At resemble-ai/chatterbox @ab55923c, `T3.loss` departs from it in two places: its targets are the input
    /// tokens themselves, unshifted, and `F.cross_entropy` reads the vocabulary from the sequence axis of
    /// `[batch, length, vocabulary]` logits.
    ///
    /// - Parameters:
    ///   - arrays: ``NFKMLXChatterboxTrainingExample/arrays(_:)``.
    ///   - textWeight: the weight of the text head's loss, which synthesis never reads.
    ///   - promptDropout: the dropout on the voice prompt's attention, drawn from MLX's random state.
    ///
    /// Introduced in InferKit 0.4.0.
    public func fineTuneLoss(_ arrays: [MLXArray], textWeight: Float = 0, promptDropout: Float = 0) -> MLXArray {
        let (text, speech) = losses(arrays, shifted: true, promptDropout: promptDropout)
        return textWeight == 0 ? speech : speech + textWeight * text
    }

    /// The text and speech cross-entropies over `arrays`: shifted to score each next token, or unshifted, as the
    /// reference's `T3.loss` scores them once its axis is corrected.
    func losses(_ arrays: [MLXArray], shifted: Bool, promptDropout: Float = 0) -> (text: MLXArray, speech: MLXArray) {
        let (speaker, prompt, emotion, text, speech) = (arrays[0], arrays[1], arrays[2], arrays[3], arrays[4])
        let promptEmbedding = speechEmbedding(prompt.reshaped([1, -1])) + speechPositions(length: prompt.dim(0))
        let condition = conditionEncoder(speakerEmbedding: speaker.reshaped([1, -1]), promptEmbedding: promptEmbedding,
                                         emotion: emotion, promptDropout: promptDropout)
        let (textLength, speechLength) = (text.dim(0), speech.dim(0))
        let textStates = textEmbedding(text.reshaped([1, -1])) + textPositions(length: textLength)
        let speechStates = speechEmbedding(speech.reshaped([1, -1])) + speechPositions(length: speechLength)
        let hidden = decoder.hiddenStates(
            fromEmbeddings: concatenated([condition, textStates, speechStates], axis: 1))[0]
        let textStart = condition.dim(1)
        let speechStart = textStart + textLength
        let drop = shifted ? 1 : 0
        func score(_ head: Linear, from start: Int, tokens: MLXArray) -> MLXArray {
            let logits = head(hidden[start ..< (start + tokens.dim(0) - drop)]).asType(.float32)
            return crossEntropy(logits: logits, targets: tokens[drop...], reduction: .mean)
        }
        return (score(textHead, from: textStart, tokens: text), score(speechHead, from: speechStart, tokens: speech))
    }
}

extension NFKMLXChatterboxTTS {

    /// The longest recording ``trainingExample(text:samples:sampleRate:conditionals:language:)`` reads, in seconds:
    /// the span the S3 speech tokenizer reads in one pass. Introduced in InferKit 0.4.0.
    public static let longestTrainingSeconds = 30

    /// A training utterance from a recording, its transcript, and the voice it conditions on.
    ///
    /// @discussion The text tokenizes as ``speechTokens(text:conditionals:options:language:shouldContinue:)``
    /// tokenizes it, and the speech codes are the S3 tokenizer's codes of the recording at 16 kHz.
    ///
    /// - Parameters:
    ///   - text: what the recording says.
    ///   - samples: the recording, mono.
    ///   - sampleRate: the recording's rate.
    ///   - conditionals: the voice, from ``conditionals(voice:sampleRate:exaggeration:)`` over another recording of
    ///     the speaker. A clip that conditions on itself shows the model the codes it is asked to predict.
    ///   - language: the text's language on a multilingual release, one of
    ///     ``NFKMLXChatterbox/supportedLanguages``; nil is English.
    ///
    /// - Throws: `NFKMLXError.trainingDataMismatch` for a recording that is empty or over
    ///   ``longestTrainingSeconds``, an empty text, and a text longer than the T3's positions, and
    ///   `NFKMLXError.unsupportedConfiguration` for a language the release does not speak.
    ///
    /// Introduced in InferKit 0.4.0.
    public func trainingExample(text: String, samples: [Float], sampleRate: Int,
                                conditionals: NFKMLXChatterboxConditionals,
                                language: String? = nil) throws -> NFKMLXChatterboxTrainingExample {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a training recording needs the text it speaks")
        }
        guard samples.count <= Self.longestTrainingSeconds * sampleRate else {
            throw NFKMLXError.trainingDataMismatch(
                "a training recording lasts at most \(Self.longestTrainingSeconds) seconds; cut a longer one with its text")
        }
        let tag = try NFKMLXChatterbox.language(named: language, multilingual: isMultilingual)
        let textTokens = synthesisTokens(text, language: tag)
        guard textTokens.count <= t3.configuration.textPositions else {
            throw NFKMLXError.trainingDataMismatch(
                "the text makes \(textTokens.count) tokens and the model reads \(t3.configuration.textPositions)")
        }
        let wave16 = NFKMLXAudioRate.matched(samples, from: sampleRate, to: 16000)
        // One code covers four 10 ms frames; a shorter recording makes none.
        let codes = wave16.count < 640 ? [] : speechTokenizer.tokenize(wave16)
        guard !codes.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("the recording is too short to hold speech")
        }
        return NFKMLXChatterboxTrainingExample(
            speakerEmbedding: conditionals.t3.speakerEmbedding, promptTokens: conditionals.t3.promptTokens,
            exaggeration: conditionals.t3.exaggeration, textTokens: textTokens, speechTokens: codes)
    }
}

extension NFKMLXChatterbox {

    /// The adapters' learning rate, this package's choice: the reference publishes no training script.
    /// Introduced in InferKit 0.4.0.
    @objc public static let adapterLearningRate: Float = 1e-4

    /// The dropout the reference applies to the voice prompt's attention while it trains, `AttentionBlock2`'s
    /// `dropout_rate`. Introduced in InferKit 0.4.0.
    @objc public static let referencePromptDropout: Float = 0.2

    /// The projections LoRA adapts: the query and value of every layer's attention, PEFT's default target set for
    /// `llama`. The conditioning's own attention stays as released.
    static func isT3AttentionProjection(_ path: String) -> Bool {
        path.hasPrefix("tfmr.") && NFKMLXLanguage.isAttentionProjection(path)
    }

    /// Adapts a T3's attention with LoRA and trains it on utterances, returning each step's loss.
    ///
    /// @discussion Only the decoder's query and value projections adapt; the embeddings, the conditioning, the
    /// heads, the feed-forwards, and the norms stay frozen. ``saveRelease(_:baseDirectoryURL:to:)`` merges the
    /// adapters and writes a release directory that ``speechBackend(directoryURL:voiceURL:exaggeration:)`` loads.
    ///
    /// The voice encoder, the speech tokenizer, and S3Gen are not trained: a run teaches T3 which codes a text
    /// takes, and the voice's timbre still comes from the reference clip. Synthesis guides T3 against a pass whose
    /// text is zeroed, which the reference's training code does not describe and this recipe does not train.
    ///
    /// - Parameters:
    ///   - net: the T3, from ``makeT3(from:)`` or a loaded ``NFKMLXChatterboxTTS``'s `t3`. It is adapted in place.
    ///   - examples: the utterance for each step, from
    ///     ``NFKMLXChatterboxTTS/trainingExample(text:samples:sampleRate:conditionals:language:)``.
    ///   - rank: the LoRA width. Nil trains every parameter.
    ///   - alpha: the adapter's strength, applied as `alpha / rank`.
    ///   - loraDropout: the dropout on each adapter's input while training, PEFT's `lora_dropout`.
    ///   - textWeight: the weight of the text head's loss, which synthesis never reads. 0 trains on the speech codes
    ///     alone.
    ///   - promptDropout: the dropout on the voice prompt's attention.
    ///   - optimizer: the update rule. Nil uses `torch.optim.AdamW` (bias-corrected) at ``adapterLearningRate`` with
    ///     no weight decay.
    ///   - steps: how many updates to train for.
    ///   - clipGradientNorm: bounds the global gradient norm before the update.
    ///   - accumulationSteps: how many utterances each update averages.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: the schedule over the run. Nil is the constant rate.
    ///   - checkpoint: writes the network periodically.
    ///   - seed: seeds the adapters' initialization and the dropout. Nil draws them from MLX's random state.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Minutes long; call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTuneT3(
        _ net: NFKMLXT3Net,
        examples: (Int) -> NFKMLXChatterboxTrainingExample,
        rank: Int? = 8,
        alpha: Float = 16,
        loraDropout: Float = 0,
        textWeight: Float = 0,
        promptDropout: Float = referencePromptDropout,
        optimizer: Optimizer? = nil,
        steps: Int,
        clipGradientNorm: Float? = 1,
        accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        let configuration = net.configuration
        return try NFKMLXFineTune.run(
            net,
            freezing: {
                guard let rank else {
                    net.unfreeze()
                    return
                }
                let adapted = try NFKMLXLoRA.apply(to: net, rank: rank, alpha: alpha, dropout: loraDropout) { path, _ in
                    isT3AttentionProjection(path)
                }
                guard adapted > 0 else {
                    throw NFKMLXError.trainingDataMismatch("no attention projections were found to adapt, so nothing would train")
                }
            },
            optimizer: optimizer,
            reference: { NFKMLXReferenceOptimizers.adamW(learningRate: adapterLearningRate, weightDecay: 0) },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { examples($0).arrays(configuration) },
            loss: { net, arrays in net.fineTuneLoss(arrays, textWeight: textWeight, promptDropout: promptDropout) },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
    }

    /// Writes a fine-tuned T3 as a release directory: the files of `baseDirectoryURL` copied, and the T3 under the
    /// base release's own checkpoint name in the reference's layout.
    ///
    /// @discussion LoRA adapters in `net` merge into their base weights first, so `net` holds plain layers afterward.
    /// The result loads through ``speechBackend(directoryURL:voiceURL:exaggeration:)``,
    /// ``NFKMLXChatterboxTTS/init(directoryURL:)``, and ``makeT3(from:)``. Folders and hidden files of the base are
    /// left out, as is a T3 checkpoint the loader would not read. A `directoryURL` that is the base itself replaces
    /// its T3 in one rename.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a base that holds no Chatterbox T3, and
    ///   `NFKMLXError.checkpointNotWritable` for a T3 of the base's other release and for a directory that already
    ///   holds the other release's checkpoint, which the loader would read in place of the saved one.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func saveRelease(_ net: NFKMLXT3Net, baseDirectoryURL: URL, to directoryURL: URL) throws {
        let fileManager = FileManager.default
        guard let file = t3File(inDirectory: baseDirectoryURL) else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(baseDirectoryURL.lastPathComponent) holds neither \(NFKMLXChatterboxTTS.t3Files.joined(separator: " nor "))")
        }
        let isMultilingual = net.configuration.textVocabulary == NFKMLXChatterboxTTS.multilingualTextVocabulary
        guard isMultilingual == (file == NFKMLXChatterboxTTS.multilingualT3File) else {
            throw NFKMLXError.checkpointNotWritable(
                "the network reads \(net.configuration.textVocabulary) text tokens and \(file) is the other release's")
        }
        if let held = t3File(inDirectory: directoryURL), held != file {
            throw NFKMLXError.checkpointNotWritable(
                "\(directoryURL.lastPathComponent) already holds \(held), another release; name another directory")
        }
        try NFKMLXLoRA.merge(into: net)
        try fileManager.createDirectory(at: directoryURL, withIntermediateDirectories: true)
        if NFKMLXSaveDirectory.placement(of: directoryURL, against: baseDirectoryURL) != .same {
            for name in try fileManager.contentsOfDirectory(atPath: baseDirectoryURL.path).sorted()
            where !name.hasPrefix(".") && !NFKMLXChatterboxTTS.t3Files.contains(name) {
                let source = baseDirectoryURL.appendingPathComponent(name)
                var isFolder: ObjCBool = false
                if fileManager.fileExists(atPath: source.path, isDirectory: &isFolder), !isFolder.boolValue {
                    try NFKMLXSaveDirectory.copyFile(at: source, to: directoryURL.appendingPathComponent(name))
                }
            }
        }
        // The T3 goes last, so a directory reads as a release only once its other files are there.
        let arrays = releasedT3Arrays(net)
        try NFKMLXSaveDirectory.replacing(directoryURL.appendingPathComponent(file)) {
            try MLX.save(arrays: arrays, metadata: ["format": "pt"], url: $0)
        }
    }

    /// The T3 checkpoint the loader reads from `directory`, nil where it holds none.
    static func t3File(inDirectory directory: URL) -> String? {
        NFKMLXChatterboxTTS.t3Files.first {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path)
        }
    }

    /// `net`'s parameters under the checkpoint's keys, the inverse of the names ``makeT3(from:)`` maps.
    static func releasedT3Arrays(_ net: NFKMLXT3Net) -> [String: MLXArray] {
        let prefix = "tfmr.model."
        return Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { key, value in
            (key.hasPrefix(prefix) ? "tfmr." + key.dropFirst(prefix.count) : key, value)
        })
    }
}

// MARK: - Objective-C

/// The settings of an Objective-C Chatterbox fine-tune (``NFKMLXChatterboxFineTuning``).
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXChatterboxFineTuneOptions)
public final class NFKMLXChatterboxFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 500
    /// The adapters' rank, their alpha, and the dropout on their input.
    @objc public var rank = 8
    @objc public var alpha: Float = 16
    @objc public var dropout: Float = 0
    /// Trains every weight of the T3 in place of adapters.
    @objc public var trainsEveryWeight = false
    /// The texts' language on a multilingual release, one of `NFKMLXChatterbox.supportedLanguages`; nil is English.
    @objc public var language: String?
    /// How expressive the recordings are, the scalar synthesis reads as its exaggeration.
    @objc public var exaggeration: Float = 0.5
    /// The weight of the text head's loss, which synthesis never reads.
    @objc public var textWeight: Float = 0
    /// The dropout on the voice prompt's attention.
    @objc public var promptDropout = NFKMLXChatterbox.referencePromptDropout
    /// AdamW's rate and decoupled weight decay.
    @objc public var learningRate = NFKMLXChatterbox.adapterLearningRate
    @objc public var weightDecay: Float = 0
    /// The global gradient norm's bound; 0 or less clips nothing.
    @objc public var clipGradientNorm: Float = 1
    /// How many recordings each update averages.
    @objc public var accumulationSteps = 1
    /// Seeds the adapters' initialization and the dropout.
    @objc public var seed: UInt64 = 0
    /// Computes the passes in bfloat16. The trained weights keep a float32 copy.
    @objc public var trainsInHalfPrecision = false
}

/// Chatterbox's fine-tune from Objective-C: a voice, recordings, and their texts in, a release directory out.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXChatterboxFineTuning)
public final class NFKMLXChatterboxFineTuning: NSObject {

    /// Fine-tunes a release on one text per recording and writes the tuned release to `outputDirectoryURL`,
    /// returning each step's loss.
    ///
    /// @discussion `+[NFKMLXChatterbox chatterboxBackendWithDirectoryURL:voiceURL:error:]` loads the result, whose
    /// built-in voice is the base's. Pass the clip given here as `voice` to it for the voice the run trained.
    ///
    /// The run reads the recordings in order and starts over after the last one; shuffle them beforehand. Blocking
    /// and minutes long; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - directoryURL: the release, English or multilingual.
    ///   - voice: a clip of the speaker that every recording conditions on, an `NFKAudioAsset` with a WAV file or WAV
    ///     data. Keep it out of `audio`: a clip that conditions on itself shows the model the codes it is asked to
    ///     predict. Nil conditions on the release's built-in voice.
    ///   - audio: each example's recording of up to 30 seconds, in the forms `voice` takes.
    ///   - texts: what each recording says.
    ///   - options: the run's settings.
    ///   - outputDirectoryURL: a directory for the result, created where missing.
    @objc(fineTuneWithDirectoryURL:voice:audio:texts:options:outputDirectoryURL:error:)
    public static func fineTune(directoryURL: URL, voice: Any?, audio: [Any], texts: [String],
                                options: NFKMLXChatterboxFineTuneOptions, outputDirectoryURL: URL) throws -> [NSNumber] {
        guard !audio.isEmpty, audio.count == texts.count else {
            throw NFKMLXError.trainingDataMismatch(
                "a fine-tune reads one text per recording: \(audio.count) recordings, \(texts.count) texts")
        }
        let (net, examples) = try prepared(directoryURL: directoryURL, voice: voice, audio: audio, texts: texts,
                                           options: options)
        let losses = try NFKMLXChatterbox.fineTuneT3(
            net, examples: { examples[$0 % examples.count] }, rank: options.trainsEveryWeight ? nil : options.rank,
            alpha: options.alpha, loraDropout: options.dropout, textWeight: options.textWeight,
            promptDropout: options.promptDropout,
            optimizer: NFKMLXReferenceOptimizers.adamW(learningRate: options.learningRate, weightDecay: options.weightDecay),
            steps: options.steps, clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps,
            precision: options.trainsInHalfPrecision ? .bfloat16 : .float32, seed: options.seed)
        try NFKMLXChatterbox.saveRelease(net, baseDirectoryURL: directoryURL, to: outputDirectoryURL)
        return losses.map { NSNumber(value: $0) }
    }

    /// The T3 and the examples alone: the networks that made the examples leave memory before the run.
    private static func prepared(directoryURL: URL, voice: Any?, audio: [Any], texts: [String],
                                 options: NFKMLXChatterboxFineTuneOptions) throws
        -> (net: NFKMLXT3Net, examples: [NFKMLXChatterboxTrainingExample]) {
        let tts = try NFKMLXChatterboxTTS(directoryURL: directoryURL)
        let conditionals: NFKMLXChatterboxConditionals
        if let voice {
            let clip = try recording(voice, named: "the voice")
            conditionals = tts.conditionals(voice: clip.samples, sampleRate: clip.sampleRate,
                                            exaggeration: options.exaggeration)
        } else {
            conditionals = try tts.builtinConditionals(
                url: directoryURL.appendingPathComponent(NFKMLXChatterbox.builtinVoiceFile),
                exaggeration: options.exaggeration)
        }
        eval(conditionals.t3.speakerEmbedding)
        let examples = try zip(audio, texts).enumerated().map { index, pair in
            let clip = try recording(pair.0, named: "recording \(index)")
            return try tts.trainingExample(text: pair.1, samples: clip.samples, sampleRate: clip.sampleRate,
                                           conditionals: conditionals, language: options.language)
        }
        return (tts.t3, examples)
    }

    private static func recording(_ value: Any, named name: String) throws -> (samples: [Float], sampleRate: Int) {
        let data = try (value as? Data) ?? (value as? NFKAudioAsset)?.fileURL.map { try Data(contentsOf: $0) }
        guard let data, let clip = NFKMLXWaveFile.read(data) else {
            throw NFKMLXError.trainingDataMismatch("\(name) is neither an NFKAudioAsset with a WAV file nor WAV data")
        }
        return clip
    }
}
