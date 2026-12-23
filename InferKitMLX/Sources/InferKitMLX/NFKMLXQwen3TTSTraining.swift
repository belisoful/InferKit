//
//  NFKMLXQwen3TTSTraining.swift
//  InferKitMLX
//
//  Qwen3-TTS speaker fine-tuning, after the reference's `finetuning/sft_12hz.py`: a Base release learns
//  one speaker from transcribed clips and is written out as a CustomVoice release that names it.
//

import Foundation
import MLX
import MLXNN
import MLXOptimizers

/// One training utterance: the text it speaks and its 12 Hz codes. Introduced in InferKit 0.4.0.
public struct NFKMLXQwen3TTSTrainingExample: @unchecked Sendable {
    /// The assistant turn's role ids and the text's ids, as ``NFKMLXQwen3TTS/trainingTokens(_:)`` returns
    /// them: the reference dataset's `text_ids[:, :-5]`.
    public var tokens: [Int32]
    /// The utterance's codes `[frames, 16]`, as ``NFKMLXQwen3TTSCodec`` encodes its 24 kHz audio.
    public var codes: MLXArray
    /// The speaker encoder's x-vector of the speaker's reference clip, `[width]`.
    public var speaker: MLXArray

    public init(tokens: [Int32], codes: MLXArray, speaker: MLXArray) {
        self.tokens = tokens
        self.codes = codes
        self.speaker = speaker
    }

    /// The arrays the objective reads, in the layout the reference's `TTSDataset.collate_fn` builds for one
    /// utterance of `T` role-and-text ids and `C` frames, `L = 8 + T + C` positions:
    /// - text ids `[L]`: the role, four `tts_pad`, `tts_bos`, the text, `tts_eos`, then `tts_pad`;
    /// - codec ids `[L]`: three unread rows, `nothink`, `think_bos`, `think_eos`, the speaker's row, `pad`
    ///   over the text and its end, `bos`, each frame's first code, then `eos`;
    /// - the codes `[C, 16]` and the x-vector `[width]`.
    public func arrays(_ c: NFKMLXQwen3TTSConfiguration) -> [MLXArray] {
        let frames = codes.dim(0)
        let textCount = tokens.count - 3
        var text = Array(tokens.prefix(3)) + Array(repeating: c.ttsPadToken, count: 4) + [c.ttsBosToken]
        text += Array(tokens.dropFirst(3)) + [c.ttsEosToken]
        text += Array(repeating: c.ttsPadToken, count: frames + 2)
        let firsts = codes[0..., 0].asType(.int32).asArray(Int32.self)
        var codec: [Int32] = [0, 0, 0, c.codecNoThink, c.codecThinkBos, c.codecThinkEos, 0, c.codecPad]
        codec += Array(repeating: c.codecPad, count: textCount + 1) + [c.codecBos] + firsts + [c.codecEos]
        return [MLXArray(text), MLXArray(codec), codes.asType(.int32), speaker]
    }
}

extension NFKMLXQwen3TTSNet {

    /// The fine-tuning objective of `sft_12hz.py` as its training intends it, over ``NFKMLXQwen3TTSTrainingExample``'s
    /// arrays: the talker's cross-entropy on each frame's first code and the end marker, plus 0.3 times the
    /// code predictor's cross-entropy on the other fifteen.
    ///
    /// @discussion The talker reads the text through `text_projection`, and each position's logits score the
    /// next position's code. The code predictor reads the hidden state that emits each frame's first code,
    /// and its head `i` scores code `i + 1`. Both pairings are the ones generation uses. At QwenLM/Qwen3-TTS
    /// @022e286b the script departs from them in four places: both losses pass labels already aligned to
    /// their logits through `loss_function`, which shifts them a second time; the code predictor reads the
    /// hidden state one position late; and the text embedding enters without `text_projection`, which fails
    /// on the 0.6B releases, whose talker is narrower than the text embedding. Introduced in InferKit 0.4.0.
    public func fineTuneLoss(_ arrays: [MLXArray]) -> MLXArray {
        let (textIds, codecIds, codes, speaker) = (arrays[0], arrays[1], arrays[2], arrays[3])
        let length = textIds.dim(0)
        let frames = codes.dim(0)
        let start = length - frames - 1
        let text = talker.textProjection(talker.model.textEmbedding(textIds.reshaped([1, -1])))
        let codec = talker.model.codecEmbedding(codecIds.reshaped([1, -1]))
        let predictor = talker.codePredictor
        var residual = predictor.model.codecEmbeddings[0](codes[0..., 1])
        for index in 1 ..< predictor.model.codecEmbeddings.count {
            residual = residual + predictor.model.codecEmbeddings[index](codes[0..., index + 1])
        }
        let width = codec.dim(2)
        let codecRows = concatenated([
            MLXArray.zeros([1, 3, width], dtype: codec.dtype), codec[0..., 3 ..< 6],
            speaker.reshaped([1, 1, width]).asType(codec.dtype), codec[0..., 7 ..< start],
            codec[0..., start ..< (start + frames)] + residual.expandedDimensions(axis: 0), codec[0..., (start + frames)...],
        ], axis: 1)
        let hidden = talker.hidden((text + codecRows)[0..., 0 ..< (length - 1)], cache: nil)[0]
        let logits = talker.codecHead(hidden[(start - 1) ..< (length - 1)]).asType(.float32)
        let targets = codecIds[start...]
        let talkerLoss = crossEntropy(logits: logits, targets: targets, reduction: .mean)
        let emitting = hidden[(start - 1) ..< (start - 1 + frames)]
        let predicted = predictorLogits(hidden: emitting, codes: codes).asType(.float32)
        let predictorLoss = crossEntropy(logits: predicted, targets: codes[0..., 1...], reduction: .mean)
        return talkerLoss + 0.3 * predictorLoss
    }
}

extension NFKMLXQwen3TTS {

    /// The ids ``NFKMLXQwen3TTSTrainingExample/tokens`` takes for `text`: the assistant role's three and the
    /// text's. Introduced in InferKit 0.4.0.
    public func trainingTokens(_ text: String) throws -> [Int32] {
        let (role, tokens) = try assistantTokens(text)
        return role + tokens
    }

    /// A training utterance from 24 kHz audio, its transcript, and the x-vector of the speaker's reference
    /// clip. The codes are the codec's encoding of the audio. Introduced in InferKit 0.4.0.
    public func trainingExample(text: String, samples: [Float], speaker: MLXArray) throws -> NFKMLXQwen3TTSTrainingExample {
        let codes = codec.encoder(MLXArray(samples).reshaped([1, -1]))[0].transposed(1, 0).asType(.int32)
        eval(codes)
        return NFKMLXQwen3TTSTrainingExample(tokens: try trainingTokens(text), codes: codes, speaker: speaker)
    }

    /// Teaches a Base release's talker and code predictor one speaker, as `sft_12hz.py` does, through
    /// ``NFKMLXQwen3TTSNet/fineTuneLoss(_:)``. The speaker encoder is frozen; its x-vectors enter as data. Load
    /// the release at `.float32` with its talker unquantized. Returns each step's loss.
    ///
    /// - Parameters:
    ///   - net: the network of a Base release, from ``load(directoryURL:precision:)``.
    ///   - examples: the utterance for step `step`.
    ///   - steps: how many updates to take.
    ///   - optimizer: the update rule; nil uses the script's AdamW at 2e-5 with weight decay 0.01 and a
    ///     constant rate.
    ///   - learningRate: the AdamW rate when `optimizer` is nil; the script trains at 2e-5.
    ///   - accumulationSteps: how many utterances each update averages; the script accumulates 4.
    ///   - clipGradientNorm: bounds the global gradient norm before each update; the script clips at 1.
    ///   - precision: the arithmetic of the forward and backward passes; the script trains in bfloat16
    ///     mixed precision.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXQwen3TTSNet,
        examples: @escaping (Int) -> NFKMLXQwen3TTSTrainingExample,
        steps: Int,
        optimizer: Optimizer? = nil,
        learningRate: Float = 2e-5,
        accumulationSteps: Int = 4,
        clipGradientNorm: Float? = 1,
        precision: NFKMLXTrainingPrecision = .float32,
        checkpoint: NFKMLXTrainingCheckpoint? = nil,
        observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        guard net.configuration.variant == .base else {
            throw NFKMLXError.unsupportedConfiguration("Qwen3-TTS speaker fine-tuning starts from a Base release")
        }
        let configuration = net.configuration
        return try NFKMLXFineTune.run(
            net,
            freezing: {
                net.unfreeze()
                net.speakerEncoder?.freeze()
            },
            optimizer: optimizer,
            reference: { NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, weightDecay: 0.01) },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { examples($0).arrays(configuration) },
            loss: { net, arrays in net.fineTuneLoss(arrays) },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            checkpoint: checkpoint, observer: observer)
    }

    /// The codec row a fine-tuned speaker takes, as `sft_12hz.py` writes it.
    public static let fineTunedSpeakerRow = 3000

    /// Writes a fine-tuned Base network as a CustomVoice release that speaks as `speakerName`, as
    /// `sft_12hz.py` saves its checkpoint: every file of `baseDirectoryURL` copied, `config.json` marked
    /// `custom_voice` with the speaker at codec row ``fineTunedSpeakerRow``, and `model.safetensors` holding
    /// the talker with `speaker` written into that row, without the speaker encoder. The result loads
    /// through ``network(directoryURL:precision:)``, ``load(directoryURL:precision:)``, and
    /// ``backend(directoryURL:)``.
    ///
    /// A `directoryURL` that is `baseDirectoryURL` itself saves in place: the weights and then the
    /// configuration each replace the base's in one rename, which turns the Base release into the CustomVoice
    /// one.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` for a directory that lies inside `baseDirectoryURL`,
    ///   where the copy would reach its own output.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func saveCustomVoice(_ net: NFKMLXQwen3TTSNet, speakerName: String, speaker: MLXArray,
                                       baseDirectoryURL: URL, to directoryURL: URL) throws {
        try NFKMLXSaveDirectory.requireNotInside(directoryURL, of: baseDirectoryURL)
        let configData = try Data(contentsOf: baseDirectoryURL.appendingPathComponent("config.json"))
        guard var config = try JSONSerialization.jsonObject(with: configData) as? [String: Any],
              var talker = config["talker_config"] as? [String: Any] else {
            throw NFKMLXError.weightsMismatch("the base release's config.json is not a Qwen3-TTS configuration")
        }
        config["tts_model_type"] = "custom_voice"
        talker["spk_id"] = [speakerName: fineTunedSpeakerRow]
        talker["spk_is_dialect"] = [speakerName: false]
        config["talker_config"] = talker
        let rewrittenConfig = try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])

        var weights = [String: MLXArray]()
        for (key, value) in net.talker.parameters().flattened() {
            weights["talker." + key] = value
        }
        guard let table = weights["talker.model.codec_embedding.weight"], table.ndim == 2 else {
            throw NFKMLXError.unsupportedConfiguration("save a Qwen3-TTS talker whose codec embedding is unquantized")
        }
        let row = speaker.reshaped([1, -1]).asType(table.dtype)
        weights["talker.model.codec_embedding.weight"] = concatenated(
            [table[..<fineTunedSpeakerRow], row, table[(fineTunedSpeakerRow + 1)...]], axis: 0)

        let fileManager = FileManager.default
        try fileManager.createDirectory(at: directoryURL, withIntermediateDirectories: true)
        if NFKMLXSaveDirectory.placement(of: directoryURL, against: baseDirectoryURL) != .same {
            try copyBaseFiles(of: baseDirectoryURL, to: directoryURL, except: ["config.json", "model.safetensors"])
        }
        // The configuration goes last, so a directory reads as a CustomVoice release only once its weights are.
        try NFKMLXSaveDirectory.replacing(directoryURL.appendingPathComponent("model.safetensors")) {
            try MLX.save(arrays: weights, metadata: ["format": "pt"], url: $0)
        }
        try NFKMLXSaveDirectory.replacing(directoryURL.appendingPathComponent("config.json")) {
            try rewrittenConfig.write(to: $0)
        }
    }

    /// Copies every file of `base` that `directory` does not hold yet, leaving out the names in `rewritten`.
    private static func copyBaseFiles(of baseDirectoryURL: URL, to directoryURL: URL, except rewritten: Set<String>) throws {
        let fileManager = FileManager.default
        let base = baseDirectoryURL.resolvingSymlinksInPath()
        for relative in try fileManager.subpathsOfDirectory(atPath: base.path) {
            let source = base.appendingPathComponent(relative)
            let target = directoryURL.appendingPathComponent(relative)
            if (try fileManager.attributesOfItem(atPath: source.path))[.type] as? FileAttributeType == .typeDirectory {
                try fileManager.createDirectory(at: target, withIntermediateDirectories: true)
            } else if !rewritten.contains(relative), !fileManager.fileExists(atPath: target.path) {
                try NFKMLXSaveDirectory.copyFile(at: source, to: target)
            }
        }
    }
}

extension NFKMLXQwen3TTSNet {

    /// ``predictorLogits(hidden:frames:)`` over codes `[frames, 16]`.
    func predictorLogits(hidden: MLXArray, codes: MLXArray) -> MLXArray {
        let predictor = talker.codePredictor
        let count = codes.dim(0)
        var columns = [hidden.reshaped([count, 1, -1]), talker.model.codecEmbedding(codes[0..., 0 ..< 1])]
        for index in 0 ..< predictor.heads.count - 1 {
            columns.append(predictor.model.codecEmbeddings[index](codes[0..., (index + 1) ..< (index + 2)]))
        }
        let state = predictor.hidden(concatenated(columns, axis: 1), cache: nil)
        let logits = predictor.heads.enumerated().map { head, layer in layer(state[0..., (head + 1) ..< (head + 2)]) }
        return concatenated(logits, axis: 1)
    }
}
