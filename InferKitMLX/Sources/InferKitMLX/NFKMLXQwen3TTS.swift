//
//  NFKMLXQwen3TTS.swift
//  InferKitMLX
//
//  Qwen3-TTS 12 Hz (Alibaba Qwen, Apache-2.0). A Qwen3 decoder, the talker, reads text embeddings summed
//  with codec embeddings and predicts each frame's first codebook; a five-layer code predictor fills the
//  other fifteen from the talker's hidden state; the 12 Hz speech tokenizer (`NFKMLXQwen3TTSCodec`)
//  renders the codes at 24 kHz. Base releases clone a voice through an ECAPA-TDNN speaker encoder,
//  CustomVoice releases name one of their speakers, and VoiceDesign releases describe a voice in text.
//  Reference: QwenLM/Qwen3-TTS @022e286b.
//

import Foundation
import MLX
import MLXFast
import MLXNN

// MARK: - Configuration

/// The task a Qwen3-TTS release is built for, its `tts_model_type`. Introduced in InferKit 0.4.0.
@objc public enum NFKMLXQwen3TTSVariant: Int, Sendable {
    /// Clones a voice from a reference clip (`base`).
    case base
    /// Speaks as one of the release's named speakers (`custom_voice`).
    case customVoice
    /// Speaks in a voice an instruction describes (`voice_design`).
    case voiceDesign
}

/// The geometry of the Base releases' ECAPA-TDNN speaker encoder, `speaker_encoder_config`.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXQwen3TTSSpeakerEncoderConfiguration: Sendable, Equatable {
    /// The x-vector's width, the talker's width (`enc_dim`).
    public var width = 1024
    public var melBands = 128
    public var channels = [512, 512, 512, 512, 1536]
    public var kernelSizes = [5, 3, 3, 3, 1]
    public var dilations = [1, 2, 3, 4, 1]
    public var attentionChannels = 128
    public var res2netScale = 8
    public var excitationChannels = 128

    public init() {}

    static func configuration(_ object: [String: Any]) -> NFKMLXQwen3TTSSpeakerEncoderConfiguration {
        var c = NFKMLXQwen3TTSSpeakerEncoderConfiguration()
        func int(_ key: String) -> Int? { (object[key] as? NSNumber)?.intValue }
        func ints(_ key: String) -> [Int]? { (object[key] as? [NSNumber])?.map(\.intValue) }
        c.width = int("enc_dim") ?? c.width
        c.melBands = int("mel_dim") ?? c.melBands
        c.channels = ints("enc_channels") ?? c.channels
        c.kernelSizes = ints("enc_kernel_sizes") ?? c.kernelSizes
        c.dilations = ints("enc_dilations") ?? c.dilations
        c.attentionChannels = int("enc_attention_channels") ?? c.attentionChannels
        c.res2netScale = int("enc_res2net_scale") ?? c.res2netScale
        c.excitationChannels = int("enc_se_channels") ?? c.excitationChannels
        return c
    }
}

/// The geometry and the control vocabulary of a Qwen3-TTS release, read from its `config.json`.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXQwen3TTSConfiguration: Sendable {
    /// The release's task.
    public var variant: NFKMLXQwen3TTSVariant = .base
    /// The release's size tag, `tts_model_size` (`0b6`, `1b7`).
    public var modelSize = ""
    /// The talker decoder. Its vocabulary is the codec vocabulary (`vocab_size`, 3072).
    public var talker = NFKMLXLanguageConfiguration(vocabularySize: 3072, tiesWordEmbeddings: false)
    /// The code predictor decoder. Its vocabulary is one codebook (2048).
    public var codePredictor = NFKMLXLanguageConfiguration(hiddenSize: 1024, layerCount: 5, vocabularySize: 2048,
                                                           tiesWordEmbeddings: false)
    /// The codebooks per frame.
    public var codebookCount = 16
    /// The text vocabulary and the width of its embedding, which `text_projection` maps to the talker's.
    public var textVocabularySize = 151_936
    public var textHiddenSize = 2048
    /// The speaker encoder, or nil for a release without one.
    public var speakerEncoder: NFKMLXQwen3TTSSpeakerEncoderConfiguration?

    /// The text-side markers.
    public var imStartToken: Int32 = 151_644
    public var imEndToken: Int32 = 151_645
    public var assistantToken: Int32 = 77_091
    public var ttsBosToken: Int32 = 151_672
    public var ttsEosToken: Int32 = 151_673
    public var ttsPadToken: Int32 = 151_671

    /// The codec-side markers.
    public var codecPad: Int32 = 2148
    public var codecBos: Int32 = 2149
    public var codecEos: Int32 = 2150
    public var codecThink: Int32 = 2154
    public var codecNoThink: Int32 = 2155
    public var codecThinkBos: Int32 = 2156
    public var codecThinkEos: Int32 = 2157

    /// The codec id of each language, by its lowercase name.
    public var languages: [String: Int32] = [:]
    /// The codec id of each named speaker, by its lowercase name.
    public var speakers: [String: Int32] = [:]
    /// The dialect (a key of ``languages``) each named speaker speaks Chinese in, where it has one.
    public var speakerDialects: [String: String] = [:]

    public init() {}

    /// Whether the release reads an instruction: CustomVoice above 0.6B and VoiceDesign, as the reference's
    /// wrapper passes one. Its 0.6B CustomVoice path drops the instruction, and its voice-clone path takes none.
    public var readsInstruction: Bool {
        switch variant {
        case .base: return false
        case .customVoice: return modelSize != "0b6"
        case .voiceDesign: return true
        }
    }

    /// Reads a release's `config.json`. Introduced in InferKit 0.4.0.
    public static func configuration(contentsOf url: URL) throws -> NFKMLXQwen3TTSConfiguration {
        try configuration(data: try Data(contentsOf: url))
    }

    /// Reads the contents of a release's `config.json`. Introduced in InferKit 0.4.0.
    public static func configuration(data: Data) throws -> NFKMLXQwen3TTSConfiguration {
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let talker = json["talker_config"] as? [String: Any],
              let predictor = talker["code_predictor_config"] as? [String: Any] else {
            throw NFKMLXError.weightsMismatch("the configuration is not a Qwen3-TTS configuration")
        }
        if let tokenizer = json["tokenizer_type"] as? String, tokenizer != "qwen3_tts_tokenizer_12hz" {
            throw NFKMLXError.unsupportedConfiguration("the loader reads the 12 Hz speech tokenizer, not \(tokenizer)")
        }
        var configuration = NFKMLXQwen3TTSConfiguration()
        switch json["tts_model_type"] as? String {
        case "base": configuration.variant = .base
        case "custom_voice": configuration.variant = .customVoice
        case "voice_design": configuration.variant = .voiceDesign
        default:
            throw NFKMLXError.unsupportedConfiguration("an unknown tts_model_type \(json["tts_model_type"] ?? "nil")")
        }
        configuration.modelSize = (json["tts_model_size"] as? String) ?? ""
        configuration.talker = decoder(talker)
        configuration.codePredictor = decoder(predictor)
        func int(_ object: [String: Any], _ key: String) -> Int? { (object[key] as? NSNumber)?.intValue }
        configuration.codebookCount = int(talker, "num_code_groups") ?? configuration.codebookCount
        configuration.textVocabularySize = int(talker, "text_vocab_size") ?? configuration.textVocabularySize
        configuration.textHiddenSize = int(talker, "text_hidden_size") ?? configuration.textHiddenSize
        if configuration.variant == .base {
            configuration.speakerEncoder = .configuration((json["speaker_encoder_config"] as? [String: Any]) ?? [:])
        }
        func id(_ object: [String: Any], _ key: String, _ fallback: Int32) -> Int32 {
            int(object, key).map(Int32.init) ?? fallback
        }
        configuration.imStartToken = id(json, "im_start_token_id", configuration.imStartToken)
        configuration.imEndToken = id(json, "im_end_token_id", configuration.imEndToken)
        configuration.assistantToken = id(json, "assistant_token_id", configuration.assistantToken)
        configuration.ttsBosToken = id(json, "tts_bos_token_id", configuration.ttsBosToken)
        configuration.ttsEosToken = id(json, "tts_eos_token_id", configuration.ttsEosToken)
        configuration.ttsPadToken = id(json, "tts_pad_token_id", configuration.ttsPadToken)
        configuration.codecPad = id(talker, "codec_pad_id", configuration.codecPad)
        configuration.codecBos = id(talker, "codec_bos_id", configuration.codecBos)
        configuration.codecEos = id(talker, "codec_eos_token_id", configuration.codecEos)
        configuration.codecThink = id(talker, "codec_think_id", configuration.codecThink)
        configuration.codecNoThink = id(talker, "codec_nothink_id", configuration.codecNoThink)
        configuration.codecThinkBos = id(talker, "codec_think_bos_id", configuration.codecThinkBos)
        configuration.codecThinkEos = id(talker, "codec_think_eos_id", configuration.codecThinkEos)
        func ids(_ key: String) -> [String: Int32] {
            ((talker[key] as? [String: Any]) ?? [:]).reduce(into: [:]) { result, entry in
                if let value = (entry.value as? NSNumber)?.intValue { result[entry.key.lowercased()] = Int32(value) }
            }
        }
        configuration.languages = ids("codec_language_id")
        configuration.speakers = ids("spk_id")
        configuration.speakerDialects = ((talker["spk_is_dialect"] as? [String: Any]) ?? [:])
            .reduce(into: [:]) { result, entry in
                if let dialect = entry.value as? String { result[entry.key.lowercased()] = dialect.lowercased() }
            }
        if let scaling = talker["rope_scaling"] as? [String: Any],
           let type = (scaling["rope_type"] ?? scaling["type"]) as? String, type != "default" {
            throw NFKMLXError.unsupportedConfiguration("the talker reads default rotary positions only, not \(type)")
        }
        return configuration
    }

    /// A decoder's geometry from its configuration object. The talker's multimodal rotary sections need
    /// no reading: its three position rows are always equal, which makes the sections one 1-D rotary.
    static func decoder(_ object: [String: Any]) -> NFKMLXLanguageConfiguration {
        func int(_ key: String, _ fallback: Int) -> Int { (object[key] as? NSNumber)?.intValue ?? fallback }
        func float(_ key: String, _ fallback: Float) -> Float { (object[key] as? NSNumber)?.floatValue ?? fallback }
        var c = NFKMLXLanguageConfiguration(
            hiddenSize: int("hidden_size", 1024), layerCount: int("num_hidden_layers", 28),
            headCount: int("num_attention_heads", 16), keyValueHeadCount: int("num_key_value_heads", 8),
            headDimensions: int("head_dim", 128), intermediateSize: int("intermediate_size", 3072),
            vocabularySize: int("vocab_size", 3072), ropeTheta: float("rope_theta", 1_000_000),
            rmsEpsilon: float("rms_norm_eps", 1e-6), tiesWordEmbeddings: false, normalizesQueryAndKey: true,
            attentionBias: (object["attention_bias"] as? Bool) ?? false)
        c.modelType = object["model_type"] as? String
        return c
    }
}

// MARK: - The talker

/// `text_projection`: `fc2(silu(fc1(x)))`, the text embedding's width to the talker's.
final class NFKQwen3TTSTextProjection: Module {
    @ModuleInfo(key: "linear_fc1") var first: Linear
    @ModuleInfo(key: "linear_fc2") var second: Linear

    init(input: Int, output: Int) {
        _first.wrappedValue = NFKTrainingLinear(input, input)
        _second.wrappedValue = NFKTrainingLinear(input, output)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { second(NFKReferenceRounding.silu(first(x))) }
}

final class NFKQwen3TTSTalkerCore: Module {
    @ModuleInfo(key: "text_embedding") var textEmbedding: Embedding
    @ModuleInfo(key: "codec_embedding") var codecEmbedding: Embedding
    @ModuleInfo(key: "layers") var layers: [NFKLMBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ c: NFKMLXQwen3TTSConfiguration) {
        _textEmbedding.wrappedValue = Embedding(embeddingCount: c.textVocabularySize, dimensions: c.textHiddenSize)
        _codecEmbedding.wrappedValue = Embedding(embeddingCount: c.talker.vocabularySize, dimensions: c.talker.hiddenSize)
        _layers.wrappedValue = (0 ..< c.talker.layerCount).map { NFKLMBlock(c.talker, layer: $0) }
        _norm.wrappedValue = NFKLMFloat32WeightRMSNorm.make(c.talker)
    }
}

final class NFKQwen3TTSCodePredictorCore: Module {
    @ModuleInfo(key: "codec_embedding") var codecEmbeddings: [Embedding]
    @ModuleInfo(key: "layers") var layers: [NFKLMBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm

    init(_ c: NFKMLXQwen3TTSConfiguration) {
        _codecEmbeddings.wrappedValue = (1 ..< c.codebookCount).map { _ in
            Embedding(embeddingCount: c.codePredictor.vocabularySize, dimensions: c.talker.hiddenSize)
        }
        _layers.wrappedValue = (0 ..< c.codePredictor.layerCount).map { NFKLMBlock(c.codePredictor, layer: $0) }
        _norm.wrappedValue = NFKLMFloat32WeightRMSNorm.make(c.codePredictor)
    }
}

/// The code predictor: from the talker's hidden state and the frame's first code, the other codebooks
/// one at a time, each through its own head. Its embedding tables have the talker's width, and a
/// projection maps them to its own where the widths differ.
public final class NFKMLXQwen3TTSCodePredictor: Module {
    @ModuleInfo(key: "model") var model: NFKQwen3TTSCodePredictorCore
    @ModuleInfo(key: "lm_head") var heads: [Linear]
    @ModuleInfo(key: "small_to_mtp_projection") var projection: Linear?

    let configuration: NFKMLXLanguageConfiguration

    init(_ c: NFKMLXQwen3TTSConfiguration) {
        configuration = c.codePredictor
        _model.wrappedValue = NFKQwen3TTSCodePredictorCore(c)
        _heads.wrappedValue = (1 ..< c.codebookCount).map { _ in
            NFKTrainingLinear(c.codePredictor.hiddenSize, c.codePredictor.vocabularySize, bias: false)
        }
        _projection.wrappedValue = c.codePredictor.hiddenSize == c.talker.hiddenSize
            ? nil : NFKTrainingLinear(c.talker.hiddenSize, c.codePredictor.hiddenSize)
    }

    func projected(_ x: MLXArray) -> MLXArray { projection.map { $0(x) } ?? x }

    /// The post-norm hidden states of talker-width `embeddings [B, L, talker]`, continuing `cache`.
    func hidden(_ embeddings: MLXArray, cache: NFKMLXKeyValueCache?) -> MLXArray {
        let x = projected(embeddings)
        let length = x.dim(1)
        let mask: MLXArray? = length > 1
            ? NFKMLXLanguageNet.causalMask(length, offset: cache?.maskCacheLength ?? 0) : nil
        var hidden = x
        for (index, layer) in model.layers.enumerated() {
            hidden = layer(hidden, mask: mask, cache: cache, layer: index, maskIsCausal: true)
        }
        cache?.advance(by: length)
        return model.norm(hidden)
    }
}

/// The talker: text and codec embeddings, the Qwen3 stack, the first codebook's head, and the code
/// predictor.
public final class NFKMLXQwen3TTSTalker: Module {
    @ModuleInfo(key: "model") var model: NFKQwen3TTSTalkerCore
    @ModuleInfo(key: "text_projection") var textProjection: NFKQwen3TTSTextProjection
    @ModuleInfo(key: "codec_head") var codecHead: Linear
    @ModuleInfo(key: "code_predictor") public var codePredictor: NFKMLXQwen3TTSCodePredictor

    init(_ c: NFKMLXQwen3TTSConfiguration) {
        _model.wrappedValue = NFKQwen3TTSTalkerCore(c)
        _textProjection.wrappedValue = NFKQwen3TTSTextProjection(input: c.textHiddenSize, output: c.talker.hiddenSize)
        _codecHead.wrappedValue = NFKTrainingLinear(c.talker.hiddenSize, c.talker.vocabularySize, bias: false)
        _codePredictor.wrappedValue = NFKMLXQwen3TTSCodePredictor(c)
    }

    /// `text_projection(text_embedding(tokens))`, `[1, n, talker]`.
    func text(_ tokens: [Int32]) -> MLXArray {
        textProjection(model.textEmbedding(MLXArray(tokens).reshaped([1, -1])))
    }

    /// The talker's codec embedding of `codes`, `[1, n, talker]`.
    func codec(_ codes: [Int32]) -> MLXArray {
        model.codecEmbedding(MLXArray(codes).reshaped([1, -1]))
    }

    /// A frame's embedding: the talker's table on the first code, the predictor's tables on the rest,
    /// summed into one `[1, 1, talker]` position.
    func frame(_ codes: [Int32]) -> MLXArray {
        var parts = [codec([codes[0]])]
        for (index, code) in codes.dropFirst().enumerated() {
            parts.append(codePredictor.model.codecEmbeddings[index](MLXArray([code]).reshaped([1, 1])))
        }
        return concatenated(parts, axis: 1).sum(axis: 1, keepDims: true)
    }

    /// The post-norm hidden states of `embeddings [B, L, talker]`, continuing `cache`.
    func hidden(_ embeddings: MLXArray, cache: NFKMLXKeyValueCache?) -> MLXArray {
        let length = embeddings.dim(1)
        let mask: MLXArray? = length > 1
            ? NFKMLXLanguageNet.causalMask(length, offset: cache?.maskCacheLength ?? 0) : nil
        var hidden = embeddings
        for (index, layer) in model.layers.enumerated() {
            hidden = layer(hidden, mask: mask, cache: cache, layer: index, maskIsCausal: true)
        }
        cache?.advance(by: length)
        return model.norm(hidden)
    }
}

// MARK: - The speaker encoder

/// `x [B, T, C]` reflected by `pad` frames on each side, the edge frame not repeated: PyTorch's
/// `padding="same"` with `padding_mode="reflect"` for an odd kernel.
func nfkQwen3TTSReflected(_ x: MLXArray, pad: Int) -> MLXArray {
    guard pad > 0 else { return x }
    let length = x.dim(1)
    var indices = (1 ... pad).reversed().map { Int32($0) }
    indices += (0 ..< length).map { Int32($0) }
    indices += (0 ..< pad).map { Int32(length - 2 - $0) }
    return take(x, MLXArray(indices), axis: 1)
}

/// A time-delay block: the reflect-padded convolution, then ReLU.
final class NFKQwen3TTSTimeDelay: Module {
    @ModuleInfo(key: "conv") var conv: Conv1d
    let pad: Int

    init(_ inChannels: Int, _ outChannels: Int, kernelSize: Int, dilation: Int) {
        pad = dilation * (kernelSize - 1) / 2
        _conv.wrappedValue = NFKConv1d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: kernelSize,
                                    padding: 0, dilation: dilation)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { relu(conv(nfkQwen3TTSReflected(x, pad: pad))) }
}

final class NFKQwen3TTSRes2Net: Module {
    @ModuleInfo(key: "blocks") var blocks: [NFKQwen3TTSTimeDelay]
    let scale: Int

    init(channels: Int, scale: Int, kernelSize: Int, dilation: Int) {
        self.scale = scale
        _blocks.wrappedValue = (1 ..< scale).map { _ in
            NFKQwen3TTSTimeDelay(channels / scale, channels / scale, kernelSize: kernelSize, dilation: dilation)
        }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let parts = split(x, parts: scale, axis: 2)
        var outputs = [parts[0]]
        var previous = parts[0]
        for index in 1 ..< scale {
            previous = blocks[index - 1](index == 1 ? parts[index] : parts[index] + previous)
            outputs.append(previous)
        }
        return concatenated(outputs, axis: 2)
    }
}

final class NFKQwen3TTSSqueezeExcitation: Module {
    @ModuleInfo(key: "conv1") var squeeze: Conv1d
    @ModuleInfo(key: "conv2") var excite: Conv1d

    init(channels: Int, bottleneck: Int) {
        _squeeze.wrappedValue = NFKConv1d(inputChannels: channels, outputChannels: bottleneck, kernelSize: 1)
        _excite.wrappedValue = NFKConv1d(inputChannels: bottleneck, outputChannels: channels, kernelSize: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x * NFKReferenceRounding.sigmoid(excite(relu(squeeze(NFKReferenceRounding.mean(x, axis: 1)))))
    }
}

final class NFKQwen3TTSSERes2NetBlock: Module {
    @ModuleInfo(key: "tdnn1") var first: NFKQwen3TTSTimeDelay
    @ModuleInfo(key: "res2net_block") var res2net: NFKQwen3TTSRes2Net
    @ModuleInfo(key: "tdnn2") var second: NFKQwen3TTSTimeDelay
    @ModuleInfo(key: "se_block") var excitation: NFKQwen3TTSSqueezeExcitation

    init(input: Int, output: Int, scale: Int, bottleneck: Int, kernelSize: Int, dilation: Int) {
        _first.wrappedValue = NFKQwen3TTSTimeDelay(input, output, kernelSize: 1, dilation: 1)
        _res2net.wrappedValue = NFKQwen3TTSRes2Net(channels: output, scale: scale, kernelSize: kernelSize,
                                                   dilation: dilation)
        _second.wrappedValue = NFKQwen3TTSTimeDelay(output, output, kernelSize: 1, dilation: 1)
        _excitation.wrappedValue = NFKQwen3TTSSqueezeExcitation(channels: output, bottleneck: bottleneck)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { x + excitation(second(res2net(first(x)))) }
}

/// Attentive statistics pooling: the utterance mean and deviation condition a softmax over time, whose
/// weighted mean and deviation are the pooled statistics.
final class NFKQwen3TTSStatisticsPooling: Module {
    @ModuleInfo(key: "tdnn") var timeDelay: NFKQwen3TTSTimeDelay
    @ModuleInfo(key: "conv") var conv: Conv1d

    init(channels: Int, attentionChannels: Int) {
        _timeDelay.wrappedValue = NFKQwen3TTSTimeDelay(channels * 3, attentionChannels, kernelSize: 1, dilation: 1)
        _conv.wrappedValue = NFKConv1d(inputChannels: attentionChannels, outputChannels: channels, kernelSize: 1)
    }

    /// The weighted mean and deviation over time. Each sum accumulates in float32 and rounds once, as torch
    /// sums a half-precision tensor.
    static func statistics(_ x: MLXArray, weights: MLXArray) -> (mean: MLXArray, deviation: MLXArray) {
        func total(_ terms: MLXArray) -> MLXArray { terms.asType(.float32).sum(axis: 1, keepDims: true).asType(x.dtype) }
        let mean = total(weights * x)
        let variance = total(weights * (x - mean).square())
        return (mean, NFKReferenceRounding.wide(maximum(variance, MLXArray(Float(1e-12)).asType(x.dtype))) { sqrt($0) })
    }

    /// `x [B, T, C]` → `[B, 1, 2C]`. The uniform weight is the reference's `mask / mask.sum()`: the frame
    /// count rounded to `x`'s type, then its reciprocal rounded.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let length = MLXArray(Float(x.dim(1))).asType(x.dtype).item(Float.self)
        let uniform = MLXArray(1 / length).asType(x.dtype)
        let (mean, deviation) = Self.statistics(x, weights: uniform)
        let context = concatenated([x, broadcast(mean, to: x.shape), broadcast(deviation, to: x.shape)], axis: 2)
        let activated = NFKReferenceRounding.wide(timeDelay(context)) { tanh($0) }
        let attention = softmax(conv(activated), axis: 1, precise: true)
        let (pooledMean, pooledDeviation) = Self.statistics(x, weights: attention)
        return concatenated([pooledMean, pooledDeviation], axis: 2)
    }
}

/// The ECAPA-TDNN speaker encoder of the Base releases: a 128-band log mel `[B, T, 128]` → an x-vector
/// `[B, width]`, which the talker reads in place of a speaker's codec embedding. Introduced in InferKit 0.4.0.
public final class NFKMLXQwen3TTSSpeakerEncoder: Module {
    @ModuleInfo(key: "input_block") var inputBlock: NFKQwen3TTSTimeDelay
    @ModuleInfo(key: "blocks") var blocks: [NFKQwen3TTSSERes2NetBlock]
    @ModuleInfo(key: "mfa") var aggregation: NFKQwen3TTSTimeDelay
    @ModuleInfo(key: "asp") var pooling: NFKQwen3TTSStatisticsPooling
    @ModuleInfo(key: "fc") var output: Conv1d

    public init(_ c: NFKMLXQwen3TTSSpeakerEncoderConfiguration = .init()) {
        let (melBands, channels, kernelSizes, dilations) = (c.melBands, c.channels, c.kernelSizes, c.dilations)
        let (attentionChannels, res2netScale, bottleneck, width) = (c.attentionChannels, c.res2netScale,
                                                                    c.excitationChannels, c.width)
        _inputBlock.wrappedValue = NFKQwen3TTSTimeDelay(melBands, channels[0], kernelSize: kernelSizes[0],
                                                        dilation: dilations[0])
        _blocks.wrappedValue = (1 ..< channels.count - 1).map { index in
            NFKQwen3TTSSERes2NetBlock(input: channels[index - 1], output: channels[index], scale: res2netScale,
                                      bottleneck: bottleneck, kernelSize: kernelSizes[index], dilation: dilations[index])
        }
        let last = channels[channels.count - 1]
        _aggregation.wrappedValue = NFKQwen3TTSTimeDelay(last, last, kernelSize: kernelSizes.last!, dilation: dilations.last!)
        _pooling.wrappedValue = NFKQwen3TTSStatisticsPooling(channels: last, attentionChannels: attentionChannels)
        _output.wrappedValue = NFKConv1d(inputChannels: last * 2, outputChannels: width, kernelSize: 1)
    }

    /// `mel [B, T, 128]` → `[B, width]`. Introduced in InferKit 0.4.0.
    public func callAsFunction(_ mel: MLXArray) -> MLXArray {
        var hidden = inputBlock(mel)
        var collected = [MLXArray]()
        for block in blocks {
            hidden = block(hidden)
            collected.append(hidden)
        }
        let pooled = pooling(aggregation(concatenated(collected, axis: 2)))
        return output(pooled)[0..., 0]
    }
}

/// The speaker encoder's front end: 24 kHz audio reflect-padded by 384 on each side, a 1024-point
/// transform at hop 256 under a periodic Hann window, magnitude `sqrt(power + 1e-9)`, a 128-band Slaney
/// bank to 12 kHz, and `log(max(x, 1e-5))`. Returns `[frames, 128]`. Introduced in InferKit 0.4.0.
public enum NFKMLXQwen3TTSSpeakerMel {
    public static let sampleRate = 24_000
    static let fftSize = 1024
    static let hop = 256
    static let bands = 128

    public static func features(_ samples: [Float]) -> MLXArray {
        let pad = (fftSize - hop) / 2
        var padded = [Float]()
        padded.reserveCapacity(samples.count + 2 * pad)
        for index in stride(from: pad, through: 1, by: -1) { padded.append(samples[index]) }
        padded.append(contentsOf: samples)
        for index in 0 ..< pad { padded.append(samples[samples.count - 2 - index]) }
        let window = (0 ..< fftSize).map { 0.5 - 0.5 * cosf(2 * .pi * Float($0) / Float(fftSize)) }
        let frames = 1 + (padded.count - fftSize) / hop
        var framed = [Float](repeating: 0, count: frames * fftSize)
        for frame in 0 ..< frames {
            for index in 0 ..< fftSize { framed[frame * fftSize + index] = padded[frame * hop + index] * window[index] }
        }
        let spectrum = rfft(framed.withUnsafeBufferPointer { MLXArray($0, [frames, fftSize]) }, axis: 1)
        let power = spectrum.realPart() * spectrum.realPart() + spectrum.imaginaryPart() * spectrum.imaginaryPart()
        let filters = NFKMLXMel.melFilters(sampleRate: sampleRate, bins: fftSize / 2 + 1, nMels: bands,
                                           fMaximum: Float(sampleRate / 2))
        return log(maximum(sqrt(power + 1e-9).matmul(filters), MLXArray(Float(1e-5))))
    }
}

// MARK: - The network

/// The Qwen3-TTS network of one release: the talker with its code predictor, and the Base releases'
/// speaker encoder. The speech tokenizer is ``NFKMLXQwen3TTSCodec``. Introduced in InferKit 0.4.0.
public final class NFKMLXQwen3TTSNet: Module {
    @ModuleInfo(key: "talker") public var talker: NFKMLXQwen3TTSTalker
    @ModuleInfo(key: "speaker_encoder") public var speakerEncoder: NFKMLXQwen3TTSSpeakerEncoder?

    /// The geometry the network was built at.
    public let configuration: NFKMLXQwen3TTSConfiguration

    public init(_ configuration: NFKMLXQwen3TTSConfiguration) {
        self.configuration = configuration
        _talker.wrappedValue = NFKMLXQwen3TTSTalker(configuration)
        _speakerEncoder.wrappedValue = configuration.speakerEncoder.map { NFKMLXQwen3TTSSpeakerEncoder($0) }
    }

    /// The release's keys in this module tree: the speaker encoder's first block is `input_block` and its
    /// others are `blocks.0…`, and every convolution is laid out as MLX reads it.
    static func sanitized(_ weights: [String: MLXArray]) -> [(String, MLXArray)] {
        weights.map { key, value in
            var name = key
            if name.hasPrefix("speaker_encoder.blocks.") {
                var parts = name.split(separator: ".").map(String.init)
                if let index = Int(parts[2]) {
                    if index == 0 {
                        parts.replaceSubrange(1 ... 2, with: ["input_block"])
                    } else {
                        parts[2] = String(index - 1)
                    }
                }
                name = parts.joined(separator: ".")
            }
            if name.hasPrefix("speaker_encoder."), value.ndim == 3 {
                return (name, value.transposed(0, 2, 1))
            }
            return (name, value)
        }
    }
}
