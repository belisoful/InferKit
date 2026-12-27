//
//  NFKMLXQwen3TTSCodec.swift
//  InferKitMLX
//
//  The 12 Hz speech tokenizer of Qwen3-TTS (`speech_tokenizer/` in each release): sixteen codebooks of
//  2048 entries per 1920-sample frame of 24 kHz audio. The encoder is Mimi's (SEANet, an 8-layer
//  transformer, a stride-2 downsample, and a split residual quantizer), read with the shipped Mimi
//  modules. The decoder sums the codebooks, runs a causal convolution and an 8-layer sliding-window
//  transformer, doubles the rate twice through ConvNeXt blocks, and renders the waveform through four
//  SnakeBeta upsampling stages.
//

import Foundation
import MLX
import MLXFast
import MLXNN

/// The geometry of the 12 Hz tokenizer's decoder, read from `speech_tokenizer/config.json`
/// (`decoder_config`). Introduced in InferKit 0.4.0.
public struct NFKMLXQwen3TTSCodecConfiguration: Sendable, Equatable {
    /// The codebooks a frame carries; the first is the semantic one.
    public var codebookCount = 16
    /// The entries per codebook.
    public var codebookSize = 2048
    /// The width the quantizer's projections produce (`codebook_dim`); each codebook is half of it.
    public var codebookDimension = 512
    /// The width between the input convolution and the upsampling stages (`latent_dim`).
    public var latentDimension = 1024
    /// The transformer's width.
    public var hiddenSize = 512
    /// The transformer's feed-forward width.
    public var intermediateSize = 1024
    /// The transformer's layers.
    public var layerCount = 8
    /// The transformer's attention heads; keys and values take as many.
    public var headCount = 16
    /// The width of one head.
    public var headDimension = 64
    /// The rotary base.
    public var ropeTheta: Float = 10_000
    /// The RMS normalization epsilon.
    public var rmsEpsilon: Float = 1e-5
    /// The keys a query reaches, itself included.
    public var slidingWindow = 72
    /// The rate the two ConvNeXt stages multiply by.
    public var upsamplingRatios = [2, 2]
    /// The rate each SnakeBeta stage multiplies by.
    public var upsampleRates = [8, 5, 4, 3]
    /// The channels entering the first SnakeBeta stage; each stage halves them.
    public var decoderDimension = 1536

    public init() {}

    /// The output samples one frame decodes to.
    public var samplesPerFrame: Int { (upsamplingRatios + upsampleRates).reduce(1, *) }

    /// The decoder geometry `speech_tokenizer/config.json` states. Introduced in InferKit 0.4.0.
    public static func configuration(contentsOf url: URL) throws -> NFKMLXQwen3TTSCodecConfiguration {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let decoder = json["decoder_config"] as? [String: Any] else {
            throw NFKMLXError.weightsMismatch("\(url.lastPathComponent) has no decoder_config")
        }
        var configuration = NFKMLXQwen3TTSCodecConfiguration()
        func int(_ key: String) -> Int? { (decoder[key] as? NSNumber)?.intValue }
        func float(_ key: String) -> Float? { (decoder[key] as? NSNumber)?.floatValue }
        configuration.codebookCount = int("num_quantizers") ?? configuration.codebookCount
        configuration.codebookSize = int("codebook_size") ?? configuration.codebookSize
        configuration.codebookDimension = int("codebook_dim") ?? configuration.codebookDimension
        configuration.latentDimension = int("latent_dim") ?? configuration.latentDimension
        configuration.hiddenSize = int("hidden_size") ?? configuration.hiddenSize
        configuration.intermediateSize = int("intermediate_size") ?? configuration.intermediateSize
        configuration.layerCount = int("num_hidden_layers") ?? configuration.layerCount
        configuration.headCount = int("num_attention_heads") ?? configuration.headCount
        configuration.headDimension = int("head_dim") ?? configuration.headDimension
        configuration.ropeTheta = float("rope_theta") ?? configuration.ropeTheta
        configuration.rmsEpsilon = float("rms_norm_eps") ?? configuration.rmsEpsilon
        configuration.slidingWindow = int("sliding_window") ?? configuration.slidingWindow
        configuration.upsamplingRatios = (decoder["upsampling_ratios"] as? [NSNumber])?.map(\.intValue)
            ?? configuration.upsamplingRatios
        configuration.upsampleRates = (decoder["upsample_rates"] as? [NSNumber])?.map(\.intValue)
            ?? configuration.upsampleRates
        configuration.decoderDimension = int("decoder_dim") ?? configuration.decoderDimension
        if int("num_key_value_heads").map({ $0 != configuration.headCount }) ?? false {
            throw NFKMLXError.unsupportedConfiguration("the 12 Hz decoder reads full multi-head attention only")
        }
        return configuration
    }
}

// MARK: - Causal convolutions

/// A causal convolution: `(kernel − 1) · dilation − stride + 1` zeros on the left and the right padding
/// that completes the last frame, over `[B, T, C]`.
final class NFKQwen3TTSCausalConv: Module {
    @ModuleInfo(key: "conv") var conv: Conv1d
    let stride: Int
    let effectiveKernel: Int

    init(_ inChannels: Int, _ outChannels: Int, kernelSize: Int, dilation: Int = 1, stride: Int = 1,
         groups: Int = 1, bias: Bool = true) {
        self.stride = stride
        effectiveKernel = (kernelSize - 1) * dilation + 1
        _conv.wrappedValue = Conv1d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: kernelSize,
                                    stride: stride, padding: 0, dilation: dilation, groups: groups, bias: bias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let length = x.dim(1)
        let left = effectiveKernel - stride
        let frames = Int((Double(length - effectiveKernel + left) / Double(stride)).rounded(.up))
        let right = frames * stride + effectiveKernel - left - length
        return conv(padded(x, widths: [IntOrPair(0), IntOrPair((left, right)), IntOrPair(0)]))
    }
}

/// A transposed convolution trimmed of its last `kernel − stride` samples, so `T` frames become `T · stride`.
final class NFKQwen3TTSCausalTransposedConv: Module {
    @ModuleInfo(key: "conv") var conv: ConvTransposed1d
    let trim: Int

    init(_ inChannels: Int, _ outChannels: Int, kernelSize: Int, stride: Int) {
        trim = kernelSize - stride
        _conv.wrappedValue = ConvTransposed1d(inputChannels: inChannels, outputChannels: outChannels,
                                              kernelSize: kernelSize, stride: stride)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv(x)
        return trim > 0 ? y[0..., 0 ..< (y.dim(1) - trim)] : y
    }
}

/// A ConvNeXt block: a causal depthwise convolution, a layer norm, a 4× GELU feed-forward, a learned
/// per-channel scale, and the residual.
final class NFKQwen3TTSConvNeXt: Module {
    @ModuleInfo(key: "dwconv") var depthwise: NFKQwen3TTSCausalConv
    @ModuleInfo(key: "norm") var norm: LayerNorm
    @ModuleInfo(key: "pwconv1") var lift: Linear
    @ModuleInfo(key: "pwconv2") var lower: Linear
    @ParameterInfo(key: "gamma") var gamma: MLXArray

    init(_ width: Int) {
        _depthwise.wrappedValue = NFKQwen3TTSCausalConv(width, width, kernelSize: 7, groups: width)
        _norm.wrappedValue = LayerNorm(dimensions: width, eps: 1e-6)
        _lift.wrappedValue = NFKTrainingLinear(width, 4 * width)
        _lower.wrappedValue = NFKTrainingLinear(4 * width, width)
        _gamma.wrappedValue = MLXArray.ones([width]) * 1e-6
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + gamma * lower(NFKReferenceRounding.gelu(lift(norm(depthwise(x)))))
    }
}

/// One ×2 stage: the transposed convolution, then a ConvNeXt block.
final class NFKQwen3TTSUpsampleStage: Module {
    @ModuleInfo(key: "conv") var transposed: NFKQwen3TTSCausalTransposedConv
    @ModuleInfo(key: "block") var block: NFKQwen3TTSConvNeXt

    init(_ width: Int, ratio: Int) {
        _transposed.wrappedValue = NFKQwen3TTSCausalTransposedConv(width, width, kernelSize: ratio, stride: ratio)
        _block.wrappedValue = NFKQwen3TTSConvNeXt(width)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { block(transposed(x)) }
}

/// A residual unit: SnakeBeta, a causal 7-tap dilated convolution, SnakeBeta, a 1-tap convolution.
final class NFKQwen3TTSResidualUnit: Module {
    @ModuleInfo(key: "act1") var firstActivation: NFKLTX2SnakeBeta
    @ModuleInfo(key: "conv1") var dilated: NFKQwen3TTSCausalConv
    @ModuleInfo(key: "act2") var secondActivation: NFKLTX2SnakeBeta
    @ModuleInfo(key: "conv2") var pointwise: NFKQwen3TTSCausalConv

    init(_ width: Int, dilation: Int) {
        _firstActivation.wrappedValue = NFKLTX2SnakeBeta(width)
        _dilated.wrappedValue = NFKQwen3TTSCausalConv(width, width, kernelSize: 7, dilation: dilation)
        _secondActivation.wrappedValue = NFKLTX2SnakeBeta(width)
        _pointwise.wrappedValue = NFKQwen3TTSCausalConv(width, width, kernelSize: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        x + pointwise(secondActivation(dilated(firstActivation(x))))
    }
}

/// One waveform stage: SnakeBeta, a transposed convolution by `rate`, and three residual units at
/// dilations 1, 3, and 9.
final class NFKQwen3TTSWaveformStage: Module {
    @ModuleInfo(key: "snake") var activation: NFKLTX2SnakeBeta
    @ModuleInfo(key: "up") var upsample: NFKQwen3TTSCausalTransposedConv
    @ModuleInfo(key: "units") var units: [NFKQwen3TTSResidualUnit]

    init(input: Int, output: Int, rate: Int) {
        _activation.wrappedValue = NFKLTX2SnakeBeta(input)
        _upsample.wrappedValue = NFKQwen3TTSCausalTransposedConv(input, output, kernelSize: 2 * rate, stride: rate)
        _units.wrappedValue = [1, 3, 9].map { NFKQwen3TTSResidualUnit(output, dilation: $0) }
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        units.reduce(upsample(activation(x))) { $1($0) }
    }
}

// MARK: - The decoder transformer

final class NFKQwen3TTSCodecAttention: Module {
    @ModuleInfo(key: "q_proj") var query: Linear
    @ModuleInfo(key: "k_proj") var key: Linear
    @ModuleInfo(key: "v_proj") var value: Linear
    @ModuleInfo(key: "o_proj") var output: Linear
    let headCount: Int
    let headDimension: Int
    let rope: RoPE

    init(_ c: NFKMLXQwen3TTSCodecConfiguration) {
        headCount = c.headCount
        headDimension = c.headDimension
        let width = c.headCount * c.headDimension
        _query.wrappedValue = NFKTrainingLinear(c.hiddenSize, width, bias: false)
        _key.wrappedValue = NFKTrainingLinear(c.hiddenSize, width, bias: false)
        _value.wrappedValue = NFKTrainingLinear(c.hiddenSize, width, bias: false)
        _output.wrappedValue = NFKTrainingLinear(width, c.hiddenSize, bias: false)
        rope = RoPE(dimensions: c.headDimension, traditional: false, base: c.ropeTheta)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let (b, t) = (x.dim(0), x.dim(1))
        func heads(_ v: MLXArray) -> MLXArray { v.reshaped([b, t, headCount, headDimension]).transposed(0, 2, 1, 3) }
        let q = rope(heads(query(x)))
        let k = rope(heads(key(x)))
        let attended = NFKMLXAttention.scaledDotProductAttention(queries: q, keys: k, values: heads(value(x)),
                                                         scale: pow(Float(headDimension), -0.5), mask: .array(mask))
        return output(attended.transposed(0, 2, 1, 3).reshaped([b, t, -1]))
    }
}

final class NFKQwen3TTSCodecFeedForward: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear

    init(_ c: NFKMLXQwen3TTSCodecConfiguration) {
        _gate.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.intermediateSize, bias: false)
        _up.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.intermediateSize, bias: false)
        _down.wrappedValue = NFKTrainingLinear(c.intermediateSize, c.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
}

final class NFKQwen3TTSLayerScale: Module {
    @ParameterInfo(key: "scale") var scale: MLXArray
    init(_ width: Int) { _scale.wrappedValue = MLXArray.ones([width]) * 0.01 }
    func callAsFunction(_ x: MLXArray) -> MLXArray { scale * x }
}

final class NFKQwen3TTSCodecLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKQwen3TTSCodecAttention
    @ModuleInfo(key: "mlp") var feedForward: NFKQwen3TTSCodecFeedForward
    @ModuleInfo(key: "input_layernorm") var attentionNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var feedForwardNorm: RMSNorm
    @ModuleInfo(key: "self_attn_layer_scale") var attentionScale: NFKQwen3TTSLayerScale
    @ModuleInfo(key: "mlp_layer_scale") var feedForwardScale: NFKQwen3TTSLayerScale

    init(_ c: NFKMLXQwen3TTSCodecConfiguration) {
        _attention.wrappedValue = NFKQwen3TTSCodecAttention(c)
        _feedForward.wrappedValue = NFKQwen3TTSCodecFeedForward(c)
        _attentionNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _feedForwardNorm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _attentionScale.wrappedValue = NFKQwen3TTSLayerScale(c.hiddenSize)
        _feedForwardScale.wrappedValue = NFKQwen3TTSLayerScale(c.hiddenSize)
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let attended = x + attentionScale(attention(attentionNorm(x), mask: mask))
        return attended + feedForwardScale(feedForward(feedForwardNorm(attended)))
    }
}

final class NFKQwen3TTSCodecTransformer: Module {
    @ModuleInfo(key: "input_proj") var inputProjection: Linear
    @ModuleInfo(key: "layers") var layers: [NFKQwen3TTSCodecLayer]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "output_proj") var outputProjection: Linear
    let window: Int

    init(_ c: NFKMLXQwen3TTSCodecConfiguration) {
        window = c.slidingWindow
        _inputProjection.wrappedValue = NFKTrainingLinear(c.latentDimension, c.hiddenSize)
        _layers.wrappedValue = (0 ..< c.layerCount).map { _ in NFKQwen3TTSCodecLayer(c) }
        _norm.wrappedValue = RMSNorm(dimensions: c.hiddenSize, eps: c.rmsEpsilon)
        _outputProjection.wrappedValue = NFKTrainingLinear(c.hiddenSize, c.latentDimension)
    }

    /// The additive mask that lets query `i` reach keys `i − window < j ≤ i`.
    static func slidingMask(_ length: Int, window: Int, dtype: DType) -> MLXArray {
        let indices = (0 ..< length).map { Int32($0) }
        let rows = MLXArray(indices).reshaped([length, 1])
        let columns = MLXArray(indices).reshaped([1, length])
        let visible = (columns .<= rows) .&& ((rows - columns) .< MLXArray(Int32(window)))
        return MLX.where(visible, MLXArray(Float(0)), MLXArray(-Float.infinity)).asType(dtype)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var hidden = inputProjection(x)
        let mask = Self.slidingMask(hidden.dim(1), window: window, dtype: hidden.dtype)
        for layer in layers { hidden = layer(hidden, mask: mask) }
        return outputProjection(norm(hidden))
    }
}

// MARK: - The quantizer's decode

/// One codebook, `embedding_sum / max(cluster_usage, 1e-5)` folded at load into `embedding`.
final class NFKQwen3TTSCodebook: Module {
    @ParameterInfo(key: "embedding") var embedding: MLXArray
    init(size: Int, dimension: Int) { _embedding.wrappedValue = MLXArray.zeros([size, dimension]) }
}

/// A residual quantizer's decode: the codebooks' vectors summed, then the 1×1 output projection.
final class NFKQwen3TTSResidualDecode: Module {
    @ModuleInfo(key: "codebooks") var codebooks: [NFKQwen3TTSCodebook]
    @ModuleInfo(key: "output_proj") var outputProjection: Linear

    init(count: Int, size: Int, dimension: Int, output: Int) {
        _codebooks.wrappedValue = (0 ..< count).map { _ in NFKQwen3TTSCodebook(size: size, dimension: dimension) }
        _outputProjection.wrappedValue = NFKTrainingLinear(dimension, output, bias: false)
    }

    /// `codes [B, count, T]` → `[B, T, output]`.
    func callAsFunction(_ codes: MLXArray) -> MLXArray {
        var summed = codebooks[0].embedding[codes[0..., 0]]
        for index in 1 ..< codebooks.count {
            summed = summed + codebooks[index].embedding[codes[0..., index]]
        }
        return outputProjection(summed)
    }
}

// MARK: - The decoder

/// The 12 Hz tokenizer's decoder: codes `[B, 16, T]` → a 24 kHz waveform `[B, T · 1920]` in `[−1, 1]`.
/// Introduced in InferKit 0.4.0.
public final class NFKMLXQwen3TTSCodecDecoder: Module {
    @ModuleInfo(key: "semantic") var semantic: NFKQwen3TTSResidualDecode
    @ModuleInfo(key: "acoustic") var acoustic: NFKQwen3TTSResidualDecode
    @ModuleInfo(key: "pre_conv") var inputConvolution: NFKQwen3TTSCausalConv
    @ModuleInfo(key: "pre_transformer") var transformer: NFKQwen3TTSCodecTransformer
    @ModuleInfo(key: "upsample") var upsample: [NFKQwen3TTSUpsampleStage]
    @ModuleInfo(key: "decoder_in") var waveformInput: NFKQwen3TTSCausalConv
    @ModuleInfo(key: "stages") var stages: [NFKQwen3TTSWaveformStage]
    @ModuleInfo(key: "snake_out") var outputActivation: NFKLTX2SnakeBeta
    @ModuleInfo(key: "decoder_out") var waveformOutput: NFKQwen3TTSCausalConv

    /// The geometry the decoder was built at.
    public let configuration: NFKMLXQwen3TTSCodecConfiguration

    public init(_ c: NFKMLXQwen3TTSCodecConfiguration = .init()) {
        configuration = c
        let half = c.codebookDimension / 2
        _semantic.wrappedValue = NFKQwen3TTSResidualDecode(count: 1, size: c.codebookSize, dimension: half,
                                                           output: c.codebookDimension)
        _acoustic.wrappedValue = NFKQwen3TTSResidualDecode(count: c.codebookCount - 1, size: c.codebookSize,
                                                           dimension: half, output: c.codebookDimension)
        _inputConvolution.wrappedValue = NFKQwen3TTSCausalConv(c.codebookDimension, c.latentDimension, kernelSize: 3)
        _transformer.wrappedValue = NFKQwen3TTSCodecTransformer(c)
        _upsample.wrappedValue = c.upsamplingRatios.map { NFKQwen3TTSUpsampleStage(c.latentDimension, ratio: $0) }
        _waveformInput.wrappedValue = NFKQwen3TTSCausalConv(c.latentDimension, c.decoderDimension, kernelSize: 7)
        _stages.wrappedValue = c.upsampleRates.enumerated().map { index, rate in
            NFKQwen3TTSWaveformStage(input: c.decoderDimension >> index, output: c.decoderDimension >> (index + 1),
                                     rate: rate)
        }
        let last = c.decoderDimension >> c.upsampleRates.count
        _outputActivation.wrappedValue = NFKLTX2SnakeBeta(last)
        _waveformOutput.wrappedValue = NFKQwen3TTSCausalConv(last, 1, kernelSize: 7)
    }

    /// The latent `[B, T, latent]` the transformer produces from `codes [B, 16, T]`.
    func latent(_ codes: MLXArray) -> MLXArray {
        let summed = semantic(codes[0..., 0 ..< 1]) + acoustic(codes[0..., 1...])
        return transformer(inputConvolution(summed))
    }

    /// Decodes `codes [B, 16, T]` in one pass. Introduced in InferKit 0.4.0.
    public func callAsFunction(_ codes: MLXArray) -> MLXArray {
        var hidden = latent(codes)
        for stage in upsample { hidden = stage(hidden) }
        hidden = waveformInput(hidden)
        for stage in stages { hidden = stage(hidden) }
        return clip(waveformOutput(outputActivation(hidden))[0..., 0..., 0], min: -1, max: 1)
    }

    /// Decodes `codes [B, 16, T]` in chunks of `chunk` frames, each preceded by up to `context` frames of
    /// the previous chunk whose samples are dropped, as the reference's `chunked_decode` does. The
    /// transformer's window reaches 72 frames, so a decode longer than one chunk depends on this split.
    /// Introduced in InferKit 0.4.0.
    public func chunkedDecode(_ codes: MLXArray, chunk: Int = 300, context: Int = 25) -> MLXArray {
        let frames = codes.dim(2)
        let samples = configuration.samplesPerFrame
        var parts = [MLXArray]()
        var start = 0
        while start < frames {
            let end = min(start + chunk, frames)
            let lead = start - context > 0 ? context : start
            let waveform = self(codes[0..., 0..., (start - lead) ..< end])
            parts.append(waveform[0..., (lead * samples)...])
            eval(parts.last!)
            start = end
        }
        return concatenated(parts, axis: 1)
    }

    /// Renames the release's `decoder.` keys to this module tree, folds each codebook's usage into its
    /// vectors, and lays every convolution out as MLX reads it. The quantizers' `input_proj`s encode and are unused.
    static func sanitized(_ weights: [String: MLXArray], configuration c: NFKMLXQwen3TTSCodecConfiguration)
        -> [(String, MLXArray)] {
        var usages = [String: MLXArray]()
        for (key, value) in weights where key.hasSuffix("._codebook.cluster_usage") {
            usages[String(key.dropLast(".cluster_usage".count))] = value
        }
        var result = [(String, MLXArray)]()
        for (fullKey, value) in weights {
            guard fullKey.hasPrefix("decoder.") else { continue }
            var key = String(fullKey.dropFirst("decoder.".count))
            if key.hasSuffix(".cluster_usage") || (key.hasPrefix("quantizer.") && key.contains(".input_proj.")) { continue }
            if key.hasSuffix("._codebook.embedding_sum") {
                let base = String(fullKey.dropLast(".embedding_sum".count))
                guard let usage = usages[base] else { continue }
                let folded = value / maximum(usage, MLXArray(Float(1e-5))).reshaped([-1, 1])
                key = key.replacingOccurrences(of: "quantizer.rvq_first.vq.layers.", with: "semantic.codebooks.")
                    .replacingOccurrences(of: "quantizer.rvq_rest.vq.layers.", with: "acoustic.codebooks.")
                    .replacingOccurrences(of: "._codebook.embedding_sum", with: ".embedding")
                result.append((key, folded))
                continue
            }
            if key.hasPrefix("quantizer.rvq_first.output_proj.") || key.hasPrefix("quantizer.rvq_rest.output_proj.") {
                key = key.replacingOccurrences(of: "quantizer.rvq_first.", with: "semantic.")
                    .replacingOccurrences(of: "quantizer.rvq_rest.", with: "acoustic.")
                result.append((key, value.squeezed(axis: 2)))
                continue
            }
            key = renamedStage(key, stageCount: c.upsampleRates.count)
            let transposed = key.hasSuffix(".up.conv.weight")
                || (key.hasPrefix("upsample.") && key.hasSuffix(".conv.conv.weight"))
            if transposed {
                result.append((key, value.transposed(1, 2, 0)))
            } else if value.ndim == 3 {
                result.append((key, value.transposed(0, 2, 1)))
            } else {
                result.append((key, value))
            }
        }
        return result
    }

    /// `upsample.i.0` / `.1` → `upsample.i.conv` / `.block`; `decoder.0` → `decoder_in`; `decoder.1…n` →
    /// `stages.0…n−1` with `block.0` / `block.1` / `block.2…4` → `snake` / `up` / `units.0…2`; then the
    /// closing activation and convolution.
    static func renamedStage(_ key: String, stageCount: Int) -> String {
        var parts = key.split(separator: ".").map(String.init)
        if parts.first == "upsample", parts.count > 2 {
            parts[2] = parts[2] == "0" ? "conv" : "block"
            return parts.joined(separator: ".")
        }
        guard parts.first == "decoder", parts.count > 1, let index = Int(parts[1]) else { return key }
        if index == 0 {
            return (["decoder_in"] + parts[2...]).joined(separator: ".")
        }
        if index == stageCount + 1 {
            return (["snake_out"] + parts[2...]).joined(separator: ".")
        }
        if index == stageCount + 2 {
            return (["decoder_out"] + parts[2...]).joined(separator: ".")
        }
        guard parts.count > 3, parts[2] == "block", let slot = Int(parts[3]) else { return key }
        let rest = Array(parts[4...])
        let head = ["stages", String(index - 1)]
        switch slot {
        case 0: return (head + ["snake"] + rest).joined(separator: ".")
        case 1: return (head + ["up"] + rest).joined(separator: ".")
        default: return (head + ["units", String(slot - 2)] + rest).joined(separator: ".")
        }
    }
}

// MARK: - The encoder

/// The 12 Hz tokenizer's encoder: Mimi's SEANet, its transformer with full causal attention, the stride-2
/// downsample, and the first sixteen codebooks of its split quantizer. A 24 kHz waveform `[B, N]` encodes
/// to codes `[B, 16, ⌈N / 1920⌉]`. Introduced in InferKit 0.4.0.
public final class NFKMLXQwen3TTSCodecEncoder: Module {
    @ModuleInfo(key: "encoder") var encoder: NFKMimiEncoder
    @ModuleInfo(key: "encoder_transformer") var transformer: NFKMimiTransformer
    @ModuleInfo(key: "downsample") var downsample: NFKMimiConv1d
    @ModuleInfo(key: "quantizer") var quantizer: NFKMimiSplitResidualVectorQuantizer
    let samplesPerFrame: Int

    /// `codebookCount` is the codes kept per frame, the release's `encoder_valid_num_quantizers`.
    public init(codebookCount: Int = 16, samplesPerFrame: Int = 1920) {
        var mimi = NFKMLXMimiConfiguration()
        mimi.numQuantizers = codebookCount
        // The reference builds the encoder's mask with `create_causal_mask`, so the configured 250-frame
        // window never applies.
        mimi.slidingWindow = Int(Int32.max)
        self.samplesPerFrame = samplesPerFrame
        _encoder.wrappedValue = NFKMimiEncoder(mimi)
        _transformer.wrappedValue = NFKMimiTransformer(mimi)
        _downsample.wrappedValue = NFKMimiConv1d(mimi.hiddenSize, mimi.hiddenSize, kernelSize: 4, stride: 2,
                                                 bias: false, edgePad: true)
        _quantizer.wrappedValue = NFKMimiSplitResidualVectorQuantizer(mimi)
    }

    /// Encodes `samples [B, N]` at 24 kHz to codes `[B, 16, ⌈N / 1920⌉]`. Introduced in InferKit 0.4.0.
    public func callAsFunction(_ samples: MLXArray) -> MLXArray {
        let x = samples.reshaped([samples.dim(0), samples.dim(1), 1])
        let latent = downsample(transformer(encoder(x)))
        let codes = quantizer.encode(latent)
        let frames = (samples.dim(1) + samplesPerFrame - 1) / samplesPerFrame
        return codes[0..., 0..., 0 ..< min(frames, codes.dim(2))]
    }

    /// The release's `encoder.` keys mapped as the Mimi loader maps them, without the codebooks past
    /// `codebookCount` and the `initialized` flags.
    static func sanitized(_ weights: [String: MLXArray], codebookCount: Int) -> [(String, MLXArray)] {
        var usages = [String: MLXArray]()
        for (key, value) in weights where key.hasSuffix(".cluster_usage") { usages[key] = value }
        let acousticLimit = codebookCount - 1
        var result = [(String, MLXArray)]()
        for (fullKey, value) in weights {
            guard fullKey.hasPrefix("encoder.") else { continue }
            let key = String(fullKey.dropFirst("encoder.".count))
            if key.hasSuffix(".initialized") || key.hasSuffix(".cluster_usage") { continue }
            if key.hasPrefix("quantizer.acoustic_residual_vector_quantizer.layers."),
               let layer = Int(key.split(separator: ".")[3]), layer >= acousticLimit {
                continue
            }
            if key.hasSuffix(".embed_sum") {
                let base = String(fullKey.dropLast(".embed_sum".count))
                guard let usage = usages[base + ".cluster_usage"] else { continue }
                let embed = value / maximum(usage, MLXArray(Float(1e-5))).reshaped([-1, 1])
                result.append((String(key.dropLast(".embed_sum".count)) + ".embed", embed))
            } else if key.hasSuffix("input_proj.weight") || key.hasSuffix("output_proj.weight") {
                result.append((key, value.squeezed(axis: 2)))
            } else if value.ndim == 3 {
                result.append((key, value.transposed(0, 2, 1)))
            } else {
                result.append((key, value))
            }
        }
        return result
    }
}

// MARK: - The tokenizer

/// The 12 Hz speech tokenizer: the encoder Base needs for a reference clip, and the decoder every variant
/// renders through. Introduced in InferKit 0.4.0.
public final class NFKMLXQwen3TTSCodec: Module {
    @ModuleInfo(key: "encoder") public var encoder: NFKMLXQwen3TTSCodecEncoder
    @ModuleInfo(key: "decoder") public var decoder: NFKMLXQwen3TTSCodecDecoder

    /// The audio rate the codec reads and writes.
    public let sampleRate = 24_000

    public init(_ configuration: NFKMLXQwen3TTSCodecConfiguration = .init()) {
        _encoder.wrappedValue = NFKMLXQwen3TTSCodecEncoder(codebookCount: configuration.codebookCount,
                                                           samplesPerFrame: configuration.samplesPerFrame)
        _decoder.wrappedValue = NFKMLXQwen3TTSCodecDecoder(configuration)
    }

    /// Loads `speech_tokenizer/` (its `config.json` and `model.safetensors`) at float32, as stored.
    /// Introduced in InferKit 0.4.0.
    public static func load(directoryURL: URL) throws -> NFKMLXQwen3TTSCodec {
        let configuration = try NFKMLXQwen3TTSCodecConfiguration.configuration(
            contentsOf: directoryURL.appendingPathComponent("config.json"))
        let codec = NFKMLXQwen3TTSCodec(configuration)
        let weights = try NFKMLXWeights.materializedCheckpoint(url: directoryURL.appendingPathComponent("model.safetensors"))
            .arrays.mapValues { $0.asType(.float32) }
        try codec.load(weights)
        return codec
    }

    /// Places release-layout weights (`encoder.…`, `decoder.…`).
    func load(_ weights: [String: MLXArray]) throws {
        let configuration = decoder.configuration
        let mapped = NFKMLXQwen3TTSCodecEncoder.sanitized(weights, codebookCount: configuration.codebookCount)
            .map { ("encoder." + $0.0, $0.1) }
            + NFKMLXQwen3TTSCodecDecoder.sanitized(weights, configuration: configuration).map { ("decoder." + $0.0, $0.1) }
        try NFKMLXWeights.apply(mapped, to: self)
        eval(self)
    }
}
