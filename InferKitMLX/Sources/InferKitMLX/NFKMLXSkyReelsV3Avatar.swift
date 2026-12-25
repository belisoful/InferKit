//
//  NFKMLXSkyReelsV3Avatar.swift
//  InferKitMLX
//
//  The SkyReels V3 talking-avatar transformer (SkyworkAI/SkyReels-V3, `skyreels_v3/modules/transformer_a2v.py`): Wan 2.1
//  image-to-video blocks, each followed after its text and image cross-attention by an audio cross-attention in which
//  every latent frame's tokens attend that frame's audio tokens. The audio tokens come from wav2vec2's twelve hidden
//  states in a five-frame window around each video frame, projected to 32 tokens a latent frame (`AudioProjModel`).
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN

/// The geometry of a SkyReels V3 talking-avatar transformer. Defaults are the released 19B.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXSkyReelsV3AvatarConfiguration: Sendable {
    public var dim: Int
    public var inChannels: Int
    public var outChannels: Int
    public var heads: Int
    public var layers: Int
    public var ffnDim: Int
    public var textDim: Int
    public var freqDim: Int
    public var eps: Float
    public var patchSize: [Int]
    /// The CLIP feature width `img_emb` reads.
    public var imageDim: Int
    /// The video frames of audio around each frame (`audio_window`).
    public var audioWindow: Int
    /// The video frames a latent frame stands for (`vae_scale`).
    public var vaeScale: Int
    /// The wav2vec2 hidden states each frame carries (`blocks`) and their width (`channels`).
    public var audioBlocks: Int
    public var audioChannels: Int
    /// The audio projection's hidden width (`intermediate_dim`), its token width (`output_dim`), and its tokens a latent
    /// frame (`context_tokens`).
    public var audioIntermediate: Int
    public var audioOutput: Int
    public var audioTokens: Int
    /// Whether the audio tokens are layer-normalized (`norm_output_audio`) and the visual stream before the audio
    /// attention (`norm_input_visual`).
    public var normalizesAudioOutput: Bool
    public var normalizesVisualInput: Bool

    public init(dim: Int = 5120, inChannels: Int = 36, outChannels: Int = 16, heads: Int = 40, layers: Int = 40,
                ffnDim: Int = 13824, textDim: Int = 4096, freqDim: Int = 256, eps: Float = 1e-6,
                patchSize: [Int] = [1, 2, 2], imageDim: Int = 1280, audioWindow: Int = 5, vaeScale: Int = 4,
                audioBlocks: Int = 12, audioChannels: Int = 768, audioIntermediate: Int = 512, audioOutput: Int = 768,
                audioTokens: Int = 32, normalizesAudioOutput: Bool = true, normalizesVisualInput: Bool = true) {
        self.dim = dim
        self.inChannels = inChannels
        self.outChannels = outChannels
        self.heads = heads
        self.layers = layers
        self.ffnDim = ffnDim
        self.textDim = textDim
        self.freqDim = freqDim
        self.eps = eps
        self.patchSize = patchSize
        self.imageDim = imageDim
        self.audioWindow = audioWindow
        self.vaeScale = vaeScale
        self.audioBlocks = audioBlocks
        self.audioChannels = audioChannels
        self.audioIntermediate = audioIntermediate
        self.audioOutput = audioOutput
        self.audioTokens = audioTokens
        self.normalizesAudioOutput = normalizesAudioOutput
        self.normalizesVisualInput = normalizesVisualInput
    }

    public var headDim: Int { dim / heads }

    /// The audio windows a later latent frame reads (`seq_len_vf`): the first frame's leading half, one centre frame of
    /// each middle frame, and the last frame's trailing half.
    var laterWindows: Int { audioWindow + vaeScale - 1 }

    /// The geometry the Wan-Dancer building blocks read.
    var blockGeometry: NFKMLXWanDancerConfiguration {
        NFKMLXWanDancerConfiguration(dim: dim, inChannels: inChannels, outChannels: outChannels, heads: heads, layers: layers,
                                     ffnDim: ffnDim, textDim: textDim, freqDim: freqDim, eps: eps, patchSize: patchSize,
                                     imageDim: imageDim)
    }

    /// The geometry a release's `config.json` states: the original `WanModel` keys and, where given, the audio keys
    /// (`audio_window`, `intermediate_dim`, `output_dim`, `context_tokens`, `vae_scale`, `norm_input_visual`,
    /// `norm_output_audio`) and `text_dim`; the rest are the released values. A configuration other than `i2v` is
    /// refused, as the reference refuses it.
    public static func reading(_ url: URL) throws -> NFKMLXSkyReelsV3AvatarConfiguration {
        let json = try NFKMLXWanRelease.json(url)
        guard (json["model_type"] as? String ?? "i2v") == "i2v" else {
            throw NFKMLXError.unsupportedConfiguration("a SkyReels V3 talking-avatar transformer is an i2v WanModel")
        }
        func int(_ key: String, _ fallback: Int) -> Int { (json[key] as? NSNumber)?.intValue ?? fallback }
        func bool(_ key: String, _ fallback: Bool) -> Bool { (json[key] as? NSNumber)?.boolValue ?? fallback }
        let base = NFKMLXSkyReelsV3AvatarConfiguration()
        return NFKMLXSkyReelsV3AvatarConfiguration(
            dim: int("dim", base.dim), inChannels: int("in_dim", base.inChannels), outChannels: int("out_dim", base.outChannels),
            heads: int("num_heads", base.heads), layers: int("num_layers", base.layers), ffnDim: int("ffn_dim", base.ffnDim),
            textDim: int("text_dim", base.textDim), freqDim: int("freq_dim", base.freqDim),
            eps: (json["eps"] as? NSNumber)?.floatValue ?? base.eps, audioWindow: int("audio_window", base.audioWindow),
            vaeScale: int("vae_scale", base.vaeScale), audioIntermediate: int("intermediate_dim", base.audioIntermediate),
            audioOutput: int("output_dim", base.audioOutput), audioTokens: int("context_tokens", base.audioTokens),
            normalizesAudioOutput: bool("norm_output_audio", base.normalizesAudioOutput),
            normalizesVisualInput: bool("norm_input_visual", base.normalizesVisualInput))
    }
}

/// The audio projection (`AudioProjModel`): each latent frame's wav2vec2 windows flattened, projected through three
/// ReLU-separated linear layers to `audioTokens` tokens of `audioOutput` width, and layer-normalized.
final class NFKSkyReelsV3AudioProjection: Module {
    @ModuleInfo(key: "proj1") var proj1: Linear
    @ModuleInfo(key: "proj1_vf") var proj1Later: Linear
    @ModuleInfo(key: "proj2") var proj2: Linear
    @ModuleInfo(key: "proj3") var proj3: Linear
    @ModuleInfo(key: "norm") var norm: LayerNorm?

    let tokens: Int
    let width: Int

    init(_ c: NFKMLXSkyReelsV3AvatarConfiguration) {
        let perWindow = c.audioBlocks * c.audioChannels
        _proj1.wrappedValue = NFKTrainingLinear(c.audioWindow * perWindow, c.audioIntermediate)
        _proj1Later.wrappedValue = NFKTrainingLinear(c.laterWindows * perWindow, c.audioIntermediate)
        _proj2.wrappedValue = NFKTrainingLinear(c.audioIntermediate, c.audioIntermediate)
        _proj3.wrappedValue = NFKTrainingLinear(c.audioIntermediate, c.audioTokens * c.audioOutput)
        _norm.wrappedValue = c.normalizesAudioOutput ? NFKLayerNorm(dimensions: c.audioOutput) : nil
        tokens = c.audioTokens
        width = c.audioOutput
    }

    /// `first` `[1, window·blocks·channels]` and `later` `[F' − 1, laterWindows·blocks·channels]` → `[F', tokens, width]`.
    func callAsFunction(first: MLXArray, later: MLXArray) -> MLXArray {
        let projected = concatenated([relu(proj1(first)), relu(proj1Later(later))], axis: 0)
        let tokens = proj3(relu(proj2(projected))).reshaped([projected.dim(0), self.tokens, width])
        return norm.map { $0(tokens) } ?? tokens
    }
}

/// The audio cross-attention of one person (`SingleStreamAttention`): each latent frame's visual tokens query that
/// frame's audio tokens, with no query or key norm.
final class NFKSkyReelsV3AudioAttention: Module {
    @ModuleInfo(key: "q_linear") var qLinear: Linear
    @ModuleInfo(key: "kv_linear") var kvLinear: Linear
    @ModuleInfo(key: "proj") var proj: Linear

    let heads: Int

    init(_ c: NFKMLXSkyReelsV3AvatarConfiguration) {
        heads = c.heads
        _qLinear.wrappedValue = NFKTrainingLinear(c.dim, c.dim)
        _kvLinear.wrappedValue = NFKTrainingLinear(c.audioOutput, 2 * c.dim)
        _proj.wrappedValue = NFKTrainingLinear(c.dim, c.dim)
    }

    /// `x` `[F'·S, dim]` over `audio` `[F', tokens, width]`.
    func callAsFunction(_ x: MLXArray, audio: MLXArray) -> MLXArray {
        let frames = audio.dim(0), perFrame = x.dim(0) / frames, dim = x.dim(1), headDim = dim / heads
        let query = qLinear(x).reshaped([frames, perFrame, heads, headDim]).transposed(0, 2, 1, 3)
        let kv = kvLinear(audio).reshaped([frames, audio.dim(1), 2, heads, headDim])
        let key = kv[0..., 0..., 0].transposed(0, 2, 1, 3), value = kv[0..., 0..., 1].transposed(0, 2, 1, 3)
        let attended = NFKReferenceRounding.flashAttention(queries: query, keys: key, values: value,
                                                           scale: 1 / sqrt(Float(headDim)), mask: nil)
        return proj(attended.transposed(0, 2, 1, 3).reshaped([x.dim(0), dim]))
    }
}

/// A talking-avatar block: a Wan 2.1 image-to-video block in the original layout with the audio cross-attention after
/// the text and image cross-attention.
final class NFKSkyReelsV3AvatarBlock: Module {
    @ModuleInfo(key: "self_attn") var selfAttn: NFKWanDancerAttention
    @ModuleInfo(key: "cross_attn") var crossAttn: NFKWanDancerAttention
    @ModuleInfo(key: "norm3") var norm3: LayerNorm
    @ModuleInfo(key: "ffn") var ffn: [Module]                              // [Linear, marker, Linear]
    @ParameterInfo(key: "modulation") var modulation: MLXArray
    @ModuleInfo(key: "audio_cross_attn") var audioCrossAttn: NFKSkyReelsV3AudioAttention
    @ModuleInfo(key: "norm_x") var normX: LayerNorm?

    let norm1: LayerNorm
    let norm2: LayerNorm

    init(_ c: NFKMLXSkyReelsV3AvatarConfiguration) {
        _selfAttn.wrappedValue = NFKWanDancerAttention(dim: c.dim, heads: c.heads, eps: c.eps, imageInput: false)
        _crossAttn.wrappedValue = NFKWanDancerAttention(dim: c.dim, heads: c.heads, eps: c.eps, imageInput: true)
        _norm3.wrappedValue = NFKLayerNorm(dimensions: c.dim, eps: c.eps)
        _ffn.wrappedValue = [NFKTrainingLinear(c.dim, c.ffnDim), Module(), NFKTrainingLinear(c.ffnDim, c.dim)]
        _modulation.wrappedValue = MLXArray.zeros([1, 6, c.dim])
        _audioCrossAttn.wrappedValue = NFKSkyReelsV3AudioAttention(c)
        _normX.wrappedValue = c.normalizesVisualInput ? NFKLayerNorm(dimensions: c.dim, eps: c.eps) : nil
        norm1 = LayerNorm(dimensions: c.dim, eps: c.eps, affine: false)
        norm2 = LayerNorm(dimensions: c.dim, eps: c.eps, affine: false)
    }

    /// `x` `[N, dim]`, `context` `[257 + L, dim]`, `timeModulation` `[6, dim]`, `audio` `[F', tokens, width]`.
    func callAsFunction(_ x: MLXArray, context: MLXArray, timeModulation: MLXArray, cos c: MLXArray, sin s: MLXArray,
                        audio: MLXArray) -> MLXArray {
        let rows = modulation[0].asType(timeModulation.dtype) + timeModulation
        func row(_ i: Int) -> MLXArray { rows[i].reshaped([1, -1]) }
        var h = x + row(2) * selfAttn.selfAttention(norm1(x) * (1 + row(1)) + row(0), cos: c, sin: s)
        h = h + crossAttn.crossAttention(norm3(h), context: context)
        h = h + audioCrossAttn(normX.map { $0(h) } ?? h, audio: audio)
        let fed = (ffn[2] as! Linear)(NFKReferenceRounding.geluTanh((ffn[0] as! Linear)(norm2(h) * (1 + row(4)) + row(3))))
        return h + row(5) * fed
    }
}

/// The conditions of one talking-avatar pass beside the noisy latent.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXSkyReelsV3AvatarInputs {
    /// The mask and the condition clip's latents, `[4 + 16, F', h, w]` (`y`).
    public var condition: MLXArray
    /// The CLIP features of the condition's first frame, `[257, imageDim]` (`clip_fea`).
    public var imageFeatures: MLXArray
    /// The wav2vec2 windows of each video frame, `[F, audioWindow, audioBlocks, audioChannels]`, `F = 4·(F' − 1) + 1`.
    public var audio: MLXArray

    public init(condition: MLXArray, imageFeatures: MLXArray, audio: MLXArray) {
        self.condition = condition
        self.imageFeatures = imageFeatures
        self.audio = audio
    }
}

/// The SkyReels V3 talking-avatar transformer.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXSkyReelsV3AvatarNet: Module {
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv3d
    @ModuleInfo(key: "text_embedding") var textEmbedding: [Module]         // [Linear, marker, Linear]
    @ModuleInfo(key: "time_embedding") var timeEmbedding: [Module]         // [Linear, marker, Linear]
    @ModuleInfo(key: "time_projection") var timeProjection: [Module]       // [marker, Linear]
    @ModuleInfo(key: "blocks") var blocks: [NFKSkyReelsV3AvatarBlock]
    @ModuleInfo(key: "head") var head: NFKWanDancerHead
    @ModuleInfo(key: "img_emb") var imageEmbedding: NFKWanDancerImageProjection
    @ModuleInfo(key: "audio_proj") var audioProjection: NFKSkyReelsV3AudioProjection

    public let configuration: NFKMLXSkyReelsV3AvatarConfiguration
    /// The blocks left in the release and read in their turn on every pass, where the load streams them.
    var layerStream: NFKMLXLayerStream?
    /// Whether a block's activations are recomputed in the backward pass. Introduced in InferKit 0.4.0.
    public var recomputesBlocksInBackward = false

    /// The rows of the rotary tables (`rope_params(1024, …)`).
    static let ropeRows = 1024

    public init(_ c: NFKMLXSkyReelsV3AvatarConfiguration) {
        configuration = c
        let patch = IntOrTriple(c.patchSize)
        _patchEmbedding.wrappedValue = Conv3d(inputChannels: c.inChannels, outputChannels: c.dim, kernelSize: patch, stride: patch)
        _textEmbedding.wrappedValue = [NFKTrainingLinear(c.textDim, c.dim), Module(), NFKTrainingLinear(c.dim, c.dim)]
        _timeEmbedding.wrappedValue = [NFKTrainingLinear(c.freqDim, c.dim), Module(), NFKTrainingLinear(c.dim, c.dim)]
        _timeProjection.wrappedValue = [Module(), NFKTrainingLinear(c.dim, 6 * c.dim)]
        _blocks.wrappedValue = (0 ..< c.layers).map { _ in NFKSkyReelsV3AvatarBlock(c) }
        _head.wrappedValue = NFKWanDancerHead(c.blockGeometry)
        _imageEmbedding.wrappedValue = NFKWanDancerImageProjection(input: c.imageDim, output: c.dim)
        _audioProjection.wrappedValue = NFKSkyReelsV3AudioProjection(c)
    }

    /// The timestep embedding `[1, dim]` and the block modulation `[6, dim]` of `t`, its sinusoid formed in float64 and
    /// rounded to `dtype` (`sinusoidal_embedding_1d(...).to(patch_embedding.weight.dtype)`).
    func timeEmbedded(_ t: Double, dtype: DType) -> (embedding: MLXArray, modulation: MLXArray) {
        let half = configuration.freqDim / 2
        let frequencies = (0 ..< half).map { pow(10000.0, -Double($0) / Double(half)) }
        let sinusoid = frequencies.map { Float(cos(t * $0)) } + frequencies.map { Float(sin(t * $0)) }
        let x = MLXArray(sinusoid).reshaped([1, -1]).asType(dtype)
        let embedding = (timeEmbedding[2] as! Linear)(NFKReferenceRounding.silu((timeEmbedding[0] as! Linear)(x)))
        let modulation = (timeProjection[1] as! Linear)(NFKReferenceRounding.silu(embedding))
        return (embedding, modulation.reshaped([6, configuration.dim]))
    }

    /// The rotary tables `cos`/`sin` `[f·h·w, headDim / 2]` of a patch grid, the angles formed in float64.
    func ropeTables(frames f: Int, height h: Int, width w: Int) -> (cos: MLXArray, sin: MLXArray) {
        let d = configuration.headDim
        let frameTable = NFKMLXWanDancerNet.axisTable(d - 2 * (d / 3), rows: f)
        let sideTable = NFKMLXWanDancerNet.axisTable(d / 3, rows: Swift.max(h, w))
        var cosines = [Float](), sines = [Float]()
        cosines.reserveCapacity(f * h * w * d / 2)
        sines.reserveCapacity(f * h * w * d / 2)
        for fi in 0 ..< f {
            for hi in 0 ..< h {
                for wi in 0 ..< w {
                    for value in frameTable[fi] + sideTable[hi] + sideTable[wi] {
                        cosines.append(Float(value.re))
                        sines.append(Float(value.im))
                    }
                }
            }
        }
        return (MLXArray(cosines).reshaped([f * h * w, d / 2]), MLXArray(sines).reshaped([f * h * w, d / 2]))
    }

    /// The audio tokens `[F', tokens, width]` of a clip's per-frame windows `[F, window, blocks, channels]`: the first
    /// frame's whole window, then for each later latent frame of `vaeScale` video frames the first frame's leading
    /// `window / 2 + 1` windows, one centre window of each middle frame, and the last frame's trailing half.
    func audioTokens(_ audio: MLXArray, dtype: DType) -> MLXArray {
        let c = configuration
        let windows = audio.asType(dtype)
        let latentFrames = (windows.dim(0) - 1) / c.vaeScale + 1, middle = c.audioWindow / 2
        let first = windows[0 ..< 1].reshaped([1, -1])
        guard latentFrames > 1 else {
            return audioProjection(first: first, later: MLXArray.zeros([0, c.laterWindows * c.audioBlocks * c.audioChannels],
                                                                        dtype: dtype))
        }
        let later = windows[1...].reshaped([latentFrames - 1, c.vaeScale, c.audioWindow, c.audioBlocks, c.audioChannels])
        let spans = concatenated([later[0..., 0, 0 ...  middle], later[0..., 1 ..< (c.vaeScale - 1), middle],
                                  later[0..., c.vaeScale - 1, middle...]], axis: 1)
        return audioProjection(first: first, later: spans.reshaped([latentFrames - 1, -1]))
    }

    /// The velocity of the latent `x` `[16, F', h, w]` at timestep `t` beside `inputs`; `text` `[L, textDim]`.
    public func callAsFunction(_ x: MLXArray, text: MLXArray, t: Double, inputs: NFKMLXSkyReelsV3AvatarInputs) -> MLXArray {
        let c = configuration
        let dtype = x.dtype
        let (embedding, timeModulation) = timeEmbedded(t, dtype: dtype)
        let embeddedText = (textEmbedding[2] as! Linear)(NFKReferenceRounding.geluTanh(
            (textEmbedding[0] as! Linear)(text.asType(dtype))))
        let context = concatenated([imageEmbedding(inputs.imageFeatures.asType(dtype)), embeddedText], axis: 0)
        let audio = audioTokens(inputs.audio, dtype: dtype)
        let frames = x.dim(1), height = x.dim(2), width = x.dim(3)
        let ph = c.patchSize[1], pw = c.patchSize[2], hh = height / ph, ww = width / pw
        let input = concatenated([x, inputs.condition.asType(dtype)], axis: 0)
        var hidden = patchEmbedding(input.transposed(1, 2, 3, 0).expandedDimensions(axis: 0)).reshaped([-1, c.dim])
        let (cosT, sinT) = ropeTables(frames: frames, height: hh, width: ww)

        for (blockIndex, block) in blocks.enumerated() {
            let run = { (y: MLXArray) -> MLXArray in
                block(y, context: context, timeModulation: timeModulation, cos: cosT, sin: sinT, audio: audio)
            }
            let current = hidden
            guard let output = NFKMLXLayerStream.run(layerStream, layer: block, index: blockIndex, {
                recomputesBlocksInBackward && layerStream == nil
                    ? NFKMLXCustomFunction.recomputed(block) { [run($0[0])] }([current])[0] : run(current)
            }, keeping: { [$0] }) else {
                continue
            }
            hidden = output
        }

        let out = head(hidden, embedding: embedding)
        let pt = c.patchSize[0], oc = c.outChannels
        return out.reshaped([frames / pt, hh, ww, pt, ph, pw, oc]).transposed(6, 0, 3, 1, 4, 2, 5)
            .reshaped([oc, frames, height, width])
    }

    /// Throws the first failed read of a streamed block, and clears it so the next pass reads every block again.
    func verifyStream() throws {
        guard let stream = layerStream, let failure = stream.readFailure else { return }
        stream.clearFailure()
        throw failure
    }

    /// Loads a release's transformer (its `config.json` and safetensors shards) into `net`, every name as released.
    /// Weights ``NFKMLXWeights/save(_:extraArrays:to:)`` wrote load as stored.
    static func loadWeights(into net: NFKMLXSkyReelsV3AvatarNet, fromDirectory directory: URL,
                            precision: NFKMLXWeightPrecision = .float32) throws {
        let transposes = try NFKMLXReleaseWeights.needsConvTranspose(inDirectory: directory)
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, transform: {
            transposes ? NFKMLXWanDancerNet.adapted(key: $0, value: $1) : ($0, $1)
        })
        try NFKMLXWeights.apply(arrays, to: net, verifyShapes: true)
    }
}
