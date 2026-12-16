//
//  NFKMLXFlux3Transformer.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXFast
import MLXNN

// The FLUX 3 Image Klein transformer (`Flux3Transformer2DModel`, Black Forest Labs).
//
// Three token modes share one sequence: the noisy image tokens, the clean reference-image tokens, and the
// text. Each mode first runs through its own stack of mode blocks, which attend only within that mode.
// The modes then join as `[text, image, references]` for the single blocks, and only the image tokens
// reach the output layers. Every block is one parallel block: a modulated LayerNorm feeds both a
// self-attention and a SwiGLU feed-forward, and one gate scales their sum into the residual.
//
// The modulation is per token. The image tokens take the flow timestep, and the text and reference tokens
// take timestep 0. Each mode has two modulation heads, one read by its mode blocks and one by the single
// blocks. A step-distilled release (`flow_map`) also embeds the timestep the step lands on and adds that
// embedding to every mode's timestep embedding.

/// FLUX 3 transformer geometry. Defaults are the released FLUX 3 Image Klein (5.55B).
public struct NFKMLXFlux3Configuration: Sendable {
    public var inChannels: Int
    public var conditionInChannels: Int
    public var numLayers: Int
    public var numSingleLayers: Int
    public var attentionHeadDim: Int
    public var numAttentionHeads: Int
    public var jointAttentionDim: Int
    public var timestepChannels: Int
    public var mlpRatio: Float
    public var axesDimsRope: [Int]
    public var ropeTheta: Float
    public var eps: Float
    /// Whether the release is a flow map (the step-distilled FLUX 3 Image Klein): it carries a second
    /// timestep embedder for the timestep each step lands on, and every forward takes that timestep.
    public var flowMap: Bool

    public init(inChannels: Int = 128, conditionInChannels: Int = 128, numLayers: Int = 5,
                numSingleLayers: Int = 28, attentionHeadDim: Int = 128, numAttentionHeads: Int = 24,
                jointAttentionDim: Int = 20480, timestepChannels: Int = 256, mlpRatio: Float = 3.0,
                axesDimsRope: [Int] = [32, 32, 32, 32], ropeTheta: Float = 10000, eps: Float = 1e-6,
                flowMap: Bool = false) {
        self.inChannels = inChannels
        self.conditionInChannels = conditionInChannels
        self.numLayers = numLayers
        self.numSingleLayers = numSingleLayers
        self.attentionHeadDim = attentionHeadDim
        self.numAttentionHeads = numAttentionHeads
        self.jointAttentionDim = jointAttentionDim
        self.timestepChannels = timestepChannels
        self.mlpRatio = mlpRatio
        self.axesDimsRope = axesDimsRope
        self.ropeTheta = ropeTheta
        self.eps = eps
        self.flowMap = flowMap
    }

    /// FLUX 3 Image Klein Base (`black-forest-labs/flux-3-image-klein-base`), sampled with
    /// classifier-free guidance.
    public static let kleinBase = NFKMLXFlux3Configuration()

    /// FLUX 3 Image Klein (`black-forest-labs/flux-3-image-klein`), the step-distilled flow map.
    public static let klein = NFKMLXFlux3Configuration(flowMap: true)

    /// A tiny random configuration for reference parity: two mode blocks, two single blocks, two heads
    /// of eight, the four-axis rope, and the flow-map embedder (the larger surface).
    public static let tiny = NFKMLXFlux3Configuration(
        inChannels: 8, conditionInChannels: 8, numLayers: 2, numSingleLayers: 2, attentionHeadDim: 8,
        numAttentionHeads: 2, jointAttentionDim: 24, timestepChannels: 16, axesDimsRope: [2, 2, 2, 2],
        flowMap: true)

    var innerDim: Int { numAttentionHeads * attentionHeadDim }
    var mlpHiddenDim: Int { Int(Float(innerDim) * mlpRatio) }
}

/// One modulation head: a bias-free projection of the activated timestep embedding to shift, scale, and
/// gate. The caller applies the SiLU once per mode, and both of a mode's heads read the result.
final class NFKFlux3Modulation: Module {
    @ModuleInfo(key: "linear") var linear: Linear

    init(dim: Int) { _linear.wrappedValue = NFKTrainingLinear(dim, dim * 3, bias: false) }

    func callAsFunction(_ activated: MLXArray) -> MLXArray { linear(activated) }
}

/// A mode's three modulation heads, keyed as the release keys them.
final class NFKFlux3ModeModulations: Module {
    @ModuleInfo(key: "image") var image: NFKFlux3Modulation
    @ModuleInfo(key: "image_cond") var imageCondition: NFKFlux3Modulation
    @ModuleInfo(key: "txt") var text: NFKFlux3Modulation

    init(dim: Int) {
        _image.wrappedValue = NFKFlux3Modulation(dim: dim)
        _imageCondition.wrappedValue = NFKFlux3Modulation(dim: dim)
        _text.wrappedValue = NFKFlux3Modulation(dim: dim)
    }
}

/// The two image-mode input projections, keyed as the release keys them.
final class NFKFlux3Embedders: Module {
    @ModuleInfo(key: "image") var image: Linear
    @ModuleInfo(key: "image_cond") var imageCondition: Linear

    init(inChannels: Int, conditionInChannels: Int, dim: Int) {
        _image.wrappedValue = NFKTrainingLinear(inChannels, dim, bias: false)
        _imageCondition.wrappedValue = NFKTrainingLinear(conditionInChannels, dim, bias: false)
    }
}

/// The FLUX 3 self-attention: bias-free query, key, and value projections, per-head RMS norms on the
/// query and key, the rotary, and a bias-free output projection.
final class NFKFlux3Attention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "norm_q") var normQ: RMSNorm
    @ModuleInfo(key: "norm_k") var normK: RMSNorm
    @ModuleInfo(key: "to_out") var toOut: [Module]                        // [Linear, dropout-marker]

    let heads: Int
    let headDim: Int
    let eps: Float

    init(dim: Int, heads: Int, headDim: Int, eps: Float) {
        self.heads = heads
        self.headDim = headDim
        self.eps = eps
        let inner = heads * headDim
        _toQ.wrappedValue = NFKTrainingLinear(dim, inner, bias: false)
        _toK.wrappedValue = NFKTrainingLinear(dim, inner, bias: false)
        _toV.wrappedValue = NFKTrainingLinear(dim, inner, bias: false)
        _normQ.wrappedValue = RMSNorm(dimensions: headDim, eps: eps)
        _normK.wrappedValue = RMSNorm(dimensions: headDim, eps: eps)
        _toOut.wrappedValue = [NFKTrainingLinear(inner, dim, bias: false), NFKSD3Marker()]
    }

    /// `x` `[B, S, dim]` and the rotary table `[S, headDim]` → `[B, S, dim]`.
    func callAsFunction(_ x: MLXArray, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        func split(_ t: MLXArray) -> MLXArray {
            t.reshaped([batch, -1, heads, headDim]).transposed(0, 2, 1, 3)
        }
        let v = split(toV(x))
        let q = normalizedRotated(split(toQ(x)), weight: normQ.weight, cos: c, sin: s).asType(v.dtype)
        let k = normalizedRotated(split(toK(x)), weight: normK.weight, cos: c, sin: s).asType(v.dtype)
        let attended = NFKReferenceRounding.flashAttention(
            queries: q, keys: k, values: v, scale: 1 / sqrt(Float(headDim)), mask: nil)
        let merged = attended.transposed(0, 2, 1, 3).reshaped([batch, -1, heads * headDim])
        return (toOut[0] as! Linear)(merged)
    }

    // The reference holds the query and key norms in float32 and rotates in float32, rounding once to
    // the value's type after the rotary.
    private func normalizedRotated(_ x: MLXArray, weight: MLXArray, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
        let wide = x.asType(.float32)
        let normed = MLXFast.rmsNorm(wide, weight: weight.asType(.float32), eps: eps)
        return applyFluxRotary(normed, cos: c.asType(.float32), sin: s.asType(.float32))
    }
}

/// One FLUX 3 block, the shape both the mode blocks and the single blocks take: the modulated LayerNorm
/// feeds a self-attention and a SwiGLU feed-forward in parallel, and the modulation's gate scales their
/// sum into the residual.
final class NFKFlux3Block: Module {
    @ModuleInfo(key: "attn") var attn: NFKFlux3Attention
    @ModuleInfo(key: "ff") var ff: NFKFlux2FeedForward

    let eps: Float

    init(_ config: NFKMLXFlux3Configuration) {
        self.eps = config.eps
        _attn.wrappedValue = NFKFlux3Attention(dim: config.innerDim, heads: config.numAttentionHeads,
                                               headDim: config.attentionHeadDim, eps: config.eps)
        _ff.wrappedValue = NFKFlux2FeedForward(dim: config.innerDim, inner: config.mlpHiddenDim)
    }

    /// The modulated input: `(1 + scale) · LayerNorm(x) + shift`.
    func modulated(_ x: MLXArray, _ modulation: NFKFlux3Modulated) -> MLXArray {
        (1 + modulation.scale) * sd3AffineFreeLayerNorm(x, eps: eps) + modulation.shift
    }

    /// The attention and the feed-forward over an already modulated input, summed.
    func branches(_ modulated: MLXArray, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
        attn(modulated, cos: c, sin: s) + ff(modulated)
    }

    /// A mode block: one mode's tokens `[B, S, dim]` attending only among themselves.
    func callAsFunction(_ x: MLXArray, modulation: NFKFlux3Modulated, cos c: MLXArray, sin s: MLXArray) -> MLXArray {
        x + modulation.gate * branches(modulated(x, modulation), cos: c, sin: s)
    }

    /// A single block: the text `[B, St, dim]` and the content `[B, Sc, dim]` joined as `[text, content]`,
    /// each part normalized with its own modulation and gated back into its own residual.
    func joint(text: MLXArray, content: MLXArray, textModulation: NFKFlux3Modulated,
               contentModulation: NFKFlux3Modulated, cos c: MLXArray, sin s: MLXArray)
        -> (text: MLXArray, content: MLXArray) {
        let joined = concatenated([modulated(text, textModulation), modulated(content, contentModulation)],
                                  axis: 1)
        let output = branches(joined, cos: c, sin: s)
        let textLength = text.dim(1)
        return (text + textModulation.gate * output[0..., 0 ..< textLength, 0...],
                content + contentModulation.gate * output[0..., textLength..., 0...])
    }
}

/// A modulation split into its three parts, each `[B, 1 or S, dim]`.
struct NFKFlux3Modulated {
    let shift: MLXArray
    let scale: MLXArray
    let gate: MLXArray

    /// Splits a head's output `[B, S, 3·dim]` in the release's order: shift, scale, gate.
    init(_ projected: MLXArray) {
        let dim = projected.dim(-1) / 3
        shift = projected[.ellipsis, 0 ..< dim]
        scale = projected[.ellipsis, dim ..< 2 * dim]
        gate = projected[.ellipsis, (2 * dim)...]
    }

    init(shift: MLXArray, scale: MLXArray, gate: MLXArray) {
        self.shift = shift
        self.scale = scale
        self.gate = gate
    }

    /// Two token runs' modulations joined along the sequence, each spread over its run's length.
    static func joined(_ first: NFKFlux3Modulated, length firstLength: Int, _ second: NFKFlux3Modulated,
                       length secondLength: Int) -> NFKFlux3Modulated {
        func join(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
            let batch = a.dim(0), dim = a.dim(-1)
            return concatenated([broadcast(a, to: [batch, firstLength, dim]),
                                 broadcast(b, to: [batch, secondLength, dim])], axis: 1)
        }
        return NFKFlux3Modulated(shift: join(first.shift, second.shift), scale: join(first.scale, second.scale),
                                 gate: join(first.gate, second.gate))
    }
}

/// The two image modes' mode-block stacks, keyed as the release keys them.
final class NFKFlux3ModeBlocks: Module {
    @ModuleInfo(key: "image") var image: [NFKFlux3Block]
    @ModuleInfo(key: "image_cond") var imageCondition: [NFKFlux3Block]

    init(_ config: NFKMLXFlux3Configuration) {
        _image.wrappedValue = (0 ..< config.numLayers).map { _ in NFKFlux3Block(config) }
        _imageCondition.wrappedValue = (0 ..< config.numLayers).map { _ in NFKFlux3Block(config) }
    }
}

/// The FLUX 3 transformer: per-mode blocks, then the joint single blocks, then the output layers over the
/// image tokens.
public final class NFKMLXFlux3TransformerNet: Module {
    @ModuleInfo(key: "timestep_embedder") var timestepEmbedder: NFKFlux2MLP
    @ModuleInfo(key: "target_timestep_embedder") var targetTimestepEmbedder: NFKFlux2MLP?
    @ModuleInfo(key: "early_stream_modulations") var earlyModulations: NFKFlux3ModeModulations
    @ModuleInfo(key: "single_stream_modulations") var singleModulations: NFKFlux3ModeModulations
    @ModuleInfo(key: "x_embedders") var xEmbedders: NFKFlux3Embedders
    @ModuleInfo(key: "context_embedder") var contextEmbedder: Linear
    @ModuleInfo(key: "mode_blocks") var modeBlocks: NFKFlux3ModeBlocks
    @ModuleInfo(key: "txt_mode_blocks") var textModeBlocks: [NFKFlux3Block]
    @ModuleInfo(key: "single_transformer_blocks") var singleTransformerBlocks: [NFKFlux3Block]
    @ModuleInfo(key: "norm_out") var normOut: NFKFlux2Modulation
    @ModuleInfo(key: "proj_out") var projOut: Linear

    public let config: NFKMLXFlux3Configuration
    let rope: NFKFluxRope
    /// The reader of the blocks a streamed load leaves in the release, read in their turn on every pass; nil
    /// where every block is held. One index runs over the four stacks in the order a pass runs them: the text
    /// mode blocks, the image mode blocks, the reference mode blocks, then the single blocks.
    var layerStream: NFKMLXLayerStream?
    /// Whether each block's activations are recomputed in the backward pass instead of held from the forward
    /// pass (gradient checkpointing), so a training step holds one block's activations at a time.
    public var recomputesBlocksInBackward = false

    public init(_ config: NFKMLXFlux3Configuration) {
        self.config = config
        self.rope = NFKFluxRope(axesDim: config.axesDimsRope, theta: config.ropeTheta)
        let inner = config.innerDim
        _timestepEmbedder.wrappedValue = NFKFlux2MLP(config.timestepChannels, inner)
        _targetTimestepEmbedder.wrappedValue = config.flowMap ? NFKFlux2MLP(config.timestepChannels, inner) : nil
        _earlyModulations.wrappedValue = NFKFlux3ModeModulations(dim: inner)
        _singleModulations.wrappedValue = NFKFlux3ModeModulations(dim: inner)
        _xEmbedders.wrappedValue = NFKFlux3Embedders(inChannels: config.inChannels,
                                                     conditionInChannels: config.conditionInChannels, dim: inner)
        _contextEmbedder.wrappedValue = NFKTrainingLinear(config.jointAttentionDim, inner, bias: false)
        _modeBlocks.wrappedValue = NFKFlux3ModeBlocks(config)
        _textModeBlocks.wrappedValue = (0 ..< config.numLayers).map { _ in NFKFlux3Block(config) }
        _singleTransformerBlocks.wrappedValue = (0 ..< config.numSingleLayers).map { _ in NFKFlux3Block(config) }
        // `norm_out` is the reference's output AdaLayerNorm: SiLU, then one projection to scale and shift
        // in that order, the shape of a modulation head without a gate.
        _normOut.wrappedValue = NFKFlux2Modulation(dim: inner, outDim: 2 * inner)
        _projOut.wrappedValue = NFKTrainingLinear(inner, config.inChannels, bias: false)
    }

    /// The sinusoid of a timestep fraction `[B]` through `embedder`, `[B, 1, dim]`. The fraction takes the
    /// latents' type before the factor of 1000, and the sinusoid takes it after, as the reference casts.
    private func embedded(_ fraction: MLXArray, _ embedder: NFKFlux2MLP, dtype: DType) -> MLXArray {
        let scaled = NFKReferenceRounding.scaled(fraction.asType(dtype), by: 1000)
        let sinusoid = sd3TimestepEmbedding(scaled, dimensions: config.timestepChannels).asType(dtype)
        return embedder(sinusoid)[0..., .newAxis, 0...]
    }

    /// Velocity of the image tokens.
    ///
    /// - Parameters:
    ///   - hiddenStates: the noisy image tokens `[B, imageSeq, inChannels]`.
    ///   - encoderHidden: the text conditioning `[B, textSeq, jointAttentionDim]`.
    ///   - timestep: the image tokens' flow timestep `[B]` in 0…1.
    ///   - imageIds: the image tokens' rotary ids `[imageSeq, 4]`.
    ///   - textIds: the text tokens' rotary ids `[textSeq, 4]`.
    ///   - conditionHidden: the reference-image tokens `[B, conditionSeq, conditionInChannels]`, or nil.
    ///   - conditionIds: the reference tokens' rotary ids `[conditionSeq, 4]`, required with them.
    ///   - targetTimestep: the timestep `[B]` the step lands on, required by and only by a flow map.
    /// - Returns: `[B, imageSeq, inChannels]`.
    public func callAsFunction(_ hiddenStates: MLXArray, encoderHidden: MLXArray, timestep: MLXArray,
                               imageIds: MLXArray, textIds: MLXArray, conditionHidden: MLXArray? = nil,
                               conditionIds: MLXArray? = nil, targetTimestep: MLXArray? = nil) -> MLXArray {
        precondition((conditionHidden == nil) == (conditionIds == nil),
                     "reference tokens and their ids are passed together")
        precondition((targetTimestep != nil) == config.flowMap,
                     "the target timestep is required by, and only by, a flow-map transformer")
        let dtype = hiddenStates.dtype
        let batch = hiddenStates.dim(0)
        let imageLength = hiddenStates.dim(1)

        var imageTemb = embedded(timestep, timestepEmbedder, dtype: dtype)
        var zeroTemb = embedded(MLXArray.zeros([batch], dtype: dtype), timestepEmbedder, dtype: dtype)
        if let targetTimestep, let targetTimestepEmbedder {
            let target = embedded(targetTimestep, targetTimestepEmbedder, dtype: dtype)
            imageTemb = imageTemb + target
            zeroTemb = zeroTemb + target
        }
        let imageActivated = NFKReferenceRounding.silu(imageTemb)
        let zeroActivated = NFKReferenceRounding.silu(zeroTemb)

        let textEarly = NFKFlux3Modulated(earlyModulations.text(zeroActivated))
        let textSingle = NFKFlux3Modulated(singleModulations.text(zeroActivated))
        var text = contextEmbedder(encoderHidden)
        let textRope = rope.table(ids: textIds)

        let imageEarly = NFKFlux3Modulated(earlyModulations.image(imageActivated))
        let imageSingle = NFKFlux3Modulated(singleModulations.image(imageActivated))
        var image = xEmbedders.image(hiddenStates)
        let imageRope = rope.table(ids: imageIds)

        let modeLayers = config.numLayers
        for (index, block) in textModeBlocks.enumerated() {
            text = run(block, index, [text]) {
                [block($0[0], modulation: textEarly, cos: textRope.cos, sin: textRope.sin)]
            }[0]
        }
        for (index, block) in modeBlocks.image.enumerated() {
            image = run(block, modeLayers + index, [image]) {
                [block($0[0], modulation: imageEarly, cos: imageRope.cos, sin: imageRope.sin)]
            }[0]
        }

        var content = image
        var contentModulation = imageSingle
        var contentIds = imageIds
        if let conditionHidden, let conditionIds {
            let conditionEarly = NFKFlux3Modulated(earlyModulations.imageCondition(zeroActivated))
            let conditionSingle = NFKFlux3Modulated(singleModulations.imageCondition(zeroActivated))
            var condition = xEmbedders.imageCondition(conditionHidden)
            let conditionRope = rope.table(ids: conditionIds)
            for (index, block) in modeBlocks.imageCondition.enumerated() {
                condition = run(block, 2 * modeLayers + index, [condition]) {
                    [block($0[0], modulation: conditionEarly, cos: conditionRope.cos, sin: conditionRope.sin)]
                }[0]
            }
            content = concatenated([image, condition], axis: 1)
            contentModulation = .joined(imageSingle, length: imageLength, conditionSingle,
                                        length: condition.dim(1))
            contentIds = concatenated([imageIds, conditionIds], axis: 0)
        }

        // The joint table is the per-mode tables concatenated, since every row depends only on its own id.
        let jointRope = rope.table(ids: concatenated([textIds, contentIds], axis: 0))
        for (index, block) in singleTransformerBlocks.enumerated() {
            let joined = run(block, 3 * modeLayers + index, [text, content]) {
                let output = block.joint(text: $0[0], content: $0[1], textModulation: textSingle,
                                         contentModulation: contentModulation, cos: jointRope.cos, sin: jointRope.sin)
                return [output.text, output.content]
            }
            (text, content) = (joined[0], joined[1])
        }

        image = content[0..., 0 ..< imageLength, 0...]
        let output = normOut(imageTemb)
        let dim = config.innerDim
        let scale = output[.ellipsis, 0 ..< dim]
        let shift = output[.ellipsis, dim ..< 2 * dim]
        return projOut(sd3AffineFreeLayerNorm(image, eps: config.eps) * (1 + scale) + shift)
    }

    /// `body` over `inputs`, recomputed in the backward pass where ``recomputesBlocksInBackward`` says so. A
    /// streamed block, by stream index `index`, is read in first and let go after; a pass that met a failed
    /// read returns `inputs` unchanged, and ``verifyStream()`` reports it.
    private func run(_ block: NFKFlux3Block, _ index: Int, _ inputs: [MLXArray],
                     _ body: @escaping ([MLXArray]) -> [MLXArray]) -> [MLXArray] {
        guard layerStream != nil else {
            return recomputesBlocksInBackward ? NFKMLXCustomFunction.recomputed(block, body)(inputs) : body(inputs)
        }
        return NFKMLXLayerStream.run(layerStream, layer: block, index: index, { body(inputs) }, keeping: { $0 }) ?? inputs
    }

    /// Throws the first failed read of a streamed block, and clears it so the next pass reads every block
    /// again. Every pass after a failed read skips every block, so a caller holding a streamed transformer
    /// checks after each image. Nothing is thrown where every block is held.
    func verifyStream() throws {
        guard let stream = layerStream, let failure = stream.readFailure else { return }
        stream.clearFailure()
        throw failure
    }

    /// The blocks of the four stacks in stream-index order.
    var streamableBlocks: [Module] {
        (textModeBlocks + modeBlocks.image + modeBlocks.imageCondition + singleTransformerBlocks).map { $0 as Module }
    }

    /// The stacks' key prefixes in stream-index order.
    private static let stackKeys = ["txt_mode_blocks", "mode_blocks.image", "mode_blocks.image_cond",
                                    "single_transformer_blocks"]

    /// The stream index of a released key's block and its name inside the block, in a transformer of
    /// `modeLayers` blocks per mode; nil for a key outside the blocks.
    static func block(ofKey key: String, modeLayers: Int) -> (layer: Int, name: String)? {
        for (stack, stackKey) in stackKeys.enumerated() {
            if let found = NFKMLXLayerStream.layer(ofDecoderName: key, layersKey: stackKey) {
                return (stack * modeLayers + found.layer, found.name)
            }
        }
        return nil
    }

    /// The key prefix of stream index `index` in a transformer of `modeLayers` blocks per mode.
    static func keyPrefix(ofLayer index: Int, modeLayers: Int) -> String {
        let stack = min(index / modeLayers, stackKeys.count - 1)
        return "\(stackKeys[stack]).\(index - stack * modeLayers)."
    }

    /// What a released transformer directory of `configuration`'s geometry holds at `precision`, each block
    /// of the four stacks counted as a repeated layer in stream-index order.
    static func footprint(directory: URL, configuration: NFKMLXFlux3Configuration,
                          precision: NFKMLXWeightPrecision) throws -> NFKMLXStageFootprint {
        try NFKMLXLayerStream.footprint(directory: directory, precision: precision, includes: { _ in true },
                                        layerOf: { block(ofKey: $0, modeLayers: configuration.numLayers)?.layer })
    }

    /// What a released transformer directory holds with its linear layers packed to `bits` in groups of
    /// `groupSize`: each packed matrix as its words plus a scale and a bias per group, everything else at
    /// `precision`. Every 2-D tensor of the release is a linear layer's weight. A packed transformer streams
    /// nothing.
    static func packedFootprint(directory: URL, precision: NFKMLXWeightPrecision, bits: Int,
                                groupSize: Int) throws -> NFKMLXStageFootprint {
        var bytes = 0
        for url in try NFKMLXReleaseWeights.files(inDirectory: directory) {
            for (_, entry) in try NFKMLXSafetensors.entries(inFile: url) {
                let element = NFKMLXExpertInventory.residentBytes(entry, precision: precision) / max(1, entry.shape.reduce(1, *))
                let count = entry.shape.reduce(1, *)
                let packs = entry.shape.count == 2 && entry.shape[1] % groupSize == 0
                bytes += packs ? count * bits / 8 + 2 * (count / groupSize) * element : count * element
            }
        }
        return NFKMLXStageFootprint(bytes: bytes)
    }

    /// The `(0, row · scale, column · scale, l)` rotary ids of a packed latent `height`×`width` in patch
    /// units: the generated image at `l = 0`, reference image `n` at `l = −(n + 1)`. FLUX 3 scales the
    /// row and column by `image_rope_scale` (0.5 in the release) and tells references apart on the last
    /// axis, where FLUX.2 used the first.
    public static func imageIds(height: Int, width: Int, scale: Float = 0.5, l: Float = 0) -> MLXArray {
        var ids = [Float](repeating: 0, count: height * width * 4)
        var index = 0
        for row in 0 ..< height {
            for column in 0 ..< width {
                ids[index * 4 + 1] = Float(row) * scale
                ids[index * 4 + 2] = Float(column) * scale
                ids[index * 4 + 3] = l
                index += 1
            }
        }
        return MLXArray(ids, [height * width, 4])
    }

    /// The rotary ids of reference image `index`.
    public static func referenceImageIds(height: Int, width: Int, index: Int, scale: Float = 0.5) -> MLXArray {
        imageIds(height: height, width: width, scale: scale, l: -Float(index + 1))
    }

    /// The `(0, 0, 0, token)` ids of a text sequence.
    public static func textIds(length: Int) -> MLXArray {
        NFKMLXFlux2TransformerNet.textIds(length: length)
    }

    /// The geometry of a released FLUX 3 transformer, from its `transformer/config.json`.
    public static func configuration(fromHuggingFace url: URL) throws -> NFKMLXFlux3Configuration {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) is not a JSON object")
        }
        return try configuration(fromJSON: json)
    }

    static func configuration(fromJSON json: [String: Any]) throws -> NFKMLXFlux3Configuration {
        if let kind = json["_class_name"] as? String, kind != "Flux3Transformer2DModel" {
            throw NFKMLXError.unsupportedConfiguration("this reads a FLUX 3 transformer, not \(kind)")
        }
        func integer(_ key: String, _ fallback: Int) -> Int { (json[key] as? NSNumber)?.intValue ?? fallback }
        let axes = (json["axes_dims_rope"] as? [Any])?.compactMap { ($0 as? NSNumber)?.intValue }
            ?? [32, 32, 32, 32]
        return NFKMLXFlux3Configuration(
            inChannels: integer("in_channels", 128),
            conditionInChannels: integer("cond_in_channels", 128),
            numLayers: integer("num_layers", 5), numSingleLayers: integer("num_single_layers", 28),
            attentionHeadDim: integer("attention_head_dim", 128),
            numAttentionHeads: integer("num_attention_heads", 24),
            jointAttentionDim: integer("joint_attention_dim", 20480),
            timestepChannels: integer("timestep_channels", 256),
            mlpRatio: (json["mlp_ratio"] as? NSNumber)?.floatValue ?? 3.0,
            axesDimsRope: axes, ropeTheta: (json["rope_theta"] as? NSNumber)?.floatValue ?? 10000,
            eps: (json["eps"] as? NSNumber)?.floatValue ?? 1e-6,
            flowMap: (json["flow_map"] as? NSNumber)?.boolValue ?? false)
    }

    /// Loads a released FLUX 3 transformer directory (`transformer/`) into `net`. Every weight is at most
    /// 2-D and keyed as the module tree keys it.
    public static func loadWeights(into net: NFKMLXFlux3TransformerNet, from directory: URL,
                                   precision: NFKMLXWeightPrecision = .float32) throws {
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision)
        try NFKMLXWeights.apply(arrays, to: net, verifyShapes: true)
    }

    /// Loads a released transformer directory into `net`, leaving the `streamed` blocks, by stream index, in
    /// the release to be read in their turn on every pass (``layerStream``), or packing every linear layer to
    /// `bits` in groups of `groupSize` as it is read, so the unpacked weights are never held whole.
    static func loadWeights(into net: NFKMLXFlux3TransformerNet, from directory: URL, precision: NFKMLXWeightPrecision,
                            streamed: Set<Int>, bits: Int? = nil,
                            groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize) throws {
        if let bits {
            guard streamed.isEmpty else {
                throw NFKMLXError.unsupportedConfiguration("a packed transformer holds every block; it does not stream")
            }
            let packing = try NFKMLXReadQuantization.prepare(net, bits: bits, groupSize: groupSize)
            let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision,
                                                                     expand: { packing.expand($0, $1) })
            try NFKMLXWeights.apply(arrays, to: net, verifyShapes: true)
            NFKMLXGPU.clearCache()
            return
        }
        let modeLayers = net.config.numLayers
        let layerOf = { (key: String) in block(ofKey: key, modeLayers: modeLayers) }
        let vacated = try NFKMLXLayerStream.vacating(
            streamed, of: net.streamableBlocks, keyPrefix: { keyPrefix(ofLayer: $0, modeLayers: modeLayers) },
            directory: directory, precision: precision, layerOf: layerOf)
        let held: (String) -> String? = { key in
            layerOf(key).map { streamed.contains($0.layer) } == true ? nil : key
        }
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision, remap: held)
        try NFKMLXWeights.apply(arrays + (vacated?.placeholders ?? []), to: net, verifyShapes: true)
        net.layerStream = vacated?.stream
        vacated?.stream.prime()
    }
}
