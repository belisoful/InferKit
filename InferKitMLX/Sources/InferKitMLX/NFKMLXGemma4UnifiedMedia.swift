//
//  NFKMLXGemma4UnifiedMedia.swift
//  InferKitMLX
//
//  The 12B unified release's media path. The release carries no vision or audio tower. A picture's 48-pixel
//  blocks pass through two layer norms around a dense projection, take a two-axis position embedding, and
//  are normalized again; a recording's 640-sample frames go to the embedder as they are. Both then meet the
//  scale-free RMS norm and projection every Gemma 4 medium shares (``NFKMLXGemma4MultimodalEmbedder``).
//

import Foundation
import MLX
import MLXNN

/// The 12B's picture embedder (`model.vision_embedder`): each block of the resized picture, flattened row by
/// row with its channels innermost, through `patch_ln1`, `patch_dense`, and `patch_ln2`, plus the position
/// table's rows for the block's column and row, through `pos_norm`. Introduced in InferKit 0.4.0.
public final class NFKMLXGemma4UnifiedVisionEmbedder: Module {
    @ModuleInfo(key: "patch_ln1") var blockNorm: LayerNorm
    @ModuleInfo(key: "patch_dense") var blockProjection: Linear
    @ModuleInfo(key: "patch_ln2") var projectedNorm: LayerNorm
    @ParameterInfo(key: "pos_embedding") var positionTable: MLXArray
    @ModuleInfo(key: "pos_norm") var positionNorm: LayerNorm

    /// The width of one flattened block, `3 · side²`.
    public let blockWidth: Int

    /// An embedder for blocks `blockWidth` wide into `hidden`, over a `positions`-row table per axis. The layer
    /// norms run at `eps`, PyTorch's `nn.LayerNorm` default.
    public init(blockWidth: Int, hidden: Int, positions: Int, eps: Float = 1e-5) {
        self.blockWidth = blockWidth
        _blockNorm.wrappedValue = LayerNorm(dimensions: blockWidth, eps: eps)
        _blockProjection.wrappedValue = NFKTrainingLinear(blockWidth, hidden, bias: true)
        _projectedNorm.wrappedValue = LayerNorm(dimensions: hidden, eps: eps)
        _positionTable.wrappedValue = MLXArray.zeros([positions, 2, hidden])
        _positionNorm.wrappedValue = LayerNorm(dimensions: hidden, eps: eps)
        super.init()
    }

    /// The embeddings `[count, hidden]` of `blocks` `[count, blockWidth]` at `positions` `[count, 2]`, each a
    /// block's `(column, row)`; every block is a real one, the processor's padding left out.
    public func callAsFunction(_ blocks: MLXArray, positions: MLXArray) -> MLXArray {
        let projected = projectedNorm(blockProjection(blockNorm(blocks.asType(blockProjection.weight.dtype))))
        let columns = positions[0..., 0].asType(.int32)
        let rows = positions[0..., 1].asType(.int32)
        let placed = positionTable.take(columns, axis: 0)[0..., 0] + positionTable.take(rows, axis: 0)[0..., 1]
        return positionNorm(projected + placed)
    }
}

/// The 12B's recording input: the waveform cut into frames the embedder reads directly. Introduced in
/// InferKit 0.4.0.
public enum NFKMLXGemma4UnifiedAudio {
    /// The samples one soft token covers at 16 kHz: 40 ms.
    public static let samplesPerToken = 640

    /// `waveform` cut into frames `[ceil(count / samplesPerToken), samplesPerToken]`, the last padded with
    /// zeros, as the release's feature extractor frames it. A recording takes one soft token per frame.
    public static func frames(_ waveform: [Float], samplesPerToken: Int = samplesPerToken) -> MLXArray {
        let count = (waveform.count + samplesPerToken - 1) / samplesPerToken
        let padded = waveform + [Float](repeating: 0, count: count * samplesPerToken - waveform.count)
        return MLXArray(padded).reshaped([count, samplesPerToken])
    }
}
