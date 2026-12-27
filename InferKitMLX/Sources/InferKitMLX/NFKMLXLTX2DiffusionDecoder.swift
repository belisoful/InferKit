//
//  NFKMLXLTX2DiffusionDecoder.swift
//  InferKitMLX
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXNN

// The LTX-2.5 diffusion video decoder (`LTX2VideoDiffusionDecoderModel`, Lightricks). It reads the
// latents the convolutional autoencoder writes and is itself a small diffusion model. Four deterministic
// stages of neighborhood-attention blocks, each followed by a linear channel expansion and a
// depth-to-space shuffle, turn the latent into a context volume; a fifth stage denoises patchified pixels
// against that context through a shared adaptive-norm modulation of the timestep. The release predicts
// x0 in one step, so stage 5 runs once on pure noise and its prediction is the clip.
//
// Every attention is a 3-D neighborhood attention: a query attends to the `kernel` window centered on it
// and shifted inward at the grid's border so that it always holds exactly `kernel` positions (NATTEN's
// `na3d`). The query and key take a per-head RMS norm, the query the `1 / sqrt(headDim)` factor, and both
// an absolute 3-D rotary over the tensor's own indices that rotates adjacent channel pairs.
//
// Tensors flow channels-last, `[batch, frames, height, width, channels]`. The latent's last frame is
// replicated `2 ⌊kT / 2⌋` times before stage 1 so that the inward-shifted window at the trailing border
// sees replicated frames, and the frames those produce are cropped before stage 5.
//
// A keyframe decode (diffusers' `keyframe_latents`) carries a second stream of single-frame latent planes,
// each tagged with `type_emb` before the shared `conv_in`, through every stage on the same weights. The two
// streams meet only in a joint neighborhood attention whose windows are centered and clamped: a video query
// reads its own window plus the same spatial window on its two nearest planes (only the first plane for
// frames before it), and a plane query reads its own plane's spatial window plus the same window on its two
// nearest video frames. A plane's rotary time is the center of the stage cell holding its pixel frame.
// Stage 5 denoises a pixel stream per plane beside the video and discards it.

/// The geometry of an LTX-2 diffusion decoder, read from a release's `diffusion_decoder/config.json`.
public struct NFKMLXLTX2DiffusionDecoderConfiguration: Sendable, Equatable {
    public var outChannels: Int
    public var latentChannels: Int
    public var patchSize: Int
    public var headDim: Int
    /// The widths of the four deterministic stages and then of stage 5.
    public var stageChannels: [Int]
    /// The blocks of the four deterministic stages and then of stage 5.
    public var stageDepths: [Int]
    /// Each deterministic stage's (time, height, width) window.
    public var stageKernels: [[Int]]
    /// Each deterministic stage's upsampling (time, height, width) stride.
    public var upsampleStrides: [[Int]]
    /// The factor each upsampler divides the width by.
    public var upsampleReductions: [Int]
    /// Stage 5's (time, height, width) window.
    public var diffusionKernel: [Int]
    public var timeEmbeddingDim: Int
    /// The factor the stage-5 timestep is scaled by before the sinusoid.
    public var timestepScale: Float
    /// Whether stage 5 predicts x0 (`x0`) rather than a velocity (`v`).
    public var predictsSample: Bool
    /// The stage-5 steps a decode takes by default, 1 in the release.
    public var defaultSteps: Int
    public var spatialCompression: Int
    public var temporalCompression: Int
    /// Whether the decoder carries the keyframe tag `decoder.type_emb`, which a keyframe decode requires
    /// (`decoder_keyframe_type_embedding`). Introduced in InferKit 0.4.0.
    public var keyframeTypeEmbedding: Bool

    public init(outChannels: Int = 3, latentChannels: Int = 128, patchSize: Int = 4, headDim: Int = 64,
                stageChannels: [Int] = [2048, 1024, 512, 512, 256], stageDepths: [Int] = [4, 6, 4, 2, 8],
                stageKernels: [[Int]] = [[3, 7, 7], [3, 7, 7], [3, 5, 5], [3, 5, 5]],
                upsampleStrides: [[Int]] = [[1, 2, 2], [2, 1, 1], [2, 2, 2], [2, 2, 2]],
                upsampleReductions: [Int] = [2, 2, 1, 2], diffusionKernel: [Int] = [11, 11, 11],
                timeEmbeddingDim: Int = 384, timestepScale: Float = 1000, predictsSample: Bool = true,
                defaultSteps: Int = 1, spatialCompression: Int = 32, temporalCompression: Int = 8,
                keyframeTypeEmbedding: Bool = false) {
        self.outChannels = outChannels
        self.latentChannels = latentChannels
        self.patchSize = patchSize
        self.headDim = headDim
        self.stageChannels = stageChannels
        self.stageDepths = stageDepths
        self.stageKernels = stageKernels
        self.upsampleStrides = upsampleStrides
        self.upsampleReductions = upsampleReductions
        self.diffusionKernel = diffusionKernel
        self.timeEmbeddingDim = timeEmbeddingDim
        self.timestepScale = timestepScale
        self.predictsSample = predictsSample
        self.defaultSteps = defaultSteps
        self.spatialCompression = spatialCompression
        self.temporalCompression = temporalCompression
        self.keyframeTypeEmbedding = keyframeTypeEmbedding
    }

    /// The LTX-2.5 release's decoder (`Lightricks/LTX-2.5-Diffusers`, `diffusion_decoder/config.json`).
    public static let ltx25 = NFKMLXLTX2DiffusionDecoderConfiguration(keyframeTypeEmbedding: true)

    /// The release's stage arrangement at a sixteenth of its width, with windows small enough for tiny
    /// grids and unequal per axis, for weight-free tests. Its 16-wide heads split the rotary 4 / 6 / 6.
    public static let tiny = NFKMLXLTX2DiffusionDecoderConfiguration(
        latentChannels: 8, headDim: 16, stageChannels: [128, 64, 32, 32, 32], stageDepths: [1, 2, 1, 1, 2],
        stageKernels: [[3, 3, 3], [3, 5, 5], [3, 3, 3], [3, 5, 5]], upsampleReductions: [2, 2, 1, 1],
        diffusionKernel: [5, 7, 7], timeEmbeddingDim: 16)

    /// The trailing latent frames replicated before stage 1, `2 ⌊kT / 2⌋` of the first stage's window.
    var trailingPadFrames: Int { (stageKernels[0][0] / 2) * 2 }

    /// The temporal upsampling still to come at each stage's input, then 1 for stage 5: (8, 8, 4, 2, 1)
    /// for the release.
    var keyframeTimeStrides: [Int] {
        (0 ... upsampleStrides.count).map { stage in upsampleStrides[stage...].reduce(1) { $0 * $1[0] } }
    }
}

/// One axis of a neighborhood window over a grid of `length` positions.
///
/// @discussion Queries go in blocks of `block` consecutive positions; a block's keys are the `box`
/// positions from ``boxStart(_:)``, which hold every key any of its queries reads. The last block starts
/// at `length − block`, so it may repeat positions of the one before; ``skip(_:)`` counts them. A
/// `clamped` axis centers every window and drops the positions outside the grid, so a window at the
/// border holds fewer than `kernel` positions and `kernel` may exceed `length`.
struct NFKLTX2NeighborhoodAxis {
    let length: Int
    let kernel: Int
    let block: Int
    let box: Int
    let starts: [Int]
    let clamped: Bool

    init(length: Int, kernel: Int, block: Int = 8, clamped: Bool = false) {
        self.length = length
        self.clamped = clamped
        self.kernel = clamped ? kernel : min(kernel, length)
        self.block = min(block, length)
        box = min(length, self.block + self.kernel - 1)
        starts = Array(stride(from: 0, to: length - self.block, by: self.block)) + [length - self.block]
    }

    /// The first position of the window query `q` reads: centered, and shifted inward at the borders
    /// unless the axis is clamped.
    func windowStart(_ q: Int) -> Int { clamped ? q - kernel / 2 : min(max(q - kernel / 2, 0), length - kernel) }

    /// The first key of the box the block at `start` reads.
    func boxStart(_ start: Int) -> Int { min(max(start - kernel / 2, 0), length - box) }

    /// `[block, box]`: whether each query of the block at `start` reads each key of its box.
    func mask(_ start: Int) -> MLXArray {
        let low = boxStart(start)
        let first = MLXArray((0 ..< block).map { Int32(windowStart(start + $0) - low) }).reshaped([block, 1])
        let keys = MLXArray((0 ..< box).map(Int32.init)).reshaped([1, box])
        return (keys .>= first) .&& (keys .< first + Int32(kernel))
    }

    /// The leading positions of block `index` the block before it already covers.
    func skip(_ index: Int) -> Int { index == 0 ? 0 : starts[index - 1] + block - starts[index] }
}

/// The scores one neighborhood call may hold, bounding how many width blocks run together.
private let ltx2NeighborhoodScoreBytes = 256 << 20

/// 3-D neighborhood attention over `[B, T, H, W, heads, D]` queries, keys, and values (the query already
/// scaled) → `[B, T, H, W, heads · D]`.
///
/// @discussion Time blocks run in turn, each through ``ltx2WindowedAttention(_:_:_:timeMask:rows:cols:)``
/// over its key box.
func ltx2NeighborhoodAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, kernel: [Int]) -> MLXArray {
    let time = NFKLTX2NeighborhoodAxis(length: q.dim(1), kernel: kernel[0])
    let rows = NFKLTX2NeighborhoodAxis(length: q.dim(2), kernel: kernel[1])
    let cols = NFKLTX2NeighborhoodAxis(length: q.dim(3), kernel: kernel[2])
    let evaluatesRows = q.dim(1) * q.dim(2) * q.dim(3) > 1 << 16
    var frames = [MLXArray]()
    for (timeIndex, timeStart) in time.starts.enumerated() {
        let timeLow = time.boxStart(timeStart)
        let frame = ltx2WindowedAttention(
            q[0..., timeStart ..< timeStart + time.block], k[0..., timeLow ..< timeLow + time.box],
            v[0..., timeLow ..< timeLow + time.box],
            timeMask: time.mask(timeStart).reshaped([1, time.block, time.box]), rows: rows, cols: cols
        )[0..., time.skip(timeIndex)...]
        if evaluatesRows { eval(frame) }
        frames.append(frame)
    }
    return concatenated(frames, axis: 1)
}

/// Windowed attention of `[B, Tq, H, W, heads, D]` queries over `[B, Tk, H, W, heads, D]` keys and values
/// → `[B, Tq, H, W, heads · D]`: query frame `i` reads key frame `j` where `timeMask` `[1 or B, Tq, Tk]`
/// holds, within the `rows` and `cols` windows.
///
/// @discussion Height blocks run in turn and the width blocks of one row together: each width block gathers
/// its key box, and one masked attention covers them all, as many at once as the score budget allows.
func ltx2WindowedAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, timeMask: MLXArray,
                           rows: NFKLTX2NeighborhoodAxis, cols: NFKLTX2NeighborhoodAxis) -> MLXArray {
    let (batch, frames, keyFrames, heads, depth) = (q.dim(0), q.dim(1), k.dim(1), q.dim(4), q.dim(5))
    let maskBatch = timeMask.dim(0)
    let queries = frames * rows.block * cols.block
    let keys = keyFrames * rows.box * cols.box
    let perBlock = batch * heads * queries * keys * 4
    let groupSize = max(1, ltx2NeighborhoodScoreBytes / max(perBlock, 1))
    let groups = stride(from: 0, to: cols.starts.count, by: groupSize).map {
        Array($0 ..< min($0 + groupSize, cols.starts.count))
    }
    let colMasks = cols.starts.map { cols.mask($0) }
    let kept = MLXArray(cols.starts.indices.flatMap { index in
        (cols.skip(index) ..< cols.block).map { Int32(index * cols.block + $0) }
    })

    var bands = [MLXArray]()
    for (rowIndex, rowStart) in rows.starts.enumerated() {
        let rowLow = rows.boxStart(rowStart)
        let rowMask = rows.mask(rowStart)
        let qBand = q[0..., 0..., rowStart ..< rowStart + rows.block]
        let kBand = k[0..., 0..., rowLow ..< rowLow + rows.box]
        let vBand = v[0..., 0..., rowLow ..< rowLow + rows.box]
        var pieces = [MLXArray]()
        for group in groups {
            let count = group.count
            let queryColumns = MLXArray(group.flatMap { index in
                (0 ..< cols.block).map { Int32(cols.starts[index] + $0) }
            })
            let keyColumns = MLXArray(group.flatMap { index in
                (0 ..< cols.box).map { Int32(cols.boxStart(cols.starts[index]) + $0) }
            })
            func gathered(_ x: MLXArray, _ columns: MLXArray, _ t: Int, _ h: Int, _ w: Int) -> MLXArray {
                x.take(columns, axis: 3).reshaped([batch, t, h, count, w, heads, depth])
                    .transposed(0, 3, 5, 1, 2, 4, 6).reshaped([batch * count, heads, t * h * w, depth])
            }
            let qg = gathered(qBand, queryColumns, frames, rows.block, cols.block)
            let kg = gathered(kBand, keyColumns, keyFrames, rows.box, cols.box)
            let vg = gathered(vBand, keyColumns, keyFrames, rows.box, cols.box)
            let colMask = stacked(group.map { colMasks[$0] })
            let mask = timeMask.reshaped([maskBatch, 1, frames, 1, 1, keyFrames, 1, 1])
                .&& rowMask.reshaped([1, 1, 1, rows.block, 1, 1, rows.box, 1])
                .&& colMask.reshaped([1, count, 1, 1, cols.block, 1, 1, cols.box])
            let laid = broadcast(mask.reshaped([maskBatch, count, 1, queries, keys]),
                                 to: [batch, count, 1, queries, keys]).reshaped([batch * count, 1, queries, keys])
            let out = NFKMLXAttention.scaledDotProductAttention(queries: qg, keys: kg, values: vg, scale: 1, mask: laid)
            pieces.append(out.reshaped([batch, count, heads, frames, rows.block, cols.block, depth])
                .transposed(0, 3, 4, 1, 5, 2, 6)
                .reshaped([batch, frames, rows.block, count * cols.block, heads * depth]))
        }
        let band = concatenated(pieces, axis: 3).take(kept, axis: 3)
        bands.append(band[0..., 0..., rows.skip(rowIndex)...])
    }
    return concatenated(bands, axis: 2)
}

/// The planes or frames each query of a keyframe decode reads beside its own window.
struct NFKLTX2KeyframeSlots {
    /// The slots each stream reads: two planes per video frame, two video frames per plane.
    static let count = 2

    /// Per video frame, the planes it reads, `−1` for an empty slot.
    let frames: [[Int]]
    /// Per plane, the video frames it reads, `−1` for an empty slot.
    let planes: [[Int]]

    /// The slots of `frameCount` video frames at times `0 ..< frameCount` and planes at `planeTimes`. A
    /// frame before every plane reads the first-ranked plane alone, as diffusers' decoder does after
    /// Lightricks' current reference.
    init(frameCount: Int, planeTimes: [Float]) {
        let frameTimes = (0 ..< frameCount).map(Float.init)
        let first = planeTimes.min() ?? 0
        frames = zip(frameTimes, Self.nearest(frameTimes, among: planeTimes)).map { time, slots in
            time < first ? [slots[0]] + [Int](repeating: -1, count: Self.count - 1) : slots
        }
        planes = Self.nearest(planeTimes, among: frameTimes)
    }

    /// For each query time, the `count` candidates ranked by `(|Δt|, index)`, padded with `−1`.
    static func nearest(_ queries: [Float], among candidates: [Float]) -> [[Int]] {
        queries.map { time in
            let ranked = candidates.indices.sorted { a, b in
                let (da, db) = (abs(time - candidates[a]), abs(time - candidates[b]))
                return da != db ? da < db : a < b
            }
            return Array(ranked.prefix(count)) + [Int](repeating: -1, count: max(0, count - candidates.count))
        }
    }
}

/// Joint neighborhood attention over a video volume `[B, T, H, W, heads, D]` and keyframe planes
/// `[B, P, H, W, heads, D]` at rotary times `planeTimes`, one softmax per query (diffusers'
/// `_joint_neighborhood_attention`) → the video `[B, T, H, W, heads · D]` and the planes
/// `[B, P, H, W, heads · D]`.
///
/// @discussion Every window is centered and clamped. A video query reads its `kernel` window and the same
/// height and width window on the planes of its ``NFKLTX2KeyframeSlots``; a time block reads the planes any
/// of its frames reads, masked per frame. A plane query reads its own plane's height and width window and
/// the same window on its slot frames; the planes fold into the batch.
func ltx2JointNeighborhoodAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, planes pq: MLXArray,
                                    _ pk: MLXArray, _ pv: MLXArray, planeTimes: [Float],
                                    kernel: [Int]) -> (video: MLXArray, planes: MLXArray) {
    let (batch, frameCount, height, width) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
    let (heads, depth, planeCount) = (q.dim(4), q.dim(5), pq.dim(1))
    let slots = NFKLTX2KeyframeSlots(frameCount: frameCount, planeTimes: planeTimes)
    let time = NFKLTX2NeighborhoodAxis(length: frameCount, kernel: kernel[0], clamped: true)
    let rows = NFKLTX2NeighborhoodAxis(length: height, kernel: kernel[1], clamped: true)
    let cols = NFKLTX2NeighborhoodAxis(length: width, kernel: kernel[2], clamped: true)
    let evaluates = frameCount * height * width > 1 << 16

    var frames = [MLXArray]()
    for (timeIndex, timeStart) in time.starts.enumerated() {
        let timeLow = time.boxStart(timeStart)
        let block = timeStart ..< timeStart + time.block
        let read = Array(Set(block.flatMap { slots.frames[$0] }.filter { $0 >= 0 })).sorted()
        let picked = MLXArray(read.map(Int32.init))
        let keys = concatenated([k[0..., timeLow ..< timeLow + time.box], pk.take(picked, axis: 1)], axis: 1)
        let values = concatenated([v[0..., timeLow ..< timeLow + time.box], pv.take(picked, axis: 1)], axis: 1)
        let planeMask = MLXArray(block.flatMap { frame in read.map { slots.frames[frame].contains($0) } })
            .reshaped([time.block, read.count])
        let timeMask = concatenated([time.mask(timeStart), planeMask], axis: 1)
            .reshaped([1, time.block, time.box + read.count])
        let attended = ltx2WindowedAttention(q[0..., block], keys, values, timeMask: timeMask, rows: rows, cols: cols)
        let frame = attended[0..., time.skip(timeIndex)...]
        if evaluates { eval(frame) }
        frames.append(frame)
    }

    let slotFrames = MLXArray(slots.planes.flatMap { $0.map { Int32(max($0, 0)) } })
    func planeStream(_ own: MLXArray, _ video: MLXArray) -> MLXArray {
        let read = video.take(slotFrames, axis: 1)
            .reshaped([batch, planeCount, NFKLTX2KeyframeSlots.count, height, width, heads, depth])
        return concatenated([own.reshaped([batch, planeCount, 1, height, width, heads, depth]), read], axis: 2)
            .reshaped([batch * planeCount, 1 + NFKLTX2KeyframeSlots.count, height, width, heads, depth])
    }
    let planeMask = MLXArray((0 ..< batch).flatMap { _ in slots.planes.flatMap { [true] + $0.map { $0 >= 0 } } })
        .reshaped([batch * planeCount, 1, 1 + NFKLTX2KeyframeSlots.count])
    let planesOut = ltx2WindowedAttention(
        pq.reshaped([batch * planeCount, 1, height, width, heads, depth]), planeStream(pk, k), planeStream(pv, v),
        timeMask: planeMask, rows: rows, cols: cols
    ).reshaped([batch, planeCount, height, width, heads * depth])
    return (concatenated(frames, axis: 1), planesOut)
}

/// The decoder's absolute 3-D rotary: the head splits into (time, height, width) chunks, a quarter to
/// time and the rest halved, each rotating adjacent channel pairs by its axis's 0-based index at
/// `base ^ (−2i / chunk)`.
struct NFKLTX2DecoderRotary {
    let split: (Int, Int, Int)
    let base: Double

    init(headDim: Int, base: Double = 10000) {
        var time = (headDim / 4) / 2 * 2
        var space = (headDim - time) / 2
        if space % 2 != 0 {
            time -= 2
            space = (headDim - time) / 2
        }
        split = (time, space, space)
        self.base = base
    }

    /// `[positions, dim / 2]` angles, the frequencies formed in double precision as the reference does.
    func angles(positions: [Float], dim: Int) -> MLXArray {
        let frequencies = stride(from: 0, to: dim, by: 2).map { Float(1 / pow(base, Double($0) / Double(dim))) }
        return MLXArray(positions).reshaped([positions.count, 1]) * MLXArray(frequencies).reshaped([1, -1])
    }

    func angles(length: Int, dim: Int) -> MLXArray { angles(positions: (0 ..< length).map(Float.init), dim: dim) }

    func rotate(_ x: MLXArray, angles: MLXArray, axis: Int) -> MLXArray {
        var shape = [1, 1, 1, 1, 1, angles.dim(1)]
        shape[axis] = angles.dim(0)
        let c = cos(angles).reshaped(shape), s = sin(angles).reshaped(shape)
        let pairs = x.asType(.float32).reshaped(Array(x.shape.dropLast()) + [x.dim(-1) / 2, 2])
        let even = pairs[.ellipsis, 0], odd = pairs[.ellipsis, 1]
        return stacked([even * c - odd * s, even * s + odd * c], axis: -1).reshaped(x.shape).asType(x.dtype)
    }

    /// `[B, T, H, W, heads, headDim]`, rotated; `times`, where given, replaces the time indices, as a
    /// keyframe plane's fractional time does.
    func callAsFunction(_ x: MLXArray, times: [Float]? = nil) -> MLXArray {
        let (t, h, _) = split
        let timeAngles = angles(positions: times ?? (0 ..< x.dim(1)).map(Float.init), dim: split.0)
        let rowAngles = angles(length: x.dim(2), dim: split.1)
        let colAngles = angles(length: x.dim(3), dim: split.2)
        return concatenated([
            rotate(x[.ellipsis, 0 ..< t], angles: timeAngles, axis: 1),
            rotate(x[.ellipsis, t ..< t + h], angles: rowAngles, axis: 2),
            rotate(x[.ellipsis, (t + h)...], angles: colAngles, axis: 3),
        ], axis: -1)
    }
}

/// The decoder's neighborhood attention: biased projections, a per-head RMS norm on the query and key,
/// the query scaled, both rotated, and the output projection.
final class NFKLTX2NeighborhoodAttention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]
    @ModuleInfo(key: "norm_q") var normQ: RMSNorm
    @ModuleInfo(key: "norm_k") var normK: RMSNorm
    let heads: Int
    let headDim: Int
    let kernel: [Int]
    let rotary: NFKLTX2DecoderRotary

    init(dim: Int, kernel: [Int], headDim: Int) {
        heads = dim / headDim
        self.headDim = headDim
        self.kernel = kernel
        rotary = NFKLTX2DecoderRotary(headDim: headDim)
        _toQ.wrappedValue = NFKTrainingLinear(dim, dim)
        _toK.wrappedValue = NFKTrainingLinear(dim, dim)
        _toV.wrappedValue = NFKTrainingLinear(dim, dim)
        _toOut.wrappedValue = [NFKTrainingLinear(dim, dim)]
        _normQ.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
        _normK.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
    }

    /// The rotated query and key and the value, `[B, T, H, W, heads, headDim]`, the rotary over `times`
    /// where given.
    func projected(_ x: MLXArray, times: [Float]? = nil) -> (MLXArray, MLXArray, MLXArray) {
        let shape = Array(x.shape.dropLast()) + [heads, headDim]
        let q = normQ(toQ(x).reshaped(shape)) * Float(pow(Double(headDim), -0.5))
        let k = normK(toK(x).reshaped(shape))
        return (rotary(q, times: times), rotary(k, times: times), toV(x).reshaped(shape))
    }

    /// `[B, T, H, W, C]` → `[B, T, H, W, C]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (q, k, v) = projected(x)
        return toOut[0](ltx2NeighborhoodAttention(q, k, v, kernel: kernel))
    }

    /// The joint attention of the video `[B, T, H, W, C]` and keyframe planes `[B, P, H, W, C]` at rotary
    /// times `times`, both streams returned.
    func callAsFunction(_ x: MLXArray, planes: MLXArray, times: [Float]) -> (MLXArray, MLXArray) {
        let (q, k, v) = projected(x)
        let (pq, pk, pv) = projected(planes, times: times)
        let out = ltx2JointNeighborhoodAttention(q, k, v, planes: pq, pk, pv, planeTimes: times, kernel: kernel)
        return (toOut[0](out.video), toOut[0](out.planes))
    }
}

/// The gated MLP `w_down(silu(w_gate(x)) · w_up(x))`, evaluated over at most 16384 tokens at a time so the
/// three hidden-width tensors stay bounded; the MLP is pointwise across tokens.
final class NFKLTX2SwiGLU: Module {
    @ModuleInfo(key: "w_up") var up: Linear
    @ModuleInfo(key: "w_gate") var gate: Linear
    @ModuleInfo(key: "w_down") var down: Linear

    static let tile = 16384

    init(dim: Int, ratio: Double = 4) {
        let hidden = (Int(Double(dim) * ratio) + 15) / 16 * 16
        _up.wrappedValue = NFKTrainingLinear(dim, hidden, bias: false)
        _gate.wrappedValue = NFKTrainingLinear(dim, hidden, bias: false)
        _down.wrappedValue = NFKTrainingLinear(hidden, dim, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let tokens = x.size / x.dim(-1)
        func mlp(_ t: MLXArray) -> MLXArray { down(NFKReferenceRounding.silu(gate(t)) * up(t)) }
        guard tokens > Self.tile else { return mlp(x) }
        let flat = x.reshaped([tokens, x.dim(-1)])
        let tiles = stride(from: 0, to: tokens, by: Self.tile).map { start -> MLXArray in
            let tile = mlp(flat[start ..< min(start + Self.tile, tokens)])
            eval(tile)
            return tile
        }
        return concatenated(tiles, axis: 0).reshaped(x.shape)
    }
}

/// A deterministic-stage block: pre-norm neighborhood attention and gated MLP, each added back.
final class NFKLTX2DecoderBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: RMSNorm
    @ModuleInfo(key: "attn") var attn: NFKLTX2NeighborhoodAttention
    @ModuleInfo(key: "norm2") var norm2: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: NFKLTX2SwiGLU

    init(dim: Int, kernel: [Int], headDim: Int) {
        _norm1.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
        _attn.wrappedValue = NFKLTX2NeighborhoodAttention(dim: dim, kernel: kernel, headDim: headDim)
        _norm2.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
        _mlp.wrappedValue = NFKLTX2SwiGLU(dim: dim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x + attn(norm1(x))
        return h + mlp(norm2(h))
    }

    /// The block over the video and keyframe planes, which meet only in the attention.
    func callAsFunction(_ x: MLXArray, planes: MLXArray, times: [Float]) -> (MLXArray, MLXArray) {
        let (attended, planesAttended) = attn(norm1(x), planes: norm1(planes), times: times)
        let h = x + attended, hp = planes + planesAttended
        return (h + mlp(norm2(h)), hp + mlp(norm2(hp)))
    }
}

/// A stage-5 block: the latent context projected in, then the deterministic block's two halves with each
/// norm's output scaled and shifted by the shared modulation plus the block's own table. The residuals
/// are ungated: the release folds its static gates into the following weights.
final class NFKLTX2DecoderDiffusionBlock: Module {
    @ModuleInfo(key: "context_proj") var contextProj: Linear
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray
    @ModuleInfo(key: "norm1") var norm1: RMSNorm
    @ModuleInfo(key: "attn") var attn: NFKLTX2NeighborhoodAttention
    @ModuleInfo(key: "norm2") var norm2: RMSNorm
    @ModuleInfo(key: "mlp") var mlp: NFKLTX2SwiGLU

    init(dim: Int, kernel: [Int], contextChannels: Int, headDim: Int, parameters: Int) {
        _contextProj.wrappedValue = NFKTrainingLinear(contextChannels, dim)
        _scaleShiftTable.wrappedValue = MLXArray.zeros([parameters, dim])
        _norm1.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
        _attn.wrappedValue = NFKLTX2NeighborhoodAttention(dim: dim, kernel: kernel, headDim: headDim)
        _norm2.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
        _mlp.wrappedValue = NFKLTX2SwiGLU(dim: dim)
    }

    /// `modulation` `[B, parameters, C]`, the shared projection's chunks in the reference's order (scale,
    /// shift, gate for attention, the same for the MLP, a context gate).
    func callAsFunction(_ x: MLXArray, context: MLXArray, modulation: MLXArray) -> MLXArray {
        let table = modulation + scaleShiftTable
        func chunk(_ index: Int) -> MLXArray { table[0..., index].reshaped([table.dim(0), 1, 1, 1, -1]) }
        var h = x + contextProj(context)
        h = h + attn(norm1(h) * (1 + chunk(0)) + chunk(1))
        return h + mlp(norm2(h) * (1 + chunk(3)) + chunk(4))
    }

    /// The block over the video and the keyframe planes, each with its own context and the same modulation.
    func callAsFunction(_ x: MLXArray, context: MLXArray, planes: MLXArray, planeContext: MLXArray,
                        modulation: MLXArray, times: [Float]) -> (MLXArray, MLXArray) {
        let table = modulation + scaleShiftTable
        func chunk(_ index: Int) -> MLXArray { table[0..., index].reshaped([table.dim(0), 1, 1, 1, -1]) }
        var h = x + contextProj(context)
        var hp = planes + contextProj(planeContext)
        let (attended, planesAttended) = attn(norm1(h) * (1 + chunk(0)) + chunk(1),
                                              planes: norm1(hp) * (1 + chunk(0)) + chunk(1), times: times)
        h = h + attended
        hp = hp + planesAttended
        return (h + mlp(norm2(h) * (1 + chunk(3)) + chunk(4)), hp + mlp(norm2(hp) * (1 + chunk(3)) + chunk(4)))
    }
}

/// A linear channel expansion and a channels-last depth-to-space shuffle by `stride`. A temporal stride of
/// two leaves a duplicate leading frame, which is dropped unless a temporal tile away from the clip's
/// start asks to keep it.
final class NFKLTX2DecoderUpsampler: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    let stride: [Int]
    let outChannels: Int

    init(inChannels: Int, stride: [Int], reduction: Int) {
        self.stride = stride
        let expanded = stride.reduce(1, *) * inChannels / reduction
        outChannels = expanded / stride.reduce(1, *)
        _proj.wrappedValue = NFKTrainingLinear(inChannels, expanded)
    }

    func callAsFunction(_ x: MLXArray, dropsLeadingFrame: Bool = true) -> MLXArray {
        let (b, t, h, w) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let shuffled = proj(x).reshaped([b, t, h, w, outChannels, stride[0], stride[1], stride[2]])
            .transposed(0, 1, 5, 2, 6, 3, 7, 4)
            .reshaped([b, t * stride[0], h * stride[1], w * stride[2], outChannels])
        return stride[0] == 2 && dropsLeadingFrame ? shuffled[0..., 1...] : shuffled
    }

    /// Keyframe planes `[B, P, H, W, C]` upsampled each as a one-frame clip with the leading frame dropped,
    /// so the plane count holds and only the height and width grow.
    func planes(_ x: MLXArray) -> MLXArray {
        let (b, p) = (x.dim(0), x.dim(1))
        let up = self(x.reshaped([b * p, 1] + Array(x.shape.dropFirst(2))), dropsLeadingFrame: true)
        return up.reshaped([b, p] + Array(up.shape.dropFirst(2)))
    }
}

/// The shared adaptive-norm head: SiLU and one linear from the embedded timestep to seven modulation
/// vectors.
final class NFKLTX2DecoderAdaptiveNorm: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    let parameters: Int

    init(dim: Int, timeEmbeddingDim: Int, parameters: Int = 7) {
        self.parameters = parameters
        _proj.wrappedValue = NFKTrainingLinear(timeEmbeddingDim, parameters * dim)
    }

    /// `[B, timeEmbeddingDim]` → `[B, parameters, dim]`.
    func callAsFunction(_ embedded: MLXArray) -> MLXArray {
        proj(NFKReferenceRounding.silu(embedded)).reshaped([embedded.dim(0), parameters, -1])
    }
}

/// The inner decoder, at the release's `decoder.` prefix.
public final class NFKMLXLTX2DiffusionDecoderNet: Module {
    @ModuleInfo(key: "conv_in") var convIn: Linear
    /// The tag added to keyframe latents before `conv_in`, where the configuration carries it.
    @ParameterInfo(key: "type_emb") var typeEmbedding: MLXArray?
    @ModuleInfo(key: "det_stages") var stages: [[NFKLTX2DecoderBlock]]
    @ModuleInfo(key: "upsamples") var upsamples: [NFKLTX2DecoderUpsampler]
    @ModuleInfo(key: "t_embedder") var timeEmbedder: NFKLTX2TimestepEmbedder
    @ModuleInfo(key: "conv_in_x_t") var convInSample: Linear
    @ModuleInfo(key: "shared_adaln") var sharedAdaptiveNorm: NFKLTX2DecoderAdaptiveNorm
    @ModuleInfo(key: "diff_blocks") var diffusionBlocks: [NFKLTX2DecoderDiffusionBlock]
    @ModuleInfo(key: "norm_out") var normOut: RMSNorm
    @ModuleInfo(key: "conv_out") var convOut: Linear

    public let configuration: NFKMLXLTX2DiffusionDecoderConfiguration

    public init(_ c: NFKMLXLTX2DiffusionDecoderConfiguration) {
        configuration = c
        _convIn.wrappedValue = NFKTrainingLinear(c.latentChannels, c.stageChannels[0])
        _typeEmbedding.wrappedValue = c.keyframeTypeEmbedding ? MLXArray.zeros([c.latentChannels]) : nil
        _stages.wrappedValue = c.upsampleStrides.indices.map { stage in
            (0 ..< c.stageDepths[stage]).map { _ in
                NFKLTX2DecoderBlock(dim: c.stageChannels[stage], kernel: c.stageKernels[stage], headDim: c.headDim)
            }
        }
        _upsamples.wrappedValue = c.upsampleStrides.indices.map {
            NFKLTX2DecoderUpsampler(inChannels: c.stageChannels[$0], stride: c.upsampleStrides[$0],
                                    reduction: c.upsampleReductions[$0])
        }
        _timeEmbedder.wrappedValue = NFKLTX2TimestepEmbedder(c.timeEmbeddingDim)
        let width = c.stageChannels[c.stageChannels.count - 1]
        let pixels = c.outChannels * c.patchSize * c.patchSize
        _convInSample.wrappedValue = NFKTrainingLinear(pixels, width)
        _sharedAdaptiveNorm.wrappedValue = NFKLTX2DecoderAdaptiveNorm(dim: width, timeEmbeddingDim: c.timeEmbeddingDim)
        _diffusionBlocks.wrappedValue = (0 ..< c.stageDepths[c.stageDepths.count - 1]).map { _ in
            NFKLTX2DecoderDiffusionBlock(dim: width, kernel: c.diffusionKernel, contextChannels: width,
                                         headDim: c.headDim, parameters: 7)
        }
        _normOut.wrappedValue = RMSNorm(dimensions: width, eps: 1e-6)
        _convOut.wrappedValue = NFKTrainingLinear(width, pixels)
    }

    /// Every deterministic stage but the last: a latent `[B, F, H, W, latentChannels]` → features, the
    /// replicated trailing frames still in them.
    public func earlyStages(_ latent: MLXArray) -> MLXArray {
        var h = convIn(trailingPadded(latent))
        for stage in 0 ..< stages.count - 1 {
            h = stages[stage].reduce(h) { $1($0) }
            h = upsamples[stage](h)
        }
        return h
    }

    /// The latent with its last frame replicated ``NFKMLXLTX2DiffusionDecoderConfiguration/trailingPadFrames``
    /// times.
    func trailingPadded(_ latent: MLXArray) -> MLXArray {
        let pad = configuration.trailingPadFrames
        guard pad > 0 else { return latent }
        let last = latent[0..., (latent.dim(1) - 1)...]
        return concatenated([latent, broadcast(last, to: [last.dim(0), pad] + Array(last.shape.dropFirst(2)))], axis: 1)
    }

    /// The rotary times of keyframes at pixel frames `indices` in a stage whose remaining temporal stride is
    /// `stride`, less `origin`: the center `(f + (stride − 1) / 2) / stride` of the cell holding frame `f`,
    /// frame 0 alone in cell 0.
    static func keyframeTimes(_ indices: [Int], stride: Int, origin: Float = 0) -> [Float] {
        indices.map { frame in
            (frame == 0 ? 0 : (Float(frame) + Float(stride - 1) / 2) / Float(stride)) - origin
        }
    }

    /// ``earlyStages(_:)`` with keyframes: the latent and the keyframe latents `[B, P, H, W, latentChannels]`
    /// at pixel frames `frameIndices`, the keyframes tagged and both carried through the stages → the
    /// features and the keyframe features `[B, P, h, w, C]`.
    public func earlyStages(_ latent: MLXArray, keyframes: MLXArray,
                            frameIndices: [Int]) -> (features: MLXArray, keyframes: MLXArray) {
        var h = convIn(trailingPadded(latent))
        var planes = convIn(typeEmbedding.map { keyframes + $0 } ?? keyframes)
        for stage in 0 ..< stages.count - 1 {
            let times = Self.keyframeTimes(frameIndices, stride: configuration.keyframeTimeStrides[stage])
            for block in stages[stage] {
                (h, planes) = block(h, planes: planes, times: times)
            }
            h = upsamples[stage](h)
            planes = upsamples[stage].planes(planes)
        }
        return (h, planes)
    }

    /// The last deterministic stage: ``earlyStages(_:)`` features → the stage-5 context. A temporal tile
    /// away from the clip's start keeps the shuffle's leading frame, and only the tile at its end crops
    /// the replicated frames.
    public func lastStage(_ features: MLXArray, dropsLeadingFrame: Bool = true,
                          cropsTrailingFrames: Bool = true) -> MLXArray {
        var h = stages[stages.count - 1].reduce(features) { $1($0) }
        h = upsamples[upsamples.count - 1](h, dropsLeadingFrame: dropsLeadingFrame)
        let crop = configuration.trailingPadFrames * configuration.temporalCompression
        if cropsTrailingFrames, crop > 0 {
            h = h[0..., 0 ..< (h.dim(1) - crop)]
        }
        return h
    }

    /// ``lastStage(_:dropsLeadingFrame:cropsTrailingFrames:)`` with keyframes → the context, the keyframe
    /// context, and the keyframes' stage-5 rotary times. A tile's video positions start at 0, so the keyframe
    /// times rebase on `stageOrigin`, the tile's first cell entering this stage, and `pixelOrigin`, its first
    /// pixel frame; `frameIndices` stay the clip's pixel frames.
    public func lastStage(_ features: MLXArray, keyframes: MLXArray, frameIndices: [Int],
                          dropsLeadingFrame: Bool = true, cropsTrailingFrames: Bool = true, stageOrigin: Float = 0,
                          pixelOrigin: Float = 0) -> (context: MLXArray, keyframeContext: MLXArray, times: [Float]) {
        let strides = configuration.keyframeTimeStrides
        let times = Self.keyframeTimes(frameIndices, stride: strides[strides.count - 2], origin: stageOrigin)
        var h = features, planes = keyframes
        for block in stages[stages.count - 1] {
            (h, planes) = block(h, planes: planes, times: times)
        }
        let upsample = upsamples[upsamples.count - 1]
        h = upsample(h, dropsLeadingFrame: dropsLeadingFrame)
        planes = upsample.planes(planes)
        let crop = configuration.trailingPadFrames * configuration.temporalCompression
        if cropsTrailingFrames, crop > 0 {
            h = h[0..., 0 ..< (h.dim(1) - crop)]
        }
        return (h, planes, Self.keyframeTimes(frameIndices, stride: strides[strides.count - 1], origin: pixelOrigin))
    }

    /// The decode's context for a latent, the seam the reference's `forward_stage_4` returns.
    public func context(_ latent: MLXArray) -> MLXArray { lastStage(earlyStages(latent)) }

    /// One stage-5 pass: the prediction for the noisy pixels `sample` `[B, F, 4 h, 4 w, 3]` at `timestep`
    /// (one per batch row, in `0…1`) against `context` `[B, F, h, w, C]`.
    public func prediction(context: MLXArray, sample: MLXArray, timestep: MLXArray) -> MLXArray {
        let embedded = timeEmbedder(timestep * configuration.timestepScale)
        let modulation = sharedAdaptiveNorm(embedded)
        var h = convInSample(ltx2Patchify(sample, patch: configuration.patchSize))
        for block in diffusionBlocks {
            h = block(h, context: context, modulation: modulation)
        }
        return ltx2Unpatchify(convOut(normOut(h)), patch: configuration.patchSize)
    }

    /// Denoises `sample` over `steps` stage-5 steps from `t = 1`. A one-step x0 decoder returns its single
    /// prediction; otherwise each step is a reverse Euler update in float32.
    public func denoise(context: MLXArray, sample initial: MLXArray, steps: Int) -> MLXArray {
        let batch = context.dim(0)
        let times = Self.stepTimes(steps)
        if steps == 1, configuration.predictsSample {
            return prediction(context: context, sample: initial, timestep: MLXArray([Float](repeating: 1, count: batch)))
        }
        var sample = initial
        for index in 0 ..< steps {
            let now = times[index]
            let next = index + 1 < steps ? times[index + 1] : 0
            var output = prediction(context: context, sample: sample,
                                    timestep: MLXArray([Float](repeating: now, count: batch))).asType(.float32)
            let wide = sample.asType(.float32)
            if configuration.predictsSample {
                output = (wide - output) / now
            }
            sample = (wide - (now - next) * output).asType(sample.dtype)
        }
        return sample
    }

    /// The stage-5 times of `steps` steps, `1` down to `1 / steps`.
    static func stepTimes(_ steps: Int) -> [Float] {
        (0 ..< steps).map { steps == 1 ? Float(1) : 1 - Float($0) * (1 - 1 / Float(steps)) / Float(steps - 1) }
    }

    /// ``prediction(context:sample:timestep:)`` with keyframes: the keyframe pixels `keyframeSample`
    /// `[B, P, 4 h, 4 w, 3]` denoise beside the video against `keyframeContext` at rotary `times` → both
    /// predictions.
    public func prediction(context: MLXArray, sample: MLXArray, keyframeContext: MLXArray, keyframeSample: MLXArray,
                           timestep: MLXArray, times: [Float]) -> (video: MLXArray, keyframes: MLXArray) {
        let p = configuration.patchSize
        let modulation = sharedAdaptiveNorm(timeEmbedder(timestep * configuration.timestepScale))
        var h = convInSample(ltx2Patchify(sample, patch: p))
        var planes = convInSample(ltx2Patchify(keyframeSample, patch: p))
        for block in diffusionBlocks {
            (h, planes) = block(h, context: context, planes: planes, planeContext: keyframeContext,
                                modulation: modulation, times: times)
        }
        return (ltx2Unpatchify(convOut(normOut(h)), patch: p), ltx2Unpatchify(convOut(normOut(planes)), patch: p))
    }

    /// ``denoise(context:sample:steps:)`` with keyframes: both streams step together and the video returns.
    public func denoise(context: MLXArray, sample initial: MLXArray, keyframeContext: MLXArray,
                        keyframeSample: MLXArray, times: [Float], steps: Int) -> MLXArray {
        let batch = context.dim(0)
        let stepTimes = Self.stepTimes(steps)
        func predicted(_ sample: MLXArray, _ planes: MLXArray, at time: Float) -> (video: MLXArray, keyframes: MLXArray) {
            prediction(context: context, sample: sample, keyframeContext: keyframeContext, keyframeSample: planes,
                       timestep: MLXArray([Float](repeating: time, count: batch)), times: times)
        }
        if steps == 1, configuration.predictsSample {
            return predicted(initial, keyframeSample, at: 1).video
        }
        var (sample, planes) = (initial, keyframeSample)
        for index in 0 ..< steps {
            let now = stepTimes[index]
            let next = index + 1 < steps ? stepTimes[index + 1] : 0
            let output = predicted(sample, planes, at: now)
            func stepped(_ x: MLXArray, _ prediction: MLXArray) -> MLXArray {
                let wide = x.asType(.float32)
                var velocity = prediction.asType(.float32)
                if configuration.predictsSample {
                    velocity = (wide - velocity) / now
                }
                return (wide - (now - next) * velocity).asType(x.dtype)
            }
            (sample, planes) = (stepped(sample, output.video), stepped(planes, output.keyframes))
        }
        return sample
    }
}

/// Space-to-depth on height and width, channels-last: `[B, F, H, W, C]` → `[B, F, H / p, W / p, C p²]`,
/// the channel packed `(channel, width offset, height offset)` as the reference packs it.
func ltx2Patchify(_ x: MLXArray, patch p: Int) -> MLXArray {
    let (b, f, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
    return x.reshaped([b, f, h / p, p, w / p, p, c]).transposed(0, 1, 2, 4, 6, 5, 3)
        .reshaped([b, f, h / p, w / p, c * p * p])
}

/// The inverse of ``ltx2Patchify(_:patch:)``.
func ltx2Unpatchify(_ x: MLXArray, patch p: Int) -> MLXArray {
    let (b, f, h, w) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
    let c = x.dim(4) / (p * p)
    return x.reshaped([b, f, h, w, c, p, p]).transposed(0, 1, 2, 6, 3, 5, 4).reshaped([b, f, h * p, w * p, c])
}

/// The tiles a tiled decode cuts: sizes and strides in decoded pixels and frames, the reference's
/// defaults.
public struct NFKMLXLTX2DecodeTiling: Sendable, Equatable {
    public var height: Int
    public var width: Int
    public var frames: Int
    public var heightStride: Int
    public var widthStride: Int
    public var frameStride: Int

    public init(height: Int = 768, width: Int = 768, frames: Int = 80, heightStride: Int = 704,
                widthStride: Int = 704, frameStride: Int = 56) {
        self.height = height
        self.width = width
        self.frames = frames
        self.heightStride = heightStride
        self.widthStride = widthStride
        self.frameStride = frameStride
    }
}

/// Keyframe planes a diffusion decode attends to (diffusers' `keyframe_latents` and
/// `keyframe_frame_indices`). Introduced in InferKit 0.4.0.
public struct NFKMLXLTX2DecodeKeyframes {
    /// Denormalized single-frame latents `[B, P, H, W, C]` on the decoded latent's grid, each the latent of a
    /// one-frame clip.
    public var latents: MLXArray
    /// The pixel frame of the decoded clip each plane sits at. A plane outside the clip still ranks by its
    /// distance in time.
    public var frameIndices: [Int]

    public init(latents: MLXArray, frameIndices: [Int]) {
        self.latents = latents
        self.frameIndices = frameIndices
    }
}

/// The LTX-2.5 diffusion decoder with its latent statistics.
public final class NFKMLXLTX2DiffusionDecoder {
    public let decoder: NFKMLXLTX2DiffusionDecoderNet
    /// The latents' per-channel mean and standard deviation the release carries.
    public let statistics: (mean: MLXArray, std: MLXArray)

    public init(decoder: NFKMLXLTX2DiffusionDecoderNet, statistics: (mean: MLXArray, std: MLXArray)) {
        self.decoder = decoder
        self.statistics = statistics
    }

    public var configuration: NFKMLXLTX2DiffusionDecoderConfiguration { decoder.configuration }

    /// Decodes a denormalized latent `[B, F, H, W, C]` → the clip `[B, 8 (F − 1) + 1, 32 H, 32 W, 3]` in
    /// about `−1…1`. `noise` draws the pixel noise each denoise starts from, given its shape; `tiling`,
    /// where set and the latent exceeds one tile, runs the last deterministic stage and stage 5 per tile.
    public func decode(_ latent: MLXArray, steps: Int? = nil, tiling: NFKMLXLTX2DecodeTiling? = nil,
                       noise: ([Int]) -> MLXArray) -> MLXArray {
        let c = configuration
        let steps = steps ?? c.defaultSteps
        let latent = latent.asType(decoder.convIn.weight.dtype)
        if let tiling, latent.dim(1) > tiling.frames / c.temporalCompression
            || latent.dim(2) > tiling.height / c.spatialCompression
            || latent.dim(3) > tiling.width / c.spatialCompression {
            return tiledDecode(latent, keyframes: nil, steps: steps, tiling: tiling, noise: noise)
        }
        let context = decoder.context(latent)
        eval(context)
        let shape = [latent.dim(0), context.dim(1), context.dim(2) * c.patchSize, context.dim(3) * c.patchSize,
                     c.outChannels]
        return decoder.denoise(context: context, sample: noise(shape).asType(context.dtype), steps: steps)
    }

    /// ``decode(_:steps:tiling:noise:)`` anchored on `keyframes`, as diffusers' `decode(z, keyframe_latents=,
    /// keyframe_frame_indices=)` does; nil decodes without them. The keyframes' pixel noise is drawn after the
    /// video's, per tile where the decode tiles. Throws where the planes disagree with the latent or the
    /// decoder lacks the keyframe tag. Introduced in InferKit 0.4.0.
    public func decode(_ latent: MLXArray, keyframes: NFKMLXLTX2DecodeKeyframes?, steps: Int? = nil,
                       tiling: NFKMLXLTX2DecodeTiling? = nil, noise: ([Int]) -> MLXArray) throws -> MLXArray {
        guard let keyframes else { return decode(latent, steps: steps, tiling: tiling, noise: noise) }
        try verify(keyframes, against: latent)
        let c = configuration
        let steps = steps ?? c.defaultSteps
        let latent = latent.asType(decoder.convIn.weight.dtype)
        let planes = NFKMLXLTX2DecodeKeyframes(latents: keyframes.latents.asType(latent.dtype),
                                               frameIndices: keyframes.frameIndices)
        if let tiling, latent.dim(1) > tiling.frames / c.temporalCompression
            || latent.dim(2) > tiling.height / c.spatialCompression
            || latent.dim(3) > tiling.width / c.spatialCompression {
            return tiledDecode(latent, keyframes: planes, steps: steps, tiling: tiling, noise: noise)
        }
        let features = decoder.earlyStages(latent, keyframes: planes.latents, frameIndices: planes.frameIndices)
        let last = decoder.lastStage(features.features, keyframes: features.keyframes, frameIndices: planes.frameIndices)
        eval(last.context, last.keyframeContext)
        let shape = [latent.dim(0), last.context.dim(1), last.context.dim(2) * c.patchSize,
                     last.context.dim(3) * c.patchSize, c.outChannels]
        let sample = noise(shape).asType(last.context.dtype)
        let keyframeSample = noise([shape[0], last.keyframeContext.dim(1)] + shape[2...]).asType(last.context.dtype)
        return decoder.denoise(context: last.context, sample: sample, keyframeContext: last.keyframeContext,
                               keyframeSample: keyframeSample, times: last.times, steps: steps)
    }

    /// Throws where `keyframes` cannot anchor a decode of `latent`, the checks of diffusers' `_check_keyframes`.
    func verify(_ keyframes: NFKMLXLTX2DecodeKeyframes, against latent: MLXArray) throws {
        let planes = keyframes.latents
        guard planes.ndim == 5 else {
            throw NFKMLXError.unsupportedConfiguration("keyframe latents are [B, P, H, W, C], not \(planes.shape)")
        }
        guard planes.dim(1) > 0 else {
            throw NFKMLXError.unsupportedConfiguration("a keyframe decode needs at least one plane")
        }
        guard keyframes.frameIndices.count == planes.dim(1) else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(planes.dim(1)) keyframe planes need as many frame indices, not \(keyframes.frameIndices.count)")
        }
        guard planes.dim(0) == latent.dim(0), planes.dim(2) == latent.dim(2), planes.dim(3) == latent.dim(3),
              planes.dim(4) == latent.dim(4) else {
            throw NFKMLXError.unsupportedConfiguration(
                "keyframe latents \(planes.shape) differ from the latent \(latent.shape) in batch, height, width, or channels")
        }
        guard keyframes.frameIndices.allSatisfy({ $0 >= 0 }) else {
            throw NFKMLXError.unsupportedConfiguration("keyframe frame indices are non-negative pixel frames")
        }
        guard decoder.typeEmbedding != nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "a keyframe decode needs the decoder's keyframe tag decoder.type_emb, which this decoder lacks")
        }
    }

    /// The planes a temporal tile spanning pixel frames `low ... high` carries, in their order: those inside
    /// the span and the nearest one on each side of it, which a frame near the tile's edge ranks first.
    static func planesForTile(_ indices: [Int], low: Int, high: Int) -> [Int] {
        var keep = indices.map { $0 >= low && $0 <= high }
        var before: Int?, after: Int?
        for (plane, frame) in indices.enumerated() {
            if frame < low, before.map({ frame > indices[$0] }) ?? true { before = plane }
            if frame > high, after.map({ frame < indices[$0] }) ?? true { after = plane }
        }
        for plane in [before, after].compactMap({ $0 }) {
            keep[plane] = true
        }
        return indices.indices.filter { keep[$0] }
    }

    /// The reference's tile intervals: overlapping `[start, end)` spans spaced `stride` apart, a trailing
    /// remnant shorter than `minimum` merged into the tile before it.
    static func intervals(length: Int, tile: Int, stride: Int, minimum: Int) -> [(Int, Int)] {
        guard length > tile else { return [(0, length)] }
        var starts = Array(Swift.stride(from: 0, to: length, by: stride))
        while starts.count > 1, length - starts[starts.count - 1] < minimum {
            starts.removeLast()
        }
        return starts.dropLast().map { ($0, min($0 + tile, length)) } + [(starts[starts.count - 1], length)]
    }

    /// `b` with its first `extent` positions on `axis` blended linearly from `a`'s last ones.
    static func blend(_ a: MLXArray, _ b: MLXArray, axis: Int, extent requested: Int) -> MLXArray {
        let extent = min(a.dim(axis), b.dim(axis), requested)
        guard extent > 0 else { return b }
        var shape = [Int](repeating: 1, count: b.ndim)
        shape[axis] = extent
        let weight = MLXArray((0 ..< extent).map { Float($0) / Float(extent) }).reshaped(shape).asType(b.dtype)
        func span(_ x: MLXArray, _ range: Range<Int>) -> MLXArray { x.take(MLXArray(range.map(Int32.init)), axis: axis) }
        let tail = span(a, (a.dim(axis) - extent) ..< a.dim(axis))
        let head = span(b, 0 ..< extent)
        let rest = span(b, extent ..< b.dim(axis))
        return concatenated([tail * (1 - weight) + head * weight, rest], axis: axis)
    }

    /// The reference's tiled decode: the early stages over the whole latent, the last deterministic stage
    /// and stage 5 per tile on the grid entering the last stage, the tiles blended over their overlaps. A
    /// one-step x0 decode draws each tile's noise; a multi-step one slices one canvas.
    ///
    /// With keyframes, each temporal tile carries ``planesForTile(_:low:high:)`` of its pixel span, cropped
    /// in height and width as the video is, and draws their noise after the video's.
    func tiledDecode(_ latent: MLXArray, keyframes: NFKMLXLTX2DecodeKeyframes?, steps: Int,
                     tiling: NFKMLXLTX2DecodeTiling, noise: ([Int]) -> MLXArray) -> MLXArray {
        let c = configuration
        let p = c.patchSize
        let stride = c.upsampleStrides[c.upsampleStrides.count - 1]
        let scale = (stride[0], stride[1] * p, stride[2] * p)
        let tile = (tiling.frames / scale.0, tiling.height / scale.1, tiling.width / scale.2)
        let step = (tiling.frameStride / scale.0, tiling.heightStride / scale.1, tiling.widthStride / scale.2)
        let lastKernel = c.stageKernels[c.stageKernels.count - 1]
        let minimum = (0 ..< 3).map { max(lastKernel[$0], (c.diffusionKernel[$0] + stride[$0] - 1) / stride[$0]) }

        let features: MLXArray
        var keyframeFeatures: MLXArray?
        if let keyframes {
            let carried = decoder.earlyStages(latent, keyframes: keyframes.latents, frameIndices: keyframes.frameIndices)
            (features, keyframeFeatures) = (carried.features, carried.keyframes)
            eval(carried.features, carried.keyframes)
        } else {
            features = decoder.earlyStages(latent)
            eval(features)
        }
        let ghost = c.trailingPadFrames * c.upsampleStrides.dropLast().reduce(1) { $0 * $1[0] }
        let frames = features.dim(1) - ghost
        let (height, width) = (features.dim(2), features.dim(3))
        let timeTiles = Self.intervals(length: frames, tile: tile.0, stride: step.0, minimum: minimum[0])
        let rowTiles = Self.intervals(length: height, tile: tile.1, stride: step.1, minimum: minimum[1])
        let colTiles = Self.intervals(length: width, tile: tile.2, stride: step.2, minimum: minimum[2])
        let blendFrames = (tile.0 - step.0) * scale.0
        let blendRows = (tile.1 - step.1) * scale.1
        let blendCols = (tile.2 - step.2) * scale.2
        let singleStep = steps == 1 && c.predictsSample
        let duplicates = scale.0 == 2 ? 1 : 0
        let canvas: MLXArray? = singleStep ? nil : noise([
            latent.dim(0), frames * scale.0 - duplicates, height * scale.1, width * scale.2, c.outChannels,
        ]).asType(features.dtype)

        var groups = [MLXArray]()
        for (t0, t1) in timeTiles {
            let origin = t0 == 0, trailing = t1 == frames
            let featureEnd = trailing ? features.dim(1) : t1
            let pixelStart = t0 * scale.0 - (origin ? 0 : duplicates)
            var tilePlanes: (features: MLXArray, frameIndices: [Int])?
            if let keyframes, let keyframeFeatures {
                let span = (t1 - t0) * scale.0 - (origin ? duplicates : 0)
                let kept = Self.planesForTile(keyframes.frameIndices, low: pixelStart, high: pixelStart + span - 1)
                tilePlanes = (keyframeFeatures.take(MLXArray(kept.map(Int32.init)), axis: 1),
                              kept.map { keyframes.frameIndices[$0] })
            }
            var rows = [[MLXArray]]()
            for (h0, h1) in rowTiles {
                var row = [MLXArray]()
                for (w0, w1) in colTiles {
                    let tileFeatures = features[0..., t0 ..< featureEnd, h0 ..< h1, w0 ..< w1]
                    let context: MLXArray
                    var planes: (context: MLXArray, times: [Float])?
                    if let tilePlanes {
                        let last = decoder.lastStage(
                            tileFeatures, keyframes: tilePlanes.features[0..., 0..., h0 ..< h1, w0 ..< w1],
                            frameIndices: tilePlanes.frameIndices, dropsLeadingFrame: origin,
                            cropsTrailingFrames: trailing, stageOrigin: Float(t0), pixelOrigin: Float(pixelStart))
                        context = last.context
                        planes = (last.keyframeContext, last.times)
                        eval(last.context, last.keyframeContext)
                    } else {
                        context = decoder.lastStage(tileFeatures, dropsLeadingFrame: origin, cropsTrailingFrames: trailing)
                        eval(context)
                    }
                    let shape = [latent.dim(0), context.dim(1), context.dim(2) * p, context.dim(3) * p, c.outChannels]
                    let sample: MLXArray
                    if let canvas {
                        sample = canvas[0..., pixelStart ..< pixelStart + shape[1],
                                        h0 * scale.1 ..< h0 * scale.1 + shape[2],
                                        w0 * scale.2 ..< w0 * scale.2 + shape[3]]
                    } else {
                        sample = noise(shape).asType(context.dtype)
                    }
                    let decoded: MLXArray
                    if let planes {
                        let planeSample = noise([shape[0], planes.context.dim(1)] + shape[2...]).asType(context.dtype)
                        decoded = decoder.denoise(context: context, sample: sample, keyframeContext: planes.context,
                                                  keyframeSample: planeSample, times: planes.times, steps: steps)
                    } else {
                        decoded = decoder.denoise(context: context, sample: sample, steps: steps)
                    }
                    eval(decoded)
                    row.append(decoded)
                }
                rows.append(row)
            }
            // The reference blends in place, so a tile's blended form is what the tiles after it blend from.
            var bands = [MLXArray]()
            for i in rows.indices {
                var pieces = [MLXArray]()
                for j in rows[i].indices {
                    var tile = rows[i][j]
                    if i > 0 { tile = Self.blend(rows[i - 1][j], tile, axis: 2, extent: blendRows) }
                    if j > 0 { tile = Self.blend(rows[i][j - 1], tile, axis: 3, extent: blendCols) }
                    rows[i][j] = tile
                    let keepRows = i < rows.count - 1 ? step.1 * scale.1 : tile.dim(2)
                    let keepCols = j < rows[i].count - 1 ? step.2 * scale.2 : tile.dim(3)
                    pieces.append(tile[0..., 0..., 0 ..< keepRows, 0 ..< keepCols])
                }
                bands.append(concatenated(pieces, axis: 3))
            }
            groups.append(concatenated(bands, axis: 2))
        }
        var result = [MLXArray]()
        for k in groups.indices {
            var group = groups[k]
            if k > 0 { group = Self.blend(groups[k - 1], group, axis: 1, extent: blendFrames) }
            groups[k] = group
            if k < groups.count - 1 {
                group = group[0..., 0 ..< (step.0 * scale.0 - (k == 0 ? duplicates : 0))]
            }
            result.append(group)
        }
        return concatenated(result, axis: 1)
    }
}

/// Reading, building, and loading the LTX-2.5 diffusion decoder.
public enum NFKMLXLTX2DiffusionDecoders {

    /// The geometry a `diffusion_decoder/config.json` describes.
    public static func configuration(fromHuggingFace url: URL) throws -> NFKMLXLTX2DiffusionDecoderConfiguration {
        guard let json = try JSONSerialization.jsonObject(with: try Data(contentsOf: url)) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent) is not a JSON object")
        }
        if let kind = json["_class_name"] as? String, kind != "LTX2VideoDiffusionDecoderModel" {
            throw NFKMLXError.unsupportedConfiguration("this reads an LTX-2 diffusion video decoder, not \(kind)")
        }
        let base = NFKMLXLTX2DiffusionDecoderConfiguration.ltx25
        func integer(_ key: String, _ fallback: Int) -> Int { (json[key] as? NSNumber)?.intValue ?? fallback }
        func integers(_ key: String, _ fallback: [Int]) -> [Int] {
            (json[key] as? [NSNumber])?.map(\.intValue) ?? fallback
        }
        func triples(_ key: String, _ fallback: [[Int]]) -> [[Int]] {
            (json[key] as? [[NSNumber]])?.map { $0.map(\.intValue) } ?? fallback
        }
        let output = json["decoder_model_output_type"] as? String ?? "x0"
        guard output == "x0" || output == "v" else {
            throw NFKMLXError.unsupportedConfiguration("a diffusion decoder predicts x0 or v, not \(output)")
        }
        let configuration = NFKMLXLTX2DiffusionDecoderConfiguration(
            outChannels: integer("out_channels", base.outChannels),
            latentChannels: integer("latent_channels", base.latentChannels),
            patchSize: integer("patch_size", base.patchSize),
            headDim: integer("decoder_head_dim", base.headDim),
            stageChannels: integers("decoder_stage_channels", base.stageChannels),
            stageDepths: integers("decoder_stage_depths", base.stageDepths),
            stageKernels: triples("decoder_stage_kernels", base.stageKernels),
            upsampleStrides: triples("decoder_upsample_strides", base.upsampleStrides),
            upsampleReductions: integers("decoder_upsample_channel_reductions", base.upsampleReductions),
            diffusionKernel: integers("decoder_stage5_kernel", base.diffusionKernel),
            timeEmbeddingDim: integer("decoder_t_emb_dim", base.timeEmbeddingDim),
            timestepScale: (json["decoder_timestep_scale_multiplier"] as? NSNumber)?.floatValue ?? base.timestepScale,
            predictsSample: output == "x0",
            defaultSteps: integer("decoder_num_inference_steps", base.defaultSteps),
            spatialCompression: integer("spatial_compression_ratio", base.spatialCompression),
            temporalCompression: integer("temporal_compression_ratio", base.temporalCompression),
            keyframeTypeEmbedding: json["decoder_keyframe_type_embedding"] as? Bool ?? false)
        if (json["scaling_factor"] as? NSNumber).map({ $0.doubleValue != 1 }) == true {
            throw NFKMLXError.unsupportedConfiguration("this decoder reads latents at a scaling factor of 1")
        }
        let stages = configuration.upsampleStrides.count
        guard configuration.stageChannels.count == stages + 1, configuration.stageDepths.count == stages + 1,
              configuration.stageKernels.count == stages, configuration.upsampleReductions.count == stages,
              configuration.headDim % 8 == 0 else {
            throw NFKMLXError.unsupportedConfiguration("the diffusion decoder's stage lists disagree in length")
        }
        for stage in 0 ..< stages
        where configuration.stageChannels[stage + 1] != configuration.stageChannels[stage] / configuration.upsampleReductions[stage] {
            throw NFKMLXError.unsupportedConfiguration(
                "stage \(stage + 1) of the diffusion decoder is not stage \(stage)'s width over its reduction")
        }
        return configuration
    }

    /// Loads a release's `diffusion_decoder/` directory at `precision` and returns the decoder with the
    /// latents' statistics. A checkpoint that carries `decoder.type_emb` loads it whatever its configuration
    /// states, as ltx-core reads it: LTX-2.5's first Diffusers release ships the tensor without the flag.
    public static func load(from directory: URL, precision: NFKMLXWeightPrecision = .float32) throws
        -> NFKMLXLTX2DiffusionDecoder {
        let configuration = try configuration(fromHuggingFace: directory.appendingPathComponent("config.json"))
        let arrays = try NFKMLXReleaseWeights.materializedArrays(
            inDirectory: directory, precision: precision,
            remap: { $0.hasPrefix("decoder.") || $0.hasPrefix("latents_") ? $0 : nil })
        return try decoder(arrays, configuration: configuration)
    }

    /// The decoder `configuration` describes, built from `decoder.`-prefixed tensors and the latent statistics;
    /// tensors that carry `decoder.type_emb` turn ``NFKMLXLTX2DiffusionDecoderConfiguration/keyframeTypeEmbedding``
    /// on.
    static func decoder(_ arrays: [(String, MLXArray)], configuration: NFKMLXLTX2DiffusionDecoderConfiguration) throws
        -> NFKMLXLTX2DiffusionDecoder {
        var configuration = configuration
        configuration.keyframeTypeEmbedding = configuration.keyframeTypeEmbedding
            || arrays.contains { $0.0 == typeEmbeddingKey }
        return try apply(arrays, to: NFKMLXLTX2DiffusionDecoderNet(configuration))
    }

    /// The release's keyframe tag.
    static let typeEmbeddingKey = "decoder.type_emb"

    /// Applies `decoder.`-prefixed tensors and the latent statistics. A net built without the keyframe tag
    /// leaves the tag unread, as diffusers does without `decoder_keyframe_type_embedding`.
    static func apply(_ arrays: [(String, MLXArray)], to net: NFKMLXLTX2DiffusionDecoderNet) throws
        -> NFKMLXLTX2DiffusionDecoder {
        var statistics = [String: MLXArray]()
        var mapped = [(String, MLXArray)]()
        for (key, value) in arrays {
            if key == "latents_mean" || key == "latents_std" {
                statistics[key] = value.asType(.float32)
            } else if key.hasPrefix("decoder."), key != typeEmbeddingKey || net.typeEmbedding != nil {
                mapped.append((String(key.dropFirst("decoder.".count)), value))
            }
        }
        try NFKMLXWeights.apply(mapped, to: net, verifyShapes: true)
        let channels = net.configuration.latentChannels
        return NFKMLXLTX2DiffusionDecoder(
            decoder: net, statistics: (statistics["latents_mean"] ?? MLXArray.zeros([channels]),
                                       statistics["latents_std"] ?? MLXArray.ones([channels])))
    }
}
