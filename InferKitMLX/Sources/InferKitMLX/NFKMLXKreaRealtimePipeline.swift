//
//  NFKMLXKreaRealtimePipeline.swift
//  InferKitMLX
//
//  Krea Realtime 14B's streaming sampler (krea/krea-realtime-video's modular blocks, `WanRTBlocks`, Apache-2.0): a
//  clip generated a causal block of latent frames at a time over a Self-Forcing-distilled Wan 2.1 14B, the key-value
//  cache rebuilt before each block from the latest frames, and each block decoded as it is denoised.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

extension NFKSelfForcingSchedule {
    /// Krea's denoising timesteps (`WanRTSetTimestepsStep`): `linspace(strength · 1000, 0, steps)` truncated to whole
    /// steps, each read as entry `1000 − s` of the flow schedule's timesteps with 0 appended.
    func streamingTimesteps(steps: Int, strength: Float) throws -> [Float] {
        guard steps > 0 else {
            throw NFKMLXError.unsupportedConfiguration("a Krea Realtime block needs at least one denoising step")
        }
        guard strength > 0, strength <= 1 else {
            throw NFKMLXError.unsupportedConfiguration("a Krea Realtime strength lies in (0, 1], not \(strength)")
        }
        return try warped(Self.linspace(from: Float(Double(strength) * 1000), to: 0, count: steps).map { Int($0) })
    }
}

/// What a Krea Realtime stream carries from one block to the next.
final class NFKKreaRealtimeStream {
    /// The keys and values of the context frames, rebuilt before every block after the first.
    let cache = NFKMLXWanKeyValueCache()
    /// The decoder's causal cache, carried so the blocks decode as one clip.
    let decode = NFKWanDecodeStream()
    /// The blocks generated so far.
    var blocks = 0
    /// The last block's denoised latent `[C, framesPerBlock, H, W]`.
    var previous: MLXArray?
    /// The latest decoded frames, each `[1, height, width, 3]` in −1…1 (`frame_cache_context`).
    var decodedFrames = [MLXArray]()
    /// The latest input frames of a streamed video-to-video clip, each `[1, height, width, 3]` in −1…1.
    var inputFrames = [MLXArray]()
}

/// One Krea Realtime block after another, sampled as `WanRTBlocks` samples them when called once per block.
struct NFKKreaRealtimeSampler {
    let pipeline: NFKMLXWanPipeline
    let transformer: NFKMLXWanTransformerNet
    let schedule: NFKSelfForcingSchedule
    /// The timesteps each block is denoised over, the last giving the block's output.
    let timesteps: [Float]
    /// The latent frames of a block (`num_frames_per_block`).
    let framesPerBlock: Int
    /// The latent frames the cache is rebuilt from before each block (`kv_cache_num_frames`).
    let contextFrames: Int
    /// The noise the loop draws after step `step` of block `block`, in the shape of the block's latent.
    let stepNoise: (_ block: Int, _ step: Int, _ shape: [Int]) -> MLXArray
    /// Each named intermediate, for parity tests; `call` is every transformer pass's prediction in turn, the cache's
    /// rebuilding passes among them.
    var observer: ((String, MLXArray) -> Void)?

    /// The decoded frames a stream keeps for its first context frame (`1 + (kv_cache_num_frames − 1) · 4`).
    var decodedFrameWindow: Int { 1 + (contextFrames - 1) * 4 }

    /// Denoises `start` (`[C, framesPerBlock, H, W]`, the block's noised latent) as the stream's next block, and
    /// decodes it. Returns the block's latent and its frames `[T, height, width, 3]` in −1…1.
    func next(_ start: MLXArray, text: MLXArray, stream: NFKKreaRealtimeStream) throws -> (latent: MLXArray, frames: MLXArray) {
        guard start.dim(1) == framesPerBlock else {
            throw NFKMLXError.unsupportedConfiguration(
                "a Krea Realtime block holds \(framesPerBlock) latent frames, not \(start.dim(1))")
        }
        let block = stream.blocks
        if block > 0 {
            try recompute(stream, text: text, type: start.dtype)
        }
        var x = start
        var denoised = x
        for (step, timestep) in timesteps.enumerated() {
            let velocity = transformer(x, text: text, timestep: Double(timestep), cache: stream.cache)
            observer?("call", velocity)
            denoised = x - schedule.sigma(at: timestep) * velocity
            observer?("block\(block).step\(step)", denoised)
            if step + 1 < timesteps.count {
                let sigma = schedule.sigma(at: timesteps[step + 1])
                x = (1 - sigma) * denoised + sigma * stepNoise(block, step, denoised.shape)
            }
            eval(x, denoised)
            try NFKMLXRunScope.finished(step + 1, of: timesteps.count)
        }
        observer?("block\(block)", denoised)
        let frames = pipeline.decode(denoised.asType(.float32), continuing: stream.decode)[0]
        stream.decodedFrames = Array((stream.decodedFrames + (0 ..< frames.dim(0)).map { frames[$0 ..< $0 + 1] })
            .suffix(decodedFrameWindow))
        stream.previous = denoised
        stream.blocks += 1
        return (denoised, frames)
    }

    /// Rebuilds the cache from the latest frames (`WanRTRecomputeKVCache`): the last block's first `contextFrames`
    /// latent frames until a block's worth has been generated; after that its last `contextFrames − 1`, behind the
    /// encoding of the oldest decoded frame kept, as an image's latent. The frames pass at timestep 0 under the
    /// block-causal mask into an emptied cache, at the rotary frames from 0.
    private func recompute(_ stream: NFKKreaRealtimeStream, text: MLXArray, type: DType) throws {
        guard let previous = stream.previous else { return }
        let generated = (stream.blocks - 1) * framesPerBlock
        let context: MLXArray
        if generated < contextFrames {
            context = previous[0..., 0 ..< contextFrames]
        } else {
            guard let oldest = stream.decodedFrames.first else {
                throw NFKMLXError.unsupportedConfiguration("a Krea Realtime stream holds no decoded frame to re-encode")
            }
            let anchor = pipeline.normalizedMoments(oldest).mean.asType(type)
            observer?("anchor\(stream.blocks)", anchor)
            let tail = previous[0..., 1...]
            context = concatenated([anchor, tail[0..., (tail.dim(1) - (contextFrames - 1))...]], axis: 1)
        }
        stream.cache.reset()
        stream.cache.recordsContext = true
        let prediction = transformer(context, text: text, timestep: 0, cache: stream.cache, causalBlockFrames: framesPerBlock)
        observer?("call", prediction)
        stream.cache.recordsContext = false
        stream.cache.materialize()
    }

    /// A clip `[T, height, width, 3]` in −1…1 as the encoder's normalized latent `[C, F, H, W]`, the posterior's mean
    /// (`retrieve_latents(…, sample_mode="argmax")`).
    func encoded(_ clip: MLXArray) -> MLXArray {
        pipeline.normalizedMoments(clip).mean
    }
}
