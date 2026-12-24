//
//  NFKMLXSkyReelsV2Pipeline.swift
//  InferKitMLX
//
//  SkyReels V2's diffusion-forcing sampler, diffusers' `SkyReelsV2DiffusionForcingPipeline` and its image-to-video
//  and video-to-video peers: every latent frame denoises on its own UniPC schedule, the frames step together or in a
//  staggered wave of causal blocks (`generate_timestep_matrix`), a clip longer than the base window grows window by
//  window from the latents its last window ends with, and a clean prefix (a start image, a video's tail, or the
//  previous window's overlap) holds its place, optionally under a little noise.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

/// The diffusion-forcing schedule of one window: the timestep each latent frame reads at each iteration, which
/// frames the iteration updates, and the frames it hands the transformer.
struct NFKSkyReelsTimestepMatrix: Equatable {
    /// Each iteration's timestep for every latent frame.
    var steps: [[Int]]
    /// Each iteration's frames the scheduler steps.
    var updates: [[Bool]]
    /// Each iteration's frames the transformer reads, as latent-frame bounds.
    var intervals: [Range<Int>]

    /// `generate_timestep_matrix`: `template` is the scheduler's timesteps, `preReady` the clean prefix frames, and
    /// `arStep` the iterations each causal block lags the one before it (0 steps them together).
    ///
    /// @discussion Each block counts its progress through `template` from 0 (not started) to `template.count + 1`
    /// (done): the first block, and any block whose predecessor is done, advances by one, every other block trails
    /// its predecessor by `arStep`, and the counts clamp to that range. A block updates where its count moved and is
    /// not done; it reads `999` before it starts, `template[count − 1]` while it runs, and 0 once done. A window
    /// longer than `baseLatentFrames` reads at most that many frames, its end moving on as the first block past it
    /// starts to update. The reference raises when `arStep` is below `template.count / (base blocks)` for such a
    /// window.
    static func diffusionForcing(latentFrames: Int, template: [Int], baseLatentFrames: Int, arStep: Int, preReady: Int,
                                 causalBlock: Int) throws -> NFKSkyReelsTimestepMatrix {
        let iterations = template.count + 1
        let blocks = latentFrames / causalBlock, baseBlocks = baseLatentFrames / causalBlock
        if baseBlocks < blocks, Double(arStep) < Double(template.count) / Double(baseBlocks) {
            let minimum = Int((Double(template.count) / Double(baseBlocks)).rounded(.up))
            throw NFKMLXError.unsupportedConfiguration("the autoregressive step is at least \(minimum) for this window")
        }
        let extended = [999] + template + [0]
        var previous = [Int](repeating: 0, count: blocks)
        for block in 0 ..< min(preReady / causalBlock, blocks) {
            previous[block] = iterations
        }
        var steps = [[Int]](), updates = [[Bool]]()
        while !previous.allSatisfy({ $0 >= iterations - 1 }) {
            var row = [Int](repeating: 0, count: blocks)
            for block in 0 ..< blocks {
                row[block] = block == 0 || previous[block - 1] >= iterations - 1
                    ? previous[block] + 1 : row[block - 1] - arStep
            }
            row = row.map { min(max($0, 0), iterations) }
            updates.append(zip(row, previous).map { $0 != $1 && $0 != iterations })
            steps.append(row.map { extended[$0] })
            previous = row
        }
        var terminal = baseBlocks
        var intervals = [Range<Int>]()
        for update in updates {
            if terminal < blocks, update[terminal] {
                terminal += 1
            }
            intervals.append(max(terminal - baseBlocks, 0) * causalBlock ..< terminal * causalBlock)
        }
        func expanded<T>(_ row: [T]) -> [T] { row.flatMap { Array(repeating: $0, count: causalBlock) } }
        return NFKSkyReelsTimestepMatrix(steps: steps.map(expanded), updates: updates.map(expanded), intervals: intervals)
    }
}

/// What a SkyReels V2 clip starts from: text alone, an image (and a last one), or a video it continues.
enum NFKSkyReelsSource {
    case text
    /// The standardized latents `[zDim, 1, H', W']` of the first image and of the last one, where given.
    case image(first: MLXArray, last: MLXArray?)
    /// The standardized latent `[zDim, T', H', W']` of the video's last `overlapHistory` frames.
    case video(tail: MLXArray)
}

/// The settings of one diffusion-forcing run, in latent frames.
struct NFKSkyReelsRun {
    /// The clip's latent frames, `(frames − 1) / 4 + 1`.
    var latentFrames: Int
    /// The window the transformer reads at most, in latent frames; nil runs the clip as one window.
    var baseLatentFrames: Int?
    /// The latent frames each later window reads back from the one before it.
    var overlapLatentFrames: Int?
    var steps: Int
    var guidance: Float
    var shift: Float
    var arStep: Int
    var causalBlock: Int
    /// The timestep a clean prefix frame reads under its added noise, 0 for none.
    var addNoiseCondition: Int
    /// The frame-rate class the transformer reads: 0 for 16 frames per second, 1 otherwise.
    var sampleInfo: Int
}

/// The diffusion-forcing sampler over one transformer.
struct NFKSkyReelsSampler {
    let transformer: NFKMLXWanTransformerNet
    let text: MLXArray
    let negative: MLXArray?
    let run: NFKSkyReelsRun
    /// The starting noise of window `iteration`, `[zDim, frames, H', W']`.
    let noise: (_ iteration: Int, _ shape: [Int]) -> MLXArray
    /// The noise a clean prefix takes at one step of one window, `shape` `[zDim, frames, H', W']`.
    let prefixNoise: (_ iteration: Int, _ step: Int, _ shape: [Int]) -> MLXArray
    /// Sees each transformer call's guided prediction, `(window, step, prediction)`.
    var observer: ((Int, Int, MLXArray) -> Void)?

    /// The window count and the window the clip runs in.
    private var windows: (count: Int, base: Int, long: Bool) {
        let frames = run.latentFrames
        guard let base = run.baseLatentFrames, let overlap = run.overlapLatentFrames, frames > base else {
            return (1, frames, false)
        }
        return (1 + (frames - base - 1) / (base - overlap) + 1, base, true)
    }

    /// The denoised latents `[zDim, F', H', W']` of the clip `source` starts, every window's new frames after the
    /// first's in turn. An image-to-video clip with a last image runs as one window, and its last latent frame,
    /// the end image's, leaves the result.
    func sample(_ source: NFKSkyReelsSource, height: Int, width: Int) throws -> MLXArray {
        let (count, base, long) = windows
        var schedule = NFKMLXUniPCScheduler(NFKMLXUniPCConfiguration(flowShift: run.shift))
        try schedule.setTimesteps(run.steps)
        schedule.lastSampleAliasesTheResult = true
        let template = schedule.timesteps.map { Int($0) }
        let overlap = run.overlapLatentFrames ?? 0
        var accumulated: MLXArray?
        var endFrames = 0
        if case let .image(_, last) = source, last != nil, long {
            throw NFKMLXError.unsupportedConfiguration("a clip that ends at an image runs as one window")
        }
        for iteration in 0 ..< count {
            var frames = long ? base : run.latentFrames
            var prefix: MLXArray?
            if let accumulated {
                prefix = Self.aligned(accumulated[0..., (accumulated.dim(1) - overlap)...], to: run.causalBlock)
                let finished = iteration * (base - overlap) + overlap
                frames = min(run.latentFrames - finished + overlap, base)
            } else {
                switch source {
                case .text: break
                case let .image(first, _): prefix = first
                case let .video(tail):
                    prefix = Self.aligned(tail, to: run.causalBlock)
                    frames = min(run.latentFrames, base)
                }
            }
            // The reference stores a prefix in the float32 latents after rounding it to the transformer's type.
            let dtype = NFKReferenceRounding.parameterType(of: transformer)
            func held(_ x: MLXArray) -> MLXArray { x.asType(dtype).asType(.float32) }
            var latents = noise(iteration, [transformer.config.outChannels, frames, height, width]).asType(.float32)
            let prefixFrames = prefix?.dim(1) ?? 0
            if let prefix {
                latents = concatenated([held(prefix), latents[0..., prefixFrames...]], axis: 1)
            }
            var matrixBase = frames
            if case let .image(_, last) = source {
                matrixBase = long ? base : run.latentFrames
                if let last {
                    latents = concatenated([latents, held(last)], axis: 1)
                    endFrames = last.dim(1)
                    frames += endFrames
                    matrixBase += endFrames
                }
            }
            var matrix = try NFKSkyReelsTimestepMatrix.diffusionForcing(
                latentFrames: frames, template: template, baseLatentFrames: matrixBase, arStep: run.arStep,
                preReady: prefixFrames, causalBlock: run.causalBlock)
            if endFrames > 0 {
                for row in matrix.steps.indices {
                    for frame in (frames - endFrames) ..< frames {
                        matrix.steps[row][frame] = 0
                        matrix.updates[row][frame] = false
                    }
                }
            }
            latents = try window(latents, matrix: matrix, prefixFrames: prefixFrames, schedule: schedule,
                                 iteration: iteration)
            accumulated = accumulated.map { concatenated([$0, latents[0..., overlap...]], axis: 1) } ?? latents
        }
        guard var result = accumulated else { return MLXArray.zeros([0]) }
        if endFrames > 0 {
            result = result[0..., ..<(result.dim(1) - endFrames)]
        }
        return result
    }

    /// `latents` cut to a whole number of causal blocks, dropping the latest frames.
    static func aligned(_ latents: MLXArray, to causalBlock: Int) -> MLXArray {
        let kept = latents.dim(1) - latents.dim(1) % causalBlock
        return kept == latents.dim(1) ? latents : latents[0..., ..<kept]
    }

    /// One window's denoising: each iteration hands the transformer the frames its interval names at their
    /// timesteps, guides, and steps every updated frame on its own scheduler.
    private func window(_ start: MLXArray, matrix: NFKSkyReelsTimestepMatrix, prefixFrames: Int,
                        schedule: NFKMLXUniPCScheduler, iteration: Int) throws -> MLXArray {
        var frames = (0 ..< start.dim(1)).map { start[0..., $0] }
        var schedulers = Array(repeating: schedule, count: frames.count)
        var taken = Array(repeating: 0, count: frames.count)
        let dtype = NFKReferenceRounding.parameterType(of: transformer)
        for (step, timesteps) in matrix.steps.enumerated() {
            // The reference slices past the clip's end to the clip's end.
            let interval = matrix.intervals[step].clamped(to: 0 ..< frames.count)
            var input = stacked(Array(frames[interval]), axis: 1).asType(dtype)
            var windowTimesteps = Array(timesteps[interval])
            if run.addNoiseCondition > 0, interval.lowerBound < prefixFrames {
                // The reference noises the window's frames from the interval's start to the prefix's end, counted
                // within the window, which are the prefix's own frames when the window starts at the clip's start.
                let noised = min(interval.lowerBound, input.dim(1)) ..< min(prefixFrames, input.dim(1))
                let factor = 0.001 * Float(run.addNoiseCondition)
                let shape = [input.dim(0), noised.count, input.dim(2), input.dim(3)]
                let mixed = input[0..., noised] * (1 - factor) + prefixNoise(iteration, step, shape).asType(dtype) * factor
                input = concatenated([input[0..., ..<noised.lowerBound], mixed, input[0..., noised.upperBound...]], axis: 1)
                for frame in noised {
                    windowTimesteps[frame] = run.addNoiseCondition
                }
            }
            let timesteps = windowTimesteps.map(Double.init)
            func predicted(_ text: MLXArray) -> MLXArray {
                transformer(input, text: text.asType(dtype), frameTimesteps: timesteps, frameRateClass: run.sampleInfo,
                            causalBlockFrames: run.causalBlock)
            }
            let conditioned = predicted(text)
            var velocity = conditioned
            if run.guidance > 1, let negative {
                let unconditioned = predicted(negative)
                velocity = NFKReferenceRounding.guided(unconditioned, conditioned, scale: run.guidance)
            }
            try transformer.verifyStream()
            observer?(iteration, step, velocity)
            for frame in interval where matrix.updates[step][frame] {
                frames[frame] = schedulers[frame].step(velocity: velocity[0..., frame - interval.lowerBound],
                                                       sample: frames[frame], index: taken[frame])
                taken[frame] += 1
            }
            eval(frames)
            try NFKMLXRunScope.finished(iteration * matrix.steps.count + step + 1, of: windows.count * matrix.steps.count)
        }
        return stacked(frames, axis: 1)
    }
}
