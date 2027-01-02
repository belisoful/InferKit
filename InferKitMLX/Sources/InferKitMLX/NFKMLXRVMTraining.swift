//
//  NFKMLXRVMTraining.swift
//  InferKitMLX
//
//  Fine-tuning Robust Video Matting on a consumer's own clips. The loss is written from the terms of the paper (Lin et al.,
//  "Robust High-Resolution Video Matting with Temporal Guidance", 2021) and measured against the authors' release
//  (PeterL1n/RobustVideoMatting at 53d74c6).
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// The four stages Robust Video Matting's authors train in, each a set of rates for the network's parts.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXRVMStage)
public enum NFKMLXRVMStage: Int, Sendable {
    /// Short clips at a low resolution, over a backbone that knows only ImageNet.
    case shortClips
    /// Longer clips at half the rates.
    case longClips
    /// Full-size clips through the guided filter, which starts training here.
    case fullSize
    /// Other subjects at full size: the authors' last stage, and the one that suits a released network.
    case refinement

    /// Adam's rate for each part of the network. The two output projections train at the decoder's.
    public var learningRates: (backbone: Float, context: Float, decoder: Float, refiner: Float) {
        switch self {
        case .shortClips: return (1e-4, 2e-4, 2e-4, 0)
        case .longClips: return (5e-5, 1e-4, 1e-4, 0)
        case .fullSize: return (1e-5, 1e-5, 1e-5, 2e-4)
        case .refinement: return (1e-5, 1e-5, 5e-5, 2e-4)
        }
    }
}

/// Which parameters a Robust Video Matting fine-tune trains.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXRVMTrainable)
public enum NFKMLXRVMTrainable: Int, Sendable {
    /// Everything after the backbone, which keeps the release's weights and running statistics. This suits a short run: the
    /// matte at inference follows within tens of updates.
    case decoder
    /// Every parameter, as the reference trains. The encoder's running statistics move by 1% an update, so on footage unlike
    /// the release's the matte at inference follows only after a few hundred updates.
    case everything
}

/// Footage to train from: a subject with its matte and a scene to put it in, or frames with the subject's mask.
///
/// @discussion Every frame of one clip is a `CGImage` of one size. A matte is grayscale, white on the subject.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXRVMFootage)
public final class NFKMLXRVMFootage: NSObject, @unchecked Sendable {
    /// The subject's own colors, or the whole frames when the footage has a mask.
    let pictures: [CGImage]
    /// The mattes, or the masks.
    let mattes: [CGImage]
    /// The scene behind the subject. Nil when the pictures are whole frames.
    let backgrounds: [CGImage]?

    /// Footage of a cut-out subject. Each example composites it over the background.
    ///
    /// - Parameters:
    ///   - foregrounds: the subject's colors, unmultiplied, frame by frame.
    ///   - mattes: how much of the subject covers each pixel.
    ///   - backgrounds: the scene's frames, or one still picture.
    @objc(initWithForegrounds:mattes:backgrounds:error:)
    public init(foregrounds: [Any], mattes: [Any], backgrounds: [Any]) throws {
        pictures = try foregrounds.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        self.mattes = try mattes.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let scene = try backgrounds.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        self.backgrounds = scene
        super.init()
        guard !scene.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("the subject needs a background: one picture or a clip")
        }
        try Self.requireOneSize(scene, "background")
        try validate()
    }

    /// Footage of whole frames with a hard mask of the subject, for the segmentation steps the reference mixes in.
    @objc(initWithFrames:masks:error:)
    public init(frames: [Any], masks: [Any]) throws {
        pictures = try frames.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        mattes = try masks.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        backgrounds = nil
        super.init()
        try validate()
    }

    private func validate() throws {
        guard !pictures.isEmpty, pictures.count == mattes.count else {
            throw NFKMLXError.trainingDataMismatch("footage needs one matte for each frame; got \(pictures.count) frames and "
                                                  + "\(mattes.count) mattes")
        }
        try Self.requireOneSize(pictures + mattes, "frame and matte")
    }

    private static func requireOneSize(_ images: [CGImage], _ name: String) throws {
        let first = images[0]
        for image in images where image.width != first.width || image.height != first.height {
            throw NFKMLXError.trainingDataMismatch("every \(name) of a clip is one size; got \(first.width)×\(first.height) and "
                                                  + "\(image.width)×\(image.height)")
        }
    }
}

/// One clip as a training step reads it.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXRVMTrainingClip {
    /// The frames the network reads, `[T, H, W, 3]` in `0...1`.
    public var frames: MLXArray
    /// The subject's own colors, `[T, H, W, 3]`. Nil for a clip with a hard mask, which trains the segmentation head.
    public var foreground: MLXArray?
    /// The matte, or the mask, `[T, H, W, 1]` in `0...1`.
    public var matte: MLXArray

    /// A subject composited over a scene: `foreground` and `background` `[T, H, W, 3]`, `matte` `[T, H, W, 1]`.
    public init(foreground: MLXArray, matte: MLXArray, background: MLXArray) {
        frames = foreground * matte + background * (1 - matte)
        self.foreground = foreground
        self.matte = matte
    }

    /// Whole frames `[T, H, W, 3]` with a hard mask `[T, H, W, 1]`.
    public init(frames: MLXArray, mask: MLXArray) {
        self.frames = frames
        foreground = nil
        matte = mask
    }
}

/// The paper's loss.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXRVMObjective {

    /// The matting loss: the matte's mean difference, its difference over a Laplacian pyramid, and how its change from frame
    /// to frame differs; then the same first and last terms of the subject's colors where the true matte is not zero.
    ///
    /// Each argument is `[N, T, H, W, C]`. A clip of one frame has no change to score.
    public static func matting(foreground: MLXArray, matte: MLXArray, trueForeground: MLXArray, trueMatte: MLXArray) -> MLXArray {
        var total = MLXArray(Float(0))
        for (_, term) in terms(foreground: foreground, matte: matte, trueForeground: trueForeground, trueMatte: trueMatte) {
            total = total + term
        }
        return total
    }

    /// The segmentation loss: the mean binary cross-entropy of the head's output, before its sigmoid, against the mask.
    public static func segmentation(_ logits: MLXArray, mask: MLXArray) -> MLXArray {
        let logits = NFKFloat64Layers.full(logits)
        return (maximum(logits, 0) - logits * mask + log1p(NFKFloat64Layers.exponential(-abs(logits)))).mean()
    }

    /// The matting loss's terms, by the reference's names.
    static func terms(foreground: MLXArray, matte: MLXArray, trueForeground: MLXArray,
                      trueMatte: MLXArray) -> KeyValuePairs<String, MLXArray> {
        let matte = NFKFloat64Layers.full(matte), covered = (trueMatte .> 0).asType(.float32)
        let colors = NFKFloat64Layers.full(foreground) * covered, trueColors = trueForeground * covered
        return ["pha_l1": abs(matte - trueMatte).mean(),
                "pha_laplacian": laplacian(flat(matte), flat(trueMatte)),
                "pha_coherence": coherence(matte, trueMatte),
                "fgr_l1": abs(colors - trueColors).mean(),
                "fgr_coherence": coherence(colors, trueColors)]
    }

    private static func flat(_ x: MLXArray) -> MLXArray {
        x.reshaped([x.dim(0) * x.dim(1), x.dim(2), x.dim(3), x.dim(4)])
    }

    /// Five times the mean squared difference between two clips' changes from each frame to the next.
    private static func coherence(_ clip: MLXArray, _ truth: MLXArray) -> MLXArray {
        let count = clip.dim(1)
        guard count > 1 else { return MLXArray(Float(0)) }
        let error = clip - truth
        return 5 * (error[0..., 1...] - error[0..., 0 ..< count - 1]).square().mean()
    }

    /// The mean difference of two mattes' Laplacian pyramids over five levels, each level weighed twice the finer one's, over
    /// five. A pyramid is linear, so one pyramid of the difference holds every level's.
    private static func laplacian(_ matte: MLXArray, _ truth: MLXArray) -> MLXArray {
        let levels = 5
        var image = matte - truth
        var total = MLXArray(Float(0))
        for level in 0 ..< levels {
            // An odd edge is left out, so the coarser level lands back on this one.
            image = image[0..., 0 ..< image.dim(1) / 2 * 2, 0 ..< image.dim(2) / 2 * 2]
            let coarse = blurred(image)[0..., .stride(by: 2), .stride(by: 2)]
            total = total + Float(1 << level) * abs(image - expanded(coarse)).mean()
            image = coarse
        }
        return total / Float(levels)
    }

    /// Burt and Adelson's five-tap binomial filter in both directions, the border reflected.
    private static func blurred(_ x: MLXArray) -> MLXArray {
        func reflected(_ count: Int) -> MLXArray {
            var places: [Int32] = [2, 1]
            for place in 0 ..< count {
                places.append(Int32(place))
            }
            places.append(Int32(count - 2))
            places.append(Int32(count - 3))
            return MLXArray(places)
        }
        let taps: [Float] = [1, 4, 6, 4, 1]
        var kernel = [Float]()
        for row in taps {
            for column in taps {
                kernel.append(row * column / 256)
            }
        }
        let bordered = x.take(reflected(x.dim(1)), axis: 1).take(reflected(x.dim(2)), axis: 2)
        return NFKFloat64Convolution.convolve(bordered, MLXArray(kernel, [1, 5, 5, 1]).asType(x.dtype))
    }

    /// Twice the size: zeros between the samples, filled in by the filter.
    private static func expanded(_ x: MLXArray) -> MLXArray {
        let (count, height, width) = (x.dim(0), x.dim(1), x.dim(2))
        let zeros = MLXArray.zeros([count, height, width, 1])
        let rows = concatenated([4 * x, zeros], axis: 3).reshaped([count, height, width * 2, 1])
        let empty = MLXArray.zeros([count, height, width * 2, 1])
        return blurred(stacked([rows, empty], axis: 2).reshaped([count, height * 2, width * 2, 1]))
    }
}

/// What one training pass runs through.
enum NFKRVMTrainingPass: Int32 {
    /// The matting head at full size.
    case matting
    /// The matting head on reduced frames, lifted by the guided filter.
    case refined
    /// The segmentation head.
    case segmentation
}

extension NFKRVMReferenceGRU {
    /// Runs a clip from the empty state, `[N · T, h, w, c]` in and out.
    func overClips(_ x: MLXArray, count: Int) -> MLXArray {
        let length = x.dim(0) / count
        let clips = x.reshaped([count, length, x.dim(1), x.dim(2), x.dim(3)])
        var state: MLXArray?
        var outputs = [MLXArray]()
        for frame in 0 ..< length {
            let next = self(clips[0..., frame], state: state)
            outputs.append(next)
            state = next
        }
        return stacked(outputs, axis: 1).reshaped(x.shape)
    }
}

extension NFKRVMDecoder {
    /// The decoder over whole clips: each stage's convolution reads every frame at once, so its normalization sees them all,
    /// and its recurrent unit walks each clip.
    func overClips(_ source: MLXArray, _ f1: MLXArray, _ f2: MLXArray, _ f3: MLXArray, _ f4: MLXArray, count: Int) -> MLXArray {
        func recurrent(_ x: MLXArray, _ gru: NFKRVMReferenceGRU) -> MLXArray {
            let halves = x.split(parts: 2, axis: 3)
            return concatenated([halves[0], gru.overClips(halves[1], count: count)], axis: 3)
        }
        let s1 = Self.pooledHalf(source), s2 = Self.pooledHalf(s1), s3 = Self.pooledHalf(s2)
        let x4 = recurrent(f4, decode4.gru)
        let x3 = recurrent(decode3.fused(x4, skip: f3, source: s3), decode3.gru)
        let x2 = recurrent(decode2.fused(x3, skip: f2, source: s2), decode2.gru)
        let x1 = recurrent(decode1.fused(x2, skip: f1, source: s1), decode1.gru)
        return decode0(x1, source: source)
    }
}

extension NFKMLXRVMNet {

    /// The network over whole clips from the empty state, as the reference trains it.
    ///
    /// - Parameters:
    ///   - frames: `[N, T, H, W, 3]` in `0...1`.
    ///   - pass: the head and the size to run at.
    ///   - downsampleRatio: the size ``NFKRVMTrainingPass/refined`` runs the network at.
    /// - Returns: `[N, T, H, W, 3]` and `[N, T, H, W, 1]` in `0...1`, or a nil foreground and the mask before its sigmoid.
    func trainingOutput(_ frames: MLXArray, pass: NFKRVMTrainingPass, downsampleRatio: Float) -> (foreground: MLXArray?, matte: MLXArray) {
        let (count, length, height, width) = (frames.dim(0), frames.dim(1), frames.dim(2), frames.dim(3))
        func clips(_ x: MLXArray) -> MLXArray { x.reshaped([count, length, x.dim(1), x.dim(2), x.dim(3)]) }
        let source = frames.reshaped([count * length, height, width, 3])
        let base = pass != .refined ? source
            : NFKMLXResample.resizeBilinear(source, height: Int((Float(height) * downsampleRatio).rounded()),
                                            width: Int((Float(width) * downsampleRatio).rounded()))
        let (f1, f2, f3, encoded) = encode(base)
        let hidden = decoder.overClips(base, f1, f2, f3, aspp(encoded), count: count)
        guard pass != .segmentation else {
            return (nil, clips(projectSeg(hidden)))
        }
        let projected = projectMat(hidden)
        var (residual, matte) = (projected[.ellipsis, 0 ..< 3], projected[.ellipsis, 3 ..< 4])
        if pass == .refined {
            (residual, matte) = refiner(fineSource: source, baseSource: base, baseForeground: residual, baseAlpha: matte,
                                        baseHidden: hidden)
        }
        return (clips(clip(residual + source, min: 0, max: 1)), clips(clip(matte, min: 0, max: 1)))
    }

    /// Thaws what a run trains, and of that only what one of `passes` has reached.
    ///
    /// torch's Adam begins a parameter's step count at its first gradient, so a head or the filter stays frozen until a pass
    /// runs through it. From then on it takes part in every update, as under the torch 1.9 the reference pins: a pass that
    /// leaves it out hands it a gradient of zero, and its momentum still moves it.
    func prepare(training trainable: NFKMLXRVMTrainable, reached passes: [NFKRVMTrainingPass]? = nil) {
        unfreeze()
        if trainable == .decoder {
            backbone.freeze()
        }
        if let passes {
            if !passes.contains(where: { $0 != .segmentation }) {
                projectMat.freeze()
            }
            if !passes.contains(.segmentation) {
                projectSeg.freeze()
            }
            if !passes.contains(.refined) {
                refiner.freeze()
            }
        }
        NFKMLXTrainer.freezeHeldState(of: self)
    }

    /// The reference's Adam: one rate for each part of the network.
    static func rateScale(_ key: String, rates: (backbone: Float, context: Float, decoder: Float, refiner: Float)) -> Float {
        if key.hasPrefix("backbone.") { return rates.backbone }
        if key.hasPrefix("aspp.") { return rates.context }
        return key.hasPrefix("refiner.") ? rates.refiner : rates.decoder
    }
}

extension NFKMLXRVM {

    /// Builds the matting network itself, ready to fine-tune.
    ///
    /// - Parameters:
    ///   - weightsURL: a release, or a file `NFKMLXWeights.save` wrote. Nil leaves the network untrained.
    ///   - configuration: the encoder's geometry, which the weights must fit.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, configuration: NFKMLXRVMConfiguration = .large) throws -> NFKMLXRVMNet {
        let net = NFKMLXRVMNet(configuration)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        return net
    }

    /// Reads one training clip from footage: a run of frames, scaled and cropped to one size.
    ///
    /// A short clip repeats. With a seed the clip varies as the reference's does:
    ///
    /// - It starts anywhere and plays at half to five times its speed, forward or backward, over a background that does the
    ///   same. The subject and the scene are each mirrored half of the time.
    /// - The subject turns, shifts, leans, and shrinks to as little as half, and the scene grows by up to a half, for the
    ///   whole clip. Either may also drift from the first frame to the last. A subject that is one picture nearly always does.
    /// - The colors, the grain, the sharpness, and the focus change in some clips, and some pause for a few frames.
    /// - Whole frames with a mask take the reference's changes for such footage: a crop, colors, and the mirror.
    ///
    /// - Parameters:
    ///   - footage: the frames and what is known of them.
    ///   - length: how many frames.
    ///   - width: the width in pixels, 64 or more.
    ///   - height: the height in pixels, 64 or more.
    ///   - seed: draws the changes. Nil reads the first frames as they are.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingClip(_ footage: NFKMLXRVMFootage, length: Int, width: Int, height: Int,
                                    seed: UInt64? = nil) throws -> NFKMLXRVMTrainingClip {
        try clip(footage, length: length, width: width, height: height, seed: seed, recolors: true)
    }

    /// ``trainingClip(_:length:width:height:seed:)``, or its changes of place alone.
    static func clip(_ footage: NFKMLXRVMFootage, length: Int, width: Int, height: Int, seed: UInt64?,
                     recolors: Bool) throws -> NFKMLXRVMTrainingClip {
        guard length > 0, width >= 64, height >= 64 else {
            throw NFKMLXError.trainingDataMismatch("a clip has a frame or more, 64 pixels or more a side; got \(length) at "
                                                  + "\(width)×\(height)")
        }
        var generator = NFKMLXSplitMix64(seed: seed ?? 0)
        func places(in count: Int) -> [Int] {
            guard seed != nil, count > 1 else { return (0 ..< length).map { $0 % count } }
            let speeds: [Double] = [0.5, 1, 2, 3, 4, 5]
            let speed = speeds.randomElement(using: &generator) ?? 1
            let start = Int.random(in: 0 ..< count, using: &generator)
            let forward = (0 ..< length).map { (frame: Int) -> Int in
                let away = Int(Double(frame) * speed)
                return (start + away) % count
            }
            return Bool.random(using: &generator) ? forward : forward.reversed()
        }
        func read(_ images: [CGImage], _ places: [Int]) throws -> [MLXArray] {
            var known = [Int: MLXArray]()
            for place in Set(places) {
                known[place] = try NFKMLXTrainingData.tensor(images[place])
            }
            return places.compactMap { known[$0] }
        }
        func levels(_ frames: [MLXArray], channels: Int) -> [NFKPillowPicture] {
            frames.map { frame in
                let picture = NFKPillowPicture(reduced(frame, to: max(width, height)))
                guard channels == 1 else { return picture }
                return NFKPillowPicture(pixels: picture.lightness, width: picture.width, height: picture.height, channels: 1)
            }
        }
        func mirrored(_ clips: [MLXArray]) -> [MLXArray] {
            guard Bool.random(using: &generator) else { return clips }
            return clips.map { $0.take(MLXArray((0 ..< width).reversed().map { Int32($0) }), axis: 2) }
        }
        let order = places(in: footage.pictures.count)
        let pictures = try read(footage.pictures, order), mattes = try read(footage.mattes, order)
        let example: NFKMLXRVMTrainingClip
        if let backgrounds = footage.backgrounds {
            let scene = try read(backgrounds, places(in: backgrounds.count))
            if seed != nil {
                let changes: NFKRVMClipChanges = footage.pictures.count == 1 ? .still : .video
                let moved = changes.moved(subject: levels(pictures, channels: 3), matte: levels(mattes, channels: 1),
                                          scene: levels(scene, channels: 3), using: &generator)
                func sized(_ frames: [NFKPillowPicture]) -> MLXArray { stretched(frames.map(\.tensor), width: width, height: height) }
                let front = mirrored([sized(moved.subject), sized(moved.matte)])
                var clip = (subject: front[0], matte: front[1], scene: mirrored([sized(moved.scene)])[0])
                if recolors {
                    clip = changes.varied(subject: clip.subject, matte: clip.matte, scene: clip.scene, using: &generator)
                }
                example = NFKMLXRVMTrainingClip(foreground: clip.subject, matte: clip.matte, background: clip.scene)
            } else {
                example = NFKMLXRVMTrainingClip(foreground: try filled(pictures, width: width, height: height),
                                                matte: try filled(mattes, width: width, height: height).mean(axis: 3, keepDims: true),
                                                background: try filled(scene, width: width, height: height))
            }
        } else {
            var frames: MLXArray, mask: MLXArray
            if seed != nil {
                let region = maskRegion(pictures[0], width: width, height: height, using: &generator)
                frames = resized(MLX.stacked(pictures)[0..., region.rows, region.columns], width: width, height: height)
                mask = resized(MLX.stacked(mattes)[0..., region.rows, region.columns], width: width, height: height)
                if recolors {
                    frames = maskedColors(frames, using: &generator)
                }
                let pair = mirrored([frames, mask])
                (frames, mask) = (pair[0], pair[1])
            } else {
                frames = try filled(pictures, width: width, height: height)
                mask = try filled(mattes, width: width, height: height)
            }
            example = NFKMLXRVMTrainingClip(frames: frames, mask: (mask.mean(axis: 3, keepDims: true) .> 0.5).asType(.float32))
        }
        eval([example.frames, example.matte] + (example.foreground.map { [$0] } ?? []))
        return example
    }

    /// Every frame scaled to cover the size, and cut to its middle.
    private static func filled(_ frames: [MLXArray], width: Int, height: Int) throws -> MLXArray {
        MLX.stacked(try frames.map { try filled($0, width: width, height: height) })
    }

    /// A picture `[H, W, C]` whose shorter side is at most `side`, as the reference reads its files.
    private static func reduced(_ picture: MLXArray, to side: Int) -> MLXArray {
        let (height, width) = (picture.dim(0), picture.dim(1)), scale = Double(side) / Double(min(height, width))
        guard scale < 1 else { return picture }
        return NFKMLXResample.resizeAntialiased(picture.expandedDimensions(axis: 0), height: Int(scale * Double(height)),
                                                width: Int(scale * Double(width)))[0]
    }

    /// A clip `[T, H, W, C]` at another size.
    private static func resized(_ clip: MLXArray, width: Int, height: Int) -> MLXArray {
        guard clip.dim(1) != height || clip.dim(2) != width else { return clip }
        return clip.dim(1) > height || clip.dim(2) > width
            ? NFKMLXResample.resizeAntialiased(clip, height: height, width: width)
            : NFKMLXResample.resizeBilinear(clip, height: height, width: width)
    }

    /// The largest middle region within a tenth of the size's shape, stretched to the size.
    private static func stretched(_ frames: [MLXArray], width: Int, height: Int) -> MLXArray {
        let (rows, columns) = (frames[0].dim(0), frames[0].dim(1)), shape = Double(width) / Double(height)
        let wide = Double(columns) / Double(rows) / shape
        let across = wide > 1.1 ? min(Int((Double(rows) * 1.1 * shape).rounded()), columns) : columns
        let down = wide < 0.9 ? min(Int((Double(columns) / (0.9 * shape)).rounded()), rows) : rows
        let left = (columns - across) / 2, top = (rows - down) / 2
        return resized(MLX.stacked(frames)[0..., top ..< top + down, left ..< left + across], width: width, height: height)
    }

    /// A region of four fifths of the frame or more, within a tenth of the size's shape, anywhere it fits.
    private static func maskRegion(_ frame: MLXArray, width: Int, height: Int,
                                   using generator: inout NFKMLXSplitMix64) -> (rows: Range<Int>, columns: Range<Int>) {
        let (rows, columns) = (frame.dim(0), frame.dim(1)), shape = Double(width) / Double(height)
        for _ in 0 ..< 10 {
            let area = Double(rows * columns) * Double.random(in: 0.8 ... 1, using: &generator)
            let ratio = shape * exp(Double.random(in: log(0.9) ... log(1.1), using: &generator))
            let across = Int((area * ratio).squareRoot().rounded()), down = Int((area / ratio).squareRoot().rounded())
            guard across > 0, across <= columns, down > 0, down <= rows else { continue }
            let top = Int.random(in: 0 ... rows - down, using: &generator)
            let left = Int.random(in: 0 ... columns - across, using: &generator)
            return (top ..< top + down, left ..< left + across)
        }
        // The frame's shape is too far from the size's, so the middle stands in.
        let across = min(columns, Int(Double(rows) * shape)), down = min(rows, Int(Double(columns) / shape))
        let top = (rows - down) / 2, left = (columns - across) / 2
        return (top ..< top + down, left ..< left + across)
    }

    /// One change of color for a whole clip, and one clip in twenty without any.
    private static func maskedColors(_ clip: MLXArray, using generator: inout NFKMLXSplitMix64) -> MLXArray {
        let jitter = NFKColorJitter(strength: 0.3, hue: 0.15, using: &generator)
        let changed = jitter.changes.reduce(clip) { clip, next in
            let amounts = [Double](repeating: next.amount, count: clip.dim(0))
            switch next.change {
            case .brightness: return NFKTensorPicture.brightness(clip, amounts)
            case .contrast: return NFKTensorPicture.contrast(clip, amounts)
            case .saturation: return NFKTensorPicture.saturation(clip, amounts)
            case .hue: return NFKTensorPicture.hue(clip, amounts)
            }
        }
        guard Double.random(in: 0 ..< 1, using: &generator) < 0.05 else { return changed }
        return repeated(NFKTensorPicture.gray(changed), count: 3, axis: 3)
    }

    /// Scales a picture `[H, W, C]` to cover the size, and cuts the middle.
    private static func filled(_ picture: MLXArray, width: Int, height: Int) throws -> MLXArray {
        let scale = max(Double(width) / Double(picture.dim(1)), Double(height) / Double(picture.dim(0)))
        let columns = max(Int((Double(picture.dim(1)) * scale).rounded()), width)
        let rows = max(Int((Double(picture.dim(0)) * scale).rounded()), height)
        let batched = picture.expandedDimensions(axis: 0)
        let resized = scale < 1 ? NFKMLXResample.resizeAntialiased(batched, height: rows, width: columns)
            : NFKMLXResample.resizeBilinear(batched, height: rows, width: columns)
        let top = (rows - height) / 2, left = (columns - width) / 2
        return resized[0, top ..< top + height, left ..< left + width]
    }

    /// Fine-tunes the network on clips, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:configuration:)`` to build, this to train, and
    /// `NFKMLXWeights.save` to write a file `backendWithVariant:weightsURL:error:` loads at the same encoder.
    ///
    /// The reference makes three updates in turn: a matting clip at a reduced size, a full-size one through the guided
    /// filter, and a segmentation clip, which holds the network to whole people. A step here is one of them, chosen by its
    /// clips and `downsampleRatio`.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - clips: one batch per step, from ``trainingClip(_:length:width:height:seed:)``: clips of one size and length, all
    ///     with a subject's colors or all with masks. The normalizations read every frame of the batch, so a step needs
    ///     several. The reference reads one clip of 15 to 50 frames on each of four GPUs. An error it throws ends the run.
    ///   - downsampleRatio: the size a matting step runs the network at, below one through the guided filter; the
    ///     reference's full-size steps use 0.25. It scales both sides to whole pixels.
    ///   - stage: the parts' rates.
    ///   - trainable: ``NFKMLXRVMTrainable/everything`` is the reference's. ``NFKMLXRVMTrainable/decoder`` suits a run of
    ///     fewer than a few hundred updates.
    ///   - optimizer: nil uses torch's Adam at the stage's rates, held constant.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - steps: how many updates to train for.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - learningRateSchedule: the schedule over the run. Nil is the reference's constant rate.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// Memory grows with the frames and their area. Call it off the render
    /// thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXRVMNet, clips: @escaping (Int) throws -> [NFKMLXRVMTrainingClip],
        downsampleRatio: @escaping (Int) -> Float = { _ in 1 }, stage: NFKMLXRVMStage = .refinement,
        trainable: NFKMLXRVMTrainable = .everything, optimizer: Optimizer? = nil, steps: Int, clipGradientNorm: Float? = nil,
        precision: NFKMLXTrainingPrecision = .float32, learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        typealias Batch = (arrays: [MLXArray], pass: NFKRVMTrainingPass, ratio: Float)
        func batch(_ step: Int) throws -> Batch {
            let examples = try clips(step), ratio = downsampleRatio(step)
            try validate(examples, ratio: ratio)
            var arrays = [MLX.stacked(examples.map(\.frames)), MLX.stacked(examples.map(\.matte))]
            let colors = examples.compactMap(\.foreground)
            guard !colors.isEmpty else {
                return (arrays, .segmentation, 1)
            }
            arrays.append(MLX.stacked(colors))
            return (arrays, ratio == 1 ? .matting : .refined, ratio)
        }
        var latest = try batch(0)
        // The passes the run has taken, whose heads train. A resumed run places them before its first batch.
        var reached = [NFKRVMTrainingPass](), placed = false
        let carried = NFKMLXCarriedState(
            name: "reached", arrays: { ["passes": MLXArray(reached.map(\.rawValue))] },
            restore: { reached = $0["passes"]?.asArray(Int32.self).compactMap(NFKRVMTrainingPass.init) ?? [] })
        let rates = stage.learningRates
        defer { net.prepare(training: trainable) }
        return try NFKMLXFineTune.run(
            net,
            carrying: [carried],
            freezing: { net.prepare(training: trainable) },
            optimizer: optimizer,
            reference: {
                NFKMLXReferenceOptimizers.adamW(learningRate: rates.decoder, over: net) { key in
                    (NFKMLXRVMNet.rateScale(key, rates: rates) / rates.decoder, 0)
                }
            },
            referenceSchedule: { .constant },
            steps: steps,
            arrays: { step in
                if step > 0 {
                    latest = try batch(step)
                }
                if !placed || !reached.contains(latest.pass) {
                    placed = true
                    reached += reached.contains(latest.pass) ? [] : [latest.pass]
                    net.prepare(training: trainable, reached: reached)
                }
                return latest.arrays
            },
            loss: { net, arrays in
                let output = net.trainingOutput(arrays[0], pass: latest.pass, downsampleRatio: latest.ratio)
                guard let foreground = output.foreground else {
                    return NFKMLXRVMObjective.segmentation(output.matte, mask: arrays[1])
                }
                return NFKMLXRVMObjective.matting(foreground: foreground, matte: output.matte, trueForeground: arrays[2],
                                                  trueMatte: arrays[1])
            },
            clipGradientNorm: clipGradientNorm, precision: precision, learningRateSchedule: learningRateSchedule,
            checkpoint: checkpoint, observer: observer)
    }

    private static func validate(_ clips: [NFKMLXRVMTrainingClip], ratio: Float) throws {
        guard let first = clips.first, first.frames.ndim == 4 else {
            throw NFKMLXError.trainingDataMismatch("a step needs at least one clip")
        }
        let (length, height, width) = (first.frames.dim(0), first.frames.dim(1), first.frames.dim(2))
        guard length > 0, height >= 64, width >= 64 else {
            throw NFKMLXError.trainingDataMismatch("a clip is 64 pixels or more a side; got \(width)×\(height)")
        }
        for clip in clips {
            guard clip.frames.shape == [length, height, width, 3], clip.matte.shape == [length, height, width, 1],
                  clip.foreground.map({ $0.shape == [length, height, width, 3] }) ?? true,
                  (clip.foreground == nil) == (first.foreground == nil) else {
                throw NFKMLXError.trainingDataMismatch("a step's clips are all \(length) frames of \(width)×\(height), and all "
                                                      + "have a subject's colors or none does")
            }
        }
        let sides = [Float(height) * ratio, Float(width) * ratio]
        guard ratio > 0, ratio <= 1, sides.allSatisfy({ abs($0 - $0.rounded()) < 1e-3 && $0 >= 16 }) else {
            throw NFKMLXError.trainingDataMismatch("a downsample ratio of \(ratio) does not scale \(width)×\(height) to whole pixels")
        }
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXRVM backendWithVariant:weightsURL:error:]` loads the result at the same variant. Where the footage
    /// holds clips of both kinds, the steps alternate between them. Blocking; call it off the main and render threads.
    /// Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - variant: the encoder to train.
    ///   - weightsURL: a release, or a file an earlier run wrote.
    ///   - footage: the clips to train on.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithVariant:weightsURL:footage:options:outputURL:error:)
    public static func fineTune(variant: NFKMLXRVMVariant, weightsURL: URL, footage: [NFKMLXRVMFootage],
                                options: NFKMLXRVMFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        guard !footage.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("the run needs footage")
        }
        let net = try network(weightsURL: weightsURL, configuration: specs(for: variant).configuration)
        let kinds = [footage.filter { $0.backgrounds != nil }, footage.filter { $0.backgrounds == nil }].filter { !$0.isEmpty }
        let size = max(options.batchSize, 1), seed = options.seed
        let samplers = kinds.map { NFKMLXBatchSampler(count: $0.count, batchSize: size, seed: seed) }
        let losses = try fineTune(
            net, clips: { step in
                let kind = step % kinds.count
                return try samplers[kind].indices(forStep: step / kinds.count).enumerated().map { slot, index in
                    try trainingClip(kinds[kind][index], length: options.length, width: options.width, height: options.height,
                                     seed: seed &+ UInt64(step * size + slot))
                }
            },
            downsampleRatio: { _ in options.downsampleRatio }, stage: options.stage, trainable: options.trainable,
            steps: options.steps, clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

// MARK: - Objective-C

/// The settings of a Robust Video Matting fine-tune from Objective-C.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXRVMFineTuneOptions)
public final class NFKMLXRVMFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 100
    /// How many clips each step reads.
    @objc public var batchSize = 1
    /// How many frames each clip holds. The normalizations read them together, so a step needs several.
    @objc public var length = 12
    /// The clip's width in pixels, 64 or more.
    @objc public var width = 512
    /// The clip's height in pixels, 64 or more.
    @objc public var height = 512
    /// The size a matting step runs the network at. Below one, the guided filter lifts the result and trains.
    @objc public var downsampleRatio: Float = 1
    /// Adam's rates.
    @objc public var stage = NFKMLXRVMStage.refinement
    /// Which parameters move.
    @objc public var trainable = NFKMLXRVMTrainable.everything
    /// Bounds the global gradient norm; 0, the default, leaves it alone as the reference does.
    @objc public var clipGradientNorm: Float = 0
    /// Seeds the order of the footage and what each clip draws.
    @objc public var seed: UInt64 = 0
}
