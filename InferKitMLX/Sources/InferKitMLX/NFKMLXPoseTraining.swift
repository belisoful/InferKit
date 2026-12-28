//
//  NFKMLXPoseTraining.swift
//  InferKitMLX
//
//  Fine-tuning the top-down pose networks on a consumer's own people and joints: ViTPose (ViTAE-Transformer/ViTPose at
//  c050ed2, on mmpose 0.x) and SimpleBaseline (microsoft/human-pose-estimation.pytorch at 49f3f44). Both regress one
//  Gaussian per joint with a mean square error the joints' visibility weighs. They differ in the crop's geometry, the
//  Gaussian's center, the optimizer, and the schedule.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

// MARK: - Data

/// One labeled person: a picture, the joints in it, and where the person is.
///
/// The joints are the `NFKKeypoint`s the pose backends return, so a corrected prediction is a label. A position is
/// normalized to the picture from its top left, `index` is the joint's channel, and a confidence of 0 marks a joint as
/// unlabeled, as does leaving it out.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXPoseTrainingPicture)
public final class NFKMLXPoseTrainingPicture: NSObject {
    /// The picture, a `CGImage` or another image the backends read.
    @objc public let image: Any
    /// The labeled joints.
    @objc public let pose: [NFKKeypoint]
    /// The person's box. Nil takes the whole picture, squeezed to the network's input as the backends squeeze it. A box
    /// is grown to the input's proportions and a quarter more, as the references crop.
    @objc public let person: NFKDetection?

    @objc(initWithImage:pose:person:)
    public init(image: Any, pose: [NFKKeypoint], person: NFKDetection? = nil) {
        self.image = image
        self.pose = pose
        self.person = person
        super.init()
    }
}

/// What the augmentation knows about a set of joints.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXPoseSkeleton)
public final class NFKMLXPoseSkeleton: NSObject, @unchecked Sendable {
    /// The pairs of joints that change places in a mirrored picture, a left one with its right one.
    @objc public let flipPairs: [[Int]]
    /// The joints of the upper body. A crop of half a body keeps these or the others. Empty turns that crop off.
    @objc public let upperBody: [Int]

    @objc(initWithFlipPairs:upperBody:)
    public init(flipPairs: [[Int]], upperBody: [Int] = []) {
        self.flipPairs = flipPairs
        self.upperBody = upperBody
        super.init()
    }

    /// COCO's 17 joints, which the released networks find.
    @objc(cocoSkeleton)
    public static let coco = NFKMLXPoseSkeleton(flipPairs: stride(from: 1, to: 17, by: 2).map { [$0, $0 + 1] },
                                                upperBody: Array(0 ..< 11))
}

/// One person as a pose network trains on them.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXPoseTrainingExample {
    /// The normalized crop, `[inputHeight, inputWidth, 3]`.
    public var image: MLXArray
    /// One Gaussian per joint, `[h, w, joints]` at the network's heatmap size.
    public var heatmaps: MLXArray
    /// `[joints]`: 1 for a labeled joint inside the crop, 0 for one the loss ignores.
    public var weights: MLXArray

    public init(image: MLXArray, heatmaps: MLXArray, weights: MLXArray) {
        self.image = image
        self.heatmaps = heatmaps
        self.weights = weights
    }
}

/// Which parameters a pose fine-tune moves.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXPoseTrainable)
public enum NFKMLXPoseTrainable: Int, Sendable {
    /// The heatmap head over a frozen backbone, which suits a small set and new joints.
    case head
    /// Every parameter, as the references train.
    case everything
}

// MARK: - The objective

/// `JointsMSELoss` with target weights: the mean square error of the weighted heatmaps, averaged over the joints.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXHeatmapObjective: Sendable {
    /// The loss's factor: 1 in ViTPose's trainer, a half in SimpleBaseline's.
    public var scale: Float

    public init(scale: Float = 1) {
        self.scale = scale
    }

    /// - Parameters:
    ///   - heatmaps: `[N, h, w, joints]`.
    ///   - target: the same shape.
    ///   - weights: `[N, joints]`.
    public func loss(heatmaps: MLXArray, target: MLXArray, weights: MLXArray) -> MLXArray {
        let weighed = weights.reshaped([weights.dim(0), 1, 1, weights.dim(1)])
        let error = (heatmaps.asType(.float32) - target) * weighed
        return error.square().mean() * scale
    }
}

/// A network the heatmap objective trains.
protocol NFKPoseNetwork: Module {
    func heatmaps(_ images: MLXArray) -> MLXArray
    var geometry: NFKPoseGeometry { get }
}

/// The sizes a pose network reads and writes.
struct NFKPoseGeometry: Equatable {
    var inputWidth: Int
    var inputHeight: Int
    var heatmapWidth: Int
    var heatmapHeight: Int
    var joints: Int
}

/// A joint in pixels.
struct NFKPoseJoint {
    var x = 0.0
    var y = 0.0
    var visible = false
}

/// A 2 by 3 affine map from the picture's pixels to the crop's.
struct NFKPoseTransform {
    var a, b, c, d, e, f: Double

    func apply(_ x: Double, _ y: Double) -> (x: Double, y: Double) {
        (a * x + b * y + c, d * x + e * y + f)
    }

    var inverse: NFKPoseTransform {
        let determinant = a * e - b * d
        let (p, q, r, s) = (e / determinant, -b / determinant, -d / determinant, a / determinant)
        return NFKPoseTransform(a: p, b: q, c: -(p * c + q * f), d: r, e: s, f: -(r * c + s * f))
    }

    /// The map of the picture mirrored left to right, from the picture as it is.
    func mirrored(width: Int) -> NFKPoseTransform {
        NFKPoseTransform(a: -a, b: b, c: a * Double(width - 1) + c, d: -d, e: e, f: d * Double(width - 1) + f)
    }
}

/// The region of the picture a crop covers.
struct NFKPoseRegion {
    var centerX: Double
    var centerY: Double
    var width: Double
    var height: Double
    /// Degrees.
    var rotation = 0.0
}

/// How one reference reads its pictures.
struct NFKPoseStyle {
    /// Unbiased data processing (Huang et al., CVPR 2020): pixels are points, so a side of `n` spans `n − 1`, and a
    /// Gaussian is centered between cells.
    var unbiased: Bool
    /// The deviation and the bound of the random scale.
    var scale: Double
    /// Moves a box's center at random, and crops half of a body.
    var reframes: Bool

    static let vitPose = NFKPoseStyle(unbiased: true, scale: 0.5, reframes: true)
    static let simpleBaseline = NFKPoseStyle(unbiased: false, scale: 0.3, reframes: false)

    /// `get_warp_matrix` for unbiased processing, `get_affine_transform` otherwise.
    func transform(_ region: NFKPoseRegion, to geometry: NFKPoseGeometry) -> NFKPoseTransform {
        let less = unbiased ? 1.0 : 0
        let across = Double(geometry.inputWidth) - less, down = Double(geometry.inputHeight) - less
        let scaleX = across / region.width, scaleY = down / region.height
        // The two references turn a positive angle opposite ways.
        let angle = (unbiased ? region.rotation : -region.rotation) * .pi / 180
        let (cosine, sine) = (cos(angle), sin(angle))
        let (x, y) = (region.centerX, region.centerY)
        return NFKPoseTransform(a: cosine * scaleX, b: -sine * scaleX, c: across / 2 - scaleX * (cosine * x - sine * y),
                                d: sine * scaleY, e: cosine * scaleY, f: down / 2 - scaleY * (sine * x + cosine * y))
    }

    /// The heatmaps and the weights of joints in the crop's pixels: `_udp_generate_target` for unbiased processing,
    /// `generate_target` otherwise, at their deviation of two cells.
    func target(_ joints: [NFKPoseJoint], geometry: NFKPoseGeometry) -> (heatmaps: MLXArray, weights: MLXArray) {
        let (width, height, count) = (geometry.heatmapWidth, geometry.heatmapHeight, joints.count)
        let less = unbiased ? 1.0 : 0
        let strideX = (Double(geometry.inputWidth) - less) / (Double(width) - less)
        let strideY = (Double(geometry.inputHeight) - less) / (Double(height) - less)
        let deviation = 2.0, reach = 6
        var maps = [Float](repeating: 0, count: width * height * count)
        var weights = [Float](repeating: 0, count: count)
        for (index, joint) in joints.enumerated() where joint.visible {
            let x = joint.x / strideX, y = joint.y / strideY
            let column = Int(x + 0.5), row = Int(y + 0.5)
            guard column - reach < width, row - reach < height, column + reach + 1 >= 0, row + reach + 1 >= 0 else {
                continue
            }
            weights[index] = 1
            let centerX = unbiased ? x : Double(column), centerY = unbiased ? y : Double(row)
            for r in max(row - reach, 0) ..< max(min(row + reach + 1, height), 0) {
                for c in max(column - reach, 0) ..< max(min(column + reach + 1, width), 0) {
                    let dx = Double(c) - centerX, dy = Double(r) - centerY
                    let distance: Double = dx * dx + dy * dy
                    maps[(r * width + c) * count + index] = Float(exp(-distance / (2 * deviation * deviation)))
                }
            }
        }
        return (MLXArray(maps, [height, width, count]), MLXArray(weights))
    }
}

// MARK: - Shared recipe

enum NFKPoseRecipe {

    /// The standard normal draw NumPy's `randn` stands for.
    static func normal(_ generator: inout NFKMLXSplitMix64) -> Double {
        let radius = sqrt(-2 * log(1 - Double.random(in: 0 ..< 1, using: &generator)))
        return radius * cos(2 * .pi * Double.random(in: 0 ..< 1, using: &generator))
    }

    static func chance(_ probability: Double, _ generator: inout NFKMLXSplitMix64) -> Bool {
        Double.random(in: 0 ..< 1, using: &generator) < probability
    }

    /// Widens a region to the input's proportions.
    static func proportioned(_ region: NFKPoseRegion, to geometry: NFKPoseGeometry) -> NFKPoseRegion {
        let ratio = Double(geometry.inputWidth) / Double(geometry.inputHeight)
        var region = region
        if region.width > ratio * region.height {
            region.height = region.width / ratio
        } else {
            region.width = region.height * ratio
        }
        return region
    }

    /// `half_body_transform`: the region around the visible joints of one half of the body.
    static func halfBody(_ joints: [NFKPoseJoint], skeleton: NFKMLXPoseSkeleton, geometry: NFKPoseGeometry,
                         generator: inout NFKMLXSplitMix64) -> NFKPoseRegion? {
        let visible = joints.enumerated().filter { $0.element.visible }
        let upper = visible.filter { skeleton.upperBody.contains($0.offset) }.map(\.element)
        let lower = visible.filter { !skeleton.upperBody.contains($0.offset) }.map(\.element)
        // The reference compares a normal draw with 0.5, so the upper body wins about seven times in ten.
        let prefersUpper = normal(&generator) < 0.5
        let chosen = (prefersUpper && upper.count > 2) || lower.count <= 2 ? upper : lower
        guard chosen.count >= 2 else { return nil }
        let xs = chosen.map(\.x), ys = chosen.map(\.y), count = Double(chosen.count)
        let region = NFKPoseRegion(centerX: xs.reduce(0, +) / count, centerY: ys.reduce(0, +) / count,
                                   width: xs.max()! - xs.min()!, height: ys.max()! - ys.min()!)
        guard region.width > 0 || region.height > 0 else { return nil }
        var grown = proportioned(region, to: geometry)
        grown.width *= 1.5
        grown.height *= 1.5
        return grown
    }

    /// The picture's joints in its pixels.
    static func joints(_ pose: [NFKKeypoint], count: Int, width: Int, height: Int) throws -> [NFKPoseJoint] {
        var joints = [NFKPoseJoint](repeating: NFKPoseJoint(), count: count)
        for keypoint in pose where keypoint.confidence > 0 {
            guard (0 ..< count).contains(keypoint.index) else {
                throw NFKMLXError.trainingDataMismatch("joint \(keypoint.index) is outside the network's \(count)")
            }
            joints[keypoint.index] = NFKPoseJoint(x: Double(keypoint.position.x) * Double(width),
                                                  y: Double(keypoint.position.y) * Double(height), visible: true)
        }
        guard joints.contains(where: \.visible) else {
            throw NFKMLXError.trainingDataMismatch("a training picture needs at least one labeled joint")
        }
        return joints
    }

    static func region(_ person: NFKDetection?, width: Int, height: Int, geometry: NFKPoseGeometry, style: NFKPoseStyle,
                       generator: inout NFKMLXSplitMix64, augments: Bool) throws -> NFKPoseRegion {
        guard let person else {
            return NFKPoseRegion(centerX: Double(width) / 2, centerY: Double(height) / 2, width: Double(width),
                                 height: Double(height))
        }
        let box = person.boundingBox
        guard box.width > 0, box.height > 0 else {
            throw NFKMLXError.trainingDataMismatch("the person's box is empty")
        }
        var region = NFKPoseRegion(centerX: Double(box.midX) * Double(width), centerY: Double(box.midY) * Double(height),
                                   width: Double(box.width) * Double(width), height: Double(box.height) * Double(height))
        if augments, style.reframes, chance(0.3, &generator) {
            region.centerX += 0.4 * Double.random(in: -0.5 ..< 0.5, using: &generator) * region.width
            region.centerY += 0.4 * Double.random(in: -0.5 ..< 0.5, using: &generator) * region.height
        }
        region = proportioned(region, to: geometry)
        region.width *= 1.25
        region.height *= 1.25
        return region
    }

    /// Reads one example as a reference's loader does. A nil seed crops and changes nothing else.
    static func example(_ picture: NFKMLXPoseTrainingPicture, geometry: NFKPoseGeometry, style: NFKPoseStyle,
                        skeleton: NFKMLXPoseSkeleton?, seed: UInt64?,
                        normalized: (MLXArray) -> MLXArray) throws -> NFKMLXPoseTrainingExample {
        let image = try NFKMLXImageBridge.cgImage(fromValue: picture.image)
        let (width, height) = (image.width, image.height)
        let skeleton = skeleton ?? (geometry.joints == 17 ? .coco : nil)
        var generator = NFKMLXSplitMix64(seed: seed ?? 0)
        var joints = try joints(picture.pose, count: geometry.joints, width: width, height: height)
        var region = try region(picture.person, width: width, height: height, geometry: geometry, style: style,
                                generator: &generator, augments: seed != nil)
        var mirrored = false
        if seed != nil {
            if let skeleton, chance(0.5, &generator) {
                mirrored = true
                joints = try mirroredJoints(joints, skeleton: skeleton, width: width)
                region.centerX = Double(width) - region.centerX - 1
            }
            if style.reframes, let skeleton, !skeleton.upperBody.isEmpty, joints.filter(\.visible).count > 8,
               chance(0.3, &generator),
               let half = halfBody(joints, skeleton: skeleton, geometry: geometry, generator: &generator) {
                region = half
            }
            let factor = min(max(normal(&generator) * style.scale + 1, 1 - style.scale), 1 + style.scale)
            region.width *= factor
            region.height *= factor
            let turn = min(max(normal(&generator) * 40, -80), 80)
            region.rotation = chance(0.6, &generator) ? turn : 0
        }

        let transform = style.transform(region, to: geometry)
        for index in joints.indices where joints[index].visible {
            (joints[index].x, joints[index].y) = transform.apply(joints[index].x, joints[index].y)
        }
        let target = style.target(joints, geometry: geometry)
        let crop = warped(try NFKMLXTrainingData.tensor(image), by: mirrored ? transform.mirrored(width: width) : transform,
                          geometry: geometry)
        let example = NFKMLXPoseTrainingExample(image: normalized(crop), heatmaps: target.heatmaps, weights: target.weights)
        eval(example.image, example.heatmaps, example.weights)
        return example
    }

    /// `fliplr_joints`.
    static func mirroredJoints(_ joints: [NFKPoseJoint], skeleton: NFKMLXPoseSkeleton, width: Int) throws -> [NFKPoseJoint] {
        var mirrored = joints
        for pair in skeleton.flipPairs {
            guard pair.count == 2, pair.allSatisfy(joints.indices.contains) else {
                throw NFKMLXError.trainingDataMismatch("the skeleton's pair \(pair) does not name two of the \(joints.count) joints")
            }
            mirrored[pair[0]] = joints[pair[1]]
            mirrored[pair[1]] = joints[pair[0]]
        }
        for index in mirrored.indices {
            mirrored[index].x = Double(width - 1) - mirrored[index].x
        }
        return mirrored
    }

    /// The crop `[inputHeight, inputWidth, 3]` of a picture `[H, W, 3]`, bilinear with black outside, read back from
    /// 8 bits.
    static func warped(_ picture: MLXArray, by transform: NFKPoseTransform, geometry: NFKPoseGeometry) -> MLXArray {
        let (width, height) = (geometry.inputWidth, geometry.inputHeight)
        let back = transform.inverse
        let columns = MLXArray((0 ..< width).map { Float($0) }, [1, width])
        let rows = MLXArray((0 ..< height).map { Float($0) }, [height, 1])
        func along(_ x: Double, _ y: Double, _ offset: Double) -> MLXArray {
            let sum: MLXArray = columns * Float(x) + rows * Float(y)
            return (sum + Float(offset)).reshaped([-1])
        }
        let flat = picture.reshaped([-1, 3])
        let sampled = NFKMLXTripoSR.bilinearSample(flat, sampleY: along(back.d, back.e, back.f),
                                                   sampleX: along(back.a, back.b, back.c),
                                                   height: picture.dim(0), width: picture.dim(1))
        return (round(sampled * 255) / 255).reshaped([height, width, 3])
    }

    static func validate(_ batch: [NFKMLXPoseTrainingExample], _ geometry: NFKPoseGeometry) throws {
        guard !batch.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a batch needs at least one example")
        }
        for example in batch {
            guard example.image.shape == [geometry.inputHeight, geometry.inputWidth, 3],
                  example.heatmaps.shape == [geometry.heatmapHeight, geometry.heatmapWidth, geometry.joints],
                  example.weights.shape == [geometry.joints] else {
                throw NFKMLXError.trainingDataMismatch(
                    "the network reads \(geometry.inputHeight)×\(geometry.inputWidth) and writes \(geometry.joints) maps of "
                    + "\(geometry.heatmapHeight)×\(geometry.heatmapWidth); got \(example.image.shape) and \(example.heatmaps.shape)")
            }
        }
    }

    static func run<Net: NFKPoseNetwork>(
        _ net: Net, examples: @escaping (Int) throws -> [NFKMLXPoseTrainingExample], objective: NFKMLXHeatmapObjective,
        freezing: () -> Void, optimizer: Optimizer?, reference: () -> Optimizer, referenceSchedule: NFKMLXLearningRateSchedule,
        steps: Int, clipGradientNorm: Float?, accumulationSteps: Int, precision: NFKMLXTrainingPrecision,
        learningRateSchedule: NFKMLXLearningRateSchedule?, checkpoint: NFKMLXTrainingCheckpoint?, seed: UInt64?,
        observer: NFKMLXTrainer.Observer?
    ) throws -> [Float] {
        let geometry = net.geometry
        func batch(_ step: Int) throws -> [MLXArray] {
            let batch = try examples(step)
            try validate(batch, geometry)
            return [MLX.stacked(batch.map(\.image)), MLX.stacked(batch.map(\.heatmaps)), MLX.stacked(batch.map(\.weights))]
        }
        let first = try batch(0)
        return try NFKMLXFineTune.run(
            net,
            freezing: freezing,
            optimizer: optimizer,
            reference: reference,
            referenceSchedule: { referenceSchedule },
            steps: steps,
            arrays: { step in step == 0 ? first : try batch(step) },
            loss: { net, arrays in
                objective.loss(heatmaps: net.heatmaps(arrays[0]), target: arrays[1], weights: arrays[2])
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: observer)
    }

    /// Replaces a checkpoint's heatmap convolution when the network finds another number of joints, at the references'
    /// initialization: weights of deviation 0.001, no bias.
    static func retargeted(_ mapped: [(String, MLXArray)], layer: String, joints: Int) -> [(String, MLXArray)] {
        guard let weight = mapped.first(where: { $0.0 == layer + ".weight" })?.1, weight.dim(0) != joints else {
            return mapped
        }
        let shape = [joints] + weight.shape.dropFirst()
        return mapped.map { key, value in
            switch key {
            case layer + ".weight": return (key, MLXRandom.normal(shape) * 0.001)
            case layer + ".bias": return (key, MLXArray.zeros([joints]))
            default: return (key, value)
            }
        }
    }
}

// MARK: - ViTPose

extension NFKMLXVitPoseConfiguration {
    var geometry: NFKPoseGeometry {
        let scale = decoder == .simple ? scaleFactor : 4
        return NFKPoseGeometry(inputWidth: inputWidth, inputHeight: inputHeight, heatmapWidth: gridWidth * scale,
                               heatmapHeight: gridHeight * scale, joints: keypointCount)
    }
}

extension NFKMLXVitPoseNet: NFKPoseNetwork {
    var geometry: NFKPoseGeometry { configuration.geometry }
}

extension NFKMLXVitPose {

    /// The reference's AdamW rate. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 5e-4

    /// Builds the network itself, ready to fine-tune: from a release or a file `NFKMLXWeights.save` wrote, or untrained
    /// when `weightsURL` is nil.
    ///
    /// `keypointCount` retargets the network: when it differs from the weights' own, the last convolution starts over at
    /// the reference's initialization. Nil keeps the weights' count. Introduced in InferKit 0.4.0.
    public static func network(variant: NFKMLXVitPoseVariant = .baseSimple, weightsURL: URL?,
                               keypointCount: Int? = nil) throws -> NFKMLXVitPoseNet {
        try loadedNet(specs(for: variant).configuration, weightsURL: weightsURL, keypointCount: keypointCount)
    }

    /// ``network(variant:weightsURL:keypointCount:)`` from a release directory of any size, reading its `config.json`.
    /// Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, keypointCount: Int? = nil) throws -> NFKMLXVitPoseNet {
        let configuration = try NFKMLXVitPoseConfiguration.configuration(
            fromHuggingFace: directoryURL.appendingPathComponent("config.json"))
        return try loadedNet(configuration, weightsURL: directoryURL.appendingPathComponent("model.safetensors"),
                             keypointCount: keypointCount)
    }

    /// Reads one training example as the reference's pipeline does: the person's crop under unbiased data processing, and
    /// a Gaussian of two cells' deviation around each labeled joint.
    ///
    /// - Parameters:
    ///   - picture: the picture, its joints, and the person's box.
    ///   - configuration: the network's, for its sizes and its number of joints.
    ///   - skeleton: what mirroring swaps and which joints are the upper body. Nil is COCO's for 17 joints, and leaves a
    ///     picture unmirrored for any other number.
    ///   - seed: draws the reference's augmentation: mirroring half of the time, a crop of half the body, a scale from
    ///     0.5 to 1.5, a turn of up to 80 degrees, and a box's shift. Nil only crops.
    ///
    /// The reference draws a box's shift once per person for a whole run. This draws one for each example. Introduced in
    /// InferKit 0.4.0.
    public static func trainingExample(_ picture: NFKMLXPoseTrainingPicture,
                                       configuration: NFKMLXVitPoseConfiguration = .baseSimple,
                                       skeleton: NFKMLXPoseSkeleton? = nil,
                                       seed: UInt64? = nil) throws -> NFKMLXPoseTrainingExample {
        try NFKPoseRecipe.example(picture, geometry: configuration.geometry, style: .vitPose, skeleton: skeleton, seed: seed,
                                  normalized: NFKMLXVitPoseNet.normalized)
    }

    /// The rate's share and the weight decay `LayerDecayOptimizerConstructor` gives a parameter: `rateDecay` to the power
    /// of its distance from the head, and no decay on biases, normalizations, and positions.
    static func parameterGroup(_ key: String, dimensions: Int, layers: Int,
                               rateDecay: Float) -> (rateScale: Float, weightDecay: Float) {
        let exempt = dimensions == 1 || key.hasSuffix(".bias") || key.contains("position_embeddings")
        let depth: Int
        if key.hasPrefix("backbone.embeddings.") {
            depth = 0
        } else if key.hasPrefix("backbone.encoder.layer."), let block = Int(key.split(separator: ".")[3]) {
            depth = block + 1
        } else {
            depth = layers + 1
        }
        return (powf(rateDecay, Float(layers + 1 - depth)), exempt ? 0 : 0.1)
    }

    /// The reference's schedule at a run's length: a linear warmup from a thousandth of the rate, then a tenth of the rate
    /// from 170/210 of the run and a hundredth from 200/210.
    ///
    /// The reference warms up over 500 of some 490,000 updates. The default takes a tenth of a short run and 500 updates of
    /// a long one. Introduced in InferKit 0.4.0.
    public static func referenceSchedule(steps: Int, warmupSteps: Int? = nil) -> NFKMLXLearningRateSchedule {
        let warmup = warmupSteps ?? min(500, steps / 10)
        let first = steps * 170 / 210, second = steps * 200 / 210
        return NFKMLXLearningRateSchedule { step in
            let decayed: Float = step < first ? 1 : (step < second ? 0.1 : 0.01)
            guard step < warmup else { return decayed }
            return decayed * (1 - (1 - Float(step) / Float(warmup)) * (1 - 0.001))
        }
    }

    /// Fine-tunes the network on labeled people, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(variant:weightsURL:keypointCount:)`` to build, this to train, and
    /// `NFKMLXWeights.save` to write a file `backendWithVariant:weightsURL:jointNames:error:` loads, whatever its number
    /// of joints.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``trainingExample(_:configuration:skeleton:seed:)``. The reference reads 64.
    ///     An error it throws ends the run.
    ///   - trainable: ``NFKMLXPoseTrainable/everything`` is the reference's.
    ///   - optimizer: nil uses the reference's AdamW: weight decay 0.1, and `rateDecay` between layers.
    ///   - rateDecay: each layer's rate as a share of the next one's. The reference's is 0.75 for the base size, 0.8 for
    ///     the small and the large, and 0.85 for the huge.
    ///   - dropPath: the last block's chance of skipping an example, growing from 0 at the first. The reference's is 0.3
    ///     for the base size, 0.1 for the small, 0.5 for the large, and 0.55 for the huge. ``NFKMLXPoseTrainable/head``
    ///     ignores it.
    ///   - clipGradientNorm: bounds the global gradient norm, as the reference does at 1.
    ///   - learningRateSchedule: nil uses ``referenceSchedule(steps:warmupSteps:)`` with the reference's optimizer.
    ///   - learningRate: the rate the optimizer starts from.
    ///   - steps: how many updates to train for.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: seeds the run's random draws. Nil draws them from MLX's global random state.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXVitPoseNet, examples: @escaping (Int) throws -> [NFKMLXPoseTrainingExample],
        trainable: NFKMLXPoseTrainable = .everything, optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate, rateDecay: Float = 0.75, dropPath: Float = 0.3, steps: Int,
        clipGradientNorm: Float? = 1, accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        defer { net.backbone.dropPath.rate = 0 }
        return try NFKPoseRecipe.run(
            net, examples: examples, objective: NFKMLXHeatmapObjective(),
            freezing: {
                net.unfreeze()
                if trainable == .head {
                    net.backbone.freeze()
                }
                net.backbone.dropPath.rate = trainable == .everything ? dropPath : 0
            },
            optimizer: optimizer,
            reference: {
                let sizes = Dictionary(uniqueKeysWithValues: net.trainableParameters().flattened().map { ($0.0, $0.1.ndim) })
                return NFKMLXReferenceOptimizers.adamW(learningRate: learningRate, over: net) { key in
                    parameterGroup(key, dimensions: sizes[key] ?? 2, layers: net.configuration.layerCount, rateDecay: rateDecay)
                }
            },
            referenceSchedule: referenceSchedule(steps: steps), steps: steps, clipGradientNorm: clipGradientNorm,
            accumulationSteps: accumulationSteps, precision: precision, learningRateSchedule: learningRateSchedule,
            checkpoint: checkpoint, seed: seed, observer: observer)
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXVitPose backendWithVariant:weightsURL:jointNames:error:]` loads the result, whatever its number
    /// of joints. Blocking; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - variant: the release's decoder.
    ///   - weightsURL: the release, or a file an earlier run wrote.
    ///   - pictures: the labeled people.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithVariant:weightsURL:pictures:options:outputURL:error:)
    public static func fineTune(variant: NFKMLXVitPoseVariant, weightsURL: URL, pictures: [NFKMLXPoseTrainingPicture],
                                options: NFKMLXPoseFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        try options.validate(pictures)
        let net = try network(variant: variant, weightsURL: weightsURL, keypointCount: options.joints)
        let losses = try fineTune(
            net, examples: options.batches(pictures) {
                try trainingExample($0, configuration: net.configuration, skeleton: options.skeleton, seed: $1)
            },
            trainable: options.trainable,
            learningRate: options.learningRate > 0 ? options.learningRate : referenceLearningRate, steps: options.steps,
            accumulationSteps: options.accumulationSteps, seed: options.seed)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

// MARK: - SimpleBaseline

extension NFKMLXPoseConfiguration {
    var geometry: NFKPoseGeometry {
        let scale = 1 << deconvCount
        return NFKPoseGeometry(inputWidth: inputWidth, inputHeight: inputHeight, heatmapWidth: inputWidth / 32 * scale,
                               heatmapHeight: inputHeight / 32 * scale, joints: keypointCount)
    }
}

extension NFKMLXPoseNet: NFKPoseNetwork {
    var geometry: NFKPoseGeometry { configuration.geometry }
}

extension NFKMLXPose {

    /// The reference's Adam rate. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-3

    /// Builds the network itself, ready to fine-tune: from the release or a file `NFKMLXWeights.save` wrote, or untrained
    /// when `weightsURL` is nil.
    ///
    /// `keypointCount` retargets the network: when it differs from the weights' own, the last convolution starts over at
    /// the reference's initialization. Nil keeps the weights' count. Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, keypointCount: Int? = nil,
                               configuration: NFKMLXPoseConfiguration = .simpleBaseline) throws -> NFKMLXPoseNet {
        try loadedNet(configuration, weightsURL: weightsURL, keypointCount: keypointCount)
    }

    /// Reads one training example as the reference's loader does: the person's crop, and a Gaussian of two cells' deviation
    /// on the cell nearest to each labeled joint.
    ///
    /// The parameters are ``NFKMLXVitPose/trainingExample(_:configuration:skeleton:seed:)``'s. The augmentation is a mirror
    /// half of the time, a scale from 0.7 to 1.3, and a turn of up to 80 degrees. Introduced in InferKit 0.4.0.
    public static func trainingExample(_ picture: NFKMLXPoseTrainingPicture,
                                       configuration: NFKMLXPoseConfiguration = .simpleBaseline,
                                       skeleton: NFKMLXPoseSkeleton? = nil,
                                       seed: UInt64? = nil) throws -> NFKMLXPoseTrainingExample {
        try NFKPoseRecipe.example(picture, geometry: configuration.geometry, style: .simpleBaseline, skeleton: skeleton,
                                  seed: seed, normalized: NFKMLXPoseNet.normalized)
    }

    /// Fine-tunes the network on labeled people, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:keypointCount:configuration:)`` to build, this to train, and
    /// `NFKMLXWeights.save` to write a file `backendWithWeightsURL:jointNames:error:` loads, whatever its number of joints.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``trainingExample(_:configuration:skeleton:seed:)``. The reference reads 32.
    ///     An error it throws ends the run.
    ///   - trainable: ``NFKMLXPoseTrainable/everything`` is the reference's.
    ///   - optimizer: nil uses torch's Adam at `learningRate`.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - learningRateSchedule: nil takes a tenth of the rate from 90/140 of the run and a hundredth from 120/140, as the
    ///     reference does, with the reference's optimizer.
    ///   - learningRate: the rate the optimizer starts from.
    ///   - steps: how many updates to train for.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: seeds the run's random draws. Nil draws them from MLX's global random state.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXPoseNet, examples: @escaping (Int) throws -> [NFKMLXPoseTrainingExample],
        trainable: NFKMLXPoseTrainable = .everything, optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate, steps: Int, clipGradientNorm: Float? = nil, accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32, learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, seed: UInt64? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try NFKPoseRecipe.run(
            net, examples: examples, objective: NFKMLXHeatmapObjective(scale: 0.5),
            freezing: {
                net.unfreeze()
                if trainable == .head {
                    net.backbone.freeze()
                }
            },
            optimizer: optimizer,
            reference: { NFKMLXAdam(learningRate: learningRate) },
            referenceSchedule: .multiStep(milestones: [steps * 90 / 140, steps * 120 / 140], gamma: 0.1), steps: steps,
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXPose backendWithWeightsURL:jointNames:error:]` loads the result, whatever its number of joints.
    /// The parameters are those of
    /// `+[NFKMLXVitPose fineTuneWithVariant:weightsURL:pictures:options:outputURL:error:]`. Blocking; call it off the main
    /// and render threads. Introduced in InferKit 0.4.0.
    @objc(fineTuneWithWeightsURL:pictures:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, pictures: [NFKMLXPoseTrainingPicture], options: NFKMLXPoseFineTuneOptions,
                                outputURL: URL) throws -> [NSNumber] {
        try options.validate(pictures)
        let net = try network(weightsURL: weightsURL, keypointCount: options.joints)
        let losses = try fineTune(
            net, examples: options.batches(pictures) {
                try trainingExample($0, configuration: net.configuration, skeleton: options.skeleton, seed: $1)
            },
            trainable: options.trainable,
            learningRate: options.learningRate > 0 ? options.learningRate : referenceLearningRate, steps: options.steps,
            accumulationSteps: options.accumulationSteps, seed: options.seed)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

// MARK: - Objective-C

/// The settings of a pose fine-tune from Objective-C. The defaults are the references', except the batch.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXPoseFineTuneOptions)
public final class NFKMLXPoseFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 100
    /// How many people each step reads. ViTPose's trainer reads 64 and SimpleBaseline's 32.
    @objc public var batchSize = 8
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// Which parameters move.
    @objc public var trainable = NFKMLXPoseTrainable.everything
    /// The optimizer's rate; 0, the default, is the network's own: 5e-4 for ViTPose and 1e-3 for SimpleBaseline.
    @objc public var learningRate: Float = 0
    /// How many joints the network finds; 0, the default, keeps the weights' number. Another number starts the last
    /// convolution over.
    @objc public var keypointCount = 0
    /// What mirroring swaps and which joints are the upper body. Nil is COCO's for 17 joints, and leaves a picture
    /// unmirrored for any other number.
    @objc public var skeleton: NFKMLXPoseSkeleton?
    /// Whether each step draws the reference's augmentation.
    @objc public var augments = true
    /// Seeds the order of the pictures and what each step draws for them.
    @objc public var seed: UInt64 = 0

    var joints: Int? { keypointCount > 0 ? keypointCount : nil }

    func validate(_ pictures: [NFKMLXPoseTrainingPicture]) throws {
        guard !pictures.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a pose fine-tune needs at least one labeled picture")
        }
    }

    /// Each step's batch: people in a shuffled order that changes at every pass, read by `read` under a seed of their own.
    func batches(_ pictures: [NFKMLXPoseTrainingPicture],
                 read: @escaping (NFKMLXPoseTrainingPicture, UInt64?) throws -> NFKMLXPoseTrainingExample)
        -> (Int) throws -> [NFKMLXPoseTrainingExample] {
        let size = max(batchSize, 1)
        let sampler = NFKMLXBatchSampler(count: pictures.count, batchSize: size, seed: seed)
        return { [seed, augments] step in
            try sampler.indices(forStep: step).enumerated().map { slot, index in
                try read(pictures[index], augments ? seed &+ UInt64(step * size + slot) : nil)
            }
        }
    }
}
