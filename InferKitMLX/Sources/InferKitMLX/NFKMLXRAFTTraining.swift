//
//  NFKMLXRAFTTraining.swift
//  InferKitMLX
//
//  Fine-tuning RAFT on frame pairs whose motion is known: the step of princeton-vl/RAFT at 2888e15 (`train.py`). Every
//  update's flow is scored against the truth, the later ones more.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import ImageIO
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// The four stages RAFT's authors train in, each named for its data. A stage sets the rate, the weight decay, how the
/// updates are weighed, and whether the running statistics move.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXRAFTStage)
public enum NFKMLXRAFTStage: Int, Sendable {
    /// The first stage, from an untrained network. The only one whose running statistics move.
    case chairs
    /// Large motions of rigid objects.
    case things
    /// Fine-tuning on dense flow.
    case sintel
    /// Fine-tuning on flow measured at some of the pixels.
    case kitti

    /// AdamW's peak rate.
    public var learningRate: Float {
        switch self {
        case .chairs: return 4e-4
        case .things, .sintel: return 1.25e-4
        case .kitti: return 1e-4
        }
    }

    /// AdamW's decay.
    public var weightDecay: Float {
        switch self {
        case .chairs, .things: return 1e-4
        case .sintel, .kitti: return 1e-5
        }
    }

    /// The weight of each update's flow over the next one's.
    public var updateDecay: Float {
        switch self {
        case .chairs, .things: return 0.8
        case .sintel, .kitti: return 0.85
        }
    }
}

/// Which parameters a RAFT fine-tune trains.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXRAFTTrainable)
public enum NFKMLXRAFTTrainable: Int, Sendable {
    /// The recurrent update, over frozen encoders.
    case update
    /// Every parameter, as the reference trains.
    case everything
}

/// The motion from one frame to the next, a vector for each pixel of the first.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXFlowField)
public final class NFKMLXFlowField: NSObject, @unchecked Sendable {
    /// The width in pixels.
    @objc public let width: Int
    /// The height in pixels.
    @objc public let height: Int
    /// The vectors by row, each a 32-bit float to the right and one down, in pixels.
    @objc public let vectors: Data
    /// One byte for each pixel, zero where the motion is unknown. Nil when every pixel is measured.
    @objc public let validity: Data?

    /// - Parameters:
    ///   - vectors: `width · height` pairs of native 32-bit floats.
    ///   - validity: `width · height` bytes, or nil.
    ///   - width: the width in pixels.
    ///   - height: the height in pixels.
    @objc(initWithWidth:height:vectors:validity:error:)
    public init(width: Int, height: Int, vectors: Data, validity: Data?) throws {
        guard width > 0, height > 0, vectors.count == width * height * 8,
              validity.map({ $0.count == width * height }) ?? true else {
            throw NFKMLXError.trainingDataMismatch("a \(width)×\(height) flow field holds \(width * height * 8) bytes of vectors "
                                                  + "and \(width * height) of validity; got \(vectors.count) and "
                                                  + "\(validity?.count ?? 0)")
        }
        self.width = width
        self.height = height
        self.vectors = vectors
        self.validity = validity
    }

    /// Reads a Middlebury `.flo` file, or a KITTI flow picture: a 16-bit PNG whose red and green are the motion times 64
    /// from 32768, and whose blue is zero where nothing was measured.
    @objc(initWithContentsOfURL:error:)
    public convenience init(contentsOf url: URL) throws {
        if url.pathExtension.lowercased() == "flo" {
            try self.init(middlebury: try Data(contentsOf: url))
        } else {
            try self.init(kitti: url)
        }
    }

    private convenience init(middlebury data: Data) throws {
        let words = data.withUnsafeBytes { bytes in
            (0 ..< bytes.count / 4).map { UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)) }
        }
        guard words.count > 3, Float(bitPattern: words[0]) == 202_021.25, words[1] < 100_000, words[2] < 100_000,
              words.count == 3 + 2 * Int(words[1]) * Int(words[2]) else {
            throw NFKMLXError.trainingDataMismatch("the file is not a Middlebury .flo file")
        }
        let values = words.dropFirst(3).map { Float(bitPattern: $0) }
        try self.init(width: Int(words[1]), height: Int(words[2]), vectors: values.withUnsafeBytes { Data($0) }, validity: nil)
    }

    private convenience init(kitti url: URL) throws {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil), image.bitsPerComponent == 16,
              image.bitsPerPixel >= 48, let stored = image.dataProvider?.data as Data? else {
            throw NFKMLXError.trainingDataMismatch("\(url.lastPathComponent) is neither a .flo file nor a 16-bit color picture")
        }
        let little = image.bitmapInfo.intersection(.byteOrderMask) == .byteOrder16Little
        let (width, height, pixelBytes) = (image.width, image.height, image.bitsPerPixel / 8)
        var values = [Float](), validity = Data(capacity: width * height)
        values.reserveCapacity(width * height * 2)
        stored.withUnsafeBytes { bytes in
            func sample(_ offset: Int) -> UInt16 {
                let word = bytes.loadUnaligned(fromByteOffset: offset, as: UInt16.self)
                return little ? UInt16(littleEndian: word) : UInt16(bigEndian: word)
            }
            for row in 0 ..< height {
                for column in 0 ..< width {
                    let offset = row * image.bytesPerRow + column * pixelBytes
                    values.append((Float(sample(offset)) - 32768) / 64)
                    values.append((Float(sample(offset + 2)) - 32768) / 64)
                    validity.append(sample(offset + 4) == 0 ? 0 : 1)
                }
            }
        }
        try self.init(width: width, height: height, vectors: values.withUnsafeBytes { Data($0) }, validity: validity)
    }

    /// The vectors, `[H, W, 2]`.
    func tensor() -> MLXArray {
        MLXArray(vectors, [height, width, 2], type: Float.self)
    }

    /// One where the motion is known, `[H, W, 1]`. A field without its own validity is unknown where a component reaches
    /// 1000 pixels, which is how the `.flo` data sets mark it.
    func known(_ flow: MLXArray) -> MLXArray {
        guard let validity else {
            return (abs(flow).max(axis: 2, keepDims: true) .< 1000).asType(.float32)
        }
        return (MLXArray(validity, [height, width, 1], type: UInt8.self) .> 0).asType(.float32)
    }

    /// The measured vectors at another size, each scaled and set down on the pixel nearest its place, and one where a vector
    /// landed: the reference's `resize_sparse_flow_map`, which keeps the first row and column empty.
    func moved(across: Double, down: Double, width columns: Int, height rows: Int) -> (flow: MLXArray, known: MLXArray) {
        var values = [Float](repeating: 0, count: rows * columns * 2), known = [Float](repeating: 0, count: rows * columns)
        let measured = validity.map { [UInt8]($0) } ?? [UInt8](repeating: 1, count: width * height)
        vectors.withUnsafeBytes { bytes in
            for place in 0 ..< width * height where measured[place] > 0 {
                let x = Int((Double(place % width) * across).rounded(.toNearestOrEven))
                let y = Int((Double(place / width) * down).rounded(.toNearestOrEven))
                guard x > 0, x < columns, y > 0, y < rows else { continue }
                let target = y * columns + x
                values[2 * target] = Float(Double(bytes.loadUnaligned(fromByteOffset: 8 * place, as: Float.self)) * across)
                values[2 * target + 1] = Float(Double(bytes.loadUnaligned(fromByteOffset: 8 * place + 4, as: Float.self)) * down)
                known[target] = 1
            }
        }
        return (MLXArray(values, [rows, columns, 2]), MLXArray(known, [rows, columns, 1]))
    }
}

/// One frame pair and its motion, cropped for training.
///
/// Introduced in InferKit 0.4.0.
public struct NFKMLXFlowTrainingExample {
    /// The first frame, `[H, W, 3]` in `0...1`.
    public var frame0: MLXArray
    /// The second frame, `[H, W, 3]` in `0...1`.
    public var frame1: MLXArray
    /// The motion from the first to the second in pixels, right and down, `[H, W, 2]`.
    public var flow: MLXArray
    /// One where the motion is known and zero elsewhere, `[H, W, 1]`.
    public var valid: MLXArray

    public init(frame0: MLXArray, frame1: MLXArray, flow: MLXArray, valid: MLXArray) {
        self.frame0 = frame0
        self.frame1 = frame1
        self.flow = flow
        self.valid = valid
    }
}

/// The context encoder's normalization: PyTorch's, or one that trains its weight and bias over the statistics it holds.
final class NFKRAFTContextNorm: NFKTorchBatchNorm {
    /// Normalizes a training pass by the running statistics and leaves them alone, as the reference's `freeze_bn` does.
    var holdsStatistics = false

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard training, holdsStatistics else {
            return super.callAsFunction(x)
        }
        let stored = Dictionary(uniqueKeysWithValues: parameters().flattened())
        guard let mean = stored["running_mean"], let variance = stored["running_var"], let weight, let bias else {
            return super.callAsFunction(x)
        }
        // A half-precision run keeps the statistics of a normalization in training mode in float32.
        return (x - mean.asType(x.dtype)) * rsqrt(variance.asType(x.dtype) + eps) * weight + bias
    }
}

extension NFKRAFTCorrelation {

    /// The lookup a training pass differentiates: the neighborhoods of ``gatherLookup(_:coords:height:width:)`` read in one
    /// gather for each level.
    ///
    /// - Parameters:
    ///   - levels: the pyramid, each `[P, h, w, 1]` over every pixel of every picture.
    ///   - coords: `[P, 2]`, right and down.
    /// - Returns: `[P, planes]`.
    static func trainingLookup(_ levels: [MLXArray], coords: MLXArray) -> MLXArray {
        let side = 2 * kCorrRadius + 1, planes = side * side, pixels = coords.dim(0)
        let offsets = (0 ..< planes).map { (Float($0 / side - kCorrRadius), Float($0 % side - kCorrRadius)) }
        let across = MLXArray(offsets.map(\.0), [1, planes]), down = MLXArray(offsets.map(\.1), [1, planes])
        return concatenated(levels.enumerated().map { index, level -> MLXArray in
            let (height, width) = (level.dim(1), level.dim(2)), scale = Float(1 << index)
            let x = coords[0..., 0 ..< 1] / scale + across, y = coords[0..., 1 ..< 2] / scale + down
            let left = floor(x), top = floor(y)
            var places = [MLXArray](), weights = [MLXArray]()
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] as [(Float, Float)] {
                let column = left + dx, row = top + dy
                let share = (1 - abs(x - column)) * (1 - abs(y - row))
                let insideX = (column .>= 0) .&& (column .<= Float(width - 1))
                let insideY = (row .>= 0) .&& (row .<= Float(height - 1))
                weights.append(share * (insideX .&& insideY).asType(.float32))
                let place = clip(row, min: 0, max: Float(height - 1)) * Float(width) + clip(column, min: 0, max: Float(width - 1))
                places.append(place.asType(.int32))
            }
            let volume = level.reshaped([pixels, height * width])
            let read = takeAlong(volume, stopGradient(concatenated(places, axis: 1)), axis: 1)
            return (read * concatenated(weights, axis: 1)).reshaped([pixels, 4, planes]).sum(axis: 1)
        }, axis: 1)
    }
}

extension NFKMLXRAFTNet {

    /// The flow after every update at full size, `[N, H, W, 2]` each: what the reference's trainer scores.
    ///
    /// - Parameters:
    ///   - frame0: `[N, H, W, 3]` in `0...1`, the sides multiples of 8.
    ///   - frame1: the second frames.
    ///   - iterations: how many updates.
    func flows(_ frame0: MLXArray, _ frame1: MLXArray, iterations: Int) -> [MLXArray] {
        let count = frame0.dim(0), first = 2 * frame0 - 1
        let features = fnet(concatenated([first, 2 * frame1 - 1], axis: 0)).asType(.float32).split(parts: 2, axis: 0)
        let (height, width) = (features[0].dim(1), features[0].dim(2)), pixels = count * height * width
        let pyramids = (0 ..< count).map {
            NFKRAFTCorrelation.pyramid(features[0][$0 ..< $0 + 1], features[1][$0 ..< $0 + 1])
        }
        let levels = pyramids[0].indices.map { level in concatenated(pyramids.map { $0[level] }, axis: 0) }
        let context = cnet(first).split(parts: 2, axis: 3)
        var hidden = tanh(context[0])
        let held = relu(context[1])
        let origin = repeated(Self.coordinateGrid(height: height, width: width), count: count, axis: 0)
        var coords = origin
        var flows = [MLXArray]()
        for _ in 0 ..< iterations {
            // Each update starts from where the last one landed and does not teach it.
            coords = stopGradient(coords)
            let read = NFKRAFTCorrelation.trainingLookup(levels, coords: coords.reshaped([pixels, 2]))
            let result = update(hidden, held, read.reshaped([count, height, width, read.dim(1)]), coords - origin)
            hidden = result.net
            coords = coords + result.flow
            flows.append(Self.upsampled(coords - origin, mask: result.mask))
        }
        return flows
    }

    /// Chooses what a run trains, and whether the context encoder's running statistics move.
    func prepare(training trainable: NFKMLXRAFTTrainable, holdsStatistics: Bool) {
        unfreeze()
        if trainable == .update {
            fnet.freeze()
            cnet.freeze()
        }
        for module in cnet.modules() {
            (module as? NFKRAFTContextNorm)?.holdsStatistics = holdsStatistics
        }
    }
}

extension NFKMLXLearningRateSchedule {

    /// torch's `OneCycleLR` with its linear shape over `steps`: up from `1 / startDivisor` over the first `rise` of the run,
    /// then down to `1 / (startDivisor · endDivisor)`.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func linearOneCycle(steps: Int, rise: Double = 0.3, startDivisor: Double = 25,
                                      endDivisor: Double = 1e4) -> NFKMLXLearningRateSchedule {
        let start = 1 / startDivisor, end = start / endDivisor
        let peak = rise * Double(steps) - 1, last = Double(steps - 1)
        return NFKMLXLearningRateSchedule { step in
            let step = Double(step)
            if step <= peak {
                return Float(start + (1 - start) * step / peak)
            }
            return Float(1 + (end - 1) * min((step - peak) / (last - peak), 1))
        }
    }
}

extension NFKMLXRAFT {

    /// How many updates a training pass runs, the reference's. Introduced in InferKit 0.4.0.
    public static let trainingIterations = 12

    /// Builds the RAFT network itself, ready to fine-tune.
    ///
    /// - Parameters:
    ///   - weightsURL: a release, or a file `NFKMLXWeights.save` wrote. Nil leaves the network untrained.
    ///   - iterations: how many updates ``NFKMLXRAFTNet/flow(_:_:)`` runs.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, iterations: Int = 6) throws -> NFKMLXRAFTNet {
        let net = makeNet(iterations: iterations)
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        return net
    }

    /// The reference's loss: every update's mean absolute difference from the truth, each weighed `decay` times the next.
    /// Pixels whose motion is unknown or reaches 400 pixels score nothing and still count in the mean.
    ///
    /// - Parameters:
    ///   - flows: each update's flow, `[N, H, W, 2]`, first to last.
    ///   - flow: the truth, `[N, H, W, 2]`.
    ///   - valid: `[N, H, W, 1]`, one where the truth is known.
    ///   - decay: 0.8 or 0.85, ``NFKMLXRAFTStage/updateDecay``.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func sequenceLoss(_ flows: [MLXArray], flow: MLXArray, valid: MLXArray, decay: Float) -> MLXArray {
        let magnitude = flow.square().sum(axis: 3, keepDims: true)
        let scored = (valid .>= 0.5) .&& (magnitude .< 400 * 400)
        // An unknown vector can be infinite, which a weight of zero does not remove.
        let truth = MLX.where(scored, flow, MLXArray(Float(0)))
        let weight = scored.asType(.float32)
        var total = MLXArray(Float(0))
        for (index, predicted) in flows.enumerated() {
            let share = powf(decay, Float(flows.count - 1 - index))
            total = total + share * (weight * abs(predicted.asType(.float32) - truth)).mean()
        }
        return total
    }

    /// Reads one training example: both frames and their motion, cropped alike.
    ///
    /// With a seed the example varies as the reference's does:
    ///
    /// - The brightness, the contrast, the saturation, and the hue change, in one dense pair of five for each frame apart.
    /// - Half of the second frames lose one or two patches of 50 to 99 pixels a side to the frame's mean color.
    /// - Four in five are resized by `2^-0.2` to `2^0.6`, and a dense pair stretched by up to `2^0.2` each way. A field with
    ///   its own validity moves each measured vector to the nearest pixel, where resizing would mix it with unmeasured ones.
    /// - Half are mirrored left to right, and a tenth of the dense ones top to bottom.
    /// - The crop lands anywhere, a field with its own validity's more often at an edge.
    ///
    /// - Parameters:
    ///   - frame0: the first frame.
    ///   - frame1: the second frame, the size of the first.
    ///   - flow: the motion of each pixel of `frame0`, the same size.
    ///   - width: the crop's width, a multiple of 8, 128 or more.
    ///   - height: the crop's height, a multiple of 8, 128 or more.
    ///   - seed: draws the changes. Nil cuts the middle and changes nothing.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(frame0: CGImage, frame1: CGImage, flow: NFKMLXFlowField, width: Int = 496,
                                       height: Int = 368, seed: UInt64? = nil) throws -> NFKMLXFlowTrainingExample {
        try example(frame0: frame0, frame1: frame1, flow: flow, width: width, height: height, seed: seed, recolors: true)
    }

    /// ``trainingExample(frame0:frame1:flow:width:height:seed:)``, or its changes of place alone.
    static func example(frame0: CGImage, frame1: CGImage, flow: NFKMLXFlowField, width: Int, height: Int, seed: UInt64?,
                        recolors: Bool) throws -> NFKMLXFlowTrainingExample {
        let size = (frame0.width, frame0.height)
        guard size == (frame1.width, frame1.height), size == (flow.width, flow.height) else {
            throw NFKMLXError.trainingDataMismatch("both frames and their flow share one size; got \(frame0.width)×"
                                                  + "\(frame0.height), \(frame1.width)×\(frame1.height), and \(flow.width)×"
                                                  + "\(flow.height)")
        }
        guard width > 0, height > 0, frame0.width >= width, frame0.height >= height else {
            throw NFKMLXError.trainingDataMismatch("a \(width)×\(height) crop does not fit \(frame0.width)×\(frame0.height) frames")
        }
        var first = try NFKMLXTrainingData.tensor(frame0), second = try NFKMLXTrainingData.tensor(frame1)
        var motion = flow.tensor(), known = flow.known(motion)
        var top = (frame0.height - height) / 2, left = (frame0.width - width) / 2
        if let seed {
            var generator = NFKMLXSplitMix64(seed: seed)
            let dense = flow.validity == nil
            if recolors {
                (first, second) = recolored(first, second, dense: dense, using: &generator)
            }
            var across = pow(2, Double.random(in: -0.2 ... 0.6, using: &generator)), down = across
            // The margin the reference keeps around the crop.
            let margin: Double = dense ? 8 : 1
            if dense, Double.random(in: 0 ..< 1, using: &generator) < 0.8 {
                across *= pow(2, Double.random(in: -0.2 ... 0.2, using: &generator))
                down *= pow(2, Double.random(in: -0.2 ... 0.2, using: &generator))
            }
            let least = max((Double(height) + margin) / Double(frame0.height), (Double(width) + margin) / Double(frame0.width))
            across = max(across, least)
            down = max(down, least)
            if Double.random(in: 0 ..< 1, using: &generator) < 0.8 {
                let columns = Int((Double(frame0.width) * across).rounded(.toNearestOrEven))
                let rows = Int((Double(frame0.height) * down).rounded(.toNearestOrEven))
                func resized(_ x: MLXArray) -> MLXArray {
                    NFKMLXResample.resizeBilinear(x.expandedDimensions(axis: 0), height: rows, width: columns)[0]
                }
                first = floor(resized(first) * 255 + 0.5) / 255
                second = floor(resized(second) * 255 + 0.5) / 255
                // What the frames moved by, which whole pixels round.
                let ratios = (Double(columns) / Double(frame0.width), Double(rows) / Double(frame0.height))
                if dense {
                    motion = resized(motion) * MLXArray([Float(ratios.0), Float(ratios.1)])
                    known = flow.known(motion)
                } else {
                    (motion, known) = flow.moved(across: ratios.0, down: ratios.1, width: columns, height: rows)
                }
            }
            func mirror(axis: Int, signs: [Float]) {
                let order = MLXArray((0 ..< first.dim(axis)).reversed().map { Int32($0) })
                first = first.take(order, axis: axis)
                second = second.take(order, axis: axis)
                motion = motion.take(order, axis: axis) * MLXArray(signs)
                known = known.take(order, axis: axis)
            }
            if Bool.random(using: &generator) {
                mirror(axis: 1, signs: [-1, 1])
            }
            if dense, Double.random(in: 0 ..< 1, using: &generator) < 0.1 {
                mirror(axis: 0, signs: [1, -1])
            }
            // A measured field is sparse at its top and its sides, so its crop may overshoot and settle on an edge.
            let (rows, columns) = (first.dim(0) - height, first.dim(1) - width)
            top = min(Int.random(in: 0 ... rows + (dense ? 0 : 20), using: &generator), rows)
            left = min(max(Int.random(in: (dense ? 0 : -50) ... columns + (dense ? 0 : 50), using: &generator), 0), columns)
        }
        func cut(_ x: MLXArray) -> MLXArray { x[top ..< top + height, left ..< left + width] }
        let example = NFKMLXFlowTrainingExample(frame0: cut(first), frame1: cut(second), flow: cut(motion), valid: cut(known))
        eval(example.frame0, example.frame1, example.flow, example.valid)
        return example
    }

    /// The reference's changes of color and its patches of gray, which stand for what one frame hides from the other.
    static func recolored(_ first: MLXArray, _ second: MLXArray, dense: Bool,
                                  using generator: inout NFKMLXSplitMix64) -> (MLXArray, MLXArray) {
        let strength = dense ? 0.4 : 0.3, hue = (dense ? 0.5 : 0.3) / 3.14
        var (one, other) = (NFKPillowPicture(first), NFKPillowPicture(second))
        let jitter = NFKColorJitter(strength: strength, hue: hue, using: &generator)
        if dense, Double.random(in: 0 ..< 1, using: &generator) < 0.2 {
            one = jitter(one)
            other = NFKColorJitter(strength: strength, hue: hue, using: &generator)(other)
        } else {
            // The pair changes as one picture, whose mean the contrast turns around.
            let whole = jitter(NFKPillowPicture(pixels: one.pixels + other.pixels, width: one.width, height: 2 * one.height,
                                                channels: 3))
            one.pixels = Array(whole.pixels[..<one.pixels.count])
            other.pixels = Array(whole.pixels[one.pixels.count...])
        }
        if Bool.random(using: &generator) {
            let count = other.width * other.height
            let mean = (0 ..< 3).map { channel in
                UInt8(stride(from: channel, to: 3 * count, by: 3).reduce(0) { $0 + Int(other.pixels[$1]) } / count)
            }
            for _ in 0 ..< Int.random(in: 1 ... 2, using: &generator) {
                let left = Int.random(in: 0 ..< other.width, using: &generator)
                let top = Int.random(in: 0 ..< other.height, using: &generator)
                let right = min(left + Int.random(in: 50 ..< 100, using: &generator), other.width)
                let bottom = min(top + Int.random(in: 50 ..< 100, using: &generator), other.height)
                for y in top ..< bottom {
                    for x in left ..< right {
                        let place = (y * other.width + x) * 3
                        other.pixels.replaceSubrange(place ..< place + 3, with: mean)
                    }
                }
            }
        }
        return (one.tensor, other.tensor)
    }

    /// Fine-tunes the network on frame pairs whose motion is known, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:iterations:)`` to build, this to train, and
    /// `NFKMLXWeights.save` to write a file `backendWithWeightsURL:error:` loads.
    ///
    /// - Parameters:
    ///   - net: the network. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``trainingExample(frame0:frame1:flow:width:height:seed:)``. The reference
    ///     reads six. An error it throws ends the run.
    ///   - stage: sets the rate, the decay, and the updates' weights. ``NFKMLXRAFTStage/chairs`` moves the running
    ///     statistics, which a released network should keep.
    ///   - trainable: ``NFKMLXRAFTTrainable/everything`` is the reference's.
    ///   - iterations: how many updates each pass runs and scores.
    ///   - optimizer: nil uses torch's AdamW at the stage's decay.
    ///   - learningRate: the peak rate; nil is the stage's.
    ///   - clipGradientNorm: bounds the global gradient norm; the reference's is 1.
    ///   - learningRateSchedule: nil runs the reference's one-cycle with its optimizer: up over the first twentieth, then
    ///     down in a line.
    ///   - steps: how many updates to train for.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - observer: receives each step and can end the run early.
    ///
    /// The correlation of every pixel with every other sets the memory, which
    /// grows with the square of the crop's area. Call it off the render thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXRAFTNet, examples: @escaping (Int) throws -> [NFKMLXFlowTrainingExample], stage: NFKMLXRAFTStage = .sintel,
        trainable: NFKMLXRAFTTrainable = .everything, iterations: Int = trainingIterations, optimizer: Optimizer? = nil,
        learningRate: Float? = nil, steps: Int, clipGradientNorm: Float? = 1, accumulationSteps: Int = 1,
        precision: NFKMLXTrainingPrecision = .float32, learningRateSchedule: NFKMLXLearningRateSchedule? = nil,
        checkpoint: NFKMLXTrainingCheckpoint? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        func batch(_ step: Int) throws -> [NFKMLXFlowTrainingExample] {
            let batch = try examples(step)
            try validate(batch)
            return batch
        }
        let first = try batch(0)
        return try NFKMLXFineTune.run(
            net,
            freezing: { net.prepare(training: trainable, holdsStatistics: stage != .chairs) },
            optimizer: optimizer,
            reference: {
                NFKMLXReferenceOptimizers.adamW(learningRate: learningRate ?? stage.learningRate, weightDecay: stage.weightDecay)
            },
            // The reference gives the schedule a hundred updates more than it runs.
            referenceSchedule: { .linearOneCycle(steps: steps + 100, rise: 0.05) },
            steps: steps,
            arrays: { step in
                let pairs = step == 0 ? first : try batch(step)
                return [MLX.stacked(pairs.map(\.frame0)), MLX.stacked(pairs.map(\.frame1)),
                        MLX.stacked(pairs.map(\.flow)), MLX.stacked(pairs.map(\.valid))]
            },
            loss: { net, arrays in
                let flows = net.flows(arrays[0], arrays[1], iterations: max(iterations, 1))
                return sequenceLoss(flows, flow: arrays[2], valid: arrays[3], decay: stage.updateDecay)
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, observer: observer)
    }

    private static func validate(_ batch: [NFKMLXFlowTrainingExample]) throws {
        guard let first = batch.first, first.frame0.ndim == 3 else {
            throw NFKMLXError.trainingDataMismatch("a step needs at least one example")
        }
        let (height, width) = (first.frame0.dim(0), first.frame0.dim(1))
        // A smaller crop leaves the pyramid's fourth level one pixel wide, where the reference divides by zero.
        guard height % 8 == 0, width % 8 == 0, height >= 128, width >= 128 else {
            throw NFKMLXError.trainingDataMismatch("a crop's sides are multiples of 8 and at least 128; got \(width)×\(height)")
        }
        for example in batch {
            guard example.frame0.shape == [height, width, 3], example.frame1.shape == [height, width, 3],
                  example.flow.shape == [height, width, 2], example.valid.shape == [height, width, 1] else {
                throw NFKMLXError.trainingDataMismatch("every example of a step is \(width)×\(height)")
            }
        }
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXRAFT backendWithWeightsURL:error:]` loads the result. Blocking; call it off the main and render
    /// threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: a release, or a file an earlier run wrote.
    ///   - firstFrames: each pair's first frame, a `CGImage`.
    ///   - secondFrames: each pair's second frame, a `CGImage` the size of the first.
    ///   - flows: the motion of each first frame's pixels.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:firstFrames:secondFrames:flows:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, firstFrames: [Any], secondFrames: [Any], flows: [NFKMLXFlowField],
                                options: NFKMLXRAFTFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        guard !firstFrames.isEmpty, firstFrames.count == secondFrames.count, firstFrames.count == flows.count else {
            throw NFKMLXError.trainingDataMismatch("the run needs a second frame and a flow for each first frame; got "
                                                  + "\(firstFrames.count), \(secondFrames.count), and \(flows.count)")
        }
        let first = try firstFrames.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let second = try secondFrames.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let net = try network(weightsURL: weightsURL)
        let size = max(options.batchSize, 1), seed = options.seed
        let sampler = NFKMLXBatchSampler(count: first.count, batchSize: size, seed: seed)
        let losses = try fineTune(
            net, examples: { step in
                try sampler.indices(forStep: step).enumerated().map { slot, index in
                    try trainingExample(frame0: first[index], frame1: second[index], flow: flows[index], width: options.width,
                                        height: options.height, seed: seed &+ UInt64(step * size + slot))
                }
            },
            stage: options.stage, trainable: options.trainable,
            iterations: options.iterations > 0 ? options.iterations : trainingIterations,
            learningRate: options.learningRate > 0 ? options.learningRate : nil, steps: options.steps,
            clipGradientNorm: options.clipGradientNorm > 0 ? options.clipGradientNorm : nil,
            accumulationSteps: options.accumulationSteps)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

// MARK: - Objective-C

/// The settings of a RAFT fine-tune from Objective-C.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXRAFTFineTuneOptions)
public final class NFKMLXRAFTFineTuneOptions: NSObject {
    /// How many updates of the weights.
    @objc public var steps = 100
    /// How many frame pairs each step reads.
    @objc public var batchSize = 1
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// Sets the rate, the decay, and the weights of the flow's updates.
    @objc public var stage = NFKMLXRAFTStage.sintel
    /// Which parameters move.
    @objc public var trainable = NFKMLXRAFTTrainable.everything
    /// AdamW's peak rate; 0, the default, takes the stage's.
    @objc public var learningRate: Float = 0
    /// How many flow updates each pass runs; 0, the default, takes the reference's 12.
    @objc public var iterations = 0
    /// Bounds the global gradient norm; 0 leaves it alone.
    @objc public var clipGradientNorm: Float = 1
    /// The crop's width in pixels, a multiple of 8, 128 or more.
    @objc public var width = 496
    /// The crop's height in pixels, a multiple of 8, 128 or more.
    @objc public var height = 368
    /// Seeds the order of the pairs and what each example draws.
    @objc public var seed: UInt64 = 0
}
