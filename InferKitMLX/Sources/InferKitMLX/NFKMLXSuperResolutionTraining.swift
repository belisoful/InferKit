//
//  NFKMLXSuperResolutionTraining.swift
//  InferKitMLX
//
//  Training SwinIR and HAT on a consumer's own pictures.
//
//  Both references minimize the mean absolute error between the enlarged patch and the original with Adam, halve the rate
//  as the run ends, and drop each block's attention and MLP branches at a rate that rises to 0.1 with depth. SwinIR's
//  training code is cszn/KAIR at fc1732f (`models/model_plain.py`, `options/swinir`), HAT's is XPixelGroup/HAT at 1638a9a
//  (`options/train`) over basicsr. A small picture comes from the original through MATLAB's antialiased bicubic reduction.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// Which parameters a super-resolution fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSuperResolutionTrainable)
public enum NFKMLXSuperResolutionTrainable: Int, Sendable {
    /// The convolutions after the body, which enlarge its features and write the picture.
    case reconstruction
    /// Every parameter, as the references train.
    case everything
}

/// Reads training pairs for ``NFKMLXSwinIR`` and ``NFKMLXHAT``.
///
/// Introduced in InferKit 0.4.0.
public enum NFKMLXSuperResolutionData {

    /// Cuts one training pair from a picture: a patch, and the small patch the network enlarges into it.
    ///
    /// - Parameters:
    ///   - image: the full-size picture. Its sides are cut to multiples of `scale`.
    ///   - small: the picture at `1 / scale` of its size, for a degradation of the consumer's own. Nil reduces `image`
    ///     with the references' antialiased bicubic.
    ///   - scale: the network's factor.
    ///   - patchSize: the side of the small patch, a multiple of the network's window.
    ///   - seed: draws the place of the patch and one of its eight flips and quarter turns. Nil cuts the middle and
    ///     leaves it as it is.
    /// - Returns: `[patchSize, patchSize, 3]` and `[patchSize · scale, patchSize · scale, 3]`, in `0...1`.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(image: CGImage, small: CGImage? = nil, scale: Int, patchSize: Int, seed: UInt64? = nil)
        throws -> (small: MLXArray, large: MLXArray) {
        let columns = image.width / scale, rows = image.height / scale
        guard scale > 1, patchSize > 0, columns >= patchSize, rows >= patchSize else {
            throw NFKMLXError.trainingDataMismatch("a \(patchSize)-pixel patch at ×\(scale) needs a picture of at least "
                                                  + "\(patchSize * scale) pixels a side; got \(image.width)×\(image.height)")
        }
        if let small, small.width != columns || small.height != rows {
            throw NFKMLXError.trainingDataMismatch("the small picture is \(small.width)×\(small.height); \(image.width)×"
                                                  + "\(image.height) at ×\(scale) needs \(columns)×\(rows)")
        }
        var top = (rows - patchSize) / 2, left = (columns - patchSize) / 2, turn = 0
        if let seed {
            var generator = NFKMLXSplitMix64(seed: seed)
            top = Int.random(in: 0 ... (rows - patchSize), using: &generator)
            left = Int.random(in: 0 ... (columns - patchSize), using: &generator)
            turn = Int.random(in: 0 ..< 8, using: &generator)
        }
        let whole = try NFKMLXTrainingData.tensor(image)[0 ..< rows * scale, 0 ..< columns * scale]
        let side = patchSize * scale
        let large = whole[top * scale ..< top * scale + side, left * scale ..< left * scale + side]
        let reduced = try small.map { try NFKMLXTrainingData.tensor($0)[top ..< top + patchSize, left ..< left + patchSize] }
            ?? bicubicallyReduced(whole, scale: scale, rows: top ..< top + patchSize, columns: left ..< left + patchSize)
        let pair = (small: turned(reduced, turn), large: turned(large, turn))
        eval(pair.small, pair.large)
        return pair
    }

    /// One of a square's eight flips and quarter turns.
    static func turned(_ x: MLXArray, _ turn: Int) -> MLXArray {
        let side = x.dim(0)
        let reversed = MLXArray((0 ..< side).reversed().map { Int32($0) })
        var out = x
        if turn & 1 != 0 { out = out.take(reversed, axis: 1) }
        if turn & 2 != 0 { out = out.take(reversed, axis: 0) }
        if turn & 4 != 0 { out = out.transposed(1, 0, 2) }
        return out
    }

    /// The pixels `rows` × `columns` of `image` `[H, W, 3]` at `1 / scale` of its size, by the cubic filter widened to
    /// `4 · scale` pixels, with the picture mirrored past its edges. This is MATLAB's `imresize`, unrounded.
    static func bicubicallyReduced(_ image: MLXArray, scale: Int, rows: Range<Int>, columns: Range<Int>) -> MLXArray {
        let down = reduction(length: image.dim(0), scale: scale, over: rows)
        let across = reduction(length: image.dim(1), scale: scale, over: columns)
        let source = image.take(down.indices, axis: 0).take(across.indices, axis: 1)
        let (height, width) = (source.dim(0), source.dim(1))
        let short = down.weights.matmul(source.reshaped([height, width * 3])).reshaped([rows.count, width, 3])
        return across.weights.matmul(short)
    }

    /// The source samples a run of outputs reads, and each output's weights over them.
    private static func reduction(length: Int, scale: Int, over outputs: Range<Int>) -> (indices: MLXArray, weights: MLXArray) {
        let step = Double(scale), reach = 2 * step
        func center(_ output: Int) -> Double { (Double(output) + 0.5) * step - 0.5 }
        let first = Int((center(outputs.lowerBound) - reach).rounded(.down))
        let last = Int((center(outputs.upperBound - 1) + reach).rounded(.up))
        let count = last - first + 1
        var weights = [Float](repeating: 0, count: outputs.count * count)
        for (row, output) in outputs.enumerated() {
            let middle = center(output)
            var values = [Double](repeating: 0, count: count)
            for index in 0 ..< count {
                values[index] = NFKMLXPillowLanczos.cubic((middle - Double(first + index)) / step)
            }
            let total = values.reduce(0, +)
            for index in 0 ..< count {
                weights[row * count + index] = Float(values[index] / total)
            }
        }
        let indices = (first ... last).map { (position: Int) -> Int32 in
            var place = position
            while place < 0 || place >= length {
                place = place < 0 ? -place - 1 : 2 * length - 1 - place
            }
            return Int32(place)
        }
        return (MLXArray(indices), MLXArray(weights, [outputs.count, count]))
    }
}

/// One picture's pass through a stack of Swin blocks in training: what each block's attention and MLP branches are
/// multiplied by, and whether a block recomputes its activations in the backward pass.
final class NFKSwinTrainingPass {
    /// `[blocks, 2]`.
    private let keeps: MLXArray?
    private let recomputes: Bool
    private var block = 0

    init(keeps: MLXArray?, recomputes: Bool) {
        self.keeps = keeps
        self.recomputes = recomputes
    }

    /// Runs the next block, which reads its two multipliers.
    func run(_ module: Module, _ x: MLXArray, _ body: @escaping (MLXArray, MLXArray?) -> MLXArray) -> MLXArray {
        let keep = keeps?[block]
        block += 1
        guard recomputes else { return body(x, keep) }
        guard let keep else {
            return NFKMLXCustomFunction.recomputed(module) { [body($0[0], nil)] }([x])[0]
        }
        return NFKMLXCustomFunction.recomputed(module) { [body($0[0], $0[1])] }([x, keep])[0]
    }

    /// Runs a block that drops nothing.
    func runWhole(_ module: Module, _ x: MLXArray, _ body: @escaping (MLXArray) -> MLXArray) -> MLXArray {
        recomputes ? NFKMLXCustomFunction.recomputed(module) { [body($0[0])] }([x])[0] : body(x)
    }
}

/// A network the shared recipe trains.
protocol NFKSuperResolutionNetwork: Module {
    var trainingScale: Int { get }
    var trainingWindow: Int { get }
    /// How many blocks take stochastic depth.
    var trainingBlockCount: Int { get }
    /// Enlarges `[1, H, W, 3]`, unclamped.
    func enlarged(_ image: MLXArray, evaluatingStrips: Bool, pass: NFKSwinTrainingPass?) -> MLXArray
    /// Whether a parameter belongs to the convolutions after the body.
    static func reconstructs(_ key: String) -> Bool
}

extension NFKSuperResolutionNetwork {

    /// Enlarges a batch `[N, H, W, 3]` as the reference's training forward does.
    ///
    /// - Parameters:
    ///   - keeps: `[blocks, 2, N]`, what each block's attention and MLP branches are multiplied by for each picture.
    ///   - recomputes: recomputes a block's activations in the backward pass, which holds one block's at a time.
    func enlargedForTraining(_ images: MLXArray, keeps: MLXArray? = nil, recomputes: Bool = true) -> MLXArray {
        concatenated((0 ..< images.dim(0)).map { index in
            let pass = NFKSwinTrainingPass(keeps: keeps?[0..., 0..., index], recomputes: recomputes)
            return enlarged(images[index ..< index + 1], evaluatingStrips: false, pass: pass)
        }, axis: 0)
    }

    /// Draws stochastic depth for a batch: block `i` of `n` drops a branch at `rate · i / (n − 1)`, and a branch it keeps is
    /// scaled up by what it drops on average.
    func depthDraws(rate: Float, batch: Int) -> MLXArray {
        let shares = Self.dropShares(rate: rate, blocks: trainingBlockCount)
        let kept = MLXArray(shares.map { 1 - $0 }, [shares.count, 1, 1])
        return MLXRandom.bernoulli(kept, [shares.count, 2, batch]).asType(.float32) / kept
    }

    static func dropShares(rate: Float, blocks: Int) -> [Float] {
        (0 ..< blocks).map { rate * Float($0) / Float(max(blocks - 1, 1)) }
    }

    /// Loads mapped weights. A reconstruction convolution the weights lack, or hold for another scale, keeps its
    /// initialization.
    func loadForTraining(_ mapped: [(String, MLXArray)]) throws {
        let provided = Dictionary(mapped, uniquingKeysWith: { first, _ in first })
        var fitting = [(String, MLXArray)]()
        for (key, value) in parameters().flattened() {
            guard let stored = provided[key], stored.shape == value.shape else {
                guard Self.reconstructs(key) else {
                    let found = provided[key].map { "\($0.shape)" } ?? "nothing"
                    throw NFKMLXError.weightsMismatch("\(key) expects \(value.shape) and the weights hold \(found)")
                }
                continue
            }
            fitting.append((key, stored))
        }
        try NFKMLXWeights.apply(fitting, to: self, strict: false)
        eval(parameters())
    }
}

/// The run both networks share.
enum NFKSuperResolutionRecipe {

    /// `MultiStepLR` halving the rate at each fraction of the run.
    static func schedule(steps: Int, halvings: [Double]) -> NFKMLXLearningRateSchedule {
        .multiStep(milestones: halvings.map { Int(($0 * Double(steps)).rounded()) }, gamma: 0.5)
    }

    static func loss(_ enlarged: MLXArray, _ large: MLXArray) -> MLXArray {
        abs(enlarged - large).mean()
    }

    static func run<Net: NFKSuperResolutionNetwork>(
        _ net: Net, examples: @escaping (Int) throws -> (small: MLXArray, large: MLXArray),
        trainable: NFKMLXSuperResolutionTrainable, optimizer: Optimizer?, learningRate: Float, betas: (Float, Float),
        halvings: [Double], dropPath: Float, averageDecay: Float, recomputes: Bool, steps: Int, clipGradientNorm: Float?,
        accumulationSteps: Int, precision: NFKMLXTrainingPrecision, learningRateSchedule: NFKMLXLearningRateSchedule?,
        checkpoint: NFKMLXTrainingCheckpoint?, seed: UInt64?, observer: NFKMLXTrainer.Observer?
    ) throws -> [Float] {
        let scale = net.trainingScale, window = net.trainingWindow
        func read(_ step: Int) throws -> [MLXArray] {
            let batch = try examples(step)
            let (small, large) = (batch.small, batch.large)
            guard small.ndim == 4, small.dim(0) > 0, small.dim(3) == 3, small.dim(1) % window == 0, small.dim(2) % window == 0,
                  small.dim(1) > 0, small.dim(2) > 0,
                  large.shape == [small.dim(0), small.dim(1) * scale, small.dim(2) * scale, 3] else {
                throw NFKMLXError.trainingDataMismatch("the network trains on small pictures [N, H, W, 3] whose sides are "
                                                      + "multiples of \(window), and the same pictures ×\(scale); got "
                                                      + "\(small.shape) and \(large.shape)")
            }
            return [small, large]
        }
        let first = try read(0)
        var average: NFKMLXModelWeightAverage?
        let losses = try NFKMLXFineTune.run(
            net,
            freezing: {
                net.unfreeze()
                if trainable == .reconstruction {
                    net.freeze()
                    net.thawReconstruction()
                }
                average = averageDecay > 0 ? NFKMLXModelWeightAverage(trainableParametersOf: net, decay: averageDecay) : nil
            },
            optimizer: optimizer,
            reference: { NFKMLXAdam(learningRate: learningRate, betas: betas) },
            referenceSchedule: { schedule(steps: steps, halvings: halvings) },
            steps: steps,
            arrays: { step in
                let pair = step == 0 ? first : try read(step)
                return dropPath > 0 ? pair + [net.depthDraws(rate: dropPath, batch: pair[0].dim(0))] : pair
            },
            loss: { net, arrays in
                loss(net.enlargedForTraining(arrays[0], keeps: arrays.count > 2 ? arrays[2] : nil, recomputes: recomputes),
                     arrays[1])
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: { step in
                if step.updated {
                    average?.update(from: net)
                }
                return observer?(step) ?? true
            })
        average?.apply(to: net)
        return losses
    }

    /// The Objective-C run: pictures in, a file out.
    static func run<Net: NFKSuperResolutionNetwork>(
        _ net: Net, images: [Any], smallImages: [Any]?, options: NFKMLXSuperResolutionFineTuneOptions, patchSize: Int,
        outputURL: URL, train: (@escaping (Int) throws -> (small: MLXArray, large: MLXArray)) throws -> [Float]
    ) throws -> [NSNumber] {
        guard !images.isEmpty, smallImages.map({ $0.count == images.count }) ?? true else {
            throw NFKMLXError.trainingDataMismatch("the run needs pictures, and one small picture for each when it takes any")
        }
        let large = try images.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let small = try smallImages?.map { try NFKMLXImageBridge.cgImage(fromValue: $0) }
        let size = max(options.batchSize, 1), seed = options.seed
        let side = options.patchSize > 0 ? options.patchSize : patchSize
        let sampler = NFKMLXBatchSampler(count: large.count, batchSize: size, seed: seed)
        let losses = try train { step in
            let pairs = try sampler.indices(forStep: step).enumerated().map { slot, index in
                try NFKMLXSuperResolutionData.trainingExample(image: large[index], small: small?[index],
                                                              scale: net.trainingScale, patchSize: side,
                                                              seed: seed &+ UInt64(step * size + slot))
            }
            return (MLX.stacked(pairs.map(\.small)), MLX.stacked(pairs.map(\.large)))
        }
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

extension NFKMLXSwinIRNet: NFKSuperResolutionNetwork {
    var trainingScale: Int { configuration.scale }
    var trainingWindow: Int { configuration.windowSize }
    var trainingBlockCount: Int { configuration.depths.reduce(0, +) }

    static func reconstructs(_ key: String) -> Bool {
        ["conv_before_upsample.", "upsample.", "conv_up1.", "conv_up2.", "conv_hr.", "conv_last."].contains { key.hasPrefix($0) }
    }
}

extension NFKMLXHATNet: NFKSuperResolutionNetwork {
    var trainingScale: Int { configuration.upscale }
    var trainingWindow: Int { configuration.windowSize }
    var trainingBlockCount: Int { configuration.groups * configuration.blocksPerGroup }

    static func reconstructs(_ key: String) -> Bool {
        ["conv_before_upsample.", "upsample.", "conv_last."].contains { key.hasPrefix($0) }
    }
}

extension NFKSuperResolutionNetwork {
    /// Unfreezes the convolutions after the body.
    func thawReconstruction() {
        for (key, module) in leafModules().flattened() where Self.reconstructs(key + ".") {
            module.unfreeze()
        }
    }
}

extension NFKMLXSwinIR {

    /// The rate the reference fine-tunes at, half the one it trains from scratch at. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-4

    /// Builds the SwinIR network itself, ready to fine-tune.
    ///
    /// - Parameters:
    ///   - weightsURL: a release, or a file `NFKMLXWeights.save` wrote. Nil leaves the network untrained. Weights for
    ///     another scale load too: the convolutions that do not fit start over, as the reference starts ×3, ×4, and ×8 from
    ///     ×2.
    ///   - configuration: the network's geometry.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, configuration: NFKMLXSwinIRConfiguration = .lightweightSRx2) throws
        -> NFKMLXSwinIRNet {
        let net = try makeNet(configuration)
        if let weightsURL {
            try net.loadForTraining(mapped(try NFKMLXWeights.materializedCheckpoint(url: weightsURL)))
        }
        return net
    }

    /// The small patch each release trained on: 48 pixels for the classical models, 64 for the others.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func patchSize(for configuration: NFKMLXSwinIRConfiguration) -> Int {
        configuration.upsampler == .classical ? 48 : 64
    }

    /// Fine-tunes the network on pairs of small and full-size patches, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:configuration:)`` to build, this to train, and
    /// `NFKMLXWeights.save` to write a file `backendWithVariant:weightsURL:error:` loads at the same variant.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(weightsURL:configuration:)``. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``NFKMLXSuperResolutionData/trainingExample(image:small:scale:patchSize:seed:)``:
    ///     small patches `[N, H, W, 3]` in `0...1`, whose sides are multiples of the window, and the originals. The
    ///     reference reads 32 or 64. An error it throws ends the run.
    ///   - trainable: ``NFKMLXSuperResolutionTrainable/everything`` is the reference's.
    ///   - optimizer: nil uses the reference's Adam.
    ///   - dropPath: how often the last block's attention and MLP branches are dropped; earlier ones drop less.
    ///   - averageDecay: keeps an exponential moving average of the weights and leaves the network holding it. The
    ///     references publish the average at 0.999, which remembers about 1,000 updates: after a shorter run it is mostly the
    ///     starting weights. Zero, the default, keeps the trained weights.
    ///   - recomputes: recomputes each block's activations in the backward pass, for less memory and more time.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - learningRateSchedule: nil halves the rate at 50, 80, 90, and 95 percent of the run with the reference's optimizer.
    ///   - learningRate: the rate the optimizer starts from.
    ///   - steps: how many updates to train for.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: seeds the run's random draws. Nil draws them from MLX's global random state.
    ///   - observer: receives each step and can end the run early.
    ///
    /// The real-world releases were trained on this objective before an adversarial stage, which this recipe does not run.
    /// Fine-tuning one trades some of its invented texture for accuracy.
    ///
    /// A run takes seconds per step; call it off the render thread.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXSwinIRNet, examples: @escaping (Int) throws -> (small: MLXArray, large: MLXArray),
        trainable: NFKMLXSuperResolutionTrainable = .everything, optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate, dropPath: Float = 0.1, averageDecay: Float = 0, recomputes: Bool = true,
        steps: Int, clipGradientNorm: Float? = nil, accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try NFKSuperResolutionRecipe.run(
            net, examples: examples, trainable: trainable, optimizer: optimizer, learningRate: learningRate, betas: (0.9, 0.999),
            halvings: [0.5, 0.8, 0.9, 0.95], dropPath: dropPath, averageDecay: averageDecay, recomputes: recomputes, steps: steps,
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXSwinIR backendWithVariant:weightsURL:error:]` loads the result at the same variant. Blocking;
    /// call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - variant: the geometry to train.
    ///   - weightsURL: a release, a file an earlier run wrote, or either at another scale.
    ///   - images: the full-size pictures, each a `CGImage`.
    ///   - smallImages: each picture at one over the scale of its size. Nil reduces the pictures.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithVariant:weightsURL:images:smallImages:options:outputURL:error:)
    public static func fineTune(variant: NFKMLXSwinIRVariant, weightsURL: URL, images: [Any], smallImages: [Any]?,
                                options: NFKMLXSuperResolutionFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        let configuration = Self.configuration(for: variant)
        let net = try network(weightsURL: weightsURL, configuration: configuration)
        return try NFKSuperResolutionRecipe.run(net, images: images, smallImages: smallImages, options: options,
                                                patchSize: patchSize(for: configuration), outputURL: outputURL) { examples in
            try fineTune(net, examples: examples, trainable: options.trainable,
                         learningRate: options.learningRate > 0 ? options.learningRate : referenceLearningRate,
                         averageDecay: options.averageDecay, steps: options.steps,
                         accumulationSteps: options.accumulationSteps, seed: options.seed)
        }
    }
}

extension NFKMLXHAT {

    /// The rate the reference fine-tunes its ImageNet-pretrained releases at. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 1e-5

    /// The small patch the releases trained on, in pixels. Introduced in InferKit 0.4.0.
    public static let patchSize = 64

    /// Builds the HAT network itself, ready to fine-tune.
    ///
    /// - Parameters:
    ///   - weightsURL: a release, or a file `NFKMLXWeights.save` wrote. Nil leaves the network untrained. Weights for
    ///     another scale load too: the convolutions that do not fit start over.
    ///   - configuration: the network's geometry.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, configuration: NFKMLXHATConfiguration = .base) throws -> NFKMLXHATNet {
        let net = NFKMLXHATNet(configuration)
        if let weightsURL {
            try net.loadForTraining(mapped(try NFKMLXWeights.materializedCheckpoint(url: weightsURL)))
        }
        return net
    }

    /// Fine-tunes the network on pairs of small and full-size patches, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:configuration:)`` to build, this to train, and
    /// `NFKMLXWeights.save` to write a file `backendWithVariant:weightsURL:error:` loads at the same variant.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(weightsURL:configuration:)``. Freezing is applied here and persists on it.
    ///   - examples: one batch per step, from ``NFKMLXSuperResolutionData/trainingExample(image:small:scale:patchSize:seed:)``:
    ///     small patches `[N, H, W, 3]` in `0...1`, whose sides are multiples of 16, and the originals. The reference reads
    ///     four on each of eight GPUs. An error it throws ends the run.
    ///   - learningRate: the reference trains a new scale from ×2 at ten times the default, 1e-4.
    ///   - learningRateSchedule: nil halves the rate at 50, 80, 90, and 96 percent of the run with the reference's optimizer.
    ///   - optimizer: nil uses the reference's Adam.
    ///   - trainable: ``NFKMLXSuperResolutionTrainable/everything`` is the reference's.
    ///   - dropPath: how often the last block's attention and MLP branches are dropped; earlier ones drop less.
    ///   - averageDecay: keeps an exponential moving average of the weights and leaves the network holding it. Zero, the
    ///     default, keeps the trained weights.
    ///   - recomputes: recomputes each block's activations in the backward pass, for less memory and more time.
    ///   - steps: how many updates to train for.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: seeds the run's random draws. Nil draws them from MLX's global random state.
    ///   - observer: receives each step and can end the run early.
    ///
    /// ``NFKMLXSwinIR``'s note on its real-world releases holds here too. A run takes seconds per step; call it off the render
    /// thread. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXHATNet, examples: @escaping (Int) throws -> (small: MLXArray, large: MLXArray),
        trainable: NFKMLXSuperResolutionTrainable = .everything, optimizer: Optimizer? = nil,
        learningRate: Float = referenceLearningRate, dropPath: Float = 0.1, averageDecay: Float = 0, recomputes: Bool = true,
        steps: Int, clipGradientNorm: Float? = nil, accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        try NFKSuperResolutionRecipe.run(
            net, examples: examples, trainable: trainable, optimizer: optimizer, learningRate: learningRate, betas: (0.9, 0.99),
            halvings: [0.5, 0.8, 0.9, 0.96], dropPath: dropPath, averageDecay: averageDecay, recomputes: recomputes, steps: steps,
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed, observer: observer)
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXHAT backendWithVariant:weightsURL:error:]` loads the result at the same variant. The parameters
    /// are `+[NFKMLXSwinIR fineTuneWithVariant:weightsURL:images:smallImages:options:outputURL:error:]`'s. Blocking; call it
    /// off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(fineTuneWithVariant:weightsURL:images:smallImages:options:outputURL:error:)
    public static func fineTune(variant: NFKMLXHATVariant, weightsURL: URL, images: [Any], smallImages: [Any]?,
                                options: NFKMLXSuperResolutionFineTuneOptions, outputURL: URL) throws -> [NSNumber] {
        let net = try network(weightsURL: weightsURL, configuration: specs(for: variant).configuration)
        return try NFKSuperResolutionRecipe.run(net, images: images, smallImages: smallImages, options: options,
                                                patchSize: patchSize, outputURL: outputURL) { examples in
            try fineTune(net, examples: examples, trainable: options.trainable,
                         learningRate: options.learningRate > 0 ? options.learningRate : referenceLearningRate,
                         averageDecay: options.averageDecay, steps: options.steps,
                         accumulationSteps: options.accumulationSteps, seed: options.seed)
        }
    }
}

/// The settings of a SwinIR or HAT fine-tune from Objective-C.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSuperResolutionFineTuneOptions)
public final class NFKMLXSuperResolutionFineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 100
    /// How many patches each step reads.
    @objc public var batchSize = 4
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// Which parameters move.
    @objc public var trainable = NFKMLXSuperResolutionTrainable.everything
    /// Adam's rate; 0, the default, takes the model's own.
    @objc public var learningRate: Float = 0
    /// The side of the small patch, a multiple of the network's window; 0, the default, takes the model's own.
    @objc public var patchSize = 0
    /// Keeps an exponential moving average of the weights at this decay and writes it in place of the trained weights. The
    /// references' is 0.999, which suits runs of several thousand updates; 0, the default, keeps none.
    @objc public var averageDecay: Float = 0
    /// Seeds the order of the pictures, the patches, and stochastic depth.
    @objc public var seed: UInt64 = 0
}
