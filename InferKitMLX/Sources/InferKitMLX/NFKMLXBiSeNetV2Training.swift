//
//  NFKMLXBiSeNetV2Training.swift
//  InferKitMLX
//
//  Retargeting BiSeNetV2 to a consumer's own classes.
//
//  CoinCheung/BiSeNet trained the released model with the pixel-shuffle heads its history holds up to c6d7405, through
//  `tools/train_amp.py` and `configs/bisenetv2_city.py`: the main head and four auxiliary heads are each scored by the
//  OHEM cross-entropy V1 uses, and the five losses add. SGD at 0.005 with momentum 0.9 decays convolution weights by 5e-4
//  and nothing else, trains every head at ten times the rate, and follows V1's schedule.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX
import MLXNN
import MLXOptimizers

/// Which parameters a BiSeNetV2 fine-tune updates.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXBiSeNetV2Trainable)
public enum NFKMLXBiSeNetV2Trainable: Int, Sendable {
    /// The main head and the four auxiliary heads, over frozen branches that keep their statistics.
    case heads
    /// Every parameter, as the reference trains.
    case everything
}

/// One of the four heads that supervise the semantic branch in training: a block, dropout, a second block, and a classifier
/// a pixel shuffle spreads to full size.
final class NFKBiSeNetV2AuxiliaryHead: Module {
    @ModuleInfo(key: "conv") var conv: NFKBiSeNetConvBlock
    @ModuleInfo(key: "mid") var mid: NFKBiSeNetConvBlock
    @ModuleInfo(key: "out") var out: Conv2d
    let upFactor: Int

    init(inChannels: Int, classCount: Int, upFactor: Int) {
        self.upFactor = upFactor
        let cells = upFactor * upFactor
        _conv.wrappedValue = NFKBiSeNetConvBlock(inChannels: inChannels, outChannels: 128)
        _mid.wrappedValue = NFKBiSeNetConvBlock(inChannels: 128, outChannels: cells)
        _out.wrappedValue = Conv2d(inputChannels: cells, outputChannels: classCount * cells, kernelSize: 1)
    }

    func callAsFunction(_ x: MLXArray, dropping: (MLXArray) -> MLXArray) -> MLXArray {
        NFKMLXPixelShuffle.apply(out(mid(dropping(conv(x)))), factor: upFactor)
    }
}

extension NFKMLXBiSeNetV2 {

    /// The reference's SGD rate. Introduced in InferKit 0.4.0.
    public static let referenceLearningRate: Float = 5e-3

    /// Builds the segmentation network itself with its auxiliary heads, ready to fine-tune.
    ///
    /// - Parameters:
    ///   - weightsURL: the release, or a file `NFKMLXWeights.save` wrote. Nil leaves the network untrained.
    ///   - classCount: the consumer's number of classes. When it differs from the weights' own, the five classifiers start
    ///     over at the reference's initialization and everything else loads. Nil keeps the weights' count.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func network(weightsURL: URL?, classCount: Int? = nil) throws -> NFKMLXBiSeNetV2Net {
        guard let weightsURL else {
            let net = NFKMLXBiSeNetV2Net(classCount: classCount ?? 19, auxiliary: true)
            restart(net) { _ in true }
            return net
        }
        let mapped = Self.mapped(try NFKMLXWeights.materializedCheckpoint(url: weightsURL))
        let stored = storedClassCount(mapped) ?? 19
        let net = NFKMLXBiSeNetV2Net(classCount: classCount ?? stored, auxiliary: true)
        let retargets = net.classCount != stored
        let present = Set(mapped.map(\.0))
        func restarts(_ key: String) -> Bool {
            !present.contains(key) || (retargets && (key.hasPrefix("head_out.") || key.contains(".out.")))
        }
        restart(net, restarts)
        try NFKMLXWeights.apply(mapped.filter { !restarts($0.0) }, to: net, strict: false)
        net.train(false)
        return net
    }

    /// `init_weights`: a normal draw of variance `2 / fan-out` for a convolution, and no bias.
    private static func restart(_ net: NFKMLXBiSeNetV2Net, _ matches: (String) -> Bool) {
        let fresh = net.parameters().flattened().compactMap { key, value -> (String, MLXArray)? in
            guard matches(key) else { return nil }
            if value.ndim == 4 {
                let fan = Float(value.dim(0) * value.dim(1) * value.dim(2))
                return (key, MLXRandom.normal(value.shape) * sqrtf(2 / fan))
            }
            return key == "head_out.bias" || key.hasSuffix(".out.bias") ? (key, MLXArray.zeros(value.shape)) : nil
        }
        net.update(parameters: ModuleParameters.unflattened(fresh))
        eval(net.parameters())
    }

    /// Reads one training example as the reference's loader does: a random size, a crop with unscored padding, a mirror
    /// half of the time, and random brightness, contrast, and saturation.
    ///
    /// - Parameters:
    ///   - image: the picture.
    ///   - labels: class indices `[H, W]` at the picture's size, from ``NFKMLXTrainingData/labels(_:classCount:colorSpace:)``,
    ///     with 255 on pixels left unscored.
    ///   - seed: draws the augmentation. Nil resizes the picture to fill the crop and cuts its middle.
    ///   - width: the crop's width, a multiple of 32. The reference's is 1024.
    ///   - height: the crop's height, a multiple of 32. The reference's is 512.
    ///   - scales: the range the picture's size is multiplied by. The reference's suits Cityscapes' 2048 by 1024 pictures.
    /// - Returns: the picture `[height, width, 3]` in `0...1` and its labels `[height, width]`.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func trainingExample(image: CGImage, labels: MLXArray, seed: UInt64? = nil, width: Int = 1024,
                                       height: Int = 512, scales: ClosedRange<Double> = 0.375 ... 1)
        throws -> (image: MLXArray, labels: MLXArray) {
        guard labels.shape == [image.height, image.width] else {
            throw NFKMLXError.trainingDataMismatch("the labels are \(labels.shape) and their image "
                                                  + "[\(image.height), \(image.width)]")
        }
        guard width >= 32, height >= 32, width % 32 == 0, height % 32 == 0 else {
            throw NFKMLXError.trainingDataMismatch("a crop's sides are multiples of 32; got \(width)×\(height)")
        }
        var generator = NFKMLXSplitMix64(seed: seed ?? 0)
        let scale = seed == nil
            ? max(Double(width) / Double(image.width), Double(height) / Double(image.height))
            : Double.random(in: scales, using: &generator)
        let columns = Int((Double(image.width) * scale).rounded(.up)), rows = Int((Double(image.height) * scale).rounded(.up))
        let picture = try NFKMLXTrainingData.tensor(image).expandedDimensions(axis: 0)
        var pixels = MLX.round(NFKMLXResample.resizeBilinear(picture, height: rows, width: columns)[0] * 255)
        func nearest(_ from: Int, _ to: Int) -> MLXArray {
            MLXArray((0 ..< to).map { Int32(min(Int(Double($0) * Double(from) / Double(to)), from - 1)) })
        }
        var classes = labels.asType(.int32).take(nearest(image.height, rows), axis: 0).take(nearest(image.width, columns), axis: 1)

        let padRows = rows < height ? (height - rows) / 2 + 1 : 0, padColumns = columns < width ? (width - columns) / 2 + 1 : 0
        if padRows > 0 || padColumns > 0 {
            pixels = padded(pixels, widths: [IntOrPair(padRows), IntOrPair(padColumns), 0])
            classes = padded(classes, widths: [IntOrPair(padRows), IntOrPair(padColumns)], value: MLXArray(Int32(255)))
        }
        let (spareRows, spareColumns) = (pixels.dim(0) - height, pixels.dim(1) - width)
        var top = spareRows / 2, left = spareColumns / 2
        if seed != nil {
            top = Int(Double.random(in: 0 ..< 1, using: &generator) * Double(spareRows))
            left = Int(Double.random(in: 0 ..< 1, using: &generator) * Double(spareColumns))
        }
        pixels = pixels[top ..< top + height, left ..< left + width]
        classes = classes[top ..< top + height, left ..< left + width]
        if seed != nil {
            if Bool.random(using: &generator) {
                let mirrored = MLXArray((0 ..< width).reversed().map { Int32($0) })
                pixels = pixels.take(mirrored, axis: 1)
                classes = classes.take(mirrored, axis: 1)
            }
            pixels = jittered(pixels, brightness: Double.random(in: 0.6 ... 1.4, using: &generator),
                              contrast: Double.random(in: 0.6 ... 1.4, using: &generator),
                              saturation: Double.random(in: 0.6 ... 1.4, using: &generator))
        }
        let example = (image: pixels / 255, labels: classes)
        eval(example.image, example.labels)
        return example
    }

    /// `ColorJitter` over whole levels `[H, W, 3]` in `0...255`, each step cut to a whole level.
    ///
    /// @discussion A cut turns a rounding error into a level: one result in sixty can be whole, and the reference keeps or
    /// loses it by its last bit. The tables are therefore built in double precision, and the matrix product adds its three
    /// single-precision terms in channel order with one rounding each, which is what NumPy's product computes on Apple Silicon.
    static func jittered(_ pixels: MLXArray, brightness: Double, contrast: Double, saturation: Double) -> MLXArray {
        func level(_ value: Double) -> Double { min(max(value, 0), 255).rounded(.down) }
        let table = (0 ..< 256).map { Float(level(74 + (level(Double($0) * brightness) - 74) * contrast)) }
        let own = Float(1 + 2 * saturation), other = Float(1 - saturation)
        var values = pixels.asType(.float32).asArray(Float.self)
        for start in stride(from: 0, to: values.count, by: 3) {
            let red = table[Int(values[start])], green = table[Int(values[start + 1])], blue = table[Int(values[start + 2])]
            func mixed(_ first: Float, _ second: Float, _ third: Float) -> Float {
                let sum = (red * first).addingProduct(green, second).addingProduct(blue, third)
                return min(max(sum / 3, 0), 255).rounded(.down)
            }
            values[start] = mixed(own, other, other)
            values[start + 1] = mixed(other, own, other)
            values[start + 2] = mixed(other, other, own)
        }
        return MLXArray(values, pixels.shape)
    }

    /// Fine-tunes the network on a consumer's own annotated images, returning the loss from each step.
    ///
    /// The whole path is three calls: ``network(weightsURL:classCount:)`` to build, this to train, and `NFKMLXWeights.save`
    /// to write a file `backendWithWeightsURL:error:` loads, whatever its number of classes. The file keeps the auxiliary
    /// heads, which a later run trains on and a backend ignores.
    ///
    /// - Parameters:
    ///   - net: the network, from ``network(weightsURL:classCount:)``. Freezing is applied here and persists on it.
    ///   - examples: one batch per step: images `[N, H, W, 3]` in `0...1` and class indices `[N, H, W]`, with 255 on pixels
    ///     left unscored. `N` is at least two, because the context embedding normalizes one pooled value per image. Both
    ///     sides are multiples of 32; a larger batch is cropped from its top left. The reference reads sixteen 1024 by 512
    ///     crops. An error it throws ends the run.
    ///   - trainable: ``NFKMLXBiSeNetV2Trainable/everything`` is the reference's.
    ///   - objective: V1's, over all five heads.
    ///   - optimizer: nil uses the reference's SGD: momentum 0.9, weight decay 5e-4 on convolution weights alone, and ten
    ///     times `learningRate` on the heads.
    ///   - clipGradientNorm: bounds the global gradient norm. The reference does not clip.
    ///   - learningRateSchedule: nil warms up exponentially from a tenth of the rate over 1,000 steps and decays by
    ///     `(1 − progress)^0.9`, with the reference's optimizer.
    ///   - learningRate: the rate of the reference's optimizer. An optimizer passed in carries its own.
    ///   - steps: how many updates.
    ///   - accumulationSteps: how many batches each update averages; `steps` counts updates.
    ///   - precision: the precision the passes compute in; float32 by default.
    ///   - checkpoint: writes the network periodically, so a suspended run keeps its progress.
    ///   - seed: seeds the dropout.
    ///   - observer: receives each step and can end the run early.
    ///
    /// A run takes seconds per step; call it off the render thread.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func fineTune(
        _ net: NFKMLXBiSeNetV2Net, examples: @escaping (Int) throws -> (images: MLXArray, labels: MLXArray),
        trainable: NFKMLXBiSeNetV2Trainable = .everything, objective: NFKMLXBiSeNetObjective = NFKMLXBiSeNetObjective(),
        optimizer: Optimizer? = nil, learningRate: Float = referenceLearningRate, steps: Int, clipGradientNorm: Float? = nil,
        accumulationSteps: Int = 1, precision: NFKMLXTrainingPrecision = .float32,
        learningRateSchedule: NFKMLXLearningRateSchedule? = nil, checkpoint: NFKMLXTrainingCheckpoint? = nil,
        seed: UInt64? = nil, observer: NFKMLXTrainer.Observer? = nil
    ) throws -> [Float] {
        func read(_ step: Int) throws -> [MLXArray] {
            let batch = try examples(step)
            let (images, labels) = (batch.images, batch.labels)
            guard images.ndim == 4, images.dim(0) >= 2, images.dim(3) == 3, labels.shape == Array(images.shape.dropLast()),
                  min(images.dim(1), images.dim(2)) >= 32 else {
                throw NFKMLXError.trainingDataMismatch("BiSeNetV2 trains on batches of at least two images [N, H, W, 3] of 32 "
                                                      + "pixels a side with labels [N, H, W]; got \(images.shape) and \(labels.shape)")
            }
            let height = images.dim(1) / 32 * 32, width = images.dim(2) / 32 * 32
            return [NFKMLXBiSeNetNet.cityscapesNormalized(images[0..., 0 ..< height, 0 ..< width]),
                    labels[0..., 0 ..< height, 0 ..< width]]
        }
        guard net.aux2 != nil else {
            throw NFKMLXError.unsupportedConfiguration("a BiSeNetV2 without its auxiliary heads does not train; build it with "
                                                      + "network(weightsURL:classCount:)")
        }
        var latest = try read(0)
        // The trainer's batches cannot throw, so a bad one ends the run and is reported after it.
        var failure: Error?
        let losses = try NFKMLXFineTune.run(
            net,
            freezing: {
                net.unfreeze()
                if trainable == .heads {
                    net.freeze()
                    net.heads.forEach { $0.unfreeze() }
                }
            },
            optimizer: optimizer,
            reference: { referenceOptimizer(for: net, learningRate: learningRate) },
            referenceSchedule: { .exponentialWarmupPoly(steps: steps, power: 0.9, warmupSteps: 1000, warmupRatio: 0.1) },
            steps: steps,
            arrays: { step in
                if step > 0, failure == nil {
                    do {
                        latest = try read(step)
                    } catch {
                        failure = error
                    }
                }
                return latest
            },
            loss: { net, arrays in
                let logits = net.trainingLogits(arrays[0])
                return objective.loss(logits: logits.main, auxiliaryLogits: logits.auxiliary, labels: arrays[1])
            },
            clipGradientNorm: clipGradientNorm, accumulationSteps: accumulationSteps, precision: precision,
            learningRateSchedule: learningRateSchedule, checkpoint: checkpoint, seed: seed,
            observer: { step in failure == nil && (observer?(step) ?? true) })
        if let failure {
            throw failure
        }
        return losses
    }

    /// The rate's multiple and the weight decay `get_params` and `set_optimizer` give a parameter.
    static func parameterGroup(_ key: String, dimensions: Int) -> (rateScale: Float, weightDecay: Float) {
        (key.hasPrefix("head_") || key.hasPrefix("aux") ? 10 : 1, dimensions > 1 ? 5e-4 : 0)
    }

    static func referenceOptimizer(for net: NFKMLXBiSeNetV2Net, learningRate: Float) -> Optimizer {
        let sizes = Dictionary(uniqueKeysWithValues: net.trainableParameters().flattened().map { ($0.0, $0.1.ndim) })
        return NFKMLXReferenceOptimizers.sgd(learningRate: learningRate, momentum: 0.9, over: net) { key in
            parameterGroup(key, dimensions: sizes[key] ?? 1)
        }
    }

    /// Fine-tunes the network and writes it to `outputURL`, returning each step's loss.
    ///
    /// @discussion `+[NFKMLXBiSeNetV2 backendWithWeightsURL:error:]` loads the result, whatever its number of classes.
    /// Blocking; call it off the main and render threads. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - weightsURL: the release, or a file an earlier run wrote.
    ///   - images: each example's picture, a `CGImage`.
    ///   - labelMaps: each picture's classes at its size, a grayscale `CGImage` in the encoding the backend writes: class
    ///     `i` of `n` at `i / (n − 1)`.
    ///   - options: the run's settings.
    ///   - outputURL: the safetensors file to write.
    @objc(fineTuneWithWeightsURL:images:labelMaps:options:outputURL:error:)
    public static func fineTune(weightsURL: URL, images: [Any], labelMaps: [Any], options: NFKMLXBiSeNetV2FineTuneOptions,
                                outputURL: URL) throws -> [NSNumber] {
        guard !images.isEmpty, images.count == labelMaps.count else {
            throw NFKMLXError.trainingDataMismatch("each picture needs one label map")
        }
        let net = try network(weightsURL: weightsURL, classCount: options.classCount > 0 ? options.classCount : nil)
        let pictures = try zip(images, labelMaps).map { image, map in
            (image: try NFKMLXImageBridge.cgImage(fromValue: image),
             labels: try NFKMLXTrainingData.labels(try NFKMLXImageBridge.cgImage(fromValue: map), classCount: net.classCount))
        }
        let size = max(options.batchSize, 2), seed = options.seed
        let sampler = NFKMLXBatchSampler(count: pictures.count, batchSize: size, seed: seed)
        let losses = try fineTune(net, examples: { step in
            let batch = try sampler.indices(forStep: step).enumerated().map { slot, index in
                try trainingExample(image: pictures[index].image, labels: pictures[index].labels,
                                    seed: seed &+ UInt64(step * size + slot), width: options.cropWidth,
                                    height: options.cropHeight)
            }
            return (MLX.stacked(batch.map(\.image)), MLX.stacked(batch.map(\.labels)))
        }, trainable: options.trainable, learningRate: options.learningRate, steps: options.steps,
           accumulationSteps: options.accumulationSteps, seed: seed)
        try NFKMLXWeights.save(net, to: outputURL)
        return losses.map { NSNumber(value: $0) }
    }
}

/// The settings of a BiSeNetV2 fine-tune from Objective-C. The defaults are the reference's, except the batch.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXBiSeNetV2FineTuneOptions)
public final class NFKMLXBiSeNetV2FineTuneOptions: NSObject {
    /// How many updates.
    @objc public var steps = 100
    /// How many crops each step reads, at least two. The reference reads sixteen.
    @objc public var batchSize = 2
    /// How many batches each update averages.
    @objc public var accumulationSteps = 1
    /// Which parameters move.
    @objc public var trainable = NFKMLXBiSeNetV2Trainable.everything
    /// SGD's rate. The heads train at ten times it.
    @objc public var learningRate: Float = 5e-3
    /// How many classes the network tells apart; 0, the default, keeps the weights' number. Another number starts the five
    /// classifiers over.
    @objc public var classCount = 0
    /// The crop's width, a multiple of 32.
    @objc public var cropWidth = 1024
    /// The crop's height, a multiple of 32.
    @objc public var cropHeight = 512
    /// Seeds the order of the pictures, what each step draws for them, and the dropout.
    @objc public var seed: UInt64 = 0
}
