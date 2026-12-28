//
//  NFKMLXBiSeNetV2TrainingTests.swift
//  InferKitMLXTests
//
//  BiSeNetV2's fine-tune: the five heads' losses, the gradients, the running statistics, the parameter groups, and the
//  color steps on the reference's own code (`run_reference.py bisenetv2_loss`, IK_PARITY_BISENETV2_LOSS), the crop, the
//  retargeted classifiers, and train, save, reload round trips through the backend.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXBiSeNetV2TrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_228)
    }

    override func tearDown() {
        for directory in directories {
            try? FileManager.default.removeItem(at: directory)
        }
        directories = []
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: - Fixtures

    private func scratchFile() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("bisenetv2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory.appendingPathComponent("tuned.safetensors")
    }

    /// A gray picture whose left part, `split` columns wide, is at one level and the rest at another.
    private func halves(width: Int, height: Int, split: Int, left: UInt8, right: UInt8) throws -> CGImage {
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for index in 0 ..< width * height {
            let level = index % width < split ? left : right
            for channel in 0 ..< 3 {
                bytes[index * 4 + channel] = level
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    /// Two images whose halves are the two classes.
    private func batch(classCount: Int = 2) throws -> (images: MLXArray, labels: MLXArray) {
        let picture = try halves(width: 64, height: 64, split: 32, left: 30, right: 220)
        let map = try halves(width: 64, height: 64, split: 32, left: 0, right: 255)
        let labels = try NFKMLXTrainingData.labels(map, classCount: classCount)
        let one = try NFKMLXBiSeNetV2.trainingExample(image: picture, labels: labels, width: 64, height: 64)
        return (MLX.stacked([one.image, one.image]), MLX.stacked([one.labels, one.labels]))
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        let y = b.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        guard x.count == y.count else { return 0 }
        var dot = 0.0, nx = 0.0, ny = 0.0
        for index in x.indices {
            dot += x[index] * y[index]
            nx += x[index] * x[index]
            ny += y[index] * y[index]
        }
        return nx > 0 && ny > 0 ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
    }

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_BISENETV2_LOSS"] else {
            throw XCTSkip("set IK_PARITY_BISENETV2_LOSS to the record of run_reference.py bisenetv2_loss")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func release() throws -> URL {
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_BISENETV2"] else {
            throw XCTSkip("set IK_VAL_BISENETV2 to the released weights")
        }
        return URL(fileURLWithPath: path)
    }

    // MARK: - The reference's step

    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            guard key.hasPrefix(prefix) else { return nil }
            return (NFKMLXBiSeNetV2.remapReferenceKey(String(key.dropFirst(prefix.count))),
                    value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        })
    }

    func testTheTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try NFKMLXBiSeNetV2.network(weightsURL: try release())
        XCTAssertEqual(net.classCount, 19)
        net.dropout = 0
        net.unfreeze()
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        let objective = NFKMLXBiSeNetObjective()
        let pixels = try XCTUnwrap(record["pixels"]), labels = try XCTUnwrap(record["labels"])
        let (losses, gradients) = valueAndGrad(model: net) { net, arrays in
            let logits = net.trainingLogits(arrays[0])
            let each = ([logits.main] + logits.auxiliary).map { objective.ohem($0, arrays[1]) }
            return [each.reduce(MLXArray(Float(0)), +)] + each
        }(net, [pixels, labels])
        let expected = try XCTUnwrap(record["losses"]).asArray(Float.self)
        XCTAssertEqual(losses.count, 6)
        for (index, value) in expected.enumerated() {
            XCTAssertEqual(losses[index + 1].item(Float.self), value, accuracy: 1e-4 * max(value, 1), "head \(index)")
        }

        let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
        let norms = part(record, "n::")
        XCTAssertEqual(Set(flat.keys), Set(norms.keys), "every parameter of the five heads and the branches trains")
        // A 1×1 convolution and another normalization follow each of these biases and take any constant away, so the true
        // gradient is zero and what either side computes is rounding. The record names every gradient that is zero in float64,
        // with the reference's own float32 norm there, which is the measure of ours.
        let idle = part(record, "idle::")
        XCTAssertEqual(Set(idle.keys), ["s3.0.shortcut_dw_bn.bias", "s4.0.shortcut_dw_bn.bias", "s5_4.0.shortcut_dw_bn.bias",
                                        "s5_5.bn.bias"])
        for (key, norm) in norms {
            let value = try XCTUnwrap(flat[key], key), expected = norm.item(Float.self)
            let own = sqrt(value.square().sum()).item(Float.self)
            if let rounding = idle[key]?.item(Float.self) {
                XCTAssertLessThanOrEqual(own, 2 * rounding, key)
                print("bisenetv2 idle \(key) \(own) against \(rounding)")
            } else {
                XCTAssertEqual(own, expected, accuracy: 0.01 * expected + 1e-7, key)
            }
        }
        var floor = 1.0
        for (key, reference) in part(record, "g::") where idle[key] == nil {
            let agreement = cosine(try XCTUnwrap(flat[key], key), reference)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.9999, key)
        }
        let stored = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, reference) in part(record, "s::") {
            let difference = largest(try XCTUnwrap(stored[key], key) - reference)
            XCTAssertLessThan(difference, 1e-3 * max(largest(reference), 1e-3), key)
        }
        print("VALIDATION PARITY bisenetv2-loss \(losses.map { $0.item(Float.self) }) against \(expected), gradient cosine floor \(floor)")
    }

    func testTheHeadsTrainAtTenTimesTheRateAndOnlyConvolutionsDecay() throws {
        try requireMLXRuntime()
        let groups = part(try record(), "group::")
        let net = NFKMLXBiSeNetV2Net(auxiliary: true)
        let parameters = net.trainableParameters().flattened()
        XCTAssertEqual(Set(parameters.map(\.0)), Set(groups.keys))
        for (key, value) in parameters {
            let expected = try XCTUnwrap(groups[key], key).asArray(Float.self)
            let group = NFKMLXBiSeNetV2.parameterGroup(key, dimensions: value.ndim)
            XCTAssertEqual(group.rateScale, expected[0], key)
            XCTAssertEqual(group.weightDecay, expected[1], accuracy: 1e-9, key)
        }
    }

    func testTheColorsMoveAsTheReferenceMovesThem() throws {
        try requireMLXRuntime()
        let record = try record()
        let picture = try XCTUnwrap(record["jitter.picture"]).asType(.float32)
        // The reference draws in double precision, which the record's copy of the rates does not hold.
        let rates = [0.7, 1.3, 0.65, 1.37, 0.62, 1.4]
        XCTAssertEqual(try XCTUnwrap(record["jitter.rates"]).asArray(Float.self), rates.map { Float($0) })
        for index in 0 ..< 2 {
            let moved = NFKMLXBiSeNetV2.jittered(picture, brightness: rates[index * 3], contrast: rates[index * 3 + 1],
                                                 saturation: rates[index * 3 + 2])
            XCTAssertEqual(largest(moved - (try XCTUnwrap(record["jitter.\(index)"])).asType(.float32)), 0, "picture \(index)")
        }
    }

    // MARK: - The crop

    func testACropKeepsThePictureAndItsLabelsTogether() throws {
        try requireMLXRuntime()
        let picture = try halves(width: 200, height: 120, split: 90, left: 20, right: 235)
        let labels = try NFKMLXTrainingData.labels(try halves(width: 200, height: 120, split: 90, left: 0, right: 255), classCount: 3)
        XCTAssertEqual(labels.max().item(Int32.self), 2)
        var padded = false
        for seed in UInt64(0) ..< 12 {
            let example = try NFKMLXBiSeNetV2.trainingExample(image: picture, labels: labels, seed: seed, width: 128, height: 96)
            XCTAssertEqual(example.image.shape, [96, 128, 3])
            XCTAssertEqual(example.labels.shape, [96, 128])
            let levels = example.image[0..., 0..., 0].asArray(Float.self), classes = example.labels.asArray(Int32.self)
            var dark = [Float](), bright = [Float](), wrong = 0
            for (level, label) in zip(levels, classes) {
                if label == 0 {
                    dark.append(level)
                    wrong += level > 0.45 ? 1 : 0
                } else if label == 2 {
                    bright.append(level)
                    wrong += level < 0.3 ? 1 : 0
                }
            }
            padded = padded || classes.contains(255)
            if let darkest = dark.min(), let brightest = bright.max() {
                XCTAssertGreaterThan(brightest, darkest, "seed \(seed)")
            }
            // One mixed column at the seam is the most a bilinear resize blurs beside nearest labels.
            XCTAssertLessThanOrEqual(wrong, 2 * 96, "seed \(seed)")
        }
        XCTAssertTrue(padded, "a small picture is padded with unscored pixels")
        let same = try NFKMLXBiSeNetV2.trainingExample(image: picture, labels: labels, seed: 4, width: 128, height: 96)
        let again = try NFKMLXBiSeNetV2.trainingExample(image: picture, labels: labels, seed: 4, width: 128, height: 96)
        XCTAssertEqual(largest(same.image - again.image), 0)
    }

    func testAnUnusableExampleIsRefused() throws {
        try requireMLXRuntime()
        let picture = try halves(width: 64, height: 64, split: 32, left: 0, right: 255)
        XCTAssertThrowsError(try NFKMLXBiSeNetV2.trainingExample(image: picture, labels: MLXArray.zeros([32, 64], type: Int32.self)))
        XCTAssertThrowsError(try NFKMLXBiSeNetV2.trainingExample(image: picture, labels: MLXArray.zeros([64, 64], type: Int32.self),
                                                                 width: 100, height: 64))
        let net = try NFKMLXBiSeNetV2.network(weightsURL: nil, classCount: 2)
        let item = try batch()
        XCTAssertThrowsError(try NFKMLXBiSeNetV2.fineTune(net, examples: { _ in (item.images[0 ..< 1], item.labels[0 ..< 1]) }, steps: 1),
                             "one image")
        XCTAssertThrowsError(try NFKMLXBiSeNetV2.fineTune(NFKMLXBiSeNetV2.makeNet(), examples: { _ in item }, steps: 1),
                             "no auxiliary heads")
        var steps = 0
        XCTAssertThrowsError(try NFKMLXBiSeNetV2.fineTune(net, examples: { step in
            step == 0 ? item : (item.images[0 ..< 1], item.labels[0 ..< 1])
        }, trainable: .heads, steps: 3, observer: { _ in steps += 1; return true }))
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // MARK: - Training

    func testAHeadRunLeavesTheBranchesAndTheirStatisticsAlone() throws {
        try requireMLXRuntime()
        let net = try NFKMLXBiSeNetV2.network(weightsURL: nil, classCount: 2), item = try batch()
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 + 0) })
        eval(Array(before.values))
        try NFKMLXBiSeNetV2.fineTune(net, examples: { _ in item }, trainable: .heads, steps: 2)
        for (key, value) in net.parameters().flattened() {
            let moved = largest(value - (try XCTUnwrap(before[key])))
            if key.hasPrefix("head_") || key.hasPrefix("aux") {
                XCTAssertGreaterThan(moved, 0, key)
            } else {
                XCTAssertEqual(moved, 0, key)
            }
        }
    }

    func testARunLowersTheLossAndReloadsThroughTheBackend() throws {
        try requireMLXRuntime()
        let net = try NFKMLXBiSeNetV2.network(weightsURL: nil, classCount: 3), item = try batch(classCount: 3)
        let losses = try NFKMLXBiSeNetV2.fineTune(net, examples: { _ in item }, steps: 25, learningRateSchedule: .constant, seed: 5)
        XCTAssertLessThan(try XCTUnwrap(losses.last), 0.7 * losses[0])
        net.train(false)
        let file = try scratchFile()
        try NFKMLXWeights.save(net, to: file)

        let inference = try NFKMLXBiSeNetV2.loadedNet(weightsURL: file)
        XCTAssertEqual(inference.classCount, 3, "the weights say how many classes they tell apart")
        XCTAssertNil(inference.aux2)
        let input = NFKMLXBiSeNetNet.cityscapesNormalized(item.images)
        XCTAssertLessThan(largest(inference.logits(input) - net.logits(input)), 1e-4)
        let resumed = try NFKMLXBiSeNetV2.network(weightsURL: file)
        XCTAssertEqual(largest(try XCTUnwrap(resumed.aux54).out.weight - (try XCTUnwrap(net.aux54)).out.weight), 0)

        let backend = try NFKMLXBiSeNetV2.backend(weightsURL: file)
        let picture = try halves(width: 64, height: 64, split: 32, left: 30, right: 220)
        XCTAssertNotNil(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: picture])).output(forKey: NFKOutputImage))
    }

    func testAnotherNumberOfClassesStartsOnlyTheClassifiersOver() throws {
        try requireMLXRuntime()
        let file = try scratchFile(), net = try NFKMLXBiSeNetV2.network(weightsURL: nil, classCount: 2)
        try NFKMLXWeights.save(net, to: file)
        let retargeted = try NFKMLXBiSeNetV2.network(weightsURL: file, classCount: 5)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, value) in retargeted.parameters().flattened() {
            let old = try XCTUnwrap(before[key], key)
            if key.hasPrefix("head_out.") || key.contains(".out.") {
                XCTAssertEqual(value.dim(0) * 2, old.dim(0) * 5, key)
            } else {
                XCTAssertEqual(largest(value - old), 0, key)
            }
        }
    }

    func testTheReleaseLearnsClassesOfItsOwn() throws {
        try requireMLXRuntime()
        let weights = try release(), file = try scratchFile()
        let picture = try halves(width: 256, height: 128, split: 100, left: 40, right: 210)
        let map = try halves(width: 256, height: 128, split: 100, left: 0, right: 255)
        let options = NFKMLXBiSeNetV2FineTuneOptions()
        options.classCount = 2
        options.steps = 60
        options.cropWidth = 128
        options.cropHeight = 64
        let losses = try NFKMLXBiSeNetV2.fineTune(weightsURL: weights, images: [picture], labelMaps: [map], options: options,
                                                  outputURL: file)
        XCTAssertLessThan(try XCTUnwrap(losses.last).floatValue, 0.8 * losses[0].floatValue)
        let net = try NFKMLXBiSeNetV2.loadedNet(weightsURL: file)
        let found = net.segment(try NFKMLXTrainingData.tensor(picture))[0..., 0..., 0]
        let expected = try NFKMLXTrainingData.labels(map, classCount: 2).asType(.float32)
        XCTAssertGreaterThan((found .== expected).asType(.float32).mean().item(Float.self), 0.9)
    }
}
