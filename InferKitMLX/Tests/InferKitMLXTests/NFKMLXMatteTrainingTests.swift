//
//  NFKMLXMatteTrainingTests.swift
//  InferKitMLXTests
//
//  IS-Net's and U²-Net's fine-tunes: the loss, the gradients, and the running statistics on the references' own training
//  code, their loaders' arrays (`run_reference.py side_map_loss`, IK_PARITY_SIDE_MAP_LOSS), and train, save, reload
//  round trips through each backend.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXMatteTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_225)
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
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("matte-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory.appendingPathComponent("tuned.safetensors")
    }

    private func image(_ rgb: [UInt8], width: Int, height: Int) throws -> CGImage {
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for pixel in 0 ..< width * height {
            for channel in 0 ..< 3 {
                bytes[pixel * 4 + channel] = rgb[pixel * 3 + channel]
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    /// A bright rectangle on a dark ground and its matte.
    private func scene(width: Int = 400, height: Int = 300) throws -> (picture: CGImage, matte: CGImage) {
        var picture = [UInt8](), matte = [UInt8]()
        for y in 0 ..< height {
            for x in 0 ..< width {
                let inside = (width / 5 ..< width / 2).contains(x) && (height / 6 ..< height / 2).contains(y)
                picture += inside ? [230, 200, 60] : [20, 40, UInt8(60 + 100 * x / width)]
                matte += inside ? [255, 255, 255] : [0, 0, 0]
            }
        }
        return (try image(picture, width: width, height: height), try image(matte, width: width, height: height))
    }

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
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

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_SIDE_MAP_LOSS"] else {
            throw XCTSkip("set IK_PARITY_SIDE_MAP_LOSS to the record of run_reference.py side_map_loss")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    // MARK: - The objective

    /// The recorded arrays under `prefix`, by this package's names and in its layout.
    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            guard key.hasPrefix(prefix) else { return nil }
            return (NFKMLXU2Net.remapReferenceKey(String(key.dropFirst(prefix.count))),
                    value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        })
    }

    private func compare(_ net: some NFKSideMapNetwork, _ record: [String: MLXArray], prefix: String,
                         holdsGradients: Bool = true) throws {
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record[prefix + name], prefix + name) }
        let plates = try array("plates"), mattes = try array("mattes"), objective = NFKMLXSideMapObjective()
        NFKSideMapRecipe.freeze(net, trainable: .everything)
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        let first = objective.loss(logits: [net.trainingLogits(plates)[0]], matte: mattes).item(Float.self)
        let expectedFirst = try array("first").item(Float.self)
        XCTAssertEqual(first, expectedFirst, accuracy: 1e-4 * max(expectedFirst, 1), prefix)
        let (losses, gradients) = valueAndGrad(model: net) { net, arrays in
            [objective.loss(logits: net.trainingLogits(arrays[0]), matte: arrays[1])]
        }(net, [plates, mattes])
        let expected = try array("loss").item(Float.self)
        XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 1e-4 * max(expected, 1), prefix)

        let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
        let norms = part(record, prefix + "n::")
        XCTAssertEqual(Set(flat.keys), Set(norms.keys), "every weight and bias trains, and no running statistic")
        // A normalization subtracts the batch's mean, so the bias of the convolution before it has no gradient: ours holds
        // float32 rounding there and the record float64's, far under the largest gradient.
        let widest = flat.values.map { largest($0) }.max() ?? 0
        let canceled = Set(norms.keys.filter { $0.hasSuffix("conv_s1.bias") })
        for (key, norm) in norms {
            let value = try XCTUnwrap(flat[key], key), expected = norm.item(Float.self)
            guard !canceled.contains(key) else {
                XCTAssertLessThan(expected, 1e-5 * widest, prefix + key)
                XCTAssertLessThan(largest(value), 1e-5 * widest, prefix + key)
                print("side map idle \(prefix)\(key) \(largest(value)) against \(expected), largest gradient \(widest)")
                continue
            }
            if holdsGradients {
                XCTAssertEqual(sqrt(value.square().sum()).item(Float.self), expected, accuracy: 0.01 * expected + 1e-7, prefix + key)
            }
        }
        var floor = 1.0, weakest = "", distances = [String: Double]()
        for (key, reference) in part(record, prefix + "g::") where !canceled.contains(key) {
            let value = try XCTUnwrap(flat[key], key), agreement = cosine(value, reference)
            distances[key] = NFKFloat64Step.distance(value, reference)
            if agreement < floor {
                (floor, weakest) = (agreement, key)
            }
            if holdsGradients {
                XCTAssertGreaterThan(agreement, 0.9999, prefix + key)
            }
        }
        print("side map float32 \(prefix)" + NFKFloat64Step.farthest(distances, reference: part(record, prefix + "d::")))
        print("side map loss \(prefix)\(losses[0].item(Float.self)) against \(expected), gradient cosine \(floor) at \(weakest)")
    }

    // torch's `BCELoss(sigmoid(x))` and its gradient, float32: a certain mistake costs 100 and has no gradient.
    func testTheEntropySaturatesWhereTheReferencesSigmoidDoes() throws {
        try requireMLXRuntime()
        let logits = MLXArray([1, -2, 20, 20, -30] as [Float]), target = MLXArray([0, 0.25, 0, 1, 1] as [Float])
        let score = valueAndGrad { (x: [MLXArray]) -> [MLXArray] in [NFKProbabilityEntropy.mean(x[0], target) * 5] }
        let (values, slopes) = score([logits])
        // 1.3132617, 0.6269280, 100, 0, and 30.
        XCTAssertEqual(values[0].item(Float.self), 131.9401897, accuracy: 1e-4)
        for (own, expected) in zip(slopes[0].asArray(Float.self), [0.7310586, -0.1307971, 0, 0, -0.0935762] as [Float]) {
            XCTAssertEqual(own, expected, accuracy: 1e-5)
        }
        for (x, y) in [(Float(1), Float(0)), (-2, 0.25), (9, 0)] {
            let plain: Float = max(x, 0) - x * y + log1pf(expf(-abs(x)))
            let own = NFKProbabilityEntropy.mean(MLXArray([x]), MLXArray([y])).item(Float.self)
            XCTAssertEqual(own, plain, accuracy: 1e-3 * plain)
        }
    }

    // A float64 step saturates where float32 training does, unless the objective asks for a float64 sigmoid.
    func testAFloat64EntropyRoundsItsProbabilityUnlessToldNotTo() throws {
        try requireMLXRuntime()
        Device.withDefaultDevice(.cpu) {
            let map = stacked([MLXArray(float64: 20)]), target = stacked([MLXArray(float64: 0)])
            let rounded = NFKProbabilityEntropy.mean(map, target)
            let kept = NFKProbabilityEntropy.mean(map, target, roundsProbability: false)
            XCTAssertEqual(rounded.dtype, .float64)
            XCTAssertEqual(rounded.asType(.float32).item(Float.self), 100)
            XCTAssertEqual(kept.asType(.float32).item(Float.self), 20, accuracy: 1e-4)
        }
    }

    func testISNetsObjectiveAndGradientsMatchTheReference() throws {
        try requireMLXRuntime()
        guard let weights = NFKMLXValidationConfig.environment["IK_VAL_ISNET"] else { throw XCTSkip("set IK_VAL_ISNET") }
        let record = try record()
        try compare(NFKMLXISNet.network(weightsURL: URL(fileURLWithPath: weights)), record, prefix: "isnet.")
    }

    // The reference's own float32 gradients miss its float64 ones on random weights (cosine 0.9942 at worst), so float32 is
    // held to the losses here, and to every gradient on the released weights below. Float64 holds the gradients of both.
    func testARandomU2NetsObjectiveMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        let net = try NFKMLXU2Net.network(variant: .light, weightsURL: nil)
        try NFKMLXWeights.apply(part(record, "u2net.w::").map { ($0, $1) }, to: net, verifyShapes: true)
        try compare(net, record, prefix: "u2net.", holdsGradients: false)
    }

    private func releasedU2NetP() throws -> NFKMLXU2NetNet {
        try NFKMLXSupportLevels.skipIfRetired("u2netp")
        guard let weights = NFKMLXValidationConfig.environment["IK_VAL_U2NETP"] else { throw XCTSkip("set IK_VAL_U2NETP") }
        return try NFKMLXU2Net.network(variant: .light, weightsURL: URL(fileURLWithPath: weights))
    }

    func testTheReleasedU2NetPsObjectiveAndGradientsMatchTheReference() throws {
        try requireMLXRuntime()
        try compare(releasedU2NetP(), record(), prefix: "u2netp.")
    }

    // Without float32's rounding the step is the reference's.
    func testU2NetsFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try NFKMLXU2Net.network(variant: .light, weightsURL: nil)
        try NFKMLXWeights.apply(part(record, "u2net.w::").map { ($0, $1) }, to: net, verifyShapes: true)
        try compareInFloat64(net, record, prefix: "u2net.")
    }

    func testTheReleasedU2NetPsFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        try compareInFloat64(releasedU2NetP(), record(), prefix: "u2netp.")
    }

    private func compareInFloat64(_ net: NFKMLXU2NetNet, _ record: [String: MLXArray], prefix: String) throws {
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record[prefix + name], prefix + name) }
        NFKSideMapRecipe.freeze(net, trainable: .everything)
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        try NFKFloat64Step.with(net) {
            let plates = try array("plates").asType(.float64), mattes = try array("mattes").asType(.float64)
            let objective = NFKMLXSideMapObjective()
            let (terms, slopes) = NFKFloat64Step.gradients(of: net, terms: 1) {
                [objective.loss(logits: net.trainingLogits(plates), matte: mattes)]
            }
            let expected = try array("loss").item(Float.self)
            XCTAssertEqual(terms[0].asType(.float32).item(Float.self), expected, accuracy: 1e-6 * expected)
            var worst = 0.0, weakest = ""
            let recorded = part(record, prefix + "g::")
            XCTAssertEqual(Set(slopes.keys), Set(recorded.keys))
            for (key, reference) in recorded where !key.hasSuffix("conv_s1.bias") {
                let distance = NFKFloat64Step.distance(try XCTUnwrap(slopes[key], key), reference)
                XCTAssertLessThan(distance, 1e-3, key)
                if distance > worst {
                    (worst, weakest) = (distance, key)
                }
            }
            print("side map float64 \(prefix)worst gradient distance \(worst) at \(weakest)")
        }
    }

    // One training pass leaves the running statistics torch's leaves, whose variance is the unbiased one.
    func testATrainingPassMovesTheRunningStatisticsAsTheReferenceDoes() throws {
        try requireMLXRuntime()
        let record = try record()
        let net = try NFKMLXU2Net.network(variant: .light, weightsURL: nil)
        try NFKMLXWeights.apply(part(record, "u2net.w::").map { ($0, $1) }, to: net, verifyShapes: true)
        NFKMLXTrainer.enterTrainingMode(net)
        eval(net.trainingLogits(try XCTUnwrap(record["u2net.plates"])))
        let held = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        let statistics = part(record, "u2net.s::")
        XCTAssertGreaterThan(statistics.count, 100)
        for (key, value) in statistics {
            let measured = try XCTUnwrap(held[key], key)
            XCTAssertLessThan(largest(measured - value), 1e-4 * max(largest(value), 1), key)
        }
    }

    // MARK: - Reading pictures

    func testThePicturesReadAsTheReferenceLoadersReadThem() throws {
        try requireMLXRuntime()
        let record = try record()
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record["read." + name], name) }
        let picture = try array("picture"), mask = try array("mask")
        let (height, width) = (picture.dim(0), picture.dim(1))
        let plate = try image(picture.asArray(UInt8.self), width: width, height: height)
        let matte = try image(mask.asArray(UInt8.self).flatMap { [$0, $0, $0] }, width: width, height: height)

        let isnet = try NFKMLXISNet.trainingExample(image: plate, matte: matte, side: 96)
        // A level that falls on either side of a whole number in the two libraries differs by one of 255.
        let difference = abs(isnet.plate - (try array("isnet.plate")))
        XCTAssertLessThan(largest(difference), 1.01 / 255)
        XCTAssertLessThan((difference .> 1e-4).asType(.float32).mean().item(Float.self), 0.01)
        XCTAssertLessThan(largest(isnet.matte - (try array("isnet.matte"))), 1.01 / 255)

        let u2net = try NFKMLXU2Net.trainingExample(image: plate, matte: matte)
        XCTAssertLessThan(largest(u2net.plate - (try array("u2net.plate"))), 2e-4)
        XCTAssertEqual(largest(u2net.matte - (try array("u2net.matte"))), 0)
    }

    func testASeedMirrorsAndCutsThePictureWithItsMatte() throws {
        try requireMLXRuntime()
        let (picture, matte) = try scene()
        let plain = try NFKMLXISNet.trainingExample(image: picture, matte: matte, side: 64)
        var mirrored = 0
        for seed in 0 ..< 12 as Range<UInt64> {
            let drawn = try NFKMLXISNet.trainingExample(image: picture, matte: matte, seed: seed, side: 64)
            if largest(drawn.matte - plain.matte) > 0 {
                mirrored += 1
                XCTAssertEqual(largest(drawn.matte[0..., .stride(by: -1)] - plain.matte), 0)
                XCTAssertEqual(largest(drawn.plate[0..., .stride(by: -1)] - plain.plate), 0)
            }
            // The matte marks the bright rectangle wherever the draw put it.
            let cut = try NFKMLXU2Net.trainingExample(image: picture, matte: matte, seed: seed)
            XCTAssertEqual(cut.plate.shape, [NFKMLXU2Net.trainingSize, NFKMLXU2Net.trainingSize, 3])
            let bright = (cut.plate[0..., 0..., 0 ..< 1] .> 0.5).asType(.float32)
            XCTAssertLessThan(abs(bright - cut.matte).mean().item(Float.self), 0.01)
        }
        XCTAssertTrue((2 ... 10).contains(mirrored), "\(mirrored) of 12")
        XCTAssertThrowsError(try NFKMLXISNet.trainingExample(image: picture, matte: scene(width: 200).matte))
    }

    // MARK: - The recipe

    func testARunOverTheDecoderLeavesTheEncoderAndItsStatisticsAlone() throws {
        try requireMLXRuntime()
        let net = try NFKMLXU2Net.network(variant: .light, weightsURL: nil)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        let example = try trimmed(scene())
        try NFKMLXU2Net.fineTune(net, examples: { _ in [example, example] }, trainable: .decoder, steps: 2)
        for (name, value) in net.parameters().flattened() {
            let encoder = name.hasPrefix("stage") && !(name.split(separator: ".").first?.hasSuffix("d") ?? false)
            let same = arrayEqual(value, try XCTUnwrap(before[name])).item(Bool.self)
            XCTAssertTrue(encoder ? same : true, "\(name) moved")
        }
        XCTAssertFalse(arrayEqual(net.outconv.weight, try XCTUnwrap(before["outconv.weight"])).item(Bool.self))
    }

    /// A scene as U²-Net reads it, cut to a small square.
    private func trimmed(_ scene: (picture: CGImage, matte: CGImage)) throws -> NFKMLXMatteTrainingExample {
        let whole = try NFKMLXU2Net.trainingExample(image: scene.picture, matte: scene.matte)
        let rows = MLXArray(stride(from: Int32(0), to: 320, by: 4).map { $0 })
        return NFKMLXMatteTrainingExample(plate: whole.plate.take(rows, axis: 0).take(rows, axis: 1),
                                          matte: whole.matte.take(rows, axis: 0).take(rows, axis: 1))
    }

    func testARunLowersTheLossAndReloadsThroughTheBackend() throws {
        try requireMLXRuntime()
        let net = try NFKMLXU2Net.network(variant: .light, weightsURL: nil)
        let picture = try scene().picture, example = try trimmed(scene())
        let losses = try NFKMLXU2Net.fineTune(net, examples: { _ in [example, example] }, steps: 25)
        XCTAssertEqual(losses.count, 25)
        XCTAssertLessThan(losses.suffix(3).reduce(0, +), 0.6 * losses.prefix(3).reduce(0, +))
        let file = try scratchFile()
        try NFKMLXWeights.save(net, to: file)
        let reloaded = try NFKMLXU2Net.network(variant: .light, weightsURL: file)
        let plate = example.plate.expandedDimensions(axis: 0)
        XCTAssertEqual(largest(reloaded.saliency(plate) - net.saliency(plate)), 0)
        let backend = try NFKMLXU2Net.backend(variant: .light, weightsURL: file)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: picture]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage))
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = try NFKMLXU2Net.network(variant: .light, weightsURL: nil), good = try trimmed(scene())
        let odd = NFKMLXMatteTrainingExample(plate: good.plate, matte: good.matte[0 ..< 40])
        XCTAssertThrowsError(try NFKMLXU2Net.fineTune(net, examples: { _ in [] }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXU2Net.fineTune(net, examples: { $0 < 1 ? [good] : [odd] }, steps: 4,
                                                      observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("mattes"), "\(error)")
        }
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
        XCTAssertThrowsError(try NFKMLXMatteFineTuneOptions().pictures([], []))
    }

    // MARK: - The release

    // Four updates of the release at half its training size through the Objective-C entry, then the file behind its backend.
    func testTheReleasedISNetTrainsAndReloads() throws {
        try requireMLXRuntime()
        guard let weights = NFKMLXValidationConfig.environment["IK_VAL_ISNET"] else { throw XCTSkip("set IK_VAL_ISNET") }
        let (picture, matte) = try scene(width: 640, height: 480), file = try scratchFile()
        let options = NFKMLXMatteFineTuneOptions()
        options.steps = 4
        options.side = 512
        options.trainable = .decoder
        options.learningRate = 1e-4
        let losses = try NFKMLXISNet.fineTune(weightsURL: URL(fileURLWithPath: weights), images: [picture], mattes: [matte],
                                              options: options, outputURL: file)
        print("isnet release: losses \(losses)")
        XCTAssertLessThan(try XCTUnwrap(losses.last).floatValue, try XCTUnwrap(losses.first).floatValue)
        let backend = try NFKMLXISNet.backend(weightsURL: file)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: picture]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage))
    }
}
