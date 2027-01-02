//
//  NFKMLXMODNetTrainingTests.swift
//  InferKitMLXTests
//
//  MODNet's two training steps: every term and gradient on the reference's own trainer (`run_reference.py modnet_loss`,
//  IK_PARITY_MODNET_LOSS), the trimap and the picture reader, and train, save, reload round trips through the backend.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXMODNetTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_226)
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
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("modnet-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory.appendingPathComponent("tuned.safetensors")
    }

    private func image(width: Int, height: Int, _ color: (Int, Int) -> (UInt8, UInt8, UInt8)) throws -> CGImage {
        var bytes = [UInt8]()
        for y in 0 ..< height {
            for x in 0 ..< width {
                let (red, green, blue) = color(x, y)
                bytes += [red, green, blue, 255]
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    /// A bright ellipse off the picture's middle, and its matte.
    private func portrait(width: Int = 160, height: Int = 128) throws -> (picture: CGImage, matte: CGImage) {
        func inside(_ x: Int, _ y: Int) -> Bool {
            let dx = Float(x - width * 2 / 5) / Float(width / 5), dy = Float(y - height / 2) / Float(height / 3)
            return dx * dx + dy * dy < 1
        }
        return (try image(width: width, height: height) { inside($0, $1) ? (230, 190, 150) : (30, 50, UInt8(60 + $0 % 60)) },
                try image(width: width, height: height) { inside($0, $1) ? (255, 255, 255) : (0, 0, 0) })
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
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_MODNET_LOSS"] else {
            throw XCTSkip("set IK_PARITY_MODNET_LOSS to the record of run_reference.py modnet_loss")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func released() throws -> NFKMLXMODNetNet {
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_MODNET"] else { throw XCTSkip("set IK_VAL_MODNET") }
        return try NFKMLXMODNet.network(weightsURL: URL(fileURLWithPath: path))
    }

    /// The recorded arrays under `prefix`, by this package's names and in its layout.
    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        var result = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix(prefix) {
            let name = NFKMLXMODNet.remapReferenceKey(String(key.dropFirst(prefix.count)), configuration: .base)
            result[name] = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
        }
        return result
    }

    // MARK: - The objectives

    private func compare(_ flat: [String: MLXArray], _ record: [String: MLXArray], prefix: String) throws -> Double {
        let norms = part(record, prefix + "n::")
        XCTAssertEqual(Set(flat.keys), Set(norms.keys), "every weight and bias trains, and no running statistic")
        let overall = norms.values.map { $0.item(Float.self) }.max() ?? 0
        for (key, norm) in norms {
            let value = try XCTUnwrap(flat[key], key), expected = norm.item(Float.self)
            XCTAssertEqual(sqrt(value.square().sum()).item(Float.self), expected, accuracy: 0.01 * expected + 1e-6 * overall, prefix + key)
        }
        var floor = 1.0, distances = [String: Double]()
        for (key, reference) in part(record, prefix + "g::") {
            // A gradient below a millionth of the largest is rounding on both sides, as where a normalization subtracts the
            // bias of the convolution before it.
            guard try XCTUnwrap(norms[key], key).item(Float.self) > 1e-6 * overall else { continue }
            let value = try XCTUnwrap(flat[key], key), agreement = cosine(value, reference)
            distances[key] = NFKFloat64Step.distance(value, reference)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.9999, prefix + key)
        }
        print("modnet float32 \(prefix)" + NFKFloat64Step.farthest(distances, reference: part(record, prefix + "d::")))
        return floor
    }

    private func compareInFloat64(_ slopes: [String: MLXArray], _ record: [String: MLXArray], prefix: String) throws {
        let norms = part(record, prefix + "n::")
        XCTAssertEqual(Set(slopes.keys), Set(norms.keys))
        let overall = norms.values.map { $0.item(Float.self) }.max() ?? 0
        for (key, norm) in norms {
            let own = sqrt(try XCTUnwrap(slopes[key], key).square().sum()).asType(.float32).item(Float.self), expected = norm.item(Float.self)
            XCTAssertEqual(own, expected, accuracy: 1e-3 * expected + 1e-7 * overall, prefix + key)
        }
        var worst = 0.0, weakest = ""
        for (key, reference) in part(record, prefix + "g::") {
            guard try XCTUnwrap(norms[key], key).item(Float.self) > 1e-6 * overall else { continue }
            let distance = NFKFloat64Step.distance(try XCTUnwrap(slopes[key], key), reference)
            XCTAssertLessThan(distance, 1e-3, prefix + key)
            if distance > worst {
                (worst, weakest) = (distance, key)
            }
        }
        print("modnet float64 \(prefix)worst gradient distance \(worst) at \(weakest)")
    }

    // Without float32's rounding the step is the reference's.
    func testTheSupervisedFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try released()
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record[name], name) }
        NFKMLXMODNet.freeze(net, trainable: .everything)
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        try NFKFloat64Step.with(net) {
            let pictures = try array("pictures").asType(.float64), matte = try array("matte").asType(.float64)
            let trimap = try array("trimap").asType(.float64), objective = NFKMLXMODNetObjective()
            let (terms, slopes) = NFKFloat64Step.gradients(of: net, terms: 4) {
                let terms = objective.terms(prediction: net.branches(pictures), image: pictures, trimap: trimap, matte: matte)
                return [terms.semantic + terms.detail + terms.matte, terms.semantic, terms.detail, terms.matte]
            }
            for (index, name) in ["semantic", "detail", "matte"].enumerated() {
                let expected = try array("supervised.\(name)").item(Float.self)
                XCTAssertEqual(terms[index + 1].asType(.float32).item(Float.self), expected, accuracy: 1e-6 * max(expected, 1), name)
            }
            try compareInFloat64(slopes, record, prefix: "supervised.")
        }
    }

    // A picture without a subject has no boundary to hold near the earlier network, and the step stays finite.
    func testAPictureWithoutASubjectAddsNoDrift() throws {
        try requireMLXRuntime()
        let objective = NFKMLXMODNetConsistencyObjective()
        var values = [Float](repeating: 0.02, count: 2 * 64 * 64)
        for y in 16 ..< 48 {
            for x in 16 ..< 48 { values[y * 64 + x] = 0.9 }
        }
        let maps = MLXArray(values, [2, 64, 64, 1])
        func terms(_ maps: MLXArray) -> (semantic: MLXArray, detail: MLXArray) {
            objective.terms(prediction: (NFKMLXMODNetObjective.semanticTarget(maps), maps, maps), earlier: (maps * 0.5, maps * 0.5))
        }
        let slopes = grad { (maps: MLXArray) in
            let both = terms(maps)
            return both.semantic + both.detail
        }(maps)
        XCTAssertTrue(isFinite(slopes).all().item(Bool.self))
        // The first picture alone has a boundary, and the batch averages over both.
        let both = terms(maps).detail.item(Float.self), first = terms(maps[0 ..< 1]).detail.item(Float.self)
        XCTAssertGreaterThan(first, 0)
        XCTAssertEqual(both, first / 2, accuracy: 1e-6)
        XCTAssertEqual(terms(maps[1...]).detail.item(Float.self), 0)
    }

    func testTheAdaptationFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try released(), earlier = try released()
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record[name], name) }
        earlier.update(parameters: earlier.trainableParameters().mapValues { $0 * 0.98 })
        earlier.train(false)
        NFKMLXMODNet.freeze(net, trainable: .everything)
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        try NFKFloat64Step.with(net) {
            let pictures = try array("soc.pictures").asType(.float64)
            let before = NFKFloat64Step.with(earlier) { earlier.branches(pictures) }
            eval(before.detail, before.matte)
            let objective = NFKMLXMODNetConsistencyObjective()
            let (terms, slopes) = NFKFloat64Step.gradients(of: net, terms: 3) {
                net.holdNormalizationStatistics()
                let terms = objective.terms(prediction: net.branches(pictures), earlier: (before.detail, before.matte))
                return [terms.semantic + terms.detail, terms.semantic, terms.detail]
            }
            for (index, name) in ["semantic", "detail"].enumerated() {
                let expected = try array("soc.\(name)").item(Float.self)
                XCTAssertEqual(terms[index + 1].asType(.float32).item(Float.self), expected, accuracy: 1e-6 * max(expected, 1), name)
            }
            try compareInFloat64(slopes, record, prefix: "soc.")
        }
    }

    func testTheSupervisedStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try released()
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record[name], name) }
        let pictures = try array("pictures"), trimap = try array("trimap"), matte = try array("matte")
        NFKMLXMODNet.freeze(net, trainable: .everything)
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        let objective = NFKMLXMODNetObjective()
        let (terms, gradients) = valueAndGrad(model: net) { net, arrays in
            let terms = objective.terms(prediction: net.branches(arrays[0]), image: arrays[0], trimap: arrays[1], matte: arrays[2])
            return [terms.semantic + terms.detail + terms.matte, terms.semantic, terms.detail, terms.matte]
        }(net, [pictures, trimap, matte])
        for (index, name) in ["semantic", "detail", "matte"].enumerated() {
            let expected = try array("supervised.\(name)").item(Float.self)
            XCTAssertEqual(terms[index + 1].item(Float.self), expected, accuracy: 1e-4 * max(expected, 1), name)
        }
        let floor = try compare(Dictionary(uniqueKeysWithValues: gradients.flattened()), record, prefix: "supervised.")
        print("modnet supervised: \(terms[0].item(Float.self)), gradient cosine \(floor)")

        let held = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, value) in part(record, "supervised.s::") {
            XCTAssertLessThan(largest(try XCTUnwrap(held[key], key) - value), 1e-4 * max(largest(value), 1), key)
        }
    }

    func testTheAdaptationStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try released(), earlier = try released()
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record[name], name) }
        let pictures = try array("soc.pictures")
        // The record's earlier network is the release with every trained weight scaled, its running statistics as released.
        earlier.update(parameters: earlier.trainableParameters().mapValues { $0 * 0.98 })
        earlier.train(false)
        let before = earlier.branches(pictures)
        let statistics = Dictionary(uniqueKeysWithValues: net.parameters().flattened()
            .filter { $0.0.contains("running") }.map { ($0.0, $0.1 * 1) })
        eval(before.detail, before.matte, Array(statistics.values))
        NFKMLXMODNet.freeze(net, trainable: .everything)
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        let objective = NFKMLXMODNetConsistencyObjective()
        let (terms, gradients) = valueAndGrad(model: net) { net, arrays in
            net.holdNormalizationStatistics()
            let terms = objective.terms(prediction: net.branches(arrays[0]), earlier: (arrays[1], arrays[2]))
            return [terms.semantic + terms.detail, terms.semantic, terms.detail]
        }(net, [pictures, before.detail, before.matte])
        for (index, name) in ["semantic", "detail"].enumerated() {
            let expected = try array("soc.\(name)").item(Float.self)
            XCTAssertEqual(terms[index + 1].item(Float.self), expected, accuracy: 1e-4 * max(expected, 1), name)
        }
        let floor = try compare(Dictionary(uniqueKeysWithValues: gradients.flattened()), record, prefix: "soc.")
        print("modnet adaptation: \(terms[0].item(Float.self)), gradient cosine \(floor)")
        for (key, value) in net.parameters().flattened() where key.contains("running") {
            XCTAssertTrue(arrayEqual(value, try XCTUnwrap(statistics[key])).item(Bool.self), "\(key) moved")
        }
    }

    func testTheBlurAndTheSquaresMatchTheReference() throws {
        try requireMLXRuntime()
        // An impulse in the middle reads the kernel back.
        var impulse = [Float](repeating: 0, count: 49)
        impulse[24] = 1
        let read = NFKMLXMODNetObjective.blurred(MLXArray(impulse, [1, 7, 7, 1]))
        XCTAssertEqual(read.sum().item(Float.self), 1, accuracy: 1e-6)
        let record = try record()
        XCTAssertLessThan(largest(read[0, 2 ..< 5, 2 ..< 5, 0] - (try XCTUnwrap(record["kernel"]))), 1e-6)

        let field = try XCTUnwrap(record["squares.field"]).expandedDimensions(axes: [0, 3])
        for side in [4, 7, 25] {
            XCTAssertEqual(largest(NFKMLXMODNet.dilated(field, side: side)[0, 0..., 0..., 0]
                                   - (try XCTUnwrap(record["squares.dilated.\(side)"]))), 0, "\(side)")
            // The record holds what eroding the background leaves.
            XCTAssertEqual(largest(1 - NFKMLXMODNet.eroded(1 - field, side: side)[0, 0..., 0..., 0]
                                   - (try XCTUnwrap(record["squares.eroded.\(side)"]))), 0, "\(side)")
        }
    }

    // MARK: - Reading pictures

    func testATrimapMarksABandAroundTheMattesEdge() throws {
        try requireMLXRuntime()
        var values = [Float](repeating: 0, count: 64 * 64)
        for y in 0 ..< 64 {
            for x in 32 ..< 64 { values[y * 64 + x] = x < 34 ? 0.5 : 1 }
        }
        let trimap = NFKMLXMODNet.trimap(of: MLXArray(values, [64, 64, 1]), band: 5)[10, 0..., 0].asArray(Float.self)
        XCTAssertEqual(Array(trimap[0 ..< 30]), [Float](repeating: 0, count: 30))
        XCTAssertEqual(Array(trimap[30 ..< 36]), [Float](repeating: 0.5, count: 6))
        XCTAssertEqual(Array(trimap[36...]), [Float](repeating: 1, count: 28))
    }

    func testAPortraitIsCutWithItsMatte() throws {
        try requireMLXRuntime()
        let (picture, matte) = try portrait(width: 320, height: 200)
        var cuts = Set<[Float]>()
        for seed in [nil, 1, 2, 3, 4, 5] as [UInt64?] {
            let example = try NFKMLXMODNet.trainingExample(image: picture, matte: matte, seed: seed, side: 96)
            XCTAssertEqual(example.image.shape, [96, 96, 3])
            XCTAssertEqual(example.trimap.shape, [96, 96, 1])
            // The matte marks the bright subject wherever the draw put it.
            let bright = (example.image[0..., 0..., 0 ..< 1] .> 0.5).asType(.float32)
            XCTAssertLessThan(abs(bright - example.matte).mean().item(Float.self), 0.03)
            cuts.insert(example.matte.sum(axis: 0).reshaped([-1]).asArray(Float.self))
        }
        XCTAssertGreaterThan(cuts.count, 3)
        XCTAssertThrowsError(try NFKMLXMODNet.trainingExample(image: picture, matte: portrait().matte))
    }

    // MARK: - The recipes

    func testARunLowersTheLossAndReloads() throws {
        try requireMLXRuntime()
        let net = try NFKMLXMODNet.network(weightsURL: nil, configuration: .tiny), (picture, matte) = try portrait()
        let example = try NFKMLXMODNet.trainingExample(image: picture, matte: matte, side: 64)
        let losses = try NFKMLXMODNet.fineTune(net, examples: { _ in [example, example] }, steps: 40)
        XCTAssertEqual(losses.count, 40)
        XCTAssertLessThan(losses.suffix(3).reduce(0, +), 0.7 * losses.prefix(3).reduce(0, +))
        let file = try scratchFile()
        try NFKMLXWeights.save(net, to: file)
        let reloaded = try NFKMLXMODNet.network(weightsURL: file, configuration: .tiny)
        let plate = example.image.expandedDimensions(axis: 0)
        XCTAssertEqual(largest(reloaded.matte(batched: plate) - net.matte(batched: plate)), 0)
    }

    func testADecoderRunLeavesTheEncoderAlone() throws {
        try requireMLXRuntime()
        let net = try NFKMLXMODNet.network(weightsURL: nil, configuration: .tiny), (picture, matte) = try portrait()
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        let example = try NFKMLXMODNet.trainingExample(image: picture, matte: matte, side: 64)
        try NFKMLXMODNet.fineTune(net, examples: { _ in [example] }, trainable: .decoder, steps: 2)
        for (name, value) in net.parameters().flattened() where name.hasPrefix("backbone.") {
            XCTAssertTrue(arrayEqual(value, try XCTUnwrap(before[name])).item(Bool.self), "\(name) moved")
        }
        XCTAssertFalse(arrayEqual(net.convF[1].conv.weight, try XCTUnwrap(before["conv_f.1.conv.weight"])).item(Bool.self))
    }

    // An adaptation moves the weights and no running statistic, and each pass starts from its own copy of the network.
    func testAnAdaptationHoldsTheRunningStatistics() throws {
        try requireMLXRuntime()
        let net = try NFKMLXMODNet.network(weightsURL: nil, configuration: .tiny), (picture, matte) = try portrait()
        // An untrained matte sits near a half everywhere, which leaves no boundary; a short run draws one.
        let example = try NFKMLXMODNet.trainingExample(image: picture, matte: matte, side: 64)
        try NFKMLXMODNet.fineTune(net, examples: { _ in [example, example] }, steps: 40)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        let plate = try NFKMLXMODNet.adaptationImage(picture, side: 64).expandedDimensions(axis: 0)
        let losses = try NFKMLXMODNet.adapt(net, images: { _ in plate }, stepsPerPass: 2, steps: 5)
        XCTAssertEqual(losses.count, 5)
        XCTAssertTrue(losses.allSatisfy(\.isFinite), "\(losses)")
        var moved = 0
        for (name, value) in net.parameters().flattened() {
            let same = arrayEqual(value, try XCTUnwrap(before[name])).item(Bool.self)
            XCTAssertTrue(same || !name.contains("running"), "\(name) moved")
            moved += same ? 0 : 1
        }
        XCTAssertGreaterThan(moved, 10)
    }

    /// On the CPU, whose steps repeat exactly. The stop falls within the one pass, whose copy the checkpoint holds.
    func testAResumedAdaptationKeepsItsPassesCopy() throws {
        try requireMLXRuntime()
        let net = try NFKMLXMODNet.network(weightsURL: nil, configuration: .tiny), (picture, matte) = try portrait()
        let example = try NFKMLXMODNet.trainingExample(image: picture, matte: matte, side: 64)
        try NFKMLXMODNet.fineTune(net, examples: { _ in [example, example] }, steps: 40)
        let plate = try NFKMLXMODNet.adaptationImage(picture, side: 64).expandedDimensions(axis: 0), start = try scratchFile()
        eval(plate)
        try NFKMLXWeights.save(net, to: start)
        try Device.withDefaultDevice(.cpu) {
            try assertAResumedRunContinuesTheDraws("modnet", uncarried: .strays, network: {
                try seededNetwork { try NFKMLXMODNet.network(weightsURL: start, configuration: .tiny) }
            }) { net, checkpoint, observer in
                try NFKMLXMODNet.adapt(net, images: { _ in plate }, stepsPerPass: 4, steps: 4, checkpoint: checkpoint,
                                       observer: observer)
            }
        }
    }

    /// A file written before checkpoints held the pass's copy: the resumed run stays near the checkpoint's own weights.
    func testAnAdaptationResumedWithoutItsCopyIsHeldToItsCheckpoint() throws {
        try requireMLXRuntime()
        let net = try NFKMLXMODNet.network(weightsURL: nil, configuration: .tiny), (picture, matte) = try portrait()
        let example = try NFKMLXMODNet.trainingExample(image: picture, matte: matte, side: 64)
        try NFKMLXMODNet.fineTune(net, examples: { _ in [example, example] }, steps: 40)
        let plate = try NFKMLXMODNet.adaptationImage(picture, side: 64).expandedDimensions(axis: 0)
        let file = try scratchFile(), state = try scratchFile(), older = try scratchFile()
        try NFKMLXMODNet.adapt(net, images: { _ in plate }, stepsPerPass: 8, steps: 3,
                               checkpoint: NFKMLXTrainingCheckpoint(url: file, everySteps: 1, optimizerStateURL: state))
        var (arrays, metadata) = try loadArraysAndMetadata(url: state)
        XCTAssertFalse(NFKMLXCarriedState.remove(from: &arrays).isEmpty)
        try MLX.save(arrays: arrays, metadata: metadata, url: older)
        let saved = try NFKMLXMODNet.network(weightsURL: file, configuration: .tiny)
        let first = try NFKMLXMODNet.adapt(saved, images: { _ in plate }, stepsPerPass: 8, steps: 1)[0]
        let resumed = try NFKMLXMODNet.network(weightsURL: nil, configuration: .tiny)
        let losses = try NFKMLXMODNet.adapt(
            resumed, images: { _ in plate }, stepsPerPass: 8, steps: 5,
            checkpoint: NFKMLXTrainingCheckpoint(url: file, everySteps: 1, optimizerStateURL: older, resumes: true))
        XCTAssertEqual(losses.count, 2)
        XCTAssertEqual(losses[0], first, accuracy: 1e-5 * max(first, 1))
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = try NFKMLXMODNet.network(weightsURL: nil, configuration: .tiny), (picture, matte) = try portrait()
        let good = try NFKMLXMODNet.trainingExample(image: picture, matte: matte, side: 64)
        let odd = NFKMLXMODNetTrainingExample(image: good.image[0 ..< 50], matte: good.matte[0 ..< 50])
        XCTAssertThrowsError(try NFKMLXMODNet.fineTune(net, examples: { _ in [] }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXMODNet.fineTune(net, examples: { $0 < 1 ? [good] : [odd] }, steps: 4,
                                                       observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("multiple of 32"), "\(error)")
        }
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
        XCTAssertThrowsError(try NFKMLXMODNet.adapt(net, images: { _ in good.image }, stepsPerPass: 1, steps: 1))
    }

    // MARK: - The release

    // Both Objective-C entries over the released weights, each file behind its backend.
    func testTheReleaseTrainsAdaptsAndReloads() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_MODNET"] else { throw XCTSkip("set IK_VAL_MODNET") }
        let (picture, matte) = try portrait(width: 640, height: 512), tuned = try scratchFile(), adapted = try scratchFile()
        let options = NFKMLXMatteFineTuneOptions()
        options.steps = 24
        options.side = 256
        options.trainable = .decoder
        // Each step scores its own cut of the portrait, so the steps' losses do not compare. This cut is the same before and
        // after the run.
        let cut = try NFKMLXMODNet.trainingExample(image: picture, matte: matte, side: 256)
        func loss(_ file: URL) throws -> Float {
            let net = try NFKMLXMODNet.network(weightsURL: file), plate = cut.image.expandedDimensions(axis: 0)
            let terms = NFKMLXMODNetObjective().terms(prediction: net.branches(plate), image: plate,
                                                      trimap: cut.trimap.expandedDimensions(axis: 0),
                                                      matte: cut.matte.expandedDimensions(axis: 0))
            return (terms.semantic + terms.detail + terms.matte).item(Float.self)
        }
        let before = try loss(URL(fileURLWithPath: path))
        let losses = try NFKMLXMODNet.fineTune(weightsURL: URL(fileURLWithPath: path), images: [picture], mattes: [matte],
                                               options: options, outputURL: tuned)
        let after = try loss(tuned)
        print("modnet release: \(before) before and \(after) after, losses \(losses)")
        XCTAssertLessThan(after, 0.9 * before)
        options.steps = 3
        let drift = try NFKMLXMODNet.adapt(weightsURL: tuned, images: [picture], options: options, outputURL: adapted)
        XCTAssertTrue(drift.allSatisfy { $0.floatValue.isFinite }, "\(drift)")
        for file in [tuned, adapted] {
            let result = try NFKMLXMODNet.backend(weightsURL: file).runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: picture]))
            XCTAssertNotNil(result.output(forKey: NFKOutputImage))
        }
    }
}
