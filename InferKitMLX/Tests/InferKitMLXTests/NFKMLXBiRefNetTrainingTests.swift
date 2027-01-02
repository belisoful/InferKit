//
//  NFKMLXBiRefNetTrainingTests.swift
//  InferKitMLXTests
//
//  BiRefNet's fine-tune: the loss, the gradients, and the running statistics on the reference's own training code
//  (`run_reference.py birefnet_loss`, IK_PARITY_BIREFNET_LOSS), its data set's arrays, and train, save, reload round trips
//  through the backend.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXBiRefNetTrainingTests: XCTestCase {

    private var directories = [URL]()
    private let tiny = NFKMLXBiRefNetConfiguration(embedDimensions: 24, depths: [1, 1, 2, 1], heads: [1, 2, 4, 8], windowSize: 4)

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_222)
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
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("birefnet-\(UUID().uuidString)")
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

    /// A bright rectangle on a dark ground, and the matte of the rectangle or of the ground.
    private func scene(width: Int = 400, height: Int = 300, takesGround: Bool = false) throws -> (picture: CGImage, matte: CGImage) {
        var picture = [UInt8](), matte = [UInt8]()
        for y in 0 ..< height {
            for x in 0 ..< width {
                let inside = (width / 5 ..< width / 2).contains(x) && (height / 6 ..< height / 2).contains(y)
                picture += inside ? [230, 200, 60] : [20, 40, UInt8(60 + 100 * x / width)]
                matte += inside != takesGround ? [255, 255, 255] : [0, 0, 0]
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
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_BIREFNET_LOSS"] else {
            throw XCTSkip("set IK_PARITY_BIREFNET_LOSS to the record of run_reference.py birefnet_loss")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    /// The recorded arrays under `prefix`, by this package's names and in its layout.
    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            guard key.hasPrefix(prefix) else { return nil }
            let name = String(key.dropFirst(prefix.count))
            return (name.hasPrefix("decoder.") ? name : "encoder." + name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        })
    }

    /// The reference's own network, with nothing drawn in a training pass.
    private func referenceNetwork(_ record: [String: MLXArray]) throws -> NFKMLXBiRefNetModel {
        let net = NFKMLXBiRefNetModel(configuration: tiny)
        try NFKMLXWeights.apply(part(record, "w::").map { ($0, $1) }, to: net, verifyShapes: true)
        net.prepare(training: .everything)
        net.encoder.backbone.setStochasticDepth(0)
        net.setDropout(0)
        return net
    }

    private func step(_ net: NFKMLXBiRefNetModel, _ plates: MLXArray, _ mattes: MLXArray,
                      task: NFKMLXBiRefNetTask) -> (loss: Float, gradients: [String: MLXArray]) {
        let objective = NFKMLXBiRefNetObjective(task: task)
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        let (losses, gradients) = valueAndGrad(model: net) { net, arrays in
            let scored = net.trainingMaps(arrays[0])
            return [objective.loss(maps: scored.maps, edgeMaps: scored.edgeMaps, plates: arrays[0], matte: arrays[1])]
        }(net, [plates, mattes])
        let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
        eval([losses[0]] + Array(flat.values))
        return (losses[0].item(Float.self), flat)
    }

    // MARK: - The objective

    /// A normalization subtracts the batch's mean, so the bias of the convolution before it has no gradient: both sides
    /// hold rounding there, far under the largest gradient.
    private func isCanceled(_ key: String) -> Bool {
        key.hasSuffix("conv_in.bias") || (key.hasSuffix("conv_out.bias") && !key.contains("ipt_blk"))
            || (key.contains("gdt_convs_") && key.hasSuffix(".0.bias") && !key.contains("attn") && !key.contains("pred"))
    }

    private func compare(_ net: NFKMLXBiRefNetModel, _ record: [String: MLXArray], task: NFKMLXBiRefNetTask,
                         named name: String) throws {
        let plates = try XCTUnwrap(record["plates"]), mattes = try XCTUnwrap(record["mattes"])
        let (loss, gradients) = step(net, plates, mattes, task: task)
        let expected = try XCTUnwrap(record[name + ".loss"]).item(Float.self)
        XCTAssertEqual(loss, expected, accuracy: 1e-4 * expected, name)
        let norms = part(record, name + ".n::")
        XCTAssertEqual(Set(gradients.keys), Set(norms.keys), "every weight and bias trains, and no running statistic")
        var worst: Float = 0
        let widest = gradients.values.map { largest($0) }.max() ?? 0
        for (key, norm) in norms {
            let value = sqrt(try XCTUnwrap(gradients[key], key).square().sum()).item(Float.self), wanted = norm.item(Float.self)
            guard !isCanceled(key) else {
                let entry = largest(try XCTUnwrap(gradients[key], key))
                XCTAssertLessThan(wanted, 1e-5 * widest, key)
                XCTAssertLessThan(entry, 1e-5 * widest, key)
                print("birefnet idle \(name) \(key) \(entry) against \(wanted), largest gradient \(widest)")
                continue
            }
            worst = max(worst, abs(value - wanted) / max(wanted, 1e-7))
            XCTAssertEqual(value, wanted, accuracy: 0.01 * wanted + 1e-7, name + " " + key)
        }
        var floor = 1.0, distances = [String: Double]()
        for (key, reference) in part(record, name + ".g::") where !isCanceled(key) {
            let value = try XCTUnwrap(gradients[key], key), agreement = cosine(value, reference)
            distances[key] = NFKFloat64Step.distance(value, reference)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.9999, name + " " + key)
        }
        print("birefnet loss \(name) \(loss) against \(expected), gradient cosine \(floor), norm within \(worst); farthest "
              + NFKFloat64Step.farthest(distances, reference: part(record, name + ".d::")))
    }

    /// The step in float64, which leaves the arithmetic itself to compare.
    private func compareInFloat64(task: NFKMLXBiRefNetTask, named name: String) throws {
        let record = try record(), net = try referenceNetwork(record), objective = NFKMLXBiRefNetObjective(task: task)
        net.recomputesBlocksInBackward = false
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        try NFKFloat64Step.with(net) {
            let plates = try XCTUnwrap(record["plates"]).asType(.float64), mattes = try XCTUnwrap(record["mattes"]).asType(.float64)
            let (terms, slopes) = NFKFloat64Step.gradients(of: net, terms: 1) {
                let scored = net.trainingMaps(plates)
                return [objective.loss(maps: scored.maps, edgeMaps: scored.edgeMaps, plates: plates, matte: mattes)]
            }
            let loss = terms[0].item(Float.self), expected = try XCTUnwrap(record[name + ".loss"]).item(Float.self)
            XCTAssertEqual(terms[0].dtype, .float64)
            XCTAssertEqual(loss, expected, accuracy: 1e-6 * expected, name)
            let norms = part(record, name + ".n::"), recorded = part(record, name + ".g::")
            XCTAssertEqual(Set(slopes.keys), Set(norms.keys))
            let overall = norms.values.map { $0.item(Float.self) }.max() ?? 0
            var worst = 0.0, weakest = ""
            for (key, norm) in norms {
                let slope = try XCTUnwrap(slopes[key], key), wanted = norm.item(Float.self)
                let own = sqrt(slope.square().sum()).item(Float.self)
                guard !isCanceled(key) else {
                    XCTAssertLessThan(max(own, wanted), 1e-9 * overall, name + " " + key)
                    continue
                }
                XCTAssertEqual(own, wanted, accuracy: 1e-3 * wanted, name + " " + key)
                guard let reference = recorded[key] else { continue }
                let distance = NFKFloat64Step.distance(slope, reference)
                XCTAssertLessThan(distance, 1e-3, name + " " + key)
                if distance > worst {
                    (worst, weakest) = (distance, key)
                }
            }
            print("birefnet float64 \(name) \(loss) against \(expected), worst gradient distance \(worst) at \(weakest)")
        }
    }

    func testTheGeneralFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        try compareInFloat64(task: .general, named: "general")
    }

    func testTheDichotomousFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        try compareInFloat64(task: .dichotomous, named: "dichotomous")
    }

    // MLX's own `exp`, `sigmoid`, and `erf` round a float64 input to float32.
    func testTheFloat64LayersComputeInFloat64() throws {
        try requireMLXRuntime()
        // Nine values reach both the vector path and the scalar one.
        let values = [-7.5, -3.1, -0.4, 0.0, 1e-3, 0.9, 1.7, 2.9, 5.3]
        func normal(_ x: Double) -> Double { 0.5 * (1 + Foundation.erf(x * 0.5.squareRoot())) }
        func density(_ x: Double) -> Double { Foundation.exp(-x * x / 2) / (2 * Double.pi).squareRoot() }
        Device.withDefaultDevice(.cpu) {
            let x = stacked(values.map { MLXArray(float64: $0) })
            func held(_ result: MLXArray, _ name: String, _ expected: (Double) -> Double) {
                XCTAssertEqual(result.dtype, .float64, name)
                for (value, own) in zip(values, result.asArray(Double.self)) {
                    let wanted = expected(value)
                    XCTAssertEqual(own, wanted, accuracy: 1e-14 * max(abs(wanted), 1), "\(name) \(value)")
                }
            }
            held(NFKFloat64Layers.exponential(x), "exp") { Foundation.exp($0) }
            held(NFKFloat64Layers.sigmoid(x), "sigmoid") { 1 / (1 + Foundation.exp(-$0)) }
            held(NFKFloat64Layers.gelu(x), "gelu") { $0 * normal($0) }
            // mlx copies an evaluated primal on the GPU, which has no float64, and the checks above evaluated `x`.
            let slope = vjp({ [NFKFloat64Layers.gelu($0[0]).sum()] }, primals: [x * 1],
                            cotangents: [MLXArray(1.0, dtype: .float64)]).1[0]
            held(slope, "gelu's slope") { normal($0) + $0 * density($0) }
            let total = values.reduce(0) { $0 + Foundation.exp($1) }
            held(NFKFloat64Layers.softmax(x), "softmax") { Foundation.exp($0) / total }
        }
    }

    func testTheGeneralStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try referenceNetwork(record)
        try compare(net, record, task: .general, named: "general")
        // The pass folded the batch's statistics as torch does, whose variance is the unbiased one.
        let held = Dictionary(uniqueKeysWithValues: net.parameters().flattened()), statistics = part(record, "s::")
        XCTAssertGreaterThan(statistics.count, 80)
        for (key, value) in statistics {
            let measured = try XCTUnwrap(held[key], key)
            XCTAssertLessThan(largest(measured - value), 1e-4 * max(largest(value), 1), key)
        }
    }

    func testTheDichotomousStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        try compare(try referenceNetwork(record), record, task: .dichotomous, named: "dichotomous")
    }

    func testTheTasksWeighAndRateAsTheReferencesConfiguration() throws {
        try requireMLXRuntime()
        let record = try record()
        for (task, name) in [(.general, "general"), (.dichotomous, "dichotomous"), (.matting, "matting")]
            as [(NFKMLXBiRefNetTask, String)] {
            let row = try XCTUnwrap(record["tasks." + name]).asArray(Float.self), objective = NFKMLXBiRefNetObjective(task: task)
            let weights = [objective.crossEntropy, objective.overlap, objective.absoluteDifference, objective.similarity]
            XCTAssertEqual(weights, Array(row[0 ..< 4]), name)
            XCTAssertEqual(NFKMLXBiRefNet.referenceLearningRate(task: task, batchSize: 8), row[4], accuracy: 1e-9, name)
        }
    }

    func testTheClosingPassesFollowTheTrainer() {
        let passes = (0 ..< 12).map { NFKMLXBiRefNet.closingPass(of: $0, steps: 12, closingPasses: 2, stepsPerPass: 3) }
        XCTAssertEqual(passes, [0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
        XCTAssertEqual(NFKMLXBiRefNet.closingPass(of: 5, steps: 6, closingPasses: 0, stepsPerPass: 3), 0)
        let general = NFKMLXBiRefNetObjective(task: .general, closingPass: 2)
        XCTAssertEqual(general.crossEntropy, 0)
        XCTAssertEqual(general.overlap, 0.125)
        XCTAssertEqual(general.absoluteDifference, 81, accuracy: 1e-4)
        XCTAssertEqual(general.similarity, 10)
        let matting = NFKMLXBiRefNetObjective(task: .matting, closingPass: 1)
        XCTAssertEqual(matting.crossEntropy, 30)
        XCTAssertEqual(matting.absoluteDifference, 100)
        XCTAssertEqual(matting.similarity, 9, accuracy: 1e-5)
    }

    func testTheEdgeLabelIsTheReferencesLaplacian() throws {
        try requireMLXRuntime()
        let record = try record(), expected = try XCTUnwrap(record["edges"])
        let drawn = NFKMLXBiRefNetObjective.laplacian(try XCTUnwrap(record["plates"]))
        XCTAssertEqual(drawn.shape, expected.shape)
        XCTAssertLessThan(largest(drawn - expected), 1e-5)
    }

    // MARK: - The network

    func testRecomputingChangesNoGradient() throws {
        try requireMLXRuntime()
        let net = NFKMLXBiRefNetModel(configuration: tiny)
        net.prepare(training: .everything)
        net.encoder.backbone.setStochasticDepth(0)
        net.setDropout(0)
        XCTAssertTrue(net.recomputesBlocksInBackward)
        let plates = MLXRandom.normal([2, 64, 64, 3]), mattes = MLXRandom.uniform(low: 0, high: 1, [2, 64, 64, 1])
        eval(plates, mattes)
        let recomputed = step(net, plates, mattes, task: .general)
        net.recomputesBlocksInBackward = false
        let held = step(net, plates, mattes, task: .general)
        XCTAssertEqual(recomputed.loss, held.loss, accuracy: 1e-4 * held.loss)
        XCTAssertEqual(Set(recomputed.gradients.keys), Set(held.gradients.keys))
        for (key, value) in held.gradients where !isCanceled(key) {
            let scale = max(largest(value), 1e-6)
            XCTAssertLessThan(largest(try XCTUnwrap(recomputed.gradients[key], key) - value), 5e-3 * scale, key)
        }
    }

    // A batch reads each picture as a pass of its own does.
    func testABatchReadsEachPictureByItself() throws {
        try requireMLXRuntime()
        let net = NFKMLXBiRefNetModel(configuration: tiny)
        let plates = MLXRandom.normal([3, 64, 96, 3])
        let whole = net.logit(plates)
        XCTAssertEqual(whole.shape, [3, 64, 96, 1])
        for index in 0 ..< 3 {
            let alone = net.logit(plates[index ..< index + 1])
            XCTAssertLessThan(largest(whole[index ..< index + 1] - alone), 1e-4 * max(largest(alone), 1))
        }
    }

    // The two draws a training pass makes: residuals left out of the backbone, and values dropped from the decoder.
    func testATrainingPassDrawsAndAnInferencePassDoesNot() throws {
        try requireMLXRuntime()
        let net = NFKMLXBiRefNetModel(configuration: tiny), plates = MLXRandom.normal([1, 64, 64, 3])
        net.prepare(training: .everything)
        XCTAssertEqual(net.encoder.backbone.layers.flatMap(\.blocks).map(\.dropPath), [0, 0.05, 0.1, 0.15, 0.2])
        let first = net.logit(plates)
        XCTAssertEqual(largest(first - net.logit(plates)), 0)
        net.train(true)
        defer { net.train(false) }
        let drawn = net.encoder.backbone(plates)[3]
        let redrawn = (0 ..< 24).map { _ in largest(net.encoder.backbone(plates)[3] - drawn) }
        XCTAssertGreaterThan(redrawn.max() ?? 0, 0)
        net.prepare(training: .decoder)
        XCTAssertEqual(largest(net.encoder.backbone(plates)[3] - net.encoder.backbone(plates)[3]), 0)
        let input = MLXRandom.normal([1, 8, 8, 64]), block = net.decoder.decoderBlock1.decAtt
        XCTAssertGreaterThan(largest(block(input) - block(input)), 0)
    }

    func testTheGeometryReadsFromTheFile() throws {
        try requireMLXRuntime()
        let file = try scratchFile()
        try NFKMLXWeights.save(NFKMLXBiRefNetModel(configuration: tiny), to: file)
        XCTAssertEqual(try NFKMLXBiRefNet.network(weightsURL: file).configuration, tiny)
        XCTAssertThrowsError(try NFKMLXBiRefNetConfiguration(checkpoint: [:]))
        XCTAssertEqual(NFKMLXBiRefNetConfiguration.swinLarge.channels, [3072, 1536, 768, 384])
    }

    // MARK: - Reading pictures

    func testThePicturesReadAsTheReferencesDataSetReadsThem() throws {
        try requireMLXRuntime()
        let record = try record()
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record["read." + name], name) }
        let picture = try array("picture"), mask = try array("mask")
        let (height, width) = (picture.dim(0), picture.dim(1))
        let plate = try image(picture.asArray(UInt8.self), width: width, height: height)
        let matte = try image(mask.asArray(UInt8.self).flatMap { [$0, $0, $0] }, width: width, height: height)
        let example = try NFKMLXBiRefNet.trainingExample(image: plate, matte: matte, side: 96)
        XCTAssertLessThan(largest(example.plate - (try array("plate"))), 1e-6)
        // The reference's trainer reads the mask with one channel, `read.matte`. On arm64 those values differ from this
        // reader's by the distance printed below. The bound holds the reader to the same function's three-channel read,
        // where OpenCV's own arithmetic runs.
        XCTAssertLessThan(largest(example.matte - (try array("matte.rgb"))), 1e-6)
        print("birefnet matte: \(largest(example.matte - (try array("matte"))) * 255) levels from the one-channel read")
        let corner = try array("corner"), blank = [UInt8](repeating: 0, count: corner.size)
        let small = try image(corner.asArray(UInt8.self), width: corner.dim(1), height: corner.dim(0))
        let empty = try image(blank, width: corner.dim(1), height: corner.dim(0))
        let grown = try NFKMLXBiRefNet.trainingExample(image: small, matte: empty, side: 96)
        // An arm64 OpenCV enlarges a picture through a vendor's library too, whose values `grown` holds.
        XCTAssertLessThan(largest(grown.plate - (try array("grown.own"))), 1e-6)
        let spread = MLXArray([Float(0.229), 0.224, 0.225])
        print("birefnet enlarged: \(largest((grown.plate - (try array("grown"))) * spread) * 255) levels from the vendor's")
    }

    // Half of the mattes are mirrored and a fifth turned. Every plate changes its colors, and one draw repeats.
    func testASeedVariesThePictureWithItsMatte() throws {
        try requireMLXRuntime()
        let (picture, matte) = try scene()
        func read(_ seed: UInt64?) throws -> NFKMLXMatteTrainingExample {
            try NFKMLXBiRefNet.trainingExample(image: picture, matte: matte, seed: seed, side: 64)
        }
        let plain = try read(nil), mirrored = NFKSideMapRecipe.flipped(plain, axis: 1)
        XCTAssertGreaterThan(largest(plain.matte - mirrored.matte), 0.5)
        var kinds = [0, 0, 0]
        for seed in 0 ..< 40 as Range<UInt64> {
            let example = try read(seed)
            XCTAssertGreaterThan(largest(example.plate - plain.plate), 0)
            kinds[largest(example.matte - plain.matte) == 0 ? 0 : largest(example.matte - mirrored.matte) == 0 ? 1 : 2] += 1
        }
        XCTAssertTrue((6 ... 28).contains(kinds[0]) && (6 ... 28).contains(kinds[1]) && (1 ... 18).contains(kinds[2]), "\(kinds)")
        XCTAssertEqual(largest(try read(3).plate - read(3).plate), 0)
    }

    // MARK: - The recipe

    func testASeededRunRepeatsItsDraws() throws {
        try requireMLXRuntime()
        let net = NFKMLXBiRefNetModel(configuration: tiny), (picture, matte) = try scene()
        let start = net.parameters().mapValues { $0 * 1 }
        eval(start)
        let example = try NFKMLXBiRefNet.trainingExample(image: picture, matte: matte, side: 64)
        func loss(_ seed: UInt64) throws -> Float {
            net.update(parameters: start)
            return try NFKMLXBiRefNet.fineTune(net, examples: { _ in [example, example] }, trainable: .everything, steps: 1,
                                               seed: seed)[0]
        }
        let first = try loss(5)
        XCTAssertEqual(try loss(5), first, accuracy: abs(first) * 1e-5)
        XCTAssertGreaterThan(abs(try loss(6) - first), abs(first) * 1e-3)
    }

    func testARunOverTheDecoderLeavesTheBackboneAlone() throws {
        try requireMLXRuntime()
        let net = NFKMLXBiRefNetModel(configuration: tiny), (picture, matte) = try scene()
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        let example = try NFKMLXBiRefNet.trainingExample(image: picture, matte: matte, side: 64)
        try NFKMLXBiRefNet.fineTune(net, examples: { _ in [example, example] }, steps: 2)
        var moved = Set<String>()
        for (name, value) in net.parameters().flattened() {
            if !arrayEqual(value, try XCTUnwrap(before[name])).item(Bool.self) {
                moved.insert(name)
            }
        }
        XCTAssertFalse(moved.contains { $0.hasPrefix("encoder.bb") })
        for name in ["encoder.squeeze_module.0.conv_in.weight", "decoder.conv_ms_spvn_4.weight", "decoder.gdt_convs_pred_2.0.weight",
                     "decoder.conv_out1.0.weight", "decoder.decoder_block4.bn_in.running_mean"] {
            XCTAssertTrue(moved.contains(name), name)
        }
    }

    /// On the CPU, whose steps repeat exactly. Each step after the first is a closing pass of its own, on both sides of the stop.
    func testAResumedRunContinuesItsClosingPasses() throws {
        try requireMLXRuntime()
        let (picture, matte) = try scene()
        let example = try NFKMLXBiRefNet.trainingExample(image: picture, matte: matte, side: 64)
        eval(example.plate, example.matte)
        let passes = (0 ..< 4).map { NFKMLXBiRefNet.closingPass(of: $0, steps: 4, closingPasses: 3, stepsPerPass: 1) }
        XCTAssertEqual(passes, [0, 1, 2, 3])
        let narrow = NFKMLXBiRefNetConfiguration(embedDimensions: 8, depths: [1, 1, 1, 1], heads: [1, 1, 2, 2], windowSize: 4)
        try Device.withDefaultDevice(.cpu) {
            try assertAResumedRunContinuesTheDraws("birefnet", network: {
                seededNetwork { NFKMLXBiRefNetModel(configuration: narrow) }
            }) { net, checkpoint, observer in
                try NFKMLXBiRefNet.fineTune(net, examples: { _ in [example, example] }, trainable: .everything, steps: 4,
                                            closingPasses: 3, stepsPerPass: 1, checkpoint: checkpoint, seed: 5, observer: observer)
            }
        }
    }

    func testARunLowersTheLossAndReloadsThroughTheBackend() throws {
        try requireMLXRuntime()
        let net = NFKMLXBiRefNetModel(configuration: tiny), (picture, matte) = try scene()
        let example = try NFKMLXBiRefNet.trainingExample(image: picture, matte: matte, side: 64)
        let losses = try NFKMLXBiRefNet.fineTune(net, examples: { _ in [example, example] }, trainable: .everything,
                                                 learningRate: 1e-3, steps: 30)
        XCTAssertEqual(losses.count, 30)
        XCTAssertLessThan(losses.suffix(3).reduce(0, +), 0.6 * losses.prefix(3).reduce(0, +))
        let file = try scratchFile()
        try NFKMLXWeights.save(net, to: file)
        let reloaded = try NFKMLXBiRefNet.network(weightsURL: file)
        let plate = example.plate.expandedDimensions(axis: 0)
        XCTAssertEqual(largest(reloaded.logit(plate) - net.logit(plate)), 0)
        let backend = try NFKMLXBiRefNet.backend(weightsURL: file)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: picture]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage))
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = NFKMLXBiRefNetModel(configuration: tiny), (picture, matte) = try scene()
        let good = try NFKMLXBiRefNet.trainingExample(image: picture, matte: matte, side: 64)
        let odd = try NFKMLXBiRefNet.trainingExample(image: picture, matte: matte, side: 72)
        XCTAssertThrowsError(try NFKMLXBiRefNet.fineTune(net, examples: { _ in [] }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXBiRefNet.fineTune(net, examples: { $0 < 1 ? [good] : [odd] }, steps: 4,
                                                         observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("multiples of 32"), "\(error)")
        }
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // MARK: - The release

    // Ten updates of the release at half its training size through the Objective-C entry, then the file behind its backend. The
    // matte takes the ground, which the release leaves out, so only a network that learned comes nearer to it.
    func testTheReleaseTrainsAndReloads() throws {
        try requireMLXRuntime()
        guard let weights = NFKMLXValidationConfig.environment["IK_VAL_BIREFNET"] else { throw XCTSkip("set IK_VAL_BIREFNET") }
        let release = URL(fileURLWithPath: weights), file = try scratchFile()
        let (picture, matte) = try scene(width: 640, height: 480, takesGround: true)
        XCTAssertEqual(try NFKMLXBiRefNet.network(weightsURL: release).configuration, .swinLarge)
        let options = NFKMLXBiRefNetFineTuneOptions()
        options.steps = 10
        options.side = 512
        options.learningRate = 5e-5
        NFKMLXGPU.resetPeakMemory()
        let losses = try NFKMLXBiRefNet.fineTune(weightsURL: release, images: [picture], mattes: [matte], options: options,
                                                 outputURL: file)
        let peak = NFKMLXGPU.peakMemory >> 20, held = try NFKMLXBiRefNet.trainingExample(image: picture, matte: matte, side: 512)
        // The cross-entropy of an inference pass, which a saturated matte would hide.
        func distance(_ weights: URL) throws -> Float {
            let logit = try NFKMLXBiRefNet.network(weightsURL: weights).logit(held.plate.expandedDimensions(axis: 0))[0]
            let alpha = sigmoid(logit)
            print("birefnet release: matte \(alpha.min().item(Float.self)) to \(alpha.max().item(Float.self)), "
                  + "mean \(alpha.mean().item(Float.self)) against \(held.matte.mean().item(Float.self))")
            return (maximum(logit, 0) - logit * held.matte + log1p(exp(-abs(logit)))).mean().item(Float.self)
        }
        let before = try distance(release), after = try distance(file)
        print("birefnet release: losses \(losses), cross-entropy \(before) then \(after), peak \(peak) MiB")
        XCTAssertEqual(losses.count, 10)
        XCTAssertLessThan(after, 0.9 * before)
        let backend = try NFKMLXBiRefNet.backend(weightsURL: file)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: picture]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage))
    }
}
