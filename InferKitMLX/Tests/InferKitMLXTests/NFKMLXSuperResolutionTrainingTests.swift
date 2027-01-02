//
//  NFKMLXSuperResolutionTrainingTests.swift
//  InferKitMLXTests
//
//  SwinIR's and HAT's fine-tunes: the losses, the gradients, the drop rates, and the bicubic reduction on the references'
//  own code (`run_reference.py super_resolution_loss`, IK_PARITY_SUPER_RESOLUTION_LOSS), the training pairs, a change of
//  scale, the weight average, and train, save, reload round trips through the backends.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXSuperResolutionTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_229)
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
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("super-resolution-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory.appendingPathComponent("tuned.safetensors")
    }

    /// Smooth colored waves, `gain` of full brightness.
    private func waves(width: Int, height: Int, gain: Double = 1) throws -> CGImage {
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for row in 0 ..< height {
            let y = Double(row) / Double(height)
            for column in 0 ..< width {
                let x = Double(column) / Double(width)
                let place = (row * width + column) * 4
                let red: Double = 0.5 + 0.4 * sin(7 * x + 2 * y)
                let green: Double = 0.5 + 0.4 * cos(5 * y)
                let blue: Double = 0.3 + 0.5 * x
                bytes[place] = UInt8(255 * gain * red)
                bytes[place + 1] = UInt8(255 * gain * green)
                bytes[place + 2] = UInt8(255 * gain * blue)
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    private func tinyHAT(scale: Int = 2) -> NFKMLXHATConfiguration {
        NFKMLXHATConfiguration(dimensions: 16, groups: 1, blocksPerGroup: 2, heads: 2, windowSize: 4, compressRatio: 4,
                               squeezeFactor: 4, upscale: scale, features: 8)
    }

    /// Two pairs whose original is a dimmed picture.
    private func dimmedPairs(scale: Int, patch: Int) throws -> (small: MLXArray, large: MLXArray) {
        let side = patch * scale * 2
        let bright = try waves(width: side / scale, height: side / scale), dim = try waves(width: side, height: side, gain: 0.5)
        let pairs = try (UInt64(1) ... 2).map {
            try NFKMLXSuperResolutionData.trainingExample(image: dim, small: bright, scale: scale, patchSize: patch, seed: $0)
        }
        return (MLX.stacked(pairs.map(\.small)), MLX.stacked(pairs.map(\.large)))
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
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_SUPER_RESOLUTION_LOSS"] else {
            throw XCTSkip("set IK_PARITY_SUPER_RESOLUTION_LOSS to the record of run_reference.py super_resolution_loss")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func weights(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key] else {
            throw XCTSkip("set \(key) to the released weights")
        }
        return URL(fileURLWithPath: path)
    }

    // MARK: - The references' steps

    /// - Parameters:
    ///   - dead: the parameters whose gradient is exactly zero on the record's pictures.
    ///   - rounded: the parameters whose gradient is so small that the reference's float32 step loses its direction.
    private func check<Net: NFKSuperResolutionNetwork>(_ net: Net, _ name: String, _ record: [String: MLXArray],
                                                       dead: Set<String> = [], rounded: Set<String> = [],
                                                       rename: (String) -> String) throws {
        let small = try XCTUnwrap(record["\(name).small"]), large = try XCTUnwrap(record["\(name).large"])
        let keeps = try XCTUnwrap(record["\(name).keeps"])
        let (losses, gradients) = valueAndGrad(model: net) { net, arrays in
            let enlarged = net.enlargedForTraining(arrays[0], keeps: arrays[2])
            return [NFKSuperResolutionRecipe.loss(enlarged, arrays[1]), enlarged]
        }(net, [small, large, keeps])
        let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
        eval(losses + Array(flat.values))
        let expected = try XCTUnwrap(record["\(name).loss"]).item(Float.self), loss = losses[0].item(Float.self)
        XCTAssertEqual(loss, expected, accuracy: 1e-5 * max(expected, 1))
        let forward = cosine(losses[1], try XCTUnwrap(record["\(name).enlarged"]))
        XCTAssertGreaterThan(forward, 0.999999)

        let prefix = "\(name).n::"
        let norms = Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix(prefix) ? (rename(String(key.dropFirst(prefix.count))), value) : nil
        })
        XCTAssertEqual(Set(flat.keys), Set(norms.keys), "every parameter trains")
        XCTAssertEqual(Set(norms.filter { $0.value.item(Float.self) == 0 }.keys), dead)
        for key in dead {
            let own = largest(try XCTUnwrap(flat[key], key))
            XCTAssertEqual(own, 0, key)
            print("super-resolution-loss \(name) dead \(key) \(own)")
        }
        for (key, norm) in norms {
            let expected = norm.item(Float.self)
            let actual = sqrt(try XCTUnwrap(flat[key], key).square().sum()).item(Float.self)
            XCTAssertEqual(actual, expected, accuracy: 0.01 * expected + 1e-8, key)
        }
        let single = Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix("\(name).rounded::") ? (rename(String(key.dropFirst("\(name).rounded::".count))), value) : nil
        })
        XCTAssertEqual(Set(single.keys), rounded, "the gradients float32 loses are the ones named")
        for (key, value) in single {
            let agreement = cosine(try XCTUnwrap(flat[key], key), value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
            XCTAssertGreaterThan(agreement, 0.999, key)
            print("super-resolution-loss \(name) rounded \(key) \(agreement)")
        }
        var floor = 1.0, weakest = ""
        let slice = "\(name).g::"
        for (key, value) in record where key.hasPrefix(slice) {
            let own = rename(String(key.dropFirst(slice.count)))
            // A zero gradient has no direction, and the loops above hold these.
            guard !dead.contains(own), !rounded.contains(own) else { continue }
            let reference = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            let agreement = cosine(try XCTUnwrap(flat[own], own), reference)
            if agreement < floor {
                (floor, weakest) = (agreement, own)
            }
            XCTAssertGreaterThan(agreement, 0.999, own)
        }
        print("VALIDATION PARITY super-resolution-loss \(name): loss \(loss) against \(expected), output cosine \(forward), "
              + "gradient cosine floor \(floor) at \(weakest)")
    }

    func testSwinIRsTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        let net = try NFKMLXSwinIR.network(weightsURL: try weights("IK_VAL_SWINIR_X2"), configuration: .classicalSRx2)
        try check(net, "swinir", record, rename: NFKMLXSwinIR.remapReferenceKey)
    }

    func testHATsTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        let net = try NFKMLXHAT.network(weightsURL: try weights("IK_VAL_HAT_L"), configuration: .large)
        // Three channel attentions squeeze these pictures to negative values alone, so their ReLU passes nothing on: the
        // convolution before it and the weight after it have no gradient, and the bias after it still does.
        let silent = ["layers.4.residual_group.blocks.3", "layers.10.residual_group.blocks.0", "layers.11.residual_group.blocks.4"]
        func squeezes(_ blocks: [String], _ names: [String]) -> Set<String> {
            Set(blocks.flatMap { block in names.map { "\(block).conv_block.cab.3.attention.\($0)" } })
        }
        // Four more all but vanish, at under 1e-10 of the largest gradient. The reference's float32 step misses its float64
        // step there by as much as ours does, so these are held to the float32 one. The norm check's floor of 1e-8 is above
        // their size, so that cosine is what holds them.
        let faint = ["layers.3.residual_group.blocks.3", "layers.4.residual_group.blocks.2", "layers.4.residual_group.blocks.5",
                     "layers.5.residual_group.blocks.0"]
        try check(net, "hat", record, dead: squeezes(silent, ["1.weight", "1.bias", "3.weight"]),
                  rounded: squeezes(faint, ["1.weight", "1.bias", "3.weight", "3.bias"])) { $0 }
    }

    func testEachBlockDropsAtTheReferencesRate() throws {
        try requireMLXRuntime()
        let record = try record()
        for (name, blocks) in [("swinir", 36), ("hat", 72)] {
            let expected = try XCTUnwrap(record["\(name).rates"]).asArray(Float.self)
            XCTAssertEqual(expected.count, blocks)
            for (own, reference) in zip(NFKMLXSwinIRNet.dropShares(rate: 0.1, blocks: blocks), expected) {
                XCTAssertEqual(own, reference, accuracy: 1e-7)
            }
        }
    }

    func testAPictureIsReducedAsTheReferenceReducesIt() throws {
        try requireMLXRuntime()
        let record = try record()
        let picture = try XCTUnwrap(record["reduced.picture"])
        for scale in [2, 3, 4, 8] {
            let expected = try XCTUnwrap(record["reduced.\(scale)"])
            let rows = 48 / scale, columns = 72 / scale
            let whole = NFKMLXSuperResolutionData.bicubicallyReduced(picture, scale: scale, rows: 0 ..< rows, columns: 0 ..< columns)
            XCTAssertLessThan(largest(whole - expected), 2e-6, "×\(scale)")
            let part = NFKMLXSuperResolutionData.bicubicallyReduced(picture, scale: scale, rows: 1 ..< rows - 1, columns: 2 ..< columns)
            XCTAssertLessThan(largest(part - expected[1 ..< rows - 1, 2 ..< columns]), 2e-6, "a part of ×\(scale)")
        }
    }

    // MARK: - Pairs

    func testAPairShowsTheSamePlace() throws {
        try requireMLXRuntime()
        let picture = try waves(width: 150, height: 101)
        for seed in UInt64(0) ..< 16 {
            let pair = try NFKMLXSuperResolutionData.trainingExample(image: picture, scale: 3, patchSize: 24, seed: seed)
            XCTAssertEqual(pair.small.shape, [24, 24, 3])
            XCTAssertEqual(pair.large.shape, [72, 72, 3])
            // The middle of each 3 × 3 cell of a smooth picture is its reduction.
            let middle = pair.large.reshaped([24, 3, 24, 3, 3])[0..., 1, 0..., 1]
            XCTAssertLessThan(largest(middle - pair.small), 0.02, "seed \(seed)")
        }
        let own = try waves(width: 50, height: 33, gain: 0.5)
        let pair = try NFKMLXSuperResolutionData.trainingExample(image: picture, small: own, scale: 3, patchSize: 24)
        XCTAssertEqual(pair.small.mean().item(Float.self), 0.5 * pair.large.mean().item(Float.self), accuracy: 0.01)
    }

    func testTheEightTurnsAreDistinct() throws {
        try requireMLXRuntime()
        let x = MLXArray((0 ..< 27).map { Float($0) }, [3, 3, 3])
        let turns = Set((0 ..< 8).map { NFKMLXSuperResolutionData.turned(x, $0).asArray(Float.self) })
        XCTAssertEqual(turns.count, 8)
    }

    func testAnUnusablePairIsRefused() throws {
        try requireMLXRuntime()
        let picture = try waves(width: 64, height: 40)
        XCTAssertThrowsError(try NFKMLXSuperResolutionData.trainingExample(image: picture, scale: 2, patchSize: 24), "too small")
        XCTAssertThrowsError(try NFKMLXSuperResolutionData.trainingExample(image: picture, small: picture, scale: 2, patchSize: 16),
                             "the small picture is not half the size")
        let net = try NFKMLXSwinIR.network(weightsURL: nil, configuration: .tiny)
        let small = MLXArray.zeros([1, 8, 8, 3]), wrong = MLXArray.zeros([1, 8, 8, 3])
        XCTAssertThrowsError(try NFKMLXSwinIR.fineTune(net, examples: { _ in (small, wrong) }, steps: 1), "the wrong scale")
        let uneven = MLXArray.zeros([1, 6, 8, 3])
        XCTAssertThrowsError(try NFKMLXSwinIR.fineTune(net, examples: { _ in (uneven, MLXArray.zeros([1, 12, 16, 3])) }, steps: 1),
                             "not a multiple of the window")
        var steps = 0
        let sound = (small, MLXArray.zeros([1, 16, 16, 3]))
        XCTAssertThrowsError(try NFKMLXSwinIR.fineTune(net, examples: { $0 < 1 ? sound : (small, wrong) }, steps: 3,
                                                       observer: { _ in steps += 1; return true }))
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // MARK: - Training

    func testRecomputingChangesNoGradient() throws {
        try requireMLXRuntime()
        let net = try NFKMLXHAT.network(weightsURL: nil, configuration: tinyHAT())
        let item = try dimmedPairs(scale: 2, patch: 8)
        let keeps = net.depthDraws(rate: 0.5, batch: 2)
        func gradients(_ recomputes: Bool) -> [(String, MLXArray)] {
            let flat = valueAndGrad(model: net) { net, _ in
                [NFKSuperResolutionRecipe.loss(net.enlargedForTraining(item.small, keeps: keeps, recomputes: recomputes), item.large)]
            }(net, []).1.flattened()
            return flat.sorted { $0.0 < $1.0 }
        }
        for (plain, recomputed) in zip(gradients(false), gradients(true)) {
            XCTAssertEqual(plain.0, recomputed.0)
            XCTAssertLessThanOrEqual(largest(plain.1 - recomputed.1), 1e-6 + 1e-4 * largest(plain.1), plain.0)
        }
    }

    func testStochasticDepthDropsBranchesAndKeepsTheirAverage() throws {
        try requireMLXRuntime()
        let net = try NFKMLXSwinIR.network(weightsURL: nil, configuration: .tiny)
        let draws = net.depthDraws(rate: 0.5, batch: 4000)
        XCTAssertEqual(draws.shape, [2, 2, 4000])
        XCTAssertEqual(largest(draws[0] - 1), 0, "the first block never drops")
        XCTAssertEqual(Set(draws[1].reshaped([-1]).asArray(Float.self)), [0, 2])
        XCTAssertEqual(draws[1].mean().item(Float.self), 1, accuracy: 0.08)
    }

    func testATinySwinIRTrainsAndReloadsThroughItsLoader() throws {
        try requireMLXRuntime()
        // Three upsampler stages, whose saved names 0, 1, 2 must not be read as the reference's 0, 2, 4.
        var configuration = NFKMLXSwinIRConfiguration.tiny
        configuration.scale = 8
        let net = try NFKMLXSwinIR.network(weightsURL: nil, configuration: configuration)
        let item = try dimmedPairs(scale: 8, patch: 8)
        let losses = try NFKMLXSwinIR.fineTune(net, examples: { _ in item }, learningRate: 2e-3, steps: 30, seed: 3)
        XCTAssertLessThan(try XCTUnwrap(losses.last), 0.7 * losses[0])
        let file = try scratchFile()
        try NFKMLXWeights.save(net, to: file)
        let reloaded = try NFKMLXSwinIR.makeNet(configuration)
        try NFKMLXSwinIR.loadWeights(into: reloaded, from: file)
        XCTAssertEqual(largest(reloaded.upscale(item.small[0]) - net.upscale(item.small[0])), 0)
    }

    func testATinyHATTrainsAndReloadsThroughItsLoader() throws {
        try requireMLXRuntime()
        let net = try NFKMLXHAT.network(weightsURL: nil, configuration: tinyHAT(scale: 4)), item = try dimmedPairs(scale: 4, patch: 8)
        let losses = try NFKMLXHAT.fineTune(net, examples: { _ in item }, learningRate: 2e-3, steps: 30, seed: 3)
        XCTAssertLessThan(try XCTUnwrap(losses.last), 0.7 * losses[0])
        let file = try scratchFile()
        try NFKMLXWeights.save(net, to: file)
        let reloaded = NFKMLXHAT.makeNet(tinyHAT(scale: 4))
        try NFKMLXHAT.loadWeights(into: reloaded, from: file)
        let one = item.small[0 ..< 1]
        XCTAssertEqual(largest(reloaded.upscale(one) - net.upscale(one)), 0)
    }

    func testTheReconstructionTrainsOverAFrozenBody() throws {
        try requireMLXRuntime()
        let item = try dimmedPairs(scale: 2, patch: 8)
        func check<Net: NFKSuperResolutionNetwork>(_ net: Net, _ train: () throws -> Void) throws {
            let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 + 0) })
            eval(Array(before.values))
            try train()
            for (key, value) in net.parameters().flattened() {
                let moved = largest(value - (try XCTUnwrap(before[key])))
                XCTAssertEqual(moved > 0, Net.reconstructs(key), key)
            }
        }
        let swinir = try NFKMLXSwinIR.network(weightsURL: nil, configuration: .tiny)
        try check(swinir) { try NFKMLXSwinIR.fineTune(swinir, examples: { _ in item }, trainable: .reconstruction, steps: 2) }
        let hat = try NFKMLXHAT.network(weightsURL: nil, configuration: tinyHAT())
        try check(hat) { try NFKMLXHAT.fineTune(hat, examples: { _ in item }, trainable: .reconstruction, steps: 2) }
    }

    func testAnotherScaleStartsFromTheSameBody() throws {
        try requireMLXRuntime()
        let file = try scratchFile(), net = try NFKMLXSwinIR.network(weightsURL: nil, configuration: .tiny)
        try NFKMLXWeights.save(net, to: file)
        var configuration = NFKMLXSwinIRConfiguration.tiny
        configuration.scale = 3
        let moved = try NFKMLXSwinIR.network(weightsURL: file, configuration: configuration)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, value) in moved.parameters().flattened() {
            if key.hasPrefix("upsample.") {
                XCTAssertEqual(value.dim(0), configuration.reconstructionWidth * 9, key)
            } else {
                XCTAssertEqual(largest(value - (try XCTUnwrap(before[key], key))), 0, key)
            }
        }
        configuration.embedDimensions = 32
        XCTAssertThrowsError(try NFKMLXSwinIR.network(weightsURL: file, configuration: configuration), "another body")
    }

    /// On the CPU, whose steps repeat exactly. The average covers what trains, and a bfloat16 run averages the full weights.
    func testAResumedRunContinuesItsAverage() throws {
        try requireMLXRuntime()
        let item = try dimmedPairs(scale: 2, patch: 8)
        eval(item.small, item.large)
        let runs: [(NFKMLXTrainingPrecision, NFKMLXSuperResolutionTrainable)] = [
            (.float32, .everything), (.bfloat16, .reconstruction),
        ]
        try Device.withDefaultDevice(.cpu) {
            for (precision, trainable) in runs {
                try assertAResumedRunContinuesTheDraws("swinir \(precision)", uncarried: .refuses, network: {
                    try seededNetwork { try NFKMLXSwinIR.network(weightsURL: nil, configuration: .tiny) }
                }) { net, checkpoint, observer in
                    try NFKMLXSwinIR.fineTune(net, examples: { _ in item }, trainable: trainable, learningRate: 2e-3,
                                              averageDecay: 0.9, steps: 4, precision: precision, checkpoint: checkpoint,
                                              seed: 3, observer: observer)
                }
            }
        }
    }

    func testTheAverageRemembersTheStart() throws {
        try requireMLXRuntime()
        let file = try scratchFile(), start = try NFKMLXSwinIR.network(weightsURL: nil, configuration: .tiny)
        try NFKMLXWeights.save(start, to: file)
        let item = try dimmedPairs(scale: 2, patch: 8)
        func trained(_ decay: Float) throws -> MLXArray {
            let net = try NFKMLXSwinIR.network(weightsURL: file, configuration: .tiny)
            try NFKMLXSwinIR.fineTune(net, examples: { _ in item }, dropPath: 0, averageDecay: decay, steps: 1)
            return net.convFirst.weight
        }
        let plain = try trained(0), averaged = try trained(0.75), original = start.convFirst.weight
        XCTAssertGreaterThan(largest(plain - original), 0)
        XCTAssertLessThan(largest(averaged - (original * 0.75 + plain * 0.25)), 1e-6)
    }

    func testAReleaseLearnsADegradationOfItsOwn() throws {
        try requireMLXRuntime()
        let release = try weights("IK_VAL_SWINIR_LIGHT_X2"), file = try scratchFile()
        let original = try waves(width: 160, height: 160), dim = try waves(width: 80, height: 80, gain: 0.5)
        let options = NFKMLXSuperResolutionFineTuneOptions()
        options.steps = 60
        options.batchSize = 2
        options.patchSize = 32
        options.learningRate = 1e-3
        let losses = try NFKMLXSwinIR.fineTune(variant: .lightweightSRX2, weightsURL: release, images: [original],
                                               smallImages: [dim], options: options, outputURL: file)
        XCTAssertLessThan(try XCTUnwrap(losses.last).floatValue, 0.5 * losses[0].floatValue)
        let backend = try NFKMLXSwinIR.backend(variant: .lightweightSRX2, weightsURL: file)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: dim]))
        let enlarged = try NFKMLXTrainingData.tensor(NFKMLXImageBridge.cgImage(fromValue: try XCTUnwrap(result.output(forKey: NFKOutputImage))))
        let target = try NFKMLXTrainingData.tensor(original)
        XCTAssertEqual(enlarged.shape, target.shape)
        let error = abs(enlarged - target).mean().item(Float.self), untrained = 0.5 * target.mean().item(Float.self)
        XCTAssertLessThan(error, 0.5 * untrained, "the tuned network restores the brightness")
    }
}
