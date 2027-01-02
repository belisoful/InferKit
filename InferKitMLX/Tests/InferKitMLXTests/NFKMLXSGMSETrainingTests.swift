//
//  NFKMLXSGMSETrainingTests.swift
//  InferKitMLXTests
//
//  The SGMSE+ and StoRM fine-tunes: each training step on its authors' own code (`run_reference.py sgmse_loss` and
//  `storm_loss`, IK_PARITY_SGMSE_LOSS and IK_PARITY_STORM_LOSS), the examples, and a train, save, reload round trip.
//

import InferKit
import MLX
import MLXNN
import MLXOptimizers
import XCTest
@testable import InferKitMLX

final class NFKMLXSGMSETrainingTests: XCTestCase {

    private var directories = [URL]()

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

    private func scratch() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("sgmse-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private func path(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key] else {
            throw XCTSkip("set \(key)")
        }
        return URL(fileURLWithPath: path)
    }

    /// The geometry both oracles build.
    private func oracleConfiguration(progressive: Bool = true) -> NFKMLXSGMSEConfiguration {
        NFKMLXSGMSEConfiguration(baseChannels: 8, channelMultipliers: [1, 2], residualBlocks: 1,
                                 attentionResolutions: progressive ? [8] : [], imageSize: 16, progressiveOutputSkip: progressive)
    }

    /// A network small enough to train in seconds, with a transform of its own: 32 bins, halved once.
    private func smallConfiguration() -> NFKMLXSGMSEConfiguration {
        NFKMLXSGMSEConfiguration(reverseSteps: 2, fftSize: 62, hopSize: 16, baseChannels: 8, channelMultipliers: [1, 2],
                                 residualBlocks: 1, attentionResolutions: [], imageSize: 32)
    }

    private func tone(_ count: Int, level: Float = 0.3) -> [Float] {
        (0 ..< count).map { level * sinf(2 * .pi * 440 * Float($0) / 16000) }
    }

    private func hiss(_ count: Int, level: Float = 0.2, seed: UInt64 = 3) -> [Float] {
        var generator = NFKMLXSplitMix64(seed: seed)
        return (0 ..< count).map { _ in Float.random(in: -level ... level, using: &generator) }
    }

    private func pair(_ count: Int) -> (noisy: [Float], clean: [Float]) {
        let clean = tone(count)
        return (zip(clean, hiss(count)).map { $0 + $1 }, clean)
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

    /// The record's values under `prefix`, with each convolution's weight in the port's layout.
    private func ported(_ record: [String: MLXArray], _ prefix: String) -> [(String, MLXArray)] {
        var values = [(String, MLXArray)]()
        for (key, value) in record where key.hasPrefix(prefix) {
            values.append((String(key.dropFirst(prefix.count)), value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value))
        }
        return values
    }

    /// Holds a step's gradients to the record's, every trained tensor by its direction and its length, and returns the lowest
    /// cosine. A parameter the reference gives no gradient gets a zero one here.
    private func compare(_ tree: ModuleParameters, _ record: [String: MLXArray], _ prefix: String) throws -> Double {
        let own = Dictionary(uniqueKeysWithValues: tree.flattened())
        eval(Array(own.values))
        let reference = Dictionary(uniqueKeysWithValues: ported(record, prefix))
        XCTAssertTrue(Set(reference.keys).isSubset(of: Set(own.keys)), "every parameter the reference trains")
        let widest = reference.values.map { largest($0) }.max() ?? 0
        var floor = 1.0
        for (key, value) in own {
            guard let expected = reference[key] else {
                XCTAssertEqual(largest(value), 0, "the reference leaves \(key) alone")
                continue
            }
            // A softmax takes away what a key's bias adds to every score, so both sides hold rounding there. How much depends on
            // the order of a float32 sum; `testEachAttentionBlocksFloat64GradientsMatchTheReference` compares the gradient.
            guard !key.hasSuffix("NIN_1.b") else {
                XCTAssertLessThan(largest(expected), 1e-5 * widest, key)
                XCTAssertLessThan(largest(value), 1e-5 * widest, key)
                print("sgmse idle \(prefix)\(key) \(largest(value)) against \(largest(expected))")
                continue
            }
            let agreement = cosine(value, expected)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.9999, key)
            XCTAssertLessThan(largest(value - expected), 1e-2 * largest(expected), key)
        }
        return floor
    }

    // MARK: - The references' steps

    func testTheSGMSEStepMatchesTheReferenceOnBothBackbones() throws {
        try requireMLXRuntime()
        let record = try MLX.loadArrays(url: try path("IK_PARITY_SGMSE_LOSS"))
        func recorded(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        for backbone in ["ncsnpp", "ncsnpp_48k"] {
            let config = oracleConfiguration(progressive: backbone == "ncsnpp")
            let net = NFKMLXNCSNppNet(config)
            try NFKMLXWeights.apply(ported(record, "\(backbone).w::"), to: net)
            NFKSGMSERecipe.freezeFrequencies([net])
            let inputs = [try recorded("x"), try recorded("y"), try recorded("\(backbone).t"), try recorded("\(backbone).z")]
            XCTAssertLessThan(largest(NFKSGMSEObjective.std(inputs[2], config) - (try recorded("\(backbone).std"))), 1e-6)

            let step = valueAndGrad(model: net) { net, arrays in [NFKSGMSEObjective.sgmse(net, arrays)] }
            let (value, tree) = step(net, inputs)
            let loss = value[0].item(Float.self), expected = try recorded("\(backbone).loss").item(Float.self)
            XCTAssertEqual(loss, expected, accuracy: 1e-5 * expected)
            let floor = try compare(tree, record, "\(backbone).g::")

            let optimizer = NFKMLXAdam(learningRate: 1e-3)
            for reference in try recorded("\(backbone).losses").asArray(Float.self) {
                let (value, tree) = step(net, inputs)
                XCTAssertEqual(value[0].item(Float.self), reference, accuracy: 1e-4 * reference)
                optimizer.update(model: net, gradients: tree)
                eval(net.parameters())
            }
            let placed = try recorded("\(backbone).after::dnn.output_layer.weight").transposed(0, 2, 3, 1)
            XCTAssertLessThan(largest(net.outputLayer.weight - placed), 1e-5)
            print("VALIDATION PARITY sgmse-loss \(backbone): loss \(loss) against \(expected), gradient cosine floor \(floor)")
        }
    }

    func testTheStoRMStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try MLX.loadArrays(url: try path("IK_PARITY_STORM_LOSS"))
        func recorded(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        let net = NFKMLXStoRMNet(NFKMLXStoRMConfiguration(base: oracleConfiguration()))
        try NFKMLXWeights.apply(ported(record, "w::"), to: net)
        NFKSGMSERecipe.freezeFrequencies([net.denoiser, net.score])
        let inputs = [try recorded("x"), try recorded("y"), try recorded("t"), try recorded("z")]

        let step = valueAndGrad(model: net) { net, arrays in
            let terms = NFKSGMSEObjective.storm(net, arrays)
            return [0.5 * terms.predictor + 0.5 * terms.score, terms.predictor, terms.score]
        }
        let (values, tree) = step(net, inputs)
        for (value, key) in zip(values, ["loss", "denoiser", "score"]) {
            let expected = try recorded(key).item(Float.self)
            XCTAssertEqual(value.item(Float.self), expected, accuracy: 1e-5 * expected, key)
        }
        let floor = try compare(tree, record, "g::")

        let optimizer = NFKMLXAdam(learningRate: 1e-3)
        for reference in try recorded("losses").asArray(Float.self) {
            let (value, tree) = step(net, inputs)
            XCTAssertEqual(value[0].item(Float.self), reference, accuracy: 1e-4 * reference)
            optimizer.update(model: net, gradients: tree)
            eval(net.parameters())
        }
        for (key, layer) in [("denoiser_net", net.denoiser.outputLayer), ("score_net", net.score.outputLayer)] {
            let placed = try recorded("after::\(key).output_layer.weight").transposed(0, 2, 3, 1)
            XCTAssertLessThan(largest(layer.weight - placed), 1e-5, key)
        }
        print("VALIDATION PARITY storm-loss: loss \(values[0].item(Float.self)) against \(try recorded("loss").item(Float.self)), "
              + "gradient cosine floor \(floor)")
    }

    /// Each attention block on its own, from the input and the output gradient the reference's step gave it. In float64 every
    /// gradient is the reference's, and the key bias's is zero, since a softmax takes away what the bias adds to every score.
    func testEachAttentionBlocksFloat64GradientsMatchTheReference() throws {
        try requireMLXRuntime()
        var held = 0
        for (key, prefixes) in [("IK_PARITY_SGMSE_LOSS", ["ncsnpp.", "ncsnpp_48k."]), ("IK_PARITY_STORM_LOSS", [""])] {
            let record = try MLX.loadArrays(url: try path(key))
            for prefix in prefixes {
                let start = prefix + "attn::", end = "::xs"
                for key in record.keys.sorted() where key.hasPrefix(start) && key.hasSuffix(end) {
                    let name = String(key.dropFirst(start.count).dropLast(end.count))
                    try checkAttention(record, block: start + name + "::", weights: prefix + "w::" + name + ".", name: prefix + name)
                    held += 1
                }
            }
        }
        XCTAssertEqual(held, 10, "three blocks and one of the two backbones, six of StoRM's networks")
    }

    private func checkAttention(_ record: [String: MLXArray], block prefix: String, weights: String, name: String) throws {
        func recorded(_ key: String) throws -> MLXArray { try XCTUnwrap(record[prefix + key], key) }
        let inputs = try recorded("xs"), slope = try recorded("slope"), spread = try recorded("spread").asArray(Float.self)
        let net = NFKSGMSEAttnBlock(channels: inputs.dim(4))
        try NFKMLXWeights.apply(ported(record, weights), to: net)

        let step = valueAndGrad(model: net) { net, arrays in [(net(arrays[0]) * arrays[1]).sum()] }
        let own = (0 ..< inputs.dim(0)).map { index -> Float in
            let (_, tree) = step(net, [inputs[index], slope])
            return largest(Dictionary(uniqueKeysWithValues: tree.flattened())["NIN_1.b"]!)
        }

        let exact = NFKFloat64Step.with(net) { () -> [String: MLXArray] in
            let x = inputs[0].asType(.float64), slope = slope.asType(.float64)
            // The GPU has no float64, so the values leave the CPU in float32.
            let values = NFKFloat64Step.gradients(of: net, terms: 1) { [(net(x) * slope).sum()] }.1.mapValues { $0.asType(.float32) }
            eval(Array(values.values))
            return values
        }
        XCTAssertEqual(exact.count, 10, "a normalization's pair and four mixes' pairs")
        var worst = 0.0
        for (key, value) in exact where key != "NIN_1.b" {
            let distance = NFKFloat64Step.distance(value, try recorded("d::" + key))
            worst = max(worst, distance)
            XCTAssertLessThan(distance, 1e-6, "\(name) \(key)")
        }
        let bias = largest(try XCTUnwrap(exact["NIN_1.b"])), scale = largest(try recorded("d::NIN_1.W"))
        XCTAssertLessThan(bias, 1e-9 * scale, name)
        XCTAssertLessThan(largest(try recorded("d::NIN_1.b")), 1e-9 * scale, "\(name), the reference's")
        print("VALIDATION attention \(name): float64 distance \(worst), key bias \(bias) in float64 beside \(scale) for its weight; "
              + "in float32 \(own[0]) against \(spread[0]), over last-bit changes \(own.dropFirst().max()!) "
              + "against \(spread.dropFirst().max()!)")
    }

    /// The stretch each data set cuts, and its spectrograms, for a recording longer than an example and one shorter than it.
    func testTheExamplesMatchBothDataSets() throws {
        try requireMLXRuntime()
        let config = NFKMLXSGMSEConfiguration()
        for (key, wholeClip) in [("IK_PARITY_SGMSE_LOSS", false), ("IK_PARITY_STORM_LOSS", true)] {
            let record = try MLX.loadArrays(url: try path(key))
            for name in ["long", "short"] {
                func samples(_ part: String) throws -> [Float] { try XCTUnwrap(record["\(name).\(part)"], part).asArray(Float.self) }
                let start = Int(try samples("start")[0])
                let example = try NFKSGMSERecipe.example(noisy: try samples("noisy"), clean: try samples("clean"), frames: 8,
                                                         scalesByWholeClip: wholeClip, config: config) { _ in start }
                let spectrograms = NFKSGMSERecipe.spectrograms([example.clean, example.noisy], config: config)
                for (index, part) in ["x", "y"].enumerated() {
                    let expected = try XCTUnwrap(record["\(name).\(part)"])
                    XCTAssertEqual(spectrograms[index].shape, expected.shape)
                    XCTAssertGreaterThan(cosine(spectrograms[index], expected), 0.99999, "\(key) \(name) \(part)")
                    XCTAssertEqual(largest(spectrograms[index]), largest(expected), accuracy: 1e-4 * largest(expected))
                }
            }
        }
    }

    /// The release was trained on a plain Hann window, which the default configuration has to read a clip through.
    func testTheDefaultFrontEndIsTheReleases() throws {
        try requireMLXRuntime()
        let record = try MLX.loadArrays(url: try path("IK_PARITY_SGMSE"))
        let wave = try XCTUnwrap(record["waveform"]).asArray(Float.self), expected = try XCTUnwrap(record["in_y"])
        let peak = wave.reduce(0) { max($0, abs($1)) }
        let own = NFKSGMSERecipe.spectrograms([wave.map { $0 / peak }], config: NFKMLXSGMSEConfiguration())[0]
        let agreement = cosine(own, expected[0..., 0 ..< own.dim(1)])
        print("VALIDATION PARITY sgmse: front-end cosine \(agreement)")
        XCTAssertGreaterThan(agreement, 0.99999)
    }

    // MARK: - Examples

    func testAnExampleIsAStretchOfThePairAtTheNoisyPeak() throws {
        let config = smallConfiguration()
        let noisy = (0 ..< 400).map { Float($0) }, clean = noisy.map { $0 / 2 }
        let cut = try NFKMLXSGMSE.trainingExample(noisy: noisy, clean: clean, frames: 8, seed: 4, config: config)
        XCTAssertEqual(cut.noisy.count, 7 * 16)
        XCTAssertEqual(try XCTUnwrap(cut.noisy.last), 1, accuracy: 1e-6, "the stretch's own peak")
        XCTAssertEqual(try XCTUnwrap(cut.clean.last), 0.5, accuracy: 1e-6, "the clean clip at the same scale")
        let again = try NFKMLXSGMSE.trainingExample(noisy: noisy, clean: clean, frames: 8, seed: 4, config: config)
        XCTAssertEqual(again.noisy, cut.noisy)

        let whole = try NFKMLXStoRM.trainingExample(noisy: noisy, clean: clean, frames: 8, seed: 4,
                                                    config: NFKMLXStoRMConfiguration(base: config))
        let first = whole.noisy[0] * 399
        XCTAssertEqual(whole.noisy[1] * 399 - first, 1, accuracy: 1e-3, "the whole recording's peak is 399")
    }

    func testAShortPairIsPaddedOnBothSides() throws {
        let config = smallConfiguration()
        let cut = try NFKMLXSGMSE.trainingExample(noisy: [Float](repeating: 2, count: 51), clean: [Float](repeating: 1, count: 60),
                                                  frames: 8, seed: 0, config: config)
        let expected = [Float](repeating: 0, count: 30) + [Float](repeating: 1, count: 51) + [Float](repeating: 0, count: 31)
        XCTAssertEqual(cut.noisy, expected)
        XCTAssertEqual(cut.clean, expected.map { $0 / 2 })
        XCTAssertThrowsError(try NFKMLXSGMSE.trainingExample(noisy: [], clean: [1], seed: 0))
    }

    func testABatchHoldsEachClipsOwnSpectrogram() throws {
        try requireMLXRuntime()
        let config = smallConfiguration(), clips = [tone(7 * 16), hiss(7 * 16)]
        XCTAssertEqual(NFKSGMSERecipe.spectrograms(clips, config: config).shape, [2, 32, 8, 2])
        let both = config.stft.transformComplex(MLXArray(clips[0] + clips[1], [2, 7 * 16]))
        for (index, clip) in clips.enumerated() {
            let alone = config.stft.transformComplex(MLXArray(clip, [1, 7 * 16]))
            let widest = max(largest(alone.real), largest(alone.imaginary))
            XCTAssertGreaterThan(widest, 0)
            XCTAssertLessThanOrEqual(largest(both.real[index ..< (index + 1)] - alone.real), 1e-6 * widest)
            XCTAssertLessThanOrEqual(largest(both.imaginary[index ..< (index + 1)] - alone.imaginary), 1e-6 * widest)
        }
    }

    func testAnUnusableBatchIsRefused() throws {
        try requireMLXRuntime()
        let config = smallConfiguration()
        let sound = pair(7 * 16), odd = pair(8 * 16), short = pair(5 * 16)
        XCTAssertEqual(try NFKSGMSERecipe.arrays(for: [sound], config: config, seed: 0)[0].shape, [1, 32, 8, 2])
        XCTAssertThrowsError(try NFKSGMSERecipe.arrays(for: [odd], config: config, seed: 0), "nine frames do not halve")
        XCTAssertThrowsError(try NFKSGMSERecipe.arrays(for: [sound, short], config: config, seed: 0))
        XCTAssertThrowsError(try NFKSGMSERecipe.arrays(for: [], config: config, seed: 0))
        let net = try NFKMLXSGMSE.network(weightsURL: nil, config: config)
        var steps = 0
        XCTAssertThrowsError(try NFKMLXSGMSE.fineTune(net, examples: { $0 == 0 ? [sound] : [odd] }, steps: 3,
                                                      observer: { _ in steps += 1; return true }))
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // MARK: - The run

    func testAnUntrainedNetworkStartsWhereTheReferenceDoes() throws {
        try requireMLXRuntime()
        let net = try NFKMLXSGMSE.network(weightsURL: nil, config: oracleConfiguration())
        let blocks = net.allModules.compactMap { $0 as? NFKSGMSEResnetBlock }
        let block = try XCTUnwrap(blocks.first)
        // Eight channels in and out of a 3×3 kernel.
        let bound = (3 / Float(72)).squareRoot()
        XCTAssertLessThanOrEqual(largest(block.conv0.weight), bound)
        XCTAssertGreaterThan(largest(block.conv0.weight), 0.9 * bound)
        XCTAssertLessThan(largest(block.conv1.weight), 1e-5, "a block starts as its shortcut")
        XCTAssertEqual(largest(block.dense0.bias!), 0)
        let score = net(NFKMLXArrayFixture.ones([1, 16, 16, 4]), sigmas: MLXArray([Float(0.5)]))
        XCTAssertLessThan(largest(score - score[0, 0, 0]), 1e-3, "nothing but the output layer's bias")
    }

    func testRecomputingTheBlocksLeavesTheGradientsAlone() throws {
        try requireMLXRuntime()
        let config = oracleConfiguration()
        let net = NFKMLXStoRMNet(NFKMLXStoRMConfiguration(base: config))
        NFKSGMSERecipe.freezeFrequencies([net.denoiser, net.score])
        let clean = NFKMLXArrayFixture.ramp([2, 16, 16, 2]), noisy = clean * 0.7 + 0.1
        let inputs = [clean, noisy, MLXArray([Float(0.2), 0.8]), NFKMLXArrayFixture.ramp([2, 16, 16, 2]) * 0.5]
        func gradients() -> [String: MLXArray] {
            let (_, tree) = valueAndGrad(model: net) { net, arrays in
                let terms = NFKSGMSEObjective.storm(net, arrays)
                return [terms.predictor + terms.score]
            }(net, inputs)
            return Dictionary(uniqueKeysWithValues: tree.flattened())
        }
        let plain = gradients()
        eval(Array(plain.values))
        net.denoiser.recomputesBlocksInBackward = true
        net.score.recomputesBlocksInBackward = true
        let recomputed = gradients()
        XCTAssertEqual(Set(recomputed.keys), Set(plain.keys))
        for (key, value) in plain {
            // A key's bias has a gradient of rounding alone, so its weight's gives the scale.
            let scale = key.hasSuffix("NIN_1.b") ? try XCTUnwrap(plain[String(key.dropLast()) + "W"], key) : value
            XCTAssertLessThanOrEqual(largest(try XCTUnwrap(recomputed[key], key) - value), 1e-4 * largest(scale), key)
        }
    }

    func testTheWeightAverageWarmsUp() throws {
        try requireMLXRuntime()
        let layer = Linear(1, 1, bias: false)
        func place(_ value: Float) {
            layer.update(parameters: ModuleParameters.unflattened([("weight", MLXArray([value], [1, 1]))]))
        }
        place(0)
        let average = NFKMLXModelWeightAverage(trainableParametersOf: layer, decay: 0.2, warmingUp: true)
        place(1)
        average.update(from: layer)
        average.update(from: layer)
        average.apply(to: layer)
        // The first decay is 2/11, under the 0.2 that holds from the second on.
        XCTAssertEqual(layer.weight.item(Float.self), 1 - 0.2 * 2 / 11, accuracy: 1e-6)
    }

    func testARunHoldsWhatTheReferenceHolds() throws {
        try requireMLXRuntime()
        let config = NFKMLXStoRMConfiguration(base: smallConfiguration())
        let net = try NFKMLXStoRM.network(weightsURL: nil, config: config)
        func state(_ net: Module) -> [String: MLXArray] {
            Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        }
        let before = state(net)
        eval(Array(before.values))
        let sound = pair(7 * 16)
        try NFKMLXStoRM.fineTune(net, examples: { _ in [sound] }, trainsPredictor: false, steps: 2)
        let after = state(net)
        for (key, value) in before where key.hasPrefix("denoiser_net.") || key.hasSuffix("all_modules.0.W") {
            XCTAssertEqual(largest(try XCTUnwrap(after[key]) - value), 0, key)
        }
        let output = "score_net.output_layer.weight"
        XCTAssertGreaterThan(largest(try XCTUnwrap(after[output]) - (try XCTUnwrap(before[output]))), 0)
        XCTAssertFalse(net.score.recomputesBlocksInBackward, "inference runs its blocks plainly")
    }

    /// On the CPU, whose steps repeat exactly.
    func testAResumedRunContinuesItsAverage() throws {
        try requireMLXRuntime()
        let config = smallConfiguration(), sound = pair(15 * 16)
        try Device.withDefaultDevice(.cpu) {
            try assertAResumedRunContinuesTheDraws("sgmse", uncarried: .refuses, network: {
                try seededNetwork { try NFKMLXSGMSE.network(weightsURL: nil, config: config) }
            }) { net, checkpoint, observer in
                try NFKMLXSGMSE.fineTune(net, examples: { _ in [sound, sound] }, learningRate: 3e-3, steps: 4,
                                         checkpoint: checkpoint, seed: 5, observer: observer)
            }
        }
    }

    func testAnSGMSERunLowersTheLossAndItsFileReloads() throws {
        try requireMLXRuntime()
        let config = smallConfiguration(), sound = pair(15 * 16)
        let net = try NFKMLXSGMSE.network(weightsURL: nil, config: config)
        let held = try NFKSGMSERecipe.arrays(for: [sound, sound, sound, sound], config: config, seed: 77)
        let before = NFKSGMSEObjective.sgmse(net, held).item(Float.self)
        let losses = try NFKMLXSGMSE.fineTune(net, examples: { _ in [sound, sound] }, learningRate: 3e-3, steps: 60, seed: 5)
        XCTAssertEqual(losses.count, 60)
        XCTAssertLessThan(NFKSGMSEObjective.sgmse(net, held).item(Float.self), 0.9 * before)

        let file = try scratch().appendingPathComponent("tuned.safetensors")
        try NFKMLXWeights.save(net, to: file)
        let reloaded = try NFKMLXSGMSE.network(weightsURL: file, config: config)
        let clip = MLXArray(sound.noisy, [1, sound.noisy.count])
        XCTAssertEqual(NFKMLXSGMSE.enhance(clip, net: reloaded, config: config).asArray(Float.self),
                       NFKMLXSGMSE.enhance(clip, net: net, config: config).asArray(Float.self))
    }

    func testAStoRMRunLowersTheLossAndItsFileReloads() throws {
        try requireMLXRuntime()
        let config = NFKMLXStoRMConfiguration(base: smallConfiguration()), sound = pair(15 * 16)
        let net = try NFKMLXStoRM.network(weightsURL: nil, config: config)
        let held = try NFKSGMSERecipe.arrays(for: [sound, sound, sound, sound], config: config.base, seed: 77)
        func loss() -> Float {
            let terms = NFKSGMSEObjective.storm(net, held)
            return (terms.predictor + terms.score).item(Float.self)
        }
        let before = loss()
        try NFKMLXStoRM.fineTune(net, examples: { _ in [sound, sound] }, learningRate: 3e-3, steps: 60, seed: 5)
        XCTAssertLessThan(loss(), 0.9 * before)

        let file = try scratch().appendingPathComponent("tuned.safetensors")
        try NFKMLXWeights.save(net, to: file)
        let reloaded = try NFKMLXStoRM.network(weightsURL: file, config: config)
        let clip = MLXArray(sound.noisy, [1, sound.noisy.count])
        XCTAssertEqual(NFKMLXStoRM.enhance(clip, net: reloaded, config: config).asArray(Float.self),
                       NFKMLXStoRM.enhance(clip, net: net, config: config).asArray(Float.self))
    }

    /// The released network on a pair of its own, from files, through the entry Objective-C calls.
    func testTheReleaseLearnsAPairOfItsOwn() throws {
        try requireMLXRuntime()
        let release = try path("IK_VAL_SGMSE"), directory = try scratch(), sound = pair(16_000)
        let noisy = directory.appendingPathComponent("noisy.wav"), clean = directory.appendingPathComponent("clean.wav")
        try NFKMLXWaveFile.write(samples: sound.noisy, sampleRate: 16_000, to: noisy)
        try NFKMLXWaveFile.write(samples: sound.clean, sampleRate: 16_000, to: clean)
        let options = NFKMLXSGMSEFineTuneOptions()
        options.steps = 40
        options.framesPerExample = 64
        let file = directory.appendingPathComponent("tuned.safetensors")
        let losses = try NFKMLXSGMSE.fineTune(weightsURL: release, noisyClips: [NFKAudioAsset(fileURL: noisy)],
                                              cleanClips: [NFKAudioAsset(fileURL: clean)], options: options, outputURL: file)
        XCTAssertEqual(losses.count, 40)
        XCTAssertThrowsError(try NFKMLXSGMSE.fineTune(weightsURL: release, noisyClips: [NFKAudioAsset(fileURL: noisy)],
                                                      cleanClips: [], options: options, outputURL: file))

        let config = NFKMLXSGMSEConfiguration()
        let example = try NFKMLXSGMSE.trainingExample(noisy: sound.noisy, clean: sound.clean, frames: 64, seed: 900)
        let held = try NFKSGMSERecipe.arrays(for: [example, example, example, example], config: config, seed: 901)
        func error(_ weights: URL) throws -> Float {
            NFKSGMSEObjective.sgmse(try NFKMLXSGMSE.network(weightsURL: weights), held).item(Float.self)
        }
        let before = try error(release), after = try error(file)
        print("VALIDATION sgmse fine-tune: loss \(before) before and \(after) after")
        XCTAssertLessThan(after, 0.95 * before)
        XCTAssertTrue(try NFKMLXSGMSE.backend(weightsURL: file).isReady)
    }
}

/// Arrays with no random draw in them.
private enum NFKMLXArrayFixture {
    static func ones(_ shape: [Int]) -> MLXArray { MLXArray.ones(shape) }

    static func ramp(_ shape: [Int]) -> MLXArray {
        let count = shape.reduce(1, *)
        return sin(MLXArray((0 ..< count).map { Float($0) * 0.37 }, shape))
    }
}
