//
//  NFKMLXParakeetTrainingTests.swift
//  InferKitMLXTests
//
//  Parakeet's fine-tune against NeMo's own loss (`run_reference.py parakeet_loss`, IK_PARITY_PARAKEET_LOSS): the lattice
//  recursion and its gradient, every gradient of a tiny network, three updates, the schedule, and the tokenizer; then the
//  freezing, the draws, and a train, save, reload round trip at the released weights (IK_VAL_PARAKEET).
//

import InferKit
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXParakeetTrainingTests: XCTestCase {

    private let config = NFKMLXValidationConfig.environment
    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_227)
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

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("parakeet-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private var objective: NFKMLXParakeetObjective { NFKMLXParakeetObjective(configuration: .tiny) }

    private func largest(_ value: MLXArray) -> Float { abs(value.asType(.float32)).max().item(Float.self) }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self), y = b.reshaped([-1]).asType(.float32).asArray(Float.self)
        guard x.count == y.count else { return 0 }
        var dot = 0.0, nx = 0.0, ny = 0.0
        for index in x.indices {
            let (left, right) = (Double(x[index]), Double(y[index]))
            dot += left * right
            nx += left * left
            ny += right * right
        }
        return nx > 0 && ny > 0 ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    private func record() throws -> [String: MLXArray] {
        guard let path = config["IK_PARITY_PARAKEET_LOSS"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_PARAKEET_LOSS (run_reference.py parakeet_loss)")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    /// The tiny network holding the record's arrays under `prefix`, read by the release's own loader. A gradient read this
    /// way holds twice the LSTM bias's, since the loader sums PyTorch's pair.
    private func network(_ record: [String: MLXArray], _ prefix: String) throws -> NFKMLXParakeetNet {
        var arrays = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix(prefix) {
            arrays[String(key.dropFirst(prefix.count))] = value
        }
        let net = NFKMLXParakeetNet(.tiny)
        try NFKMLXParakeet.loadWeights(into: net, checkpoint: .init(arrays: arrays, needsConvTranspose: true, quantization: nil))
        return net
    }

    private func batch(_ record: [String: MLXArray]) throws -> [NFKMLXParakeetTrainingExample] {
        try (0 ..< 2).map { index in
            let features = try XCTUnwrap(record["features.\(index)"]).expandedDimensions(axis: 0)
            let labels = try XCTUnwrap(record["labels.\(index)"]).asArray(Int32.self).map(Int.init)
            return NFKMLXParakeetTrainingExample(features: features, labels: labels)
        }
    }

    private func run(_ trainable: NFKMLXParakeetTrainable, dropout: Float = 0, recomputes: Bool = true) -> NFKParakeetTrainingRun {
        NFKParakeetTrainingRun(trainable: trainable, objective: objective, encoderDropout: dropout, transducerDropout: dropout,
                               recomputes: recomputes)
    }

    private func randomExample(frames: Int = 64, labels: [Int] = [3, 7, 0]) -> NFKMLXParakeetTrainingExample {
        NFKMLXParakeetTrainingExample(features: MLXRandom.normal([1, frames, 16]), labels: labels)
    }

    private func snapshot(_ net: Module) -> [String: MLXArray] {
        let copies = net.parameters().flattened().map { ($0.0, $0.1 * 1) }
        eval(copies.map(\.1))
        return Dictionary(uniqueKeysWithValues: copies)
    }

    // MARK: - The recursion

    /// The likelihood summed one alignment at a time, which shares nothing with the recursion.
    private func enumerated(_ scores: [[[Float]]], durations: [Int], sigma: Double, frame: Int, label: Int) -> Double {
        let frames = scores.count, count = scores[0].count - 1
        guard frame < frames else { return frame == frames && label == count ? 1 : 0 }
        let row = scores[frame][label]
        var total = 0.0
        for (index, skip) in durations.enumerated() {
            let advance = Double(row[2 + index]) - sigma
            // The last step of an alignment is a blank that leaves the clip.
            if skip > 0 {
                total += exp(Double(row[0]) + advance)
                    * enumerated(scores, durations: durations, sigma: sigma, frame: frame + skip, label: label)
            }
            if label < count, frame + skip < frames {
                total += exp(Double(row[1]) + advance)
                    * enumerated(scores, durations: durations, sigma: sigma, frame: frame + skip, label: label + 1)
            }
        }
        return total
    }

    func testTheRecursionSumsEveryAlignment() throws {
        try requireMLXRuntime()
        for (frames, labels) in [(1, [4]), (2, [4, 9]), (5, [1, 1, 6]), (6, [8, 2])] {
            let logits = MLXRandom.normal([frames, labels.count + 1, 18]) * 2, ids = MLXArray(labels.map(Int32.init))
            let scores = objective.scores(logits: logits, labels: ids)
            let table = (0 ..< frames).map { frame in
                (0 ... labels.count).map { scores[frame, $0].asArray(Float.self) }
            }
            let expected = -log(enumerated(table, durations: [0, 1, 2, 3, 4], sigma: 0.02, frame: 0, label: 0))
            let loss = objective.negativeLogLikelihood(logits: logits, labels: ids).item(Float.self)
            XCTAssertEqual(Double(loss), expected, accuracy: 1e-4 * max(expected, 1), "\(frames) frames, \(labels.count) labels")
        }
    }

    func testTheLatticeLossMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record["lattice.\(key)"], key) }
        let logits = try value("logits"), labels = try value("labels")
        let frames = try value("frames").asArray(Int32.self).map(Int.init), counts = try value("counts").asArray(Int32.self).map(Int.init)
        let losses = try value("losses").asArray(Float.self), plain = try value("plain").asArray(Float.self)
        func utterances(_ logits: MLXArray) -> [(logits: MLXArray, labels: MLXArray)] {
            (0 ..< 2).map { (logits[$0, 0 ..< frames[$0], 0 ... counts[$0]], labels[$0, 0 ..< counts[$0]]) }
        }
        for (index, utterance) in utterances(logits).enumerated() {
            let ours = objective.negativeLogLikelihood(logits: utterance.logits, labels: utterance.labels).item(Float.self)
            let unspanned = objective.transducerNegativeLogLikelihood(logits: utterance.logits, labels: utterance.labels)
            XCTAssertEqual(ours, losses[index], accuracy: 1e-5 * losses[index])
            XCTAssertEqual(unspanned.item(Float.self), plain[index], accuracy: 1e-5 * plain[index])
        }
        let total = { (logits: MLXArray) -> MLXArray in
            self.objective.loss(utterances(logits).map { (self.objective.scores(logits: $0.logits, labels: $0.labels), false) })
        }
        let expected = try value("loss").item(Float.self), gradient = grad(total)(logits), theirs = try value("grad")
        XCTAssertEqual(total(logits).item(Float.self), expected, accuracy: 1e-5 * expected)
        XCTAssertLessThan(largest(gradient - theirs), 1e-5)
        print("parakeet lattice: loss \(total(logits).item(Float.self)) against \(expected), gradient cosine \(cosine(gradient, theirs))")
    }

    // MARK: - The step against the reference's

    func testEveryGradientMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try network(record, "w::"), batch = try batch(record)
        for (index, example) in batch.enumerated() {
            let labels = MLXArray(example.labels.map(Int32.init)), encoded = net.encode(features: example.features)
            let logits = net.latticeLogits(encoded: encoded, labels: labels)
            XCTAssertGreaterThan(cosine(encoded[0], try XCTUnwrap(record["encoded.\(index)"])), 0.999999)
            // NeMo's joint log-softmaxes its whole output on the CPU.
            let normalized = logits - logSumExp(logits, axis: -1, keepDims: true)
            XCTAssertLessThan(largest(normalized - (try XCTUnwrap(record["logits.\(index)"]))), 1e-4)
        }
        NFKMLXParakeet.freeze(net, trainable: .everything)
        let run = run(.everything), draws = NFKParakeetTrainingRun.Draws(seed: 0, plain: [false, false])
        let arrays = run.arrays(net, batch, augmentation: nil, draws: draws)
        let step = valueAndGrad(model: net) { net, arrays in [run.loss(net, arrays, draws: draws)] }
        let (losses, gradients) = step(net, arrays), expected = try XCTUnwrap(record["losses"])[0].item(Float.self)
        XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 1e-5 * expected)
        let reference = Dictionary(uniqueKeysWithValues: try network(record, "grad::").parameters().flattened())
        let flat = gradients.flattened()
        XCTAssertEqual(flat.count, net.parameters().flattened().count - 2 * 4, "all but two batch normalizations' four arrays")
        var lowest = 1.0
        for (key, gradient) in flat {
            var theirs = try XCTUnwrap(reference[key], key)
            if key.contains(".lstm."), key.hasSuffix(".bias") {
                theirs = theirs / 2
            }
            let similarity = cosine(gradient, theirs)
            lowest = min(lowest, similarity)
            XCTAssertGreaterThan(similarity, 0.9999, key)
            XCTAssertEqual(largest(gradient), largest(theirs), accuracy: largest(theirs) * 0.005 + 1e-8, key)
        }
        print("parakeet loss: \(losses[0].item(Float.self)) against \(expected), gradient cosine \(lowest) over \(flat.count) tensors")
    }

    func testThreeUpdatesMatchTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try network(record, "w::"), batch = try batch(record)
        let schedule = NFKMLXParakeet.referenceSchedule(steps: 3, peakRate: 1e-3)
        for (step, rate) in try XCTUnwrap(record["rates"]).asArray(Float.self).enumerated() {
            XCTAssertEqual(1e-3 * schedule.multiplier(step), rate, accuracy: 1e-9)
        }
        let losses = try NFKMLXParakeet.fineTune(
            net, examples: { _ in batch }, objective: NFKMLXParakeetObjective(configuration: .tiny, transducerShare: 0),
            augmentation: nil, transducerDropout: 0, learningRate: 1e-3, steps: 3)
        for (ours, theirs) in zip(losses, try XCTUnwrap(record["losses"]).asArray(Float.self)) {
            XCTAssertEqual(ours, theirs, accuracy: 1e-4 * theirs)
        }
        let start = Dictionary(uniqueKeysWithValues: try network(record, "w::").parameters().flattened())
        let end = Dictionary(uniqueKeysWithValues: try network(record, "updated::").parameters().flattened())
        var lowest = 1.0
        for (key, value) in net.trainableParameters().flattened() {
            let origin = try XCTUnwrap(start[key], key), moved = try XCTUnwrap(end[key], key) - origin
            let similarity = cosine(value - origin, moved)
            lowest = min(lowest, similarity)
            XCTAssertGreaterThan(similarity, 0.99, key)
        }
        print("parakeet updates: losses \(losses), movement cosine \(lowest)")
    }

    /// Steps `net`'s folded LSTM biases on the record's gradients under `optimizer` and measures the result against the sum
    /// of PyTorch's pair, and against the control: one bias at twice the rate and the full decay.
    private func checkBiasDecay(_ net: Module, _ optimizer: Optimizer, _ record: [String: MLXArray], _ name: String) throws {
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record["decay.\(key)"], key) }
        let keys = net.parameters().flattened().map(\.0).filter { $0.contains(".lstm.") && $0.hasSuffix(".bias") }.sorted()
        XCTAssertEqual(keys.count, 2)
        for (layer, key) in keys.enumerated() {
            try net.update(parameters: ModuleParameters.unflattened([(key, value("start.\(layer)"))]), verify: .none)
        }
        for step in 0 ..< 3 {
            let gradients = try net.parameters().flattened().map { key, parameter -> (String, MLXArray) in
                guard let layer = keys.firstIndex(of: key) else { return (key, MLXArray.zeros(like: parameter)) }
                return (key, try value("grad.\(step).\(layer)"))
            }
            optimizer.update(model: net, gradients: ModuleParameters.unflattened(gradients))
            eval(net.parameters())
        }
        let trained = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (layer, key) in keys.enumerated() {
            let ours = try XCTUnwrap(trained[key], key), pair = try value("sum.\(layer)")
            let miss = largest(ours - pair), control = largest(try value("control.\(layer)") - pair)
            XCTAssertLessThan(miss, 1e-5 * largest(pair), key)
            XCTAssertGreaterThan(control, 100 * miss, key)
            print("\(name) bias decay: \(key) misses the pair's sum by \(miss), the full decay by \(control)")
        }
    }

    func testParakeetsFoldedBiasDecaysAsThePairDoes() throws {
        try requireMLXRuntime()
        let record = try record(), net = NFKMLXParakeetNet(.tiny)
        try checkBiasDecay(net, NFKMLXParakeet.referenceOptimizer(for: net, learningRate: 3), record, "parakeet")
    }

    func testNemotronsFoldedBiasDecaysAsThePairDoes() throws {
        try requireMLXRuntime()
        let record = try record(), net = NFKMLXNemotronASRNet(.tiny)
        try checkBiasDecay(net, NFKMLXNemotronASR.referenceOptimizer(for: net), record, "nemotron")
    }

    func testTheTokenizerMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        guard let path = config["IK_VAL_PARAKEET"], FileManager.default.fileExists(atPath: path),
              let model = try NFKMLXParakeet.member(ofRelease: URL(fileURLWithPath: path), suffix: "_tokenizer.model") else {
            throw XCTSkip("set IK_VAL_PARAKEET (the unpacked v2 release)")
        }
        let segmenter = NFKMLXSentencePieceSegmenter(model: try NFKMLXSentencePieceModel(data: model))
        XCTAssertEqual(Int32(segmenter.pieceCount), try XCTUnwrap(record["pieces"]).item(Int32.self))
        var index = 0
        while let text = record["text.\(index)"], let tokens = record["tokens.\(index)"] {
            let written = String(decoding: text.asArray(Int32.self).map { UInt8($0) }, as: UTF8.self)
            XCTAssertEqual(segmenter.encode(written).map(Int32.init), tokens.asArray(Int32.self), written)
            index += 1
        }
        XCTAssertEqual(index, 5)
    }

    // MARK: - Properties

    func testTheLatticeInPartsIsTheWholeLattice() throws {
        try requireMLXRuntime()
        let net = NFKMLXParakeetNet(.tiny), labels = MLXArray([Int32(3), 7, 7, 0])
        // 71 frames span three parts of 32, the last one short.
        let encoded = MLXRandom.normal([1, 71, 32])
        let whole = objective.scores(logits: net.latticeLogits(encoded: encoded, labels: labels), labels: labels)
        for recomputes in [true, false] {
            let parts = net.latticeScores(encoded: encoded, labels: labels, objective: objective, dropout: 0, dropoutSeed: 0,
                                          recomputes: recomputes)
            XCTAssertEqual(parts.shape, [71, 5, 7])
            XCTAssertLessThan(largest(parts - whole), 1e-5)
        }
    }

    func testTheLatticeStartsWhereDecodingDoes() throws {
        try requireMLXRuntime()
        let net = NFKMLXParakeetNet(.tiny), encoded = MLXRandom.normal([1, 3, 32]), labels = [3, 7]
        let lattice = net.latticeLogits(encoded: encoded, labels: MLXArray(labels.map(Int32.init)))
        var state: [(MLXArray, MLXArray)]?, token: Int?
        for position in 0 ... labels.count {
            let (predicted, next) = net.decoder.prediction(token: token, state: state)
            for frame in 0 ..< 3 {
                let logits = net.joint(frame: encoded[0, frame], prediction: predicted)
                XCTAssertLessThan(largest(lattice[frame, position] - logits), 1e-5, "frame \(frame), position \(position)")
            }
            state = next
            token = position < labels.count ? labels[position] : nil
        }
    }

    func testRecomputingInTheBackwardPassKeepsTheDraws() throws {
        try requireMLXRuntime()
        let net = NFKMLXParakeetNet(.tiny), batch = [randomExample(), randomExample(frames: 40, labels: [5])]
        NFKMLXParakeet.freeze(net, trainable: .everything)
        func gradients(recomputes: Bool, seed: UInt64) -> (Float, [String: MLXArray]) {
            let run = run(.everything, dropout: 0.2, recomputes: recomputes), draws = run.draws(seed: seed, step: 0, count: 2)
            let arrays = run.arrays(net, batch, augmentation: nil, draws: draws)
            let (losses, gradients) = valueAndGrad(model: net) { net, arrays in [run.loss(net, arrays, draws: draws)] }(net, arrays)
            return (losses[0].item(Float.self), Dictionary(uniqueKeysWithValues: gradients.flattened()))
        }
        let (loss, held) = gradients(recomputes: false, seed: 5), (again, recomputed) = gradients(recomputes: true, seed: 5)
        XCTAssertEqual(loss, again, accuracy: 1e-5 * loss)
        for (key, value) in held {
            XCTAssertLessThan(largest(value - (try XCTUnwrap(recomputed[key], key))), 1e-4 * max(largest(value), 1), key)
        }
        XCTAssertNotEqual(loss, gradients(recomputes: true, seed: 6).0)
    }

    func testAGroupOfFourSharesOneDraw() {
        let run = run(.transducer)
        var plain = 0
        for step in 0 ..< 2000 {
            let draws = run.draws(seed: 3, step: step, count: 9).plain
            XCTAssertEqual(Set(draws[0 ..< 4]).count, 1)
            XCTAssertEqual(Set(draws[4 ..< 8]).count, 1)
            plain += draws[0] ? 1 : 0
        }
        XCTAssertEqual(Double(plain) / 2000, 0.1, accuracy: 0.03)
        XCTAssertEqual(run.draws(seed: 3, step: 7, count: 9).plain, run.draws(seed: 3, step: 7, count: 9).plain)
    }

    func testTheReleaseSetsTheRate() throws {
        try requireMLXRuntime()
        var multilingual = NFKMLXParakeetConfiguration.tiny
        multilingual.vocabulary = 8192
        XCTAssertEqual(NFKMLXParakeet.referenceLearningRate(for: NFKMLXParakeetNet(.tiny)), 1e-4)
        XCTAssertEqual(NFKMLXParakeet.referenceLearningRate(for: NFKMLXParakeetNet(multilingual)), 1e-5)
    }

    // MARK: - The recipe

    func testTheTransducerTrainsAloneAndReloads() throws {
        try requireMLXRuntime()
        let net = NFKMLXParakeetNet(.tiny), examples = [randomExample(), randomExample(frames: 48, labels: [1, 9])]
        let before = snapshot(net)
        let losses = try NFKMLXParakeet.fineTune(net, examples: { _ in examples }, learningRate: 1e-2, steps: 30)
        XCTAssertLessThan(losses[26...].reduce(0, +) / 4, losses[..<4].reduce(0, +) / 4)
        for (key, value) in net.parameters().flattened() {
            let moved = !arrayEqual(value, try XCTUnwrap(before[key], key)).item(Bool.self)
            XCTAssertEqual(moved, !key.hasPrefix("encoder."), key)
        }

        let release = try scratchDirectory(), saved = try scratchDirectory()
        let table = (0 ..< 12).map { "p\($0)\t0" }.joined(separator: "\n")
        try Data(table.utf8).write(to: release.appendingPathComponent("abc_tokenizer.vocab"))
        try NFKMLXParakeet.save(net, toDirectoryURL: saved, release: release)
        let reloaded = NFKMLXParakeetNet(.tiny)
        try NFKMLXParakeet.loadWeights(into: reloaded, checkpoint: try NFKMLXParakeet.releaseCheckpoint(inDirectory: saved))
        let labels = MLXArray([Int32(3), 7, 0]), features = examples[0].features
        net.train(false)
        let ours = net.latticeLogits(encoded: net.encode(features: features), labels: labels)
        let theirs = reloaded.latticeLogits(encoded: reloaded.encode(features: features), labels: labels)
        XCTAssertLessThan(largest(ours - theirs), 1e-5)
    }

    func testTheEncoderTrainsWithItsNormalizationsHeld() throws {
        try requireMLXRuntime()
        let net = NFKMLXParakeetNet(.tiny), example = randomExample(), before = snapshot(net)
        try NFKMLXParakeet.fineTune(net, examples: { _ in [example] }, trainable: .everything, learningRate: 1e-2, steps: 2)
        for (key, value) in net.parameters().flattened() {
            let moved = !arrayEqual(value, try XCTUnwrap(before[key], key)).item(Bool.self)
            XCTAssertEqual(moved, !key.contains("batch_norm"), key)
        }
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = NFKMLXParakeetNet(.tiny), good = randomExample()
        XCTAssertThrowsError(try NFKMLXParakeet.fineTune(net, examples: { _ in [] }, steps: 1))
        XCTAssertThrowsError(try NFKMLXParakeet.fineTune(net, examples: { _ in [self.randomExample(labels: [])] }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXParakeet.fineTune(
            net, examples: { [$0 < 2 ? good : self.randomExample(labels: [12])] }, steps: 6,
            observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("below 12"), "\(error)")
        }
        XCTAssertEqual(steps, 2, "a bad batch trains nothing")
    }

    func testAReleaseWithoutItsTokenizerIsRefused() throws {
        try requireMLXRuntime()
        let release = try scratchDirectory(), net = NFKMLXParakeetNet(.tiny)
        XCTAssertThrowsError(try NFKMLXParakeetExampleReader(net: net, releaseURL: release))
        XCTAssertThrowsError(try NFKMLXParakeet.network(releaseURL: release))
        XCTAssertThrowsError(try NFKMLXParakeet.network(releaseURL: release.appendingPathComponent("absent.nemo")))
    }

    // MARK: - The release

    func testTheReleasedModelLearnsATranscript() throws {
        try requireMLXRuntime()
        guard let path = config["IK_VAL_PARAKEET"], FileManager.default.fileExists(atPath: path),
              let audio = config["IK_VAL_AUDIO"], let clip = NFKMLXWaveFile.read(try Data(contentsOf: URL(fileURLWithPath: audio))) else {
            throw XCTSkip("set IK_VAL_PARAKEET + IK_VAL_AUDIO")
        }
        let release = URL(fileURLWithPath: path), text = "The quick brown lynx jumps over the hazy bog."
        let net = try NFKMLXParakeet.network(releaseURL: release)
        let reader = try NFKMLXParakeetExampleReader(net: net, releaseURL: release)
        let example = try reader.example(samples: clip.samples, sampleRate: clip.sampleRate, text: text)
        NFKMLXGPU.resetPeakMemory()
        let start = Date()
        let losses = try NFKMLXParakeet.fineTune(net, examples: { _ in [example] }, learningRate: 3e-4, steps: 60)
        let seconds = Date().timeIntervalSince(start) / 60, peak = Double(NFKMLXGPU.peakMemory) / 1e9
        let table = try XCTUnwrap(NFKMLXParakeet.member(ofRelease: release, suffix: "_tokenizer.vocab"))
        let vocabulary = NFKMLXParakeetVocabulary(text: String(decoding: table, as: UTF8.self))
        net.train(false)
        let heard = vocabulary.text(for: net.recognize(clip.samples).map(\.id))

        let tuned = try scratchDirectory()
        try NFKMLXParakeet.save(net, toDirectoryURL: tuned, release: release)
        let backend = try NFKMLXParakeet.backend(directoryURL: tuned)
        let asset = NFKAudioAsset(fileURL: URL(fileURLWithPath: audio), durationSeconds: 3.47, sampleRate: 16000, channelCount: 1)
        let reloaded = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: asset])).text
        print("parakeet release fine-tune: loss \(losses[0]) → \(losses[59]), \(seconds) s a step, peak \(peak) GB, \"\(heard)\"")
        XCTAssertLessThan(losses[50...].reduce(0, +) / 10, losses[0] / 4)
        XCTAssertEqual(reloaded, heard)
        XCTAssertNotEqual(heard, "The quick brown fox jumps over the lazy dog.", "the release's own transcript")
    }
}
