//
//  NFKMLXHFTTransformerTrainingTests.swift
//  InferKitMLXTests
//
//  hFT-Transformer's fine-tune against Sony's own data preparation and trainer (`run_reference.py hft_loss`,
//  IK_PARITY_HFT_LOSS): the notes under the pedal, the targets, the segments, the eight terms, every gradient, and three updates at
//  a tiny configuration; then a train, save, reload round trip, and the released weights (IK_VAL_HFT) learning a performance.
//

import InferKit
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXHFTTransformerTrainingTests: XCTestCase {

    private let config = NFKMLXValidationConfig.environment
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

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("hft-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private var tiny: NFKMLXHFTTransformerConfiguration {
        NFKMLXHFTTransformerConfiguration(melBins: 16, marginBefore: 4, marginAfter: 4, segmentFrames: 8, hidden: 16, heads: 2,
                                          feedForward: 24, layers: 2, cnnChannels: 2, cnnKernel: 3)
    }

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
    }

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
        guard let path = config["IK_PARITY_HFT_LOSS"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_HFT_LOSS (run_reference.py hft_loss)")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func section(_ prefix: String, of record: [String: MLXArray]) -> [String: MLXArray] {
        var found = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix(prefix) {
            let isConvolution = value.ndim == 4
            found[String(key.dropFirst(prefix.count))] = isConvolution ? value.transposed(0, 2, 3, 1) : value
        }
        return found
    }

    private func network(_ record: [String: MLXArray]) throws -> NFKMLXHFTTransformerNet {
        let net = NFKMLXHFTTransformer.makeNet(tiny)
        let weights = section("w::", of: record), names = Set(net.parameters().flattened().map(\.0))
        XCTAssertEqual(names.subtracting(weights.keys), ["frontend.window", "frontend.filterbank"])
        try NFKMLXWeights.apply(weights.map { ($0.key, $0.value) }, to: net, strict: false, verifyShapes: true)
        return net
    }

    /// The segments the record's step trains on.
    private func batch(_ record: [String: MLXArray]) throws -> [NFKMLXHFTTransformerExample] {
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        let chosen = try value("chosen").asArray(Int32.self).map(Int.init)
        return try chosen.map { index in
            NFKMLXHFTTransformerExample(
                spectrogram: try value("segments.spectrogram")[index], onset: try value("segments.onset")[index],
                offset: try value("segments.offset")[index], multiPitch: try value("segments.mpe")[index],
                velocity: try value("segments.velocity")[index])
        }
    }

    private func note(_ pitch: Int, _ start: Double, _ end: Double, _ velocity: Int = 80) -> NFKMIDINote {
        NFKMIDINote(pitch: pitch, startSeconds: start, endSeconds: end, velocity: velocity, program: 0, percussion: false,
                    pitchBend: nil)
    }

    /// Struck notes with four partials and a decay, at 16 kHz.
    private func performance(_ notes: [NFKMIDINote], seconds: Double) -> [Float] {
        var samples = [Float](repeating: 0, count: Int(seconds * 16000))
        for note in notes {
            let frequency = 440 * pow(2, Double(note.pitch - 69) / 12), first = Int(note.startSeconds * 16000)
            for index in first ..< min(samples.count, Int(note.endSeconds * 16000)) {
                let time = Double(index - first) / 16000
                var value = 0.0
                for partial in 1 ... 4 {
                    value += pow(0.55, Double(partial)) * sin(2 * Double.pi * frequency * Double(partial) * time)
                }
                samples[index] += Float(value * exp(-3 * time) * Double(note.velocity) / 400)
            }
        }
        return samples
    }

    // MARK: - Data against the reference's

    func testNotesUnderThePedalMatchTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), bytes = try XCTUnwrap(record["midi"]).asArray(UInt8.self)
        let notes = try NFKHFTPerformance.notes(Data(bytes))
        let reference = try XCTUnwrap(record["notes"]), rows = reference.asArray(Float.self)
        XCTAssertEqual(notes.count, reference.dim(0))
        for (index, note) in notes.enumerated() where index < reference.dim(0) {
            XCTAssertEqual(note.startSeconds, Double(rows[index * 4]), accuracy: 1e-6)
            XCTAssertEqual(note.endSeconds, Double(rows[index * 4 + 1]), accuracy: 1e-6)
            XCTAssertEqual(Float(note.pitch), rows[index * 4 + 2])
            XCTAssertEqual(Float(note.velocity), rows[index * 4 + 3])
        }
    }

    func testTargetsAndSegmentsMatchTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), bytes = try XCTUnwrap(record["midi"]).asArray(UInt8.self)
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        let targets = NFKHFTTargets(notes: try NFKHFTPerformance.notes(Data(bytes)), configuration: tiny)
        XCTAssertEqual(targets.frames, try value("label.mpe").dim(0))
        let onset = try value("label.onset").asArray(Float.self), offset = try value("label.offset").asArray(Float.self)
        let widest = zip(targets.onset + targets.offset, onset + offset).map { abs($0 - $1) }.max() ?? 1
        XCTAssertLessThan(widest, 1e-6)
        XCTAssertEqual(targets.multiPitch, try value("label.mpe").asArray(Float.self))
        XCTAssertEqual(targets.velocity, try value("label.velocity").asArray(Int32.self))

        let segments = try NFKMLXHFTTransformer.segments(feature: try value("feature"), targets: targets, configuration: tiny, stride: 16)
        XCTAssertEqual(segments.count, try value("segments.onset").dim(0))
        for (index, segment) in segments.enumerated() {
            XCTAssertLessThan(largest(segment.spectrogram - (try value("segments.spectrogram")[index])), 1e-5)
            XCTAssertLessThan(largest(segment.onset - (try value("segments.onset")[index])), 1e-6)
            XCTAssertLessThan(largest(segment.offset - (try value("segments.offset")[index])), 1e-6)
            XCTAssertEqual(largest(segment.multiPitch - (try value("segments.mpe")[index])), 0)
            XCTAssertEqual(largest(segment.velocity - (try value("segments.velocity")[index])), 0)
        }
    }

    // MARK: - The step against the reference's

    func testTheObjectiveMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try network(record), batch = try batch(record)
        let objective = NFKMLXHFTTransformerObjective()
        let terms = try XCTUnwrap(record["terms"]).asArray(Float.self)
        let first = objective.terms(net(batch[0].spectrogram), batch[0]), second = objective.terms(net(batch[1].spectrogram), batch[1])
        XCTAssertEqual(first.count, terms.count)
        for index in 0 ..< min(first.count, terms.count) {
            let ours = (first[index].item(Float.self) + second[index].item(Float.self)) / 2
            XCTAssertEqual(ours, terms[index], accuracy: 1e-5 * max(terms[index], 1), "term \(index)")
        }

        net.frontEnd.freeze()
        let arrays = try NFKMLXHFTTransformer.arrays(batch, configuration: tiny)
        let step = valueAndGrad(model: net) { net, arrays in [NFKMLXHFTTransformer.loss(net, arrays, objective: objective)] }
        let (losses, gradients) = step(net, arrays), expected = try XCTUnwrap(record["losses"])[0].item(Float.self)
        XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 1e-5 * expected)
        let reference = section("grad::", of: record), flat = gradients.flattened()
        XCTAssertEqual(flat.count, reference.count)
        let widest = reference.values.map { largest($0) }.max() ?? 0, idle = section("idle::", of: record)
        var lowest = 1.0
        for (key, gradient) in flat {
            let theirs = try XCTUnwrap(reference[key], key)
            // A softmax takes away what a key's bias adds to every score, so both sides hold rounding there, and the farthest
            // the reference's goes when its sums run in other orders is the bound on ours.
            guard !key.hasSuffix("fc_k.bias") else {
                let farthest = try largest(XCTUnwrap(idle[key], key)), own = largest(gradient)
                XCTAssertLessThan(farthest, 1e-5 * widest, key)
                XCTAssertLessThanOrEqual(own, farthest, key)
                print("hft idle \(key) \(own) against \(largest(theirs)), \(own / farthest) of the farthest order")
                continue
            }
            let similarity = cosine(gradient, theirs)
            lowest = min(lowest, similarity)
            XCTAssertGreaterThan(similarity, 0.9999, key)
            XCTAssertEqual(largest(gradient), largest(theirs), accuracy: largest(theirs) * 0.005 + 1e-8, key)
        }
        print("hft loss: \(losses[0].item(Float.self)) against \(expected), gradient cosine \(lowest) over \(flat.count) tensors")
    }

    func testThreeUpdatesMatchTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try network(record), batch = try batch(record)
        let losses = try NFKMLXHFTTransformer.fineTune(net, examples: { _ in batch }, learningRate: 1e-2, dropout: 0, steps: 3)
        for (ours, theirs) in zip(losses, try XCTUnwrap(record["losses"]).asArray(Float.self)) {
            XCTAssertEqual(ours, theirs, accuracy: 1e-3 * theirs)
        }
        let start = section("w::", of: record), end = section("updated::", of: record)
        var lowest = 1.0
        // Adam moves a key's bias by its rounding, which no output shows.
        for (key, value) in net.trainableParameters().flattened() where !key.hasSuffix("fc_k.bias") {
            let origin = try XCTUnwrap(start[key], key), moved = try XCTUnwrap(end[key], key) - origin
            let similarity = cosine(value - origin, moved)
            lowest = min(lowest, similarity)
            XCTAssertGreaterThan(similarity, 0.99, key)
        }
        print("hft updates: losses \(losses), movement cosine \(lowest)")
    }

    // MARK: - Properties

    func testTheCrossEntropyIsBoundedAtCertainty() throws {
        try requireMLXRuntime()
        let target = MLXArray([Float(1), 0, 0.5, 1])
        let loss = { (x: MLXArray) in NFKMLXHFTTransformerObjective.binaryCrossEntropy(x, target: target) }
        XCTAssertEqual(loss(MLXArray([Float(0), 1, 0, 1])).item(Float.self), (100 + 100 + 50 + 0) / 4, accuracy: 1e-3)
        let gradient = grad(loss)(MLXArray([Float(0), 1, 0, 1])).asArray(Float.self)
        XCTAssertTrue(gradient.allSatisfy(\.isFinite), "\(gradient)")
    }

    func testAKeyStruckAgainHasNoOffset() throws {
        let targets = NFKHFTTargets(notes: [note(60, 0.16, 0.48), note(60, 0.48, 0.8, 40), note(20, 0, 9)], configuration: tiny)
        XCTAssertEqual(targets.frames, 51, "a note below the keyboard is left out")
        let key = 60 - 21, ends = (0 ..< 51).filter { targets.offset[$0 * 88 + key] > 0 }
        XCTAssertEqual(ends, [48, 49, 50], "only the last note ends")
        XCTAssertEqual(targets.onset[10 * 88 + key], 1)
        XCTAssertEqual(targets.velocity[30 * 88 + key], 40)
        XCTAssertEqual((0 ..< 51).filter { targets.multiPitch[$0 * 88 + key] == 1 }, Array(10 ... 50))
    }

    func testADamagedMIDIFileIsRefused() {
        for bytes in [Data(), Data("MThd".utf8), Data("RIFF0000WAVE".utf8)] {
            XCTAssertThrowsError(try NFKMLXHFTTransformer.soundingNotes(standardMIDIFileData: bytes))
        }
        let sequence = NFKMIDISequence(notes: [note(60, 0.25, 0.75), note(64, 0.5, 1)])
        let whole = sequence.standardMIDIFileData()
        XCTAssertEqual(try NFKMLXHFTTransformer.soundingNotes(standardMIDIFileData: whole).notes.map(\.pitch), [60, 64])
        XCTAssertThrowsError(try NFKMLXHFTTransformer.soundingNotes(standardMIDIFileData: whole.dropLast(9)))
    }

    func testDropoutRunsOnlyWhileTraining() throws {
        try requireMLXRuntime()
        let net = NFKMLXHFTTransformer.makeNet(tiny), segment = MLXRandom.normal([16, 16])
        let plain = net(segment).onset
        net.dropout = 0.5
        net.train(false)
        XCTAssertTrue(arrayEqual(plain, net(segment).onset).item(Bool.self))
        net.train(true)
        XCTAssertGreaterThan(largest(plain - net(segment).onset), 1e-4)
    }

    // MARK: - The recipe

    private func examples(_ net: NFKMLXHFTTransformerNet) throws -> [NFKMLXHFTTransformerExample] {
        let notes = [note(60, 0.05, 0.3), note(64, 0.1, 0.4), note(72, 0.5, 0.7)]
        let front = [("frontend.window", MLXArray.ones([net.configuration.nFFT])),
                     ("frontend.filterbank", MLXRandom.uniform(low: 0, high: 0.01, net.frontEnd.filterbank.shape))]
        net.update(parameters: ModuleParameters.unflattened(front))
        return try NFKMLXHFTTransformer.trainingExamples(net, samples: performance(notes, seconds: 0.8), sampleRate: 16000,
                                                         notes: NFKMIDISequence(notes: notes), stride: 8)
    }

    func testTheRecipeTrainsSavesAndReloads() throws {
        try requireMLXRuntime()
        let net = NFKMLXHFTTransformer.makeNet(tiny), examples = try examples(net)
        XCTAssertEqual(examples.count, 51 / 8)
        XCTAssertEqual(examples[0].spectrogram.shape, [16, 16])
        let front = net.frontEnd.filterbank
        let losses = try NFKMLXHFTTransformer.fineTune(net, examples: { [examples[$0 % 3]] }, learningRate: 3e-3, steps: 24,
                                                       accumulationSteps: 2)
        XCTAssertEqual(losses.count, 24)
        XCTAssertLessThan(losses[20...].reduce(0, +), 0.9 * losses[..<4].reduce(0, +))
        XCTAssertEqual(net.dropout, 0, "the rate returns to its value")
        XCTAssertTrue(arrayEqual(front, net.frontEnd.filterbank).item(Bool.self), "the front end is fixed")

        let url = try scratchDirectory().appendingPathComponent("tuned.safetensors")
        try NFKMLXWeights.save(net, to: url)
        let reloaded = NFKMLXHFTTransformer.makeNet(tiny)
        try NFKMLXHFTTransformer.loadWeights(into: reloaded, from: url)
        net.train(false)
        reloaded.train(false)
        let ours = net(examples[0].spectrogram), theirs = reloaded(examples[0].spectrogram)
        XCTAssertLessThan(largest(ours.onset - theirs.onset), 1e-6)
        XCTAssertLessThan(largest(ours.velocityFrequency - theirs.velocityFrequency), 1e-5)
        XCTAssertThrowsError(try NFKMLXHFTTransformer.network(weightsURL: url), "a file of another geometry")
    }

    func testTheDecoderTrainsAlone() throws {
        try requireMLXRuntime()
        let net = NFKMLXHFTTransformer.makeNet(tiny), examples = try examples(net)
        eval(net)
        // Copies, since a run writes its updates into the arrays the network holds.
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        try NFKMLXHFTTransformer.fineTune(net, examples: { _ in [examples[0]] }, trainable: .decoder, learningRate: 1e-2, steps: 2)
        for (key, value) in net.parameters().flattened() {
            let moved = !arrayEqual(value, try XCTUnwrap(before[key], key)).item(Bool.self)
            XCTAssertEqual(moved, key.hasPrefix("decoder."), key)
        }
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = NFKMLXHFTTransformer.makeNet(tiny), good = try examples(net)[0]
        XCTAssertThrowsError(try NFKMLXHFTTransformer.fineTune(net, examples: { _ in [] }, steps: 1))
        var short = good
        short.onset = good.onset[0 ..< 4]
        var steps = 0
        XCTAssertThrowsError(try NFKMLXHFTTransformer.fineTune(net, examples: { $0 < 2 ? [good] : [short] }, steps: 6,
                                                               observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("[8, 88]"), "\(error)")
        }
        XCTAssertEqual(steps, 2, "a bad batch trains nothing")
        XCTAssertThrowsError(try NFKMLXHFTTransformer.trainingExamples(net, samples: [], sampleRate: 16000,
                                                                       notes: NFKMIDISequence(notes: [])))
    }

    // MARK: - The release

    func testTheReleasedModelLearnsAPerformance() throws {
        try requireMLXRuntime()
        guard let path = config["IK_VAL_HFT"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_HFT (the converted release)")
        }
        let notes = [note(48, 0.2, 1.4, 90), note(60, 0.6, 1.8, 50), note(67, 1.1, 2.0, 110), note(60, 1.8, 2.4, 70)]
        let samples = performance(notes, seconds: 2.6), sequence = NFKMIDISequence(notes: notes)
        let net = try NFKMLXHFTTransformer.network(weightsURL: URL(fileURLWithPath: path))
        let examples = try NFKMLXHFTTransformer.trainingExamples(net, samples: samples, sampleRate: 16000, notes: sequence)
        let held = try NFKMLXHFTTransformer.arrays([examples[1]], configuration: net.configuration)
        func score() -> Float {
            net.train(false)
            return NFKMLXHFTTransformer.loss(net, held, objective: .init()).item(Float.self)
        }
        let before = score()
        NFKMLXGPU.resetPeakMemory()
        let start = Date()
        try NFKMLXHFTTransformer.fineTune(net, examples: { [examples[[0, 2, 3][$0 % 3]]] }, steps: 12)
        let seconds = Date().timeIntervalSince(start) / 12, peak = Double(NFKMLXGPU.peakMemory) / 1e9, after = score()
        print("hft release fine-tune: held-out loss \(before) → \(after), \(seconds) s a step, peak \(peak) GB")
        XCTAssertLessThan(after, 0.9 * before)
    }
}
