//
//  NFKMLXFastSpeech2TrainingTests.swift
//  InferKitMLXTests
//
//  The FastSpeech2 conformer's fine-tune: the loss, the gradients, and two updates on ESPnet's loss and schedule over the
//  released weights (`run_reference.py fastspeech2_loss`, IK_PARITY_FASTSPEECH2_LOSS), the targets it makes of a recording, the
//  padding, the dropout, and train, save, reload round trips.
//

import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXFastSpeech2TrainingTests: XCTestCase {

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

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("fastspeech2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private func configuration() -> NFKMLXFastSpeech2Configuration {
        var small = NFKMLXFastSpeech2Configuration()
        small.vocabularySize = 12
        small.hiddenSize = 32
        small.encoderLayers = 1
        small.decoderLayers = 1
        small.linearUnits = 64
        small.melBins = 8
        small.durationChannels = 16
        small.pitchChannels = 16
        small.pitchLayers = 2
        small.energyChannels = 16
        small.postnetChannels = 16
        small.postnetLayers = 2
        return small
    }

    /// A recording whose every target follows from its ids.
    private func utterance(_ ids: [Int]) -> NFKMLXFastSpeech2Utterance {
        let durations = ids.map { 1 + $0 % 4 }
        var mel = [Float]()
        for (id, duration) in zip(ids, durations) {
            for _ in 0 ..< duration {
                mel += (0 ..< 8).map { band in sinf(Float(id * (band + 1))) }
            }
        }
        return NFKMLXFastSpeech2Utterance(tokens: ids, durations: durations, mel: MLXArray(mel, [durations.reduce(0, +), 8]),
                                          pitch: ids.map { Float($0) / 6 - 1 }, energy: ids.map { 1 - Float($0) / 6 })
    }

    private func copies(_ net: Module) -> [String: MLXArray] {
        let copies = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(copies.values))
        return copies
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

    private func path(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key] else { throw XCTSkip("set \(key)") }
        return URL(fileURLWithPath: path)
    }

    private func record() throws -> [String: MLXArray] {
        try MLX.loadArrays(url: try path("IK_PARITY_FASTSPEECH2_LOSS"))
    }

    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
        })
    }

    /// Torch stores a convolution as channels, inputs, width.
    private func placed(_ value: MLXArray) -> MLXArray {
        value.ndim == 3 ? value.transposed(0, 2, 1) : value
    }

    /// One of the record's batches as the recordings it pads.
    private func utterances(_ record: [String: MLXArray], _ index: Int) throws -> [NFKMLXFastSpeech2Utterance] {
        let batch = part(record, "b\(index)::")
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(batch[key], key) }
        let tokenCounts = try array("token_counts").asArray(Int32.self), frameCounts = try array("frame_counts").asArray(Int32.self)
        return try tokenCounts.indices.map { row in
            let tokens = Int(tokenCounts[row]), frames = Int(frameCounts[row])
            return NFKMLXFastSpeech2Utterance(
                tokens: try array("tokens")[row, 0 ..< tokens].asArray(Int32.self).map(Int.init),
                durations: try array("durations")[row, 0 ..< tokens].asArray(Int32.self).map(Int.init),
                mel: try array("mel")[row, 0 ..< frames],
                pitch: try array("pitch")[row, 0 ..< tokens, 0].asArray(Float.self),
                energy: try array("energy")[row, 0 ..< tokens, 0].asArray(Float.self))
        }
    }

    /// The released network with the record's normalizations in its postnet. The released ones scale by zero, so nothing passes them
    /// and their layers cannot train.
    private func network(_ record: [String: MLXArray]) throws -> NFKMLXFastSpeech2Net {
        let net = try NFKMLXFastSpeech2.network(weightsURL: try path("IK_VAL_FASTSPEECH2")), awake = part(record, "p::")
        XCTAssertEqual(awake.count, 20, "four values in each of the postnet's five normalizations")
        net.update(parameters: ModuleParameters.unflattened(awake.mapValues { $0.asType(.float32) }))
        return net
    }

    // MARK: - The objective

    func testTheTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try network(record)
        let batch = NFKFS2TrainingBatch(try utterances(record, 0))
        net.unfreeze()
        NFKMLXTrainer.freezeHeldState(of: net)
        net.train(true)
        let output = net.trainingOutput(batch), terms = NFKMLXFastSpeech2Objective.terms(output, batch)
        let frames = batch.frameMask.asType(.float32).expandedDimensions(axis: -1), tokens = batch.tokenMask.asType(.float32)
        for (name, value, mask) in [("before", output.before, frames), ("after", output.after, frames), ("durations", output.durations, tokens),
                                    ("pitch", output.pitch, tokens), ("energy", output.energy, tokens)] {
            let wanted = try XCTUnwrap(record[name], name).asType(.float32).reshaped(value.shape)
            let agreement = cosine(value * mask, wanted * mask)
            print("fastspeech2 training \(name) cosine \(agreement)")
            XCTAssertGreaterThan(agreement, 0.99999, name)
        }
        let expected = try XCTUnwrap(record["terms"]).asType(.float32).asArray(Float.self)
        let found = [terms.mel, terms.duration, terms.pitch, terms.energy].map { $0.item(Float.self) }
        for (value, wanted) in zip(found, expected) {
            XCTAssertEqual(value, wanted, accuracy: 1e-4 * wanted)
        }
        // The GPU gets the input gradient of the decoder's 31-tap convolutions wrong; the trainer slices them for a run.
        let sliced = try NFKMLXGradientSafeConvolution.install(in: net)
        defer { sliced.restore() }
        XCTAssertEqual(sliced.paths.count, 4)
        let (_, nested) = valueAndGrad(model: net) { net, arrays in
            let batch = NFKFS2TrainingBatch(arrays: arrays)
            return [NFKMLXFastSpeech2Objective.terms(net.trainingOutput(batch), batch).total]
        }(net, batch.arrays)
        let gradients = Dictionary(uniqueKeysWithValues: nested.flattened())
        eval(Array(gradients.values))
        let norms = part(record, "n::")
        XCTAssertEqual(Set(gradients.keys), Set(norms.keys))
        // A softmax takes away what a key's bias adds to every score, and a batch normalization the bias of the convolution
        // before it, so these have no gradient but rounding. The record names every gradient that is zero in float64, with the
        // reference's own float32 norm there, which is the measure of ours.
        let idle = part(record, "idle::")
        XCTAssertEqual(Set(idle.keys),
                       Set(norms.keys.filter { $0.hasSuffix("linear_k.bias") || $0.hasSuffix("depthwise_conv.bias") }))
        var worst: Float = 0, floor = 1.0
        for (key, norm) in norms {
            let value = sqrt(try XCTUnwrap(gradients[key], key).square().sum()).item(Float.self), wanted = norm.item(Float.self)
            if let rounding = idle[key]?.item(Float.self) {
                XCTAssertLessThanOrEqual(value, 2 * rounding, key)
                print("fastspeech2 idle \(key) \(value) against \(rounding)")
                continue
            }
            worst = max(worst, abs(value - wanted) / max(wanted, 1e-6))
            XCTAssertEqual(value, wanted, accuracy: 0.01 * wanted + 1e-6, key)
        }
        for (key, reference) in part(record, "g::") where largest(reference) > 1e-7 && idle[key] == nil {
            let agreement = cosine(try XCTUnwrap(gradients[key], key), placed(reference))
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.9999, key)
        }
        print("fastspeech2 loss \(found) against \(expected), gradient cosine \(floor), norm within \(worst)")
    }

    // The recipe's own optimizer, schedule, clipping, and accumulation, and the running statistics the batches leave.
    func testTwoUpdatesMoveTheWeightsAsTheReferenceMovesThem() throws {
        try requireMLXRuntime()
        let record = try record(), net = try network(record)
        let schedule = NFKMLXFastSpeech2.schedule(warmupSteps: 4, width: 384)
        for (step, rate) in try XCTUnwrap(record["rates"]).asType(.float32).asArray(Float.self).enumerated() {
            XCTAssertEqual(schedule.multiplier(step) * NFKMLXFastSpeech2.fineTuningRate, rate, accuracy: 1e-5 * rate)
        }
        let expected = part(record, "trained::"), before = copies(net), batches = try (0 ..< 2).map { try utterances(record, $0) }
        XCTAssertEqual(expected.count, 13)
        try NFKMLXFastSpeech2.fineTune(net, utterances: { batches[$0 % 2] }, warmupSteps: 4, steps: 2, accumulationSteps: 2)
        let after = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, change) in expected {
            let wanted = placed(change), moved = try XCTUnwrap(after[key], key) - (try XCTUnwrap(before[key], key))
            let agreement = cosine(moved, wanted)
            print("fastspeech2 update \(key) cosine \(agreement)")
            XCTAssertGreaterThan(agreement, 0.99, key)
            XCTAssertEqual(largest(moved), largest(wanted), accuracy: 0.05 * largest(wanted), key)
        }
        // The padding's row of the embedding never trains.
        let row = try XCTUnwrap(after["encoder.embed.weight"])[0] - (try XCTUnwrap(before["encoder.embed.weight"]))[0]
        XCTAssertEqual(largest(row), 0)
    }

    func testARecordingsTargetsMatchTheReference() throws {
        try requireMLXRuntime()
        let record = part(try record(), "f::"), directory = try scratchDirectory()
        func floats(_ key: String) throws -> [Float] { try XCTUnwrap(record[key], key).asType(.float32).asArray(Float.self) }
        for name in ["feats", "pitch", "energy"] {
            try archive(count: 1000, sum: try floats("\(name)_sum"), square: try floats("\(name)_sum_square"))
                .write(to: directory.appendingPathComponent("\(name)_stats.npz"))
        }
        let statistics = try NFKMLXFastSpeech2Statistics(directoryURL: directory)
        XCTAssertEqual(statistics.melMean.count, 80)
        let samples = try floats("samples"), durations = try XCTUnwrap(record["durations"]).asArray(Int32.self).map(Int.init)
        XCTAssertEqual(NFKMLXFastSpeech2.frameCount(sampleCount: samples.count), durations.reduce(0, +))
        let made = try NFKMLXFastSpeech2.utterance(tokens: [1, 2, 3, 4, 5], durations: durations, samples: samples,
                                                   pitch: try floats("pitch_hz"), statistics: statistics)
        let mel = try XCTUnwrap(record["feats"]).asType(.float32)
        XCTAssertEqual(made.mel.shape, mel.shape)
        let drift = largest(made.mel - mel)
        print("fastspeech2 features: mel within \(drift)")
        XCTAssertLessThan(drift, 2e-3)
        for (found, wanted) in zip(made.pitch + made.energy, try floats("pitch") + floats("energy")) {
            XCTAssertEqual(found, wanted, accuracy: 1e-4 * max(abs(wanted), 1))
        }
    }

    /// A NumPy archive of `collect_stats`' three arrays, stored without compression as `numpy.savez` stores them.
    private func archive(count: Int64, sum: [Float], square: [Float]) -> Data {
        func numpy(_ descriptor: String, _ shape: String, _ payload: Data) -> Data {
            let header = "{'descr': '\(descriptor)', 'fortran_order': False, 'shape': \(shape), }\n"
            var data = Data([0x93]) + Data("NUMPY".utf8) + Data([1, 0])
            data.append(contentsOf: withUnsafeBytes(of: UInt16(header.utf8.count).littleEndian, Array.init))
            return data + Data(header.utf8) + payload
        }
        func bytes<T>(_ values: [T]) -> Data { values.withUnsafeBytes { Data($0) } }
        let entries = [("count.npy", numpy("<i8", "()", bytes([count]))),
                       ("sum.npy", numpy("<f4", "(\(sum.count),)", bytes(sum))),
                       ("sum_square.npy", numpy("<f4", "(\(square.count),)", bytes(square)))]
        func short(_ value: Int) -> Data { withUnsafeBytes(of: UInt16(value).littleEndian) { Data($0) } }
        func long(_ value: Int) -> Data { withUnsafeBytes(of: UInt32(value).littleEndian) { Data($0) } }
        func joined(_ parts: [Data]) -> Data { Data(parts.joined()) }
        var body = Data(), directory = Data()
        for (name, contents) in entries {
            let title = Data(name.utf8), size = long(contents.count)
            let shared = joined([short(20), short(0), short(0), long(0), long(0), size, size, short(title.count), short(0)])
            let tail = joined([short(0), short(0), short(0), long(0), long(body.count), title])
            directory.append(joined([long(0x0201_4b50), short(20), shared, tail]))
            body.append(joined([long(0x0403_4b50), shared, title, contents]))
        }
        let end = joined([long(0x0605_4b50), long(0), short(3), short(3), long(directory.count), long(body.count), short(0)])
        return body + directory + end
    }

    // MARK: - Targets

    func testAPitchTrackFillsItsSilences() {
        XCTAssertEqual(NFKMLXFastSpeech2.continuousPitch([0, 0, 100, 0, 0, 130, 120, 0]), [100, 100, 100, 110, 120, 130, 120, 120])
        XCTAssertEqual(NFKMLXFastSpeech2.continuousPitch([0, 0]), [0, 0])
    }

    func testAPhonemeSequenceClosesAndAnUnknownSymbolThrows() throws {
        let url = try scratchDirectory().appendingPathComponent("vocab.json")
        try Data(#"{"<unk>": 1, "HH": 2, "OW1": 3, "<sos/eos>": 4}"#.utf8).write(to: url)
        XCTAssertEqual(try NFKMLXFastSpeech2.tokens(phonemes: ["HH", "OW1"], vocabularyURL: url), [2, 3, 4])
        XCTAssertThrowsError(try NFKMLXFastSpeech2.tokens(phonemes: ["ZZ"], vocabularyURL: url))
    }

    func testDurationsThatMissTheRecordingThrow() throws {
        try requireMLXRuntime()
        let statistics = NFKMLXFastSpeech2Statistics(melMean: [Float](repeating: 0, count: 80), melDeviation: [Float](repeating: 1, count: 80),
                                                     pitchMean: 0, pitchDeviation: 1, energyMean: 0, energyDeviation: 1)
        let samples = [Float](repeating: 0.1, count: 2560)
        XCTAssertNoThrow(try NFKMLXFastSpeech2.utterance(tokens: [1, 2], durations: [4, 7], samples: samples, pitch: [], statistics: statistics))
        XCTAssertThrowsError(try NFKMLXFastSpeech2.utterance(tokens: [1, 2], durations: [4, 6], samples: samples, pitch: [],
                                                             statistics: statistics))
    }

    // MARK: - The network

    // The training pass on a network that is not training decodes what inference decodes, given the same durations.
    func testTheTrainingPassFollowsInference() throws {
        try requireMLXRuntime()
        let net = NFKMLXFastSpeech2.makeNet(configuration()), ids = [3, 7, 1, 9]
        let spoken = net.generate(MLXArray(ids.map(Int32.init), [1, 4]))
        var durations = spoken.durations
        if durations.reduce(0, +) == 0 {
            durations = durations.map { _ in 1 }
        }
        let frames = durations.reduce(0, +)
        let batch = NFKFS2TrainingBatch([NFKMLXFastSpeech2Utterance(
            tokens: ids, durations: durations, mel: MLXArray.zeros([frames, 8]),
            pitch: spoken.pitch.reshaped([-1]).asArray(Float.self), energy: spoken.energy.reshaped([-1]).asArray(Float.self))])
        XCTAssertLessThan(largest(net.trainingOutput(batch).after - spoken.mel), 1e-5)
    }

    func testDropoutActsOnlyWhileTheNetworkTrains() throws {
        try requireMLXRuntime()
        let net = NFKMLXFastSpeech2.makeNet(configuration()), batch = NFKFS2TrainingBatch([utterance([3, 7, 1, 9])])
        let plain = net.trainingOutput(batch).after
        net.dropout = .reference
        XCTAssertEqual(largest(net.trainingOutput(batch).after - plain), 0)
        net.train(true)
        let first = net.trainingOutput(batch).after, second = net.trainingOutput(batch).after
        XCTAssertGreaterThan(largest(first - second), 0)
    }

    // MARK: - The recipe

    func testASeededRunRepeatsItsDropout() throws {
        try requireMLXRuntime()
        let net = NFKMLXFastSpeech2.makeNet(configuration())
        net.dropout = .reference
        let start = net.parameters().mapValues { $0 * 1 }
        eval(start)
        let batch = [utterance([3, 7, 1, 9])]
        func loss(_ seed: UInt64) throws -> Float {
            net.update(parameters: start)
            return try NFKMLXFastSpeech2.fineTune(net, utterances: { _ in batch }, warmupSteps: 2, steps: 1, accumulationSteps: 1,
                                                  seed: seed)[0]
        }
        let first = try loss(5)
        XCTAssertEqual(try loss(5), first, accuracy: abs(first) * 1e-5)
        XCTAssertGreaterThan(abs(try loss(6) - first), abs(first) * 1e-3)
    }

    func testARunOverTheDecoderLeavesTheRestAlone() throws {
        try requireMLXRuntime()
        let net = NFKMLXFastSpeech2.makeNet(configuration()), before = copies(net)
        try NFKMLXFastSpeech2.fineTune(net, utterances: { [self] _ in [utterance([3, 7, 1, 9])] }, trainable: .decoder, warmupSteps: 2,
                                       steps: 2, accumulationSteps: 1)
        for (name, value) in net.parameters().flattened() {
            let moved = !arrayEqual(value, try XCTUnwrap(before[name])).item(Bool.self)
            let trains = name.hasPrefix("decoder.") || name.hasPrefix("speech_decoder_postnet.")
            // A bias before a batch normalization has no gradient but rounding.
            guard !name.hasSuffix("depthwise_conv.bias") else { continue }
            XCTAssertEqual(moved, trains, name)
        }
    }

    func testARunLowersTheLossAndReloads() throws {
        try requireMLXRuntime()
        let net = NFKMLXFastSpeech2.makeNet(configuration())
        let known = [[3, 7, 1, 9, 5], [2, 8, 4], [6, 10, 11, 2, 7, 3]].map(utterance)
        let losses = try NFKMLXFastSpeech2.fineTune(net, utterances: { _ in known }, learningRate: 0.2, warmupSteps: 20, steps: 80,
                                                    accumulationSteps: 1)
        XCTAssertEqual(losses.count, 80)
        XCTAssertLessThan(losses.suffix(5).reduce(0, +), 0.6 * losses.prefix(5).reduce(0, +))
        let file = try scratchDirectory().appendingPathComponent("tuned.safetensors")
        try NFKMLXWeights.save(net, to: file)
        let reloaded = NFKMLXFastSpeech2.makeNet(configuration())
        try NFKMLXFastSpeech2.loadWeights(into: reloaded, from: file)
        net.train(false)
        let ids = MLXArray([3, 7, 1, 9, 5] as [Int32], [1, 5])
        XCTAssertEqual(largest(reloaded.generate(ids).mel - net.generate(ids).mel), 0)
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = NFKMLXFastSpeech2.makeNet(configuration()), good = utterance([3, 7, 1, 9])
        var short = good, strange = good
        short.pitch = [1]
        strange.tokens[0] = 40
        XCTAssertThrowsError(try NFKMLXFastSpeech2.fineTune(net, utterances: { _ in [] }, steps: 1))
        XCTAssertThrowsError(try NFKMLXFastSpeech2.fineTune(net, utterances: { _ in [short] }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXFastSpeech2.fineTune(net, utterances: { $0 < 1 ? [good] : [strange] }, steps: 4,
                                                            accumulationSteps: 1, observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("outside the 12"), "\(error)")
        }
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // MARK: - The release

    // The released voice learns three synthesized recordings through Objective-C's entry, and speaks through its backend.
    func testTheReleaseTrainsAndSpeaks() throws {
        try requireMLXRuntime()
        let release = try path("IK_VAL_FASTSPEECH2"), vocoder = try path("IK_VAL_HIFIGAN_LJSPEECH")
        let vocabulary = try path("IK_VOCAB_FASTSPEECH2"), directory = try scratchDirectory()
        for name in ["feats", "pitch", "energy"] {
            // The energy of a sine at 0.2 under ESPnet's window is 62.7, so a mean of 62 puts its target near one.
            let width = name == "feats" ? 80 : 1, center: Float = ["feats": -3, "pitch": 5, "energy": 62][name] ?? 0
            let sum = [Float](repeating: 1000 * center, count: width)
            try archive(count: 1000, sum: sum, square: sum.map { $0 * $0 / 1000 + 500 })
                .write(to: directory.appendingPathComponent("\(name)_stats.npz"))
        }
        let phonemes = [["HH", "AH0", "L", "OW1"], ["W", "ER1", "L", "D"], ["S", "IY1"]]
        let recordings = try phonemes.enumerated().map { index, phonemes -> NFKMLXFastSpeech2Recording in
            let each = 8, frames = each * phonemes.count + 5
            let samples = (0 ..< (frames - 1) * 256).map { 0.2 * sinf(Float($0) * 0.03 * Float(index + 1)) }
            let url = directory.appendingPathComponent("\(index).wav")
            try NFKMLXWaveFile.write(samples: samples, sampleRate: 22_050, to: url)
            let clip = NFKAudioAsset(fileURL: url, durationSeconds: Double(samples.count) / 22_050, sampleRate: 22_050, channelCount: 1)
            let durations = phonemes.map { _ in NSNumber(value: each) } + [5]
            return NFKMLXFastSpeech2Recording(clip: clip, phonemes: phonemes, durations: durations,
                                              pitch: [NSNumber](repeating: 140, count: frames))
        }
        let options = NFKMLXFastSpeech2FineTuneOptions()
        options.steps = 20
        options.batchSize = 3
        options.accumulationSteps = 1
        options.learningRate = 0.02
        options.warmupSteps = 10
        options.usesDropout = false
        let file = directory.appendingPathComponent("tuned.safetensors")
        NFKMLXGPU.resetPeakMemory()
        let losses = try NFKMLXFastSpeech2.fineTune(acousticURL: release, vocabularyURL: vocabulary, statisticsDirectoryURL: directory,
                                                    recordings: recordings, options: options, outputURL: file)
        print("fastspeech2 release: losses \(losses), peak \(NFKMLXGPU.peakMemory >> 20) MiB")
        XCTAssertEqual(losses.count, 20)
        XCTAssertLessThan(try XCTUnwrap(losses.last).floatValue, 0.7 * losses[0].floatValue)
        let voice = try NFKMLXVoice.voice(acousticURL: file, vocoderURL: vocoder, vocabularyURL: vocabulary)
        let backend = NFKMLXFastSpeech2.voiceBackend(voice, phonemizer: NFKMLXVoiceSymbols(voice: voice))
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "HH AH0 L OW1"]))
        let spoken = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        let url = try XCTUnwrap(spoken.fileURL)
        XCTAssertGreaterThan(spoken.durationSeconds, 0)
        try? FileManager.default.removeItem(at: url)
    }
}
