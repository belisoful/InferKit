//
//  NFKMLXDeepFilterNetTrainingTests.swift
//  InferKitMLXTests
//
//  DeepFilterNet3's fine-tune: the loss, every gradient, the schedules, and the optimizer on the reference's own code
//  (`run_reference.py deepfilternet_loss`, IK_PARITY_DEEPFILTERNET_LOSS), the mixtures, and a train, save, reload round trip
//  through the backend.
//

import InferKit
import MLX
import MLXFFT
import MLXNN
import MLXOptimizers
import XCTest
@testable import InferKitMLX

final class NFKMLXDeepFilterNetTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_231)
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
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("deepfilternet-\(UUID().uuidString)")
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

    /// A steady chord, which a denoiser hears as a hum.
    private func chord(_ count: Int, level: Float = 0.2) -> [Float] {
        (0 ..< count).map { index in
            let time = Float(index) / 48000
            var value: Float = 0
            for pitch in [Float(262), 330, 392] {
                value += sinf(2 * .pi * pitch * time)
            }
            return level * value / 3
        }
    }

    private func hiss(_ count: Int, level: Float = 0.1, seed: UInt64 = 3) -> [Float] {
        var generator = NFKMLXSplitMix64(seed: seed)
        return (0 ..< count).map { _ in Float.random(in: -level ... level, using: &generator) }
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

    private func energy(_ samples: [Float]) -> Double {
        samples.reduce(0) { $0 + Double($1) * Double($1) }
    }

    private func distance(_ a: [Float], _ b: [Float]) -> Double {
        zip(a, b).reduce(0) { $0 + Double($1.0 - $1.1) * Double($1.0 - $1.1) }
    }

    /// The port's name for a reference parameter, with the reference's gradient in the port's layout. The gates' hidden bias
    /// shares its gradient with the input bias, so of `bias_hh` only the candidate's third has a place of its own.
    private func ported(_ name: String, _ value: MLXArray) throws -> (key: String, value: MLXArray) {
        if let range = name.range(of: ".gru.") {
            let base = String(name[..<range.upperBound]), leaf = String(name[range.upperBound...])
            let layer = String(leaf.suffix(1)), kind = String(leaf.dropLast(3))
            let slots = ["weight_ih": "Wx", "weight_hh": "Wh", "bias_ih": "b", "bias_hh": "bhn"]
            let slot = try XCTUnwrap(slots[kind], name)
            let third = value.dim(0) / 3
            return ("\(base)\(layer).\(slot)", slot == "bhn" ? value[(2 * third)...] : value)
        }
        let key = try XCTUnwrap(NFKMLXDeepFilterNetFactory.remapReferenceKey(name), name)
        guard value.ndim == 4 else {
            return (key, value)
        }
        if key.contains(".convt2.conv.") || key.contains(".convt1.conv.") {
            return (key, NFKMLXDeepFilterNetFactory.deconvWeight(value, groups: value.dim(0)))
        }
        return (key, value.transposed(0, 2, 3, 1))
    }

    // MARK: - The reference's step

    func testTheTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try MLX.loadArrays(url: try path("IK_PARITY_DEEPFILTERNET_LOSS"))
        func recorded(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        let net = try NFKMLXDeepFilterNetFactory.network(weightsURL: try path("IK_VAL_DEEPFILTERNET"))
        try NFKMLXDeepFilterNetFactory.freezeHeldState(net)
        let dsp = NFKMLXDeepFilterNetDSP(config: net.config, erbFB: net.erbFB)

        // The features and the spectra, from the waveforms.
        let noisy = try recorded("noisy"), clean = try recorded("clean")
        let batch = (0 ..< 2).map { (noisy: noisy[$0].asArray(Float.self), clean: clean[$0].asArray(Float.self)) }
        let own = try NFKMLXDeepFilterNetFactory.arrays(for: batch, dsp: dsp)
        let inputs = [try recorded("spec"), try recorded("feat_erb").expandedDimensions(axis: 3), try recorded("feat_spec"),
                      try recorded("clean_spec")]
        for (mine, reference) in zip(own, inputs) {
            XCTAssertEqual(mine.shape, reference.shape)
            XCTAssertGreaterThan(cosine(mine, reference), 0.999999)
        }
        let target = NFKDFObjective.snrTarget(noisy: inputs[0], clean: inputs[3])
        XCTAssertLessThan(largest(target - (try recorded("snr_target"))), 1e-3)

        // The step, from the reference's own inputs.
        NFKMLXTrainer.enterTrainingMode(net)
        let (outputs, tree) = valueAndGrad(model: net) { net, arrays in
            let terms = NFKDFObjective.terms(net, arrays, window: dsp.window)
            return [terms.spectral + terms.snr, terms.spectral, terms.enhanced]
        }(net, inputs)
        let flat = Dictionary(uniqueKeysWithValues: tree.flattened())
        eval(outputs + Array(flat.values))
        let loss = outputs[0].item(Float.self), expected = try recorded("loss").item(Float.self)
        XCTAssertEqual(loss, expected, accuracy: 1e-4 * expected)
        XCTAssertEqual(outputs[1].item(Float.self), try recorded("spectral").item(Float.self), accuracy: 1e-4 * expected)
        let forward = cosine(outputs[2], try recorded("enhanced"))
        XCTAssertGreaterThan(forward, 0.99999)
        let waveform = cosine(NFKDFObjective.waveform(try recorded("enhanced"), window: dsp.window), try recorded("waveform"))
        XCTAssertGreaterThan(waveform, 0.999999)

        var trained = Set<String>()
        var floor = 1.0
        for (key, value) in record where key.hasPrefix("n::") {
            let name = String(key.dropFirst(3)), reference = value.item(Float.self)
            if name.contains(".gru.bias_hh") {
                continue
            }
            // The layout does not change a norm; the shape only picks the slot.
            let slot = try ported(name, record["g::\(name)"] ?? MLXArray.zeros([3]))
            trained.insert(slot.key)
            let norm = sqrt(try XCTUnwrap(flat[slot.key], slot.key).square().sum()).item(Float.self)
            XCTAssertEqual(norm, reference, accuracy: 0.01 * reference + 1e-7, slot.key)
        }
        for (key, value) in record where key.hasPrefix("g::") {
            let slot = try ported(String(key.dropFirst(3)), value)
            trained.insert(slot.key)
            let agreement = cosine(try XCTUnwrap(flat[slot.key], slot.key), slot.value)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.999, slot.key)
        }
        XCTAssertEqual(Set(flat.keys), trained, "every parameter the reference trains, and no other")

        // The running statistics the step leaves.
        let state = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, value) in record where key.hasPrefix("s::") {
            let name = try XCTUnwrap(NFKMLXDeepFilterNetFactory.remapReferenceKey(String(key.dropFirst(3))))
            let held = try XCTUnwrap(state[name], name)
            XCTAssertLessThan(largest(held - value), 1e-4 * largest(value) + 1e-6, name)
        }
        print("VALIDATION PARITY deepfilternet-loss: loss \(loss) against \(expected), output cosine \(forward), "
              + "waveform cosine \(waveform), gradient cosine floor \(floor)")
    }

    func testTheSchedulesAndTheOptimizerMatchTheReference() throws {
        try requireMLXRuntime()
        let record = try MLX.loadArrays(url: try path("IK_PARITY_DEEPFILTERNET_LOSS"))
        let rates = try XCTUnwrap(record["rates"]).asArray(Float.self)
        let decays = try XCTUnwrap(record["decays"]).asArray(Float.self)
        let schedule = NFKMLXDeepFilterNetFactory.referenceSchedule(steps: rates.count)
        for step in rates.indices {
            XCTAssertEqual(1e-3 * schedule.multiplier(step), rates[step], accuracy: 1e-9, "the rate at \(step)")
            let decay = Float(NFKMLXDeepFilterNetFactory.referenceWeightDecay(step: step, steps: decays.count))
            XCTAssertEqual(decay, decays[step], accuracy: 1e-8, "the decay at \(step)")
        }

        let layer = Linear(4, 3, bias: false)
        let start = try XCTUnwrap(record["step_start"])
        layer.update(parameters: ModuleParameters.unflattened([("weight", start)]))
        let optimizer = NFKMLXAMSGrad(learningRate: 0.1, weightDecay: { step in
            50 * NFKMLXDeepFilterNetFactory.referenceWeightDecay(step: 60 + step, steps: 120)
        })
        let gradients = try XCTUnwrap(record["step_gradients"]), places = try XCTUnwrap(record["steps"])
        for step in 0 ..< 4 {
            optimizer.update(model: layer, gradients: ModuleParameters.unflattened([("weight", gradients[step])]))
            XCTAssertLessThan(largest(layer.weight - places[step]), 1e-6, "after step \(step)")
        }
    }

    func testTheFilterBanksOfAnUntrainedNetworkAreTheReleases() throws {
        try requireMLXRuntime()
        let release = try NFKMLXDeepFilterNetFactory.network(weightsURL: try path("IK_VAL_DEEPFILTERNET"))
        let fresh = try NFKMLXDeepFilterNetFactory.network(weightsURL: nil)
        XCTAssertLessThan(largest(release.erbFB - fresh.erbFB), 1e-7)
        XCTAssertEqual(largest(release.erbInvFB - fresh.erbInvFB), 0)
    }

    // MARK: - Mixtures

    func testAMixtureHoldsItsRatioAndItsGain() throws {
        let speech = chord(4800), noise = hiss(4800)
        for ratio in [Float(-5), 0, 20] {
            let pair = try NFKMLXDeepFilterNetFactory.mixture(speech: speech, noise: noise, ratio: ratio, gain: -6)
            let added = zip(pair.noisy, pair.clean).map { $0 - $1 }
            XCTAssertEqual(10 * log10(energy(pair.clean) / energy(added)), Double(ratio), accuracy: 0.01)
            XCTAssertEqual(10 * log10(energy(pair.clean) / energy(speech)), -6, accuracy: 0.01)
        }
    }

    func testALoudMixtureIsTurnedDownWithItsSpeech() throws {
        let speech = chord(4800, level: 0.9), noise = hiss(4800, level: 0.9)
        let pair = try NFKMLXDeepFilterNetFactory.mixture(speech: speech, noise: noise, ratio: -5, gain: 6)
        XCTAssertEqual(pair.noisy.map(abs).max() ?? 0, 1, accuracy: 1e-3, "the loudest sample sits at full scale")
        let added = zip(pair.noisy, pair.clean).map { $0 - $1 }
        XCTAssertEqual(10 * log10(energy(pair.clean) / energy(added)), -5, accuracy: 0.01, "and the ratio holds")
    }

    func testAReverberantCopyStaysOutOfTheTarget() throws {
        let speech = chord(4800), room = [Float](repeating: 0, count: 240) + speech.dropLast(240)
        let pair = try NFKMLXDeepFilterNetFactory.mixture(speech: speech, noise: hiss(4800), reverberant: room, ratio: 100)
        XCTAssertLessThan(distance(pair.clean, speech), 1e-8)
        XCTAssertLessThan(distance(pair.noisy, room), 1e-6)
    }

    func testADrawRepeatsWithItsSeed() throws {
        try requireMLXRuntime()
        let speech = chord(96_000), noises = [hiss(700, seed: 1), hiss(60_000, seed: 2)]
        func draw(_ seed: UInt64, ratios: [Float] = [5]) throws -> (noisy: [Float], clean: [Float]) {
            try NFKMLXDeepFilterNetFactory.trainingExample(speech: speech, noises: noises, ratios: ratios, seconds: 0.5, seed: seed)
        }
        let first = try draw(4), again = try draw(4), other = try draw(5)
        XCTAssertEqual(first.noisy.count, 24_000)
        XCTAssertEqual(first.noisy, again.noisy)
        XCTAssertNotEqual(first.noisy, other.noisy)
        let alone = try draw(4, ratios: [-100])
        XCTAssertEqual(energy(alone.clean), 0, "noise alone has silence for its speech")
        XCTAssertGreaterThan(energy(alone.noisy), 0)
        let short = try NFKMLXDeepFilterNetFactory.trainingExample(speech: chord(1000), noises: noises, ratios: [5], seconds: 0.5, seed: 1)
        XCTAssertEqual(short.clean.count, 24_000, "silence follows short speech")
        XCTAssertThrowsError(try NFKMLXDeepFilterNetFactory.trainingExample(speech: speech, noises: [], seed: 1))
    }

    func testEveryDrawIsASoundOfItsLength() throws {
        try requireMLXRuntime()
        let speech = chord(60_000), noises = [hiss(700, seed: 1), hiss(60_000, seed: 2)]
        var room = [Float](repeating: 0, count: 6000)
        (room[100], room[4000]) = (0.9, 0.3)
        var differing = 0
        for seed in 0 ..< 60 as Range<UInt64> {
            func draw(_ rooms: [[Float]]) throws -> (noisy: [Float], clean: [Float]) {
                try NFKMLXDeepFilterNetFactory.trainingExample(speech: speech, noises: noises, rooms: rooms, ratios: [5],
                                                               seconds: 0.5, seed: seed)
            }
            let pair = try draw([room])
            XCTAssertEqual([pair.noisy.count, pair.clean.count], [24_000, 24_000], "seed \(seed)")
            XCTAssertTrue((pair.noisy + pair.clean).allSatisfy { abs($0) <= 1.0001 }, "seed \(seed)")
            XCTAssertGreaterThan(energy(pair.clean), 0, "seed \(seed)")
            differing += try draw([]).noisy == pair.noisy ? 0 : 1
        }
        XCTAssertTrue((3 ... 25).contains(differing), "\(differing) of 60 examples happen in the room")
    }

    // MARK: - What a draw changes

    func testTheFilterFollowsItsDifferenceEquation() {
        let input = hiss(500), forward = (0.3, -0.2), back = (-0.25, 0.35)
        let output = NFKRecordingChanges.filtered(input, forward: forward, back: back)
        var expected = [Double]()
        for index in input.indices {
            func x(_ lag: Int) -> Double { index < lag ? 0 : Double(input[index - lag]) }
            func y(_ lag: Int) -> Double { index < lag ? 0 : expected[index - lag] }
            expected.append(x(0) + forward.0 * x(1) + forward.1 * x(2) - back.0 * y(1) - back.1 * y(2))
        }
        XCTAssertLessThan(zip(output, expected).map { abs(Double($0) - $1) }.max() ?? 1, 1e-6)
    }

    func testAStretchIsChangedAsTheWholeRecordingIs() {
        let recording = hiss(5000).map { $0 + 0.2 }
        let changes = NFKRecordingChanges(centers: true, filter: ((0.3, -0.2), (-0.375, 0.375)))
        let whole = changes(recording, from: 0, count: 5000), stretch = changes(recording, from: 2000, count: 1000)
        XCTAssertLessThan(distance(stretch, Array(whole[2000 ..< 3000])), 1e-5)
        XCTAssertEqual(whole.reduce(0, +) / 5000, 0, accuracy: 1e-3, "the offset is gone")
        let cut = NFKRecordingChanges(ceiling: 0.25)(recording, from: 0, count: 5000)
        XCTAssertEqual(cut.map(abs).max() ?? 0, 0.25 * (recording.map(abs).max() ?? 0), accuracy: 1e-6)
        XCTAssertEqual(NFKRecordingChanges()(recording, from: 4500, count: 1000), Array(recording[4500...]))
    }

    func testAnotherRateStretchesTheRecording() throws {
        try requireMLXRuntime()
        let tone = (0 ..< 48_000).map { sinf(2 * .pi * 1000 * Float($0) / 48_000) * 0.5 }
        for rate in [43_500, 52_500] {
            let changes = NFKRecordingChanges(rate: rate), count = 24_000
            let played = changes(tone, from: 0, count: count)
            XCTAssertEqual(played.count, count, "\(rate)")
            let expected = (0 ..< count).map { sinf(2 * .pi * 1000 * Float($0) / Float(rate)) * 0.5 }
            XCTAssertLessThan(distance(Array(played[500 ..< 23_500]), Array(expected[500 ..< 23_500])), 5e-3, "\(rate)")
        }
    }

    func testSynthesizedNoiseTakesItsColor() throws {
        try requireMLXRuntime()
        for decay in [Float(-2), 0, 1, 2] {
            let noise = NFKColoredNoise.samples(decay: decay, level: 0.4, count: 60_000, seed: 3)
            XCTAssertEqual(noise.map(abs).max() ?? 0, 0.4, accuracy: 1e-4)
            XCTAssertEqual(Array(noise[48_000...]), Array(noise[..<12_000]), "a second repeats")
            let spectrum = abs(MLXFFT.rfft(MLXArray(Array(noise[..<48_000])))).square()
            func power(_ bins: Range<Int>) -> Float { spectrum[bins].mean().item(Float.self) }
            // What the reference raises to the decay at a bin: one at the first, the root of their count at the last.
            func base(_ bin: Float) -> Float { 1 + bin / 24_000 * (Float(24_001).squareRoot() - 1) }
            let measured = log10(power(200 ..< 260) / power(18_000 ..< 22_000))
            XCTAssertEqual(measured, 2 * decay * log10(base(20_000) / base(230)), accuracy: 0.15, "decay \(decay)")
        }
    }

    func testARoomAddsItsReflections() throws {
        try requireMLXRuntime()
        let speech = chord(9600)
        XCTAssertLessThan(distance(try XCTUnwrap(NFKRoom([0.5]))(speech), speech), 1e-5, "a lone impulse is no room")
        var response = [Float](repeating: 0, count: 8000)
        (response[0], response[3000]) = (0.8, 0.6)
        let room = try XCTUnwrap(NFKRoom(response))
        XCTAssertEqual(room.response.count, 3001, "the silence after the last reflection is cut")
        let heard = room(speech)
        let expected = speech.indices.map { 0.8 * speech[$0] + ($0 < 3000 ? 0 : 0.6 * speech[$0 - 3000]) }
        XCTAssertEqual(heard.count, speech.count)
        XCTAssertLessThan(distance(heard, expected), 1e-5)
        let target = room.target(for: speech)
        XCTAssertEqual(energy(target), energy(speech), accuracy: 1e-3 * energy(speech), "at the level of the speech")
        XCTAssertLessThan(distance(target, speech), distance(heard, speech), "and nearer to it")
        XCTAssertNil(NFKRoom([0, 0, 0]))
        XCTAssertNil(NFKRoom([]))
    }

    // MARK: - The objective

    func testTheTrainingWaveformIsTheBackendsOwn() throws {
        try requireMLXRuntime()
        let net = try NFKMLXDeepFilterNetFactory.network(weightsURL: nil)
        let dsp = NFKMLXDeepFilterNetDSP(config: net.config, erbFB: net.erbFB)
        let samples = zip(chord(9600), hiss(9600)).map { $0 + $1 }
        let spectra = dsp.features(samples).spec
        // The reference's transform leaves the waveform √960 below the spectrum's own scale.
        let waveform = NFKDFObjective.waveform(spectra, window: dsp.window)[0] * Float(960).squareRoot()
        XCTAssertEqual(waveform.dim(0), 9600)
        let own = waveform.asArray(Float.self)
        for index in 0 ..< 9120 where abs(own[index] - samples[index]) > 1e-4 {
            return XCTFail("sample \(index): \(own[index]) for \(samples[index])")
        }
    }

    func testSilenceAndAPerfectAnswerCostNothing() throws {
        try requireMLXRuntime()
        let silence = MLXArray.zeros([1, 4800]), sound = MLXArray(chord(4800), [1, 4800])
        let (values, gradients) = valueAndGrad { (arrays: [MLXArray]) in
            [NFKDFObjective.spectral(arrays[0], sound), NFKDFObjective.spectral(arrays[1], silence)]
        }([sound, silence])
        XCTAssertEqual(values[0].item(Float.self), 0)
        XCTAssertEqual(values[1].item(Float.self), 0)
        for gradient in gradients {
            XCTAssertTrue(all(isFinite(gradient)).item(Bool.self), "silence has a gradient")
        }
    }

    // MARK: - Training

    func testARunLeavesTheFilterBanksAndTheUnreadLayerAlone() throws {
        try requireMLXRuntime()
        let net = try NFKMLXDeepFilterNetFactory.network(weightsURL: nil)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 + 0) })
        eval(Array(before.values))
        let pair = try NFKMLXDeepFilterNetFactory.mixture(speech: chord(9600), noise: hiss(9600), ratio: 5)
        try NFKMLXDeepFilterNetFactory.fineTune(net, examples: { _ in [pair] }, steps: 2)
        let held: Set<String> = ["erb_fb", "erb_inv_fb", "df_dec.df_fc_a.weight", "df_dec.df_fc_a.bias"]
        for (key, value) in net.parameters().flattened() {
            let moved = largest(value - (try XCTUnwrap(before[key])))
            XCTAssertEqual(moved > 0, !held.contains(key), key)
        }
    }

    func testAnUnusableBatchIsRefused() throws {
        try requireMLXRuntime()
        let net = try NFKMLXDeepFilterNetFactory.network(weightsURL: nil), sound = chord(4800)
        for batch in [[], [(noisy: chord(480), clean: chord(480))], [(noisy: sound, clean: chord(9600))]] {
            XCTAssertThrowsError(try NFKMLXDeepFilterNetFactory.fineTune(net, examples: { _ in batch }, steps: 1))
        }
        // A batch that fails after the first ends the run.
        var steps = 0
        XCTAssertThrowsError(try NFKMLXDeepFilterNetFactory.fineTune(net, examples: { step in
            step == 0 ? [(noisy: sound, clean: sound)] : []
        }, steps: 3, observer: { _ in steps += 1; return true }))
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    func testARunLowersTheLossAndItsFileReloads() throws {
        try requireMLXRuntime()
        let net = try NFKMLXDeepFilterNetFactory.network(weightsURL: nil)
        let batch = try [Float(0), 10].map { ratio in
            try NFKMLXDeepFilterNetFactory.mixture(speech: chord(9600), noise: hiss(9600), ratio: ratio)
        }
        let losses = try NFKMLXDeepFilterNetFactory.fineTune(net, examples: { _ in batch }, learningRate: 3e-3, steps: 40, seed: 5)
        XCTAssertLessThan(try XCTUnwrap(losses.last), 0.7 * losses[0])

        let file = try scratch().appendingPathComponent("tuned.safetensors")
        try NFKMLXWeights.save(net, to: file)
        let reloaded = try NFKMLXDeepFilterNetFactory.network(weightsURL: file)
        net.train(false)
        XCTAssertEqual(NFKMLXDeepFilterNetBackend.enhance(batch[0].noisy, net: reloaded),
                       NFKMLXDeepFilterNetBackend.enhance(batch[0].noisy, net: net))
    }

    /// The release treats a steady chord as a hum. Trained on clips that keep it, it keeps it.
    func testTheReleaseLearnsToKeepASoundOfItsOwn() throws {
        try requireMLXRuntime()
        let release = try path("IK_VAL_DEEPFILTERNET"), directory = try scratch()
        let music = directory.appendingPathComponent("chord.wav"), noise = directory.appendingPathComponent("hiss.wav")
        try NFKMLXWaveFile.write(samples: chord(96_000), sampleRate: 48_000, to: music)
        try NFKMLXWaveFile.write(samples: hiss(96_000), sampleRate: 48_000, to: noise)
        let options = NFKMLXDeepFilterNetFineTuneOptions()
        options.steps = 80
        options.batchSize = 2
        options.secondsPerExample = 1
        options.learningRate = 1e-3
        let file = directory.appendingPathComponent("tuned.safetensors")
        let losses = try NFKMLXDeepFilterNetFactory.fineTune(weightsURL: release, speechClips: [NFKAudioAsset(fileURL: music)],
                                                             noiseClips: [NFKAudioAsset(fileURL: noise)], options: options,
                                                             outputURL: file)
        XCTAssertEqual(losses.count, 80)

        let speech = chord(96_000)
        let held = try NFKMLXDeepFilterNetFactory.mixture(speech: speech, noise: hiss(96_000, seed: 91), ratio: 5)
        let input = directory.appendingPathComponent("held.wav")
        try NFKMLXWaveFile.write(samples: held.noisy, sampleRate: 48_000, to: input)
        func error(_ weights: URL) throws -> Double {
            let backend = try NFKMLXDeepFilterNetFactory.backend(weightsURL: weights)
            let request = NFKInferenceRequest(inputs: [NFKInputAudio: NFKAudioAsset(fileURL: input)])
            let output = try XCTUnwrap(try backend.runInference(for: request).output(forKey: NFKOutputAudio) as? NFKAudioAsset)
            let url = try XCTUnwrap(output.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            let samples = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: url))).samples
            return distance(samples, held.clean) / energy(held.clean)
        }
        let before = try error(release), after = try error(file)
        print("VALIDATION deepfilternet fine-tune: error \(before) before and \(after) after")
        XCTAssertLessThan(after, 0.5 * before)
    }

    func testPairedClipsTrainFromFiles() throws {
        try requireMLXRuntime()
        let directory = try scratch()
        let start = directory.appendingPathComponent("start.safetensors"), file = directory.appendingPathComponent("tuned.safetensors")
        try NFKMLXWeights.save(try NFKMLXDeepFilterNetFactory.network(weightsURL: nil), to: start)
        let pair = try NFKMLXDeepFilterNetFactory.mixture(speech: chord(24_000), noise: hiss(24_000), ratio: 5)
        let noisy = directory.appendingPathComponent("noisy.wav"), clean = directory.appendingPathComponent("clean.wav")
        try NFKMLXWaveFile.write(samples: pair.noisy, sampleRate: 48_000, to: noisy)
        try NFKMLXWaveFile.write(samples: pair.clean, sampleRate: 48_000, to: clean)
        let options = NFKMLXDeepFilterNetFineTuneOptions()
        options.steps = 2
        options.batchSize = 1
        options.secondsPerExample = 0.25
        func run(_ clips: [URL]) throws -> [NSNumber] {
            try NFKMLXDeepFilterNetFactory.fineTune(weightsURL: start, noisyClips: [NFKAudioAsset(fileURL: noisy)],
                                                    cleanClips: clips.map { NFKAudioAsset(fileURL: $0) }, options: options,
                                                    outputURL: file)
        }
        XCTAssertEqual(try run([clean]).count, 2)
        XCTAssertTrue(try NFKMLXDeepFilterNetFactory.backend(weightsURL: file).isReady)
        XCTAssertThrowsError(try run([]), "a noisy clip has no clean one")
        options.secondsPerExample = 1
        XCTAssertThrowsError(try run([clean]), "the clips are shorter than an example")
    }
}
