//
//  NFKMLXVoiceRestoreTests.swift
//  InferKitMLXTests
//
//  VoiceRestore (skirdey/voicerestore, MIT) flow-matching universal speech restorer. The module
//  forward evaluates MLX arrays, so it skips without a Metal library for MLX (see
//  Tools/mlx-metallib.sh). The parity test is gated on the released weights + the recorded oracle
//  (`IK_VAL_VOICERESTORE` + `IK_PARITY_VOICERESTORE`, from `run_reference.py voicerestore`).
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXVoiceRestoreTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func cosine(_ mine: MLXArray, _ reference: MLXArray) -> Float {
        eval(mine)
        let a = mine.asArray(Float.self), b = reference.asArray(Float.self)
        let n = min(a.count, b.count)
        var dot: Float = 0, na: Float = 0, nb: Float = 0
        for i in 0 ..< n { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
        return dot / (sqrtf(na) * sqrtf(nb) + 1e-20)
    }

    /// The module keys the loader targets, after the block-slot and Sequential-wrapper remaps.
    func testParameterNamesFollowTheModuleLayout() throws {
        try requireMLXRuntime()
        let net = NFKMLXVoiceRestoreFactory.makeNet()
        let names = Set(net.parameters().flattened().map(\.0))
        for expected in ["proj_in.weight", "cond_proj.weight", "to_pred.weight",
                         "transformer.registers", "transformer.abs_pos_emb.weight",
                         "transformer.time_cond_mlp.weight", "transformer.final_norm.weight",
                         "transformer.layers.0.gateloop.norm.gamma",
                         "transformer.layers.0.gateloop.to_qkva.weight",
                         "transformer.layers.0.attn.to_q.weight",
                         "transformer.layers.0.attn.to_v_head_gate.weight",
                         "transformer.layers.0.attn_norm.to_gamma.weight",
                         "transformer.layers.0.ff.proj_in.weight",
                         "transformer.layers.0.ff.proj_out.weight",
                         "transformer.layers.10.skip_proj.weight"] {
            XCTAssertTrue(names.contains(expected), "missing \(expected)")
        }
    }

    // `inference_long.py`'s windowing and weighted overlap-add, against the reference functions run with a
    // scripted restore that returns `2 · window + 0.25` cut `shrink` samples short. Each row is a clip length,
    // a window, an overlap, and a shrink; the values sit at the clip's start, inside and past the first
    // window, at its middle, and at its end.
    func testALongClipRestoresInWindowsAsTheReferenceJoinsThem() {
        let cases: [(total: Int, window: Int, overlap: Double, shrink: Int, sum: Double, values: [Float])] = [
            (1000, 200, 0.5, 8, 1235.64745, [0.250000, 0.301979, -0.508924, 0.507105, 0.105979, 1.117648, 1.576018, 0]),
            (1130, 200, 0.5, 0, 1558.31800, [0.250000, 0.301979, -0.508924, 0.146595, 0.105979, 1.404331, 2.409492, 2.409492]),
            (905, 240, 0.25, 16, 1057.92039, [0.250000, 0.301979, 0.210585, -0.292100, 0.193427, 0.582074, 2.431662, 2.996307]),
        ]
        for testCase in cases {
            let clip = (0 ..< testCase.total).map { Float(sin(0.05 * Double($0)) * 0.5 + 0.001 * Double($0)) }
            var windows = 0
            let restored = NFKMLXVoiceRestoreWindows.restored(clip, window: testCase.window, overlap: testCase.overlap) { window in
                XCTAssertEqual(window.count, testCase.window)
                windows += 1
                return window.prefix(testCase.window - testCase.shrink).map { $0 * 2 + 0.25 }
            }
            let total = testCase.total, window = testCase.window, shrink = testCase.shrink
            XCTAssertEqual(restored.count, total)
            XCTAssertEqual(restored.reduce(0) { $0 + Double($1) }, testCase.sum, accuracy: 1e-2, "clip \(total)")
            let picks = [0, 1, window / 2, window - shrink - 1, window, total / 2, total - shrink - 1, total - 1]
            for (pick, expected) in zip(picks, testCase.values) {
                XCTAssertEqual(restored[pick], expected, accuracy: 1e-5, "clip \(total) at \(pick)")
            }
        }
    }

    // `inference_long.py`'s last step divides the restored audio by its largest magnitude, and by 1e-6 when
    // that is smaller.
    func testPeakNormalizationDividesByTheLargestMagnitude() {
        let cases: [(samples: [Float], expected: [Float])] = [
            ([0.2, -0.5, 0.25], [0.4, -1, 0.5]),
            ([1.5, -3, 0], [0.5, -1, 0]),
            ([1e-7, -2e-7], [0.1, -0.2]),
            ([0, 0], [0, 0]),
        ]
        for testCase in cases {
            let normalized = NFKMLXVoiceRestoreWindows.peakNormalized(testCase.samples)
            XCTAssertEqual(normalized.count, testCase.expected.count)
            for (value, expected) in zip(normalized, testCase.expected) {
                XCTAssertEqual(value, expected, accuracy: 1e-6, "\(testCase.samples)")
            }
        }
    }

    // A request that sets the peak normalization gets the restored audio scaled to a peak of 1, as
    // `inference_long.py` writes it. A stand-in restoration step with its own level replaces the network.
    func testThePeakNormalizationParameterScalesTheRestoredAudio() throws {
        try requireMLXRuntime()
        let backend = Self.tinyBackend()
        let wave = NFKMLXWaveFile.data(samples: (0 ..< 600).map { 0.3 * sinf(Float($0) * 0.07) }, sampleRate: 24000)
        let input = try XCTUnwrap(NFKMLXWaveFile.read(wave)).samples
        let request = NFKInferenceRequest(inputs: [NFKInputAudio: wave],
                                          parameters: [NFKMLXVoiceRestoreParameterKey.normalizesPeak: true])
        var received: [Float] = []
        let restored = input.map { 1.7 * $0 + 0.05 }
        let result = try backend.runInference(for: request) { samples in
            received = samples
            return samples.map { 1.7 * $0 + 0.05 }
        }

        XCTAssertEqual(received, input)
        let peak = restored.reduce(0) { max($0, abs($1)) }
        XCTAssertGreaterThan(abs(peak - 1), 1e-3, "the restoration's own level is not a peak of 1")
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        let url = try XCTUnwrap(asset.fileURL)
        defer { try? FileManager.default.removeItem(at: url) }
        let written = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: url))).samples
        XCTAssertEqual(written.count, restored.count)
        let worst = zip(written, restored).map { abs($0 - $1 / peak) }.max() ?? .infinity
        XCTAssertLessThan(worst, 2.0 / 32767)
    }

    /// A backend at a size a test can run: a two-block transformer, a two-stage vocoder, and one midpoint step.
    static func tinyBackend() -> NFKMLXVoiceRestoreBackend {
        let net = NFKMLXVoiceRestoreFactory.makeNet(NFKMLXVoiceRestoreConfiguration(dim: 16, depth: 2, heads: 1, dimHead: 8,
                                                                                     maxSeqLen: 64, numRegisters: 2))
        let vocoder = NFKMLXBigVGANFactory.makeNet(NFKMLXBigVGANConfiguration(upsampleRates: [16, 16], upsampleKernels: [32, 32],
                                                                              initialChannel: 8, resblockKernels: [3],
                                                                              resblockDilations: [[1]]))
        return NFKMLXVoiceRestoreBackend(net: net, vocoder: vocoder, identifier: "voicerestore", steps: 2, cfgStrength: 0.5)
    }

    // The released settings: 5 s windows at 24 kHz, half of each shared with the next.
    func testTheWindowsAreTheScriptsDefaults() {
        XCTAssertEqual(NFKMLXVoiceRestoreWindows.windowSamples, 120_000)
        XCTAssertEqual(NFKMLXVoiceRestoreWindows.overlap, 0.5)
    }

    /// PARITY: the released VoiceRestore transformer against the recorded oracle, seam by seam over the
    /// packed sequence (32 registers + mel frames), then the final velocity.
    func testTransformerParityOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        guard let weightsPath = env["IK_VAL_VOICERESTORE"], let recordPath = env["IK_PARITY_VOICERESTORE"] else {
            throw XCTSkip("set IK_VAL_VOICERESTORE (weights) and IK_PARITY_VOICERESTORE (oracle record)")
        }
        let net = NFKMLXVoiceRestoreFactory.makeNet()
        try NFKMLXVoiceRestoreFactory.loadWeights(into: net, from: URL(fileURLWithPath: weightsPath))
        let r = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: recordPath)).arrays

        let n = r["x_t"]!.dim(0)
        let xT = r["x_t"]!.reshaped([1, n, 100])
        let cond = r["cond"]!.reshaped([1, n, 100])
        let t = r["t"]!                                                    // [1]

        func report(_ name: String, _ value: Float) {
            XCTAssertGreaterThan(value, 0.9999, "seam \(name) diverges (cosine \(value))")
        }

        // Pre-transformer additive condition.
        let xIn = net.projIn(xT) + net.condProj(cond)
        report("x_in", cosine(xIn[0], r["x_in"]!))

        // Replicate the transformer forward with per-seam capture over the packed sequence
        // (32 register tokens + the mel frames).
        let tf = net.transformer
        let condEmb = silu(tf.timeLinear(t.reshaped([1, 1])))              // [1, dim]
        let positions = MLXArray((0 ..< n).map { Int32($0) })
        let rr = tf.config.numRegisters
        let regs = broadcast(tf.registers.expandedDimensions(axis: 0), to: [1, rr, tf.config.dim])
        var x = concatenated([regs, xIn + tf.absPosEmb(positions)], axis: 1)   // [1, R+N, dim]

        var skips = [MLXArray]()
        for (i, block) in tf.layers.enumerated() {
            if i < tf.half {
                skips.append(x)
            } else {
                x = block.skipProj!(concatenated([x, skips.removeLast()], axis: -1))
            }
            let glOut = block.gateloop(x)
            if i == 0 || i == 19 { report("gl\(i)", cosine(glOut[0], r["gl\(i)"]!)) }
            x = glOut + x
            let attnOut = block.attn(block.attnNorm(x, cond: condEmb))
            report("attn\(i)", cosine(attnOut[0], r["attn\(i)"]!))
            x = x + block.attnGate(attnOut, cond: condEmb)
            let ffOut = block.ff(block.ffNorm(x, cond: condEmb))
            if i == 0 || i == 19 { report("ff\(i)", cosine(ffOut[0], r["ff\(i)"]!)) }
            x = x + block.ffGate(ffOut, cond: condEmb)
        }
        let velocity = net.toPred(tf.finalNorm(x)[0..., tf.config.numRegisters..., 0...])
        report("velocity", cosine(velocity[0], r["output"]!))

        // The whole net (public API) reproduces the same velocity.
        let full = net(xT, times: t, cond: cond)
        report("velocity_full", cosine(full[0], r["output"]!))
    }

    /// PARITY: the released BigVGAN vocoder against the recorded oracle (mel → waveform), including the
    /// anti-aliased SnakeBeta activations and the kaiser-sinc resamplings this port recomputes.
    func testBigVGANParityOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        guard let weightsPath = env["IK_VAL_BIGVGAN"], let recordPath = env["IK_PARITY_BIGVGAN"] else {
            throw XCTSkip("set IK_VAL_BIGVGAN (weights) and IK_PARITY_BIGVGAN (oracle record)")
        }
        let net = NFKMLXBigVGANFactory.makeNet()
        try net.loadWeights(from: URL(fileURLWithPath: weightsPath))
        let r = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: recordPath)).arrays

        let melNCL = r["mel"]!                                             // [100, T]
        let mel = melNCL.transposed(1, 0).expandedDimensions(axis: 0)      // [1, T, 100]
        func report(_ name: String, _ value: Float) {
            XCTAssertGreaterThan(value, 0.9999, "BigVGAN \(name) diverges (cosine \(value))")
        }
        let wav = net(mel)                                                 // [1, T·256, 1]
        report("waveform", cosine(wav[0][0..., 0], r["output"]!))
    }

    /// PARITY end to end: the BigVGAN mel front end, the CFM midpoint sampler seeded with the reference's
    /// `y0`, and the vocoder — the restored mel and the restored waveform against the recorded oracle.
    func testEndToEndParityOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        guard let vrPath = env["IK_VAL_VOICERESTORE"], let bvPath = env["IK_VAL_BIGVGAN"],
              let recordPath = env["IK_PARITY_VOICERESTORE_E2E"] else {
            throw XCTSkip("set IK_VAL_VOICERESTORE, IK_VAL_BIGVGAN and IK_PARITY_VOICERESTORE_E2E")
        }
        let net = NFKMLXVoiceRestoreFactory.makeNet()
        try NFKMLXVoiceRestoreFactory.loadWeights(into: net, from: URL(fileURLWithPath: vrPath))
        let vocoder = NFKMLXBigVGANFactory.makeNet()
        try vocoder.loadWeights(from: URL(fileURLWithPath: bvPath))
        let r = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: recordPath)).arrays
        func report(_ name: String, _ value: Float) {
            XCTAssertGreaterThan(value, 0.9999, "e2e \(name) diverges (cosine \(value))")
        }

        // Mel front end.
        let audio = r["audio"]!.asArray(Float.self)
        let mel = NFKMLXVoiceRestoreMel()(audio)                          // [1, T, 100]
        report("mel", cosine(mel[0], r["mel"]!.transposed(1, 0)))

        // CFM sampler seeded with the reference y0 (8 steps, cfg 0.5), then the vocoder.
        let processed = r["processed"]!.expandedDimensions(axis: 0)       // [1, T, 100]
        let y0 = r["y0"]!.expandedDimensions(axis: 0)
        let restored = NFKMLXVoiceRestoreSampler.sample(net, processed: processed, steps: 8, cfgStrength: 0.5, noise: y0)
        report("restored", cosine(restored[0], r["restored"]!))
        let wav = vocoder(restored)                                       // [1, T·256, 1]
        report("waveform", cosine(wav[0][0..., 0], r["output"]!))
    }
}
