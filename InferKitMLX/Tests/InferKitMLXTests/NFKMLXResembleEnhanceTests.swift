//
//  NFKMLXResembleEnhanceTests.swift
//  InferKitMLXTests
//
//  Resemble Enhance (resemble-ai, MIT) general speech restorer. The five networks evaluate MLX
//  arrays, so these tests skip without a Metal library for MLX (see Tools/mlx-metallib.sh). Parity
//  is gated on the released enhancer_stage2 checkpoint + the recorded oracles: set IK_VAL_REENHANCE
//  to the checkpoint (`mp_rank_00_model_states.pt`) and IK_PARITY_REENHANCE to the directory
//  holding the `reenhance_*.safetensors` records (`run_reference.py reenhance_*`).
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXResembleEnhanceTests: XCTestCase {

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

    /// `[C, T]` record tensor → `[1, T, C]` NLC.
    private func nlc(_ r: MLXArray) -> MLXArray { r.transposed(1, 0).expandedDimensions(axis: 0) }

    private func load() throws -> (NFKMLXResembleEnhance, String) {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        guard let weights = env["IK_VAL_REENHANCE"], let records = env["IK_PARITY_REENHANCE"] else {
            throw XCTSkip("set IK_VAL_REENHANCE (checkpoint) and IK_PARITY_REENHANCE (records dir)")
        }
        let net = NFKMLXResembleEnhanceFactory.makeNet()
        try NFKMLXResembleEnhanceFactory.loadWeights(into: net, from: URL(fileURLWithPath: weights))
        return (net, records)
    }

    private func record(_ dir: String, _ mode: String) throws -> [String: MLXArray] {
        try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: "\(dir)/reenhance_\(mode).safetensors")).arrays
    }

    /// PARITY: the mel front end (torchaudio magnitude mel + preemphasis + amp-to-db + headroom normalize).
    func testMelParity() throws {
        let (net, dir) = try load()
        let r = try record(dir, "mel")
        let mel = net.mel(r["wav"]!.asArray(Float.self))                    // [1, frames, 128]
        XCTAssertGreaterThan(cosine(mel[0], r["output"]!.transposed(1, 0)), 0.9999)
    }

    /// PARITY: the IRMAE autoencoder, encode then decode.
    func testIRMAEParity() throws {
        let (net, dir) = try load()
        let r = try record(dir, "irmae")
        let z = net.irmae.encode(nlc(r["x"]!))                             // [1, t, 64]
        XCTAssertGreaterThan(cosine(z[0], r["z"]!.transposed(1, 0)), 0.9999)
        let h = net.irmae.decode(z)
        XCTAssertGreaterThan(cosine(h[0], r["output"]!.transposed(1, 0)), 0.9999)
    }

    /// PARITY: the CFM velocity net (WaveNet) at a fixed seam, and the exponential-decay midpoint sampler.
    func testCFMParity() throws {
        let (net, dir) = try load()
        let r = try record(dir, "cfm")
        let v = net.cfm.velocity(psiT: nlc(r["psit"]!), t: 0.5, condition: nlc(r["x"]!))
        XCTAssertGreaterThan(cosine(v[0], r["v"]!.transposed(1, 0)), 0.9999)
        let psi1 = net.cfm.sample(condition: nlc(r["x"]!), psi0: nlc(r["psi0"]!), nfe: 32)
        XCTAssertGreaterThan(cosine(psi1[0], r["output"]!.transposed(1, 0)), 0.9999)
    }

    /// PARITY: the UnivNet location-variable-convolution vocoder, features + a recorded noise → waveform.
    func testUnivNetParity() throws {
        let (net, dir) = try load()
        let r = try record(dir, "univnet")
        let wav = net.vocoder(nlc(r["x"]!), noise: nlc(r["z"]!), npad: 10)  // [1, samples, 1]
        XCTAssertGreaterThan(cosine(wav[0][0..., 0], r["output"]!), 0.999)
    }

    /// PARITY: the stage-1 STFT-mask denoiser, a mixed waveform → a cleaned waveform.
    func testDenoiserParity() throws {
        let (net, dir) = try load()
        let r = try record(dir, "denoiser")
        let out = net.denoiser(r["wav"]!)                                  // [samples]
        XCTAssertGreaterThan(cosine(out, r["output"]!), 0.999)
    }

    // `inference_chunk`: the network reads the chunk at a peak of 1, its output is cut to the chunk's
    // length, and the chunk's peak is multiplied back.
    func testAChunkComesBackAtItsOwnLevelAndLength() {
        let chunk: [Float] = [0.1, -0.25, 0.2, 0.05]
        var seen: [Float] = []
        let enhanced = NFKMLXResembleChunks.enhancedChunk(chunk) { normalized in
            seen = normalized
            return normalized.map { $0 * 0.5 } + [9, 9, 9]
        }
        XCTAssertEqual(seen, [0.4, -1, 0.8, 0.2])
        XCTAssertEqual(enhanced.count, 4)
        for (value, expected) in zip(enhanced, [Float(0.05), -0.125, 0.1, 0.025]) {
            XCTAssertEqual(value, expected, accuracy: 1e-7)
        }
    }

    // A clip within one chunk returns at its own length and level.
    func testAShortClipKeepsItsLengthAndLevel() {
        let clip = (0 ..< 1000).map { 0.3 * sinf(Float($0) * 0.02) }
        let enhanced = NFKMLXResembleChunks.enhanced(clip) { $0 + [Float](repeating: 0, count: 441) }
        XCTAssertEqual(enhanced.count, clip.count)
        for (value, expected) in zip(enhanced, clip) {
            XCTAssertEqual(value, expected, accuracy: 1e-6)
        }
    }

    /// A tone gated on and off at two periods, so its log-mel frames change from one 5 ms step to the next.
    private static func tone(_ count: Int) -> [Float] {
        (0 ..< count).map { index in
            let i = Double(index)
            let first: Double = index % 1300 < 400 ? 1 : 0
            let second: Double = index % 1700 < 300 ? 0.7 : 0
            return Float(0.3 * sin(0.3 * i) * (0.05 + first + second) + 0.1 * sin(1.1 * i + 1))
        }
    }

    // `compute_offset` against the reference at 16 kHz: a second region starting `shift` samples before the
    // first is found at that shift, to the 5 ms (80-sample) resolution of its log-mel frames.
    func testTheOffsetFindsTheShiftBetweenTwoRegions() throws {
        try requireMLXRuntime()
        let tone = Self.tone(20_000)
        let base = 6_000
        for (shift, expected) in [(0, 0), (80, 80), (240, 240), (-160, -160), (20, 0), (-20, 0)] {
            let first = Array(tone[base ..< base + 4_000])
            let second = Array(tone[(base - shift) ..< (base - shift + 4_000)])
            XCTAssertEqual(NFKMLXResembleChunks.offset(first, second, sampleRate: 16_000), expected, "shift \(shift)")
        }
    }

    // `merge_chunks` against the reference at 16 kHz: three 1 s chunks sharing a quarter second, each at its
    // own gain, the last short, joined by the aligned crossfade.
    func testChunksMergeAsTheReferenceMergesThem() throws {
        try requireMLXRuntime()
        let chunkLength = 16_000, hop = 12_000, total = 2 * hop + 3_000
        let signal = Self.tone(total)
        let chunks = stride(from: 0, to: total, by: hop).enumerated().map { index, start in
            signal[start ..< min(start + chunkLength, total)].map { $0 * (1 + 0.1 * Float(index)) }
        }
        XCTAssertEqual(chunks.count, 3)
        let merged = NFKMLXResembleChunks.merged(chunks, chunkLength: chunkLength, hop: hop, sampleRate: 16_000, length: total)
        XCTAssertEqual(merged.count, total)
        XCTAssertEqual(merged.reduce(0) { $0 + Double($1) }, 3.38618, accuracy: 1e-3)
        let picks = [0, hop - 1, hop, hop + 100, hop + 2_000, hop + 3_999, chunkLength, 2 * hop + 10, 2 * hop + 2_000, total - 1]
        let expected: [Float] = [0.084147, -0.369005, -0.134827, -0.231396, 0.087875, -0.139990, 0.101461, 0.088994, 0.033396, 0.119971]
        for (pick, value) in zip(picks, expected) {
            XCTAssertEqual(merged[pick], value, accuracy: 1e-5, "at \(pick)")
        }
    }

    /// PARITY end to end: the full enhance path (denoiser blend, LCFM prior + sampler, vocoder) with the
    /// recorded noises, and the final waveform.
    func testEndToEndParity() throws {
        let (net, dir) = try load()
        let r = try record(dir, "e2e")
        let out = net.enhance(r["wav"]!.asArray(Float.self), lambd: 0.5, tau: 0.5, nfe: 32,
                              tauNoise: nlc(r["tau_noise"]!), vocoderNoise: nlc(r["voc_z"]!))
        XCTAssertGreaterThan(cosine(out[0][0..., 0], r["output"]!), 0.999)
    }
}
