//
//  NFKMLXCMGANTests.swift
//  InferKitMLXTests
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXCMGANTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32), y = b.reshaped([-1]).asType(.float32)
        let value = (x * y).sum() / (sqrt((x * x).sum()) * sqrt((y * y).sum()))
        eval(value)
        return Double(value.item(Float.self))
    }

    // The generator keeps the compressed spectrum's shape and produces finite values.
    func testTheGeneratorKeepsTheSpectrumShape() throws {
        try requireMLXRuntime()
        let net = NFKMLXCMGAN.makeNet()
        let compressed = MLXRandom.normal([1, 20, 201, 2])
        let enhanced = net(compressed)
        eval(enhanced)
        XCTAssertEqual(enhanced.shape, [1, 20, 201, 2])
        XCTAssertTrue(enhanced.asArray(Float.self).allSatisfy(\.isFinite))
    }

    // The released checkpoint's names land on the module: every key maps and every mapped shape fits.
    func testTheReleasedKeysMapOntoTheModule() throws {
        try requireMLXRuntime()
        let mapped = ["TSCB_3.freq_conformer.attn.fn.rel_pos_emb.weight", "dense_encoder.dilated_dense.conv4.weight",
                      "mask_decoder.dense_block.prelu2.weight", "dense_encoder.conv_1.2.weight",
                      "TSCB_1.time_conformer.conv.net.4.conv.weight", "complex_decoder.conv.bias"]
            .map { NFKMLXCMGAN.remapReferenceKey($0) }
        XCTAssertEqual(mapped, ["tscb.2.freq_conformer.attn.fn.rel_pos_emb.weight", "dense_encoder.dilated_dense.layers.3.conv.weight",
                                "mask_decoder.dense_block.layers.1.prelu.weight", "dense_encoder.conv_1.2.weight",
                                "tscb.0.time_conformer.conv.net.4.conv.weight", "complex_decoder.conv.bias"])
        XCTAssertNil(NFKMLXCMGAN.remapReferenceKey("TSCB_1.time_conformer.conv.net.5.num_batches_tracked"))
    }

    // `enhance_one_track` keeps a clip within its 16 s cut whole and cuts a longer one into the fewest
    // equal segments past the cut whose count divides 100.
    func testALongClipCutsIntoTheReferencesSegmentCount() {
        let cut = NFKMLXCMGANBackend.referenceCutLength
        XCTAssertEqual(NFKMLXCMGANBackend.segmentCount(paddedLength: cut, cutLength: cut), 1)
        XCTAssertEqual(NFKMLXCMGANBackend.segmentCount(paddedLength: 30 * 16_000, cutLength: cut), 2)
        XCTAssertEqual(NFKMLXCMGANBackend.segmentCount(paddedLength: 33 * 16_000, cutLength: cut), 4)
        XCTAssertEqual(NFKMLXCMGANBackend.segmentCount(paddedLength: 50 * 16_000, cutLength: cut), 4)
        XCTAssertEqual(NFKMLXCMGANBackend.segmentCount(paddedLength: 70 * 16_000, cutLength: cut), 5)
    }

    // No count above 100 divides 100, so a clip past 26 min 40 s takes the fewest segments within the cut.
    // They cover the clip, and each holds whole hops.
    func testAClipOfMoreThanAHundredCutsHasASegmentCount() {
        let cut = NFKMLXCMGANBackend.referenceCutLength
        XCTAssertEqual(NFKMLXCMGANBackend.segmentCount(paddedLength: 100 * cut, cutLength: cut), 100)
        XCTAssertEqual(NFKMLXCMGANBackend.segmentCount(paddedLength: 100 * cut + 100, cutLength: cut), 101)
        for minutes in [27, 30, 60, 600] {
            let padded = minutes * 60 * 16_000
            let count = NFKMLXCMGANBackend.segmentCount(paddedLength: padded, cutLength: cut)
            let length = NFKMLXCMGANBackend.segmentLength(paddedLength: padded, count: count, hopSize: 100)
            XCTAssertEqual(count, (padded + cut - 1) / cut, "\(minutes) minutes")
            XCTAssertGreaterThanOrEqual(count * length, padded, "\(minutes) minutes")
            XCTAssertLessThanOrEqual(length, cut, "\(minutes) minutes")
            XCTAssertEqual(length % 100, 0, "\(minutes) minutes")
        }
        XCTAssertEqual(NFKMLXCMGANBackend.segmentLength(paddedLength: 480_000, count: 2, hopSize: 100), 240_000)
    }

    func testASegmentPastTheClipsEndContinuesWithItsFirstSamples() {
        let clip: [Float] = [1, 2, 3, 4, 5]
        XCTAssertEqual(NFKMLXCMGANBackend.segment(0, of: clip, length: 3), [1, 2, 3])
        XCTAssertEqual(NFKMLXCMGANBackend.segment(1, of: clip, length: 3), [4, 5, 1])
    }

    func testAClipOfMoreThanAHundredCutsComesBackAtItsOwnLength() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXCMGANConfiguration()
        configuration.channels = 4
        configuration.heads = 2
        configuration.blockCount = 1
        let net = NFKMLXCMGAN.makeNet(configuration)
        let clip = (0 ..< 20_250).map { 0.3 * sinf(Float($0) * 0.05) }
        XCTAssertEqual(NFKMLXCMGANBackend.segmentCount(paddedLength: 20_300, cutLength: 200), 102)
        let enhanced = NFKMLXCMGANBackend.enhance(clip, net: net, cutLength: 200)
        eval(enhanced)
        XCTAssertEqual(enhanced.shape, [1, 20_250])
        XCTAssertTrue(enhanced.asArray(Float.self).allSatisfy(\.isFinite))
    }

    // A silent clip has no energy to scale to unit RMS; it keeps a scale of 1 and stays finite.
    func testASilentClipPreparesFinite() {
        let prepared = NFKMLXCMGANBackend.prepared([Float](repeating: 0, count: 1000), configuration: NFKMLXCMGANConfiguration())
        XCTAssertEqual(prepared.scale, 1)
        XCTAssertTrue(prepared.padded.allSatisfy { $0 == 0 })
    }

    // A clip shorter than the padding it needs repeats its own samples, then zeros, up to one hop.
    func testAClipShorterThanItsPaddingRepeatsWhatItHas() {
        let configuration = NFKMLXCMGANConfiguration()
        let clip: [Float] = [1, -1, 1, -1]
        let prepared = NFKMLXCMGANBackend.prepared(clip, configuration: configuration)
        XCTAssertEqual(prepared.padded.count, configuration.hopSize)
        XCTAssertEqual(Array(prepared.padded.prefix(8)), [1, -1, 1, -1, 1, -1, 1, -1])
        XCTAssertTrue(prepared.padded.dropFirst(8).allSatisfy { $0 == 0 })
    }

    // The evaluation path on a clip past a one-second cut, against the reference's own segmenting of it.
    // The whole clip in one pass is the control: it differs from the segmented reference at the cuts.
    func testASegmentedClipMatchesTheReferencesSegmenting() throws {
        try requireMLXRuntime()
        let config = NFKMLXValidationConfig.environment
        guard let recordPath = config["IK_PARITY_CMGAN_SEGMENTS"], let directory = config["IK_VAL_CMGAN"] else {
            throw XCTSkip("set IK_PARITY_CMGAN_SEGMENTS and IK_VAL_CMGAN (run_reference.py cmgan_segments)")
        }
        let record = try loadArrays(url: URL(fileURLWithPath: recordPath))
        let waveform = try XCTUnwrap(record["waveform"]).asArray(Float.self)
        let cut = try XCTUnwrap(record["cut_length"]).item(Int.self)
        let net = NFKMLXCMGAN.makeNet()
        try NFKMLXCMGAN.loadWeights(into: net, from: URL(fileURLWithPath: directory).appendingPathComponent("ckpt"))
        let padded = NFKMLXCMGANBackend.prepared(waveform, configuration: net.configuration).padded
        XCTAssertEqual(NFKMLXCMGANBackend.segmentCount(paddedLength: padded.count, cutLength: cut),
                       try XCTUnwrap(record["segments"]).item(Int.self))
        XCTAssertGreaterThan(NFKMLXCMGANBackend.segmentCount(paddedLength: padded.count, cutLength: cut), 1)

        let reference = try XCTUnwrap(record["output"]).reshaped([1, -1])
        let segmented = NFKMLXCMGANBackend.enhance(waveform, net: net, cutLength: cut)
        let whole = NFKMLXCMGANBackend.enhance(waveform, net: net, cutLength: Int.max)
        eval(segmented, whole)
        XCTAssertEqual(segmented.shape, reference.shape)
        let matched = cosine(segmented, reference), control = cosine(whole, reference)
        print("VALIDATION PARITY cmgan segments: enhanced \(matched), one pass \(control)")
        XCTAssertGreaterThan(matched, 0.999)
        XCTAssertGreaterThan(matched, control)
    }

    // Seam by seam against the released TSCNet on the repository's own noisy clip: the compressed
    // spectrum, the dense encoder, each TSCB, the mask, the complex residual, the final parts, and the
    // enhanced waveform through the whole evaluation path.
    func testCMGANMatchesTheReference() throws {
        try requireMLXRuntime()
        let config = NFKMLXValidationConfig.environment
        guard let recordPath = config["IK_PARITY_CMGAN"], let directory = config["IK_VAL_CMGAN"] else {
            throw XCTSkip("set IK_PARITY_CMGAN and IK_VAL_CMGAN (run_reference.py cmgan)")
        }
        let record = try loadArrays(url: URL(fileURLWithPath: recordPath))
        let waveform = try XCTUnwrap(record["waveform"]).asArray(Float.self)
        let net = NFKMLXCMGAN.makeNet()
        try NFKMLXCMGAN.loadWeights(into: net, from: URL(fileURLWithPath: directory).appendingPathComponent("ckpt"))
        let configuration = net.configuration

        let (padded, scale) = NFKMLXCMGANBackend.prepared(waveform, configuration: configuration)
        XCTAssertEqual(scale, try XCTUnwrap(record["scale"]).item(Float.self), accuracy: 1e-5)
        XCTAssertEqual(padded.count, try XCTUnwrap(record["padded"]).dim(0))
        let compressed = NFKMLXCMGANBackend.compressed(padded, configuration: configuration)
        let referenceCompressed = try XCTUnwrap(record["compressed"]).transposed(1, 2, 0).expandedDimensions(axis: 0)
        eval(compressed)
        XCTAssertEqual(compressed.shape, referenceCompressed.shape)
        var seams = [("compressed", cosine(compressed, referenceCompressed))]

        // The network on the reference's own compressed spectrum, stage by stage.
        let outputs = net.blockOutputs(NFKMLXCMGANNet.encoderInput(referenceCompressed))
        for (name, output) in zip(["encoder", "tscb1", "tscb2", "tscb3", "tscb4"], outputs) {
            let reference = try XCTUnwrap(record[name]).transposed(1, 2, 0).expandedDimensions(axis: 0)
            eval(output)
            XCTAssertEqual(output.shape, reference.shape, name)
            seams.append((name, cosine(output, reference)))
        }
        let (_, mask, residual) = net.stages(referenceCompressed)
        seams.append(("mask", cosine(mask, try XCTUnwrap(record["mask"]).transposed(1, 2, 0).expandedDimensions(axis: 0))))
        seams.append(("complex", cosine(residual, try XCTUnwrap(record["complex"]).transposed(1, 2, 0).expandedDimensions(axis: 0))))
        let final = net(referenceCompressed)
        seams.append(("final_real", cosine(final[0..., 0..., 0..., 0], try XCTUnwrap(record["final_real"])[0])))
        seams.append(("final_imag", cosine(final[0..., 0..., 0..., 1], try XCTUnwrap(record["final_imag"])[0])))

        let enhanced = NFKMLXCMGANBackend.enhance(waveform, net: net)
        let reference = try XCTUnwrap(record["output"]).reshaped([1, -1])
        eval(enhanced)
        XCTAssertEqual(enhanced.shape, reference.shape)
        seams.append(("enhanced", cosine(enhanced, reference)))
        print("VALIDATION PARITY cmgan: " + seams.map { "\($0.0) \($0.1)" }.joined(separator: ", "))
        for (name, value) in seams { XCTAssertGreaterThan(value, 0.999, name) }
    }
}
