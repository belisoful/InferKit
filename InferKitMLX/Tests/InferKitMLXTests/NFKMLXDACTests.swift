//
//  NFKMLXDACTests.swift
//  InferKitMLXTests
//
//  The Descript Audio Codec. Encode/decode and the backend evaluate MLX arrays, so they skip
//  without a Metal library for MLX (see Tools/mlx-metallib.sh).
//

import AVFoundation
import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXDACTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func net() -> NFKMLXDACNet { NFKMLXDAC.makeNet(.tiny) }

    func testParameterNamesFollowTheModuleLayout() throws {
        try requireMLXRuntime()
        let names = Set(net().parameters().flattened().map(\.0))
        for expected in ["encoder.conv_in.weight", "encoder.blocks.0.conv.weight",
                         "encoder.blocks.0.res_unit1.conv1.weight", "encoder.conv_out.weight",
                         "quantizer.quantizers.0.in_proj.weight", "quantizer.quantizers.0.out_proj.weight",
                         "quantizer.quantizers.0.codebook.weight",
                         "decoder.conv_in.weight", "decoder.blocks.0.conv_t1.conv.weight",
                         "decoder.conv_out.weight"] {
            XCTAssertTrue(names.contains(expected), "missing \(expected)")
        }
    }

    func testEncodeProducesOneCodePerCodebookPerFrameInRange() throws {
        try requireMLXRuntime()
        let codec = try NFKMLXDAC.codec(configuration: .tiny, weightsURL: nil)
        let codes = codec.encode(Self.floats(samples: 4096))               // hop 8 → 512 frames
        XCTAssertEqual(codes.count, NFKMLXDACConfiguration.tiny.codebooks, "one stream per codebook")
        XCTAssertEqual(codes[0].count, 512, "one code per frame")
        for stream in codes {
            for code in stream {
                XCTAssertGreaterThanOrEqual(code, 0)
                XCTAssertLessThan(code, NFKMLXDACConfiguration.tiny.codebookSize, "a code is a codebook index")
            }
        }
    }

    func testDecodeReconstructsAWaveformOfTheExpectedLength() throws {
        try requireMLXRuntime()
        let codec = try NFKMLXDAC.codec(configuration: .tiny, weightsURL: nil)
        let codes = codec.encode(Self.floats(samples: 4096))
        let audio = codec.decode(codes)
        XCTAssertEqual(audio.count, 512 * NFKMLXDACConfiguration.tiny.hopLength, "frames × hop samples")
        for sample in audio {
            XCTAssertGreaterThanOrEqual(sample, -1.0000001)
            XCTAssertLessThanOrEqual(sample, 1.0000001, "tanh keeps the waveform in range")
        }
    }

    func testEncodingIsDeterministic() throws {
        try requireMLXRuntime()
        let codec = try NFKMLXDAC.codec(configuration: .tiny, weightsURL: nil)
        let samples = Self.floats(samples: 2048)
        XCTAssertEqual(codec.encode(samples), codec.encode(samples), "the same clip codes the same way")
    }

    func testTheBackendReconstructsAudio() throws {
        try requireMLXRuntime()
        let backend = try NFKMLXDAC.backend(weightsURL: nil)
        let wave = NFKMLXWaveFile.data(samples: Self.floats(samples: 4096), sampleRate: 44100)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))
        XCTAssertNotNil(result.output(forKey: NFKOutputAudio), "the reconstructed clip is returned")
    }

    // The reference's `forward` returns `audio[..., :length]`. A clip off the hop grid comes back at its
    // own length, without the padding to a whole hop.
    func testTheReconstructionKeepsTheClipsLength() throws {
        try requireMLXRuntime()
        let backend = try NFKMLXDAC.backend(weightsURL: nil)
        let wave = NFKMLXWaveFile.data(samples: Self.floats(samples: 4000), sampleRate: 44100)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        let url = try XCTUnwrap(asset.fileURL)
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertEqual(try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: url))).samples.count, 4000)
        XCTAssertEqual(asset.durationSeconds, 4000.0 / 44100, accuracy: 1e-9)
    }

    // A stereo file comes back stereo, each channel coded and decoded on its own, as the reference's
    // `compress` folds channels into the batch.
    func testTheBackendCodesEachChannelOfAStereoFile() throws {
        try requireMLXRuntime()
        let rate = NFKMLXDACConfiguration.tiny.sampleRate
        let (wave, channels) = try NFKMLXDemucsTests.stereoWave(frames: 4096, sampleRate: rate)
        let net = net()
        let result = try NFKMLXDACBackend(net: net, identifier: "dac-test")
            .runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: wave]))
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        let url = try XCTUnwrap(asset.fileURL)
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertEqual(asset.channelCount, 2)

        let written = try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url)))
        XCTAssertEqual(written.channels, 2)
        let decoded = NFKMLXWaveFile.planar(written.samples, channels: 2)
        for (index, channel) in channels.enumerated() {
            let expected = net.decode(net.encode(channel)).asArray(Float.self)
            XCTAssertLessThan(NFKMLXDemucsTests.worstDifference(decoded[index], expected), 2.0 / 32767, "channel \(index)")
        }
        XCTAssertEqual(asset.durationSeconds, Double(decoded[0].count) / Double(rate), accuracy: 1e-9)
    }

    // The backend reads a buffer of a file's samples as it reads the file: the stereo WAV, its 16-bit
    // integers in an interleaved buffer, and its float samples in a planar buffer reconstruct alike.
    func testABufferOfAFilesSamplesReconstructsAsTheFileDoes() throws {
        try requireMLXRuntime()
        let rate = NFKMLXDACConfiguration.tiny.sampleRate
        let (wave, channels) = try NFKMLXDemucsTests.stereoWave(frames: 4096, sampleRate: rate)
        let frames = channels[0].count

        let integerFormat = try XCTUnwrap(AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: Double(rate),
                                                        channels: 2, interleaved: true))
        let integers = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: integerFormat, frameCapacity: AVAudioFrameCount(frames)))
        integers.frameLength = AVAudioFrameCount(frames)
        _ = wave.suffix(frames * 4).copyBytes(to: UnsafeMutableBufferPointer(start: integers.int16ChannelData![0], count: frames * 2))

        let floatFormat = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: Double(rate), channels: 2))
        let floats = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: floatFormat, frameCapacity: AVAudioFrameCount(frames)))
        floats.frameLength = AVAudioFrameCount(frames)
        for (index, channel) in channels.enumerated() {
            floats.floatChannelData![index].update(from: channel, count: frames)
        }

        let backend = NFKMLXDACBackend(net: net(), identifier: "dac-test")
        func reconstruction(_ audio: Any) throws -> [Float] {
            let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: audio]))
            let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
            let url = try XCTUnwrap(asset.fileURL)
            defer { try? FileManager.default.removeItem(at: url) }
            XCTAssertEqual(asset.channelCount, 2)
            return try XCTUnwrap(NFKMLXWaveFile.readChannels(try Data(contentsOf: url))).samples
        }
        let fromFile = try reconstruction(wave)
        XCTAssertEqual(fromFile.count, frames * 2)
        XCTAssertGreaterThan(fromFile.map(abs).max() ?? 0, 0, "the reconstruction is not silence")
        XCTAssertEqual(try reconstruction(integers), fromFile, "an interleaved 16-bit buffer")
        XCTAssertEqual(try reconstruction(floats), fromFile, "a planar float buffer")
    }

    static func floats(samples: Int) -> [Float] {
        (0 ..< samples).map { sinf(Float($0) * 0.05) * 0.4 }
    }
}
