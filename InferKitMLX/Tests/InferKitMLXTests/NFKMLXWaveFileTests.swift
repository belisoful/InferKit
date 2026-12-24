//
//  NFKMLXWaveFileTests.swift
//  InferKitMLXTests
//
//  The audio read every backend shares: a 16-bit PCM WAV is parsed directly, and every other format
//  Core Audio reads (WAV at other widths and in floating point, CAF, AAC) is decoded at the file's rate
//  with its channels kept. Data that is not audio reads as nil. No test here reaches MLX.
//

import AVFoundation
import InferKit
import XCTest
@testable import InferKitMLX

final class NFKMLXWaveFileTests: XCTestCase {

    private func le(_ value: Int, _ bytes: Int) -> [UInt8] { (0 ..< bytes).map { UInt8((value >> (8 * $0)) & 0xff) } }

    /// A WAV file around `payload`. `extensible` states the format through WAVE_FORMAT_EXTENSIBLE.
    private func wave(format: Int, channels: Int, rate: Int, bits: Int, payload: [UInt8], extensible: Bool = false) -> Data {
        let blockAlign = channels * bits / 8
        var fmt = le(extensible ? 0xFFFE : format, 2) + le(channels, 2) + le(rate, 4) + le(rate * blockAlign, 4)
            + le(blockAlign, 2) + le(bits, 2)
        if extensible {
            fmt += le(22, 2) + le(bits, 2) + le(0, 4) + le(format, 2)
                + [0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71]
        }
        var body = Array("WAVE".utf8) + Array("fmt ".utf8) + le(fmt.count, 4) + fmt
        body += Array("data".utf8) + le(payload.count, 4) + payload
        return Data(Array("RIFF".utf8) + le(body.count, 4) + body)
    }

    private func pcm(_ samples: [Float], bits: Int) -> [UInt8] {
        let scale = Float(1 << (bits - 1))
        return samples.flatMap { le(Int(($0 * scale).rounded()) & ((1 << bits) - 1), bits / 8) }
    }

    private func float32(_ samples: [Float]) -> [UInt8] { samples.flatMap { le(Int($0.bitPattern), 4) } }

    // MARK: WAV at other widths

    func testA24BitWaveReads() throws {
        let samples: [Float] = [0, 0.25, -0.5, 0.75, -0.125, 0.5]
        let file = try XCTUnwrap(NFKMLXWaveFile.readChannels(
            wave(format: 1, channels: 2, rate: 48000, bits: 24, payload: pcm(samples, bits: 24))))
        XCTAssertEqual(file.sampleRate, 48000)
        XCTAssertEqual(file.channels, 2)
        XCTAssertEqual(file.samples.count, 6)
        for (a, b) in zip(file.samples, samples) { XCTAssertEqual(a, b, accuracy: 1e-6) }
    }

    func testAFloatWaveReads() throws {
        let samples: [Float] = [0, 0.3, -0.7, 0.9]
        let file = try XCTUnwrap(NFKMLXWaveFile.readChannels(
            wave(format: 3, channels: 1, rate: 22050, bits: 32, payload: float32(samples))))
        XCTAssertEqual(file.sampleRate, 22050)
        XCTAssertEqual(file.channels, 1)
        XCTAssertEqual(file.samples, samples)
    }

    func testAnExtensibleWaveReadsAtEitherWidth() throws {
        let samples: [Float] = [0, 0.25, -0.5, 0.75]
        let sixteen = try XCTUnwrap(NFKMLXWaveFile.readChannels(
            wave(format: 1, channels: 1, rate: 44100, bits: 16, payload: pcm(samples, bits: 16), extensible: true)))
        XCTAssertEqual(sixteen.sampleRate, 44100)
        for (a, b) in zip(sixteen.samples, samples) { XCTAssertEqual(a, b, accuracy: 1.0 / 16384) }
        let twentyFour = try XCTUnwrap(NFKMLXWaveFile.readChannels(
            wave(format: 1, channels: 1, rate: 44100, bits: 24, payload: pcm(samples, bits: 24), extensible: true)))
        XCTAssertEqual(twentyFour.samples.count, 4)
        for (a, b) in zip(twentyFour.samples, samples) { XCTAssertEqual(a, b, accuracy: 1e-6) }
    }

    func testReadDownmixesWhatReadChannelsKeeps() throws {
        let data = wave(format: 3, channels: 2, rate: 16000, bits: 32, payload: float32([0.5, -0.1, 0.25, 0.75]))
        XCTAssertEqual(try XCTUnwrap(NFKMLXWaveFile.readChannels(data)).samples, [0.5, -0.1, 0.25, 0.75])
        let mono = try XCTUnwrap(NFKMLXWaveFile.read(data)).samples
        XCTAssertEqual(mono[0], 0.2, accuracy: 1e-6)
        XCTAssertEqual(mono[1], 0.5, accuracy: 1e-6)
    }

    // MARK: Channels

    func testChannelsSplitAndInterleave() {
        let planar = NFKMLXWaveFile.planar([1, 10, 2, 20, 3, 30], channels: 2)
        XCTAssertEqual(planar, [[1, 2, 3], [10, 20, 30]])
        XCTAssertEqual(NFKMLXWaveFile.interleaved(planar), [1, 10, 2, 20, 3, 30])
        XCTAssertEqual(NFKMLXWaveFile.planar([1, 2, 3], channels: 1), [[1, 2, 3]])
        XCTAssertEqual(NFKMLXWaveFile.interleaved([[1, 2, 3], [10, 20]]), [1, 10, 2, 20], "cut to the shortest channel")
    }

    func testChannelsConvertAsDemucsConvertsThem() {
        let stereo: [[Float]] = [[1, 2], [3, 6]]
        XCTAssertEqual(NFKMLXWaveFile.converted(stereo, to: 2), stereo)
        XCTAssertEqual(NFKMLXWaveFile.converted(stereo, to: 1), [[2, 4]], "the mean of the channels")
        XCTAssertEqual(NFKMLXWaveFile.converted([[1, 2]], to: 2), [[1, 2], [1, 2]], "a mono clip repeats")
        XCTAssertEqual(NFKMLXWaveFile.converted(stereo + [[9, 9]], to: 2), stereo, "the first channels of a wider clip")
        XCTAssertNil(NFKMLXWaveFile.converted(stereo, to: 4), "fewer channels than the model takes, and not mono")
        XCTAssertNil(NFKMLXWaveFile.converted([], to: 2))
    }

    // MARK: Other containers

    private func tone(_ frames: Int, rate: Double) -> [Float] {
        (0 ..< frames).map { 0.5 * Float(sin(2 * Double.pi * 440 * Double($0) / rate)) }
    }

    /// Writes a stereo tone through AVAudioFile in the container `settings` name, and returns its bytes.
    private func encoded(_ name: String, settings: [String: Any], frames: Int = 22050, rate: Double = 44100) throws -> Data {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString)-\(name)")
        defer { try? FileManager.default.removeItem(at: url) }
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
        buffer.frameLength = AVAudioFrameCount(frames)
        let wave = tone(frames, rate: rate)
        for channel in 0 ..< 2 {
            for frame in 0 ..< frames { buffer.floatChannelData![channel][frame] = channel == 0 ? wave[frame] : -wave[frame] }
        }
        try autoreleasepool {
            let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            try file.write(from: buffer)
        }
        return try Data(contentsOf: url)
    }

    func testACoreAudioFormatFileReads() throws {
        let data = try encoded("tone.caf", settings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 44100, AVNumberOfChannelsKey: 2,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
        ])
        let file = try XCTUnwrap(NFKMLXWaveFile.readChannels(data))
        XCTAssertEqual(file.sampleRate, 44100)
        XCTAssertEqual(file.channels, 2)
        XCTAssertEqual(file.samples.count, 2 * 22050)
        let wave = tone(22050, rate: 44100)
        for frame in stride(from: 0, to: 22050, by: 97) {
            XCTAssertEqual(file.samples[2 * frame], wave[frame], accuracy: 1e-6)
            XCTAssertEqual(file.samples[2 * frame + 1], -wave[frame], accuracy: 1e-6)
        }
        XCTAssertEqual(try XCTUnwrap(NFKMLXWaveFile.read(data)).samples.map(abs).max() ?? 1, 0, accuracy: 1e-6,
                       "opposite channels cancel in the mono mix")
    }

    func testAnAACFileReads() throws {
        let data = try encoded("tone.m4a", settings: [
            AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 44100, AVNumberOfChannelsKey: 2,
        ])
        let file = try XCTUnwrap(NFKMLXWaveFile.readChannels(data))
        XCTAssertEqual(file.sampleRate, 44100)
        XCTAssertEqual(file.channels, 2)
        let frames = file.samples.count / 2
        XCTAssertEqual(Double(frames), 22050, accuracy: 2048, "the tone's length within the codec's padding")
        let left = (0 ..< frames).map { file.samples[2 * $0] }
        let power = left[4096 ..< 16384].reduce(Float(0)) { $0 + $1 * $1 } / 12288
        XCTAssertEqual(power, 0.125, accuracy: 0.02, "a 0.5-amplitude tone carries a mean square of 0.125")
    }

    // MARK: Samples that are not numbers

    func testASampleThatIsNotANumberHasNoLevel() throws {
        let data = NFKMLXWaveFile.data(samples: [0.5, .nan, -.infinity, .infinity], sampleRate: 16000)
        let samples = try XCTUnwrap(NFKMLXWaveFile.read(data)).samples
        XCTAssertEqual(samples[0], 0.5, accuracy: 1e-4)
        XCTAssertEqual(samples[1], 0)
        XCTAssertEqual(samples[2], -1)
        XCTAssertEqual(samples[3], 1)
    }

    func testWritingSamplesThatAreNotNumbersFailsAndLeavesNoFile() {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("wave-\(UUID().uuidString).wav")
        XCTAssertThrowsError(try NFKMLXWaveFile.write(samples: [0.5, .nan], sampleRate: 16000, to: url)) { error in
            XCTAssertEqual((error as NSError).domain, NFKInferenceErrorDomain)
            XCTAssertEqual((error as NSError).code, NFKInferenceError.error_InferenceBackendFailure.rawValue)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
    }

    // MARK: Refusals

    func testDataThatIsNotAudioReadsAsNil() {
        XCTAssertNil(NFKMLXWaveFile.readChannels(Data()))
        XCTAssertNil(NFKMLXWaveFile.readChannels(Data(repeating: 0x5A, count: 4096)))
        XCTAssertNil(NFKMLXWaveFile.readChannels(NFKMLXWaveFile.data(samples: [], sampleRate: 16000)),
                     "a file with no samples")
        let whole = [UInt8](NFKMLXWaveFile.data(samples: [Float](repeating: 0.1, count: 64), sampleRate: 16000))
        for length in [13, 20, 30, 43] {
            XCTAssertNil(NFKMLXWaveFile.readChannels(Data(whole[0 ..< length])), "a file cut at byte \(length)")
        }
        let cut = Data(Array("RIFF".utf8) + le(36, 4) + Array("WAVE".utf8) + Array("fmt ".utf8) + le(16, 4)
                       + [UInt8](repeating: 0, count: 26))
        XCTAssertNil(NFKMLXWaveFile.readChannels(cut), "a format chunk cut short")
    }
}
