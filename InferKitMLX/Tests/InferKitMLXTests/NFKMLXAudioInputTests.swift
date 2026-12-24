//
//  NFKMLXAudioInputTests.swift
//  InferKitMLXTests
//
//  The reader the batch audio backends share: a file and encoded data read as NFKMLXWaveFile reads them,
//  an AVAudioPCMBuffer reads as the file of its samples, and each failure carries its own code. No test
//  here reaches MLX.
//

import AVFoundation
import InferKit
import XCTest
@testable import InferKitMLX

final class NFKMLXAudioInputTests: XCTestCase {

    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("NFKMLXAudioInputTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: directory)
    }

    // MARK: Fixtures

    private func le<Value: FixedWidthInteger>(_ value: Value) -> [UInt8] {
        withUnsafeBytes(of: value.littleEndian) { Array($0) }
    }

    /// A WAV file around `payload`: format tag 1 is integer PCM, 3 is floating point.
    private func wave(format: UInt16, channels: Int, rate: Int, bits: Int, payload: [UInt8]) -> Data {
        let blockAlign = channels * bits / 8
        let fmt = le(format) + le(UInt16(channels)) + le(UInt32(rate)) + le(UInt32(rate * blockAlign))
            + le(UInt16(blockAlign)) + le(UInt16(bits))
        var body = Array("WAVE".utf8) + Array("fmt ".utf8) + le(UInt32(fmt.count)) + fmt
        body += Array("data".utf8) + le(UInt32(payload.count)) + payload
        return Data(Array("RIFF".utf8) + le(UInt32(body.count)) + body)
    }

    /// Deterministic 16-bit samples that open with both ends of the range.
    private func integers(_ count: Int) -> [Int16] {
        var state: UInt32 = 20_261_223
        let noise = (0 ..< count).map { _ -> Int16 in
            state = state &* 1_664_525 &+ 1_013_904_223
            return Int16(truncatingIfNeeded: state >> 16)
        }
        return [Int16.min, Int16.max, 0, -1] + noise.dropFirst(4)
    }

    private func floats(_ count: Int) -> [Float] {
        integers(count).map { Float($0) / 40000 }
    }

    /// A buffer in a common format holding `samples`, which are interleaved by frame.
    private func buffer<Sample>(_ samples: [Sample], _ commonFormat: AVAudioCommonFormat, rate: Double = 16000,
                                channels: Int, interleaved: Bool) throws -> AVAudioPCMBuffer {
        let format = try XCTUnwrap(AVAudioFormat(commonFormat: commonFormat, sampleRate: rate,
                                                 channels: AVAudioChannelCount(channels), interleaved: interleaved))
        return try buffer(samples, format: format)
    }

    private func buffer<Sample>(_ samples: [Sample], format: AVAudioFormat) throws -> AVAudioPCMBuffer {
        let channels = Int(format.channelCount)
        let frames = samples.count / channels
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(max(frames, 1))))
        buffer.frameLength = AVAudioFrameCount(frames)
        for (plane, memory) in UnsafeMutableAudioBufferListPointer(buffer.mutableAudioBufferList).enumerated() {
            let target = try XCTUnwrap(memory.mData).assumingMemoryBound(to: Sample.self)
            if format.isInterleaved {
                for index in samples.indices { target[index] = samples[index] }
            } else {
                for frame in 0 ..< frames { target[frame] = samples[frame * channels + plane] }
            }
        }
        return buffer
    }

    private func file(_ name: String, _ data: Data) throws -> URL {
        let url = directory.appendingPathComponent(name)
        try data.write(to: url)
        return url
    }

    private func request(_ audio: Any) -> NFKInferenceRequest {
        NFKInferenceRequest(inputs: [NFKInputAudio: audio])
    }

    /// Asserts the read fails in the inference domain with `code`, its description naming `fragment`.
    @discardableResult
    private func assertFails<Value>(_ read: @autoclosure () throws -> Value, code: Int, naming fragment: String,
                                    file: StaticString = #filePath, line: UInt = #line) -> NSError? {
        var caught: NSError?
        XCTAssertThrowsError(try read(), file: file, line: line) { error in
            let error = error as NSError
            caught = error
            XCTAssertEqual(error.domain, NFKInferenceErrorDomain, file: file, line: line)
            XCTAssertEqual(error.code, code, error.localizedDescription, file: file, line: line)
            XCTAssertTrue(error.localizedDescription.contains(fragment), error.localizedDescription, file: file, line: line)
        }
        return caught
    }

    private let missing = NFKInferenceError.error_InferenceMissingInput.rawValue
    private let unsupported = NFKInferenceError.error_InferenceUnsupported.rawValue
    private let unreadable = NFKInferenceError.error_InferenceUnreadableInput.rawValue

    // MARK: Files and encoded data

    func testAnAssetsFileReadsAsTheWaveReaderReadsIt() throws {
        let data = wave(format: 1, channels: 2, rate: 44100, bits: 16, payload: integers(2000).flatMap(le))
        let asset = NFKAudioAsset(fileURL: try file("stereo.wav", data), durationSeconds: 9, sampleRate: 8000, channelCount: 1)
        let clip = try NFKMLXAudioInput.clip(from: request(asset))

        let expected = try XCTUnwrap(NFKMLXWaveFile.readChannels(data))
        XCTAssertEqual(clip.samples, expected.samples)
        XCTAssertEqual(clip.sampleRate, 44100, "the file states the rate, not the asset")
        XCTAssertEqual(clip.channels, 2)
        XCTAssertEqual(clip.frames, 1000)
        XCTAssertEqual(clip.mono, try XCTUnwrap(NFKMLXWaveFile.read(data)).samples)
    }

    func testEncodedDataReadsAsTheWaveReaderReadsIt() throws {
        let sixteen = integers(1200)
        let files = [
            wave(format: 1, channels: 1, rate: 16000, bits: 16, payload: sixteen.flatMap(le)),
            wave(format: 1, channels: 3, rate: 48000, bits: 16, payload: sixteen.flatMap(le)),
            wave(format: 1, channels: 2, rate: 22050, bits: 24, payload: sixteen.flatMap { Array(le(Int32($0) << 8)[0 ..< 3]) }),
            wave(format: 3, channels: 2, rate: 24000, bits: 32, payload: floats(1200).flatMap { le($0.bitPattern) }),
        ]
        for data in files {
            let expected = try XCTUnwrap(NFKMLXWaveFile.readChannels(data))
            for value in [data, NSData(data: data), NSMutableData(data: data)] as [Any] {
                let clip = try NFKMLXAudioInput.clip(from: request(value))
                XCTAssertEqual(clip.samples, expected.samples)
                XCTAssertEqual(clip.sampleRate, expected.sampleRate)
                XCTAssertEqual(clip.channels, expected.channels)
                XCTAssertEqual(clip.mono, try XCTUnwrap(NFKMLXWaveFile.read(data)).samples)
            }
        }
    }

    func testAMonoClipAnswersItsSamplesAndAStereoClipTheirMean() {
        let mono = NFKMLXAudioClip(samples: [0.5, -0.1, 0.25], sampleRate: 16000, channels: 1)
        XCTAssertEqual(mono.mono, [0.5, -0.1, 0.25])
        XCTAssertEqual(mono.frames, 3)
        let stereo = NFKMLXAudioClip(samples: [0.5, -0.1, 0.25, 0.75], sampleRate: 16000, channels: 2)
        XCTAssertEqual(stereo.frames, 2)
        XCTAssertEqual(stereo.mono[0], 0.2, accuracy: 1e-7)
        XCTAssertEqual(stereo.mono[1], 0.5, accuracy: 1e-7)
    }

    // MARK: Buffers

    func testAFloatBufferReadsAsTheFloatFileOfItsSamples() throws {
        let samples = floats(1500)
        for channels in [1, 2] {
            let data = wave(format: 3, channels: channels, rate: 24000, bits: 32, payload: samples.flatMap { le($0.bitPattern) })
            let expected = try NFKMLXAudioInput.clip(of: data)
            XCTAssertEqual(expected.samples, samples)
            for interleaved in [false, true] {
                let value = try buffer(samples, .pcmFormatFloat32, rate: 24000, channels: channels, interleaved: interleaved)
                XCTAssertEqual(try NFKMLXAudioInput.clip(from: request(value)), expected,
                               "\(channels) channels, interleaved \(interleaved)")
            }
        }
    }

    func testAnInt16BufferReadsAsThe16BitFileOfItsSamples() throws {
        let samples = integers(1200)
        for channels in [1, 2] {
            let data = wave(format: 1, channels: channels, rate: 16000, bits: 16, payload: samples.flatMap(le))
            let expected = try NFKMLXAudioInput.clip(of: data)
            XCTAssertEqual(expected.samples.min(), Float(Int16.min) / Float(Int16.max))
            XCTAssertEqual(expected.samples.max(), 1)
            for interleaved in [false, true] {
                let value = try buffer(samples, .pcmFormatInt16, channels: channels, interleaved: interleaved)
                XCTAssertEqual(try NFKMLXAudioInput.clip(of: value), expected,
                               "\(channels) channels, interleaved \(interleaved)")
            }
        }
    }

    func testAnInt32BufferReadsAsThe32BitFileOfItsSamples() throws {
        let samples = integers(800).map { Int32($0) << 16 }
        let data = wave(format: 1, channels: 2, rate: 48000, bits: 32, payload: samples.flatMap(le))
        let expected = try NFKMLXAudioInput.clip(of: data)
        XCTAssertEqual(expected.samples.min(), -1)
        for interleaved in [false, true] {
            let value = try buffer(samples, .pcmFormatInt32, rate: 48000, channels: 2, interleaved: interleaved)
            XCTAssertEqual(try NFKMLXAudioInput.clip(of: value), expected, "interleaved \(interleaved)")
        }
    }

    func testAnAssetHeldInMemoryReadsAsTheFloatFileOfItsSamples() throws {
        let samples = floats(1500)
        for channels in [1, 2] {
            let data = wave(format: 3, channels: channels, rate: 44100, bits: 32, payload: samples.flatMap { le($0.bitPattern) })
            let expected = try NFKMLXAudioInput.clip(of: data)
            let held = samples.withUnsafeBufferPointer { Data(buffer: $0) }
            let asset = NFKAudioAsset(pcmData: held, sampleRate: 44100, channelCount: channels)
            XCTAssertEqual(try NFKMLXAudioInput.clip(from: request(asset)), expected, "\(channels) channels")
            XCTAssertEqual(try NFKMLXAudioInput.clip(of: try asset.fileData()), expected, "the asset's own WAV, \(channels) channels")
        }
    }

    func testAnAssetWhoseSamplesItsFormatDoesNotDescribeIsUnreadable() {
        let held = floats(8).withUnsafeBufferPointer { Data(buffer: $0) }
        for (asset, reason) in [
            (NFKAudioAsset(pcmData: held, sampleRate: 16000, channelCount: 3), "a part of a frame"),
            (NFKAudioAsset(pcmData: held.prefix(30), sampleRate: 16000, channelCount: 1), "a part of a sample"),
            (NFKAudioAsset(pcmData: Data(), sampleRate: 16000, channelCount: 1), "no samples"),
            (NFKAudioAsset(pcmData: held, sampleRate: 0, channelCount: 1), "no rate"),
            (NFKAudioAsset(pcmData: held, sampleRate: 16000, channelCount: 0), "no channels"),
        ] {
            assertFails(try NFKMLXAudioInput.clip(from: request(asset)), code: unreadable, naming: "whole frames")
            XCTAssertThrowsError(try asset.fileData(), reason)
        }
    }

    func testAFloat64BufferNarrowsToItsFloatSamples() throws {
        let samples = floats(600)
        for interleaved in [false, true] {
            let value = try buffer(samples.map(Double.init), .pcmFormatFloat64, rate: 32000, channels: 2, interleaved: interleaved)
            let clip = try NFKMLXAudioInput.clip(of: value)
            XCTAssertEqual(clip.samples, samples)
            XCTAssertEqual(clip.sampleRate, 32000)
            XCTAssertEqual(clip.channels, 2)
        }
    }

    func testABufferInAnotherLinearLayoutConverts() throws {
        var description = AudioStreamBasicDescription(
            mSampleRate: 44100, mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked,
            mBytesPerPacket: 6, mFramesPerPacket: 1, mBytesPerFrame: 6, mChannelsPerFrame: 2, mBitsPerChannel: 24,
            mReserved: 0)
        let format = try XCTUnwrap(AVAudioFormat(streamDescription: &description))
        XCTAssertEqual(format.commonFormat, .otherFormat)
        let samples = integers(400)
        let bytes = samples.flatMap { Array(le(Int32($0) << 8)[0 ..< 3]) }
        let value = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 200))
        value.frameLength = 200
        try XCTUnwrap(value.audioBufferList.pointee.mBuffers.mData).copyMemory(from: bytes, byteCount: bytes.count)

        let clip = try NFKMLXAudioInput.clip(of: value)
        XCTAssertEqual(clip.sampleRate, 44100)
        XCTAssertEqual(clip.channels, 2)
        XCTAssertEqual(clip.samples.count, 400)
        for (sample, integer) in zip(clip.samples, samples) {
            XCTAssertEqual(sample, Float(integer) / 32768, accuracy: 1e-6)
        }
    }

    // MARK: Failures

    func testARequestWithNoAudioIsAMissingInput() throws {
        let empty = NFKInferenceRequest(inputs: [NFKInputPrompt: "a prompt"])
        assertFails(try NFKMLXAudioInput.clip(from: empty), code: missing, naming: "NFKInputAudio")
        assertFails(try NFKMLXAudioInput.clip(from: empty, key: "reference"), code: missing, naming: "\"reference\"")
        XCTAssertNil(try NFKMLXAudioInput.optionalClip(from: empty))
        XCTAssertEqual(try NFKMLXAudioInput.clips(from: empty), [])
    }

    func testAValueOfAnotherTypeIsNamed() throws {
        let url = try file("clip.wav", NFKMLXWaveFile.data(samples: [0.1, 0.2], sampleRate: 16000))
        assertFails(try NFKMLXAudioInput.clip(from: request(url.path)), code: unsupported, naming: "NSString")
        assertFails(try NFKMLXAudioInput.clip(from: request(url)), code: unsupported, naming: "NSURL")
        assertFails(try NFKMLXAudioInput.clip(from: request(NSNumber(value: 16000))), code: unsupported, naming: "NSNumber")
        let list = [NFKAudioAsset(fileURL: url)]
        assertFails(try NFKMLXAudioInput.clip(from: request(list)), code: unsupported, naming: "NSArray")
        assertFails(try NFKMLXAudioInput.optionalClip(from: request(url.path)), code: unsupported, naming: "AVAudioPCMBuffer")
    }

    func testAFileThatCannotBeReadNamesItsURL() throws {
        let none = NFKAudioAsset(fileURL: nil, durationSeconds: 0, sampleRate: 16000, channelCount: 1)
        assertFails(try NFKMLXAudioInput.clip(from: request(none)), code: unreadable, naming: "neither a file URL nor samples")

        let absent = directory.appendingPathComponent("absent.wav")
        let error = try XCTUnwrap(assertFails(try NFKMLXAudioInput.clip(from: request(NFKAudioAsset(fileURL: absent))),
                                              code: unreadable, naming: absent.path))
        XCTAssertEqual(error.userInfo[NSURLErrorKey] as? URL, absent)
        XCTAssertEqual((error.userInfo[NSUnderlyingErrorKey] as? NSError)?.domain, NSCocoaErrorDomain)

        let text = try file("notes.wav", Data("not audio".utf8))
        let undecoded = try XCTUnwrap(assertFails(try NFKMLXAudioInput.clip(from: request(NFKAudioAsset(fileURL: text))),
                                                  code: unreadable, naming: "notes.wav"))
        XCTAssertEqual(undecoded.userInfo[NSURLErrorKey] as? URL, text)
        XCTAssertNil(undecoded.userInfo[NSUnderlyingErrorKey])
    }

    func testDataThatIsNotAudioIsUnreadable() {
        assertFails(try NFKMLXAudioInput.clip(from: request(Data())), code: unreadable, naming: "0 bytes")
        assertFails(try NFKMLXAudioInput.clip(from: request(Data(repeating: 0x5A, count: 4096))), code: unreadable,
                    naming: "AVAudioPCMBuffer")
        let headerOnly = NFKMLXWaveFile.data(samples: [], sampleRate: 16000)
        assertFails(try NFKMLXAudioInput.clip(from: request(headerOnly)), code: unreadable, naming: "NFKInputAudio")
        let headerless = Data((1 ... 1600).flatMap { le(Int16($0)) })
        assertFails(try NFKMLXAudioInput.clip(from: request(headerless)), code: unreadable, naming: "3200 bytes")
    }

    func testABufferWithNoFramesIsUnreadable() throws {
        let value = try buffer([Float](), .pcmFormatFloat32, channels: 1, interleaved: false)
        assertFails(try NFKMLXAudioInput.clip(from: request(value)), code: unreadable, naming: "holds no samples")
    }

    func testTheThreeFailuresCarryDifferentCodes() {
        XCTAssertEqual(Set([missing, unsupported, unreadable]).count, 3)
    }

    // MARK: Several clips

    func testClipsReadTheFirstKeyThenTheArrayInOrder() throws {
        let first = NFKMLXWaveFile.data(samples: [0.5, 0.25], sampleRate: 16000)
        let second = NFKAudioAsset(fileURL: try file("second.wav", NFKMLXWaveFile.data(samples: [-0.5], sampleRate: 8000)))
        let third = try buffer([Float(0.125), 0.75, -0.25], .pcmFormatFloat32, rate: 48000, channels: 1, interleaved: false)

        let all = try NFKMLXAudioInput.clips(from: NFKInferenceRequest(inputs: [NFKInputAudio: first,
                                                                              NFKInputAudios: [second, third] as [Any]]))
        XCTAssertEqual(all.map(\.sampleRate), [16000, 8000, 48000])
        XCTAssertEqual(all.map(\.frames), [2, 1, 3])
        XCTAssertEqual(all[2].samples, [0.125, 0.75, -0.25])

        let rest = try NFKMLXAudioInput.clips(from: NFKInferenceRequest(inputs: [NFKInputAudios: [third, second] as [Any]]))
        XCTAssertEqual(rest.map(\.sampleRate), [48000, 8000])
    }

    func testClipsNameTheArrayKeyInAFailure() {
        let clip = NFKMLXWaveFile.data(samples: [0.5], sampleRate: 16000)
        assertFails(try NFKMLXAudioInput.clips(from: NFKInferenceRequest(inputs: [NFKInputAudios: clip])),
                    code: unsupported, naming: "array of clips")
        let mixed: [Any] = [clip, "clip.wav"]
        assertFails(try NFKMLXAudioInput.clips(from: NFKInferenceRequest(inputs: [NFKInputAudio: clip, NFKInputAudios: mixed])),
                    code: unsupported, naming: "NFKInputAudios holds an NSString")
        let broken: [Any] = [Data(repeating: 1, count: 64)]
        assertFails(try NFKMLXAudioInput.clips(from: NFKInferenceRequest(inputs: [NFKInputAudios: broken])),
                    code: unreadable, naming: "NFKInputAudios")
    }
}
