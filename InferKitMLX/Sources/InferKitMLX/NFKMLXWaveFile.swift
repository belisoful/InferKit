//
//  NFKMLXWaveFile.swift
//  InferKitMLX
//

import AudioToolbox
import Foundation
import InferKit

/// Writes float samples as a 16-bit PCM WAV file and reads the samples of an audio file. It holds no
/// MLX, so it is tested directly. On write, samples outside `-1...1` clamp; interleave channels for
/// multi-channel audio.
enum NFKMLXWaveFile {

    /// The samples as a WAV file's bytes. A sample that is not a number has no level and is written as
    /// silence; ``write(samples:sampleRate:channels:to:)`` refuses one.
    static func data(samples: [Float], sampleRate: Int, channels: Int = 1) -> Data {
        let bitsPerSample = 16
        let blockAlign = channels * bitsPerSample / 8
        let byteRate = sampleRate * blockAlign
        let dataSize = samples.count * bitsPerSample / 8

        var data = Data()
        data.append(ascii: "RIFF")
        data.append(littleEndian: UInt32(36 + dataSize))
        data.append(ascii: "WAVE")

        data.append(ascii: "fmt ")
        data.append(littleEndian: UInt32(16))                  // PCM fmt chunk size
        data.append(littleEndian: UInt16(1))                   // audioFormat = PCM
        data.append(littleEndian: UInt16(channels))
        data.append(littleEndian: UInt32(sampleRate))
        data.append(littleEndian: UInt32(byteRate))
        data.append(littleEndian: UInt16(blockAlign))
        data.append(littleEndian: UInt16(bitsPerSample))

        data.append(ascii: "data")
        data.append(littleEndian: UInt32(dataSize))
        for sample in samples {
            let clamped = sample.isNaN ? 0 : max(-1, min(1, sample))
            let value = Int16(clamped * Float(Int16.max))
            data.append(littleEndian: UInt16(bitPattern: value))
        }
        return data
    }

    /// Writes the samples to `url` as a WAV file.
    ///
    /// - Throws: `kNFKError_InferenceBackendFailure` when a sample is not a number. That is a failed run,
    ///   and a file of it would play as sound the model did not make.
    static func write(samples: [Float], sampleRate: Int, channels: Int = 1, to url: URL) throws {
        guard !samples.contains(where: \.isNaN) else {
            throw NSError(domain: NFKInferenceErrorDomain,
                          code: NFKInferenceError.error_InferenceBackendFailure.rawValue,
                          userInfo: [NSLocalizedDescriptionKey: "the audio holds samples that are not numbers"])
        }
        try data(samples: samples, sampleRate: sampleRate, channels: channels).write(to: url)
    }

    /// Reads an audio file's samples (`-1...1`), downmixing to mono. Returns nil for data that is not
    /// audio ``readChannels(_:)`` decodes.
    static func read(_ data: Data) -> (samples: [Float], sampleRate: Int)? {
        guard let file = readChannels(data) else { return nil }
        guard file.channels > 1 else { return (file.samples, file.sampleRate) }
        let frames = file.samples.count / file.channels
        let samples = (0 ..< frames).map { frame -> Float in
            var sum: Float = 0
            for channel in 0 ..< file.channels {
                sum += file.samples[frame * file.channels + channel]
            }
            return sum / Float(file.channels)
        }
        return (samples, file.sampleRate)
    }

    /// Reads an audio file's samples (`-1...1`) at the file's own rate with its channels kept,
    /// interleaved frame by frame.
    ///
    /// @discussion A 16-bit PCM WAV file is parsed directly, each sample divided by 32767, which is the
    /// inverse of ``data(samples:sampleRate:channels:)``. Every other format is decoded by Core Audio:
    /// WAV at other sample widths or in floating point, RF64, AIFF, CAF, FLAC, MP3, and AAC in an MPEG-4
    /// container among them. Returns nil for data Core Audio does not read and for a file that holds no
    /// samples.
    static func readChannels(_ data: Data) -> (samples: [Float], sampleRate: Int, channels: Int)? {
        let bytes = [UInt8](data)
        guard let file = pcm16Wave(bytes) ?? decoded(bytes), !file.samples.isEmpty else { return nil }
        return file
    }

    /// Interleaved samples as one array per channel.
    static func planar(_ samples: [Float], channels: Int) -> [[Float]] {
        guard channels > 1 else { return [samples] }
        let frames = samples.count / channels
        return (0 ..< channels).map { channel in (0 ..< frames).map { samples[$0 * channels + channel] } }
    }

    /// One array per channel as interleaved samples, cut to the shortest channel.
    static func interleaved(_ channels: [[Float]]) -> [Float] {
        guard channels.count > 1 else { return channels.first ?? [] }
        let frames = channels.map(\.count).min() ?? 0
        return (0 ..< frames).flatMap { frame in channels.map { $0[frame] } }
    }

    /// A clip's channels as the `count` channels a model takes, converted as Demucs's
    /// `convert_audio_channels` converts them.
    ///
    /// - The clip has `count` channels → unchanged.
    /// - `count` is 1 → the mean of the channels.
    /// - The clip is mono → the channel repeated.
    /// - The clip has more channels → its first `count`.
    /// - The clip has fewer channels and is not mono → nil.
    static func converted(_ channels: [[Float]], to count: Int) -> [[Float]]? {
        guard let first = channels.first, count > 0 else { return nil }
        if channels.count == count { return channels }
        if count == 1 {
            return [first.indices.map { frame in
                channels.reduce(Float(0)) { $0 + $1[frame] } / Float(channels.count)
            }]
        }
        if channels.count == 1 { return [[Float]](repeating: first, count: count) }
        return channels.count > count ? Array(channels[0 ..< count]) : nil
    }

    /// The samples of a WAV file whose format is 16-bit integer PCM, or nil for anything else.
    private static func pcm16Wave(_ bytes: [UInt8]) -> (samples: [Float], sampleRate: Int, channels: Int)? {
        guard bytes.count > 44,
              String(bytes: bytes[0 ..< 4], encoding: .ascii) == "RIFF",
              String(bytes: bytes[8 ..< 12], encoding: .ascii) == "WAVE" else { return nil }

        func u16(_ i: Int) -> Int { Int(bytes[i]) | (Int(bytes[i + 1]) << 8) }
        func u32(_ i: Int) -> Int { u16(i) | (u16(i + 2) << 16) }

        let pcm = 1, extensible = 0xFFFE
        var format = 0, sampleRate = 0, channels = 1, bitsPerSample = 0
        var offset = 12
        var dataStart = -1, dataSize = 0
        while offset + 8 <= bytes.count {
            let id = String(bytes: bytes[offset ..< offset + 4], encoding: .ascii)
            let size = u32(offset + 4)
            if id == "fmt " {
                guard size >= 16, offset + 24 <= bytes.count else { return nil }
                format = u16(offset + 8)
                channels = max(u16(offset + 10), 1)
                sampleRate = u32(offset + 12)
                bitsPerSample = u16(offset + 22)
                if format == extensible {
                    // The extension's sub-format GUID starts with the format tag it stands for.
                    guard size >= 40, offset + 34 <= bytes.count else { return nil }
                    format = u16(offset + 32)
                }
            } else if id == "data" {
                dataStart = offset + 8
                dataSize = min(size, bytes.count - dataStart)
            }
            offset += 8 + size + (size & 1)
        }
        guard dataStart >= 0, format == pcm, bitsPerSample == 16, sampleRate > 0 else { return nil }

        let count = dataSize / (2 * channels) * channels
        let samples = (0 ..< count).map { position -> Float in
            let index = dataStart + position * 2
            let value = Int16(bitPattern: UInt16(bytes[index]) | (UInt16(bytes[index + 1]) << 8))
            return Float(value) / Float(Int16.max)
        }
        return (samples, sampleRate, channels)
    }

    /// The bytes an audio file is decoded from, held for Core Audio's read callbacks.
    private final class Source {
        let bytes: [UInt8]
        init(_ bytes: [UInt8]) { self.bytes = bytes }
    }

    /// The samples Core Audio decodes from an audio file's bytes, at the file's rate and channel count.
    private static func decoded(_ bytes: [UInt8]) -> (samples: [Float], sampleRate: Int, channels: Int)? {
        guard !bytes.isEmpty else { return nil }
        let source = Unmanaged.passRetained(Source(bytes))
        defer { source.release() }

        var opened: AudioFileID?
        let status = AudioFileOpenWithCallbacks(
            source.toOpaque(),
            { client, position, requested, buffer, actual in
                let bytes = Unmanaged<Source>.fromOpaque(client).takeUnretainedValue().bytes
                let start = Int(min(max(position, 0), Int64(bytes.count)))
                let length = min(Int(requested), bytes.count - start)
                if length > 0 {
                    bytes.withUnsafeBytes { buffer.copyMemory(from: $0.baseAddress! + start, byteCount: length) }
                }
                actual.pointee = UInt32(length)
                return noErr
            },
            nil,
            { client in Int64(Unmanaged<Source>.fromOpaque(client).takeUnretainedValue().bytes.count) },
            nil, 0, &opened)
        guard status == noErr, let file = opened else { return nil }
        defer { AudioFileClose(file) }

        var wrapped: ExtAudioFileRef?
        guard ExtAudioFileWrapAudioFileID(file, false, &wrapped) == noErr, let reader = wrapped else { return nil }
        defer { ExtAudioFileDispose(reader) }

        var stored = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        guard ExtAudioFileGetProperty(reader, kExtAudioFileProperty_FileDataFormat, &size, &stored) == noErr,
              stored.mSampleRate > 0, stored.mChannelsPerFrame > 0 else { return nil }

        let channels = Int(stored.mChannelsPerFrame)
        let bytesPerFrame = UInt32(MemoryLayout<Float>.size * channels)
        var client = AudioStreamBasicDescription(
            mSampleRate: stored.mSampleRate, mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked | kAudioFormatFlagsNativeEndian,
            mBytesPerPacket: bytesPerFrame, mFramesPerPacket: 1, mBytesPerFrame: bytesPerFrame,
            mChannelsPerFrame: stored.mChannelsPerFrame, mBitsPerChannel: 32, mReserved: 0)
        guard ExtAudioFileSetProperty(reader, kExtAudioFileProperty_ClientDataFormat, size, &client) == noErr else {
            return nil
        }

        let capacity = 16384
        var chunk = [Float](repeating: 0, count: capacity * channels)
        var samples = [Float]()
        while true {
            var frames = UInt32(capacity)
            let status = chunk.withUnsafeMutableBytes { raw -> OSStatus in
                var list = AudioBufferList(
                    mNumberBuffers: 1,
                    mBuffers: AudioBuffer(mNumberChannels: stored.mChannelsPerFrame,
                                          mDataByteSize: UInt32(raw.count), mData: raw.baseAddress))
                return ExtAudioFileRead(reader, &frames, &list)
            }
            guard status == noErr else { return nil }
            if frames == 0 { break }
            samples.append(contentsOf: chunk[0 ..< Int(frames) * channels])
        }
        return (samples, Int(stored.mSampleRate.rounded()), channels)
    }
}

private extension Data {
    mutating func append(ascii string: String) {
        append(contentsOf: string.utf8)
    }
    mutating func append(littleEndian value: UInt16) {
        append(UInt8(value & 0xff)); append(UInt8((value >> 8) & 0xff))
    }
    mutating func append(littleEndian value: UInt32) {
        for shift in stride(from: 0, to: 32, by: 8) {
            append(UInt8((value >> UInt32(shift)) & 0xff))
        }
    }
}
