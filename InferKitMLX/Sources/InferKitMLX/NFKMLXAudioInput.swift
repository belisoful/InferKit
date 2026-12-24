//
//  NFKMLXAudioInput.swift
//  InferKitMLX
//
//  The audio a batch backend reads from a request, in every form the audio keys carry it.
//
//  Introduced in InferKit 0.4.0.
//

import AVFoundation
import Foundation
import InferKit

/// One clip read from a request: samples in `-1...1`, interleaved frame by frame, at the clip's own rate
/// with its channels kept.
struct NFKMLXAudioClip: Equatable {
    let samples: [Float]
    let sampleRate: Int
    let channels: Int

    var frames: Int { samples.count / channels }

    /// The mean of the channels, frame by frame, as ``NFKMLXWaveFile/read(_:)`` mixes a file down. A
    /// mono clip answers its samples.
    var mono: [Float] {
        guard channels > 1 else { return samples }
        return (0 ..< frames).map { frame -> Float in
            var sum: Float = 0
            for channel in 0 ..< channels {
                sum += samples[frame * channels + channel]
            }
            return sum / Float(channels)
        }
    }
}

/// Reads the audio under `NFKInputAudio` and `NFKInputAudios`.
///
/// @discussion A value is read by its type:
///
/// - `NFKAudioAsset` → the file at its `fileURL`. The file states the rate and the channel count; the
///   asset's own figures are not read. An asset that holds its samples in `pcmData` gives those samples
///   at its `sampleRate` and `channelCount`.
/// - `Data` → an encoded audio file, in any format ``NFKMLXWaveFile/readChannels(_:)`` decodes.
/// - `AVAudioPCMBuffer` → the samples it holds, at its format's rate and channel count, interleaved or
///   planar. Float32 samples are taken as they are, float64 samples are narrowed, and an integer sample is
///   divided by its full scale. Any other linear PCM layout is converted by `AVAudioConverter`.
///
/// Samples with no header travel in an `AVAudioPCMBuffer` or in an `NFKAudioAsset` built from them, each
/// of which states their format. `Data` is always an encoded file.
///
/// A 16-bit integer sample is divided by 32767, as the 16-bit WAV reader divides it, so a buffer of a
/// file's samples reads as the file reads.
///
/// Every failure is an `NSError` in `NFKInferenceErrorDomain`:
///
/// - No value under the key → `kNFKError_InferenceMissingInput`.
/// - A value of another type → `kNFKError_InferenceUnsupported`, naming the type.
/// - A file, data, or buffer that yields no samples → `kNFKError_InferenceUnreadableInput`, naming what was
///   read. A file that cannot be opened carries the URL under `NSURLErrorKey` and the read's error under
///   `NSUnderlyingErrorKey`.
enum NFKMLXAudioInput {

    /// The clip under `key` with its channels averaged, and its rate.
    static func mono(from request: NFKInferenceRequest, key: String = NFKInputAudio) throws -> (samples: [Float], sampleRate: Int) {
        let clip = try clip(from: request, key: key)
        return (clip.mono, clip.sampleRate)
    }

    /// The error of a request that carries no audio where a backend needs it, described by `reason`.
    static func missingInput(_ reason: String) -> NSError {
        failure(.error_InferenceMissingInput, reason)
    }

    /// The clip under `key`.
    static func clip(from request: NFKInferenceRequest, key: String = NFKInputAudio) throws -> NFKMLXAudioClip {
        guard let value = request.input(forKey: key) else {
            throw missingInput("no audio is set under \(name(key))")
        }
        return try clip(of: value, key: key)
    }

    /// The clip under `key`, or nil where the request carries nothing there.
    static func optionalClip(from request: NFKInferenceRequest, key: String = NFKInputAudio) throws -> NFKMLXAudioClip? {
        try request.input(forKey: key).map { try clip(of: $0, key: key) }
    }

    /// The clip under `NFKInputAudio`, then each clip of the array under `NFKInputAudios`, in order. A
    /// request that carries neither answers no clips.
    static func clips(from request: NFKInferenceRequest) throws -> [NFKMLXAudioClip] {
        var clips = [NFKMLXAudioClip]()
        if let first = try optionalClip(from: request) {
            clips.append(first)
        }
        guard let more = request.input(forKey: NFKInputAudios) else { return clips }
        guard let list = more as? [Any] else {
            throw failure(.error_InferenceUnsupported, "\(name(NFKInputAudios)) holds \(typeName(more)); "
                + "the key takes an array of clips, and one clip goes under \(name(NFKInputAudio))")
        }
        return try clips + list.map { try clip(of: $0, key: NFKInputAudios) }
    }

    /// The clip a value of one of the audio keys carries. `key` names the value's key in an error.
    static func clip(of value: Any, key: String = NFKInputAudio) throws -> NFKMLXAudioClip {
        if let asset = value as? NFKAudioAsset {
            return try clip(of: asset, key: key)
        }
        if let data = value as? Data {
            return try clip(decoding: data, from: "the data under \(name(key))")
        }
        if let buffer = value as? AVAudioPCMBuffer {
            return try clip(of: buffer, key: key)
        }
        throw failure(.error_InferenceUnsupported, "\(name(key)) holds \(typeName(value)); the key takes an "
            + "NFKAudioAsset, NSData holding an audio file, or an AVAudioPCMBuffer")
    }

    // MARK: Files

    private static func clip(of asset: NFKAudioAsset, key: String) throws -> NFKMLXAudioClip {
        if let samples = asset.pcmData {
            return try clip(of: samples, sampleRate: asset.sampleRate, channels: asset.channelCount, key: key)
        }
        guard let url = asset.fileURL else {
            throw unreadable("the NFKAudioAsset under \(name(key)) has neither a file URL nor samples")
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw unreadable("the file under \(name(key)) cannot be read: \(url.path)",
                             userInfo: [NSURLErrorKey: url, NSUnderlyingErrorKey: error as NSError])
        }
        return try clip(decoding: data, from: "the file under \(name(key)) (\(url.lastPathComponent))",
                        userInfo: [NSURLErrorKey: url])
    }

    private static func clip(decoding data: Data, from source: String, userInfo: [String: Any] = [:]) throws -> NFKMLXAudioClip {
        guard let file = NFKMLXWaveFile.readChannels(data) else {
            throw unreadable("\(source) is not an audio file that holds samples (\(data.count) bytes); samples with no "
                + "header travel in an AVAudioPCMBuffer or an NFKAudioAsset built from them", userInfo: userInfo)
        }
        return NFKMLXAudioClip(samples: file.samples, sampleRate: file.sampleRate, channels: file.channels)
    }

    /// The clip an asset holds in memory: 32-bit float samples, interleaved by frame.
    private static func clip(of samples: Data, sampleRate: Double, channels: Int, key: String) throws -> NFKMLXAudioClip {
        let width = MemoryLayout<Float>.size
        guard sampleRate >= 1, sampleRate.isFinite, channels >= 1, !samples.isEmpty,
              samples.count % (width * channels) == 0 else {
            throw unreadable("the NFKAudioAsset under \(name(key)) holds \(samples.count) bytes of samples, which are not "
                + "whole frames of 32-bit float samples in \(channels) channels at \(sampleRate) Hz")
        }
        let values = [Float](unsafeUninitializedCapacity: samples.count / width) { buffer, count in
            count = samples.copyBytes(to: buffer) / width
        }
        return NFKMLXAudioClip(samples: values, sampleRate: Int(sampleRate.rounded()), channels: channels)
    }

    // MARK: Buffers

    private static func clip(of buffer: AVAudioPCMBuffer, key: String) throws -> NFKMLXAudioClip {
        let format = buffer.format
        let sampleRate = Int(format.sampleRate.rounded())
        guard buffer.frameLength > 0, format.channelCount > 0, sampleRate > 0 else {
            throw unreadable("the AVAudioPCMBuffer under \(name(key)) holds no samples (\(buffer.frameLength) frames of "
                + "\(format.channelCount) channels at \(format.sampleRate) Hz)")
        }
        guard let samples = samples(of: buffer) ?? converted(buffer).flatMap(samples(of:)) else {
            throw unreadable("the AVAudioPCMBuffer under \(name(key)) is in a format that does not convert to float "
                + "samples: \(format)")
        }
        return NFKMLXAudioClip(samples: samples, sampleRate: sampleRate, channels: Int(format.channelCount))
    }

    /// The buffer's samples interleaved by frame, or nil for a buffer in none of the four common formats.
    private static func samples(of buffer: AVAudioPCMBuffer) -> [Float]? {
        switch buffer.format.commonFormat {
        case .pcmFormatFloat32: return samples(of: buffer, as: Float.self) { $0 }
        case .pcmFormatFloat64: return samples(of: buffer, as: Double.self) { Float($0) }
        case .pcmFormatInt16: return samples(of: buffer, as: Int16.self) { Float($0) / Float(Int16.max) }
        case .pcmFormatInt32: return samples(of: buffer, as: Int32.self) { Float($0) / 2_147_483_648 }
        default: return nil
        }
    }

    /// The buffer's samples, stored as `Sample`, interleaved by frame. Nil where the buffer's memory does
    /// not hold `frameLength` frames of every channel.
    private static func samples<Sample>(of buffer: AVAudioPCMBuffer, as type: Sample.Type,
                                        _ value: (Sample) -> Float) -> [Float]? {
        let frames = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        let planes = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: buffer.audioBufferList))
        let stride = buffer.format.isInterleaved ? channels : 1
        guard planes.count * stride == channels else { return nil }

        var samples = [Float](repeating: 0, count: frames * channels)
        for (plane, memory) in planes.enumerated() {
            guard let data = memory.mData,
                  Int(memory.mDataByteSize) >= frames * stride * MemoryLayout<Sample>.stride else { return nil }
            let source = data.assumingMemoryBound(to: Sample.self)
            for frame in 0 ..< frames {
                for position in 0 ..< stride {
                    samples[frame * channels + plane + position] = value(source[frame * stride + position])
                }
            }
        }
        return samples
    }

    /// The buffer as planar float32 at its own rate and channel count, or nil where `AVAudioConverter` has
    /// no conversion from its format.
    private static func converted(_ buffer: AVAudioPCMBuffer) -> AVAudioPCMBuffer? {
        let source = buffer.format
        let target: AVAudioFormat?
        if let layout = source.channelLayout {
            target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: source.sampleRate, interleaved: false,
                                   channelLayout: layout)
        } else {
            target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: source.sampleRate,
                                   channels: source.channelCount, interleaved: false)
        }
        guard let target, let converter = AVAudioConverter(from: source, to: target),
              let output = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: buffer.frameLength) else { return nil }
        do {
            try converter.convert(to: output, from: buffer)
        } catch {
            return nil
        }
        return output.frameLength == buffer.frameLength ? output : nil
    }

    // MARK: Errors

    private static func unreadable(_ reason: String, userInfo: [String: Any] = [:]) -> NSError {
        failure(.error_InferenceUnreadableInput, reason, userInfo: userInfo)
    }

    private static func failure(_ code: NFKInferenceError, _ reason: String, userInfo: [String: Any] = [:]) -> NSError {
        NSError(domain: NFKInferenceErrorDomain, code: code.rawValue,
                userInfo: userInfo.merging([NSLocalizedDescriptionKey: reason]) { $1 })
    }

    /// The constant a caller writes for a key, for an error to name.
    private static func name(_ key: String) -> String {
        switch key {
        case NFKInputAudio: return "NFKInputAudio"
        case NFKInputAudios: return "NFKInputAudios"
        default: return "\"\(key)\""
        }
    }

    /// The value's type as a caller names it: a Foundation class cluster by its public class, where the
    /// runtime type is a private subclass.
    private static func typeName(_ value: Any) -> String {
        switch value {
        case is NSString: return "an NSString"
        case is NSNumber: return "an NSNumber"
        case is NSURL: return "an NSURL"
        case is NSData: return "NSData"
        case is NSArray: return "an NSArray"
        case is NSDictionary: return "an NSDictionary"
        default: return "a value of type \(String(describing: type(of: value)))"
        }
    }
}
