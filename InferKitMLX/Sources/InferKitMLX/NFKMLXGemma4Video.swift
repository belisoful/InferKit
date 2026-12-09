//
//  NFKMLXGemma4Video.swift
//  InferKitMLX
//
//  A video as a Gemma 4 release reads it: evenly sampled frames, each processed as a picture at the video
//  budget and placed in the prompt behind its timestamp.
//
//  Introduced in InferKit 0.4.0.
//

import AVFoundation
import CoreGraphics
import Foundation

/// The Gemma 4 video input, as the released `Gemma4VideoProcessor` and `Gemma4Processor` prepare it.
///
/// @discussion A video is `frameCount` frames at `torch.arange(0, total, total / frameCount)`, each resized and
/// patched as a picture at ``softTokenBudget`` soft tokens with its bytes divided by 255. Each frame goes through
/// the release's vision path and takes its own run of `<|video|>` placeholders, opened by its `MM:SS` timestamp
/// and `<|image>` and closed by `<image|>`. A video of fewer frames than `frameCount` gives every frame, where the
/// released processor refuses it. Introduced in InferKit 0.4.0.
public enum NFKMLXGemma4Video {

    /// The frames a release samples from a video (`video_processor.num_frames`). Introduced in InferKit 0.4.0.
    public static let defaultFrameCount = 32

    /// The soft tokens each frame takes (`video_processor.max_soft_tokens`). Introduced in InferKit 0.4.0.
    public static let softTokenBudget = 70

    /// The frame rate a timestamp assumes where a video states none, as the released processor assumes it.
    /// Introduced in InferKit 0.4.0.
    public static let defaultFramesPerSecond = 24.0

    /// The indices of the `count` frames sampled from a video of `total` frames, ascending. Introduced in
    /// InferKit 0.4.0.
    public static func frameIndices(total: Int, count: Int) -> [Int] {
        guard count > 0, total > count else { return Array(0 ..< max(total, 0)) }
        return (0 ..< count).map { $0 * total / count }
    }

    /// The `MM:SS` timestamp of frame `index`, its time floored to the second. Introduced in InferKit 0.4.0.
    public static func timestamp(frame index: Int, framesPerSecond: Double?) -> String {
        let rate = framesPerSecond.flatMap { $0 > 0 ? $0 : nil } ?? defaultFramesPerSecond
        let seconds = Double(index) / rate
        let minutes = Int((seconds / 60).rounded(.down))
        return String(format: "%02d:%02d", minutes, Int(seconds - Double(minutes) * 60))
    }

    /// The prompt text of a video whose frames take `counts` soft tokens at `timestamps`.
    static func expansion(counts: [Int], timestamps: [String]) -> String {
        zip(timestamps, counts).map { "\($0) <|image>" + String(repeating: "<|video|>", count: $1) + "<image|>" }
            .joined(separator: " ")
    }

    /// The frames of a video at the indices `select` picks from its frame count, with the video's frame rate.
    ///
    /// @discussion The file is read twice: once without decoding to count its frames, and once decoding them,
    /// keeping only the selected ones, so a long video never holds more than the selected frames.
    static func frames(of url: URL, select: (Int) -> [Int]) throws -> NFKGemma4Clip {
        let asset = AVURLAsset(url: url)
        guard let track = try NFKMLXVideoFile.blocking({ try await asset.loadTracks(withMediaType: .video).first }) else {
            throw NFKMLXError.unsupportedInput
        }
        let total = try countedFrames(asset, track: track, url: url)
        let wanted = select(total)
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else {
            throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) could not be read")
        }
        defer { reader.cancelReading() }
        var frames = [CGImage]()
        var index = 0
        while frames.count < wanted.count, let sample = output.copyNextSampleBuffer() {
            defer { index += 1 }
            guard index == wanted[frames.count] else { continue }
            guard let buffer = CMSampleBufferGetImageBuffer(sample), let image = NFKMLXVideoFile.image(from: buffer) else {
                throw NFKMLXError.unsupportedConfiguration("frame \(index) of the clip at \(url.lastPathComponent) did not decode")
            }
            frames.append(image)
        }
        guard frames.count == wanted.count, !frames.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) decoded \(frames.count) of \(wanted.count) frames")
        }
        let rate = Double(try NFKMLXVideoFile.blocking { try await track.load(.nominalFrameRate) })
        return NFKGemma4Clip(frames: frames, indices: wanted, framesPerSecond: rate > 0 ? rate : nil)
    }

    private static func countedFrames(_ asset: AVAsset, track: AVAssetTrack, url: URL) throws -> Int {
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else {
            throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) could not be read")
        }
        defer { reader.cancelReading() }
        var total = 0
        while let sample = output.copyNextSampleBuffer() {
            total += CMSampleBufferGetNumSamples(sample)
        }
        guard total > 0 else {
            throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) holds no frames")
        }
        return total
    }
}

/// Sampled frames of a video: the frames, their indices in it, and its frame rate where it states
/// one.
struct NFKGemma4Clip {
    let frames: [CGImage]
    let indices: [Int]
    let framesPerSecond: Double?
}

/// A video's frames prepared for the vision path, with the prompt text that places them.
struct NFKGemma4PreparedVideo {
    let frames: [NFKGemma4PreparedImage]
    let timestamps: [String]

    var expansion: String { NFKMLXGemma4Video.expansion(counts: frames.map(\.count), timestamps: timestamps) }
}
