//
//  NFKMLXVideoFile.swift
//  InferKitMLX
//
//  Decoding a clip into frames and encoding frames back into a clip, which is what a video backend
//  needs and the core does not carry: `NFKVideoAsset` names a file, and reading or writing one is
//  AVFoundation work the core stays free of.
//
//  This is the video counterpart of `NFKMLXWaveFile`.
//

import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation

/// Carries an asynchronous load's result across the semaphore that waits for it.
private final class NFKMLXVideoLoadBox<T>: @unchecked Sendable {
    var value: Result<T, Error>?
}

/// Reads and writes the clips an `NFKVideoAsset` points at.
public enum NFKMLXVideoFile {

    /// What a decoded clip carries: its frames in presentation order, and the timing needed to write
    /// an equivalent one back out.
    public struct Clip {
        public let frames: [CGImage]
        public let framesPerSecond: Double
        /// Each frame's presentation time in seconds, the clip's first frame at zero. Introduced in
        /// InferKit 0.4.0.
        public let presentationTimes: [Double]
        public var size: CGSize { frames.first.map { CGSize(width: $0.width, height: $0.height) } ?? .zero }

        /// The time the last frame ends at, in seconds from the first frame's presentation time: the track's
        /// own where the whole clip was read, and otherwise one mean frame interval past the last frame.
        /// Introduced in InferKit 0.4.0.
        public let duration: Double

        init(frames: [CGImage], framesPerSecond: Double, presentationTimes: [Double]? = nil, duration: Double? = nil) {
            let times = presentationTimes ?? frames.indices.map { Double($0) / framesPerSecond }
            self.frames = frames
            self.framesPerSecond = framesPerSecond
            self.presentationTimes = times
            self.duration = NFKMLXVideoFile.endTime(times, framesPerSecond: framesPerSecond, stated: duration)
        }

        /// Whether the frames are unevenly spaced: the times increase, and some frame sits half a frame
        /// period or more from its place at ``framesPerSecond``. A backend that rewrites such a clip's
        /// frames writes them at ``presentationTimes``. Introduced in InferKit 0.4.0.
        public var hasUnevenTiming: Bool {
            NFKMLXVideoFile.areUneven(presentationTimes, framesPerSecond: framesPerSecond)
        }
    }

    /// A clip's frame count and timing, read without keeping a frame. Introduced in InferKit 0.4.0.
    public struct Timing {
        public let frameCount: Int
        public let framesPerSecond: Double
        /// Each frame's presentation time in seconds, the first frame at zero.
        public let presentationTimes: [Double]
        /// The time the last frame ends at, in seconds from the first frame's presentation time.
        public let duration: Double

        public var hasUnevenTiming: Bool {
            NFKMLXVideoFile.areUneven(presentationTimes, framesPerSecond: framesPerSecond)
        }
    }

    static func areUneven(_ times: [Double], framesPerSecond: Double) -> Bool {
        guard times.count > 1, framesPerSecond > 0 else { return false }
        let increases = zip(times, times.dropFirst()).allSatisfy { $0 < $1 }
        let offGrid = times.enumerated().contains { abs($1 * framesPerSecond - Double($0)) >= 0.5 }
        return increases && offGrid
    }

    /// The time the last of `times` ends at: `stated` where it lies past the last frame, and otherwise one
    /// mean frame interval past it.
    static func endTime(_ times: [Double], framesPerSecond: Double, stated: Double? = nil) -> Double {
        guard let last = times.last else { return 0 }
        if let stated, stated.isFinite, stated > last { return stated }
        let interval = times.count > 1 ? (last - times[0]) / Double(times.count - 1) : 1 / max(framesPerSecond, 1)
        return last + interval
    }

    /// Decodes the clip at `url` into upright frames.
    ///
    /// @discussion Frames are decoded eagerly into memory, which suits the clip lengths on-device
    /// inference is run over and keeps the backend contract synchronous. `frameLimit` bounds the read
    /// so a caller cannot exhaust memory on a long source by accident.
    ///
    /// - A clip that holds more than `frameLimit` frames → the read throws. With `truncating`, the
    ///   read returns the first `frameLimit` frames, for a caller that consumes a prefix.
    /// - A track that carries a display transform (a phone's portrait recording is stored sideways with
    ///   a rotation) → each frame is returned as a player shows it. `AVAssetReaderTrackOutput` hands
    ///   back the stored orientation.
    /// - A track that states no nominal frame rate → the rate is the mean over the decoded frames'
    ///   presentation times.
    ///
    /// `truncating` was introduced in InferKit 0.4.0.
    public static func read(_ url: URL, frameLimit: Int = 900, truncating: Bool = false) throws -> Clip {
        var frames = [CGImage]()
        var times = [Double]()
        let track = try scan(url) { index, time, image in
            guard index < frameLimit else {
                if truncating { return false }
                throw NFKMLXError.unsupportedConfiguration(
                    "the clip at \(url.lastPathComponent) holds more than \(frameLimit) frames; trim it or raise the frame limit")
            }
            frames.append(try image())
            times.append(time)
            return true
        }
        guard !frames.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) decoded no frames")
        }
        return Clip(frames: frames, framesPerSecond: rate(track.nominalRate, times), presentationTimes: fromFirst(times),
                    duration: track.end.map { $0 - times[0] })
    }

    /// Decodes the frames of the clip at `url` that `indices` name, in the order named. An index named twice
    /// returns its frame twice.
    ///
    /// @discussion The read decodes from the clip's start to the last frame named and keeps only the frames
    /// named, so a caller that consumes a strided subset or a prefix of a long clip holds that subset alone.
    /// `frameLimit` bounds the distinct frames kept. A frame the clip does not hold throws. Introduced in
    /// InferKit 0.4.0.
    public static func read(_ url: URL, frames indices: [Int], frameLimit: Int = 900) throws -> Clip {
        let wanted = Set(indices)
        guard let last = wanted.max(), let first = wanted.min(), first >= 0 else {
            throw NFKMLXError.unsupportedConfiguration("a read names at least one frame, and none below zero")
        }
        guard wanted.count <= frameLimit else {
            throw NFKMLXError.unsupportedConfiguration(
                "the read names \(wanted.count) frames of \(url.lastPathComponent), more than the limit of \(frameLimit)")
        }
        var kept = [Int: CGImage]()
        var times = [Double]()
        let track = try scan(url) { index, time, image in
            times.append(time)
            if wanted.contains(index) {
                kept[index] = try image()
            }
            return index < last
        }
        guard kept.count == wanted.count else {
            throw NFKMLXError.unsupportedConfiguration(
                "the clip at \(url.lastPathComponent) holds \(times.count) frames; frame \(last) is past its end")
        }
        let offsets = fromFirst(times)
        return Clip(frames: indices.map { kept[$0]! }, framesPerSecond: rate(track.nominalRate, times),
                    presentationTimes: indices.map { offsets[$0] })
    }

    /// Decodes the last `count` frames of the clip at `url`, or every frame of a shorter clip, for a caller
    /// that continues a clip from its end. The read holds `count` frames at a time. Introduced in InferKit
    /// 0.4.0.
    public static func read(_ url: URL, last count: Int) throws -> Clip {
        guard count > 0 else {
            throw NFKMLXError.unsupportedConfiguration("a tail read keeps at least one frame")
        }
        var tail = [CGImage]()
        var times = [Double]()
        let track = try scan(url) { _, time, image in
            if tail.count == count {
                tail.removeFirst()
            }
            tail.append(try image())
            times.append(time)
            return true
        }
        guard !tail.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) decoded no frames")
        }
        let kept = Array(times.suffix(tail.count))
        return Clip(frames: tail, framesPerSecond: rate(track.nominalRate, times), presentationTimes: fromFirst(kept),
                    duration: track.end.map { $0 - kept[0] })
    }

    /// The frame count and timing of the clip at `url`. Every frame is decoded and none is kept. Introduced
    /// in InferKit 0.4.0.
    public static func timing(of url: URL) throws -> Timing {
        var times = [Double]()
        let track = try scan(url, convertsPixels: false) { _, time, _ in
            times.append(time)
            return true
        }
        guard !times.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) decoded no frames")
        }
        return timing(track, times)
    }

    private static func timing(_ track: ScannedTrack, _ times: [Double]) -> Timing {
        let framesPerSecond = rate(track.nominalRate, times)
        let offsets = fromFirst(times)
        return Timing(frameCount: times.count, framesPerSecond: framesPerSecond, presentationTimes: offsets,
                      duration: endTime(offsets, framesPerSecond: framesPerSecond, stated: track.end.map { $0 - times[0] }))
    }

    /// Decodes the clip at `url` a frame at a time, handing `body` each upright frame with its index and its
    /// presentation time in seconds from the first frame's. `body` returns false to stop. The read holds one
    /// frame at a time, so a per-frame backend runs a clip of any length. Returns the timing of the frames
    /// decoded. Introduced in InferKit 0.4.0.
    @discardableResult
    public static func forEachFrame(of url: URL,
                                    _ body: (_ index: Int, _ seconds: Double, _ frame: CGImage) throws -> Bool) throws -> Timing {
        var times = [Double]()
        let track = try scan(url) { index, time, image in
            times.append(time)
            return try body(index, time - times[0], try image())
        }
        guard !times.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) decoded no frames")
        }
        return timing(track, times)
    }

    /// The track's nominal rate, or the mean rate of `times` where it states none.
    private static func rate(_ nominalRate: Double, _ times: [Double]) -> Double {
        nominalRate > 0 ? nominalRate : meanRate(times) ?? 30
    }

    private static func fromFirst(_ times: [Double]) -> [Double] {
        guard let first = times.first else { return [] }
        return times.map { $0 - first }
    }

    /// What a scan learns of the track it read.
    private struct ScannedTrack {
        /// The track's nominal frame rate, 0 where it states none.
        let nominalRate: Double
        /// The frames the scan visited.
        let frameCount: Int
        /// The time the track ends at, on the presentation times' clock, where the scan read the track to
        /// its end.
        let end: Double?
    }

    /// Decodes the video track at `url` in presentation order and hands `visit` each frame's index, its
    /// presentation time, and a closure that makes the upright image, until `visit` returns false.
    ///
    /// @discussion `convertsPixels` false decodes to the decoder's own format, for a scan that reads timing
    /// alone; its image closure throws.
    private static func scan(_ url: URL, convertsPixels: Bool = true,
                             _ visit: (Int, Double, () throws -> CGImage) throws -> Bool) throws -> ScannedTrack {
        let asset = AVURLAsset(url: url)
        guard let track = try blocking({ try await asset.loadTracks(withMediaType: .video).first }) else {
            throw NFKMLXError.unsupportedInput
        }
        let (nominalRate, naturalSize, transform, timeRange) = try blocking {
            try await track.load(.nominalFrameRate, .naturalSize, .preferredTransform, .timeRange)
        }
        let format = convertsPixels ? kCVPixelFormatType_32BGRA : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: format])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else {
            throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) could not be read")
        }
        defer { reader.cancelReading() }

        var index = 0
        var stopped = false
        while !stopped, let sample = output.copyNextSampleBuffer() {
            guard let buffer = CMSampleBufferGetImageBuffer(sample) else { continue }
            let frame = index
            let proceeds = try visit(frame, CMSampleBufferGetPresentationTimeStamp(sample).seconds) {
                guard convertsPixels, let image = self.image(from: buffer) else {
                    throw NFKMLXError.unsupportedConfiguration(
                        "frame \(frame) of \(url.lastPathComponent) could not be read")
                }
                return try upright(image, naturalSize: naturalSize, transform: transform)
            }
            index += 1
            stopped = !proceeds
        }
        let end = timeRange.end.seconds
        return ScannedTrack(nominalRate: Double(nominalRate), frameCount: index,
                            end: stopped || !end.isFinite ? nil : end)
    }

    /// The mean frame rate over presentation times, or nil where they span no time.
    static func meanRate(_ times: [Double]) -> Double? {
        guard let first = times.min(), let last = times.max(), last > first, (last - first).isFinite else { return nil }
        return Double(times.count - 1) / (last - first)
    }

    /// `image` as a player shows it: drawn through the track's display transform.
    ///
    /// @discussion The transform maps the track's natural-size rectangle, in coordinates whose y axis
    /// points down, onto the displayed one. An axis-aligned transform (a quarter turn, a half turn, a
    /// mirror) copies pixels without interpolation.
    static func upright(_ image: CGImage, naturalSize: CGSize, transform: CGAffineTransform) throws -> CGImage {
        guard !transform.isIdentity, naturalSize.width > 0, naturalSize.height > 0 else { return image }
        let natural = CGRect(origin: .zero, size: naturalSize)
        let shown = natural.applying(transform)
        let (width, height) = (Int(shown.width.rounded()), Int(shown.height.rounded()))
        guard width > 0, height > 0,
              let context = CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        else {
            throw NFKMLXError.unsupportedConfiguration("the clip's display transform could not be applied")
        }
        let entries: [CGFloat] = [transform.a, transform.b, transform.c, transform.d]
        let axisAligned = entries.allSatisfy { (entry: CGFloat) -> Bool in entry == 0 || abs(entry) == 1 }
        context.interpolationQuality = axisAligned ? .none : .high
        // Core Graphics draws with y up; the two flips put the transform in the y-down space it is stated in.
        context.translateBy(x: 0, y: CGFloat(height))
        context.scaleBy(x: 1, y: -1)
        context.translateBy(x: -shown.minX, y: -shown.minY)
        context.concatenate(transform)
        context.translateBy(x: 0, y: naturalSize.height)
        context.scaleBy(x: 1, y: -1)
        context.draw(image, in: natural)
        guard let result = context.makeImage() else {
            throw NFKMLXError.unsupportedConfiguration("the clip's display transform could not be applied")
        }
        return result
    }

    /// A soundtrack a clip carries: interleaved samples in `−1…1`.
    public struct Soundtrack {
        public let samples: [Float]
        public let sampleRate: Int
        public let channels: Int

        public init(samples: [Float], sampleRate: Int, channels: Int) {
            self.samples = samples
            self.sampleRate = sampleRate
            self.channels = channels
        }
    }

    /// Encodes `frames` to an H.264 clip at `url`, replacing anything already there.
    ///
    /// @discussion Every frame must share the first one's dimensions; the encoder is configured from
    /// them. A mismatch throws rather than being scaled silently, because which frame was resized
    /// would otherwise be invisible in the result. The track is tagged as ``Writer`` tags it.
    public static func write(_ frames: [CGImage], framesPerSecond: Double, to url: URL) throws {
        try write(frames, framesPerSecond: framesPerSecond, soundtrack: nil, to: url)
    }

    /// ``write(_:framesPerSecond:to:)`` with `soundtrack` as the clip's audio track, 16-bit linear PCM at
    /// the soundtrack's rate. Introduced in InferKit 0.4.0.
    public static func write(_ frames: [CGImage], framesPerSecond: Double, soundtrack: Soundtrack?,
                             to url: URL) throws {
        guard framesPerSecond.isFinite, framesPerSecond > 0 else {
            throw NFKMLXError.unsupportedConfiguration("a clip is written at a positive frame rate, not \(framesPerSecond)")
        }
        let scale: Int32 = 600                                  // divides the common frame rates exactly
        guard Double(frames.count) * Double(scale) / framesPerSecond < Double(CMTimeValue.max) else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(frames.count) frames at \(framesPerSecond) per second run past the longest movie time")
        }
        let writer = try Writer(to: url, frames: frames, soundtrack: soundtrack)
        for (index, frame) in frames.enumerated() {
            let time = CMTime(value: CMTimeValue(Double(index) * Double(scale) / framesPerSecond),
                              timescale: scale)
            try writer.append(frame, at: time, soundtrackThrough: Double(index + 1) / framesPerSecond)
        }
        try writer.finish(at: nil)
    }

    /// Encodes `frames` to an H.264 clip at `url`, each at its own presentation time, for a clip whose frames
    /// are unevenly spaced (``Clip/hasUnevenTiming``).
    ///
    /// - Parameters:
    ///   - frames: The frames, in order.
    ///   - presentationTimes: One time per frame in seconds, increasing.
    ///   - duration: The time the last frame ends at, past its presentation time.
    ///   - soundtrack: The clip's audio track, 16-bit linear PCM at its own rate; nil writes none.
    ///   - url: The file the clip is written to.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func write(_ frames: [CGImage], presentationTimes: [Double], duration: Double,
                             soundtrack: Soundtrack? = nil, to url: URL) throws {
        guard presentationTimes.count == frames.count else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(frames.count) frames need as many presentation times, not \(presentationTimes.count)")
        }
        let writer = try Writer(to: url, frames: frames, soundtrack: soundtrack)
        for (index, frame) in frames.enumerated() {
            try writer.append(frame, at: presentationTimes[index])
        }
        try writer.finish(at: duration)
    }

    /// Encodes `frames`, one for each frame of `source`, at `source`'s timing: each at its own presentation time
    /// where the source is unevenly spaced, else at its rate. Returns the written clip's duration in seconds.
    /// Introduced in InferKit 0.4.0.
    @discardableResult
    public static func write(_ frames: [CGImage], timedAs source: Clip, to url: URL) throws -> Double {
        guard frames.count == source.frames.count else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(frames.count) frames cannot take the timing of a \(source.frames.count)-frame clip")
        }
        if source.hasUnevenTiming {
            try write(frames, presentationTimes: source.presentationTimes, duration: source.duration, to: url)
            return source.duration
        }
        try write(frames, framesPerSecond: source.framesPerSecond, to: url)
        return Double(frames.count) / source.framesPerSecond
    }

    /// Encodes a clip a frame at a time, so a backend that produces frames in order holds one at a time.
    ///
    /// @discussion The track is H.264 in a QuickTime movie, tagged with the ITU-R BT.709 primaries, transfer
    /// function, and YCbCr matrix. The encoder converts a frame's RGB with the BT.709 matrix at every frame
    /// size, and a track without the tag is decoded with the BT.601 matrix below high-definition sizes, which
    /// shifts every saturated color. Frames are written as the code values they hold: no transfer function is
    /// applied.
    ///
    /// Introduced in InferKit 0.4.0.
    public final class Writer {
        private let writer: AVAssetWriter
        private let input: AVAssetWriterInput
        private let adaptor: AVAssetWriterInputPixelBufferAdaptor
        private let audio: SoundtrackWriter?
        private let url: URL
        private let width: Int
        private let height: Int
        private var lastTime: CMTime?
        /// The frames appended so far.
        public private(set) var frameCount = 0

        /// The color tags every written track carries.
        static let colorProperties: [String: String] = [
            AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
            AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
            AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
        ]

        /// Opens a writer for frames of `width` × `height`, replacing anything at `url`. H.264 needs even
        /// dimensions; an odd side is refused.
        public init(to url: URL, width: Int, height: Int, soundtrack: Soundtrack? = nil) throws {
            // A codec dimension has to be even; an odd side is rejected rather than cropped silently.
            guard width > 0, height > 0, width % 2 == 0, height % 2 == 0 else {
                throw NFKMLXError.unsupportedConfiguration(
                    "H.264 needs even frame dimensions; got \(width)×\(height)")
            }
            try? FileManager.default.removeItem(at: url)
            self.url = url
            self.width = width
            self.height = height
            let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
            let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264,
                AVVideoWidthKey: width,
                AVVideoHeightKey: height,
                AVVideoColorPropertiesKey: Self.colorProperties,
            ])
            input.expectsMediaDataInRealTime = false
            adaptor = AVAssetWriterInputPixelBufferAdaptor(
                assetWriterInput: input,
                sourcePixelBufferAttributes: [
                    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                    kCVPixelBufferWidthKey as String: width,
                    kCVPixelBufferHeightKey as String: height,
                ])
            writer.add(input)
            if let soundtrack {
                audio = try SoundtrackWriter(soundtrack, writer: writer)
            } else {
                audio = nil
            }
            self.writer = writer
            self.input = input
            guard writer.startWriting() else {
                throw NFKMLXError.unsupportedConfiguration("the clip at \(url.lastPathComponent) could not be written")
            }
            writer.startSession(atSourceTime: .zero)
        }

        /// Opens a writer for `frames`, which must be at least one and share their dimensions.
        convenience init(to url: URL, frames: [CGImage], soundtrack: Soundtrack?) throws {
            guard let first = frames.first else {
                throw NFKMLXError.unsupportedConfiguration("a clip needs at least one frame")
            }
            guard frames.allSatisfy({ $0.width == first.width && $0.height == first.height }) else {
                throw NFKMLXError.unsupportedConfiguration("every frame of a clip must share its dimensions")
            }
            try self.init(to: url, width: first.width, height: first.height, soundtrack: soundtrack)
        }

        /// Appends `frame` at `seconds` from the clip's start. Times increase from frame to frame.
        public func append(_ frame: CGImage, at seconds: Double) throws {
            try append(frame, at: CMTime(seconds: seconds, preferredTimescale: 90_000), soundtrackThrough: seconds)
        }

        /// Appends `frame` at `time`, after the soundtrack up to `soundtrackThrough` seconds: the writer
        /// interleaves its tracks, so the soundtrack keeps pace with the frames.
        func append(_ frame: CGImage, at time: CMTime, soundtrackThrough: Double) throws {
            do {
                guard frame.width == width, frame.height == height else {
                    throw NFKMLXError.unsupportedConfiguration("every frame of a clip must share its dimensions")
                }
                if let lastTime, time <= lastTime {
                    throw NFKMLXError.unsupportedConfiguration(
                        "frame \(frameCount) is not later than the frame before it")
                }
                guard let buffer = NFKMLXVideoFile.pixelBuffer(from: frame, pool: adaptor.pixelBufferPool) else {
                    throw NFKMLXError.unsupportedConfiguration("frame \(frameCount) could not be encoded")
                }
                // The writer accepts frames only while it has room, and this path is deliberately
                // synchronous: the backend contract is a blocking call the caller already runs off the
                // render thread.
                try NFKMLXVideoFile.waitUntilReady(input, "frame \(frameCount)")
                try audio?.append(through: soundtrackThrough)
                adaptor.append(buffer, withPresentationTime: time)
            } catch {
                writer.cancelWriting()
                throw error
            }
            lastTime = time
            frameCount += 1
        }

        /// Closes the clip. `seconds`, where given, is the time the last frame ends at; nil leaves the last
        /// frame the length of the one before it.
        public func finish(at seconds: Double?) throws {
            guard frameCount > 0 else {
                writer.cancelWriting()
                throw NFKMLXError.unsupportedConfiguration("a clip needs at least one frame")
            }
            input.markAsFinished()
            try audio?.finish()
            if let seconds {
                let end = CMTime(seconds: max(seconds, audio?.seconds ?? 0), preferredTimescale: 90_000)
                if let lastTime, end > lastTime {
                    writer.endSession(atSourceTime: end)
                }
            }
            let finished = DispatchSemaphore(value: 0)
            writer.finishWriting { finished.signal() }
            let deadline = NFKMLXVideoFile.writerDeadline
            guard finished.wait(timeout: .now() + deadline) == .success else {
                writer.cancelWriting()
                throw NFKMLXError.unsupportedConfiguration(
                    "writing \(url.lastPathComponent) did not finish within \(Int(deadline)) seconds")
            }
            if writer.status == .failed {
                throw NFKMLXError.unsupportedConfiguration(
                    "writing \(url.lastPathComponent) failed: \(writer.error?.localizedDescription ?? "unknown")")
            }
        }

        /// Abandons the clip and removes what was written.
        public func cancel() {
            writer.cancelWriting()
        }
    }

    /// The longest a writer may leave an input unready or a finish unanswered before the write fails.
    static let writerDeadline: TimeInterval = 60

    /// Waits until `input` takes more media, throwing once ``writerDeadline`` passes: an interleaving writer
    /// that waits on another track it will never get leaves the input unready for good.
    static func waitUntilReady(_ input: AVAssetWriterInput, _ what: String) throws {
        let deadline = Date().addingTimeInterval(writerDeadline)
        while !input.isReadyForMoreMediaData {
            guard Date() < deadline else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the movie writer took no \(what) within \(Int(writerDeadline)) seconds")
            }
            Thread.sleep(forTimeInterval: 0.002)
        }
    }

    /// Appends a soundtrack to a writer's audio track in pieces, so it keeps pace with the frames.
    private final class SoundtrackWriter {
        let input: AVAssetWriterInput
        let soundtrack: Soundtrack
        let format: CMAudioFormatDescription
        /// The sample frames appended so far.
        var written = 0
        /// Whether the track is closed.
        var closed = false

        init(_ soundtrack: Soundtrack, writer: AVAssetWriter) throws {
            self.soundtrack = soundtrack
            var layout = AudioChannelLayout()
            layout.mChannelLayoutTag = soundtrack.channels == 2 ? kAudioChannelLayoutTag_Stereo : kAudioChannelLayoutTag_Mono
            let layoutData = Data(bytes: &layout, count: MemoryLayout<AudioChannelLayout>.size)
            input = AVAssetWriterInput(mediaType: .audio, outputSettings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: soundtrack.sampleRate,
                AVNumberOfChannelsKey: soundtrack.channels, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false, AVChannelLayoutKey: layoutData,
            ])
            input.expectsMediaDataInRealTime = false
            guard writer.canAdd(input) else {
                throw NFKMLXError.unsupportedConfiguration("the clip cannot carry a \(soundtrack.channels)-channel soundtrack")
            }
            writer.add(input)
            let bytesPerFrame = UInt32(2 * soundtrack.channels)
            var description = AudioStreamBasicDescription(
                mSampleRate: Float64(soundtrack.sampleRate), mFormatID: kAudioFormatLinearPCM,
                mFormatFlags: kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked,
                mBytesPerPacket: bytesPerFrame, mFramesPerPacket: 1, mBytesPerFrame: bytesPerFrame,
                mChannelsPerFrame: UInt32(soundtrack.channels), mBitsPerChannel: 16, mReserved: 0)
            var format: CMAudioFormatDescription?
            guard CMAudioFormatDescriptionCreate(allocator: kCFAllocatorDefault, asbd: &description, layoutSize: 0,
                                                 layout: nil, magicCookieSize: 0, magicCookie: nil, extensions: nil,
                                                 formatDescriptionOut: &format) == noErr, let format else {
                throw NFKMLXError.unsupportedConfiguration("the soundtrack's format could not be described")
            }
            self.format = format
        }

        var totalFrames: Int { soundtrack.samples.count / soundtrack.channels }

        /// The soundtrack's length in seconds.
        var seconds: Double { Double(totalFrames) / Double(soundtrack.sampleRate) }

        /// Appends the soundtrack up to `seconds`.
        func append(through seconds: Double) throws {
            let end = min(totalFrames, Int((seconds * Double(soundtrack.sampleRate)).rounded(.up)))
            guard end > written else {
                if written == totalFrames { close() }
                return
            }
            try NFKMLXVideoFile.waitUntilReady(input, "soundtrack")
            let channels = soundtrack.channels
            var pcm = soundtrack.samples[(written * channels) ..< (end * channels)].map {
                Int16((max(-1, min(1, $0)) * 32767).rounded())
            }
            let length = pcm.count * MemoryLayout<Int16>.size
            var block: CMBlockBuffer?
            guard CMBlockBufferCreateWithMemoryBlock(allocator: kCFAllocatorDefault, memoryBlock: nil, blockLength: length,
                                                     blockAllocator: kCFAllocatorDefault, customBlockSource: nil,
                                                     offsetToData: 0, dataLength: length, flags: 0,
                                                     blockBufferOut: &block) == noErr, let block,
                  pcm.withUnsafeMutableBytes({
                      CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block, offsetIntoDestination: 0,
                                                    dataLength: length)
                  }) == noErr else {
                throw NFKMLXError.unsupportedConfiguration("the soundtrack could not be buffered")
            }
            var sample: CMSampleBuffer?
            let start = CMTime(value: CMTimeValue(written), timescale: CMTimeScale(soundtrack.sampleRate))
            guard CMAudioSampleBufferCreateReadyWithPacketDescriptions(
                allocator: kCFAllocatorDefault, dataBuffer: block, formatDescription: format,
                sampleCount: end - written, presentationTimeStamp: start, packetDescriptions: nil,
                sampleBufferOut: &sample) == noErr, let sample, input.append(sample) else {
                throw NFKMLXError.unsupportedConfiguration("the soundtrack could not be written")
            }
            written = end
            // A soundtrack shorter than the clip closes as soon as it runs out: the writer interleaves its
            // tracks and would otherwise hold the frames back waiting for audio that never comes.
            if written == totalFrames { close() }
        }

        /// Appends the rest of the soundtrack and closes its track.
        func finish() throws {
            try append(through: Double(totalFrames) / Double(soundtrack.sampleRate))
            close()
        }

        func close() {
            guard !closed else { return }
            closed = true
            input.markAsFinished()
        }
    }

    /// Runs an asynchronous AVFoundation load and waits for it.
    ///
    /// AVFoundation deprecated its synchronous property accessors, and this file's contract is
    /// synchronous: a backend's `runInferenceForRequest:` blocks, and the caller already runs it off
    /// the main thread. The wait must therefore not happen on the cooperative pool.
    static func blocking<T: Sendable>(_ work: @escaping @Sendable () async throws -> T) throws -> T {
        let box = NFKMLXVideoLoadBox<T>()
        let finished = DispatchSemaphore(value: 0)
        Task.detached(priority: .userInitiated) {
            do { box.value = .success(try await work()) } catch { box.value = .failure(error) }
            finished.signal()
        }
        finished.wait()
        switch box.value {
        case .success(let value): return value
        case .failure(let error): throw error
        case nil: throw NFKMLXError.unsupportedConfiguration("the asset load produced no result")
        }
    }

    static func image(from buffer: CVPixelBuffer) -> CGImage? {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let context = CGContext(
            data: base, width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        return context?.makeImage()
    }

    fileprivate static func pixelBuffer(from image: CGImage, pool: CVPixelBufferPool?) -> CVPixelBuffer? {
        var buffer: CVPixelBuffer?
        if let pool {
            CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
        } else {
            CVPixelBufferCreate(nil, image.width, image.height, kCVPixelFormatType_32BGRA,
                                [kCVPixelBufferCGImageCompatibilityKey: true] as CFDictionary, &buffer)
        }
        guard let buffer else { return nil }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer),
              let context = CGContext(
                data: base, width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer),
                bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        else { return nil }
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        return buffer
    }
}
