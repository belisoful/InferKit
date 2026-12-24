//
//  NFKMLXVideoBackend.swift
//  InferKitMLX
//
//  The first backend that PRODUCES video. `NFKModalityVideo` and the `NFKInputVideo` / `NFKOutputVideo`
//  keys have been in the core's vocabulary with nothing emitting a clip; this reads one, runs a
//  sequence transform over its frames, and writes the result back out as an `NFKVideoAsset`.
//
//  A clip is a sequence, not a batch of independent images: frame interpolation reads pairs and
//  returns more frames than it took, and video super-resolution propagates state both forward and
//  backward through time. The transform is therefore `[MLXArray] -> [MLXArray]` rather than per-frame,
//  and a model that IS per-frame simply maps over it.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// How a video backend reads and writes the clips it works on.
public struct NFKMLXVideoConfiguration: Sendable {

    /// The frame rate the result is written at, or nil to keep the source's. A request's
    /// `NFKParameterFramesPerSecond` overrides it.
    ///
    /// Frame interpolation changes it: a transform that returns two frames for every one it took has
    /// doubled the rate, and writing at the source's rate would produce a slow-motion clip instead of
    /// a smoother one.
    public var outputFramesPerSecond: Double?

    /// A rate multiplier applied to the source's, used when the transform's output length is known to
    /// scale with the input's. Ignored when ``outputFramesPerSecond`` or a request's
    /// `NFKParameterFramesPerSecond` is set.
    public var frameRateMultiplier: Double = 1

    /// The most frames decoded from a source clip. A longer clip is refused.
    public var frameLimit: Int = 900

    /// Where the result is written. A nil directory writes to the system temporary directory.
    public var outputDirectoryURL: URL?

    public init() {}
}

/// Holds the transform for capture in the backend's `@Sendable` body.
private final class NFKMLXVideoTransformBox: @unchecked Sendable {
    let transform: ([MLXArray]) -> [MLXArray]
    init(_ transform: @escaping ([MLXArray]) -> [MLXArray]) { self.transform = transform }
}

/// A bring-your-own MLX video model as an InferKit backend.
///
/// Reads an `NFKVideoAsset` under `NFKInputVideo`, decodes it, hands the frames to the transform as
/// `[H, W, 3]` tensors in `0...1`, encodes what comes back, and returns a new `NFKVideoAsset` under
/// `NFKOutputVideo`. The toolkit owns the decode, the bridge, and the encode; the caller owns the
/// model, mirroring `NFKMLXModuleBackend`.
///
/// The result's frame rate is the request's `NFKParameterFramesPerSecond` (a positive `NSNumber`) where
/// one is given, and otherwise the rate ``NFKMLXVideoConfiguration`` derives from the source's. A source
/// whose frames are unevenly spaced keeps each frame's own presentation time where the transform returns as
/// many frames as it took and neither the request nor the configuration changes the rate.
///
/// Inference over a clip is long, so run it off the render thread — through `runInference(for:)`
/// directly, or by wrapping the backend in `NFKInferenceSubmit(...)` for a job with cancellation.
/// The clip is processed as one unit (a temporal model reads the whole sequence), so the job reports
/// completion rather than per-frame progress.
@objc(NFKMLXVideoBackend)
public final class NFKMLXVideoBackend: NSObject, NFKInferenceBackend {

    private let identifier: String
    private let ready: Bool
    private let configuration: NFKMLXVideoConfiguration
    private let box: NFKMLXVideoTransformBox

    /// Builds a video backend around a sequence transform.
    ///
    /// - Parameters:
    ///   - identifier: the backend's `backendIdentifier`.
    ///   - isReady: whether the backend reports itself ready to run.
    ///   - configuration: the read/write settings (frame limit, rate change, output size rules).
    ///   - transform: takes every decoded frame as `[H, W, 3]` in `0...1` and returns the frames to
    ///     write, which need not be the same count.
    public init(identifier: String, isReady: Bool = true,
                configuration: NFKMLXVideoConfiguration = NFKMLXVideoConfiguration(),
                transform: @escaping ([MLXArray]) -> [MLXArray]) {
        self.identifier = identifier
        self.ready = isReady
        self.configuration = configuration
        self.box = NFKMLXVideoTransformBox(transform)
        super.init()
    }

    public var isReady: Bool { ready }
    public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { [NFKParameterFramesPerSecond] }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { [NFKInputVideo] }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputVideo] }

    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    private func compute(_ request: NFKInferenceRequest) throws -> NFKInferenceResult {
        guard let asset = request.input(forKey: NFKInputVideo) as? NFKVideoAsset,
              let sourceURL = asset.fileURL else {
            throw NFKMLXError.unsupportedInput
        }
        let requestedRate = try Self.requestedFramesPerSecond(request)
        let clip = try NFKMLXVideoFile.read(sourceURL, frameLimit: configuration.frameLimit)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let frames = try clip.frames.map { try Self.frameTensor($0, colorSpace: colorSpace) }

        let produced = box.transform(frames)
        guard !produced.isEmpty else { throw NFKMLXError.noOutput }
        eval(produced)

        var options = NFKMLXImageOptions()
        options.colorSpace = colorSpace
        let written = try produced.map { try NFKMLXImageBridge.cgImage(from: $0, options: options) }

        let rate = requestedRate ?? configuration.outputFramesPerSecond
            ?? clip.framesPerSecond * configuration.frameRateMultiplier
        let outputURL = (configuration.outputDirectoryURL ?? FileManager.default.temporaryDirectory)
            .appendingPathComponent("\(identifier)-\(UUID().uuidString).mov")
        let keepsTimes = Self.keepsSourceTimes(clip, produced: written.count, requestedRate: requestedRate,
                                               configuration: configuration)
        if keepsTimes {
            try NFKMLXVideoFile.write(written, presentationTimes: clip.presentationTimes, duration: clip.duration,
                                      to: outputURL)
        } else {
            try NFKMLXVideoFile.write(written, framesPerSecond: rate, to: outputURL)
        }

        let first = written[0]
        let result = NFKVideoAsset(fileURL: outputURL,
                                   durationSeconds: keepsTimes ? clip.duration : Double(written.count) / rate,
                                   framesPerSecond: rate,
                                   dimensions: CGSize(width: first.width, height: first.height))
        return NFKInferenceResult(outputs: [NFKOutputVideo: result])
    }

    /// A decoded frame as `[H, W, 3]` in `0...1`, a transparent pixel at its stored color.
    static func frameTensor(_ frame: CGImage, colorSpace: CGColorSpace) throws -> MLXArray {
        try NFKMLXImageBridge.rgbTensor(from: frame, opaque: .stored, colorSpace: colorSpace)
    }

    /// Whether the result is written at the source frames' own presentation times: the source is unevenly
    /// timed, the transform returned a frame for each it took, and nothing changes the rate.
    static func keepsSourceTimes(_ clip: NFKMLXVideoFile.Clip, produced: Int, requestedRate: Double?,
                                 configuration: NFKMLXVideoConfiguration) -> Bool {
        clip.hasUnevenTiming && produced == clip.frames.count && requestedRate == nil
            && configuration.outputFramesPerSecond == nil && configuration.frameRateMultiplier == 1
    }

    /// The request's `NFKParameterFramesPerSecond`, or nil where it names none. A rate that is not
    /// positive is refused.
    static func requestedFramesPerSecond(_ request: NFKInferenceRequest) throws -> Double? {
        guard let rate = (request.parameter(forKey: NFKParameterFramesPerSecond) as? NSNumber)?.doubleValue else {
            return nil
        }
        guard rate > 0, rate.isFinite else {
            throw NFKMLXError.unsupportedConfiguration("NFKParameterFramesPerSecond must be a positive rate")
        }
        return rate
    }
}
