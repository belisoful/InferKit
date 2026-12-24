//
//  NFKMLXDetectionParameterKey.swift
//  InferKitMLX
//
//  The request parameters the detectors and the voice activity detectors read, so a request, and through it
//  a catalog option, sets the thresholds a backend applies.
//

import Foundation
import InferKit

/// The request parameters the object and face detectors read: YOLO, RT-DETR, RF-DETR, the Table
/// Transformer, and RetinaFace. Each overrides the backend's own value for one request.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXDetectionParameterKey)
public final class NFKMLXDetectionParameterKey: NSObject {
    /// The score a detection must reach to be returned, as an `NSNumber` in `0...1`. The default is the
    /// model's own: 0.25 for YOLO, 0.3 for RT-DETR and RF-DETR, 0.6 for the Table Transformer, and 0.8 for
    /// RetinaFace. Introduced in InferKit 0.4.0.
    @objc public static let confidenceThreshold = "NFKMLXParameterDetectionConfidenceThreshold"
    /// The overlap, as intersection over union in `0...1`, above which non-max suppression drops the
    /// less confident of two boxes of the same class. Only the detectors that suppress read it: YOLOv8,
    /// YOLOv9, YOLO11, and YOLO12 (0.7), and RetinaFace (0.4). YOLOv10 and YOLO26, which are end to end,
    /// and the DETR family emit one box per object and do not. Introduced in InferKit 0.4.0.
    @objc public static let overlapThreshold = "NFKMLXParameterDetectionOverlapThreshold"
    /// Whether RF-DETR and RF-DETR segmentation resize the image with antialiasing, as an `NSNumber`
    /// Boolean.
    ///
    /// @discussion
    /// - `NO` (the default) → bilinear without antialiasing, the `rfdetr` package's resize, which the
    ///   checkpoints train with.
    /// - `YES` → bilinear with antialiasing, the resize of transformers' `RfDetrImageProcessor`.
    ///
    /// The two differ only where the image is reduced. Introduced in InferKit 0.4.0.
    @objc public static let antialiasedResize = "NFKMLXParameterDetectionAntialiasedResize"

    /// The request's value under `key` as a `Float`, else `fallback`.
    static func threshold(_ request: NFKInferenceRequest, _ key: String, default fallback: Float) -> Float {
        NFKMLXGenerationBackend.number(request, key)?.floatValue ?? fallback
    }

    /// The request's value under `key` as a `Float`, else `fallback`, for a score or an overlap that a
    /// comparison reads. A comparison with NaN is always false, which would return every candidate or none.
    ///
    /// - Throws: ``NFKMLXError/unsupportedConfiguration(_:)`` naming `key` when the value is not a finite number.
    static func finiteThreshold(_ request: NFKInferenceRequest, _ key: String, default fallback: Float) throws -> Float {
        guard let value = request.parameter(forKey: key) else {
            return fallback
        }
        guard let number = value as? NSNumber, number.floatValue.isFinite else {
            throw NFKMLXError.unsupportedConfiguration("\(key) takes a finite number in 0...1, not \(value)")
        }
        return number.floatValue
    }

    /// The request's Boolean under `key`, else `false`.
    static func flag(_ request: NFKInferenceRequest, _ key: String) -> Bool {
        NFKMLXGenerationBackend.number(request, key)?.boolValue ?? false
    }
}

/// The request parameters the voice activity detectors read. Silero VAD and MarbleNet read the speech
/// threshold. Silero VAD also reads the span options, which shape the spans it forms over a clip as the
/// reference's `get_speech_timestamps` does. A live stream reports chunks, forms no spans, and reads the
/// speech threshold alone.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXVoiceActivityParameterKey)
public final class NFKMLXVoiceActivityParameterKey: NSObject {
    /// The speech probability a frame must reach to count as speech, as an `NSNumber` in `0...1` (default
    /// 0.5). Consecutive frames at or above it form one span. It overrides the configuration's
    /// `threshold` for one request. Introduced in InferKit 0.4.0.
    @objc public static let speechThreshold = "NFKMLXParameterVoiceActivitySpeechThreshold"
    /// The probability under which a chunk counts as silence inside a speech span, as an `NSNumber` in
    /// `0...1` (the reference's `neg_threshold`). The default is 0.15 under the speech threshold, and at
    /// least 0.01. Silero VAD reads it. Introduced in InferKit 0.4.0.
    @objc public static let exitThreshold = "NFKMLXParameterVoiceActivityExitThreshold"
    /// The length in seconds a span must exceed to be kept, as an `NSNumber` (default 0.25, the reference's
    /// `min_speech_duration_ms`). Silero VAD reads it. Introduced in InferKit 0.4.0.
    @objc public static let minimumSpeechSeconds = "NFKMLXParameterVoiceActivityMinimumSpeechSeconds"
    /// The silence in seconds that ends a span, as an `NSNumber` (default 0.1, the reference's
    /// `min_silence_duration_ms`). A shorter silence stays inside the span. Silero VAD reads it. Introduced
    /// in InferKit 0.4.0.
    @objc public static let minimumSilenceSeconds = "NFKMLXParameterVoiceActivityMinimumSilenceSeconds"
    /// The seconds each span grows by on both sides, as an `NSNumber` (default 0.03, the reference's
    /// `speech_pad_ms`). Two spans closer than two pads share the gap. Silero VAD reads it. Introduced in
    /// InferKit 0.4.0.
    @objc public static let speechPadSeconds = "NFKMLXParameterVoiceActivitySpeechPadSeconds"
}
