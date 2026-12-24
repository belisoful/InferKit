//
//  NFKVisionIterativeSegmentationBackend.swift
//  InferKitAppleSwift
//

import CoreGraphics
import Foundation
import InferKit
import Vision

/// The request parameters ``NFKVisionIterativeSegmentationBackend`` reads. Every one of them is
/// normalized 0...1 with the origin at the top left, as `NFKDetection.boundingBox` is.
/// Introduced in InferKit 0.4.0.
@objc(NFKVisionIterativeSegmentationParameterKey)
public final class NFKVisionIterativeSegmentationParameterKey: NSObject {

    /// The point the subject sits on, as an `NSArray` of two numbers `[x, y]`. A request names this
    /// or ``seedBox``.
    @objc public static let seedPoint = "NFKVisionSegmentationSeedPoint"

    /// A box around the subject, as an `NSArray` of four numbers `[x, y, width, height]`. A request
    /// names this or ``seedPoint``.
    @objc public static let seedBox = "NFKVisionSegmentationSeedBox"

    /// Points the mask must cover, as an `NSArray` of `[x, y]` arrays. They refine a seed.
    @objc public static let includedPoints = "NFKVisionSegmentationIncludedPoints"

    /// Points the mask must leave out, as an `NSArray` of `[x, y]` arrays. They refine a seed.
    @objc public static let excludedPoints = "NFKVisionSegmentationExcludedPoints"

    /// The part of the image to read, as an `NSArray` of four numbers `[x, y, width, height]`. The
    /// whole image by default.
    @objc public static let regionOfInterest = "NFKVisionSegmentationRegionOfInterest"
}

/// What the segmenter's downloaded assets are doing. Introduced in InferKit 0.4.0.
@objc public enum NFKVisionIterativeSegmentationAssetState: Int, Sendable {
    /// The assets are on the machine and a request runs now.
    case ready = 0
    /// The system is fetching them; `prepare()` started the fetch or found it running.
    case downloading = 1
    /// They are absent and no fetch is running. `prepare()` starts one.
    case absent = 2
    /// The framework reported an error, or did not answer within `assetTimeout`.
    case failed = 3
}

#if compiler(>=6.4)

/// Segments the subject a caller points at, with Vision's `GenerateIterativeSegmentationRequest`,
/// which ships only in Vision's Swift module.
///
/// The request takes a seed and refines it: a point on the subject or a box around it starts the
/// mask, and further points add to or cut from what the first mask covered. The segmenter runs a
/// model the system downloads once.
///
/// - Input: `NFKInputImage`.
/// - Parameters: ``NFKVisionIterativeSegmentationParameterKey``, all normalized with the origin at
///   the top left. A request names a seed point or a seed box.
/// - Output: the mask under `NFKOutputMask`, a gray `CGImage` the size Vision returns, as the MLX
///   matting backends write theirs.
///
/// `NFKMLXSAM` and `NFKMLXSAM2` are the alternatives on chosen weights, and SAM 2 tracks a subject
/// through video, which this does not. `NFKVisionSegmentationBackend` in the core needs no prompt
/// and no download, and segments people and salient subjects rather than a chosen one.
///
/// Needs macOS 27 / iOS 27 and a build with the macOS 27 SDK. Introduced in InferKit 0.4.0.
@available(macOS 27, iOS 27, *)
@objc(NFKVisionIterativeSegmentationBackend)
public final class NFKVisionIterativeSegmentationBackend: NSObject, NFKInferenceBackend {

    /// How much work the segmenter spends on a mask, as `NFKVisionSegmentationBackend` states it.
    /// `.balanced` by default.
    @objc public var quality: NFKVisionSegmentationQuality = .balanced

    /// How long a request waits for Vision, in seconds. Reaching it is reported as
    /// `kNFKError_InferenceBackendFailure`. Default 60.
    @objc public var responseTimeout: TimeInterval = 60

    /// How long a reading of the asset state waits, in seconds. Reaching it reads as `.failed`,
    /// because the state is unknown. Default 5.
    @objc public var assetTimeout: TimeInterval = 5

    @objc public override init() {
        super.init()
    }

    /// What the downloaded assets are doing now.
    @objc public var assetState: NFKVisionIterativeSegmentationAssetState {
        let outcome = NFKAppleOutcome<Int>()
        let semaphore = DispatchSemaphore(value: 0)
        let task = Task.detached(priority: .userInitiated) {
            let request = GenerateIterativeSegmentationRequest(seedPoint: NormalizedPoint(x: 0.5, y: 0.5))
            switch await request.assetStatus {
            case .ready: outcome.succeed(NFKVisionIterativeSegmentationAssetState.ready.rawValue)
            case .downloading: outcome.succeed(NFKVisionIterativeSegmentationAssetState.downloading.rawValue)
            case .notReady: outcome.succeed(NFKVisionIterativeSegmentationAssetState.absent.rawValue)
            case .error: outcome.succeed(NFKVisionIterativeSegmentationAssetState.failed.rawValue)
            @unknown default: outcome.succeed(NFKVisionIterativeSegmentationAssetState.failed.rawValue)
            }
            semaphore.signal()
        }
        do {
            try NFKAppleWait.wait(semaphore, seconds: assetTimeout, cancelling: task,
                                  code: .error_InferenceNotReady, reason: "Vision did not report its asset state")
            return NFKVisionIterativeSegmentationAssetState(rawValue: try outcome.value()) ?? .failed
        } catch {
            return .failed
        }
    }

    @objc public var isReady: Bool { assetState == .ready }

    @objc public var backendIdentifier: String { "vision-iterative-segmentation" }

    @objc public var supportedInputKeys: Set<String> { [NFKInputImage] }

    @objc public var supportedOutputKeys: Set<String> { [NFKOutputMask] }

    @objc public var supportedParameterKeys: Set<String> {
        [NFKVisionIterativeSegmentationParameterKey.seedPoint,
         NFKVisionIterativeSegmentationParameterKey.seedBox,
         NFKVisionIterativeSegmentationParameterKey.includedPoints,
         NFKVisionIterativeSegmentationParameterKey.excludedPoints,
         NFKVisionIterativeSegmentationParameterKey.regionOfInterest]
    }

    /// Fetches the segmenter's assets, so the first request does not wait for them. The asset state
    /// after the fetch decides the outcome: anything short of ready reports
    /// `kNFKError_InferenceNotReady`, which makes a pending or refused download a backend that is
    /// not ready rather than a request that fails.
    @objc(prepareWithError:)
    public func prepare() throws {
        switch assetState {
        case .ready:
            return
        case .downloading:
            throw NFKAppleImage.error(.error_InferenceNotReady, "the segmenter's assets are still downloading")
        case .failed:
            throw NFKAppleImage.error(.error_InferenceNotReady, "the segmenter's asset state is unknown")
        case .absent:
            break
        }

        let outcome = NFKAppleOutcome<Bool>()
        let semaphore = DispatchSemaphore(value: 0)
        let task = Task.detached(priority: .userInitiated) {
            do {
                let request = GenerateIterativeSegmentationRequest(seedPoint: NormalizedPoint(x: 0.5, y: 0.5))
                try await request.downloadAssets()
                outcome.succeed(true)
            } catch {
                outcome.fail(error)
            }
            semaphore.signal()
        }
        // The download runs for as long as it runs; the wait only bounds this call, and the task it
        // started keeps fetching.
        if semaphore.wait(timeout: .now() + responseTimeout) == .timedOut {
            throw NFKAppleImage.error(.error_InferenceNotReady, "the segmenter's assets are still downloading")
        }
        _ = task
        _ = try outcome.value()
        try Self.requireReady(assetState)
    }

    // Vision's `downloadAssets()` returns without an error on a machine where it installs nothing,
    // so the state a fetch leaves behind decides its outcome, not the call's own return.
    static func requireReady(_ state: NFKVisionIterativeSegmentationAssetState) throws {
        switch state {
        case .ready:
            return
        case .downloading:
            throw NFKAppleImage.error(.error_InferenceNotReady, "the segmenter's assets are still downloading")
        case .absent:
            throw NFKAppleImage.error(.error_InferenceNotReady,
                                      "Vision reported no error and installed no segmenter assets")
        case .failed:
            throw NFKAppleImage.error(.error_InferenceNotReady, "the segmenter's asset state is unknown")
        }
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        guard let image = NFKAppleImage.cgImage(in: request, key: NFKInputImage) else {
            throw NFKAppleImage.error(.error_InferenceMissingInput,
                                      "the request carries no image under NFKInputImage")
        }
        let prompt = try Self.prompt(in: request)
        let level = quality

        let outcome = NFKAppleOutcome<NFKInferenceResult>()
        let semaphore = DispatchSemaphore(value: 0)
        let task = Task.detached(priority: .userInitiated) {
            do {
                let segmentation = try Self.request(for: prompt, quality: level)
                guard let observation = try await segmentation.perform(on: image) else {
                    throw NFKAppleImage.error(.error_InferenceBackendFailure,
                                              "Vision found no subject at the seed")
                }
                let mask = try observation.cgImage
                outcome.succeed(NFKInferenceResult(outputs: [NFKOutputMask: mask]))
            } catch {
                outcome.fail(error)
            }
            semaphore.signal()
        }
        try NFKAppleWait.wait(semaphore, seconds: responseTimeout, cancelling: task,
                              code: .error_InferenceBackendFailure, reason: "Vision did not finish the mask")
        return try outcome.value()
    }

    // MARK: The prompt

    /// A seed and its refinements, in the contract's geometry, carried into the task that builds the
    /// Vision request.
    struct Prompt: Sendable {
        var seedPoint: CGPoint?
        var seedBox: CGRect?
        var included: [CGPoint] = []
        var excluded: [CGPoint] = []
        var regionOfInterest: CGRect?
    }

    static func prompt(in request: NFKInferenceRequest) throws -> Prompt {
        typealias Key = NFKVisionIterativeSegmentationParameterKey
        var prompt = Prompt()
        prompt.seedPoint = point(request.parameter(forKey: Key.seedPoint))
        prompt.seedBox = rect(request.parameter(forKey: Key.seedBox))
        prompt.included = points(request.parameter(forKey: Key.includedPoints))
        prompt.excluded = points(request.parameter(forKey: Key.excludedPoints))
        prompt.regionOfInterest = rect(request.parameter(forKey: Key.regionOfInterest))
        if prompt.seedPoint == nil, prompt.seedBox == nil {
            throw NFKAppleImage.error(.error_InferenceMissingInput,
                                      "the request names no subject: set \(Key.seedPoint) or \(Key.seedBox)")
        }
        return prompt
    }

    /// Vision normalizes with the origin at the lower left and the contract with the origin at the
    /// top left, so every point and box crossing the boundary is flipped. A missing flip segments
    /// whatever sits at the mirrored height, which looks like a plausible mask.
    @available(macOS 27, iOS 27, *)
    static func request(for prompt: Prompt,
                        quality: NFKVisionSegmentationQuality) throws -> GenerateIterativeSegmentationRequest {
        let segmentation: GenerateIterativeSegmentationRequest
        if let seed = prompt.seedPoint {
            segmentation = GenerateIterativeSegmentationRequest(seedPoint: flipped(seed))
        } else if let box = prompt.seedBox {
            segmentation = GenerateIterativeSegmentationRequest(seedBox: flipped(box))
        } else {
            throw NFKAppleImage.error(.error_InferenceMissingInput, "the request names no subject")
        }
        switch quality {
        case .accurate: segmentation.qualityLevel = .accurate
        case .fast: segmentation.qualityLevel = .fast
        default: segmentation.qualityLevel = .balanced
        }
        if let region = prompt.regionOfInterest {
            segmentation.regionOfInterest = flipped(region)
        }
        for point in prompt.included {
            try segmentation.addIncludedPoint(flipped(point))
        }
        for point in prompt.excluded {
            try segmentation.addExcludedPoint(flipped(point))
        }
        return segmentation
    }

    @available(macOS 27, iOS 27, *)
    static func flipped(_ point: CGPoint) -> NormalizedPoint {
        NormalizedPoint(x: point.x, y: 1.0 - point.y)
    }

    @available(macOS 27, iOS 27, *)
    static func flipped(_ rect: CGRect) -> NormalizedRect {
        NormalizedRect(x: rect.origin.x,
                       y: 1.0 - (rect.origin.y + rect.size.height),
                       width: rect.size.width,
                       height: rect.size.height)
    }

    static func point(_ value: Any?) -> CGPoint? {
        guard let numbers = value as? [NSNumber], numbers.count >= 2 else {
            return nil
        }
        return CGPoint(x: numbers[0].doubleValue, y: numbers[1].doubleValue)
    }

    static func points(_ value: Any?) -> [CGPoint] {
        guard let list = value as? [Any] else {
            return []
        }
        return list.compactMap { point($0) }
    }

    static func rect(_ value: Any?) -> CGRect? {
        guard let numbers = value as? [NSNumber], numbers.count >= 4 else {
            return nil
        }
        return CGRect(x: numbers[0].doubleValue, y: numbers[1].doubleValue,
                      width: numbers[2].doubleValue, height: numbers[3].doubleValue)
    }
}

#endif
