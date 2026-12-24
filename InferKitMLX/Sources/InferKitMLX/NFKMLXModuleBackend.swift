//
//  NFKMLXModuleBackend.swift
//  InferKitMLX
//

import Foundation
import CoreGraphics
import Metal
import InferKit
import MLX

/// An InferKit backend for a bring-your-own MLX image model.
///
/// The bundled `NFKMLXBackend` runs the Stable Diffusion releases this package implements.
/// A custom architecture (a model you built with `MLXNN`, e.g. a super-resolution or style network
/// that this package does not ship) plugs in here: supply a `forward` closure that maps an input
/// `MLXArray` to an output `MLXArray`, and this backend handles the InferKit contract and the
/// image bridge around it.
///
/// The image bridge is InferKitMLX's Stable Diffusion `Image` helper: a `CGImage` under
/// `NFKInputImage` becomes an `[H, W, 3]` `MLXArray` with values in `0...1`, the closure runs, and
/// the returned array becomes a `CGImage` under `NFKOutputImage`. A closure that needs a different
/// layout or normalization does that reshaping itself. Because a Swift closure over `MLXArray` is
/// not representable in Objective-C, this backend is constructed from Swift; an Objective-C consumer
/// still drives it through the `NFKInferenceBackend` protocol.
///
/// An image with an alpha channel reads as its stored color with the alpha dropped, as Pillow's
/// `convert("RGB")` and OpenCV's `imread` read it: a transparent pixel keeps its color where the image
/// stores one. A backend built with `carriesAlpha` returns the input's alpha on its three-channel
/// output, resampled to the output's size.
@objc(NFKMLXModuleBackend)
public final class NFKMLXModuleBackend: NSObject, NFKInferenceBackend {

    public typealias Forward = @Sendable (MLXArray) -> MLXArray

    /// A forward that also reads the request, for a model conditioned on more than the input image
    /// (a style image under `NFKInputControl`, a per-request strength). An error it throws fails the run.
    public typealias RequestForward = @Sendable (_ image: MLXArray, _ request: NFKInferenceRequest) throws -> MLXArray

    private let lifecycle: NFKMLXLifecycle<RequestForward>
    private let identifier: String
    private let ready: Bool
    private let forwardInputKeys: Set<String>
    private let forwardParameterKeys: Set<String>
    private let carriesAlpha: Bool

    /// - Parameters:
    ///   - identifier: The value reported by `backendIdentifier`.
    ///   - isReady: Whether the model's weights are already loaded. A closure that lazily loads on
    ///     first call passes `true`; one that needs an explicit load step passes `false` and the
    ///     consumer loads before submitting work.
    ///   - carriesAlpha: Whether a three-channel output takes the input image's alpha. An image
    ///     restorer passes `true`; a model whose output is a map of the image leaves it `false`, and
    ///     its output is opaque.
    ///   - forward: Maps an input image tensor to an output image tensor.
    public init(identifier: String = "mlx-module",
                isReady: Bool = true,
                carriesAlpha: Bool = false,
                forward: @escaping Forward) {
        self.identifier = identifier
        self.ready = isReady
        self.forwardInputKeys = []
        self.forwardParameterKeys = []
        self.carriesAlpha = carriesAlpha
        self.lifecycle = NFKMLXLifecycle({ image, _ in forward(image) })
        super.init()
    }

    /// The request-aware form: `forward` receives the bridged input image and the request it came from.
    ///
    /// - Parameters:
    ///   - identifier: The value reported by `backendIdentifier`.
    ///   - isReady: Whether the model's weights are already loaded.
    ///   - carriesAlpha: Whether a three-channel output takes the input image's alpha.
    ///   - forwardInputKeys: The request inputs `requestForward` reads beyond `NFKInputImage`, such
    ///     as a style image under `NFKInputControl`. They join `supportedInputKeys`.
    ///   - forwardParameterKeys: The request parameters `requestForward` reads, such as
    ///     `NFKParameterStrength`. They join `supportedParameterKeys`.
    ///   - requestForward: Maps an input image tensor and its request to an output image tensor.
    public init(identifier: String = "mlx-module",
                isReady: Bool = true,
                carriesAlpha: Bool = false,
                forwardInputKeys: Set<String> = [],
                forwardParameterKeys: Set<String> = [],
                requestForward: @escaping RequestForward) {
        self.identifier = identifier
        self.ready = isReady
        self.forwardInputKeys = forwardInputKeys
        self.forwardParameterKeys = forwardParameterKeys
        self.carriesAlpha = carriesAlpha
        self.lifecycle = NFKMLXLifecycle(requestForward)
        super.init()
    }

    // MARK: NFKInferenceBackend

    @objc public var isReady: Bool { ready }

    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads: none of its own, plus whatever the request-aware
    /// forward was built to read. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { forwardParameterKeys }

    /// The request inputs the backend reads: the image, plus whatever the request-aware forward was
    /// built to read. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { forwardInputKeys.union([NFKInputImage]) }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputImage] }

    /// `NFKModelInfoResidentBytes` and `NFKModelInfoPeakBytes` from the last measured load, and
    /// `NFKModelInfoResidency` from a build with load options; empty before either. Introduced in
    /// InferKit 0.4.0.
    @objc public var modelInfo: [String: Any] { lifecycle.modelInfo(over: [:]) }

    // MARK: Unloading

    /// Frees the forward and the model it holds, then MLX's cache; the next run or ``prepare()`` loads the
    /// model again. It does nothing for a backend built from a closure alone, which has no source to load
    /// from: only one that `NFKMLXModelRegistry` or a download factory built from weights can unload. With
    /// runs in flight, the model is freed when the last of them ends. Introduced in InferKit 0.4.0.
    @objc public func unload() {
        lifecycle.unload()
    }

    /// Whether the backend holds its model. Introduced in InferKit 0.4.0.
    @objc public var isLoaded: Bool { lifecycle.isLoaded }

    /// The rise in MLX's active memory over the model's last load, or 0 while it is unloaded or before a
    /// measured load. Introduced in InferKit 0.4.0.
    @objc public var residentByteCount: Int { lifecycle.residentByteCount }

    /// The peak of MLX's active memory during the model's last measured load, above its level before it.
    /// Introduced in InferKit 0.4.0.
    @objc public var peakByteCount: Int { lifecycle.peakByteCount }

    /// The load options the backend was built with, keyed by `NFKModelLoadOption*` keys, as requested with
    /// defaults filled; empty for a backend built without options. Introduced in InferKit 0.4.0.
    @objc public var loadOptionValues: [String: Any] { lifecycle.loadOptionValues }

    /// Loads the model when it is unloaded. Introduced in InferKit 0.4.0.
    @objc(prepareWithError:)
    public func prepare() throws {
        try lifecycle.prepare()
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        let job = submitInferenceJob(for: request)
        let semaphore = DispatchSemaphore(value: 0)
        job.completionHandler = { _ in semaphore.signal() }
        semaphore.wait()
        if let result = job.result {
            return result
        }
        if let error = job.error {
            throw error
        }
        throw NFKMLXError.noOutput
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        let job = NFKInferenceJob()
        let lifecycle = self.lifecycle
        let carriesAlpha = self.carriesAlpha
        Task.detached(priority: .userInitiated) {
            do {
                let cgImage = try lifecycle.withState {
                    try NFKMLXModuleBackend.run(request, carriesAlpha: carriesAlpha, forward: $0)
                }
                job.finish(with: NFKInferenceResult(outputs: [NFKOutputImage: cgImage]))
            } catch {
                job.finish(withError: error as NSError)
            }
        }
        return job
    }

    private static func run(_ request: NFKInferenceRequest, carriesAlpha: Bool,
                            forward: RequestForward) throws -> CGImage {
        guard let value = request.input(forKey: NFKInputImage) else {
            throw NFKMLXError.unsupportedInput
        }
        let source = try storedColor(of: value)
        let input = NFKMLXImageBridge.tensor(rgba: source.color, width: source.width, height: source.height,
                                             channels: 3)
        let output = try forward(input, request)
        eval(output)
        var result = try NFKMLXImageBridge.rgbaBytes(from: output)
        if carriesAlpha, let alpha = source.alpha, output.dim(-1) == 3 {
            let resized = NFKMLXImagePreparation.pillowResized(plane: alpha, width: source.width,
                                                               height: source.height, toWidth: result.width,
                                                               toHeight: result.height)
            for pixel in resized.indices {
                result.bytes[pixel * 4 + 3] = resized[pixel]
            }
        }
        return try NFKMLXImageBridge.cgImage(rgba: result.bytes, width: result.width, height: result.height,
                                             options: NFKMLXImageOptions())
    }

    /// The input image's color with its alpha dropped, and its alpha plane when any pixel is not opaque.
    ///
    /// @discussion
    /// - `CGImage` or `CVPixelBuffer` with alpha → the color `NFKMLXImageBridge.droppingAlpha` keeps: every
    ///   stored byte of a straight 8-bit RGBA image, and the straight color of any other layout.
    /// - `MTLTexture` → its bytes as stored, which the bridge reads as straight color.
    /// - An opaque image → its color, and no alpha plane.
    static func storedColor(of value: Any) throws -> (color: [UInt8], alpha: [UInt8]?, width: Int, height: Int) {
        let space = CGColorSpaceCreateDeviceRGB()
        let straight = try NFKMLXImageBridge.rgbaBytes(from: value, colorSpace: space)
        let alpha = stride(from: 3, to: straight.bytes.count, by: 4).map { straight.bytes[$0] }
        guard alpha.contains(where: { $0 != 255 }) else {
            return (straight.bytes, nil, straight.width, straight.height)
        }
        guard !(value is MTLTexture) else {
            return (straight.bytes, alpha, straight.width, straight.height)
        }
        let opaque = NFKMLXImageBridge.droppingAlpha(try NFKMLXImageBridge.cgImage(fromValue: value))
        let stored = NFKMLXImageBridge.rgbaBytes(from: opaque, colorSpace: space)
        return (stored.bytes, alpha, straight.width, straight.height)
    }
}

extension NFKMLXModuleBackend: NFKMLXReloading {

    var canReload: Bool { lifecycle.canReload }

    func setLoadOptions(_ options: NFKMLXLoadOptions) {
        lifecycle.setLoadOptions(options)
    }

    func enableReload(_ build: @escaping () throws -> any NFKInferenceBackend, measurement: NFKMLXLoadMeasurement?) {
        lifecycle.enableReload(building: build, as: NFKMLXModuleBackend.self, measurement: measurement) {
            try $0.lifecycle.loadedState()
        }
    }
}
