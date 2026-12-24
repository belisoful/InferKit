//
//  NFKMLXMattingBackend.swift
//  InferKitMLX
//

import Foundation
import CoreGraphics
import Metal
import InferKit
import MLX

/// How the matting backend reads inputs, tiles the work, and writes outputs.
public struct NFKMattingConfiguration: @unchecked Sendable {
    /// The channel count the forward expects for the plate, 3 (RGB) or 4 (RGBA).
    public var plateChannels: Int
    /// Color space and premultiplication for the written image.
    public var imageOptions: NFKMLXImageOptions
    /// Process the plate in `tileSize` × `tileSize` tiles (0 runs the whole image at once). A large
    /// plate is bounded in memory by running the forward tile by tile and stitching the results.
    public var tileSize: Int
    /// Also emit the alpha matte on its own, as a gray image under `NFKOutputMask`.
    public var emitsMatte: Bool
    /// Return `MTLTexture`s instead of `CGImage`s (for a Metal render pipeline).
    public var outputsTexture: Bool
    /// The device for texture output. Defaults to the system default device.
    public var device: MTLDevice?
    /// Whether the forward reads the hint under `NFKInputMask`. A model that takes the plate alone sets
    /// `false`: the backend then neither declares nor decodes a hint. Introduced in InferKit 0.4.0.
    public var readsHint: Bool

    public init(plateChannels: Int = 3,
                imageOptions: NFKMLXImageOptions = NFKMLXImageOptions(),
                tileSize: Int = 0,
                emitsMatte: Bool = false,
                outputsTexture: Bool = false,
                device: MTLDevice? = nil,
                readsHint: Bool = true) {
        precondition(plateChannels == 3 || plateChannels == 4, "plateChannels must be 3 or 4")
        self.plateChannels = plateChannels
        self.imageOptions = imageOptions
        self.tileSize = tileSize
        self.emitsMatte = emitsMatte
        self.outputsTexture = outputsTexture
        self.device = device
        self.readsHint = readsHint
    }
}

/// An InferKit backend for a bring-your-own MLX image-matting model (a green/blue-screen keyer, a
/// portrait matter, a background remover).
///
/// Where `NFKMLXModuleBackend` is single RGB image in, single RGB image out, a matting model needs an
/// alpha channel out and often a hint in. This backend carries both, through `NFKMLXImageBridge`
/// (which preserves alpha and accepts either a `CGImage` or an `MTLTexture`):
///
/// - Input: the plate under `NFKInputImage` and an optional hint (a trimap or coarse alpha) under
///   `NFKInputMask`. Each is a `CGImage` or an `MTLTexture`. A three-channel plate keeps the color stored
///   under a transparent pixel. A hint of another size than the plate resamples to the plate's size. A configuration whose `readsHint` is false takes no hint.
/// - Forward: a closure mapping the plate tensor `[H, W, C]` and the optional hint tensor `[H, W, 1]`
///   (both `0...1`) to an output tensor `[H, W, 4]` — straight foreground RGB and the alpha matte.
/// - Output: the composited RGBA image under `NFKOutputImage`, and (when `emitsMatte`) the matte on
///   its own under `NFKOutputMask`. `CGImage` by default, `MTLTexture` when the configuration asks.
///
/// See `NFKMattingConfiguration` for tiling, premultiplication, color space, and texture output.
@objc(NFKMLXMattingBackend)
public final class NFKMLXMattingBackend: NSObject, NFKInferenceBackend {

    /// Maps the plate tensor `[H, W, C]` and an optional hint tensor `[H, W, 1]` (both `0...1`) to an
    /// output tensor `[H, W, 4]` (straight foreground RGB + alpha matte, `0...1`).
    public typealias Forward = @Sendable (_ plate: MLXArray, _ hint: MLXArray?) -> MLXArray

    /// The same mapping, with the originating request available — for a model whose behavior depends on a
    /// parameter the plate cannot carry, such as SAM's click point. An error it throws fails the run.
    public typealias RequestForward = @Sendable (_ plate: MLXArray, _ hint: MLXArray?,
                                                 _ request: NFKInferenceRequest) throws -> MLXArray

    /// Makes the forward of one live stream, which carries the model's state from each frame to the next.
    /// Introduced in InferKit 0.4.0.
    public typealias StreamForwardFactory = @Sendable () -> RequestForward

    private let lifecycle: NFKMLXLifecycle<NFKMattingForwards>
    private let identifier: String
    private let ready: Bool
    private let configuration: NFKMattingConfiguration
    private let forwardInputKeys: Set<String>
    private let forwardParameterKeys: Set<String>

    public init(identifier: String = "mlx-matting",
                isReady: Bool = true,
                configuration: NFKMattingConfiguration = NFKMattingConfiguration(),
                forward: @escaping Forward) {
        self.identifier = identifier
        self.ready = isReady
        self.configuration = configuration
        self.forwardInputKeys = []
        self.forwardParameterKeys = []
        self.lifecycle = NFKMLXLifecycle(NFKMattingForwards(forward: { plate, hint, _ in forward(plate, hint) }, makeStream: nil))
        super.init()
    }

    /// - Parameters:
    ///   - identifier: The backend identifier it reports.
    ///   - isReady: Whether the backend has what it needs to run; `false` for random weights.
    ///   - configuration: How the backend reads inputs, tiles the work, and writes outputs.
    ///   - forwardInputKeys: The request inputs `requestForward` reads beyond the plate and the
    ///     hint. They join `supportedInputKeys`.
    ///   - forwardParameterKeys: The request parameters `requestForward` reads, such as SAM's click
    ///     point. They join `supportedParameterKeys`.
    ///   - requestForward: The model forward over the plate, the hint, and the request.
    ///   - streamForward: Makes the forward of a live stream for a model that carries state from frame
    ///     to frame, or nil for a model that treats each frame alone.
    public init(identifier: String = "mlx-matting",
                isReady: Bool = true,
                configuration: NFKMattingConfiguration = NFKMattingConfiguration(),
                forwardInputKeys: Set<String> = [],
                forwardParameterKeys: Set<String> = [],
                requestForward: @escaping RequestForward,
                streamForward: StreamForwardFactory? = nil) {
        self.identifier = identifier
        self.ready = isReady
        self.configuration = configuration
        self.forwardInputKeys = forwardInputKeys
        self.forwardParameterKeys = forwardParameterKeys
        self.lifecycle = NFKMLXLifecycle(NFKMattingForwards(forward: requestForward, makeStream: streamForward))
        super.init()
    }

    // MARK: NFKInferenceBackend

    @objc public var isReady: Bool { ready }

    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads: none of its own, plus whatever the request-aware
    /// forward was built to read. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { forwardParameterKeys }

    /// The request inputs the backend reads: the plate, the hint where the configuration's `readsHint` is
    /// set, and whatever the request-aware forward was built to read. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> {
        forwardInputKeys.union(configuration.readsHint ? [NFKInputImage, NFKInputMask] : [NFKInputImage])
    }

    /// The result keys the backend writes: the composite, and the matte on its own when the configuration
    /// emits it. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> {
        configuration.emitsMatte ? [NFKOutputImage, NFKOutputMask] : [NFKOutputImage]
    }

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
        let configuration = self.configuration
        Task.detached(priority: .userInitiated) {
            do {
                let outputs = try lifecycle.withState {
                    try NFKMLXMattingBackend.run(request, configuration: configuration, forward: $0.forward)
                }
                job.finish(with: NFKInferenceResult(outputs: outputs))
            } catch {
                job.finish(withError: error as NSError)
            }
        }
        return job
    }

    // MARK: Live streams

    /// Opens a live stream: each unit mattes one frame. A model built with a stream forward carries its
    /// state from each frame to the next, and `reset` starts it again; another model runs each frame
    /// alone. The stream reads the backend's model at each unit, and a stream whose model was unloaded
    /// and loaded again starts from a fresh state. Introduced in InferKit 0.4.0.
    @objc(openLiveStreamWithParameters:error:)
    public func openLiveStream(parameters: [String: Any]?) throws -> any NFKLiveStream {
        let lifecycle = self.lifecycle
        let configuration = self.configuration
        let carried = NFKMattingStreamState()
        return NFKBlockLiveStream(parameters: parameters, unitHandler: { unit, errorPointer in
            do {
                let outputs = try lifecycle.withState { forwards in
                    try NFKMLXMattingBackend.run(unit, configuration: configuration, forward: carried.forward(from: forwards))
                }
                return NFKInferenceResult(outputs: outputs)
            } catch {
                errorPointer?.pointee = error as NSError
                return nil
            }
        }, resetHandler: { carried.reset() }, closeHandler: { carried.reset() })
    }

    private static func run(_ request: NFKInferenceRequest,
                            configuration: NFKMattingConfiguration,
                            forward: RequestForward) throws -> [String: Any] {
        guard let plateValue = request.input(forKey: NFKInputImage) else {
            throw NFKMLXError.unsupportedInput
        }
        let colorSpace = configuration.imageOptions.colorSpace
        let (plateBytes, width, height) = try Self.plateBytes(from: plateValue, configuration: configuration)
        let hintValue = configuration.readsHint ? request.input(forKey: NFKInputMask) : nil
        let hint = try hintValue.map {
            try hintBytes(from: $0, colorSpace: colorSpace, width: width, height: height)
        }

        let tile = configuration.tileSize > 0 ? configuration.tileSize : max(width, height, 1)
        var result = [UInt8](repeating: 0, count: width * height * 4)
        var y = 0
        while y < height {
            let tileHeight = min(tile, height - y)
            var x = 0
            while x < width {
                let tileWidth = min(tile, width - x)
                let platePatch = subImage(plateBytes, width: width, x: x, y: y, tileWidth: tileWidth, tileHeight: tileHeight)
                let plateTensor = NFKMLXImageBridge.tensor(rgba: platePatch, width: tileWidth, height: tileHeight,
                                                           channels: configuration.plateChannels)
                let hintTensor = hint.map { hintBytes in
                    let patch = subImage(hintBytes, width: width, x: x, y: y, tileWidth: tileWidth, tileHeight: tileHeight)
                    return NFKMLXImageBridge.tensor(rgba: patch, width: tileWidth, height: tileHeight, channels: 1)
                }
                let output = try forward(plateTensor, hintTensor, request)
                eval(output)
                let (patchBytes, patchWidth, patchHeight) = try NFKMLXImageBridge.rgbaBytes(from: output)
                guard patchWidth == tileWidth, patchHeight == tileHeight else {
                    throw NFKMLXError.noOutput
                }
                place(patchBytes, tileWidth: tileWidth, tileHeight: tileHeight, into: &result, width: width, x: x, y: y)
                x += tileWidth
            }
            y += tileHeight
        }

        var outputs: [String: Any] = [:]
        outputs[NFKOutputImage] = try makeOutput(rgba: result, width: width, height: height, configuration: configuration)
        if configuration.emitsMatte {
            outputs[NFKOutputMask] = try makeOutput(rgba: matte(from: result), width: width, height: height, configuration: configuration)
        }
        return outputs
    }

    /// The plate's straight RGBA8 bytes. A three-channel plate keeps the color stored under a transparent
    /// pixel, and a four-channel plate keeps its alpha.
    static func plateBytes(from value: Any, configuration: NFKMattingConfiguration) throws
        -> (bytes: [UInt8], width: Int, height: Int) {
        let colorSpace = configuration.imageOptions.colorSpace
        guard configuration.plateChannels == 3 else {
            return try NFKMLXImageBridge.rgbaBytes(from: value, colorSpace: colorSpace)
        }
        return try NFKMLXImageBridge.opaqueBytes(from: value, opaque: .stored, colorSpace: colorSpace)
    }

    /// The hint's straight RGBA8 bytes at the plate's size.
    ///
    /// @discussion A hint of another size resamples to `width` × `height` with Pillow's bilinear filter,
    /// which averages on a reduction. The tiles index the hint by the plate's row length, so a hint read
    /// at its own size would be read sheared, or past its end.
    static func hintBytes(from value: Any, colorSpace: CGColorSpace, width: Int, height: Int) throws -> [UInt8] {
        let hint = try NFKMLXImageBridge.rgbaBytes(from: value, colorSpace: colorSpace)
        guard hint.width != width || hint.height != height else {
            return hint.bytes
        }
        guard hint.width > 0, hint.height > 0 else {
            throw NFKMLXError.unsupportedInput
        }
        return NFKMLXPILResample.resampled(hint.bytes, width: hint.width, height: hint.height,
                                           toWidth: width, toHeight: height, filter: .bilinear, channels: 4)
    }

    private static func makeOutput(rgba: [UInt8], width: Int, height: Int,
                                   configuration: NFKMattingConfiguration) throws -> Any {
        if configuration.outputsTexture {
            guard let device = configuration.device ?? MTLCreateSystemDefaultDevice() else {
                throw NFKMLXImageBridge.BridgeError.noMetalDevice
            }
            return try NFKMLXImageBridge.texture(rgba: rgba, width: width, height: height,
                                                 device: device, options: configuration.imageOptions)
        }
        return try NFKMLXImageBridge.cgImage(rgba: rgba, width: width, height: height, options: configuration.imageOptions)
    }

    // MARK: Byte-level tiling and matte (no MLX)

    /// A tile of RGBA8 bytes copied out of a larger RGBA8 buffer.
    static func subImage(_ source: [UInt8], width: Int, x: Int, y: Int, tileWidth: Int, tileHeight: Int) -> [UInt8] {
        var tile = [UInt8](repeating: 0, count: tileWidth * tileHeight * 4)
        for row in 0 ..< tileHeight {
            let sourceStart = ((y + row) * width + x) * 4
            let tileStart = row * tileWidth * 4
            for index in 0 ..< (tileWidth * 4) {
                tile[tileStart + index] = source[sourceStart + index]
            }
        }
        return tile
    }

    /// Copies a tile of RGBA8 bytes into a larger RGBA8 buffer at (x, y).
    static func place(_ tile: [UInt8], tileWidth: Int, tileHeight: Int, into destination: inout [UInt8], width: Int, x: Int, y: Int) {
        for row in 0 ..< tileHeight {
            let destinationStart = ((y + row) * width + x) * 4
            let tileStart = row * tileWidth * 4
            for index in 0 ..< (tileWidth * 4) {
                destination[destinationStart + index] = tile[tileStart + index]
            }
        }
    }

    /// A gray RGBA image whose value is the alpha of the input, so the matte can be shown on its own.
    static func matte(from rgba: [UInt8]) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: rgba.count)
        var index = 0
        while index < rgba.count {
            let alpha = rgba[index + 3]
            out[index] = alpha; out[index + 1] = alpha; out[index + 2] = alpha; out[index + 3] = 255
            index += 4
        }
        return out
    }
}

extension NFKMLXMattingBackend: NFKMLXReloading {

    var canReload: Bool { lifecycle.canReload }

    func setLoadOptions(_ options: NFKMLXLoadOptions) {
        lifecycle.setLoadOptions(options)
    }

    func enableReload(_ build: @escaping () throws -> any NFKInferenceBackend, measurement: NFKMLXLoadMeasurement?) {
        lifecycle.enableReload(building: build, as: NFKMLXMattingBackend.self, measurement: measurement) {
            try $0.lifecycle.loadedState()
        }
    }
}

/// A matting backend's forwards for one load: the per-frame forward, and the maker of a live stream's.
final class NFKMattingForwards: @unchecked Sendable {
    let forward: NFKMLXMattingBackend.RequestForward
    let makeStream: NFKMLXMattingBackend.StreamForwardFactory?

    init(forward: @escaping NFKMLXMattingBackend.RequestForward, makeStream: NFKMLXMattingBackend.StreamForwardFactory?) {
        self.forward = forward
        self.makeStream = makeStream
    }
}

/// The forward one live stream runs, made from the load it first ran on. The stream answers one unit at a
/// time, so the state needs no lock of its own.
final class NFKMattingStreamState: @unchecked Sendable {
    private var load: NFKMattingForwards?
    private var step: NFKMLXMattingBackend.RequestForward?

    func forward(from forwards: NFKMattingForwards) -> NFKMLXMattingBackend.RequestForward {
        if load !== forwards || step == nil {
            load = forwards
            step = forwards.makeStream?() ?? forwards.forward
        }
        return step!
    }

    func reset() {
        load = nil
        step = nil
    }
}
