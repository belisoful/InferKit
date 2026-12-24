//
//  NFKMLXDiffusionBackend.swift
//  InferKitMLX
//

import Foundation
import CoreGraphics
import Metal
import InferKit
import MLX

/// How the diffusion backend samples, reads its input image, and writes its output.
public struct NFKDiffusionConfiguration: @unchecked Sendable {
    /// Number of denoising steps. Few-step distilled models use 1–8; base SD uses 20–50.
    public var steps: Int
    /// Classifier-free guidance weight, handed to the denoise closure to apply.
    public var guidanceScale: Float
    /// Image-to-image / inpaint source retention, in `0...1`. `1` runs every step; a lower value skips
    /// the early (high-noise) steps so more of the source survives.
    public var strength: Double
    /// The latent's channel count. A pixel-space reference model uses 3 or 4; a VAE-latent model uses 4.
    public var latentChannels: Int
    /// The channel count `NFKInputImage` is bridged into: 3 for RGB, each transparent pixel keeping its
    /// stored color as diffusers' `load_image` keeps it, or 4 to carry alpha.
    public var plateChannels: Int
    /// Seed for the initial noise. A fixed value gives a repeatable result; `nil` uses a constant
    /// default so a run without a seed is still deterministic.
    public var seed: UInt64?
    /// Color space and premultiplication for the written image.
    public var imageOptions: NFKMLXImageOptions
    /// Return an `MTLTexture` instead of a `CGImage`.
    public var outputsTexture: Bool
    /// The device for texture output. Defaults to the system default device.
    public var device: MTLDevice?
    /// The result key the decoded image is stored under. Defaults to `NFKOutputImage`.
    public var outputKey: String
    /// A cheap latent-to-RGB map that turns each step's latent into a thumbnail, reported as the
    /// job's partial result. `nil` reports progress without a picture.
    ///
    /// A full decode per step costs more than the sampling; this is a 1×1 convolution over the
    /// channel axis, so a preview is effectively free. See ``NFKDiffusionLatentPreview``.
    public var latentPreview: NFKDiffusionLatentPreview?
    /// How many steps pass between previews. `1` previews every step.
    public var previewEverySteps: Int

    public init(steps: Int = 20,
                guidanceScale: Float = 1,
                strength: Double = 1,
                latentChannels: Int = 3,
                plateChannels: Int = 3,
                seed: UInt64? = nil,
                imageOptions: NFKMLXImageOptions = NFKMLXImageOptions(),
                outputsTexture: Bool = false,
                device: MTLDevice? = nil,
                outputKey: String = NFKOutputImage,
                latentPreview: NFKDiffusionLatentPreview? = nil,
                previewEverySteps: Int = 1) {
        self.steps = steps
        self.guidanceScale = guidanceScale
        self.strength = strength
        self.latentChannels = latentChannels
        self.plateChannels = plateChannels
        self.seed = seed
        self.imageOptions = imageOptions
        self.outputsTexture = outputsTexture
        self.device = device
        self.outputKey = outputKey
        self.latentPreview = latentPreview
        self.previewEverySteps = max(previewEverySteps, 1)
    }
}

/// What `encode` hands the loop: the conditioning the denoise closure reads, the latent size, and —
/// for image-to-image and inpainting — a clean source latent and a mask.
public struct NFKDiffusionContext {
    /// Conditioning tensors the denoise closure consumes (text embeddings, a control image, a target).
    public var conditioning: [String: MLXArray]
    /// The latent (and output) width in pixels.
    public var width: Int
    /// The latent (and output) height in pixels.
    public var height: Int
    /// A clean latent to noise from for image-to-image / inpainting. `nil` runs text-to-image.
    public var sourceLatent: MLXArray?
    /// An inpaint mask `[H, W, 1]`, `1` where the model regenerates and `0` where the source is kept.
    public var mask: MLXArray?
    /// A starting latent `[H, W, C]` for text-to-image, in place of the loop's own seeded noise. A
    /// caller reproducing another implementation's run supplies that implementation's initial latent
    /// here, which compares the sampler and the networks without also having to match a random source.
    public var initialLatent: MLXArray?

    public init(conditioning: [String: MLXArray] = [:],
                width: Int,
                height: Int,
                sourceLatent: MLXArray? = nil,
                mask: MLXArray? = nil,
                initialLatent: MLXArray? = nil) {
        self.conditioning = conditioning
        self.width = width
        self.height = height
        self.sourceLatent = sourceLatent
        self.mask = mask
        self.initialLatent = initialLatent
    }
}

/// An InferKit backend for a bring-your-own MLX diffusion model.
///
/// Where `NFKMLXModuleBackend` and `NFKMLXMattingBackend` run a single forward, a diffusion model
/// runs an iterative sampler: encode conditioning, start from noise, denoise over N steps through a
/// scheduler, then decode. This backend owns that loop, the InferKit contract (progress per step,
/// cancellation between steps), and the image bridge; the consumer supplies three closures and a
/// scheduler:
///
/// - `encode`: request + bridged input image `[H, W, plateChannels]` + optional mask `[H, W, 1]` →
///   an `NFKDiffusionContext` (conditioning, output size, optional source latent and mask).
/// - `denoise`: latent + timestep + context + guidance → the model's prediction for that step.
/// - `decode`: the final latent → an image tensor `[H, W, C]` in `0...1`.
/// - `scheduler`: the sampler (see `NFKDDIMScheduler`).
///
/// Text-to-image runs when `encode` returns no source latent; a source latent starts image-to-image
/// (with `NFKParameterStrength`); a source latent and a mask run inpainting, compositing the kept
/// region back each step. The result carries the decoded image under `configuration.outputKey`.
///
/// A run executes inside `NFKMLXErrorScope`: an MLX error an `encode`, `denoise`, or `decode` closure
/// raises, such as a shape the network does not take, fails the job with
/// `NFKMLXError.runtimeFailure` and leaves the process running. A request whose number no run can take,
/// such as a step count of 0, fails with `kNFKError_InferenceUnsupported` before it starts, and a
/// cancelled run ends at its step, before the decode.
///
/// Because the closures are Swift over `MLXArray`, the backend is constructed from Swift (directly or
/// through `NFKMLXModelRegistry`); an Objective-C consumer drives it through `NFKInferenceBackend`.
@objc(NFKMLXDiffusionBackend)
public final class NFKMLXDiffusionBackend: NSObject, NFKInferenceBackend {

    /// Maps the request and bridged inputs to a diffusion context. Runs on the inference thread.
    public typealias Encode = @Sendable (_ request: NFKInferenceRequest, _ image: MLXArray?, _ mask: MLXArray?) throws -> NFKDiffusionContext
    /// The model forward: predicts (per the scheduler's prediction type) for one step.
    public typealias Denoise = @Sendable (_ latent: MLXArray, _ timestep: NFKDiffusionTimestep, _ context: NFKDiffusionContext, _ guidanceScale: Float) -> MLXArray
    /// Maps the final latent to an image tensor `[H, W, C]` in `0...1` (identity, or a VAE decode).
    public typealias Decode = @Sendable (_ latent: MLXArray) -> MLXArray
    /// Maps the final latent to an image tensor `[H, W, C]` in `0...1` with the run's context in hand,
    /// for a model whose output depends on what `encode` recorded, such as the input's size.
    /// Introduced in InferKit 0.4.0.
    public typealias ContextDecode = @Sendable (_ latent: MLXArray, _ context: NFKDiffusionContext) -> MLXArray

    private let identifier: String
    private let ready: Bool
    private let configuration: NFKDiffusionConfiguration
    private let scheduler: any NFKDiffusionScheduler
    private let schedulerForRequest: ((NFKInferenceRequest) -> (any NFKDiffusionScheduler)?)?
    private let encode: Encode
    private let denoise: Denoise
    private let decode: ContextDecode
    private let encodedInputKeys: Set<String>
    private let encodedParameterKeys: Set<String>

    /// - Parameters:
    ///   - identifier: The backend identifier it reports.
    ///   - isReady: Whether the backend has what it needs to run; `false` for random weights.
    ///   - configuration: The step count, guidance, and output key a request starts from.
    ///   - scheduler: The noise schedule the loop steps through.
    ///   - encodedInputKeys: The request inputs `encode` reads beyond the image and the mask, such
    ///     as the prompt of a text-to-image model. They join `supportedInputKeys`.
    ///   - encodedParameterKeys: The request parameters `encode` reads beyond the sampling keys the
    ///     loop itself reads, such as an output size. They join `supportedParameterKeys`.
    ///   - schedulerForRequest: A sampler built for one request from its parameters, such as a
    ///     consistency sampler at a requested `eta`; nil, or a nil return, runs `scheduler`.
    ///     Introduced in InferKit 0.4.0.
    ///   - encode: Maps the request and its bridged image and mask to the diffusion context.
    ///   - denoise: The model forward for one step.
    ///   - decode: Maps the final latent to an image tensor; the identity by default.
    public convenience init(identifier: String = "mlx-diffusion",
                            isReady: Bool = true,
                            configuration: NFKDiffusionConfiguration = NFKDiffusionConfiguration(),
                            scheduler: any NFKDiffusionScheduler = NFKDDIMScheduler(),
                            encodedInputKeys: Set<String> = [],
                            encodedParameterKeys: Set<String> = [],
                            schedulerForRequest: ((NFKInferenceRequest) -> (any NFKDiffusionScheduler)?)? = nil,
                            encode: @escaping Encode,
                            denoise: @escaping Denoise,
                            decode: @escaping Decode = { $0 }) {
        self.init(identifier: identifier, isReady: isReady, configuration: configuration, scheduler: scheduler,
                  encodedInputKeys: encodedInputKeys, encodedParameterKeys: encodedParameterKeys,
                  schedulerForRequest: schedulerForRequest, encode: encode, denoise: denoise,
                  contextDecode: { latent, _ in decode(latent) })
    }

    /// The initializer for a model whose decode reads the run's context. Introduced in InferKit 0.4.0.
    ///
    /// - Parameters:
    ///   - identifier: The backend identifier it reports.
    ///   - isReady: Whether the backend has what it needs to run; `false` for random weights.
    ///   - configuration: The step count, guidance, and output key a request starts from.
    ///   - scheduler: The noise schedule the loop steps through.
    ///   - encodedInputKeys: The request inputs `encode` reads beyond the image and the mask. They join
    ///     `supportedInputKeys`.
    ///   - encodedParameterKeys: The request parameters `encode` reads beyond the sampling keys the
    ///     loop itself reads. They join `supportedParameterKeys`.
    ///   - schedulerForRequest: A sampler built for one request from its parameters; nil, or a nil
    ///     return, runs `scheduler`.
    ///   - encode: Maps the request and its bridged image and mask to the diffusion context.
    ///   - denoise: The model forward for one step.
    ///   - contextDecode: Maps the final latent and the context `encode` returned to an image tensor.
    public init(identifier: String = "mlx-diffusion",
                isReady: Bool = true,
                configuration: NFKDiffusionConfiguration = NFKDiffusionConfiguration(),
                scheduler: any NFKDiffusionScheduler = NFKDDIMScheduler(),
                encodedInputKeys: Set<String> = [],
                encodedParameterKeys: Set<String> = [],
                schedulerForRequest: ((NFKInferenceRequest) -> (any NFKDiffusionScheduler)?)? = nil,
                encode: @escaping Encode,
                denoise: @escaping Denoise,
                contextDecode: @escaping ContextDecode) {
        self.identifier = identifier
        self.ready = isReady
        self.configuration = configuration
        self.scheduler = scheduler
        self.schedulerForRequest = schedulerForRequest
        self.encodedInputKeys = encodedInputKeys
        self.encodedParameterKeys = encodedParameterKeys
        self.encode = encode
        self.denoise = denoise
        self.decode = contextDecode
        super.init()
    }

    // MARK: NFKInferenceBackend

    @objc public var isReady: Bool { ready }

    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads: the sampling keys the loop resolves, plus whatever
    /// the encode closure was built to read. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> {
        encodedParameterKeys.union([NFKParameterSteps, NFKParameterGuidanceScale,
                                    NFKParameterStrength, NFKParameterSeed])
    }

    /// The request inputs the backend reads: the source image and the mask, plus whatever the encode
    /// closure was built to read. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> {
        encodedInputKeys.union([NFKInputImage, NFKInputMask])
    }

    /// The result keys the backend writes: the decoded image under the configuration's output key. Introduced
    /// in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [configuration.outputKey] }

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
        do {
            try NFKMLXRunLimits.verify(request, reading: supportedParameterKeys)
        } catch {
            job.finish(withError: error as NSError)
            return job
        }
        let configuration = self.configuration
        let scheduler = schedulerForRequest?(request) ?? self.scheduler
        let encode = self.encode
        let denoise = self.denoise
        let decode = self.decode
        Task.detached(priority: .userInitiated) {
            do {
                let outputs = try NFKMLXDiffusionBackend.run(request, job: job, configuration: configuration,
                                                             scheduler: scheduler, encode: encode,
                                                             denoise: denoise, decode: decode)
                if job.status == .cancelled { return }
                job.finish(with: NFKInferenceResult(outputs: outputs))
            } catch {
                job.finish(withError: error as NSError)
            }
        }
        return job
    }

    private static func run(_ request: NFKInferenceRequest,
                            job: NFKInferenceJob,
                            configuration: NFKDiffusionConfiguration,
                            scheduler: any NFKDiffusionScheduler,
                            encode: Encode,
                            denoise: Denoise,
                            decode: ContextDecode) throws -> [String: Any] {
        try NFKMLXErrorScope.run {
            try sample(request, job: job, configuration: configuration, scheduler: scheduler,
                       encode: encode, denoise: denoise, decode: decode)
        }
    }

    private static func sample(_ request: NFKInferenceRequest,
                               job: NFKInferenceJob,
                               configuration base: NFKDiffusionConfiguration,
                               scheduler: any NFKDiffusionScheduler,
                               encode: Encode,
                               denoise: Denoise,
                               decode: ContextDecode) throws -> [String: Any] {
        let configuration = resolved(base, from: request)
        let colorSpace = configuration.imageOptions.colorSpace
        let image = try request.input(forKey: NFKInputImage).map { value in
            try configuration.plateChannels == 3
                ? NFKMLXImageBridge.rgbTensor(from: value, opaque: .stored, colorSpace: colorSpace)
                : NFKMLXImageBridge.tensor(from: value, channels: configuration.plateChannels, colorSpace: colorSpace)
        }
        let mask = try request.input(forKey: NFKInputMask).map {
            try NFKMLXImageBridge.tensor(from: $0, channels: 1, colorSpace: colorSpace)
        }

        let context = try Self.$encodingSeed.withValue(configuration.seed ?? Self.defaultSeed) {
            try encode(request, image, mask)
        }
        // A sampler that draws its own noise draws it from the request's seed, as the initial latent does.
        let scheduler = configuration.seed.map { scheduler.seeded($0) } ?? scheduler
        let schedule = scheduler.steps(configuration.steps)
        guard !schedule.isEmpty else { throw NFKMLXError.noOutput }
        let noise = gaussianNoise(height: context.height, width: context.width,
                                  channels: configuration.latentChannels, seed: configuration.seed)

        var latent: MLXArray
        let startIndex: Int
        if let source = context.sourceLatent {
            startIndex = self.startIndex(forStrength: configuration.strength, count: schedule.count)
            // An inpainting run at full strength starts from noise alone, as the reference's does; the
            // first step's schedule point still carries a trace of the source.
            let startsFromNoise = context.mask != nil && startIndex == 0
            latent = startsFromNoise
                ? scheduler.initialLatent(noise: noise, first: schedule[0])
                : scheduler.addNoise(clean: source, noise: noise, timestep: schedule[startIndex])
        } else {
            startIndex = 0
            latent = scheduler.initialLatent(noise: context.initialLatent ?? noise, first: schedule[0])
        }

        for i in startIndex ..< schedule.count {
            if job.status == .cancelled { return [:] }
            let prediction = denoise(latent, schedule[i], context, configuration.guidanceScale)
            latent = scheduler.step(prediction: prediction, timestep: schedule[i], latent: latent)
            if let mask = context.mask, let source = context.sourceLatent {
                // Hold the kept region to the source, noised to the next step's level, so only the
                // masked region is generated.
                let known = i + 1 < schedule.count
                    ? scheduler.addNoise(clean: source, noise: noise, timestep: schedule[i + 1])
                    : source
                latent = mask * latent + (1 - mask) * known
            }
            eval(latent)
            // A failed evaluation leaves the latent without values; the scope throws the failure.
            if NFKMLXErrorScope.hasFailed { return [:] }
            let progress = Double(i - startIndex + 1) / Double(schedule.count - startIndex)
            job.reportProgress(progress, partialResult: preview(of: latent, step: i - startIndex,
                                                                configuration: configuration))
        }

        if job.status == .cancelled { return [:] }
        let decoded = decode(latent, context)
        eval(decoded)
        if NFKMLXErrorScope.hasFailed { return [:] }
        return [configuration.outputKey: try makeOutput(from: decoded, configuration: configuration)]
    }

    /// A thumbnail of the latent for the job's partial result, or nil when previews are off, this
    /// step is not a preview step, or the map does not fit the latent.
    ///
    /// A preview is a progress indicator, so a failure to build one is not a failure of the run: it
    /// returns nil rather than throwing, and the loop continues reporting plain progress.
    private static func preview(of latent: MLXArray, step: Int,
                                configuration: NFKDiffusionConfiguration) -> NFKInferenceResult? {
        guard let map = configuration.latentPreview,
              step % configuration.previewEverySteps == 0,
              let rgb = map.image(from: latent) else {
            return nil
        }
        eval(rgb)
        // The preview is always a CGImage: a texture would hand the caller a resource to manage for
        // a frame that is replaced on the next step.
        guard let image = try? NFKMLXImageBridge.cgImage(from: rgb,
                                                         options: configuration.imageOptions) else {
            return nil
        }
        return NFKInferenceResult(outputs: [configuration.outputKey: image])
    }

    private static func makeOutput(from array: MLXArray, configuration: NFKDiffusionConfiguration) throws -> Any {
        if configuration.outputsTexture {
            guard let device = configuration.device ?? MTLCreateSystemDefaultDevice() else {
                throw NFKMLXImageBridge.BridgeError.noMetalDevice
            }
            return try NFKMLXImageBridge.texture(from: array, device: device, options: configuration.imageOptions)
        }
        return try NFKMLXImageBridge.cgImage(from: array, options: configuration.imageOptions)
    }

    /// The configuration a request runs under: the model's defaults, with the generation parameters a
    /// caller sets taking precedence. Sampling is what an InferKit request carries these keys for, so a
    /// caller changes the step count or the guidance per request rather than per backend.
    static func resolved(_ configuration: NFKDiffusionConfiguration,
                         from request: NFKInferenceRequest) -> NFKDiffusionConfiguration {
        var resolved = configuration
        if let steps = request.parameter(forKey: NFKParameterSteps) as? NSNumber {
            resolved.steps = max(steps.intValue, 1)
        }
        if let guidance = request.parameter(forKey: NFKParameterGuidanceScale) as? NSNumber {
            resolved.guidanceScale = guidance.floatValue
        }
        if let strength = request.parameter(forKey: NFKParameterStrength) as? NSNumber {
            resolved.strength = strength.doubleValue
        }
        if let seed = request.parameter(forKey: NFKParameterSeed) as? NSNumber {
            resolved.seed = seed.uint64Value
        }
        return resolved
    }

    /// The first schedule index for an image-to-image `strength`: the reference's `get_timesteps`, which
    /// keeps the last `floor(count · strength)` steps. `1` runs every step; `0` runs the last one.
    static func startIndex(forStrength strength: Double, count: Int) -> Int {
        let clamped = min(max(strength, 0), 1)
        let kept = min(Int(Double(count) * clamped), count)
        return min(count - kept, max(count - 1, 0))
    }

    /// The seed a run without one draws from.
    static let defaultSeed: UInt64 = 0x9E37_79B9_7F4A_7C15

    /// The seed of the run whose `encode` is in progress, which ``encodingNoise(height:width:channels:stream:)``
    /// reads.
    @TaskLocal static var encodingSeed: UInt64?

    /// Standard normal noise `[H, W, C]` for a latent `encode` draws from an autoencoder's distribution: the
    /// stream ``gaussianNoise(height:width:channels:seed:)`` draws from the run's seed advanced by `stream`, which
    /// is 1 for the source image and 2 for an inpainting request's masked image. The run's initial noise takes the
    /// seed itself.
    static func encodingNoise(height: Int, width: Int, channels: Int, stream: UInt64) -> MLXArray {
        gaussianNoise(height: height, width: width, channels: channels,
                      seed: (encodingSeed ?? defaultSeed) &+ stream)
    }

    /// Deterministic unit-variance Gaussian noise `[H, W, C]` from a SplitMix64 stream shaped by
    /// Box–Muller, so a run is repeatable without depending on the MLX random state.
    static func gaussianNoise(height: Int, width: Int, channels: Int, seed: UInt64?) -> MLXArray {
        var state = seed ?? defaultSeed
        func nextUInt() -> UInt64 {
            state = state &+ 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        func nextUnit() -> Float { Float(nextUInt() >> 40) / Float(1 << 24) }   // [0, 1)

        let count = max(height * width * channels, 0)
        var values = [Float](repeating: 0, count: count)
        var index = 0
        while index < count {
            let u1 = max(nextUnit(), 1e-7)
            let u2 = nextUnit()
            let radius = sqrtf(-2 * logf(u1))
            let angle = 2 * Float.pi * u2
            values[index] = radius * cosf(angle)
            if index + 1 < count {
                values[index + 1] = radius * sinf(angle)
            }
            index += 2
        }
        return values.withUnsafeBufferPointer { MLXArray($0, [height, width, channels]) }
    }

    // MARK: Windowed continuation (long-form output)

    /// Where each window starts along the tiled axis. Windows stride by `hop` and the last one is
    /// pulled back to end exactly at `totalWidth`, so every window is full-width and the pieces cover
    /// the output without a short tail.
    static func windowStarts(totalWidth: Int, windowWidth: Int, hop: Int) -> [Int] {
        guard totalWidth > windowWidth else { return [0] }
        var starts = [Int]()
        var start = 0
        while start + windowWidth < totalWidth {
            starts.append(start)
            start += hop
        }
        starts.append(totalWidth - windowWidth)          // final window ends at totalWidth
        return starts
    }

    /// Denoises a latent LONGER than the model's native window by tiling one axis into overlapping
    /// windows and keeping continuity INSIDE the sampler: each window's overlap with the previous one
    /// is held to the previous window's finished (clean) latent — re-noised to the current step's
    /// level — before every step, and locked to it afterward. This is the mechanism `NFKMLXMusic3`
    /// uses to generate audio longer than the DiT's window, lifted out for any diffusion model whose
    /// conditioning is shared across windows (text-to-long-image, an extendable texture, a long clip).
    ///
    /// Holding the overlap through `scheduler.addNoise` is the same primitive the inpaint path uses to
    /// hold a kept region, so continuity does not depend on the scheduler being flow-matching — it
    /// works for any ``NFKDiffusionScheduler``. A per-window model whose conditioning varies by window
    /// (a `condition` encoder like the music path's) keeps its own specialized loop; this covers the
    /// shared-conditioning case.
    ///
    /// - Parameters:
    ///   - totalWidth: the assembled length along the tiled axis.
    ///   - height: the fixed extent of the other spatial axis (1 for a 1-D latent).
    ///   - channels: latent channels.
    ///   - windowWidth: the model's native window along the tiled axis (`>= hop`).
    ///   - hop: the stride between windows; the overlap is `windowWidth - hop`.
    ///   - scheduler: the sampler.
    ///   - steps: inference steps.
    ///   - seed: base seed; window `i` draws its noise from `seed &+ i`.
    ///   - denoiseWindow: the model forward for one window — `(latent [height, windowWidth, channels],
    ///     timestep, windowIndex) -> prediction`, per the scheduler's prediction type.
    ///   - progress: called once per solver step with `(step, totalSteps)`; returning false cancels
    ///     and returns nil.
    /// - Returns: the assembled latent `[height, totalWidth, channels]`, or nil if cancelled.
    ///
    /// Introduced in InferKit 0.3.0.
    public static func windowedContinuation(
        totalWidth: Int, height: Int, channels: Int,
        windowWidth: Int, hop: Int,
        scheduler: any NFKDiffusionScheduler, steps: Int, seed: UInt64?,
        denoiseWindow: (MLXArray, NFKDiffusionTimestep, Int) -> MLXArray,
        progress: ((Int, Int) -> Bool)? = nil
    ) -> MLXArray? {
        guard windowWidth > 0, hop > 0, hop <= windowWidth, totalWidth > 0 else { return nil }
        let schedule = scheduler.steps(steps)
        guard !schedule.isEmpty else { return nil }
        let starts = windowStarts(totalWidth: totalWidth, windowWidth: windowWidth, hop: hop)
        let base = seed ?? 0x9E37_79B9_7F4A_7C15

        var carry: MLXArray?                              // previous window's clean overlap columns
        var pieces = [MLXArray]()
        var stepIndex = 0
        let totalSteps = starts.count * schedule.count

        for (windowIndex, start) in starts.enumerated() {
            // Columns this window shares with the previous one, from the actual start delta so the
            // pulled-back final window (a larger overlap) stays exact.
            let overlap = windowIndex > 0 ? windowWidth - (start - starts[windowIndex - 1]) : 0
            let windowNoise = gaussianNoise(height: height, width: windowWidth, channels: channels,
                                            seed: base &+ UInt64(windowIndex))
            var latent = scheduler.initialLatent(noise: windowNoise, first: schedule[0])

            for i in 0 ..< schedule.count {
                if overlap > 0, let carry {
                    let held = scheduler.addNoise(clean: carry,
                                                  noise: windowNoise[0..., 0 ..< overlap, 0...],
                                                  timestep: schedule[i])
                    latent = concatenated([held, latent[0..., overlap..., 0...]], axis: 1)
                }
                let prediction = denoiseWindow(latent, schedule[i], windowIndex)
                latent = scheduler.step(prediction: prediction, timestep: schedule[i], latent: latent)
                eval(latent)
                stepIndex += 1
                if let progress, !progress(stepIndex, totalSteps) { return nil }
            }

            if overlap > 0, let carry {
                latent = concatenated([carry, latent[0..., overlap..., 0...]], axis: 1)
            }
            // This window contributes its leading columns up to the next window's start (its full
            // width if it is the last); the trailing remainder is the next window's overlap.
            let contribution = windowIndex < starts.count - 1
                ? starts[windowIndex + 1] - start
                : windowWidth
            pieces.append(latent[0..., 0 ..< contribution, 0...])
            if windowIndex < starts.count - 1 {
                let nextOverlap = windowWidth - (starts[windowIndex + 1] - start)
                carry = nextOverlap > 0 ? latent[0..., (windowWidth - nextOverlap)..., 0...] : nil
            }
        }

        return concatenated(pieces, axis: 1)
    }
}
