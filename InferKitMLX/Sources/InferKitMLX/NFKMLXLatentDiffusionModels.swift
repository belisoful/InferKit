//
//  NFKMLXLatentDiffusionModels.swift
//  InferKitMLX
//
//  Two image-conditioned latent-diffusion models on `NFKMLXDiffusionBackend`, over the same real
//  networks the inpainter runs (`NFKMLXSDUNet` / `NFKMLXSDAutoencoder`, both at reference parity):
//
//  - Marigold (`marigold-depth`): image → depth. The UNet denoises a depth latent conditioned on the
//    image latent, and the decoded result is read as a grayscale map.
//  - The ×4 latent upscaler (`sd-x4-upscaler`): image → ×4 image. The UNet denoises a high-resolution
//    latent conditioned on the low-resolution image, with a noise level joining the timestep.
//
//  Both releases predict the velocity, and both request paths follow the release's diffusers pipeline
//  (`MarigoldDepthPipeline`, `StableDiffusionUpscalePipeline`).
//

import Foundation
import InferKit
import MLX
import MLXNN

private final class NFKMLXLatentHolder: @unchecked Sendable {
    let model: NFKMLXLatentModel
    init(_ model: NFKMLXLatentModel) { self.model = model }
}

/// What the two models here share: a pipeline, a scale, and the batching the diffusion backend needs.
class NFKMLXLatentModel {
    let pipeline: NFKMLXSDPipeline
    let steps: Int
    let scale: Float
    let crossAttentionDimensions: Int
    /// The strengths the held adapters were loaded at, in load order.
    private(set) var adapterStrengths: [Float] = []

    /// Holds `adapters` unmerged beside the UNet, in order. The text tower takes none: both fine-tunes leave it alone.
    func attachAdapters(_ adapters: [(url: URL, strength: Float)]) throws {
        guard !adapters.isEmpty else { return }
        try NFKMLXSDLoRA.attach(adapters, startingAt: adapterStrengths.count, unet: pipeline.unet,
                                textEncoder: nil, secondaryTextEncoder: nil)
        adapterStrengths += adapters.map(\.strength)
    }

    /// Pairs each adapter file with its strength.
    static func paired(_ urls: [URL], _ strengths: [NSNumber]) throws -> [(url: URL, strength: Float)] {
        guard urls.count == strengths.count else {
            throw NFKMLXError.unsupportedConfiguration("\(urls.count) adapters take \(urls.count) strengths, not \(strengths.count)")
        }
        return zip(urls, strengths).map { ($0, $1.floatValue) }
    }

    /// `body` with the strengths `context` carries in force.
    func atStrengths<T>(of context: NFKDiffusionContext, _ body: () -> T) -> T {
        let strengths = context.conditioning[NFKMLXSDTextToImageModel.adapterStrengthsKey]?.asArray(Float.self)
        return NFKMLXAdapterRun.$strengths.withValue(strengths, operation: body)
    }

    /// The request's adapter strengths as the context entry ``atStrengths(of:_:)`` reads, empty for a model without adapters.
    func strengthConditioning(for request: NFKInferenceRequest) throws -> [String: MLXArray] {
        guard let strengths = try NFKMLXAdapterRun.strengths(for: request, loaded: adapterStrengths) else { return [:] }
        return [NFKMLXSDTextToImageModel.adapterStrengthsKey: MLXArray(strengths)]
    }

    /// The backend's own request parameter where the model holds adapters.
    var encodedParameterKeys: Set<String> { adapterStrengths.isEmpty ? [] : [NFKParameterAdapterStrengths] }

    init(unet: NFKMLXSDUNetConfiguration, vae: NFKMLXSDVAEConfiguration, steps: Int) {
        self.pipeline = NFKMLXSDPipeline(unet: unet, vae: vae)
        self.pipeline.train(false)
        self.steps = steps
        self.scale = vae.scaleFactor
        self.crossAttentionDimensions = unet.crossAttentionDimensions
    }

    var context: MLXArray { pipeline.batchedContext(dimensions: crossAttentionDimensions) }

    /// The image latent of a `[h, w, c]` plate in `0...1`, batched and scaled.
    func imageLatent(_ image: MLXArray) -> MLXArray {
        let batched = image.reshaped([1, image.shape[0], image.shape[1], image.shape[2]]) * 2 - 1
        return pipeline.latent(of: batched, scale: scale)
    }

    func decoded(_ latent: MLXArray) -> MLXArray {
        let batched = latent.reshaped([1, latent.shape[0], latent.shape[1], latent.shape[2]])
        let image = clip((pipeline.image(from: batched, scale: scale) + 1) / 2, min: 0, max: 1)
        return image.reshaped([image.shape[1], image.shape[2], image.shape[3]])
    }

    static func isDirectory(_ url: URL) -> Bool {
        var isDirectory: ObjCBool = false
        return FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) && isDirectory.boolValue
    }

    /// Resamples `[1, H, W, C]` to `height` × `width` as `F.interpolate(mode: "bilinear",
    /// antialias: true)` does: a triangle filter whose support widens with the reduction, so a
    /// downscale averages the pixels it covers. An enlargement is plain bilinear interpolation.
    static func antialiasedBilinear(_ x: MLXArray, height: Int, width: Int) -> MLXArray {
        let (h, w, c) = (x.dim(1), x.dim(2), x.dim(3))
        if h == height && w == width { return x }
        let rows = matmul(triangleWeights(from: h, to: height), x.reshaped([h, w * c]))
        let columns = matmul(rows.reshaped([height, w, c]).transposed(0, 2, 1),
                             triangleWeights(from: w, to: width).T)
        return columns.transposed(0, 2, 1).reshaped([1, height, width, c])
    }

    /// The `[outSize, inSize]` weights of torch's antialiased bilinear resize along one axis.
    static func triangleWeights(from inSize: Int, to outSize: Int) -> MLXArray {
        let scale = Double(inSize) / Double(outSize)
        let support = max(scale, 1)
        var weights = [Float](repeating: 0, count: outSize * inSize)
        for out in 0 ..< outSize {
            let center = scale * (Double(out) + 0.5)
            let first = max(Int(center - support + 0.5), 0)
            let last = min(Int(center + support + 0.5), inSize)
            var row = [Double]()
            for source in first ..< last {
                row.append(max(0, 1 - abs((Double(source) - center + 0.5) / support)))
            }
            let total = row.reduce(0, +)
            for (offset, weight) in row.enumerated() where total > 0 {
                weights[out * inSize + first + offset] = Float(weight / total)
            }
        }
        return MLXArray(weights, [outSize, inSize])
    }
}

// MARK: Marigold depth

/// Marigold monocular depth as a latent-diffusion model.
@objc(NFKMLXMarigold)
public final class NFKMLXMarigold: NSObject {

    @objc public static let modelName = "marigold-depth"

    /// The release's `default_processing_resolution`: the longer side the image is resized to before it
    /// is encoded. Introduced in InferKit 0.4.0.
    @objc public static let processingResolution = 768

    static func makeModel(steps: Int = 10, schedule: NFKMLXMarigoldModel.Schedule = .init()) -> NFKMLXMarigoldModel {
        NFKMLXMarigoldModel(steps: steps, schedule: schedule)
    }

    /// Builds from a downloaded release directory: `unet/`, `vae/`, `text_encoder/`, and `tokenizer/`.
    ///
    /// @discussion The networks load at float32. The text encoder encodes the empty prompt Marigold
    /// conditions on, unpadded as `MarigoldDepthPipeline` encodes it, and is released after. A directory with
    /// `scheduler/scheduler_config.json` samples on the schedule it states, which the v1.1 releases need;
    /// without one the v1.0 release's runs. Run inference off the render thread. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try model(directoryURL: directoryURL).makeBackend()
    }

    /// Builds from a release directory with LoRA adapters held beside the UNet, in order.
    ///
    /// @discussion ``fineTune(_:examples:trainable:objective:optimizer:learningRate:steps:seed:recomputesBlocksInBackward:clipGradientNorm:accumulationSteps:precision:learningRateSchedule:checkpoint:observer:)``
    /// trains them. They stay unmerged, and a request sets each one's strength through
    /// `NFKParameterAdapterStrengths`.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - adapterURLs: the adapter files, in the order they apply.
    ///   - strengths: one strength per adapter; 1 runs an adapter as trained.
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the counts disagree, and
    ///   `NFKMLXError.loRANotApplicable` when an adapter does not fit the UNet.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:adapterURLs:strengths:error:)
    public static func backend(directoryURL: URL, adapterURLs: [URL], strengths: [NSNumber]) throws -> any NFKInferenceBackend {
        try model(directoryURL: directoryURL, adapters: NFKMLXLatentModel.paired(adapterURLs, strengths)).makeBackend()
    }

    /// Builds from a release directory with another UNet in place of its own: one a fine-tune of the whole network
    /// saved, or a diffusers checkpoint of the same geometry. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:unetWeightsURL:error:)
    public static func backend(directoryURL: URL, unetWeightsURL: URL) throws -> any NFKInferenceBackend {
        try model(directoryURL: directoryURL, unetWeightsURL: unetWeightsURL).makeBackend()
    }

    static func model(directoryURL: URL, unetWeightsURL: URL? = nil,
                      adapters: [(url: URL, strength: Float)] = []) throws -> NFKMLXMarigoldModel {
        let files = try NFKMLXSDReleaseFiles(directoryURL: directoryURL)
        let model = makeModel(schedule: try .init(directoryURL: directoryURL))
        try model.pipeline.loadWeights(unetURL: unetWeightsURL ?? files.unet, vaeURL: files.vae, precision: .float32)
        // A saved UNet has no configuration beside it; the release's says how its attention runs.
        model.pipeline.unet.upcastsAttention = NFKMLXStableDiffusionModels.upcastsAttention(unetWeightsURL: files.unet)
        model.pipeline.textContext = try emptyPromptContext(textEncoderURL: files.textEncoder,
                                                            tokenizerURL: files.tokenizer)
        try model.attachAdapters(adapters)
        return model
    }

    /// The `[2, 1024]` embedding of the empty prompt: the start and end markers alone, through the
    /// release's text encoder.
    static func emptyPromptContext(textEncoderURL: URL, tokenizerURL: URL) throws -> MLXArray {
        let encoder = try NFKMLXSDTextEncoder.net(configuration: .stableDiffusion21, weightsURL: textEncoderURL)
        let tokenizer = try NFKMLXSDPromptTokenizer(directoryURL: tokenizerURL)
        let hidden = encoder.encode([tokenizer.startTokenId, tokenizer.endTokenId]).hidden[0]
        eval(hidden)
        return hidden
    }

    /// Builds a Marigold depth backend from a single checkpoint holding both networks. A nil
    /// `weightsURL` builds random weights (`isReady` is true). Image under `NFKInputImage` → a depth
    /// map under `NFKOutputImage`. The checkpoint carries no text encoder, so the UNet cross-attends
    /// to zeros; ``backend(directoryURL:)`` conditions on the empty prompt as the release does. Run
    /// inference off the render thread.
    @objc(backendWithWeightsURL:error:)
    public static func backend(weightsURL: URL?) throws -> any NFKInferenceBackend {
        let model = makeModel()
        if let weightsURL {
            try model.pipeline.loadWeights(from: weightsURL)
        }
        return model.makeBackend()
    }

    /// Builds from the released diffusers layout: one checkpoint per network, plus the empty-prompt
    /// embedding Marigold conditions on.
    @objc(backendWithUNetWeightsURL:vaeWeightsURL:textContextURL:error:)
    public static func backend(unetWeightsURL: URL, vaeWeightsURL: URL,
                               textContextURL: URL?) throws -> any NFKInferenceBackend {
        let model = makeModel()
        try model.pipeline.loadWeights(unetURL: unetWeightsURL, vaeURL: vaeWeightsURL)
        if let textContextURL {
            try model.pipeline.loadTextContext(from: textContextURL)
        }
        return model.makeBackend()
    }

    /// Downloads the checkpoint from Hugging Face, then builds. Blocking
    /// on the network; run off the render thread.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, weightsPath: String, revision: String?,
                               cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath,
                                                    revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(weightsURL: url)
        }
    }

    /// The asynchronous form of the download factory.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try backend(weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    /// Registers Marigold (`marigold-depth`) with `NFKMLXModelRegistry`: a release directory builds
    /// through ``backend(directoryURL:)``, and a single checkpoint through ``backend(weightsURL:)``. A directory
    /// takes the `NFKModelLoadOptionAdapters` load option.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName, consumes: [NFKModelLoadOptionAdapters]) { weightsURL, options in
            let adapters = try options.adapters()
            if let weightsURL, NFKMLXLatentModel.isDirectory(weightsURL) {
                return try model(directoryURL: weightsURL, adapters: adapters).makeBackend()
            }
            guard adapters.isEmpty else {
                throw NFKMLXError.unsupportedConfiguration("\(modelName) holds adapters beside a release directory, not a "
                                                          + "single checkpoint")
            }
            return try backend(weightsURL: weightsURL)
        }
    }
}

final class NFKMLXMarigoldModel: NFKMLXLatentModel {
    /// The longer side the image is resized to before it is encoded.
    let processingResolution: Int
    let schedule: Schedule

    /// The parts of a release's `scheduler/scheduler_config.json` that differ between Marigold's releases. The
    /// defaults are v1.0's.
    struct Schedule: Equatable {
        var rescalesTerminalSNR = false
        var spacing = NFKDiffusionTimestepSpacing.leading
        var stepsOffset = 1

        init(rescalesTerminalSNR: Bool = false) {
            self.rescalesTerminalSNR = rescalesTerminalSNR
        }

        /// Reads a release directory's configuration, or keeps v1.0's schedule for a directory without one.
        init(directoryURL: URL) throws {
            let url = directoryURL.appendingPathComponent("scheduler/scheduler_config.json")
            guard FileManager.default.fileExists(atPath: url.path) else { return }
            guard let stated = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
                throw NFKMLXError.unsupportedConfiguration("scheduler/scheduler_config.json holds no object")
            }
            if let kind = stated["prediction_type"] as? String, kind != "v_prediction" {
                throw NFKMLXError.unsupportedConfiguration("a Marigold UNet predicts the velocity, not \(kind)")
            }
            rescalesTerminalSNR = stated["rescale_betas_zero_snr"] as? Bool ?? false
            stepsOffset = stated["steps_offset"] as? Int ?? 0
            switch stated["timestep_spacing"] as? String ?? "leading" {
            case "leading":
                spacing = .leading
            case "trailing":
                spacing = .trailing
            case let other:
                throw NFKMLXError.unsupportedConfiguration("the timestep spacing \(other) is not one this sampler walks")
            }
        }
    }

    init(unet: NFKMLXSDUNetConfiguration = .marigold, vae: NFKMLXSDVAEConfiguration = .stableDiffusion,
         steps: Int, processingResolution: Int = NFKMLXMarigold.processingResolution, schedule: Schedule = Schedule()) {
        self.processingResolution = processingResolution
        self.schedule = schedule
        super.init(unet: unet, vae: vae, steps: steps)
    }

    /// The context key carrying `[height, width, bottomPadding, rightPadding]`: the input's size, and
    /// the rows and columns added to the resized image.
    static let geometryKey = "geometry"

    /// The image as `MarigoldImageProcessor.preprocess` prepares it, `[1, h, w, 3]` in `-1...1`: resized
    /// so its longer side is ``processingResolution`` (bilinear, antialiased), then padded on the bottom
    /// and right with its edge to a multiple of the autoencoder's stride.
    ///
    /// - Throws: `NFKMLXError.unsupportedInput` when the aspect ratio leaves a side with no pixel.
    func processed(_ image: MLXArray) throws -> (image: MLXArray, padding: (bottom: Int, right: Int)) {
        try Self.processed(image, resolution: processingResolution,
                           stride: 1 << (pipeline.vae.configuration.blockChannels.count - 1))
    }

    static func processed(_ image: MLXArray, resolution: Int, stride: Int) throws
        -> (image: MLXArray, padding: (bottom: Int, right: Int)) {
        let (height, width) = (image.dim(0), image.dim(1))
        let longer = max(height, width)
        let resizedHeight = height * resolution / longer
        let resizedWidth = width * resolution / longer
        guard resizedHeight > 0, resizedWidth > 0 else { throw NFKMLXError.unsupportedInput }
        let batched = image.reshaped([1, height, width, image.dim(2)]) * 2 - 1
        let resized = NFKMLXLatentModel.antialiasedBilinear(batched, height: resizedHeight, width: resizedWidth)
        let bottom = (stride - resizedHeight % stride) % stride
        let right = (stride - resizedWidth % stride) % stride
        guard bottom > 0 || right > 0 else { return (resized, (0, 0)) }
        let widths = [IntOrPair(0), IntOrPair((0, bottom)), IntOrPair((0, right)), IntOrPair(0)]
        return (padded(resized, widths: widths, mode: .edge), (bottom, right))
    }

    /// The depth map `[height, width, 1]` in `0...1` a final latent decodes to, as `decode_prediction`
    /// and the pipeline's last steps form it: the decoded channels' mean, clipped, with the padding
    /// removed and the result resized to the input's size (bilinear).
    func depth(_ latent: MLXArray, geometry: [Int32]) -> MLXArray {
        let batched = latent.reshaped([1, latent.dim(0), latent.dim(1), latent.dim(2)])
        let decoded = pipeline.image(from: batched, scale: scale)
        let mean = decoded.mean(axis: 3, keepDims: true)
        let depth = (clip(mean, min: -1, max: 1) + 1) / 2
        let (height, width) = (Int(geometry[0]), Int(geometry[1]))
        let rows = depth.dim(1) - Int(geometry[2]), columns = depth.dim(2) - Int(geometry[3])
        let cropped = depth[0..., 0 ..< rows, 0 ..< columns, 0...]
        return NFKMLXResample.resizeBilinear(cropped, height: height, width: width).reshaped([height, width, 1])
    }

    /// The release's `scheduler_config.json`: Stable Diffusion's schedule over a velocity-predicting UNet.
    static func makeScheduler(_ schedule: Schedule = Schedule()) -> NFKDDIMScheduler {
        NFKDDIMScheduler(predictionType: .vPrediction, stepsOffset: schedule.stepsOffset, spacing: schedule.spacing,
                         rescalesTerminalSNR: schedule.rescalesTerminalSNR)
    }

    func makeBackend() -> NFKMLXDiffusionBackend {
        let holder = NFKMLXLatentHolder(self)
        var configuration = NFKDiffusionConfiguration(steps: steps)
        configuration.latentChannels = pipeline.vae.configuration.latentChannels

        return NFKMLXDiffusionBackend(
            identifier: NFKMLXMarigold.modelName, configuration: configuration,
            scheduler: Self.makeScheduler(schedule), encodedParameterKeys: encodedParameterKeys,
            encode: { request, image, _ in
                guard let image else { throw NFKMLXError.unsupportedInput }
                let model = holder.model as! NFKMLXMarigoldModel
                let (processed, padding) = try model.processed(image)
                let latent = model.pipeline.latent(of: processed, scale: model.scale)
                let (h, w, c) = (latent.shape[1], latent.shape[2], latent.shape[3])
                let geometry = [image.dim(0), image.dim(1), padding.bottom, padding.right].map { Int32($0) }
                var conditioning = try model.strengthConditioning(for: request)
                conditioning["image"] = latent.reshaped([h, w, c])
                conditioning[NFKMLXMarigoldModel.geometryKey] = MLXArray(geometry)
                return NFKDiffusionContext(conditioning: conditioning, width: w, height: h)
            },
            denoise: { latent, timestep, context, _ in
                let model = holder.model as! NFKMLXMarigoldModel
                guard let image = context.conditioning["image"] else { return latent }
                let batched = latent.reshaped([1, context.height, context.width,
                                               latent.shape[latent.ndim - 1]])
                let conditioned = image.reshaped([1, context.height, context.width, image.shape[2]])
                // The released UNet takes the image latent first, then the depth latent.
                let prediction = model.atStrengths(of: context) {
                    model.pipeline.unet(concatenated([conditioned, batched], axis: 3),
                                        timestep: MLXArray([Int32(timestep.train)]), context: model.context)
                }
                return prediction.reshaped(latent.shape)
            },
            contextDecode: { latent, context in
                let model = holder.model as! NFKMLXMarigoldModel
                let geometry = context.conditioning[NFKMLXMarigoldModel.geometryKey]?.asArray(Int32.self)
                    ?? [Int32(latent.dim(0)), Int32(latent.dim(1)), 0, 0]
                return model.depth(latent, geometry: geometry)
            })
    }
}

// MARK: SD ×4 latent upscaler

/// A Stable Diffusion latent upscaler (×4) as a latent-diffusion model.
@objc(NFKMLXSDUpscaler)
public final class NFKMLXSDUpscaler: NSObject {

    @objc public static let modelName = "sd-x4-upscaler"

    /// The denoising steps `StableDiffusionUpscalePipeline` defaults to.
    static let releaseSteps = 75

    static func makeModel(steps: Int = releaseSteps,
                          noiseLevel: Int = NFKMLXSDUpscalerModel.releaseNoiseLevel) -> NFKMLXSDUpscalerModel {
        NFKMLXSDUpscalerModel(steps: steps, noiseLevel: noiseLevel)
    }

    /// Builds from a downloaded release directory: `unet/`, `vae/`, `text_encoder/`, and `tokenizer/`,
    /// with the text encoder at float32 and held as ``NFKMLXResidency/automatic`` holds it.
    ///
    /// @discussion The networks load at float32: a request's `NFKInputPrompt` and
    /// `NFKInputNegativePrompt` condition the UNet, with classifier-free guidance above a
    /// `NFKParameterGuidanceScale` of 1 (9 by default, the release pipeline's), as
    /// `StableDiffusionUpscalePipeline` runs. A request without a prompt conditions on the empty one.
    /// `noiseLevel` is the class the UNet conditions on, 20 in the release pipeline. Run inference off
    /// the render thread. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:noiseLevel:error:)
    public static func backend(directoryURL: URL, noiseLevel: Int) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, noiseLevel: noiseLevel, residency: .automatic,
                    textEncoderPrecision: nil)
    }

    /// Builds from a release directory at the release's noise level with LoRA adapters held beside the UNet, in order.
    ///
    /// @discussion ``fineTune(_:examples:trainable:objective:optimizer:learningRate:weightDecay:steps:seed:recomputesBlocksInBackward:clipGradientNorm:accumulationSteps:precision:learningRateSchedule:checkpoint:observer:)``
    /// trains them. They stay unmerged, and a request sets each one's strength through
    /// `NFKParameterAdapterStrengths`. The text encoder is held as ``NFKMLXResidency/automatic`` holds it.
    ///
    /// - Parameters:
    ///   - directoryURL: the release.
    ///   - adapterURLs: the adapter files, in the order they apply.
    ///   - strengths: one strength per adapter; 1 runs an adapter as trained.
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the counts disagree, and
    ///   `NFKMLXError.loRANotApplicable` when an adapter does not fit the UNet.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:adapterURLs:strengths:error:)
    public static func backend(directoryURL: URL, adapterURLs: [URL], strengths: [NSNumber]) throws -> any NFKInferenceBackend {
        try model(directoryURL: directoryURL, adapters: NFKMLXLatentModel.paired(adapterURLs, strengths)).makeBackend()
    }

    /// Builds from a release directory at the release's noise level with another UNet in place of its own: one a
    /// fine-tune of the whole network saved, or a diffusers checkpoint of the same geometry. Introduced in InferKit
    /// 0.4.0.
    @objc(backendWithDirectoryURL:unetWeightsURL:error:)
    public static func backend(directoryURL: URL, unetWeightsURL: URL) throws -> any NFKInferenceBackend {
        try model(directoryURL: directoryURL, unetWeightsURL: unetWeightsURL).makeBackend()
    }

    /// Builds from a downloaded release directory as ``backend(directoryURL:noiseLevel:)`` does, with the
    /// text encoder held as `residency` says and loaded at `textEncoderPrecision`.
    ///
    /// @discussion The model has two stages: the text encoder, and the UNet with the autoencoder.
    /// - ``NFKMLXResidency/resident``: the text encoder stays loaded between requests.
    /// - ``NFKMLXResidency/staged``, `paged`, and `streamed`: each request loads the text encoder, encodes
    ///   its prompts, and releases it before the UNet runs. The UNet and the autoencoder stay loaded.
    /// - ``NFKMLXResidency/automatic``: resident where both stages fit the working set together beside a
    ///   catalog load's request memory, staged otherwise.
    ///
    /// `textEncoderPrecision` is an `NFKModelPrecision*` value. `NFKModelPrecisionFloat32`,
    /// `NFKModelPrecisionCheckpoint` (the release's own float32), and nil load float32;
    /// `NFKModelPrecisionBFloat16` converts the text encoder to bfloat16 as it is read, half the bytes, and
    /// its prompt features feed the float32 UNet. Any other value throws. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:noiseLevel:residency:textEncoderPrecision:error:)
    public static func backend(directoryURL: URL, noiseLevel: Int, residency: NFKMLXResidency,
                               textEncoderPrecision: String?) throws -> any NFKInferenceBackend {
        try model(directoryURL: directoryURL, noiseLevel: noiseLevel, residency: residency,
                  textEncoderPrecision: textEncoderPrecision).makeBackend()
    }

    static func model(directoryURL: URL, noiseLevel: Int = NFKMLXSDUpscalerModel.releaseNoiseLevel,
                      residency: NFKMLXResidency = .automatic, textEncoderPrecision: String? = nil,
                      unetWeightsURL: URL? = nil, adapters: [(url: URL, strength: Float)] = []) throws -> NFKMLXSDUpscalerModel {
        let files = try NFKMLXSDReleaseFiles(directoryURL: directoryURL)
        let precisionOption = textEncoderPrecision.map { [NFKModelLoadOptionPrecision: $0 as Any] } ?? [:]
        let cast = try NFKMLXLoadOptions(precisionOption)
            .cast(of: modelName, offering: [NFKModelPrecisionBFloat16: .bfloat16], reading: [NFKModelPrecisionFloat32])
        let stages = [NFKMLXStageFootprint(bytes: try weightBytes(of: [files.textEncoder], holding: cast ?? .float32)),
                      NFKMLXStageFootprint(bytes: try weightBytes(of: [files.unet, files.vae], holding: .float32))]
        let plan = try NFKMLXResidencyBudget.plan(stages, residency: residency, budget: NFKMLXResidencyBudget.current())

        let model = makeModel(noiseLevel: noiseLevel)
        try model.pipeline.loadWeights(unetURL: unetWeightsURL ?? files.unet, vaeURL: files.vae, precision: .float32)
        // A saved UNet has no configuration beside it; the release's says how its attention runs.
        model.pipeline.unet.upcastsAttention = NFKMLXStableDiffusionModels.upcastsAttention(unetWeightsURL: files.unet)
        try model.attachAdapters(adapters)
        let textEncoder = NFKMLXStage {
            try NFKMLXSDTextEncoder.net(configuration: .stableDiffusion21, weightsURL: files.textEncoder,
                                        precision: .float32, castingTo: cast)
        }
        model.textStaging = NFKMLXStagedModel(resident: plan.holdsStagesResident)
        model.textEncoder = textEncoder
        model.tokenizer = try NFKMLXSDPromptTokenizer(directoryURL: files.tokenizer)
        if plan.holdsStagesResident {
            try model.textStaging.use(textEncoder) { _ in }
        }
        return model
    }

    /// The bytes `files` hold with their floating tensors at `dtype`.
    static func weightBytes(of files: [URL], holding dtype: DType) throws -> Int {
        let widths = ["F64": 8, "F32": 4, "F16": 2, "BF16": 2]
        return try files.reduce(0) { total, url in
            try NFKMLXSafetensors.entries(inFile: url).values.reduce(total) { total, entry in
                total + (widths[entry.dtype].map { entry.byteCount / $0 * dtype.size } ?? entry.byteCount)
            }
        }
    }

    /// Builds an SD ×4 latent-upscaler backend from a single checkpoint holding both networks. A nil
    /// `weightsURL` builds random weights (`isReady` is true). Image under `NFKInputImage` → a ×4
    /// image. The checkpoint carries no text encoder, so the UNet cross-attends to zeros and reads no
    /// prompt; ``backend(directoryURL:noiseLevel:)`` conditions on the prompt as the release does. Run
    /// inference off the render thread.
    @objc(backendWithWeightsURL:error:)
    public static func backend(weightsURL: URL?) throws -> any NFKInferenceBackend {
        let model = makeModel()
        if let weightsURL {
            try model.pipeline.loadWeights(from: weightsURL)
        }
        return model.makeBackend()
    }

    /// Builds from the released diffusers layout. `noiseLevel` is the class the UNet conditions on;
    /// the release is trained over 0…349 and its own pipeline defaults to 20.
    @objc(backendWithUNetWeightsURL:vaeWeightsURL:textContextURL:noiseLevel:error:)
    public static func backend(unetWeightsURL: URL, vaeWeightsURL: URL, textContextURL: URL?,
                               noiseLevel: Int) throws -> any NFKInferenceBackend {
        let model = makeModel(noiseLevel: noiseLevel)
        try model.pipeline.loadWeights(unetURL: unetWeightsURL, vaeURL: vaeWeightsURL)
        if let textContextURL {
            try model.pipeline.loadTextContext(from: textContextURL)
        }
        return model.makeBackend()
    }

    /// Downloads the checkpoint from Hugging Face, then builds. Blocking
    /// on the network; run off the render thread.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, weightsPath: String, revision: String?,
                               cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath,
                                                    revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(weightsURL: url)
        }
    }

    /// The asynchronous form of the download factory.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try backend(weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    /// Registers the ×4 latent upscaler (`sd-x4-upscaler`) with `NFKMLXModelRegistry`: a release
    /// directory builds through ``backend(directoryURL:noiseLevel:residency:textEncoderPrecision:)`` at the
    /// release's noise level, with the residency and the precision `NFKModelLoadOptionResidency` and
    /// `NFKModelLoadOptionPrecision` name, and a single checkpoint through ``backend(weightsURL:)``. A directory
    /// also takes the `NFKModelLoadOptionAdapters` load option.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName,
                                     consumes: [NFKModelLoadOptionResidency, NFKModelLoadOptionPrecision,
                                                NFKModelLoadOptionAdapters]) { weightsURL, options in
            let adapters = try options.adapters()
            if let weightsURL, NFKMLXLatentModel.isDirectory(weightsURL) {
                return try model(directoryURL: weightsURL, residency: options.residency,
                                 textEncoderPrecision: options.precisionName, adapters: adapters).makeBackend()
            }
            guard adapters.isEmpty else {
                throw NFKMLXError.unsupportedConfiguration("\(modelName) holds adapters beside a release directory, not a "
                                                          + "single checkpoint")
            }
            return try backend(weightsURL: weightsURL)
        }
    }
}

final class NFKMLXSDUpscalerModel: NFKMLXLatentModel {
    let noiseLevel: Int

    /// The release pipeline's `noise_level`.
    static let releaseNoiseLevel = 20

    /// The release pipeline's `guidance_scale`.
    static let releaseGuidanceScale: Float = 9

    /// The release's `scheduler_config.json` and `low_res_scheduler` share one scaled-linear schedule.
    static let betaStart: Float = 0.0001
    static let betaEnd: Float = 0.02

    /// The release's text tower, loaded on use and held as ``textStaging`` says, and its vocabulary, for a
    /// model built from a release directory.
    var textEncoder: NFKMLXStage<NFKMLXSDTextEncoderNet>?
    var tokenizer: NFKMLXSDPromptTokenizer?
    /// Whether the text tower stays loaded between requests.
    var textStaging = NFKMLXStagedModel(resident: true)

    /// The release's `vae/config.json` `sample_size`, which sizes diffusers' decode tiles.
    static let decodeTileSize = 256

    /// The latent area past which the decode runs as diffusers' tiled decode: an image past 2048 × 2048,
    /// whose untiled float32 decode holds single maps of 9 to 17 GB.
    static let tiledDecodeLatentArea = 512 * 512

    /// The decoded image `[H, W, 3]` in `0...1`, tiled past ``tiledDecodeLatentArea``.
    func upscaled(_ latent: MLXArray) -> MLXArray {
        guard latent.dim(0) * latent.dim(1) > Self.tiledDecodeLatentArea else { return decoded(latent) }
        let batched = latent.reshaped([1, latent.dim(0), latent.dim(1), latent.dim(2)])
        let typed = batched.asType(NFKReferenceRounding.parameterType(of: pipeline.vae))
        let image = pipeline.vae.tiledDecode(NFKReferenceRounding.divided(typed, by: scale),
                                             sampleSize: Self.decodeTileSize)
        return clip((image[0] + 1) / 2, min: 0, max: 1)
    }

    init(unet: NFKMLXSDUNetConfiguration = .upscaler, vae: NFKMLXSDVAEConfiguration = .upscaler,
         steps: Int, noiseLevel: Int) {
        self.noiseLevel = noiseLevel
        super.init(unet: unet, vae: vae, steps: steps)
    }

    static func makeScheduler() -> NFKDDIMScheduler {
        NFKDDIMScheduler(betaStart: betaStart, betaEnd: betaEnd, predictionType: .vPrediction)
    }

    /// The low-resolution image `[1, h, w, 3]` in `-1...1` noised to ``noiseLevel``, as the pipeline's
    /// `low_res_scheduler.add_noise` forms the conditioning the UNet is trained on. The noise is the
    /// run's encoding stream 1.
    func noised(_ low: MLXArray) -> MLXArray {
        let alphaBar = Self.makeScheduler().alphaBar(at: noiseLevel)
        let noise = NFKMLXDiffusionBackend.encodingNoise(height: low.dim(1), width: low.dim(2), channels: low.dim(3),
                                                         stream: 1).reshaped(low.shape)
        return low * sqrtf(alphaBar) + noise * sqrtf(1 - alphaBar)
    }

    /// The `[1, tokens, 1024]` embedding of each prompt through the release's text tower, at the UNet's
    /// type, or nil for a model built without one. A model built without a tokenizer encodes the padding
    /// sequence. A staged tower is released before this returns.
    func embeddings(of prompts: [String]) throws -> [MLXArray]? {
        guard let textEncoder else { return nil }
        let dtype = NFKReferenceRounding.parameterType(of: pipeline.unet)
        return try textStaging.with(textEncoder) { (net: NFKMLXSDTextEncoderNet) -> [MLXArray] in
            let length = net.configuration.contextLength
            return prompts.map { prompt in
                let tokens = tokenizer?.tokens(for: prompt, contextLength: length) ?? Array(repeating: 0, count: length)
                return net.encode(tokens).hidden.asType(dtype)
            }
        }
    }

    static let contextKey = "context"
    static let unconditionalContextKey = "uncontext"

    func encode(request: NFKInferenceRequest, image: MLXArray?) throws -> NFKDiffusionContext {
        guard let image else { throw NFKMLXError.unsupportedInput }
        // The upscaler conditions on the low-resolution image itself, not on its latent, and denoises a
        // latent four times its size.
        let low = image.reshaped([1, image.shape[0], image.shape[1], image.shape[2]]) * 2 - 1
        var conditioning = try strengthConditioning(for: request)
        conditioning["low"] = noised(low)[0]
        let prompt = request.prompt ?? "", negativePrompt = request.negativePrompt ?? ""
        // An unconditional context equal to the conditional one guides nothing, so one pass runs.
        let guides = negativePrompt != prompt
        if let embeddings = try embeddings(of: guides ? [prompt, negativePrompt] : [prompt]) {
            conditioning[Self.contextKey] = embeddings[0]
            if guides {
                conditioning[Self.unconditionalContextKey] = embeddings[1]
            }
        }
        return NFKDiffusionContext(conditioning: conditioning, width: image.shape[1], height: image.shape[0])
    }

    /// One pass of the UNet over the latent joined to the noised low-resolution image.
    private func prediction(_ input: MLXArray, _ timestep: NFKDiffusionTimestep, context: MLXArray) -> MLXArray {
        // The UNet runs at the input image's own size, so its maps reach pixel size.
        NFKMLXOrderedBlocks.$stripsLargeMaps.withValue(true) {
            pipeline.unet(input, timestep: MLXArray([Int32(timestep.train)]), context: context,
                          classLabel: MLXArray([Int32(noiseLevel)]))
        }
    }

    /// One denoising step. Above a guidance of 1, with a negative prompt that differs from the prompt,
    /// the unconditional and conditional predictions combine as the pipeline combines them. They run
    /// one after the other: the UNet's maps reach pixel size, and a batch of two doubles them.
    func denoise(_ latent: MLXArray, _ timestep: NFKDiffusionTimestep, _ context: NFKDiffusionContext,
                 _ guidanceScale: Float) -> MLXArray {
        guard let low = context.conditioning["low"] else { return latent }
        let batched = latent.reshaped([1, context.height, context.width, latent.shape[latent.ndim - 1]])
        let conditioned = low.reshaped([1, context.height, context.width, low.shape[2]])
        let input = concatenated([batched, conditioned], axis: 3)
        let conditional = atStrengths(of: context) {
            prediction(input, timestep, context: context.conditioning[Self.contextKey] ?? self.context)
        }
        guard guidanceScale > 1, let unconditionalContext = context.conditioning[Self.unconditionalContextKey] else {
            return conditional.reshaped(latent.shape)
        }
        let unconditional = atStrengths(of: context) { prediction(input, timestep, context: unconditionalContext) }
        eval(unconditional)
        return NFKReferenceRounding.guided(unconditional, conditional, scale: guidanceScale).reshaped(latent.shape)
    }

    func makeBackend() -> NFKMLXDiffusionBackend {
        let holder = NFKMLXLatentHolder(self)
        var configuration = NFKDiffusionConfiguration(steps: steps, guidanceScale: Self.releaseGuidanceScale)
        configuration.latentChannels = pipeline.vae.configuration.latentChannels

        return NFKMLXDiffusionBackend(
            identifier: NFKMLXSDUpscaler.modelName, configuration: configuration,
            scheduler: Self.makeScheduler(),
            encodedInputKeys: textEncoder == nil ? [] : [NFKInputPrompt, NFKInputNegativePrompt],
            encodedParameterKeys: encodedParameterKeys,
            encode: { request, image, _ in
                try (holder.model as! NFKMLXSDUpscalerModel).encode(request: request, image: image)
            },
            denoise: { latent, timestep, context, guidance in
                (holder.model as! NFKMLXSDUpscalerModel).denoise(latent, timestep, context, guidance)
            },
            decode: { latent in (holder.model as! NFKMLXSDUpscalerModel).upscaled(latent) })
    }
}
