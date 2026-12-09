//
//  NFKMLXTextToImage.swift
//  InferKitMLX
//
//  Stable Diffusion text-to-image, on `NFKMLXDiffusionBackend`.
//
//  Every part is already in this package and at reference parity: `NFKMLXSDTextEncoderNet` encodes the
//  prompt, `NFKMLXSDUNet` predicts the noise, `NFKDDIMScheduler` samples, `NFKMLXSDAutoencoder` decodes.
//  This file is the wiring — a prompt becomes token ids, the ids become a conditioning sequence, and
//  the loop runs with classifier-free guidance.
//

import Foundation
import InferKit
import MLX
import MLXNN

/// The sampler a Stable Diffusion run steps through.
///
/// - `ddim`: DDIM at the release's own timestep spacing, for a base release.
/// - `ddimTrailing`: DDIM counted down from the end of the training range, for the few-step
///   distillations trained that way (SDXL-Turbo, SDXL-Lightning).
/// - `lcm`: the latent consistency sampler, for an LCM-distilled UNet or an LCM-LoRA merged into a base
///   UNet.
/// - `tcd`: the trajectory consistency sampler, for the Hyper-SD unified adapters, which run at one to
///   eight steps from one file.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXSDSampler)
public enum NFKMLXSDSampler: Int, Sendable {
    @objc(NFKMLXSDSamplerDDIM) case ddim
    @objc(NFKMLXSDSamplerDDIMTrailing) case ddimTrailing
    @objc(NFKMLXSDSamplerLCM) case lcm
    @objc(NFKMLXSDSamplerTCD) case tcd
}

/// The geometry and schedule of a text-to-image release.
public struct NFKMLXSDTextToImageConfiguration: Sendable {
    public var unet: NFKMLXSDUNetConfiguration = NFKMLXSDUNetConfiguration()
    public var vae: NFKMLXSDVAEConfiguration = .stableDiffusion
    public var textEncoder: NFKMLXSDTextEncoderConfiguration = .stableDiffusion15
    /// A second text tower, for the releases that cross-attend to two. Its sequence joins the first's
    /// along the feature axis and it supplies the pooled embedding.
    public var secondaryTextEncoder: NFKMLXSDTextEncoderConfiguration?
    /// The latent side the release is trained at. 64 is a 512-pixel image through an eight-fold
    /// autoencoder.
    public var sampleSize: Int = 64
    public var steps: Int = 20
    public var guidanceScale: Float = 7.5
    public var predictionType: NFKDiffusionPredictionType = .epsilon
    public var timestepSpacing: NFKDiffusionTimestepSpacing = .leading
    /// The reference's `force_zeros_for_empty_prompt`. Where a release sets it, a request carrying NO
    /// negative prompt conditions on zeros rather than on the embedding of an empty sentence — the two
    /// differ, and SDXL is trained against the first. A request that supplies an empty string is
    /// asking for that sentence, and gets it, which is the distinction the reference draws too.
    public var zerosForEmptyNegativePrompt: Bool = false
    /// The sampler the loop steps through. DDIM at `timestepSpacing` for every base release; the latent
    /// consistency sampler for an LCM-distilled UNet or a base UNet with an LCM-LoRA merged in.
    /// Introduced in InferKit 0.4.0.
    public var sampler: NFKMLXSDSampler = .ddim
    /// The distillation's step count, which spaces the latent and trajectory consistency schedules (the
    /// reference's `original_inference_steps`). Introduced in InferKit 0.4.0.
    public var latentConsistencyOriginalSteps: Int = 50
    /// The trajectory consistency sampler's stochastic parameter (the reference's `eta`), `0...1`. 1,
    /// the Hyper-SD recipe, re-noises every non-final step from the clean estimate; lower values keep
    /// more of each step's own noise, and 0 is deterministic. A request overrides it through
    /// `NFKMLXTextToImageParameterKey.trajectoryConsistencyEta`. Introduced in InferKit 0.4.0.
    public var trajectoryConsistencyEta: Float = 1

    public var latentChannels: Int { vae.latentChannels }

    /// This configuration run with a distilled few-step adapter merged into its UNet: `.lcm` steps the
    /// latent consistency sampler, `.tcd` the trajectory consistency sampler (the Hyper-SD unified
    /// adapters), `.ddimTrailing` counts DDIM down from the end of the training range (SDXL-Lightning,
    /// SDXL-Turbo, the Hyper-SD N-step adapters), and `.ddim` keeps the release's own schedule. When the
    /// sampler changes, `steps` and `guidanceScale` default to what the adapters are trained for: 4
    /// steps and guidance 1 under LCM, 4 steps and none under the trailing sampler, 1 step and none
    /// under TCD; a configuration already on the sampler keeps its own values (`.latentConsistency15`
    /// keeps guidance 8). A request's `NFKParameterSteps` and `NFKParameterGuidanceScale` override them
    /// per run, and `NFKMLXTextToImageParameterKey.trajectoryConsistencyEta` overrides the TCD `eta`.
    /// Introduced in InferKit 0.4.0.
    public func withSampler(_ sampler: NFKMLXSDSampler, steps: Int? = nil, guidanceScale: Float? = nil) -> Self {
        var c = self
        if sampler != self.sampler {
            c.sampler = sampler
            switch sampler {
            case .ddim:
                break
            case .ddimTrailing:
                c.timestepSpacing = .trailing
                c.steps = 4
                c.guidanceScale = 0
            case .lcm:
                c.steps = 4
                c.guidanceScale = 1
            case .tcd:
                c.steps = 1
                c.guidanceScale = 0
            }
        }
        if let steps { c.steps = steps }
        if let guidanceScale { c.guidanceScale = guidanceScale }
        return c
    }

    /// The scheduler `sampler` names.
    func makeScheduler() -> any NFKDiffusionScheduler {
        switch sampler {
        case .ddim, .ddimTrailing:
            return NFKDDIMScheduler(predictionType: predictionType, spacing: timestepSpacing)
        case .lcm:
            return NFKLCMScheduler(predictionType: predictionType,
                                   originalInferenceSteps: latentConsistencyOriginalSteps)
        case .tcd:
            return NFKTCDScheduler(predictionType: predictionType,
                                   originalInferenceSteps: latentConsistencyOriginalSteps,
                                   eta: trajectoryConsistencyEta)
        }
    }
    public var scaleFactor: Float { vae.scaleFactor }
    /// How many pixels one latent cell covers: the autoencoder halves at every level but the first.
    public var latentStride: Int { 1 << (vae.blockChannels.count - 1) }

    public init() {}

    /// Stable Diffusion 1.5, which the defaults spell out.
    public static let stableDiffusion15 = NFKMLXSDTextToImageConfiguration()

    /// Stable Diffusion 2.1 base: the same structure at a wider cross-attention, with the
    /// transformer's ends projected by a linear layer, conditioned on the OpenCLIP tower.
    public static let stableDiffusion21: NFKMLXSDTextToImageConfiguration = {
        var c = NFKMLXSDTextToImageConfiguration()
        c.unet.crossAttentionDimensions = 1024
        c.unet.attentionHeads = [5, 10, 20, 20]
        c.unet.usesLinearProjection = true
        c.textEncoder = .stableDiffusion21
        return c
    }()

    /// Stable Diffusion 2.1 at 768, whose model predicts the velocity rather than the noise.
    public static let stableDiffusion21V: NFKMLXSDTextToImageConfiguration = {
        var c = NFKMLXSDTextToImageConfiguration.stableDiffusion21
        c.predictionType = .vPrediction
        c.sampleSize = 96
        return c
    }()

    /// SDXL base 1.0: the two-tower geometry at the release's own schedule, 1024 pixels, guidance 5.
    /// Introduced in InferKit 0.4.0.
    public static let sdxl: NFKMLXSDTextToImageConfiguration = {
        var c = NFKMLXSDTextToImageConfiguration()
        c.unet = .sdxl
        c.vae.scaleFactor = 0.13025
        c.textEncoder = .sdxlPrimary
        c.secondaryTextEncoder = .sdxlSecondary
        c.sampleSize = 128
        c.steps = 50
        c.guidanceScale = 5
        c.zerosForEmptyNegativePrompt = true
        return c
    }()

    /// SDXL-Turbo: a distilled few-step release. Its schedule counts down from the end of the training
    /// range, and it is trained to run without classifier-free guidance.
    public static let sdxlTurbo: NFKMLXSDTextToImageConfiguration = {
        var c = NFKMLXSDTextToImageConfiguration.sdxl
        c.sampleSize = 64
        c.steps = 1
        c.guidanceScale = 0
        c.timestepSpacing = .trailing
        return c
    }()

    /// SDXL-Lightning: the SDXL base UNet with ByteDance's four-step adapter merged in, counting DDIM
    /// down from the end of the training range with no guidance. The two- and eight-step adapters run
    /// through the same configuration at their own step counts. Introduced in InferKit 0.4.0.
    public static let sdxlLightning: NFKMLXSDTextToImageConfiguration = sdxl.withSampler(.ddimTrailing)

    /// A latent consistency model distilled from Stable Diffusion 1.5 (LCM Dreamshaper v7): the SD 1.5
    /// geometry plus a 256-wide guidance projection into the time embedding, sampled by the latent
    /// consistency scheduler over four steps at 768 pixels, the release's `sample_size` of 96. It
    /// conditions on its guidance scale (8 by default) in place of classifier-free guidance.
    /// Introduced in InferKit 0.4.0.
    public static let latentConsistency15: NFKMLXSDTextToImageConfiguration = {
        var c = NFKMLXSDTextToImageConfiguration.stableDiffusion15.withSampler(.lcm, guidanceScale: 8)
        c.unet.timeConditionProjectionDimensions = 256
        c.sampleSize = 96
        return c
    }()

    /// A small configuration for offline structure and round-trip tests.
    public static let tiny: NFKMLXSDTextToImageConfiguration = {
        var c = NFKMLXSDTextToImageConfiguration()
        c.unet.blockChannels = [32, 64]
        c.unet.attends = [true, false]
        c.unet.attentionHeads = [2, 2]
        c.unet.layersPerBlock = 1
        c.unet.onlyCrossAttention = [false, false]
        c.unet.normalizationGroups = 8
        c.unet.crossAttentionDimensions = 32
        c.vae.blockChannels = [16, 32]
        c.vae.layersPerBlock = 1
        c.vae.normalizationGroups = 8
        c.textEncoder = .tiny
        c.sampleSize = 8
        c.steps = 2
        return c
    }()
}

/// Where a release's files sit. A downloaded release is a directory tree, so ``init(directoryURL:)``
/// resolves the usual one; a caller holding the files elsewhere names them individually.
public struct NFKMLXSDReleaseFiles: Sendable {
    public var unet: URL
    public var vae: URL
    public var textEncoder: URL
    public var tokenizer: URL
    /// The second tower's weights and vocabulary, for a release that carries one.
    public var secondaryTextEncoder: URL?
    public var secondaryTokenizer: URL?

    public init(unet: URL, vae: URL, textEncoder: URL, tokenizer: URL,
                secondaryTextEncoder: URL? = nil, secondaryTokenizer: URL? = nil) {
        self.unet = unet
        self.vae = vae
        self.textEncoder = textEncoder
        self.tokenizer = tokenizer
        self.secondaryTextEncoder = secondaryTextEncoder
        self.secondaryTokenizer = secondaryTokenizer
    }

    /// The released directory layout: `unet/`, `vae/`, `text_encoder/`, `tokenizer/`, and — for a
    /// two-tower release — `text_encoder_2/` and `tokenizer_2/`. A release that publishes only
    /// half-precision weights names them `.fp16.safetensors`, so both spellings are tried.
    public init(directoryURL: URL) throws {
        func weights(_ folder: String, _ base: String) throws -> URL {
            try Self.weightsURL(in: directoryURL, folder: folder, base: base)
        }
        unet = try weights("unet", "diffusion_pytorch_model")
        vae = try weights("vae", "diffusion_pytorch_model")
        textEncoder = try weights("text_encoder", "model")
        tokenizer = directoryURL.appendingPathComponent("tokenizer")
        let second = directoryURL.appendingPathComponent("text_encoder_2")
        if FileManager.default.fileExists(atPath: second.path) {
            secondaryTextEncoder = try weights("text_encoder_2", "model")
            secondaryTokenizer = directoryURL.appendingPathComponent("tokenizer_2")
        }
    }

    /// The component folder's `<base>.safetensors`, else its `<base>.fp16.safetensors`.
    static func weightsURL(in directoryURL: URL, folder: String, base: String) throws -> URL {
        let directory = directoryURL.appendingPathComponent(folder)
        for name in ["\(base).safetensors", "\(base).fp16.safetensors"] {
            let candidate = directory.appendingPathComponent(name)
            if FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        throw NFKMLXError.weightsMismatch("the release carries no \(folder)/\(base).safetensors")
    }
}

/// Stable Diffusion text-to-image.
///
/// A request with no image input runs text-to-image; a request carrying a `CGImage` under
/// `NFKInputImage` runs image-to-image, with `NFKParameterStrength` controlling how much of the source
/// survives; a mask under `NFKInputMask` beside the image runs inpainting, regenerating the white region
/// and keeping the black one. `NFKInputPrompt`, `NFKInputNegativePrompt`, `NFKParameterSteps`,
/// `NFKParameterGuidanceScale`, `NFKParameterSeed`, and `NFKParameterWidth` / `NFKParameterHeight`
/// shape the run. The result carries the generated image under `NFKOutputImage`.
/// Run inference off the render thread.
@objc(NFKMLXTextToImage)
public final class NFKMLXTextToImage: NSObject {

    /// The request inputs the conditioning reads, which the backend adds to its own.
    static let encodedInputKeys: Set<String> = [NFKInputPrompt, NFKInputNegativePrompt]

    /// The request inputs the conditioning reads: the prompts, and the reference-image embedding where an
    /// IP-Adapter is attached.
    static func encodedInputKeys(readsImageEmbedding: Bool) -> Set<String> {
        readsImageEmbedding ? encodedInputKeys.union([NFKMLXInputImageEmbedding]) : encodedInputKeys
    }

    /// The request parameters the conditioning reads, which the backend adds to its own.
    static let encodedParameterKeys: Set<String> = [NFKParameterWidth, NFKParameterHeight]

    /// The identifier a backend built here reports. Text-to-image takes a whole release rather than a
    /// single checkpoint, so it has no `NFKMLXModelRegistry` entry — the registry's factory signature
    /// is one weights URL.
    @objc public static let modelName = "stable-diffusion"

    /// Builds a text-to-image backend from a release's own files.
    public static func backend(configuration: NFKMLXSDTextToImageConfiguration,
                               files: NFKMLXSDReleaseFiles,
                               precision: NFKMLXWeightPrecision = .float32) throws -> any NFKInferenceBackend {
        try NFKMLXSDTextToImageModel(configuration: configuration, files: files,
                                     precision: precision).makeBackend()
    }

    /// Builds a text-to-image backend from a downloaded release directory.
    ///
    /// A release published only in half precision loads at `.float32` by default, which doubles what it
    /// occupies; pass `.checkpoint` to run it as published.
    public static func backend(configuration: NFKMLXSDTextToImageConfiguration,
                               directoryURL: URL,
                               precision: NFKMLXWeightPrecision = .float32) throws -> any NFKInferenceBackend {
        try backend(configuration: configuration,
                    files: NFKMLXSDReleaseFiles(directoryURL: directoryURL), precision: precision)
    }

    /// Builds a text-to-image backend from a downloaded release directory, every network's floating tensors
    /// converted to `dtype` as they are read where `dtype` is set, else held at `precision`. A two-tower
    /// release whose autoencoder sets `force_upcast` decodes at float32 from the converted weights, as
    /// diffusers' SDXL pipelines do.
    static func backend(configuration: NFKMLXSDTextToImageConfiguration, directoryURL: URL,
                        precision: NFKMLXWeightPrecision, castingTo dtype: DType?,
                        adapters: [(url: URL, strength: Float)] = []) throws -> any NFKInferenceBackend {
        let model = try NFKMLXSDTextToImageModel(configuration: configuration,
                                                 files: NFKMLXSDReleaseFiles(directoryURL: directoryURL),
                                                 precision: precision, castingTo: dtype)
        try model.attachAdapters(adapters)
        return model.makeBackend()
    }

    /// Builds a text-to-image backend from a release directory with released LoRAs held beside its weights.
    ///
    /// @discussion Each adapter reaches the UNet and, where it adapts them, the text towers, in the kohya or
    /// PEFT layouts ``NFKMLXSDLoRA`` reads. The adapters stay unmerged: they stack in order, and a request
    /// sets each one's strength through `NFKParameterAdapterStrengths`, an array in the order of
    /// `adapterURLs`, without touching a weight. A request without it runs each adapter at its strength
    /// here. The release loads as published.
    ///
    /// - Parameters:
    ///   - model: the release's architecture.
    ///   - directoryURL: the release directory, laid out as diffusers publishes it.
    ///   - adapterURLs: the adapters' safetensors files.
    ///   - strengths: one strength per adapter; 1 runs an adapter as trained.
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the counts differ, and
    ///   `NFKMLXError.loRANotApplicable` when an adapter does not fit the release.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithModel:directoryURL:adapterURLs:strengths:error:)
    public static func backend(model: NFKMLXStableDiffusionModel, directoryURL: URL, adapterURLs: [URL],
                               strengths: [NSNumber]) throws -> any NFKInferenceBackend {
        guard adapterURLs.count == strengths.count else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(adapterURLs.count) adapters take \(adapterURLs.count) strengths, not \(strengths.count)")
        }
        return try backend(configuration: NFKMLXStableDiffusionRelease(model).configuration, directoryURL: directoryURL,
                           precision: .checkpoint, castingTo: nil,
                           adapters: zip(adapterURLs, strengths).map { ($0, $1.floatValue) })
    }

    /// Builds a text-to-image backend from a downloaded release directory, choosing the release by
    /// name — the Objective-C path, where the configuration struct cannot go.
    ///
    /// A release published only in half precision loads as published; a Swift caller passing
    /// `precision` chooses. Run inference off the render thread.
    @objc(backendWithModel:directoryURL:error:)
    public static func backend(model: NFKMLXStableDiffusionModel,
                               directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(configuration: NFKMLXStableDiffusionRelease(model).configuration,
                    directoryURL: directoryURL, precision: .checkpoint)
    }

    /// Builds a text-to-image backend with random weights, for a structure or round-trip test. The
    /// output is noise; a released checkpoint is what makes it an image.
    static func backend(configuration: NFKMLXSDTextToImageConfiguration) -> any NFKInferenceBackend {
        NFKMLXSDTextToImageModel(configuration: configuration).makeBackend()
    }

    /// Builds a text-to-image backend from a release directory with a released LoRA merged into its
    /// UNet: an LCM-LoRA, an SDXL-Lightning step adapter, or a fine-tune published in the same layouts.
    ///
    /// The configuration carries the sampler the adapter needs (``NFKMLXSDTextToImageConfiguration/withSampler(_:steps:guidanceScale:)``).
    /// `adapterScale` multiplies the adapter's own alpha; 1 applies it as trained. The merge is into the
    /// loaded weights, so the backend runs at the base model's cost. An adapter that also adapts the
    /// text towers is refused (``NFKMLXSDLoRA``), because this merge reaches the UNet only.
    /// Introduced in InferKit 0.4.0.
    public static func backend(configuration: NFKMLXSDTextToImageConfiguration, directoryURL: URL,
                               adapterURL: URL, adapterScale: Float = 1,
                               precision: NFKMLXWeightPrecision = .float32) throws -> any NFKInferenceBackend {
        let model = try NFKMLXSDTextToImageModel(
            configuration: configuration, files: NFKMLXSDReleaseFiles(directoryURL: directoryURL),
            precision: precision)
        try model.mergeAdapter(url: adapterURL, scale: adapterScale)
        return model.makeBackend()
    }

    /// Builds a text-to-image backend by release name with a released LoRA merged in and the sampler
    /// the adapter needs — the Objective-C path, where the configuration struct cannot go.
    ///
    /// @discussion `NFKMLXSDSamplerLCM` with `latent-consistency/lcm-lora-sdv1-5` on
    /// `NFKMLXStableDiffusionModelStableDiffusion15`, or `NFKMLXSDSamplerDDIMTrailing` with
    /// `ByteDance/SDXL-Lightning`'s `sdxl_lightning_4step_lora.safetensors` on
    /// `NFKMLXStableDiffusionModelSdxlBase`, are the measured pairings. The sampler sets the step count
    /// and guidance the adapters are trained for (4 steps; guidance 1 under LCM, none under trailing
    /// DDIM); `NFKParameterSteps` and `NFKParameterGuidanceScale` override them per request. The release
    /// loads as published. Introduced in InferKit 0.4.0.
    @objc(backendWithModel:directoryURL:adapterURL:adapterScale:sampler:error:)
    public static func backend(model: NFKMLXStableDiffusionModel, directoryURL: URL, adapterURL: URL,
                               adapterScale: Float, sampler: NFKMLXSDSampler) throws -> any NFKInferenceBackend {
        try backend(configuration: NFKMLXStableDiffusionRelease(model).configuration.withSampler(sampler),
                    directoryURL: directoryURL, adapterURL: adapterURL, adapterScale: adapterScale,
                    precision: .checkpoint)
    }

    /// Builds a text-to-image backend that steers generation with an IP-Adapter reference image. The
    /// adapter at `adapterURL` is loaded onto the release's UNet; a run reads the reference as a
    /// precomputed CLIP image embedding under `NFKMLXInputImageEmbedding` (an array of numbers, computed
    /// with the adapter's own image encoder — the h94 SD-1.5 adapter uses CLIP-ViT-H/14), blended at
    /// `scale`. A request with no embedding is an ordinary text-to-image run.
    public static func imageAdapterBackend(configuration: NFKMLXSDTextToImageConfiguration,
                                           directoryURL: URL, adapterURL: URL, scale: Float = 1,
                                           precision: NFKMLXWeightPrecision = .float32) throws
        -> any NFKInferenceBackend {
        let model = try NFKMLXSDTextToImageModel(
            configuration: configuration,
            files: NFKMLXSDReleaseFiles(directoryURL: directoryURL), precision: precision)
        try model.attachImageAdapter(url: adapterURL, scale: scale)
        return model.makeBackend()
    }

    /// Builds an IP-Adapter text-to-image backend by release name — the Objective-C path, where the
    /// configuration struct cannot go. The release loads as published.
    @objc(imageAdapterBackendWithModel:directoryURL:adapterURL:scale:error:)
    public static func imageAdapterBackend(model: NFKMLXStableDiffusionModel, directoryURL: URL,
                                           adapterURL: URL, scale: Float) throws
        -> any NFKInferenceBackend {
        try imageAdapterBackend(configuration: NFKMLXStableDiffusionRelease(model).configuration,
                                directoryURL: directoryURL, adapterURL: adapterURL, scale: scale,
                                precision: .checkpoint)
    }
}

/// The request input key carrying an IP-Adapter reference-image embedding: an `NSArray` of numbers, the
/// CLIP image embedding a caller computed with the adapter's own image encoder.
public let NFKMLXInputImageEmbedding = "NFKMLXInputImageEmbedding"

/// Owns the networks and the tokenizer, and builds the diffusion backend around them.
final class NFKMLXSDTextToImageModel {

    let configuration: NFKMLXSDTextToImageConfiguration
    let pipeline: NFKMLXSDPipeline
    let textEncoder: NFKMLXSDTextEncoderNet
    let tokenizer: NFKMLXSDPromptTokenizer?
    let secondaryTextEncoder: NFKMLXSDTextEncoderNet?
    let secondaryTokenizer: NFKMLXSDPromptTokenizer?

    /// A starting latent in place of the loop's own seeded noise, for reproducing a run made by
    /// another implementation. See ``NFKDiffusionContext/initialLatent``.
    var startLatent: MLXArray?

    /// An IP-Adapter attached to the UNet, so a run can steer generation with a reference image. The
    /// per-request reference is a precomputed CLIP image embedding (the adapter's own image encoder,
    /// which the caller supplies); the blend `imageAdapterScale` is the adapter's strength.
    var imageAdapter: NFKMLXIPAdapter?
    var imageAdapterScale: Float = 1

    /// The context key carrying a run's adapter strengths.
    static let adapterStrengthsKey = "adapterStrengths"

    /// Loads an IP-Adapter onto the pipeline's UNet. A run then reads a per-request image embedding and
    /// blends its image-conditioned attention into every cross-attention.
    func attachImageAdapter(url: URL, scale: Float) throws {
        imageAdapter = try NFKMLXIPAdapter.load(from: url, into: pipeline.unet)
        imageAdapterScale = scale
    }

    /// Merges a released LoRA into the pipeline's UNet.
    @discardableResult
    func mergeAdapter(url: URL, scale: Float) throws -> NFKMLXSDLoRA.Report {
        try NFKMLXSDLoRA.merge(adapterURL: url, into: pipeline.unet, scale: scale)
    }

    /// The strengths the adapters held unmerged were loaded at, in load order.
    private(set) var adapterStrengths: [Float] = []

    /// Holds released LoRAs beside the UNet's and the text towers' weights, after any already held. A run
    /// gives each its strength through `NFKParameterAdapterStrengths`, else the strength it is loaded at.
    @discardableResult
    func attachAdapters(_ adapters: [(url: URL, strength: Float)]) throws -> NFKMLXSDLoRA.AttachReport {
        let offset = adapterStrengths.count
        let report = try NFKMLXSDLoRA.attach(adapters, startingAt: offset, unet: pipeline.unet, textEncoder: textEncoder,
                                             secondaryTextEncoder: secondaryTextEncoder)
        adapterStrengths += adapters.map(\.strength)
        return report
    }

    /// The strengths a request gives the held adapters: its `NFKParameterAdapterStrengths` over the loaded
    /// strengths, or nil for a model that holds none.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the parameter is not an array of numbers or
    ///   names more adapters than the model holds.
    func adapterStrengths(for request: NFKInferenceRequest) throws -> [Float]? {
        try NFKMLXAdapterRun.strengths(for: request, loaded: adapterStrengths)
    }

    /// The draws a consistency sampler re-noises with, in place of its seeded stream, for reproducing a
    /// run made by another implementation. See ``NFKLCMScheduler/noise`` and ``NFKTCDScheduler/noise``.
    var samplerNoise: (@Sendable (NFKDiffusionTimestep) -> MLXArray?)?

    /// The configuration's scheduler, carrying ``samplerNoise`` where the sampler draws noise.
    func makeScheduler() -> any NFKDiffusionScheduler {
        makeScheduler(configuration)
    }

    /// The scheduler a request asks for, or nil where the request changes nothing: under the trajectory
    /// consistency sampler, `NFKMLXTextToImageParameterKey.trajectoryConsistencyEta` sets `eta` for that
    /// request alone.
    func scheduler(for request: NFKInferenceRequest) -> (any NFKDiffusionScheduler)? {
        guard configuration.sampler == .tcd,
              let eta = (request.parameter(forKey: NFKMLXTextToImageParameterKey.trajectoryConsistencyEta) as? NSNumber)
        else { return nil }
        var adjusted = configuration
        adjusted.trajectoryConsistencyEta = eta.floatValue
        return makeScheduler(adjusted)
    }

    private func makeScheduler(_ configuration: NFKMLXSDTextToImageConfiguration) -> any NFKDiffusionScheduler {
        switch configuration.makeScheduler() {
        case var lcm as NFKLCMScheduler:
            lcm.noise = samplerNoise
            return lcm
        case var tcd as NFKTCDScheduler:
            tcd.noise = samplerNoise
            return tcd
        case let other:
            return other
        }
    }

    /// Whether the UNet conditions on its guidance scale through a projection, as an LCM-distilled model
    /// does. Such a model runs one pass and no classifier-free guidance, as the reference pipeline does.
    var conditionsOnGuidance: Bool { configuration.unet.timeConditionProjectionDimensions != nil }

    /// The guidance embedding the UNet reads, `[batch, timeConditionProjectionDimensions]`, or nil for a
    /// model without the projection.
    func guidanceEmbedding(_ guidanceScale: Float, batch: Int) -> MLXArray? {
        guard let channels = configuration.unet.timeConditionProjectionDimensions else { return nil }
        return repeated(NFKSDTimesteps.guidanceEmbedding(guidanceScale, channels: channels), count: batch, axis: 0)
    }

    /// An untrained model, for structure and round-trip tests. Without a tokenizer, a prompt encodes
    /// as the empty sequence.
    init(configuration: NFKMLXSDTextToImageConfiguration) {
        self.configuration = configuration
        pipeline = NFKMLXSDPipeline(unet: configuration.unet, vae: configuration.vae)
        pipeline.train(false)
        textEncoder = NFKMLXSDTextEncoderNet(configuration: configuration.textEncoder)
        textEncoder.train(false)
        tokenizer = nil
        secondaryTextEncoder = configuration.secondaryTextEncoder.map {
            let net = NFKMLXSDTextEncoderNet(configuration: $0)
            net.train(false)
            return net
        }
        secondaryTokenizer = nil
    }

    /// A released model, its floating tensors converted to `dtype` as they are read where `dtype` is set,
    /// else held at `precision`.
    init(configuration: NFKMLXSDTextToImageConfiguration, files: NFKMLXSDReleaseFiles,
         precision: NFKMLXWeightPrecision = .float32, castingTo dtype: DType? = nil) throws {
        self.configuration = configuration
        pipeline = NFKMLXSDPipeline(unet: configuration.unet, vae: configuration.vae)
        try pipeline.loadWeights(unetURL: files.unet, vaeURL: files.vae, precision: precision, castingTo: dtype)
        // diffusers' SDXL pipelines decode a float16 autoencoder in float32 where the release sets
        // `force_upcast`: its activations leave float16's range.
        let vaeType = NFKReferenceRounding.parameterType(of: pipeline.vae)
        if configuration.secondaryTextEncoder != nil, vaeType == .float16,
           NFKMLXStableDiffusionModels.forcesUpcast(vaeWeightsURL: files.vae) {
            pipeline.vae.update(parameters: pipeline.vae.parameters().mapValues { $0.asType(.float32) })
        }
        pipeline.train(false)
        textEncoder = try NFKMLXSDTextEncoder.net(configuration: configuration.textEncoder,
                                                  weightsURL: files.textEncoder, precision: precision, castingTo: dtype)
        tokenizer = try NFKMLXSDPromptTokenizer(directoryURL: files.tokenizer)

        guard let secondary = configuration.secondaryTextEncoder else {
            secondaryTextEncoder = nil
            secondaryTokenizer = nil
            return
        }
        guard let weightsURL = files.secondaryTextEncoder, let vocabularyURL = files.secondaryTokenizer else {
            throw NFKMLXError.weightsMismatch("this release cross-attends to two text towers, and the "
                                              + "second one's files are missing")
        }
        secondaryTextEncoder = try NFKMLXSDTextEncoder.net(configuration: secondary, weightsURL: weightsURL,
                                                            precision: precision, castingTo: dtype)
        secondaryTokenizer = try NFKMLXSDPromptTokenizer(directoryURL: vocabularyURL)
    }

    func makeBackend(identifier: String = NFKMLXTextToImage.modelName) -> NFKMLXDiffusionBackend {
        let holder = NFKMLXSDTextToImageHolder(self)
        var backendConfiguration = NFKDiffusionConfiguration(steps: configuration.steps,
                                                             guidanceScale: configuration.guidanceScale)
        backendConfiguration.latentChannels = configuration.latentChannels

        return NFKMLXDiffusionBackend(
            identifier: identifier,
            configuration: backendConfiguration,
            scheduler: makeScheduler(),
            encodedInputKeys: NFKMLXTextToImage.encodedInputKeys(readsImageEmbedding: imageAdapter != nil),
            encodedParameterKeys: NFKMLXTextToImage.encodedParameterKeys
                .union(configuration.sampler == .tcd ? [NFKMLXTextToImageParameterKey.trajectoryConsistencyEta] : [])
                .union(adapterStrengths.isEmpty ? [] : [NFKParameterAdapterStrengths]),
            schedulerForRequest: { request in holder.model.scheduler(for: request) },
            encode: { request, image, mask in
                try holder.model.encode(request: request, image: image, mask: mask)
            },
            denoise: { latent, timestep, context, guidance in
                holder.model.denoise(latent, timestep, context, guidance)
            },
            decode: { latent in holder.model.decode(latent) })
    }

    private var scale: Float { configuration.scaleFactor }

    /// The conditioning for a prompt: the tokens padded to each tower's context length, encoded, and —
    /// where a release carries two towers — run together along the feature axis. The pooled embedding
    /// comes from the second tower, which is the only one that carries a projection.
    ///
    /// A model built without a tokenizer encodes the empty sequence, which is what a structure test
    /// needs and what a real run must not do.
    func embedding(of prompt: String) -> NFKSDTextEmbedding {
        func tokens(_ tokenizer: NFKMLXSDPromptTokenizer?, _ length: Int) -> [Int] {
            tokenizer?.tokens(for: prompt, contextLength: length) ?? Array(repeating: 0, count: length)
        }
        let primary = textEncoder.encode(tokens(tokenizer, configuration.textEncoder.contextLength))
        guard let secondaryTextEncoder, let configured = configuration.secondaryTextEncoder else {
            return primary
        }
        let secondary = secondaryTextEncoder.encode(tokens(secondaryTokenizer, configured.contextLength))
        return NFKSDTextEmbedding(hidden: concatenated([primary.hidden, secondary.hidden], axis: -1),
                                  pooled: secondary.pooled)
    }

    // The diffusion backend works with unbatched `[h, w, c]` latents, so the tensors it holds are 3-D;
    // the networks run batched, and the batch dimension is added and dropped at those calls.
    //
    // A mask beside a source image runs the reference's inpainting with a four-channel UNet: the mask
    // rides the context at the latent's size, and the backend holds the kept region to the source at
    // every step. A mask without an image has no source to keep and is not read.
    func encode(request: NFKInferenceRequest, image: MLXArray?, mask: MLXArray? = nil) throws -> NFKDiffusionContext {
        let strengths = try adapterStrengths(for: request)
        let (conditional, unconditional) = NFKMLXAdapterRun.$strengths.withValue(strengths) {
            let conditional = embedding(of: request.prompt ?? "")
            let unconditional = configuration.zerosForEmptyNegativePrompt && request.negativePrompt == nil
                ? NFKSDTextEmbedding(hidden: MLXArray.zeros(like: conditional.hidden),
                                     pooled: conditional.pooled.map { MLXArray.zeros(like: $0) })
                : embedding(of: request.negativePrompt ?? "")
            return (conditional, unconditional)
        }
        var conditioning = ["context": conditional.hidden, "uncontext": unconditional.hidden]
        // The run's strengths ride the context, so every step of this run reads them.
        if let strengths {
            conditioning[Self.adapterStrengthsKey] = MLXArray(strengths)
        }
        if let pooled = conditional.pooled, let unpooled = unconditional.pooled {
            conditioning["pooled"] = pooled
            conditioning["unpooled"] = unpooled
        }
        // The IP-Adapter's reference image tokens, and the zero-image tokens the guidance's
        // unconditional row reads (the reference's `negative_image_embeds`).
        if let imageAdapter, let embedding = requestImageEmbedding(request) {
            conditioning["ipTokens"] = imageAdapter.imageProjection(embedding)
            conditioning["ipUncond"] = imageAdapter.imageProjection(MLXArray.zeros(like: embedding))
        }

        guard let image else {
            let (height, width) = latentSize(for: request)
            conditioning["timeIds"] = timeIds(height: height, width: width)
            return NFKDiffusionContext(conditioning: conditioning, width: width, height: height,
                                       initialLatent: startLatent)
        }
        // The autoencoder is trained on `-1...1`, where the image bridge delivers `0...1`.
        let batched = image.reshaped([1, image.shape[0], image.shape[1], image.shape[2]]) * 2 - 1
        let source = pipeline.sampledLatent(of: batched, scale: scale, stream: 1)
        let (height, width, channels) = (source.shape[1], source.shape[2], source.shape[3])
        conditioning["timeIds"] = timeIds(height: height, width: width)
        let latentMask = mask.map {
            let plate = NFKMLXSDInpaintModel.plateMask($0, height: image.shape[0], width: image.shape[1])
            return NFKMLXResample.resizeNearest(plate, height: height, width: width).reshaped([height, width, 1])
        }
        return NFKDiffusionContext(conditioning: conditioning, width: width, height: height,
                                   sourceLatent: source.reshaped([height, width, channels]), mask: latentMask)
    }

    /// The latent grid a text-to-image request runs at: the release's own size, or a caller's pixel
    /// size divided by the autoencoder's stride and rounded to a whole latent cell.
    private func latentSize(for request: NFKInferenceRequest) -> (height: Int, width: Int) {
        func side(_ key: String) -> Int {
            guard let pixels = (request.parameter(forKey: key) as? NSNumber)?.intValue, pixels > 0 else {
                return configuration.sampleSize
            }
            return max(pixels / configuration.latentStride, 1)
        }
        return (side(NFKParameterHeight), side(NFKParameterWidth))
    }

    /// The reference's `time_ids`: the original size, the crop's top-left corner, and the target size,
    /// each in pixels. A plain generation crops nothing and targets what it renders.
    private func timeIds(height: Int, width: Int) -> MLXArray {
        let stride = configuration.latentStride
        let pixels = [height * stride, width * stride, 0, 0, height * stride, width * stride]
        return MLXArray(pixels.map { Float($0) }).reshaped([1, 6])
    }

    /// One denoising step. Above a guidance of 1 the conditional and unconditional predictions run as
    /// one batch of two, which makes classifier-free guidance one forward pass.
    func denoise(_ latent: MLXArray, _ timestep: NFKDiffusionTimestep,
                 _ context: NFKDiffusionContext, _ guidanceScale: Float) -> MLXArray {
        let strengths = context.conditioning[Self.adapterStrengthsKey]?.asArray(Float.self)
        let prediction = NFKMLXAdapterRun.$strengths.withValue(strengths) {
            branchPredictions(latent, timestep, context, guidanceScale)
        }
        guard runsClassifierFreeGuidance(context, guidanceScale) else {
            return prediction.reshaped(latent.shape).asType(latent.dtype)
        }
        let guided = NFKReferenceRounding.guided(prediction[0], prediction[1], scale: guidanceScale)
        return guided.reshaped(latent.shape).asType(latent.dtype)
    }

    /// Whether a step runs the unconditional and conditional predictions as a pair and combines them:
    /// above a guidance of 1, on a UNet that does not condition on its guidance scale, with an
    /// unconditional context to run. The same predicate decides the batch ``branchPredictions`` builds.
    func runsClassifierFreeGuidance(_ context: NFKDiffusionContext, _ guidanceScale: Float) -> Bool {
        guidanceScale > 1 && !conditionsOnGuidance && context.conditioning["context"] != nil
            && context.conditioning["uncontext"] != nil
    }

    /// The UNet's predictions for one step before the guidance combination: `[1, height, width,
    /// channels]` for a run without classifier-free guidance, `[2, …]` with the unconditional prediction
    /// first, as the reference batches them. A parity test compares each branch on its own. The latent
    /// is one image, reshaped to a batch of one here, so the only second row is the guidance pair.
    func branchPredictions(_ latent: MLXArray, _ timestep: NFKDiffusionTimestep,
                           _ context: NFKDiffusionContext, _ guidanceScale: Float) -> MLXArray {
        guard let conditional = context.conditioning["context"] else { return latent.reshaped([1] + latent.shape) }
        let channels = latent.shape[latent.ndim - 1]
        // The UNet runs at its own type, as a diffusers pipeline casts the latents to it; the prediction
        // returns to the sampler's type.
        let batched = latent.reshaped([1, context.height, context.width, channels])
            .asType(NFKReferenceRounding.parameterType(of: pipeline.unet))
        let step = MLXArray([Int32(timestep.train)])

        guard runsClassifierFreeGuidance(context, guidanceScale),
              let unconditional = context.conditioning["uncontext"] else {
            let image = context.conditioning["ipTokens"].map {
                NFKSDImageConditioning(tokens: $0, scale: imageAdapterScale)
            }
            return pipeline.unet(batched, timestep: step, context: conditional,
                                 added: added(context, key: "pooled", batch: 1),
                                 imageConditioning: image,
                                 guidanceEmbedding: guidanceEmbedding(guidanceScale, batch: 1))
        }
        // The reference orders the batch unconditional first, and reads the pair back the same way. The
        // adapter's image tokens ride the same order: zero-image for the unconditional row, the
        // reference for the conditional one.
        let image = context.conditioning["ipTokens"].flatMap { tokens in
            context.conditioning["ipUncond"].map {
                NFKSDImageConditioning(tokens: concatenated([$0, tokens], axis: 0), scale: imageAdapterScale)
            }
        }
        return pipeline.unet(concatenated([batched, batched], axis: 0), timestep: step,
                             context: concatenated([unconditional, conditional], axis: 0),
                             added: added(context, key: "unpooled", other: "pooled", batch: 2),
                             imageConditioning: image)
    }

    /// The per-request reference-image embedding for the IP-Adapter, `[1, embedDim]`, read from the
    /// `NFKMLXInputImageEmbedding` input (an array of numbers — the CLIP image embedding the caller
    /// computed with the adapter's own image encoder).
    private func requestImageEmbedding(_ request: NFKInferenceRequest) -> MLXArray? {
        guard let values = request.input(forKey: NFKMLXInputImageEmbedding) as? [NSNumber],
              !values.isEmpty else {
            return nil
        }
        return MLXArray(values.map { $0.floatValue }).reshaped([1, values.count])
    }

    /// The pooled embedding and size descriptor a two-tower release conditions on, batched to match the
    /// latent. A release without an addition embedding has none, and the UNet ignores what it is given.
    private func added(_ context: NFKDiffusionContext, key: String, other: String? = nil,
                       batch: Int) -> NFKSDAddedConditioning? {
        guard configuration.unet.additionEmbedding != nil,
              let first = context.conditioning[key],
              let timeIds = context.conditioning["timeIds"] else {
            return nil
        }
        let pooled = other.flatMap { context.conditioning[$0] }.map { concatenated([first, $0], axis: 0) }
            ?? first
        return NFKSDAddedConditioning(pooled: pooled,
                                      timeIds: repeated(timeIds, count: batch, axis: 0))
    }

    func decode(_ latent: MLXArray) -> MLXArray {
        let batched = latent.reshaped([1, latent.shape[0], latent.shape[1], latent.shape[2]])
        let image = pipeline.image(from: batched, scale: scale)
        // Back to the `0...1` the image bridge expects.
        let clamped = clip((image + 1) / 2, min: 0, max: 1)
        return clamped.reshaped([clamped.shape[1], clamped.shape[2], clamped.shape[3]])
    }
}

private final class NFKMLXSDTextToImageHolder: @unchecked Sendable {
    let model: NFKMLXSDTextToImageModel
    init(_ model: NFKMLXSDTextToImageModel) { self.model = model }
}
