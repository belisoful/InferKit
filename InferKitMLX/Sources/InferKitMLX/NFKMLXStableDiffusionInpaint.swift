//
//  NFKMLXStableDiffusionInpaint.swift
//  InferKitMLX
//
//  Stable Diffusion inpainting on `NFKMLXDiffusionBackend`.
//
//  The networks are the real ones (`NFKMLXSDUNet` / `NFKMLXSDAutoencoder`, both at reference parity);
//  this file is the wiring that turns a plate and a mask into the nine-channel input the released
//  inpainting UNet takes, and the decoded result back into an image.
//

import Foundation
import InferKit
import MLX
import MLXNN

/// The geometry and schedule of an inpainting pipeline.
public struct NFKMLXSDInpaintConfiguration: Sendable {
    public var unet: NFKMLXSDUNetConfiguration = .inpainting
    public var vae: NFKMLXSDVAEConfiguration = .stableDiffusion
    public var steps: Int = 20
    /// The classifier-free guidance weight of a run with a prompt, the reference pipeline's default. A run without
    /// one conditions on the empty prompt alone and takes no guidance. Introduced in InferKit 0.4.0.
    public var guidanceScale: Float = 7.5

    public var latentChannels: Int { vae.latentChannels }
    public var scaleFactor: Float { vae.scaleFactor }

    public init() {}

    /// The released SD 1.5 inpainting geometry, which the defaults spell out.
    public static let stableDiffusion15 = NFKMLXSDInpaintConfiguration()
}

/// Stable Diffusion inpainting, wired onto `NFKMLXDiffusionBackend`, and its registration.
@objc(NFKMLXStableDiffusionInpaint)
public final class NFKMLXStableDiffusionInpaint: NSObject {

    @objc public static let modelName = "sd-inpaint"

    static func makeModel(_ configuration: NFKMLXSDInpaintConfiguration = .stableDiffusion15)
        -> NFKMLXSDInpaintModel {
        NFKMLXSDInpaintModel(configuration)
    }

    /// Builds an SD-inpaint backend from a single checkpoint holding both networks — the layout
    /// `NFKMLXWeights.save` writes. A nil `weightsURL` builds random weights (`isReady` is
    /// true). Plate under `NFKInputImage`, mask under `NFKInputMask`.
    /// Run inference off the render thread.
    @objc(backendWithWeightsURL:error:)
    public static func backend(weightsURL: URL?) throws -> any NFKInferenceBackend {
        let model = makeModel()
        if let weightsURL {
            try model.pipeline.loadWeights(from: weightsURL)
        }
        return model.makeBackend()
    }

    /// Builds from the released diffusers layout: one checkpoint per network, plus the text embedding
    /// the trained UNet cross-attends to.
    ///
    /// - Parameters:
    ///   - unetWeightsURL: the release's `unet/` checkpoint, converted to safetensors.
    ///   - vaeWeightsURL: the release's `vae/` checkpoint, converted to safetensors.
    ///   - textContextURL: a safetensors holding a `[tokens, 768]` embedding under `context`. The
    ///     released model is trained with text conditioning, so an empty-prompt embedding — not
    ///     nothing — is what an unprompted run supplies.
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

    /// Builds from a downloaded release directory: `unet/` and `vae/`, each `diffusion_pytorch_model.safetensors`
    /// or the `.fp16.safetensors` the release publishes, and `text_encoder/` with `tokenizer/`.
    ///
    /// @discussion The networks load at float32. `NFKInputPrompt` states what fills the region and
    /// `NFKInputNegativePrompt` what it avoids, under classifier-free guidance
    /// (`NFKParameterGuidanceScale`, 7.5 by default). A request with neither conditions on the empty prompt, as
    /// diffusers' `StableDiffusionInpaintPipeline` encodes `""`, and runs one pass a step.
    /// Run inference off the render thread. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, adapters: [])
    }

    /// Builds from a release directory with LoRA adapters held beside its weights.
    ///
    /// @discussion The adapters are the ones ``NFKMLXTextToImage/backend(model:directoryURL:adapterURLs:strengths:)``
    /// takes: diffusers' or kohya's layouts, over the UNet and the text encoder. They stay unmerged and stack in
    /// order, and a request sets each one's strength through `NFKParameterAdapterStrengths`. An adapter trained on
    /// Stable Diffusion 1.5 fits the inpainting release too, whose attention layers have the same shapes.
    ///
    /// - Parameters:
    ///   - directoryURL: the downloaded release.
    ///   - adapterURLs: the adapters' safetensors files.
    ///   - strengths: one strength per adapter; 1 runs an adapter as trained.
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the counts disagree, and
    ///   `NFKMLXError.loRANotApplicable` when an adapter does not fit the release.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:adapterURLs:strengths:error:)
    public static func backend(directoryURL: URL, adapterURLs: [URL], strengths: [NSNumber]) throws -> any NFKInferenceBackend {
        guard adapterURLs.count == strengths.count else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(adapterURLs.count) adapters take \(adapterURLs.count) strengths, not \(strengths.count)")
        }
        return try backend(directoryURL: directoryURL, adapters: zip(adapterURLs, strengths).map { ($0, $1.floatValue) })
    }

    static func backend(directoryURL: URL, adapters: [(url: URL, strength: Float)]) throws -> any NFKInferenceBackend {
        let files = try NFKMLXSDReleaseFiles(directoryURL: directoryURL)
        let model = makeModel()
        try model.pipeline.loadWeights(unetURL: files.unet, vaeURL: files.vae, precision: .float32)
        let encoder = try NFKMLXSDTextEncoder.net(configuration: .stableDiffusion15, weightsURL: files.textEncoder)
        encoder.train(false)
        model.prompts = try NFKMLXSDInpaintModel.PromptEncoder(
            net: encoder, tokenizer: NFKMLXSDPromptTokenizer(directoryURL: files.tokenizer))
        try model.attachAdapters(adapters)
        return model.makeBackend()
    }

    /// Downloads the checkpoint from Hugging Face, then builds — no registry required.
    /// Blocking on the network; run off the render thread.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, weightsPath: String, revision: String?,
                               cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath,
                                                    revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(weightsURL: url)
        }
    }

    /// The asynchronous form of the download factory: downloads on a background queue, then builds and
    /// delivers the backend (or an error) to `completionHandler`.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try backend(weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    /// Registers SD inpainting (`sd-inpaint`) with `NFKMLXModelRegistry`: a release directory builds through
    /// ``backend(directoryURL:)``, and a single checkpoint through ``backend(weightsURL:)``. A directory takes the
    /// `NFKModelLoadOptionAdapters` load option.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName, consumes: [NFKModelLoadOptionAdapters]) { weightsURL, options in
            var isDirectory: ObjCBool = false
            if let weightsURL, FileManager.default.fileExists(atPath: weightsURL.path, isDirectory: &isDirectory),
               isDirectory.boolValue {
                return try backend(directoryURL: weightsURL, adapters: options.adapters())
            }
            guard try options.adapters().isEmpty else {
                throw NFKMLXError.unsupportedConfiguration("\(modelName) holds adapters beside a release directory, not a "
                                                          + "single checkpoint")
            }
            return try backend(weightsURL: weightsURL)
        }
    }
}

/// Owns the pipeline and builds the diffusion backend around it.
final class NFKMLXSDInpaintModel {
    /// The release's text tower, for a request's prompts.
    struct PromptEncoder {
        let net: NFKMLXSDTextEncoderNet
        let tokenizer: NFKMLXSDPromptTokenizer?

        /// `[1, tokens, width]`.
        func states(of prompt: String) -> MLXArray {
            let length = net.configuration.contextLength
            return net.encode(tokenizer?.tokens(for: prompt, contextLength: length)
                              ?? Array(repeating: 0, count: length)).hidden
        }
    }

    let pipeline: NFKMLXSDPipeline
    let configuration: NFKMLXSDInpaintConfiguration
    /// Nil for a model built without the release's text files, which conditions on the pipeline's context.
    var prompts: PromptEncoder?
    /// The strengths the held adapters were loaded at, in load order.
    private(set) var adapterStrengths: [Float] = []

    /// Holds `adapters` unmerged beside the UNet and the text tower, in order.
    func attachAdapters(_ adapters: [(url: URL, strength: Float)]) throws {
        guard !adapters.isEmpty else { return }
        try NFKMLXSDLoRA.attach(adapters, startingAt: adapterStrengths.count, unet: pipeline.unet,
                                textEncoder: prompts?.net, secondaryTextEncoder: nil)
        adapterStrengths += adapters.map(\.strength)
    }

    init(_ configuration: NFKMLXSDInpaintConfiguration) {
        self.configuration = configuration
        self.pipeline = NFKMLXSDPipeline(unet: configuration.unet, vae: configuration.vae)
        self.pipeline.train(false)
    }

    /// VAE-encode into the conditioning, UNet as the denoiser, VAE-decode as the output. The backend
    /// runs the DDIM loop and the per-step inpaint compositing.
    func makeBackend() -> NFKMLXDiffusionBackend {
        let holder = NFKMLXSDInpaintHolder(self)
        var backendConfiguration = NFKDiffusionConfiguration(steps: configuration.steps,
                                                             guidanceScale: configuration.guidanceScale)
        backendConfiguration.latentChannels = configuration.latentChannels

        return NFKMLXDiffusionBackend(
            identifier: NFKMLXStableDiffusionInpaint.modelName,
            configuration: backendConfiguration,
            scheduler: NFKDDIMScheduler(predictionType: .epsilon),
            encodedInputKeys: prompts == nil ? [] : [NFKInputPrompt, NFKInputNegativePrompt],
            encodedParameterKeys: adapterStrengths.isEmpty ? [] : [NFKParameterAdapterStrengths],
            encode: { request, image, mask in
                try holder.model.encode(request: request, image: image, mask: mask)
            },
            denoise: { latent, timestep, context, guidance in
                holder.model.denoise(latent, timestep, context, guidance)
            },
            decode: { latent in holder.model.decode(latent) })
    }

    private var scale: Float { configuration.scaleFactor }

    /// The picture and mask's conditioning with the request's prompts and adapter strengths beside it.
    func encode(request: NFKInferenceRequest, image: MLXArray?, mask: MLXArray?) throws -> NFKDiffusionContext {
        let strengths = try NFKMLXAdapterRun.strengths(for: request, loaded: adapterStrengths)
        var context = try encode(image: image, mask: mask)
        if let strengths {
            context.conditioning[NFKMLXSDTextToImageModel.adapterStrengthsKey] = MLXArray(strengths)
        }
        guard let prompts else { return context }
        let (prompt, negative) = (request.prompt ?? "", request.negativePrompt ?? "")
        NFKMLXAdapterRun.$strengths.withValue(strengths) {
            context.conditioning["context"] = prompts.states(of: prompt)
            // Guidance between two equal prompts is the prediction itself, so equal ones run one pass.
            if prompt != negative {
                context.conditioning["uncontext"] = prompts.states(of: negative)
            }
            eval(Array(context.conditioning.values))
        }
        return context
    }

    // The diffusion backend works with unbatched `[h, w, c]` latents, so the context tensors are 3-D;
    // the networks run batched, and the batch dimension is added and dropped at those calls.
    func encode(image: MLXArray?, mask: MLXArray?) throws -> NFKDiffusionContext {
        guard let image, let mask else { throw NFKMLXError.unsupportedInput }
        let (height, width) = (image.shape[0], image.shape[1])
        // The autoencoder is trained on `-1...1`, where the image bridge delivers `0...1`.
        let batched = image.reshaped([1, height, width, image.shape[2]]) * 2 - 1
        let batchedMask = Self.plateMask(mask, height: height, width: width)

        let source = pipeline.sampledLatent(of: batched, scale: scale, stream: 1)
        let latentHeight = source.shape[1], latentWidth = source.shape[2]
        let channels = source.shape[3]
        // The masked-image latent is the plate with the hole blanked, encoded — not the plate's latent
        // with the hole blanked, which is a different tensor because the encoder is not local.
        let masked = pipeline.sampledLatent(of: batched * (1 - batchedMask), scale: scale, stream: 2)
            .reshaped([latentHeight, latentWidth, channels])
        let maskLatent = NFKMLXResample.resizeNearest(batchedMask, height: latentHeight,
                                                      width: latentWidth)
            .reshaped([latentHeight, latentWidth, 1])

        return NFKDiffusionContext(
            conditioning: ["masked": masked, "maskLatent": maskLatent],
            width: latentWidth, height: latentHeight,
            sourceLatent: source.reshaped([latentHeight, latentWidth, channels]), mask: maskLatent)
    }

    /// The mask the reference's mask processor hands its pipeline, `[1, height, width, 1]`: a mask
    /// `[h, w, 1]` of another size is resized to the plate, and every value becomes 0 below 0.5 and 1
    /// from 0.5 up.
    static func plateMask(_ mask: MLXArray, height: Int, width: Int) -> MLXArray {
        let batched = mask.reshaped([1, mask.dim(0), mask.dim(1), 1])
        let fits = mask.dim(0) == height && mask.dim(1) == width
        let fitted = fits ? batched : NFKMLXResample.resizeBilinear(batched, height: height, width: width)
        return (fitted .>= 0.5).asType(mask.dtype)
    }

    /// One step's prediction. Above a guidance of 1, a prompt that differs from the negative one runs with it as
    /// one batch of two, the negative first, as the reference batches them.
    func denoise(_ latent: MLXArray, _ timestep: NFKDiffusionTimestep,
                 _ context: NFKDiffusionContext, _ guidanceScale: Float = 1) -> MLXArray {
        guard let masked = context.conditioning["masked"],
              let maskLatent = context.conditioning["maskLatent"] else {
            return latent
        }
        let channels = latent.shape[latent.ndim - 1]
        let batched = latent.reshaped([1, context.height, context.width, channels])
        let batchedMasked = masked.reshaped([1, context.height, context.width, masked.shape[2]])
        let batchedMask = maskLatent.reshaped([1, context.height, context.width, 1])
        // The released UNet takes the noisy latent, then the mask, then the masked-image latent.
        let input = concatenated([batched, batchedMask, batchedMasked], axis: 3)
        let step = MLXArray([Int32(timestep.train)])
        let conditional = context.conditioning["context"]
            ?? pipeline.batchedContext(dimensions: configuration.unet.crossAttentionDimensions)
        let strengths = context.conditioning[NFKMLXSDTextToImageModel.adapterStrengthsKey]?.asArray(Float.self)
        return NFKMLXAdapterRun.$strengths.withValue(strengths) {
            guard guidanceScale > 1, let unconditional = context.conditioning["uncontext"] else {
                return pipeline.unet(input, timestep: step, context: conditional).reshaped(latent.shape)
            }
            let pair = pipeline.unet(concatenated([input, input], axis: 0), timestep: step,
                                     context: concatenated([unconditional, conditional], axis: 0))
            return NFKReferenceRounding.guided(pair[0], pair[1], scale: guidanceScale).reshaped(latent.shape)
        }
    }

    func decode(_ latent: MLXArray) -> MLXArray {
        let batched = latent.reshaped([1, latent.shape[0], latent.shape[1], latent.shape[2]])
        let image = pipeline.image(from: batched, scale: scale)
        // Back to the `0...1` the image bridge expects.
        let clamped = clip((image + 1) / 2, min: 0, max: 1)
        return clamped.reshaped([clamped.shape[1], clamped.shape[2], clamped.shape[3]])
    }
}

private final class NFKMLXSDInpaintHolder: @unchecked Sendable {
    let model: NFKMLXSDInpaintModel
    init(_ model: NFKMLXSDInpaintModel) { self.model = model }
}
