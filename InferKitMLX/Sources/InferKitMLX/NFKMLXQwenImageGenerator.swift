//
//  NFKMLXQwenImageGenerator.swift
//  InferKitMLX
//
//  Qwen-Image 2.1 text-to-image from a downloaded release directory, its two stages held as an
//  `NFKMLXResidency` says. The Qwen3-VL text encoder runs once per image and the transformer and
//  autoencoder after it, so a release too large to hold whole runs when the two take turns.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// The weights a release occupies at a load precision, read from its shard headers.
enum NFKMLXStageWeights {
    static func bytes(inDirectory directory: URL, precision: NFKMLXWeightPrecision) throws -> Int {
        try NFKMLXExpertInventory(inDirectory: directory, precision: precision) { _, _ in [] }.totalBytes
    }

    /// The weights a release occupies with its floating tensors held at `dtype`, those `float32` names
    /// held at float32.
    static func bytes(inDirectory directory: URL, holding dtype: DType,
                      float32: (String) -> Bool = { _ in false }) throws -> Int {
        let widths = ["F64": 8, "F32": 4, "F16": 2, "BF16": 2]
        return try NFKMLXReleaseWeights.files(inDirectory: directory).reduce(0) { total, url in
            try NFKMLXSafetensors.entries(inFile: url).reduce(total) { total, item in
                let entry = item.value
                let held = float32(item.key) ? DType.float32.size : dtype.size
                return total + (widths[entry.dtype].map { entry.byteCount / $0 * held } ?? entry.byteCount)
            }
        }
    }
}

/// The pipeline stage of a Qwen-Image release: the transformer, the autoencoder, and the latent
/// statistics that join them.
final class NFKQwenImagePipelineStage {
    let pipeline: NFKMLXQwenImagePipeline
    init(_ pipeline: NFKMLXQwenImagePipeline) { self.pipeline = pipeline }
}

/// Qwen-Image 2.1 text-to-image, assembled from a diffusers release directory.
///
/// @discussion The release layout is `text_encoder/` (Qwen3-VL at the 8B geometry), `processor/` (its
/// tokenizer), `transformer/`, `vae/`, and `scheduler/`. ``image(forPrompt:negativePrompt:width:height:seed:)``
/// encodes the prompt through the release's raw template, denoises over the flow schedule, and decodes
/// to an RGBA image, the four channels the release's autoencoder produces.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXQwenImageGenerator)
public final class NFKMLXQwenImageGenerator: NSObject {

    /// A name for the model the factories produce.
    @objc public static let modelName = "qwen-image-2.1"

    /// The Hugging Face repository the download factories read.
    @objc public static let releaseRepo = "Qwen/Qwen-Image-2.1"

    private let staging: NFKMLXStagedModel
    private let textEncoderStage: NFKMLXStage<NFKMLXLanguageNet>
    private let pipelineStage: NFKMLXStage<NFKQwenImagePipelineStage>
    private let tokenizer: NFKTokenizer

    /// The denoising steps, 40 by the reference's default.
    @objc public var steps: Int = 40
    /// The true classifier-free guidance scale. It applies above 1 and only with a negative prompt,
    /// which is the reference's rule; the release is meant to be sampled without guidance, so the
    /// default is 1.
    @objc public var guidance: Float = 1

    /// Whether the text encoder and the transformer stay loaded together between images. False where
    /// the release is staged: each image then loads the encoder, encodes, releases it, and loads the
    /// transformer and the autoencoder.
    @objc public var holdsStagesResident: Bool { staging.resident }

    /// How many transformer blocks the model leaves in the release, read in their turn on every step; 0
    /// where every block is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedLayerCount = 0

    /// The bytes each transformer pass reads from the release for the streamed blocks; 0 where every
    /// block is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedBytesPerPass = 0

    /// How many Qwen3-VL decoder layers the text encoder leaves in the release, read in their turn on every
    /// prompt; 0 where every layer is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedTextEncoderLayerCount = 0

    /// The bytes each prompt's decoder pass reads from the release for the streamed layers; 0 where every
    /// layer is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedTextEncoderBytesPerPass = 0

    init(resident: Bool, tokenizer: NFKTokenizer,
         loadTextEncoder: @escaping () throws -> NFKMLXLanguageNet,
         loadPipeline: @escaping () throws -> NFKMLXQwenImagePipeline) {
        staging = NFKMLXStagedModel(resident: resident)
        textEncoderStage = NFKMLXStage(loadTextEncoder)
        pipelineStage = NFKMLXStage { NFKQwenImagePipelineStage(try loadPipeline()) }
        self.tokenizer = tokenizer
        super.init()
    }

    /// Loads both stages now, for a resident release: a bad release fails at construction rather than
    /// at the first image.
    func loadResident() throws {
        try staging.use(textEncoderStage) { _ in }
        try staging.use(pipelineStage) { _ in }
    }

    var isHoldingTextEncoder: Bool { staging.exclusively { textEncoderStage.isHeld } }
    var isHoldingPipeline: Bool { staging.exclusively { pipelineStage.isHeld } }

    // MARK: Factories

    /// Assembles the model from a downloaded release directory, holding it as
    /// ``NFKMLXResidency/automatic`` decides.
    @objc(generatorWithDirectoryURL:error:)
    public static func generator(directoryURL: URL) throws -> NFKMLXQwenImageGenerator {
        try generator(directoryURL: directoryURL, residency: .automatic)
    }

    /// Assembles the model from a downloaded release directory, holding it as `residency` says.
    ///
    /// @discussion The text encoder and the transformer load at the bfloat16 the release stores them
    /// in, about 16 GB and 14 GB; the autoencoder loads at float32. A machine that cannot hold the two
    /// together stages under ``NFKMLXResidency/automatic``. Where a stage does not fit on its own,
    /// ``NFKMLXResidency/automatic`` and ``NFKMLXResidency/streamed`` hold its first layers that fit and
    /// read the others from the release on every pass: the transformer's blocks on every step
    /// (``streamedLayerCount``) and the text encoder's decoder layers on every prompt
    /// (``streamedTextEncoderLayerCount``). The release has no routed experts, so
    /// ``NFKMLXResidency/paged`` holds it as ``NFKMLXResidency/staged`` does.
    @objc(generatorWithDirectoryURL:residency:error:)
    public static func generator(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXQwenImageGenerator {
        try generator(directoryURL: directoryURL, residency: residency, budget: NFKMLXResidencyBudget.current())
    }

    /// ``generator(directoryURL:residency:)`` planned against `budget` bytes.
    static func generator(directoryURL: URL, residency: NFKMLXResidency,
                          budget: Int) throws -> NFKMLXQwenImageGenerator {
        let encoderDirectory = directoryURL.appendingPathComponent("text_encoder")
        let transformerDirectory = directoryURL.appendingPathComponent("transformer")
        let vaeDirectory = directoryURL.appendingPathComponent("vae")
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(
            inDirectory: directoryURL.appendingPathComponent("processor")) else {
            throw NFKMLXError.unsupportedConfiguration("the release's processor/ tokenizer could not be read")
        }
        let configuration = try NFKMLXQwenImage.configuration(
            fromHuggingFace: transformerDirectory.appendingPathComponent("config.json"))
        let vaeConfigURL = vaeDirectory.appendingPathComponent("config.json")
        let vaeConfiguration = try NFKMLXQwenImageVAE.configuration(fromHuggingFace: vaeConfigURL)
        let statistics = try NFKMLXQwenImageVAE.latentStatistics(fromHuggingFace: vaeConfigURL)

        let placement = try plan(directoryURL: directoryURL, residency: residency, budget: budget)
        let streamedEncoderLayers = placement.streamedTextEncoderLayers
        let generator = NFKMLXQwenImageGenerator(
            resident: placement.plan.holdsStagesResident, tokenizer: tokenizer,
            loadTextEncoder: {
                guard !streamedEncoderLayers.isEmpty else {
                    return try NFKMLXQwen3VL.decoder(directoryURL: encoderDirectory, precision: .checkpoint,
                                                     residency: .automatic, streams: false)
                }
                let decoder = NFKMLXLanguageNet(try NFKMLXQwen3VL.decoderConfiguration(directoryURL: encoderDirectory))
                try NFKMLXLanguage.loadStreamedWeights(into: decoder, fromDirectory: encoderDirectory, precision: .checkpoint,
                                                       streamed: streamedEncoderLayers,
                                                       moduleKey: textEncoderModuleKey(decoder.configuration))
                return decoder
            },
            loadPipeline: {
                let transformer = NFKMLXQwenImage.makeNet(configuration)
                try NFKMLXQwenImage.loadWeights(into: transformer, fromDirectory: transformerDirectory,
                                                precision: .checkpoint, streamed: placement.streamed)
                let vae = NFKMLXQwenImageVAE.makeNet(vaeConfiguration)
                try NFKMLXQwenImageVAE.loadWeights(into: vae, fromDirectory: vaeDirectory)
                return NFKMLXQwenImagePipeline(transformer: transformer, vae: vae, latentMean: statistics.mean,
                                               latentStandardDeviation: statistics.standardDeviation)
            })
        generator.streamedLayerCount = placement.streamed.count
        generator.streamedBytesPerPass = placement.streamedBytesPerPass
        generator.streamedTextEncoderLayerCount = streamedEncoderLayers.count
        generator.streamedTextEncoderBytesPerPass = placement.streamedTextEncoderBytesPerPass
        if placement.plan.holdsStagesResident {
            try generator.loadResident()
        }
        return generator
    }

    /// The decoder's module key for a text-encoder release tensor: `model.language_model.*` → `model.*`,
    /// and `lm_head.weight` where `configuration` does not tie it. Nil for the vision tower's tensors.
    static func textEncoderModuleKey(_ configuration: NFKMLXLanguageConfiguration) -> (String) -> String? {
        let prefix = "model.language_model."
        let untied = !configuration.tiesWordEmbeddings
        return { key in
            if key.hasPrefix(prefix) {
                return "model." + key.dropFirst(prefix.count)
            }
            return key == "lm_head.weight" && untied ? key : nil
        }
    }

    /// How a Qwen-Image release's two stages are held under `residency` against `budget`, and the layers of
    /// each stage a load leaves in the release.
    ///
    /// @discussion The first stage is the text-encoder directory as stored, its decoder layers its repeated
    /// layers. The second is the transformer as stored and the autoencoder at float32, the transformer's
    /// blocks its repeated layers. A plan that streams stages them, so the two load in turn, and each stage's
    /// stream holds the layers the budget leaves room for beside that stage alone. The encoder stage counts
    /// the vision tower and the output projection the prompt encoding never reads, as the catalog weighs it.
    static func plan(directoryURL: URL, residency: NFKMLXResidency, budget: Int) throws -> NFKMLXQwenImagePlacement {
        let stages = try stageFootprints(directoryURL: directoryURL)
        return try placement(encoder: stages.encoder, pipeline: stages.pipeline, residency: residency, budget: budget)
    }

    /// The two stages ``plan(directoryURL:residency:budget:)`` weighs: the text-encoder directory as stored,
    /// its decoder layers its repeated layers, and the transformer as stored with the autoencoder at
    /// float32, the transformer's blocks its repeated layers.
    static func stageFootprints(directoryURL: URL) throws
        -> (encoder: NFKMLXStageFootprint, pipeline: NFKMLXStageFootprint) {
        let encoderDirectory = directoryURL.appendingPathComponent("text_encoder")
        let transformerDirectory = directoryURL.appendingPathComponent("transformer")
        let moduleKey = textEncoderModuleKey(try NFKMLXQwen3VL.decoderConfiguration(directoryURL: encoderDirectory))
        let encoder = try NFKMLXLayerStream.footprint(
            directory: encoderDirectory, precision: .checkpoint, includes: { moduleKey($0) != nil },
            layerOf: { moduleKey($0).flatMap(NFKMLXLanguage.streamedLayer(ofModuleKey:))?.layer })
        let transformer = try NFKMLXQwenImage.footprint(directory: transformerDirectory, precision: .checkpoint)
        return (NFKMLXStageFootprint(bytes: try NFKMLXStageWeights.bytes(inDirectory: encoderDirectory, precision: .checkpoint),
                                     layerBytes: encoder.layerBytes),
                NFKMLXStageFootprint(bytes: try NFKMLXStageWeights.bytes(inDirectory: transformerDirectory, precision: .checkpoint)
                                         + NFKMLXStageWeights.bytes(inDirectory: directoryURL.appendingPathComponent("vae"),
                                                                    precision: .float32),
                                     layerBytes: transformer.layerBytes))
    }

    /// The placement of an encoder stage and a pipeline stage under `residency` against `budget`.
    static func placement(encoder: NFKMLXStageFootprint, pipeline: NFKMLXStageFootprint, residency: NFKMLXResidency,
                          budget: Int) throws -> NFKMLXQwenImagePlacement {
        let stages = [encoder, pipeline]
        let plan = try NFKMLXResidencyBudget.plan(stages, residency: residency, budget: budget)
        try NFKMLXResidencyBudget.verifyEachStageLoads(stages, plan: plan, budget: budget,
                                                       names: ["the text encoder", "the transformer"])
        let streamedEncoder = plan.streams(0)
            ? Set(plan.heldLayers(0, of: encoder).upperBound ..< encoder.layerBytes.count) : []
        let streamed = plan.streams(1)
            ? Set(plan.heldLayers(1, of: pipeline).upperBound ..< pipeline.layerBytes.count) : []
        return NFKMLXQwenImagePlacement(
            plan: plan, streamed: streamed,
            streamedBytesPerPass: streamed.reduce(0) { $0 + pipeline.layerBytes[$1] },
            streamedTextEncoderLayers: streamedEncoder,
            streamedTextEncoderBytesPerPass: streamedEncoder.reduce(0) { $0 + encoder.layerBytes[$1] })
    }

    /// The component folders a download fetches.
    static let releaseComponents = [
        NFKMLXReleaseComponent(required: ["model_index.json", "scheduler/scheduler_config.json"]),
        NFKMLXReleaseComponent(required: ["text_encoder/config.json"],
                               weights: ["text_encoder/model.safetensors",
                                         "text_encoder/model.safetensors.index.json"]),
        NFKMLXReleaseComponent(required: ["processor/tokenizer.json", "processor/tokenizer_config.json"],
                               optional: ["processor/vocab.json", "processor/merges.txt",
                                          "processor/added_tokens.json", "processor/special_tokens_map.json"]),
        NFKMLXReleaseComponent(required: ["transformer/config.json"],
                               weights: ["transformer/diffusion_pytorch_model.safetensors",
                                         "transformer/diffusion_pytorch_model.safetensors.index.json"]),
        NFKMLXReleaseComponent(required: ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"]),
    ]

    /// Downloads the release (``releaseRepo`` when `repo` is nil) and assembles the model, holding it
    /// as `residency` says.
    ///
    /// @discussion The download is about 31 GB. A file already in the cache is not fetched again. The
    /// call blocks on the network, so run it off the main and render threads. The weights are under the
    /// Qwen Research License, which is non-commercial.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                                 residency: NFKMLXResidency) throws -> NFKMLXQwenImageGenerator {
        try NFKMLXBuildHolds.keeping {
            let directory = try NFKMLXReleaseDownload.directory(repo: repo ?? releaseRepo, revision: revision,
                                                                cacheDirectoryURL: cacheDirectoryURL,
                                                                components: releaseComponents)
            return try generator(directoryURL: directory, residency: residency)
        }
    }

    /// The asynchronous form of ``generator(repo:revision:cacheDirectoryURL:residency:)``. The handler
    /// runs on a background queue.
    @objc(generatorWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func generator(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                                 residency: NFKMLXResidency,
                                 completionHandler: @escaping (NFKMLXQwenImageGenerator?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try generator(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                          residency: residency)
        }
    }

    // MARK: Generation

    /// The prompt features the transformer reads, `[tokens, 4096]`. A staged release loads the text
    /// encoder for the call and releases it after.
    public func encode(prompt: String) throws -> MLXArray {
        try staging.with(textEncoderStage) { decoder in
            let embeddings = NFKMLXQwenImagePipeline.promptEmbeddings(prompt, decoder: decoder, tokenizer: tokenizer)
            try decoder.verifyStream()
            return embeddings
        }
    }

    /// Generates an image for `prompt`, `[height, width, 4]` RGBA in `[0, 1]`.
    ///
    /// @discussion `width` and `height` round down to multiples of 32, as the reference rounds them. A
    /// negative prompt guides only where ``guidance`` is above 1. Both prompts encode from one load of
    /// the text encoder.
    public func image(forPrompt prompt: String, negativePrompt: String? = nil, width: Int = 1024,
                      height: Int = 1024, seed: UInt64 = 0) throws -> MLXArray {
        try NFKMLXRunLimits.verify(steps: steps)
        let (width, height) = (width / 32 * 32, height / 32 * 32)
        guard width > 0, height > 0 else {
            throw NFKMLXError.unsupportedConfiguration("an image is at least 32 pixels on a side")
        }
        let guides = guidance > 1 && negativePrompt != nil
        return try staging.exclusively {
            let prompts = guides ? [prompt, negativePrompt ?? ""] : [prompt]
            let embeddings = try staging.with(textEncoderStage) { decoder -> [MLXArray] in
                let embeddings = prompts.map {
                    NFKMLXQwenImagePipeline.promptEmbeddings($0, decoder: decoder, tokenizer: tokenizer)
                }
                try decoder.verifyStream()
                return embeddings
            }
            return try staging.with(pipelineStage) { stage in
                let image = try stage.pipeline.generate(
                    promptEmbeddings: embeddings[0], negativeEmbeddings: guides ? embeddings[1] : nil,
                    height: height, width: width, steps: steps, guidance: guidance, seed: seed)
                try stage.pipeline.verifyStream()
                return clip(image / 2 + 0.5, min: 0, max: 1)
            }
        }
    }

    /// Generates an image for `prompt` and returns it as an RGBA `CGImage`.
    @objc(imageForPrompt:negativePrompt:width:height:seed:error:)
    public func cgImage(forPrompt prompt: String, negativePrompt: String?, width: Int, height: Int,
                        seed: UInt64) throws -> CGImage {
        let array = try image(forPrompt: prompt, negativePrompt: negativePrompt, width: width, height: height,
                              seed: seed)
        return try NFKMLXImageBridge.cgImage(from: array, options: NFKMLXImageOptions())
    }
}

/// How a Qwen-Image release is held: the residency plan of its two stages, and the layers of each that a
/// load leaves in the release.
struct NFKMLXQwenImagePlacement {
    let plan: NFKMLXResidencyPlan
    /// The transformer blocks the pipeline stage leaves in the release.
    let streamed: Set<Int>
    /// The bytes each transformer pass reads for ``streamed``.
    let streamedBytesPerPass: Int
    /// The decoder layers the text-encoder stage leaves in the release.
    let streamedTextEncoderLayers: Set<Int>
    /// The bytes each decoder pass reads for ``streamedTextEncoderLayers``.
    let streamedTextEncoderBytesPerPass: Int
}
