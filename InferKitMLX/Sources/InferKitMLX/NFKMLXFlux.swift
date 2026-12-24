//
//  NFKMLXFlux.swift
//  InferKitMLX
//
//  The end-to-end FLUX.1 text-to-image path: a prompt string in, an image out. The denoising transformer
//  (`NFKMLXFluxTransformerNet`), the flow-match sampler, and the autoencoder (`NFKMLXSDAutoencoder` in its
//  `.flux` preset) are the pieces `NFKMLXFluxPipeline` already chains from pre-computed embeddings; this
//  facade adds the text front end — CLIP-L for the pooled projection and T5-XXL for the sequence
//  (`NFKMLXFluxTextEncoder`) — and the release-directory assembly, so a consumer goes from a diffusers
//  FLUX release and a prompt to a picture without wiring the two text encoders by hand.
//

import Foundation
import CoreGraphics
import InferKit
import MLX
import MLXNN

/// FLUX.1's text front end: CLIP-L for the pooled projection and T5-XXL for the conditioning sequence.
/// Split from the pipeline so it can be loaded and measured without the 24 GB transformer.
public final class NFKMLXFluxTextEncoder {
    private let clip: NFKMLXSDTextEncoderNet
    private let clipTokenizer: NFKMLXSDPromptTokenizer
    private let t5: NFKMLXT5Encoder
    private let t5Segmenter: NFKMLXSentencePieceSegmenter
    let t5Context: Int
    private let t5EndToken: Int
    private let t5PadToken: Int

    init(clip: NFKMLXSDTextEncoderNet, clipTokenizer: NFKMLXSDPromptTokenizer, t5: NFKMLXT5Encoder,
         t5Segmenter: NFKMLXSentencePieceSegmenter, t5Context: Int = 256, t5EndToken: Int = 1,
         t5PadToken: Int = 0) {
        self.clip = clip
        self.clipTokenizer = clipTokenizer
        self.t5 = t5
        self.t5Segmenter = t5Segmenter
        self.t5Context = t5Context
        self.t5EndToken = t5EndToken
        self.t5PadToken = t5PadToken
    }

    /// The T5 sequence length diffusers' `FluxPipeline` runs a release at: 512 for a transformer that
    /// embeds guidance ([dev]), 256 for one that does not ([schnell]).
    static func t5Context(for transformer: NFKMLXFluxConfiguration) -> Int {
        transformer.guidanceEmbeds ? 512 : 256
    }

    /// Loads CLIP-L (`text_encoder/` + `tokenizer/`) and T5-XXL (`text_encoder_2/` + `tokenizer_2/`) from a
    /// diffusers FLUX release directory. schnell caps the T5 sequence at 256; [dev] at 512.
    public static func textEncoder(directoryURL: URL, t5Context: Int = 256) throws -> NFKMLXFluxTextEncoder {
        try textEncoder(directoryURL: directoryURL, t5Context: t5Context, t5Type: .float32, streamedT5Blocks: [])
    }

    /// ``textEncoder(directoryURL:t5Context:)`` with T5-XXL's weights at `t5Type`, its `streamedT5Blocks`
    /// left in the release and read in their turn on every encoding.
    static func textEncoder(directoryURL: URL, t5Context: Int, t5Type: DType,
                            streamedT5Blocks: Set<Int>) throws -> NFKMLXFluxTextEncoder {
        let clip = try NFKMLXSDTextEncoder.net(
            configuration: .stableDiffusion15,
            weightsURL: directoryURL.appendingPathComponent("text_encoder/model.safetensors"),
            precision: .checkpoint)
        let clipTokenizer = try NFKMLXSDPromptTokenizer(
            directoryURL: directoryURL.appendingPathComponent("tokenizer"))
        let t5Net = NFKMLXT5Encoder.makeNet(.xxl)
        try NFKMLXT5Encoder.loadWeights(into: t5Net, from: directoryURL.appendingPathComponent("text_encoder_2"),
                                        precision: .float32, dtype: t5Type == .float32 ? nil : t5Type,
                                        streamed: streamedT5Blocks)
        let t5 = NFKMLXT5Encoder(net: t5Net)
        let t5Model = try NFKMLXSentencePieceModel(
            contentsOf: directoryURL.appendingPathComponent("tokenizer_2/spiece.model"))
        return NFKMLXFluxTextEncoder(clip: clip, clipTokenizer: clipTokenizer, t5: t5,
                                     t5Segmenter: NFKMLXSentencePieceSegmenter(model: t5Model),
                                     t5Context: t5Context)
    }

    /// Encodes a prompt into the two conditioning tensors FLUX reads: the T5-XXL sequence
    /// `[t5Context, 4096]` and the CLIP-L pooled projection `[768]`.
    ///
    /// @discussion CLIP truncates to 77 tokens and the pooled embedding is the end-of-text token's hidden
    /// state after the final normalization, with no projection (FLUX uses `CLIPTextModel`, not the
    /// projection variant); a causal model, so padding past the end-of-text token does not change it. T5
    /// pads to `t5Context` with the pad token and encodes the whole padded sequence, matching diffusers,
    /// which passes no attention mask.
    public func encode(prompt: String) -> (promptEmbeds: MLXArray, pooled: MLXArray) {
        let clipIds = clipTokenizer.tokens(for: prompt, contextLength: 77)  // start + prompt + end + padding
        let clipEnd = clipIds.firstIndex(of: clipTokenizer.endTokenId) ?? (clipIds.count - 1)
        let clipHidden = clip.encode(clipIds).hidden                       // [1, 77, 768], lnFinal applied
        let pooled = clipHidden[0, clipEnd]                                // the end-of-text token's hidden state

        var t5Ids = t5Segmenter.encode(prompt, dummyPrefix: true) + [t5EndToken]
        if t5Ids.count > t5Context {
            t5Ids = Array(t5Ids.prefix(t5Context - 1)) + [t5EndToken]
        }
        while t5Ids.count < t5Context { t5Ids.append(t5PadToken) }
        let t5Tokens = MLXArray(t5Ids.map(Int32.init)).reshaped([1, t5Context])
        let embeds = t5.encode(t5Tokens)[0]                                // [t5Context, 4096]
        return (embeds, pooled)
    }

    /// The reader of the T5-XXL blocks the encoder leaves in the release; nil where every block is held.
    var t5LayerStream: NFKMLXLayerStream? { t5.layerStream }

    /// Throws the first failed read of a T5-XXL block the encoder streams, and clears it so the next
    /// encoding reads every block again. An encoding after a failed read skips every T5 block, so a caller
    /// holding a streamed encoder checks after each prompt. Nothing is thrown where every block is held.
    /// Introduced in InferKit 0.4.0.
    public func verifyStream() throws {
        try t5.verifyStream()
    }
}

/// Building and running FLUX.1 text-to-image from a downloaded diffusers release directory.
///
/// The release layout is the diffusers one: `transformer/`, `vae/`, `text_encoder/` (CLIP-L),
/// `text_encoder_2/` (T5-XXL), `tokenizer/` (CLIP byte-level BPE), and `tokenizer_2/` (the T5
/// SentencePiece model). FLUX.1 [schnell] is the four-step distilled variant with no guidance embedding;
/// FLUX.1 [dev] is guidance-distilled and read the same way. A release whose transformer embeds guidance
/// is [dev]: it runs the dynamic-shift schedule over 28 steps, the reference pipeline's default, with a
/// 512-token T5 sequence. A release whose transformer does not is [schnell]: the static-shift schedule
/// over 4 steps, with 256 tokens.
@objc(NFKMLXFlux)
public final class NFKMLXFlux: NSObject {

    /// A name for the model the factory produces.
    @objc public static let modelName = "flux.1-schnell"

    private let staging: NFKMLXStagedModel
    private let textEncoderStage: NFKMLXStage<NFKMLXFluxTextEncoder>
    private let pipelineStage: NFKMLXStage<NFKMLXFluxPipeline>

    /// The default number of denoising steps: 4 for [schnell], which is distilled to four, and 28 for
    /// [dev]. A factory sets it from the release.
    @objc public var steps: Int = 4

    /// The reference pipeline's default step count for a release: 28 where the transformer embeds
    /// guidance ([dev]), 4 where it does not ([schnell]).
    static func releaseSteps(embedsGuidance: Bool) -> Int { embedsGuidance ? 28 : 4 }

    /// The release's own schedule: the dynamic shift where the transformer embeds guidance ([dev]),
    /// the static shift where it does not ([schnell]).
    static func releaseSchedule(embedsGuidance: Bool) -> NFKMLXFlowMatchConfiguration {
        embedsGuidance ? .flux : .fluxSchnell
    }

    /// The latent grid a pixel size runs at. Each side is floored to a multiple of 16, as the reference
    /// pipeline floors it: the autoencoder downsamples by 8 and the transformer packs 2×2.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a side under 16 pixels.
    static func latentSize(width: Int, height: Int) throws -> (height: Int, width: Int) {
        guard width >= 16, height >= 16 else {
            throw NFKMLXError.unsupportedConfiguration("an image's sides are at least 16 pixels, not \(width) × \(height)")
        }
        return (2 * (height / 16), 2 * (width / 16))
    }
    /// The guidance scale a guidance-distilled release ([dev]) reads; schnell ignores it.
    @objc public var guidance: Float = 3.5

    /// The strengths the adapters held beside the transformer were loaded at, in load order; empty for a
    /// release that holds none.
    var adapterStrengths: [Float] = []

    /// How many transformer blocks the model leaves in the release, read in their turn on every step; 0
    /// where every block is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedLayerCount = 0

    /// The bytes each transformer pass reads from the release for the streamed blocks; 0 where every
    /// block is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedBytesPerPass = 0

    /// How many T5-XXL blocks the text encoders leave in the release, read in their turn on every
    /// prompt; 0 where every block is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedTextEncoderLayerCount = 0

    /// The bytes each prompt's T5-XXL pass reads from the release for the streamed blocks; 0 where every
    /// block is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedTextEncoderBytesPerPass = 0

    /// Whether T5-XXL runs at float32, the default, rather than at bfloat16. Introduced in InferKit 0.4.0.
    @objc public internal(set) var encodesInFloat32 = true

    /// Whether the text encoders and the transformer stay loaded together between images. False where
    /// the release is staged: each image then loads CLIP-L and T5-XXL, encodes, releases them, and
    /// loads the transformer and the autoencoder. Introduced in InferKit 0.4.0.
    @objc public var holdsStagesResident: Bool { staging.resident }

    init(resident: Bool, loadTextEncoder: @escaping () throws -> NFKMLXFluxTextEncoder,
         loadPipeline: @escaping () throws -> NFKMLXFluxPipeline) {
        staging = NFKMLXStagedModel(resident: resident)
        textEncoderStage = NFKMLXStage(loadTextEncoder)
        pipelineStage = NFKMLXStage(loadPipeline)
        super.init()
    }

    /// A facade over components already loaded, held resident.
    convenience init(pipeline: NFKMLXFluxPipeline, textEncoder: NFKMLXFluxTextEncoder) {
        self.init(resident: true, loadTextEncoder: { textEncoder }, loadPipeline: { pipeline })
    }

    /// Loads both stages now, for a resident release: a bad release fails at construction rather than
    /// at the first image.
    func loadResident() throws {
        try staging.use(textEncoderStage) { _ in }
        try staging.use(pipelineStage) { _ in }
    }

    var isHoldingTextEncoder: Bool { staging.exclusively { textEncoderStage.isHeld } }
    var isHoldingPipeline: Bool { staging.exclusively { pipelineStage.isHeld } }

    /// Assembles the whole model from a downloaded diffusers FLUX release directory with the release's
    /// own schedule and step count ([schnell]: static shift, 4 steps; [dev]: dynamic shift, 28 steps),
    /// holding it as ``NFKMLXResidency/automatic`` decides.
    @objc(fluxWithDirectoryURL:error:)
    public static func flux(directoryURL: URL) throws -> NFKMLXFlux {
        try flux(directoryURL: directoryURL, schedule: nil, residency: .automatic, adapters: [])
    }

    /// ``flux(directoryURL:)`` holding the release as `residency` says. Introduced in InferKit 0.4.0.
    @objc(fluxWithDirectoryURL:residency:error:)
    public static func flux(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXFlux {
        try flux(directoryURL: directoryURL, schedule: nil, residency: residency, adapters: [])
    }

    /// ``flux(directoryURL:residency:)`` with T5-XXL at bfloat16 where `bfloat16TextEncoder` is set, and at
    /// float32 where it is not. Introduced in InferKit 0.4.0.
    @objc(fluxWithDirectoryURL:residency:bfloat16TextEncoder:error:)
    public static func flux(directoryURL: URL, residency: NFKMLXResidency, bfloat16TextEncoder: Bool) throws -> NFKMLXFlux {
        try flux(directoryURL: directoryURL, schedule: .fluxSchnell, residency: residency,
                 bfloat16TextEncoder: bfloat16TextEncoder)
    }

    /// The component folders ``flux(directoryURL:)`` reads, as a download fetches them.
    static let releaseComponents = [
        NFKMLXReleaseComponent(required: ["transformer/config.json"],
                               weights: ["transformer/diffusion_pytorch_model.safetensors",
                                         "transformer/diffusion_pytorch_model.safetensors.index.json"]),
        NFKMLXReleaseComponent(required: ["vae/diffusion_pytorch_model.safetensors"]),
        NFKMLXReleaseComponent(required: ["text_encoder/model.safetensors"]),
        NFKMLXReleaseComponent(required: [],
                               weights: ["text_encoder_2/model.safetensors",
                                         "text_encoder_2/model.safetensors.index.json"]),
        NFKMLXReleaseComponent(required: ["tokenizer/vocab.json", "tokenizer/merges.txt"],
                               optional: ["tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json"]),
        NFKMLXReleaseComponent(required: ["tokenizer_2/spiece.model"]),
    ]

    /// Downloads the release's files into the hub cache and returns the snapshot directory.
    static func releaseDirectory(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> URL {
        try NFKMLXReleaseDownload.directory(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                                            components: releaseComponents)
    }

    /// Downloads a diffusers FLUX.1 release and assembles the model with the release's own schedule and
    /// step count.
    ///
    /// @discussion The download is the transformer, the autoencoder, CLIP-L, T5-XXL, and both
    /// tokenizers, about 34 GB for `black-forest-labs/FLUX.1-schnell`. A file already in the cache is
    /// not fetched again. The call blocks on the network, so run it off the main and render threads.
    /// It serves `black-forest-labs/FLUX.1-schnell` and `black-forest-labs/FLUX.1-dev`; both are gated,
    /// so the caller accepts the license on Hugging Face and sets `NFKHFHub.defaultAccessToken` before
    /// the first download. Introduced in InferKit 0.4.0.
    @objc(fluxWithRepo:revision:cacheDirectoryURL:error:)
    public static func flux(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> NFKMLXFlux {
        try NFKMLXBuildHolds.keeping {
            try flux(directoryURL: try releaseDirectory(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL))
        }
    }

    /// The asynchronous form of ``flux(repo:revision:cacheDirectoryURL:)``. The handler runs on a
    /// background queue. Introduced in InferKit 0.4.0.
    @objc(fluxWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func flux(repo: String, revision: String?, cacheDirectoryURL: URL?,
                            completionHandler: @escaping (NFKMLXFlux?, Error?) -> Void) {
        flux(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: .automatic,
             completionHandler: completionHandler)
    }

    /// ``flux(repo:revision:cacheDirectoryURL:)`` holding the release as `residency` says. Introduced
    /// in InferKit 0.4.0.
    @objc(fluxWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func flux(repo: String, revision: String?, cacheDirectoryURL: URL?,
                            residency: NFKMLXResidency) throws -> NFKMLXFlux {
        try NFKMLXBuildHolds.keeping {
            try flux(directoryURL: try releaseDirectory(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL),
                     residency: residency)
        }
    }

    /// The asynchronous form of ``flux(repo:revision:cacheDirectoryURL:residency:)``. The handler runs
    /// on a background queue. Introduced in InferKit 0.4.0.
    @objc(fluxWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func flux(repo: String, revision: String?, cacheDirectoryURL: URL?,
                            residency: NFKMLXResidency,
                            completionHandler: @escaping (NFKMLXFlux?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try flux(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                     residency: residency)
        }
    }

    /// Assembles the whole model from a downloaded diffusers FLUX release directory. `schedule` is
    /// `.fluxSchnell` for the four-step distillation or `.flux` for the [dev] dynamic-shift schedule.
    /// ``steps`` starts at the release's own count whatever the schedule.
    ///
    /// @discussion The text encoders run once per image and the transformer on every step, so the two
    /// stages never need to be loaded together. A resident release holds both and loads them here; a
    /// staged one loads nothing here and, for each image, loads CLIP-L and T5-XXL, encodes, releases
    /// them, then loads the transformer and the autoencoder. The plan weighs T5-XXL at the precision it
    /// runs at (about 19 GB at float32) and the transformer at its stored bfloat16 (about 24 GB), so a machine that
    /// cannot hold the 43 GB together stages under ``NFKMLXResidency/automatic``. FLUX.1 has no routed
    /// experts, so ``NFKMLXResidency/paged`` holds it as ``NFKMLXResidency/staged`` does. Where the
    /// transformer and the autoencoder do not fit together, ``NFKMLXResidency/automatic`` and
    /// ``NFKMLXResidency/streamed`` hold the first transformer blocks that fit and read the others from
    /// the release on every step (``streamedLayerCount``). The blocks stream in the order a pass runs
    /// them: the 19 double blocks, then the 38 single blocks. Where CLIP-L and T5-XXL do not fit
    /// together, the same two residencies hold T5-XXL's block 0, which carries the relative-position
    /// table, and the blocks after it that fit, and read the others from the release on every prompt
    /// (``streamedTextEncoderLayerCount``). The two stages load in turn, so each stream exists only while
    /// its stage is loaded. T5-XXL runs at float32 by default; `bfloat16TextEncoder` loads it at bfloat16,
    /// half the memory. ``holdsStagesResident`` reports the placement. Introduced in InferKit 0.4.0.
    public static func flux(directoryURL: URL, schedule: NFKMLXFlowMatchConfiguration,
                            residency: NFKMLXResidency = .automatic, bfloat16TextEncoder: Bool = false) throws -> NFKMLXFlux {
        try flux(directoryURL: directoryURL, schedule: .some(schedule), residency: residency, adapters: [],
                 textEncoderType: bfloat16TextEncoder ? .bfloat16 : .float32)
    }

    /// ``flux(directoryURL:schedule:residency:bfloat16TextEncoder:)`` with T5-XXL's weights at `textEncoderType`
    /// and `adapters` held beside the transformer at their strengths, read by ``NFKMLXFluxAdapters``. A staged release holds them again each time it loads the transformer, so a
    /// misfit surfaces at the first image; a resident one at construction. The plan counts the adapters' detours
    /// beside the transformer, and a streamed block's detours stay resident while its weights stream. A nil
    /// `schedule` is the release's own (``releaseSchedule(embedsGuidance:)``).
    static func flux(directoryURL: URL, schedule: NFKMLXFlowMatchConfiguration?, residency: NFKMLXResidency,
                     adapters: [(url: URL, strength: Float)], textEncoderType: DType = .float32) throws -> NFKMLXFlux {
        try flux(directoryURL: directoryURL, schedule: schedule, residency: residency, adapters: adapters,
                 textEncoderType: textEncoderType, budget: NFKMLXResidencyBudget.current())
    }

    /// ``flux(directoryURL:schedule:residency:adapters:textEncoderType:)`` planned against `budget` bytes.
    static func flux(directoryURL: URL, schedule requested: NFKMLXFlowMatchConfiguration?, residency: NFKMLXResidency,
                     adapters: [(url: URL, strength: Float)], textEncoderType: DType = .float32,
                     budget: Int) throws -> NFKMLXFlux {
        let transformerDirectory = directoryURL.appendingPathComponent("transformer")
        let configuration = try NFKMLXFluxTransformerNet.configuration(
            fromHuggingFace: transformerDirectory.appendingPathComponent("config.json"))
        let schedule = requested ?? releaseSchedule(embedsGuidance: configuration.guidanceEmbeds)
        let vaeURL = directoryURL.appendingPathComponent("vae/diffusion_pytorch_model.safetensors")
        let adapterBytes = adapters.isEmpty ? 0
            : NFKMLXDiTAdapters.heldBytes(adapters, dtype: try storedFloatingType(inDirectory: transformerDirectory))
        let placement = try plan(directoryURL: directoryURL, configuration: configuration,
                                 heldBesideTransformer: fileBytes(vaeURL) + adapterBytes, residency: residency,
                                 budget: budget, textEncoderType: textEncoderType)

        let flux = NFKMLXFlux(
            resident: placement.plan.holdsStagesResident,
            loadTextEncoder: {
                try NFKMLXFluxTextEncoder.textEncoder(directoryURL: directoryURL,
                                                      t5Context: NFKMLXFluxTextEncoder.t5Context(for: configuration),
                                                      t5Type: textEncoderType,
                                                      streamedT5Blocks: placement.streamedTextEncoderBlocks)
            },
            loadPipeline: {
                let transformer = NFKMLXFluxTransformerNet(configuration)
                try NFKMLXFluxTransformerNet.loadWeights(into: transformer, from: transformerDirectory,
                                                         precision: .checkpoint, streamed: placement.streamed)
                try NFKMLXFluxAdapters.hold(adapters, in: transformer)
                let vae = NFKMLXSDAutoencoder(configuration: .flux)
                try NFKMLXStableDiffusionModels.loadVAEWeights(into: vae, from: vaeURL, precision: .checkpoint)
                return NFKMLXFluxPipeline(transformer: transformer, vae: vae, schedule: schedule)
            })
        flux.adapterStrengths = adapters.map(\.strength)
        flux.streamedLayerCount = placement.streamed.count
        flux.streamedBytesPerPass = placement.streamedBytesPerPass
        flux.streamedTextEncoderLayerCount = placement.streamedTextEncoderBlocks.count
        flux.streamedTextEncoderBytesPerPass = placement.streamedTextEncoderBytesPerPass
        flux.encodesInFloat32 = textEncoderType == .float32
        flux.steps = releaseSteps(embedsGuidance: configuration.guidanceEmbeds)
        if placement.plan.holdsStagesResident {
            try flux.loadResident()
        }
        return flux
    }

    /// The type a release directory stores its floating tensors in, the type a load at
    /// ``NFKMLXWeightPrecision/checkpoint`` holds them in: its first floating tensor's, by name; bfloat16 for a
    /// directory without one.
    static func storedFloatingType(inDirectory directory: URL) throws -> DType {
        for url in try NFKMLXReleaseWeights.files(inDirectory: directory) {
            let entries = try NFKMLXSafetensors.entries(inFile: url).sorted { $0.key < $1.key }
            if let type = entries.lazy.compactMap({ NFKMLXSafetensors.dtype($0.value.dtype) }).first(where: \.isFloatingPoint) {
                return type
            }
        }
        return .bfloat16
    }

    /// The size of the file at `url`, or 0 where it cannot be read.
    static func fileBytes(_ url: URL) -> Int {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
    }

    /// How a FLUX.1 release's two stages are held under `residency` against `budget`, and the blocks of
    /// each stage a load leaves in the release.
    ///
    /// @discussion The first stage is CLIP-L as stored and T5-XXL with every floating tensor at
    /// `textEncoderType`, T5-XXL's blocks from 1 on as its repeated layers. The second is the transformer's
    /// weight files and `heldBesideTransformer` bytes (the autoencoder, and a ControlNet where one runs),
    /// with the transformer's blocks as its repeated layers at their stored type. A plan that streams stages
    /// them, so the two load in turn, and each stage's stream holds the blocks the budget leaves room for
    /// beside that stage alone. The plan streams the blocks past those it holds in each stage that streams.
    static func plan(directoryURL: URL, configuration: NFKMLXFluxConfiguration, heldBesideTransformer: Int,
                     residency: NFKMLXResidency, budget: Int, textEncoderType: DType = .float32) throws -> NFKMLXFluxPlacement {
        let transformerDirectory = directoryURL.appendingPathComponent("transformer")
        let t5 = try NFKMLXT5Encoder.footprint(directory: directoryURL.appendingPathComponent("text_encoder_2"),
                                               dtype: textEncoderType)
        let encoders = NFKMLXStageFootprint(
            bytes: fileBytes(directoryURL.appendingPathComponent("text_encoder/model.safetensors")) + t5.bytes,
            layerBytes: t5.layerBytes)
        let transformer = try NFKMLXFluxTransformerNet.footprint(directory: transformerDirectory, configuration: configuration,
                                                                 precision: .checkpoint)
        let pipeline = NFKMLXStageFootprint(
            bytes: try NFKMLXReleaseWeights.weightBytes(inDirectory: transformerDirectory) + heldBesideTransformer,
            layerBytes: transformer.layerBytes)
        let plan = try NFKMLXResidencyBudget.plan([encoders, pipeline], residency: residency, budget: budget)
        let streamed = plan.streams(1)
            ? Set(plan.heldLayers(1, of: pipeline).upperBound ..< transformer.layerBytes.count) : []
        let streamedT5 = NFKMLXT5Encoder.streamedBlocks(plan, stage: 0, footprint: encoders)
        return NFKMLXFluxPlacement(plan: plan, streamed: streamed,
                                   streamedBytesPerPass: streamed.reduce(0) { $0 + transformer.layerBytes[$1] },
                                   streamedTextEncoderBlocks: streamedT5,
                                   streamedTextEncoderBytesPerPass: streamedT5.reduce(0) { $0 + t5.layerBytes[$1 - 1] })
    }

    /// Encodes a prompt into FLUX's conditioning: the T5 sequence and the CLIP pooled projection. A
    /// staged release loads the text encoders for the call and releases them after.
    public func encode(prompt: String) throws -> (promptEmbeds: MLXArray, pooled: MLXArray) {
        let encoded = try staging.with(textEncoderStage) { encoder -> [MLXArray] in
            let (embeds, pooled) = encoder.encode(prompt: prompt)
            try encoder.verifyStream()
            return [embeds, pooled]
        }
        return (encoded[0], encoded[1])
    }

    /// Generates an image for `prompt`. `width` and `height` are the pixel dimensions, each floored to a
    /// multiple of 16 as the reference pipeline floors it (the VAE downsamples by 8 and the transformer
    /// packs 2×2). Returns the image as `[1, H, W, 3]`.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a side under 16 pixels.
    public func image(forPrompt prompt: String, width: Int = 1024, height: Int = 1024,
                      seed: UInt64 = 0) throws -> MLXArray {
        try NFKMLXRunLimits.verify(steps: steps)
        let latent = try Self.latentSize(width: width, height: height)
        return try staging.exclusively {
            let (embeds, pooled) = try encode(prompt: prompt)
            return try staging.with(pipelineStage) { pipeline in
                let image = try pipeline.generate(promptEmbeds: embeds, pooled: pooled, latentHeight: latent.height,
                                                  latentWidth: latent.width, steps: steps, guidance: guidance, seed: seed)
                try pipeline.verifyStream()
                return image
            }
        }
    }

    /// Generates an image for `prompt` and returns it as a `CGImage`. The decode's `[-1, 1]` range maps to the
    /// image's `[0, 1]`.
    @objc(imageForPrompt:width:height:seed:error:)
    public func cgImage(forPrompt prompt: String, width: Int, height: Int, seed: UInt64) throws -> CGImage {
        let array = try image(forPrompt: prompt, width: width, height: height, seed: seed)
        return try NFKMLXImageBridge.cgImage(from: clip(array[0].asType(.float32) / 2 + 0.5, min: 0, max: 1),
                                             options: NFKMLXImageOptions())
    }
}

/// How a FLUX.1 release is held: the residency plan of its two stages, and the blocks of each that a load
/// leaves in the release.
struct NFKMLXFluxPlacement {
    let plan: NFKMLXResidencyPlan
    /// The transformer blocks, by stream index, the pipeline stage leaves in the release.
    let streamed: Set<Int>
    /// The bytes each transformer pass reads for ``streamed``.
    let streamedBytesPerPass: Int
    /// The T5-XXL blocks, numbered as the encoder numbers them, the text-encoder stage leaves in the release.
    let streamedTextEncoderBlocks: Set<Int>
    /// The bytes each T5-XXL pass reads for ``streamedTextEncoderBlocks``.
    let streamedTextEncoderBytesPerPass: Int
}
