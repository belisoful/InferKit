//
//  NFKMLXCatalogOptions.swift
//  InferKitMLX
//
//  The load options each catalog family declares, the memory model the estimate reads them through,
//  the key-value cache a family's geometry gives, the draft models a decoder takes, and the presets a
//  server offers for a model.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit

// MARK: - Key-value cache geometry

/// How a family's key-value cache grows with the context, read from its configuration's geometry.
///
/// @discussion Each rule counts keys and values at 16 bits per element, the unit
/// `NFKModelMemoryFacts.keyValueByteCountPerToken` states.
enum NFKMLXKeyValueRule {
    /// Every layer caches every position at the key-value head count:
    /// ``NFKMLXModelSizing/keyValueBytesPerToken(of:precision:)`` at 16 bits. A sliding layer that masks
    /// its window and keeps every key (gpt-oss) counts here.
    case dense
    /// Gemma 3's hybrid cache: a full-attention layer caches every position and a sliding layer its
    /// window, so the sliding layers are bounded.
    case slidingWindow
    /// Gemma 3n and Gemma 4: the layers before the trailing `num_kv_shared_layers` cache every position,
    /// a full-attention layer at `num_global_key_value_heads` and `global_head_dim` where the
    /// configuration states them, and the shared layers cache nothing.
    case sharedLayers
    /// A hybrid of attention with state-space or linear-attention layers: only the attention layers
    /// cache. The fixed recurrent state is not counted.
    case attentionLayers

    /// The 16-bit cache bytes one position adds across the growing layers, and the bytes of the
    /// layers whose cache stops at a window. nil where the geometry lacks a field the rule reads.
    func keyValueBytes(of geometry: NFKMLXMeasuredGeometry) -> (perToken: Int, bounded: Int)? {
        guard let layers = geometry.layerCount, layers > 0,
              let heads = geometry.keyValueHeads ?? geometry.attentionHeads, heads > 0 else {
            return nil
        }
        var width = geometry.headDimension
        if width == nil, let hidden = geometry.hiddenSize, let queryHeads = geometry.attentionHeads, queryHeads > 0 {
            width = hidden / queryHeads
        }
        guard let width, width > 0 else {
            return nil
        }
        let perLayer = 2 * heads * width * 2
        let types = geometry.layerTypes.count == layers ? geometry.layerTypes : []
        switch self {
        case .dense:
            return (layers * perLayer, 0)
        case .slidingWindow:
            guard let window = geometry.slidingWindow else {
                return nil
            }
            let full = types.isEmpty
                ? NFKMLXGemma3Configuration.layerTypes(count: layers, pattern: geometry.slidingWindowPattern ?? 6)
                    .map { $0 == .full }
                : types.map { $0 == "full_attention" }
            let fullCount = full.filter { $0 }.count
            return (fullCount * perLayer, (layers - fullCount) * perLayer * window)
        case .sharedLayers:
            let caching = layers - min(max(geometry.sharedKeyValueLayers ?? 0, 0), layers)
            let globalLayer = 2 * (geometry.globalKeyValueHeads ?? heads) * (geometry.globalHeadDimension ?? width) * 2
            let perToken = (0 ..< caching).reduce(0) { total, index in
                total + (index < types.count && types[index] == "full_attention" ? globalLayer : perLayer)
            }
            return (perToken, 0)
        case .attentionLayers:
            guard !types.isEmpty else {
                return nil
            }
            let attention = types.filter { $0 == "full_attention" || $0 == "attention" }.count
            return (attention * perLayer, 0)
        }
    }
}

// MARK: - Load profiles

/// The load options a family's registered factory reads, and the memory facts its loader gives them.
///
/// @discussion A profile describes the options; ``declaration(for:stagePrecisions:maximumContextLength:drafts:)``
/// writes them for one entry. The entry's own `residencies` decide the residency option: an entry with
/// more than one takes `automatic` and each of them. ``NFKMLXCatalogEntry/load`` overrides the family's
/// profile for one entry.
struct NFKMLXLoadProfile {
    /// The primary tasks the profile applies to. An entry of the family whose first task is another
    /// takes no profile. Empty for every task.
    var tasks: Set<String> = []
    /// The precision choices, empty for a loader with one precision.
    var precisions: [String] = []
    /// The precision the registered factory loads at without the option.
    var defaultPrecision = NFKModelPrecisionCheckpoint
    /// The stage the precision option governs, or nil where it governs every stage. The other stages keep
    /// the precision their load plan gives them.
    var precisionStage: String? = nil
    /// The backend property the precision option sets by key-value coding, or nil for a factory
    /// argument.
    var precisionProperty: String? = nil
    /// True where the factory packs the decoder's weights to one of ``bitWidths`` at load.
    var quantizes = false
    /// True where that packing reaches the token embedding too.
    var quantizesEmbeddings = false
    /// The default context length of a decoder with a key-value cache, nil for a model without one.
    var contextLength: Int? = nil
    /// How the cache grows, nil where the family's geometry is not modeled.
    var keyValue: NFKMLXKeyValueRule? = nil
    /// True where the factory takes a draft model for speculative decoding.
    var drafts = false
    /// The precision a load takes where the caller states none and the default does not fit the budget:
    /// the published one, for a family held to its bfloat16 reference that defaults to float32.
    var fallbackPrecision: String? = nil
    /// The stages that take a wider precision where the budget holds it, keyed by stage identifier.
    var widenedStages: [String: String] = [:]
    /// The stages whose repeated layers a streamed load leaves in the release and a quantized load packs,
    /// empty where every stage with repeated layers does.
    var streamedStages: Set<String> = []
    /// The repeated layers a streamed load holds whatever its budget.
    var heldLayerCount = 0
    /// The repeated layers a streamed load holds whatever its budget, by streamed directory, where a
    /// directory's count differs from ``heldLayerCount``.
    var heldLayerCounts: [String: Int] = [:]
    /// The leading repeated layers a directory's network runs, by directory, where its load reads those
    /// layers and no output projection: a text encoder whose conditioning reads its early layers.
    var readLayerCounts: [String: Int] = [:]
    /// The identifier of the single stage of a model that does not stage.
    var stageIdentifier = "model"
    /// True where a suggested preset halves the sampling steps.
    var halvesSteps = false

    /// A profile that declares no options, for an entry its family's profile does not describe.
    static let plain = NFKMLXLoadProfile()

    /// A text decoder: its precision, the runtime weight quantization where `quantizes`, the key-value
    /// cache defaults, and a draft model where `drafts`. A mixture that pages its routed experts takes
    /// the residency option from its entry's residencies. The published precision is the default for a
    /// family whose decoder is held to its bfloat16 reference; float32 is the default for the rest.
    static func decoder(precisions: [String] = [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                        defaultPrecision: String = NFKModelPrecisionCheckpoint, quantizes: Bool = false,
                        quantizesEmbeddings: Bool = false,
                        contextLength: Int? = 4096, keyValue: NFKMLXKeyValueRule? = .dense, drafts: Bool = false,
                        tasks: Set<String> = [NFKModelTaskTextGeneration]) -> NFKMLXLoadProfile {
        NFKMLXLoadProfile(tasks: tasks, precisions: precisions, defaultPrecision: defaultPrecision, quantizes: quantizes,
                          quantizesEmbeddings: quantizesEmbeddings, contextLength: contextLength, keyValue: keyValue,
                          drafts: drafts, stageIdentifier: "decoder")
    }

    /// A decoder that streams the repeated layers it cannot hold: Gemma 3, Gemma 4, MADLAD-400,
    /// TranslateGemma, Qwen3-VL, Pixtral.
    static func streamedDecoder(precisions: [String], defaultPrecision: String, quantizes: Bool = false,
                                contextLength: Int?, keyValue: NFKMLXKeyValueRule?, drafts: Bool = false,
                                heldLayerCount: Int = 0, fallbackPrecision: String? = nil,
                                tasks: Set<String>) -> NFKMLXLoadProfile {
        var profile = decoder(precisions: precisions, defaultPrecision: defaultPrecision, quantizes: quantizes,
                              contextLength: contextLength, keyValue: keyValue, drafts: drafts, tasks: tasks)
        profile.heldLayerCount = heldLayerCount
        profile.fallbackPrecision = fallbackPrecision
        return profile
    }

    /// A decoder whose only load choice is how it holds its routed experts, with the cache defaults where
    /// `keyValue` models its geometry.
    static func pagedMixture(contextLength: Int? = nil, keyValue: NFKMLXKeyValueRule? = nil,
                             tasks: Set<String> = [NFKModelTaskTextGeneration]) -> NFKMLXLoadProfile {
        decoder(precisions: [], defaultPrecision: NFKModelPrecisionCheckpoint, contextLength: contextLength,
                keyValue: keyValue, tasks: tasks)
    }

    /// A generator whose stages load one after another: the residency from its entry, each stage's
    /// precision from its load plan, and the stages that widen. `precisions` offers a choice for
    /// `precisionStage` alone.
    static func diffusionPipeline(widenedStages: [String: String] = [:], precisions: [String] = [],
                                  precisionStage: String? = nil, streamedStages: Set<String> = [],
                                  heldLayerCounts: [String: Int] = [:],
                                  readLayerCounts: [String: Int] = [:]) -> NFKMLXLoadProfile {
        var profile = NFKMLXLoadProfile(precisions: precisions, defaultPrecision: NFKModelPrecisionCheckpoint,
                                        precisionStage: precisionStage, widenedStages: widenedStages,
                                        streamedStages: streamedStages, halvesSteps: true)
        profile.heldLayerCounts = heldLayerCounts
        profile.readLayerCounts = readLayerCounts
        return profile
    }

    /// A model of one stage whose precision is a choice.
    static func imageModule(precisions: [String] = [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                            defaultPrecision: String = NFKModelPrecisionCheckpoint, property: String? = nil,
                            halvesSteps: Bool = false, tasks: Set<String> = []) -> NFKMLXLoadProfile {
        NFKMLXLoadProfile(tasks: tasks, precisions: precisions, defaultPrecision: defaultPrecision,
                          precisionProperty: property, halvesSteps: halvesSteps)
    }

    /// The profile of an entry: its own, else its family's whose tasks include its primary task.
    static func profile(for entry: NFKMLXCatalogEntry) -> NFKMLXLoadProfile? {
        if let load = entry.load {
            return load
        }
        return familyProfiles[entry.family]?.first { profile in
            profile.tasks.isEmpty || entry.tasks.first.map(profile.tasks.contains) == true
        }
    }

    /// The families whose registered factories read load options. A family missing here declares none.
    static let familyProfiles: [String: [NFKMLXLoadProfile]] = [
        "qwen3": [.decoder(quantizes: true, drafts: true)],
        "mistral": [.decoder(quantizes: true, drafts: true)],
        "qwen3-moe": [.decoder(quantizes: true, drafts: true)],
        "qwen2-moe": [.decoder(quantizes: true, drafts: true)],
        "mixtral": [.decoder(quantizes: true, drafts: true)],
        // The MXFP4 experts load as stored, so the precision has one value.
        "gpt-oss": [.decoder(precisions: [], defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true, drafts: true)],
        "gemma3": [
            .streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                             defaultPrecision: NFKModelPrecisionCheckpoint, contextLength: nil, keyValue: nil,
                             tasks: [NFKModelTaskTextGeneration]),
            .streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                             defaultPrecision: NFKModelPrecisionCheckpoint, contextLength: nil, keyValue: nil,
                             tasks: [NFKModelTaskTranslation]),
        ],
        "gemma2": [
            .streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                             defaultPrecision: NFKModelPrecisionCheckpoint, contextLength: nil, keyValue: nil,
                             tasks: [NFKModelTaskTextGeneration]),
        ],
        // Seed-X's decoder takes the language family's runtime quantization; the translation backend reads
        // no cache parameter, and no smaller release shares its vocabulary to draft.
        "seed-x": [
            .decoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                     defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true, contextLength: nil, keyValue: nil,
                     tasks: [NFKModelTaskTranslation]),
        ],
        // HY-MT's decoders take the language family's runtime quantization; the translation backend reads no
        // cache parameter, and the 1.8B and 7B releases hold different vocabularies, so neither drafts.
        "hy-mt": [
            .decoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                     defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true, contextLength: nil, keyValue: nil,
                     tasks: [NFKModelTaskTranslation]),
        ],
        // Block 0 of each stack and the other stream's read ahead stay held.
        "madlad": [
            .streamedDecoder(precisions: [NFKModelPrecisionBFloat16, NFKModelPrecisionFloat32],
                             defaultPrecision: NFKModelPrecisionBFloat16, contextLength: nil, keyValue: nil,
                             heldLayerCount: 3, tasks: [NFKModelTaskTranslation]),
        ],
        // These generation backends read no cache parameter, so they declare no context or cache option.
        "gemma3n": [.decoder(contextLength: nil, keyValue: nil)],
        // A dense Gemma 4 decoder streams the layers it cannot hold, so its precision sets what a pass reads,
        // and a smaller one drafts for it. The 26B-A4B mixture keeps its own paged profile on its entry.
        "gemma4": [.streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                    defaultPrecision: NFKModelPrecisionFloat32, contextLength: nil, keyValue: nil,
                                    drafts: true, fallbackPrecision: NFKModelPrecisionCheckpoint,
                                    tasks: [NFKModelTaskTextGeneration])],
        "granite-4.0-h": [.pagedMixture()],
        "nemotron-h": [.streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                        defaultPrecision: NFKModelPrecisionCheckpoint, contextLength: nil, keyValue: nil,
                                        drafts: true, tasks: [NFKModelTaskTextGeneration])],
        // A dense Qwen3-VL or Pixtral decoder streams the layers it cannot hold, so its precision sets what a
        // pass reads. The Qwen3-VL mixture keeps its own paged profile on its entry.
        "qwen3-vl": [.streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                      defaultPrecision: NFKModelPrecisionFloat32, contextLength: nil, keyValue: nil,
                                      fallbackPrecision: NFKModelPrecisionCheckpoint,
                                      tasks: [NFKModelTaskVisionQuestionAnswering])],
        "pixtral": [.streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                     defaultPrecision: NFKModelPrecisionFloat32, contextLength: nil, keyValue: nil,
                                     fallbackPrecision: NFKModelPrecisionCheckpoint,
                                     tasks: [NFKModelTaskVisionQuestionAnswering])],
        // BAGEL streams the decoder layers it cannot hold, each with both of its weight sets, so its precision
        // sets what a pass reads; a quantized decoder is packed as it is read and held whole. Its backend reads
        // no cache parameter.
        "bagel": [.streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                   defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true, contextLength: nil,
                                   keyValue: nil, tasks: [NFKModelTaskVisionQuestionAnswering])],
        "qwen4-exp": [.pagedMixture()],
        // Qwen3-TTS loads its talker as stored or at float32, and packs the talker's and the code predictor's
        // linear layers and embeddings at load; the speaker encoder and the codec stay as stored.
        "qwen3-tts": [NFKMLXLoadProfile(tasks: [NFKModelTaskSpeechSynthesis],
                                        precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                        defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true)],
        "mamba2": [.streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                    defaultPrecision: NFKModelPrecisionCheckpoint, contextLength: nil, keyValue: nil,
                                    tasks: [NFKModelTaskTextGeneration])],
        // The hybrid decoder caches its full-attention layers' keys and values and each recurrence layer's fixed
        // state; the window and the cache quantization bound the former. A quantized decoder, its embedding
        // included, is held resident.
        "qwen3.5": [.decoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                             defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true, quantizesEmbeddings: true,
                             contextLength: 4096,
                             keyValue: .attentionLayers, drafts: true, tasks: [NFKModelTaskTextGeneration])],
        // A decision checkpoint runs one pass and decodes nothing, so it declares no context or cache option.
        "open-jev": [.streamedDecoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                      defaultPrecision: NFKModelPrecisionCheckpoint, contextLength: nil, keyValue: nil,
                                      tasks: [NFKModelTaskDecision])],
        "pplx-decider": [.decoder(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                  defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true, contextLength: nil,
                                  keyValue: nil, tasks: [NFKModelTaskDecision])],
        "deepseek-v4": [.pagedMixture()],
        "whisper": [.imageModule()],
        // The float32 releases convert to bfloat16 where asked, held to the reference's bfloat16 run.
        "siglip2": [.imageModule(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionBFloat16],
                                 tasks: [NFKModelTaskImageEmbedding])],
        "nemotron-asr": [.imageModule(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionBFloat16],
                                      tasks: [NFKModelTaskTranscription])],
        "stable-diffusion": [.imageModule(property: "precision", halvesSteps: true, tasks: [NFKModelTaskTextToImage])],
        // The float32 release converts to bfloat16 where asked, and its linear layers pack to 2 to 8 bits.
        "triposr": [NFKMLXLoadProfile(tasks: [NFKModelTaskImageTo3D],
                                      precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionBFloat16],
                                      defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true)],
        "stable-fast-3d": [NFKMLXLoadProfile(tasks: [NFKModelTaskImageTo3D],
                                             precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionBFloat16],
                                             defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true)],
        // The release loads at float32, Alpha-CLIP's float16 tower widened, and converts to bfloat16 where asked;
        // its linear layers pack to 2 to 8 bits.
        "spar3d": [NFKMLXLoadProfile(tasks: [NFKModelTaskImageTo3D],
                                     precisions: [NFKModelPrecisionFloat32, NFKModelPrecisionBFloat16],
                                     defaultPrecision: NFKModelPrecisionFloat32, quantizes: true)],
        // The two flows' linear layers pack to 2 to 8 bits; the published float16 is not offered unmeasured.
        "trellis": [NFKMLXLoadProfile(tasks: [NFKModelTaskImageTo3D, NFKModelTaskTextTo3D], precisions: [NFKModelPrecisionFloat32],
                                      defaultPrecision: NFKModelPrecisionFloat32, quantizes: true)],
        "hi3dgen": [NFKMLXLoadProfile(tasks: [NFKModelTaskImageTo3D], precisions: [NFKModelPrecisionFloat32],
                                      defaultPrecision: NFKModelPrecisionFloat32)],
        // The transformer streams the blocks it cannot hold, or packs its linear layers to 2 to 8 bits; the
        // half precisions are not offered until a parity check holds them.
        "triposg": [NFKMLXLoadProfile(tasks: [NFKModelTaskImageTo3D], precisions: [NFKModelPrecisionFloat32],
                                      defaultPrecision: NFKModelPrecisionFloat32, quantizes: true,
                                      streamedStages: ["transformer"])],
        "midi-3d": [NFKMLXLoadProfile(tasks: [NFKModelTaskImageTo3D], precisions: [NFKModelPrecisionFloat32],
                                      defaultPrecision: NFKModelPrecisionFloat32, quantizes: true,
                                      streamedStages: ["transformer"])],
        "stablenormal": [NFKMLXLoadProfile(tasks: [NFKModelTaskNormalEstimation], precisions: [NFKModelPrecisionFloat32],
                                           defaultPrecision: NFKModelPrecisionFloat32)],
        // The transformer streams its blocks, and T5-XXL (`text_encoder_2`, beside CLIP-L in the first stage) the
        // blocks past block 0, which carries the relative-position table.
        "flux": [.diffusionPipeline(streamedStages: ["transformer", "text_encoder_2"],
                                    heldLayerCounts: ["text_encoder_2": 1])],
        // The Qwen3 text encoder widens to float32 where the budget holds it whole; it and the transformer
        // stream their layers where a stage does not fit. The conditioning reads the encoder at layers 9,
        // 18, and 27 of 36, so a load reads its first 27 layers and no output projection.
        "flux2": [.diffusionPipeline(widenedStages: ["text_encoder": NFKModelPrecisionFloat32],
                                     readLayerCounts: ["text_encoder": 27])],
        // The transformer takes the precision option and packs its linear layers to 2 to 8 bits; it and the
        // Qwen3-VL text encoder stream their layers where a stage does not fit. The conditioning reads the
        // encoder at layers 4 to 32 of 36, so a load reads its first 32 layers and no output projection.
        "flux3": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                    defaultPrecision: NFKModelPrecisionCheckpoint, precisionStage: "transformer",
                                    quantizes: true, streamedStages: ["transformer", "text_encoder"],
                                    readLayerCounts: ["text_encoder": 32], halvesSteps: true)],
        // umT5 widens to float32 where the budget holds it whole, and streams the blocks past block 0 where it
        // does not fit; the transformer streams its blocks.
        "wan": [.diffusionPipeline(widenedStages: ["text_encoder": NFKModelPrecisionFloat32],
                                   heldLayerCounts: ["text_encoder": 1])],
        "stable-diffusion-3": [.diffusionPipeline(streamedStages: ["transformer"])],
        // The transformer takes the precision option and a runtime weight quantization where it is held
        // whole; the text encoder widens where the budget holds it, and both stream their layers.
        "ltx-2": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                    defaultPrecision: NFKModelPrecisionCheckpoint, precisionStage: "transformer",
                                    quantizes: true, widenedStages: ["text_encoder": NFKModelPrecisionFloat32],
                                    halvesSteps: true)],
        "ltx-2-full": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                         defaultPrecision: NFKModelPrecisionCheckpoint,
                                         precisionStage: "transformer_full", quantizes: true,
                                         widenedStages: ["text_encoder": NFKModelPrecisionFloat32], halvesSteps: true)],
        "sana": [.diffusionPipeline()],
        "z-image": [.diffusionPipeline(streamedStages: ["transformer"])],
        // The Qwen3-VL text encoder and the transformer stream their layers where a stage does not fit.
        "qwen-image": [.diffusionPipeline()],
        // The Qwen-VL and LLaVA releases list the streamed residency, which streams the decoder's layers.
        "sa2va": [.plain],
        "ltx-video": [.diffusionPipeline()],
        // Wan Animate streams the transformer's blocks it cannot hold, widens every stage to float32, or
        // packs the blocks' linear layers to 2 to 8 bits.
        "wan-animate": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                          defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true,
                                          streamedStages: ["transformer"], halvesSteps: true)],
        // Wan 2.2 A14B stores both experts at float32, streams the blocks of an expert it cannot hold, or packs
        // the blocks' linear layers to 2 to 8 bits.
        // SkyReels V2 widens umT5 where the budget holds it, streams the blocks of a transformer it cannot hold, or
        // packs the blocks' linear layers to 2 to 8 bits; its transformer holds its stored float32.
        "skyreels-v3-r2v": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                              defaultPrecision: NFKModelPrecisionCheckpoint, precisionStage: "transformer",
                                              quantizes: true, widenedStages: ["text_encoder": NFKModelPrecisionFloat32],
                                              streamedStages: ["transformer"])],
        "skyreels-v3-a2v": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                              defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true,
                                              widenedStages: [NFKMLXWanOriginalRelease.textEncoderFile: NFKModelPrecisionFloat32],
                                              streamedStages: [""])],
        "skyreels-v3-v2v": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                              defaultPrecision: NFKModelPrecisionCheckpoint, precisionStage: "transformer",
                                              quantizes: true,
                                              widenedStages: [NFKMLXWanOriginalRelease.textEncoderFile: NFKModelPrecisionFloat32],
                                              streamedStages: ["transformer", "shot_transformer"])],
        "skyreels-v2": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint], defaultPrecision: NFKModelPrecisionCheckpoint,
                                          quantizes: true, widenedStages: ["text_encoder": NFKModelPrecisionFloat32],
                                          streamedStages: ["transformer"], halvesSteps: true)],
        "wan-a14b": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint], defaultPrecision: NFKModelPrecisionCheckpoint,
                                       quantizes: true, widenedStages: ["text_encoder": NFKModelPrecisionFloat32],
                                       streamedStages: ["text_encoder", "transformer", "transformer_2"],
                                       heldLayerCounts: ["text_encoder": 1], halvesSteps: true)],
        // The Wan 2.2 Fun releases widen umT5 where the budget holds it, widen the transformers to float32, stream
        // the blocks of a transformer they cannot hold, or pack the blocks' linear layers to 2 to 8 bits.
        "wan-fun-5b": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                         defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true,
                                         widenedStages: [NFKMLXWanOriginalRelease.textEncoderFile: NFKModelPrecisionFloat32],
                                         streamedStages: [""], halvesSteps: true)],
        "wan-fun-a14b": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                           defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true,
                                           widenedStages: [NFKMLXWanOriginalRelease.textEncoderFile: NFKModelPrecisionFloat32],
                                           streamedStages: ["high_noise_model", "low_noise_model"], halvesSteps: true)],
        // Wan 2.2 S2V widens umT5 where the budget holds it, widens the transformer to float32, streams the blocks of
        // a transformer it cannot hold, or packs the blocks' linear layers to 2 to 8 bits.
        "wan-s2v": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                      defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true,
                                      widenedStages: [NFKMLXWanOriginalRelease.textEncoderFile: NFKModelPrecisionFloat32],
                                      streamedStages: [""], halvesSteps: true)],
        // Self-Forcing widens umT5 where the budget holds it or packs the blocks' linear layers to 2 to 8 bits; its
        // generator holds its stored float32 whole, since the layer stream reads no pickle archive.
        "self-forcing": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint], defaultPrecision: NFKModelPrecisionCheckpoint,
                                           quantizes: true,
                                           widenedStages: [NFKMLXWanOriginalRelease.textEncoderFile: NFKModelPrecisionFloat32])],
        // Krea Realtime widens umT5 where the budget holds it, widens the transformer to float32, streams the blocks of
        // a transformer it cannot hold, or packs the blocks' linear layers to 2 to 8 bits.
        "krea-realtime": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                            defaultPrecision: NFKModelPrecisionCheckpoint, precisionStage: "transformer",
                                            quantizes: true, widenedStages: ["text_encoder": NFKModelPrecisionFloat32],
                                            streamedStages: ["transformer"])],
        // Wan-Dancer widens umT5 where the budget holds it, streams the blocks of a transformer it cannot hold, or
        // packs the blocks' linear layers to 2 to 8 bits.
        "wan-dancer": [NFKMLXLoadProfile(precisions: [NFKModelPrecisionCheckpoint, NFKModelPrecisionFloat32],
                                         defaultPrecision: NFKModelPrecisionCheckpoint, quantizes: true,
                                         widenedStages: [NFKMLXWanOriginalRelease.textEncoderFile: NFKModelPrecisionFloat32],
                                         streamedStages: [NFKMLXWanDancerGenerator.stageFiles.global,
                                                          NFKMLXWanDancerGenerator.stageFiles.local], halvesSteps: true)],
        "minimax-music": [.diffusionPipeline()],
        "stable-audio": [.diffusionPipeline()],
    ]
}

/// The load options, memory model, and presets a profile writes for one entry.
struct NFKMLXLoadDeclaration {
    var options: [NFKModelOption] = []
    var memory: NFKModelMemoryModel? = nil
    /// The load-option keys the entry's registered factory reads.
    var consumes: [String] = []
    var presets: [NFKModelPreset] = []
}

/// One draft model a decoder takes: a smaller model of its family with its vocabulary.
struct NFKMLXDraftChoice {
    let identifier: String
    let title: String
}

extension NFKMLXLoadProfile {

    /// The options, memory model, and presets for `entry`.
    ///
    /// - Parameters:
    ///   - stagePrecisions: each stage's precision from the load plan, read by a profile without a
    ///     precision option.
    ///   - maximumContextLength: the least of the variants' `max_position_embeddings`, the context
    ///     option's maximum.
    ///   - drafts: the draft models the entry takes, empty for none.
    func declaration(for entry: NFKMLXCatalogEntry, stagePrecisions: [String: String], maximumContextLength: Int?,
                     drafts: [NFKMLXDraftChoice]) -> NFKMLXLoadDeclaration {
        var declaration = NFKMLXLoadDeclaration()
        let residency = entry.residencies.count > 1
        if residency {
            declaration.options.append(Self.residencyOption(entry.residencies))
        }
        let precision = precisions.count > 1
        if precision {
            declaration.options.append(precisionOption())
        }
        if quantizes {
            declaration.options.append(Self.bitsOption(NFKModelLoadOptionQuantizationBits, title: "Weight quantization",
                                                       help: "Packs the decoder's weights to 2 to 8 bits in groups of 64 as it loads. Every width approximates the published weights, and fewer bits hold less memory and lose more precision."))
        }
        let context = contextLength != nil
        if let contextLength {
            declaration.options += Self.cacheOptions(contextLength: contextLength, maximum: maximumContextLength)
        }
        let drafting = self.drafts && !drafts.isEmpty
        if drafting {
            declaration.options += Self.draftOptions(drafts)
        }
        let adapters = !entry.adapterBases.isEmpty
        if adapters {
            declaration.options.append(Self.adaptersOption())
        }
        declaration.consumes = declaration.options.map(\.key)
        let fixedPrecisions = precision && precisionStage == nil ? [:]
            : stagePrecisions.filter { $0.value != NFKModelPrecisionCheckpoint && $0.key != precisionStage }
        if residency || precision || quantizes || context || drafting || adapters || !fixedPrecisions.isEmpty {
            declaration.memory = NFKModelMemoryModel(
                precisionOptionKey: precision ? NFKModelLoadOptionPrecision : nil,
                quantizationBitsOptionKey: quantizes ? NFKModelLoadOptionQuantizationBits : nil,
                quantizationGroupSizeOptionKey: nil,
                contextLengthOptionKey: context ? NFKModelLoadOptionContextLength : nil,
                cacheBitsOptionKey: context ? NFKModelLoadOptionCacheBits : nil,
                cacheGroupSizeOptionKey: context ? NFKModelLoadOptionCacheGroupSize : nil,
                draftOptionKey: drafting ? NFKModelLoadOptionDraftModel : nil,
                draftBitsOptionKey: drafting ? NFKModelLoadOptionDraftBits : nil,
                residencyOptionKey: residency ? NFKModelLoadOptionResidency : nil,
                adaptersOptionKey: adapters ? NFKModelLoadOptionAdapters : nil,
                cacheStage: nil, draftStage: nil, adapterStage: nil, stagePrecisions: fixedPrecisions,
                fallbackPrecision: precision ? fallbackPrecision : nil,
                // The decoder loaders pack a quantized load's layers as they read them and hold every layer.
                quantizationHoldsEveryLayer: quantizes && stageIdentifier == "decoder", extensions: nil)
        }
        declaration.presets = presets(for: entry, options: declaration.options)
        return declaration
    }

    // MARK: Options

    private static let loadGroup = "Loading"
    private static let cacheGroup = "Cache"

    private static func loadOption(_ key: String, kind: String, title: String, help: String, defaultValue: Any?,
                                   minimum: NSNumber? = nil, maximum: NSNumber? = nil, step: NSNumber? = nil,
                                   choices: [(value: Any, title: String)] = [], group: String = loadGroup,
                                   property: String? = nil) -> NFKModelOption {
        NFKModelOption(key: key, kind: kind, title: title, help: help, defaultValue: defaultValue, minimum: minimum,
                       maximum: maximum, step: step,
                       choices: choices.map { NFKModelOptionChoice(value: $0.value, title: $0.title) },
                       stage: NFKModelOptionStageLoad, group: group, requirements: nil, propertyKeyPath: property,
                       memoryBytesPerUnit: nil, extensions: nil)
    }

    /// The residency choices: `automatic`, the default, and each residency the entry supports.
    static func residencyOption(_ residencies: [String]) -> NFKModelOption {
        let titles = [NFKModelResidencyResident: "Resident", NFKModelResidencyStaged: "Staged",
                      NFKModelResidencyPaged: "Paged", NFKModelResidencyStreamed: "Streamed"]
        let choices = [(value: NFKModelResidencyAutomatic as Any, title: "Automatic")]
            + residencies.compactMap { residency in titles[residency].map { (value: residency as Any, title: $0) } }
        return loadOption(NFKModelLoadOptionResidency, kind: NFKModelOptionKindChoice, title: "Residency",
                          help: "How the model holds its weights. Automatic holds every stage where the stages fit this Mac, and otherwise pages, streams, or stages them.",
                          defaultValue: NFKModelResidencyAutomatic, choices: choices)
    }

    private func precisionOption() -> NFKModelOption {
        let titles = [NFKModelPrecisionCheckpoint: "As published", NFKModelPrecisionFloat32: "Float32",
                      NFKModelPrecisionFloat16: "Float16", NFKModelPrecisionBFloat16: "BFloat16"]
        let help = precisionStage.map { "The precision the \($0) loads at. As published keeps its own weights; another choice converts them as it loads. The other stages load as their parity records were measured." }
            ?? "The precision the weights load at. As published keeps the release's own weights; another choice converts them as they load."
        return Self.loadOption(NFKModelLoadOptionPrecision, kind: NFKModelOptionKindChoice, title: "Precision",
                               help: help,
                               defaultValue: defaultPrecision,
                               choices: precisions.map { (value: $0 as Any, title: titles[$0] ?? $0) },
                               property: precisionProperty)
    }

    /// The widths a weight, cache, or draft quantization packs to, widest first.
    static let bitWidths = [8, 6, 5, 4, 3, 2]

    /// A bit-width choice of none and each of ``bitWidths``, none the default.
    private static func bitsOption(_ key: String, title: String, help: String, group: String = loadGroup) -> NFKModelOption {
        loadOption(key, kind: NFKModelOptionKindChoice, title: title, help: help, defaultValue: 0,
                   choices: [(0, "None")] + bitWidths.map { ($0, "\($0)-bit") }, group: group)
    }

    /// The context length and the key-value cache's quantization, which a request may override.
    private static func cacheOptions(contextLength: Int, maximum: Int?) -> [NFKModelOption] {
        let defaultLength = maximum.map { min(contextLength, $0) } ?? contextLength
        return [
            loadOption(NFKModelLoadOptionContextLength, kind: NFKModelOptionKindInteger, title: "Context length",
                       help: "The positions the key-value cache holds by default. A request may set a shorter or longer window up to the maximum.",
                       defaultValue: defaultLength, minimum: 256, maximum: maximum.map(NSNumber.init(value:)), step: 256,
                       group: cacheGroup),
            bitsOption(NFKModelLoadOptionCacheBits, title: "Cache quantization",
                       help: "Stores the key-value cache quantized to 2 to 8 bits by default. A request may override it.",
                       group: cacheGroup),
            loadOption(NFKModelLoadOptionCacheGroupSize, kind: NFKModelOptionKindChoice, title: "Cache group size",
                       help: "The elements that share one scale and bias in a quantized key-value cache. A request may override it.",
                       defaultValue: 64, choices: [(32, "32"), (64, "64"), (128, "128")], group: cacheGroup),
        ]
    }

    /// The adapters held beside the weights, none by default.
    private static func adaptersOption() -> NFKModelOption {
        loadOption(NFKModelLoadOptionAdapters, kind: NFKModelOptionKindJSON, title: "Adapters",
                   help: "LoRA adapters held beside the weights, in order: an array of {path, strength}, each path a safetensors file and strength 1 as trained. The adapters stack, and a request changes their strengths through adapterStrengths without a reload.",
                   defaultValue: nil)
    }

    /// The draft model, none by default, and its weight quantization.
    private static func draftOptions(_ drafts: [NFKMLXDraftChoice]) -> [NFKModelOption] {
        [
            loadOption(NFKModelLoadOptionDraftModel, kind: NFKModelOptionKindModelReference, title: "Draft model",
                       help: "A smaller model of the same family and vocabulary that proposes tokens for speculative decoding. None decodes without one.",
                       defaultValue: nil, choices: drafts.map { (value: $0.identifier as Any, title: $0.title) }),
            bitsOption(NFKModelLoadOptionDraftBits, title: "Draft quantization",
                       help: "Packs the draft model's weights to 2 to 8 bits as it loads. Every width approximates the published weights."),
        ]
    }

    // MARK: Presets

    /// The suggested presets: `fast` where a decoder quantizes its weights and its cache or a generator
    /// halves its steps, and `precise` where float32 is a precision choice other than the default.
    private func presets(for entry: NFKMLXCatalogEntry, options: [NFKModelOption]) -> [NFKModelPreset] {
        let keys = Set(options.map(\.key))
        var presets = [NFKModelPreset]()
        if keys.isSuperset(of: [NFKModelLoadOptionQuantizationBits, NFKModelLoadOptionCacheBits]) {
            presets.append(NFKModelPreset(identifier: "fast", title: "Fast",
                                          help: "4-bit weights and an 8-bit key-value cache, the least memory. Both are approximations of the published weights.",
                                          baseModelIdentifier: nil,
                                          loadOptions: [NFKModelLoadOptionQuantizationBits: 4, NFKModelLoadOptionCacheBits: 8],
                                          requestDefaults: nil, suggested: true, extensions: nil))
        }
        if halvesSteps, let steps = entry.parameters.first(where: { $0.key == NFKParameterSteps })?.defaultValue as? Int,
           steps >= 8 {
            presets.append(NFKModelPreset(identifier: "fast", title: "Fast",
                                          help: "Half the sampling steps, \(steps / 2) in place of \(steps): a faster result with less detail.",
                                          baseModelIdentifier: nil, loadOptions: nil,
                                          requestDefaults: [NFKParameterSteps: steps / 2], suggested: true,
                                          extensions: nil))
        }
        if precisions.contains(NFKModelPrecisionFloat32) && defaultPrecision != NFKModelPrecisionFloat32 {
            presets.append(NFKModelPreset(identifier: "precise", title: "Precise",
                                          help: "Loads the weights at float32, the precision the parity records were measured at.",
                                          baseModelIdentifier: nil,
                                          loadOptions: [NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32],
                                          requestDefaults: nil, suggested: true, extensions: nil))
        }
        return presets
    }
}

// MARK: - Draft models

extension NFKMLXCatalogEntry {

    /// The draft models each measured entry takes, by entry identifier: the entries of its family whose
    /// profile takes drafts, with its default variant's vocabulary size and a smaller parameter count.
    /// The rule is the core's `draftDescriptorsForVariant:inCatalog:`, limited to the decoders whose
    /// factory loads a draft.
    static func draftChoices(_ entries: [NFKMLXCatalogEntry]) -> [String: [NFKMLXDraftChoice]] {
        let decoders = entries.filter { NFKMLXLoadProfile.profile(for: $0)?.drafts == true }
        var choices = [String: [NFKMLXDraftChoice]]()
        for entry in decoders {
            guard let drafted = entry.defaultVariant, let vocabulary = drafted.memoryFacts?.vocabularySize,
                  let parameters = drafted.parameterCount else {
                continue
            }
            let drafts = decoders.compactMap { candidate -> (Int64, NFKMLXDraftChoice)? in
                guard candidate.identifier != entry.identifier, candidate.family == entry.family,
                      let variant = candidate.defaultVariant, variant.memoryFacts?.vocabularySize == vocabulary,
                      let candidateParameters = variant.parameterCount,
                      candidateParameters.int64Value < parameters.int64Value else {
                    return nil
                }
                return (candidateParameters.int64Value,
                        NFKMLXDraftChoice(identifier: candidate.identifier, title: candidate.displayName ?? candidate.identifier))
            }
            if !drafts.isEmpty {
                choices[entry.identifier] = drafts.sorted { $0.0 < $1.0 }.map(\.1)
            }
        }
        return choices
    }

    /// The variant a caller gets without choosing one.
    var defaultVariant: NFKModelVariant? {
        variants.first(where: \.isDefault) ?? variants.first
    }
}
