//
//  NFKMLXEagle3Draft.swift
//  InferKitMLX
//
//  An EAGLE-3 draft: a few decoder layers that propose tokens from the target model's own hidden states.
//  The target hands over the residual stream entering three of its layers at every position it scores;
//  a projection folds the three into one state, and the draft's first layer attends over that state beside
//  the embedding of the token that followed it. Later proposals feed the draft its own output state.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN

/// The geometry of an EAGLE-3 draft release.
///
/// @discussion Two layouts carry it. The speculators layout (`Eagle3Speculator`, `Eagle3DraftModel`) nests
/// the layer geometry under `transformer_layer_config` and keeps the draft's own options at the top level.
/// The EAGLE layout (`LlamaForCausalLMEagle3`, `Eagle3LlamaForCausalLM`) is one flat Llama configuration
/// with the draft's options beside it.
public struct NFKMLXEagle3Configuration: Sendable {
    /// The draft's layer geometry. Its vocabulary is the target's, which the embedding covers.
    public var layer: NFKMLXLanguageConfiguration
    /// The tokens the draft's output projection scores, a subset of the target's vocabulary.
    public var draftVocabularySize: Int
    /// The width of each target hidden state the projection reads.
    public var targetHiddenSize: Int
    /// The target layers whose input states the draft reads, or nil for the default the release was trained
    /// with: layers 2, L/2, and L − 3 of an L-layer target.
    public var auxiliaryLayers: [Int]?
    /// Whether the first layer's residual is the normalized hidden state rather than the raw one.
    public var normBeforeResidual: Bool
    /// Whether one norm over the concatenated target states runs before the projection.
    public var normBeforeFusion: Bool
    /// Whether each target state is normalized on its own before the projection.
    public var normsEachFusedState: Bool
    /// Whether the state a draft step hands the next is the normalized output rather than the residual stream.
    public var carriesNormalizedState: Bool
    /// The proposals a round makes that the release was trained and published with, or nil where it names none.
    public var proposalsPerRound: Int?
    /// The token a P-EAGLE draft reads at each position it drafts in parallel (`ptd_token_id`, `mask_token_id`),
    /// or nil for a draft that proposes one token a step.
    public var parallelDraftToken: Int? = nil

    /// The target layers whose input states a draft over an `targetLayerCount`-layer target reads.
    public func auxiliaryLayers(targetLayerCount: Int) -> [Int] {
        auxiliaryLayers ?? [2, targetLayerCount / 2, targetLayerCount - 3]
    }
}

/// The first layer of an EAGLE-3 draft: attention over the token's embedding beside the incoming state.
final class NFKEagle3FirstLayer: Module {
    @ModuleInfo(key: "self_attn") var attention: NFKLMAttention
    @ModuleInfo(key: "mlp") var feedForward: NFKLMMLP
    @ModuleInfo(key: "input_layernorm") var embeddingNorm: RMSNorm
    @ModuleInfo(key: "hidden_norm") var hiddenNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var feedForwardNorm: RMSNorm

    let normBeforeResidual: Bool

    init(_ c: NFKMLXLanguageConfiguration, normBeforeResidual: Bool) {
        self.normBeforeResidual = normBeforeResidual
        _attention.wrappedValue = NFKLMAttention(c, layer: 0, inputWidth: 2 * c.hiddenSize)
        _feedForward.wrappedValue = NFKLMMLP.make(c, layer: 0)
        _embeddingNorm.wrappedValue = NFKLMFloat32WeightRMSNorm.make(c)
        _hiddenNorm.wrappedValue = NFKLMFloat32WeightRMSNorm.make(c)
        _feedForwardNorm.wrappedValue = NFKLMFloat32WeightRMSNorm.make(c)
        super.init()
    }

    func callAsFunction(embeddings: MLXArray, hidden: MLXArray, mask: MLXArray?,
                        cache: NFKMLXKeyValueCache) -> MLXArray {
        callAsFunction(embeddings: embeddings, hidden: hidden) { attention, input in
            attention(input, mask: mask, cache: cache, layer: 0, maskIsCausal: true)
        }
    }

    /// The layer with `attend` computing its attention over the concatenated input, as a pass with its own
    /// key arrangement needs.
    func callAsFunction(embeddings: MLXArray, hidden: MLXArray,
                        attend: (NFKLMAttention, MLXArray) -> MLXArray) -> MLXArray {
        let normalized = hiddenNorm(hidden)
        let residual = normBeforeResidual ? normalized : hidden
        let input = concatenated([embeddingNorm(embeddings), normalized], axis: -1)
        let attended = residual + attend(attention, input)
        return attended + feedForward(feedForwardNorm(attended))
    }
}

/// The draft-to-target token map, held outside the module's parameters.
final class NFKEagle3VocabularyMap: @unchecked Sendable {
    /// The target id of each draft id, `[draftVocabulary]` int32.
    let targetIds: MLXArray
    /// Each target id's draft id, or −1 where the draft vocabulary lacks it, `[targetVocabulary]` int32.
    let draftIds: MLXArray

    init(targetIds: [Int32], targetVocabularySize: Int) {
        var draftIds = [Int32](repeating: -1, count: targetVocabularySize)
        for (draft, target) in targetIds.enumerated() where Int(target) < targetVocabularySize {
            draftIds[Int(target)] = Int32(draft)
        }
        self.targetIds = MLXArray(targetIds)
        self.draftIds = MLXArray(draftIds)
    }
}

/// An EAGLE-3 draft model, which proposes a target model's next tokens from that model's hidden states.
///
/// @discussion A draft step at position t reads the embedding of the token at t + 1 beside a state for
/// position t and predicts the token at t + 2. For a position the target has scored, the state is the
/// projection (`fc`) of the target's residual stream entering its ``NFKMLXEagle3Configuration/auxiliaryLayers(targetLayerCount:)``,
/// concatenated. For a position only the draft has seen, the state is the draft's own output there. The
/// output projection scores the draft vocabulary, and `targetToken(ofDraftLogits:)` maps its choice to the
/// target's id. ``NFKMLXLanguageNet/generate(prompt:options:eagleDraft:promptCache:report:onToken:)`` runs it.
///
/// A P-EAGLE draft (``NFKMLXEagle3Configuration/parallelDraftToken``) proposes a round's tokens in one pass:
/// after the positions the target scored, each further position reads the parallel-drafting token beside the
/// learned state `mask_hidden` in place of the target's states, and predicts one token further ahead.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXEagle3Draft: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding?
    @ModuleInfo(key: "fc") var fusion: Linear
    @ModuleInfo(key: "input_norm") var fusionNorm: RMSNorm?
    @ModuleInfo(key: "fc_norm") var fusedStateNorms: [RMSNorm]?
    @ModuleInfo(key: "first_layer") var firstLayer: NFKEagle3FirstLayer
    @ModuleInfo(key: "layers") var layers: [NFKLMBlock]
    @ModuleInfo(key: "norm") var norm: RMSNorm
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    @ParameterInfo(key: "mask_hidden") var maskHidden: MLXArray?

    /// The geometry the draft was built at.
    public let configuration: NFKMLXEagle3Configuration
    let vocabulary: NFKEagle3VocabularyMap
    /// The target's embedding, which a release without its own reads in place of `embed_tokens`.
    var sharedEmbedding: Embedding?
    /// The release's `config.json`, which ``save(to:dtype:)`` writes back.
    var releaseConfiguration = Data()
    /// The key prefix the release stores the first layer under: `layers.0.` or the EAGLE layout's `midlayer.`.
    var firstLayerReleasePrefix = "layers.0."

    /// Builds a draft at `configuration` with an identity vocabulary map, or `targetIds` mapping each draft
    /// id to the target's. `ownsEmbedding` false leaves the embedding to the target's (``shareEmbedding(of:)``).
    init(_ configuration: NFKMLXEagle3Configuration, targetIds: [Int32]? = nil, ownsEmbedding: Bool = true) {
        self.configuration = configuration
        let c = configuration.layer
        vocabulary = NFKEagle3VocabularyMap(
            targetIds: targetIds ?? (0 ..< configuration.draftVocabularySize).map { Int32($0) },
            targetVocabularySize: c.vocabularySize)
        let fusedWidth = 3 * configuration.targetHiddenSize
        _embedTokens.wrappedValue = ownsEmbedding
            ? Embedding(embeddingCount: c.vocabularySize, dimensions: c.hiddenSize) : nil
        _fusion.wrappedValue = NFKTrainingLinear(fusedWidth, c.hiddenSize, bias: false)
        _fusionNorm.wrappedValue = configuration.normBeforeFusion
            ? RMSNorm(dimensions: fusedWidth, eps: c.rmsEpsilon) : nil
        _fusedStateNorms.wrappedValue = configuration.normsEachFusedState
            ? (0 ..< 3).map { _ in RMSNorm(dimensions: configuration.targetHiddenSize, eps: c.rmsEpsilon) } : nil
        _firstLayer.wrappedValue = NFKEagle3FirstLayer(c, normBeforeResidual: configuration.normBeforeResidual)
        _layers.wrappedValue = (1 ..< max(c.layerCount, 1)).map { NFKLMBlock(c, layer: $0) }
        _norm.wrappedValue = NFKLMFloat32WeightRMSNorm.make(c)
        _lmHead.wrappedValue = NFKTrainingLinear(c.hiddenSize, configuration.draftVocabularySize, bias: false)
        _maskHidden.wrappedValue = configuration.parallelDraftToken == nil ? nil : MLXArray.zeros([1, 1, fusedWidth])
        super.init()
    }

    /// How many layers the draft runs, each with its own key-value cache rows.
    public var layerCount: Int { 1 + layers.count }

    /// Reads the target's embedding in place of a draft embedding the release does not carry.
    func shareEmbedding(of target: NFKMLXLanguageNet) {
        sharedEmbedding = target.model.embedTokens
    }

    /// A key-value cache for the draft's layers.
    func makeCache(window: Int?) -> NFKMLXKeyValueCache {
        NFKMLXKeyValueCache(layerCount: layerCount, window: window)
    }

    /// The draft state for target states `[1, length, 3 · targetHidden]`, concatenated in the order of the
    /// auxiliary layers.
    func fused(_ states: MLXArray) -> MLXArray {
        var states = states.asType(fusion.weight.dtype)
        if let fusionNorm {
            states = fusionNorm(states)
        }
        if let fusedStateNorms {
            let width = configuration.targetHiddenSize
            states = concatenated(fusedStateNorms.enumerated().map { index, norm in
                norm(states[.ellipsis, (index * width) ..< ((index + 1) * width)])
            }, axis: -1)
        }
        return fusion(states)
    }

    /// One draft pass over `tokens` `[1, length]` (target ids) beside `states`, through `cache`.
    ///
    /// @discussion `states` is either the target's concatenated auxiliary states (`3 · targetHidden` wide),
    /// which the projection folds, or a state this draft carried out of its previous step (`hidden` wide).
    /// Returns the draft-vocabulary logits `[1, length, draftVocabulary]` and the state each position hands
    /// the next step.
    public func callAsFunction(tokens: MLXArray, states: MLXArray, cache: NFKMLXKeyValueCache)
        -> (logits: MLXArray, carried: MLXArray) {
        let length = tokens.dim(1)
        let embedding = embedTokens ?? sharedEmbedding
        precondition(embedding != nil, "an EAGLE-3 draft without its own embedding reads its target's")
        let embeddings = embedding!(tokens).asType(fusion.weight.dtype)
        let hidden = states.dim(-1) == configuration.layer.hiddenSize ? states.asType(fusion.weight.dtype) : fused(states)
        let mask: MLXArray? = length > 1 ? NFKMLXLanguageNet.causalMask(length, offset: cache.maskCacheLength) : nil
        var output = firstLayer(embeddings: embeddings, hidden: hidden, mask: mask, cache: cache)
        for (index, layer) in layers.enumerated() {
            output = layer(output, mask: mask, cache: cache, layer: index + 1, maskIsCausal: true)
        }
        cache.advance(by: length)
        let normalized = norm(output)
        return (lmHead(normalized), configuration.carriesNormalizedState ? normalized : output)
    }

    /// The tokens and target-wide states `[1, depths, 3 · targetHidden]` of `depths` positions a P-EAGLE draft
    /// drafts in parallel after the positions the target scored.
    func parallelInputs(depths: Int) -> (tokens: [Int], states: MLXArray) {
        precondition(configuration.parallelDraftToken != nil && maskHidden != nil, "a P-EAGLE draft drafts in parallel")
        let state = maskHidden!
        return ([Int](repeating: configuration.parallelDraftToken!, count: depths),
                MLX.broadcast(state, to: [1, depths, state.dim(-1)]))
    }

    /// The target id of the draft's most likely token in one row of draft logits.
    func targetToken(ofDraftLogits logits: MLXArray) -> Int {
        vocabulary.targetIds[logits.argMax()].item(Int.self)
    }

    /// One row of draft logits spread over the target vocabulary, negative infinity where the draft
    /// vocabulary lacks a token.
    func targetLogits(ofDraftLogits logits: MLXArray) -> MLXArray {
        let present = vocabulary.draftIds .>= 0
        let gathered = logits.take(MLX.maximum(vocabulary.draftIds, MLXArray(Int32(0))), axis: -1)
        return MLX.where(present, gathered, MLXArray(-Float.infinity).asType(logits.dtype))
    }
}

public extension NFKMLXEagle3Draft {

    /// The `config.json` architectures of an EAGLE-3 draft release.
    static let architectures: Set<String> = ["Eagle3Speculator", "Eagle3DraftModel", "LlamaForCausalLMEagle3",
                                             "Eagle3LlamaForCausalLM"]

    /// Whether the release at `directory` is an EAGLE-3 draft, a P-EAGLE draft included. Introduced in InferKit 0.4.0.
    static func isRelease(at directory: URL) -> Bool {
        guard let json = try? configurationJSON(at: directory) else { return false }
        if ["eagle3", "peagle"].contains(json["speculators_model_type"] as? String) {
            return true
        }
        // A P-EAGLE release in the EAGLE layout names a plain Llama architecture beside its drafting token.
        if json["ptd_token_id"] != nil, json["draft_vocab_size"] != nil {
            return true
        }
        let names = (json["architectures"] as? [String]) ?? []
        return names.contains(where: architectures.contains)
    }

    /// The geometry an EAGLE-3 release's `config.json` describes. Introduced in InferKit 0.4.0.
    static func configuration(fromJSON json: [String: Any]) throws -> NFKMLXEagle3Configuration {
        var layerJSON = (json["transformer_layer_config"] as? [String: Any]) ?? json
        layerJSON["architectures"] = nil
        layerJSON["ptd_token_id"] = nil
        let layer = try NFKMLXLanguage.configuration(fromJSON: layerJSON)
        func flag(_ key: String) -> Bool { (json[key] as? NSNumber)?.boolValue ?? false }
        let eagleOptions = json["eagle_config"] as? [String: Any]
        let auxiliary = (json["eagle_aux_hidden_state_layer_ids"] ?? eagleOptions?["eagle_aux_hidden_state_layer_ids"])
            as? [NSNumber]
        if let auxiliary, auxiliary.count != 3 {
            throw NFKMLXError.unsupportedConfiguration(
                "an EAGLE-3 draft reads three target states; this release names \(auxiliary.count)")
        }
        return NFKMLXEagle3Configuration(
            layer: layer,
            draftVocabularySize: (json["draft_vocab_size"] as? NSNumber)?.intValue ?? layer.vocabularySize,
            targetHiddenSize: (json["target_hidden_size"] as? NSNumber)?.intValue ?? layer.hiddenSize,
            auxiliaryLayers: auxiliary?.map(\.intValue),
            normBeforeResidual: flag("norm_before_residual"),
            normBeforeFusion: flag("norm_before_fc"),
            normsEachFusedState: flag("fc_norm"),
            carriesNormalizedState: flag("norm_output"),
            proposalsPerRound: proposalsPerRound(json),
            parallelDraftToken: ((json["ptd_token_id"] ?? json["mask_token_id"]) as? NSNumber)?.intValue)
    }

    /// The first proposal method's `speculative_tokens` under `speculators_config`, or nil.
    private static func proposalsPerRound(_ json: [String: Any]) -> Int? {
        let methods = (json["speculators_config"] as? [String: Any])?["proposal_methods"] as? [[String: Any]]
        return (methods?.first?["speculative_tokens"] as? NSNumber)?.intValue
    }

    /// Loads the EAGLE-3 draft at `directory` at `precision`. A release without its own embedding reads
    /// `target`'s, which it then requires. Introduced in InferKit 0.4.0.
    static func load(directoryURL directory: URL, precision: NFKMLXWeightPrecision = .checkpoint,
                     target: NFKMLXLanguageNet? = nil) throws -> NFKMLXEagle3Draft {
        let configuration = try configuration(fromJSON: try configurationJSON(at: directory))
        var storesMidlayer = false
        let arrays = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: precision,
                                                                 remap: { key in
            storesMidlayer = storesMidlayer || key.hasPrefix("midlayer.") || key.hasPrefix("model.midlayer.")
            return moduleKey(ofReleaseKey: key)
        })
        let offsets = try NFKMLXReleaseWeights.materializedArrays(inDirectory: directory, precision: .checkpoint,
                                                                  remap: { $0 == "d2t" ? $0 : nil })
        let ownsEmbedding = arrays.contains { $0.0 == "embed_tokens.weight" }
        guard ownsEmbedding || target != nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "this EAGLE-3 draft carries no embedding; load it beside its target, whose embedding it reads")
        }
        let targetIds = offsets.first.map { _, offset in
            zip(0..., offset.asType(.int64).asArray(Int64.self)).map { Int32($0 + Int($1)) }
        }
        let draft = NFKMLXEagle3Draft(configuration, targetIds: targetIds, ownsEmbedding: ownsEmbedding)
        // The target's embedding is shared after the release's weights apply, which the release does not cover.
        try NFKMLXWeights.apply(arrays, to: draft, verifyShapes: true)
        if let target, !ownsEmbedding {
            draft.shareEmbedding(of: target)
        }
        draft.releaseConfiguration = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        draft.firstLayerReleasePrefix = storesMidlayer ? "midlayer." : "layers.0."
        return draft
    }

    /// The bytes the release at `directory` holds at `precision`, read from its shard headers, less the
    /// vocabulary maps the draft keeps apart. Introduced in InferKit 0.4.0.
    static func releaseBytes(at directory: URL, precision: NFKMLXWeightPrecision) throws -> Int {
        try NFKMLXLayerStream.footprint(directory: directory, precision: precision,
                                        includes: { moduleKey(ofReleaseKey: $0) != nil }, layerOf: { _ in nil }).bytes
    }

    /// Throws where `target` is not the geometry the draft was trained for: a different vocabulary, a
    /// different hidden width, or fewer layers than the states the draft reads. Introduced in InferKit 0.4.0.
    func verifyFits(_ target: NFKMLXLanguageNet) throws {
        let model = target.configuration
        try verifyFits(vocabularySize: model.vocabularySize, hiddenSize: model.hiddenSize, layerCount: model.layerCount)
    }

    /// Throws where a target of `vocabularySize` tokens, `hiddenSize` wide with `layerCount` layers, is not the
    /// geometry the draft was trained for.
    func verifyFits(vocabularySize: Int, hiddenSize: Int, layerCount: Int) throws {
        guard configuration.layer.vocabularySize == vocabularySize else {
            throw NFKMLXError.unsupportedConfiguration(
                "the EAGLE-3 draft embeds \(configuration.layer.vocabularySize) tokens where the model's "
                + "vocabulary has \(vocabularySize); a draft must share the model's tokenizer")
        }
        guard configuration.targetHiddenSize == hiddenSize else {
            throw NFKMLXError.unsupportedConfiguration(
                "the EAGLE-3 draft reads states \(configuration.targetHiddenSize) wide where the model's are "
                + "\(hiddenSize); it was trained for a different model")
        }
        let layers = configuration.auxiliaryLayers(targetLayerCount: layerCount)
        guard layers.allSatisfy({ (0 ... layerCount).contains($0) }) else {
            throw NFKMLXError.unsupportedConfiguration(
                "the EAGLE-3 draft reads the states entering layers \(layers) of a model with \(layerCount) layers")
        }
    }

    /// The draft's module key for a release tensor: `midlayer.*` and `layers.0.*` are the first layer,
    /// `layers.N.*` the N-th later layer, and the vocabulary maps are read apart. A leading `model.` is
    /// dropped.
    static func moduleKey(ofReleaseKey key: String) -> String? {
        var key = key.hasPrefix("model.") ? String(key.dropFirst("model.".count)) : key
        if key == "t2d" || key == "d2t" {
            return nil
        }
        if key.hasPrefix("midlayer.") {
            return "first_layer." + key.dropFirst("midlayer.".count)
        }
        if let (layer, name) = NFKMLXLayerStream.layer(ofDecoderName: key) {
            key = layer == 0 ? "first_layer.\(name)" : "layers.\(layer - 1).\(name)"
        }
        return key
    }

    private static func configurationJSON(at directory: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NFKMLXError.unsupportedConfiguration("the draft's config.json is not an object")
        }
        return json
    }
}
