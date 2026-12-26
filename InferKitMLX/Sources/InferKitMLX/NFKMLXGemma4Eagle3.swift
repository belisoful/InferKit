//
//  NFKMLXGemma4Eagle3.swift
//  InferKitMLX
//
//  A Gemma 4 text decoder drafted by an EAGLE-3 draft, which reads the residual stream entering three of the
//  decoder's layers at every position the decoder scores.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

/// An EAGLE-3 draft beside the Gemma 4 text decoder whose states it reads.
struct NFKGemmaEagleDraft {
    let draft: NFKMLXEagle3Draft
    let net: NFKMLXGemmaNet

    /// Up to `limit` tokens after `prompt`, sampled as `sampling` says, with the draft proposing `proposals`
    /// tokens a round that one pass of the decoder through its cache verifies.
    ///
    /// @discussion The rounds are ``NFKMLXLanguageNet/generate(prompt:options:eagleDraft:promptCache:report:onToken:)``'s.
    /// The prompt prefills the decoder's cache in passes bounded as ``NFKGemmaCachedGeneration`` bounds them, each
    /// handing the draft its states. Rejected proposals roll back out of the decoder's cache. `verify` runs after
    /// every pass and throws a streamed layer's failed read. `onToken` sees each kept token, and its false ends
    /// the run. At temperature 0 the reply is the decoder's greedy reply.
    func generate(prompt: [Int], verify: () throws -> Void, proposals: Int, sampling: NFKMLXStepSampling, limit: Int,
                  seed: UInt64?, stops: Set<Int>, report: inout NFKMLXSpeculativeReport,
                  onToken: ((Int) -> Bool)? = nil) throws -> [Int] {
        guard !prompt.isEmpty, limit > 0 else { return [] }
        var options = sampling.generationOptions
        options.maxTokens = limit
        options.seed = seed
        options.stopTokens = stops
        options.draftTokens = proposals
        let c = net.configuration
        let layers = draft.configuration.auxiliaryLayers(targetLayerCount: c.layerCount)
        let cache = net.makeCache()
        guard cache.loopedDepth == nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "an EAGLE-3 draft reads the stock stack it was trained beside; it drafts for no looped depth")
        }
        let storingKinds = Array(c.layerTypes.prefix(c.firstSharedLayer))
        func input(_ tokens: ArraySlice<Int>) -> MLXArray {
            MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])
        }

        return try NFKEagle3Rounds.generate(
            prompt: prompt, draft: draft, options: options, report: &report, onToken: onToken,
            prefill: {
                var start = 0
                var row: MLXArray?
                var states = [MLXArray]()
                repeat {
                    var length = Swift.min(prompt.count - start, NFKMLXLanguageNet.defaultPrefillChunk)
                    while length > 1 && c.headCount * length * (cache.offset + length) * 4 > NFKMLXLanguageNet.prefillScoreBudget {
                        length = (length + 1) / 2
                    }
                    let pass = net.capturedPass(input(prompt[start ..< start + length]), cache: cache, capturing: layers,
                                                lastPositionOnly: true)
                    eval(pass.logits, pass.states)
                    try verify()
                    row = pass.logits[0, -1]
                    states.append(pass.states)
                    start += length
                } while start < prompt.count && !NFKMLXErrorScope.hasFailed
                guard let row, !NFKMLXErrorScope.hasFailed else { return nil }
                return (row, prompt, concatenated(states, axis: 1))
            },
            pass: { batch in
                let pass = net.capturedPass(input(batch[...]), cache: cache, capturing: layers, lastPositionOnly: false)
                eval(pass.logits, pass.states)
                try verify()
                return (pass.logits[0], pass.states)
            },
            rollback: { rejected in
                guard cache.rollback(by: rejected, kinds: storingKinds) else {
                    throw NFKMLXError.unsupportedConfiguration(
                        "the cache could not roll back \(rejected) rejected proposals")
                }
                return true
            })
    }
}

extension NFKMLXGemmaLanguage {

    /// The release with the EAGLE-3 draft at `draftDirectoryURL` beside it, the draft at its release's own
    /// precision and the release held as `residency` plans it against what the draft leaves of the working set.
    static func eagleBackend(directoryURL: URL, draftDirectoryURL: URL, precision: NFKMLXWeightPrecision,
                             residency: NFKMLXResidency, tokenizer: NFKMLXGemmaTokenizer,
                             adapters: [(url: URL, strength: Float)]) throws -> NFKMLXGemmaBackend {
        let draftBytes = try NFKMLXEagle3Draft.releaseBytes(at: draftDirectoryURL, precision: .checkpoint)
        let budget = NFKMLXResidencyBudget.current()
        let decoder = try textDecoder(directoryURL: directoryURL, precision: precision, residency: residency, streams: true,
                                      budget: budget > 0 ? Swift.max(budget - draftBytes, 1) : 0, reserving: draftBytes)
        guard let net = decoder.module as? NFKMLXGemmaNet else {
            throw NFKMLXError.unsupportedConfiguration(
                "an EAGLE-3 draft reads the states of a Gemma 4 text decoder; this release's decoder is the unified one")
        }
        let draft = try NFKMLXEagle3Draft.load(directoryURL: draftDirectoryURL, precision: .checkpoint)
        try draft.verifyFits(vocabularySize: decoder.vocabularySize, hiddenSize: decoder.hiddenSize,
                             layerCount: net.configuration.layerCount)
        let backend = NFKMLXGemmaBackend(logits: decoder.logits, tokenizer: tokenizer, identifier: gemmaModelName,
                                         expertStore: decoder.expertStore, layerStream: decoder.layerStream,
                                         modules: [decoder.module], releaseDirectoryURL: directoryURL,
                                         cached: decoder.cached, eagle: NFKGemmaEagleDraft(draft: draft, net: net))
        backend.adapterStrengths = try holdAdapters(adapters, in: decoder.module, layerStream: decoder.layerStream)
        return backend
    }
}
