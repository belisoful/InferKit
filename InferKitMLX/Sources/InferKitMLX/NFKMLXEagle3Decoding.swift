//
//  NFKMLXEagle3Decoding.swift
//  InferKitMLX
//
//  Draft-and-verify generation with an EAGLE-3 draft, which proposes from the target's own hidden states.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXRandom

public extension NFKMLXLanguageNet {

    /// Generates with an EAGLE-3 `draft` proposing ``NFKMLXGenerationOptions/draftTokens`` tokens per round,
    /// which this model verifies in a single forward pass.
    ///
    /// @discussion Each pass of this model also hands the draft the residual stream entering three of its
    /// layers (``NFKMLXEagle3Configuration/auxiliaryLayers(targetLayerCount:)``). A round opens with one draft
    /// pass over every position this model scored since the last round, which gives the first proposal; each
    /// later proposal is one draft step over the previous one, reading the draft's own output state. This
    /// model then scores the newest token and every proposal in one pass, keeps the leading proposals it
    /// agrees with, and adds its own token after them. The draft's cache drops the positions it proposed, and
    /// the next round's opening pass replays the kept ones with this model's states.
    ///
    /// The output is the sequence plain decoding produces: at temperature 0 every kept token is this model's
    /// own argmax, so the run is token-for-token identical to ``generate(prompt:options:promptCache:onToken:)``,
    /// and above 0 the rejection scheme of ``generate(prompt:options:draft:promptCache:report:onToken:)``
    /// keeps the distribution this model's own. A prompt cache's shared prefix carries no states for the
    /// draft, so the draft attends only over the positions this run scores, which lowers its acceptance and
    /// leaves the output unchanged.
    func generate(prompt: [Int], options: NFKMLXGenerationOptions = NFKMLXGenerationOptions(),
                  eagleDraft draft: NFKMLXEagle3Draft, promptCache: NFKMLXPromptCache? = nil,
                  report: inout NFKMLXSpeculativeReport,
                  onToken: ((Int) -> Bool)? = nil) -> [Int] {
        guard !prompt.isEmpty, options.maxTokens > 0 else { return [] }
        if let seed = options.seed { MLXRandom.seed(seed) }
        let proposalsPerRound = Swift.max(options.draftTokens, 1)
        let auxiliaryLayers = draft.configuration.auxiliaryLayers(targetLayerCount: configuration.layerCount)

        let (cache, tail) = startingCache(for: prompt, options: options, promptCache: promptCache)
        let (promptLogits, promptStates) = prefill(tail, cache: cache, chunkSize: options.prefillChunkSize,
                                                   capturing: auxiliaryLayers)
        promptCache?.record(tail)
        let draftCache = draft.makeCache(window: options.contextWindow)

        let penalty = NFKMLXRepetitionPenalty(options.repetitionPenalty, prompt: prompt)
        var produced = [Int]()
        func emit(_ token: Int) -> Bool {
            // A failed evaluation samples as token 0.
            guard !NFKMLXErrorScope.hasFailed, produced.count < options.maxTokens,
                  !options.stopTokens.contains(token) else {
                return false
            }
            produced.append(token)
            penalty?.append(token)
            return onToken?(token) ?? true
        }

        guard !streamFailed, let promptStates else { return produced }
        let first = promptLogits[0, -1]
        var next = NFKMLXLanguageNet.sample(penalty?.penalized(first) ?? first, options: options)
        guard emit(next) else { return produced }

        // The positions this model scored that the draft has not yet read: their tokens shifted by one (the
        // token each position predicted) and their states.
        var pendingTokens = Array(tail.dropFirst()) + [next]
        var pendingStates = promptStates

        while produced.count < options.maxTokens {
            var proposals = [Int]()
            var proposalDistributions = [MLXArray]()
            var (draftLogits, carried) = catchUp(draft, tokens: pendingTokens, states: pendingStates, cache: draftCache,
                                            chunkSize: options.prefillChunkSize)
            while true {
                let row = draftLogits[0, -1]
                let token: Int
                let penalized = penalty?.penalized(draft.targetLogits(ofDraftLogits: row), after: proposals)
                if options.temperature > 0 {
                    let distribution = NFKMLXLanguageNet.probabilities(
                        of: penalized ?? draft.targetLogits(ofDraftLogits: row), options: options)
                    proposalDistributions.append(distribution)
                    token = MLXRandom.categorical(log(distribution)).item(Int.self)
                } else if let penalized {
                    token = penalized.argMax().item(Int.self)
                } else {
                    token = draft.targetToken(ofDraftLogits: row)
                }
                proposals.append(token)
                guard proposals.count < proposalsPerRound else { break }
                (draftLogits, carried) = draft(tokens: MLXArray([Int32(token)]).reshaped([1, 1]),
                                          states: carried[0..., (-1)...], cache: draftCache)
            }

            // Row j predicts the token after the j-th input, so row j judges proposal j and the last row
            // gives the token after the final proposal.
            let batch = [next] + proposals
            let pass = hiddenStates(fromEmbeddings: embed(MLXArray(batch.map { Int32($0) }).reshaped([1, batch.count])),
                                    cache: cache, capturing: auxiliaryLayers)
            var rows = logits(fromHidden: pass.hidden)[0]
            promptCache?.record(batch)
            guard !streamFailed else { return produced }
            rows = penalty?.penalized(rows: rows, proposals: proposals) ?? rows

            let (accepted, following) = options.temperature > 0
                ? NFKMLXLanguageNet.verifyBySampling(rows: rows, proposals: proposals,
                                                     proposalDistributions: proposalDistributions, options: options)
                : NFKMLXLanguageNet.verifyGreedily(rows: rows, proposals: proposals)
            report.rounds += 1
            report.proposed += proposals.count
            report.accepted += accepted

            let rejected = proposals.count - accepted
            if let promptCache {
                promptCache.rollback(by: rejected)
            } else {
                cache.rollback(by: rejected)
            }
            // The draft keeps only the positions this model's states back; the ones it proposed from its own
            // states replay in the next round's opening pass.
            _ = draftCache.rollback(by: proposals.count - 1)
            pendingTokens = Array(proposals.prefix(accepted)) + [following]
            pendingStates = concatenated(pass.captured, axis: -1)[0..., 0 ..< (accepted + 1)]

            for token in proposals.prefix(accepted) {
                guard emit(token) else { return produced }
            }
            guard emit(following) else { return produced }
            next = following
        }
        return produced
    }

    /// The draft's pass over the positions this model scored since its last round, in passes of at most
    /// `chunkSize` positions (``NFKMLXEagle3Draft/catchUpChunk`` where nil), returning the last pass.
    private func catchUp(_ draft: NFKMLXEagle3Draft, tokens: [Int], states: MLXArray, cache: NFKMLXKeyValueCache,
                         chunkSize: Int?) -> (logits: MLXArray, carried: MLXArray) {
        let limit = chunkSize.flatMap { $0 > 0 ? $0 : nil } ?? NFKMLXEagle3Draft.catchUpChunk
        var start = 0
        var pass: (logits: MLXArray, carried: MLXArray)
        repeat {
            let end = Swift.min(start + limit, tokens.count)
            pass = draft(tokens: MLXArray(tokens[start ..< end].map { Int32($0) }).reshaped([1, end - start]),
                         states: states[0..., start ..< end], cache: cache)
            start = end
            if start < tokens.count {
                eval(pass.carried)
            }
        } while start < tokens.count
        return pass
    }
}

extension NFKMLXEagle3Draft {
    /// The most positions one catch-up pass of the draft runs when the options set no chunk size.
    static let catchUpChunk = 512
}
