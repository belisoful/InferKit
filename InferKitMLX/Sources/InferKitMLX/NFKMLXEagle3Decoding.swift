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
    /// later proposal is one draft step over the previous one, reading the draft's own output state. A P-EAGLE
    /// draft (``NFKMLXEagle3Configuration/parallelDraftToken``) instead appends one position for each later
    /// proposal to that opening pass and reads every proposal from it. This model then scores the newest token
    /// and every proposal in one pass, keeps the leading proposals it agrees with, and adds its own token after
    /// them. The draft's cache drops the positions it proposed, and the next round's opening pass replays the
    /// kept ones with this model's states.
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
        let auxiliaryLayers = draft.configuration.auxiliaryLayers(targetLayerCount: configuration.layerCount)
        let (cache, tail) = startingCache(for: prompt, options: options, promptCache: promptCache)
        return NFKEagle3Rounds.generate(
            prompt: prompt, draft: draft, options: options, report: &report, onToken: onToken,
            prefill: {
                let (logits, states) = prefill(tail, cache: cache, chunkSize: options.prefillChunkSize,
                                               capturing: auxiliaryLayers)
                promptCache?.record(tail)
                guard !streamFailed, let states else { return nil }
                return (logits[0, -1], tail, states)
            },
            pass: { batch in
                let pass = hiddenStates(fromEmbeddings: embed(MLXArray(batch.map { Int32($0) }).reshaped([1, batch.count])),
                                        cache: cache, capturing: auxiliaryLayers)
                let rows = logits(fromHidden: pass.hidden)[0]
                promptCache?.record(batch)
                guard !streamFailed else { return nil }
                return (rows, concatenated(pass.captured, axis: -1))
            },
            rollback: { rejected in
                if let promptCache {
                    promptCache.rollback(by: rejected)
                } else {
                    cache.rollback(by: rejected)
                }
                return true
            })
    }
}

/// The rounds of draft-and-verify generation with an EAGLE-3 draft, over the passes of any target model that
/// hands the draft its auxiliary states.
enum NFKEagle3Rounds {

    /// Generates after `prompt` with `draft` proposing for the target whose passes the closures run.
    ///
    /// @discussion A repetition penalty (``NFKMLXGenerationOptions/repetitionPenalty``) applies over `prompt`, the
    /// kept tokens, and the proposals before each position, to the draft's proposals and to the target's rows.
    /// `prefill` runs the target over the prompt and returns the logits row after its last
    /// position, the tokens the pass scored (the prompt less a prefix a cache already held), and their
    /// auxiliary states `[1, scored, 3 · hidden]`, or nil where the pass failed. `pass` runs the target over
    /// tokens after the positions its cache holds and returns the logits rows `[length, vocabulary]` and the
    /// auxiliary states, or nil where the pass failed. `rollback` drops the target cache's last positions and
    /// returns false where it cannot. A failed pass or rollback ends the run with the tokens produced so far.
    static func generate(prompt: [Int], draft: NFKMLXEagle3Draft, options: NFKMLXGenerationOptions,
                         report: inout NFKMLXSpeculativeReport, onToken: ((Int) -> Bool)?,
                         prefill: () throws -> (row: MLXArray, scored: [Int], states: MLXArray)?,
                         pass: ([Int]) throws -> (rows: MLXArray, states: MLXArray)?,
                         rollback: (Int) throws -> Bool) rethrows -> [Int] {
        guard options.maxTokens > 0 else { return [] }
        if let seed = options.seed { MLXRandom.seed(seed) }
        let proposalsPerRound = Swift.max(options.draftTokens, 1)
        guard let opening = try prefill() else { return [] }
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

        let first = penalty?.penalized(opening.row) ?? opening.row
        var next = NFKMLXLanguageNet.sample(first, options: options)
        guard emit(next) else { return produced }

        // The positions the target scored that the draft has not yet read: their tokens shifted by one (the
        // token each position predicted) and their states.
        var pendingTokens = Array(opening.scored.dropFirst()) + [next]
        var pendingStates = opening.states

        while produced.count < options.maxTokens {
            let (proposals, distributions) = propose(draft, tokens: pendingTokens, states: pendingStates,
                                                     cache: draftCache, count: proposalsPerRound, options: options,
                                                     penalty: penalty)

            // Row j predicts the token after the j-th input, so row j judges proposal j and the last row
            // gives the token after the final proposal.
            guard let verified = try pass([next] + proposals) else { return produced }
            let rows = penalty?.penalized(rows: verified.rows, proposals: proposals) ?? verified.rows
            let (accepted, following) = options.temperature > 0
                ? NFKMLXLanguageNet.verifyBySampling(rows: rows, proposals: proposals,
                                                     proposalDistributions: distributions, options: options)
                : NFKMLXLanguageNet.verifyGreedily(rows: rows, proposals: proposals)
            report.rounds += 1
            report.proposed += proposals.count
            report.accepted += accepted

            guard try rollback(proposals.count - accepted) else { return produced }
            // The draft keeps only the positions the target's states back; the ones it proposed from its own
            // states, or from the parallel-drafting state, replay in the next round's opening pass.
            _ = draftCache.rollback(by: proposals.count - 1)
            pendingTokens = Array(proposals.prefix(accepted)) + [following]
            pendingStates = verified.states[0..., 0 ..< (accepted + 1)]

            for token in proposals.prefix(accepted) {
                guard emit(token) else { return produced }
            }
            guard emit(following) else { return produced }
            next = following
        }
        return produced
    }

    /// A round's `count` proposals after the pending positions, with each proposal's distribution over the
    /// target vocabulary where `options` samples, each chosen under `penalty` over the proposals before it.
    private static func propose(_ draft: NFKMLXEagle3Draft, tokens: [Int], states: MLXArray,
                                cache: NFKMLXKeyValueCache, count: Int, options: NFKMLXGenerationOptions,
                                penalty: NFKMLXRepetitionPenalty?) -> (proposals: [Int], distributions: [MLXArray]) {
        var proposals = [Int]()
        var distributions = [MLXArray]()
        func choose(_ row: MLXArray) -> Int {
            let penalized = penalty?.penalized(draft.targetLogits(ofDraftLogits: row), after: proposals)
            if options.temperature > 0 {
                let distribution = NFKMLXLanguageNet.probabilities(
                    of: penalized ?? draft.targetLogits(ofDraftLogits: row), options: options)
                distributions.append(distribution)
                return MLXRandom.categorical(log(distribution)).item(Int.self)
            }
            if let penalized {
                return penalized.argMax().item(Int.self)
            }
            return draft.targetToken(ofDraftLogits: row)
        }

        if draft.configuration.parallelDraftToken != nil {
            let parallel = draft.parallelInputs(depths: count - 1)
            let (logits, _) = catchUp(draft, tokens: tokens + parallel.tokens,
                                      states: concatenated([states, parallel.states.asType(states.dtype)], axis: 1),
                                      cache: cache, chunkSize: options.prefillChunkSize, lastRows: count)
            let first = logits.dim(1) - count
            for index in 0 ..< count {
                proposals.append(choose(logits[0, first + index]))
            }
            return (proposals, distributions)
        }

        var (logits, carried) = catchUp(draft, tokens: tokens, states: states, cache: cache,
                                        chunkSize: options.prefillChunkSize, lastRows: 1)
        while true {
            proposals.append(choose(logits[0, -1]))
            guard proposals.count < count else { break }
            (logits, carried) = draft(tokens: MLXArray([Int32(proposals[proposals.count - 1])]).reshaped([1, 1]),
                                      states: carried[0..., (-1)...], cache: cache)
        }
        return (proposals, distributions)
    }

    /// The draft's pass over `tokens` and their `states`, in passes of at most `chunkSize` positions
    /// (``NFKMLXEagle3Draft/catchUpChunk`` where nil), returning the last pass, which holds at least the last
    /// `lastRows` positions.
    private static func catchUp(_ draft: NFKMLXEagle3Draft, tokens: [Int], states: MLXArray, cache: NFKMLXKeyValueCache,
                                chunkSize: Int?, lastRows: Int) -> (logits: MLXArray, carried: MLXArray) {
        let limit = Swift.max(chunkSize.flatMap { $0 > 0 ? $0 : nil } ?? NFKMLXEagle3Draft.catchUpChunk, lastRows)
        var start = 0
        var pass: (logits: MLXArray, carried: MLXArray)
        repeat {
            var end = Swift.min(start + limit, tokens.count)
            if end < tokens.count && tokens.count - end < lastRows {
                end = tokens.count - lastRows
            }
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
