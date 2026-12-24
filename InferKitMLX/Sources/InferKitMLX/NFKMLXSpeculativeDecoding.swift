//
//  NFKMLXSpeculativeDecoding.swift
//  InferKitMLX
//
//  Draft-and-verify generation: a small model proposes several tokens, the large model scores them
//  in one cached forward pass, and the rejected tail is rolled back.
//

import Foundation
import MLX
import MLXRandom

public extension NFKMLXLanguageNet {

    /// Generates with `draft` proposing ``NFKMLXGenerationOptions/draftTokens`` tokens per round,
    /// which this model verifies in a single forward pass.
    ///
    /// @discussion Decoding is bound by memory traffic: every token reads every weight once, so a
    /// step's cost barely depends on how many positions it scores. A small draft model proposes a
    /// run of tokens, this model scores the whole run in one pass, and the leading tokens that agree
    /// are kept. The output is the SAME sequence plain decoding produces. At temperature 0 every kept
    /// token is this model's own argmax given the tokens before it, so greedy speculative decoding
    /// is token-for-token identical to ``generate(prompt:options:promptCache:onToken:)``. Above 0 the
    /// acceptance test is the standard rejection scheme, which leaves the distribution over outputs
    /// exactly this model's own; the samples differ from a plain run under the same seed because the
    /// random stream is consumed differently. A repetition penalty applies to the draft's rows and to this
    /// model's, each row over the prompt, the kept tokens, and the proposals before it, so the kept tokens are
    /// those a plain run with the penalty keeps.
    ///
    /// The draft must share this model's vocabulary — a token id has to mean the same thing to both.
    /// How much time is saved depends on how often the draft agrees: a draft from the same family a
    /// few sizes down typically has most of its proposals accepted.
    func generate(prompt: [Int], options: NFKMLXGenerationOptions = NFKMLXGenerationOptions(),
                  draft: NFKMLXLanguageNet, promptCache: NFKMLXPromptCache? = nil,
                  onToken: ((Int) -> Bool)? = nil) -> [Int] {
        var report = NFKMLXSpeculativeReport()
        return generate(prompt: prompt, options: options, draft: draft, promptCache: promptCache,
                        report: &report, onToken: onToken)
    }

    /// The same run, also filling `report` with how many proposals were accepted.
    func generate(prompt: [Int], options: NFKMLXGenerationOptions = NFKMLXGenerationOptions(),
                  draft: NFKMLXLanguageNet, promptCache: NFKMLXPromptCache? = nil,
                  report: inout NFKMLXSpeculativeReport,
                  onToken: ((Int) -> Bool)? = nil) -> [Int] {
        guard !prompt.isEmpty, options.maxTokens > 0 else { return [] }
        precondition(draft.configuration.vocabularySize == configuration.vocabularySize,
                     "a draft model must share the target's vocabulary")
        if let seed = options.seed { MLXRandom.seed(seed) }
        let proposalsPerRound = Swift.max(options.draftTokens, 1)

        let (cache, tail) = startingCache(for: prompt, options: options, promptCache: promptCache)
        let promptLogits = prefill(tail, cache: cache, chunkSize: options.prefillChunkSize)
        promptCache?.record(tail)

        let draftCache = NFKMLXKeyValueCache(layerCount: draft.configuration.layerCount,
                                             window: options.contextWindow)
        let draftPrompt = draft.prefill(prompt, cache: draftCache, chunkSize: options.prefillChunkSize)
        eval(draftPrompt)                            // the draft's own prompt logits are never read

        let penalty = NFKMLXRepetitionPenalty(options.repetitionPenalty, prompt: prompt)
        var produced = [Int]()
        // Appends a token to the output, or returns false when generation must stop here.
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

        // A streamed layer that could not be read leaves nothing to decode from.
        guard !streamFailed else { return produced }
        // The first token needs no draft: the prompt's own logits decide it.
        let first = promptLogits[0, -1]
        var next = NFKMLXLanguageNet.sample(penalty?.penalized(first) ?? first, options: options)
        guard emit(next) else { return produced }

        while produced.count < options.maxTokens {
            // The draft continues from `next`, feeding each proposal back to itself.
            var proposals = [Int]()
            var proposalDistributions = [MLXArray]()
            var fed = next
            for _ in 0 ..< proposalsPerRound {
                var logits = draft(MLXArray([Int32(fed)]).reshaped([1, 1]), cache: draftCache)[0, -1]
                logits = penalty?.penalized(logits, after: proposals) ?? logits
                if options.temperature > 0 {
                    let distribution = NFKMLXLanguageNet.probabilities(of: logits, options: options)
                    proposalDistributions.append(distribution)
                    fed = MLXRandom.categorical(log(distribution)).item(Int.self)
                } else {
                    fed = logits.argMax().item(Int.self)
                }
                proposals.append(fed)
            }

            // One verifying pass over `next` and every proposal. Row j predicts the token that
            // follows the j-th input, so row j is what proposal j is judged against and the last
            // row predicts what follows the final proposal.
            let batch = [next] + proposals
            var rows = self(MLXArray(batch.map { Int32($0) }).reshaped([1, batch.count]), cache: cache)[0]
            promptCache?.record(batch)
            guard !streamFailed else { return produced }
            rows = penalty?.penalized(rows: rows, proposals: proposals) ?? rows

            let (accepted, following) = options.temperature > 0
                ? NFKMLXLanguageNet.verifyBySampling(rows: rows, proposals: proposals,
                                                     proposalDistributions: proposalDistributions,
                                                     options: options)
                : NFKMLXLanguageNet.verifyGreedily(rows: rows, proposals: proposals)
            report.rounds += 1
            report.proposed += proposals.count
            report.accepted += accepted

            // Both caches keep `next` and the accepted proposals and drop the rest. The draft fed
            // every proposal but the last to itself, so it is one short when everything was accepted.
            let rejected = proposals.count - accepted
            // A prompt cache owns `cache`, so the rollback goes through it to keep its record in step.
            if let promptCache {
                promptCache.rollback(by: rejected)
            } else {
                cache.rollback(by: rejected)
            }
            if rejected == 0 {
                let last = draft(MLXArray([Int32(proposals[proposals.count - 1])]).reshaped([1, 1]),
                                 cache: draftCache)
                eval(last)
            } else {
                draftCache.rollback(by: rejected - 1)
            }

            for token in proposals.prefix(accepted) {
                guard emit(token) else { return produced }
            }
            guard emit(following) else { return produced }
            next = following
        }
        return produced
    }

    /// Greedy verification: proposals are kept while they equal the target's argmax, and the token
    /// after the kept run is the target's argmax there.
    static func verifyGreedily(rows: MLXArray, proposals: [Int]) -> (accepted: Int, following: Int) {
        let best = rows.argMax(axis: -1).asArray(Int32.self).map { Int($0) }
        var accepted = 0
        while accepted < proposals.count && proposals[accepted] == best[accepted] {
            accepted += 1
        }
        return (accepted, best[accepted])
    }

    /// The rejection-sampling verification: proposal `j` is kept with probability
    /// `min(1, p(x) / q(x))` under the target's distribution `p` and the draft's `q`, and the first
    /// rejected position samples from the normalized positive part of `p − q`, which is what keeps
    /// the outputs distributed exactly as the target alone would produce them.
    static func verifyBySampling(rows: MLXArray, proposals: [Int], proposalDistributions: [MLXArray],
                                 options: NFKMLXGenerationOptions) -> (accepted: Int, following: Int) {
        let target = probabilities(of: rows, options: options)
        eval(target)
        for (index, proposal) in proposals.enumerated() {
            let targetRow = target[index]
            let draftRow = proposalDistributions[index]
            let targetMass = targetRow[proposal].item(Float.self)
            let draftMass = draftRow[proposal].item(Float.self)
            let threshold = draftMass > 0 ? Swift.min(1, targetMass / draftMass) : 1
            let draw = MLXRandom.uniform(0 ..< 1, [1]).item(Float.self)
            if draw < threshold { continue }

            let residual = maximum(targetRow - draftRow, 0)
            let total = residual.sum().item(Float.self)
            let source = total > 0 ? residual / total : targetRow
            return (index, MLXRandom.categorical(log(source)).item(Int.self))
        }
        return (proposals.count, MLXRandom.categorical(log(target[proposals.count])).item(Int.self))
    }
}

/// What a speculative run did: how many rounds it took and how many proposals survived.
public struct NFKMLXSpeculativeReport: Sendable {
    /// Verification passes run.
    public var rounds = 0
    /// Draft tokens proposed in total.
    public var proposed = 0
    /// Draft tokens the target kept.
    public var accepted = 0
    public init() {}

    /// The fraction of proposals kept, which is what the speedup follows.
    public var acceptanceRate: Double { proposed > 0 ? Double(accepted) / Double(proposed) : 0 }
}

/// Drafted generation for a decoder that runs prefill-only, without a key-value cache: Gemma 4 and
/// Nemotron-H, whose every pass reads the whole growing sequence.
enum NFKMLXPrefillDrafting {

    /// Up to `limit` tokens after `prompt`, sampled as `sampling` says. Each round `draft` proposes up to
    /// `count` tokens, one pass of its own over the growing sequence each, and one pass of `target` over the
    /// sequence and every proposal scores them all: the leading proposals it agrees with are kept, with the
    /// target's own token after them, so a round yields up to `count` + 1 tokens for one pass of the target.
    /// `verify` runs after each pass of the target, and what it throws ends the generation. `onToken` sees
    /// each kept token, and answering false ends the generation. At temperature 0 the tokens are the
    /// target's greedy tokens.
    static func generate(prompt: [Int], draft: (MLXArray) -> MLXArray, target: (MLXArray) -> MLXArray,
                         verify: () throws -> Void, proposals count: Int, sampling: NFKMLXStepSampling, limit: Int,
                         seed: UInt64?, stops: Set<Int>, report: inout NFKMLXSpeculativeReport,
                         onToken: ((Int) -> Bool)? = nil) throws -> [Int] {
        let options = sampling.generationOptions
        let penalty = NFKMLXRepetitionPenalty(options.repetitionPenalty, prompt: prompt)
        let temperature = sampling.temperature
        if let seed { MLXRandom.seed(seed) }
        func input(_ sequence: [Int]) -> MLXArray { MLXArray(sequence.map(Int32.init)).reshaped([1, sequence.count]) }

        var tokens = prompt
        var produced = [Int]()
        while produced.count < limit {
            var proposals = [Int]()
            var distributions = [MLXArray]()
            var drafted = tokens
            // The round's last token is the target's own, so the draft proposes no more than the reply has room for.
            while proposals.count < Swift.min(count, limit - produced.count - 1) {
                var row = draft(input(drafted))[0, drafted.count - 1]
                row = penalty?.penalized(row, after: proposals) ?? row
                let token: Int
                if temperature > 0 {
                    let distribution = NFKMLXLanguageNet.probabilities(of: row, options: options)
                    distributions.append(distribution)
                    token = MLXRandom.categorical(log(distribution)).item(Int.self)
                } else {
                    token = row.argMax().item(Int.self)
                }
                proposals.append(token)
                drafted.append(token)
                if stops.contains(token) { break }
            }
            // Row j predicts what follows the j-th proposal's predecessor, so row j judges proposal j and
            // the last row gives the token after the final proposal.
            var rows = target(input(tokens + proposals))[0, (tokens.count - 1)...]
            eval(rows)
            try verify()
            rows = penalty?.penalized(rows: rows, proposals: proposals) ?? rows
            let (accepted, following) = temperature > 0
                ? NFKMLXLanguageNet.verifyBySampling(rows: rows, proposals: proposals,
                                                     proposalDistributions: distributions, options: options)
                : NFKMLXLanguageNet.verifyGreedily(rows: rows, proposals: proposals)
            report.rounds += 1
            report.proposed += proposals.count
            report.accepted += accepted
            for token in proposals.prefix(accepted) + [following] {
                guard produced.count < limit, !stops.contains(token) else { return produced }
                produced.append(token)
                tokens.append(token)
                penalty?.append(token)
                if let onToken, !onToken(token) { return produced }
            }
        }
        return produced
    }
}
