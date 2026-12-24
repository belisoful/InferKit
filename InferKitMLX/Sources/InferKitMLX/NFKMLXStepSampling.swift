//
//  NFKMLXStepSampling.swift
//  InferKitMLX
//
//  How a decoder that runs its own token loop picks each token: greedy at temperature 0, else drawn at the
//  temperature from the logits the top-k and nucleus filters leave, as the shared sampler draws. A repetition
//  penalty, where set, first lowers the score of every token the prompt or the run holds, and a presence
//  penalty then the logit of every token the run has produced.
//

import Foundation
import InferKit
import MLX

struct NFKMLXStepSampling {
    var temperature: Float = 0
    var topP: Float = 1
    var topK = 0
    /// Subtracted from the logit of every token already produced in the run, as vLLM's presence penalty
    /// subtracts it: generated tokens only, never the prompt's. 0 leaves the logits as they are.
    var presencePenalty: Float = 0
    /// The run's repetition penalty, shared by the copies of one run's sampling, or nil for none.
    private(set) var repetition: NFKMLXRepetitionPenalty?
    /// The tokens produced so far as a `[vocabulary]` mask of 0 and 1, shared by the copies of one run's
    /// sampling and built lazily so a pass can be queued before the previous token is read.
    private let produced = ProducedTokens()

    private final class ProducedTokens {
        var mask: MLXArray?
    }

    /// The sampling a release's generation config sets, or greedy decoding without one: steps 3 and 4 of the
    /// sampling order ``NFKMLXGenerationOptions`` states, which ``read(_:)`` completes with step 1.
    init(release: NFKMLXReleaseSampling?) {
        if let release {
            temperature = release.temperature
            topP = release.topP
            topK = release.topK
        }
    }

    /// Takes the request's NFKParameterTemperature, NFKParameterTopP, and NFKParameterTopK over these values,
    /// and throws for a top-p outside (0, 1].
    mutating func read(_ request: NFKInferenceRequest) throws {
        if let value = request.parameter(forKey: NFKParameterTemperature) as? NSNumber {
            temperature = value.floatValue
        }
        if let value = try Self.topP(from: request) {
            topP = value
        }
        if let value = request.parameter(forKey: NFKParameterTopK) as? NSNumber {
            topK = value.intValue
        }
    }

    /// The request's `NFKParameterTopP`, or nil where it sets none.
    ///
    /// - Throws: ``NFKMLXError/unsupportedConfiguration(_:)`` for a value outside (0, 1], which leaves the
    ///   nucleus filter no token to draw from or states more than the whole distribution.
    static func topP(from request: NFKInferenceRequest) throws -> Float? {
        guard let number = request.parameter(forKey: NFKParameterTopP) as? NSNumber else { return nil }
        let value = number.floatValue
        guard value > 0, value <= 1 else {
            throw NFKMLXError.unsupportedConfiguration("\(NFKParameterTopP) is \(number); it takes a value above 0 and at "
                                                       + "most 1")
        }
        return value
    }

    /// Takes the request's `NFKMLXGenerationParameterKey.presencePenalty`. Only a backend that applies the
    /// penalty in every path it decodes on reads it.
    mutating func readPresencePenalty(_ request: NFKInferenceRequest) {
        if let value = request.parameter(forKey: NFKMLXGenerationParameterKey.presencePenalty) as? NSNumber {
            presencePenalty = value.floatValue
        }
    }

    /// Takes the request's `NFKParameterRepetitionPenalty` for a run after `prompt`, and throws for a value that
    /// is not finite or not above 0.
    mutating func readRepetitionPenalty(_ request: NFKInferenceRequest, prompt: [Int]) throws {
        repetition = NFKMLXRepetitionPenalty(try NFKMLXRepetitionPenalty.value(from: request) ?? 1, prompt: prompt)
    }

    /// The temperature, the filters, and the repetition penalty as options, for a drafted run, which samples
    /// through ``NFKMLXLanguageNet/probabilities(of:options:)`` and keeps its own record of the tokens.
    var generationOptions: NFKMLXGenerationOptions {
        var options = NFKMLXGenerationOptions()
        options.temperature = temperature
        options.topP = topP
        options.topK = topK
        options.repetitionPenalty = repetition?.value ?? 1
        return options
    }

    /// The next token from one row of logits, the random draw seeded with `seed` plus the step where a seed
    /// is set. Without a filter the draw is the one these decoders always made, so a seeded run repeats.
    func next(_ logits: MLXArray, seed: UInt64?, step: Int) -> Int {
        token(logits, seed: seed, step: step).item(Int.self)
    }

    /// ``next(_:seed:step:)``'s token as an unevaluated scalar, so a loop can run the next pass on it before
    /// reading it. A seed takes effect as the draw is built, so tokens built in order draw as
    /// ``next(_:seed:step:)`` does.
    func token(_ logits: MLXArray, seed: UInt64?, step: Int) -> MLXArray {
        guard let repetition else {
            return presenceToken(logits, seed: seed, step: step)
        }
        let token = presenceToken(repetition.penalized(logits), seed: seed, step: step)
        repetition.append(token)
        return token
    }

    private func presenceToken(_ logits: MLXArray, seed: UInt64?, step: Int) -> MLXArray {
        guard presencePenalty != 0 else {
            return draw(logits, seed: seed, step: step)
        }
        let vocabulary = logits.dim(-1)
        let seen = produced.mask ?? MLXArray.zeros([vocabulary], dtype: .float32)
        let token = draw(logits.asType(.float32) - presencePenalty * seen, seed: seed, step: step)
        let chosen = (MLXArray(Int32(0) ..< Int32(vocabulary)) .== token.reshaped([-1])[0]).asType(.float32)
        produced.mask = maximum(seen, chosen)
        return token
    }

    private func draw(_ logits: MLXArray, seed: UInt64?, step: Int) -> MLXArray {
        guard temperature > 0 else {
            return logits.argMax(axis: -1)
        }
        if let seed {
            MLXRandom.seed(seed &+ UInt64(step))
        }
        guard topP < 1 || topK > 0 else {
            return MLXRandom.categorical(logits * (1 / temperature))
        }
        var options = NFKMLXGenerationOptions()
        options.temperature = temperature
        options.topP = topP
        options.topK = topK
        return MLXRandom.categorical(log(NFKMLXLanguageNet.probabilities(of: logits, options: options)))
    }
}
