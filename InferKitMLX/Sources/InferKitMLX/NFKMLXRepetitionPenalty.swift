//
//  NFKMLXRepetitionPenalty.swift
//  InferKitMLX
//
//  The repetition penalty every decoder's logits take: a token the prompt or the run already holds has its
//  score divided by the penalty where it is positive and multiplied by it where it is negative.
//

import Foundation
import InferKit
import MLX

/// One run's repetition penalty and the tokens it applies to.
///
/// @discussion The tokens are the whole prompt's, template markers and media placeholders included, and every
/// token the run has kept, as the core's Core ML language backend and transformers' processor take them. The
/// penalty reads the logits after the grammar's mask and before the presence penalty, the temperature, and the
/// top-k and nucleus filters. A penalty of 1 makes no object, so a run without one builds the graph it always
/// built. Nothing here is evaluated, so a pass can be queued before the token it follows is read.
final class NFKMLXRepetitionPenalty {
    let value: Float
    /// Where each vocabulary token stands: true for one the prompt or the run holds.
    private var seen: MLXArray?
    private var newIds: [Int]
    private var newTokens = [MLXArray]()

    /// The penalty of a run after `prompt`, or nil where `value` is 1.
    init?(_ value: Float, prompt: [Int]) {
        guard value != 1 else { return nil }
        self.value = value
        newIds = prompt
    }

    /// The request's `NFKParameterRepetitionPenalty`, or nil where it sets none.
    ///
    /// - Throws: ``NFKMLXError/unsupportedConfiguration(_:)`` for a value that is no number, is not finite, or
    ///   is not above 0.
    static func value(from request: NFKInferenceRequest) throws -> Float? {
        guard let raw = request.parameter(forKey: NFKParameterRepetitionPenalty) else { return nil }
        let value = (raw as? NSNumber)?.floatValue ?? .nan
        guard value.isFinite, value > 0 else {
            throw NFKMLXError.unsupportedConfiguration("\(NFKParameterRepetitionPenalty) is \(raw); it takes a finite "
                                                       + "number above 0, and 1 applies no penalty")
        }
        return value
    }

    /// Adds a token the run kept.
    func append(_ token: Int) {
        newIds.append(token)
    }

    /// Adds a kept token that is not read yet.
    func append(_ token: MLXArray) {
        newTokens.append(token)
    }

    /// `logits`, `[…, vocabulary]`, with the penalty of the tokens held and of `proposals`, which are not kept.
    func penalized(_ logits: MLXArray, after proposals: [Int] = []) -> MLXArray {
        let vocabulary = logits.dim(-1)
        var held = heldTokens(vocabulary: vocabulary)
        if !proposals.isEmpty {
            held = logicalOr(held, Self.mask(of: proposals, vocabulary: vocabulary))
        }
        return apply(held, to: logits)
    }

    /// The rows of a verifying pass, `[proposals + 1, vocabulary]`, row `j` with the penalty of the tokens held
    /// and of the `j` proposals before it.
    func penalized(rows: MLXArray, proposals: [Int]) -> MLXArray {
        let vocabulary = rows.dim(-1)
        var held = [heldTokens(vocabulary: vocabulary)]
        for proposal in proposals {
            held.append(logicalOr(held[held.count - 1], Self.mask(of: [proposal], vocabulary: vocabulary)))
        }
        return apply(stacked(held), to: rows)
    }

    private func apply(_ held: MLXArray, to logits: MLXArray) -> MLXArray {
        let scores = logits.asType(.float32)
        let penalized = MLX.where(scores .> 0, scores / value, scores * value)
        return MLX.where(held, penalized, scores)
    }

    private func heldTokens(vocabulary: Int) -> MLXArray {
        var held = seen ?? Self.mask(of: [], vocabulary: vocabulary)
        if !newIds.isEmpty {
            held = logicalOr(held, Self.mask(of: newIds, vocabulary: vocabulary))
            newIds = []
        }
        for token in newTokens {
            let positions = MLXArray(Int32(0) ..< Int32(vocabulary))
            held = logicalOr(held, positions .== token.reshaped([-1])[0])
        }
        newTokens = []
        seen = held
        return held
    }

    /// True at each of `ids`. An id outside the vocabulary, such as a media placeholder's, has no logit.
    private static func mask(of ids: [Int], vocabulary: Int) -> MLXArray {
        var holds = [Bool](repeating: false, count: vocabulary)
        for id in ids where id >= 0 && id < vocabulary {
            holds[id] = true
        }
        return MLXArray(holds)
    }
}
