//
//  NFKMLXCarriedState.swift
//  InferKitMLX
//

import Foundation
import MLX
import MLXNN

/// What a recipe keeps from step to step beside its network, its optimizer, and the run's random state.
///
/// @discussion A run that stops loses whatever only its closures hold, and a resumed run then starts that part over without
/// an error. A recipe names each such part here and passes it to ``NFKMLXFineTune``; a checkpoint that records the optimizer
/// writes it to the same file, and a resumed run reads it back. A draw that follows from the seed and the step alone carries
/// nothing.
struct NFKMLXCarriedState {
    /// Names this part in the file, once per run.
    let name: String
    /// Takes in one completed update, before the checkpoint that follows it.
    var updated: ((Module) -> Void)?
    /// The arrays a checkpoint holds.
    let arrays: () -> [String: MLXArray]
    /// Reads those arrays back, which are empty in a file written without this part.
    let restore: ([String: MLXArray]) throws -> Void

    private static let prefix = "inferkit.carried/"

    /// Every part's arrays under the names a file holds them by.
    static func arrays(of parts: [NFKMLXCarriedState]) -> [String: MLXArray] {
        parts.reduce(into: [:]) { all, part in
            for (key, value) in part.arrays() {
                all[prefix + part.name + "/" + key] = value
            }
        }
    }

    /// Takes the carried arrays out of a file's.
    static func remove(from arrays: inout [String: MLXArray]) -> [String: MLXArray] {
        let carried = arrays.filter { $0.key.hasPrefix(prefix) }
        carried.keys.forEach { arrays[$0] = nil }
        return carried
    }

    static func restore(_ carried: [String: MLXArray], into parts: [NFKMLXCarriedState]) throws {
        eval(Array(carried.values))
        for part in parts {
            let own = prefix + part.name + "/"
            try part.restore(Dictionary(uniqueKeysWithValues: carried.filter { $0.key.hasPrefix(own) }.map {
                (String($0.key.dropFirst(own.count)), $0.value)
            }))
        }
    }
}

/// A generator whose next draw follows from one counter.
protocol NFKCounterGenerator {
    var state: UInt64 { get set }
}

extension NFKMLXSplitMix64: NFKCounterGenerator {}
extension NFKDenoiserSeededDraws: NFKCounterGenerator {}

/// The seeded generator a recipe draws from across its steps.
final class NFKMLXCarriedGenerator<Generator: NFKCounterGenerator> {
    var generator: Generator

    init(_ generator: Generator) {
        self.generator = generator
    }

    /// A file written without the counter leaves the generator at its seed.
    var carried: NFKMLXCarriedState {
        NFKMLXCarriedState(
            name: "generator",
            arrays: { ["state": MLXArray([UInt32(truncatingIfNeeded: self.generator.state >> 32),
                                          UInt32(truncatingIfNeeded: self.generator.state)])] },
            restore: { arrays in
                guard let words = arrays["state"]?.asArray(UInt32.self), words.count == 2 else { return }
                self.generator.state = UInt64(words[0]) << 32 | UInt64(words[1])
            })
    }
}
