//
//  NFKFloat64Step.swift
//  InferKitMLXTests
//
//  One training step of a network in float64 on MLX's CPU, for a record whose float32 step is rounding.
//

import MLX
import MLXNN
@testable import InferKitMLX

enum NFKFloat64Step {

    /// Runs `body` on the CPU with every parameter and statistic of `net` widened.
    static func with<Result>(_ net: Module, _ body: () throws -> Result) rethrows -> Result {
        try Device.withDefaultDevice(.cpu) {
            net.update(parameters: ModuleParameters.unflattened(net.parameters().flattened().map { ($0.0, $0.1.asType(.float64)) }))
            return try body()
        }
    }

    /// The terms `loss` returns and the gradient of the first by every trainable parameter.
    static func gradients(of net: Module, terms count: Int, loss: @escaping () -> [MLXArray]) -> ([MLXArray], [String: MLXArray]) {
        let parameters = net.trainableParameters().flattened()
        // MLX's CPU takes memory for up to a hundred operations ahead of the one that runs, unless a limit makes it wait.
        let limits = (cache: Memory.cacheLimit, memory: Memory.memoryLimit)
        (Memory.cacheLimit, Memory.memoryLimit) = (256 << 20, 2 << 30)
        Memory.peakMemory = 0
        defer { (Memory.cacheLimit, Memory.memoryLimit) = limits }
        // mlx's `vjp` copies an already evaluated primal on the GPU, which has no float64. A primal produced here is copied here.
        let (terms, slopes) = vjp({ arrays in
            net.update(parameters: ModuleParameters.unflattened(Array(zip(parameters.map(\.0), arrays))))
            return loss()
        }, primals: parameters.map { $0.1 * 1 }, cotangents: (0 ..< count).map { MLXArray($0 == 0 ? 1.0 : 0.0, dtype: .float64) })
        net.update(parameters: ModuleParameters.unflattened(parameters))
        eval(terms + slopes)
        print("float64 step: peak \(Memory.peakMemory >> 20) MB, active \(Memory.activeMemory >> 20) MB, cache \(Memory.cacheMemory >> 20) MB")
        return (terms, Dictionary(uniqueKeysWithValues: zip(parameters.map(\.0), slopes)))
    }

    /// `‖a − b‖ / ‖b‖`.
    static func distance(_ a: MLXArray, _ b: MLXArray) -> Double {
        let own = a.reshaped([-1]).asType(.float32).asArray(Float.self), expected = b.reshaped([-1]).asType(.float32).asArray(Float.self)
        guard own.count == expected.count else { return .infinity }
        var apart = 0.0, size = 0.0
        for (x, y) in zip(own, expected) {
            apart += (Double(x) - Double(y)) * (Double(x) - Double(y))
            size += Double(y) * Double(y)
        }
        return (apart / size).squareRoot()
    }

    /// The largest float32 distances from a float64 record, each beside the reference's own float32 distance.
    static func farthest(_ distances: [String: Double], reference: [String: MLXArray], count: Int = 5) -> String {
        distances.sorted { $0.value > $1.value }.prefix(count).map { key, value in
            "\(key) \(value) (reference \(reference[key]?.item(Float.self) ?? .nan))"
        }.joined(separator: ", ")
    }
}
