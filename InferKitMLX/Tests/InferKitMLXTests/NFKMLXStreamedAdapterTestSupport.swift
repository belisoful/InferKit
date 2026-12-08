//
//  NFKMLXStreamedAdapterTestSupport.swift
//  InferKitMLXTests
//
//  Fixtures the streaming tests of the diffusion transformers share for held adapters: random low-rank
//  halves fitted to a transformer's layers, the comparison of a streamed transformer's velocities with a held
//  one's at the loaded strengths and at run strengths, and the check that a streamed block's base layers hold
//  no weights between its turns.
//

import Foundation
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

enum NFKMLXStreamedAdapterTestSupport {

    /// A random down and up half of rank `rank` for the layer at each of `paths` in `net`: `down` `[rank, inputs]`
    /// and `up` `[outputs, rank]` for a linear layer, and for a convolution `down` the kernel
    /// `[rank, inputs, kH, kW]` as PyTorch stores it and `up` `[outputs, rank, 1, 1]`.
    static func halves(of net: Module, paths: [String], rank: Int = 2,
                       seed: UInt64) throws -> [String: (down: MLXArray, up: MLXArray)] {
        let layers = Dictionary(net.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        MLXRandom.seed(seed)
        var halves = [String: (down: MLXArray, up: MLXArray)]()
        for path in paths {
            switch layers[path] {
            case let convolution as Conv2d:
                let weight = convolution.weight
                halves[path] = (MLXRandom.normal([rank, weight.dim(3), weight.dim(1), weight.dim(2)]) * 0.3,
                                MLXRandom.normal([weight.dim(0), rank, 1, 1]) * 0.3)
            case let linear as Linear:
                halves[path] = (MLXRandom.normal([rank, linear.weight.dim(1)]) * 0.3,
                                MLXRandom.normal([linear.weight.dim(0), rank]) * 0.3)
            default:
                throw NFKMLXError.loRANotApplicable("\(path) is no linear or convolution layer of the test transformer")
            }
        }
        return halves
    }

    /// Writes `arrays` as a safetensors file in `directory` and returns it.
    static func write(_ arrays: [String: MLXArray], named name: String, in directory: URL) throws -> URL {
        let url = directory.appendingPathComponent(name)
        try MLX.save(arrays: arrays, url: url)
        return url
    }

    /// `forward`'s value at run strengths `run`, or at the loaded strengths for nil, evaluated.
    static func value(at run: [Float]?, _ forward: () -> MLXArray) -> MLXArray {
        guard let run else {
            let value = forward()
            eval(value)
            return value
        }
        return NFKMLXAdapterRun.$strengths.withValue(run) {
            let value = forward()
            eval(value)
            return value
        }
    }

    /// The largest elementwise distance between `a` and `b`.
    static func maxDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    /// Asserts that `streamed` computes what `held` computes, element for element, over two passes at the loaded
    /// strengths and at each of `runs`, that the adapters move the output, and that every adapter at 0 computes
    /// `base`, the output of the transformer without adapters.
    static func assertStreamedMatchesHeld(_ label: String, held: () -> MLXArray, streamed: () -> MLXArray,
                                          base: MLXArray, runs: [[Float]], adapterCount: Int,
                                          file: StaticString = #filePath, line: UInt = #line) {
        let loaded = value(at: nil, held)
        XCTAssertGreaterThan(maxDifference(loaded, base), 0, "\(label): the adapters move the output", file: file, line: line)
        for pass in 0 ..< 2 {
            XCTAssertEqual(maxDifference(value(at: nil, streamed), loaded), 0,
                           "\(label) pass \(pass): the loaded strengths", file: file, line: line)
        }
        for run in runs {
            XCTAssertEqual(maxDifference(value(at: run, streamed), value(at: run, held)), 0,
                           "\(label): run strengths \(run)", file: file, line: line)
        }
        let off = [Float](repeating: 0, count: adapterCount)
        XCTAssertEqual(maxDifference(value(at: off, streamed), base), 0,
                       "\(label): every adapter at 0 is the transformer without adapters", file: file, line: line)
    }

    /// Asserts that each of `blocks`, streamed and between its turns, holds adapted layers whose base layers hold
    /// no weights, and that each adapted layer `typed` names by its path inside a block keeps a base of the type
    /// it gives.
    static func assertBasesHoldNothing(_ blocks: [Module], label: String, typed: [String: Module.Type] = [:],
                                       file: StaticString = #filePath, line: UInt = #line) {
        for (index, block) in blocks.enumerated() {
            let adapted = block.leafModules().flattened().compactMap { path, layer in
                (layer as? NFKMLXAdaptedLinear).map { (path, $0) }
            }
            XCTAssertFalse(adapted.isEmpty, "\(label): streamed block \(index) holds adapters", file: file, line: line)
            for (path, layer) in adapted {
                let base = layer.detourList.base as! Linear
                XCTAssertEqual(base.weight.size, 0, "\(label): \(path)'s base holds nothing between turns",
                               file: file, line: line)
                if let type = typed[path] {
                    XCTAssertTrue(Swift.type(of: base) == type, "\(label): \(path)'s base is a \(type)",
                                  file: file, line: line)
                }
            }
        }
    }
}
