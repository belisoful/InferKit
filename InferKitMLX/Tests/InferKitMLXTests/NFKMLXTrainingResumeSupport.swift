//
//  NFKMLXTrainingResumeSupport.swift
//  InferKitMLXTests
//

import Foundation
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

/// What a run resumed from a state file without its recipe's own state does.
enum NFKUncarriedResume {
    /// The recipe keeps nothing of its own, so there is no such file.
    case none
    /// It trains on, and ends elsewhere.
    case strays
    /// It refuses the file.
    case refuses
}

/// Trains four steps whole, then the same four stopped after the second and resumed from its checkpoint, and
/// asserts that the resumed half has the whole run's losses and ends at its parameters and statistics. A recipe
/// that draws its noise from a key it carries from step to step fails: its resumed half repeats the first draws.
///
/// - Parameters:
///   - uncarried: what the recipe does once its own state is taken out of the file, which shows the comparison sees that
///     state. The finished run is then resumed too, and must leave the same network.
///   - network: builds the network, with the same weights on each call.
///   - train: runs the recipe for four steps with its reference optimizer, passing on what it is given.
func assertAResumedRunContinuesTheDraws<Net: Module>(
    _ label: String, uncarried: NFKUncarriedResume = .none, network: () throws -> Net,
    train: (Net, NFKMLXTrainingCheckpoint?, NFKMLXTrainer.Observer?) throws -> [Float],
    file: StaticString = #filePath, line: UInt = #line
) throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("resume-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    func checkpoint(_ name: String) -> NFKMLXTrainingCheckpoint {
        NFKMLXTrainingCheckpoint(
            url: directory.appendingPathComponent("\(name)-weights.safetensors"), everySteps: 1,
            optimizerStateURL: directory.appendingPathComponent("\(name)-optimizer.safetensors"), resumes: true)
    }
    let kept = checkpoint("kept"), stripped = checkpoint("stripped")

    let whole = try network()
    let losses = try train(whole, nil, nil)
    print("resumed \(label): the whole run's losses \(losses)")
    let expected = Dictionary(uniqueKeysWithValues: whole.parameters().flattened())
    func gap(_ net: Net) throws -> Float {
        let trained = net.parameters().flattened()
        XCTAssertEqual(trained.count, expected.count, label, file: file, line: line)
        let gaps = try trained.map { path, value in
            abs(value - (try XCTUnwrap(expected[path], path))).max().item(Float.self)
        }
        return try XCTUnwrap(gaps.contains(where: \.isNaN) ? .nan : gaps.max())
    }

    let first = try train(try network(), kept) { $0.index < 1 }
    XCTAssertEqual(first.count, 2, label, file: file, line: line)
    if uncarried != .none {
        try FileManager.default.copyItem(at: kept.url, to: stripped.url)
        var (arrays, metadata) = try loadArraysAndMetadata(url: try XCTUnwrap(kept.optimizerStateURL))
        eval(Array(arrays.values))
        XCTAssertFalse(NFKMLXCarriedState.remove(from: &arrays).isEmpty, "\(label): the file holds the state",
                       file: file, line: line)
        try MLX.save(arrays: arrays, metadata: metadata, url: try XCTUnwrap(stripped.optimizerStateURL))
    }

    let resumed = try network()
    let rest = try train(resumed, kept, nil)
    XCTAssertEqual(first + rest, losses, "\(label): the resumed losses", file: file, line: line)
    XCTAssertEqual(try gap(resumed), 0, "\(label): the trained network", file: file, line: line)
    guard uncarried != .none else { return }

    let finished = try network()
    XCTAssertEqual(try train(finished, kept, nil), [], "\(label): a finished run", file: file, line: line)
    XCTAssertEqual(try gap(finished), 0, "\(label): the network a finished run leaves", file: file, line: line)

    let restarted = try network()
    guard uncarried == .strays else {
        XCTAssertThrowsError(try train(restarted, stripped, nil), label, file: file, line: line) { error in
            XCTAssertTrue("\(error)".contains("average"), "\(label): \(error)", file: file, line: line)
        }
        return
    }
    _ = try train(restarted, stripped, nil)
    let strayed = try gap(restarted)
    print("resumed \(label): \(strayed) apart without its own state")
    XCTAssertGreaterThan(strayed, 0, "\(label): the comparison sees the state", file: file, line: line)
}

/// A network `build` makes from the seed's own weights, on each call the same.
func seededNetwork<Net: Module>(_ seed: UInt64 = 7, _ build: () throws -> Net) rethrows -> Net {
    MLXRandom.seed(seed)
    let net = try build()
    eval(net)
    return net
}
