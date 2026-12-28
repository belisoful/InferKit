//
//  NFKMLXTrainingResumeSupport.swift
//  InferKitMLXTests
//

import Foundation
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

/// Trains four steps whole, then the same four stopped after the second and resumed from its checkpoint, and
/// asserts that the resumed half has the whole run's losses and ends at its trained parameters. A recipe that
/// draws its noise from a key it carries from step to step fails: its resumed half repeats the first draws.
///
/// - Parameters:
///   - network: builds the network, with the same weights on each call.
///   - train: runs the recipe for four steps with its reference optimizer, passing on what it is given.
func assertAResumedRunContinuesTheDraws<Net: Module>(
    _ label: String, network: () throws -> Net,
    train: (Net, NFKMLXTrainingCheckpoint?, NFKMLXTrainer.Observer?) throws -> [Float],
    file: StaticString = #filePath, line: UInt = #line
) throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent("resume-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let checkpoint = NFKMLXTrainingCheckpoint(
        url: directory.appendingPathComponent("weights.safetensors"), everySteps: 1,
        optimizerStateURL: directory.appendingPathComponent("optimizer.safetensors"), resumes: true)

    let whole = try network()
    let losses = try train(whole, nil, nil)
    let first = try train(try network(), checkpoint) { $0.index < 1 }
    let resumed = try network()
    let rest = try train(resumed, checkpoint, nil)

    XCTAssertEqual(first.count, 2, label, file: file, line: line)
    XCTAssertEqual(first + rest, losses, "\(label): the resumed losses", file: file, line: line)
    let expected = Dictionary(uniqueKeysWithValues: whole.trainableParameters().flattened())
    let trained = resumed.trainableParameters().flattened()
    XCTAssertEqual(trained.count, expected.count, label, file: file, line: line)
    let gap = try trained.map { path, value in
        abs(value - (try XCTUnwrap(expected[path], path))).max().item(Float.self)
    }.max()
    XCTAssertEqual(try XCTUnwrap(gap), 0, "\(label): the trained parameters", file: file, line: line)
}
