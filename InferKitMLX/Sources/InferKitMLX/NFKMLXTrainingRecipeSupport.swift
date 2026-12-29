//
//  NFKMLXTrainingRecipeSupport.swift
//  InferKitMLX
//
//  What the recipes of NFKMLXTrainingEngine describe alike: the settings nearly every run takes, and the
//  weights file of a model held in one.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit

extension NFKModelOption {

    static func trainingSteps(_ steps: Int) -> NFKModelOption {
        .option(NFKTrainingSettingSteps, kind: NFKModelOptionKindInteger, title: "Steps",
                help: "How many updates the run makes.", defaultValue: steps, minimum: 1, step: 1)
    }

    static func trainingBatchSize(_ size: Int, minimum: Int = 1, reading items: String) -> NFKModelOption {
        .option(NFKTrainingSettingBatchSize, kind: NFKModelOptionKindInteger, title: "Batch size",
                help: "How many \(items) each update reads.", defaultValue: size, minimum: NSNumber(value: minimum), step: 1)
    }

    /// The default is the decimal number `rate` is written as, so an app shows 0.005 for `5e-3`.
    static func trainingLearningRate(_ rate: Float, help: String) -> NFKModelOption {
        .option(NFKTrainingSettingLearningRate, kind: NFKModelOptionKindNumber, title: "Learning rate", help: help,
                defaultValue: Double(rate.description) ?? Double(rate), minimum: 0)
    }

    static func trainingAccumulation(_ batches: Int) -> NFKModelOption {
        .option(NFKMLXTrainingSettingKey.accumulationSteps, kind: NFKModelOptionKindInteger, title: "Batches per update",
                help: "How many batches each update averages.", defaultValue: batches, minimum: 1, step: 1)
    }

    static func trainingGradientNorm(_ norm: Double) -> NFKModelOption {
        .option(NFKTrainingSettingGradientNorm, kind: NFKModelOptionKindNumber, title: "Gradient norm",
                help: "The bound on the global gradient norm. 0 bounds nothing.", defaultValue: norm, minimum: 0)
    }

    static func trainingRank(_ rank: Int) -> NFKModelOption {
        .option(NFKTrainingSettingRank, kind: NFKModelOptionKindInteger, title: "Rank",
                help: "The adapters' size. A higher rank holds more detail and makes a larger file.", defaultValue: rank,
                minimum: 1, maximum: 128, step: 1)
    }

    static var trainingAlpha: NFKModelOption {
        .option(NFKTrainingSettingAlpha, kind: NFKModelOptionKindNumber, title: "Alpha",
                help: "The adapters' strength is alpha over rank. 0 follows the rank, a strength of 1.", defaultValue: 0,
                minimum: 0)
    }

    static func trainingWeightDecay(_ decay: Float) -> NFKModelOption {
        .option(NFKTrainingSettingWeightDecay, kind: NFKModelOptionKindNumber, title: "Weight decay",
                help: "AdamW's decoupled weight decay.", defaultValue: Double(decay.description) ?? Double(decay), minimum: 0)
    }

    static func trainingRecomputesBlocks(_ recomputes: Bool) -> NFKModelOption {
        .option(NFKMLXTrainingSettingKey.recomputesBlocks, kind: NFKModelOptionKindBoolean, title: "Recompute blocks",
                help: "Holds one block's activations at a time, for less memory and longer steps.", defaultValue: recomputes)
    }

    static var trainingSeed: NFKModelOption {
        .option(NFKTrainingSettingSeed, kind: NFKModelOptionKindInteger, title: "Seed",
                help: "The seed of every draw the run makes.", defaultValue: 0)
    }
}

extension NFKTrainingMemoryEstimate {

    /// The estimate of a run beside a recorded one: the recorded peak at the recorded sizes, the same figure as a bound
    /// where every size is at most the recorded one, and none past it. A size of 0 is one the items decide, so it has no
    /// estimate. `holdsLess` marks a run known to hold less at the same sizes.
    static func recorded(_ byteCount: Int, sizes: [(size: Int, recorded: Int)], holdsLess: Bool = false)
        -> NFKTrainingMemoryEstimate {
        guard sizes.allSatisfy({ (1 ... $0.recorded).contains($0.size) }) else { return .unknown() }
        let isRecorded = !holdsLess && sizes.allSatisfy { $0.size == $0.recorded }
        return NFKTrainingMemoryEstimate(
            peakByteCount: byteCount, basis: isRecorded ? NFKTrainingMemoryBasisMeasured : NFKTrainingMemoryBasisApproximate)
    }
}

/// The weights of a model whose release is one file.
enum NFKMLXTrainingWeightsFile {

    /// The file `modelURL` names, or the file named `name` in the folder it names; nil when neither is there.
    static func url(in modelURL: URL, named name: String) -> URL? {
        let files = FileManager.default
        var isDirectory: ObjCBool = false
        guard files.fileExists(atPath: modelURL.path, isDirectory: &isDirectory) else { return nil }
        guard isDirectory.boolValue else { return modelURL }
        let file = modelURL.appendingPathComponent(name)
        return files.fileExists(atPath: file.path) ? file : nil
    }

    /// The problem of a folder without the file. A model that is missing altogether is the core's own problem.
    static func problems(with request: NFKTrainingRequest, named name: String) -> [NFKTrainingProblem] {
        guard FileManager.default.fileExists(atPath: request.modelURL.path), url(in: request.modelURL, named: name) == nil else {
            return []
        }
        return [NFKTrainingProblem(key: "modelURL", code: NFKTrainingProblemMissingModel,
                                   message: "The folder \(request.modelURL.lastPathComponent) holds no \(name).")]
    }

    /// The file ``url(in:named:)`` finds, for a run whose request had no problem when it started.
    static func required(in modelURL: URL, named name: String) throws -> URL {
        guard let url = url(in: modelURL, named: name) else {
            throw NFKMLXError.checkpointNotReadable("\(modelURL.lastPathComponent) holds no \(name)")
        }
        return url
    }
}
