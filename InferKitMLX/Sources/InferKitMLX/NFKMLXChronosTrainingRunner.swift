//
//  NFKMLXChronosTrainingRunner.swift
//  InferKitMLX
//
//  Chronos-Bolt's recipe under NFKMLXTrainingEngine. NFKMLXChronosTraining.swift holds the recipe itself.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX

/// Chronos-Bolt trained on an app's own series.
///
/// @discussion An item is one series under ``NFKMLXForecastKey/series``, the key a forecast reads it from. It has no
/// outputs: each step cuts a window from a series, and the values after the cut are the wanted ones.
struct NFKMLXChronosTrainingRunner: NFKMLXTrainingRunner {
    static let weightsName = "model.safetensors"
    private static let head = "head"
    private static let everything = "everything"

    let recipe: NFKTrainingRecipe
    private let network: @Sendable (URL) throws -> NFKMLXChronosNet

    init(configuration: NFKMLXChronosConfiguration = .init(),
         network: @escaping @Sendable (URL) throws -> NFKMLXChronosNet = {
             try NFKMLXChronos.network(weightsURL: NFKMLXTrainingWeightsFile.required(in: $0, named: Self.weightsName))
         }) {
        self.network = network
        recipe = NFKTrainingRecipe(
            identifier: "\(NFKMLXChronos.modelName)/full", modelIdentifier: NFKMLXChronos.modelName,
            displayName: "Chronos-Bolt fine-tune",
            summary: "Teaches the forecaster your own series, with the settings its authors fine-tune with.",
            level: NFKTrainingLevelFull,
            inputPorts: [.input(NFKMLXForecastKey.series, required: true, valueType: NFKModelValueTypeJSON, title: "Series",
                                help: "The observed values, oldest first, as an array of numbers longer than the horizon. "
                                    + "A NaN is a missing value.")],
            outputPorts: [],
            settings: Self.settings(configuration),
            outputKind: NFKTrainingOutputKindWeights, adapterBase: nil,
            // The rate falls to zero over the run's own length.
            canExtendSteps: false, problem: nil)
    }

    private static func settings(_ configuration: NFKMLXChronosConfiguration) -> [NFKModelOption] {
        let integer = NFKModelOptionKindInteger
        return [
            .trainingSteps(1000),
            .trainingBatchSize(32, reading: "windows"),
            .trainingLearningRate(1e-5, help: "AdamW's rate, which falls linearly to zero over the run."),
            .trainingGradientNorm(1),
            .option(NFKMLXForecastKey.horizon, kind: integer, title: "Horizon",
                    help: "How many values after the cut each window scores.", defaultValue: configuration.predictionLength,
                    minimum: 1, maximum: NSNumber(value: configuration.predictionLength), step: 1),
            .option(NFKMLXTrainingSettingKey.contextLength, kind: integer, title: "Context",
                    help: "The most values a window holds before the cut.", defaultValue: configuration.contextLength,
                    minimum: 1, maximum: NSNumber(value: configuration.contextLength), step: 1),
            .option(NFKMLXTrainingSettingKey.dropout, kind: NFKModelOptionKindNumber, title: "Dropout",
                    help: "The share of activations left out while the run trains.", defaultValue: 0.1, minimum: 0, maximum: 0.9),
            .option(NFKMLXTrainingSettingKey.trainable, kind: NFKModelOptionKindChoice, title: "Trains",
                    help: "The whole network, as its authors train it, or the block that writes the forecast alone.",
                    defaultValue: everything, choices: [(everything, "Everything"), (head, "Head")]),
            .trainingSeed,
        ]
    }

    /// Recorded on an M1 Max over 25 steps of windows that fill the context, rounded up.
    func memoryEstimate(for request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> NFKTrainingMemoryEstimate {
        .recorded(8_760_000_000, sizes: [(settings.integer(NFKTrainingSettingBatchSize), 32),
                                         (settings.integer(NFKMLXTrainingSettingKey.contextLength), 2048)],
                  holdsLess: settings.string(NFKMLXTrainingSettingKey.trainable) == Self.head)
    }

    func problems(with request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> [NFKTrainingProblem] {
        NFKMLXTrainingWeightsFile.problems(with: request, named: Self.weightsName)
    }

    func run(_ run: NFKMLXTrainingRun) throws {
        let settings = run.settings
        let horizon = settings.integer(NFKMLXForecastKey.horizon)
        let context = settings.integer(NFKMLXTrainingSettingKey.contextLength)
        let store = try run.prepareItems { item, _ in
            guard let series = item.inputs[NFKMLXForecastKey.series] as? [NSNumber] else {
                throw NFKMLXTrainingRun.error(.unusableItem, "Its series is not an array of numbers.")
            }
            guard series.count > horizon else {
                throw NFKMLXTrainingRun.error(.unusableItem, "Its series has \(series.count) values, and a window needs more "
                                              + "than the horizon's \(horizon).")
            }
            return ["series": MLXArray(series.map(\.floatValue))]
        }
        let net = try run.load { try network(run.request.modelURL) }
        let dropout = settings.number(NFKMLXTrainingSettingKey.dropout), norm = settings.number(NFKTrainingSettingGradientNorm)
        net.dropout = NFKMLXSeq2SeqDropout(dropout: dropout, attentionDropout: dropout, activationDropout: dropout)
        let size = settings.integer(NFKTrainingSettingBatchSize), seed = settings.seed
        var order = NFKMLXTrainingOrder(count: store.count, batchSize: size, seed: seed)
        try run.train(net, save: { try NFKMLXWeights.save($0, to: $1) }, body: { checkpoint, observer in
            try NFKMLXChronos.fineTune(
                net,
                windows: { step in
                    try order.batch(at: step).enumerated().map { slot, index in
                        guard let series = try store.arrays(at: index)["series"] else {
                            throw NFKMLXTrainingRun.error(.unusableItem, "An encoded item lost its arrays.")
                        }
                        return try NFKMLXChronos.trainingWindow(series.asArray(Float.self), horizon: horizon, contextLength: context,
                                                                seed: seed &+ UInt64(step * size + slot))
                    }
                },
                trainable: settings.string(NFKMLXTrainingSettingKey.trainable) == Self.head ? .head : .everything,
                learningRate: settings.number(NFKTrainingSettingLearningRate), steps: settings.steps,
                clipGradientNorm: norm > 0 ? norm : nil, checkpoint: checkpoint, seed: seed, observer: observer)
        })
    }
}
