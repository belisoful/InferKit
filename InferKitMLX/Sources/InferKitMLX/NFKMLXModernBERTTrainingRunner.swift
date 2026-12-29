//
//  NFKMLXModernBERTTrainingRunner.swift
//  InferKitMLX
//
//  The ModernBERT reranker's recipe under NFKMLXTrainingEngine. NFKMLXModernBERTTraining.swift holds the recipe itself.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX

/// The ModernBERT reranker trained on an app's own judgments.
///
/// @discussion An item is a query under `NFKInputPrompt` and its documents under `NFKInputDocuments`, with each document's
/// label, from 0 to 1, under ``NFKMLXRerankKey/scores`` in `NFKOutputStructured`: the keys a ranking is asked and answered
/// with. Each document and its query are one pair of the run. The output holds the release's weights under their
/// published names and takes the place of `model.safetensors` in a copy of the release folder.
struct NFKMLXModernBERTTrainingRunner: NFKMLXTrainingRunner {
    static let tokenizerName = "tokenizer.json"
    private static let head = "head"
    private static let everything = "everything"
    /// The longest pair by default, and the length the memory is recorded at. The reference reads up to 8,192 tokens,
    /// which a full batch of long documents cannot hold on a Mac of 32 GB.
    private static let recordedTokens = 512

    let recipe: NFKTrainingRecipe
    private let reranker: @Sendable (URL) throws -> NFKMLXModernBERTReranker

    init(reranker: @escaping @Sendable (URL) throws -> NFKMLXModernBERTReranker = {
        try NFKMLXModernBERTReranker.reranker(directoryURL: $0)
    }) {
        self.reranker = reranker
        recipe = NFKTrainingRecipe(
            identifier: "\(NFKMLXModernBERTReranker.modelName)/full", modelIdentifier: NFKMLXModernBERTReranker.modelName,
            displayName: "Reranker fine-tune",
            summary: "Teaches the reranker which documents answer your queries. The output takes the place of "
                + "model.safetensors in a copy of the release folder.",
            level: NFKTrainingLevelFull,
            inputPorts: [.input(NFKInputPrompt, required: true, title: "Query", help: "The query the documents are ranked for."),
                         .input(NFKInputDocuments, required: true, title: "Documents",
                                help: "The documents, as strings: some that answer the query and some that do not.")],
            outputPorts: [.output(NFKOutputStructured, required: true, title: "Labels",
                                  help: "Under \"\(NFKMLXRerankKey.scores)\", one number for each document: 1 where it answers "
                                      + "the query, 0 where it does not, or a grade between them.")],
            settings: Self.settings(NFKMLXModernBERTFineTuneOptions()),
            outputKind: NFKTrainingOutputKindWeights, adapterBase: nil,
            // The rate climbs and falls over the run's own length.
            canExtendSteps: false, problem: nil)
    }

    private static func settings(_ options: NFKMLXModernBERTFineTuneOptions) -> [NFKModelOption] {
        [
            .trainingSteps(options.steps),
            .trainingBatchSize(options.batchSize, reading: "pairs of a query and a document"),
            .trainingAccumulation(options.accumulationSteps),
            .trainingLearningRate(options.learningRate, help: "AdamW's highest rate. It climbs over the first tenth of "
                                  + "the run and then falls linearly to zero."),
            .trainingGradientNorm(Double(options.clipGradientNorm)),
            .option(NFKMLXTrainingSettingKey.positiveWeight, kind: NFKModelOptionKindNumber, title: "Relevant weight",
                    help: "The weight on a relevant pair. 0 takes the irrelevant pairs per relevant one.",
                    defaultValue: options.positiveWeight, minimum: 0),
            .option(NFKMLXTrainingSettingKey.maximumTokens, kind: NFKModelOptionKindInteger, title: "Longest pair",
                    help: "The tokens above which a pair's longer side is cut. Memory climbs steeply with it: 8 pairs of "
                        + "2,048 tokens take more than 27 GB. Recomputing blocks lowers that.",
                    defaultValue: Self.recordedTokens, minimum: 4,
                    maximum: NSNumber(value: NFKMLXModernBERTReranker.maximumTokenCount), step: 1),
            .option(NFKMLXTrainingSettingKey.trainable, kind: NFKModelOptionKindChoice, title: "Trains",
                    help: "The whole network, as its authors train it, or the layers that write the score alone.",
                    defaultValue: everything, choices: [(everything, "Everything"), (head, "Head")]),
            .option(NFKMLXTrainingSettingKey.recomputesBlocks, kind: NFKModelOptionKindBoolean, title: "Recompute blocks",
                    help: "Holds one block's activations at a time, for less memory and longer steps.",
                    defaultValue: options.recomputesBlocksInBackward),
            .option(NFKMLXTrainingSettingKey.halfPrecision, kind: NFKModelOptionKindBoolean, title: "Half precision",
                    help: "Computes the passes in bfloat16. The weights stay float32.",
                    defaultValue: options.trainsInHalfPrecision),
            .trainingSeed,
        ]
    }

    /// Peaks on an M1 Max over 25 steps, rounded up. Half precision is not recorded.
    private static let peaks: [(pairs: Int, tokens: Int, recomputes: Bool, byteCount: Int)] = [
        (2, 2048, true, 4_890_000_000), (1, 2048, false, 9_950_000_000), (8, recordedTokens, false, 10_420_000_000),
        (2, 2048, false, 17_780_000_000),
    ]

    /// The smallest recorded peak that covers the run: recomputing blocks holds less than not doing it.
    func memoryEstimate(for request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> NFKTrainingMemoryEstimate {
        let pairs = settings.integer(NFKTrainingSettingBatchSize), tokens = settings.integer(NFKMLXTrainingSettingKey.maximumTokens)
        let recomputes = settings.boolean(NFKMLXTrainingSettingKey.recomputesBlocks)
        guard !settings.boolean(NFKMLXTrainingSettingKey.halfPrecision),
              let peak = Self.peaks.first(where: { pairs <= $0.pairs && tokens <= $0.tokens && (recomputes || !$0.recomputes) }) else {
            return .unknown()
        }
        return .recorded(peak.byteCount, sizes: [(pairs, peak.pairs), (tokens, peak.tokens)],
                         holdsLess: recomputes != peak.recomputes
                             || settings.string(NFKMLXTrainingSettingKey.trainable) == Self.head)
    }

    func problems(with request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> [NFKTrainingProblem] {
        NFKMLXTrainingWeightsFile.problems(with: request, named: Self.tokenizerName)
    }

    func run(_ run: NFKMLXTrainingRun) throws {
        let settings = run.settings
        let pairs = try run.readItems { item, _ in try Self.pairs(item) }.flatMap { $0 }
        let reranker = try run.load { try self.reranker(run.request.modelURL) }
        let norm = settings.number(NFKTrainingSettingGradientNorm)
        let weight = settings.number(NFKMLXTrainingSettingKey.positiveWeight)
        try run.train(reranker.net, save: { net, url in
            try NFKMLXReleaseCopy.write(Dictionary(uniqueKeysWithValues: net.parameters().flattened()), to: url)
        }, body: { checkpoint, observer in
            try reranker.fineTune(
                pairs: pairs, steps: settings.steps, batchSize: settings.integer(NFKTrainingSettingBatchSize),
                trainable: settings.string(NFKMLXTrainingSettingKey.trainable) == Self.head ? .head : .all,
                objective: weight > 0 ? NFKMLXModernBERTObjective(positiveWeight: weight) : nil,
                learningRate: settings.number(NFKTrainingSettingLearningRate),
                maximumTokens: settings.integer(NFKMLXTrainingSettingKey.maximumTokens),
                clipGradientNorm: norm > 0 ? norm : nil,
                recomputesBlocksInBackward: settings.boolean(NFKMLXTrainingSettingKey.recomputesBlocks), seed: settings.seed,
                accumulationSteps: settings.integer(NFKMLXTrainingSettingKey.accumulationSteps),
                precision: settings.boolean(NFKMLXTrainingSettingKey.halfPrecision) ? .bfloat16 : .float32,
                checkpoint: checkpoint, observer: observer)
        })
    }

    private static func pairs(_ item: NFKTrainingItem) throws -> [NFKMLXModernBERTTrainingPair] {
        guard let query = item.inputs[NFKInputPrompt] as? String, let documents = item.inputs[NFKInputDocuments] as? [String],
              let answer = item.outputs[NFKOutputStructured] as? [String: Any],
              let labels = answer[NFKMLXRerankKey.scores] as? [NSNumber] else {
            throw NFKMLXTrainingRun.error(.unusableItem, "It needs a query, documents as strings, and a number for each document "
                                          + "under \"\(NFKMLXRerankKey.scores)\".")
        }
        guard !documents.isEmpty, documents.count == labels.count else {
            throw NFKMLXTrainingRun.error(.unusableItem, "It has \(documents.count) documents and \(labels.count) labels.")
        }
        guard labels.allSatisfy({ (0 ... 1).contains($0.floatValue) }) else {
            throw NFKMLXTrainingRun.error(.unusableItem, "A label is a number from 0 to 1.")
        }
        return zip(documents, labels).map { NFKMLXModernBERTTrainingPair(query: query, document: $0, label: $1.floatValue) }
    }
}
