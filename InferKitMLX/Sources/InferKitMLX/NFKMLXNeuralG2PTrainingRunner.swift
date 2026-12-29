//
//  NFKMLXNeuralG2PTrainingRunner.swift
//  InferKitMLX
//
//  The pronunciation model's recipe under NFKMLXTrainingEngine. NFKMLXNeuralG2PTraining.swift holds the recipe itself.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX
import MLXRandom

/// The model that gives the FastSpeech2 voice its pronunciations, trained on an app's own words.
///
/// @discussion The model given is the voice's release folder, whose `vocab.json` names the phonemes. A run continues
/// from the folder's `g2p.safetensors` where there is one, and starts from random weights where there is none. An item
/// is a word under `NFKInputPrompt` and its phonemes, separated by spaces, under `NFKOutputText`.
struct NFKMLXNeuralG2PTrainingRunner: NFKMLXTrainingRunner {
    static let vocabularyName = "vocab.json"

    let recipe: NFKTrainingRecipe
    private let configuration: NFKMLXG2PConfiguration

    init(configuration: NFKMLXG2PConfiguration = .init()) {
        self.configuration = configuration
        let options = NFKMLXNeuralG2PFineTuneOptions()
        recipe = NFKTrainingRecipe(
            identifier: "\(NFKMLXFastSpeech2.voiceModelName)/pronunciation", modelIdentifier: NFKMLXFastSpeech2.voiceModelName,
            displayName: "Pronunciation",
            summary: "Teaches the voice to read text: how each word is said. Saved as \(NFKMLXFastSpeech2.g2pFileName) in "
                + "the voice's folder, the output replaces phoneme symbols in the prompt.",
            level: NFKTrainingLevelFull,
            inputPorts: [.input(NFKInputPrompt, required: true, title: "Word", help: "One word, as it is spelled.")],
            outputPorts: [.output(NFKOutputText, required: true, title: "Phonemes",
                                  help: "The voice's phoneme symbols separated by spaces, such as HH AH0 L OW1.")],
            settings: [
                .trainingSteps(options.steps),
                .trainingBatchSize(options.batchSize, reading: "words"),
                .trainingLearningRate(options.learningRate, help: "Adam's highest rate. It climbs over the first "
                                      + "tenth of the run and then falls linearly to zero."),
                .trainingGradientNorm(1),
                .trainingSeed,
            ],
            outputKind: NFKTrainingOutputKindWeights, adapterBase: nil,
            // The rate climbs and falls over the run's own length.
            canExtendSteps: false, problem: nil)
    }

    func problems(with request: NFKTrainingRequest, settings: NFKMLXTrainingSettings) -> [NFKTrainingProblem] {
        NFKMLXTrainingWeightsFile.problems(with: request, named: Self.vocabularyName)
    }

    func run(_ run: NFKMLXTrainingRun) throws {
        let settings = run.settings
        // The words are checked against the model's own phonemes, and it takes a few megabytes.
        let g2p = try run.load { try model(at: run.request.modelURL, seed: settings.seed) }
        let words = try run.readItems { item, _ in
            guard let word = item.inputs[NFKInputPrompt] as? String, let said = item.outputs[NFKOutputText] as? String else {
                throw NFKMLXTrainingRun.error(.unusableItem, "Its word and its phonemes are not both text.")
            }
            let entry = NFKMLXPronunciation(word: word, phonemes: said.split(whereSeparator: \.isWhitespace).map(String.init))
            _ = try g2p.ids(entry)
            return entry
        }
        let norm = settings.number(NFKTrainingSettingGradientNorm)
        var order = NFKMLXTrainingOrder(count: words.count, batchSize: settings.integer(NFKTrainingSettingBatchSize),
                                        seed: settings.seed)
        try run.train(g2p.model, save: { try NFKMLXWeights.save($0, to: $1) }, body: { checkpoint, observer in
            try NFKMLXNeuralG2P.fineTune(
                g2p, pronunciations: { step in order.batch(at: step).map { words[$0] } },
                learningRate: settings.number(NFKTrainingSettingLearningRate), steps: settings.steps,
                clipGradientNorm: norm > 0 ? norm : nil, checkpoint: checkpoint, observer: observer)
        })
    }

    private func model(at modelURL: URL, seed: UInt64) throws -> NFKMLXNeuralG2P {
        let vocabulary = try NFKMLXTrainingWeightsFile.required(in: modelURL, named: Self.vocabularyName)
        let symbols = NFKMLXFastSpeech2.phonemeSymbols(try NFKMLXFastSpeech2.vocabulary(contentsOf: vocabulary))
        guard symbols.count <= configuration.phonemeVocab else {
            throw NFKMLXError.unsupportedConfiguration("\(vocabulary.lastPathComponent) names \(symbols.count) symbols, and the "
                                                       + "pronunciation model holds \(configuration.phonemeVocab)")
        }
        let g2p = withRandomState(MLXRandom.RandomState(seed: seed)) {
            NFKMLXNeuralG2P(configuration: configuration, phonemeSymbols: symbols)
        }
        let earlier = vocabulary.deletingLastPathComponent().appendingPathComponent(NFKMLXFastSpeech2.g2pFileName)
        if FileManager.default.fileExists(atPath: earlier.path) {
            try g2p.loadWeights(from: earlier)
        }
        return g2p
    }
}
