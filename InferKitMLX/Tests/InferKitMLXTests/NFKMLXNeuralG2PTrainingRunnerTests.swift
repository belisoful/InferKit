//
//  NFKMLXNeuralG2PTrainingRunnerTests.swift
//  InferKitMLXTests
//
//  The pronunciation model's recipe under the training engine: a small model taught a few words, stopped and
//  resumed, and continued from the voice's folder.
//

import InferKit
import MLX
import XCTest
@testable import InferKitMLX

final class NFKMLXNeuralG2PTrainingRunnerTests: XCTestCase {
    private var directory: URL!
    private static let recipeName = "fastspeech2-voice/pronunciation"
    private static let symbols = ["<blank>", "<unk>", "K", "S", "AE1", "T", "D", "AO1", "G", "IH1"]
    private static let words = [("cat", "K AE1 T"), ("dog", "D AO1 G"), ("sit", "S IH1 T"), ("kit", "K IH1 T"), ("sad", "S AE1 D")]

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let vocabulary = Dictionary(uniqueKeysWithValues: Self.symbols.enumerated().map { ($1, $0) })
        try JSONSerialization.data(withJSONObject: vocabulary)
            .write(to: directory.appendingPathComponent(NFKMLXNeuralG2PTrainingRunner.vocabularyName))
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: directory)
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
    }

    // MARK: Fixtures

    private static var configuration: NFKMLXG2PConfiguration {
        var configuration = NFKMLXG2PConfiguration()
        configuration.phonemeVocab = symbols.count
        configuration.state = 64
        configuration.encoderLayers = 1
        configuration.decoderLayers = 1
        configuration.maxLength = 12
        return configuration
    }

    private let engine = NFKMLXTrainingEngine(runners: [NFKMLXNeuralG2PTrainingRunner(configuration: configuration)])

    private func request(output: String, steps: Int, words: [(String, String)] = words) -> NFKTrainingRequest {
        let items = words.map { NFKTrainingItem(inputs: [NFKInputPrompt: $0.0], outputs: [NFKOutputText: $0.1]) }
        let request = NFKTrainingRequest(recipeIdentifier: Self.recipeName, modelURL: directory,
                                         items: NFKTrainingItemList(items: items),
                                         outputURL: directory.appendingPathComponent(output))
        request.settings = [NFKTrainingSettingSteps: steps, NFKTrainingSettingBatchSize: 5, NFKTrainingSettingLearningRate: 3e-3,
                            NFKTrainingSettingSeed: 4]
        return request
    }

    @discardableResult
    private func finish(_ job: NFKTrainingJob) -> NFKTrainingJob {
        let ended = expectation(description: "ended")
        job.completionHandler = { _ in ended.fulfill() }
        wait(for: [ended], timeout: 240)
        return job
    }

    private func weights(_ url: URL) throws -> [String: [Float]] {
        try loadArrays(url: url).mapValues { $0.asArray(Float.self) }
    }

    // MARK: The recipe

    func testTheEngineListsTheRecipeForTheVoice() throws {
        let recipe = try XCTUnwrap(NFKMLXTrainingEngine.shared.recipe(withIdentifier: Self.recipeName))
        XCTAssertEqual(recipe.modelIdentifier, NFKMLXFastSpeech2.voiceModelName)
        XCTAssertNotNil(NFKModelCatalog.shared.descriptor(withIdentifier: recipe.modelIdentifier))
        XCTAssertEqual(recipe.inputPorts.map(\.key), [NFKInputPrompt])
        XCTAssertEqual(recipe.outputPorts.map(\.key), [NFKOutputText])
        XCTAssertFalse(recipe.canExtendSteps)
    }

    func testAFolderWithoutTheVocabularyIsAProblem() throws {
        let request = request(output: "g2p.safetensors", steps: 1)
        XCTAssertEqual(engine.problems(with: request), [])
        let empty = directory.appendingPathComponent("empty", isDirectory: true)
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        request.modelURL = empty
        XCTAssertEqual(engine.problems(with: request).map(\.code), [NFKTrainingProblemMissingModel])
    }

    // MARK: Runs

    func testARunTeachesItsWordsAndTheNextContinuesFromTheFolder() throws {
        try requireMLXRuntime()
        let first = request(output: NFKMLXFastSpeech2.g2pFileName, steps: 300)
        let job = finish(try engine.startTraining(first))
        XCTAssertNil(job.error)
        let g2p = NFKMLXNeuralG2P(configuration: Self.configuration, phonemeSymbols: Self.symbols)
        try g2p.loadWeights(from: first.outputURL)
        for (word, said) in Self.words {
            XCTAssertEqual(g2p.phonemes(for: word).joined(separator: " "), said, word)
        }
        let next = finish(try engine.startTraining(request(output: "next.safetensors", steps: 1)))
        XCTAssertNil(next.error)
        XCTAssertLessThan(try XCTUnwrap(next.stepReports.first).loss, 0.5 * job.stepReports[0].loss)
    }

    func testAStoppedAndResumedRunEqualsAnUninterruptedOne() throws {
        try requireMLXRuntime()
        let whole = request(output: "whole.safetensors", steps: 6)
        whole.settings[NFKTrainingSettingBatchSize] = 2
        whole.checkpointDirectoryURL = directory.appendingPathComponent("checkpoints")
        whole.checkpointInterval = 3
        let wholeJob = finish(try engine.startTraining(whole))
        XCTAssertNil(wholeJob.error)

        let rest = request(output: "rest.safetensors", steps: 6)
        rest.settings[NFKTrainingSettingBatchSize] = 2
        rest.resumeCheckpointURL = try XCTUnwrap(wholeJob.checkpoints.first).directoryURL
        let resumed = finish(try engine.startTraining(rest))
        XCTAssertNil(resumed.error)
        XCTAssertEqual(resumed.stepReports.map(\.loss), wholeJob.stepReports.suffix(3).map(\.loss))
        XCTAssertEqual(try weights(rest.outputURL), try weights(whole.outputURL))
    }

    func testAnUnknownPhonemeEndsTheRunByItsIndex() throws {
        try requireMLXRuntime()
        let job = finish(try engine.startTraining(request(output: "out.safetensors", steps: 2,
                                                          words: [("cat", "K AE1 T"), ("zoo", "Z UW1")])))
        let error = try XCTUnwrap(job.error) as NSError
        XCTAssertEqual(error.code, NFKTrainingError.unusableItem.rawValue)
        XCTAssertTrue(error.localizedDescription.contains("zoo"), error.localizedDescription)
        XCTAssertEqual((error.userInfo[NFKTrainingProblemsKey] as? [NFKTrainingProblem])?.first?.itemIndex, 1)
    }
}
