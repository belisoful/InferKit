//
//  NFKMLXModernBERTTrainingRunnerTests.swift
//  InferKitMLXTests
//
//  The reranker's recipe under the training engine: a tiny reranker stopped and resumed, and the release taught a
//  preference.
//

import InferKit
import MLX
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXModernBERTTrainingRunnerTests: XCTestCase {
    private var directory: URL!
    private static let recipeName = "\(NFKMLXModernBERTReranker.modelName)/full"
    private static let sky = "the sky is blue", bread = "bread needs yeast"

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    /// A byte-level tokenizer over the printable characters, written as a release writes its own.
    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var vocabulary = [String: Int]()
        for scalar in 33 ... 126 {
            vocabulary[String(UnicodeScalar(UInt8(scalar)))] = vocabulary.count
        }
        vocabulary["\u{0120}"] = vocabulary.count
        let tokenizer: [String: Any] = ["version": "1.0", "model": ["type": "BPE", "vocab": vocabulary, "merges": [String]()]]
        try JSONSerialization.data(withJSONObject: tokenizer)
            .write(to: directory.appendingPathComponent(NFKMLXModernBERTTrainingRunner.tokenizerName))
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: directory)
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
    }

    // MARK: Fixtures

    private static let tiny = NFKMLXModernBertConfiguration(
        hiddenSize: 32, layerCount: 4, headCount: 2, intermediateSize: 48, vocabularySize: 50_368, localAttention: 6)

    private let engine = NFKMLXTrainingEngine(runners: [NFKMLXModernBERTTrainingRunner(reranker: { url in
        guard let tokenizer = NFKMLXModernBERTReranker.byteLevelTokenizer(inDirectory: url) else {
            throw NFKMLXError.checkpointNotReadable("no tokenizer")
        }
        let net = withRandomState(MLXRandom.RandomState(seed: 8)) { NFKMLXModernBertRerankerNet(tiny) }
        return NFKMLXModernBERTReranker(network: net, tokenizer: tokenizer)
    })])

    private func item(_ query: String, _ documents: [String], _ labels: [NSNumber]) -> NFKTrainingItem {
        NFKTrainingItem(inputs: [NFKInputPrompt: query, NFKInputDocuments: documents],
                        outputs: [NFKOutputStructured: [NFKMLXRerankKey.scores: labels]])
    }

    private func judgments() -> [NFKTrainingItem] {
        [item("color of the sky", [Self.sky, Self.bread], [1, 0]), item("how to bake bread", [Self.sky, Self.bread], [0, 1]),
         item("what is blue", [Self.sky], [1])]
    }

    private func request(output: String, items: [NFKTrainingItem], model: URL? = nil) -> NFKTrainingRequest {
        let request = NFKTrainingRequest(recipeIdentifier: Self.recipeName, modelURL: model ?? directory,
                                         items: NFKTrainingItemList(items: items),
                                         outputURL: directory.appendingPathComponent(output))
        request.settings = [NFKTrainingSettingSteps: 6, NFKTrainingSettingBatchSize: 2, NFKTrainingSettingLearningRate: 1e-3,
                            NFKTrainingSettingSeed: 7]
        return request
    }

    @discardableResult
    private func finish(_ job: NFKTrainingJob, within seconds: TimeInterval = 240) -> NFKTrainingJob {
        let ended = expectation(description: "ended")
        job.completionHandler = { _ in ended.fulfill() }
        wait(for: [ended], timeout: seconds)
        return job
    }

    private func weights(_ url: URL) throws -> [String: [Float]] {
        try loadArrays(url: url).mapValues { $0.asArray(Float.self) }
    }

    // MARK: The recipe

    func testTheRecipesItemsHoldWhatTheModelAsksAndAnswers() throws {
        let recipe = try XCTUnwrap(NFKMLXTrainingEngine.shared.recipe(withIdentifier: Self.recipeName))
        let descriptor = try XCTUnwrap(NFKModelCatalog.shared.descriptor(withIdentifier: recipe.modelIdentifier))
        XCTAssertEqual(recipe.inputPorts.map(\.key), descriptor.inputs.map(\.key))
        XCTAssertEqual(recipe.outputPorts.map(\.key), descriptor.outputs.map(\.key))
        XCTAssertEqual(engine.problems(with: request(output: "out.safetensors", items: judgments())), [])
    }

    func testTheMemoryIsTheSmallestRecordedPeakThatCoversTheRun() throws {
        let request = request(output: "out.safetensors", items: judgments())
        let pairs = NFKTrainingSettingBatchSize, tokens = NFKMLXTrainingSettingKey.maximumTokens
        let recomputes = NFKMLXTrainingSettingKey.recomputesBlocks
        func check(_ settings: [String: Any], _ bytes: Int?, _ basis: String, line: UInt = #line) {
            request.settings = settings
            let estimate = NFKMLXTrainingEngine.shared.memoryEstimate(for: request)
            XCTAssertEqual(estimate.peakByteCount?.intValue, bytes, line: line)
            XCTAssertEqual(estimate.basis, basis, line: line)
        }
        let measured = NFKTrainingMemoryBasisMeasured, bound = NFKTrainingMemoryBasisApproximate
        let unknown = NFKTrainingMemoryBasisUnknown
        check([:], 10_420_000_000, measured)
        check([pairs: 1, tokens: 2048], 9_950_000_000, measured)
        check([pairs: 2, tokens: 2048], 17_780_000_000, measured)
        check([pairs: 2, tokens: 2048, recomputes: true], 4_890_000_000, measured)

        check([tokens: 128], 10_420_000_000, bound)
        check([recomputes: true], 10_420_000_000, bound)
        check([NFKMLXTrainingSettingKey.trainable: "head"], 10_420_000_000, bound)
        check([pairs: 2, tokens: 1024], 17_780_000_000, bound)
        check([pairs: 1, recomputes: true], 4_890_000_000, bound)

        check([pairs: 9], nil, unknown)
        check([tokens: 513], nil, unknown)
        check([NFKMLXTrainingSettingKey.halfPrecision: true], nil, unknown)
    }

    // MARK: Runs

    /// The head alone trains here: a token that repeats adds to its embedding's gradient in no fixed order on the GPU,
    /// so two uninterrupted runs of the whole network differ from each other.
    func testAStoppedAndResumedRunEqualsAnUninterruptedOne() throws {
        try requireMLXRuntime()
        let whole = request(output: "whole.safetensors", items: judgments())
        whole.checkpointDirectoryURL = directory.appendingPathComponent("checkpoints")
        whole.checkpointInterval = 3
        whole.settings[NFKMLXTrainingSettingKey.trainable] = "head"
        let wholeJob = finish(try engine.startTraining(whole))
        XCTAssertNil(wholeJob.error)

        let rest = request(output: "rest.safetensors", items: judgments())
        rest.settings[NFKMLXTrainingSettingKey.trainable] = "head"
        rest.resumeCheckpointURL = try XCTUnwrap(wholeJob.checkpoints.first).directoryURL
        let resumed = finish(try engine.startTraining(rest))
        XCTAssertNil(resumed.error)
        XCTAssertEqual(resumed.stepReports.map(\.loss), wholeJob.stepReports.suffix(3).map(\.loss))
        XCTAssertEqual(try weights(rest.outputURL), try weights(whole.outputURL))
    }

    func testAResumedRunOfTheWholeNetworkContinuesWhereItStopped() throws {
        try requireMLXRuntime()
        let whole = request(output: "whole.safetensors", items: judgments())
        whole.checkpointDirectoryURL = directory.appendingPathComponent("checkpoints")
        whole.checkpointInterval = 3
        try assertResumingContinues(whole, resumed: request(output: "rest.safetensors", items: judgments()), with: engine)
    }

    func testACheckpointRestoresEveryWeightAndMomentExactly() throws {
        try requireMLXRuntime()
        let run = request(output: "run.safetensors", items: judgments())
        run.checkpointDirectoryURL = directory.appendingPathComponent("checkpoints")
        run.checkpointInterval = 3
        let job = finish(try engine.startTraining(run))
        XCTAssertNil(job.error)
        let probe = NFKMLXTrainingRestoreProbe(
            recipe: try XCTUnwrap(engine.recipe(withIdentifier: Self.recipeName)),
            network: { NFKMLXModernBertRerankerNet(Self.tiny) },
            optimizer: { _ in NFKMLXReferenceOptimizers.adamW(learningRate: 1e-3, weightDecay: 0) },
            drawsRandomNumbers: false)
        try assertRestoringIsExact(try XCTUnwrap(job.checkpoints.first), through: probe,
                                   request: request(output: "again.safetensors", items: judgments()))
    }

    func testLabelsThatDoNotFitTheDocumentsEndTheRunByTheirIndex() throws {
        try requireMLXRuntime()
        for labels in [[1], [1, 2]] as [[NSNumber]] {
            let items = [judgments()[0], item("what is blue", [Self.sky, Self.bread], labels)]
            let job = finish(try engine.startTraining(request(output: "out.safetensors", items: items)))
            let error = try XCTUnwrap(job.error) as NSError
            XCTAssertEqual(error.code, NFKTrainingError.unusableItem.rawValue)
            XCTAssertEqual((error.userInfo[NFKTrainingProblemsKey] as? [NFKTrainingProblem])?.first?.itemIndex, 1)
        }
    }

    // MARK: The release

    /// The default batch over documents of a stated length, for the memory a run takes. IK_MODERNBERT_MEMORY_TOKENS states
    /// the tokens each pair is cut to, IK_MODERNBERT_MEMORY_PAIRS the batch, and IK_MODERNBERT_MEMORY_RECOMPUTE recomputes
    /// the blocks.
    func testTheDefaultBatchRunsOnTheRelease() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_MODERNBERT_RERANKER"] else {
            throw XCTSkip("set IK_VAL_MODERNBERT_RERANKER to the gte-reranker-modernbert-base directory")
        }
        let environment = ProcessInfo.processInfo.environment
        let tokens = environment["IK_MODERNBERT_MEMORY_TOKENS"].flatMap { Int($0) } ?? 512
        let pairs = environment["IK_MODERNBERT_MEMORY_PAIRS"].flatMap { Int($0) } ?? 8
        let recomputes = environment["IK_MODERNBERT_MEMORY_RECOMPUTE"] != nil
        let documents = (0 ..< 8).map { index in
            Array(repeating: index % 2 == 0 ? Self.sky : Self.bread, count: tokens / 4).joined(separator: " ")
        }
        let labels = (0 ..< 8).map { NSNumber(value: 1 - $0 % 2) }
        let request = request(output: "tuned.safetensors", items: [item("color of the sky", documents, labels)],
                              model: URL(fileURLWithPath: path))
        request.settings = [NFKTrainingSettingSteps: NFKMLXTrainingMemoryProbe.steps(or: 2),
                            NFKTrainingSettingBatchSize: pairs, NFKMLXTrainingSettingKey.maximumTokens: tokens,
                            NFKMLXTrainingSettingKey.recomputesBlocks: recomputes]
        NFKMLXGPU.resetPeakMemory()
        let job = finish(try NFKMLXTrainingEngine.shared.startTraining(request), within: 1800)
        XCTAssertNil(job.error)
        NFKMLXTrainingMemoryProbe.printPeaks(of: "modernbert batch \(pairs), \(tokens) tokens\(recomputes ? ", recomputed" : "")", job)
    }

    func testTheReleaseLearnsAPreferenceAndItsOutputReplacesTheWeights() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_MODERNBERT_RERANKER"] else {
            throw XCTSkip("set IK_VAL_MODERNBERT_RERANKER to the gte-reranker-modernbert-base directory")
        }
        let release = URL(fileURLWithPath: path), query = "color of the sky"
        // The release prefers the first document; the item teaches it the second.
        let request = request(output: "tuned.safetensors", items: [item(query, [Self.sky, Self.bread], [0, 1])], model: release)
        request.settings = [NFKTrainingSettingSteps: 20, NFKTrainingSettingBatchSize: 2]
        NFKMLXGPU.resetPeakMemory()
        let job = finish(try NFKMLXTrainingEngine.shared.startTraining(request), within: 900)
        XCTAssertNil(job.error)
        NFKMLXTrainingMemoryProbe.printPeaks(of: "modernbert batch 2, short pairs", job)

        let copy = directory.appendingPathComponent("tuned", isDirectory: true)
        try FileManager.default.createDirectory(at: copy, withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: request.outputURL, to: copy.appendingPathComponent("model.safetensors"))
        try FileManager.default.copyItem(at: release.appendingPathComponent("tokenizer.json").resolvingSymlinksInPath(),
                                         to: copy.appendingPathComponent("tokenizer.json"))
        let tuned = try NFKMLXModernBERTReranker.reranker(directoryURL: copy)
        XCTAssertEqual(tuned.rankedIndices(query: query, documents: [Self.sky, Self.bread]), [1, 0])
    }
}
