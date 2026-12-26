//
//  NFKMLXModernBERTTrainingTests.swift
//  InferKitMLXTests
//
//  The ModernBERT reranker's fine-tune: the loss and every parameter's gradient on sentence-transformers' own
//  objective over transformers' model (`run_reference.py modernbert_reranker_loss`, IK_PARITY_MODERNBERT_RERANKER_LOSS),
//  how pairs are cut and padded, and train, save, reload round trips through the release loader.
//

import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXModernBERTTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_224)
    }

    override func tearDown() {
        for directory in directories {
            try? FileManager.default.removeItem(at: directory)
        }
        directories = []
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("modernbert-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    /// A small geometry whose vocabulary holds the marker and padding tokens at the ids given here.
    private static let tiny = NFKMLXModernBertConfiguration(
        hiddenSize: 32, layerCount: 4, headCount: 2, intermediateSize: 48, vocabularySize: 50_368, localAttention: 6)

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        let y = b.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        guard x.count == y.count else { return 0 }
        var dot = 0.0, nx = 0.0, ny = 0.0
        for index in x.indices {
            dot += x[index] * y[index]
            nx += x[index] * x[index]
            ny += y[index] * y[index]
        }
        return nx > 0 && ny > 0 ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
        })
    }

    // MARK: - The objective

    func testTheObjectiveAndItsGradientsMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_MODERNBERT_RERANKER_LOSS"] else {
            throw XCTSkip("set IK_PARITY_MODERNBERT_RERANKER_LOSS to the record of run_reference.py modernbert_reranker_loss")
        }
        let record = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record[name], name) }
        var configuration = Self.tiny
        configuration.vocabularySize = 64
        let net = try NFKMLXModernBERTReranker.network(configuration: configuration, directoryURL: nil)
        try NFKMLXWeights.apply(part(record, "w::").map { ($0, $1) }, to: net, verifyShapes: true)
        let tokens = try array("tokens"), mask = try array("mask").asType(.bool), labels = try array("labels")
        XCTAssertLessThan(largest(net.logits(tokens: tokens, attentionMask: mask) - (try array("logits"))), 2e-5)

        NFKMLXModernBERTReranker.freeze(net, trainable: .all)
        for (name, weight) in [("plain", Float(1)), ("weighted", Float(5))] {
            let objective = NFKMLXModernBERTObjective(positiveWeight: weight)
            let (losses, gradients) = valueAndGrad(model: net) { net, arrays in
                [objective.loss(logits: net.logits(tokens: arrays[0], attentionMask: arrays[1]), labels: arrays[2])]
            }(net, [tokens, mask, labels])
            let expected = try array("\(name).loss").item(Float.self)
            XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 2e-5 * max(expected, 1), name)
            let flat = Dictionary(uniqueKeysWithValues: gradients.flattened()), references = part(record, "\(name).g::")
            XCTAssertEqual(Set(flat.keys), Set(references.keys))
            var floor = 1.0
            for (key, reference) in references {
                let value = try XCTUnwrap(flat[key], key)
                let agreement = cosine(value, reference)
                floor = min(floor, agreement)
                XCTAssertGreaterThan(agreement, 0.9999, "\(name) \(key)")
                XCTAssertEqual(largest(value), largest(reference), accuracy: largest(reference) * 0.01 + 1e-9, key)
            }
            print("modernbert reranker loss \(name): \(losses[0].item(Float.self)) against \(expected), gradient cosine \(floor)")
        }
    }

    func testTheRelevantPairsWeighTheIrrelevantOnesPerRelevantOne() {
        func pairs(_ labels: [Float]) -> [NFKMLXModernBERTTrainingPair] {
            labels.map { NFKMLXModernBERTTrainingPair(query: "q", document: "d", label: $0) }
        }
        XCTAssertEqual(NFKMLXModernBERTObjective(balancing: pairs([1, 0, 0, 0, 0, 0])).positiveWeight, 5)
        XCTAssertEqual(NFKMLXModernBERTObjective(balancing: pairs([1, 1])).positiveWeight, 1)
        XCTAssertEqual(NFKMLXModernBERTObjective(balancing: pairs([0])).positiveWeight, 1)
    }

    // MARK: - Pairs

    // tokenizers' own `longest_first`, from the record the release's tokenizer wrote.
    func testALongPairIsCutAsTheReleasesTokenizerCutsIt() throws {
        // (query, document, limit) → kept.
        let cases = [(3, 4, 10, 3, 4), (3, 20, 10, 3, 7), (20, 3, 10, 7, 3), (9, 9, 10, 5, 5), (9, 8, 9, 5, 4), (8, 9, 9, 4, 5),
                     (30, 40, 11, 5, 6)]
        for (first, second, limit, keptFirst, keptSecond) in cases {
            let kept = NFKMLXModernBERTReranker.keptLengths(first, second, limit: limit)
            XCTAssertEqual(kept.first, keptFirst, "\(first), \(second), \(limit)")
            XCTAssertEqual(kept.second, keptSecond, "\(first), \(second), \(limit)")
        }
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_MODERNBERT_RERANKER_LOSS"] else { return }
        try requireMLXRuntime()
        let record = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        let rows = try XCTUnwrap(record["truncation"]).asType(.int32).asArray(Int32.self).map(Int.init)
        XCTAssertGreaterThan(rows.count, 100)
        for start in stride(from: 0, to: rows.count, by: 5) {
            let kept = NFKMLXModernBERTReranker.keptLengths(rows[start], rows[start + 1], limit: rows[start + 2])
            XCTAssertEqual([kept.first, kept.second], [rows[start + 3], rows[start + 4]], "\(rows[start ..< start + 3])")
        }
    }

    func testPaddingLeavesAPairsScoreAlone() throws {
        try requireMLXRuntime()
        let net = try NFKMLXModernBERTReranker.network(configuration: Self.tiny, directoryURL: nil)
        let short: [Int32] = [50_281, 5, 50_282, 7, 50_282], long: [Int32] = [50_281] + (1 ..< 20) + [50_282, 3, 50_282]
        let batch = NFKMLXModernBERTReranker.batch([short, long], labels: [1, 0])
        XCTAssertEqual(batch[0].shape, [2, long.count])
        let together = net.logits(tokens: batch[0], attentionMask: batch[1])
        for (row, tokens) in [short, long].enumerated() {
            let alone = net.score(tokens: tokens.map(Int.init))
            XCTAssertLessThan(largest(together[row] - alone), 1e-4, "row \(row)")
        }
    }

    // MARK: - The recipe

    /// A byte-level tokenizer over the printable characters, written as a release writes its own.
    private func release() throws -> URL {
        let directory = try scratchDirectory()
        var vocabulary = [String: Int]()
        for scalar in 33 ... 126 {
            vocabulary[String(UnicodeScalar(UInt8(scalar)))] = vocabulary.count
        }
        vocabulary["\u{0120}"] = vocabulary.count
        let tokenizer: [String: Any] = ["version": "1.0", "model": ["type": "BPE", "vocab": vocabulary, "merges": [String]()]]
        try JSONSerialization.data(withJSONObject: tokenizer).write(to: directory.appendingPathComponent("tokenizer.json"))
        try Data("{\"model_type\": \"modernbert\"}".utf8).write(to: directory.appendingPathComponent("config.json"))
        return directory
    }

    private func pairs() -> [NFKMLXModernBERTTrainingPair] {
        [("color of the sky", "the sky is blue", true), ("color of the sky", "bread needs yeast", false),
         ("how to bake bread", "bread needs yeast", true), ("how to bake bread", "the sky is blue", false)]
            .map { NFKMLXModernBERTTrainingPair(query: $0.0, document: $0.1, isRelevant: $0.2) }
    }

    private func reranker(_ release: URL) throws -> NFKMLXModernBERTReranker {
        let net = try NFKMLXModernBERTReranker.network(configuration: Self.tiny, directoryURL: nil)
        let tokenizer = try XCTUnwrap(NFKMLXModernBERTReranker.byteLevelTokenizer(inDirectory: release))
        return NFKMLXModernBERTReranker(network: net, tokenizer: tokenizer)
    }

    func testARunRanksTheRelevantDocumentFirstAndReloadsFromItsDirectory() throws {
        try requireMLXRuntime()
        let release = try release(), reranker = try reranker(release)
        let losses = try reranker.fineTune(pairs: pairs(), steps: 60, batchSize: 4, learningRate: 3e-3)
        XCTAssertEqual(losses.count, 60)
        XCTAssertLessThan(losses.suffix(5).reduce(0, +), 0.5 * losses.prefix(5).reduce(0, +))
        let documents = ["bread needs yeast", "the sky is blue"]
        XCTAssertEqual(reranker.rankedIndices(query: "color of the sky", documents: documents), [1, 0])
        XCTAssertEqual(reranker.rankedIndices(query: "how to bake bread", documents: documents), [0, 1])

        let tuned = try scratchDirectory().appendingPathComponent("tuned")
        XCTAssertThrowsError(try reranker.save(toDirectoryURL: release, releaseDirectoryURL: release))
        try reranker.save(toDirectoryURL: tuned, releaseDirectoryURL: release)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tuned.appendingPathComponent("tokenizer.json").path))
        let net = try NFKMLXModernBERTReranker.network(configuration: Self.tiny, directoryURL: tuned)
        let reloaded = NFKMLXModernBERTReranker(network: net, tokenizer: try XCTUnwrap(
            NFKMLXModernBERTReranker.byteLevelTokenizer(inDirectory: tuned)))
        XCTAssertEqual(reloaded.scores(query: "color of the sky", documents: documents),
                       reranker.scores(query: "color of the sky", documents: documents))
    }

    func testAHeadRunLeavesTheEncoderAlone() throws {
        try requireMLXRuntime()
        let reranker = try reranker(release())
        let before = Dictionary(uniqueKeysWithValues: reranker.net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        try reranker.fineTune(pairs: pairs(), steps: 6, batchSize: 2, trainable: .head, learningRate: 1e-2)
        for (name, value) in reranker.net.parameters().flattened() {
            let same = arrayEqual(value, try XCTUnwrap(before[name])).item(Bool.self)
            XCTAssertEqual(same, name.hasPrefix("model."), name)
        }
    }

    func testRecomputingTheBlocksLeavesTheRunAlone() throws {
        try requireMLXRuntime()
        let release = try release(), first = try reranker(release), second = try reranker(release)
        second.net.update(parameters: first.net.parameters())
        let plain = try first.fineTune(pairs: pairs(), steps: 4, batchSize: 4, learningRate: 1e-3)
        let recomputed = try second.fineTune(pairs: pairs(), steps: 4, batchSize: 4, learningRate: 1e-3,
                                             recomputesBlocksInBackward: true)
        for (a, b) in zip(plain, recomputed) {
            XCTAssertEqual(a, b, accuracy: 1e-4)
        }
        XCTAssertFalse(second.net.model.recomputesBlocksInBackward)
    }

    func testUnusablePairsAreRefused() throws {
        try requireMLXRuntime()
        let reranker = try reranker(release())
        XCTAssertThrowsError(try reranker.fineTune(pairs: [], steps: 1))
        XCTAssertThrowsError(try reranker.fineTune(pairs: [.init(query: "a", document: "b", label: 2)], steps: 1))
        XCTAssertThrowsError(try reranker.fineTune(pairs: pairs(), steps: 1, maximumTokens: 3))
        XCTAssertThrowsError(try reranker.fineTune(queries: ["a"], documents: [], labels: [1], options: .init()))
    }

    // MARK: - The release

    func testTheReleasedRerankerLearnsAPreference() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_MODERNBERT_RERANKER"] else {
            throw XCTSkip("set IK_VAL_MODERNBERT_RERANKER to the gte-reranker-modernbert-base directory")
        }
        let release = URL(fileURLWithPath: path)
        let reranker = try NFKMLXModernBERTReranker.reranker(directoryURL: release)
        // The release prefers the first document; the pairs teach it the second.
        let query = "color of the sky", documents = ["the sky is blue", "bread needs yeast"]
        XCTAssertEqual(reranker.rankedIndices(query: query, documents: documents), [0, 1])
        let taught = zip(documents, [false, true]).map { NFKMLXModernBERTTrainingPair(query: query, document: $0, isRelevant: $1) }
        let losses = try reranker.fineTune(pairs: taught, steps: 20, batchSize: 2)
        print("modernbert release: loss \(losses.first ?? 0) → \(losses.last ?? 0)")
        XCTAssertLessThan(try XCTUnwrap(losses.last), try XCTUnwrap(losses.first))
        XCTAssertEqual(reranker.rankedIndices(query: query, documents: documents), [1, 0])

        let tuned = try scratchDirectory()
        try reranker.save(toDirectoryURL: tuned, releaseDirectoryURL: release)
        let expected = reranker.scores(query: query, documents: documents)
        XCTAssertEqual(try NFKMLXModernBERTReranker.reranker(directoryURL: tuned).scores(query: query, documents: documents), expected)
    }
}
