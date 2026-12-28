//
//  NFKMLXNeuralG2PTrainingTests.swift
//  InferKitMLXTests
//
//  Training the pronunciation model: the lexicon reader, the loss, the padding, how a sentence is read word by word, and train,
//  save, reload round trips. The model is this package's own, so nothing here compares with a reference.
//

import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXNeuralG2PTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_222)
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

    // MARK: - Fixtures

    private static let symbols = ["<blank>", "<unk>", "K", "S", "AE1", "T", "D", "AO1", "G", "IH1", ",", "."]

    private static let lexicon: [NFKMLXPronunciation] = """
        cat K AE1 T
        dog D AO1 G
        sit S IH1 T
        kid K IH1 D
        tag T AE1 G
        sad S AE1 D
        dig D IH1 G
        cost K AO1 S T
        at AE1 T
        gas G AE1 S
        task T AE1 S K
        kits K IH1 T S
        """.split(separator: "\n").map { line in
            let fields = line.split(separator: " ").map(String.init)
            return NFKMLXPronunciation(word: fields[0], phonemes: Array(fields.dropFirst()))
        }

    private func scratch(_ name: String) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("g2p-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory.appendingPathComponent(name)
    }

    private func small() -> NFKMLXNeuralG2P {
        var configuration = NFKMLXG2PConfiguration()
        configuration.phonemeVocab = Self.symbols.count
        configuration.state = 64
        configuration.encoderLayers = 1
        configuration.decoderLayers = 1
        configuration.maxLength = 12
        return NFKMLXNeuralG2P(configuration: configuration, phonemeSymbols: Self.symbols)
    }

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
    }

    // MARK: - The lexicon

    func testALexiconReadsCMUdictsFormat() throws {
        let url = try scratch("cmudict.txt")
        try Data(";;; a comment\n# another\n!EXCLAMATION-POINT  EH2 K\nCAT  K AE1 T\nREAD(2) R EH1 D # past\n'TIS  T IH1 Z\nEMPTY\n".utf8)
            .write(to: url)
        XCTAssertEqual(try NFKMLXPronunciation.lexicon(contentsOf: url), [
            NFKMLXPronunciation(word: "cat", phonemes: ["K", "AE1", "T"]), NFKMLXPronunciation(word: "read", phonemes: ["R", "EH1", "D"])])
    }

    // MARK: - The objective

    // Zero embeddings leave every phoneme equally likely, which costs the logarithm of how many there are.
    func testAnEvenGuessCostsTheLogarithmOfTheVocabulary() throws {
        try requireMLXRuntime()
        let logits = MLXArray.zeros([2, 3, 12])
        let loss = NFKMLXNeuralG2PObjective.loss(logits: logits, targets: MLXArray([2, 3, 1, 4, 1, 1] as [Int32], [2, 3]),
                                                 mask: MLXArray([true, true, true, true, true, false], [2, 3]))
        XCTAssertEqual(loss.item(Float.self), logf(12), accuracy: 1e-5)
        let sure = MLXArray([5, 0, 0, 0, 0, 9] as [Float], [1, 2, 3])
        let partial = NFKMLXNeuralG2PObjective.loss(logits: sure, targets: MLXArray([0, 0] as [Int32], [1, 2]),
                                                    mask: MLXArray([true, false], [1, 2]))
        XCTAssertEqual(partial.item(Float.self), logf(1 + 2 * expf(-5)), accuracy: 1e-6)
    }

    func testABatchHoldsEachWordBehindItsStartAndBeforeItsEnd() throws {
        try requireMLXRuntime()
        let arrays = try small().batch([Self.lexicon[8], Self.lexicon[0]])
        XCTAssertEqual(arrays[0].asArray(Int32.self), [1, 20, 0, 3, 1, 20])
        XCTAssertEqual(arrays[1].asArray(Bool.self), [true, true, false, true, true, true])
        XCTAssertEqual(arrays[2].asArray(Int32.self), [0, 4, 5, 1, 0, 2, 4, 5])
        XCTAssertEqual(arrays[3].asArray(Int32.self), [4, 5, 1, 1, 2, 4, 5, 1])
        XCTAssertEqual(arrays[4].asArray(Bool.self), [true, true, true, false, true, true, true, true])
    }

    func testAPaddedWordReadsAsItDoesAlone() throws {
        try requireMLXRuntime()
        let g2p = small(), pair = try g2p.batch([Self.lexicon[8], Self.lexicon[10]]), alone = try g2p.batch([Self.lexicon[8]])
        let together = g2p.model.logits(graphemes: pair[0], mask: pair[1], phonemes: pair[2])
        let single = g2p.model.logits(graphemes: alone[0], mask: alone[1], phonemes: alone[2])
        XCTAssertLessThan(largest(together[0, 0 ..< 3] - single[0]), 1e-4)
    }

    func testABadWordThrows() throws {
        try requireMLXRuntime()
        let g2p = small()
        for bad in [[], [NFKMLXPronunciation(word: "cat", phonemes: ["ZZ"])], [NFKMLXPronunciation(word: "cat", phonemes: ["<unk>"])],
                    [NFKMLXPronunciation(word: "?!", phonemes: ["K"])],
                    [NFKMLXPronunciation(word: "cat", phonemes: [String](repeating: "K", count: 12))]] {
            XCTAssertThrowsError(try g2p.batch(bad))
        }
    }

    // MARK: - The recipe

    func testAModelLearnsItsLexiconAndReadsASentence() throws {
        try requireMLXRuntime()
        let g2p = small()
        let losses = try NFKMLXNeuralG2P.fineTune(g2p, pronunciations: { _ in Self.lexicon }, learningRate: 3e-3, steps: 300)
        XCTAssertLessThan(try XCTUnwrap(losses.last), 0.1 * losses[0])
        for entry in Self.lexicon {
            XCTAssertEqual(g2p.phonemes(for: entry.word), entry.phonemes, entry.word)
        }
        XCTAssertEqual(g2p.phonemes(for: "Cat, \"dog\" sit."), ["K", "AE1", "T", ",", "D", "AO1", "G", "S", "IH1", "T", "."])
        XCTAssertEqual(g2p.phonemes(for: " ? "), [])
        // Greedy decoding chooses what the training pass finds likeliest.
        let arrays = try g2p.batch(Self.lexicon)
        let likeliest = g2p.model.logits(graphemes: arrays[0], mask: arrays[1], phonemes: arrays[2]).argMax(axis: -1).asType(.int32)
        let missed = (likeliest .!= arrays[3]).asType(.int32) * arrays[4].asType(.int32)
        XCTAssertEqual(missed.sum().item(Int32.self), 0)
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        var steps = 0
        XCTAssertThrowsError(try NFKMLXNeuralG2P.fineTune(small(), pronunciations: { step in
            step < 1 ? Self.lexicon : [NFKMLXPronunciation(word: "zoo", phonemes: ["Z"])]
        }, steps: 4, observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("zoo"), "\(error)")
        }
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // The Objective-C entry at the release configuration: a file in, a file out, and the factory that reads it.
    func testALexiconFileTrainsAModelTheFactoryLoads() throws {
        try requireMLXRuntime()
        let lexicon = try scratch("lexicon.txt"), output = try scratch("g2p.safetensors")
        let lines = Self.lexicon.map { "\($0.word.uppercased())  \($0.phonemes.joined(separator: " "))" } + ["ZOO  Z UW1"]
        try Data(lines.joined(separator: "\n").utf8).write(to: lexicon)
        let options = NFKMLXNeuralG2PFineTuneOptions()
        options.steps = 60
        options.batchSize = 12
        let losses = try NFKMLXNeuralG2P.fineTune(weightsURL: nil, lexiconURL: lexicon, phonemeSymbols: Self.symbols, options: options,
                                                  outputURL: output)
        XCTAssertEqual(losses.count, 60)
        XCTAssertLessThan(losses[59].floatValue, 0.5 * losses[0].floatValue)
        options.steps = 1
        let next = try NFKMLXNeuralG2P.fineTune(weightsURL: output, lexiconURL: lexicon, phonemeSymbols: Self.symbols, options: options,
                                                outputURL: try scratch("again.safetensors"))
        XCTAssertLessThan(next[0].floatValue, 0.5 * losses[0].floatValue)
        XCTAssertNoThrow(try NFKMLXNeuralG2P.g2p(weightsURL: output, phonemeSymbols: Self.symbols).phonemes(forText: "cat"))
        XCTAssertThrowsError(try NFKMLXNeuralG2P.fineTune(weightsURL: nil, lexiconURL: lexicon, phonemeSymbols: ["A"], options: options,
                                                          outputURL: output))
    }
}
