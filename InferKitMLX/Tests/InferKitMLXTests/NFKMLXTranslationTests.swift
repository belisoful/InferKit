//
//  NFKMLXTranslationTests.swift
//  InferKitMLXTests
//
//  The SentencePiece reader, the BART-family and T5 encoder-decoders, the greedy and beam decoders, and
//  the translation backend. The parity tests load a release directory (IK_VAL_MARIAN / IK_VAL_M2M100 /
//  IK_VAL_MADLAD) and compare seam by seam against the record `run_reference.py marian|m2m100|madlad`
//  writes (IK_PARITY_MARIAN / IK_PARITY_M2M100 / IK_PARITY_MADLAD).
//

import XCTest
import InferKit
import MLX
import MLXFast
import MLXNN
@testable import InferKitMLX

/// An encoder-decoder that counts its steps and scores its tokens in order, the end token far below them.
private final class NFKMLXCountingSeq2Seq: NFKMLXSeq2SeqDecodable {
    private(set) var steps = 0

    func encodeSource(_ tokens: MLXArray) -> MLXArray { MLXArray.zeros([1, 1, 4]) }
    func makeDecodingCache() -> NSObject { NSObject() }
    func decodeStep(_ tokens: MLXArray, memory: MLXArray, cache: NSObject) -> MLXArray {
        steps += 1
        let row: [Float] = [-1000, 1, 2, 3, 4, 5, 6, 7]
        return broadcast(MLXArray(row).reshaped([1, 1, 8]), to: [tokens.dim(0), 1, 8])
    }
    func reorderCache(_ cache: NSObject, rows: MLXArray) {}
}

final class NFKMLXTranslationTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // The element loops below are `while` loops over buffer pointers that read each element once. In the
    // debug build `swift test` runs, a `for` over a range calls a generic iterator per element and each
    // subscript is a call. The sums stay sequential in index order, which the recorded figures depend on.
    private func cosine(_ mine: MLXArray, _ reference: MLXArray) -> Float {
        eval(mine)
        let a = mine.reshaped([-1]).asArray(Float.self), b = reference.reshaped([-1]).asArray(Float.self)
        var dot: Float = 0, na: Float = 0, nb: Float = 0
        a.withUnsafeBufferPointer { a in
            b.withUnsafeBufferPointer { b in
                let count = min(a.count, b.count)
                var i = 0
                while i < count {
                    let x = a[i], y = b[i]
                    dot += x * y; na += x * x; nb += y * y
                    i += 1
                }
            }
        }
        return dot / (sqrtf(na) * sqrtf(nb) + 1e-20)
    }

    /// ``cosine(_:_:)`` with the sums in Double, for the logits of a whole sequence: over millions of
    /// elements a Float sum drifts by more than the figure resolves (Chimera's 119 positions read 1.000488).
    private func wideCosine(_ mine: MLXArray, _ reference: MLXArray) -> Double {
        eval(mine)
        let a = mine.reshaped([-1]).asArray(Float.self), b = reference.reshaped([-1]).asArray(Float.self)
        var dot = 0.0, na = 0.0, nb = 0.0
        a.withUnsafeBufferPointer { a in
            b.withUnsafeBufferPointer { b in
                let count = min(a.count, b.count)
                var i = 0
                while i < count {
                    let x = Double(a[i]), y = Double(b[i])
                    dot += x * y; na += x * x; nb += y * y
                    i += 1
                }
            }
        }
        return dot / (na.squareRoot() * nb.squareRoot() + 1e-300)
    }

    private static let sentences = [
        "Hello world! How are you?",
        "The quick brown fox jumps over the lazy dog.",
        "  spaced   out  text  ",
        "na\u{ef}ve caf\u{e9} \u{2014} r\u{e9}sum\u{e9} 2024",
        "\u{fb01}ne \u{bd}",
    ]
    private static let target = "Der schnelle braune Fuchs springt \u{fc}ber den faulen Hund."

    override func tearDown() {
        // The parity tests load one release after another; clearing reaches MLX's runtime, which
        // needs a Metal library it can find.
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: SentencePiece (no MLX)

    /// A protobuf `ModelProto` assembled by hand: two normal pieces, the unknown marker, and a
    /// trainer spec naming the algorithm.
    private func syntheticModel(kind: UInt8, pieces: [(String, Float)], addsDummyPrefix: Bool = true,
                                removesExtraWhitespace: Bool = true) throws -> NFKMLXSentencePieceModel {
        func varint(_ value: Int) -> [UInt8] {
            var v = value, out = [UInt8]()
            repeat {
                var byte = UInt8(v & 0x7f)
                v >>= 7
                if v != 0 { byte |= 0x80 }
                out.append(byte)
            } while v != 0
            return out
        }
        func lengthDelimited(field: Int, _ bytes: [UInt8]) -> [UInt8] { varint(field << 3 | 2) + varint(bytes.count) + bytes }
        var body = [UInt8]()
        var all: [(String, Float, Int)] = [("<unk>", 0, 2)]
        all += pieces.map { ($0.0, $0.1, 1) }
        for (text, score, type) in all {
            var piece = lengthDelimited(field: 1, Array(text.utf8))
            piece += varint(2 << 3 | 5) + withUnsafeBytes(of: score.bitPattern.littleEndian) { Array($0) }
            piece += varint(3 << 3 | 0) + varint(type)
            body += lengthDelimited(field: 1, piece)
        }
        body += lengthDelimited(field: 2, varint(3 << 3 | 0) + varint(Int(kind)))
        var spec = lengthDelimited(field: 1, Array("nmt_nfkc".utf8))
        spec += varint(3 << 3 | 0) + varint(addsDummyPrefix ? 1 : 0)
        spec += varint(4 << 3 | 0) + varint(removesExtraWhitespace ? 1 : 0)
        body += lengthDelimited(field: 3, spec)
        return try NFKMLXSentencePieceModel(data: Data(body))
    }

    func testTheReaderWalksASyntheticUnigramModel() throws {
        let model = try syntheticModel(kind: 1, pieces: [("\u{2581}he", -1), ("llo", -2), ("\u{2581}hello", -2.5), ("l", -5), ("o", -5), ("\u{2581}", -3)])
        XCTAssertEqual(model.kind, .unigram)
        XCTAssertEqual(model.pieces.count, 7)
        XCTAssertEqual(model.unknownId, 0)
        XCTAssertTrue(model.appliesNFKC)
        let segmenter = NFKMLXSentencePieceSegmenter(model: model)
        // ▁hello (-2.5) beats ▁he + llo (-3).
        XCTAssertEqual(segmenter.pieces(for: "hello"), ["\u{2581}hello"])
        XCTAssertEqual(segmenter.decode(segmenter.encode("hello")), "hello")
    }

    func testAnUncoveredCharacterBecomesTheUnknownPiece() throws {
        let model = try syntheticModel(kind: 1, pieces: [("\u{2581}a", -1), ("b", -1), ("\u{2581}", -2)])
        let segmenter = NFKMLXSentencePieceSegmenter(model: model)
        XCTAssertEqual(segmenter.encode("a\u{e9}b"), [1, 0, 2], "é has no piece")
        XCTAssertEqual(segmenter.encode("a\u{e9}\u{e9}b"), [1, 0, 2], "consecutive unknowns fuse")
    }

    func testTheBPESegmenterMergesByScore() throws {
        // Scores rank the merges: "ab" first, then "abc".
        let model = try syntheticModel(kind: 2, pieces: [("a", -10), ("b", -10), ("c", -10), ("ab", -1), ("abc", -2), ("bc", -3), ("\u{2581}", -4)])
        let segmenter = NFKMLXSentencePieceSegmenter(model: model)
        XCTAssertEqual(model.kind, .bpe)
        XCTAssertEqual(segmenter.pieces(for: "abc"), ["\u{2581}", "abc"])
        XCTAssertEqual(segmenter.pieces(for: "bc"), ["\u{2581}", "bc"])
    }

    func testNormalizationFollowsNMTNFKC() throws {
        XCTAssertEqual(NFKMLXSentencePieceSegmenter.nmtNFKC("\u{fb01}ne \u{bd}"), "fine 1\u{2044}2")
        XCTAssertEqual(NFKMLXSentencePieceSegmenter.nmtNFKC("a\u{a0}b\u{200b}c"), "a bc")
        // A proto without a character map falls back to NFKC and still applies the spec's whitespace rules.
        let segmenter = NFKMLXSentencePieceSegmenter(model: try syntheticModel(kind: 1, pieces: [("a", -1)]))
        XCTAssertFalse(segmenter.normalizer.hasCharacterMap)
        XCTAssertEqual(segmenter.normalize("  spaced   out  text  "), "\u{2581}spaced\u{2581}out\u{2581}text")
        XCTAssertEqual(segmenter.normalize("   "), "")
        XCTAssertEqual(segmenter.normalize("x", dummyPrefix: false), "x")
        // A model that keeps whitespace (InternLM2's spec) keeps every space of a run.
        let keeping = NFKMLXSentencePieceSegmenter(model: try syntheticModel(kind: 2, pieces: [("a", -1)], addsDummyPrefix: false,
                                                                            removesExtraWhitespace: false))
        XCTAssertEqual(keeping.normalize("  leading  x "), "\u{2581}\u{2581}leading\u{2581}\u{2581}x\u{2581}")
        XCTAssertEqual(keeping.normalize("  x", dummyPrefix: true), "\u{2581}\u{2581}\u{2581}x")
    }

    /// OPUS-MT's `vocab.json` is the union of the source and target vocabularies, so a character the
    /// source model does not know can still have a release id; MarianTokenizer finds it by the
    /// unknown run's text, and decodes such a piece as itself.
    func testAnUnknownRunMapsThroughTheReleaseTableByItsText() throws {
        let model = try syntheticModel(kind: 1, pieces: [("\u{2581}na", -1), ("ve", -1), ("\u{2581}", -2)])
        let segmenter = NFKMLXSentencePieceSegmenter(model: model)
        let segments = segmenter.segments(of: "na\u{ef}ve")
        XCTAssertEqual(segments.map(\.id), [1, 0, 2])
        XCTAssertEqual(segments.map(\.surface), ["\u{2581}na", "\u{ef}", "ve"])
        XCTAssertEqual(segmenter.segments(of: "na\u{ef}\u{ef}ve").map(\.surface), ["\u{2581}na", "\u{ef}\u{ef}", "ve"], "a fused run keeps its whole text")
        let tokenizer = NFKMLXSentencePieceTokenizer(
            segmenter: segmenter, vocabularyEntries: [("\u{2581}na", 10), ("ve", 11), ("\u{ef}", 12), ("<unk>", 1)], eosTokenId: 0)
        XCTAssertEqual(tokenizer.encode("na\u{ef}ve", dummyPrefix: nil), [10, 12, 11])
        XCTAssertEqual(tokenizer.encode("na\u{ef}\u{ef}ve", dummyPrefix: nil), [10, 1, 11], "a run the table does not name is unknown")
        XCTAssertEqual(tokenizer.decode(ids: [10, 12, 11]), "na\u{ef}ve")
    }

    /// SentencePiece matches pieces byte for byte, and a vocabulary carries both a composed and a
    /// decomposed spelling, or both orders of two combining marks, as distinct pieces; a Swift `String`
    /// key would merge them.
    func testCanonicallyEquivalentPiecesStayDistinct() throws {
        let composed = "\u{e9}", decomposed = "e\u{301}"
        let fathaShadda = "\u{64e}\u{651}", shaddaFatha = "\u{651}\u{64e}"
        let model = try syntheticModel(kind: 1, pieces: [(composed, -1), (decomposed, -2), (fathaShadda, -1), (shaddaFatha, -2), ("\u{2581}", -3)])
        let segmenter = NFKMLXSentencePieceSegmenter(model: model)
        XCTAssertEqual(segmenter.id(of: composed), 1)
        XCTAssertEqual(segmenter.id(of: decomposed), 2)
        XCTAssertEqual(segmenter.id(of: fathaShadda), 3)
        XCTAssertEqual(segmenter.id(of: shaddaFatha), 4)
        XCTAssertEqual(segmenter.encodeNormalized(shaddaFatha), [4], "the text's own mark order picks its own piece")
        XCTAssertEqual(segmenter.encodeNormalized(fathaShadda), [3])
        let tokenizer = NFKMLXSentencePieceTokenizer(segmenter: segmenter,
                                                     vocabularyEntries: [(composed, 10), (decomposed, 11), ("<unk>", 1)], eosTokenId: 0)
        XCTAssertEqual(tokenizer.id(ofPiece: composed), 10)
        XCTAssertEqual(tokenizer.id(ofPiece: decomposed), 11)
        XCTAssertEqual(tokenizer.piece(ofId: 11), decomposed)
    }

    /// The character map of a released model, against values SentencePiece 0.2.2 gives for the same
    /// strings: zero-width joiner to a space, combining marks left in their order, compatibility
    /// characters folded, decomposed sequences composed.
    func testTheNormalizerRunsTheModelsCharacterMap() throws {
        guard let directory = NFKMLXValidationConfig.environment["IK_VAL_M2M100"],
              FileManager.default.fileExists(atPath: directory) else {
            throw XCTSkip("set IK_VAL_M2M100 to an M2M-100 release directory")
        }
        let segmenter = try NFKMLXSentencePieceSegmenter(contentsOf: URL(fileURLWithPath: directory).appendingPathComponent("sentencepiece.bpe.model"))
        XCTAssertTrue(segmenter.normalizer.hasCharacterMap)
        XCTAssertEqual(segmenter.normalize("a\u{200d}b"), "\u{2581}a\u{2581}b")
        XCTAssertEqual(segmenter.normalize("\u{633}\u{651}\u{64e}"), "\u{2581}\u{633}\u{651}\u{64e}")
        XCTAssertEqual(segmenter.normalize("\u{fb01}ne \u{bd}"), "\u{2581}fine\u{2581}1\u{2044}2")
        XCTAssertEqual(segmenter.normalize("e\u{301}"), "\u{2581}\u{e9}")
        XCTAssertEqual(segmenter.normalize("Vie\u{302}\u{323}t"), "\u{2581}Vi\u{1ec7}t")
        XCTAssertEqual(segmenter.normalize("\u{1112}\u{1161}\u{11ab}"), "\u{2581}\u{d55c}")
        XCTAssertEqual(segmenter.normalize("  spaced   out  text  "), "\u{2581}spaced\u{2581}out\u{2581}text")
        XCTAssertEqual(segmenter.normalize("\u{ff21}\u{ff22}\u{3000}\u{ff76}\u{ff9e}"), "\u{2581}AB\u{2581}\u{30ac}")
        XCTAssertEqual(segmenter.normalize("x\t\ny"), "\u{2581}x\u{2581}y")
        XCTAssertEqual(segmenter.normalize("   "), "")
    }

    // MARK: Configuration and backend contract (no MLX)

    func testTheConfigurationReadsAMarianReleaseConfig() throws {
        let config: [String: Any] = ["model_type": "marian", "vocab_size": 58101, "d_model": 512, "encoder_layers": 6,
                                     "decoder_layers": 6, "encoder_attention_heads": 8, "encoder_ffn_dim": 2048,
                                     "decoder_ffn_dim": 2048, "activation_function": "swish", "scale_embedding": true,
                                     "pad_token_id": 58100, "eos_token_id": 0, "decoder_start_token_id": 58100,
                                     "max_position_embeddings": 512]
        let c = try NFKMLXSeq2SeqConfiguration(huggingFaceConfig: config)
        XCTAssertEqual(c.positions, .marianSinusoidal)
        XCTAssertFalse(c.normalizeBefore)
        XCTAssertFalse(c.finalLayerNorm)
        XCTAssertTrue(c.finalLogitsBias)
        XCTAssertTrue(c.scaleEmbedding)
        XCTAssertEqual(c.activation, .swish)
        XCTAssertEqual(c.decoderStartTokenId, 58100)
    }

    func testTheConfigurationReadsAnM2M100ReleaseConfig() throws {
        let config: [String: Any] = ["model_type": "m2m_100", "vocab_size": 128112, "d_model": 1024, "encoder_layers": 12,
                                     "decoder_layers": 12, "encoder_attention_heads": 16, "encoder_ffn_dim": 4096,
                                     "decoder_ffn_dim": 4096, "activation_function": "relu", "scale_embedding": true,
                                     "pad_token_id": 1, "eos_token_id": 2, "decoder_start_token_id": 2]
        let c = try NFKMLXSeq2SeqConfiguration(huggingFaceConfig: config)
        XCTAssertEqual(c.positions, .fairseqSinusoidal)
        XCTAssertTrue(c.normalizeBefore)
        XCTAssertTrue(c.finalLayerNorm)
        XCTAssertFalse(c.finalLogitsBias)
        XCTAssertEqual(c.activation, .relu)
    }

    func testTheConfigurationReadsAnNLLBReleaseConfig() throws {
        let config: [String: Any] = ["model_type": "m2m_100", "vocab_size": 256206, "d_model": 1024, "encoder_layers": 12,
                                     "decoder_layers": 12, "encoder_attention_heads": 16, "encoder_ffn_dim": 4096,
                                     "decoder_ffn_dim": 4096, "activation_function": "relu", "scale_embedding": true,
                                     "pad_token_id": 1, "eos_token_id": 2, "decoder_start_token_id": 2, "bos_token_id": 0]
        let c = try NFKMLXSeq2SeqConfiguration(huggingFaceConfig: config)
        XCTAssertEqual(c.vocabularySize, 256206)
        XCTAssertEqual(c.positions, .fairseqSinusoidal)
        XCTAssertTrue(c.normalizeBefore)
        XCTAssertEqual(c.decoderStartTokenId, 2)
    }

    /// The release numbers its vocabulary as fairseq did: four specials, every model piece one past
    /// its id, the language codes after the vocabulary in the listed order, then `<mask>`.
    func testTheNLLBReleaseTableFollowsFairseq() throws {
        try requireMLXRuntime()
        // A release's model file holds <unk>, <s>, </s> first; the synthetic one puts <unk> first on its own.
        let model = try syntheticModel(kind: 1, pieces: [("<s>", 0), ("</s>", 0), ("\u{2581}he", -1), ("llo", -2), ("\u{2581}", -3)])
        let segmenter = NFKMLXSentencePieceSegmenter(model: model)
        let (entries, languageIds) = NFKMLXNLLB.releaseTable(segmenter: segmenter, languages: ["eng_Latn", "deu_Latn"])
        XCTAssertEqual(entries.prefix(4).map(\.id), [0, 1, 2, 3])
        XCTAssertEqual(entries.prefix(4).map(\.piece), ["<s>", "<pad>", "</s>", "<unk>"])
        XCTAssertEqual(entries.first { $0.piece == "\u{2581}" }?.id, segmenter.id(of: "\u{2581}")! + 1)
        XCTAssertEqual(languageIds, ["eng_Latn": segmenter.pieceCount + 1, "deu_Latn": segmenter.pieceCount + 2])
        XCTAssertEqual(entries.last?.piece, "<mask>")
        XCTAssertEqual(entries.last?.id, segmenter.pieceCount + 3)
        let tokenizer = NFKMLXSentencePieceTokenizer(segmenter: segmenter, vocabularyEntries: entries, eosTokenId: 2, bosTokenId: 0)
        let translator = NFKMLXNLLBTranslator(net: NFKMLXSeq2SeqNet(.tinyM2M100), tokenizer: tokenizer, languageIds: languageIds,
                                              identifier: "nllb-200", beams: 5, maxTokens: 8)
        XCTAssertEqual(translator.sourceIds(for: "hello", source: "en"),
                       [languageIds["eng_Latn"]!, segmenter.id(of: "\u{2581}he")! + 1, segmenter.id(of: "llo")! + 1, 2])
        XCTAssertEqual(translator.text(of: [languageIds["deu_Latn"]!, segmenter.id(of: "\u{2581}he")! + 1, segmenter.id(of: "llo")! + 1, 2]), "hello",
                       "the marker, the end token, and the leading space are left out")
        XCTAssertEqual(translator.text(of: [3, segmenter.id(of: "\u{2581}he")! + 1]), "he", "the unknown token is left out, as the reference's decode leaves it")
    }

    func testNLLBResolvesLanguageTagsToItsCodes() throws {
        try requireMLXRuntime()
        let model = try syntheticModel(kind: 1, pieces: [("<s>", 0), ("</s>", 0), ("a", -1)])
        let segmenter = NFKMLXSentencePieceSegmenter(model: model)
        let (entries, languageIds) = NFKMLXNLLB.releaseTable(segmenter: segmenter, languages: NFKMLXNLLBTranslator.languages)
        let translator = NFKMLXNLLBTranslator(
            net: NFKMLXSeq2SeqNet(.tinyM2M100), tokenizer: NFKMLXSentencePieceTokenizer(segmenter: segmenter, vocabularyEntries: entries, eosTokenId: 2),
            languageIds: languageIds, identifier: "nllb-200", beams: 5, maxTokens: 8)
        XCTAssertEqual(languageIds.count, 202)
        XCTAssertEqual(translator.code(for: "en"), "eng_Latn")
        XCTAssertEqual(translator.code(for: "en-GB"), "eng_Latn")
        XCTAssertEqual(translator.code(for: "zh"), "zho_Hans")
        XCTAssertEqual(translator.code(for: "zh-TW"), "zho_Hant")
        XCTAssertEqual(translator.code(for: "zh-Hant"), "zho_Hant")
        XCTAssertEqual(translator.code(for: "yue"), "yue_Hant")
        XCTAssertEqual(translator.code(for: "ar"), "arb_Arab", "Standard Arabic for the macrolanguage")
        XCTAssertEqual(translator.code(for: "fa"), "pes_Arab")
        XCTAssertEqual(translator.code(for: "no"), "nob_Latn")
        XCTAssertEqual(translator.code(for: "sr"), "srp_Cyrl")
        XCTAssertEqual(translator.code(for: "sr-Latn"), nil, "the release writes Serbian in Cyrillic only")
        XCTAssertEqual(translator.code(for: "ja"), "jpn_Jpan")
        XCTAssertEqual(translator.code(for: "ko"), "kor_Hang")
        XCTAssertEqual(translator.code(for: "pt-BR"), "por_Latn")
        XCTAssertEqual(translator.code(for: "ace"), nil, "two scripts and no tag to choose one")
        XCTAssertEqual(translator.code(for: "ace-Latn"), "ace_Latn")
        XCTAssertEqual(translator.code(for: "eng_Latn"), "eng_Latn", "an NLLB code passes through")
        XCTAssertNil(translator.code(for: "xx"))
        XCTAssertTrue(translator.supports(language: "hi"))
    }

    func testASeq2SeqReleaseMayShardItsPyTorchWeights() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("seq2seq-shards-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let index = ["weight_map": ["model.shared.weight": "pytorch_model-00001-of-00002.bin", "model.encoder.layers.0.fc1.weight": "pytorch_model-00002-of-00002.bin",
                                    "model.encoder.layers.0.fc2.weight": "pytorch_model-00001-of-00002.bin"]]
        try JSONSerialization.data(withJSONObject: index).write(to: directory.appendingPathComponent("pytorch_model.bin.index.json"))
        XCTAssertEqual(try NFKMLXSeq2SeqNet.weightFiles(in: directory).map(\.lastPathComponent),
                       ["pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"])
        let empty = FileManager.default.temporaryDirectory.appendingPathComponent("seq2seq-empty-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: empty, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: empty) }
        XCTAssertThrowsError(try NFKMLXSeq2SeqNet.weightFiles(in: empty))
    }

    func testLanguageTagsCanonicalize() {
        XCTAssertEqual(NFKMLXTranslationBackend.canonical("PT_br"), "pt-br")
        XCTAssertEqual(NFKMLXTranslationBackend.primary("zh-Hant-TW"), "zh")
        XCTAssertEqual(NFKMLXTranslationBackend.script("zh-Hant-TW"), "Hant")
        XCTAssertNil(NFKMLXTranslationBackend.script("pt-BR"))
    }

    func testParagraphsSplitAndTheirSeparatorsSurvive() {
        let segments = NFKMLXTranslationBackend.segments(of: "One.\n\n  Two.  \nThree.", splitsSentences: false)
        var texts = [String](), separators = [String]()
        for segment in segments {
            switch segment {
            case .text(let t): texts.append(t)
            case .separator(let s): separators.append(s)
            }
        }
        XCTAssertEqual(texts, ["One.", "Two.", "Three."])
        XCTAssertEqual(separators, ["\n", "\n", "  ", "  ", "\n"])
    }

    func testDetectionNamesEnglish() {
        XCTAssertEqual(NFKMLXTranslationBackend.detectLanguage(of: "The quick brown fox jumps over the lazy dog."), "en")
    }

    // MARK: OPUS-MT language pairs and limits

    /// A Marian translator over the tiny geometry (32 positions) and random weights, with a unigram model
    /// that reads each `a` as one piece. `markers` makes it a group release.
    private func tinyMarian(source: String, target: String, markers: [String] = []) throws -> NFKMLXMarianTranslator {
        let model = try syntheticModel(kind: 1, pieces: [("\u{2581}a", -1), ("\u{2581}b", -1), ("\u{2581}", -2)])
        var vocabulary = ["</s>": 0, "<unk>": 1, "\u{2581}a": 2, "\u{2581}b": 3, "\u{2581}": 4]
        var codes = [String: Int]()
        for (index, marker) in markers.enumerated() {
            vocabulary[">>\(marker)<<"] = 10 + index
            codes[marker] = 10 + index
        }
        let configuration = NFKMLXSeq2SeqConfiguration.tinyMarian
        func tokenizer() -> NFKMLXSentencePieceTokenizer {
            NFKMLXSentencePieceTokenizer(segmenter: NFKMLXSentencePieceSegmenter(model: model), vocabulary: vocabulary,
                                         eosTokenId: configuration.eosTokenId)
        }
        return NFKMLXMarianTranslator(net: NFKMLXSeq2SeqNet(configuration), sourceTokenizer: tokenizer(),
                                      targetTokenizer: tokenizer(), sourceLanguage: source, targetLanguage: target,
                                      targetCodes: codes, beams: 4)
    }

    func testATranslationJobReportsProgressWithoutTextAndEndsWhenCancelled() throws {
        try requireMLXRuntime()
        NFKMLXRandom.seed(5)
        let translators: [(String, any NFKMLXTranslator)] = [
            ("marian", try tinyMarian(source: "vie", target: "eng")), ("hy-mt", try tinyHYMT(.large)),
        ]
        for (name, translator) in translators {
            let target = name == "marian" ? "en" : "de"
            var parameters: [String: Any] = [NFKParameterTargetLanguage: target, NFKParameterMaxTokens: 6,
                                             NFKMLXTranslationParameterKey.beamCount: 3]
            if name == "hy-mt" { parameters[NFKParameterSourceLanguage] = "en" }
            try NFKMLXReplyControlTestSupport.checkProgressJob(name, NFKMLXTranslationBackend(translator: translator),
                                                               [NFKInputPrompt: "a b\nb a"], parameters)
        }
    }

    // The scripted model never scores its end token above another, so a decode runs to its limit, one step a token.
    func testACancelledJobEndsAnEncoderDecoderDecodeAtItsStep() throws {
        try requireMLXRuntime()
        for beams in [1, 3] {
            let decoding = NFKMLXSeq2SeqDecoding(beams: beams, maxTokens: 6, startToken: 1, endToken: 0)
            let whole = NFKMLXCountingSeq2Seq()
            XCTAssertEqual(NFKMLXSeq2SeqDecoder.generate(whole, source: [1], decoding: decoding).count, 6)
            XCTAssertEqual(whole.steps, 6, "\(beams) beams")

            let cancelled = NFKMLXCountingSeq2Seq()
            let job = NFKInferenceJob()
            let reports = NFKMLXReportCounter()
            job.progressHandler = { job in
                if reports.increment() == 3 { job.cancel() }
            }
            NFKMLXRunScope.running(job) {
                _ = NFKMLXSeq2SeqDecoder.generate(cancelled, source: [1], decoding: decoding)
            }
            XCTAssertEqual(cancelled.steps, 3, "\(beams) beams")
            XCTAssertEqual(job.progress, 0.99 * 0.5, accuracy: 1e-9)
        }
    }

    func testOPUSMTCodesBecomeLanguageTagsThatSelectTheirMarkers() {
        let tags = ["eng": "en", "vie": "vi", "de": "de", "cmn": "zh", "cmn_Hant": "zh-Hant", "yue_Hans": "yue-Hans",
                    "arb": "ar", "nan": "nan"]
        for (code, tag) in tags {
            XCTAssertEqual(NFKMLXMarianTranslator.languageTag(forCode: code), tag, code)
        }
        for marker in ["cmn", "cmn_Hans", "cmn_Hant", "nan", "wuu", "yue", "yue_Hans", "yue_Hant"] {
            let tag = NFKMLXMarianTranslator.languageTag(forCode: marker)
            XCTAssertTrue(NFKMLXMarianTranslator.markerCandidates(for: tag).contains(marker), "\(marker) as \(tag)")
        }
    }

    func testOPUSMTRefusesAParagraphPastItsPositionsAndTranslatesOneThatFits() throws {
        try requireMLXRuntime()
        let backend = NFKMLXTranslationBackend(translator: try tinyMarian(source: "vie", target: "eng"))
        let positions = NFKMLXSeq2SeqConfiguration.tinyMarian.maxPositions
        func paragraph(_ words: Int) -> String { Array(repeating: "a", count: words).joined(separator: " ") }
        func run(_ text: String) throws -> NFKInferenceResult {
            try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: text], parameters: [
                NFKParameterTargetLanguage: "en", NFKParameterMaxTokens: 4 * positions]))
        }
        // The end token takes the last position; the decode stops at the positions, past the request's limit.
        XCTAssertNoThrow(try run(paragraph(positions - 1)))
        XCTAssertNoThrow(try run(paragraph(positions - 1) + "\n" + paragraph(positions - 1)), "each paragraph fits")
        XCTAssertThrowsError(try run(paragraph(positions))) { error in
            let error = error as NSError
            XCTAssertEqual(error.domain, NFKInferenceErrorDomain)
            XCTAssertEqual(error.code, NFKInferenceError.error_InferenceContextExceeded.rawValue)
            XCTAssertEqual(error.userInfo[NFKErrorPromptTokenCountKey] as? Int, positions + 1)
            XCTAssertEqual(error.userInfo[NFKErrorContextLimitKey] as? Int, positions)
            XCTAssertTrue(error.localizedDescription.hasPrefix("opus-mt-vie-eng reads 32 source tokens, and this paragraph holds 33."),
                          error.localizedDescription)
        }
    }

    func testOPUSMTRefusalsNameWhatTheReleaseTranslatesInto() throws {
        try requireMLXRuntime()
        var decoding = try tinyMarian(source: "eng", target: "zho").defaultDecoding
        decoding.maxTokens = 2
        func refusal(_ translator: NFKMLXMarianTranslator, from source: String? = nil, to target: String) -> String? {
            do {
                _ = try NFKMLXTranslationBackend(translator: translator).translate("a b", from: source, to: target, decoding: decoding)
                return nil
            } catch {
                return (error as NSError).localizedDescription
            }
        }
        let group = try tinyMarian(source: "eng", target: "zho", markers: ["cmn_Hans", "cmn_Hant", "yue"])
        XCTAssertEqual(NFKMLXTranslationBackend(translator: group).targetLanguages, ["yue", "zh-Hans", "zh-Hant"])
        XCTAssertEqual(refusal(group, to: "fr"), "opus-mt-eng-zho does not translate into fr; it translates into yue, zh-Hans, zh-Hant")
        XCTAssertNil(refusal(group, from: "en", to: "zh-TW"))

        let pair = try tinyMarian(source: "vie", target: "eng")
        XCTAssertEqual(pair.fixedSourceLanguage, "vi")
        XCTAssertEqual(pair.fixedTargetLanguage, "en")
        XCTAssertEqual(pair.targetLanguages, ["en"])
        XCTAssertEqual(refusal(pair, to: "fr"), "opus-mt-vie-eng translates into en, not fr")
        XCTAssertEqual(refusal(pair, from: "ja", to: "en"), "opus-mt-vie-eng translates from vi, not ja")
        XCTAssertNil(refusal(pair, from: "vi", to: "en-GB"))
    }

    func testADecoderOnlyConfigurationReadsAnOutsideMemory() throws {
        try requireMLXRuntime()
        // TrOCR: no encoder layers, a 768-wide memory under a 1024-wide decoder, and an untied head.
        let config: [String: Any] = ["model_type": "trocr", "vocab_size": 64, "d_model": 16, "decoder_layers": 2,
                                     "decoder_attention_heads": 2, "decoder_ffn_dim": 32, "activation_function": "gelu",
                                     "cross_attention_hidden_size": 12, "tie_word_embeddings": false,
                                     "pad_token_id": 1, "eos_token_id": 2, "decoder_start_token_id": 2,
                                     "max_position_embeddings": 32, "scale_embedding": false]
        let c = try NFKMLXSeq2SeqConfiguration(huggingFaceConfig: config)
        XCTAssertEqual(c.encoderLayers, 0)
        XCTAssertEqual(c.crossAttentionWidth, 12)
        XCTAssertTrue(c.untiedOutputProjection)
        XCTAssertTrue(c.layerNormEmbedding)
        XCTAssertEqual(c.positions, .learned)
        let net = NFKMLXSeq2SeqNet(c)
        XCTAssertNil(net.encoder)
        XCTAssertNotNil(net.lmHead)
        let names = Set(net.parameters().flattened().map(\.0))
        XCTAssertFalse(names.contains { $0.hasPrefix("encoder.") })
        XCTAssertTrue(names.contains("decoder.embed_positions.weight"))
        XCTAssertTrue(names.contains("lm_head.weight"))
        let memory = MLXRandom.normal([1, 5, 12])
        let logits = net.decode(MLXArray([Int32(2), 7, 8]).reshaped([1, 3]), memory: memory, cache: net.makeCache())
        XCTAssertEqual(logits.shape, [1, 3, 64])
        // A VisionEncoderDecoder checkpoint names the decoder under `decoder.model.decoder` and carries
        // no `shared`; the first embed_tokens supplies it and output_projection becomes lm_head.
        XCTAssertEqual(NFKMLXSeq2SeqNet.moduleKey(for: "decoder.model.decoder.layers.0.self_attn.q_proj.weight", configuration: c, hasShared: false),
                       "decoder.layers.0.self_attn.q_proj.weight")
        XCTAssertEqual(NFKMLXSeq2SeqNet.moduleKey(for: "decoder.model.decoder.embed_tokens.weight", configuration: c, hasShared: false), "shared.weight")
        XCTAssertEqual(NFKMLXSeq2SeqNet.moduleKey(for: "decoder.output_projection.weight", configuration: c, hasShared: false), "lm_head.weight")
        XCTAssertNil(NFKMLXSeq2SeqNet.moduleKey(for: "model.encoder.embed_tokens.weight", configuration: .tinyMarian, hasShared: true))
    }

    // MARK: Tiny networks

    func testTheCachedDecodeMatchesTheTeacherForcedLogits() throws {
        try requireMLXRuntime()
        for configuration in [NFKMLXSeq2SeqConfiguration.tinyMarian, .tinyM2M100] {
            let net = NFKMLXSeq2SeqNet(configuration)
            let source = MLXArray([Int32(5), 6, 7, 8]).reshaped([1, 4])
            let target = MLXArray([Int32(configuration.decoderStartTokenId), 9, 10, 11]).reshaped([1, 4])
            let whole = net(source: source, target: target)
            let memory = net.encode(source)
            let cache = net.makeCache()
            var stepped = [MLXArray]()
            for t in 0 ..< 4 {
                stepped.append(net.decode(target[0..., t ..< t + 1], memory: memory, cache: cache))
            }
            let joined = concatenated(stepped, axis: 1)
            XCTAssertEqual(cache.length, 4)
            XCTAssertGreaterThan(cosine(joined, whole), 0.9999)
            XCTAssertLessThan(abs(joined - whole).max().item(Float.self), 1e-4)
        }
    }

    func testAFairseqTableGrowsPastItsPositionsAndKeepsItsRows() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXSeq2SeqConfiguration.tinyM2M100
        let net = NFKMLXSeq2SeqNet(configuration)
        let first = net.positions(length: 4, offset: 0, table: nil)
        eval(first)
        let reference = NFKMLXSeq2SeqNet.fairseqSinusoids(length: 200, channels: configuration.dModel,
                                                          paddingIndex: configuration.padTokenId)
        let start = configuration.padTokenId + 1
        XCTAssertEqual(abs(net.positions(length: 20, offset: 40, table: nil) - reference[start + 40 ..< start + 60]).max().item(Float.self), 0)
        XCTAssertEqual(abs(net.positions(length: 4, offset: 0, table: nil) - first).max().item(Float.self), 0, "the grown table keeps its rows")

        // A source and a cached decode both past the 32 positions, as transformers reads them.
        let length = configuration.maxPositions + 18
        let source = MLXArray((0 ..< length).map { Int32(3 + $0 % 60) }).reshaped([1, length])
        let target = MLXArray([Int32(configuration.decoderStartTokenId)] + (0 ..< length - 1).map { Int32(3 + $0 % 59) })
            .reshaped([1, length])
        let memory = net.encode(source)
        XCTAssertEqual(memory.shape, [1, length, configuration.dModel])
        let whole = net.decode(target, memory: memory, cache: net.makeCache())
        let cache = net.makeCache()
        let stepped = (0 ..< length).map { net.decode(target[0..., $0 ..< $0 + 1], memory: memory, cache: cache) }
        XCTAssertLessThan(abs(concatenated(stepped, axis: 1) - whole).max().item(Float.self), 1e-4)
    }

    func testTheT5CachedDecodeMatchesTheTeacherForcedLogits() throws {
        try requireMLXRuntime()
        let net = NFKMLXT5Seq2SeqNet(.tiny)
        let source = MLXArray([Int32(5), 6, 7, 8, 9]).reshaped([1, 5])
        let target = MLXArray([Int32(0), 9, 10, 11]).reshaped([1, 4])
        let whole = net(source: source, target: target)
        let memory = net.encode(source)
        let cache = net.makeCache()
        var stepped = [MLXArray]()
        for t in 0 ..< 4 {
            stepped.append(net.decode(target[0..., t ..< t + 1], memory: memory, cache: cache))
        }
        let joined = concatenated(stepped, axis: 1)
        XCTAssertLessThan(abs(joined - whole).max().item(Float.self), 1e-4)
        XCTAssertNotNil(net.lmHead, "MADLAD's head is untied")
    }

    func testTheCausalBucketsMirrorTheReference() {
        // bidirectional=False, 32 buckets, max distance 128: exact below 16, log-spaced after.
        XCTAssertEqual(NFKT5CachedAttention.causalBucket(0, numBuckets: 32, maxDistance: 128), 0)
        XCTAssertEqual(NFKT5CachedAttention.causalBucket(-15, numBuckets: 32, maxDistance: 128), 15)
        XCTAssertEqual(NFKT5CachedAttention.causalBucket(-16, numBuckets: 32, maxDistance: 128), 16)
        XCTAssertEqual(NFKT5CachedAttention.causalBucket(-127, numBuckets: 32, maxDistance: 128), 31)
        XCTAssertEqual(NFKT5CachedAttention.causalBucket(-1000, numBuckets: 32, maxDistance: 128), 31)
        XCTAssertEqual(NFKT5CachedAttention.causalBucket(5, numBuckets: 32, maxDistance: 128), 0, "the future has no bucket of its own")
    }

    func testBeamSearchHonorsTheForcedFirstTokenAndEnds() throws {
        try requireMLXRuntime()
        let net = NFKMLXSeq2SeqNet(.tinyM2M100)
        var decoding = NFKMLXSeq2SeqDecoding(beams: 3, maxTokens: 6, earlyStopping: true, startToken: 2, endToken: 2,
                                             forcedFirstToken: 40)
        let beam = NFKMLXSeq2SeqDecoder.generate(net, source: [5, 6, 7, 2], decoding: decoding)
        XCTAssertEqual(beam.first, 40)
        XCTAssertLessThanOrEqual(beam.count, 6)
        XCTAssertFalse(beam.dropFirst().contains(2), "the end token is not part of the output")
        decoding.beams = 1
        let greedy = NFKMLXSeq2SeqDecoder.generate(net, source: [5, 6, 7, 2], decoding: decoding)
        XCTAssertEqual(greedy.first, 40)
        decoding.suppressedTokens = [40]
        decoding.forcedFirstToken = nil
        let suppressed = NFKMLXSeq2SeqDecoder.generate(net, source: [5, 6, 7, 2], decoding: decoding)
        XCTAssertFalse(suppressed.contains(40))
    }

    func testNoRepeatNgramBansTheCompletionsTransformersBans() {
        // transformers' NoRepeatNGramLogitsProcessor: the last n-1 tokens, matched anywhere earlier.
        XCTAssertEqual(NFKMLXSeq2SeqDecoder.repeatedNgramCompletions([2, 0, 5, 7, 0, 5], size: 3), [7])
        XCTAssertEqual(NFKMLXSeq2SeqDecoder.repeatedNgramCompletions([2, 0, 0], size: 3), [])
        XCTAssertEqual(NFKMLXSeq2SeqDecoder.repeatedNgramCompletions([2, 0, 0, 0], size: 3), [0])
        XCTAssertEqual(NFKMLXSeq2SeqDecoder.repeatedNgramCompletions([4, 4], size: 1), [4, 4])
        XCTAssertEqual(NFKMLXSeq2SeqDecoder.repeatedNgramCompletions([2], size: 3), [], "shorter than the n-gram")
        XCTAssertEqual(NFKMLXSeq2SeqDecoder.repeatedNgramCompletions([2, 0, 5, 2, 0], size: 0), [])
    }

    func testBeamSearchForcesTheLastTokenAndNeverRepeatsAnNgram() throws {
        try requireMLXRuntime()
        let net = NFKMLXSeq2SeqNet(.tinyM2M100)
        var decoding = NFKMLXSeq2SeqDecoding(beams: 3, maxTokens: 12, earlyStopping: true, startToken: 2, endToken: 2,
                                             forcedLastToken: 2, noRepeatNgramSize: 2)
        for beams in [3, 1] {
            decoding.beams = beams
            let ids = [2] + NFKMLXSeq2SeqDecoder.generate(net, source: [5, 6, 7, 2], decoding: decoding)
            let bigrams = zip(ids, ids.dropFirst()).map { [$0, $1] }
            XCTAssertEqual(Set(bigrams).count, bigrams.count, "\(beams) beams repeat a bigram: \(ids)")
            XCTAssertLessThan(ids.count - 1, decoding.maxTokens, "the forced end token closes the sequence")
        }
    }

    func testTheBeamSearchCountsEveryEndTokenAndFinishesTheTopRanksAtTheLimit() throws {
        try requireMLXRuntime()
        func row(_ probabilities: [Int: Float]) -> [Float] { (0 ..< 6).map { log(probabilities[$0] ?? 1e-9) } }
        let decoding = NFKMLXSeq2SeqDecoding(beams: 2, maxTokens: 3, startToken: 0, endToken: 5, additionalEndTokens: [4])
        let first = MLXArray(row([0: 0.6, 1: 0.4]) + row([0: 0.6, 1: 0.4]), [2, 1, 6])
        // Three of the four best candidates end: [0, 4] is kept at rank 0, [0, 5] and [1, 4] at ranks 2 and 3
        // are dropped, and the second open beam, [1, 3], is the sixth candidate, which only a search keeping
        // (1 + 2 end tokens) × 2 candidates reaches.
        let second = row([4: 0.45, 2: 0.3, 5: 0.25]) + row([4: 0.36, 5: 0.34, 3: 0.3])
        // The limit's step finishes the top two candidates without an end token.
        let third = row([1: 0.9, 5: 0.1]) + row([0: 0.95, 4: 0.05])
        var fed = [[Int32]]()
        let best = try XCTUnwrap(NFKMLXSeq2SeqDecoder.beamSearch(prefix: [7], logits: first, decoding: decoding) { rows, tokens in
            fed.append(rows.asArray(Int32.self))
            fed.append(tokens.asArray(Int32.self))
            return MLXArray(fed.count == 2 ? second : third, [2, 1, 6])
        })
        XCTAssertEqual(fed, [[0, 0], [0, 1], [0, 1], [2, 3]])
        XCTAssertEqual(best.tokens, [0, 2, 1], "the limit's best hypothesis outscores the one [0, 4] ended")
        let expectedScore: Float = (log(Float(0.6)) + log(Float(0.3)) + log(Float(0.9))) / 3
        XCTAssertEqual(best.score, expectedScore, accuracy: 1e-4)
    }

    func testTheKeyValueCacheReorderCarriesEachRowsPositions() throws {
        try requireMLXRuntime()
        MLXRandom.seed(3)
        // Heads 32 wide, the narrowest a quantization group spans.
        let net = NFKMLXLanguage.makeNet(NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 2, headCount: 2, keyValueHeadCount: 1, headDimensions: 32,
            intermediateSize: 128, vocabularySize: 512, ropeTheta: 10_000))
        // Forty positions: one 32-position group of keys quantized along the sequence and a residual.
        let prompts: [[Int32]] = [Array(10 ..< 50), Array(60 ..< 100)]
        let sources = [1, 0, 1]
        let steps: [Int32] = [7, 8, 9]
        for quantization in [nil, NFKMLXKeyValueCache.Quantization(bits: 8, groupSize: 32)] {
            let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, quantization: quantization)
            _ = net(MLXArray(prompts.flatMap { $0 }).reshaped([2, 40]), cache: cache)
            cache.reorder(MLXArray(sources.map { Int32($0) }))
            let stepped = net(MLXArray(steps).reshaped([3, 1]), cache: cache)
            for (row, (source, token)) in zip(sources, steps).enumerated() {
                let single = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, quantization: quantization)
                _ = net(MLXArray(prompts[source]).reshaped([1, 40]), cache: single)
                let expected = net(MLXArray([token]).reshaped([1, 1]), cache: single)
                // A quantized row can round one step apart where the batched prefill's float error crosses a
                // level; a row read from the wrong prompt differs by the logits' whole scale.
                XCTAssertLessThan(abs(stepped[row] - expected[0]).max().item(Float.self), quantization == nil ? 1e-4 : 5e-3,
                                  "row \(row) carries prompt \(source)'s positions")
            }
            XCTAssertEqual(cache.offset, 41)
        }
    }

    /// The search a decoder runs through its cache, with every hypothesis scored from scratch instead:
    /// `logits` maps the open hypotheses to their last position's logits `[beams, 1, vocabulary]`.
    private func uncachedBeamSearch(prompt: [Int], decoding: NFKMLXSeq2SeqDecoding,
                                    logits: ([[Int]]) -> MLXArray) -> NFKMLXSeq2SeqDecoder.Hypothesis? {
        var hypotheses = [[Int]](repeating: prompt, count: decoding.beams)
        return NFKMLXSeq2SeqDecoder.beamSearch(prefix: prompt, logits: logits(hypotheses), decoding: decoding) { rows, tokens in
            hypotheses = zip(rows.asArray(Int32.self), tokens.asArray(Int32.self)).map { hypotheses[Int($0)] + [Int($1)] }
            return logits(hypotheses)
        }
    }

    func testALanguageDecoderBeamSearchMatchesTheSearchWithoutACache() throws {
        try requireMLXRuntime()
        MLXRandom.seed(5)
        let net = NFKMLXLanguage.makeNet(.tiny)
        let prompt = [1, 17, 33, 52, 9]
        var options = NFKMLXGenerationOptions()
        options.maxTokens = 8
        let greedy = net.generate(prompt: prompt, options: options)
        // Ending on tokens the decoder produces finishes hypotheses before the limit as well as at it.
        let decoding = NFKMLXSeq2SeqDecoding(beams: 3, maxTokens: 8, startToken: 0, endToken: greedy[2],
                                             additionalEndTokens: [greedy[4]])
        let cached = try XCTUnwrap(try net.beamHypothesis(prompt: prompt, decoding: decoding))
        let uncached = try XCTUnwrap(uncachedBeamSearch(prompt: prompt, decoding: decoding) { hypotheses in
            let length = hypotheses[0].count
            let tokens = MLXArray(hypotheses.flatMap { $0 }.map { Int32($0) }).reshaped([hypotheses.count, length])
            return net(tokens)[0..., (length - 1)..., 0...]
        })
        XCTAssertEqual(cached.tokens, uncached.tokens)
        XCTAssertEqual(cached.score, uncached.score, accuracy: 1e-4)
        XCTAssertEqual(try net.beamSearch(prompt: prompt, decoding: decoding), cached.tokens)
    }

    func testTheSinusoidTablesMatchTheirFormulas() throws {
        try requireMLXRuntime()
        let marian = NFKMLXSeq2SeqNet.marianSinusoids(length: 4, channels: 8)
        let m = marian.asArray(Float.self)
        XCTAssertEqual(m[0], 0, accuracy: 1e-6)
        XCTAssertEqual(m[4], 1, accuracy: 1e-6)
        XCTAssertEqual(m[8 + 1], sinf(1 / powf(10000, 2.0 / 8)), accuracy: 1e-6)
        let fairseq = NFKMLXSeq2SeqNet.fairseqSinusoids(length: 4, channels: 8, paddingIndex: 1)
        let f = fairseq.asArray(Float.self)
        XCTAssertEqual(f[8 ..< 16].map { abs($0) }.max()!, 0, "the padding row is zero")
        XCTAssertEqual(f[16 + 1], sinf(2 * expf(-1 * logf(10000) / 3)), accuracy: 1e-6)
    }

    // MARK: Released weights

    private func release(_ weightsKey: String, _ recordKey: String) throws -> (URL, [String: MLXArray]) {
        let env = NFKMLXValidationConfig.environment
        guard let directory = env[weightsKey], let record = env[recordKey],
              FileManager.default.fileExists(atPath: directory), FileManager.default.fileExists(atPath: record) else {
            throw XCTSkip("set \(weightsKey) (release directory) and \(recordKey) (oracle record), both present on disk")
        }
        let arrays = try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: record)).arrays
        return (URL(fileURLWithPath: directory), arrays)
    }

    private func ints(_ array: MLXArray) -> [Int] { array.asArray(Int32.self).map(Int.init) }

    /// A reference output sequence without its start token and from its end token on.
    private func generated(_ ids: [Int], endToken: Int) -> [Int] {
        let body = Array(ids.dropFirst())
        guard let end = body.firstIndex(of: endToken) else { return body }
        return Array(body[..<end])
    }

    private func checkSeams<Model: NFKMLXSeq2SeqDecodable>(_ model: Model, encode: (MLXArray) -> MLXArray,
                                                          decode: (MLXArray, MLXArray) -> MLXArray,
                                                          record: [String: MLXArray], decoding: NFKMLXSeq2SeqDecoding,
                                                          sourceIds: [Int], name: String, tolerance: Float = 0.999) {
        XCTAssertEqual(sourceIds, ints(record["source_ids"]!), "\(name) source ids")
        let source = MLXArray(sourceIds.map { Int32($0) }).reshaped([1, sourceIds.count])
        let memory = encode(source)
        let encoderCosine = cosine(memory[0], record["encoder_hidden"]!)
        XCTAssertGreaterThan(encoderCosine, tolerance, "\(name) encoder")
        let decoderInput = record["decoder_input"]!
        let logits = decode(decoderInput.reshaped([1, decoderInput.dim(0)]), memory)
        let logitCosine = cosine(logits[0], record["output"]!)
        XCTAssertGreaterThan(logitCosine, tolerance, "\(name) teacher-forced logits")
        let argmax = logits[0].argMax(axis: -1).asArray(Int32.self)
        let referenceArgmax = record["output"]!.argMax(axis: -1).asArray(Int32.self)
        let agreeing = zip(argmax, referenceArgmax).filter { $0 == $1 }.count
        print("\(name): encoder cosine \(encoderCosine); logit cosine \(logitCosine); argmax \(agreeing)/\(argmax.count)")
        var greedyDecoding = decoding
        greedyDecoding.beams = 1
        let greedy = NFKMLXSeq2SeqDecoder.generate(model, source: sourceIds, decoding: greedyDecoding)
        XCTAssertEqual(greedy, generated(ints(record["greedy"]!), endToken: decoding.endToken), "\(name) greedy tokens")
        var beamDecoding = decoding
        beamDecoding.beams = ints(record["beams"]!)[0]
        let beam = NFKMLXSeq2SeqDecoder.generate(model, source: sourceIds, decoding: beamDecoding)
        XCTAssertEqual(beam, generated(ints(record["beam"]!), endToken: decoding.endToken), "\(name) beam tokens")
    }

    func testMarianMatchesTheReference() throws {
        try requireMLXRuntime()
        let (directory, record) = try release("IK_VAL_MARIAN", "IK_PARITY_MARIAN")
        let translator = try NFKMLXMarian.translator(directoryURL: directory)
        XCTAssertEqual(translator.sourceLanguage, "en")
        XCTAssertEqual(translator.targetLanguage, "de")
        for (index, sentence) in Self.sentences.enumerated() {
            XCTAssertEqual(translator.sourceIds(for: sentence, target: nil), ints(record["tokens_\(index)"]!), "tokens of \(sentence)")
        }
        var decoding = translator.defaultDecoding
        decoding.maxTokens = 64
        checkSeams(translator.net, encode: { translator.net.encode($0) }, decode: { translator.net.decode($0, memory: $1, cache: translator.net.makeCache()) },
                   record: record, decoding: decoding, sourceIds: translator.sourceIds(for: Self.sentences[1], target: nil), name: "marian")
        let text = try translator.translate(Self.sentences[1], from: "en", to: "de", decoding: decoding)
        print("marian:", text)
        XCTAssertFalse(text.isEmpty)
        let targetIds = translator.targetTokenizer.encode(Self.target, dummyPrefix: nil) + [0]
        XCTAssertEqual(targetIds, ints(record["target_ids"]!), "target tokenization")
        let loss = NFKMLXTranslationObjective()(translator.net, record["source_ids"]!, record["target_ids"]!)
        XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0], accuracy: 1e-2, "training loss")
        print("loss mine \(loss.item(Float.self)) reference \(record["loss"]!.asArray(Float.self)[0])")
    }

    func testM2M100MatchesTheReference() throws {
        try checkM2M100(weightsKey: "IK_VAL_M2M100", recordKey: "IK_PARITY_M2M100", variant: .m418M, name: "m2m100")
    }

    func testM2M100_1_2BMatchesTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("m2m100-1.2b")
        try checkM2M100(weightsKey: "IK_VAL_M2M100_1_2B", recordKey: "IK_PARITY_M2M100_1_2B", variant: .m1_2B, name: "m2m100-1.2b")
    }

    func testNLLBMatchesTheReference() throws {
        try checkNLLB(weightsKey: "IK_VAL_NLLB", recordKey: "IK_PARITY_NLLB", variant: .distilled600M, name: "nllb-200")
    }

    func testNLLBDistilled1_3BMatchesTheReference() throws {
        try checkNLLB(weightsKey: "IK_VAL_NLLB_DISTILLED_1_3B", recordKey: "IK_PARITY_NLLB_DISTILLED_1_3B", variant: .distilled1_3B, name: "nllb-200-distilled-1.3b")
    }

    func testNLLB1_3BMatchesTheReference() throws {
        try checkNLLB(weightsKey: "IK_VAL_NLLB_1_3B", recordKey: "IK_PARITY_NLLB_1_3B", variant: .m1_3B, name: "nllb-200-1.3b")
    }

    func testNLLB3_3BMatchesTheReference() throws {
        try checkNLLB(weightsKey: "IK_VAL_NLLB_3_3B", recordKey: "IK_PARITY_NLLB_3_3B", variant: .m3_3B, name: "nllb-200-3.3b")
    }

    private func checkNLLB(weightsKey: String, recordKey: String, variant: NFKMLXNLLBVariant, name: String) throws {
        try requireMLXRuntime()
        let (directory, record) = try release(weightsKey, recordKey)
        let translator = try NFKMLXNLLB.translator(directoryURL: directory, variant: variant)
        XCTAssertEqual(translator.languageIds["eng_Latn"], 256047)
        for (index, sentence) in Self.sentences.enumerated() {
            XCTAssertEqual(translator.sourceIds(for: sentence, source: "en"), ints(record["tokens_\(index)"]!), "tokens of \(sentence)")
        }
        var decoding = translator.defaultDecoding
        decoding.maxTokens = 64
        decoding.forcedFirstToken = translator.languageIds["deu_Latn"]
        checkSeams(translator.net, encode: { translator.net.encode($0) }, decode: { translator.net.decode($0, memory: $1, cache: translator.net.makeCache()) },
                   record: record, decoding: decoding, sourceIds: translator.sourceIds(for: Self.sentences[1], source: "en"), name: name)
        var greedy = decoding
        greedy.beams = 1
        let greedyText = try translator.translate(Self.sentences[1], from: "en", to: "de", decoding: greedy)
        XCTAssertEqual(greedyText, utf8(record["greedy_text"]!), "\(name) greedy text")
        var beam = decoding
        beam.beams = ints(record["beams"]!)[0]
        let beamText = try translator.translate(Self.sentences[1], from: "en", to: "de", decoding: beam)
        XCTAssertEqual(beamText, utf8(record["beam_text"]!), "\(name) beam text")
        print("\(name):", greedyText)
        XCTAssertEqual([translator.languageIds["deu_Latn"]!] + translator.tokenizer.encode(Self.target, dummyPrefix: nil) + [2],
                       ints(record["target_ids"]!), "target tokenization")
        let loss = NFKMLXTranslationObjective()(translator.net, record["source_ids"]!, record["target_ids"]!)
        XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0], accuracy: 1e-2, "training loss")
        print("loss mine \(loss.item(Float.self)) reference \(record["loss"]!.asArray(Float.self)[0])")
    }

    /// SMaLL-100 carries the target marker on the source and starts its decoder plain.
    func testSMaLL100MatchesTheReference() throws {
        try checkM2M100(weightsKey: "IK_VAL_SMALL100", recordKey: "IK_PARITY_SMALL100", variant: .small100, name: "small100")
    }

    private func checkM2M100(weightsKey: String, recordKey: String, variant: NFKMLXM2M100Variant, name: String) throws {
        try requireMLXRuntime()
        let (directory, record) = try release(weightsKey, recordKey)
        let translator = try NFKMLXM2M100.translator(directoryURL: directory, variant: variant)
        XCTAssertEqual(translator.languageIds["en"], 128022)
        for (index, sentence) in Self.sentences.enumerated() {
            XCTAssertEqual(translator.sourceIds(for: sentence, source: "en", target: "de"), ints(record["tokens_\(index)"]!), "tokens of \(sentence)")
        }
        var decoding = translator.defaultDecoding
        decoding.maxTokens = 64
        if variant != .small100 {
            decoding.forcedFirstToken = translator.languageIds["de"]
        }
        checkSeams(translator.net, encode: { translator.net.encode($0) }, decode: { translator.net.decode($0, memory: $1, cache: translator.net.makeCache()) },
                   record: record, decoding: decoding, sourceIds: translator.sourceIds(for: Self.sentences[1], source: "en", target: "de"), name: name)
        let text = try translator.translate(Self.sentences[1], from: "en", to: "de", decoding: decoding)
        print("\(name):", text)
        XCTAssertFalse(text.isEmpty)
        let marker: [Int] = variant == .small100 ? [] : [translator.languageIds["de"]!]
        XCTAssertEqual(marker + translator.tokenizer.encode(Self.target, dummyPrefix: nil) + [2],
                       ints(record["target_ids"]!), "target tokenization")
        let loss = NFKMLXTranslationObjective()(translator.net, record["source_ids"]!, record["target_ids"]!)
        XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0], accuracy: 1e-2, "training loss")
        print("loss mine \(loss.item(Float.self)) reference \(record["loss"]!.asArray(Float.self)[0])")
    }

    func testMADLADMatchesTheReference() throws {
        try checkMADLAD(weightsKey: "IK_VAL_MADLAD", recordKey: "IK_PARITY_MADLAD", half: false, name: "madlad")
    }

    /// Two released madlad400-3b-mt adapters held beside the encoder and decoder at their own strengths, one over
    /// every attention and feed-forward projection and one over the query and value projections, against PEFT's
    /// adapters active together at those strengths, at float32 (`run_reference.py madlad_adapters`): the
    /// teacher-forced logits over the adapted model's greedy output, the adapters' own change to them, and the
    /// greedy tokens.
    func testMADLADHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        let (directory, record) = try release("IK_VAL_MADLAD", "IK_PARITY_MADLAD_ADAPTERS")
        let env = NFKMLXValidationConfig.environment
        guard let newsPath = env["IK_VAL_LORA_MADLAD_EN_DV"], let fonPath = env["IK_VAL_LORA_MADLAD_FON_FR"] else {
            throw XCTSkip("set IK_VAL_LORA_MADLAD_EN_DV and IK_VAL_LORA_MADLAD_FON_FR")
        }
        let strengths = record["strengths"]!.asArray(Float.self)
        let adapters = zip([newsPath, fonPath], strengths).map { (url: URL(fileURLWithPath: $0), strength: $1) }
        let backend = try NFKMLXMADLAD.backend(directoryURL: directory, half: false, residency: .resident, adapters: adapters)
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        let translator = try XCTUnwrap(backend.translator as? NFKMLXMADLADTranslator)
        let sourceIds = try XCTUnwrap(translator.sourceIds(for: Self.sentences[1], target: "dv"))
        XCTAssertEqual(sourceIds, ints(record["source_ids"]!), "source ids")

        let net = translator.net
        let source = MLXArray(sourceIds.map { Int32($0) }).reshaped([1, sourceIds.count])
        let decoderInput = record["decoder_input"]!.reshaped([1, -1])
        func logits(at run: [Float]) -> MLXArray {
            let logits = NFKMLXAdapterRun.$strengths.withValue(run) {
                net.decode(decoderInput, memory: net.encode(source), cache: net.makeCache())[0]
            }
            eval(logits)
            return logits
        }
        let adapted = logits(at: strengths)
        let base = logits(at: strengths.map { _ in 0 })
        let reference = record["output"]!, referenceBase = record["base_output"]!
        let similarity = cosine(adapted, reference)
        let change = cosine(adapted - base, reference - referenceBase)
        print("VALIDATION PARITY madlad-adapters: strengths \(strengths), logit cosine \(similarity), "
              + "the adapters' change \(change), base \(cosine(base, referenceBase))")
        XCTAssertEqual(adapted.argMax(axis: -1).asArray(Int32.self), reference.argMax(axis: -1).asArray(Int32.self))
        XCTAssertGreaterThan(similarity, 0.99999)
        XCTAssertGreaterThan(change, 0.9999, "the adapters change the logits as PEFT's do")

        var decoding = translator.defaultDecoding
        decoding.maxTokens = 64
        decoding.beams = 1
        let greedy = NFKMLXAdapterRun.$strengths.withValue(strengths) {
            NFKMLXSeq2SeqDecoder.generate(net, source: sourceIds, decoding: decoding)
        }
        XCTAssertEqual(greedy, generated(ints(record["greedy"]!), endToken: decoding.endToken), "greedy tokens")
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: Self.sentences[1]],
                                          parameters: [NFKParameterTargetLanguage: "dv", NFKParameterMaxTokens: 64,
                                                       NFKParameterAdapterStrengths: [0, 0]])
        let off = try XCTUnwrap(backend.runInference(for: request).output(forKey: NFKOutputText) as? String)
        let baseTranslation = try NFKMLXAdapterRun.$strengths.withValue([0, 0]) {
            try translator.translate(Self.sentences[1], from: "en", to: "dv", decoding: decoding)
        }
        XCTAssertEqual(off, baseTranslation, "a run at strength 0 translates as the base model")
    }

    /// The 7B loaded `half` against a bfloat16 record (`MADLAD_DTYPE=bfloat16`): two bfloat16 stacks,
    /// held to the tolerances the TranslateGemma 12B set.
    func testMADLAD7BMatchesTheReference() throws {
        try checkMADLAD(weightsKey: "IK_VAL_MADLAD_7B", recordKey: "IK_PARITY_MADLAD_7B", half: true, name: "madlad-7b")
    }

    /// The 7B at the release's float32, 33 GB that this machine holds on neither side. The reference
    /// reads each block as its forward reaches it (`run_reference.py madlad_layerwise`), and the port
    /// streams the blocks `.automatic` cannot hold.
    func testMADLAD7BStreamedAtFloat32MatchesTheReference() throws {
        try checkMADLAD(weightsKey: "IK_VAL_MADLAD_7B", recordKey: "IK_PARITY_MADLAD_7B_F32", half: false,
                        name: "madlad-7b-f32", streams: true)
    }

    private func checkMADLAD(weightsKey: String, recordKey: String, half: Bool, name: String, streams: Bool = false) throws {
        try requireMLXRuntime()
        let (directory, record) = try release(weightsKey, recordKey)
        let translator = try NFKMLXMADLAD.translator(directoryURL: directory, half: half)
        let streamsBlocks = translator.net.encoderStream != nil || translator.net.decoderStream != nil
        XCTAssertEqual(streamsBlocks, streams, "\(name) streams only what this machine cannot hold")
        XCTAssertEqual(NFKMLXTranslationBackend(translator: translator).streamedLayerCount > 0, streams)
        for (index, sentence) in Self.sentences.enumerated() {
            XCTAssertEqual(translator.sourceIds(for: sentence, target: "de"), ints(record["tokens_\(index)"]!), "tokens of \(sentence)")
        }
        var decoding = translator.defaultDecoding
        decoding.maxTokens = 64
        checkSeams(translator.net, encode: { translator.net.encode($0) }, decode: { translator.net.decode($0, memory: $1, cache: translator.net.makeCache()) },
                   record: record, decoding: decoding, sourceIds: translator.sourceIds(for: Self.sentences[1], target: "de")!, name: name,
                   tolerance: half ? 0.995 : 0.999)
        let text = try translator.translate(Self.sentences[1], from: nil, to: "de", decoding: decoding)
        print("\(name):", text)
        XCTAssertFalse(text.isEmpty)
        XCTAssertEqual(translator.segmenter.encode(Self.target) + [2], ints(record["target_ids"]!), "target tokenization")
        let loss = NFKMLXTranslationObjective()(translator.net, record["source_ids"]!, record["target_ids"]!)
        XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0], accuracy: half ? 0.1 : 1e-2, "training loss")
        print("loss mine \(loss.item(Float.self)) reference \(record["loss"]!.asArray(Float.self)[0])")
        try translator.net.verifyStream()
        for (stack, stream, blocks) in [("encoder", translator.net.encoderStream, translator.net.configuration.encoder.layers),
                                        ("decoder", translator.net.decoderStream, translator.net.configuration.decoderLayers)] {
            guard let stream else { continue }
            let (bytes, seconds) = stream.readStatistics
            print("\(name) \(stack): \(stream.layers.count) of \(blocks) blocks streamed, "
                  + String(format: "%.1f GB read at %.2f GB/s", Double(bytes) / 1e9, Double(bytes) / 1e9 / max(seconds, 1e-9)))
        }
    }

    // MARK: TranslateGemma

    private static let translateGemmaPrompt = "<start_of_turn>user\nYou are a professional English (en) to German (de) translator. Your goal is to accurately convey the meaning and nuances of the original English text while adhering to German grammar, vocabulary, and cultural sensitivities.\nProduce only the German translation, without any additional explanations or commentary. Please translate the following English text into German:\n\n\nThe quick brown fox jumps over the lazy dog.<end_of_turn>\n<start_of_turn>model\n"

    private func tinyGemmaTokenizer() throws -> NFKMLXGemmaTokenizer {
        var vocabulary: [String: Int] = ["<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3]
        for (index, piece) in ["\u{2581}", "H", "i", "\n", "u", "s", "e", "r", "m", "o", "d", "l", "\n\n"].enumerated() {
            vocabulary[piece] = 10 + index
        }
        let added: [[String: Any]] = [
            ["id": 2, "content": "<bos>", "special": true],
            ["id": 105, "content": "<start_of_turn>", "special": true],
            ["id": 106, "content": "<end_of_turn>", "special": true],
        ]
        let json: [String: Any] = ["model": ["vocab": vocabulary, "merges": [["\n", "\n"]], "unk_token": "<unk>"],
                                   "added_tokens": added]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("translategemma-tok-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        return try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
    }

    private func tinyTranslateGemma() throws -> NFKMLXTranslateGemmaTranslator {
        try requireMLXRuntime()
        let model = NFKMLXGemma3Model(decoder: NFKMLXGemma3Net(.tiny), vision: nil, projector: nil,
                                      tokenizer: try tinyGemmaTokenizer(), tokens: NFKMLXGemma3Tokens(), chatTemplate: nil)
        return NFKMLXTranslateGemmaTranslator(model: model, languages: ["en": "English", "de": "German", "de-DE": "German",
                                                                         "zh-Hant": "Chinese", "pt-BR": "Portuguese"],
                                              identifier: "translategemma")
    }

    func testTranslateGemmaRendersTheReleaseTemplate() throws {
        let translator = try tinyTranslateGemma()
        XCTAssertEqual(translator.prompt(text: "  The quick brown fox jumps over the lazy dog. ", sourceCode: "en", targetCode: "de"),
                       Self.translateGemmaPrompt)
    }

    func testTranslateGemmaResolvesLanguageTags() throws {
        let translator = try tinyTranslateGemma()
        XCTAssertEqual(translator.code(for: "de_de"), "de-DE")
        XCTAssertEqual(translator.code(for: "de-AT"), "de", "an unnamed region falls back to the language")
        XCTAssertEqual(translator.code(for: "ZH-hant"), "zh-Hant")
        XCTAssertEqual(translator.code(for: "pt-br"), "pt-BR")
        XCTAssertNil(translator.code(for: "xx"))
        XCTAssertTrue(translator.supports(language: "en-GB"))
    }

    func testTheTranslationBackendRunsHeldAdaptersAtEachRequestsStrength() throws {
        let translator = try tinyTranslateGemma()
        let plain = try tinyTranslateGemma()
        eval(plain.model.decoder)
        translator.model.decoder.update(parameters: plain.model.decoder.parameters())
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("translation-adapter-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("adapter_model.safetensors")
        try MLX.save(arrays: [
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": MLXRandom.normal([4, 64], key: MLXRandom.key(1)) * 0.2,
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": MLXRandom.normal([64, 4], key: MLXRandom.key(2)) * 0.2,
        ], url: file)
        try JSONSerialization.data(withJSONObject: ["peft_type": "LORA", "r": 4, "lora_alpha": 32])
            .write(to: directory.appendingPathComponent("adapter_config.json"))

        let backend = try NFKMLXTranslationBackend.holding([(file, 1)], in: translator.model.decoder, translator: translator,
                                                           modulePath: NFKMLXGemma3.adapterModulePath)
        let base = try NFKMLXTranslationBackend.holding([], in: plain.model.decoder, translator: plain)
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        XCTAssertFalse(base.supportedParameterKeys.contains(NFKParameterAdapterStrengths), "a model without adapters")
        XCTAssertTrue(translator.model.decoder.layers[0].attention.queryProjection is NFKMLXAdaptedLinear)

        func translate(_ backend: NFKMLXTranslationBackend, _ strengths: [Float]?) throws -> String {
            var parameters: [String: Any] = [NFKParameterSourceLanguage: "en", NFKParameterTargetLanguage: "de",
                                             NFKParameterMaxTokens: 3]
            parameters[NFKParameterAdapterStrengths] = strengths?.map { NSNumber(value: $0) }
            let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "Hi"], parameters: parameters))
            return try XCTUnwrap(result.output(forKey: NFKOutputText) as? String)
        }
        XCTAssertEqual(try translate(backend, [0]), try translate(base, nil), "strength 0 translates as the base model")
        XCTAssertThrowsError(try translate(backend, [1, 1]), "one strength per held adapter")
    }

    func testTranslateGemmaReadsTheLanguageTableFromTheTemplate() throws {
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let template = "{%- set languages = {\n    \"de\": \"German\",\n    \"de-DE\": \"German\",\n    \"en\": \"English\",\n}\n-%}\n{{ bos_token }}\n{%- if messages[0][\"role\"] != \"user\" -%}{{ raise_exception(\"x\") }}{%- endif -%}"
        try template.write(to: scratch.appendingPathComponent("chat_template.jinja"), atomically: true, encoding: .utf8)
        let table = NFKMLXTranslateGemmaTranslator.languageTable(inDirectory: scratch)
        XCTAssertEqual(table, ["de": "German", "de-DE": "German", "en": "English"])
    }

    func testTranslateGemmaObjectiveScoresTheModelTurnOnly() throws {
        try requireMLXRuntime()
        // Confident logits at the target positions score near zero regardless of the prompt positions.
        let vocabulary = 8
        var values = [Float](repeating: 0, count: 5 * vocabulary)
        let target: [Int32] = [3, 5]
        values[2 * vocabulary + 3] = 30
        values[3 * vocabulary + 5] = 30
        let loss = NFKMLXTranslateGemmaObjective().loss(logits: MLXArray(values, [1, 5, vocabulary]), promptLength: 3,
                                                        target: MLXArray(target))
        XCTAssertLessThan(loss.item(Float.self), 1e-4)
    }

    func testTranslateGemmaFineTuningAdaptsTheAttentionAndReloads() throws {
        try requireMLXRuntime()
        let net = NFKMLXGemma3Net(.tiny)
        let prompt = MLXArray([Int32(2), 105, 7, 8, 9, 106, 105])
        let target = MLXArray([Int32(11), 12, 106])
        let before = NFKMLXTranslateGemmaObjective()(net, prompt, target).item(Float.self)
        let losses = try NFKMLXTranslateGemma.fineTune(net, examples: { _ in (prompt, target) }, rank: 2, steps: 10)
        XCTAssertLessThan(losses.last!, before)
        let adapted = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRALinear }.map(\.0)
        XCTAssertFalse(adapted.isEmpty)
        XCTAssertTrue(adapted.allSatisfy { $0.hasPrefix("layers.") && ($0.hasSuffix(".q_proj") || $0.hasSuffix(".v_proj")) })
        try NFKMLXLoRA.merge(into: net)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).safetensors")
        try NFKMLXWeights.save(net, to: url)
        let reloaded = NFKMLXGemma3Net(.tiny)
        try NFKMLXWeights.apply(Array(try NFKMLXWeights.loadCheckpoint(url: url).arrays), to: reloaded)
        let full = concatenated([prompt, target]).reshaped([1, 10])
        XCTAssertLessThan(abs(net(full) - reloaded(full)).max().item(Float.self), 1e-5)
    }

    func testTranslateGemmaBeamSearchMatchesTheSearchWithoutACache() throws {
        try requireMLXRuntime()
        MLXRandom.seed(9)
        let translator = try tinyTranslateGemma()
        let model = translator.model
        let prompt = translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        var decoding = translator.defaultDecoding
        decoding.beams = 3
        decoding.maxTokens = 8
        // The prompt and the search run past the tiny decoder's four-position sliding window, so the sliding
        // cache drops rows between the reorders.
        XCTAssertGreaterThan(prompt.count, model.decoder.configuration.slidingWindow)
        let cached = try XCTUnwrap(try model.beamHypothesis(tokens: prompt, decoding: decoding))
        let uncached = try XCTUnwrap(uncachedBeamSearch(prompt: prompt, decoding: decoding) { hypotheses in
            concatenated(hypotheses.map { model.logits(tokens: $0, softTokens: nil)[0..., ($0.count - 1)..., 0...] }, axis: 0)
        })
        XCTAssertEqual(cached.tokens, uncached.tokens)
        XCTAssertEqual(cached.score, uncached.score, accuracy: 1e-4)
        XCTAssertEqual(try translator.translate("Hi", from: "en", to: "de", decoding: decoding),
                       model.decode(cached.tokens).trimmingCharacters(in: .whitespacesAndNewlines))
    }

    func testTranslateGemmaMatchesTheReference() throws {
        try checkTranslateGemma(weightsKey: "IK_VAL_TRANSLATEGEMMA", recordKey: "IK_PARITY_TRANSLATEGEMMA",
                                precision: .float32, name: "translategemma")
    }

    /// The 12B is 24 GB of bfloat16: the reference runs at that precision (`TRANSLATEGEMMA_DTYPE=bfloat16`)
    /// and the port loads at `.checkpoint`, so the comparison is bfloat16 against bfloat16. The release is
    /// past the working set of a 32 GB machine, so the decoder streams the layers it cannot hold.
    func testTranslateGemma12BMatchesTheReference() throws {
        try checkTranslateGemma(weightsKey: "IK_VAL_TRANSLATEGEMMA_12B", recordKey: "IK_PARITY_TRANSLATEGEMMA_12B",
                                precision: .checkpoint, residency: .streamed, name: "translategemma-12b")
    }

    /// The streamed 12B with the 4B held beside it as its draft: the greedy continuation is the record's,
    /// in fewer passes of the 12B than tokens.
    func testTranslateGemma12BDraftedByThe4BMatchesTheReference() throws {
        try checkTranslateGemmaDrafted(weightsKey: "IK_VAL_TRANSLATEGEMMA_12B", recordKey: "IK_PARITY_TRANSLATEGEMMA_12B",
                                       name: "translategemma-12b")
    }

    /// The streamed 27B with the 4B as its draft, which holds no 27B layer beside the 4B on a 32 GB machine.
    func testTranslateGemma27BDraftedByThe4BMatchesTheReference() throws {
        try checkTranslateGemmaDrafted(weightsKey: "IK_VAL_TRANSLATEGEMMA_27B", recordKey: "IK_PARITY_TRANSLATEGEMMA_27B",
                                       name: "translategemma-27b")
    }

    /// MLX's own memory beside the machine's working set, for a streamed run's record.
    private static var memoryReading: String {
        String(format: "; MLX peak %.1f GB, active %.1f GB, cache %.1f GB, working set %.1f GB",
               Double(NFKMLXGPU.peakMemory) / 1e9, Double(NFKMLXGPU.activeMemory) / 1e9,
               Double(NFKMLXGPU.cacheMemory) / 1e9, Double(NFKMLXGPU.recommendedWorkingSetSize) / 1e9)
    }

    private func checkTranslateGemmaDrafted(weightsKey: String, recordKey: String, name: String) throws {
        try requireMLXRuntime()
        let (directory, record) = try release(weightsKey, recordKey)
        guard let draftPath = NFKMLXValidationConfig.environment["IK_VAL_TRANSLATEGEMMA"],
              FileManager.default.fileExists(atPath: draftPath) else {
            throw XCTSkip("set IK_VAL_TRANSLATEGEMMA to the translategemma-4b-it release directory, the draft")
        }
        let translator = try NFKMLXTranslateGemma.translator(directoryURL: directory, draftDirectoryURL: URL(fileURLWithPath: draftPath),
                                                             precision: .checkpoint, residency: .streamed)
        let stream = try XCTUnwrap(translator.model.decoder.layerStream)
        let ids = translator.promptTokens(text: Self.sentences[1], sourceCode: "en", targetCode: "de")
        XCTAssertEqual(ids, ints(record["tokens"]!), "the rendered template's ids")
        let started = Date()
        let produced = try translator.generate(promptTokens: ids, maxTokens: 48)
        let seconds = Date().timeIntervalSince(started)
        XCTAssertEqual(produced, ints(record["continuation"]!).filter { $0 != 1 && $0 != 106 }, "greedy continuation")
        let report = translator.model.lastSpeculativeReport
        print("\(name) drafted by the 4B: \(produced.count) tokens in \(report.rounds + 1) passes, "
              + "\(report.accepted) of \(report.proposed) proposals kept, \(stream.layers.count) of "
              + "\(translator.model.decoder.configuration.layerCount) layers streamed, " + String(format: "%.1f s", seconds)
              + Self.memoryReading)
        XCTAssertLessThan(report.rounds + 1, produced.count, "fewer passes of the streamed model than tokens")
    }

    /// The 27B is 55 GB of bfloat16, so neither side holds it whole: the reference reads each decoder layer
    /// as its forward reaches it (`run_reference.py translategemma_layerwise`), and the port streams the
    /// layers it cannot hold.
    func testTranslateGemma27BMatchesTheReference() throws {
        try checkTranslateGemma(weightsKey: "IK_VAL_TRANSLATEGEMMA_27B", recordKey: "IK_PARITY_TRANSLATEGEMMA_27B",
                                precision: .checkpoint, residency: .streamed, name: "translategemma-27b")
    }

    private func checkTranslateGemma(weightsKey: String, recordKey: String, precision: NFKMLXWeightPrecision,
                                     residency: NFKMLXResidency = .automatic, name: String) throws {
        try requireMLXRuntime()
        let (directory, record) = try release(weightsKey, recordKey)
        let translator = try NFKMLXTranslateGemma.translator(directoryURL: directory, precision: precision,
                                                             residency: residency)
        let stream = translator.model.decoder.layerStream
        if residency == .streamed {
            XCTAssertNotNil(stream, "a release past the working set streams")
        }
        XCTAssertGreaterThan(translator.languages.count, 500)
        let ids = translator.promptTokens(text: Self.sentences[1], sourceCode: "en", targetCode: "de")
        XCTAssertEqual(ids, ints(record["tokens"]!), "the rendered template's ids")
        // The logits come from the last layer state: one pass of a streamed decoder reads every layer it does
        // not hold, and the states end on the post-norm hidden state the logits project.
        let states = translator.model.decoder.layerStates(MLXArray(ids.map { Int32($0) }).reshaped([1, ids.count]))
        let logits = translator.model.decoder.logits(fromHidden: states[states.count - 1])
        let tail = logits[0, (ids.count - 16)..., 0...]
        let logitCosine = cosine(tail, record["output"]!)
        // A float32 load reproduces the reference to float error; a .checkpoint load compares bfloat16
        // against a bfloat16 reference, where the two accumulation orders drift apart over the stack.
        XCTAssertGreaterThan(logitCosine, precision == .float32 ? 0.999 : 0.995)
        if record["hidden_last.0"] != nil {
            var worst: (layer: Int, cosine: Float) = (-1, 1)
            for (index, state) in states.enumerated() {
                guard let reference = record["hidden_last.\(index)"] else { continue }
                let layerCosine = cosine(state[0, ids.count - 1], reference)
                if layerCosine < worst.cosine { worst = (index, layerCosine) }
            }
            print("\(name): worst layer state cosine \(worst.cosine) at layer \(worst.layer) of \(states.count - 1)")
            XCTAssertGreaterThan(worst.cosine, precision == .float32 ? 0.999 : 0.99, "a layer diverges beyond precision drift")
        }
        let argmax = tail.argMax(axis: -1).asArray(Int32.self)
        let agreeing = zip(argmax, record["output"]!.argMax(axis: -1).asArray(Int32.self)).filter { $0 == $1 }.count
        let continuation = ints(record["continuation"]!)
        let produced: [Int]
        if stream == nil {
            produced = try translator.generate(promptTokens: ids, maxTokens: 48)
            XCTAssertEqual(produced, continuation.filter { $0 != 1 && $0 != 106 }, "greedy continuation")
        } else {
            // A streamed decoder reads every layer it does not hold on each step, so the greedy continuation
            // is checked teacher-forced in one pass: each position's argmax is the record's next token, the
            // stop token included. The drafted tests generate it through the cache.
            let forced = translator.model.logits(tokens: ids + continuation.dropLast(), softTokens: nil)
            let predicted = forced[0, (ids.count - 1)..., 0...].argMax(axis: -1).asArray(Int32.self).map(Int.init)
            XCTAssertEqual(predicted, continuation, "greedy continuation, teacher-forced")
            produced = predicted.filter { $0 != 1 && $0 != 106 }
        }
        // A streamed decoder decodes the translation from the continuation above.
        let text = stream == nil
            ? try translator.translate(Self.sentences[1], from: "en", to: "de", decoding: translator.defaultDecoding)
            : translator.model.decode(produced).trimmingCharacters(in: .whitespacesAndNewlines)
        print("\(name):", text, "| logit cosine \(logitCosine); argmax \(agreeing)/16")
        XCTAssertFalse(text.isEmpty)
        let loss = NFKMLXTranslateGemmaObjective()(translator.model.decoder, record["tokens"]!, record["target_ids"]!)
        // Two bfloat16 stacks differ in accumulation order, and a 262k-way cross-entropy over a dozen
        // positions amplifies the logit drift; the 12B measures 0.43 against 0.48.
        XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0],
                       accuracy: precision == .float32 ? 1e-2 : 0.1, "fine-tuning loss")
        print("loss mine \(loss.item(Float.self)) reference \(record["loss"]!.asArray(Float.self)[0])")
        if let stream {
            let (bytes, seconds) = stream.readStatistics
            print("\(name): \(stream.layers.count) of \(translator.model.decoder.configuration.layerCount) layers streamed, "
                  + String(format: "%.1f GB read at %.2f GB/s", Double(bytes) / 1e9, Double(bytes) / 1e9 / max(seconds, 1e-9))
                  + Self.memoryReading)
        }
    }

    // MARK: Seed-X

    /// A tiny Seed-X translator: a random two-layer Mistral-geometry decoder and a Metaspace tokenizer
    /// that spells the prompt's characters through byte fallback.
    private func tinySeedX() throws -> NFKMLXSeedXTranslator {
        var vocabulary: [String: Int] = ["<unk>": 0, "<s>": 1, "</s>": 2, "\u{2581}": 3]
        for byte in 0 ..< 256 {
            vocabulary[String(format: "<0x%02X>", byte)] = 4 + byte
        }
        let json: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocabulary, "merges": [] as [Any], "byte_fallback": true],
            "added_tokens": [["id": 0, "content": "<unk>", "special": true], ["id": 1, "content": "<s>", "special": true],
                             ["id": 2, "content": "</s>", "special": true]],
        ]
        let tokenizer = try XCTUnwrap(NFKMLXMetaspaceTokenizer(tokenizerJSON: json, endToken: nil, prependsEveryRun: true))
        let net = NFKMLXLanguage.makeNet(NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 2, headCount: 4, keyValueHeadCount: 2, headDimensions: 16, intermediateSize: 96,
            vocabularySize: 260, ropeTheta: 10_000, rmsEpsilon: 1e-5, tiesWordEmbeddings: false))
        return NFKMLXSeedXTranslator(net: net, tokenizer: tokenizer, identifier: NFKMLXSeedX.modelName)
    }

    func testSeedXRendersTheModelCardsPrompt() throws {
        try requireMLXRuntime()
        let translator = try tinySeedX()
        XCTAssertEqual(translator.prompt(text: "May the force be with you", sourceCode: "en", targetCode: "zh"),
                       "Translate the following English sentence into Chinese:\nMay the force be with you <zh>")
        let ids = translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        XCTAssertEqual(ids.first, 1, "the prompt opens with <s>")
        XCTAssertEqual(Array(ids.dropFirst()),
                       translator.tokenizer.encode(translator.prompt(text: "Hi", sourceCode: "en", targetCode: "de")).map(\.intValue))
        XCTAssertEqual(translator.targetTokens(translation: "Hallo").last, 2, "a target ends with </s>")
        // The release's normalizer gives every run between added tokens its own leading ▁, even one that
        // opens with a space.
        XCTAssertEqual(translator.tokenizer.encode("a</s>b").map(\.intValue), [3, 4 + 0x61, 2, 3, 4 + 0x62])
        XCTAssertEqual(translator.tokenizer.encode(" a").map(\.intValue), [3, 3, 4 + 0x61])
    }

    func testSeedXResolvesLanguageTagsToTheReleasesTwentyEight() throws {
        try requireMLXRuntime()
        let translator = try tinySeedX()
        XCTAssertEqual(NFKMLXSeedXTranslator.languages.count, 28)
        XCTAssertEqual(translator.code(for: "zh-Hant"), "zh")
        XCTAssertEqual(translator.code(for: "pt-BR"), "pt")
        XCTAssertEqual(translator.code(for: "NB"), "nb")
        XCTAssertEqual(translator.code(for: "no"), "no")
        XCTAssertNil(translator.code(for: "la"), "Latin is not among the release's languages")
        XCTAssertTrue(translator.supports(language: "en-GB"))
        XCTAssertThrowsError(try translator.translate("Hi", from: nil, to: "de", decoding: translator.defaultDecoding))
        XCTAssertThrowsError(try translator.translate("Hi", from: "en", to: "la", decoding: translator.defaultDecoding))
    }

    func testSeedXGeneratesGreedilyToTheEndToken() throws {
        try requireMLXRuntime()
        let translator = try tinySeedX()
        let ids = translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        let produced = try translator.generate(promptTokens: ids, maxTokens: 6)
        XCTAssertLessThanOrEqual(produced.count, 6)
        XCTAssertFalse(produced.contains(2), "the continuation stops before </s>")
        XCTAssertEqual(produced, try translator.generate(promptTokens: ids, maxTokens: 6), "greedy decoding repeats")
        XCTAssertEqual(translator.translation(of: [1, 4 + 0x61, 4 + 0x62, 2]), "ab",
                       "the translation's text leaves out the <s> the release opens a continuation with")
        XCTAssertEqual(NFKMLXTranslationBackend(translator: translator).streamedLayerCount, 0)
    }

    func testSeedXSearchesBeamsWhenAskedForMoreThanOne() throws {
        try requireMLXRuntime()
        let translator = try tinySeedX()
        var decoding = translator.defaultDecoding
        decoding.beams = 3
        decoding.maxTokens = 6
        let ids = translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        let produced = try translator.beamSearch(promptTokens: ids, decoding: decoding)
        XCTAssertLessThanOrEqual(produced.count, 6)
        XCTAssertFalse(produced.contains(2), "the search ends before </s>")
        XCTAssertEqual(produced, try translator.net.beamSearch(prompt: ids, decoding: decoding))
        XCTAssertEqual(try translator.translate("Hi", from: "en", to: "de", decoding: decoding), translator.translation(of: produced))
    }

    func testSeedXFineTuningAdaptsTheAttentionAndReloads() throws {
        try requireMLXRuntime()
        let translator = try tinySeedX()
        let net = translator.net
        let prompt = translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        let target = [Int(40), 41, 42, 2]
        let tokens = MLXArray((prompt + target).map { Int32($0) })
        let before = NFKMLXCausalLanguageObjective()(net, tokens, promptLength: prompt.count).item(Float.self)
        let losses = try NFKMLXSeedX.fineTune(net, examples: { _ in (prompt, target) }, rank: 2, steps: 10)
        XCTAssertEqual(losses.count, 10)
        XCTAssertLessThan(losses.last!, before)
        let adapted = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRALinear }.map(\.0)
        XCTAssertFalse(adapted.isEmpty)
        XCTAssertTrue(adapted.allSatisfy { $0.contains(".self_attn.") && ($0.hasSuffix(".q_proj") || $0.hasSuffix(".v_proj")) })
        try NFKMLXLoRA.merge(into: net)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("seedx-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try NFKMLXWeights.save(net, to: scratch)
        let reloaded = try NFKMLXLanguage.network(weightsURL: scratch, configuration: net.configuration)
        let input = tokens.reshaped([1, tokens.dim(0)])
        XCTAssertLessThan(abs(net(input) - reloaded(input)).max().item(Float.self), 1e-5)
    }

    func testSeedXBF16MatchesTheBFloat16Reference() throws {
        try checkSeedX(weightsKey: "IK_VAL_SEEDX_PPO", recordKey: "IK_PARITY_SEEDX_PPO", precision: .checkpoint,
                       name: "seed-x-ppo")
    }

    func testSeedXInstructBF16MatchesTheBFloat16Reference() throws {
        try checkSeedX(weightsKey: "IK_VAL_SEEDX_INSTRUCT", recordKey: "IK_PARITY_SEEDX_INSTRUCT", precision: .checkpoint,
                       name: "seed-x-instruct")
    }

    /// The release at float32 is 30 GB, which this machine holds on neither side: the reference reads each
    /// layer as its forward reaches it (`SEEDX_DTYPE=float32 SEEDX_LAYERWISE=1 run_reference.py seedx`), and
    /// the port streams the layers `.automatic` cannot hold.
    func testSeedXStreamedAtFloat32MatchesTheReference() throws {
        try checkSeedX(weightsKey: "IK_VAL_SEEDX_PPO", recordKey: "IK_PARITY_SEEDX_PPO_F32", precision: .float32,
                       name: "seed-x-ppo-f32")
    }

    private func checkSeedX(weightsKey: String, recordKey: String, precision: NFKMLXWeightPrecision, name: String) throws {
        try requireMLXRuntime()
        let (directory, record) = try release(weightsKey, recordKey)
        let translator = try NFKMLXSeedX.translator(directoryURL: directory, precision: precision)
        let stream = translator.net.layerStream
        for (index, sentence) in Self.sentences.enumerated() {
            XCTAssertEqual(translator.promptTokens(text: sentence, sourceCode: "en", targetCode: "de"),
                           ints(record["tokens_\(index)"]!), "the prompt ids of \(sentence)")
        }
        let ids = translator.promptTokens(text: Self.sentences[1], sourceCode: "en", targetCode: "de")
        XCTAssertEqual(ids, ints(record["tokens"]!))
        let input = MLXArray(ids.map { Int32($0) }).reshaped([1, ids.count])
        let logits = translator.net(input)[0]
        let logitCosine = cosine(logits, record["output"]!)
        // A float32 load reproduces the reference to float error; a .checkpoint load compares bfloat16
        // against a bfloat16 reference, where the two accumulation orders drift apart over the stack.
        XCTAssertGreaterThan(logitCosine, precision == .float32 ? 0.999 : 0.995)
        let argmax = logits.argMax(axis: -1).asArray(Int32.self)
        let agreeing = zip(argmax, record["output"]!.argMax(axis: -1).asArray(Int32.self)).filter { $0 == $1 }.count
        let states = translator.net.layerStates(input)
        var worst: (layer: Int, cosine: Float) = (-1, 1)
        for (index, state) in states.enumerated() {
            guard let reference = record["hidden_last.\(index)"] else { continue }
            let layerCosine = cosine(state[0, ids.count - 1], reference)
            if layerCosine < worst.cosine { worst = (index, layerCosine) }
        }
        XCTAssertGreaterThan(worst.cosine, precision == .float32 ? 0.999 : 0.99, "a layer diverges beyond precision drift")
        let produced = try translator.generate(promptTokens: ids, maxTokens: 64)
        XCTAssertEqual(produced, ints(record["continuation"]!).filter { $0 != translator.tokenizer.eosTokenId },
                       "greedy continuation")
        let text = translator.translation(of: produced)
        let referenceText = String(decoding: record["greedy_text"]!.asArray(Int32.self).map { UInt8($0) }, as: UTF8.self)
        XCTAssertEqual(text, referenceText.trimmingCharacters(in: .whitespacesAndNewlines), "the translation's text")
        let targetIds = ints(record["target_ids"]!)
        let tokens = MLXArray((ids + targetIds).map { Int32($0) })
        let loss = NFKMLXCausalLanguageObjective()(translator.net, tokens, promptLength: ids.count).item(Float.self)
        XCTAssertEqual(loss, record["loss"]!.asArray(Float.self)[0], accuracy: precision == .float32 ? 1e-2 : 0.1,
                       "fine-tuning loss")
        try translator.net.verifyStream()
        print("\(name): \(text) | logit cosine \(logitCosine); argmax \(agreeing)/\(argmax.count); "
              + "worst layer \(worst.cosine) at \(worst.layer); loss mine \(loss) reference \(record["loss"]!.asArray(Float.self)[0])")
        if let stream {
            let (bytes, seconds) = stream.readStatistics
            print("\(name): \(stream.layers.count) of \(translator.net.configuration.layerCount) layers streamed, "
                  + String(format: "%.1f GB read at %.2f GB/s", Double(bytes) / 1e9, Double(bytes) / 1e9 / max(seconds, 1e-9))
                  + Self.memoryReading)
        }
    }

    // MARK: Decoder-only beam search

    /// Seed-X's beam search, four wide as the model card's example, against transformers' `generate`
    /// (`run_reference.py seedx_beam`, bfloat16 on both sides). A bfloat16 score is measured from the
    /// float32 reference's teacher-forced score of the same hypothesis (`seedx_beam_scores`), and holds
    /// where it sits no further from it than the reference's own bfloat16 scores do.
    func testSeedXBeamSearchMatchesTheReference() throws {
        try requireMLXRuntime()
        let (directory, record) = try release("IK_VAL_SEEDX_PPO", "IK_PARITY_SEEDX_PPO_BEAM")
        let (_, float32) = try release("IK_VAL_SEEDX_PPO", "IK_PARITY_SEEDX_PPO_BEAM_F32")
        let translator = try NFKMLXSeedX.translator(directoryURL: directory, precision: .checkpoint)
        let scores = try checkBeamSearch(record: record, name: "seed-x-ppo", decoding: translator.defaultDecoding,
                                         prompt: { translator.promptTokens(text: $0, sourceCode: "en", targetCode: "de") },
                                         search: { try translator.net.beamHypothesis(prompt: $0, decoding: $1) },
                                         text: { translator.translation(of: $0) })
        let truth = float32["output"]!.asArray(Float.self)
        let reference = record["output"]!.asArray(Float.self) + [record["beam_cut_score"]!.item(Float.self)]
        let floor = zip(reference, truth).map { abs($0 - $1) }.max()!
        for (index, (mine, value)) in zip(scores, truth).enumerated() {
            XCTAssertLessThanOrEqual(abs(mine - value), floor,
                                     "score \(index): mine \(mine), float32 \(value), the reference's bfloat16 floor \(floor)")
        }
        print("seed-x-ppo beam scores from float32: mine \(zip(scores, truth).map { abs($0 - $1) }.max()!), "
              + "the reference's bfloat16 floor \(floor)")
    }

    /// TranslateGemma 4B's beam search against transformers' `generate` at float32
    /// (`run_reference.py translategemma_beam`): its generation config ends on `<eos>` and `<end_of_turn>`.
    func testTranslateGemmaBeamSearchMatchesTheReference() throws {
        try requireMLXRuntime()
        let (directory, record) = try release("IK_VAL_TRANSLATEGEMMA", "IK_PARITY_TRANSLATEGEMMA_BEAM")
        let translator = try NFKMLXTranslateGemma.translator(directoryURL: directory, precision: .float32)
        let scores = try checkBeamSearch(record: record, name: "translategemma", decoding: translator.defaultDecoding,
                                         prompt: { translator.promptTokens(text: $0, sourceCode: "en", targetCode: "de") },
                                         search: { try translator.model.beamHypothesis(tokens: $0, decoding: $1) },
                                         text: { translator.model.decode($0).trimmingCharacters(in: .whitespacesAndNewlines) })
        let reference = record["output"]!.asArray(Float.self) + [record["beam_cut_score"]!.item(Float.self)]
        for (index, (mine, value)) in zip(scores, reference).enumerated() {
            XCTAssertEqual(mine, value, accuracy: 1e-3, "score \(index)")
        }
    }

    /// Holds a decoder-only beam search to the record `_decoder_beam_record` writes: for every probe sentence
    /// the prompt ids, the best hypothesis's tokens (the reference's continuation without its end token), and
    /// its text; and the same search cut at six tokens, where the limit ends every top hypothesis. Returns the
    /// best hypotheses' scores, the probe sentences' and then the cut's.
    private func checkBeamSearch(record: [String: MLXArray], name: String, decoding base: NFKMLXSeq2SeqDecoding,
                                 prompt: (String) -> [Int],
                                 search: ([Int], NFKMLXSeq2SeqDecoding) throws -> NFKMLXSeq2SeqDecoder.Hypothesis?,
                                 text: ([Int]) -> String) throws -> [Float] {
        var decoding = base
        decoding.beams = Int(record["beams"]!.item(Int32.self))
        decoding.maxTokens = Int(record["max_new_tokens"]!.item(Int32.self))
        let endTokens = decoding.endTokens
        func generated(_ continuation: MLXArray) -> [Int] {
            let ids = ints(continuation)
            return ids.last.map(endTokens.contains) == true ? Array(ids.dropLast()) : ids
        }
        let scores = record["output"]!.asArray(Float.self)
        var found = [Float]()
        for (index, sentence) in Self.sentences.enumerated() {
            let ids = prompt(sentence)
            XCTAssertEqual(ids, ints(record["tokens_\(index)"]!), "the prompt ids of \(sentence)")
            let best = try XCTUnwrap(try search(ids, decoding))
            XCTAssertEqual(best.tokens, generated(record["beam_\(index)"]!), "the best hypothesis for \(sentence)")
            found.append(best.score)
            let referenceText = String(decoding: record["beam_text_\(index)"]!.asArray(Int32.self).map { UInt8($0) }, as: UTF8.self)
            let translation = text(best.tokens)
            XCTAssertEqual(translation, referenceText.trimmingCharacters(in: .whitespacesAndNewlines))
            print("\(name) beam \(index): \(translation) | score mine \(best.score) reference \(scores[index])")
        }
        var cut = decoding
        cut.maxTokens = 6
        let best = try XCTUnwrap(try search(prompt(Self.sentences[1]), cut))
        XCTAssertEqual(best.tokens, generated(record["beam_cut"]!), "the best hypothesis at the length limit")
        print("\(name) beam at 6 tokens: \(text(best.tokens)) | score mine \(best.score) reference \(record["beam_cut_score"]!.item(Float.self))")
        return found + [best.score]
    }

    // MARK: HY-MT

    /// The two template forms the HY-MT releases come in: the 1.8B releases' `<｜hy_…｜>` markers under
    /// the three-Split pre-tokenization, and the 7B releases' `<|…|>` markers under Qwen2's.
    private enum TinyHYMTForm { case small, large, mixture }

    /// A tiny HY-MT translator: a random two-layer Hunyuan-geometry decoder and a byte-level tokenizer with
    /// no merges, written as a release directory so the reader, the markers, and the end tokens are read
    /// as a release's are. Ids 0-255 are the bytes; the markers follow from 256.
    private func tinyHYMT(_ form: TinyHYMTForm, release: NFKMLXHYMTRelease = .hyMT15) throws -> NFKMLXHYMTTranslator {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("hymt-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var vocabulary = [String: Int]()
        var shifted = 0
        for byte in 0 ..< 256 {
            let printable = (33 ... 126).contains(byte) || (161 ... 172).contains(byte) || (174 ... 255).contains(byte)
            let scalar = try XCTUnwrap(Unicode.Scalar(UInt32(printable ? byte : 256 + shifted)))
            if !printable { shifted += 1 }
            vocabulary[String(Character(scalar))] = byte
        }
        let byteLevel: [String: Any] = ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false]
        let markers: [String], ends: Any, splits: [[String: Any]]
        var plainMarkers = [String]()
        switch form {
        case .mixture:
            markers = ["<｜hy_begin▁of▁sentence｜>", "<eos:6124c78e>", "<｜hy_User｜>", "<｜hy_Assistant｜>",
                       "<｜hy_place▁holder▁no▁8｜>"]
            plainMarkers = ["<｜reasoning_mode｜>", "<think>", "</think>"]
            ends = 257
            splits = NFKMLXLanguage.hunyuanPretokenizationPatterns.map {
                ["type": "Split", "pattern": ["Regex": $0 ?? ""], "behavior": "Isolated", "invert": false]
            }
        case .small:
            markers = ["<｜hy_begin▁of▁sentence｜>", "<｜hy_place▁holder▁no▁2｜>", "<｜hy_User｜>", "<｜hy_Assistant｜>",
                       "<｜hy_place▁holder▁no▁8｜>"]
            ends = 257
            splits = NFKMLXLanguage.hunyuanPretokenizationPatterns.map {
                ["type": "Split", "pattern": ["Regex": $0 ?? ""], "behavior": "Isolated", "invert": false]
            }
        case .large:
            markers = ["<|startoftext|>", "<|eos|>", "<|extra_0|>", "<|extra_5|>"]
            ends = [257, 259]
            let qwen2 = try XCTUnwrap(NFKMLXLanguage.pretokenizationPatterns.first { $0.value == "qwen2" }?.key)
            splits = [["type": "Split", "pattern": ["Regex": qwen2], "behavior": "Isolated", "invert": false]]
        }
        let tokenizer: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocabulary, "merges": [] as [Any], "ignore_merges": form == .large],
            "pre_tokenizer": ["type": "Sequence", "pretokenizers": splits + [byteLevel]],
            "decoder": ["type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true],
            "added_tokens": (markers + plainMarkers).enumerated().map {
                ["id": 256 + $0.offset, "content": $0.element, "special": $0.offset < markers.count]
            },
        ]
        func write(_ object: Any, _ name: String) throws {
            try JSONSerialization.data(withJSONObject: object).write(to: directory.appendingPathComponent(name))
        }
        try write(tokenizer, "tokenizer.json")
        try write(["eos_token": markers[1]], "tokenizer_config.json")
        try write(["eos_token_id": ends], "generation_config.json")
        var configuration = NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 2, headCount: 4, keyValueHeadCount: 2, headDimensions: 16, intermediateSize: 96,
            vocabularySize: 264, ropeTheta: 10_000, rmsEpsilon: 1e-5, tiesWordEmbeddings: true, normalizesQueryAndKey: false)
        configuration.normalizesRotatedQueryAndKey = true
        return try NFKMLXHYMTTranslator(net: NFKMLXLanguage.makeNet(configuration),
                                        tokenizer: try NFKMLXLanguage.readTokenizer(inDirectory: directory),
                                        release: release, directory: directory)
    }

    func testHYMTRendersEachCardsPromptInItsTemplate() throws {
        try requireMLXRuntime()
        let small = try tinyHYMT(.small)
        XCTAssertEqual(small.prompt(text: "Hi", sourceCode: "en", targetCode: "de"),
                       "Translate the following segment into German, without additional explanation.\nHi")
        XCTAssertEqual(small.prompt(text: "你好", sourceCode: "zh", targetCode: "en"),
                       "将以下文本翻译为英语，注意只需要输出翻译后的结果，不要额外解释：\n你好")
        XCTAssertEqual(small.prompt(text: "Hi", sourceCode: nil, targetCode: "zh-Hant"),
                       "将以下文本翻译为繁体中文，注意只需要输出翻译后的结果，不要额外解释：\nHi")
        let second = try tinyHYMT(.small, release: .hyMT2)
        XCTAssertEqual(second.identifier, "hy-mt2")
        XCTAssertEqual(second.prompt(text: "Hi", sourceCode: "en", targetCode: "de"),
                       "Translate the following text into German. Note that you should only output the translated "
                       + "result without any additional explanation:\n\nHi")
        XCTAssertEqual(second.prompt(text: "Hi", sourceCode: "en", targetCode: "zh"),
                       "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nHi")

        let ids = small.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        XCTAssertEqual(Array(ids.prefix(2)), [256, 258], "<｜hy_begin▁of▁sentence｜><｜hy_User｜>")
        XCTAssertEqual(ids.last, 259, "the user turn ends by opening the assistant turn")
        XCTAssertEqual(Array(ids.dropFirst(2).dropLast()),
                       small.tokenizer.encode(small.prompt(text: "Hi", sourceCode: "en", targetCode: "de")).map(\.intValue))
        small.opensAssistantTurn = false
        XCTAssertEqual(small.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de").last, 260,
                       "<｜hy_place▁holder▁no▁8｜>")
        XCTAssertEqual(small.targetTokens(translation: "Hallo").last, 257, "a target ends with <｜hy_place▁holder▁no▁2｜>")

        let large = try tinyHYMT(.large)
        let largeIds = large.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        XCTAssertEqual(largeIds.first, 256, "<|startoftext|>")
        XCTAssertEqual(largeIds.last, 258, "<|extra_0|>")
        large.opensAssistantTurn = false
        XCTAssertEqual(large.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de"), largeIds,
                       "the 7B template ends the user turn one way")
        XCTAssertEqual(large.targetTokens(translation: "Hallo").last, 257, "a target ends with <|eos|>")
    }

    func testHyMT2MixtureOpensItsTemplateWithoutReasoning() throws {
        try requireMLXRuntime()
        let translator = try tinyHYMT(.mixture, release: .hyMT2)
        let reasoning = translator.tokenizer.encode("reasoning_effort:no_think").map(\.intValue)
        let ids = translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        XCTAssertEqual(Array(ids.prefix(2 + reasoning.count + 1)), [256, 261] + reasoning + [258],
                       "<｜hy_begin▁of▁sentence｜><｜reasoning_mode｜>reasoning_effort:no_think<｜hy_User｜>")
        XCTAssertEqual(Array(ids.suffix(3)), [259, 262, 263], "<｜hy_Assistant｜><think></think>")
        XCTAssertEqual(translator.defaultDecoding.endToken, 257, "<eos:6124c78e>")
        translator.opensAssistantTurn = false
        XCTAssertEqual(translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de"), Array(ids.dropLast(3)),
                       "the template without a generation prompt ends with the instruction")
        XCTAssertEqual(NFKMLXHYMTVariant.hyMT2_30B_A3B.registryName, "hy-mt2-30b-a3b")
        XCTAssertEqual(NFKMLXHYMTVariant.hyMT2_30B_A3B.release, .hyMT2)
    }

    func testHunyuanMTRendersItsCardsPromptAndChimeraFusesCandidates() throws {
        try requireMLXRuntime()
        let translator = try tinyHYMT(.large, release: .hunyuanMT)
        XCTAssertEqual(translator.identifier, "hunyuan-mt")
        XCTAssertEqual(translator.prompt(text: "Hi", sourceCode: "en", targetCode: "de"),
                       "Translate the following segment into German, without additional explanation.\nHi")
        XCTAssertEqual(translator.prompt(text: "你好", sourceCode: "zh", targetCode: "en"),
                       "把下面的文本翻译成英语，不要额外解释。\n你好")
        XCTAssertFalse(translator.refinesCandidates)

        let chimera = try tinyHYMT(.large, release: .hunyuanMTChimera)
        XCTAssertTrue(chimera.refinesCandidates)
        XCTAssertEqual(chimera.refinementPrompt(text: "Hi", candidates: ["Hallo", "Servus"], sourceCode: "en", targetCode: "de"),
                       "Analyze the following multiple German translations of the English segment surrounded in triple "
                       + "backticks and generate a single refined German translation. Only output the refined translation, "
                       + "do not explain.\nThe English segment:\n```Hi```\nThe multiple German translations:\n"
                       + "1. ```Hallo```\n2. ```Servus```")
        let ids = chimera.refinementTokens(text: "Hi", candidates: ["Hallo"], sourceCode: "en", targetCode: "de")
        XCTAssertEqual(ids.first, 256, "<|startoftext|>")
        XCTAssertEqual(ids.last, 258, "<|extra_0|>")
        var decoding = chimera.defaultDecoding
        decoding.maxTokens = 2
        XCTAssertThrowsError(try chimera.translate("Hi", from: "en", to: "de", decoding: decoding),
                             "Chimera fuses candidates and translates nothing on its own")
        XCTAssertThrowsError(try chimera.refine("Hi", candidates: [], from: "en", to: "de", decoding: decoding))
        XCTAssertNoThrow(try chimera.refine("Hi", candidates: ["Hallo"], from: "en", to: "de", decoding: decoding))

        let key = NFKMLXTranslationParameterKey.candidateTranslations
        let refining = NFKMLXTranslationBackend(translator: chimera)
        XCTAssertTrue(refining.supportedParameterKeys.contains(key))
        let request = NFKInferenceRequest(inputs: [NFKInputPrompt: "Hi"], parameters: [
            NFKParameterSourceLanguage: "en", NFKParameterTargetLanguage: "de", NFKParameterMaxTokens: 2, key: ["Hallo"]])
        XCTAssertNotNil(try refining.runInference(for: request).outputs[NFKOutputText] as? String)
        let plain = NFKMLXTranslationBackend(translator: translator)
        XCTAssertFalse(plain.supportedParameterKeys.contains(key))
        XCTAssertThrowsError(try plain.runInference(for: request), "a translator refuses candidates")
    }

    func testHYMTResolvesLanguageTagsToTheReleasesThirtyEight() throws {
        try requireMLXRuntime()
        let translator = try tinyHYMT(.small)
        XCTAssertEqual(NFKMLXHYMTTranslator.languages.count, 38)
        XCTAssertEqual(translator.code(for: "zh"), "zh")
        XCTAssertEqual(translator.code(for: "zh-Hans-CN"), "zh")
        XCTAssertEqual(translator.code(for: "zh-TW"), "zh-Hant")
        XCTAssertEqual(translator.code(for: "zh_Hant"), "zh-Hant")
        XCTAssertEqual(translator.code(for: "yue-HK"), "yue")
        XCTAssertEqual(translator.code(for: "fil"), "tl")
        XCTAssertEqual(translator.code(for: "pt-BR"), "pt")
        XCTAssertNil(translator.code(for: "la"), "Latin is not among the releases' languages")
        var decoding = translator.defaultDecoding
        decoding.maxTokens = 2
        XCTAssertThrowsError(try translator.translate("Hi", from: "en", to: "la", decoding: decoding))
        XCTAssertNoThrow(try translator.translate("Hi", from: nil, to: "de", decoding: decoding),
                         "the prompt names the target alone")
    }

    func testHYMTGeneratesGreedilyToItsEndTokens() throws {
        try requireMLXRuntime()
        let small = try tinyHYMT(.small)
        XCTAssertEqual(small.defaultDecoding.endToken, 257)
        XCTAssertEqual(small.defaultDecoding.additionalEndTokens, [])
        let translator = try tinyHYMT(.large)
        XCTAssertEqual(translator.defaultDecoding.endToken, 257)
        XCTAssertEqual(translator.defaultDecoding.additionalEndTokens, [259], "the generation config's second end token")
        let ids = translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        let produced = try translator.generate(promptTokens: ids, maxTokens: 6)
        XCTAssertLessThanOrEqual(produced.count, 6)
        XCTAssertFalse(produced.contains(257) || produced.contains(259), "the continuation stops before an end token")
        XCTAssertEqual(produced, try translator.generate(promptTokens: ids, maxTokens: 6), "greedy decoding repeats")
        XCTAssertEqual(translator.translation(of: [256, 72, 105, 258, 257]), "Hi", "the text leaves out every marker")
        XCTAssertEqual(NFKMLXTranslationBackend(translator: translator).streamedLayerCount, 0)
    }

    func testHYMTSearchesBeamsWhenAskedForMoreThanOne() throws {
        try requireMLXRuntime()
        let translator = try tinyHYMT(.large)
        var decoding = translator.defaultDecoding
        decoding.beams = 3
        decoding.maxTokens = 6
        let ids = translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        let produced = try translator.beamSearch(promptTokens: ids, decoding: decoding)
        XCTAssertLessThanOrEqual(produced.count, 6)
        XCTAssertFalse(produced.contains(257) || produced.contains(259), "the search ends before an end token")
        XCTAssertEqual(produced, try translator.net.beamSearch(prompt: ids, decoding: decoding))
        XCTAssertEqual(try translator.translate("Hi", from: "en", to: "de", decoding: decoding), translator.translation(of: produced))
    }

    func testHYMTFineTuningAdaptsTheAttentionAndReloads() throws {
        try requireMLXRuntime()
        let translator = try tinyHYMT(.small)
        let net = translator.net
        let prompt = translator.promptTokens(text: "Hi", sourceCode: "en", targetCode: "de")
        let target = translator.targetTokens(translation: "Hallo")
        let tokens = MLXArray((prompt + target).map { Int32($0) })
        let before = NFKMLXCausalLanguageObjective()(net, tokens, promptLength: prompt.count).item(Float.self)
        let losses = try NFKMLXHYMT.fineTune(net, examples: { _ in (prompt, target) }, rank: 2, steps: 10)
        XCTAssertEqual(losses.count, 10)
        XCTAssertLessThan(losses.last!, before)
        let adapted = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRALinear }.map(\.0)
        XCTAssertFalse(adapted.isEmpty)
        XCTAssertTrue(adapted.allSatisfy { $0.contains(".self_attn.") && ($0.hasSuffix(".q_proj") || $0.hasSuffix(".v_proj")) })
        try NFKMLXLoRA.merge(into: net)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent("hymt-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: scratch) }
        try NFKMLXWeights.save(net, to: scratch)
        let reloaded = try NFKMLXLanguage.network(weightsURL: scratch, configuration: net.configuration)
        let input = tokens.reshaped([1, tokens.dim(0)])
        XCTAssertLessThan(abs(net(input) - reloaded(input)).max().item(Float.self), 1e-5)
    }

    func testHYMT15BF16MatchesTheBFloat16Reference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT15_1_8B", recordKey: "IK_PARITY_HYMT15_1_8B", release: .hyMT15,
                      precision: .checkpoint, name: "hy-mt1.5-1.8b")
    }

    func testHYMT15AtFloat32MatchesTheReference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT15_1_8B", recordKey: "IK_PARITY_HYMT15_1_8B_F32", release: .hyMT15,
                      precision: .float32, name: "hy-mt1.5-1.8b-f32")
    }

    /// Chinese to English takes the Chinese instruction (`TRANSLATION_SOURCE_LANG=zh TRANSLATION_TARGET_LANG=en
    /// run_reference.py hymt`), and the 1.8B tokenizer's CJK Split cuts the source.
    func testHYMT15ChineseToEnglishMatchesTheReference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT15_1_8B", recordKey: "IK_PARITY_HYMT15_1_8B_ZH", release: .hyMT15,
                      precision: .float32, source: "zh", target: "en", name: "hy-mt1.5-1.8b-zh-en")
    }

    /// The 1.8B template's user turn closed without opening the assistant turn, as the HY-MT1.5 model card's
    /// example renders it (`HYMT_ASSISTANT=0 run_reference.py hymt`).
    func testHYMT15ClosedUserTurnMatchesTheReference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT15_1_8B", recordKey: "IK_PARITY_HYMT15_1_8B_CLOSED", release: .hyMT15,
                      precision: .float32, opensAssistantTurn: false, name: "hy-mt1.5-1.8b-closed")
    }

    func testHYMT2BF16MatchesTheBFloat16Reference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT2_1_8B", recordKey: "IK_PARITY_HYMT2_1_8B", release: .hyMT2,
                      precision: .checkpoint, name: "hy-mt2-1.8b")
    }

    func testATinyHyMT2MixtureMatchesTransformers() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT_MOE_TINY", recordKey: "IK_PARITY_HYMT_MOE_TINY", release: .hyMT2,
                      precision: .float32, name: "hy-mt2-moe-tiny")
    }

    func testATinyHyMT2MixturePagesItsExpertsAsTransformersRunsThem() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT_MOE_TINY", recordKey: "IK_PARITY_HYMT_MOE_TINY", release: .hyMT2,
                      precision: .float32, residency: .paged, name: "hy-mt2-moe-tiny-paged")
    }

    func testHyMT2MixtureBF16MatchesTheBFloat16Reference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT2_30B_A3B", recordKey: "IK_PARITY_HYMT2_30B_A3B", release: .hyMT2,
                      precision: .checkpoint, residency: .paged, name: "hy-mt2-30b-a3b")
    }

    func testHyMT2MixtureAtFloat32MatchesTheReference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT2_30B_A3B", recordKey: "IK_PARITY_HYMT2_30B_A3B_F32", release: .hyMT2,
                      precision: .float32, residency: .paged, name: "hy-mt2-30b-a3b-f32")
    }

    func testHunyuanMTBF16MatchesTheBFloat16Reference() throws {
        try NFKMLXSupportLevels.skipIfRetired("hunyuan-mt-7b")
        try checkHYMT(weightsKey: "IK_VAL_HUNYUAN_MT_7B", recordKey: "IK_PARITY_HUNYUAN_MT_7B", release: .hunyuanMT,
                      precision: .checkpoint, name: "hunyuan-mt-7b")
    }

    func testHunyuanMTChineseToEnglishMatchesTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("hunyuan-mt-7b")
        try checkHYMT(weightsKey: "IK_VAL_HUNYUAN_MT_7B", recordKey: "IK_PARITY_HUNYUAN_MT_7B_ZH", release: .hunyuanMT,
                      precision: .checkpoint, source: "zh", target: "en", name: "hunyuan-mt-7b-zh-en")
    }

    func testHunyuanMTStreamedAtFloat32MatchesTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("hunyuan-mt-7b")
        try checkHYMT(weightsKey: "IK_VAL_HUNYUAN_MT_7B", recordKey: "IK_PARITY_HUNYUAN_MT_7B_F32", release: .hunyuanMT,
                      precision: .float32, name: "hunyuan-mt-7b-f32")
    }

    func testHunyuanMTChimeraBF16MatchesTheBFloat16Reference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HUNYUAN_MT_CHIMERA_7B", recordKey: "IK_PARITY_HUNYUAN_MT_CHIMERA_7B",
                      release: .hunyuanMTChimera, precision: .checkpoint, name: "hunyuan-mt-chimera-7b")
    }

    func testHYMT15SevenBBF16MatchesTheBFloat16Reference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT15_7B", recordKey: "IK_PARITY_HYMT15_7B", release: .hyMT15,
                      precision: .checkpoint, name: "hy-mt1.5-7b")
    }

    func testHYMT2SevenBBF16MatchesTheBFloat16Reference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT2_7B", recordKey: "IK_PARITY_HYMT2_7B", release: .hyMT2,
                      precision: .checkpoint, name: "hy-mt2-7b")
    }

    /// The 7B at float32 is 32 GB, which this machine holds on neither side: the reference reads each layer
    /// as its forward reaches it (`HYMT_DTYPE=float32 HYMT_LAYERWISE=1 run_reference.py hymt`), and the port
    /// streams the layers `.automatic` cannot hold.
    func testHYMT15SevenBStreamedAtFloat32MatchesTheReference() throws {
        try checkHYMT(weightsKey: "IK_VAL_HYMT15_7B", recordKey: "IK_PARITY_HYMT15_7B_F32", release: .hyMT15,
                      precision: .float32, name: "hy-mt1.5-7b-f32")
    }

    /// Hy-MT2 1.8B's beam search against transformers' `generate` at float32 (`HYMT_RELEASE=2 HYMT_DTYPE=float32
    /// run_reference.py hymt_beam`), the release's repetition penalty off.
    func testHYMT2BeamSearchMatchesTheReference() throws {
        try requireMLXRuntime()
        let (directory, record) = try release("IK_VAL_HYMT2_1_8B", "IK_PARITY_HYMT2_1_8B_BEAM")
        let translator = try NFKMLXHYMT.translator(directoryURL: directory, release: .hyMT2, precision: .float32)
        let scores = try checkBeamSearch(record: record, name: "hy-mt2-1.8b", decoding: translator.defaultDecoding,
                                         prompt: { translator.promptTokens(text: $0, sourceCode: "en", targetCode: "de") },
                                         search: { try translator.net.beamHypothesis(prompt: $0, decoding: $1) },
                                         text: { translator.translation(of: $0) })
        let reference = record["output"]!.asArray(Float.self) + [record["beam_cut_score"]!.item(Float.self)]
        for (index, (mine, value)) in zip(scores, reference).enumerated() {
            XCTAssertEqual(mine, value, accuracy: 1e-3, "score \(index)")
        }
        print("hy-mt2-1.8b beam scores: worst distance \(zip(scores, reference).map { abs($0 - $1) }.max()!)")
    }

    /// Both HY-MT tokenizers against the `tokenizers` library (`run_reference.py hymt_tokenizer`), on text
    /// that separates the 1.8B release's three Splits.
    func testHYMTTokenizersEncodeAsTokenizersDoes() throws {
        try requireMLXRuntime()
        var checked = [String]()
        for (weightsKey, recordKey, scheme) in [("IK_VAL_HYMT15_1_8B", "IK_PARITY_HYMT_TOKENIZER_1_8B", "hunyuan"),
                                                ("IK_VAL_HYMT15_7B", "IK_PARITY_HYMT_TOKENIZER_7B", "qwen2")] {
            guard let (directory, record) = try? release(weightsKey, recordKey) else { continue }
            let tokenizerJSON = try XCTUnwrap(JSONSerialization.jsonObject(
                with: Data(contentsOf: directory.appendingPathComponent("tokenizer.json"))) as? [String: Any])
            XCTAssertEqual(try NFKMLXLanguage.tokenizerScheme(tokenizerJSON: tokenizerJSON, tokenizerConfiguration: nil),
                           .byteLevel(pretokenization: scheme, composes: false, ignoresMerges: scheme == "qwen2"))
            let tokenizer = try NFKMLXLanguage.readTokenizer(inDirectory: directory)
            var index = 0
            while let ids = record["ids_\(index)"], let utf8 = record["text_\(index)"] {
                let text = String(decoding: utf8.asArray(Int32.self).map { UInt8($0) }, as: UTF8.self)
                XCTAssertEqual(tokenizer.encode(text).map(\.intValue), ints(ids), "\(weightsKey): \(text.debugDescription)")
                index += 1
            }
            XCTAssertGreaterThan(index, 0)
            checked.append("\(scheme) \(index) cases")
        }
        try XCTSkipIf(checked.isEmpty, "set IK_VAL_HYMT15_1_8B with IK_PARITY_HYMT_TOKENIZER_1_8B, or the 7B pair")
        print("VALIDATION structure hy-mt-tokenizers: \(checked.joined(separator: ", ")) encode as tokenizers does")
    }

    private func checkHYMT(weightsKey: String, recordKey: String, release generation: NFKMLXHYMTRelease,
                           precision: NFKMLXWeightPrecision, residency: NFKMLXResidency = .automatic,
                           source: String = "en", target: String = "de",
                           opensAssistantTurn: Bool = true, name: String) throws {
        try requireMLXRuntime()
        let (directory, record) = try release(weightsKey, recordKey)
        let translator = try NFKMLXHYMT.translator(directoryURL: directory, release: generation, precision: precision,
                                                   residency: residency)
        translator.opensAssistantTurn = opensAssistantTurn
        let stream = translator.net.layerStream
        let sentences = Self.probes[source] ?? Self.sentences
        func promptTokens(_ sentence: String) -> [Int] {
            guard translator.refinesCandidates else {
                return translator.promptTokens(text: sentence, sourceCode: source, targetCode: target)
            }
            return translator.refinementTokens(text: sentence, candidates: Self.chimeraCandidates, sourceCode: source,
                                               targetCode: target)
        }
        for (index, sentence) in sentences.enumerated() {
            XCTAssertEqual(promptTokens(sentence), ints(record["tokens_\(index)"]!), "the prompt ids of \(sentence)")
        }
        let ids = promptTokens(sentences[1])
        XCTAssertEqual(ids, ints(record["tokens"]!))
        let endTokens = Set(ints(record["end_tokens"]!))
        XCTAssertEqual(Set([translator.defaultDecoding.endToken] + translator.defaultDecoding.additionalEndTokens), endTokens)
        let input = MLXArray(ids.map { Int32($0) }).reshaped([1, ids.count])
        let logits = translator.net(input)[0]
        let logitCosine = wideCosine(logits, record["output"]!)
        // A float32 load reproduces the reference to float error; a .checkpoint load compares bfloat16
        // against a bfloat16 reference, where the two accumulation orders drift apart over the stack.
        XCTAssertGreaterThan(logitCosine, precision == .float32 ? 0.999 : 0.995)
        let argmax = logits.argMax(axis: -1).asArray(Int32.self)
        let agreeing = zip(argmax, record["output"]!.argMax(axis: -1).asArray(Int32.self)).filter { $0 == $1 }.count
        let states = translator.net.layerStates(input)
        var worst: (layer: Int, cosine: Float) = (-1, 1)
        for (index, state) in states.enumerated() {
            guard let reference = record["hidden_last.\(index)"] else { continue }
            let layerCosine = cosine(state[0, ids.count - 1], reference)
            if layerCosine < worst.cosine { worst = (index, layerCosine) }
        }
        XCTAssertGreaterThan(worst.cosine, precision == .float32 ? 0.999 : 0.99, "a layer diverges beyond precision drift")
        let produced = try translator.generate(promptTokens: ids, maxTokens: 64)
        XCTAssertEqual(produced, ints(record["continuation"]!).filter { !endTokens.contains($0) }, "greedy continuation")
        let text = translator.translation(of: produced)
        let referenceText = String(decoding: record["greedy_text"]!.asArray(Int32.self).map { UInt8($0) }, as: UTF8.self)
        XCTAssertEqual(text, referenceText.trimmingCharacters(in: .whitespacesAndNewlines), "the translation's text")
        let targetIds = ints(record["target_ids"]!)
        let tokens = MLXArray((ids + targetIds).map { Int32($0) })
        let loss = NFKMLXCausalLanguageObjective()(translator.net, tokens, promptLength: ids.count).item(Float.self)
        XCTAssertEqual(loss, record["loss"]!.asArray(Float.self)[0], accuracy: precision == .float32 ? 1e-2 : 0.1,
                       "fine-tuning loss")
        try translator.net.verifyStream()
        print("\(name): \(text) | logit cosine \(logitCosine); argmax \(agreeing)/\(argmax.count); "
              + "worst layer \(worst.cosine) at \(worst.layer); loss mine \(loss) reference \(record["loss"]!.asArray(Float.self)[0])")
        if let stream {
            let (bytes, seconds) = stream.readStatistics
            print("\(name): \(stream.layers.count) of \(translator.net.configuration.layerCount) layers streamed, "
                  + String(format: "%.1f GB read at %.2f GB/s", Double(bytes) / 1e9, Double(bytes) / 1e9 / max(seconds, 1e-9))
                  + Self.memoryReading)
        }
        if let store = translator.net.expertStore {
            print("\(name): experts paged, \(store.materializeCount) materialized, \(store.cacheHitCount) cache hits, "
                  + String(format: "%.1f GB mapped, %.1f GB held", Double(store.mappedBytes) / 1e9, Double(store.heldBytes) / 1e9)
                  + Self.memoryReading)
        }
    }

    // MARK: Language probes

    /// One probe set per source language, the table `run_reference.py` records (`TRANSLATION_PROBES`);
    /// index 1 is the sentence the seams, the generations, and the loss use.
    /// The candidates the Hunyuan-MT-Chimera record fuses, as the oracle's `HYMT_CHIMERA_CANDIDATES` lists
    /// them: the greedy German of HY-MT1.5 1.8B, Hy-MT2 1.8B, and HY-MT1.5 7B for probe sentence 1.
    private static let chimeraCandidates = [
        "Der schnelle braune Fuchs springt über den trägen Hund.",
        "Der schnelle braune Fuchs springt über den faulen Hund.",
        "Die schnelle braune Füchsin springt über den faulen Hund.",
    ]

    private static let probes: [String: [String]] = {
        var table: [String: [String]] = [
            "en": sentences,
            "ja": [
                "\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}\u{3001}\u{4e16}\u{754c}\u{ff01}\u{304a}\u{5143}\u{6c17}\u{3067}\u{3059}\u{304b}\u{ff1f}",  // こんにちは、世界！お元気ですか？
                "\u{7d20}\u{65e9}\u{3044}\u{8336}\u{8272}\u{306e}\u{72d0}\u{304c}\u{6020}\u{3051}\u{8005}\u{306e}\u{72ac}\u{3092}\u{98db}\u{3073}\u{8d8a}\u{3048}\u{308b}\u{3002}",  // 素早い茶色の狐が怠け者の犬を飛び越える。
                "\u{ff21}\u{ff22}\u{ff23}\u{ff11}\u{ff12}\u{ff13}\u{3000}\u{5168}\u{89d2}\u{3068}\u{534a}\u{89d2}\u{ff76}\u{ff9e}\u{ff77}\u{ff9e}",  // ＡＢＣ１２３<ideographic space>全角と半角ｶﾞｷﾞ
                "\u{6771}\u{4eac}\u{ff08}\u{3068}\u{3046}\u{304d}\u{3087}\u{3046}\u{ff09}\u{306f}\u{65e5}\u{672c}\u{306e}\u{9996}\u{90fd}\u{3067}\u{3059}\u{3002}\u{3231}\u{30c6}\u{30b9}\u{30c8}",  // 東京（とうきょう）は日本の首都です。㈱テスト
                "\u{4eca}\u{65e5}\u{306f}\u{6674}\u{308c}\u{3067}\u{3059}\u{1f600} \u{2460}\u{2461}\u{2462}",  // 今日は晴れです😀 ①②③
            ],
            "zh": [
                "\u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c}\u{ff01}\u{4f60}\u{597d}\u{5417}\u{ff1f}",  // 你好，世界！你好吗？
                "\u{654f}\u{6377}\u{7684}\u{68d5}\u{8272}\u{72d0}\u{72f8}\u{8df3}\u{8fc7}\u{4e86}\u{61d2}\u{72d7}\u{3002}",  // 敏捷的棕色狐狸跳过了懒狗。
                "\u{4eca}\u{5929}\u{5929}\u{6c14}\u{5f88}\u{597d}\u{ff0c}\u{6211}\u{4eec}\u{53bb}\u{516c}\u{56ed}\u{5427}\u{ff01}",  // 今天天气很好，我们去公园吧！
                "\u{9577}\u{6c5f}\u{662f}\u{4e2d}\u{570b}\u{6700}\u{9577}\u{7684}\u{6cb3}\u{6d41}\u{3002}",  // 長江是中國最長的河流。
                "\u{4ef7}\u{683c}\u{662f}\u{ff11}\u{ff12}\u{ff13}\u{5143}\u{1f600} \u{3299}",  // 价格是１２３元😀 ㊙
            ],
            "ar": [
                "\u{645}\u{631}\u{62d}\u{628}\u{627} \u{628}\u{627}\u{644}\u{639}\u{627}\u{644}\u{645}! \u{643}\u{64a}\u{641} \u{62d}\u{627}\u{644}\u{643}\u{61f}",  // مرحبا بالعالم! كيف حالك؟
                "\u{627}\u{644}\u{62b}\u{639}\u{644}\u{628} \u{627}\u{644}\u{628}\u{646}\u{64a} \u{627}\u{644}\u{633}\u{631}\u{64a}\u{639} \u{64a}\u{642}\u{641}\u{632} \u{641}\u{648}\u{642} \u{627}\u{644}\u{643}\u{644}\u{628} \u{627}\u{644}\u{643}\u{633}\u{648}\u{644}.",  // الثعلب البني السريع يقفز فوق الكلب الكسول.
                "\u{671}\u{644}\u{633}\u{64e}\u{651}\u{644}\u{64e}\u{627}\u{645}\u{64f} \u{639}\u{64e}\u{644}\u{64e}\u{64a}\u{652}\u{643}\u{64f}\u{645}\u{652} \u{648}\u{64e}\u{631}\u{64e}\u{62d}\u{652}\u{645}\u{64e}\u{629}\u{64f} \u{671}\u{644}\u{644}\u{64e}\u{651}\u{670}\u{647}\u{650}",  // ٱلسَّلَامُ عَلَيْكُمْ وَرَحْمَةُ ٱللَّٰهِ
                "\u{fefb} \u{628}\u{623}\u{633}\u{60c} \u{634}\u{643}\u{631}\u{627}\u{64b} \u{fedf}\u{fee0}",  // <U+FEFB> بأس، شكراً <U+FEDF><U+FEE0>
                "\u{627}\u{644}\u{642}\u{627}\u{647}\u{631}\u{629} \u{647}\u{64a} \u{639}\u{627}\u{635}\u{645}\u{629} \u{645}\u{635}\u{631} \u{1f600} \u{661}\u{662}\u{663}",  // القاهرة هي عاصمة مصر 😀 ١٢٣
            ],
            "vi": [
                "Xin ch\u{e0}o th\u{1ebf} gi\u{1edb}i! B\u{1ea1}n c\u{f3} kh\u{1ecf}e kh\u{f4}ng?",  // Xin chào thế giới! Bạn có khỏe không?
                "Con c\u{e1}o n\u{e2}u nhanh nh\u{1eb9}n nh\u{1ea3}y qua con ch\u{f3} l\u{1b0}\u{1edd}i.",  // Con cáo nâu nhanh nhẹn nhảy qua con chó lười.
                "",
                "T\u{f4}i y\u{ea}u Vi\u{1ec7}t Nam v\u{e0} ti\u{1ebf}ng Vi\u{1ec7}t.",  // Tôi yêu Việt Nam và tiếng Việt.
                "Gi\u{e1} l\u{e0} 123.456 \u{111}\u{1ed3}ng \u{1f600}",  // Giá là 123.456 đồng 😀
            ],
            "th": [
                "\u{e2a}\u{e27}\u{e31}\u{e2a}\u{e14}\u{e35}\u{e04}\u{e23}\u{e31}\u{e1a} \u{e1c}\u{e21}\u{e0a}\u{e37}\u{e48}\u{e2d}\u{e2a}\u{e21}\u{e0a}\u{e32}\u{e22}",  // สวัสดีครับ ผมชื่อสมชาย
                "\u{e2a}\u{e38}\u{e19}\u{e31}\u{e02}\u{e08}\u{e34}\u{e49}\u{e07}\u{e08}\u{e2d}\u{e01}\u{e2a}\u{e35}\u{e19}\u{e49}\u{e33}\u{e15}\u{e32}\u{e25}\u{e01}\u{e23}\u{e30}\u{e42}\u{e14}\u{e14}\u{e02}\u{e49}\u{e32}\u{e21}\u{e2a}\u{e38}\u{e19}\u{e31}\u{e02}\u{e02}\u{e35}\u{e49}\u{e40}\u{e01}\u{e35}\u{e22}\u{e08}",  // สุนัขจิ้งจอกสีน้ำตาลกระโดดข้ามสุนัขขี้เกียจ
                "\u{e1b}\u{e23}\u{e30}\u{e40}\u{e17}\u{e28}\u{e44}\u{e17}\u{e22}\u{e21}\u{e35}\u{e1b}\u{e23}\u{e30}\u{e0a}\u{e32}\u{e01}\u{e23}\u{e1b}\u{e23}\u{e30}\u{e21}\u{e32}\u{e13}\u{e40}\u{e08}\u{e47}\u{e14}\u{e2a}\u{e34}\u{e1a}\u{e25}\u{e49}\u{e32}\u{e19}\u{e04}\u{e19}",  // ประเทศไทยมีประชากรประมาณเจ็ดสิบล้านคน
                "\u{e27}\u{e31}\u{e19}\u{e19}\u{e35}\u{e49}\u{e2d}\u{e32}\u{e01}\u{e32}\u{e28}\u{e14}\u{e35}\u{e21}\u{e32}\u{e01} \u{e40}\u{e23}\u{e32}\u{e44}\u{e1b}\u{e2a}\u{e27}\u{e19}\u{e2a}\u{e32}\u{e18}\u{e32}\u{e23}\u{e13}\u{e30}\u{e01}\u{e31}\u{e19}\u{e40}\u{e16}\u{e2d}\u{e30}",  // วันนี้อากาศดีมาก เราไปสวนสาธารณะกันเถอะ
                "\u{e23}\u{e32}\u{e04}\u{e32} \u{e51}\u{e52}\u{e53} \u{e1a}\u{e32}\u{e17} \u{1f600}",  // ราคา ๑๒๓ บาท 😀
            ],
            "hi": [
                "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947} \u{926}\u{941}\u{928}\u{93f}\u{92f}\u{93e}! \u{906}\u{92a} \u{915}\u{948}\u{938}\u{947} \u{939}\u{948}\u{902}?",  // नमस्ते दुनिया! आप कैसे हैं?
                "\u{924}\u{947}\u{91c}\u{93c} \u{92d}\u{942}\u{930}\u{940} \u{932}\u{94b}\u{92e}\u{921}\u{93c}\u{940} \u{906}\u{932}\u{938}\u{940} \u{915}\u{941}\u{924}\u{94d}\u{924}\u{947} \u{915}\u{947} \u{90a}\u{92a}\u{930} \u{938}\u{947} \u{915}\u{942}\u{926} \u{91c}\u{93e}\u{924}\u{940} \u{939}\u{948}\u{964}",  // तेज़ भूरी लोमड़ी आलसी कुत्ते के ऊपर से कूद जाती है।
                "\u{92d}\u{93e}\u{930}\u{924} \u{90f}\u{915} \u{935}\u{93f}\u{936}\u{93e}\u{932} \u{926}\u{947}\u{936} \u{939}\u{948}\u{964}",  // भारत एक विशाल देश है।
                "\u{92e}\u{948}\u{902} \u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940} \u{938}\u{940}\u{916} \u{930}\u{939}\u{93e} \u{939}\u{942}\u{901}\u{964} \u{915}\u{94d}\u{200d}\u{937}",  // मैं हिन्दी सीख रहा हूँ। क्<ZWJ>ष
                "\u{915}\u{940}\u{92e}\u{924} \u{967}\u{968}\u{969} \u{930}\u{941}\u{92a}\u{92f}\u{947} \u{939}\u{948} \u{1f600}",  // कीमत १२३ रुपये है 😀
            ],
            "ko": [
                "\u{c548}\u{b155}\u{d558}\u{c138}\u{c694}, \u{c138}\u{acc4}! \u{c798} \u{c9c0}\u{b0b4}\u{c138}\u{c694}?",  // 안녕하세요, 세계! 잘 지내세요?
                "\u{be60}\u{b978} \u{ac08}\u{c0c9} \u{c5ec}\u{c6b0}\u{ac00} \u{ac8c}\u{c73c}\u{b978} \u{ac1c}\u{b97c} \u{b6f0}\u{c5b4}\u{b118}\u{c2b5}\u{b2c8}\u{b2e4}.",  // 빠른 갈색 여우가 게으른 개를 뛰어넘습니다.
                "\u{d55c}\u{ad6d}\u{c758} \u{c218}\u{b3c4}\u{b294} \u{c11c}\u{c6b8}\u{c785}\u{b2c8}\u{b2e4}.",  // 한국의 수도는 서울입니다.
                "",
                "\u{ac00}\u{aca9}\u{c740} 123\u{c6d0}\u{c785}\u{b2c8}\u{b2e4} \u{1f600} \u{3131}\u{3134}\u{3137}",  // 가격은 123원입니다 😀 ㄱㄴㄷ
            ],
        ]
        table["vi"]![2] = table["vi"]![1].decomposedStringWithCanonicalMapping
        table["ko"]![3] = table["ko"]![2].decomposedStringWithCanonicalMapping
        return table
    }()

    private static let targets: [String: String] = [
        "de": target,
        "en": "The quick brown fox jumps over the lazy dog.",  // The quick brown fox jumps over the lazy dog.
        "zh": "\u{654f}\u{6377}\u{7684}\u{68d5}\u{8272}\u{72d0}\u{72f8}\u{8df3}\u{8fc7}\u{4e86}\u{61d2}\u{72d7}\u{3002}",  // 敏捷的棕色狐狸跳过了懒狗。
        "zh-Hant": "\u{654f}\u{6377}\u{7684}\u{68d5}\u{8272}\u{72d0}\u{72f8}\u{8df3}\u{904e}\u{4e86}\u{61f6}\u{72d7}\u{3002}",  // 敏捷的棕色狐狸跳過了懶狗。
        "ja": "\u{7d20}\u{65e9}\u{3044}\u{8336}\u{8272}\u{306e}\u{72d0}\u{304c}\u{6020}\u{3051}\u{8005}\u{306e}\u{72ac}\u{3092}\u{98db}\u{3073}\u{8d8a}\u{3048}\u{308b}\u{3002}",  // 素早い茶色の狐が怠け者の犬を飛び越える。
        "ar": "\u{627}\u{644}\u{62b}\u{639}\u{644}\u{628} \u{627}\u{644}\u{628}\u{646}\u{64a} \u{627}\u{644}\u{633}\u{631}\u{64a}\u{639} \u{64a}\u{642}\u{641}\u{632} \u{641}\u{648}\u{642} \u{627}\u{644}\u{643}\u{644}\u{628} \u{627}\u{644}\u{643}\u{633}\u{648}\u{644}.",  // الثعلب البني السريع يقفز فوق الكلب الكسول.
        "vi": "Con c\u{e1}o n\u{e2}u nhanh nh\u{1eb9}n nh\u{1ea3}y qua con ch\u{f3} l\u{1b0}\u{1edd}i.",  // Con cáo nâu nhanh nhẹn nhảy qua con chó lười.
        "th": "\u{e2a}\u{e38}\u{e19}\u{e31}\u{e02}\u{e08}\u{e34}\u{e49}\u{e07}\u{e08}\u{e2d}\u{e01}\u{e2a}\u{e35}\u{e19}\u{e49}\u{e33}\u{e15}\u{e32}\u{e25}\u{e01}\u{e23}\u{e30}\u{e42}\u{e14}\u{e14}\u{e02}\u{e49}\u{e32}\u{e21}\u{e2a}\u{e38}\u{e19}\u{e31}\u{e02}\u{e02}\u{e35}\u{e49}\u{e40}\u{e01}\u{e35}\u{e22}\u{e08}",  // สุนัขจิ้งจอกสีน้ำตาลกระโดดข้ามสุนัขขี้เกียจ
        "hi": "\u{924}\u{947}\u{91c}\u{93c} \u{92d}\u{942}\u{930}\u{940} \u{932}\u{94b}\u{92e}\u{921}\u{93c}\u{940} \u{906}\u{932}\u{938}\u{940} \u{915}\u{941}\u{924}\u{94d}\u{924}\u{947} \u{915}\u{947} \u{90a}\u{92a}\u{930} \u{938}\u{947} \u{915}\u{942}\u{926} \u{91c}\u{93e}\u{924}\u{940} \u{939}\u{948}\u{964}",  // तेज़ भूरी लोमड़ी आलसी कुत्ते के ऊपर से कूद जाती है।
        "ko": "\u{be60}\u{b978} \u{ac08}\u{c0c9} \u{c5ec}\u{c6b0}\u{ac00} \u{ac8c}\u{c73c}\u{b978} \u{ac1c}\u{b97c} \u{b6f0}\u{c5b4}\u{b118}\u{c2b5}\u{b2c8}\u{b2e4}.",  // 빠른 갈색 여우가 게으른 개를 뛰어넘습니다.
    ]

    private struct ProbePair {
        let weightsKey: String
        let recordKey: String
        let source: String
        let target: String
    }

    private static let marianProbePairs = [
        ProbePair(weightsKey: "IK_VAL_MARIAN_JA_EN", recordKey: "IK_PARITY_MARIAN_JA_EN", source: "ja", target: "en"),
        ProbePair(weightsKey: "IK_VAL_MARIAN_ZH_EN", recordKey: "IK_PARITY_MARIAN_ZH_EN", source: "zh", target: "en"),
        ProbePair(weightsKey: "IK_VAL_MARIAN_EN_ZH", recordKey: "IK_PARITY_MARIAN_EN_ZH", source: "en", target: "zh"),
        ProbePair(weightsKey: "IK_VAL_MARIAN_EN_ZH", recordKey: "IK_PARITY_MARIAN_EN_ZH_HANT", source: "en", target: "zh-Hant"),
        ProbePair(weightsKey: "IK_VAL_MARIAN_AR_EN", recordKey: "IK_PARITY_MARIAN_AR_EN", source: "ar", target: "en"),
        ProbePair(weightsKey: "IK_VAL_MARIAN_VI_EN", recordKey: "IK_PARITY_MARIAN_VI_EN", source: "vi", target: "en"),
        ProbePair(weightsKey: "IK_VAL_MARIAN_TH_EN", recordKey: "IK_PARITY_MARIAN_TH_EN", source: "th", target: "en"),
        ProbePair(weightsKey: "IK_VAL_MARIAN_HI_EN", recordKey: "IK_PARITY_MARIAN_HI_EN", source: "hi", target: "en"),
        ProbePair(weightsKey: "IK_VAL_MARIAN_KO_EN", recordKey: "IK_PARITY_MARIAN_KO_EN", source: "ko", target: "en"),
    ]

    /// The pairs a multilingual release is probed on: every probe language into English, and English
    /// into both Chinese scripts and Japanese.
    private static func multilingualProbePairs(_ family: String, weightsKey: String, hant: Bool = true) -> [ProbePair] {
        var pairs = ["ja", "zh", "ar", "vi", "th", "hi", "ko"].map {
            ProbePair(weightsKey: weightsKey, recordKey: "IK_PARITY_\(family)_\($0.uppercased())_EN", source: $0, target: "en")
        }
        pairs.append(ProbePair(weightsKey: weightsKey, recordKey: "IK_PARITY_\(family)_EN_ZH", source: "en", target: "zh"))
        if hant {
            pairs.append(ProbePair(weightsKey: weightsKey, recordKey: "IK_PARITY_\(family)_EN_ZH_HANT", source: "en", target: "zh-Hant"))
        }
        pairs.append(ProbePair(weightsKey: weightsKey, recordKey: "IK_PARITY_\(family)_EN_JA", source: "en", target: "ja"))
        return pairs
    }

    private func utf8(_ array: MLXArray) -> String {
        String(decoding: array.asArray(Int32.self).map { UInt8(truncatingIfNeeded: $0) }, as: UTF8.self)
    }

    /// The oracle record for `key`, or nil when the key or its file is absent.
    private func record(_ key: String) throws -> [String: MLXArray]? {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else { return nil }
        return try NFKMLXWeights.loadCheckpoint(url: URL(fileURLWithPath: path)).arrays
    }

    /// Gemma's vocabulary keeps a nukta letter in both its precomposed and decomposed spellings.
    func testTheGemmaTokenizerKeepsCanonicallyEquivalentPiecesApart() throws {
        let precomposed = "\u{95c}", decomposed = "\u{921}\u{93c}"
        // Written as text: a Swift dictionary literal with both spellings traps on duplicate keys, the
        // same equivalence the tokenizer must not apply.
        let json = """
        {"model": {"type": "BPE", "unk_token": "<unk>", "merges": [["\u{921}", "\u{93c}"]],
                   "vocab": {"<unk>": 0, "\u{2581}": 1, "\u{921}": 2, "\u{93c}": 3, "\(precomposed)": 4, "\(decomposed)": 5}},
         "added_tokens": []}
        """
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gemma-tokenizer-\(UUID().uuidString).json")
        try Data(json.utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let tokenizer = try XCTUnwrap(NFKMLXGemmaTokenizer(tokenizerJSON: url))
        XCTAssertEqual(tokenizer.encode(precomposed), [4])
        XCTAssertEqual(tokenizer.encode(decomposed), [5], "the merge of the decomposed pair is its own piece")
        XCTAssertEqual(tokenizer.decode([5]), decomposed)
    }

    func testMarianResolvesChineseMarkersOfAGroupRelease() {
        XCTAssertEqual(Array(NFKMLXMarianTranslator.markerCandidates(for: "zh").prefix(4)), ["zho_Hans", "zho", "cmn_Hans", "cmn"])
        XCTAssertEqual(NFKMLXMarianTranslator.markerCandidates(for: "zh-TW").first, "zho_Hant")
        XCTAssertTrue(NFKMLXMarianTranslator.markerCandidates(for: "zh-TW").contains("cmn_Hant"))
        XCTAssertTrue(NFKMLXMarianTranslator.markerCandidates(for: "zh-Hant-HK").contains("cmn_Hant"))
        XCTAssertEqual(NFKMLXMarianTranslator.markerCandidates(for: "yue"), ["yue"])
        XCTAssertEqual(NFKMLXMarianTranslator.markerCandidates(for: "de-AT"), ["deu", "de"])
    }

    func testTheBackendImpliesTheChineseScriptFromTheRegion() {
        XCTAssertEqual(NFKMLXTranslationBackend.impliedScript("zh"), "Hans")
        XCTAssertEqual(NFKMLXTranslationBackend.impliedScript("zh-CN"), "Hans")
        XCTAssertEqual(NFKMLXTranslationBackend.impliedScript("zh-TW"), "Hant")
        XCTAssertEqual(NFKMLXTranslationBackend.impliedScript("zh-HK"), "Hant")
        XCTAssertEqual(NFKMLXTranslationBackend.impliedScript("zh-Hans-HK"), "Hans", "a script subtag wins over the region")
        XCTAssertEqual(NFKMLXTranslationBackend.impliedScript("sr-Latn"), "Latn")
        XCTAssertNil(NFKMLXTranslationBackend.impliedScript("ja"))
    }

    func testOPUSMTRefusesAReleaseParagraphPastItsPositionsAndTranslatesItInShorterOnes() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_MARIAN_ZH_EN"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_MARIAN_ZH_EN to the opus-mt-zh-en release directory")
        }
        let backend = NFKMLXTranslationBackend(translator: try NFKMLXMarian.translator(directoryURL: URL(fileURLWithPath: path)))
        func run(_ text: String) throws -> String {
            let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: text], parameters: [
                NFKParameterSourceLanguage: "zh", NFKParameterTargetLanguage: "en", NFKParameterMaxTokens: 16]))
            return try XCTUnwrap(result.output(forKey: NFKOutputText) as? String)
        }
        // The catalog load-overhead measurement's reference request: 480 English words, read by the Chinese source model.
        let vocabulary = "the river runs past old stone walls and quiet fields".split(separator: " ").map(String.init)
        let words = (0 ..< 480).map { vocabulary[$0 % vocabulary.count] }
        XCTAssertThrowsError(try run(words.joined(separator: " "))) { error in
            let error = error as NSError
            XCTAssertEqual(error.code, NFKInferenceError.error_InferenceContextExceeded.rawValue, error.localizedDescription)
            XCTAssertEqual(error.userInfo[NFKErrorPromptTokenCountKey] as? Int, 1249, "the reference source.spm's pieces and the end token")
            XCTAssertEqual(error.userInfo[NFKErrorContextLimitKey] as? Int, 512)
        }
        let paragraphs = stride(from: 0, to: words.count, by: 80).map { words[$0 ..< $0 + 80].joined(separator: " ") }
        let translated = try run(paragraphs.joined(separator: "\n"))
        XCTAssertEqual(translated.components(separatedBy: "\n").count, paragraphs.count)
        XCTAssertFalse(translated.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    func testM2M100AndNLLBTranslateAParagraphPastTheirTrainedPositions() throws {
        try requireMLXRuntime()
        let env = NFKMLXValidationConfig.environment
        let vocabulary = "the river runs past old stone walls and quiet fields".split(separator: " ").map(String.init)
        let paragraph = (0 ..< 1200).map { vocabulary[$0 % vocabulary.count] }.joined(separator: " ")
        var ran = 0
        for key in ["IK_VAL_M2M100", "IK_VAL_NLLB"] {
            guard let path = env[key], FileManager.default.fileExists(atPath: path) else { continue }
            ran += 1
            let directory = URL(fileURLWithPath: path)
            let translator: any NFKMLXTranslator
            let sourceCount: Int
            if key == "IK_VAL_M2M100" {
                let m2m100 = try NFKMLXM2M100.translator(directoryURL: directory)
                sourceCount = m2m100.sourceIds(for: paragraph, source: "en", target: "de").count
                translator = m2m100
            } else {
                let nllb = try NFKMLXNLLB.translator(directoryURL: directory)
                sourceCount = nllb.sourceIds(for: paragraph, source: "en").count
                translator = nllb
            }
            XCTAssertGreaterThan(sourceCount, 1024, "\(key) reads the paragraph past its trained positions")
            let result = try NFKMLXTranslationBackend(translator: translator).runInference(for: NFKInferenceRequest(
                inputs: [NFKInputPrompt: paragraph],
                parameters: [NFKParameterSourceLanguage: "en", NFKParameterTargetLanguage: "de", NFKParameterMaxTokens: 16]))
            let text = try XCTUnwrap(result.output(forKey: NFKOutputText) as? String)
            XCTAssertFalse(text.isEmpty, key)
            print("\(key) past \(sourceCount) source ids:", text)
            NFKMLXGPU.clearCache()
        }
        if ran == 0 {
            throw XCTSkip("set IK_VAL_M2M100 or IK_VAL_NLLB to a release directory")
        }
    }

    func testMarianProbePairsMatchTheReference() throws {
        try requireMLXRuntime()
        var ran = 0
        for pair in Self.marianProbePairs {
            guard let loaded = try? release(pair.weightsKey, pair.recordKey) else { continue }
            let (directory, record) = loaded
            ran += 1
            let translator = try NFKMLXMarian.translator(directoryURL: directory)
            let sentences = Self.probes[pair.source]!
            for (index, sentence) in sentences.enumerated() {
                XCTAssertEqual(translator.sourceIds(for: sentence, target: pair.target), ints(record["tokens_\(index)"]!),
                               "\(pair.recordKey) tokens of \(sentence)")
            }
            var decoding = translator.defaultDecoding
            decoding.maxTokens = 64
            checkSeams(translator.net, encode: { translator.net.encode($0) },
                       decode: { translator.net.decode($0, memory: $1, cache: translator.net.makeCache()) },
                       record: record, decoding: decoding, sourceIds: translator.sourceIds(for: sentences[1], target: pair.target),
                       name: pair.recordKey)
            var greedy = decoding
            greedy.beams = 1
            let greedyText = try translator.translate(sentences[1], from: pair.source, to: pair.target, decoding: greedy)
            XCTAssertEqual(greedyText, utf8(record["greedy_text"]!), "\(pair.recordKey) greedy text")
            let beamText = try translator.translate(sentences[1], from: pair.source, to: pair.target, decoding: decoding)
            XCTAssertEqual(beamText, utf8(record["beam_text"]!), "\(pair.recordKey) beam text")
            print("\(pair.recordKey):", greedyText)
            let targetIds = translator.targetTokenizer.encode(Self.targets[pair.target]!, dummyPrefix: nil) + [translator.net.configuration.eosTokenId]
            XCTAssertEqual(targetIds, ints(record["target_ids"]!), "\(pair.recordKey) target tokenization")
            let loss = NFKMLXTranslationObjective()(translator.net, record["source_ids"]!, record["target_ids"]!)
            XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0], accuracy: 1e-2, "\(pair.recordKey) training loss")
        }
        if ran == 0 { throw XCTSkip("no IK_VAL_MARIAN_<pair> release with its IK_PARITY_MARIAN_<pair> record is present") }
    }

    func testNLLBProbePairsMatchTheReference() throws {
        try requireMLXRuntime()
        let pairs = Self.multilingualProbePairs("NLLB", weightsKey: "IK_VAL_NLLB")
        let records = try pairs.compactMap { pair in try record(pair.recordKey).map { (pair, $0) } }
        guard let directory = NFKMLXValidationConfig.environment["IK_VAL_NLLB"], !records.isEmpty else {
            throw XCTSkip("set IK_VAL_NLLB and at least one IK_PARITY_NLLB_<pair> record")
        }
        let translator = try NFKMLXNLLB.translator(directoryURL: URL(fileURLWithPath: directory))
        for (pair, record) in records {
            let sentences = Self.probes[pair.source]!
            let targetCode = translator.code(for: pair.target)!
            for (index, sentence) in sentences.enumerated() {
                XCTAssertEqual(translator.sourceIds(for: sentence, source: pair.source), ints(record["tokens_\(index)"]!),
                               "\(pair.recordKey) tokens of \(sentence)")
            }
            var decoding = translator.defaultDecoding
            decoding.maxTokens = 64
            decoding.forcedFirstToken = translator.languageIds[targetCode]
            checkSeams(translator.net, encode: { translator.net.encode($0) },
                       decode: { translator.net.decode($0, memory: $1, cache: translator.net.makeCache()) },
                       record: record, decoding: decoding, sourceIds: translator.sourceIds(for: sentences[1], source: pair.source), name: pair.recordKey)
            var greedy = decoding
            greedy.beams = 1
            let greedyText = try translator.translate(sentences[1], from: pair.source, to: pair.target, decoding: greedy)
            XCTAssertEqual(greedyText, utf8(record["greedy_text"]!), "\(pair.recordKey) greedy text")
            var beam = decoding
            beam.beams = ints(record["beams"]!)[0]
            let beamText = try translator.translate(sentences[1], from: pair.source, to: pair.target, decoding: beam)
            XCTAssertEqual(beamText, utf8(record["beam_text"]!), "\(pair.recordKey) beam text")
            print("\(pair.recordKey):", greedyText)
            XCTAssertEqual([translator.languageIds[targetCode]!] + translator.tokenizer.encode(Self.targets[pair.target]!, dummyPrefix: nil) + [2],
                           ints(record["target_ids"]!), "\(pair.recordKey) target tokenization")
            let loss = NFKMLXTranslationObjective()(translator.net, record["source_ids"]!, record["target_ids"]!)
            XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0], accuracy: 1e-2, "\(pair.recordKey) training loss")
        }
    }

    func testM2M100ProbePairsMatchTheReference() throws {
        try requireMLXRuntime()
        let pairs = Self.multilingualProbePairs("M2M100", weightsKey: "IK_VAL_M2M100", hant: false)
        let records = try pairs.compactMap { pair in try record(pair.recordKey).map { (pair, $0) } }
        guard let directory = NFKMLXValidationConfig.environment["IK_VAL_M2M100"], !records.isEmpty else {
            throw XCTSkip("set IK_VAL_M2M100 and at least one IK_PARITY_M2M100_<pair> record")
        }
        let translator = try NFKMLXM2M100.translator(directoryURL: URL(fileURLWithPath: directory))
        for (pair, record) in records {
            let sentences = Self.probes[pair.source]!
            let sourceCode = translator.code(for: pair.source)!
            let targetCode = translator.code(for: pair.target)!
            for (index, sentence) in sentences.enumerated() {
                XCTAssertEqual(translator.sourceIds(for: sentence, source: sourceCode, target: targetCode), ints(record["tokens_\(index)"]!),
                               "\(pair.recordKey) tokens of \(sentence)")
            }
            var decoding = translator.defaultDecoding
            decoding.maxTokens = 64
            decoding.forcedFirstToken = translator.languageIds[targetCode]
            checkSeams(translator.net, encode: { translator.net.encode($0) },
                       decode: { translator.net.decode($0, memory: $1, cache: translator.net.makeCache()) },
                       record: record, decoding: decoding,
                       sourceIds: translator.sourceIds(for: sentences[1], source: sourceCode, target: targetCode), name: pair.recordKey)
            var greedy = decoding
            greedy.beams = 1
            let greedyText = try translator.translate(sentences[1], from: pair.source, to: pair.target, decoding: greedy)
            XCTAssertEqual(greedyText, utf8(record["greedy_text"]!), "\(pair.recordKey) greedy text")
            let beamText = try translator.translate(sentences[1], from: pair.source, to: pair.target, decoding: decoding)
            XCTAssertEqual(beamText, utf8(record["beam_text"]!), "\(pair.recordKey) beam text")
            print("\(pair.recordKey):", greedyText)
            XCTAssertEqual([translator.languageIds[targetCode]!] + translator.tokenizer.encode(Self.targets[pair.target]!, dummyPrefix: nil) + [2],
                           ints(record["target_ids"]!), "\(pair.recordKey) target tokenization")
            let loss = NFKMLXTranslationObjective()(translator.net, record["source_ids"]!, record["target_ids"]!)
            XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0], accuracy: 1e-2, "\(pair.recordKey) training loss")
        }
    }

    func testMADLADProbePairsMatchTheReference() throws {
        try requireMLXRuntime()
        let pairs = Self.multilingualProbePairs("MADLAD", weightsKey: "IK_VAL_MADLAD")
        let records = try pairs.compactMap { pair in try record(pair.recordKey).map { (pair, $0) } }
        guard let directory = NFKMLXValidationConfig.environment["IK_VAL_MADLAD"], !records.isEmpty else {
            throw XCTSkip("set IK_VAL_MADLAD and at least one IK_PARITY_MADLAD_<pair> record")
        }
        let translator = try NFKMLXMADLAD.translator(directoryURL: URL(fileURLWithPath: directory))
        for (pair, record) in records {
            let sentences = Self.probes[pair.source]!
            for (index, sentence) in sentences.enumerated() {
                XCTAssertEqual(translator.sourceIds(for: sentence, target: pair.target), ints(record["tokens_\(index)"]!),
                               "\(pair.recordKey) tokens of \(sentence)")
            }
            var decoding = translator.defaultDecoding
            decoding.maxTokens = 64
            checkSeams(translator.net, encode: { translator.net.encode($0) },
                       decode: { translator.net.decode($0, memory: $1, cache: translator.net.makeCache()) },
                       record: record, decoding: decoding,
                       sourceIds: translator.sourceIds(for: sentences[1], target: pair.target)!, name: pair.recordKey)
            var greedy = decoding
            greedy.beams = 1
            let greedyText = try translator.translate(sentences[1], from: pair.source, to: pair.target, decoding: greedy)
            XCTAssertEqual(greedyText, utf8(record["greedy_text"]!), "\(pair.recordKey) greedy text")
            var beam = decoding
            beam.beams = ints(record["beams"]!)[0]
            let beamText = try translator.translate(sentences[1], from: pair.source, to: pair.target, decoding: beam)
            XCTAssertEqual(beamText, utf8(record["beam_text"]!), "\(pair.recordKey) beam text")
            print("\(pair.recordKey):", greedyText)
            XCTAssertEqual(translator.segmenter.encode(Self.targets[pair.target]!) + [2], ints(record["target_ids"]!),
                           "\(pair.recordKey) target tokenization")
            let loss = NFKMLXTranslationObjective()(translator.net, record["source_ids"]!, record["target_ids"]!)
            XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0], accuracy: 1e-2, "\(pair.recordKey) training loss")
        }
    }

    func testTranslateGemmaProbePairsMatchTheReference() throws {
        try requireMLXRuntime()
        let pairs = Self.multilingualProbePairs("TRANSLATEGEMMA", weightsKey: "IK_VAL_TRANSLATEGEMMA")
        let records = try pairs.compactMap { pair in try record(pair.recordKey).map { (pair, $0) } }
        guard let directory = NFKMLXValidationConfig.environment["IK_VAL_TRANSLATEGEMMA"], !records.isEmpty else {
            throw XCTSkip("set IK_VAL_TRANSLATEGEMMA and at least one IK_PARITY_TRANSLATEGEMMA_<pair> record")
        }
        let translator = try NFKMLXTranslateGemma.translator(directoryURL: URL(fileURLWithPath: directory), precision: .float32)
        for (pair, record) in records {
            let sentence = Self.probes[pair.source]![1]
            let ids = translator.promptTokens(text: sentence, sourceCode: translator.code(for: pair.source)!, targetCode: translator.code(for: pair.target)!)
            XCTAssertEqual(ids, ints(record["tokens"]!), "\(pair.recordKey) template ids")
            let logits = translator.model.logits(tokens: ids, softTokens: nil)
            let tail = logits[0, (ids.count - 16)..., 0...]
            let logitCosine = cosine(tail, record["output"]!)
            XCTAssertGreaterThan(logitCosine, 0.999, "\(pair.recordKey) logits")
            let produced = try translator.generate(promptTokens: ids, maxTokens: 48)
            let reference = ints(record["continuation"]!).filter { $0 != 1 && $0 != 106 }
            XCTAssertEqual(produced, reference, "\(pair.recordKey) greedy continuation")
            var decoding = translator.defaultDecoding
            decoding.maxTokens = 48
            let text = try translator.translate(sentence, from: pair.source, to: pair.target, decoding: decoding)
            XCTAssertEqual(text, utf8(record["greedy_text"]!).trimmingCharacters(in: .whitespacesAndNewlines), "\(pair.recordKey) greedy text")
            print("\(pair.recordKey):", text, "| logit cosine \(logitCosine)")
            let loss = NFKMLXTranslateGemmaObjective()(translator.model.decoder, record["tokens"]!, record["target_ids"]!)
            XCTAssertEqual(loss.item(Float.self), record["loss"]!.asArray(Float.self)[0], accuracy: 1e-2, "\(pair.recordKey) fine-tuning loss")
        }
    }

    // MARK: Customization

    func testTheObjectiveShiftsTheTargetBehindTheStartToken() throws {
        try requireMLXRuntime()
        let input = NFKMLXTranslationObjective.decoderInput(for: MLXArray([Int32(7), 8, 9, 0]), startToken: 63)
        XCTAssertEqual(input.asArray(Int32.self), [63, 7, 8, 9])
        XCTAssertEqual(NFKMLXTranslationObjective.decoderInput(for: MLXArray([Int32(0)]), startToken: 63).asArray(Int32.self), [63])
    }

    func testTheObjectiveScoresAlignedPredictionsAsCertain() throws {
        try requireMLXRuntime()
        let target = MLXArray([Int32(3), 5, 0])
        var logits = [Float](repeating: -20, count: 3 * 8)
        logits[0 * 8 + 3] = 20; logits[1 * 8 + 5] = 20; logits[2 * 8 + 0] = 20
        let loss = NFKMLXTranslationObjective().loss(logits: MLXArray(logits, [1, 3, 8]), target: target)
        XCTAssertLessThan(loss.item(Float.self), 1e-4)
    }

    func testMarianFineTuningAdaptsTheDecoderAndRoundTripsThroughTheFactory() throws {
        try requireMLXRuntime()
        try checkFineTuningRoundTrip(
            network: { try NFKMLXMarian.network(directoryURL: $0, configuration: .tinyMarian) },
            fineTune: { net, source, target in try NFKMLXMarian.fineTune(net, examples: { _ in (source, target) }, rank: 2, steps: 12) },
            source: [5, 6, 7, 0], target: [9, 10, 11, 0])
    }

    func testM2M100FineTuningAdaptsTheDecoderAndRoundTripsThroughTheFactory() throws {
        try requireMLXRuntime()
        try checkFineTuningRoundTrip(
            network: { try NFKMLXM2M100.network(directoryURL: $0, configuration: .tinyM2M100) },
            fineTune: { net, source, target in try NFKMLXM2M100.fineTune(net, examples: { _ in (source, target) }, rank: 2, steps: 12) },
            source: [60, 5, 6, 7, 2], target: [61, 9, 10, 11, 2])
    }

    func testNLLBFineTuningAdaptsTheDecoderAndRoundTripsThroughTheFactory() throws {
        try requireMLXRuntime()
        try checkFineTuningRoundTrip(
            network: { try NFKMLXNLLB.network(directoryURL: $0, configuration: .tinyM2M100) },
            fineTune: { net, source, target in try NFKMLXNLLB.fineTune(net, examples: { _ in (source, target) }, rank: 2, steps: 12) },
            source: [60, 5, 6, 7, 2], target: [61, 9, 10, 11, 2])
    }

    /// Fine-tunes a tiny network on one pair, merges the adapters, saves, and reloads the checkpoint
    /// through the model's own `network(directoryURL:)`.
    private func checkFineTuningRoundTrip(network: (URL?) throws -> NFKMLXSeq2SeqNet,
                                          fineTune: (NFKMLXSeq2SeqNet, MLXArray, MLXArray) throws -> [Float],
                                          source sourceIds: [Int32], target targetIds: [Int32],
                                          file: StaticString = #filePath, line: UInt = #line) throws {
        let net = try network(nil)
        // A copy, since a run writes its updates into the arrays the network holds.
        let encoderBefore = net.encoder!.layers[0].fc1.weight * 1
        eval(encoderBefore)
        let source = MLXArray(sourceIds)
        let target = MLXArray(targetIds)
        let objective = NFKMLXTranslationObjective()
        let before = objective(net, source, target).item(Float.self)
        let losses = try fineTune(net, source, target)
        XCTAssertEqual(losses.count, 12, file: file, line: line)
        XCTAssertLessThan(losses.last!, before, "the loss falls on the pair it trains on", file: file, line: line)
        XCTAssertEqual(abs(net.encoder!.layers[0].fc1.weight - encoderBefore).max().item(Float.self), 0, "the encoder stays frozen", file: file, line: line)
        let adapted = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRALinear }.map(\.0)
        XCTAssertFalse(adapted.isEmpty, file: file, line: line)
        XCTAssertTrue(adapted.allSatisfy { $0.hasPrefix("decoder.layers.") && ($0.hasSuffix(".q_proj") || $0.hasSuffix(".v_proj")) }, file: file, line: line)
        let merged = try NFKMLXLoRA.merge(into: net)
        XCTAssertEqual(merged, adapted.count, file: file, line: line)
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        try NFKMLXWeights.save(net, to: scratch.appendingPathComponent("model.safetensors"))
        let reloaded = try network(scratch)
        let shape = [1, sourceIds.count]
        let a = net(source: source.reshaped(shape), target: target.reshaped([1, targetIds.count]))
        let b = reloaded(source: source.reshaped(shape), target: target.reshaped([1, targetIds.count]))
        XCTAssertLessThan(abs(a - b).max().item(Float.self), 1e-5, "the merged checkpoint reloads through the factory", file: file, line: line)
    }

    func testTheNetworkFactoryTakesTheReleasesOwnGeometry() throws {
        try requireMLXRuntime()
        // A geometry unlike every test preset, so adopting a preset instead of the release shows.
        let config: [String: Any] = [
            "model_type": "marian", "vocab_size": 40, "d_model": 24, "encoder_layers": 1, "decoder_layers": 3,
            "encoder_attention_heads": 2, "encoder_ffn_dim": 48, "decoder_ffn_dim": 48,
            "max_position_embeddings": 32, "activation_function": "swish", "scale_embedding": true,
            "pad_token_id": 39, "eos_token_id": 0, "decoder_start_token_id": 39,
        ]
        let release = NFKMLXSeq2SeqNet(try NFKMLXSeq2SeqConfiguration(huggingFaceConfig: config))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try NFKMLXWeights.save(release, to: directory.appendingPathComponent("model.safetensors"))
        try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))

        let loaded = try NFKMLXMarian.network(directoryURL: directory)
        XCTAssertEqual(loaded.configuration.dModel, 24)
        XCTAssertEqual(loaded.configuration.encoderLayers, 1)
        XCTAssertEqual(loaded.configuration.decoderLayers, 3)
        XCTAssertEqual(loaded.configuration.vocabularySize, 40)
        let source = MLXArray([Int32(5), 6, 7, 0]).reshaped([1, 4])
        let target = MLXArray([Int32(39), 10, 11, 0]).reshaped([1, 4])
        let difference = abs(release(source: source, target: target) - loaded(source: source, target: target)).max()
        XCTAssertLessThan(difference.item(Float.self), 1e-6, "the release's weights load into the release's geometry")
    }

    // MARK: Dropout

    func testDropoutRatesReadFromEachFamilysConfig() throws {
        let m2m = NFKMLXSeq2SeqDropout(huggingFaceConfig: [
            "dropout": 0.1, "attention_dropout": 0.1, "activation_dropout": 0.0,
            "encoder_layerdrop": 0.05, "decoder_layerdrop": 0.05])
        XCTAssertEqual(m2m, NFKMLXSeq2SeqDropout(dropout: 0.1, attentionDropout: 0.1, encoderLayerDrop: 0.05,
                                                 decoderLayerDrop: 0.05))
        XCTAssertEqual(NFKMLXSeq2SeqDropout(huggingFaceConfig: ["dropout_rate": 0.1]),
                       NFKMLXSeq2SeqDropout(dropout: 0.1, attentionDropout: 0.1, activationDropout: 0.1),
                       "T5's one rate fills the three positions it applies at")
        XCTAssertEqual(NFKMLXSeq2SeqDropout(huggingFaceConfig: [:]), .none)

        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        for (key, nested) in [("text_config", 0.1), ("decoder", 0.2)] {
            let json: [String: Any] = ["dropout": 0.9, key: ["dropout": nested, "attention_dropout": nested]]
            try JSONSerialization.data(withJSONObject: json).write(to: scratch.appendingPathComponent("config.json"))
            let rates = try NFKMLXSeq2SeqDropout(releaseDirectoryURL: scratch)
            XCTAssertEqual(rates.dropout, Float(nested), accuracy: 1e-7, "\(key) holds the language model's rates")
            XCTAssertEqual(rates.attentionDropout, Float(nested), accuracy: 1e-7)
        }
    }

    private static let heavyDropout = NFKMLXSeq2SeqDropout(dropout: 0.3, attentionDropout: 0.3, activationDropout: 0.3,
                                                           encoderLayerDrop: 0.3, decoderLayerDrop: 0.3)

    func testANetworkAppliesNoDropoutInEvaluation() throws {
        try requireMLXRuntime()
        let source = MLXArray([Int32(5), 6, 7, 8]).reshaped([1, 4])
        let target = MLXArray([Int32(1), 9, 10, 11]).reshaped([1, 4])
        let net = NFKMLXSeq2SeqNet(.tinyM2M100)
        XCTAssertFalse(net.training, "built in evaluation mode")
        let plain = net(source: source, target: target)
        net.dropout = Self.heavyDropout
        XCTAssertEqual(abs(net(source: source, target: target) - plain).max().item(Float.self), 0)

        let t5 = NFKMLXT5Seq2SeqNet(.tiny)
        XCTAssertFalse(t5.training)
        let t5Plain = t5(source: source, target: target)
        t5.dropout = Self.heavyDropout
        XCTAssertEqual(abs(t5(source: source, target: target) - t5Plain).max().item(Float.self), 0)
    }

    func testDropoutRandomizesOnlyTheTrainingForward() throws {
        try requireMLXRuntime()
        let source = MLXArray([Int32(5), 6, 7, 8]).reshaped([1, 4])
        let target = MLXArray([Int32(1), 9, 10, 11]).reshaped([1, 4])
        let nets: [(String, Module, (MLXArray, MLXArray) -> MLXArray, (NFKMLXSeq2SeqDropout) -> Void)] = {
            let marian = NFKMLXSeq2SeqNet(.tinyMarian), t5 = NFKMLXT5Seq2SeqNet(.tiny)
            return [("Marian", marian, { marian(source: $0, target: $1) }, { marian.dropout = $0 }),
                    ("T5", t5, { t5(source: $0, target: $1) }, { t5.dropout = $0 })]
        }()
        for (name, net, forward, setDropout) in nets {
            let evaluated = forward(source, target)
            net.train(true)
            XCTAssertEqual(abs(forward(source, target) - evaluated).max().item(Float.self), 0,
                           "\(name): no rate, no change in training")
            setDropout(NFKMLXSeq2SeqDropout(dropout: 0.3, attentionDropout: 0.3, activationDropout: 0.3))
            let first = forward(source, target), second = forward(source, target)
            XCTAssertGreaterThan(abs(first - second).max().item(Float.self), 0, "\(name): each training forward draws")
            XCTAssertTrue(isFinite(first).all().item(Bool.self))
            net.train(false)
            XCTAssertEqual(abs(forward(source, target) - evaluated).max().item(Float.self), 0, "\(name): evaluation again")
        }
    }

    func testAFullLayerDropSkipsEveryLayer() throws {
        try requireMLXRuntime()
        let source = MLXArray([Int32(5), 6, 7, 8]).reshaped([1, 4])
        let target = MLXArray([Int32(2), 9, 10, 11]).reshaped([1, 4])
        let net = NFKMLXSeq2SeqNet(.tinyM2M100)
        net.train(true)
        net.dropout = NFKMLXSeq2SeqDropout(encoderLayerDrop: 1, decoderLayerDrop: 1)
        let skipped = net(source: source, target: target)
        net.encoder!.layers[0].fc1.update(parameters: ModuleParameters.unflattened([("weight", net.encoder!.layers[0].fc1.weight * 5)]))
        net.decoder.layers[1].fc2.update(parameters: ModuleParameters.unflattened([("weight", net.decoder.layers[1].fc2.weight * 5)]))
        XCTAssertEqual(abs(net(source: source, target: target) - skipped).max().item(Float.self), 0,
                       "no layer's weights reach the output")
    }

    func testTheExplicitAttentionMatchesTheFusedKernel() throws {
        try requireMLXRuntime()
        let queries = MLXRandom.normal([1, 2, 3, 4]), keys = MLXRandom.normal([1, 2, 5, 4])
        let values = MLXRandom.normal([1, 2, 5, 4]), mask = MLXRandom.normal([1, 2, 3, 5])
        let fused = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values, scale: 0.5, mask: mask)
        let explicit = NFKDropout.explicitAttention(queries: queries, keys: keys, values: values, scale: 0.5, mask: mask)
        XCTAssertLessThan(abs(fused - explicit).max().item(Float.self), 1e-5)
    }

    func testMarianFineTunesWithTheReleaseDropoutAndReturnsToEvaluation() throws {
        try requireMLXRuntime()
        MLXRandom.seed(11)
        let net = try NFKMLXMarian.network(directoryURL: nil, configuration: .tinyMarian)
        net.dropout = NFKMLXSeq2SeqDropout(dropout: 0.1)
        let source = MLXArray([Int32(5), 6, 7, 0])
        let target = MLXArray([Int32(9), 10, 11, 0])
        let before = NFKMLXTranslationObjective()(net, source, target).item(Float.self)
        let losses = try NFKMLXMarian.fineTune(net, examples: { _ in (source, target) }, rank: 2, steps: 12)
        XCTAssertTrue(losses.allSatisfy(\.isFinite))
        XCTAssertLessThan(NFKMLXTranslationObjective()(net, source, target).item(Float.self), before)
        XCTAssertFalse(net.training, "the run restores evaluation, so inference does not drop")
        let a = net(source: source.reshaped([1, 4]), target: target.reshaped([1, 4]))
        let b = net(source: source.reshaped([1, 4]), target: target.reshaped([1, 4]))
        XCTAssertEqual(abs(a - b).max().item(Float.self), 0)
    }

    func testMADLADFineTuningAdaptsTheDecoderAndReloads() throws {
        try requireMLXRuntime()
        let net = try NFKMLXMADLAD.network(directoryURL: nil, configuration: .tiny)
        let source = MLXArray([Int32(5), 6, 7, 2])
        let target = MLXArray([Int32(9), 10, 11, 2])
        let before = NFKMLXTranslationObjective()(net, source, target).item(Float.self)
        let losses = try NFKMLXMADLAD.fineTune(net, examples: { _ in (source, target) }, rank: 2, steps: 12)
        XCTAssertLessThan(losses.last!, before)
        let adapted = net.leafModules().flattened().filter { $0.1 is NFKMLXLoRALinear }.map(\.0)
        XCTAssertTrue(adapted.allSatisfy { $0.hasPrefix("decoder.block.") && ($0.hasSuffix(".q") || $0.hasSuffix(".v")) })
        XCTAssertFalse(adapted.isEmpty)
        try NFKMLXLoRA.merge(into: net)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).safetensors")
        try NFKMLXWeights.save(net, to: url)
        let reloaded = NFKMLXT5Seq2SeqNet(.tiny)
        try reloaded.loadWeights(from: url)
        let a = net(source: source.reshaped([1, 4]), target: target.reshaped([1, 4]))
        let b = reloaded(source: source.reshaped([1, 4]), target: target.reshaped([1, 4]))
        XCTAssertLessThan(abs(a - b).max().item(Float.self), 1e-5)
    }
}
