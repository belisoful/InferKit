//
//  NFKMLXVoiceBackendTests.swift
//  InferKitMLXTests
//
//  The FastSpeech2 + HiFi-GAN voice and the hand-chained voice behind the InferKit contract, built the
//  way Objective-C builds them: a prompt and an NFKMLXPhonemizing object become a WAV under
//  NFKOutputAudio, and a phonemizer that fails fails the request.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

/// A phonemizer an application would write: fixed symbols, or a failure.
private final class NFKFixedPhonemizer: NSObject, NFKMLXPhonemizing {
    let fails: Bool
    init(fails: Bool = false) { self.fails = fails }
    func phonemes(forText text: String) throws -> [String] {
        if fails { throw NFKMLXError.unsupportedInput }
        return ["HH", "AH0", "L", "OW1"]
    }
}

final class NFKMLXVoiceBackendTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func smallVoice() -> NFKMLXVoice {
        var acoustic = NFKMLXFastSpeech2Configuration()
        acoustic.hiddenSize = 32
        acoustic.encoderLayers = 1
        acoustic.decoderLayers = 1
        acoustic.linearUnits = 64
        acoustic.durationChannels = 16
        acoustic.pitchChannels = 16
        acoustic.pitchLayers = 2
        acoustic.energyChannels = 16
        acoustic.postnetChannels = 16
        acoustic.postnetLayers = 2
        var vocoder = NFKMLXHiFiGANConfiguration()
        vocoder.initialChannels = 16
        vocoder.upsampleRates = [4, 4]
        vocoder.upsampleKernels = [8, 8]
        vocoder.resblockKernels = [3]
        vocoder.resblockDilations = [[1]]
        MLXRandom.seed(41)
        return NFKMLXVoice(acoustic: NFKMLXFastSpeech2.makeNet(acoustic), vocoder: NFKMLXHiFiGAN.makeNet(vocoder),
                           vocabulary: ["<unk>": 0, "HH": 1, "AH0": 2, "L": 3, "OW1": 4])
    }

    private func audio(_ result: NFKInferenceResult) throws -> NFKAudioAsset {
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        let url = try XCTUnwrap(asset.fileURL)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return asset
    }

    func testAPromptBecomesAWaveThroughTheCallersPhonemizer() throws {
        try requireMLXRuntime()
        let backend = NFKMLXFastSpeech2.voiceBackend(smallVoice(), phonemizer: NFKFixedPhonemizer())
        XCTAssertEqual(backend.backendIdentifier, NFKMLXFastSpeech2.voiceModelName)
        XCTAssertEqual(backend.supportedInputKeys, [NFKInputPrompt, NFKInputMessages])
        let entry = try XCTUnwrap(NFKMLXCatalogAudio.entries.first { $0.identifier == NFKMLXFastSpeech2.voiceModelName })
        XCTAssertEqual(backend.supportedParameterKeys, Set(entry.parameters.map(\.key)), "the catalog lists what the backend reads")
        let asset = try audio(backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                                                            parameters: [:])))
        XCTAssertEqual(asset.sampleRate, Double(NFKMLXVoice.sampleRate))
        XCTAssertGreaterThan(asset.durationSeconds, 0)
        XCTAssertEqual(NFKMLXWaveFile.read(try Data(contentsOf: try XCTUnwrap(asset.fileURL)))?.sampleRate,
                       NFKMLXVoice.sampleRate)
    }

    func testAFailingPhonemizerOrAMissingPromptFailsTheRequest() throws {
        try requireMLXRuntime()
        let failing = NFKMLXFastSpeech2.voiceBackend(smallVoice(), phonemizer: NFKFixedPhonemizer(fails: true))
        XCTAssertThrowsError(try failing.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                                                               parameters: [:])))
        let backend = NFKMLXFastSpeech2.voiceBackend(smallVoice(), phonemizer: NFKFixedPhonemizer())
        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [:], parameters: [:])))
    }

    func testASpokenSequenceEndsWithTheEndOfSequenceId() throws {
        try requireMLXRuntime()
        let base = smallVoice()
        let closed = NFKMLXVoice(acoustic: base.acoustic, vocoder: base.vocoder,
                                 vocabulary: ["<unk>": 0, "HH": 1, "AH0": 2, "L": 3, "OW1": 4, "<sos/eos>": 77])
        let spelled = NFKMLXVoice(acoustic: base.acoustic, vocoder: base.vocoder,
                                  vocabulary: ["<unk>": 0, "HH": 1, "AH0": 2, "L": 3, "OW1": 4, "END": 77])
        let hello = ["HH", "AH0", "L", "OW1"]
        XCTAssertEqual(closed.sequenceIdentifiers(for: hello), [1, 2, 3, 4, 77])
        XCTAssertEqual(base.sequenceIdentifiers(for: hello), [1, 2, 3, 4], "a vocabulary without the symbol adds nothing")
        XCTAssertEqual(closed.speak(phonemes: hello), spelled.speak(phonemes: hello + ["END"]),
                       "the acoustic model reads the phonemes and then id 77")
    }

    func testAG2PCheckpointLoadsThroughTheObjectiveCFactoryAndNamesTheVoicesSymbols() throws {
        try requireMLXRuntime()
        MLXRandom.seed(43)
        let trained = NFKMLXNeuralG2P()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("g2p-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try NFKMLXWeights.save(trained.model, to: url)

        let voice = smallVoice()
        let g2p = try NFKMLXFastSpeech2.g2p(weightsURL: url, voice: voice)
        let names = ["<unk>", "HH", "AH0", "L", "OW1"]
        let expected = trained.phonemes(for: "hello").map { id -> String in
            guard let index = Int(id), index < names.count else { return id }
            return names[index]
        }
        XCTAssertEqual(try g2p.phonemes(forText: "hello"), expected,
                       "the reloaded model decodes the saved one's ids into the voice's symbols")
    }

    func testTheHandChainedVoiceSpeaksThroughAnObjectiveCPhonemizer() throws {
        try requireMLXRuntime()
        MLXRandom.seed(47)
        let backend = try NFKMLXFastSpeech2.ttsBackend(phonemizer: NFKFixedPhonemizer(), acousticURL: nil, vocoderURL: nil,
                                                       symbols: ["<unk>", "HH", "AH0", "L", "OW1"])
        XCTAssertEqual(backend.backendIdentifier, "tts")
        let asset = try audio(backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                                                            parameters: [:])))
        XCTAssertEqual(asset.sampleRate, 22_050)
        XCTAssertGreaterThan(asset.durationSeconds, 0)

        let failing = try NFKMLXFastSpeech2.ttsBackend(phonemizer: NFKFixedPhonemizer(fails: true), acousticURL: nil,
                                                       vocoderURL: nil, symbols: ["<unk>"])
        XCTAssertThrowsError(try failing.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                                                               parameters: [:])))
    }

    // The release holds no phonemizer: a directory of its files alone reads the prompt as the vocabulary's
    // phoneme symbols and refuses text, naming the G2P checkpoint it would need.
    func testAReleaseWithoutAG2PCheckpointSpeaksItsPhonemeSymbols() throws {
        try requireMLXRuntime()
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("voice-release-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let voice = smallVoice()
        let backend = try NFKMLXFastSpeech2.releaseBackend(voice, directoryURL: directory)

        let spoken = try audio(backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: " HH AH0\nL OW1 "],
                                                                              parameters: [:])))
        let read = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: try XCTUnwrap(spoken.fileURL))))
        XCTAssertEqual(read.samples.count, voice.speak(phonemes: ["HH", "AH0", "L", "OW1"]).count)

        for prompt in ["hello", "HH AH0 <unk>"] {
            XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: prompt],
                                                                                   parameters: [:]))) { error in
                let message = (error as NSError).localizedDescription
                XCTAssertTrue(message.contains("g2p.safetensors"), message)
                XCTAssertTrue(message.contains("voiceBackendWithDirectoryURL:phonemizer:"), message)
            }
        }
    }

    /// A G2P at the release loader's configuration that reads any text as phoneme id 2 and ends. Every other
    /// parameter is zero, so its blocks add nothing and each step reads its last id's embedding plus its
    /// position. The first position
    /// normalizes to `edges`, which only id 2's row meets. Id 2's row then normalizes toward
    /// `alternating`, where the end id's larger row outscores it.
    private func oneSymbolG2P() -> NFKMLXNeuralG2P {
        let g2p = NFKMLXNeuralG2P()
        let state = g2p.model.configuration.state, vocabulary = g2p.model.configuration.phonemeVocab
        let edges = (0 ..< state).map { Float($0 < state / 2 ? -1 : 1) }
        let alternating = (0 ..< state).map { Float($0 % 2 == 0 ? 1 : -1) }
        var embedding = [Float](repeating: 0, count: vocabulary * state)
        for index in 0 ..< state {
            embedding[g2p.model.configuration.endToken * state + index] = 20 * alternating[index]
            embedding[2 * state + index] = edges[index] + 10 * alternating[index]
        }
        var parameters: [String: MLXArray] = [:]
        for (key, value) in g2p.model.parameters().flattened() {
            parameters[key] = MLXArray.zeros(value.shape, dtype: value.dtype)
        }
        parameters["phoneme_embedding.weight"] = MLXArray(embedding, [vocabulary, state])
        parameters["ln.weight"] = MLXArray.ones([state])
        g2p.model.update(parameters: ModuleParameters.unflattened(parameters.map { ($0.key, $0.value) }))
        eval(g2p.model)
        return g2p
    }

    // A G2P checkpoint beside the release phonemizes text.
    func testAReleaseWithAG2PCheckpointPhonemizesText() throws {
        try requireMLXRuntime()
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("voice-release-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        MLXRandom.seed(43)
        let trained = oneSymbolG2P()
        try NFKMLXWeights.save(trained.model, to: directory.appendingPathComponent("g2p.safetensors"))
        let voice = smallVoice()
        let names = ["<unk>", "HH", "AH0", "L", "OW1"]
        let symbols = trained.phonemes(for: "hello").map { id -> String in
            guard let index = Int(id), index < names.count else { return id }
            return names[index]
        }
        XCTAssertEqual(symbols, ["AH0"])

        let backend = try NFKMLXFastSpeech2.releaseBackend(voice, directoryURL: directory)
        let spoken = try audio(backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"], parameters: [:])))
        let read = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: try XCTUnwrap(spoken.fileURL))))
        XCTAssertEqual(read.samples.count, voice.speak(phonemes: symbols).count)
    }

    func testTheRegistryRefusesAMissingVoiceDirectory() throws {
        NFKMLXFastSpeech2.register()
        XCTAssertThrowsError(try NFKMLXModelRegistry.backend(named: NFKMLXFastSpeech2.voiceModelName, weightsURL: nil))
    }

    // The released espnet voice, both networks read out of its one combined checkpoint.
    func testTheReleasedCombinedCheckpointSpeaks() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let checkpoint = environment["IK_RAW_HIFIGAN_LJSPEECH_ESPNET"],
              let vocabulary = environment["IK_VOCAB_FASTSPEECH2"],
              FileManager.default.fileExists(atPath: checkpoint) else {
            throw XCTSkip("set IK_RAW_HIFIGAN_LJSPEECH_ESPNET (fastspeech2_conformer_with_hifigan) and IK_VOCAB_FASTSPEECH2")
        }
        let url = URL(fileURLWithPath: checkpoint)
        let backend = try NFKMLXFastSpeech2.voiceBackend(acousticURL: url, vocoderURL: url,
                                                         vocabularyURL: URL(fileURLWithPath: vocabulary),
                                                         phonemizer: NFKFixedPhonemizer())
        let asset = try audio(backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "hello"],
                                                                            parameters: [:])))
        XCTAssertGreaterThan(asset.durationSeconds, 0.1)
    }
}
