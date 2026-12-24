//
//  NFKMLXQwen3TTSModel.swift
//  InferKitMLX
//
//  A loaded Qwen3-TTS release: the prompt the reference's `generate` assembles for each task, the
//  talker's frame loop with the code predictor, and the decode through the 12 Hz codec.
//

import Foundation
import InferKit
import MLX
import MLXNN

/// How Qwen3-TTS samples its codes. The defaults are the releases' `generation_config.json`.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXQwen3TTSGenerationOptions: Sendable {
    /// Samples the first codebook; greedy where false.
    public var sampling = true
    public var temperature: Float = 0.9
    public var topK = 50
    public var topP: Float = 1.0
    /// Applied to the first codebook over the codes generated so far.
    public var repetitionPenalty: Float = 1.05
    /// The first codes the talker samples, the end marker included.
    public var maximumTokens = 8192
    /// Samples the other codebooks; greedy where false.
    public var predictorSampling = true
    public var predictorTemperature: Float = 0.9
    public var predictorTopK = 50
    public var predictorTopP: Float = 1.0
    /// Seeds the sampler; nil draws a seed.
    public var seed: UInt64?

    public init() {}

    /// The options a release's `generation_config.json` states over the defaults.
    public static func options(contentsOf url: URL) -> NFKMLXQwen3TTSGenerationOptions {
        var options = NFKMLXQwen3TTSGenerationOptions()
        guard let data = try? Data(contentsOf: url),
              let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { return options }
        func float(_ key: String) -> Float? { (json[key] as? NSNumber)?.floatValue }
        func int(_ key: String) -> Int? { (json[key] as? NSNumber)?.intValue }
        options.sampling = (json["do_sample"] as? Bool) ?? options.sampling
        options.temperature = float("temperature") ?? options.temperature
        options.topK = int("top_k") ?? options.topK
        options.topP = float("top_p") ?? options.topP
        options.repetitionPenalty = float("repetition_penalty") ?? options.repetitionPenalty
        options.maximumTokens = int("max_new_tokens") ?? options.maximumTokens
        options.predictorSampling = (json["subtalker_dosample"] as? Bool) ?? options.predictorSampling
        options.predictorTemperature = float("subtalker_temperature") ?? options.predictorTemperature
        options.predictorTopK = int("subtalker_top_k") ?? options.predictorTopK
        options.predictorTopP = float("subtalker_top_p") ?? options.predictorTopP
        return options
    }
}

/// A voice cloned from a reference clip: its x-vector, and for in-context cloning its codes and transcript.
/// Introduced in InferKit 0.4.0.
public struct NFKMLXQwen3TTSVoice: @unchecked Sendable {
    /// The speaker encoder's output `[width]`.
    public var embedding: MLXArray
    /// The clip's codes `[frames, 16]`, nil for an x-vector-only voice.
    public var codes: MLXArray?
    /// The clip's transcript, nil for an x-vector-only voice.
    public var transcript: String?

    public init(embedding: MLXArray, codes: MLXArray? = nil, transcript: String? = nil) {
        self.embedding = embedding
        self.codes = codes
        self.transcript = transcript
    }
}

/// The talker's input for one utterance: the prefill `[1, L, hidden]`, and the text rows `[1, N, hidden]`
/// the frames add in turn before the pad row takes over.
public struct NFKMLXQwen3TTSPrompt: @unchecked Sendable {
    public var prefill: MLXArray
    public var trailing: MLXArray
    public var pad: MLXArray
}

/// The sampling chain transformers runs for the reference: repetition penalty, the minimum length, the
/// suppressed ids, temperature, top-k, then top-p, on float32 logits.
struct NFKMLXQwen3TTSSampler {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func nextUniform() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= z >> 31
        return Double(z >> 11) / Double(1 << 53)
    }

    /// The logits after every processor, `-inf` where an id is ruled out.
    static func processed(_ logits: [Float], history: [Int32], repetitionPenalty: Float, blocked: Set<Int>,
                          temperature: Float?, topK: Int, topP: Float) -> [Float] {
        var values = logits
        if repetitionPenalty != 1 {
            for id in Set(history.map(Int.init)) where id < values.count {
                values[id] = values[id] < 0 ? values[id] * repetitionPenalty : values[id] / repetitionPenalty
            }
        }
        for id in blocked where id < values.count { values[id] = -.infinity }
        guard let temperature else { return values }
        values = values.map { $0 / temperature }
        if topK > 0, topK < values.count {
            let threshold = values.sorted(by: >)[topK - 1]
            values = values.map { $0 < threshold ? -.infinity : $0 }
        }
        if topP < 1 {
            let order = values.indices.sorted { values[$0] < values[$1] }
            let peak = values.max() ?? 0
            let weights = order.map { exp(Double(values[$0] - peak)) }
            let total = weights.reduce(0, +)
            var cumulative = 0.0
            for (rank, index) in order.enumerated() {
                cumulative += weights[rank] / total
                if cumulative <= Double(1 - topP), rank < order.count - 1 { values[index] = -.infinity }
            }
        }
        return values
    }

    /// The id drawn from `values`, or the first maximum where `sampling` is false.
    mutating func draw(_ values: [Float], sampling: Bool) -> Int32 {
        if !sampling {
            var best = 0
            for index in values.indices where values[index] > values[best] { best = index }
            return Int32(best)
        }
        let peak = values.max() ?? 0
        let weights = values.map { $0 == -.infinity ? 0 : exp(Double($0 - peak)) }
        let target = nextUniform() * weights.reduce(0, +)
        var cumulative = 0.0
        for (index, weight) in weights.enumerated() where weight > 0 {
            cumulative += weight
            if cumulative > target { return Int32(index) }
        }
        return Int32(weights.lastIndex { $0 > 0 } ?? 0)
    }
}

/// A loaded Qwen3-TTS release: the network, the 12 Hz codec, the text tokenizer, and the release's
/// sampling defaults. Introduced in InferKit 0.4.0.
@objc(NFKMLXQwen3TTS)
public final class NFKMLXQwen3TTS: NSObject, @unchecked Sendable {
    /// The talker, its code predictor, and the Base releases' speaker encoder.
    public let net: NFKMLXQwen3TTSNet
    /// The 12 Hz speech tokenizer.
    public let codec: NFKMLXQwen3TTSCodec
    /// The release's sampling defaults.
    public let defaultOptions: NFKMLXQwen3TTSGenerationOptions
    let tokenizer: NFKTokenizer?

    /// The release's task.
    @objc public var variant: NFKMLXQwen3TTSVariant { net.configuration.variant }
    /// The output sample rate.
    @objc public var sampleRate: Int { codec.sampleRate }
    /// The speaker names a CustomVoice release offers.
    @objc public var speakerNames: [String] { net.configuration.speakers.keys.sorted() }
    /// The language names the release accepts besides `auto`.
    @objc public var languageNames: [String] { net.configuration.languages.keys.filter { !$0.contains("dialect") }.sorted() }

    init(net: NFKMLXQwen3TTSNet, codec: NFKMLXQwen3TTSCodec, tokenizer: NFKTokenizer?,
         defaultOptions: NFKMLXQwen3TTSGenerationOptions) {
        self.net = net
        self.codec = codec
        self.tokenizer = tokenizer
        self.defaultOptions = defaultOptions
        super.init()
    }

    /// Loads a release directory: `config.json`, `model.safetensors`, the tokenizer files,
    /// `generation_config.json`, and `speech_tokenizer/`. The talker and the speaker encoder load at
    /// `precision`; the codec loads at float32, as stored. Introduced in InferKit 0.4.0.
    /// The network of a release directory, or of one ``saveCustomVoice(_:speakerName:speaker:baseDirectoryURL:to:)``
    /// writes: `config.json` and `model.safetensors` at `precision`, without the speech tokenizer or the text
    /// tokenizer. A directory without a configuration's weights is refused. Introduced in InferKit 0.4.0.
    public static func network(directoryURL: URL, precision: NFKMLXWeightPrecision = .checkpoint) throws -> NFKMLXQwen3TTSNet {
        let configuration = try NFKMLXQwen3TTSConfiguration.configuration(
            contentsOf: directoryURL.appendingPathComponent("config.json"))
        let net = NFKMLXQwen3TTSNet(configuration)
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: directoryURL.appendingPathComponent("model.safetensors"))
        let converted = Dictionary(uniqueKeysWithValues: NFKMLXWeights.converted(
            checkpoint.arrays.map { ($0.key, $0.value) }, to: precision))
        try NFKMLXWeights.apply(NFKMLXQwen3TTSNet.sanitized(converted), to: net)
        eval(net)
        return net
    }

    public static func load(directoryURL: URL, precision: NFKMLXWeightPrecision = .checkpoint) throws -> NFKMLXQwen3TTS {
        let net = try network(directoryURL: directoryURL, precision: precision)
        let codec = try NFKMLXQwen3TTSCodec.load(directoryURL: directoryURL.appendingPathComponent("speech_tokenizer"))
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: directoryURL) else {
            throw NFKMLXError.weightsMismatch("the Qwen3-TTS release carries no readable tokenizer")
        }
        return NFKMLXQwen3TTS(net: net, codec: codec, tokenizer: tokenizer,
                              defaultOptions: .options(contentsOf: directoryURL.appendingPathComponent("generation_config.json")))
    }

    // MARK: Text

    /// The ids of `string` as the reference's tokenizer reads it, special tokens included.
    func encode(_ string: String) throws -> [Int32] {
        guard let tokenizer else { throw NFKMLXError.unsupportedConfiguration("this Qwen3-TTS model has no tokenizer") }
        return tokenizer.encode(string).map { Int32(truncating: $0) }
    }

    /// The assistant turn the reference wraps `text` in, split as it slices it: the three role ids, and
    /// the text's own ids.
    func assistantTokens(_ text: String) throws -> (role: [Int32], text: [Int32]) {
        let ids = try encode("<|im_start|>assistant\n\(text)<|im_end|>\n<|im_start|>assistant\n")
        guard ids.count > 8 else { return (Array(ids.prefix(3)), []) }
        return (Array(ids[0 ..< 3]), Array(ids[3 ..< ids.count - 5]))
    }

    /// The ids of a reference transcript inside its assistant turn.
    func referenceTokens(_ text: String) throws -> [Int32] {
        let ids = try encode("<|im_start|>assistant\n\(text)<|im_end|>\n")
        return Array(ids[3 ..< ids.count - 2])
    }

    /// The ids of an instruction inside its user turn, markers included.
    func instructionTokens(_ text: String) throws -> [Int32] {
        try encode("<|im_start|>user\n\(text)<|im_end|>\n")
    }

    // MARK: Prompt

    /// The talker's input for `text`, as the reference's `generate` assembles it.
    ///
    /// - Parameters:
    ///   - text: the words to speak.
    ///   - language: a key of the release's languages, or `auto`.
    ///   - speaker: a CustomVoice speaker's name.
    ///   - instruction: a description of the voice or the delivery. A release that does not read one
    ///     (``NFKMLXQwen3TTSConfiguration/readsInstruction``) ignores it, as the reference's wrapper does.
    ///   - voice: a Base release's cloned voice; with codes and a transcript the clip enters in context.
    ///   - nonStreaming: feeds the whole text before the first frame. The text otherwise enters one token
    ///     per frame. The reference defaults to false for a cloned voice and true otherwise.
    public func prompt(text: String, language: String = "auto", speaker: String? = nil, instruction: String? = nil,
                       voice: NFKMLXQwen3TTSVoice? = nil, nonStreaming: Bool) throws -> NFKMLXQwen3TTSPrompt {
        let (role, tokens) = try assistantTokens(text)
        return try net.prompt(role: role, tokens: tokens, language: language, speaker: speaker,
                          instruction: try instruction.flatMap {
                              $0.isEmpty || !net.configuration.readsInstruction ? nil : try instructionTokens($0)
                          },
                          voice: voice, reference: try voice?.transcript.map { try referenceTokens($0) },
                          nonStreaming: nonStreaming)
    }

    // MARK: Voices and audio

    /// A cloned voice from a 24 kHz clip: its x-vector, and with a transcript its codes for in-context
    /// cloning. Introduced in InferKit 0.4.0.
    public func voice(samples: [Float], transcript: String?) throws -> NFKMLXQwen3TTSVoice {
        let embedding = try net.speakerEmbedding(samples: samples)
        guard let transcript, !transcript.isEmpty else { return NFKMLXQwen3TTSVoice(embedding: embedding) }
        let codes = codec.encoder(MLXArray(samples).reshaped([1, -1]))[0].transposed(1, 0).asType(.int32)
        return NFKMLXQwen3TTSVoice(embedding: embedding, codes: codes, transcript: transcript)
    }

    /// The waveform `[samples]` of `frames`, decoded in the reference's chunks. A voice cloned in context
    /// decodes after its clip's codes and drops the clip's share of the samples, as the reference does.
    public func waveform(frames: [[Int32]], voice: NFKMLXQwen3TTSVoice? = nil) -> MLXArray {
        guard !frames.isEmpty else { return MLXArray.zeros([0]) }
        var codes = MLXArray(frames.flatMap { $0 }).reshaped([frames.count, -1])
        let referenceFrames = voice?.codes?.dim(0) ?? 0
        if let reference = voice?.codes, voice?.transcript != nil {
            codes = concatenated([reference.asType(.int32), codes], axis: 0)
        }
        let samples = codec.decoder.chunkedDecode(codes.transposed(1, 0).expandedDimensions(axis: 0))[0]
        guard referenceFrames > 0, voice?.transcript != nil else { return samples }
        let cut = Int(Double(referenceFrames) / Double(codes.dim(0)) * Double(samples.dim(0)))
        return samples[cut...]
    }

    /// Speaks `text` and returns 24 kHz samples. Introduced in InferKit 0.4.0.
    public func synthesize(text: String, language: String = "auto", speaker: String? = nil, instruction: String? = nil,
                           voice: NFKMLXQwen3TTSVoice? = nil, nonStreaming: Bool? = nil,
                           options: NFKMLXQwen3TTSGenerationOptions? = nil,
                           onFrame: (([Int32]) -> Bool)? = nil) throws -> MLXArray {
        try speech(text: text, language: language, speaker: speaker, instruction: instruction, voice: voice,
                   nonStreaming: nonStreaming, options: options, onFrame: onFrame).waveform
    }

    /// ``synthesize(text:language:speaker:instruction:voice:nonStreaming:options:onFrame:)``, and whether the
    /// talker ran to its `maximumTokens` without its end marker.
    func speech(text: String, language: String, speaker: String?, instruction: String?, voice: NFKMLXQwen3TTSVoice?,
                nonStreaming: Bool?, options: NFKMLXQwen3TTSGenerationOptions?,
                onFrame: (([Int32]) -> Bool)? = nil) throws -> (waveform: MLXArray, reachedLimit: Bool) {
        let prompt = try self.prompt(text: text, language: language, speaker: speaker, instruction: instruction,
                                     voice: voice, nonStreaming: nonStreaming ?? (voice == nil))
        let (frames, reachedLimit) = net.frames(prompt, options: options ?? defaultOptions, onFrame: onFrame)
        return (waveform(frames: frames, voice: voice), reachedLimit)
    }
}

extension NFKMLXQwen3TTSNet {
    /// The talker's input as the reference's `generate` assembles it, over token ids: the assistant role's
    /// three ids, the text's, the instruction's whole user turn, and the reference transcript's.
    /// ``NFKMLXQwen3TTS/prompt(text:language:speaker:instruction:voice:nonStreaming:)`` tokenizes them.
    /// Introduced in InferKit 0.4.0.
    public func prompt(role: [Int32], tokens: [Int32], language: String, speaker: String?, instruction: [Int32]?,
                voice: NFKMLXQwen3TTSVoice?, reference: [Int32]?, nonStreaming: Bool) throws -> NFKMLXQwen3TTSPrompt {
        let c = configuration
        let talker = talker
        guard !tokens.isEmpty else { throw NFKMLXError.unsupportedConfiguration("Qwen3-TTS needs text to speak") }
        let markers = talker.text([c.ttsBosToken, c.ttsEosToken, c.ttsPadToken])
        let (ttsBos, ttsEos, ttsPad) = (markers[0..., 0 ..< 1], markers[0..., 1 ..< 2], markers[0..., 2 ..< 3])

        var speakerRow: MLXArray?
        var languageId: Int32?
        let languageKey = language.lowercased()
        if languageKey != "auto" {
            guard let id = c.languages[languageKey] else {
                throw NFKMLXError.unsupportedConfiguration("Qwen3-TTS has no language \(language)")
            }
            languageId = id
        }
        if let voice {
            speakerRow = voice.embedding.reshaped([1, 1, -1]).asType(markers.dtype)
        } else if let speaker, !speaker.isEmpty {
            guard let id = c.speakers[speaker.lowercased()] else {
                throw NFKMLXError.unsupportedConfiguration("Qwen3-TTS has no speaker \(speaker)")
            }
            speakerRow = talker.codec([id])
            if languageKey == "chinese" || languageKey == "auto", let dialect = c.speakerDialects[speaker.lowercased()],
               let id = c.languages[dialect] {
                languageId = id
            }
        }
        let tags = languageId.map { [c.codecThink, c.codecThinkBos, $0, c.codecThinkEos] }
            ?? [c.codecNoThink, c.codecThinkBos, c.codecThinkEos]
        var codecRows = [talker.codec(tags)]
        if let speakerRow { codecRows.append(speakerRow) }
        codecRows.append(talker.codec([c.codecPad, c.codecBos]))
        let codecPrefix = concatenated(codecRows, axis: 1)
        let prefixLength = codecPrefix.dim(1)

        var parts = [MLXArray]()
        if let instruction, !instruction.isEmpty {
            parts.append(talker.text(instruction))
        }
        parts.append(talker.text(role))
        let textPrefix = concatenated([repeated(ttsPad, count: prefixLength - 2, axis: 1), ttsBos], axis: 1)
        parts.append(textPrefix + codecPrefix[0..., 0 ..< (prefixLength - 1)])
        let bos = codecPrefix[0..., (prefixLength - 1)...]

        var trailing: MLXArray
        if let voice, let codes = voice.codes, let reference {
            let text = concatenated([talker.text(reference + tokens), ttsEos], axis: 1)
            let frames = (0 ..< codes.dim(0)).map { index in
                talker.frame(codes[index].asArray(Int32.self))
            }
            let codec = concatenated([talker.codec([c.codecBos])] + frames, axis: 1)
            let (textLength, codecLength) = (text.dim(1), codec.dim(1))
            if nonStreaming {
                parts.append(text + talker.codec(Array(repeating: c.codecPad, count: textLength)))
                parts.append(codec + ttsPad)
                trailing = ttsPad
            } else if textLength > codecLength {
                parts.append(text[0..., 0 ..< codecLength] + codec)
                trailing = text[0..., codecLength...]
            } else {
                let filled = concatenated([text, repeated(ttsPad, count: codecLength - textLength, axis: 1)], axis: 1)
                parts.append(filled + codec)
                trailing = ttsPad
            }
        } else if nonStreaming {
            let text = concatenated([talker.text(tokens), ttsEos], axis: 1)
            parts.append(text + talker.codec(Array(repeating: c.codecPad, count: tokens.count + 1)))
            parts.append(ttsPad + bos)
            trailing = ttsPad
        } else {
            parts.append(talker.text([tokens[0]]) + bos)
            trailing = tokens.count > 1
                ? concatenated([talker.text(Array(tokens.dropFirst())), ttsEos], axis: 1) : ttsEos
        }
        return NFKMLXQwen3TTSPrompt(prefill: concatenated(parts, axis: 1), trailing: trailing, pad: ttsPad)
    }

    // MARK: Generation

    /// The codes of one utterance `[frames, 16]`, sampled frame by frame until the end marker.
    ///
    /// `onFrame` receives each frame's codes as it is made and stops the loop by returning false.
    public func generateCodes(_ prompt: NFKMLXQwen3TTSPrompt, options: NFKMLXQwen3TTSGenerationOptions,
                              onFrame: (([Int32]) -> Bool)? = nil) -> [[Int32]] {
        frames(prompt, options: options, onFrame: onFrame).frames
    }

    /// ``generateCodes(_:options:onFrame:)``, and whether the talker drew its `maximumTokens` first codes
    /// without the end marker among them.
    func frames(_ prompt: NFKMLXQwen3TTSPrompt, options: NFKMLXQwen3TTSGenerationOptions,
                onFrame: (([Int32]) -> Bool)? = nil) -> (frames: [[Int32]], reachedLimit: Bool) {
        let c = configuration
        let talker = talker
        var sampler = NFKMLXQwen3TTSSampler(seed: options.seed ?? UInt64.random(in: 0 ... UInt64.max))
        let cache = NFKMLXKeyValueCache(layerCount: c.talker.layerCount)
        var hidden = talker.hidden(prompt.prefill, cache: cache)
        hidden = hidden[0..., (hidden.dim(1) - 1)...]
        let suppressed = Set((c.talker.vocabularySize - 1024 ..< c.talker.vocabularySize).filter { $0 != Int(c.codecEos) })
        var history = [Int32]()
        var frames = [[Int32]]()
        var reachedLimit = false
        while true {
            let logits = talker.codecHead(hidden).asType(.float32).reshaped([-1]).asArray(Float.self)
            var blocked = suppressed
            if history.count < 2 { blocked.insert(Int(c.codecEos)) }
            let values = NFKMLXQwen3TTSSampler.processed(
                logits, history: history, repetitionPenalty: options.repetitionPenalty, blocked: blocked,
                temperature: options.sampling ? options.temperature : nil, topK: options.topK, topP: options.topP)
            let first = sampler.draw(values, sampling: options.sampling)
            history.append(first)
            if first == c.codecEos { break }
            if history.count >= options.maximumTokens {
                reachedLimit = true
                break
            }
            let frame = [first] + predictedCodes(hidden: hidden, first: first, options: options, sampler: &sampler)
            frames.append(frame)
            if let onFrame, !onFrame(frame) { break }
            let step = frames.count - 1
            let text = step < prompt.trailing.dim(1) ? prompt.trailing[0..., step ..< (step + 1)] : prompt.pad
            hidden = talker.hidden(talker.frame(frame) + text, cache: cache)
        }
        return (frames, reachedLimit)
    }

    /// The fifteen codes the code predictor draws after `first` from the talker's hidden state `[1, 1, hidden]`.
    func predictedCodes(hidden: MLXArray, first: Int32, options: NFKMLXQwen3TTSGenerationOptions,
                        sampler: inout NFKMLXQwen3TTSSampler) -> [Int32] {
        let predictor = talker.codePredictor
        let cache = NFKMLXKeyValueCache(layerCount: predictor.configuration.layerCount)
        var state = predictor.hidden(concatenated([hidden, talker.codec([first])], axis: 1), cache: cache)
        var codes = [Int32]()
        for head in 0 ..< predictor.heads.count {
            let last = state[0..., (state.dim(1) - 1)...]
            let logits = predictor.heads[head](last).asType(.float32).reshaped([-1]).asArray(Float.self)
            let values = NFKMLXQwen3TTSSampler.processed(
                logits, history: [], repetitionPenalty: 1, blocked: [],
                temperature: options.predictorSampling ? options.predictorTemperature : nil,
                topK: options.predictorTopK, topP: options.predictorTopP)
            let code = sampler.draw(values, sampling: options.predictorSampling)
            codes.append(code)
            if head < predictor.heads.count - 1 {
                state = predictor.hidden(predictor.model.codecEmbeddings[head](MLXArray([code]).reshaped([1, 1])),
                                         cache: cache)
            }
        }
        return codes
    }

    // MARK: Teacher forcing

    /// The talker's first-codebook logits `[frames + 1, 3072]` over `frames` (each `[16]`) fed in turn,
    /// one row per sampling step, the last after the final frame.
    public func talkerLogits(_ prompt: NFKMLXQwen3TTSPrompt, frames: [[Int32]]) -> MLXArray {
        let talker = talker
        var inputs = [prompt.prefill]
        for (step, frame) in frames.enumerated() {
            let text = step < prompt.trailing.dim(1) ? prompt.trailing[0..., step ..< (step + 1)] : prompt.pad
            inputs.append(talker.frame(frame) + text)
        }
        let hidden = talker.hidden(concatenated(inputs, axis: 1), cache: nil)
        let rows = hidden[0, (prompt.prefill.dim(1) - 1)...]
        return talker.codecHead(rows)
    }

    /// The talker's post-norm hidden state that emits each frame's first code, `[frames, hidden]`.
    public func emittingHidden(_ prompt: NFKMLXQwen3TTSPrompt, frames: [[Int32]]) -> MLXArray {
        let talker = talker
        var inputs = [prompt.prefill]
        for (step, frame) in frames.dropLast().enumerated() {
            let text = step < prompt.trailing.dim(1) ? prompt.trailing[0..., step ..< (step + 1)] : prompt.pad
            inputs.append(talker.frame(frame) + text)
        }
        let hidden = talker.hidden(concatenated(inputs, axis: 1), cache: nil)
        return hidden[0, (prompt.prefill.dim(1) - 1)...]
    }

    /// The code predictor's logits `[frames, 15, 2048]` for each frame's codebooks 1…15, given the
    /// emitting hidden states `[frames, hidden]` and the frames' codes.
    public func predictorLogits(hidden: MLXArray, frames: [[Int32]]) -> MLXArray {
        predictorLogits(hidden: hidden, codes: MLXArray(frames.flatMap { $0 }).reshaped([frames.count, -1]))
    }

    /// The x-vector of `samples` at 24 kHz. Introduced in InferKit 0.4.0.
    public func speakerEmbedding(samples: [Float]) throws -> MLXArray {
        guard let encoder = speakerEncoder else {
            throw NFKMLXError.unsupportedConfiguration("only a Base release clones a voice")
        }
        let mel = NFKMLXQwen3TTSSpeakerMel.features(samples).expandedDimensions(axis: 0)
        let dtype = encoder.output.weight.dtype
        return encoder(mel.asType(dtype))[0]
    }
}
