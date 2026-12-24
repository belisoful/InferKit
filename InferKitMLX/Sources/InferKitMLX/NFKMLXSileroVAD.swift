//
//  NFKMLXSileroVAD.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXNN

// Voice activity detection marks where speech occurs in an audio clip. This is Silero VAD v6: a learned
// STFT front end, a four-layer convolutional encoder, and a single-layer LSTM decoder that scores one
// speech probability per 512-sample chunk (32 ms at 16 kHz). The chunks become spans as the reference's
// `get_speech_timestamps` builds them. The result is an NSArray<NFKAudioSegment *> under NFKOutputSegments.
//
// The model streams: each chunk carries a 64-sample look-back context from the previous chunk (so the
// STFT has proper support at the chunk boundary), and the LSTM state threads across chunks. A whole clip
// runs as one pass, the chunks laid out along the LSTM's sequence axis, which carries the state exactly
// as a chunk-by-chunk stream would. Tensors flow as `[chunks, length, channels]` (MLX's NLC).
//
// v6 differs from v5 in the STFT padding alone: v5 pads the 576-sample input symmetrically by 128 and
// then drops the first transform frame; v6 pads the right by 64, which lands four frames directly with no
// drop. The rest of the architecture — encoder widths, LSTM, decoder — is shared.
//
// The reference (snakers4/silero-vad) keeps its weights under `_model.*`; this port names them, and
// `NFKMLXSileroVAD.remapReferenceKey` maps between the two.

/// Silero VAD dimensions and thresholds. The defaults are the released 16 kHz v6 model.
public struct NFKMLXSileroVADConfiguration: Sendable {
    public var sampleRate: Int
    /// The STFT window length, `sampleRate / 62.5`. 256 at 16 kHz.
    public var filterLength: Int
    /// The STFT hop, `filterLength / 2`.
    public var hopLength: Int
    /// The chunk the model scores, `filterLength * 2`. 512 at 16 kHz (32 ms).
    public var numSamples: Int
    /// The look-back prepended to each chunk, `filterLength / 4`. 64 at 16 kHz.
    public var contextSamples: Int
    /// The right reflection pad the v6 STFT applies to each `context + chunk` input. Equal to
    /// `contextSamples` for the released model, held separately because it is the v5/v6 difference.
    public var stftPadRight: Int
    public var hidden: Int
    public var threshold: Float
    /// The probability under which a chunk counts as silence inside a speech span, the reference's
    /// `neg_threshold`. Nil is the reference's default: 0.15 under the speech threshold, and at least 0.01.
    /// Introduced in InferKit 0.4.0.
    public var exitThreshold: Float? = nil
    /// A span no longer than this is dropped (`min_speech_duration_ms`, 250). Introduced in InferKit 0.4.0.
    public var minimumSpeechSeconds: Double = 0.25
    /// The silence that ends a span (`min_silence_duration_ms`, 100). Introduced in InferKit 0.4.0.
    public var minimumSilenceSeconds: Double = 0.1
    /// What each span grows by on both sides (`speech_pad_ms`, 30). Introduced in InferKit 0.4.0.
    public var speechPadSeconds: Double = 0.03

    public init(sampleRate: Int = 16000, filterLength: Int = 256, hopLength: Int = 128,
                numSamples: Int = 512, contextSamples: Int = 64, stftPadRight: Int = 64,
                hidden: Int = 128, threshold: Float = 0.5) {
        self.sampleRate = sampleRate
        self.filterLength = filterLength
        self.hopLength = hopLength
        self.numSamples = numSamples
        self.contextSamples = contextSamples
        self.stftPadRight = stftPadRight
        self.hidden = hidden
        self.threshold = threshold
    }

    /// The released 16 kHz Silero VAD v6.
    public static let v6 = NFKMLXSileroVADConfiguration()

    /// `[chunks]` size the STFT magnitude carries per chunk: `(context + chunk + padRight - filter) / hop + 1`.
    var framesPerChunk: Int {
        (contextSamples + numSamples + stftPadRight - filterLength) / hopLength + 1
    }

    /// The number of features the STFT magnitude produces, `hopLength + 1`.
    var featureSize: Int { hopLength + 1 }
    /// The real/imaginary split point of the transform's `filterLength + 2` channels.
    var cutoff: Int { filterLength / 2 + 1 }
    /// The seconds one scored chunk spans.
    var chunkSeconds: Double { Double(numSamples) / Double(sampleRate) }
}

/// The learned STFT and convolutional encoder. The STFT basis is a stored checkpoint tensor, so it is a
/// (non-trained) convolution here rather than a computed constant.
final class NFKSileroEncoder: Module {
    @ModuleInfo(key: "stft") var stft: Conv1d
    @ModuleInfo(key: "conv1") var conv1: Conv1d
    @ModuleInfo(key: "conv2") var conv2: Conv1d
    @ModuleInfo(key: "conv3") var conv3: Conv1d
    @ModuleInfo(key: "conv4") var conv4: Conv1d

    let cutoff: Int

    init(_ c: NFKMLXSileroVADConfiguration) {
        cutoff = c.cutoff
        _stft.wrappedValue = Conv1d(inputChannels: 1, outputChannels: c.filterLength + 2,
                                    kernelSize: c.filterLength, stride: c.hopLength, bias: false)
        _conv1.wrappedValue = Conv1d(inputChannels: c.featureSize, outputChannels: 128, kernelSize: 3, padding: 1)
        _conv2.wrappedValue = Conv1d(inputChannels: 128, outputChannels: 64, kernelSize: 3, stride: 2, padding: 1)
        _conv3.wrappedValue = Conv1d(inputChannels: 64, outputChannels: 64, kernelSize: 3, stride: 2, padding: 1)
        _conv4.wrappedValue = Conv1d(inputChannels: 64, outputChannels: 128, kernelSize: 3, padding: 1)
    }

    /// `[chunks, samples, 1]` → per-chunk encoder features `[chunks, 1, 128]`.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let transform = stft(x)                                  // [chunks, frames, filter + 2]
        let real = transform[0..., 0..., 0 ..< cutoff]           // [chunks, frames, cutoff]
        let imag = transform[0..., 0..., cutoff ..< (2 * cutoff)]
        var f = sqrt(real * real + imag * imag)                  // magnitude, [chunks, frames, features]
        f = relu(conv1(f))
        f = relu(conv2(f))
        f = relu(conv3(f))
        f = relu(conv4(f))
        return f                                                 // [chunks, 1, 128]
    }
}

/// The LSTM decoder scoring one speech probability per chunk. The reference drops the LSTM output at 0.1
/// before its activation while training.
final class NFKSileroDecoder: Module {
    @ModuleInfo(key: "rnn") var rnn: LSTM
    @ModuleInfo(key: "final") var final: Conv1d

    init(_ c: NFKMLXSileroVADConfiguration) {
        _rnn.wrappedValue = LSTM(inputSize: c.hidden, hiddenSize: c.hidden)
        _final.wrappedValue = Conv1d(inputChannels: c.hidden, outputChannels: 1, kernelSize: 1)
    }

    /// Encoder features `[chunks, 1, hidden]` → speech probability per chunk `[chunks]`. The chunks are
    /// the LSTM's sequence axis (batch one), which threads the recurrent state across them.
    func callAsFunction(_ feats: MLXArray) -> MLXArray {
        callAsFunction(feats, hidden: nil, cell: nil).probabilities
    }

    /// The same scoring from a carried LSTM state, returning the state after the last chunk.
    func callAsFunction(_ feats: MLXArray, hidden: MLXArray?, cell: MLXArray?)
        -> (probabilities: MLXArray, hidden: MLXArray, cell: MLXArray) {
        let sequence = feats.reshaped([1, feats.shape[0], feats.shape[2]])   // [1, chunks, hidden]
        let (states, cells) = rnn(sequence, hidden: hidden, cell: cell)      // [1, chunks, hidden] each
        let dropped = NFKDropout.apply(states, rate: 0.1, active: training)
        let logits = final(relu(dropped))                                     // [1, chunks, 1]
        let last = feats.shape[0] - 1
        return (sigmoid(logits).reshaped([-1]), states[0..., last, 0...], cells[0..., last, 0...])
    }
}

/// The Silero VAD network: the STFT encoder and the LSTM decoder, plus the chunking and span extraction.
///
/// Introduced as public in InferKit 0.4.0, for fine-tuning.
public final class NFKMLXSileroVADNet: Module {
    @ModuleInfo(key: "encoder") var encoder: NFKSileroEncoder
    @ModuleInfo(key: "decoder") var decoder: NFKSileroDecoder

    let configuration: NFKMLXSileroVADConfiguration

    init(_ c: NFKMLXSileroVADConfiguration) {
        configuration = c
        _encoder.wrappedValue = NFKSileroEncoder(c)
        _decoder.wrappedValue = NFKSileroDecoder(c)
        super.init()
        // A module starts in training mode, which would drop decoder features at inference; the
        // trainer switches training on for a run and restores this.
        train(false)
    }

    /// Speech probability per 512-sample chunk for a mono waveform.
    func speechProbabilities(_ samples: [Float], sampleRate: Int) -> [Float] {
        let matched = NFKMLXAudioRate.matched(samples, from: sampleRate, to: configuration.sampleRate)
        guard !matched.isEmpty else { return [] }
        let input = Self.chunkedInput(matched, configuration)
        let probabilities = decoder(encoder(input))
        eval(probabilities)
        return probabilities.asArray(Float.self)
    }

    /// Builds the model input `[chunks, context + chunk + padRight, 1]` from a mono clip: the clip is
    /// padded to a whole number of chunks, each chunk is prefixed with the previous chunk's final
    /// `contextSamples` (the first chunk with `leading`, a stream's carried context, else zeros), and each
    /// `context + chunk` row is right-reflected by `stftPadRight`, reproducing the reference's per-row
    /// `ReflectionPad1d`.
    static func chunkedInput(_ samples: [Float], _ c: NFKMLXSileroVADConfiguration,
                             context leading: [Float]? = nil) -> MLXArray {
        let num = c.numSamples, ctx = c.contextSamples, pad = c.stftPadRight
        var signal = samples
        let remainder = signal.count % num
        if remainder != 0 {
            signal += [Float](repeating: 0, count: num - remainder)
        }
        let chunks = signal.count / num
        let rowIn = ctx + num                                   // context + chunk, before the STFT pad
        let rowOut = rowIn + pad

        var data = [Float](repeating: 0, count: chunks * rowOut)
        for chunk in 0 ..< chunks {
            let base = chunk * rowOut
            // The look-back context: the previous chunk's final `ctx` samples, zeros for the first chunk.
            if chunk > 0 {
                let prevTail = (chunk - 1) * num + (num - ctx)
                for i in 0 ..< ctx {
                    data[base + i] = signal[prevTail + i]
                }
            } else if let leading {
                for i in 0 ..< ctx {
                    data[base + i] = leading[i]
                }
            }
            // The chunk itself.
            let chunkStart = chunk * num
            for i in 0 ..< num {
                data[base + ctx + i] = signal[chunkStart + i]
            }
            // Right reflection pad over the `rowIn` row: mirror inward without repeating the edge sample.
            for i in 0 ..< pad {
                data[base + rowIn + i] = data[base + rowIn - 2 - i]
            }
        }
        return data.withUnsafeBufferPointer { MLXArray($0, [chunks, rowOut, 1]) }
    }

    /// Detects speech spans as the reference's `get_speech_timestamps` builds them
    /// (``NFKMLXSpeechSpans/hysteresis(_:chunkSamples:audioSamples:sampleRate:timing:duration:)``): a span
    /// opens at the speech threshold, ends after the configuration's minimum silence under the exit
    /// threshold, is dropped when no longer than the minimum speech length, and is padded on both sides.
    /// Resampling preserves duration, so the seconds are the caller's. The last chunk is zero-padded to a
    /// whole chunk, and a span open there ends at the clip's end. A nil `threshold` is the configuration's.
    func detect(_ samples: [Float], sampleRate: Int, threshold: Float? = nil) -> [NFKAudioSegment] {
        detect(samples, sampleRate: sampleRate, timing: spanTiming(threshold: threshold ?? configuration.threshold))
    }

    /// ``detect(_:sampleRate:threshold:)`` with spans formed under `timing`.
    func detect(_ samples: [Float], sampleRate: Int, timing: NFKMLXSpeechSpans.Timing) -> [NFKAudioSegment] {
        let rate = configuration.sampleRate
        let matched = NFKMLXAudioRate.matched(samples, from: sampleRate, to: rate)
        let probabilities = speechProbabilities(matched, sampleRate: rate)
        return NFKMLXSpeechSpans.hysteresis(probabilities, chunkSamples: configuration.numSamples,
                                            audioSamples: matched.count, sampleRate: rate, timing: timing,
                                            duration: Double(samples.count) / Double(sampleRate))
    }

    /// The reference's span timing at a speech threshold, in samples at the model's rate.
    func spanTiming(threshold: Float) -> NFKMLXSpeechSpans.Timing {
        configuration.spanTiming(threshold: threshold)
    }
}

extension NFKMLXSileroVADConfiguration {
    /// The reference's span timing at a speech threshold, in samples at the model's rate.
    func spanTiming(threshold: Float) -> NFKMLXSpeechSpans.Timing {
        let rate = Double(sampleRate)
        return NFKMLXSpeechSpans.Timing(
            threshold: threshold,
            exitThreshold: exitThreshold ?? max(threshold - 0.15, 0.01),
            minimumSpeechSamples: rate * minimumSpeechSeconds,
            minimumSilenceSamples: rate * minimumSilenceSeconds,
            padSamples: rate * speechPadSeconds)
    }
}

/// What a live stream carries between units: the LSTM state, the last `contextSamples` samples scored, the
/// samples short of a whole chunk, and the chunks scored so far.
final class NFKSileroStreamState {
    var hidden: MLXArray?
    var cell: MLXArray?
    var context: [Float]?
    var pending: [Float] = []
    var scoredChunks = 0
}

extension NFKMLXSileroVADNet {

    /// Scores the whole chunks `samples` completes after the stream's pending samples, from the stream's
    /// state, and leaves the rest pending. The probabilities are those a clip of every sample so far scores
    /// for the same chunks. The samples are at the configuration's rate.
    func streamProbabilities(_ samples: [Float], state: NFKSileroStreamState) -> [Float] {
        let signal = state.pending + samples
        let chunks = signal.count / configuration.numSamples
        state.pending = Array(signal[(chunks * configuration.numSamples)...])
        guard chunks > 0 else {
            return []
        }
        let scored = Array(signal[..<(chunks * configuration.numSamples)])
        let input = Self.chunkedInput(scored, configuration, context: state.context)
        let (probabilities, hidden, cell) = decoder(encoder(input), hidden: state.hidden, cell: state.cell)
        eval(probabilities, hidden, cell)
        state.hidden = hidden
        state.cell = cell
        state.context = Array(scored[(scored.count - configuration.contextSamples)...])
        state.scoredChunks += chunks
        return probabilities.asArray(Float.self)
    }
}

/// Holds the network for capture in the backend's `@Sendable` closure.
private final class NFKSileroVADHolder: @unchecked Sendable {
    let net: NFKMLXSileroVADNet
    init(_ net: NFKMLXSileroVADNet) { self.net = net }
}

/// Silero voice activity detection as an InferKit backend. Reads `NFKInputAudio`; returns speech spans
/// under `NFKOutputSegments`. A request sets the speech threshold under
/// ``NFKMLXVoiceActivityParameterKey/speechThreshold``, and the exit threshold, minimum speech, minimum
/// silence, and padding the spans are formed with under the other ``NFKMLXVoiceActivityParameterKey`` keys.
@objc(NFKMLXSileroVADBackend)
public final class NFKMLXSileroVADBackend: NSObject, NFKInferenceBackend {

    private let holder: NFKSileroVADHolder
    private let identifier: String

    init(net: NFKMLXSileroVADNet, identifier: String) {
        holder = NFKSileroVADHolder(net)
        self.identifier = identifier
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> {
        [NFKMLXVoiceActivityParameterKey.speechThreshold, NFKMLXVoiceActivityParameterKey.exitThreshold,
         NFKMLXVoiceActivityParameterKey.minimumSpeechSeconds, NFKMLXVoiceActivityParameterKey.minimumSilenceSeconds,
         NFKMLXVoiceActivityParameterKey.speechPadSeconds]
    }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { [NFKInputAudio] }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputSegments] }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    private func compute(_ request: NFKInferenceRequest) throws -> NFKInferenceResult {
        guard let (samples, sampleRate) = Self.audio(from: request) else {
            throw NFKMLXError.unsupportedInput
        }
        let timing = try Self.spanTiming(request, configuration: holder.net.configuration)
        let segments = holder.net.detect(samples, sampleRate: sampleRate, timing: timing)
        return NFKInferenceResult(outputs: [NFKOutputSegments: segments])
    }

    /// The span timing for `request`: each option the request sets in place of the configuration's value.
    /// A negative duration counts as 0.
    ///
    /// - Throws: ``NFKMLXError/unsupportedConfiguration(_:)`` for a speech threshold that is not a finite number.
    static func spanTiming(_ request: NFKInferenceRequest,
                           configuration: NFKMLXSileroVADConfiguration) throws -> NFKMLXSpeechSpans.Timing {
        var configuration = configuration
        func seconds(_ key: String, _ fallback: Double) -> Double {
            max(NFKMLXGenerationBackend.number(request, key)?.doubleValue ?? fallback, 0)
        }
        if let exit = NFKMLXGenerationBackend.number(request, NFKMLXVoiceActivityParameterKey.exitThreshold) {
            configuration.exitThreshold = exit.floatValue
        }
        configuration.minimumSpeechSeconds = seconds(NFKMLXVoiceActivityParameterKey.minimumSpeechSeconds,
                                                     configuration.minimumSpeechSeconds)
        configuration.minimumSilenceSeconds = seconds(NFKMLXVoiceActivityParameterKey.minimumSilenceSeconds,
                                                      configuration.minimumSilenceSeconds)
        configuration.speechPadSeconds = seconds(NFKMLXVoiceActivityParameterKey.speechPadSeconds,
                                                 configuration.speechPadSeconds)
        let threshold = try NFKMLXDetectionParameterKey.finiteThreshold(
            request, NFKMLXVoiceActivityParameterKey.speechThreshold, default: configuration.threshold)
        return configuration.spanTiming(threshold: threshold)
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        NFKMLXRunScope.submit { try self.runInference(for: request) }
    }

    // MARK: Live streams

    /// Opens a live stream over mono 16 kHz audio. Each unit's samples join those the units before left
    /// short of a 512-sample chunk, and each whole chunk is scored from the LSTM state and look-back the
    /// chunks before it left, as a clip of the same samples is. A unit's result holds a segment for each of
    /// its chunks at or above the speech threshold, timed in seconds from the stream's start, with the
    /// chunk's probability as its confidence; adjacent segments merge into the spans a clip detects. A unit
    /// at another rate or channel count fails with `kNFKError_InferenceUnsupported`. Introduced in
    /// InferKit 0.4.0.
    @objc(openLiveStreamWithParameters:error:)
    public func openLiveStream(parameters: [String: Any]?) throws -> any NFKLiveStream {
        let net = holder.net
        let configuration = net.configuration
        var state = NFKSileroStreamState()
        return NFKBlockLiveStream(parameters: parameters, unitHandler: { unit, errorPointer in
            guard let (samples, sampleRate, channels) = NFKMLXLiveAudio.samples(from: unit.input(forKey: NFKInputAudio)) else {
                errorPointer?.pointee = NFKMLXError.unsupportedInput as NSError
                return nil
            }
            guard sampleRate == configuration.sampleRate, channels == 1 else {
                errorPointer?.pointee = NFKMLXLiveAudio.formatError(sampleRate: sampleRate, channels: channels,
                                                                    expectedRate: configuration.sampleRate,
                                                                    expectedChannels: 1)
                return nil
            }
            let threshold: Float
            do {
                threshold = try NFKMLXDetectionParameterKey.finiteThreshold(
                    unit, NFKMLXVoiceActivityParameterKey.speechThreshold, default: configuration.threshold)
            } catch {
                errorPointer?.pointee = error as NSError
                return nil
            }
            let first = state.scoredChunks
            let probabilities = net.streamProbabilities(samples, state: state)
            let segments = probabilities.enumerated().compactMap { offset, probability -> NFKAudioSegment? in
                guard probability >= threshold else {
                    return nil
                }
                let start = Double(first + offset) * configuration.chunkSeconds
                return NFKAudioSegment(startSeconds: start, endSeconds: start + configuration.chunkSeconds, label: nil,
                                       confidence: Double(min(max(probability, 0), 1)))
            }
            return NFKInferenceResult(outputs: [NFKOutputSegments: segments])
        }, resetHandler: { state = NFKSileroStreamState() }, closeHandler: { state = NFKSileroStreamState() })
    }

    private static func audio(from request: NFKInferenceRequest) -> (samples: [Float], sampleRate: Int)? {
        guard let value = request.input(forKey: NFKInputAudio) else { return nil }
        if let asset = value as? NFKAudioAsset, let url = asset.fileURL, let data = try? Data(contentsOf: url) {
            return NFKMLXWaveFile.read(data)
        }
        if let data = value as? Data { return NFKMLXWaveFile.read(data) }
        return nil
    }
}

/// Registration and weight loading for Silero voice activity detection.
@objc(NFKMLXSileroVAD)
public final class NFKMLXSileroVAD: NSObject {

    /// The registry name the model builds under.
    @objc public static let modelName = "silero-vad"

    static func makeNet(_ configuration: NFKMLXSileroVADConfiguration = .v6) -> NFKMLXSileroVADNet {
        NFKMLXSileroVADNet(configuration)
    }

    /// Builds a Silero VAD backend directly from optional local weights — no registry required. A nil
    /// `weightsURL` builds random weights (`isReady` is true). Run inference off the render thread.
    ///
    /// - Since: InferKit 0.3.1
    @objc(backendWithWeightsURL:error:)
    public static func backend(weightsURL: URL?) throws -> any NFKInferenceBackend {
        let net = makeNet()
        if let weightsURL {
            try loadWeights(into: net, from: weightsURL)
        }
        return NFKMLXSileroVADBackend(net: net, identifier: modelName)
    }

    /// Downloads the checkpoint from Hugging Face, then builds — no registry required. Blocking on the
    /// network; run off the render thread.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let url = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try backend(weightsURL: url)
        }
    }

    /// The asynchronous form of the download factory: downloads on a background queue, then builds and
    /// delivers the backend (or an error) to `completionHandler`.
    @objc(backendWithRepo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try backend(weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    /// Registers Silero VAD (`silero-vad`) with `NFKMLXModelRegistry`, delegating to `backend(weightsURL:)`.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName) { weightsURL in try backend(weightsURL: weightsURL) }
    }

    /// Maps a reference `_model.*` key onto the module's names. The encoder convolutions are a numbered
    /// `reparam_conv` list; the decoder's output convolution is the third entry of a `Sequential`.
    static func remapReferenceKey(_ key: String) -> String {
        if key == "_model.stft.forward_basis_buffer" {
            return "encoder.stft.weight"
        }
        let parts = key.split(separator: ".").map(String.init)
        if parts.count == 5, parts[0] == "_model", parts[1] == "encoder", let index = Int(parts[2]),
           parts[3] == "reparam_conv" {
            return "encoder.conv\(index + 1).\(parts[4])"
        }
        if key.hasPrefix("_model.decoder.decoder.2.") {
            return "decoder.final." + key.dropFirst("_model.decoder.decoder.2.".count)
        }
        return key
    }

    /// Loads a checkpoint, transposing Conv1d weights `[out, in, k]` → MLX's `[out, k, in]`. The LSTM is
    /// handled apart: PyTorch keeps the input and hidden biases separate and adds both each step, while
    /// MLX carries one bias, so the two fold together; the gate order is `i, f, g, o` in both, so the
    /// matrices transfer unchanged (the same treatment `NFKMLXDemucs` gives its bottleneck LSTM).
    static func loadWeights(into net: NFKMLXSileroVADNet, from url: URL) throws {
        let checkpoint = try NFKMLXWeights.loadCheckpoint(url: url)
        let raw = checkpoint.arrays

        var mapped = [(String, MLXArray)]()
        if let inputWeight = raw["_model.decoder.rnn.weight_ih"] {
            mapped.append(("decoder.rnn.Wx", inputWeight))
        }
        if let hiddenWeight = raw["_model.decoder.rnn.weight_hh"] {
            mapped.append(("decoder.rnn.Wh", hiddenWeight))
        }
        var bias: MLXArray?
        for name in ["bias_ih", "bias_hh"] {
            guard let value = raw["_model.decoder.rnn.\(name)"] else { continue }
            bias = bias.map { $0 + value } ?? value
        }
        if let bias {
            mapped.append(("decoder.rnn.bias", bias))
        }

        for (key, value) in raw {
            // The released checkpoint carries an 8 kHz branch (`_model_8k.*`) this port does not run,
            // and the LSTM is applied above.
            if key.hasPrefix("_model_8k") || key.hasPrefix("_model.decoder.rnn.") { continue }
            let name = remapReferenceKey(key)
            let transposed = checkpoint.needsConvTranspose && value.ndim == 3
            mapped.append((name, transposed ? value.transposed(0, 2, 1) : value))
        }
        try NFKMLXWeights.apply(mapped, to: net)
    }
}
