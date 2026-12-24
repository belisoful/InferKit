//
//  NFKMLXDemucs.swift
//  InferKitMLX
//

import Foundation
import InferKit
import MLX
import MLXNN

// Demucs separates a music mix into stems (drums, bass, other, vocals). This is the time-domain U-Net:
// a 1-D convolutional encoder (stride-4, GLU) down to a recurrent bottleneck and a mirrored
// transposed-conv decoder with skip connections, ending in `stems × channels`. It runs as an audio →
// audio backend (`NFKMLXDemucsBackend`): audio under `NFKInputAudio`, four stems under their own result
// keys. Tensors flow NLC (channels last), the layout MLX's Conv1d uses.
//
// The same network is the speech denoiser with `stems == 1` (see `NFKMLXDenoiser`), so the configuration
// carries everything the two released families differ in: the music model is stereo, six blocks deep,
// mixes decoder channels with a kernel-3 convolution, runs a bidirectional bottleneck, and resamples ×2
// with a polyphase filter; the speech models are mono, five deep, kernel 1, causal (one direction), and
// resample ×4 with a half-sample-shift filter. The 1-D transposed convolution is a ConvTranspose2d over
// a singleton width.

/// How the waveform is resampled around the encoder/decoder stack.
public enum NFKMLXDemucsResampler: Sendable {
    /// The half-sample-shift sinc filter of the reference `upsample2`/`downsample2`, applied in ×2 steps.
    case halfSampleShift
    /// `julius.resample_frac`: one windowed-sinc kernel per output phase, convolved with a stride of the
    /// input rate. The music model's path.
    case fractional
}

/// Demucs sizing. The defaults are the released music model (Défossez et al., "Music Source Separation
/// in the Waveform Domain"); `NFKMLXDenoiser` overrides them for the speech models.
public struct NFKMLXDemucsConfiguration: Sendable {
    /// The sample rate the model is trained at, the reference's `samplerate`: 44.1 kHz for the music model,
    /// 16 kHz for the speech models. A backend resamples a clip to it. Introduced in InferKit 0.4.0.
    public var sampleRate: Int = 44_100
    public var audioChannels: Int = 2
    public var baseChannels: Int = 64
    public var depth: Int = 6
    public var stems: Int = 4
    /// Layers in the recurrent bottleneck between the encoder and decoder stacks (the reference uses two).
    public var lstmLayers: Int = 2
    /// True when the bottleneck runs the sequence in both directions and projects the concatenation back
    /// through a linear. The released speech models are causal, so they run one direction and carry no
    /// projection.
    public var bidirectional: Bool = true
    /// Kernel size of the decoder's channel-mixing convolution — the reference `context`, which gives the
    /// transposed convolution a view of neighboring time steps.
    public var context: Int = 3
    /// The factor the waveform is resampled by before encoding (and back after); 1 disables it.
    public var resample: Int = 2
    public var resampler: NFKMLXDemucsResampler = .fractional
    /// True when the result is trimmed to the input length from the middle. The music model's decoder
    /// shrinks symmetrically around the mix, because its `context` is wider than one sample; the speech
    /// models are length-preserving, so their reference drops the trailing padding instead.
    public var centersOutput: Bool = true
    /// True when the network divides the input by its standard deviation and rescales the output by it.
    public var normalize: Bool = false
    /// Added to the standard deviation before dividing, so a silent input does not blow up.
    public var normalizationFloor: Float = 1e-5
    /// The samples one forward covers when a backend separates a track, the reference's `segment_length`:
    /// 40 s at 44.1 kHz. A longer track is separated in overlapping segments. Introduced in InferKit 0.4.0.
    public var segmentSamples: Int = 1_764_000
    public init() {}
    var stemNames: [String] { ["drums", "bass", "other", "vocals"] }
}

/// A 1-D transposed convolution, implemented as a 2-D transposed conv over a singleton width.
///
/// @discussion Training takes MLX's 1-D operator over the same weight instead. mlx 0.32.2's GPU weight
/// gradient of the 2-D form is wrong once an example passes 8,192 input positions (0.4 relative error at
/// 10,000 positions, 48 channels in, kernel 8, stride 4), while the 1-D operator's is exact at the same
/// geometry. The denoiser's output layer reads 16,000 positions per second of 16 kHz audio.
final class NFKDemucsConvT1d: Module {
    @ModuleInfo(key: "conv") var conv: ConvTransposed2d

    let stride: Int
    let padding: Int

    /// - Parameter bias: false for a filterbank-style decoder, which carries only a weight matrix.
    init(_ inChannels: Int, _ outChannels: Int, kernel: Int, stride: Int, padding: Int, bias: Bool = true) {
        self.stride = stride
        self.padding = padding
        _conv.wrappedValue = ConvTransposed2d(inputChannels: inChannels, outputChannels: outChannels,
                                              kernelSize: IntOrPair((kernel, 1)), stride: IntOrPair((stride, 1)),
                                              padding: IntOrPair((padding, 0)), bias: bias)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard !training else {
            let y = convTransposed1d(x, conv.weight.squeezed(axis: 2), stride: stride, padding: padding)
            return conv.bias.map { y + $0 } ?? y
        }
        let (b, l, c) = (x.shape[0], x.shape[1], x.shape[2])
        let out = conv(x.reshaped([b, l, 1, c]))
        return out.reshaped([out.shape[0], out.shape[1], out.shape[3]])
    }
}

/// An encoder block: strided conv → ReLU → 1×1 conv → GLU (halves the channels back).
final class NFKDemucsEncoder: Module {
    let conv1: Conv1d
    let conv2: Conv1d

    init(_ inChannels: Int, _ outChannels: Int) {
        // The reference convolves without padding (`nn.Conv1d(chin, hidden, 8, 4)`).
        conv1 = Conv1d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 8, stride: 4)
        conv2 = Conv1d(inputChannels: outChannels, outputChannels: outChannels * 2, kernelSize: 1)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        glu(conv2(relu(conv1(x))), axis: -1)
    }
}

/// A decoder block: 1×1 conv → GLU → transposed conv (upsample ×4), with a ReLU on all but the last.
final class NFKDemucsDecoder: Module {
    let conv1: Conv1d
    @ModuleInfo(key: "convt") var convt: NFKDemucsConvT1d

    init(_ inChannels: Int, _ outChannels: Int, context: Int) {
        // The reference mixes channels with a `context`-wide convolution and upsamples, both without
        // padding (`nn.Conv1d(hidden, 2 * hidden, context)`, `nn.ConvTranspose1d(hidden, chout, 8, 4)`).
        conv1 = Conv1d(inputChannels: inChannels, outputChannels: inChannels * 2, kernelSize: context)
        _convt.wrappedValue = NFKDemucsConvT1d(inChannels, outChannels, kernel: 8, stride: 4, padding: 0)
    }

    func callAsFunction(_ x: MLXArray, last: Bool) -> MLXArray {
        let y = convt(glu(conv1(x), axis: -1))
        return last ? y : relu(y)
    }
}

/// The Demucs time-domain separation network. `[1, L, audioChannels]` → `[1, L, stems·audioChannels]`.
/// Band-limited ×2 resampling, as the reference applies around the encoder/decoder stack. Both directions
/// convolve the signal with a windowed-sinc kernel and interleave (or average) the result, so the model
/// sees the sample rate it was trained at. Naive duplication or dropping would alias.
enum NFKDemucsResample {
    private static let zeros = 56

    /// The windowed-sinc half-sample-shift kernel, shaped `[1, taps, 1]` for `Conv1d` over `[N, L, 1]`.
    private static func kernel() -> MLXArray {
        let taps = 2 * zeros
        let windowLength = 4 * zeros + 1
        var values = [Float](repeating: 0, count: taps)
        for i in 0 ..< taps {
            // The odd samples of a symmetric Hann window, matching `hann_window(4*zeros+1)[1::2]`.
            let windowIndex = 2 * i + 1
            let window = 0.5 - 0.5 * cosf(2 * .pi * Float(windowIndex) / Float(windowLength - 1))
            let t = (-Float(zeros) + 0.5 + Float(i)) * .pi
            values[i] = (t == 0 ? 1 : sinf(t) / t) * window
        }
        return values.withUnsafeBufferPointer { MLXArray($0, [1, taps, 1]) }
    }

    /// Applies the kernel to every channel independently — the decoder side carries one channel per stem.
    /// The kernel is 112 taps at stride 1, wider than the GPU differentiates exactly, so a training pass
    /// (`differentiable`) takes the sliced convolution; inference keeps MLX's own.
    private static func filter(_ x: MLXArray, differentiable: Bool) -> MLXArray {
        let channels = x.shape[2]
        let single = kernel()
        let weight = channels == 1 ? single : repeated(single, count: channels, axis: 0)
        guard differentiable else {
            return conv1d(x, weight, padding: zeros, groups: channels)
        }
        return NFKMLXGradientSafeConvolution.convolve(x, weight, padding: [zeros], dilation: [1], groups: channels)
    }

    /// `[N, L, C]` → `[N, 2L, C]`: the original samples interleaved with half-shifted ones.
    static func upsample2(_ x: MLXArray, differentiable: Bool = false) -> MLXArray {
        let (n, length, channels) = (x.shape[0], x.shape[1], x.shape[2])
        let shifted = filter(x, differentiable: differentiable)[0..., 1..., 0...][0..., 0 ..< length, 0...]
        return stacked([x, shifted], axis: 2).reshaped([n, 2 * length, channels])
    }

    /// `[N, L, C]` → `[N, L/2, C]`: the even samples averaged with the filtered odd ones.
    static func downsample2(_ x: MLXArray, differentiable: Bool = false) -> MLXArray {
        var x = x
        if x.shape[1] % 2 != 0 {
            x = MLX.padded(x, widths: [IntOrPair((0, 0)), IntOrPair((0, 1)), IntOrPair((0, 0))], mode: .constant)
        }
        let even = x[0..., .stride(by: 2), 0...]
        let odd = x[0..., 1..., 0...][0..., .stride(by: 2), 0...]
        let length = odd.shape[1]
        let filtered = filter(odd, differentiable: differentiable)[0..., ..<(-1), 0...]
        return (even + filtered[0..., 0 ..< length, 0...]) * 0.5
    }
}

/// Rate matching for the models whose front end is tied to one sample rate. The mel front ends assume
/// their model's rate, so a clip recorded at another one has to be resampled before it reaches them —
/// otherwise every frequency lands in the wrong mel bin and the analysis is quietly wrong rather than
/// obviously broken.
enum NFKMLXAudioRate {
    private static func greatestCommonDivisor(_ a: Int, _ b: Int) -> Int {
        var (a, b) = (abs(a), abs(b))
        while b != 0 {
            (a, b) = (b, a % b)
        }
        return max(a, 1)
    }

    /// Resamples a mono clip, returning it untouched when the rates already agree. The ratio is
    /// reduced first: at 44100 → 16000 the polyphase filter would otherwise build 16000 kernels
    /// instead of 160.
    static func matched(_ samples: [Float], from old: Int, to new: Int) -> [Float] {
        guard old > 0, new > 0, old != new, !samples.isEmpty else { return samples }
        let divisor = greatestCommonDivisor(old, new)
        let tensor = samples.withUnsafeBufferPointer { MLXArray($0, [1, samples.count, 1]) }
        let resampled = NFKDemucsFractionalResample.resample(tensor, from: old / divisor, to: new / divisor)
        eval(resampled)
        return resampled.reshaped([-1]).asArray(Float.self)
    }

    /// Refuses a clip shorter than the `minimum` samples a model's front end needs. MLX ends the process
    /// on an array with no frames, so the backends check before the front end runs. `samples` are at
    /// `sampleRate`, the model's rate.
    ///
    /// - Throws: `kNFKError_InferenceUnsupported`, naming the clip's length and the shortest one.
    static func require(_ samples: [Float], atLeast minimum: Int, sampleRate: Int) throws {
        guard samples.count < minimum else { return }
        let milliseconds = String(format: "%.4g", Double(minimum) * 1000 / Double(sampleRate))
        throw NSError(domain: NFKInferenceErrorDomain, code: NFKInferenceError.error_InferenceUnsupported.rawValue,
                      userInfo: [NSLocalizedDescriptionKey: "the clip holds \(samples.count) samples at \(sampleRate) Hz; "
                                 + "the model reads clips of at least \(minimum) (\(milliseconds) ms)"])
    }
}

/// `julius.resample_frac`, the polyphase resampler the music model runs around its encoder/decoder
/// stack. Each output phase has its own windowed-sinc kernel; convolving with a stride of the input rate
/// produces all phases at once, and interleaving them gives the resampled signal.
enum NFKDemucsFractionalResample {
    private static let zeros = 24
    private static let rolloff: Float = 0.945

    /// One kernel per output phase, shaped `[new, taps, 1]`, with the edge padding they need per side.
    private static func filters(from old: Int, to new: Int) -> (weight: MLXArray, width: Int) {
        // Rolling the cutoff below Nyquist suppresses the edge artifacts a plain sinc leaves behind.
        let rate = Float(min(old, new)) * rolloff
        let width = Int(ceil(Float(zeros * old) / rate))
        let taps = 2 * width + old
        var values = [Float](repeating: 0, count: new * taps)
        for phase in 0 ..< new {
            var sum: Float = 0
            for tap in 0 ..< taps {
                var t = (-Float(phase) / Float(new) + Float(tap - width) / Float(old)) * rate
                t = .pi * max(-Float(zeros), min(Float(zeros), t))
                let window = powf(cosf(t / Float(zeros) / 2), 2)
                let value = (t == 0 ? 1 : sinf(t) / t) * window
                values[phase * taps + tap] = value
                sum += value
            }
            // Renormalized so a constant signal comes through unchanged.
            for tap in 0 ..< taps {
                values[phase * taps + tap] /= sum
            }
        }
        return (values.withUnsafeBufferPointer { MLXArray($0, [new, taps, 1]) }, width)
    }

    /// `[N, L, C]` → `[N, new·L/old, C]`.
    static func resample(_ x: MLXArray, from old: Int, to new: Int) -> MLXArray {
        guard old != new else { return x }
        let (batch, length, channels) = (x.shape[0], x.shape[1], x.shape[2])
        let (weight, width) = filters(from: old, to: new)
        // Every channel filters independently, so they ride along as batch rows.
        var signal = x.transposed(0, 2, 1).reshaped([batch * channels, length, 1])
        signal = MLX.padded(signal, widths: [IntOrPair((0, 0)), IntOrPair((width, width + old)), IntOrPair((0, 0))],
                            mode: .edge)
        let phases = conv1d(signal, weight, stride: old)                 // [N·C, steps, new]
        let outputLength = new * length / old
        let stream = phases.reshaped([batch * channels, phases.shape[1] * new])[0..., 0 ..< outputLength]
        return stream.reshaped([batch, channels, outputLength]).transposed(0, 2, 1)
    }
}

/// The recurrent bottleneck the reference runs between the encoder and decoder stacks. The music model
/// is bidirectional: every layer runs the sequence forward and reversed, the two directions concatenate,
/// and a linear projects the result back to the bottleneck width. The released DNS speech checkpoints
/// are causal, so they carry one direction and no projection.
final class NFKDemucsBLSTM: Module {
    @ModuleInfo(key: "lstm") var layers: [LSTM]
    @ModuleInfo(key: "reverse") var reverse: [LSTM]
    @ModuleInfo(key: "linear") var projection: Linear?

    init(dimensions: Int, layers count: Int, bidirectional: Bool) {
        // A bidirectional layer hands the next one both directions, so every layer after the first takes
        // twice the width.
        func inputSize(_ index: Int) -> Int { bidirectional && index > 0 ? 2 * dimensions : dimensions }
        _layers.wrappedValue = (0 ..< count).map { LSTM(inputSize: inputSize($0), hiddenSize: dimensions) }
        _reverse.wrappedValue = bidirectional
            ? (0 ..< count).map { LSTM(inputSize: inputSize($0), hiddenSize: dimensions) }
            : []
        _projection.wrappedValue = bidirectional ? NFKTrainingLinear(2 * dimensions, dimensions) : nil
    }

    /// `[N, L, C]` → `[N, L, C]`, running the sequence along the time axis.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        let backwards = MLXArray((0 ..< x.shape[1]).reversed().map { Int32($0) })
        for (index, layer) in layers.enumerated() {
            let forward = layer(h).0
            guard index < reverse.count else {
                h = forward
                continue
            }
            let backward = reverse[index](take(h, backwards, axis: 1)).0
            h = concatenated([forward, take(backward, backwards, axis: 1)], axis: -1)
        }
        if let projection {
            h = projection(h)
        }
        return h
    }
}

/// The time-domain Demucs U-Net: strided convolutional encoders, a recurrent bottleneck, and transposed
/// decoders with skips. The music separator and the speech denoiser are both this network.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXDemucsNet: Module {
    @ModuleInfo(key: "encoder") var encoder: [NFKDemucsEncoder]
    @ModuleInfo(key: "lstm") var lstm: NFKDemucsBLSTM
    @ModuleInfo(key: "decoder") var decoder: [NFKDemucsDecoder]

    /// The geometry the network was built at.
    public let configuration: NFKMLXDemucsConfiguration

    init(_ configuration: NFKMLXDemucsConfiguration) {
        self.configuration = configuration
        var channels = configuration.audioChannels
        var width = configuration.baseChannels
        var encoders = [NFKDemucsEncoder]()
        var widths = [Int]()
        for _ in 0 ..< configuration.depth {
            encoders.append(NFKDemucsEncoder(channels, width))
            widths.append(width)
            channels = width
            width *= 2
        }
        _encoder.wrappedValue = encoders
        // The bottleneck runs at the deepest encoder block's output width.
        _lstm.wrappedValue = NFKDemucsBLSTM(dimensions: widths[configuration.depth - 1],
                                            layers: configuration.lstmLayers,
                                            bidirectional: configuration.bidirectional)

        var decoders = [NFKDemucsDecoder]()
        for i in 0 ..< configuration.depth {
            let inChannels = widths[configuration.depth - 1 - i]
            let outChannels = i == configuration.depth - 1
                ? configuration.stems * configuration.audioChannels
                : widths[configuration.depth - 2 - i]
            decoders.append(NFKDemucsDecoder(inChannels, outChannels, context: configuration.context))
        }
        _decoder.wrappedValue = decoders
        // The transposed convolutions and the resampler compute differently in training mode, so a built
        // network starts in evaluation.
        super.init()
        train(false)
    }

    /// The input length the encoder/decoder stack round-trips exactly, mirroring the reference's
    /// `valid_length`: each encoder block takes `ceil((length - kernel) / stride) + 1` and gains the
    /// `context - 1` samples its decoder convolution will consume, each decoder block grows the result
    /// back by `(length - 1) * stride + kernel`. Introduced in InferKit 0.4.0.
    public func validLength(_ length: Int) -> Int {
        var value = length * configuration.resample
        for _ in 0 ..< configuration.depth {
            value = max(Int(ceil(Double(value - 8) / 4)) + 1, 1)
            value += configuration.context - 1
        }
        for _ in 0 ..< configuration.depth {
            value = (value - 1) * 4 + 8
        }
        return Int(ceil(Double(value) / Double(configuration.resample)))
    }

    /// Separates `[L]` mono or `[L, channels]` samples into `[1, L, stems·channels]`, the stems' channels
    /// interleaved as the reference's `[stems, channels]` view flattens them.
    func separate(_ samples: MLXArray) -> MLXArray {
        let length = samples.shape[0]
        // A mono clip feeds every input channel, so a stereo model still runs on one.
        let x = samples.ndim == 1
            ? repeated(samples.reshaped([1, length, 1]), count: configuration.audioChannels, axis: 2)
            : samples.reshaped([1, length, samples.shape[1]])
        return self(x)
    }

    /// The reference's `forward` over one mix `[channels, L]`: `[stems, channels, L']`, without padding or
    /// trimming. `L'` is shorter than `L` by what the decoder's context consumes, centered on the mix.
    func estimateStems(_ mix: MLXArray) -> MLXArray {
        let estimated = estimate(mix.transposed(1, 0).expandedDimensions(axis: 0))[0]       // [L', stems·channels]
        return estimated.transposed(1, 0).reshaped([configuration.stems, configuration.audioChannels, -1])
    }

    /// Runs a batch `[N, L, channels]` and returns `[N, L, stems·channels]`, each example normalized by
    /// its own deviation where the configuration normalizes. Introduced in InferKit 0.4.0.
    public func callAsFunction(_ input: MLXArray) -> MLXArray {
        var x = input
        let length = input.shape[1]
        let deviation = self.deviation(of: input)

        let target = validLength(length)
        if target > length {
            x = MLX.padded(x, widths: [IntOrPair((0, 0)), IntOrPair((0, target - length)), IntOrPair((0, 0))],
                           mode: .constant)
        }
        x = estimate(x, deviation: deviation)
        if x.shape[1] < length {
            x = MLX.padded(x, widths: [IntOrPair((0, 0)), IntOrPair((0, length - x.shape[1])), IntOrPair((0, 0))],
                           mode: .edge)
        }
        let trimmed = configuration.centersOutput ? Self.centerTrimmed(x, to: length) : x
        return trimmed[0..., 0 ..< length, 0...]
    }

    /// The reference's `forward` over a batch `[N, L, channels]` without padding or trimming: returns
    /// `[N, L', stems·channels]`, where `L'` is shorter than `L` by what the decoder's context consumes.
    /// Training compares it with the stems trimmed to its middle. Introduced in InferKit 0.4.0.
    public func estimate(_ input: MLXArray) -> MLXArray {
        estimate(input, deviation: deviation(of: input))
    }

    /// The deviation the input is scaled by. The reference divides by `floor + std` and rescales by
    /// `std`, with `std` fixed at 1 when normalization is off, so the input is still scaled by
    /// 1/(1 + floor) and never scaled back. Reproduced as written; the music model trains with
    /// normalization off.
    private func deviation(of input: MLXArray) -> MLXArray {
        configuration.normalize ? Self.standardDeviation(of: input) : MLXArray(Float(1))
    }

    private func estimate(_ input: MLXArray, deviation: MLXArray) -> MLXArray {
        var x = input / (configuration.normalizationFloor + deviation)
        x = resampled(x, from: 1, to: configuration.resample)

        var skips = [MLXArray]()
        for block in encoder {
            x = block(x)
            skips.append(x)
        }
        x = lstm(x)                                             // the recurrent bottleneck
        for (i, block) in decoder.enumerated() {
            let skip = Self.centerTrimmed(skips[configuration.depth - 1 - i], to: x.shape[1])
            let common = min(x.shape[1], skip.shape[1])
            x = x[0..., 0 ..< common, 0...] + skip[0..., 0 ..< common, 0...]
            x = block(x, last: i == configuration.depth - 1)
        }
        return resampled(x, from: configuration.resample, to: 1) * deviation
    }

    /// The deviation the reference measures: over the mono mix rather than per channel, and unbiased.
    private static func standardDeviation(of x: MLXArray) -> MLXArray {
        let mono = mean(x, axis: 2, keepDims: true)
        let centered = mono - mean(mono, axis: 1, keepDims: true)
        return sqrt(sum(square(centered), axis: 1, keepDims: true) / Float(mono.shape[1] - 1))
    }

    /// The reference's `center_trim`: a `context` wider than one sample leaves the decoder shorter than
    /// the skip it adds, so the skip is trimmed to the middle rather than the head. With a `context` of
    /// one the two lengths already agree and this is an identity.
    private static func centerTrimmed(_ tensor: MLXArray, to length: Int) -> MLXArray {
        let delta = tensor.shape[1] - length
        guard delta > 0 else { return tensor }
        return tensor[0..., (delta / 2) ..< (tensor.shape[1] - (delta - delta / 2)), 0...]
    }

    private func resampled(_ x: MLXArray, from old: Int, to new: Int) -> MLXArray {
        guard old != new else { return x }
        switch configuration.resampler {
        case .halfSampleShift:
            var y = x
            for _ in 0 ..< (max(old, new) / 2) {
                y = new > old
                    ? NFKDemucsResample.upsample2(y, differentiable: training)
                    : NFKDemucsResample.downsample2(y, differentiable: training)
            }
            return y
        case .fractional:
            return NFKDemucsFractionalResample.resample(x, from: old, to: new)
        }
    }
}

/// Demucs stem separation as an InferKit backend. Reads `NFKInputAudio`; returns one `NFKAudioAsset`
/// per stem under its name ("drums", "bass", "other", "vocals"). A request sets the random time shifts
/// averaged under ``NFKMLXDemucsParameterKey/shifts``.
@objc(NFKMLXDemucsBackend)
public final class NFKMLXDemucsBackend: NSObject, NFKInferenceBackend {

    private let net: NFKMLXDemucsNet
    private let identifier: String
    private let outputDirectory: URL
    /// Draws one random time shift in `0 ... maximum`.
    private let shiftDraw: (Int) -> Int

    init(net: NFKMLXDemucsNet, identifier: String = "demucs", outputDirectory: URL = FileManager.default.temporaryDirectory,
         shiftDraw: @escaping (Int) -> Int = { Int.random(in: 0 ... $0) }) {
        self.net = net
        self.identifier = identifier
        self.outputDirectory = outputDirectory
        self.shiftDraw = shiftDraw
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { [NFKMLXDemucsParameterKey.shifts] }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { [NFKInputAudio] }

    /// The result keys the backend writes: one per stem, named as the configuration names it. Introduced in
    /// InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> {
        Set(net.configuration.stemNames.prefix(net.configuration.stems))
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    private func compute(_ request: NFKInferenceRequest) throws -> NFKInferenceResult {
        let channels = net.configuration.audioChannels
        guard let file = Self.audio(from: request),
              let mix = NFKMLXWaveFile.converted(NFKMLXWaveFile.planar(file.samples, channels: file.channels),
                                                 to: channels) else {
            throw NFKMLXError.unsupportedInput
        }
        // The network is trained at one rate; a clip at another puts every partial at the wrong frequency.
        let sampleRate = net.configuration.sampleRate
        let matched = mix.map { NFKMLXAudioRate.matched($0, from: file.sampleRate, to: sampleRate) }
        let shifts = NFKMLXDemucsShifts(count: NFKMLXDemucsShifts.count(request), sampleRate: sampleRate,
                                        scope: .eachSegment, draw: shiftDraw)
        let stems = Self.separate(matched, net: net, shifts: shifts)

        var outputs: [String: Any] = [:]
        let length = stems.length
        for (index, name) in net.configuration.stemNames.enumerated() where index < net.configuration.stems {
            let stem = stems.interleaved(source: index)
            let url = outputDirectory.appendingPathComponent("demucs-\(name)-\(UUID().uuidString).wav")
            try NFKMLXWaveFile.write(samples: stem, sampleRate: sampleRate, channels: channels, to: url)
            outputs[name] = NFKAudioAsset(fileURL: url, durationSeconds: Double(length) / Double(sampleRate),
                                          sampleRate: Double(sampleRate), channelCount: channels)
        }
        return NFKInferenceResult(outputs: outputs)
    }

    /// The reference's `separate` over a track's channels at the model's rate: the mix standardized, the
    /// network applied in overlapping segments of `segmentSamples`, each averaged over `shifts`, and the
    /// level restored on the stems.
    static func separate(_ channels: [[Float]], net: NFKMLXDemucsNet,
                         shifts: NFKMLXDemucsShifts = .none) -> NFKMLXDemucsStems {
        NFKMLXDemucsTrack.separate(channels, sources: net.configuration.stems, segment: net.configuration.segmentSamples,
                                   validLength: { net.validLength($0) }, shifts: shifts,
                                   forward: { net.estimateStems($0) })
    }

    private static func audio(from request: NFKInferenceRequest) -> (samples: [Float], sampleRate: Int, channels: Int)? {
        guard let value = request.input(forKey: NFKInputAudio) else { return nil }
        if let asset = value as? NFKAudioAsset, let url = asset.fileURL, let data = try? Data(contentsOf: url) {
            return NFKMLXWaveFile.readChannels(data)
        }
        if let data = value as? Data { return NFKMLXWaveFile.readChannels(data) }
        return nil
    }
}

/// The stems of a separated track on the host, `[sources, channels, length]` flattened in that order.
struct NFKMLXDemucsStems {
    let sources: Int
    let channels: Int
    let length: Int
    let samples: [Float]

    /// One source's channels interleaved frame by frame, the layout a wave file stores.
    func interleaved(source: Int) -> [Float] {
        var frames = [Float](repeating: 0, count: channels * length)
        for channel in 0 ..< channels {
            let base = (source * channels + channel) * length
            for index in 0 ..< length {
                frames[index * channels + channel] = samples[base + index]
            }
        }
        return frames
    }

    /// One source as the mean of its channels.
    func mono(source: Int) -> [Float] {
        var mix = [Float](repeating: 0, count: length)
        for channel in 0 ..< channels {
            let base = (source * channels + channel) * length
            for index in 0 ..< length {
                mix[index] += samples[base + index]
            }
        }
        let scale = 1 / Float(max(channels, 1))
        return mix.map { $0 * scale }
    }

    /// The stems as an array `[sources, channels, length]`.
    var array: MLXArray { MLXArray(samples, [sources, channels, length]) }
}

/// The random time shifts `apply_model` averages over (`shifts`). Each pass delays the mix by a shift drawn
/// in `0 ... maximum`, advances the stems by the same amount, and the passes are averaged.
struct NFKMLXDemucsShifts {
    /// Where the shifted passes run.
    enum Scope {
        /// Demucs v2's `apply_model`: each segment averages its own shifted passes.
        case eachSegment
        /// Demucs v4's `apply_model`: each shifted pass covers the whole track, split into segments.
        case wholeTrack
    }

    /// The passes averaged. 0 runs the network once with no shift.
    var count: Int
    /// The largest shift in samples, `max_shift`.
    var maximum: Int
    var scope: Scope
    /// Returns one shift in `0 ... maximum` (`random.randint`).
    var draw: (Int) -> Int

    /// No shift: one pass over the track as it is.
    static var none: NFKMLXDemucsShifts { NFKMLXDemucsShifts(count: 0, maximum: 0, scope: .eachSegment) { _ in 0 } }

    init(count: Int, maximum: Int, scope: Scope, draw: @escaping (Int) -> Int = { Int.random(in: 0 ... $0) }) {
        self.count = max(count, 0)
        self.maximum = max(maximum, 0)
        self.scope = scope
        self.draw = draw
    }

    /// The reference's shifts at `sampleRate`: `count` passes of up to half a second
    /// (`max_shift = int(0.5 * samplerate)`).
    init(count: Int, sampleRate: Int, scope: Scope, draw: @escaping (Int) -> Int = { Int.random(in: 0 ... $0) }) {
        self.init(count: count, maximum: Int(0.5 * Double(sampleRate)), scope: scope, draw: draw)
    }

    /// The count a request sets under ``NFKMLXDemucsParameterKey/shifts``, else 0.
    static func count(_ request: NFKInferenceRequest) -> Int {
        max(NFKMLXGenerationBackend.number(request, NFKMLXDemucsParameterKey.shifts)?.intValue ?? 0, 0)
    }
}

/// The request parameters Demucs and Hybrid Transformer Demucs read.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXDemucsParameterKey)
public final class NFKMLXDemucsParameterKey: NSObject {
    /// The random time shifts averaged, as an integer `NSNumber` (default 0). Each shift runs the network
    /// once more over the track delayed by up to half a second, a fresh random amount each time, and the
    /// stems are the mean of the passes, as the reference's `--shifts` does. 0 runs the network once with
    /// no shift, so a separation repeats. Introduced in InferKit 0.4.0.
    @objc public static let shifts = "NFKMLXParameterDemucsShifts"
}

/// The reference's track separation, shared by Demucs, Hybrid Transformer Demucs, and the mixture path of
/// All-In-One: `separate.py`'s standardization around `apply_model` at `split=True`.
///
/// @discussion The reference's command line draws random time shifts (`--shifts`; 0 by default for
/// Demucs v2, 1 for v4). A separation here runs with no shift unless the caller sets a count, so it
/// repeats.
enum NFKMLXDemucsTrack {

    /// The reference's `overlap` default: neighboring segments share a quarter of their length.
    static let overlap = 0.25

    /// Separates `mix`, one array per channel at the model's rate.
    ///
    /// - Parameters:
    ///   - sources: the stems `forward` returns.
    ///   - segment: the samples one forward covers, the reference's segment length.
    ///   - validLength: the input length the network takes for a chunk of a given length (`valid_length`).
    ///   - shifts: the random time shifts averaged.
    ///   - forward: the network over `[channels, validLength]`, returning `[sources, channels, L']` with
    ///     `L'` at least the chunk's length and centered on it.
    static func separate(_ mix: [[Float]], sources: Int, segment: Int, validLength: (Int) -> Int,
                         shifts: NFKMLXDemucsShifts = .none, forward: (MLXArray) -> MLXArray) -> NFKMLXDemucsStems {
        standardizing(mix, sources: sources) { standardized in
            applied(standardized, sources: sources, segment: segment, validLength: validLength, shifts: shifts,
                    forward: forward)
        }
    }

    /// `separate.py`'s standardization around `apply`, which maps the standardized mix to its stems,
    /// `[sources, channels, length]` flattened.
    static func standardizing(_ mix: [[Float]], sources: Int, apply: ([[Float]]) -> [Float]) -> NFKMLXDemucsStems {
        let (mean, deviation) = statistics(mix)
        let standardized = mix.map { channel in channel.map { ($0 - mean) / deviation } }
        let stems = apply(standardized).map { $0 * deviation + mean }
        return NFKMLXDemucsStems(sources: sources, channels: mix.count, length: mix.first?.count ?? 0, samples: stems)
    }

    /// The mean and the unbiased deviation of the mono mix, which `separate.py` standardizes the track by
    /// and restores on the stems.
    ///
    /// @discussion The reference divides by the deviation whatever it is, so a track of one value becomes
    /// not-a-number. Such a track is left at its own level.
    static func statistics(_ mix: [[Float]]) -> (mean: Float, deviation: Float) {
        let length = mix.first?.count ?? 0
        guard length > 1 else { return (0, 1) }
        var mono = [Double](repeating: 0, count: length)
        for channel in mix {
            for index in 0 ..< length {
                mono[index] += Double(channel[index])
            }
        }
        let scale = 1 / Double(mix.count)
        let mean = mono.reduce(0, +) * scale / Double(length)
        let squares = mono.reduce(0) { $0 + ($1 * scale - mean) * ($1 * scale - mean) }
        let deviation = (squares / Double(length - 1)).squareRoot()
        guard deviation > 0, deviation.isFinite else { return (0, 1) }
        return (Float(mean), Float(deviation))
    }

    /// `apply_model`'s triangular weight over one segment, 1 at its middle, so the overlap of two segments
    /// is a linear transition.
    static func weights(segment: Int) -> [Float] {
        weights(segment: segment, count: segment)
    }

    /// The first `count` values of ``weights(segment:)``, the part a chunk of `count` samples reads.
    static func weights(segment: Int, count: Int) -> [Float] {
        let half = segment / 2
        let peak = Float(segment - half)
        return (0 ..< min(count, segment)).map { index in
            Float(index < half ? index + 1 : segment - index) / peak
        }
    }

    /// `apply_model` at `split=True` with `shifts`. Returns `[sources, channels, length]` flattened.
    static func applied(_ mix: [[Float]], sources: Int, segment: Int, validLength: (Int) -> Int,
                        shifts: NFKMLXDemucsShifts = .none, forward: (MLXArray) -> MLXArray) -> [Float] {
        let length = mix.first?.count ?? 0
        let rows = sources * mix.count
        func pass(_ base: [[Float]], _ offset: Int, _ count: Int) -> [Float] {
            estimated(base, offset: offset, chunkLength: count, validLength: validLength, forward: forward)
        }
        guard shifts.count > 0 else {
            return split(length: length, rows: rows, segment: segment) { pass(mix, $0, $1) }
        }
        switch shifts.scope {
        case .eachSegment:
            return split(length: length, rows: rows, segment: segment) { offset, chunkLength in
                shifted(mix, offset: offset, length: chunkLength, rows: rows, shifts: shifts, estimate: pass)
            }
        case .wholeTrack:
            return shifted(mix, offset: 0, length: length, rows: rows, shifts: shifts) { base, start, count in
                split(length: count, rows: rows, segment: segment) { pass(base, start + $0, $1) }
            }
        }
    }

    /// `apply_model`'s `split` over `length` samples: chunks of `segment` samples every three quarters of a
    /// segment, each estimated by `estimate(offset, chunkLength)` as `[rows, chunkLength]` flattened, and
    /// summed under the triangular weight. Returns `[rows, length]` flattened.
    static func split(length: Int, rows: Int, segment: Int, estimate: (Int, Int) -> [Float]) -> [Float] {
        var output = [Float](repeating: 0, count: rows * length)
        var weightSum = [Float](repeating: 0, count: length)
        let weight = weights(segment: segment, count: min(length, segment))
        let step = max(Int((1 - overlap) * Double(segment)), 1)

        for offset in stride(from: 0, to: length, by: step) {
            let chunkLength = min(length - offset, segment)
            let values = estimate(offset, chunkLength)
            for row in 0 ..< rows {
                let outputBase = row * length + offset
                let chunkBase = row * chunkLength
                for index in 0 ..< chunkLength {
                    output[outputBase + index] += weight[index] * values[chunkBase + index]
                }
            }
            for index in 0 ..< chunkLength {
                weightSum[offset + index] += weight[index]
            }
        }
        for row in 0 ..< rows {
            for index in 0 ..< length {
                output[row * length + index] /= weightSum[index]
            }
        }
        return output
    }

    /// `apply_model`'s `shifts` branch over `length` samples of `mix` from `offset`. The span is padded by
    /// `shifts.maximum` on both sides with the track's own samples, and zeros past its ends. Each pass draws
    /// a shift `d`, estimates the `length + maximum − d` padded samples from `d`, and keeps its output from
    /// `maximum − d` on. Returns the mean of the passes, `[rows, length]` flattened.
    ///
    /// `estimate(base, start, count)` returns `[rows, count]` flattened for `count` samples of `base` from
    /// `start`, reading the samples of `base` around them.
    static func shifted(_ mix: [[Float]], offset: Int, length: Int, rows: Int, shifts: NFKMLXDemucsShifts,
                        estimate: ([[Float]], Int, Int) -> [Float]) -> [Float] {
        let maximum = shifts.maximum
        let span = length + 2 * maximum
        let flat = padded(mix, offset: offset, chunkLength: length, to: span)
        let base = (0 ..< mix.count).map { Array(flat[($0 * span) ..< (($0 + 1) * span)]) }
        var output = [Float](repeating: 0, count: rows * length)
        for _ in 0 ..< shifts.count {
            let shift = min(max(shifts.draw(maximum), 0), maximum)
            let count = length + maximum - shift
            let values = estimate(base, shift, count)
            let skip = maximum - shift
            for row in 0 ..< rows {
                for index in 0 ..< length {
                    output[row * length + index] += values[row * count + skip + index]
                }
            }
        }
        let passes = Float(shifts.count)
        return output.map { $0 / passes }
    }

    /// One forward over `chunkLength` samples of `mix` from `offset`, run at its valid length with the
    /// samples of `mix` around it (`TensorChunk.padded`) and center-trimmed. Returns `[rows, chunkLength]`
    /// flattened.
    static func estimated(_ mix: [[Float]], offset: Int, chunkLength: Int, validLength: (Int) -> Int,
                          forward: (MLXArray) -> MLXArray) -> [Float] {
        let valid = validLength(chunkLength)
        let input = padded(mix, offset: offset, chunkLength: chunkLength, to: valid)
        let estimate = centerTrimmed(forward(MLXArray(input, [mix.count, valid])), to: chunkLength)
        eval(estimate)
        return estimate.asArray(Float.self)
    }

    /// `TensorChunk.padded`: the chunk centered in `target` samples, the track's own samples on both
    /// sides where it has them and zeros past its ends. Returns `[channels, target]` flattened.
    static func padded(_ mix: [[Float]], offset: Int, chunkLength: Int, to target: Int) -> [Float] {
        let length = mix.first?.count ?? 0
        let start = offset - (target - chunkLength) / 2
        let from = max(0, start)
        let through = min(length, start + target)
        var input = [Float](repeating: 0, count: mix.count * target)
        for (channel, samples) in mix.enumerated() {
            let base = channel * target + (from - start)
            for index in from ..< through {
                input[base + index - from] = samples[index]
            }
        }
        return input
    }

    /// The reference's `center_trim` over the last axis: an odd difference drops its extra sample on the right.
    static func centerTrimmed(_ stems: MLXArray, to length: Int) -> MLXArray {
        let delta = stems.dim(2) - length
        guard delta > 0 else { return stems }
        return stems[0..., 0..., (delta / 2) ..< (stems.dim(2) - (delta - delta / 2))]
    }
}

/// Registration and weight loading for Demucs.
@objc(NFKMLXDemucs)
public final class NFKMLXDemucs: NSObject {

    @objc public static let modelName = "demucs"

    static func makeNet(_ configuration: NFKMLXDemucsConfiguration = NFKMLXDemucsConfiguration()) -> NFKMLXDemucsNet {
        NFKMLXDemucsNet(configuration)
    }

    /// Builds a Demucs stem-separation backend directly from optional local weights — no registry
    /// required. The checkpoint's width, depth, bottleneck layers, and stem count are read from the file,
    /// so a network trained at another size loads. A nil `weightsURL` builds random weights at the
    /// release's geometry (`isReady` is true). Reads audio under
    /// `NFKInputAudio`, returns a stem `NFKAudioAsset` under each of "drums"/"bass"/"other"/"vocals".
    /// Run inference off the render thread.
    @objc(backendWithWeightsURL:error:)
    public static func backend(weightsURL: URL?) throws -> any NFKInferenceBackend {
        let net = try network(weightsURL: weightsURL)
        let holder = NFKMLXDemucsHolder(net)
        return NFKMLXDemucsBackend(net: holder.net)
    }

    /// Downloads the checkpoint from Hugging Face, then builds — no registry required.
    /// Blocking on the network; run off the render thread.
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

    /// Registers Demucs (`demucs`) with `NFKMLXModelRegistry`, delegating to `backend(weightsURL:)`.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName) { weightsURL in try backend(weightsURL: weightsURL) }
    }

    /// The reference stores each block as an `nn.Sequential`, so its checkpoint keys are positional:
    /// `encoder.N.0` is the strided convolution and `encoder.N.2` the 1×1 before the GLU, while
    /// `decoder.N.0` is the channel mixer and `decoder.N.2` the transposed convolution. Map those onto
    /// the module's names; a checkpoint already in the module's layout passes through unchanged.
    static func remapReferenceKey(_ key: String) -> String {
        let parts = key.split(separator: ".").map(String.init)
        guard parts.count >= 4, parts[0] == "encoder" || parts[0] == "decoder", Int(parts[1]) != nil else {
            return key
        }
        let tail = parts[3...].joined(separator: ".")
        switch (parts[0], parts[2]) {
        case ("encoder", "0"): return "encoder.\(parts[1]).conv1.\(tail)"
        case ("encoder", "2"): return "encoder.\(parts[1]).conv2.\(tail)"
        case ("decoder", "0"): return "decoder.\(parts[1]).conv1.\(tail)"
        case ("decoder", "2"): return "decoder.\(parts[1]).convt.conv.\(tail)"
        default: return key
        }
    }

    /// Loads a safetensors checkpoint — the reference layout or the module's own. Block keys are
    /// Sequential indices (see ``remapReferenceKey(_:)``); convolution weights transpose from PyTorch's
    /// layout (3-D Conv1d `[out,in,k]` → `[out,k,in]`, 4-D `[out,in,kH,kW]` → `[out,kH,kW,in]`); and the
    /// decoder's transposed convolutions need their own fix, because PyTorch stores `ConvTranspose1d` as
    /// `[in, out, kernel]` while the module's `ConvTransposed2d` over a singleton width expects
    /// `[out, kernel, 1, in]`. The plain Conv1d transpose would silently mis-shape those.
    static func loadWeights(into net: NFKMLXDemucsNet, from url: URL) throws {
        let checkpoint = try NFKMLXWeights.materializedCheckpoint(url: url)
        let raw = checkpoint.arrays
        var mapped = raw.compactMap { key, value -> (String, MLXArray)? in
            if isBottleneckKey(key) { return nil }              // handled below: two biases fold into one
            let name = remapReferenceKey(key)
            if checkpoint.needsConvTranspose, name.hasSuffix("convt.conv.weight"), value.ndim == 3 {
                return (name, value.transposed(1, 2, 0).expandedDimensions(axis: 2))
            }
            if checkpoint.needsConvTranspose, value.ndim == 4 { return (name, value.transposed(0, 2, 3, 1)) }
            if checkpoint.needsConvTranspose, value.ndim == 3 { return (name, value.transposed(0, 2, 1)) }
            return (name, value)
        }
        mapped += bottleneckWeights(from: raw)
        try NFKMLXWeights.apply(mapped, to: net)
    }

    private static func isBottleneckKey(_ key: String) -> Bool {
        key.hasPrefix("lstm.lstm.weight_") || key.hasPrefix("lstm.lstm.bias_")
    }

    /// Maps the reference's `lstm.lstm.*_l<N>[_reverse]` tensors onto the module's stacked `LSTM` layers.
    /// PyTorch keeps the input and hidden biases separate and adds both each step, while MLX carries a
    /// single bias, so the two fold together. The gate order is `i, f, g, o` in both, so the matrices
    /// transfer unchanged.
    private static func bottleneckWeights(from raw: [String: MLXArray]) -> [(String, MLXArray)] {
        var result = [(String, MLXArray)]()
        for layer in 0 ..< 32 {
            guard raw["lstm.lstm.weight_ih_l\(layer)"] != nil else { break }
            for (suffix, module) in [("", "lstm.lstm"), ("_reverse", "lstm.reverse")] {
                guard let inputWeight = raw["lstm.lstm.weight_ih_l\(layer)\(suffix)"] else { continue }
                result.append(("\(module).\(layer).Wx", inputWeight))
                if let hiddenWeight = raw["lstm.lstm.weight_hh_l\(layer)\(suffix)"] {
                    result.append(("\(module).\(layer).Wh", hiddenWeight))
                }
                var bias: MLXArray?
                for name in ["bias_ih", "bias_hh"] {
                    guard let value = raw["lstm.lstm.\(name)_l\(layer)\(suffix)"] else { continue }
                    bias = bias.map { $0 + value } ?? value
                }
                if let bias {
                    result.append(("\(module).\(layer).bias", bias))
                }
            }
        }
        return result
    }
}

private final class NFKMLXDemucsHolder: @unchecked Sendable {
    let net: NFKMLXDemucsNet
    init(_ net: NFKMLXDemucsNet) { self.net = net }
}
