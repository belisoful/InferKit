// VoiceRestore end to end: the BigVGAN mel front end, the conditional-flow-matching midpoint sampler, and
// the audio→audio restoration backend. The mel reproduces BigVGAN's `meldataset.mel_spectrogram`
// (n_fft 1024, hop 256, win 1024, fmin 0, fmax 12000, Hann, center=False with a reflect pad of
// `(n_fft-hop)/2`, magnitude `sqrt(·+1e-9)`, `log(clamp(·, 1e-5))`); the sampler reproduces
// `VoiceRestore.sample` (`torchdiffeq` fixed-step `midpoint`, `times = linspace(0, 1, steps)`, classifier-
// free guidance) with an injectable initial noise for parity.

import Foundation
import InferKit
import MLX
import MLXFFT
import MLXNN

/// The BigVGAN log-mel front end (`meldataset.mel_spectrogram`), reusing the shared Slaney filterbank.
struct NFKMLXVoiceRestoreMel {
    let nFFT: Int, hop: Int, sampleRate: Int, numMels: Int
    let fMax: Float
    let window: [Float]
    let filters: MLXArray                                              // [bins, numMels]

    /// The BigVGAN 24 kHz geometry by default; MossFormer2 SR reads it at 48 kHz over 80 bands to 8 kHz.
    init(sampleRate: Int = 24000, nFFT: Int = 1024, hop: Int = 256, numMels: Int = 100, fMax: Float = 12000) {
        self.sampleRate = sampleRate
        self.nFFT = nFFT
        self.hop = hop
        self.numMels = numMels
        self.fMax = fMax
        let n = nFFT
        window = (0 ..< n).map { 0.5 - 0.5 * cosf(2 * .pi * Float($0) / Float(n)) }   // periodic Hann
        filters = NFKMLXMel.melFilters(sampleRate: sampleRate, bins: n / 2 + 1, nMels: numMels, fMinimum: 0, fMaximum: fMax)
    }

    /// `samples` → `[1, frames, numMels]` log-mel.
    func callAsFunction(_ samples: [Float]) -> MLXArray {
        let pad = (nFFT - hop) / 2                                     // 384, reflect
        var padded: [Float]
        if samples.count > pad {
            padded = (1 ... pad).reversed().map { samples[$0] } + samples
                   + (0 ..< pad).map { samples[samples.count - 2 - $0] }
        } else {
            padded = [Float](repeating: 0, count: pad) + samples + [Float](repeating: 0, count: pad)
        }
        if padded.count < nFFT { padded += [Float](repeating: 0, count: nFFT - padded.count) }
        let frames = 1 + (padded.count - nFFT) / hop                   // center = false
        var frameData = [Float](repeating: 0, count: frames * nFFT)
        for f in 0 ..< frames {
            for j in 0 ..< nFFT { frameData[f * nFFT + j] = padded[f * hop + j] * window[j] }
        }
        let frameArray = frameData.withUnsafeBufferPointer { MLXArray($0, [frames, nFFT]) }
        let spectrum = MLXFFT.rfft(frameArray, axis: 1)                // [frames, bins]
        let magnitude = sqrt(spectrum.realPart() * spectrum.realPart() + spectrum.imaginaryPart() * spectrum.imaginaryPart() + 1e-9)
        let mel = matmul(magnitude, filters)                          // [frames, numMels]
        return log(maximum(mel, MLXArray(1e-5))).reshaped([1, frames, numMels])
    }
}

/// The conditional-flow-matching sampler (`VoiceRestore.sample`): a fixed-step midpoint ODE from `t=0` to
/// `t=1` over `steps` points, `dx/dt = v_θ(x_t, t | degraded_mel)` under classifier-free guidance.
enum NFKMLXVoiceRestoreSampler {
    /// `processed [1, T, 100]` (the degraded mel) → the restored mel `[1, T, 100]`. `noise` is the initial
    /// state `y0` (random when nil); passing the reference's `y0` makes the trajectory reproducible.
    static func sample(_ net: NFKMLXVoiceRestore, processed: MLXArray, steps: Int, cfgStrength: Float,
                       noise: MLXArray? = nil) -> MLXArray {
        let times = (0 ..< steps).map { Float($0) / Float(steps - 1) }
        var y = noise ?? MLXRandom.normal(processed.shape)
        func odeFn(_ t: Float, _ x: MLXArray) -> MLXArray {
            net.guided(x, times: MLXArray([t]), cond: processed, cfgStrength: cfgStrength)
        }
        for i in 0 ..< steps - 1 {
            let dt = times[i + 1] - times[i]
            let k1 = odeFn(times[i], y)
            let k2 = odeFn(times[i] + dt / 2, y + (dt / 2) * k1)       // midpoint
            y = y + dt * k2
            eval(y)
        }
        return y
    }
}

/// `inference_long.py`'s long-form restoration: overlapping windows restored one at a time and joined by a
/// weighted overlap-add with a linear crossfade.
enum NFKMLXVoiceRestoreWindows {
    /// The script's window, 5 s at 24 kHz.
    static let windowSamples = 120_000
    /// The script's `--overlap` default: each window shares half its length with the next.
    static let overlap = 0.5

    /// Restores `samples` window by window and returns as many samples as it was given.
    ///
    /// - Windows of `window` samples start every `window · (1 − overlap)` samples; the last is padded
    ///   with zeros.
    /// - `restore` returns each window's restored samples, at most `window` of them.
    /// - Every window but the first fades in over the shorter of a quarter window and one step, and every
    ///   window but the last fades out over the same length. The sum is divided by the summed weights.
    ///
    /// @discussion The script then scales the result to a peak of 1 (``peakNormalized(_:)``). A backend
    /// applies that step only when a request sets ``NFKMLXVoiceRestoreParameterKey/normalizesPeak``, so by
    /// default a long clip keeps the level a short one is restored at.
    static func restored(_ samples: [Float], window: Int, overlap: Double = overlap,
                         restore: ([Float]) -> [Float]) -> [Float] {
        let step = max(Int(Double(window) * (1 - overlap)), 1)
        let total = samples.count
        let count = max(Int((Double(total - window) / Double(step)).rounded(.up)) + 1, 1)
        let fade = min(step, window / 4)
        var output = [Float](repeating: 0, count: (count - 1) * step + window)
        var weights = [Float](repeating: 0, count: output.count)

        for index in 0 ..< count {
            let start = index * step
            let end = min(start + window, total)
            let chunk = Array(samples[start ..< end]) + [Float](repeating: 0, count: window - (end - start))
            var restored = Array(restore(chunk).prefix(window))
            var weight = [Float](repeating: 1, count: restored.count)
            let ramp = min(fade, restored.count)
            if index > 0 {
                for position in 0 ..< ramp {
                    let gain = fadeIn(position, length: fade)
                    restored[position] *= gain
                    weight[position] = gain
                }
            }
            if index < count - 1 {
                for position in 0 ..< ramp {
                    let gain = 1 - fadeIn(position, length: fade)
                    let target = restored.count - ramp + position
                    restored[target] *= gain
                    weight[target] = gain
                }
            }
            for position in 0 ..< restored.count {
                output[start + position] += restored[position]
                weights[start + position] += weight[position]
            }
        }
        for position in 0 ..< output.count where weights[position] > 0 {
            output[position] /= weights[position]
        }
        return Array(output.prefix(total))
    }

    /// `inference_long.py`'s last step: the samples divided by their largest magnitude, or by 1e-6 when that
    /// is smaller.
    static func peakNormalized(_ samples: [Float]) -> [Float] {
        let peak = max(samples.reduce(0) { max($0, abs($1)) }, 1e-6)
        return samples.map { $0 / peak }
    }

    /// `torch.linspace(0, 1, length)` at `position`.
    private static func fadeIn(_ position: Int, length: Int) -> Float {
        length > 1 ? Float(position) / Float(length - 1) : 0
    }
}

// MARK: - Backend

private final class NFKVRRestoreHolder: @unchecked Sendable {
    let net: NFKMLXVoiceRestore
    let vocoder: NFKMLXBigVGAN
    let mel = NFKMLXVoiceRestoreMel()
    init(net: NFKMLXVoiceRestore, vocoder: NFKMLXBigVGAN) { self.net = net; self.vocoder = vocoder }
}

/// The request parameters the VoiceRestore backend reads.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXVoiceRestoreParameterKey)
public final class NFKMLXVoiceRestoreParameterKey: NSObject {
    /// Whether the restored audio is scaled to a peak of 1, as `inference_long.py` writes it, as a Boolean
    /// `NSNumber` (default false). The default keeps the level the restoration produces. Introduced in
    /// InferKit 0.4.0.
    @objc public static let normalizesPeak = "NFKMLXParameterVoiceRestoreNormalizesPeak"
}

/// A VoiceRestore speech-restoration backend: `NFKInputAudio` (a degraded clip, resampled to 24 kHz) →
/// the restored `NFKAudioAsset` under `NFKOutputAudio`. A request scales the result to a peak of 1 under
/// ``NFKMLXVoiceRestoreParameterKey/normalizesPeak``.
@objc(NFKMLXVoiceRestoreBackend)
public final class NFKMLXVoiceRestoreBackend: NSObject, NFKInferenceBackend {
    private let holder: NFKVRRestoreHolder
    private let identifier: String
    private let outputDirectory: URL
    private let steps: Int
    private let cfgStrength: Float
    private let windowSamples: Int

    init(net: NFKMLXVoiceRestore, vocoder: NFKMLXBigVGAN, identifier: String, steps: Int, cfgStrength: Float,
         windowSamples: Int = NFKMLXVoiceRestoreWindows.windowSamples,
         outputDirectory: URL = FileManager.default.temporaryDirectory) {
        holder = NFKVRRestoreHolder(net: net, vocoder: vocoder)
        self.identifier = identifier
        self.steps = steps
        self.cfgStrength = cfgStrength
        self.windowSamples = windowSamples
        self.outputDirectory = outputDirectory
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { [NFKMLXVoiceRestoreParameterKey.normalizesPeak] }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { [NFKInputAudio] }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputAudio] }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try runInference(for: request, restore: restore)
    }

    /// The result of `request` with `restore` as the restoration step, which takes and returns a 24 kHz clip.
    func runInference(for request: NFKInferenceRequest, restore: ([Float]) -> [Float]) throws -> NFKInferenceResult {
        guard let (samples, sampleRate) = Self.audio(from: request) else { throw NFKMLXError.unsupportedInput }
        let input = sampleRate == 24000 ? samples : NFKMLXAudioRate.matched(samples, from: sampleRate, to: 24000)
        let restored = restore(input)
        let normalizesPeak = (request.parameter(forKey: NFKMLXVoiceRestoreParameterKey.normalizesPeak) as? NSNumber)?.boolValue ?? false
        let stream = normalizesPeak ? NFKMLXVoiceRestoreWindows.peakNormalized(restored) : restored
        let url = outputDirectory.appendingPathComponent("voicerestore-\(UUID().uuidString).wav")
        try NFKMLXWaveFile.write(samples: stream, sampleRate: 24000, to: url)
        let asset = NFKAudioAsset(fileURL: url, durationSeconds: Double(stream.count) / 24000,
                                  sampleRate: 24000, channelCount: 1)
        return NFKInferenceResult(outputs: [NFKOutputAudio: asset])
    }

    /// Restores a 24 kHz clip. A clip whose mel fits the transformer's position table runs in one pass, as
    /// the reference's `forward` runs it. A longer one has no positions for its tail, so it is restored
    /// in windows (``NFKMLXVoiceRestoreWindows``), each window drawing its own initial noise.
    func restore(_ samples: [Float]) -> [Float] {
        let mel = holder.mel(samples)
        guard mel.dim(1) > holder.net.config.maxSeqLen else { return restoreMel(mel) }
        return NFKMLXVoiceRestoreWindows.restored(samples, window: windowSamples) { restoreMel(holder.mel($0)) }
    }

    /// One pass: the degraded mel through the sampler and the vocoder.
    private func restoreMel(_ mel: MLXArray) -> [Float] {
        let restored = NFKMLXVoiceRestoreSampler.sample(holder.net, processed: mel, steps: steps, cfgStrength: cfgStrength)
        let wav = holder.vocoder(restored)                            // [1, T·256, 1]
        eval(wav)
        return wav[0][0..., 0].asArray(Float.self)
    }

    @objc(submitInferenceJobForRequest:)
    public func submitInferenceJob(for request: NFKInferenceRequest) -> NFKInferenceJob {
        let job = NFKInferenceJob()
        Task.detached(priority: .userInitiated) {
            do { job.finish(with: try self.runInference(for: request)) }
            catch { job.finish(withError: error as NSError) }
        }
        return job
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

// MARK: - Backend factory

extension NFKMLXVoiceRestoreFactory {
    /// Builds a runnable VoiceRestore backend from a transformer checkpoint and a BigVGAN generator.
    @objc(backendWithWeightsURL:vocoderURL:steps:cfgStrength:error:)
    public static func backend(weightsURL: URL, vocoderURL: URL, steps: Int, cfgStrength: Float) throws -> any NFKInferenceBackend {
        let net = makeNet()
        try loadWeights(into: net, from: weightsURL)
        let vocoder = NFKMLXBigVGAN(.init())
        try vocoder.loadWeights(from: vocoderURL)
        return NFKMLXVoiceRestoreBackend(net: net, vocoder: vocoder, identifier: modelName, steps: steps, cfgStrength: cfgStrength)
    }

    /// Builds the backend from a directory holding the transformer checkpoint (`voicerestore.safetensors`
    /// or `pytorch_model.bin`) and `bigvgan_generator.pt`. A nil directory builds random-weight nets.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL?) throws -> any NFKInferenceBackend {
        let net = makeNet()
        let vocoder = NFKMLXBigVGAN(.init())
        if let directoryURL {
            let fm = FileManager.default
            let transformer = ["voicerestore.safetensors", "pytorch_model.bin"]
                .map { directoryURL.appendingPathComponent($0) }
                .first { fm.fileExists(atPath: $0.path) }
            guard let transformer else { throw NFKMLXError.weightsMismatch("voicerestore transformer checkpoint not found in \(directoryURL.path)") }
            try loadWeights(into: net, from: transformer)
            try vocoder.loadWeights(from: directoryURL.appendingPathComponent("bigvgan_generator.pt"))
        }
        return NFKMLXVoiceRestoreBackend(net: net, vocoder: vocoder, identifier: modelName, steps: 32, cfgStrength: 0.5)
    }

    /// The transformer checkpoint's candidate names in the transformer repo, in preference order.
    static let weightFiles = ["voicerestore.safetensors", "pytorch_model.bin"]
    /// The repo that publishes the BigVGAN v2 vocoder the transformer's mel is decoded with.
    static let vocoderRepo = "nvidia/bigvgan_v2_24khz_100band_256x"
    static let vocoderFile = "bigvgan_generator.pt"

    /// Downloads the transformer checkpoint from `repo` (`jadechoghari/VoiceRestore`) and the vocoder
    /// from `nvidia/bigvgan_v2_24khz_100band_256x`, then builds the backend as
    /// ``backend(directoryURL:)`` does.
    ///
    /// @discussion The download is `pytorch_model.bin` (about 1.2 GB) and `bigvgan_generator.pt`
    /// (about 450 MB); both repos are public. `revision` applies to `repo`; the vocoder comes from
    /// its repo's `main`. A file already in the cache is not fetched again. The call blocks on the
    /// network, so run it off the main and render threads. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let hub = NFKMLXReleaseDownload.hub(cacheDirectoryURL: cacheDirectoryURL)
            let transformerHold = try hub.holdRelease(repo: repo, revision: revision)
            defer { transformerHold?.invalidate() }
            let vocoderHold = try hub.holdRelease(repo: vocoderRepo, revision: nil)
            defer { vocoderHold?.invalidate() }
            let transformer = try NFKMLXReleaseDownload.firstServed(weightFiles, hub: hub, repo: repo, revision: revision)
            let vocoder = try hub.fetchFile(repo: vocoderRepo, revision: nil, path: vocoderFile)
            return try backend(weightsURL: transformer, vocoderURL: vocoder, steps: 32, cfgStrength: 0.5)
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:)``. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }
}
