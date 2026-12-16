// The Resemble Enhance speech-restoration backend: a degraded clip in, a restored 44.1 kHz clip out. The
// factory loads the released `enhancer_stage2` checkpoint (`ds/G/default/mp_rank_00_model_states.pt`).

import Foundation
import InferKit
import MLX
import MLXFFT

/// The reference's `inference` around the network: `inference_chunk`'s level handling, 30 s chunks that
/// share 1 s, and `merge_chunks`.
enum NFKMLXResembleChunks {
    /// `chunk_seconds` and `overlap_seconds` at the model's 44.1 kHz.
    static let chunkLength = 44_100 * 30
    static let overlapLength = 44_100

    /// Enhances `samples` and returns as many samples as it was given, at the level it was given.
    ///
    /// - Parameter model: the network over one peak-normalized chunk, which returns a clip at that level
    ///   and at least as long as its input.
    static func enhanced(_ samples: [Float], sampleRate: Int = 44_100, chunkLength: Int = chunkLength,
                         overlapLength: Int = overlapLength, model: ([Float]) -> [Float]) -> [Float] {
        let hop = chunkLength - overlapLength
        var chunks: [[Float]] = []
        for start in stride(from: 0, to: samples.count, by: hop) {
            let chunk = Array(samples[start ..< min(start + chunkLength, samples.count)])
            chunks.append(enhancedChunk(chunk, model: model))
        }
        return merged(chunks, chunkLength: chunkLength, hop: hop, sampleRate: sampleRate, length: samples.count)
    }

    /// `inference_chunk`: the chunk is divided by its peak for the network, the output is trimmed to the
    /// chunk's length, and the peak is multiplied back.
    static func enhancedChunk(_ samples: [Float], model: ([Float]) -> [Float]) -> [Float] {
        let peak = max(samples.reduce(Float(0)) { max($0, abs($1)) }, 1e-7)
        let output = model(samples.map { $0 / peak })
        return output.prefix(samples.count).map { $0 * peak }
    }

    /// `merge_chunks`: each chunk is placed a hop after the one before it, moved by the offset that best
    /// aligns their shared second, and crossfaded linearly over it.
    static func merged(_ chunks: [[Float]], chunkLength: Int, hop: Int, sampleRate: Int, length: Int) -> [Float] {
        guard !chunks.isEmpty else { return [] }
        let overlap = chunkLength - hop
        var signal = [Float](repeating: 0, count: length)
        for (index, chunk) in chunks.enumerated() {
            var start = index * hop
            if index > 0 {
                let head = Array(chunk.prefix(overlap)) + [Float](repeating: 0, count: max(overlap - chunk.count, 0))
                start -= offset(Array(chunks[index - 1].suffix(overlap)), head, sampleRate: sampleRate)
            }
            let fadesIn = index > 0
            let fadesOut = index < chunks.count - 1 || index == 0
            // Past the chunk's own samples the padded chunk is zero, and past `length` the result is cut.
            let first = max(0, -start)
            let last = min(chunk.count, length - start)
            guard first < last else { continue }
            for position in first ..< last {
                var value = chunk[position]
                if fadesIn && position < overlap {
                    value *= Self.rise(position, overlap: overlap)
                }
                if fadesOut && position >= hop {
                    value *= 1 - Self.rise(position - hop, overlap: overlap)
                }
                signal[start + position] += value
            }
        }
        return signal
    }

    /// `torch.linspace(0, 1, overlap)` at `position`.
    private static func rise(_ position: Int, overlap: Int) -> Float {
        overlap > 1 ? Float(position) / Float(overlap - 1) : 0
    }

    /// `compute_offset`: the shift, in 5 ms steps, at which the two clips' log-mel spectrograms correlate
    /// best, such that `first` matches `second` moved earlier by it.
    static func offset(_ first: [Float], _ second: [Float], sampleRate: Int) -> Int {
        guard first.count == second.count, !first.isEmpty else { return 0 }
        let hop = sampleRate / 200
        let spectra = MLXFFT.fft(logMel(MLXArray(first + second, [2, first.count]), sampleRate: sampleRate, hop: hop),
                                 axis: 2)
        let correlation = MLXFFT.ifft(spectra[0] * conjugate(spectra[1]), axis: 1).abs().mean(axis: 0)   // [frames]
        let frames = correlation.dim(0)
        var best = correlation.argMax().item(Int.self)
        if best > frames / 2 {
            best -= frames
        }
        return -best * hop
    }

    /// torchaudio's `MelSpectrogram(n_mels=80, f_max=sr // 2)` at a window of four hops, then `log1p`, over
    /// clips `[clips, samples]`: `[clips, 80, frames]`.
    private static func logMel(_ clips: MLXArray, sampleRate: Int, hop: Int) -> MLXArray {
        let window = hop * 4
        var size = 1
        while size < window {
            size *= 2
        }
        let stft = NFKMLXComplexSTFT(nFFT: size, hop: hop, winLength: window)
        let magnitude = stft.transform(clips).magnitude                    // [clips, bins, frames]
        let filters = htkFilters(bins: size / 2 + 1, bands: 80, maximum: Double(sampleRate / 2))
        return log1p(matmul(filters, magnitude.square()))
    }

    /// torchaudio's `melscale_fbanks` on the HTK scale with no normalization, `[bands, bins]`.
    private static func htkFilters(bins: Int, bands: Int, maximum: Double) -> MLXArray {
        let top = 2595 * log10(1 + maximum / 700)
        let points = (0 ..< bands + 2).map { 700 * (pow(10, top * Double($0) / Double(bands + 1) / 2595) - 1) }
        var bank = [Float](repeating: 0, count: bands * bins)
        for band in 0 ..< bands {
            let lower = points[band], center = points[band + 1], upper = points[band + 2]
            for bin in 0 ..< bins {
                let frequency = maximum * Double(bin) / Double(bins - 1)
                let rising = (frequency - lower) / (center - lower)
                let falling = (upper - frequency) / (upper - center)
                bank[band * bins + bin] = Float(max(0, min(rising, falling)))
            }
        }
        return MLXArray(bank, [bands, bins])
    }
}

private final class NFKResembleHolder: @unchecked Sendable {
    let net: NFKMLXResembleEnhance
    init(net: NFKMLXResembleEnhance) { self.net = net }
}

/// A Resemble Enhance backend: `NFKInputAudio` (a degraded clip, resampled to 44.1 kHz) → the restored
/// `NFKAudioAsset` under `NFKOutputAudio`. `lambd` is the denoiser strength, `tau` the prior temperature,
/// `nfe` the CFM function-evaluation budget (the `enhance()` defaults 0.5 / 0.5 / 32).
@objc(NFKMLXResembleEnhanceBackend)
public final class NFKMLXResembleEnhanceBackend: NSObject, NFKInferenceBackend {
    private let holder: NFKResembleHolder
    private let identifier: String
    private let outputDirectory: URL
    private let lambd: Float
    private let tau: Float
    private let nfe: Int

    init(net: NFKMLXResembleEnhance, identifier: String, lambd: Float, tau: Float, nfe: Int,
         outputDirectory: URL = FileManager.default.temporaryDirectory) {
        holder = NFKResembleHolder(net: net)
        self.identifier = identifier
        self.lambd = lambd
        self.tau = tau
        self.nfe = nfe
        self.outputDirectory = outputDirectory
        super.init()
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { identifier }

    /// The request parameters the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedParameterKeys: Set<String> { [] }

    /// The request inputs the backend reads. Introduced in InferKit 0.4.0.
    @objc public var supportedInputKeys: Set<String> { [NFKInputAudio] }

    /// The result keys the backend writes. Introduced in InferKit 0.4.0.
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputAudio] }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        guard let (samples, sampleRate) = Self.audio(from: request) else { throw NFKMLXError.unsupportedInput }
        let input = sampleRate == 44100 ? samples : NFKMLXAudioRate.matched(samples, from: sampleRate, to: 44100)
        let stream = NFKMLXResembleChunks.enhanced(input) { chunk in
            let wav = holder.net.enhance(chunk, lambd: lambd, tau: tau, nfe: nfe)   // [1, samples, 1]
            eval(wav)
            return wav[0][0..., 0].asArray(Float.self)
        }
        let url = outputDirectory.appendingPathComponent("resemble-enhance-\(UUID().uuidString).wav")
        try NFKMLXWaveFile.write(samples: stream, sampleRate: 44100, to: url)
        let asset = NFKAudioAsset(fileURL: url, durationSeconds: Double(stream.count) / 44100,
                                  sampleRate: 44100, channelCount: 1)
        return NFKInferenceResult(outputs: [NFKOutputAudio: asset])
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

extension NFKMLXResembleEnhanceFactory {
    /// Builds a runnable backend from the `enhancer_stage2` model-states checkpoint.
    @objc(backendWithCheckpointURL:lambd:tau:nfe:error:)
    public static func backend(checkpointURL: URL, lambd: Float, tau: Float, nfe: Int) throws -> any NFKInferenceBackend {
        let net = makeNet()
        try loadWeights(into: net, from: checkpointURL)
        return NFKMLXResembleEnhanceBackend(net: net, identifier: modelName, lambd: lambd, tau: tau, nfe: nfe)
    }

    /// Builds the backend from an `enhancer_stage2` directory (holding `ds/G/default/mp_rank_00_model_states.pt`).
    /// A nil directory builds random-weight networks.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL?) throws -> any NFKInferenceBackend {
        let net = makeNet()
        if let directoryURL {
            let ckpt = directoryURL.appendingPathComponent("ds/G/default/mp_rank_00_model_states.pt")
            let path = FileManager.default.fileExists(atPath: ckpt.path) ? ckpt : directoryURL
            try loadWeights(into: net, from: path)
        }
        return NFKMLXResembleEnhanceBackend(net: net, identifier: modelName, lambd: 0.5, tau: 0.5, nfe: 32)
    }

    /// The released checkpoint's path in the repo. The build reads it alone; the hyperparameters are
    /// the release's `hparams.yaml` values, compiled in.
    static let checkpointFile = "enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt"

    /// Downloads the `enhancer_stage2` checkpoint (`ResembleAI/resemble-enhance`, public) and builds
    /// the backend.
    ///
    /// @discussion The download is the one DeepSpeed model-states file, about 713 MB. A file already
    /// in the cache is not fetched again. The call blocks on the network, so run it off the main and
    /// render threads. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let checkpoint = try NFKMLXReleaseDownload.hub(cacheDirectoryURL: cacheDirectoryURL)
                .fetchFile(repo: repo, revision: revision, path: checkpointFile)
            let stageDirectory = checkpointFile.split(separator: "/").dropFirst()
                .reduce(checkpoint) { folder, _ in folder.deletingLastPathComponent() }
            return try backend(directoryURL: stageDirectory)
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

    /// Registers the backend under `resemble-enhance` for the by-name registry.
    @objc public static func register() {
        NFKMLXModelRegistry.register(name: modelName) { url in try backend(directoryURL: url) }
    }
}
