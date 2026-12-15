//
//  NFKMLXReferenceParityTests.swift
//  InferKitMLXTests
//
//  Numerical comparison against each model's reference implementation — the only check that catches a
//  wrong-but-plausible output. Visual inspection passed SAM while it was missing its entire input
//  normalization, and passed Depth Anything for the same reason (its output is min-max normalized, so a
//  wrong input distribution still yields a sensible-looking map).
//
//  `Tools/reference-parity/run_reference.py <model> <file>` writes a safetensors record holding both the
//  raw plate it used (`input_image`, `[H, W, 3]` in 0...1, unpreprocessed) and the reference's result
//  (`output`). These tests feed the SAME plate to the MLX model and compare. Sharing the tensor keeps
//  image decoding out of the comparison while each side still applies its own preprocessing, so a
//  preprocessing bug shows up as a mismatch instead of hiding.
//
//  Point IK_PARITY_<MODEL> at the record in ~/.inferkit-validation.json; each test skips without it.
//

import XCTest
import CoreGraphics
import ImageIO
import InferKit
import MLX
import MLXNN
import MLXOptimizers
@testable import InferKitMLX

final class NFKMLXReferenceParityTests: XCTestCase {

    // Each parity test loads a model, several of them by the tens of gigabytes, and MLX's GPU cache
    // survives from one test to the next inside a process. Left alone, the accumulation starves the
    // largest float32 forward (Gemma E2B, ~20 GB) into a Metal command-buffer TIMEOUT — a process
    // kill, not a failure — once enough tests run before it. Measured: the same test passes in 25 s
    // alone and dies mid-suite. Clearing between tests keeps every test's footprint its own.
    override func setUpWithError() throws {
        try super.setUpWithError()
        try requireMLXRuntime()       // every test here evaluates MLX arrays
    }

    override func tearDown() {
        // Clearing the cache reaches MLX's runtime, which needs a Metal library it can find.
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    private lazy var config: [String: String] = {
        var merged = ProcessInfo.processInfo.environment
        let url = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".inferkit-validation.json")
        if let data = try? Data(contentsOf: url),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
            json.forEach { merged[$0.key] = $0.value }
        }
        return merged
    }()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    /// Loads a reference record, returning the shared plate and the reference result.
    private func record(_ key: String) throws -> (input: MLXArray, output: MLXArray) {
        guard let path = config[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key) to a record from Tools/reference-parity/run_reference.py")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard let input = arrays["input_image"], let output = arrays["output"] else {
            throw NFKMLXError.noOutput
        }
        return (input, output)
    }

    /// The shared plate as a `CGImage`, so the model runs through its real public path.
    private func image(from tensor: MLXArray) throws -> CGImage {
        let (height, width) = (tensor.shape[0], tensor.shape[1])
        let values = (tensor * 255).asArray(Float.self)
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        for pixel in 0 ..< (width * height) {
            for channel in 0 ..< 3 {
                bytes[pixel * 4 + channel] = UInt8(max(0, min(255, values[pixel * 3 + channel].rounded())))
            }
        }
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
    }

    private func grayValues(_ image: CGImage) -> [Double] {
        let width = image.width, height = image.height
        var buffer = [UInt8](repeating: 0, count: width * height * 4)
        let context = CGContext(data: &buffer, width: width, height: height, bitsPerComponent: 8,
                                bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return stride(from: 0, to: buffer.count, by: 4).map { Double(buffer[$0]) / 255.0 }
    }

    private func rgbValues(_ image: CGImage) -> [Double] {
        let width = image.width, height = image.height
        var buffer = [UInt8](repeating: 0, count: width * height * 4)
        let context = CGContext(data: &buffer, width: width, height: height, bitsPerComponent: 8,
                                bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return (0 ..< width * height).flatMap { pixel in
            (0 ..< 3).map { Double(buffer[pixel * 4 + $0]) / 255.0 }
        }
    }

    /// Runs a model's real public path over the record's plate and reads the result back as pixels.
    /// Going through `CGImage` quantizes to eight bits, so the comparison tolerates about 1/255 —
    /// enough to catch a wrong normalization, a transposed weight, or a missing layer.
    private func pixels(from backend: any NFKInferenceBackend, plate: MLXArray, key: String = NFKOutputImage) throws -> CGImage {
        let request = NFKInferenceRequest(inputs: [NFKInputImage: try image(from: plate)])
        let result = try backend.runInference(for: request)
        guard let value = result.output(forKey: key), CFGetTypeID(value as CFTypeRef) == CGImage.typeID else {
            throw NFKMLXError.noOutput
        }
        return (value as! CGImage)
    }

    // The loop is a `while` over buffer pointers that reads each element once. In the debug build
    // `swift test` runs, a `for` over a range calls a generic iterator per element and each subscript is a
    // call. The sums stay sequential in index order, which the recorded figures depend on.
    private func cosine(_ a: [Double], _ b: [Double]) -> Double {
        var dot = 0.0, na = 0.0, nb = 0.0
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
        return (na > 0 && nb > 0) ? dot / (na.squareRoot() * nb.squareRoot()) : 0
    }

    // MARK: CLIP

    // An embedding is only useful if it lands where the reference's lands: unit length and discriminative
    // are necessary but not sufficient, and would both hold with a wrong input normalization.
    func testCLIPMatchesTheReferenceEmbedding() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_CLIP")
        let backend = try NFKMLXCLIP.backend(weightsURL: weights("IK_VAL_CLIP"))
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: try image(from: inputTensor)]))
        let ours = try XCTUnwrap(result.embedding).map(\.doubleValue)
        let reference = referenceOutput.asArray(Float.self).map(Double.init)

        XCTAssertEqual(ours.count, reference.count, "same embedding width as the reference")
        let similarity = cosine(ours, reference)
        print("VALIDATION PARITY clip: cosine against the reference embedding = \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the embedding matches the reference implementation")
    }

    // MARK: Depth Anything

    // The depth map is min-max normalized, so a wrong input distribution still looks plausible. Comparing
    // against the reference map is what distinguishes "sensible" from "correct".
    func testDepthAnythingMatchesTheReferenceMap() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_DEPTH")
        let backend = try NFKMLXDepthAnything.backend(variant: .small, weightsURL: weights("IK_VAL_DEPTH"))
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: try image(from: inputTensor)]))
        let ours = grayValues(try XCTUnwrap(result.output(forKey: NFKOutputImage).map { $0 as! CGImage }))
        let reference = referenceOutput.asArray(Float.self).map(Double.init)

        XCTAssertEqual(ours.count, reference.count, "same map size as the reference")
        let similarity = cosine(ours, reference)
        let meanAbsolute = zip(ours, reference).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(ours.count)
        print("VALIDATION PARITY depth: cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.99, "the depth map matches the reference implementation")
        XCTAssertLessThan(meanAbsolute, 0.05, "and agrees pointwise, not just in shape")
    }

    // Localizes a Depth Anything mismatch: the encoder's hooked features are the seam between the DINOv2
    // backbone and the DPT head. Agreement here with disagreement at the output means the head is at
    // fault; disagreement here means the backbone is.
    func testDepthAnythingEncoderMatchesTheReference() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_DEPTH_ENCODER")
        let net = NFKMLXDepthAnything.makeNet(.small)
        try NFKMLXDepthAnything.loadWeights(into: net, from: weights("IK_VAL_DEPTH"))

        // Feed the encoder exactly what the model's own path feeds it.
        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let mean = MLXArray([Float(0.485), 0.456, 0.406])
        let standardDeviation = MLXArray([Float(0.229), 0.224, 0.225])
        let prepared = (inputTensor.reshaped([1, height, width, 3]) - mean) / standardDeviation
        let features = net.pretrained.hookedFeatures(prepared)
        let ours = features[0]                                  // [1, tokens, dim]
        eval(ours)

        // The reference keeps the class token; this port drops it. Orient both to [tokens, dim].
        let dim = ours.shape[2]
        let reference = referenceOutput.shape[0] == dim ? referenceOutput.transposed(1, 0) : referenceOutput
        let referenceTokens = reference.shape[0]
        let trimmed = referenceTokens == ours.shape[1] + 1
            ? reference[1..., 0...]
            : reference
        let a = ours.reshaped([ours.shape[1] * dim]).asArray(Float.self).map(Double.init)
        let b = trimmed.reshaped([trimmed.shape[0] * dim]).asArray(Float.self).map(Double.init)

        XCTAssertEqual(a.count, b.count, "same hooked-feature size as the reference")
        let similarity = cosine(a, b)
        print("VALIDATION PARITY depth-encoder: cosine \(similarity) over \(a.count) values")
        XCTAssertGreaterThan(similarity, 0.99, "the DINOv2 encoder matches the reference")
    }

    // MARK: SegFormer

    // Class logits at the decode head's native quarter resolution, against the HF reference. Comparing
    // logits rather than the argmax label map keeps the check sensitive: a label map agrees wherever the
    // winning class merely survives, hiding sizeable drift underneath.
    func testSegFormerMatchesTheReferenceLogits() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_SEGFORMER")
        let net = NFKMLXSegFormerNet(.mitB0)
        try NFKMLXSegFormer.loadWeights(into: net, from: weights("IK_VAL_SEGFORMER"))
        net.train(false)                                        // the decode head's BatchNorm uses running stats

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let mean = MLXArray([Float(0.485), 0.456, 0.406])
        let standardDeviation = MLXArray([Float(0.229), 0.224, 0.225])
        let prepared = (inputTensor.reshaped([1, height, width, 3]) - mean) / standardDeviation
        let ourLogits = net.logits(prepared)                    // [1, h/4, w/4, classes]
        eval(ourLogits)

        let count = referenceOutput.size
        XCTAssertEqual(ourLogits.size, count, "same logit volume as the reference")
        let ours = ourLogits.reshaped([count]).asArray(Float.self).map(Double.init)
        let reference = referenceOutput.reshaped([count]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, reference)

        // Agreement of the predicted class, which is what the backend actually emits.
        let classes = referenceOutput.shape[2]
        var agree = 0, pixels = 0
        for pixel in stride(from: 0, to: count, by: classes) {
            var ourBest = 0, referenceBest = 0
            for c in 1 ..< classes {
                if ours[pixel + c] > ours[pixel + ourBest] { ourBest = c }
                if reference[pixel + c] > reference[pixel + referenceBest] { referenceBest = c }
            }
            if ourBest == referenceBest { agree += 1 }
            pixels += 1
        }
        let agreement = Double(agree) / Double(pixels)
        print("VALIDATION PARITY segformer: logit cosine \(similarity), label agreement \(agreement)")
        XCTAssertGreaterThan(similarity, 0.99, "the class logits match the reference implementation")
        XCTAssertGreaterThan(agreement, 0.99, "and the predicted labels agree")
    }

    // MARK: Conv-TasNet

    // Speech separation against asteroid's own model. Separation is permutation-invariant — the two
    // estimated speakers can come out in either order — so each of our outputs is matched to its best
    // reference partner before scoring, which is how separation quality is measured in the literature.
    func testConvTasNetMatchesTheReferenceSeparation() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CONVTASNET"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_CONVTASNET to a convtasnet record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"])
        let referenceEstimates = try XCTUnwrap(arrays["output"])          // [speakers, samples]

        let net = NFKMLXConvTasNetNet(.libri2Mix16k)
        try NFKMLXConvTasNet.loadWeights(into: net, from: weights("IK_VAL_CONVTASNET"))
        let ours = net.separate(waveform)                                 // [speakers, samples]
        eval(ours)

        let speakers = referenceEstimates.shape[0]
        let samples = min(ours.shape[1], referenceEstimates.shape[1])
        var best = [Double]()
        for speaker in 0 ..< speakers {
            let mine = ours[speaker, 0 ..< samples].asArray(Float.self).map(Double.init)
            let scores = (0 ..< speakers).map { other -> Double in
                let theirs = referenceEstimates[other, 0 ..< samples].asArray(Float.self).map(Double.init)
                return abs(cosine(mine, theirs))                          // sign is not meaningful here
            }
            best.append(scores.max() ?? 0)
        }
        let worst = best.min() ?? 0
        print("VALIDATION PARITY convtasnet: per-speaker best cosine \(best), worst \(worst)")
        XCTAssertGreaterThan(worst, 0.99, "both separated speakers match the reference implementation")
    }

    // MARK: Demucs

    // Music separation against the released time-domain model. Unlike speech separation this is not
    // permutation-invariant — each output channel pair is a named instrument — so every stem is scored
    // against its own reference stem.
    func testDemucsMatchesTheReferenceSeparation() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DEMUCS"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DEMUCS to a demucs record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"])                  // [channels, samples]
        let reference = try XCTUnwrap(arrays["output"])                   // [stems, channels, samples]

        let net = NFKMLXDemucs.makeNet()
        try NFKMLXDemucs.loadWeights(into: net, from: weights("IK_VAL_DEMUCS"))
        let ours = net.separate(waveform.transposed(1, 0))                // [1, samples, stems·channels]
        eval(ours)

        let (stems, channels) = (reference.shape[0], reference.shape[1])
        let samples = min(ours.shape[1], reference.shape[2])
        var scores = [Double]()
        for stem in 0 ..< stems {
            for channel in 0 ..< channels {
                let mine = ours[0, 0 ..< samples, stem * channels + channel].asArray(Float.self).map(Double.init)
                let theirs = reference[stem, channel, 0 ..< samples].asArray(Float.self).map(Double.init)
                scores.append(cosine(mine, theirs))
            }
        }
        let worst = scores.min() ?? 0
        print("VALIDATION PARITY demucs: per-stem-channel cosine \(scores), worst \(worst)")
        XCTAssertGreaterThan(worst, 0.99, "every stem matches the reference implementation")
    }

    // The denoiser is the same network in its speech configuration, so this scores the shared module
    // against the other released family — a change made for one must not break the other.
    func testDenoiserMatchesTheReferenceEnhancement() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DENOISER"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DENOISER to a denoiser record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"])                  // [samples]
        let reference = try XCTUnwrap(arrays["output"])                   // [samples]

        let net = NFKMLXDenoiser.makeNet()
        try NFKMLXDemucs.loadWeights(into: net, from: weights("IK_VAL_DENOISER"))
        let ours = net.separate(waveform)                                 // [1, samples, 1]
        eval(ours)

        let samples = min(ours.shape[1], reference.shape[0])
        let mine = ours[0, 0 ..< samples, 0].asArray(Float.self).map(Double.init)
        let theirs = reference[0 ..< samples].asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY denoiser: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the cleaned waveform matches the reference implementation")
    }

    // MARK: Silero VAD

    // Silero VAD v6 is a stateful streaming model: each 512-sample chunk carries a 64-sample look-back
    // and the LSTM state threads across chunks. Running the whole clip as one LSTM sequence has to
    // reproduce the reference's chunk-by-chunk stream, which a wrong context roll or a dropped state
    // would break silently. The reference is the released snakers4 JIT (silero_vad 6.2.1), loaded into
    // this port through its own `_model.*` weights.
    func testSileroVADMatchesTheReferenceProbabilities() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SILERO_VAD"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SILERO_VAD to a silero_vad record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"])                  // [samples]
        let reference = try XCTUnwrap(arrays["output"])                   // [chunks]

        let net = NFKMLXSileroVAD.makeNet()
        try NFKMLXSileroVAD.loadWeights(into: net, from: weights("IK_VAL_SILERO_VAD"))
        let ours = net.speechProbabilities(waveform.asArray(Float.self), sampleRate: 16000)
        let theirs = reference.asArray(Float.self)

        XCTAssertEqual(ours.count, theirs.count, "one probability per 512-sample chunk")
        let mine = ours.map(Double.init), refd = theirs.map(Double.init)
        let similarity = cosine(mine, refd)
        let maxAbsolute = zip(mine, refd).map { abs($0 - $1) }.max() ?? 0
        // The spans either implementation would emit are decided at the threshold, so agreement there is
        // what makes the ports interchangeable rather than merely close.
        let agreement = zip(mine, refd).filter { ($0 >= 0.5) == ($1 >= 0.5) }.count
        print("VALIDATION PARITY silero-vad: cosine \(similarity), max |difference| \(maxAbsolute), threshold agreement \(agreement)/\(theirs.count)")
        XCTAssertGreaterThan(similarity, 0.9999, "per-chunk speech probabilities match the reference JIT")
        XCTAssertLessThan(maxAbsolute, 1e-3, "and match pointwise, not only in direction")
        XCTAssertEqual(agreement, theirs.count, "the same chunks cross the speech threshold")
    }

    // MARK: DAC

    // The Descript Audio Codec end to end: the encoder + RVQ must assign the same codebook tokens as the
    // reference, and the decoder must reconstruct the same waveform from a given set of codes. Decoding
    // the REFERENCE codes isolates the decoder from any single code that flips on a codebook near-tie.
    func testDACMatchesTheReferenceCodesAndReconstruction() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DAC"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DAC to a dac record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"])                  // [samples]
        let referenceCodes = try XCTUnwrap(arrays["codes"])               // [codebooks, frames]
        let referenceRecon = try XCTUnwrap(arrays["output"])              // [samples], the decode of the codes

        let codec = try NFKMLXDAC.codec(configuration: .dac44kHz, weightsURL: weights("IK_VAL_DAC"))

        let (books, frames) = (referenceCodes.shape[0], referenceCodes.shape[1])
        let referenceFlat = referenceCodes.asType(.int32).asArray(Int32.self)
        let referenceGrid = (0 ..< books).map { book in (0 ..< frames).map { Int(referenceFlat[book * frames + $0]) } }

        // Codes: the encoder + RVQ assignment.
        let mine = codec.encode(waveform.asArray(Float.self))
        var agree = 0
        for book in 0 ..< books {
            for frame in 0 ..< frames where mine[book][frame] == referenceGrid[book][frame] { agree += 1 }
        }
        let agreement = Double(agree) / Double(books * frames)

        // Reconstruction: the decoder, fed the reference's codes.
        let myRecon = codec.decode(referenceGrid)
        let count = min(myRecon.count, referenceRecon.shape[0])
        let similarity = cosine(Array(myRecon.prefix(count)).map(Double.init),
                                referenceRecon[0 ..< count].asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY dac: code agreement \(agree)/\(books * frames), reconstruction cosine \(similarity)")
        XCTAssertGreaterThan(agreement, 0.99, "the encoder + RVQ assign the reference's codes")
        XCTAssertGreaterThan(similarity, 0.999, "the decoder reconstructs the reference's waveform from its codes")
    }

    // MARK: SNAC

    // The multi-scale codec: the encoder + RVQ must assign the same tokens at each codebook's own
    // temporal rate (the coarser codebooks emit fewer), and the decoder must reconstruct the same
    // waveform from a given set of codes. The reference's decoder noise block is disabled on both sides
    // (its expected contribution is zero), so the decode is deterministic and comparable.
    func testSNACMatchesTheReferenceCodesAndReconstruction() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SNAC"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SNAC to a snac record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"])
        let referenceRecon = try XCTUnwrap(arrays["output"])

        // One code stream per codebook, at that codebook's rate.
        var referenceGrid = [[Int]]()
        var index = 0
        while let stream = arrays["codes\(index)"] {
            referenceGrid.append(stream.asType(.int32).asArray(Int32.self).map(Int.init))
            index += 1
        }
        XCTAssertGreaterThan(referenceGrid.count, 1, "SNAC has several codebooks at different rates")

        let codec = try NFKMLXSNAC.codec(configuration: .snac24kHz, weightsURL: weights("IK_VAL_SNAC"))

        let mine = codec.encode(waveform.asArray(Float.self))
        XCTAssertEqual(mine.map(\.count), referenceGrid.map(\.count), "the per-codebook code counts match")
        var agree = 0, total = 0
        for (mineStream, referenceStream) in zip(mine, referenceGrid) {
            for (a, b) in zip(mineStream, referenceStream) where a == b { agree += 1 }
            total += referenceStream.count
        }

        let myRecon = codec.decode(referenceGrid, deterministic: true)
        let count = min(myRecon.count, referenceRecon.shape[0])
        let similarity = cosine(Array(myRecon.prefix(count)).map(Double.init),
                                referenceRecon[0 ..< count].asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY snac: code agreement \(agree)/\(total), reconstruction cosine \(similarity)")
        XCTAssertGreaterThan(Double(agree) / Double(total), 0.99, "the encoder + multi-scale RVQ assign the reference's codes")
        XCTAssertGreaterThan(similarity, 0.999, "the decoder reconstructs the reference's waveform from its codes")
    }

    // MARK: SigLIP 2

    // The image-text model end to end: the image embedding (attention-pooling head), the text embeddings
    // (last-token projection over the 256k-vocab tower), and the sigmoid logits must all match the
    // reference. The float plate is fed directly so the comparison is not blunted by 8-bit image
    // quantization.
    func testSigLIP2MatchesTheReferenceEmbeddingsAndLogits() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SIGLIP2"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SIGLIP2 to a siglip2 record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let plate = try XCTUnwrap(arrays["input_image"])                  // [224, 224, 3] in 0…1
        let referenceImage = try XCTUnwrap(arrays["output"])              // [768]
        let referenceText = try XCTUnwrap(arrays["text_embeds"])          // [texts, 768]
        let tokens = try XCTUnwrap(arrays["tokens"])                      // [texts, 64] int
        let referenceLogits = try XCTUnwrap(arrays["logits"])             // [texts]

        let net = NFKMLXSigLIP2.makeNet(.base)
        try NFKMLXSigLIP2.loadWeights(into: net, from: weights("IK_VAL_SIGLIP2"))

        let pixels = plate.reshaped([1, plate.shape[0], plate.shape[1], 3]) * 2 - 1
        let ids = tokens.asType(.int32)

        // Localize any vision mismatch: the embeddings seam and the post-layernorm hidden (pre-head).
        if let patchEmbeds = arrays["patch_embeds"], let visionLast = arrays["vision_last"] {
            let myEmbeds = net.vision.embeddings(pixels); eval(myEmbeds)
            let embedCosine = cosine(myEmbeds.reshaped([-1]).asArray(Float.self).map(Double.init),
                                     patchEmbeds.reshaped([-1]).asArray(Float.self).map(Double.init))
            var hidden = myEmbeds
            for layer in net.vision.encoder.layers { hidden = layer(hidden) }
            hidden = net.vision.postLayerNorm(hidden); eval(hidden)
            let lastCosine = cosine(hidden.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    visionLast.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM siglip2: embeddings cosine \(embedCosine), post-layernorm cosine \(lastCosine)")
        }

        let image = net.imageEmbedding(pixels)[0].asArray(Float.self).map(Double.init)
        let imageSimilarity = cosine(image, referenceImage.asArray(Float.self).map(Double.init))

        let text = net.textEmbedding(ids)                                 // [texts, 768]
        eval(text)
        var worstText = 1.0
        for row in 0 ..< referenceText.shape[0] {
            let mine = text[row].asArray(Float.self).map(Double.init)
            let theirs = referenceText[row].asArray(Float.self).map(Double.init)
            worstText = Swift.min(worstText, cosine(mine, theirs))
        }

        let logits = net.logits(image: pixels, text: ids).reshaped([-1]).asArray(Float.self).map(Double.init)
        let logitError = zip(logits, referenceLogits.asArray(Float.self).map(Double.init)).map { abs($0 - $1) }.max() ?? 0

        print("VALIDATION PARITY siglip2: image cosine \(imageSimilarity), worst text cosine \(worstText), max |logit diff| \(logitError)")
        XCTAssertGreaterThan(imageSimilarity, 0.9999, "the image embedding matches the reference")
        XCTAssertGreaterThan(worstText, 0.9999, "every text embedding matches the reference")
        XCTAssertLessThan(logitError, 1e-2, "the sigmoid logits match the reference")
    }

    // MARK: TAESD

    // The tiny autoencoder: the encoder must land the same latent as the reference, and the decoder must
    // reconstruct the same image from a given latent. Decoding the REFERENCE latent isolates the decoder.
    func testTAESDMatchesTheReferenceEncodeAndDecode() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_TAESD"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_TAESD to a taesd record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let plate = try XCTUnwrap(arrays["input_image"])                  // [H, W, 3]
        let referenceLatent = try XCTUnwrap(arrays["latent"])             // [h, w, 4]
        let referenceImage = try XCTUnwrap(arrays["output"])              // [H, W, 3]

        let net = NFKMLXTAESD.makeNet()
        try NFKMLXTAESD.loadWeights(into: net, from: weights("IK_VAL_TAESD"))

        let latent = net.encode(plate.reshaped([1, plate.shape[0], plate.shape[1], 3])); eval(latent)
        let latentCosine = cosine(latent.reshaped([-1]).asArray(Float.self).map(Double.init),
                                  referenceLatent.reshaped([-1]).asArray(Float.self).map(Double.init))

        let decoded = net.decode(referenceLatent.reshaped([1, referenceLatent.shape[0], referenceLatent.shape[1], 4]))
        eval(decoded)
        let mine = decoded.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceImage.reshaped([-1]).asArray(Float.self).map(Double.init)
        let imageCosine = cosine(mine, theirs)
        let meanAbsolute = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
        print("VALIDATION PARITY taesd: latent cosine \(latentCosine), decode cosine \(imageCosine), mean |diff| \(meanAbsolute)")
        XCTAssertGreaterThan(latentCosine, 0.9999, "the encoder lands the reference latent")
        XCTAssertGreaterThan(imageCosine, 0.9999, "the decoder reconstructs the reference image")
        XCTAssertLessThan(meanAbsolute, 1e-3, "and matches pointwise")
    }

    // MARK: LTX-Video VAE

    // The causal 3D video autoencoder end to end: the encoder must land the same latent and the decoder
    // must reconstruct the same video from a given latent. The recorded encoder seams (conv_in, the first
    // down block, the mid block) localize any mismatch in the 3D convolutions / patchify.
    func testLTXVideoVAEMatchesTheReferenceEncodeAndDecode() throws {
        try NFKMLXSupportLevels.skipIfRetired("ltx-video-0.9.0")
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_LTX_VAE"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_LTX_VAE to an ltx-vae record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let video = try XCTUnwrap(arrays["input_video"])                 // [T, H, W, 3]
        let referenceLatent = try XCTUnwrap(arrays["latent"])            // [t, h, w, 128]
        let referenceOutput = try XCTUnwrap(arrays["output"])            // [T, H, W, 3]

        let net = NFKMLXLTXVideoVAE.makeNet(.base)
        try NFKMLXLTXVideoVAE.loadWeights(into: net, from: weights("IK_VAL_LTX_VAE"))
        let input = video.reshaped([1, video.shape[0], video.shape[1], video.shape[2], 3])

        func seam(_ key: String, _ produce: () -> MLXArray) {
            guard let reference = arrays[key] else { return }
            let mine = produce(); eval(mine)
            print("SEAM ltx \(key): cosine \(cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init), reference.reshaped([-1]).asArray(Float.self).map(Double.init))), shape \(mine.shape) vs \(reference.shape)")
        }
        seam("enc_conv_in") { net.encoder.convIn(net.encoder.patchify(input)) }
        seam("enc_down0") {
            var h = net.encoder.convIn(net.encoder.patchify(input)); h = net.encoder.downBlocks[0](h); return h
        }
        seam("enc_mid") {
            var h = net.encoder.convIn(net.encoder.patchify(input))
            for block in net.encoder.downBlocks { h = block(h) }
            return net.encoder.midBlock(h)
        }

        let latent = net.encode(input); eval(latent)
        let latentCosine = cosine(latent.reshaped([-1]).asArray(Float.self).map(Double.init),
                                  referenceLatent.reshaped([-1]).asArray(Float.self).map(Double.init))

        let decoded = net.decode(referenceLatent.reshaped([1, referenceLatent.shape[0], referenceLatent.shape[1], referenceLatent.shape[2], 128]))
        eval(decoded)
        let decodeCosine = cosine(decoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                  referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY ltx-vae: latent cosine \(latentCosine), decode cosine \(decodeCosine)")
        XCTAssertGreaterThan(latentCosine, 0.9999, "the encoder lands the reference latent")
        XCTAssertGreaterThan(decodeCosine, 0.9999, "the decoder reconstructs the reference video")
    }

    // MARK: LTX-Video DiT

    // The LTX denoising transformer, verified in isolation with recorded text embeddings: the 3D rotary,
    // the adaLN self-attention, the cross-attention to text, and the velocity prediction must match the
    // reference. Seams (rope, proj_in, first block) localize any mismatch.
    func testLTXTransformerMatchesTheReferenceVelocity() throws {
        try NFKMLXSupportLevels.skipIfRetired("ltx-video-0.9.0")
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_LTX_TF"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_LTX_TF to an ltx-transformer record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"]).reshaped([1, 8, 128])
        let text = try XCTUnwrap(arrays["text"]).reshaped([1, 4, 4096])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXLTXTransformer.makeNet(.base)
        try NFKMLXLTXTransformer.loadWeights(into: net, from: URL(fileURLWithPath: config["IK_VAL_LTX_TF"]!))
        let grid = (2, 2, 2), scale: (Float, Float, Float) = (1, 1, 1)

        func seam(_ key: String, _ produce: () -> MLXArray) {
            guard let reference = arrays[key] else { return }
            let mine = produce(); eval(mine)
            print("SEAM ltx-tf \(key): cosine \(cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init), reference.reshaped([-1]).asArray(Float.self).map(Double.init)))")
        }
        let rope = net.rotary.embedding(frames: 2, height: 2, width: 2, scale: scale)
        seam("rope_cos") { rope.0 }
        seam("rope_sin") { rope.1 }
        seam("proj_in") { net.projIn(latent) }
        seam("block0") {
            let hidden = net.projIn(latent)
            let temb = net.timeEmbed(timestep).temb.reshaped([1, 1, -1])
            let context = net.captionProjection(text)
            return net.blocks[0](hidden, context: context, temb: temb, rotary: rope)
        }

        let output = net(latent, text: text, timestep: timestep, grid: grid, ropeScale: scale)
        eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY ltx-transformer: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the predicted velocity matches the reference DiT")
    }

    // MARK: LTX T5 text encoder

    // The T5-XXL text encoder — the last LTX stage — verified against transformers. Seams (the embedding
    // and the first block) localize any mismatch in the relative-position bias / T5LayerNorm / gated FFN.
    func testLTXT5EncoderMatchesTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("ltx-video-0.9.0")
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_LTX_T5"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_LTX_T5 to an ltx-t5 record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asType(.int32)
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXT5Encoder.makeNet(.xxl)
        try NFKMLXT5Encoder.loadWeights(into: net, from: URL(fileURLWithPath: config["IK_VAL_LTX_T5"]!))

        func seam(_ key: String, _ produce: () -> MLXArray) {
            guard let reference = arrays[key] else { return }
            let mine = produce(); eval(mine)
            print("SEAM ltx-t5 \(key): cosine \(cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init), reference.reshaped([-1]).asArray(Float.self).map(Double.init)))")
        }
        seam("embed") { net.shared(tokens) }
        seam("block0") {
            let hidden = net.shared(tokens)
            let bias = net.encoder.block[0].selfAttention.attention.computeBias(tokens.shape[1])
            return net.encoder.block[0](hidden, bias: bias)
        }

        let output = net(tokens); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY ltx-t5: text embedding cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the text embedding matches the reference T5 encoder")
    }

    // MARK: Z-Image S3-DiT

    // The single-stream Z-Image DiT at a tiny random configuration, against diffusers'
    // ZImageTransformer2DModel. Sequence lengths are not a multiple of 32, so the learned pad tokens and
    // the (0,0,0) pad positions are exercised. The t_embedder seam localizes a timestep-conditioning
    // mismatch; the final velocity covers the refiners, the unified layers, the complex 3-axis rope, and
    // the sandwich adaptive norms.
    func testZImageTransformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_Z_IMAGE"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_Z_IMAGE (run_reference.py z_image)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])
        let capFeats = try XCTUnwrap(arrays["cap_feats"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXZImageTransformerNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(weights, to: net)

        if let reference = arrays["t_emb"] {
            let mine = net.tEmbedder(timestep * net.config.timestepScale)[0]; eval(mine)
            print("SEAM z-image t_emb: cosine \(cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init), reference.reshaped([-1]).asArray(Float.self).map(Double.init)))")
        }

        let output = net(latent, capFeats: capFeats, t: timestep); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY z-image: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the predicted velocity matches the reference S3-DiT")
    }

    // MARK: SANA linear-attention DiT

    // The SANA DiT at a tiny random configuration, against diffusers' SanaTransformer2DModel. The
    // patch-embed and block seams localize the linear-attention / GLUMBConv / adaptive-norm path; the
    // final velocity covers the whole stack. The convolution weights load transposed to MLX's NHWC.
    func testSANATransformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SANA"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SANA (run_reference.py sana)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])
        let capFeats = try XCTUnwrap(arrays["cap_feats"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXSANATransformerNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        if let reference = arrays["embedded"] {
            let mine = net.timeEmbed(timestep * net.config.timestepScale).embedded[0]; eval(mine)
            print("SEAM sana embedded: cosine \(cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init), reference.reshaped([-1]).asArray(Float.self).map(Double.init)))")
        }

        let output = net(latent, capFeats: capFeats, t: timestep); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY sana: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the predicted velocity matches the reference SANA DiT")
    }

    // MARK: Wan text-to-video DiT

    // The Wan DiT at a tiny random configuration, against diffusers' WanTransformer3DModel. The final
    // velocity covers the Conv3d patch embed, the 3-axis interleaved rotary, the across-heads q/k norm,
    // self + cross attention, and the adaptive norms. The 5-D convolution weight loads transposed to NHWC.
    func testWanTransformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_WAN"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_WAN (run_reference.py wan)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])
        let text = try XCTUnwrap(arrays["text"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXWanTransformerNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            return (name, value.ndim == 5 ? value.transposed(0, 2, 3, 4, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let output = net(latent, text: text, t: timestep); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY wan: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the predicted velocity matches the reference Wan DiT")
    }

    // MARK: SAM 2's training objective

    // The loss a SAM 2 fine-tune minimizes, against the reference's own `MultiStepMultiMasksAndIous`
    // executed on the same tensors. A wrong training loss is invisible in a fine-tune's output —
    // the run still converges to something — so the oracle is the only check that catches it. The
    // four terms are compared before they are weighted, so a mismatch names which one.
    func testSAM2ObjectiveMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM2_LOSS"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SAM2_LOSS (run_reference.py sam2_loss)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let masks = try XCTUnwrap(arrays["masks"]).expandedDimensions(axis: 0)
        let target = try XCTUnwrap(arrays["target"]).expandedDimensions(axis: 0)
        let ious = try XCTUnwrap(arrays["ious"]).expandedDimensions(axis: 0)
        let objectScore = try XCTUnwrap(arrays["object_score"]).reshaped([1, 1])

        let objective = NFKMLXSAM2Objective()
        let parts = objective.components(masks: masks, target: target,
                                         intersectionOverUnion: ious, objectScore: objectScore)
        let total = objective.loss(masks: masks, target: target,
                                   intersectionOverUnion: ious, objectScore: objectScore)
        eval(parts.mask, parts.dice, parts.intersectionOverUnion, parts.object, total)

        func value(_ array: MLXArray) -> Float { array.reshaped([-1]).asArray(Float.self)[0] }
        let expected = [("mask", parts.mask, "loss_mask"), ("dice", parts.dice, "loss_dice"),
                        ("iou", parts.intersectionOverUnion, "loss_iou"),
                        ("class", parts.object, "loss_class")]
        var report = [String]()
        for (name, measured, key) in expected {
            let reference = value(try XCTUnwrap(arrays[key]))
            report.append("\(name) \(value(measured)) vs \(reference)")
            XCTAssertEqual(value(measured), reference, accuracy: 1e-5,
                           "the \(name) term matches the reference")
        }
        let referenceTotal = value(try XCTUnwrap(arrays["output"]))
        print("VALIDATION PARITY sam2_loss: " + report.joined(separator: ", ")
              + "; total \(value(total)) vs \(referenceTotal)")
        XCTAssertEqual(value(total), referenceTotal, accuracy: 1e-4,
                       "the weighted total matches the reference")
    }

    // MARK: SAM 3's training objective

    // The loss a SAM 3 detector fine-tune minimizes, against the reference's own `Boxes`,
    // `IABCEMdetr`, and `BinaryHungarianMatcherV2` on the same tensors. The assignment is compared
    // first and on its own: a matcher that disagrees makes every term disagree, and the four terms
    // would then say nothing about the arithmetic.
    func testSAM3ObjectiveMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM3_LOSS"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SAM3_LOSS (run_reference.py sam3_loss)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let logits = try XCTUnwrap(arrays["logits"])
        let boxes = try XCTUnwrap(arrays["boxes"]).expandedDimensions(axis: 0)
        let presence = try XCTUnwrap(arrays["presence"]).reshaped([1, 1])
        let targets = try XCTUnwrap(arrays["targets"])

        let objective = NFKMLXSAM3Objective()
        let matched = objective.match(logits: logits, boxes: boxes, targets: targets)
        let expected = try XCTUnwrap(arrays["matched"]).asArray(Int32.self).map(Int.init)
        XCTAssertEqual(matched, expected, "the assignment matches the reference's Hungarian matcher")

        let parts = objective.components(logits: logits, boxes: boxes, presence: presence,
                                         targets: targets, matched: matched)
        let total = objective.loss(logits: logits, boxes: boxes, presence: presence,
                                   targets: targets, matched: matched)
        eval(parts.classification, parts.presence, parts.box, parts.generalizedIoU, total)

        func value(_ array: MLXArray) -> Float { array.reshaped([-1]).asArray(Float.self)[0] }
        let terms = [("box", parts.box, "loss_bbox"), ("giou", parts.generalizedIoU, "loss_giou"),
                     ("class", parts.classification, "loss_ce"),
                     ("presence", parts.presence, "presence_loss")]
        var report = [String]()
        for (name, measured, key) in terms {
            let reference = value(try XCTUnwrap(arrays[key]))
            report.append("\(name) \(value(measured)) vs \(reference)")
            XCTAssertEqual(value(measured), reference, accuracy: 1e-5,
                           "the \(name) term matches the reference")
        }
        let referenceTotal = value(try XCTUnwrap(arrays["output"]))
        print("VALIDATION PARITY sam3_loss: assignment \(matched); " + report.joined(separator: ", ")
              + "; total \(value(total)) vs \(referenceTotal)")
        XCTAssertEqual(value(total), referenceTotal, accuracy: 1e-3,
                       "the weighted total matches the reference")
    }

    // MARK: SAM 3 vision encoder

    // SAM 3's vision encoder on the released facebook/sam3 weights, against transformers'
    // Sam3VisionModel: the 32-layer rotary ViT and the FPN neck that reads its one output map at four
    // scales. Measured at 504 pixels rather than the released 1008, which is what exercises both
    // edges the full size hides — the 24x24 pretraining position grid is TILED and cropped to a 36x36
    // input, and 36 is not a whole number of 24-wide windows, so a windowed layer pads and unpads.
    func testSAM3VisionEncoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM3_VISION"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SAM3_VISION (run_reference.py sam3_vision)")
        }
        guard let weights = config["IK_VAL_SAM3"], FileManager.default.fileExists(atPath: weights) else {
            throw XCTSkip("set IK_VAL_SAM3 (facebook/sam3 model.safetensors)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixels = try XCTUnwrap(arrays["pixel_values"]).expandedDimensions(axis: 0)

        var configuration = NFKMLXSAM3Configuration.base
        configuration.imageSize = pixels.dim(1)
        let net = NFKMLXSAM3VisionNet(configuration)
        try NFKMLXSAM3.loadVisionWeights(into: net, from: URL(fileURLWithPath: weights))

        let backbone = net.backbone(pixels)
        eval(backbone)
        let backboneSimilarity = cosine(
            backbone.reshaped([-1]).asArray(Float.self).map(Double.init),
            try XCTUnwrap(arrays["backbone"]).reshaped([-1]).asArray(Float.self).map(Double.init))

        let levels = net(pixels)
        eval(levels)
        var levelSimilarities = [Double]()
        for (index, level) in levels.enumerated() {
            let reference = try XCTUnwrap(arrays["fpn_\(index)"])
            XCTAssertEqual(Array(level.shape.dropFirst()), reference.shape, "FPN level \(index)'s shape")
            levelSimilarities.append(cosine(level.reshaped([-1]).asArray(Float.self).map(Double.init),
                                            reference.reshaped([-1]).asArray(Float.self).map(Double.init)))
        }

        print("VALIDATION PARITY sam3_vision: ViT cosine \(backboneSimilarity), FPN \(levelSimilarities)")
        XCTAssertGreaterThan(backboneSimilarity, 0.9999, "the ViT's output matches")
        for (index, similarity) in levelSimilarities.enumerated() {
            XCTAssertGreaterThan(similarity, 0.9999, "FPN level \(index) matches")
        }
    }

    // SAM 3's prompt side on the released facebook/sam3 weights, against transformers'
    // CLIPTextModelWithProjection plus the detector's own projection. The prompt is padded to the
    // trained 32-position context, so the run exercises both masks the tower applies: the causal one
    // and the padding one. The projection reaches EVERY token, not the pooled end-of-text one.
    func testSAM3TextEncoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM3_TEXT"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SAM3_TEXT (run_reference.py sam3_text)")
        }
        guard let weights = config["IK_VAL_SAM3"], FileManager.default.fileExists(atPath: weights) else {
            throw XCTSkip("set IK_VAL_SAM3 (facebook/sam3 model.safetensors)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let ids = try XCTUnwrap(arrays["input_ids"]).expandedDimensions(axis: 0)
        let attention = try XCTUnwrap(arrays["attention_mask"]).asType(.float32)
        // The reference's 1/0 mask becomes the additive one the attention takes.
        let padding = (1 - attention) * -Float.greatestFiniteMagnitude

        let net = NFKMLXSAM3TextNet(.base)
        try NFKMLXSAM3.loadTextWeights(into: net, from: URL(fileURLWithPath: weights))

        let features = net.features(ids, padding: padding)
        let prompt = net.prompt(ids, padding: padding)
        eval(features, prompt)
        let featureSimilarity = cosine(
            features.reshaped([-1]).asArray(Float.self).map(Double.init),
            try XCTUnwrap(arrays["last_hidden_state"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        let promptSimilarity = cosine(
            prompt.reshaped([-1]).asArray(Float.self).map(Double.init),
            try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))

        print("VALIDATION PARITY sam3_text: tower cosine \(featureSimilarity), prompt \(promptSimilarity)")
        XCTAssertGreaterThan(featureSimilarity, 0.9999, "the text tower matches")
        XCTAssertGreaterThan(promptSimilarity, 0.9999, "the projected prompt matches")
    }

    // SAM 3's detector on the released facebook/sam3 weights, against transformers' Sam3Model: the
    // DETR encoder that fuses one vision level with the prompt, the decoder with its 200 queries and
    // presence token, the scoring head, and the mask decoder. Driven from the reference's own
    // recorded FPN levels and projected prompt, so a mismatch here is the detector's rather than an
    // encoder's; the encoders have their own tests. Boxes, per-query logits, the presence logit, the
    // masks, and the semantic map are all compared, because a query's mask can be right while its
    // score is not.
    func testSAM3DetectorMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM3_DETECTOR"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SAM3_DETECTOR (run_reference.py sam3_detector)")
        }
        guard let weights = config["IK_VAL_SAM3"], FileManager.default.fileExists(atPath: weights) else {
            throw XCTSkip("set IK_VAL_SAM3 (facebook/sam3 model.safetensors)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let levels = try (0 ..< 3).map { try XCTUnwrap(arrays["level_\($0)"]).expandedDimensions(axis: 0) }
        let positions = try (0 ..< 3).map { try XCTUnwrap(arrays["position_\($0)"]).expandedDimensions(axis: 0) }
        let prompt = try XCTUnwrap(arrays["prompt"]).expandedDimensions(axis: 0)
        let valid = try XCTUnwrap(arrays["attention_mask"]).asType(.float32).reshaped([1, -1])

        let net = NFKMLXSAM3DetectorNet(.base)
        try NFKMLXSAM3.loadDetectorWeights(into: net, from: URL(fileURLWithPath: weights))

        let detection = net(levels: levels, positions: positions, prompt: prompt, promptValid: valid)
        eval(detection.masks, detection.boxes, detection.logits, detection.presence, detection.semantic)

        func flat(_ array: MLXArray) -> [Double] {
            array.reshaped([-1]).asArray(Float.self).map(Double.init)
        }
        let boxes = cosine(flat(detection.boxes), flat(try XCTUnwrap(arrays["pred_boxes"])))
        let logits = cosine(flat(detection.logits), flat(try XCTUnwrap(arrays["pred_logits"])))
        let presence = cosine(flat(detection.presence), flat(try XCTUnwrap(arrays["presence_logits"])))
        let masks = cosine(flat(detection.masks), flat(try XCTUnwrap(arrays["output"])))
        let semantic = cosine(flat(detection.semantic), flat(try XCTUnwrap(arrays["semantic_seg"])))

        print("VALIDATION PARITY sam3_detector: boxes \(boxes), logits \(logits), presence \(presence), "
              + "masks \(masks), semantic \(semantic)")
        XCTAssertGreaterThan(boxes, 0.9999, "the predicted boxes match")
        XCTAssertGreaterThan(logits, 0.9999, "the per-query logits match")
        XCTAssertGreaterThan(masks, 0.9999, "the predicted masks match")
        XCTAssertGreaterThan(semantic, 0.9999, "the semantic map matches")
        XCTAssertEqual(flat(detection.presence)[0], flat(try XCTUnwrap(arrays["presence_logits"]))[0],
                       accuracy: 1e-3, "the presence logit matches")
        XCTAssertGreaterThan(presence, 0.0, "the presence logit keeps its sign")

        // The same record end to end, from the plate and the token ids: the two encoders and the
        // detector chained the way a caller runs them, so the wiring between the stages is measured
        // rather than assumed. Every stage loads from the one checkpoint, read once.
        var visionConfiguration = NFKMLXSAM3Configuration.base
        visionConfiguration.imageSize = try XCTUnwrap(arrays["pixel_values"]).dim(0)
        let model = NFKMLXSAM3ImageModel(vision: NFKMLXSAM3VisionNet(visionConfiguration),
                                         text: NFKMLXSAM3TextNet(.base),
                                         detector: NFKMLXSAM3DetectorNet(.base))
        try NFKMLXSAM3.loadWeights(into: model, from: URL(fileURLWithPath: weights))
        let chained = model.detect(image: try XCTUnwrap(arrays["pixel_values"]).expandedDimensions(axis: 0),
                                   tokens: try XCTUnwrap(arrays["input_ids"]).expandedDimensions(axis: 0),
                                   valid: valid)
        eval(chained.masks, chained.boxes)
        let chainedMasks = cosine(flat(chained.masks), flat(try XCTUnwrap(arrays["output"])))
        let chainedBoxes = cosine(flat(chained.boxes), flat(try XCTUnwrap(arrays["pred_boxes"])))
        print("VALIDATION PARITY sam3 end to end: masks \(chainedMasks), boxes \(chainedBoxes)")
        XCTAssertGreaterThan(chainedMasks, 0.9999, "the chained masks match")
        XCTAssertGreaterThan(chainedBoxes, 0.9999, "the chained boxes match")
    }

    // MARK: SAM 2.1 video tracker

    // The whole SAM 2.1 tracker over a three-frame clip against transformers' Sam2VideoModel on the
    // released sam2.1-hiera-tiny: a click on the first frame, then two frames tracked from memory.
    // Frame 0 exercises the encoder, prompt encoder, and mask decoder; frames 1 and 2 add the memory
    // encoder, the memory attention, the object pointers, and what 2.1 adds over 2.0 — the occlusion
    // spatial embedding and the projected temporal encoding on the pointers. The per-frame memory and
    // pointer are compared alongside the masks, so a divergence localizes to a frame and a stage.
    func testSAM2VideoTrackerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM2_VIDEO"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SAM2_VIDEO (run_reference.py sam2_video)")
        }
        guard let weights = config["IK_VAL_SAM2_1_TINY"], FileManager.default.fileExists(atPath: weights) else {
            throw XCTSkip("set IK_VAL_SAM2_1_TINY (Tools/sam2-to-safetensors on sam2.1_hiera_tiny.pt)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let frames = try XCTUnwrap(arrays["frames"])
        let point = try XCTUnwrap(arrays["point"]).asArray(Float.self)

        let net = NFKMLXSAM2.makeTracker(variant: .tiny, release: .sam21)
        try NFKMLXSAM2.loadWeights(into: net, from: URL(fileURLWithPath: weights))

        let session = NFKMLXSAM2TrackerSession(frameCount: frames.dim(0))
        var maskSimilarities = [Double](), memorySimilarities = [Double](), pointerSimilarities = [Double]()
        for index in 0 ..< frames.dim(0) {
            let image = frames[index].expandedDimensions(axis: 0)
            let prediction = net.track(image: image, frameIndex: index,
                                       points: index == 0 ? [(point[0], point[1], 1)] : nil,
                                       session: session)
            eval(prediction.maskLogits)
            func flat(_ array: MLXArray) -> [Double] {
                array.reshaped([-1]).asArray(Float.self).map(Double.init)
            }
            maskSimilarities.append(cosine(flat(prediction.maskLogits),
                                           flat(try XCTUnwrap(arrays["mask_\(index)"]))))
            let frame = try XCTUnwrap(session.frames[index])
            memorySimilarities.append(cosine(flat(frame.memory),
                                             flat(try XCTUnwrap(arrays["memory_\(index)"]))))
            pointerSimilarities.append(cosine(flat(frame.objectPointer),
                                              flat(try XCTUnwrap(arrays["pointer_\(index)"]))))
        }

        print("VALIDATION PARITY sam2_video: mask cosines \(maskSimilarities), "
              + "memory \(memorySimilarities), object pointer \(pointerSimilarities)")
        for index in 0 ..< maskSimilarities.count {
            XCTAssertGreaterThan(maskSimilarities[index], 0.999, "frame \(index)'s mask matches")
            XCTAssertGreaterThan(memorySimilarities[index], 0.999, "frame \(index)'s memory matches")
            XCTAssertGreaterThan(pointerSimilarities[index], 0.999, "frame \(index)'s object pointer matches")
        }
    }

    // MARK: Wan 2.2 Animate DiT

    // The Wan Animate DiT at a tiny random configuration, against diffusers'
    // WanAnimate2Transformer3DModel, across both of its passes. The extract pass fills the reference
    // cache; the generation pass attends over it. The second generation call is a CHUNK shorter than
    // the video it is scattered into and longer than the cached reference, so the zero-filled key
    // positions of both buffers enter the softmax denominator — the full-length call exercises neither.
    func testWanAnimateMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_WAN_ANIMATE"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_WAN_ANIMATE (run_reference.py wan_animate)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let text = try XCTUnwrap(arrays["text"])
        let imageEmbeddings = try XCTUnwrap(arrays["image_embeds"])
        let timestep = try XCTUnwrap(arrays["timestep"])

        let net = NFKMLXWanAnimateNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            return (name, value.ndim == 5 ? value.transposed(0, 2, 3, 4, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let cache = NFKMLXWanAnimateKVCache(layerCount: 2)
        let extract = try net.extractReference(latent: try XCTUnwrap(arrays["reference_latent"]),
                                               condition: try XCTUnwrap(arrays["reference_condition"]),
                                               text: text, imageEmbeddings: imageEmbeddings,
                                               into: cache)
        eval(extract)
        XCTAssertTrue(cache.isPopulated, "the extract pass fills every layer of the cache")
        let cachedKey = try cache.read(layer: 0).key
        let keySimilarity = cosine(cachedKey.reshaped([-1]).asArray(Float.self).map(Double.init),
                                   try XCTUnwrap(arrays["cache_key"]).reshaped([-1])
                                       .asArray(Float.self).map(Double.init))
        let extractSimilarity = cosine(extract.reshaped([-1]).asArray(Float.self).map(Double.init),
                                       try XCTUnwrap(arrays["extract"]).reshaped([-1])
                                           .asArray(Float.self).map(Double.init))

        let generated = try net.generate(latent: try XCTUnwrap(arrays["latent"]),
                                         condition: try XCTUnwrap(arrays["condition"]),
                                         text: text, imageEmbeddings: imageEmbeddings,
                                         timestep: timestep, cache: cache,
                                         referenceGrid: (2, 4, 4), videoFrames: 2, videoArea: 16)
        eval(generated)
        let generatedSimilarity = cosine(generated.reshaped([-1]).asArray(Float.self).map(Double.init),
                                         try XCTUnwrap(arrays["output"]).reshaped([-1])
                                             .asArray(Float.self).map(Double.init))

        let chunk = try net.generate(latent: try XCTUnwrap(arrays["chunk_latent"]),
                                     condition: try XCTUnwrap(arrays["chunk_condition"]),
                                     text: text, imageEmbeddings: imageEmbeddings,
                                     timestep: timestep, cache: cache,
                                     referenceGrid: (2, 4, 4), videoFrames: 4, videoArea: 16)
        eval(chunk)
        let chunkSimilarity = cosine(chunk.reshaped([-1]).asArray(Float.self).map(Double.init),
                                     try XCTUnwrap(arrays["chunk"]).reshaped([-1])
                                         .asArray(Float.self).map(Double.init))

        print("VALIDATION PARITY wan_animate: cache key cosine \(keySimilarity), extract \(extractSimilarity), "
              + "generation \(generatedSimilarity), chunk \(chunkSimilarity)")
        XCTAssertGreaterThan(keySimilarity, 0.9999, "the cached reference keys match")
        XCTAssertGreaterThan(extractSimilarity, 0.9999, "the reference pass matches")
        XCTAssertGreaterThan(generatedSimilarity, 0.9999, "the generation pass matches")
        XCTAssertGreaterThan(chunkSimilarity, 0.9999, "the chunked generation pass matches")
    }

    // MARK: SD3 MMDiT

    // The SD3 MMDiT at a tiny random configuration, against diffusers' SD3Transformer2DModel. The tiny
    // config exercises the SD3.5 additions (RMS q/k norm, a dual-attention first layer) and the last
    // block's context_pre_only path, and the latent grid is smaller than pos_embed_max_size so the
    // center-crop of the positional table is exercised. The patch-embed seam localizes the conv +
    // cropped-position path; the final velocity covers the dual-stream joint attention and adaptive
    // norms. The convolution weight loads transposed to MLX's NHWC.
    func testSD3TransformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SD3"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SD3 (run_reference.py sd3)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])
        let encoder = try XCTUnwrap(arrays["encoder"])
        let pooled = try XCTUnwrap(arrays["pooled"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXSD3TransformerNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        if let reference = arrays["patch"] {
            let mine = net.posEmbed(latent); eval(mine)
            print("SEAM sd3 patch: cosine \(cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init), reference.reshaped([-1]).asArray(Float.self).map(Double.init)))")
        }

        let output = net(latent, encoderHidden: encoder, pooled: pooled, timestep: timestep); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY sd3: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the predicted velocity matches the reference SD3 MMDiT")
    }

    // MARK: FLUX.1 transformer

    // The FLUX transformer at a tiny random configuration, against diffusers' FluxTransformer2DModel.
    // The tiny config is guidance-distilled (the guidance embedding is exercised) and carries both the
    // double-stream MMDiT blocks and the single-stream parallel-attention/MLP blocks. The double-block
    // and single-block seams localize the two block kinds; the final velocity covers the axial rotary,
    // the [text, image] concatenation order, the joint and pre-only attention, and the adaptive norms.
    func testFluxTransformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX (run_reference.py flux)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let hidden = try XCTUnwrap(arrays["hidden"])
        let encoder = try XCTUnwrap(arrays["encoder"])
        let pooled = try XCTUnwrap(arrays["pooled"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let guidance = try XCTUnwrap(arrays["guidance"])
        let imageIds = try XCTUnwrap(arrays["img_ids"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXFluxTransformerNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(weights, to: net)

        let output = net(hidden, encoderHidden: encoder, pooled: pooled, timestep: timestep,
                         guidance: guidance, imageIds: imageIds); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the predicted velocity matches the reference FLUX transformer")
    }

    // FLUX.2 [klein]'s prompt path against the release's own tokenizer and chat template. This is
    // where a silent divergence would live: at `enable_thinking=False` a Qwen3 template appends an
    // EMPTY think block after the assistant header, so a port that fed the encoder a bare prompt
    // would read a third of the right sequence and produce a different image with nothing to show
    // for it. Both the rendered text and its token ids are held to the reference.
    func testFlux2PromptPathMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let recordPath = config["IK_PARITY_FLUX2_PROMPT"],
              FileManager.default.fileExists(atPath: recordPath),
              let tokenizerPath = config["IK_VAL_FLUX2_TOKENIZER"] else {
            throw XCTSkip("set IK_PARITY_FLUX2_PROMPT and IK_VAL_FLUX2_TOKENIZER")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: recordPath))
        let directory = URL(fileURLWithPath: tokenizerPath)
        let template = try String(contentsOf: directory.appendingPathComponent("chat_template.jinja"),
                                  encoding: .utf8)
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: directory),
                                      "the release's tokenizer/ reads")

        let prompts = ["a red fox in the snow",
                       "An astronaut riding a horse on Mars, 35mm film still.",
                       ""]
        for (index, prompt) in prompts.enumerated() {
            let rendered = try NFKMLXChatTemplateRenderer.render(
                template, messages: [["role": "user", "content": prompt]],
                addGenerationPrompt: true, variables: ["enable_thinking": false])
            let referenceBytes = try XCTUnwrap(arrays["text.\(index)"]).asArray(UInt8.self)
            let referenceText = String(decoding: referenceBytes, as: UTF8.self)
            XCTAssertEqual(rendered, referenceText,
                           "the template renders prompt \(index) as the reference does")

            let ids = tokenizer.encode(rendered).map(\.intValue)
            let referenceIds = try XCTUnwrap(arrays["ids.\(index)"]).asArray(Int32.self).map(Int.init)
            XCTAssertEqual(ids, referenceIds, "prompt \(index) tokenizes as the reference does")
            print("SEAM flux2-prompt [\(index)]: \(ids.count) ids, exact")
        }
        print("VALIDATION PARITY flux2-prompt: \(prompts.count) prompts, text and ids exact")
    }

    // FLUX.2 [klein]'s text front end: three intermediate hidden states of a Qwen3, concatenated per
    // token, over a right-padded sequence. The padding mask is the part that has to be right — the
    // pad positions' states reach the transformer, and the record carries the reference's embedding
    // both with and without the mask so the test can prove the port uses it.
    // FLUX.2 [dev] conditions on Mistral-Small 3 where [klein] conditions on Qwen3. Mistral does not
    // normalize queries and keys, and its head width is stated rather than implied, so the front end
    // is measured on its own record rather than assumed from the Qwen3 one.
    func testFlux2MistralTextEncodingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_TEXT_MISTRAL"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_TEXT_MISTRAL (run_reference.py flux2_text_mistral)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let ids = try XCTUnwrap(arrays["input_ids"]).asArray(Int32.self)
        let attentionMask = try XCTUnwrap(arrays["attention_mask"]).asArray(Int32.self)

        let geometry = NFKMLXLanguageConfiguration(
            hiddenSize: 40, layerCount: 8, headCount: 4, keyValueHeadCount: 2, headDimensions: 8,
            intermediateSize: 64, vocabularySize: 128, ropeTheta: 1_000_000_000, rmsEpsilon: 1e-5,
            tiesWordEmbeddings: false, normalizesQueryAndKey: false, attentionBias: false)
        // The released decoder's own shape: the head width does not divide the residual.
        XCTAssertNotEqual(NFKMLXLanguageConfiguration.mistralSmall3.headDimensions,
                          NFKMLXLanguageConfiguration.mistralSmall3.hiddenSize
                              / NFKMLXLanguageConfiguration.mistralSmall3.headCount)
        let decoder = NFKMLXLanguageNet(geometry)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(weights, to: decoder)

        let tokens = MLXArray(ids).reshaped([1, ids.count])
        let keyPadding = MLXArray(attentionMask.map { $0 != 0 })
        let encoder = NFKMLXFlux2TextEncoder(decoder: decoder, layers: [2, 4, 6],
                                             contextLength: ids.count, padToken: 0)

        func cosineWith(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        let states = decoder.layerStates(tokens, keyPadding: keyPadding)
        for index in 0 ... geometry.layerCount {
            guard let reference = arrays["hidden.\(index)"] else { continue }
            let similarity = cosineWith(states[index], reference)
            print("SEAM flux2-text-mistral hidden.\(index): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "hidden state \(index) matches the reference")
        }

        let embedded = encoder.embedding(ids: tokens, keyPadding: keyPadding)
        let similarity = cosineWith(embedded, try XCTUnwrap(arrays["embedding"]))
        print("VALIDATION PARITY flux2-text-mistral: conditioning cosine \(similarity)")
        XCTAssertEqual(embedded.dim(2), 3 * geometry.hiddenSize, "three layers wide")
        XCTAssertGreaterThan(similarity, 0.9999, "the conditioning matches the reference")

        let unmasked = cosineWith(encoder.embedding(ids: tokens, keyPadding: nil),
                                  try XCTUnwrap(arrays["embedding"]))
        print("SEAM flux2-text-mistral conditioning without the key-padding mask: cosine \(unmasked)")
        XCTAssertLessThan(unmasked, similarity,
                          "dropping the mask moves the conditioning, which is why the port carries it")
    }

    // The prompt path end to end on the RELEASED encoder: a prompt string through the facade's own
    // `tokens(forPrompt:)` and `encode(prompt:)`, against the reference pipeline's own
    // `_get_qwen3_prompt_embeds`. The facade is built around a tiny transformer because the text path
    // never reads it, which keeps the run to the encoder's 16 GB at float32.
    func testFlux2TextEncodingMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_TEXT_REAL"], let release = config["IK_VAL_FLUX2_KLEIN_4B_ROOT"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_TEXT_REAL (run_reference.py flux2_text_real --checkpoint "
                          + "<release root>) and IK_VAL_FLUX2_KLEIN_4B_ROOT")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let root = URL(fileURLWithPath: release)
        let tokenizerDirectory = root.appendingPathComponent("tokenizer")

        let (decoder, _) = try NFKMLXLanguage.loadedRelease(at: root.appendingPathComponent("text_encoder"))
        // The layer read is DERIVED as the facade derives it, and must land on the reference's own
        // hard-coded (9, 18, 27).
        let transformerConfiguration = try NFKMLXFlux2TransformerNet.configuration(
            fromHuggingFace: root.appendingPathComponent("transformer/config.json"))
        let read = transformerConfiguration.jointAttentionDim / decoder.configuration.hiddenSize
        let layers = (1 ... read).map { decoder.configuration.layerCount * $0 / (read + 1) }
        XCTAssertEqual(layers, [9, 18, 27], "the derived layer read is the reference's")

        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: tokenizerDirectory))
        let template = try String(contentsOf: tokenizerDirectory.appendingPathComponent("chat_template.jinja"),
                                  encoding: .utf8)
        let pipeline = NFKMLXFlux2Pipeline(transformer: NFKMLXFlux2TransformerNet(.tiny),
                                           autoencoder: NFKMLXSDAutoencoder(configuration: .flux2),
                                           codec: NFKMLXFlux2LatentCodec())
        let flux = NFKMLXFlux2(pipeline: pipeline,
                               textEncoder: NFKMLXFlux2TextEncoder(decoder: decoder, layers: layers),
                               tokenizer: tokenizer, chatTemplate: template)

        var index = 0
        while let promptBytes = arrays["prompt.\(index)"] {
            let prompt = String(decoding: promptBytes.asArray(UInt8.self), as: UTF8.self)
            let referenceIds = try XCTUnwrap(arrays["input_ids.\(index)"]).asArray(Int32.self).map(Int.init)
            let mask = try XCTUnwrap(arrays["attention_mask.\(index)"]).asArray(Int32.self)
            let realCount = mask.filter { $0 != 0 }.count

            let ids = try flux.tokens(forPrompt: prompt)
            XCTAssertEqual(ids, Array(referenceIds.prefix(realCount)),
                           "prompt \(index): the template and tokenizer give the reference's ids")
            // The padding the reference applied, so a pad-token disagreement fails here by name.
            XCTAssertEqual(Set(referenceIds.dropFirst(realCount)).count <= 1, true)
            if let pad = referenceIds.dropFirst(realCount).first {
                XCTAssertEqual(pad, 151_643, "prompt \(index): the reference pads with the encoder's pad id")
            }

            let embedding = try flux.encode(prompt: prompt)
            eval(embedding)
            let reference = try XCTUnwrap(arrays["embedding.\(index)"])
            XCTAssertEqual(embedding.dim(1), reference.dim(0), "padded to the reference's length")
            let similarity = cosine(
                embedding.reshaped([-1]).asArray(Float.self).map(Double.init),
                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY flux2-text-real prompt \(index) (\(realCount) tokens): "
                  + "conditioning cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "prompt \(index): the conditioning matches the reference")
            index += 1
        }
        XCTAssertGreaterThan(index, 0, "the record carries prompts")
    }

    func testFlux2TextEncodingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_TEXT"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_TEXT (run_reference.py flux2_text)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let ids = try XCTUnwrap(arrays["input_ids"]).asArray(Int32.self)
        let attentionMask = try XCTUnwrap(arrays["attention_mask"]).asArray(Int32.self)

        let geometry = NFKMLXLanguageConfiguration(
            hiddenSize: 32, layerCount: 6, headCount: 4, keyValueHeadCount: 2, headDimensions: 8,
            intermediateSize: 64, vocabularySize: 128, ropeTheta: 1_000_000, rmsEpsilon: 1e-6,
            tiesWordEmbeddings: true, normalizesQueryAndKey: true, attentionBias: false)
        let decoder = NFKMLXLanguageNet(geometry)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            // A tied Qwen3 builds no `lm_head`; the record carries it because the reference's state
            // dict aliases the embedding there.
            return name == "lm_head.weight" ? nil : (name, value)
        }
        try NFKMLXWeights.apply(weights, to: decoder)

        let tokens = MLXArray(ids).reshaped([1, ids.count])
        let keyPadding = MLXArray(attentionMask.map { $0 != 0 })
        let encoder = NFKMLXFlux2TextEncoder(decoder: decoder, layers: [1, 3, 5],
                                             contextLength: ids.count, padToken: 0)

        func cosineWith(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        // Every hidden state the reference reports, so a divergence names a layer.
        let states = decoder.layerStates(tokens, keyPadding: keyPadding)
        for index in 0 ... geometry.layerCount {
            guard let reference = arrays["hidden.\(index)"] else { continue }
            let similarity = cosineWith(states[index], reference)
            print("SEAM flux2-text hidden.\(index): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "hidden state \(index) matches the reference")
        }

        let embedded = encoder.embedding(ids: tokens, keyPadding: keyPadding)
        let similarity = cosineWith(embedded, try XCTUnwrap(arrays["embedding"]))
        print("VALIDATION PARITY flux2-text: conditioning cosine \(similarity)")
        XCTAssertEqual(embedded.dim(2), 3 * geometry.hiddenSize, "three layers wide")
        XCTAssertGreaterThan(similarity, 0.9999, "the conditioning matches the reference")

        // The mask is load-bearing: without it the reference itself produces a different embedding,
        // so a port that ignored it would land on the unmasked figure instead.
        let unmasked = cosineWith(encoder.embedding(ids: tokens, keyPadding: nil),
                                  try XCTUnwrap(arrays["embedding"]))
        print("SEAM flux2-text conditioning without the key-padding mask: cosine \(unmasked)")
        XCTAssertLessThan(unmasked, similarity,
                          "dropping the mask moves the conditioning, which is why the port carries it")

        // The padding path itself: the encoder pads a short prompt to its context length.
        let realCount = attentionMask.filter { $0 != 0 }.count
        let fromPrompt = encoder.encode(tokens: ids.prefix(realCount).map(Int.init))
        XCTAssertGreaterThan(cosineWith(fromPrompt, try XCTUnwrap(arrays["embedding"])), 0.9999,
                             "padding an unpadded prompt reproduces the reference's padded batch")
    }

    // FLUX.2's autoencoder and the latent codec between it and the transformer. The autoencoder is
    // the shared `NFKMLXSDAutoencoder` at 32 latent channels; what is measured here is that it is,
    // plus the patching order and the BatchNorm whitening that replace every earlier release's scalar
    // scale and shift.
    // The shipped autoencoder and the BatchNorm statistics the release carries, loaded through the
    // same entry points `NFKMLXFlux2Pipeline` uses, so the pipeline's own loading is what is measured.
    func testFlux2AutoencoderMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_VAE_REAL"], let release = config["IK_VAL_FLUX2_KLEIN_4B_VAE"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_VAE_REAL (run_reference.py flux2_vae_real --checkpoint "
                          + "<vae dir>) and IK_VAL_FLUX2_KLEIN_4B_VAE")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release)
        func channelsLast(_ x: MLXArray) -> MLXArray { x.transposed(0, 2, 3, 1) }

        let vae = NFKMLXSDAutoencoder(configuration: .flux2)
        try NFKMLXStableDiffusionModels.loadVAEWeights(
            into: vae, from: directory.appendingPathComponent("diffusion_pytorch_model.safetensors"),
            precision: .float32)
        let codec = try NFKMLXFlux2LatentCodec.codec(fromReleaseDirectory: directory)

        func compare(_ name: String, _ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM flux2-vae-real \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "\(name) matches the reference")
            return similarity
        }

        let (mean, _) = vae.encode(channelsLast(try XCTUnwrap(arrays["pixels"])))
        let latent = compare("latent", mean, channelsLast(try XCTUnwrap(arrays["latent"])))
        _ = compare("whitened latent", codec.whiten(codec.patchify(mean)),
                    channelsLast(try XCTUnwrap(arrays["whitened"])))
        let tokens = codec.encode(latent: mean)
        _ = compare("packed tokens", tokens, try XCTUnwrap(arrays["packed"]))
        let restored = codec.decode(tokens: tokens, height: mean.dim(1) / codec.patch,
                                    width: mean.dim(2) / codec.patch)
        let decoded = compare("decoded image", vae.decode(restored),
                              channelsLast(try XCTUnwrap(arrays["decoded"])))
        print("VALIDATION PARITY flux2-vae-real: latent cosine \(latent), decode cosine \(decoded)")
    }

    func testFlux2AutoencoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_VAE"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_VAE (run_reference.py flux2_vae)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func channelsLast(_ x: MLXArray) -> MLXArray { x.transposed(0, 2, 3, 1) }

        var configuration = NFKMLXSDVAEConfiguration.flux2
        configuration.latentChannels = 4
        configuration.blockChannels = [8, 16]
        configuration.layersPerBlock = 1
        configuration.normalizationGroups = 4
        let vae = NFKMLXSDAutoencoder(configuration: configuration)
        let codec = NFKMLXFlux2LatentCodec(patchedChannels: 16, epsilon: 1e-4, patch: 2)

        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            guard !name.hasPrefix("bn."), !name.hasSuffix("num_batches_tracked") else { return nil }
            // The autoencoder is the shared Stable Diffusion one, whose module names differ from
            // diffusers' in the mid block and the resnets; the same remap every released VAE loads
            // through applies here. Convolution weights arrive as [out, in, kH, kW] and MLX holds
            // [out, kH, kW, in].
            return (NFKMLXStableDiffusionModels.remapVAEKey(name),
                    value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: vae)
        try NFKMLXWeights.apply([
            ("running_mean", try XCTUnwrap(arrays["w::bn.running_mean"])),
            ("running_var", try XCTUnwrap(arrays["w::bn.running_var"]))], to: codec)

        func compare(_ name: String, _ mine: MLXArray, _ key: String, reference override: MLXArray? = nil) {
            guard let reference = override ?? arrays[key] else { return XCTFail("the record has no \(key)") }
            eval(mine)
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM flux2-vae \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "\(name) matches the reference")
        }

        // The reference works channels-FIRST and this package channels-last, so every 4-D
        // intermediate is compared after transposing the reference's. The packed token sequence is
        // the one tensor both sides already agree on, `[batch, tokens, channels]`.
        func compareSpatial(_ name: String, _ mine: MLXArray, _ key: String) {
            guard let reference = arrays[key] else { return XCTFail("the record has no \(key)") }
            compare(name, mine, key, reference: channelsLast(reference))
        }

        let pixels = channelsLast(try XCTUnwrap(arrays["pixels"]))
        let (mean, _) = vae.encode(pixels)
        compareSpatial("latent", mean, "latent")

        // The patching, whitening and packing, each against the reference's own intermediate.
        let patched = codec.patchify(mean)
        compareSpatial("patched latent", patched, "patched")
        compareSpatial("whitened latent", codec.whiten(patched), "whitened")
        let tokens = codec.encode(latent: mean)
        compare("packed tokens", tokens, "packed")

        // The round trip back to the latent, then the decode.
        let restored = codec.decode(tokens: tokens, height: mean.dim(1) / 2, width: mean.dim(2) / 2)
        compareSpatial("unpatched latent", restored, "unpatched")
        let referenceDecoded = channelsLast(try XCTUnwrap(arrays["decoded"]))
        let decoded = vae.decode(restored); eval(decoded)
        let similarity = cosine(decoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceDecoded.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux2-vae: decode cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the decoded image matches the reference")

        // The decode from the REFERENCE's own latent, which separates the decoder's own agreement
        // from whatever the encoder's 1e-9 drift grows into through fifteen convolutions.
        let referenceLatent = channelsLast(try XCTUnwrap(arrays["unpatched"]))

        // Walked stage by stage against the reference's own hooks, so a disagreement inside the
        // decode names the stage that introduces it.
        let afterPostQuant = try XCTUnwrap(vae.postQuantConv)(referenceLatent)
        compareSpatial("decoder post_quant_conv", afterPostQuant, "seam.post_quant")
        let afterConvIn = vae.decoder.convIn(afterPostQuant)
        compareSpatial("decoder conv_in", afterConvIn, "seam.dec_conv_in")
        let afterMid = vae.decoder.midBlock(afterConvIn)
        compareSpatial("decoder mid_block", afterMid, "seam.dec_mid")
        let afterUp0 = vae.decoder.upBlocks[0](afterMid)
        compareSpatial("decoder up_blocks.0", afterUp0, "seam.dec_up0")
        var walked = afterUp0
        for block in vae.decoder.upBlocks.dropFirst() { walked = block(walked) }
        compareSpatial("decoder conv_norm_out", vae.decoder.normOut(walked), "seam.dec_norm_out")

        let isolated = vae.decode(referenceLatent); eval(isolated)
        let isolatedSimilarity = cosine(
            isolated.reshaped([-1]).asArray(Float.self).map(Double.init),
            referenceDecoded.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("SEAM flux2-vae decode from the reference's latent: cosine \(isolatedSimilarity)")
        XCTAssertGreaterThan(isolatedSimilarity, 0.9999, "the decoder alone matches the reference")
    }

    // The LTX-2 audio-video transformer, in both released arrangements: the one LTX-2.3 declares and
    // the three switches LTX-2.5 changes. The record carries both, so the arithmetic of every switch
    // is measured even though LTX-2.5's own configuration is behind its gate.
    func testLTX2TransformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_LTX2"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_LTX2 (run_reference.py ltx2)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let video = try XCTUnwrap(arrays["hidden"])
        let audio = try XCTUnwrap(arrays["audio_hidden"])
        let text = try XCTUnwrap(arrays["encoder"])
        let audioText = try XCTUnwrap(arrays["audio_encoder"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let audioTimestep = try XCTUnwrap(arrays["audio_timestep"])
        let sigma = try XCTUnwrap(arrays["sigma"])

        // The caption projections LTX-2.0 keeps inside the transformer, and the keyframe embedding
        // LTX-2.5 adds, are paths no released arrangement measured here would otherwise exercise, so
        // the record carries a configuration for each.
        var tiny20 = NFKMLXLTX2Configuration.tiny
        tiny20.usesPromptEmbeddings = true
        let keyframes = try XCTUnwrap(arrays["keyframes"]).reshaped([1, -1])

        for (prefix, configuration) in [("l20", tiny20), ("l23", NFKMLXLTX2Configuration.tiny),
                                        ("l25", NFKMLXLTX2Configuration.tiny25)] {
            let net = NFKMLXLTX2TransformerNet(configuration)
            let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
                key.hasPrefix("w::\(prefix).") ? (String(key.dropFirst(3 + prefix.count + 1)), value) : nil
            }
            try NFKMLXWeights.apply(weights, to: net)

            func compare(_ name: String, _ mine: MLXArray, _ key: String) {
                guard let reference = arrays["\(prefix).\(key)"] else {
                    return XCTFail("the record has no \(prefix).\(key)")
                }
                eval(mine)
                let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                        reference.reshaped([-1]).asArray(Float.self).map(Double.init))
                print("SEAM ltx2 \(prefix) \(name): cosine \(similarity)")
                XCTAssertGreaterThan(similarity, 0.9999, "\(prefix) \(name) matches the reference")
            }

            let rope = NFKLTX2Rope(dim: configuration.innerDim, heads: configuration.numAttentionHeads,
                                   theta: configuration.ropeTheta)
            let positions = NFKLTX2Rope.videoPositions(frames: 2, height: 2, width: 3,
                                                       configuration: configuration, fps: 24)
            let (cosTable, sinTable) = rope.table(positions: positions)
            compare("video rotary cosine", cosTable, "rope_cos")
            compare("video rotary sine", sinTable, "rope_sin")
            compare("video timestep modulation", net.timeEmbed(timestep.reshaped([-1])).modulation, "temb")
            compare("audio timestep modulation",
                    net.audioTimeEmbed(audioTimestep.reshaped([-1])).modulation, "temb_audio")

            let (predictedVideo, predictedAudio) = net(
                video: video, audio: audio,
                text: prefix == "l20" ? try XCTUnwrap(arrays["caption"]) : text,
                audioText: prefix == "l20" ? try XCTUnwrap(arrays["audio_caption"]) : audioText,
                timestep: timestep, audioTimestep: audioTimestep, sigma: sigma, frames: 2,
                height: 2, width: 3, audioFrames: audio.dim(1),
                keyframes: prefix == "l25" ? keyframes : nil)
            eval(predictedVideo, predictedAudio)
            compare("video velocity", predictedVideo, "video")
            compare("audio velocity", predictedAudio, "audio")
            let similarity = cosine(
                predictedVideo.reshaped([-1]).asArray(Float.self).map(Double.init),
                try XCTUnwrap(arrays["\(prefix).video"]).reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY ltx2-\(prefix): video velocity cosine \(similarity)")
        }
    }

    // FLUX.2's transformer at the tiny random configuration. Five seams are recorded so a divergence
    // is located rather than guessed: the timestep-and-guidance conditioning, the shared double- and
    // single-stream modulation vectors, and the first block of each kind.
    // The declared geometry against a REAL checkpoint. `testFlux2TransformerMatchesTheReference`
    // measures the arithmetic exactly at a tiny configuration, and the structural check proves 169
    // tensors load at the right shapes; neither catches a preset that loads cleanly and then computes
    // something else. klein 4B is 3.88B, about 7.8 GB at the released bfloat16, which this machine
    // holds. Both sides run that precision, so the figure describes it rather than the arithmetic.
    func testFlux2Klein4BTransformerMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_REAL"], let release = config["IK_VAL_FLUX2_KLEIN_4B"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_REAL (run_reference.py flux2_real --checkpoint <transformer dir>) "
                          + "and IK_VAL_FLUX2_KLEIN_4B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release)
        let configuration = try NFKMLXFlux2TransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        XCTAssertFalse(configuration.guidanceEmbeds, "klein carries no guidance embedding")
        // The released config is the declared preset, read back rather than assumed.
        XCTAssertEqual(configuration.numLayers, NFKMLXFlux2Configuration.klein4B.numLayers)
        XCTAssertEqual(configuration.numSingleLayers,
                       NFKMLXFlux2Configuration.klein4B.numSingleLayers)
        XCTAssertEqual(configuration.numLayers,
                       Int(try XCTUnwrap(arrays["num_layers"]).asArray(Int32.self)[0]))
        XCTAssertEqual(configuration.numSingleLayers,
                       Int(try XCTUnwrap(arrays["num_single_layers"]).asArray(Int32.self)[0]))

        let net = NFKMLXFlux2TransformerNet(configuration)
        try NFKMLXFlux2TransformerNet.loadWeights(into: net, from: directory, precision: .checkpoint)

        let output = net(try XCTUnwrap(arrays["hidden"]).asType(.bfloat16),
                         encoderHidden: try XCTUnwrap(arrays["encoder"]).asType(.bfloat16),
                         timestep: try XCTUnwrap(arrays["timestep"]).asType(.bfloat16),
                         guidance: arrays["guidance"].map { $0.asType(.bfloat16) },
                         imageIds: try XCTUnwrap(arrays["img_ids"]),
                         textIds: try XCTUnwrap(arrays["txt_ids"]))
        eval(output)
        let similarity = cosine(
            output.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
            try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux2-klein-4b-real: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99,
                             "the released FLUX.2 [klein] 4B transformer matches the reference")
    }

    // The 9B geometry against a real checkpoint, the base sibling being the reachable 9B release. It
    // is 18 GB at the released bfloat16 and 36 GB at float32, which this machine cannot hold, so this
    // is the bfloat16 run alone, read against the bfloat16 floor klein 4B measured for the same
    // architecture (the reference's own bfloat16 against its own float32: 0.99919).
    func testFlux2KleinBase9BTransformerMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_BASE_9B_REAL"],
              let release = config["IK_VAL_FLUX2_KLEIN_BASE_9B"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_BASE_9B_REAL (run_reference.py flux2_real --checkpoint "
                          + "<base-9B transformer dir>) and IK_VAL_FLUX2_KLEIN_BASE_9B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release)
        let configuration = try NFKMLXFlux2TransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        XCTAssertEqual(configuration.numLayers, NFKMLXFlux2Configuration.klein9B.numLayers)
        XCTAssertEqual(configuration.numSingleLayers, NFKMLXFlux2Configuration.klein9B.numSingleLayers)
        XCTAssertEqual(configuration.jointAttentionDim, NFKMLXFlux2Configuration.klein9B.jointAttentionDim)

        let net = NFKMLXFlux2TransformerNet(configuration)
        try NFKMLXFlux2TransformerNet.loadWeights(into: net, from: directory, precision: .checkpoint)
        let output = net(try XCTUnwrap(arrays["hidden"]).asType(.bfloat16),
                         encoderHidden: try XCTUnwrap(arrays["encoder"]).asType(.bfloat16),
                         timestep: try XCTUnwrap(arrays["timestep"]).asType(.bfloat16),
                         guidance: arrays["guidance"].map { $0.asType(.bfloat16) },
                         imageIds: try XCTUnwrap(arrays["img_ids"]),
                         textIds: try XCTUnwrap(arrays["txt_ids"]))
        eval(output)
        let similarity = cosine(
            output.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
            try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux2-klein-base-9b-real: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99,
                             "the released FLUX.2 [klein] base 9B transformer matches the reference")
    }

    // The base 9B release cut to its first two double and two single blocks, on its real weights. The
    // whole release is 36 GB at float32, which does not fit, so its bfloat16 figure alone cannot tell
    // a precision floor from a defect. The cut keeps everything the 9B geometry adds (width, heads,
    // the 12288-wide text projection, the heads of the model) and drops only repeated depth; only the
    // kept tensors are read.
    func testFlux2KleinBase9BCutMatchesTheReferenceAtFloat32OnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_BASE_9B_TRUNCATED"],
              let release = config["IK_VAL_FLUX2_KLEIN_BASE_9B"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_BASE_9B_TRUNCATED (run_reference.py flux2_real_truncated "
                          + "--checkpoint <base-9B transformer dir>) and IK_VAL_FLUX2_KLEIN_BASE_9B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        var configuration = NFKMLXFlux2Configuration.klein9B
        configuration.numLayers = 2
        configuration.numSingleLayers = 2
        func kept(_ key: String) -> String? {
            for (prefix, count) in [("transformer_blocks.", 2), ("single_transformer_blocks.", 2)]
            where key.hasPrefix(prefix) {
                let index = Int(key.dropFirst(prefix.count).prefix { $0.isNumber }) ?? .max
                return index < count ? key : nil
            }
            return key
        }
        func output(_ precision: NFKMLXWeightPrecision, _ dtype: DType) throws -> MLXArray {
            let net = NFKMLXFlux2TransformerNet(configuration)
            try NFKMLXWeights.apply(try NFKMLXReleaseWeights.materializedArrays(
                inDirectory: URL(fileURLWithPath: release), precision: precision, remap: kept), to: net)
            let result = net(try XCTUnwrap(arrays["hidden"]).asType(dtype),
                             encoderHidden: try XCTUnwrap(arrays["encoder"]).asType(dtype),
                             timestep: try XCTUnwrap(arrays["timestep"]).asType(dtype), guidance: nil,
                             imageIds: try XCTUnwrap(arrays["img_ids"]), textIds: try XCTUnwrap(arrays["txt_ids"]))
                .asType(.float32)
            eval(result)
            NFKMLXGPU.clearCache()
            return result
        }
        func cosineWith(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                   reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }
        let referenceF32 = try XCTUnwrap(arrays["output"]), referenceBF16 = try XCTUnwrap(arrays["output_bf16"])
        let float32 = cosineWith(try output(.float32, .float32), referenceF32)
        let mineBF16 = try output(.checkpoint, .bfloat16)
        let bf16AgainstBF16 = cosineWith(mineBF16, referenceBF16)
        let bf16AgainstF32 = cosineWith(mineBF16, referenceF32)
        let referenceFloor = cosineWith(referenceBF16, referenceF32)
        print("VALIDATION PARITY flux2-klein-base-9b-cut (2+2 blocks, released weights): float32 \(float32); "
              + "bfloat16 against the reference's bfloat16 \(bf16AgainstBF16), against its float32 "
              + "\(bf16AgainstF32); the reference's own bfloat16 against its float32 \(referenceFloor)")
        XCTAssertGreaterThan(float32, 0.9999, "at float32 the 9B geometry matches the reference on real weights")
    }

    // The same released weights and inputs at float32. The bfloat16 figure sits near 0.999, and the
    // reference's OWN bfloat16 output agrees with its own float32 output only to 0.99919, so a
    // bfloat16 cosine cannot separate this architecture's precision floor from a precision-specific
    // defect. At float32 it can: the arithmetic on real weights is what this measures, which the tiny
    // configuration cannot reach. 15.5 GB resident, so it runs as its own process.
    func testFlux2Klein4BTransformerMatchesTheReferenceAtFloat32OnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_REAL_F32"], let release = config["IK_VAL_FLUX2_KLEIN_4B"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_REAL_F32 (run_reference.py flux2_real_f32 --checkpoint "
                          + "<transformer dir>) and IK_VAL_FLUX2_KLEIN_4B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release)
        let configuration = try NFKMLXFlux2TransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        let net = NFKMLXFlux2TransformerNet(configuration)
        try NFKMLXFlux2TransformerNet.loadWeights(into: net, from: directory, precision: .float32)

        let output = net(try XCTUnwrap(arrays["hidden"]),
                         encoderHidden: try XCTUnwrap(arrays["encoder"]),
                         timestep: try XCTUnwrap(arrays["timestep"]),
                         guidance: arrays["guidance"],
                         imageIds: try XCTUnwrap(arrays["img_ids"]),
                         textIds: try XCTUnwrap(arrays["txt_ids"]))
        eval(output)
        let similarity = cosine(
            output.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
            try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux2-klein-4b-real-f32: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999,
                             "at float32 the released FLUX.2 [klein] 4B transformer matches the reference")
    }

    // Inpainting against the reference's own `Flux2KleinInpaintPipeline.__call__`, at its own
    // defaults of 50 steps and strength 0.8, twice: distilled (no guidance) and guided. The mask's
    // edges fall between packing cells, so its packed grid carries fractional blend weights.
    func testFlux2InpaintingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_INPAINT"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_INPAINT (run_reference.py flux2_inpaint)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func channelsLast(_ x: MLXArray) -> MLXArray { x.transposed(0, 2, 3, 1) }
        func cosineWith(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        let transformer = NFKMLXFlux2TransformerNet(NFKMLXFlux2Configuration(
            inChannels: 16, numLayers: 2, numSingleLayers: 2, attentionHeadDim: 8,
            numAttentionHeads: 2, jointAttentionDim: 24, timestepGuidanceChannels: 16,
            axesDimsRope: [2, 2, 2, 2], guidanceEmbeds: false))
        try NFKMLXWeights.apply(arrays.compactMap { key, value in
            key.hasPrefix("w::transformer.") ? (String(key.dropFirst(15)), value) : nil
        }, to: transformer)
        var vaeConfiguration = NFKMLXSDVAEConfiguration.flux2
        vaeConfiguration.latentChannels = 4
        vaeConfiguration.blockChannels = [8, 16]
        vaeConfiguration.layersPerBlock = 1
        vaeConfiguration.normalizationGroups = 4
        let autoencoder = NFKMLXSDAutoencoder(configuration: vaeConfiguration)
        try NFKMLXWeights.apply(arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::vae."), !key.hasPrefix("w::vae.bn.") else { return nil }
            return (NFKMLXStableDiffusionModels.remapVAEKey(String(key.dropFirst(7))),
                    value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }, to: autoencoder)
        let codec = NFKMLXFlux2LatentCodec(patchedChannels: 16, epsilon: 1e-4, patch: 2)
        try NFKMLXWeights.apply([
            ("running_mean", try XCTUnwrap(arrays["w::vae.bn.running_mean"])),
            ("running_var", try XCTUnwrap(arrays["w::vae.bn.running_var"]))], to: codec)
        let pipeline = NFKMLXFlux2Pipeline(transformer: transformer, autoencoder: autoencoder, codec: codec)

        // The start step is the reference's double-precision `int(steps - steps * strength)`. A
        // single-precision strength widens to 0.80000001 and would start one step earlier.
        let strength = 0.8
        XCTAssertEqual(Int(max(50.0 - min(50.0 * strength, 50.0), 0)), 10)
        XCTAssertEqual(Int(max(50.0 - min(50.0 * Double(Float(strength)), 50.0), 0)), 9)

        for name in ["distilled", "guided"] {
            let image = channelsLast(try XCTUnwrap(arrays["\(name).init_image"]))
            let mask = channelsLast(try XCTUnwrap(arrays["\(name).mask_full"]))
            XCTAssertEqual(Int(try XCTUnwrap(arrays["\(name).start_step"]).asArray(Int32.self)[0]), 10,
                           "\(name): the reference starts where the double-precision rule says")

            // The seams the loop starts from: the source latent and the packed mask.
            let source = codec.encode(latent: autoencoder.encode(image).mean)
            let sourceCosine = cosineWith(source, try XCTUnwrap(arrays["\(name).source"]))
            let packedMask = NFKMLXResample.resizeBilinear(
                (mask .>= MLXArray(Float(0.5))).asType(.float32), height: 4, width: 4)
                .reshaped([1, 16, 1])
            let reference = try XCTUnwrap(arrays["\(name).mask_packed"])
            XCTAssertEqual(packedMask.asArray(Float.self), reference.reshaped([-1]).asArray(Float.self),
                           "\(name): the packed mask, fractional edge cells included, is the reference's")

            let output = try pipeline.inpaint(
                promptEmbeds: try XCTUnwrap(arrays["embeds"]),
                negativeEmbeds: name == "guided" ? try XCTUnwrap(arrays["negative"]) : nil,
                image: image, mask: mask, strength: strength, steps: 50, guidanceScale: 3,
                noise: try XCTUnwrap(arrays["\(name).noise"]))
            let similarity = cosineWith(output, channelsLast(try XCTUnwrap(arrays["\(name).output"])))
            print("VALIDATION PARITY flux2-inpaint \(name): source latent \(sourceCosine), "
                  + "image cosine \(similarity) over 40 steps")
            XCTAssertGreaterThan(sourceCosine, 0.9999, "\(name): the source latent matches")
            XCTAssertGreaterThan(similarity, 0.9999, "\(name): the inpainted image matches the reference")
        }
    }

    // FLUX.2 [klein] 9B KV's reference cache against the reference transformer under its own KV
    // processors, and its own `Flux2KleinKVPipeline.__call__`. The weights are drawn at a scale where
    // the reference cache and ordinary reference conditioning differ (cosine 0.912); at the harness's
    // usual scale they agree to 1e-12 and a port of the wrong mechanism would pass.
    func testFlux2ReferenceCacheMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_KV"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2_KV (run_reference.py flux2_kv)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], "the record has no \(key)") }
        func cosineWith(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            return cosine(mine.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        let net = NFKMLXFlux2TransformerNet(NFKMLXFlux2Configuration(
            inChannels: 16, numLayers: 2, numSingleLayers: 2, attentionHeadDim: 8,
            numAttentionHeads: 2, jointAttentionDim: 24, timestepGuidanceChannels: 16,
            axesDimsRope: [2, 2, 2, 2], guidanceEmbeds: false))
        try NFKMLXWeights.apply(arrays.compactMap { key, value in
            key.hasPrefix("w::transformer.") ? (String(key.dropFirst(15)), value) : nil
        }, to: net)

        let reference = try array("reference"), latents = try array("latents")
        let embeds = try array("embeds"), textIds = try array("text_ids")
        let referenceIds = try array("reference_ids"), latentIds = try array("latent_ids")
        let (extracted, cache) = net.extractingReferences(
            concatenated([reference, latents], axis: 1), referenceCount: reference.dim(1),
            encoderHidden: embeds, timestep: try array("timestep"), guidance: nil,
            imageIds: concatenated([referenceIds, latentIds], axis: 0), textIds: textIds)
        let extractedCosine = cosineWith(extracted, try array("extracted"))

        // The cache holds post-rotary keys and values; the reference stores them (batch, tokens,
        // heads, head_dim) where this package holds (batch, heads, tokens, head_dim).
        XCTAssertEqual(cache.referenceCount, reference.dim(1))
        for (name, mine) in [("double0.key", cache.double[0].key), ("double0.value", cache.double[0].value),
                             ("single0.key", cache.single[0].key), ("single0.value", cache.single[0].value)] {
            let similarity = cosineWith(mine.transposed(0, 2, 1, 3), try array("cache.\(name)"))
            print("SEAM flux2-kv cached \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "the cached \(name) matches the reference")
        }

        let cached = net(try array("later"), encoderHidden: embeds, timestep: try array("timestep_later"),
                         guidance: nil, imageIds: latentIds, textIds: textIds, referenceCache: cache)
        let cachedCosine = cosineWith(cached, try array("cached"))

        // The discrimination the scale buys: ordinary conditioning is a different function here.
        let ordinary = try array("ordinary")
        let ordinaryPort = net(concatenated([latents, reference], axis: 1), encoderHidden: embeds,
                               timestep: try array("timestep"), guidance: nil,
                               imageIds: concatenated([latentIds, referenceIds], axis: 0),
                               textIds: textIds)[0..., 0 ..< latents.dim(1), 0...]
        let separation = cosineWith(extracted, ordinary)
        XCTAssertGreaterThan(cosineWith(ordinaryPort, ordinary), 0.9999, "ordinary conditioning is unchanged")
        XCTAssertLessThan(separation, 0.99, "the reference cache is not ordinary conditioning at this scale")

        // The pipeline, through the reference's own __call__ at its default of 4 steps.
        var vaeConfiguration = NFKMLXSDVAEConfiguration.flux2
        vaeConfiguration.latentChannels = 4
        vaeConfiguration.blockChannels = [8, 16]
        vaeConfiguration.layersPerBlock = 1
        vaeConfiguration.normalizationGroups = 4
        let autoencoder = NFKMLXSDAutoencoder(configuration: vaeConfiguration)
        try NFKMLXWeights.apply(arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::vae."), !key.hasPrefix("w::vae.bn.") else { return nil }
            return (NFKMLXStableDiffusionModels.remapVAEKey(String(key.dropFirst(7))),
                    value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }, to: autoencoder)
        let codec = NFKMLXFlux2LatentCodec(patchedChannels: 16, epsilon: 1e-4, patch: 2)
        try NFKMLXWeights.apply([("running_mean", try array("w::vae.bn.running_mean")),
                                 ("running_var", try array("w::vae.bn.running_var"))], to: codec)
        let pipeline = NFKMLXFlux2Pipeline(transformer: net, autoencoder: autoencoder, codec: codec)

        let pixels = try array("pipeline.reference_pixels").transposed(0, 2, 3, 1)
        let referenceLatent = autoencoder.encode(pixels).mean
        let tokensCosine = cosineWith(codec.encode(latent: referenceLatent), try array("pipeline.reference_tokens"))
        let image = pipeline.generateCachingReferences(
            promptEmbeds: embeds, latentHeight: 4, latentWidth: 4, steps: 4,
            references: [referenceLatent], noise: try array("pipeline.start"))
        let imageCosine = cosineWith(image, try array("pipeline.output").transposed(0, 2, 3, 1))

        print("VALIDATION PARITY flux2-kv: extracting velocity \(extractedCosine), cached velocity "
              + "\(cachedCosine), reference tokens \(tokensCosine), 4-step image \(imageCosine); "
              + "ordinary conditioning sits at \(separation)")
        XCTAssertGreaterThan(extractedCosine, 0.9999, "the extracting step matches the reference")
        XCTAssertGreaterThan(cachedCosine, 0.9999, "a cached step matches the reference")
        XCTAssertGreaterThan(tokensCosine, 0.9999, "the reference image's packed tokens match")
        XCTAssertGreaterThan(imageCosine, 0.9999, "the reference-cache pipeline matches the reference")
    }

    /// The reference cache on the RELEASED `FLUX.2-klein-9b-kv` transformer, whole at bfloat16 or cut to
    /// its first two double and two single blocks at float32, against a record from
    /// `run_reference.py flux2_kv_real` or `flux2_kv_real_truncated`.
    private func flux2KVReleased(record key: String, cut: Bool) throws -> (extracted: Double, cached: Double,
                                                                            separation: Double) {
        guard let path = config[key], let release = config["IK_VAL_FLUX2_KLEIN_9B_KV"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key) and IK_VAL_FLUX2_KLEIN_9B_KV")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(arrays[name], "no \(name) in the record") }
        var configuration = NFKMLXFlux2Configuration.klein9B
        if cut {
            configuration.numLayers = 2
            configuration.numSingleLayers = 2
        }
        func kept(_ name: String) -> String? {
            guard cut else { return name }
            for prefix in ["transformer_blocks.", "single_transformer_blocks."] where name.hasPrefix(prefix) {
                return (Int(name.dropFirst(prefix.count).prefix { $0.isNumber }) ?? .max) < 2 ? name : nil
            }
            return name
        }
        let dtype: DType = cut ? .float32 : .bfloat16
        let net = NFKMLXFlux2TransformerNet(configuration)
        try NFKMLXWeights.apply(try NFKMLXReleaseWeights.materializedArrays(
            inDirectory: URL(fileURLWithPath: release), precision: cut ? .float32 : .checkpoint, remap: kept), to: net)
        func cosineWith(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            return cosine(mine.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }
        let reference = try array("reference").asType(dtype), latents = try array("latents").asType(dtype)
        let embeds = try array("embeds").asType(dtype)
        let (extracted, cache) = net.extractingReferences(
            concatenated([reference, latents], axis: 1), referenceCount: reference.dim(1),
            encoderHidden: embeds, timestep: try array("timestep").asType(dtype), guidance: nil,
            imageIds: concatenated([try array("reference_ids"), try array("latent_ids")], axis: 0),
            textIds: try array("text_ids"))
        eval([extracted] + cache.arrays)
        let cached = net(try array("later").asType(dtype), encoderHidden: embeds,
                         timestep: try array("timestep_later").asType(dtype), guidance: nil,
                         imageIds: try array("latent_ids"), textIds: try array("text_ids"),
                         referenceCache: cache)
        let result = (cosineWith(extracted, try array("extracted")), cosineWith(cached, try array("cached")),
                      cosineWith(extracted, try array("ordinary")))
        NFKMLXGPU.clearCache()
        return result
    }

    func testFlux2Klein9BKVReferenceCacheMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        let (extracted, cached, separation) = try flux2KVReleased(record: "IK_PARITY_FLUX2_KV_REAL", cut: false)
        print("VALIDATION PARITY flux2-klein-9b-kv-real (bfloat16, whole): extracting velocity \(extracted), "
              + "cached velocity \(cached); ordinary conditioning on the same tokens sits at \(separation)")
        XCTAssertGreaterThan(extracted, 0.99, "the released KV transformer's extracting step matches")
        XCTAssertGreaterThan(cached, 0.99, "the released KV transformer's cached step matches")
    }

    func testFlux2Klein9BKVCutReferenceCacheMatchesTheReferenceAtFloat32OnReleasedWeights() throws {
        try requireMLXRuntime()
        let (extracted, cached, separation) = try flux2KVReleased(record: "IK_PARITY_FLUX2_KV_REAL_TRUNCATED",
                                                                 cut: true)
        print("VALIDATION PARITY flux2-klein-9b-kv-cut (float32, 2+2 blocks): extracting velocity "
              + "\(extracted), cached velocity \(cached); ordinary conditioning sits at \(separation)")
        XCTAssertGreaterThan(extracted, 0.9999, "at float32 the extracting step matches on real weights")
        XCTAssertGreaterThan(cached, 0.9999, "at float32 the cached step matches on real weights")
    }

    /// The 9B text conditioning from the prompt string, through the facade's own `encode(prompt:)`,
    /// with the encoder whole at bfloat16 (through `loadedRelease`, the facade's loader) or cut to 28
    /// layers at float32, which computes the COMPLETE conditioning because nothing past hidden state
    /// 27 is read.
    private func flux2Text9B(record key: String, cut: Bool) throws -> [(tokens: Int, cosine: Double)] {
        guard let path = config[key], let release = config["IK_VAL_FLUX2_KLEIN_BASE_9B_ROOT"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key) and IK_VAL_FLUX2_KLEIN_BASE_9B_ROOT")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let root = URL(fileURLWithPath: release)
        let encoderDirectory = root.appendingPathComponent("text_encoder")
        let textEncoder: NFKMLXFlux2TextEncoder
        if cut {
            let load = try NFKMLXFlux2.encoderLoad(
                directory: encoderDirectory,
                configuration: try NFKMLXLanguage.configuration(
                    fromHuggingFace: encoderDirectory.appendingPathComponent("config.json")),
                layers: [9, 18, 27])
            XCTAssertTrue(load.isTrimmed)
            XCTAssertEqual(load.configuration.layerCount, 27)
            let decoder = NFKMLXLanguage.makeNet(load.configuration)
            try NFKMLXLanguage.loadStreamedWeights(into: decoder, fromDirectory: encoderDirectory, precision: .float32,
                                                   streamed: [], moduleKey: load.moduleKey)
            textEncoder = NFKMLXFlux2TextEncoder(decoder: decoder, layers: [9, 18, 27])
            textEncoder.normalizesLastState = load.normalizesLastState
        } else {
            let decoder = try NFKMLXLanguage.loadedRelease(at: encoderDirectory, precision: .checkpoint).0
            textEncoder = NFKMLXFlux2TextEncoder(decoder: decoder, layers: [9, 18, 27])
        }
        let tokenizerDirectory = root.appendingPathComponent("tokenizer")
        let flux = NFKMLXFlux2(
            pipeline: NFKMLXFlux2Pipeline(transformer: NFKMLXFlux2TransformerNet(.tiny),
                                          autoencoder: NFKMLXSDAutoencoder(configuration: .flux2),
                                          codec: NFKMLXFlux2LatentCodec()),
            textEncoder: textEncoder,
            tokenizer: try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: tokenizerDirectory)),
            chatTemplate: try String(contentsOf: tokenizerDirectory.appendingPathComponent("chat_template.jinja"),
                                     encoding: .utf8))
        var results = [(tokens: Int, cosine: Double)]()
        var index = 0
        while let promptBytes = arrays["prompt.\(index)"] {
            let prompt = String(decoding: promptBytes.asArray(UInt8.self), as: UTF8.self)
            let mask = try XCTUnwrap(arrays["attention_mask.\(index)"]).asArray(Int32.self)
            let realCount = mask.filter { $0 != 0 }.count
            let referenceIds = try XCTUnwrap(arrays["input_ids.\(index)"]).asArray(Int32.self).map(Int.init)
            XCTAssertEqual(try flux.tokens(forPrompt: prompt), Array(referenceIds.prefix(realCount)))
            let embedding = try flux.encode(prompt: prompt).asType(.float32)
            eval(embedding)
            let reference = try XCTUnwrap(arrays["embedding.\(index)"])
            results.append((realCount, cosine(embedding.reshaped([-1]).asArray(Float.self).map(Double.init),
                                              reference.reshaped([-1]).asArray(Float.self).map(Double.init))))
            index += 1
        }
        NFKMLXGPU.clearCache()
        XCTAssertFalse(results.isEmpty, "the record carries prompts")
        return results
    }

    func testFlux2Klein9BTextEncodingMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        for (index, result) in try flux2Text9B(record: "IK_PARITY_FLUX2_TEXT_9B", cut: false).enumerated() {
            print("VALIDATION PARITY flux2-text-9b-real (bfloat16, whole) prompt \(index) (\(result.tokens) tokens): "
                  + "conditioning cosine \(result.cosine)")
            XCTAssertGreaterThan(result.cosine, 0.99, "prompt \(index): the 9B conditioning matches")
        }
    }

    func testFlux2Klein9BTextEncodingCutMatchesTheReferenceAtFloat32OnReleasedWeights() throws {
        try requireMLXRuntime()
        for (index, result) in try flux2Text9B(record: "IK_PARITY_FLUX2_TEXT_9B_TRUNCATED", cut: true).enumerated() {
            print("VALIDATION PARITY flux2-text-9b-cut (float32, the shipped 27-layer trim, the complete conditioning) "
                  + "prompt \(index) (\(result.tokens) tokens): conditioning cosine \(result.cosine)")
            XCTAssertGreaterThan(result.cosine, 0.9999, "prompt \(index): at float32 the 9B conditioning matches")
        }
    }

    // FLUX.2 [klein] base 9B end to end through the facade, a prompt string in and an image out. Its
    // 11.7 GB trimmed encoder and 17 GB transformer do not fit a 32 GB machine together, so the facade stages
    // them: the placement checked is the plan's for THIS machine's budget, not a written-down one.
    func testFlux2Klein9BRunsEndToEndThroughTheFacadeOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let release = config["IK_VAL_FLUX2_KLEIN_BASE_9B_ROOT"],
              FileManager.default.fileExists(atPath: release + "/vae/diffusion_pytorch_model.safetensors") else {
            throw XCTSkip("set IK_VAL_FLUX2_KLEIN_BASE_9B_ROOT to a full base 9B release directory")
        }
        let root = URL(fileURLWithPath: release)
        let configuration = try NFKMLXFlux2TransformerNet.configuration(
            fromHuggingFace: root.appendingPathComponent("transformer/config.json"))
        let placement = try NFKMLXFlux2.plan(directoryURL: root, configuration: configuration, heldBesideTransformer: 0,
                                             residency: .automatic, budget: NFKMLXResidencyBudget.current())
        let expected = (resident: placement.plan.holdsStagesResident, encoderFloat32: placement.plan.widens(0))
        let start = Date()
        let flux = try NFKMLXFlux2.flux2(directoryURL: root)
        XCTAssertEqual(flux.holdsStagesResident, expected.resident)
        XCTAssertEqual(flux.encodesInFloat32, expected.encoderFloat32)
        XCTAssertEqual(flux.streamedLayerCount, placement.streamed.count)
        XCTAssertEqual(flux.streamedTextEncoderLayerCount, placement.streamedTextEncoderLayers.count)
        XCTAssertFalse(flux.isDistilled, "the base release guides")
        flux.steps = 2
        let image = try flux.image(forPrompt: "a red fox in the snow", width: 256, height: 256, seed: 0)
        let seconds = Date().timeIntervalSince(start)
        XCTAssertEqual(image.shape, [1, 256, 256, 3])
        let values = image.reshaped([-1]).asArray(Float.self)
        XCTAssertTrue(values.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= 1 }, "a finite image in [0, 1]")
        if !expected.resident {
            XCTAssertFalse(flux.isHoldingTextEncoder || flux.isHoldingPipeline, "a staged run holds neither stage after")
        }
        print("VALIDATION flux2-klein-base-9b end to end: \(expected.resident ? "resident" : "staged"), "
              + "encoder \(expected.encoderFloat32 ? "float32" : "as stored"), \(flux.streamedTextEncoderLayerCount) "
              + "Qwen3 layers and \(flux.streamedLayerCount) blocks streamed, 256x256 in 2 guided steps, "
              + String(format: "%.0f s with both loads", seconds))
        NFKMLXGPU.clearCache()
    }

    func testFlux2GuidesOnlyWhereTheReferenceDoes() throws {
        XCTAssertFalse(NFKMLXFlux2.guides(isDistilled: true, guidance: 8), "a distilled release never guides")
        XCTAssertTrue(NFKMLXFlux2.guides(isDistilled: false, guidance: 4), "a base release guides above 1")
        XCTAssertFalse(NFKMLXFlux2.guides(isDistilled: false, guidance: 1), "a scale of 1 is no guidance")

        let empty = FileManager.default.temporaryDirectory
            .appendingPathComponent("flux2-no-index-\(UUID().uuidString)")
        XCTAssertFalse(NFKMLXFlux2.isDistilled(releaseDirectory: empty),
                       "an absent model_index.json is the reference's default of false")
        if let release = config["IK_VAL_FLUX2_KLEIN_4B_ROOT"],
           FileManager.default.fileExists(atPath: release + "/model_index.json") {
            XCTAssertTrue(NFKMLXFlux2.isDistilled(releaseDirectory: URL(fileURLWithPath: release)),
                          "the released klein 4B marks itself step distilled")
        }
    }

    func testFlux2TransformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX2 (run_reference.py flux2)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let hidden = try XCTUnwrap(arrays["hidden"])
        let encoder = try XCTUnwrap(arrays["encoder"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let guidance = try XCTUnwrap(arrays["guidance"])
        let imageIds = try XCTUnwrap(arrays["img_ids"])
        let textIds = try XCTUnwrap(arrays["txt_ids"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXFlux2TransformerNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(weights, to: net)

        func compare(_ name: String, _ mine: MLXArray, _ key: String) {
            guard let reference = arrays[key] else { return XCTFail("the record has no \(key)") }
            eval(mine)
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM flux2 \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "\(name) matches the reference")
        }

        // The ids the reference built with `cartesian_prod` are reproduced here, so the two id helpers
        // are measured rather than assumed.
        XCTAssertEqual(NFKMLXFlux2TransformerNet.imageIds(height: 2, width: 3).asArray(Float.self),
                       imageIds.asArray(Float.self), "the image id grid matches the pipeline's")
        XCTAssertEqual(NFKMLXFlux2TransformerNet.textIds(length: encoder.dim(1)).asArray(Float.self),
                       textIds.asArray(Float.self), "the text ids number the tokens as the pipeline does")

        let temb = net.timeGuidanceEmbed(timestep: timestep * 1000, guidance: guidance * 1000)
        compare("timestep and guidance conditioning", temb, "temb")
        compare("shared double-stream image modulation", net.doubleModImage(temb), "mod_img")
        compare("shared single-stream modulation", net.singleMod(temb), "mod_single")

        let (cosTable, sinTable) = net.rope.table(ids: concatenated([textIds, imageIds], axis: 0))
        let (context0, image0, _) = net.transformerBlocks[0](
            net.xEmbedder(hidden), encoder: net.contextEmbedder(encoder),
            modImage: net.doubleModImage(temb), modText: net.doubleModText(temb),
            cos: cosTable, sin: sinTable)
        compare("first double block, image stream", image0, "double0_img")
        compare("first double block, text stream", context0, "double0_txt")
        compare("first single block", net.singleTransformerBlocks[0](
            concatenated([context0, image0], axis: 1), mod: net.singleMod(temb),
            cos: cosTable, sin: sinTable, textCount: context0.dim(1)).output, "single0")

        let output = net(hidden, encoderHidden: encoder, timestep: timestep, guidance: guidance,
                         imageIds: imageIds, textIds: textIds); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux2: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999,
                             "the predicted velocity matches the reference FLUX.2 transformer")
    }

    // FLUX.1 [schnell] transformer on the RELEASED 12B weights, at the bfloat16 they ship in. The tiny
    // configuration above measures the arithmetic exactly; this holds the released weights to diffusers'
    // FluxTransformer2DModel on a deliberately tiny spatial input (4 image tokens, 8 text tokens) so only
    // the weights are large. schnell carries no guidance embedding, so guidance is nil. The 12B transformer
    // needs ~24 GB resident, so this runs only when IK_PARITY_FLUX_REAL and IK_VAL_FLUX_SCHNELL are set,
    // on a machine that can hold it.
    func testFluxSchnellTransformerMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX_REAL"], let release = config["IK_VAL_FLUX_SCHNELL"] else {
            throw XCTSkip("set IK_PARITY_FLUX_REAL (run_reference.py flux_real) and IK_VAL_FLUX_SCHNELL")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release)
        let configuration = try NFKMLXFluxTransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        XCTAssertFalse(configuration.guidanceEmbeds, "schnell carries no guidance embedding")
        let net = NFKMLXFluxTransformerNet(configuration)
        try NFKMLXFluxTransformerNet.loadWeights(into: net, from: directory, precision: .checkpoint)

        let output = net(try XCTUnwrap(arrays["hidden"]).asType(.bfloat16),
                         encoderHidden: try XCTUnwrap(arrays["encoder"]).asType(.bfloat16),
                         pooled: try XCTUnwrap(arrays["pooled"]).asType(.bfloat16),
                         timestep: try XCTUnwrap(arrays["timestep"]).asType(.bfloat16),
                         guidance: nil, imageIds: try XCTUnwrap(arrays["img_ids"]))
        eval(output)
        let similarity = cosine(output.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                                try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux-schnell-real: velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the released FLUX.1 [schnell] transformer matches the reference")
    }

    // Two released FLUX.1 adapters held beside the released [schnell] transformer at their own strengths, one in
    // kohya's layout over the original model's fused layers and one in diffusers', against diffusers' FLUX loader
    // with both active through set_adapters, at bfloat16 on run_flux_real's inputs. The adapters' change to the
    // velocity compares apart from the bfloat16 distance between the two transformers.
    func testFluxHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        let record = try fluxAdapterRecord()
        let velocities = try fluxAdapterVelocities(record, streamed: [])
        try assertFluxAdapters("flux-adapters", velocities, record: record)
    }

    // testFluxHeldAdaptersMatchTheReference with six blocks streamed, three double and three single, the
    // adapters' detours held beside them: the held transformer's velocities, element for element, at the
    // record's strengths and at 0, and the record's bars.
    func testStreamedFluxHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        let record = try fluxAdapterRecord()
        let held = try fluxAdapterVelocities(record, streamed: [])
        NFKMLXGPU.clearCache()
        let streamed = try fluxAdapterVelocities(record, streamed: [2, 9, 18, 19, 37, 56])
        XCTAssertEqual(abs(streamed.adapted - held.adapted).max().item(Float.self), 0,
                       "the streamed velocity at the record's strengths is the held one")
        XCTAssertEqual(abs(streamed.base - held.base).max().item(Float.self), 0,
                       "the streamed velocity with every adapter at 0 is the held one")
        try assertFluxAdapters("flux-adapters-streamed", streamed, record: record)
    }

    /// The FLUX.1 adapter record with the release and the adapters it was made over.
    private struct FluxAdapterRecord {
        let arrays: [String: MLXArray]
        let release: URL
        let adapters: [URL]
        let strengths: [Float]
    }

    private func fluxAdapterRecord() throws -> FluxAdapterRecord {
        guard let path = config["IK_PARITY_FLUX_ADAPTERS"], let release = config["IK_VAL_FLUX_SCHNELL"],
              let realism = config["IK_VAL_LORA_FLUX_SUPER_REALISM"], let hyper = config["IK_VAL_HYPER_FLUX_8STEP_LORA"] else {
            throw XCTSkip("set IK_PARITY_FLUX_ADAPTERS, IK_VAL_FLUX_SCHNELL, IK_VAL_LORA_FLUX_SUPER_REALISM, and "
                          + "IK_VAL_HYPER_FLUX_8STEP_LORA")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let adapters = [URL(fileURLWithPath: realism), URL(fileURLWithPath: hyper)]
        XCTAssertEqual(strengths.count, adapters.count, "the record holds one strength per adapter")
        return FluxAdapterRecord(arrays: arrays, release: URL(fileURLWithPath: release), adapters: adapters,
                                 strengths: strengths)
    }

    /// The released [schnell] transformer's velocity on the record's inputs with its adapters held, `streamed`
    /// blocks left in the release: at the record's strengths, and with every adapter at 0.
    private func fluxAdapterVelocities(_ record: FluxAdapterRecord,
                                       streamed: Set<Int>) throws -> (adapted: MLXArray, base: MLXArray) {
        let arrays = record.arrays
        let net = NFKMLXFluxTransformerNet(try NFKMLXFluxTransformerNet.configuration(
            fromHuggingFace: record.release.appendingPathComponent("config.json")))
        try NFKMLXFluxTransformerNet.loadWeights(into: net, from: record.release, precision: .checkpoint,
                                                 streamed: streamed)
        try NFKMLXFluxAdapters.hold(zip(record.adapters, record.strengths).map { (url: $0, strength: $1) }, in: net)

        func velocity(at run: [Float]) throws -> MLXArray {
            let output = try NFKMLXAdapterRun.$strengths.withValue(run) {
                net(try XCTUnwrap(arrays["hidden"]).asType(.bfloat16),
                    encoderHidden: try XCTUnwrap(arrays["encoder"]).asType(.bfloat16),
                    pooled: try XCTUnwrap(arrays["pooled"]).asType(.bfloat16),
                    timestep: try XCTUnwrap(arrays["timestep"]).asType(.bfloat16),
                    guidance: nil, imageIds: try XCTUnwrap(arrays["img_ids"]))
            }
            eval(output)
            return output.asType(.float32)
        }
        let velocities = (adapted: try velocity(at: record.strengths), base: try velocity(at: record.strengths.map { _ in 0 }))
        try net.verifyStream()
        return velocities
    }

    /// Holds FLUX.1 adapter velocities to the record's bars.
    private func assertFluxAdapters(_ label: String, _ velocities: (adapted: MLXArray, base: MLXArray),
                                    record: FluxAdapterRecord) throws {
        func values(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        let reference = try XCTUnwrap(record.arrays["output"])
        let referenceBase = try XCTUnwrap(record.arrays["base_output"])
        let (adapted, base) = velocities
        let similarity = cosine(values(adapted), values(reference))
        let baseSimilarity = cosine(values(base), values(referenceBase))
        let change = cosine(values(adapted - base), values(reference - referenceBase))
        let control = cosine(values(base), values(reference))
        print("VALIDATION PARITY \(label): strengths \(record.strengths), velocity cosine \(similarity); base transformer "
              + "\(baseSimilarity); the adapters' change to the velocity, cosine \(change); control at strength 0 \(control)")
        XCTAssertLessThan(control, similarity, "the record tells the adapted transformer from the base")
        XCTAssertGreaterThan(similarity, 0.99999)
        // The change is a tenth of the velocity's norm (the control's distance), and each side's bfloat16 velocity
        // carries its own error (the base comparison's distance), so the change compares to about 1 − 1e-3.
        XCTAssertGreaterThan(change, 0.999)
    }

    // MARK: Held diffusion transformer adapters

    /// Holds a record's adapters to it: `forward` runs the transformer with the adapters at the run strengths it is
    /// given, in the reference's layout. The adapted output compares to `output`, the adapters' own change to the
    /// reference's (`output − base_output`), and the output with every adapter at 0 to `base_output`.
    private func assertHeldAdapters(_ label: String, arrays: [String: MLXArray], output outputBar: Double,
                                    change changeBar: Double, base baseBar: Double,
                                    forward: () throws -> MLXArray) throws {
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        func run(at values: [Float]) throws -> MLXArray {
            let result = try NFKMLXAdapterRun.$strengths.withValue(values) { try forward() }
            eval(result)
            return result.asType(.float32)
        }
        func values(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        let reference = try XCTUnwrap(arrays["output"])
        let referenceBase = try XCTUnwrap(arrays["base_output"])
        let adapted = try run(at: strengths)
        let base = try run(at: strengths.map { _ in 0 })
        XCTAssertEqual(adapted.size, reference.size, label)
        let similarity = cosine(values(adapted), values(reference))
        let baseSimilarity = cosine(values(base), values(referenceBase))
        let change = cosine(values(adapted - base), values(reference - referenceBase))
        let control = cosine(values(base), values(reference))
        print("VALIDATION PARITY \(label): strengths \(strengths), output cosine \(similarity); base transformer "
              + "\(baseSimilarity); the adapters' change, cosine \(change); control at strength 0 \(control)")
        XCTAssertLessThan(control, similarity, "\(label): the record tells the adapted transformer from the base")
        XCTAssertGreaterThan(similarity, outputBar, "\(label): the adapted output")
        XCTAssertGreaterThan(change, changeBar, "\(label): the adapters' change")
        XCTAssertGreaterThan(baseSimilarity, baseBar, "\(label): the base transformer")
    }

    /// The two adapters `run_reference.py` made beside a record, in `<record stem>.adapters/`: the first a PEFT
    /// `save_pretrained` directory, the second diffusers' `transformer.` layout, each with the record's strength.
    private func madeAdapters(beside path: String, strengths: [Float],
                              first: String = "adapter_model.safetensors") -> [(url: URL, strength: Float)] {
        let folder = URL(fileURLWithPath: path).deletingPathExtension().appendingPathExtension("adapters")
        let files = [folder.appendingPathComponent("adapter0").appendingPathComponent(first),
                     folder.appendingPathComponent("adapter1").appendingPathComponent("pytorch_lora_weights.safetensors")]
        return zip(files, strengths).map { (url: $0, strength: $1) }
    }

    /// Holds a bfloat16 run with held adapters to a record that carries the reference at bfloat16 (`output`,
    /// `base_output`) and at float32 (`output_f32`, `base_output_f32`). `forward` runs the port with the adapters at
    /// the run strengths it is given, in the reference's layout. For the adapted output, the base, and the
    /// adapters' change, the port's 1 − cosine against the float32 reference stays inside the reference's own
    /// bfloat16 1 − cosine against it. The bfloat16-to-bfloat16 cosines are printed for information. Returns the
    /// output at the record's strengths and with every adapter at 0.
    @discardableResult
    private func assertInsideBFloat16Floor(_ label: String, arrays: [String: MLXArray],
                                           forward: () throws -> MLXArray) throws -> (adapted: MLXArray, base: MLXArray) {
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        func run(at values: [Float]) throws -> MLXArray {
            let result = try NFKMLXAdapterRun.$strengths.withValue(values) { try forward() }
            eval(result)
            return result.asType(.float32)
        }
        func values(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        let adapted = try run(at: strengths)
        let base = try run(at: strengths.map { _ in 0 })
        let reference16 = try XCTUnwrap(arrays["output"]), referenceBase16 = try XCTUnwrap(arrays["base_output"])
        let reference32 = try XCTUnwrap(arrays["output_f32"]), referenceBase32 = try XCTUnwrap(arrays["base_output_f32"])
        XCTAssertEqual(adapted.size, reference32.size, label)
        let comparisons: [(name: String, ours: MLXArray, reference16: MLXArray, reference32: MLXArray)] = [
            ("output", adapted, reference16, reference32),
            ("base", base, referenceBase16, referenceBase32),
            ("change", adapted - base, reference16 - referenceBase16, reference32 - referenceBase32),
        ]
        for comparison in comparisons {
            let gap = 1 - cosine(values(comparison.ours), values(comparison.reference32))
            let floor = 1 - cosine(values(comparison.reference16), values(comparison.reference32))
            let direct = cosine(values(comparison.ours), values(comparison.reference16))
            print("VALIDATION PARITY \(label) \(comparison.name): against the float32 reference 1 − cosine \(gap), "
                  + "the reference's bfloat16 floor \(floor), gap/floor \(gap / floor); bfloat16 against bfloat16 "
                  + "cosine \(direct)")
            XCTAssertLessThan(gap / floor, 1, "\(label) \(comparison.name): inside the reference's bfloat16 floor")
        }
        print("VALIDATION PARITY \(label): strengths \(strengths), control at strength 0 "
              + "\(cosine(values(base), values(reference32)))")
        return (adapted, base)
    }

    // Two released FLUX.2 [klein] 4B adapters held beside the released transformer at their own strengths, one in
    // diffusers' layout with its lora_adapter_metadata and one in kohya's over the original model's fused layers,
    // against diffusers' FLUX.2 loader with both active through set_adapters, at float32 on flux2_real_f32's
    // inputs. The pixel-art adapter's ComfyUI copy, its diffusers names without the prefix, reads to the same
    // layers and halves at its own scaling. Bars: the output and the base at flux2_real_f32's 0.99999999990117 floored to nine nines; the
    // change at the float32 default.
    func testFlux2HeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX2_ADAPTERS"], let release = config["IK_VAL_FLUX2_KLEIN_4B"],
              let pixelArt = config["IK_VAL_LORA_FLUX2_KLEIN4B_PIXEL_ART"],
              let mikkoani = config["IK_VAL_LORA_FLUX2_KLEIN4B_MIKKOANI"],
              let comfyUI = config["IK_VAL_LORA_FLUX2_KLEIN4B_PIXEL_ART_COMFYUI"] else {
            throw XCTSkip("set IK_PARITY_FLUX2_ADAPTERS (run_reference.py flux2_adapters), IK_VAL_FLUX2_KLEIN_4B, "
                          + "IK_VAL_LORA_FLUX2_KLEIN4B_PIXEL_ART, IK_VAL_LORA_FLUX2_KLEIN4B_MIKKOANI, and "
                          + "IK_VAL_LORA_FLUX2_KLEIN4B_PIXEL_ART_COMFYUI")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let adapters = [URL(fileURLWithPath: pixelArt), URL(fileURLWithPath: mikkoani)]
        XCTAssertEqual(strengths.count, adapters.count, "the record holds one strength per adapter")
        let directory = URL(fileURLWithPath: release)
        let net = NFKMLXFlux2TransformerNet(try NFKMLXFlux2TransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXFlux2TransformerNet.loadWeights(into: net, from: directory, precision: .float32)

        let layers = Dictionary(net.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        let layout = NFKMLXDiTAdapters.flux2Layout(doubleBlocks: net.transformerBlocks.count,
                                                   singleBlocks: net.singleTransformerBlocks.count)
        let prefixed = try NFKMLXDiTAdapters.read(adapters[0], adapter: 0, strength: strengths[0], layers: layers,
                                                  layout: layout).sorted { $0.0 < $1.0 }
        let bare = try NFKMLXDiTAdapters.read(URL(fileURLWithPath: comfyUI), adapter: 0, strength: strengths[0],
                                              layers: layers, layout: layout).sorted { $0.0 < $1.0 }
        XCTAssertEqual(prefixed.map(\.0), bare.map(\.0), "the ComfyUI copy adapts the same layers")
        // The diffusers file's metadata states r 64, lora_alpha 128, and rsLoRA, so 128/√64 = 16. The ComfyUI copy
        // carries neither alpha nor metadata and is held at 1, as ComfyUI reads it.
        for ((layer, a), (_, b)) in zip(prefixed, bare) {
            XCTAssertTrue(arrayEqual(a.down, b.down).item(Bool.self) && arrayEqual(a.up, b.up).item(Bool.self), layer)
            XCTAssertEqual(a.scale, 16, "\(layer): the diffusers file's scaling")
            XCTAssertEqual(b.scale, 1, "\(layer): the ComfyUI copy's scaling")
        }

        try NFKMLXDiTAdapters.hold(zip(adapters, strengths).map { (url: $0, strength: $1) }, in: net)
        try assertHeldAdapters("flux2-adapters", arrays: arrays, output: 0.999999999, change: 0.9999,
                               base: 0.999999999) {
            net(try XCTUnwrap(arrays["hidden"]), encoderHidden: try XCTUnwrap(arrays["encoder"]),
                timestep: try XCTUnwrap(arrays["timestep"]), guidance: arrays["guidance"],
                imageIds: try XCTUnwrap(arrays["img_ids"]), textIds: try XCTUnwrap(arrays["txt_ids"]))
        }
    }

    // Two released Z-Image-Turbo adapters in the original model's diffusion_model. layout held beside the released
    // transformer at their own strengths, against diffusers' Z-Image loader with both active through
    // set_adapters, on z_image_release_probe's inputs. The port runs at bfloat16, as the generator loads the
    // release. The reference records the same run at bfloat16 and at float32, and the port's distance from the
    // float32 run, as 1 − cosine, stays inside the reference's own bfloat16 distance from it: for the adapted
    // output, for the base, and for the adapters' change.
    func testZImageHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        let (arrays, net) = try zImageAdapterTransformer(streamed: [])
        try assertInsideBFloat16Floor("zimage-adapters", arrays: arrays) { try zImageVelocity(net, arrays: arrays) }
    }

    // testZImageHeldAdaptersMatchTheReference with five of the thirty main layers streamed, the adapters'
    // detours held beside them: the held transformer's outputs, element for element, at the record's strengths
    // and at 0, inside the same bfloat16 floor.
    func testStreamedZImageHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        let held: (adapted: MLXArray, base: MLXArray) = try {
            let (arrays, net) = try zImageAdapterTransformer(streamed: [])
            let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
            func run(_ values: [Float]) throws -> MLXArray {
                let output = try NFKMLXAdapterRun.$strengths.withValue(values) { try zImageVelocity(net, arrays: arrays) }
                eval(output)
                return output.asType(.float32)
            }
            return (try run(strengths), try run(strengths.map { _ in 0 }))
        }()
        NFKMLXGPU.clearCache()
        let (arrays, net) = try zImageAdapterTransformer(streamed: [1, 8, 15, 22, 29])
        let streamed = try assertInsideBFloat16Floor("zimage-adapters-streamed", arrays: arrays) {
            try zImageVelocity(net, arrays: arrays)
        }
        try net.verifyStream()
        XCTAssertEqual(abs(streamed.adapted - held.adapted).max().item(Float.self), 0,
                       "the streamed output at the record's strengths is the held one")
        XCTAssertEqual(abs(streamed.base - held.base).max().item(Float.self), 0,
                       "the streamed output with every adapter at 0 is the held one")
    }

    /// The Z-Image adapter record and the released Turbo transformer at bfloat16 with the record's adapters held,
    /// `streamed` main layers left in the release.
    private func zImageAdapterTransformer(streamed: Set<Int>) throws -> ([String: MLXArray], NFKMLXZImageTransformerNet) {
        guard let path = config["IK_PARITY_ZIMAGE_ADAPTERS"], let release = config["IK_VAL_Z_IMAGE_TURBO"],
              let pixelArt = config["IK_VAL_LORA_ZIMAGE_TURBO_PIXEL_ART"],
              let realism = config["IK_VAL_LORA_ZIMAGE_TURBO_REALISM"] else {
            throw XCTSkip("set IK_PARITY_ZIMAGE_ADAPTERS (run_reference.py zimage_adapters), IK_VAL_Z_IMAGE_TURBO, "
                          + "IK_VAL_LORA_ZIMAGE_TURBO_PIXEL_ART, and IK_VAL_LORA_ZIMAGE_TURBO_REALISM")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let adapters = [URL(fileURLWithPath: pixelArt), URL(fileURLWithPath: realism)]
        XCTAssertEqual(strengths.count, adapters.count, "the record holds one strength per adapter")
        let directory = URL(fileURLWithPath: release).appendingPathComponent("transformer")
        let net = NFKMLXZImageTransformerNet(try NFKMLXZImageRelease.transformerConfiguration(
            fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXZImageRelease.loadTransformer(into: net, fromDirectory: directory, dtype: .bfloat16, streamed: streamed)
        try NFKMLXDiTAdapters.hold(zip(adapters, strengths).map { (url: $0, strength: $1) }, in: net)
        return (arrays, net)
    }

    private func zImageVelocity(_ net: NFKMLXZImageTransformerNet, arrays: [String: MLXArray]) throws -> MLXArray {
        net(try XCTUnwrap(arrays["latent"]).asType(.bfloat16),
            capFeats: try XCTUnwrap(arrays["cap_feats"]).asType(.bfloat16), t: try XCTUnwrap(arrays["timestep"]))
    }

    // Two adapters run_reference.py made over the released SD3.5 Medium transformer, a PEFT save_pretrained
    // directory and a diffusers file with rsLoRA scaling, held at 0.8 and 0.5 against diffusers with both active
    // through set_adapters, at float32 on sd35_release's inputs. Bars: the output and the base at sd35_release's
    // 0.99999999999971 floored to ten nines; the change at the float32 default.
    func testSD35HeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SD35_ADAPTERS"], let release = config["IK_VAL_SD35_MEDIUM"] else {
            throw XCTSkip("set IK_PARITY_SD35_ADAPTERS (run_reference.py sd35_adapters) and IK_VAL_SD35_MEDIUM")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release).appendingPathComponent("transformer")
        let net = NFKMLXSD3TransformerNet(try NFKMLXSD3TransformerNet.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXSD3TransformerNet.loadWeights(into: net, from: directory, precision: .float32)
        try NFKMLXDiTAdapters.hold(madeAdapters(beside: path, strengths: try XCTUnwrap(arrays["strengths"])
                                                    .asArray(Float.self)), in: net)
        try assertHeldAdapters("sd35-adapters", arrays: arrays, output: 0.9999999999, change: 0.9999,
                               base: 0.9999999999) {
            net(try XCTUnwrap(arrays["latent"]), encoderHidden: try XCTUnwrap(arrays["encoder"]),
                pooled: try XCTUnwrap(arrays["pooled"]), timestep: try XCTUnwrap(arrays["timestep"]))
        }
    }

    // Two adapters run_reference.py made over the released LTX-Video 0.9.0 transformer, held at 0.8 and 0.5
    // against diffusers with both active through set_adapters, at float32 on ltx_transformer's inputs. Bars: the
    // output and the base at ltx_transformer's 0.99999999999 floored to ten nines; the change at the float32
    // default.
    func testLTXVideoHeldAdaptersMatchTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("ltx-video-0.9.0")
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_LTXV_ADAPTERS"], let release = config["IK_VAL_LTX_TF"] else {
            throw XCTSkip("set IK_PARITY_LTXV_ADAPTERS (run_reference.py ltxv_adapters) and IK_VAL_LTX_TF")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release)
        let net = NFKMLXLTXTransformer.makeNet(try NFKMLXLTXTransformer.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXLTXTransformer.loadWeights(into: net, from: directory)
        try NFKMLXDiTAdapters.hold(madeAdapters(beside: path, strengths: try XCTUnwrap(arrays["strengths"])
                                                    .asArray(Float.self)), in: net)
        try assertHeldAdapters("ltxv-adapters", arrays: arrays, output: 0.9999999999, change: 0.9999,
                               base: 0.9999999999) {
            net(try XCTUnwrap(arrays["latent"]).reshaped([1, 8, 128]),
                text: try XCTUnwrap(arrays["text"]).reshaped([1, 4, 4096]), timestep: try XCTUnwrap(arrays["timestep"]),
                grid: (2, 2, 2), ropeScale: (1, 1, 1))
        }
    }

    // Two adapters run_reference.py made over the released Stable Audio Open transformer, both in diffusers'
    // transformer. layout, held at 0.8 and 0.5 against PEFT with both active, at float32 on
    // stable_audio_components' middle noise level. The second adapts the conditioning projections, which the
    // port holds under layers. Bars: the output and the base at stable_audio_components' 0.9999999999899 floored
    // to ten nines; the change at the float32 default.
    func testStableAudioHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_STABLE_AUDIO_ADAPTERS"], let release = config["IK_VAL_STABLE_AUDIO_OPEN"] else {
            throw XCTSkip("set IK_PARITY_STABLE_AUDIO_ADAPTERS (run_reference.py stable_audio_adapters) and "
                          + "IK_VAL_STABLE_AUDIO_OPEN")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release).appendingPathComponent("transformer")
        let net = NFKMLXStableAudioDiTNet(try NFKMLXStableAudioDiTConfiguration.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json")))
        try NFKMLXStableAudio.loadTransformerWeights(into: net, fromDirectory: directory)
        try NFKMLXDiTAdapters.hold(madeAdapters(beside: path, strengths: try XCTUnwrap(arrays["strengths"])
                                                    .asArray(Float.self), first: "pytorch_lora_weights.safetensors"),
                                   in: net)
        try assertHeldAdapters("stable-audio-adapters", arrays: arrays, output: 0.9999999999, change: 0.9999,
                               base: 0.9999999999) {
            net(try XCTUnwrap(arrays["input"]).transposed(1, 0).expandedDimensions(axis: 0),
                timestep: try XCTUnwrap(arrays["timestep"]),
                context: try XCTUnwrap(arrays["context"]).expandedDimensions(axis: 0),
                global: try XCTUnwrap(arrays["global"]).expandedDimensions(axis: 0))[0].transposed(1, 0)
        }
    }

    // Two adapters run_reference.py made over run_sana's tiny random SANA DiT, the second reaching each
    // feed-forward's one-by-one convolutions, held at 0.8 and 0.5 against diffusers with both active through
    // set_adapters, at float32. Bars: the output and the base at run_sana's 0.9999999999999959 floored to twelve
    // nines; the change at the float32 default.
    func testSANAHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SANA_ADAPTERS"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SANA_ADAPTERS (run_reference.py sana_adapters)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let net = NFKMLXSANATransformerNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            return (String(key.dropFirst(3)), value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)
        try NFKMLXDiTAdapters.hold(madeAdapters(beside: path, strengths: try XCTUnwrap(arrays["strengths"])
                                                    .asArray(Float.self)), in: net)
        try assertHeldAdapters("sana-adapters", arrays: arrays, output: 0.999999999999, change: 0.9999,
                               base: 0.999999999999) {
            net(try XCTUnwrap(arrays["latent"]), capFeats: try XCTUnwrap(arrays["cap_feats"]),
                t: try XCTUnwrap(arrays["timestep"]))
        }
    }

    // FLUX.1's text front end (NFKMLXFluxTextEncoder) on the RELEASED CLIP-L and T5-XXL weights, against
    // transformers' CLIPTextModel and T5EncoderModel. The two encoders are ~10 GB in bfloat16, which fits
    // where the 24 GB transformer does not, so this measures the whole prompt→conditioning path — the CLIP
    // byte-level BPE and the T5 SentencePiece tokenization included — that NFKMLXFlux.encode reproduces.
    func testFluxTextEncodingMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX_TEXT"], let release = config["IK_VAL_FLUX_SCHNELL_FULL"] else {
            throw XCTSkip("set IK_PARITY_FLUX_TEXT (run_reference.py flux_text) and IK_VAL_FLUX_SCHNELL_FULL")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let encoder = try NFKMLXFluxTextEncoder.textEncoder(directoryURL: URL(fileURLWithPath: release))
        let (embeds, pooled) = encoder.encode(prompt: "a photograph of an astronaut riding a horse on the moon")
        eval(embeds, pooled)

        let pooledCosine = cosine(pooled.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                                  try XCTUnwrap(arrays["pooled"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        let embedsCosine = cosine(embeds.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                                  try XCTUnwrap(arrays["embeds"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux-text: CLIP pooled \(pooledCosine), T5 embeds \(embedsCosine)")
        XCTAssertGreaterThan(pooledCosine, 0.99, "the CLIP-L pooled projection matches the reference")
        XCTAssertGreaterThan(embedsCosine, 0.99, "the T5-XXL sequence matches the reference")
    }

    // MARK: SD3 ControlNet

    // The SD3 (dual-stream) ControlNet end to end, against diffusers' SD3ControlNetModel and the base
    // SD3Transformer2DModel with the ControlNet residuals injected. The ControlNet's per-block residuals
    // are compared directly, then the base transformer is run with those residuals to cover the
    // interval_control striding (a four-block base, two residuals). The convolutions load transposed.
    func testSD3ControlNetMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SD3_CONTROLNET"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SD3_CONTROLNET (run_reference.py sd3_controlnet)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])
        let controlCond = try XCTUnwrap(arrays["control_cond"])
        let encoder = try XCTUnwrap(arrays["encoder"])
        let pooled = try XCTUnwrap(arrays["pooled"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let control = NFKMLXSD3ControlNetNet(.tiny)
        let controlWeights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(controlWeights, to: control)

        let residuals = control(latent, controlnetCond: controlCond, encoder: encoder, pooled: pooled,
                                timestep: timestep, conditioningScale: 0.7)
        for (index, residual) in residuals.enumerated() {
            let reference = try XCTUnwrap(arrays["residual_\(index)"])
            eval(residual)
            let similarity = cosine(residual.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM sd3_controlnet residual \(index): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "ControlNet residual \(index) matches the reference")
        }

        let base = NFKMLXSD3TransformerNet(NFKMLXSD3Configuration(
            sampleSize: 16, inChannels: 4, outChannels: 4, numLayers: 4, attentionHeadDim: 8,
            numAttentionHeads: 2, jointAttentionDim: 24, captionProjectionDim: 16, pooledProjectionDim: 20,
            posEmbedMaxSize: 8, dualAttentionLayers: [], qkNorm: true))
        let baseWeights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("t::") else { return nil }
            let name = String(key.dropFirst(3))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(baseWeights, to: base)

        let output = base(latent, encoderHidden: encoder, pooled: pooled, timestep: timestep,
                          blockControlnetHiddenStates: residuals); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY sd3_controlnet: injected velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the ControlNet-steered velocity matches the reference")
    }

    // The Stability SD3.5-large 8B (single-stream) ControlNet residuals, against diffusers'
    // SD3ControlNetModel with no position embedding and no context embedder. The residuals are compared
    // directly (their injection into the base is the same rule the dual-stream test covers).
    func testSD3ControlNetSingleMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SD3_CONTROLNET_SINGLE"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SD3_CONTROLNET_SINGLE (run_reference.py sd3_controlnet_single)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let hidden = try XCTUnwrap(arrays["hidden"])
        let controlCond = try XCTUnwrap(arrays["control_cond"])
        let pooled = try XCTUnwrap(arrays["pooled"])
        let timestep = try XCTUnwrap(arrays["timestep"])

        let control = NFKMLXSD3ControlNetNet(.tinySingle)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: control)

        let residuals = control(hidden, controlnetCond: controlCond, encoder: nil, pooled: pooled,
                                timestep: timestep, conditioningScale: 0.8)
        for (index, residual) in residuals.enumerated() {
            let reference = try XCTUnwrap(arrays["residual_\(index)"])
            eval(residual)
            let similarity = cosine(residual.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY sd3_controlnet_single residual \(index): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "single-stream ControlNet residual \(index) matches")
        }
    }

    // MARK: FLUX ControlNet

    // The FLUX ControlNet end to end, against diffusers' FluxControlNetModel and the base
    // FluxTransformer2DModel with the double- and single-block residuals injected. The residual lists are
    // compared directly, then the base is run with them to cover the ceil-interval striding (a
    // three-block base, two residuals of each kind).
    func testFluxControlNetMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX_CONTROLNET"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX_CONTROLNET (run_reference.py flux_controlnet)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let hidden = try XCTUnwrap(arrays["hidden"])
        let controlCond = try XCTUnwrap(arrays["control_cond"])
        let encoder = try XCTUnwrap(arrays["encoder"])
        let pooled = try XCTUnwrap(arrays["pooled"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let guidance = try XCTUnwrap(arrays["guidance"])
        let imageIds = try XCTUnwrap(arrays["img_ids"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let control = NFKMLXFluxControlNetNet(.tiny)
        let controlWeights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(controlWeights, to: control)

        let (double, single) = control(hidden, controlnetCond: controlCond, encoder: encoder,
                                       pooled: pooled, timestep: timestep, guidance: guidance,
                                       imageIds: imageIds, conditioningScale: 0.6)
        for (index, residual) in double.enumerated() {
            let reference = try XCTUnwrap(arrays["double_\(index)"])
            eval(residual)
            let similarity = cosine(residual.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM flux_controlnet double \(index): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "double-block ControlNet residual \(index) matches")
        }
        for (index, residual) in single.enumerated() {
            let reference = try XCTUnwrap(arrays["single_\(index)"])
            eval(residual)
            let similarity = cosine(residual.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM flux_controlnet single \(index): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "single-block ControlNet residual \(index) matches")
        }

        let base = NFKMLXFluxTransformerNet(NFKMLXFluxConfiguration(
            inChannels: 8, outChannels: 8, numLayers: 3, numSingleLayers: 3, attentionHeadDim: 6,
            numAttentionHeads: 2, jointAttentionDim: 24, pooledProjectionDim: 10, guidanceEmbeds: true,
            axesDimsRope: [2, 2, 2]))
        let baseWeights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("t::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(baseWeights, to: base)

        let output = base(hidden, encoderHidden: encoder, pooled: pooled, timestep: timestep,
                          guidance: guidance, imageIds: imageIds, controlnetBlockSamples: double,
                          controlnetSingleBlockSamples: single); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux_controlnet: injected velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the ControlNet-steered velocity matches the reference")
    }

    // A FLUX ControlNet with an `input_hint_block` end to end: the full-resolution control image runs
    // through the conditioning pyramid (three stride-2 downsamples) before the linear embed, then the
    // residuals inject into the base transformer. The 4-D pyramid convolutions load transposed to NHWC.
    func testFluxControlNetHintMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX_CONTROLNET_HINT"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX_CONTROLNET_HINT (run_reference.py flux_controlnet_hint)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let hidden = try XCTUnwrap(arrays["hidden"])
        let controlImage = try XCTUnwrap(arrays["control_image"])
        let encoder = try XCTUnwrap(arrays["encoder"])
        let pooled = try XCTUnwrap(arrays["pooled"])
        let timestep = try XCTUnwrap(arrays["timestep"])
        let guidance = try XCTUnwrap(arrays["guidance"])
        let imageIds = try XCTUnwrap(arrays["img_ids"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let control = NFKMLXFluxControlNetNet(.tinyHint)
        let controlWeights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(controlWeights, to: control)

        let (double, single) = control(hidden, controlnetCond: controlImage, encoder: encoder,
                                       pooled: pooled, timestep: timestep, guidance: guidance,
                                       imageIds: imageIds, conditioningScale: 0.6)
        for (index, residual) in (double + single).enumerated() {
            let key = index < double.count ? "double_\(index)" : "single_\(index - double.count)"
            let reference = try XCTUnwrap(arrays[key])
            eval(residual)
            let similarity = cosine(residual.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM flux_controlnet_hint \(key): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "hint ControlNet residual \(key) matches")
        }

        let base = NFKMLXFluxTransformerNet(NFKMLXFluxConfiguration(
            inChannels: 8, outChannels: 8, numLayers: 3, numSingleLayers: 3, attentionHeadDim: 6,
            numAttentionHeads: 2, jointAttentionDim: 24, pooledProjectionDim: 10, guidanceEmbeds: true,
            axesDimsRope: [2, 2, 2]))
        let baseWeights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("t::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(baseWeights, to: base)

        let output = base(hidden, encoderHidden: encoder, pooled: pooled, timestep: timestep,
                          guidance: guidance, imageIds: imageIds, controlnetBlockSamples: double,
                          controlnetSingleBlockSamples: single); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux_controlnet_hint: injected velocity cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the hint-ControlNet-steered velocity matches the reference")
    }

    // MARK: Flux autoencoder (Z-Image's VAE)

    // The Flux autoencoder Z-Image encodes into, at a tiny random configuration, against diffusers'
    // AutoencoderKL. It is the same class Stable Diffusion uses; the only new path is dropping the quant
    // convolutions (use_quant_conv=False), so the encoder's conv_out is the moments directly. Both the
    // encoded mean and the decode are compared.
    func testFluxAutoencoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FLUX_VAE"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX_VAE (run_reference.py flux_vae)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let sample = try XCTUnwrap(arrays["sample"]).reshaped([1, 16, 16, 3])
        let referenceMean = try XCTUnwrap(arrays["mean"])
        let referenceDecoded = try XCTUnwrap(arrays["output"])

        var configuration = NFKMLXSDVAEConfiguration()
        configuration.latentChannels = 4
        configuration.blockChannels = [8, 16]
        configuration.layersPerBlock = 1
        configuration.normalizationGroups = 4
        configuration.useQuantConv = false
        let net = NFKMLXSDAutoencoder(configuration: configuration)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = NFKMLXStableDiffusionModels.remapVAEKey(String(key.dropFirst(3)))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let mean = net.encode(sample).mean; eval(mean)
        let meanSimilarity = cosine(mean.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    referenceMean.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux-vae: latent cosine \(meanSimilarity)")
        XCTAssertGreaterThan(meanSimilarity, 0.9999, "the encoded mean matches the reference")

        let decoded = net.decode(mean); eval(decoded)
        let decodeSimilarity = cosine(decoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceDecoded.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY flux-vae: decode cosine \(decodeSimilarity)")
        XCTAssertGreaterThan(decodeSimilarity, 0.9999, "the decode matches the reference")
    }

    // MARK: DC-AE (SANA's autoencoder)

    // The Deep-Compression Autoencoder at a tiny random configuration, against diffusers' AutoencoderDC.
    // Deterministic encode/decode. The tiny config exercises a ResBlock stage, an EfficientViTBlock stage
    // (multiscale ReLU linear attention + GLUMBConv), and the Conv-downsample / interpolate-upsample with
    // their channel-average / channel-repeat shortcuts. The reference's `<blocks>.<i>.<j>` Sequential
    // indices map onto the module's `<i>.block.<j>`; the convolution weights load transposed to NHWC.
    func testDCAutoencoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DC_AE"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DC_AE (run_reference.py dc_ae)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let sample = try XCTUnwrap(arrays["sample"]).reshaped([1, 8, 8, 3])
        let referenceLatent = try XCTUnwrap(arrays["latent"])
        let referenceDecoded = try XCTUnwrap(arrays["output"])

        let net = NFKMLXDCAutoencoderNet(.tiny)
        let stageIndex = try! NSRegularExpression(pattern: "(down_blocks|up_blocks)\\.([0-9]+)\\.([0-9]+)\\.")
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            var name = String(key.dropFirst(3))
            name = stageIndex.stringByReplacingMatches(in: name, range: NSRange(name.startIndex..., in: name),
                                                       withTemplate: "$1.$2.block.$3.")
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let latent = net.encode(sample); eval(latent)
        let latentSimilarity = cosine(latent.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceLatent.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY dc-ae: latent cosine \(latentSimilarity)")
        XCTAssertGreaterThan(latentSimilarity, 0.9999, "the encoded latent matches the reference")

        let decoded = net.decode(latent); eval(decoded)
        let decodeSimilarity = cosine(decoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceDecoded.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY dc-ae: decode cosine \(decodeSimilarity)")
        XCTAssertGreaterThan(decodeSimilarity, 0.9999, "the decode matches the reference")
    }

    // MARK: IP-Adapter (image conditioning)

    // IP-Adapter's two pieces at a tiny random configuration, against diffusers: the ImageProjection and
    // the decoupled cross-attention (text attention + scale·image attention, shared query). The
    // processor's `to_k_ip`/`to_v_ip` load under the attention module (the reference stores them under a
    // `processor.` prefix, stripped here).
    func testIPAdapterMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_IP_ADAPTER"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_IP_ADAPTER (run_reference.py ip_adapter)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let imageEmbeds = try XCTUnwrap(arrays["image_embeds"]).reshaped([1, -1])
        let referenceTokens = try XCTUnwrap(arrays["ip_tokens"])
        let hidden = try XCTUnwrap(arrays["hidden"]).reshaped([1, 8, 12])
        let text = try XCTUnwrap(arrays["text"]).reshaped([1, 5, 12])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        // Image projection.
        let proj = NFKMLXIPAdapterImageProjection(imageEmbedDim: 16, crossAttentionDim: 12, numTokens: 4)
        try NFKMLXWeights.apply(arrays.compactMap { key, value in
            key.hasPrefix("wp::") ? (String(key.dropFirst(4)), value) : nil }, to: proj)
        let ipTokens = proj(imageEmbeds); eval(ipTokens)
        let tokenSimilarity = cosine(ipTokens.reshaped([-1]).asArray(Float.self).map(Double.init),
                                     referenceTokens.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY ip-adapter: projection cosine \(tokenSimilarity)")
        XCTAssertGreaterThan(tokenSimilarity, 0.9999, "the image projection matches the reference")

        // Decoupled cross-attention.
        let attn = NFKMLXIPAdapterAttention(queryDim: 12, crossAttentionDim: 12, heads: 2, headDim: 6)
        try NFKMLXWeights.apply(arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("wa::") else { return nil }
            return (String(key.dropFirst(4)).replacingOccurrences(of: "processor.", with: ""), value)
        }, to: attn)
        let output = attn(hidden, text: text, ipTokens: ipTokens, scale: 0.7); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY ip-adapter: decoupled-attention cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the decoupled cross-attention matches the reference")
    }

    // IP-Adapter WIRED INTO the real Stable Diffusion 1.5 UNet, on the released adapter, against
    // diffusers' own UNet with the adapter loaded. This covers what the isolated mechanism cannot: the
    // ipTokens/scale threaded through every cross-attention, the adapter loader's per-layer key/value
    // ordering (down blocks, then mid, then up), and the image projection — end to end on real weights.
    func testIPAdapterUNetMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_IP_ADAPTER_UNET"], let sd15 = config["IK_SD15_DIR"],
              let adapter = config["IK_VAL_IPADAPTER"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_IP_ADAPTER_UNET, IK_SD15_DIR, IK_VAL_IPADAPTER (run_reference.py ip_adapter_unet)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])              // [height, width, 4]
        let context = try XCTUnwrap(arrays["context"])            // [77, 768]
        let timestep = try XCTUnwrap(arrays["timestep"])
        let imageEmbeds = try XCTUnwrap(arrays["image_embeds"])   // [1024]
        let reference = try XCTUnwrap(arrays["output"])           // [height, width, 4]

        var configuration = NFKMLXSDTextToImageConfiguration.stableDiffusion15.unet
        configuration.inputChannels = 4
        let net = NFKMLXSDUNet(configuration: configuration)
        let unetURL = URL(fileURLWithPath: sd15)
            .appendingPathComponent("unet/diffusion_pytorch_model.safetensors")
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: net, from: unetURL)
        let adapterModel = try NFKMLXIPAdapter.load(from: URL(fileURLWithPath: adapter), into: net)
        net.train(false)

        let conditioning = adapterModel.conditioning(imageEmbedding: imageEmbeds.reshaped([1, 1024]),
                                                     scale: 0.7)
        let out = net(latent.reshaped([1] + latent.shape), timestep: timestep,
                      context: context.reshaped([1] + context.shape),
                      imageConditioning: conditioning)
        eval(out)
        XCTAssertEqual(Array(out.shape.dropFirst()), reference.shape, "the reference's output shape")
        let similarity = cosine(out.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY ip-adapter-unet: predicted noise cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the IP-Adapter-wired UNet matches the reference")
    }

    // The IP-Adapter threaded through the text-to-image PIPELINE's denoise: the adapter attached to the
    // release UNet, the image embedding projected to tokens, and one denoise step run against the same
    // reference (guidance 1, a single forward). This covers the pipeline wiring — attach, project, and
    // pass the conditioning into `pipeline.unet` — on top of the UNet-level parity above.
    func testIPAdapterPipelineDenoiseMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_IP_ADAPTER_UNET"], let sd15 = config["IK_SD15_DIR"],
              let adapter = config["IK_VAL_IPADAPTER"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_IP_ADAPTER_UNET, IK_SD15_DIR, IK_VAL_IPADAPTER")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])              // [height, width, 4]
        let context = try XCTUnwrap(arrays["context"])            // [77, 768]
        let imageEmbeds = try XCTUnwrap(arrays["image_embeds"])   // [1024]
        let reference = try XCTUnwrap(arrays["output"])           // [height, width, 4]

        let model = try NFKMLXSDTextToImageModel(
            configuration: .stableDiffusion15,
            files: NFKMLXSDReleaseFiles(directoryURL: URL(fileURLWithPath: sd15)))
        try model.attachImageAdapter(url: URL(fileURLWithPath: adapter), scale: 0.7)

        let ipTokens = try XCTUnwrap(model.imageAdapter).imageProjection(imageEmbeds.reshaped([1, 1024]))
        let (height, width) = (latent.shape[0], latent.shape[1])
        let diffusionContext = NFKDiffusionContext(
            conditioning: ["context": context.reshaped([1] + context.shape), "ipTokens": ipTokens],
            width: width, height: height)
        let timestep = NFKDiffusionTimestep(index: 0, train: 951, alphaBar: 0, alphaBarPrev: 0)
        let out = model.denoise(latent, timestep, diffusionContext, 1)
        eval(out)
        let similarity = cosine(out.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY ip-adapter-pipeline: denoise cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the pipeline denoise with the adapter matches the reference")
    }

    // MARK: DC-AE on the RELEASED weights

    // The Deep-Compression Autoencoder on the ACTUAL released SANA VAE weights, against diffusers'
    // AutoencoderDC — a real-weights end-to-end validation (the released config, the real checkpoint, and
    // the loader), not just the tiny-config architecture check. Loads through the model's own loadWeights.
    func testDCAutoencoderMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DC_AE_REAL"], let directory = config["IK_VAL_DCAE"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DC_AE_REAL + IK_VAL_DCAE (run_reference.py dc_ae_real, real weights)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let inputImage = try XCTUnwrap(arrays["input_image"])              // [H, W, 3] in 0...1
        let (h, w) = (inputImage.shape[0], inputImage.shape[1])
        let sample = (inputImage * 2 - 1).reshaped([1, h, w, 3])           // the reference's -1...1 input
        let referenceLatent = try XCTUnwrap(arrays["latent"])
        let referenceDecoded = try XCTUnwrap(arrays["output"])

        let net = NFKMLXDCAutoencoderNet(.sana)
        let weightsURL = URL(fileURLWithPath: directory).appendingPathComponent("diffusion_pytorch_model.safetensors")
        try NFKMLXDCAutoencoderNet.loadWeights(into: net, from: weightsURL)

        let latent = net.encode(sample); eval(latent)
        let latentSimilarity = cosine(latent.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceLatent.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY dc-ae-real: latent cosine \(latentSimilarity)")
        XCTAssertGreaterThan(latentSimilarity, 0.9999, "the released-weights latent matches the reference")

        let decoded = net.decode(latent); eval(decoded)
        let decodeSimilarity = cosine(decoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceDecoded.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY dc-ae-real: decode cosine \(decodeSimilarity)")
        XCTAssertGreaterThan(decodeSimilarity, 0.9999, "the released-weights decode matches the reference")
    }

    // MARK: RT-DETR object detection

    // RT-DETR end to end at a tiny random configuration, against transformers' own
    // RTDetrForObjectDetection: the ResNet-D backbone, the hybrid encoder (AIFI + CSP-RepVGG FPN/PAN),
    // anchor query selection, and the deformable-attention decoder with iterative box refinement. The
    // backbone/encoder/query-selection seams localize a divergence; the final logits and boxes cover the
    // whole stack. Weights load with the `model.` prefix stripped (the net root is HF's RTDetrModel), the
    // 4-D convolution weights transposed to NHWC, and BatchNorm run in eval mode.
    func testRTDetrMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RTDETR"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RTDETR (run_reference.py rtdetr)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)       // [1, H, W, 3] NHWC
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let referenceBoxes = try XCTUnwrap(arrays["pred_boxes"])

        let net = NFKMLXRTDetrNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::model.") else { return nil }
            let name = String(key.dropFirst("w::model.".count))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)
        net.train(false)                                                  // BatchNorm running statistics

        func similarity(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }
        func seam(_ label: String, _ mine: MLXArray, _ key: String) {
            guard let reference = arrays[key] else { return }
            print("SEAM rtdetr \(label): cosine \(similarity(mine, reference))")
        }

        let detection = net(pixels)
        // The whole architecture, seam by seam: the ResNet-D backbone, the hybrid encoder's PAN
        // outputs, and the query-selection scores (enc_class) and boxes (enc_coord) are exact.
        seam("backbone.0", detection.backboneFeatures[0], "bb.0")
        seam("backbone.1", detection.backboneFeatures[1], "bb.1")
        seam("backbone.2", detection.backboneFeatures[2], "bb.2")
        seam("enc_last", detection.encLastPAN, "enc_last")
        for (label, key, mine) in [("enc_class", "enc_class", detection.encClass),
                                   ("enc_coord", "enc_coord", detection.encCoord)] {
            let reference = try XCTUnwrap(arrays[key])
            let value = similarity(mine, reference)
            print("VALIDATION PARITY rtdetr: \(label) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "the query-selection \(label) matches the reference")
        }

        // The deformable-attention decoder in isolation of the top-k selection: run it over the
        // REFERENCE's selected query indices, so the logits and boxes are exact. This is the decisive
        // decoder parity, independent of the float-sensitive selection below.
        let refTopk = try XCTUnwrap(arrays["topk_ind"])
        let (decLogits, decBoxes) = net.decode(indices: refTopk, detection: detection)
        let decLogitSimilarity = similarity(decLogits, referenceLogits)
        let decBoxSimilarity = similarity(decBoxes, referenceBoxes)
        print("VALIDATION PARITY rtdetr (reference selection): logits cosine \(decLogitSimilarity), boxes cosine \(decBoxSimilarity)")
        XCTAssertGreaterThan(decLogitSimilarity, 0.9999, "the decoder logits match the reference over its selection")
        XCTAssertGreaterThan(decBoxSimilarity, 0.9999, "the decoder boxes match the reference over its selection")

        // The end-to-end run uses the port's OWN top-k selection, which differs from the reference's
        // only where two tokens' selection scores tie to within a float ulp — `torch.topk` and MLX's
        // `argSort` break such ties differently, so one or two of the 10 queries can swap. The logits
        // stay near-exact; the boxes carry the swapped queries, so they are asserted at a tolerance
        // that reflects the selection tie rather than a modeling error.
        let logitSimilarity = similarity(detection.logits, referenceLogits)
        let boxSimilarity = similarity(detection.boxes, referenceBoxes)
        print("VALIDATION PARITY rtdetr (own selection): logits cosine \(logitSimilarity), boxes cosine \(boxSimilarity)")
        XCTAssertGreaterThan(logitSimilarity, 0.9999, "the end-to-end detection logits match the reference")
        XCTAssertGreaterThan(boxSimilarity, 0.97, "the end-to-end boxes match up to the top-k selection tie")
    }

    // Real-ESRGAN's later COMPACT releases, which run `SRVGGNetCompact` rather than the RRDBNet the
    // earlier releases use, against the reference architecture on the released weights.
    func testRealESRGANCompactMatchesTheReference() throws {
        try requireMLXRuntime()
        for (name, weightsKey, parityKey, variant) in [
            ("general-x4v3", "IK_VAL_REALESRGAN_GENERAL_V3", "IK_PARITY_REALESRGAN_GENERAL_V3",
             NFKMLXRealESRGANVariant.generalX4V3),
            ("animevideov3", "IK_VAL_REALESRGAN_ANIME_V3", "IK_PARITY_REALESRGAN_ANIME_V3", .animeVideoV3),
        ] {
            guard let parityPath = config[parityKey], let weightsPath = config[weightsKey],
                  FileManager.default.fileExists(atPath: parityPath) else {
                print("SKIP real-esrgan-\(name): no \(parityKey)")
                continue
            }
            let arrays = try loadArrays(url: URL(fileURLWithPath: parityPath))
            // The two releases differ only in their body length, which the record carries and the
            // variant states; the port is wrong about the release if the two disagree.
            let convolutions = Int(try XCTUnwrap(arrays["num_conv"]).item(Int32.self))
            XCTAssertEqual(convolutions, NFKMLXRealESRGAN.bodyConvolutions(for: variant),
                           "\(name): the variant states the release's body length")
            let net = NFKRealESRGANCompactNet(features: 64, convolutions: convolutions, scale: 4)
            try NFKMLXRealESRGAN.loadCompactWeights(into: net, from: URL(fileURLWithPath: weightsPath))

            let input = try XCTUnwrap(arrays["input_image"])
            let upscaled = net(input.reshaped([1, input.dim(0), input.dim(1), 3]))
            eval(upscaled)
            let similarity = cosine(
                upscaled[0].reshaped([-1]).asArray(Float.self).map(Double.init),
                try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY real-esrgan-\(name): cosine \(similarity) (\(convolutions) body convolutions)")
            XCTAssertEqual(upscaled[0].shape, try XCTUnwrap(arrays["output"]).shape)
            XCTAssertGreaterThan(similarity, 0.9999, "\(name) matches the reference compact generator")
        }
    }

    // Zero-DCE++ against the authors' own `enhance_net_nopool` on the released weights: the shared
    // curve map, then the enhanced image.
    func testZeroDCEPlusMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let parityPath = config["IK_PARITY_ZERO_DCE_PLUS"],
              let weightsPath = config["IK_VAL_ZERO_DCE_PLUS"],
              FileManager.default.fileExists(atPath: parityPath) else {
            throw XCTSkip("set IK_PARITY_ZERO_DCE_PLUS + IK_VAL_ZERO_DCE_PLUS (run_reference.py zero_dce_plus)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: parityPath))
        let scale = Int(try XCTUnwrap(arrays["scale_factor"]).item(Int32.self))
        let net = NFKMLXZeroDCEPlus.makeNet(scaleFactor: scale)
        try NFKMLXZeroDCEPlus.loadWeights(into: net, from: URL(fileURLWithPath: weightsPath))

        let input = try XCTUnwrap(arrays["input_image"])
        let batch = input.reshaped([1, input.dim(0), input.dim(1), 3])

        // The curve map at full resolution, which is where a wrong upsample shows first.
        let reduced = NFKMLXResample.resizeBilinear(batch, height: batch.dim(1) / scale,
                                                    width: batch.dim(2) / scale)
        let curve = NFKMLXResample.resizeBilinearAlignCorners(net.curveMap(reduced),
                                                              height: batch.dim(1), width: batch.dim(2))
        eval(curve)
        let curveSimilarity = cosine(
            curve[0].reshaped([-1]).asArray(Float.self).map(Double.init),
            try XCTUnwrap(arrays["curve"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY zero-dce-plus: curve cosine \(curveSimilarity)")
        XCTAssertGreaterThan(curveSimilarity, 0.9999, "the shared curve map matches the reference")

        let enhanced = net(batch)
        eval(enhanced)
        let similarity = cosine(
            enhanced[0].reshaped([-1]).asArray(Float.self).map(Double.init),
            try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY zero-dce-plus: enhanced cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the enhanced image matches the reference")
    }

    // DDColor against the authors' own architecture on the released modelscope weights, seam by seam:
    // the four hooked ConvNeXt features, the three U-Net stage outputs, the pixel embedding, the color
    // attention maps, and the two chroma channels.
    func testDDColorMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DDCOLOR"], let weightsPath = config["IK_VAL_DDCOLOR"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DDCOLOR + IK_VAL_DDCOLOR (run_reference.py ddcolor)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let net = NFKMLXDDColor.makeNet(.large)
        try NFKMLXDDColor.loadWeights(into: net, from: URL(fileURLWithPath: weightsPath))
        net.train(false)

        func similarity(_ mine: MLXArray, _ key: String) throws -> Double {
            eval(mine)
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          try XCTUnwrap(arrays[key]).reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        // The oracle records the gray pixels it prepared, before the model's own normalization.
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)
        let prepared = NFKMLXDDColorNet.normalized(pixels)

        let hooks = net.encoder.arch.hookedFeatures(prepared)
        eval(hooks)
        for index in 0 ..< 4 {
            let value = try similarity(hooks[index], "hook\(index)")
            print("VALIDATION PARITY ddcolor: hook\(index) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "hook\(index) matches the reference encoder feature")
        }

        let out0 = net.decoder.layers[0](hooks[3], skip: hooks[2])
        let out1 = net.decoder.layers[1](out0, skip: hooks[1])
        let out2 = net.decoder.layers[2](out1, skip: hooks[0])
        let embedding = net.decoder.lastShuffle(out2)
        for (name, value) in [("out0", out0), ("out1", out1), ("out2", out2),
                              ("pixels_embed", embedding)] {
            let score = try similarity(value, name)
            print("VALIDATION PARITY ddcolor: \(name) cosine \(score)")
            XCTAssertGreaterThan(score, 0.9999, "\(name) matches the reference decoder stage")
        }

        let maps = net.decoder.colorDecoder(scales: [out0, out1, out2], pixels: embedding)
        let mapScore = try similarity(maps, "color_maps")
        print("VALIDATION PARITY ddcolor: color_maps cosine \(mapScore)")
        XCTAssertGreaterThan(mapScore, 0.9999, "the color attention maps match the reference")

        let chroma = net(pixels)
        let chromaScore = try similarity(chroma, "output")
        print("VALIDATION PARITY ddcolor: chroma cosine \(chromaScore)")
        XCTAssertGreaterThan(chromaScore, 0.9999, "the predicted chroma matches the reference")
    }

    // ViTPose against transformers' own VitPoseForPoseEstimation on a released checkpoint: the
    // backbone's feature map, the heatmaps, and the DARK-refined keypoints the release's own decode
    // produces. One test covers both released decoders; the geometry comes from each release's config.
    func testVitPoseMatchesTheReference() throws {
        try requireMLXRuntime()
        for (name, directoryKey, parityKey) in [
            ("base-simple", "IK_VAL_VITPOSE", "IK_PARITY_VITPOSE"),
            ("base", "IK_VAL_VITPOSE_BASE", "IK_PARITY_VITPOSE_BASE"),
        ] {
            guard let path = config[parityKey], let directory = config[directoryKey],
                  FileManager.default.fileExists(atPath: path) else {
                print("SKIP vitpose-\(name): no \(parityKey)")
                continue
            }
            let arrays = try loadArrays(url: URL(fileURLWithPath: path))
            let directoryURL = URL(fileURLWithPath: directory)
            let configuration = try NFKMLXVitPoseConfiguration.configuration(
                fromHuggingFace: directoryURL.appendingPathComponent("config.json"))
            let net = NFKMLXVitPose.makeNet(configuration)
            try NFKMLXVitPose.loadWeights(into: net, from: directoryURL.appendingPathComponent("model.safetensors"))
            net.train(false)

            // The oracle records the pixels it prepared, so the comparison isolates the network from
            // the resize.
            let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)
            let features = net.backbone(pixels)
            eval(features)
            let featureSimilarity = cosine(
                features[0].reshaped([-1]).asArray(Float.self).map(Double.init),
                try XCTUnwrap(arrays["features"]).reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY vitpose-\(name): features cosine \(featureSimilarity)")
            XCTAssertGreaterThan(featureSimilarity, 0.9999, "\(name): the backbone feature map matches")

            let heatmaps = net.heatmaps(pixels)
            eval(heatmaps)
            let heatmapSimilarity = cosine(
                heatmaps[0].reshaped([-1]).asArray(Float.self).map(Double.init),
                try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY vitpose-\(name): heatmaps cosine \(heatmapSimilarity)")
            XCTAssertEqual(heatmaps[0].shape, try XCTUnwrap(arrays["output"]).shape)
            XCTAssertGreaterThan(heatmapSimilarity, 0.9999, "\(name): the heatmaps match the reference")

            // The DARK decode: the integer peak, then the Newton refinement. The reference reports its
            // keypoints in heatmap cells, so the normalized positions scale back by the map's size.
            let keypoints = NFKVitPoseDecoding.keypoints(from: heatmaps, jointNames: nil)
            let refined = try XCTUnwrap(arrays["refined"]).asArray(Float.self)
            let peaks = try XCTUnwrap(arrays["coords"]).asArray(Float.self)
            let (mapHeight, mapWidth) = (heatmaps.shape[1], heatmaps.shape[2])
            var worstPeak = 0.0, worstRefined = 0.0
            for (index, keypoint) in keypoints.enumerated() {
                let x = Double(keypoint.position.x) * Double(mapWidth)
                let y = Double(keypoint.position.y) * Double(mapHeight)
                worstRefined = max(worstRefined, abs(x - Double(refined[index * 2])))
                worstRefined = max(worstRefined, abs(y - Double(refined[index * 2 + 1])))
            }
            // The integer peak the refinement starts from, which the reference records separately.
            for (index, peak) in NFKVitPoseDecoding.peaks(from: heatmaps).enumerated() {
                worstPeak = max(worstPeak, abs(Double(peak.column) - Double(peaks[index * 2])))
                worstPeak = max(worstPeak, abs(Double(peak.row) - Double(peaks[index * 2 + 1])))
            }
            print("VALIDATION PARITY vitpose-\(name): peak cells \(worstPeak), refined cells \(worstRefined)")
            XCTAssertEqual(worstPeak, 0, "\(name): every integer peak matches the reference")
            XCTAssertLessThan(worstRefined, 0.02, "\(name): the DARK refinement matches the reference")
        }
    }

    // RT-DETRv2 at a tiny random configuration, against transformers' own RTDetrV2ForObjectDetection.
    // The oracle deliberately sets what no released v2 configuration does — `decoder_method: discrete`
    // and an offset scale of 0.35 — because that is the only way v2's additions are measured rather
    // than merely present. The released settings are covered on real weights below.
    func testRTDetrV2MatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RTDETR_V2"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RTDETR_V2 (run_reference.py rtdetr_v2)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let referenceBoxes = try XCTUnwrap(arrays["pred_boxes"])

        var configuration = NFKMLXRTDetrConfiguration.tiny
        configuration.decoderMethod = .discrete
        configuration.decoderOffsetScale = 0.35
        let net = NFKMLXRTDetrNet(configuration)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::model.") else { return nil }
            let name = String(key.dropFirst("w::model.".count))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)
        net.train(false)

        func similarity(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        let detection = net(pixels)
        for (label, mine) in [("enc_class", detection.encClass), ("enc_coord", detection.encCoord)] {
            let value = similarity(mine, try XCTUnwrap(arrays[label]))
            print("VALIDATION PARITY rtdetr-v2: \(label) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "the query-selection \(label) matches the reference")
        }

        let refTopk = try XCTUnwrap(arrays["topk_ind"])
        let (decLogits, decBoxes) = net.decode(indices: refTopk, detection: detection)
        let logitSimilarity = similarity(decLogits, referenceLogits)
        let boxSimilarity = similarity(decBoxes, referenceBoxes)
        print("VALIDATION PARITY rtdetr-v2 (reference selection): logits cosine \(logitSimilarity), "
              + "boxes cosine \(boxSimilarity)")
        XCTAssertGreaterThan(logitSimilarity, 0.9999, "the discrete-sampling decoder logits match the reference")
        XCTAssertGreaterThan(boxSimilarity, 0.9999, "the discrete-sampling decoder boxes match the reference")
    }

    // RT-DETRv2 on the ACTUAL released PekingU/rtdetr_v2_* weights, against transformers' own
    // RTDetrV2ForObjectDetection. Every released v2 configuration repeats its RT-DETR namesake's
    // geometry and states the RT-DETR sampling settings, so this measures the released weights through
    // the shared presets. Runs on the reference's own preprocessed pixels and its query selection.
    func testRTDetrV2MatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        for (name, directoryKey, parityKey, variant) in [
            ("r18vd", "IK_VAL_RTDETR_V2_R18VD", "IK_PARITY_RTDETR_V2_R18VD", NFKMLXRTDetrVariant.v2R18VD),
            ("r34vd", "IK_VAL_RTDETR_V2_R34VD", "IK_PARITY_RTDETR_V2_R34VD", .v2R34VD),
            ("r50vd", "IK_VAL_RTDETR_V2_R50VD", "IK_PARITY_RTDETR_V2_R50VD", .v2R50VD),
            ("r101vd", "IK_VAL_RTDETR_V2_R101VD", "IK_PARITY_RTDETR_V2_R101VD", .v2R101VD),
        ] {
            guard let path = config[parityKey], let directory = config[directoryKey],
                  FileManager.default.fileExists(atPath: path) else {
                print("SKIP rtdetr-v2-\(name): no \(parityKey)")
                continue
            }
            let arrays = try loadArrays(url: URL(fileURLWithPath: path))
            let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)
            let net = NFKMLXRTDetrNet(NFKMLXRTDetr.specs(for: variant).configuration)
            try NFKMLXRTDetr.loadWeights(
                into: net, from: URL(fileURLWithPath: directory).appendingPathComponent("model.safetensors"))
            net.train(false)

            let detection = net(pixels)
            let (decLogits, decBoxes) = net.decode(indices: try XCTUnwrap(arrays["topk_ind"]),
                                                   detection: detection)
            eval(decLogits, decBoxes)
            let logitSimilarity = cosine(
                decLogits.reshaped([-1]).asArray(Float.self).map(Double.init),
                try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
            let boxSimilarity = cosine(
                decBoxes.reshaped([-1]).asArray(Float.self).map(Double.init),
                try XCTUnwrap(arrays["pred_boxes"]).reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY rtdetr-v2-\(name): logits cosine \(logitSimilarity), "
                  + "boxes cosine \(boxSimilarity)")
            XCTAssertGreaterThan(logitSimilarity, 0.9999, "\(name): the decoder logits match the reference")
            XCTAssertGreaterThan(boxSimilarity, 0.9999, "\(name): the decoder boxes match the reference")
        }
    }

    // RT-DETR on the ACTUAL released PekingU/rtdetr_r50vd weights, against transformers' own
    // RTDetrForObjectDetection — a real-weights end-to-end validation of the r50vd geometry, the
    // released checkpoint, and the loader (including the stage-1 stride-1 shortcut the tiny config does
    // not exercise). Runs on the reference's own preprocessed pixels and its query selection, so the
    // logits and boxes are exact.
    func testRTDetrMatchesTheReferenceOnReleasedWeights() throws {
        try NFKMLXSupportLevels.skipIfRetired("rtdetr")
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RTDETR_REAL"], let directory = config["IK_VAL_RTDETR"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RTDETR_REAL + IK_VAL_RTDETR (run_reference.py rtdetr_real, real weights)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)       // [1, 640, 640, 3] NHWC
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let referenceBoxes = try XCTUnwrap(arrays["pred_boxes"])
        let refTopk = try XCTUnwrap(arrays["topk_ind"])

        let net = NFKMLXRTDetrNet(.r50vd)
        let weightsURL = URL(fileURLWithPath: directory).appendingPathComponent("model.safetensors")
        try NFKMLXRTDetr.loadWeights(into: net, from: weightsURL)
        net.train(false)

        let detection = net(pixels)
        let (decLogits, decBoxes) = net.decode(indices: refTopk, detection: detection)
        eval(decLogits); eval(decBoxes)
        let logitSimilarity = cosine(decLogits.reshaped([-1]).asArray(Float.self).map(Double.init),
                                     referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init))
        let boxSimilarity = cosine(decBoxes.reshaped([-1]).asArray(Float.self).map(Double.init),
                                   referenceBoxes.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY rtdetr-real: logits cosine \(logitSimilarity), boxes cosine \(boxSimilarity)")
        XCTAssertGreaterThan(logitSimilarity, 0.9999, "the released-weights detection logits match the reference")
        XCTAssertGreaterThan(boxSimilarity, 0.9999, "the released-weights detection boxes match the reference")
    }

    // MARK: RF-DETR object detection

    // RF-DETR (Roboflow) end to end at a tiny random configuration, against transformers' own
    // RfDetrForObjectDetection: the WINDOWED DINOv2 backbone, the C2f/RepVGG scale projector, two-stage
    // query selection, mixed queries, and the LW-DETR deformable decoder. GROUNDWORK: this test drives
    // the incremental seam validation. The full key layout loads (the top-level class_embed/bbox_embed
    // are the real final heads, so nothing is dropped); 4-D conv weights transpose to NHWC. The first
    // seam under assertion is the backbone feature map (`bb.0`); the rest print for localization.
    func testRFDetrMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RF_DETR"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RF_DETR (run_reference.py rf_detr)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)       // [1, H, W, 3] NHWC

        let net = NFKMLXRFDetrNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::"), !key.hasSuffix("num_batches_tracked") else { return nil }
            let name = String(key.dropFirst("w::".count))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)
        net.train(false)

        func similarity(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        let detection = net(pixels)
        // The whole tiny-config stack, seam by seam: the windowed DINOv2 backbone feature maps, the
        // projector, the first-stage class head over all tokens, the decoder last hidden state, and the
        // final logits and boxes are each exact. bb.0 is the first seam — the window-partition order and
        // the re-partition shape (the reference reads the UNPARTITIONED shape) are what it pins.
        for (label, mine, key) in [("bb.0", detection.backboneMaps[0], "bb.0"),
                                   ("bb.1", detection.backboneMaps[1], "bb.1"),
                                   ("proj", detection.projected, "proj"),
                                   ("enc_class_full", detection.encClassFull, "enc_class_full"),
                                   ("dec_last", detection.decoderLast, "dec_last"),
                                   ("logits", detection.logits, "output"),
                                   ("pred_boxes", detection.boxes, "pred_boxes")] as [(String, MLXArray, String)] {
            let reference = try XCTUnwrap(arrays[key])
            let value = similarity(mine, reference)
            print("VALIDATION PARITY rf_detr: \(label) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "the rf_detr \(label) seam matches the reference")
        }
    }

    // BiRefNet's one novel op, the modulated deformable convolution (deform-conv-v2) its ASPPDeformable
    // branches use, against torchvision's own `deform_conv2d`. Random x/offset/mask/weight/bias at
    // stride 1 for kernels 1/3/7 exercise the bilinear gather at the offset locations + the tap-weighted
    // sum in isolation, so the gather — the historically-flagged "MLX has no deformable conv" blocker —
    // is measured before the Swin backbone and the decoder are built on top of it.
    func testDeformableConv2dMatchesTorchvision() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DCN"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DCN (run_reference.py dcn)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let x = try XCTUnwrap(arrays["dcn_x"]).expandedDimensions(axis: 0)              // [1, H, W, C] NHWC
        for kernel in [1, 3, 7] {
            let offset = try XCTUnwrap(arrays["dcn\(kernel)_offset"]).expandedDimensions(axis: 0)   // [1, H, W, 2·k·k]
            let mask = try XCTUnwrap(arrays["dcn\(kernel)_mask"]).expandedDimensions(axis: 0)        // [1, H, W, k·k]
            let weight = try XCTUnwrap(arrays["dcn\(kernel)_weight"]).transposed(0, 2, 3, 1)         // [OC, k, k, C]
            let bias = try XCTUnwrap(arrays["dcn\(kernel)_bias"])
            let reference = try XCTUnwrap(arrays["dcn\(kernel)_out"])                                 // [H, W, OC]
            let out = NFKMLXDeformableConv2d.deform(x, offset: offset, mask: mask, weight: weight, bias: bias,
                                                    kernel: (kernel, kernel), stride: (1, 1),
                                                    padding: (kernel / 2, kernel / 2), dilation: (1, 1))
            eval(out)
            let value = cosine(out.reshaped([-1]).asArray(Float.self).map(Double.init),
                               reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY dcn: k=\(kernel) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999999, "the deformable conv (k=\(kernel)) matches torchvision")
        }
    }

    // BiRefNet's Swin-v1-L backbone on the ACTUAL released `bb.*` weights, against the model's own
    // reference (the vendored swin_v1.py). The four stage feature maps (strides 4/8/16/32, channels
    // 192/384/768/1536) are each compared over the recorded ImageNet-normalized pixels. This pins the
    // window-attention core (reused from SwinIR), the per-block padding to the window multiple, patch
    // merging, and the per-stage output norms. The released weights are fp16; both sides upcast to float32.
    func testSwinBackboneMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let recordPath = config["IK_PARITY_BIREFNET_BACKBONE"], FileManager.default.fileExists(atPath: recordPath),
              let weightsPath = config["IK_VAL_BIREFNET"], FileManager.default.fileExists(atPath: weightsPath) else {
            throw XCTSkip("set IK_PARITY_BIREFNET_BACKBONE (run_reference.py birefnet_backbone) and IK_VAL_BIREFNET (model.safetensors)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: recordPath))
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0).asType(.float32)   // [1, H, W, 3]

        let net = NFKMLXSwinBackbone()
        let released = try loadArrays(url: URL(fileURLWithPath: weightsPath))
        let weights = released.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("bb."), !key.hasSuffix("relative_position_index"), !key.hasSuffix("attn_mask") else { return nil }
            let name = String(key.dropFirst("bb.".count))
            let array = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value       // conv weight -> NHWC
            return (name, array.asType(.float32))
        }
        try NFKMLXWeights.apply(weights, to: net)
        net.train(false)

        let outputs = net(pixels)
        for level in 0 ..< 4 {
            let reference = try XCTUnwrap(arrays["bb.\(level)"])
            eval(outputs[level])
            let value = cosine(outputs[level].reshaped([-1]).asArray(Float.self).map(Double.init),
                               reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY birefnet_backbone: bb.\(level) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "the swin backbone stage \(level) matches the reference")
        }
    }

    // BiRefNet's neck (mul_scl_ipt='cat' + cxt context concat + the squeeze BasicDecBlk) on the ACTUAL
    // released weights, against the full model's own forward_enc + squeeze_module. The doubled stage
    // features and the 5760-channel cxt x4 pin the multi-scale/context wiring; the squeeze is fed the
    // reference's own cxt x4 so it isolates BasicDecBlk + ASPPDeformable (the deformable conv on real
    // weights) + eval BatchNorm. Released weights fp16; both sides upcast to float32.
    func testBiRefNetNeckMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let recordPath = config["IK_PARITY_BIREFNET_NECK"], FileManager.default.fileExists(atPath: recordPath),
              let weightsPath = config["IK_VAL_BIREFNET"], FileManager.default.fileExists(atPath: weightsPath) else {
            throw XCTSkip("set IK_PARITY_BIREFNET_NECK (run_reference.py birefnet_neck) and IK_VAL_BIREFNET (model.safetensors)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: recordPath))
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0).asType(.float32)

        let encoder = NFKMLXBiRefNetEncoder()
        let released = try loadArrays(url: URL(fileURLWithPath: weightsPath))
        let weights = released.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("bb.") || key.hasPrefix("squeeze_module.") else { return nil }
            guard !key.hasSuffix("relative_position_index"), !key.hasSuffix("attn_mask") else { return nil }
            let array = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            return (key, array.asType(.float32))
        }
        try NFKMLXWeights.apply(weights, to: encoder)
        encoder.train(false)

        let features = encoder.multiScale(pixels)
        let contextX4 = encoder.contextConcat(features)
        let squeezed = encoder.squeeze(try XCTUnwrap(arrays["x4_cxt"]).expandedDimensions(axis: 0).asType(.float32))

        for (label, mine, key) in [("x1", features[0], "x1"), ("x2", features[1], "x2"), ("x3", features[2], "x3"),
                                   ("x4_cxt", contextX4, "x4_cxt"), ("x4_squeezed", squeezed, "x4_squeezed")] as [(String, MLXArray, String)] {
            let reference = try XCTUnwrap(arrays[key])
            eval(mine)
            let value = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                               reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY birefnet_neck: \(label) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "the birefnet neck \(label) seam matches the reference")
        }
    }

    // BiRefNet's decoder on the ACTUAL released weights, against the full model's own Decoder.forward at
    // eval, fed the recorded encoder inputs. The four pre-gate decoder-block outputs and the final
    // 1-channel logit pin the BasicDecBlk stages, the lateral skips, the dec_ipt image-patch injection,
    // the gdt attention gating (eval-active), the upsampling, and conv_out1. Released weights fp16 -> float32.
    func testBiRefNetDecoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let recordPath = config["IK_PARITY_BIREFNET_DECODE"], FileManager.default.fileExists(atPath: recordPath),
              let weightsPath = config["IK_VAL_BIREFNET"], FileManager.default.fileExists(atPath: weightsPath) else {
            throw XCTSkip("set IK_PARITY_BIREFNET_DECODE (run_reference.py birefnet_decode) and IK_VAL_BIREFNET (model.safetensors)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: recordPath))
        func input(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key]).expandedDimensions(axis: 0).asType(.float32) }

        let decoder = NFKMLXBiRefNetDecoder()
        let released = try loadArrays(url: URL(fileURLWithPath: weightsPath))
        let weights = released.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("decoder.") else { return nil }
            let name = String(key.dropFirst("decoder.".count))
            // The port omits the training-only gdt-prediction and ms-supervision heads.
            guard !name.hasPrefix("gdt_convs_pred"), !name.hasPrefix("conv_ms_spvn"), !name.hasSuffix("num_batches_tracked") else { return nil }
            let array = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            return (name, array.asType(.float32))
        }
        try NFKMLXWeights.apply(weights, to: decoder)
        decoder.train(false)

        let result = decoder(try input("pixels"), try input("x1"), try input("x2"), try input("x3"), try input("x4_squeezed"))
        for (label, mine, key) in [("p4", result.blocks[0], "p4"), ("p3", result.blocks[1], "p3"),
                                   ("p2", result.blocks[2], "p2"), ("p1", result.blocks[3], "p1"),
                                   ("logit", result.logit, "output")] as [(String, MLXArray, String)] {
            let reference = try XCTUnwrap(arrays[key])
            eval(mine)
            let value = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                               reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY birefnet_decode: \(label) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "the birefnet decoder \(label) seam matches the reference")
        }
    }

    // The assembled BiRefNet end to end (encoder -> decoder) on the ACTUAL released weights, through the
    // public `NFKMLXBiRefNet.loadWeights` (which routes bb./squeeze_module./decoder. and upcasts fp16 to
    // float32). The full-model logit is compared against the decode record's final output — the same
    // pixels the reference's own forward_enc + squeeze + decoder produced — so this pins the whole
    // encoder->decoder wiring.
    func testBiRefNetEndToEndMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let recordPath = config["IK_PARITY_BIREFNET_DECODE"], FileManager.default.fileExists(atPath: recordPath),
              let weightsPath = config["IK_VAL_BIREFNET"], FileManager.default.fileExists(atPath: weightsPath) else {
            throw XCTSkip("set IK_PARITY_BIREFNET_DECODE (run_reference.py birefnet_decode) and IK_VAL_BIREFNET (model.safetensors)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: recordPath))
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0).asType(.float32)

        let model = NFKMLXBiRefNetModel()
        try NFKMLXBiRefNet.loadWeights(into: model, from: URL(fileURLWithPath: weightsPath))
        let logit = model.logit(pixels)
        eval(logit)
        let value = cosine(logit.reshaped([-1]).asArray(Float.self).map(Double.init),
                           try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY birefnet_e2e: logit cosine \(value)")
        XCTAssertGreaterThan(value, 0.9999, "the assembled BiRefNet matches the reference end to end")
    }

    // RF-DETR on the ACTUAL released Roboflow/rf-detr-base weights, against transformers' own
    // RfDetrForObjectDetection and its image processor (560x560). The released DINOv2-small windowed
    // backbone (num_windows 4, global attention at the out-index layers), the bicubic position-embedding
    // interpolation 518 -> 560 (a no-op antialias because it upsamples), the projector, and the decoder
    // run on the recorded preprocessed pixels. `proj` is independent of the top-k; the decoder/heads are
    // verified over the REFERENCE's selection (the float-tie top-k isolated), then end to end.
    func testRFDetrMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RF_DETR_REAL"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RF_DETR_REAL (run_reference.py rf_detr_real --checkpoint <rf-detr-base>)")
        }
        guard let weightsDir = config["IK_VAL_RFDETR"] else {
            throw XCTSkip("set IK_VAL_RFDETR to the Roboflow/rf-detr-base release directory")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)       // [1, 560, 560, 3]

        // Load the RELEASED file through the real on-device loader, which converts the original Roboflow
        // naming (backbone.0.encoder.encoder.*, transformer.*, refpoint_embed, the fused self_attn.in_proj)
        // to the module names and splits the fused qkv — the same conversion from_pretrained does.
        let net = NFKMLXRFDetrNet(.base)
        try NFKMLXRFDetr.loadWeights(
            into: net, from: URL(fileURLWithPath: weightsDir).appendingPathComponent("model.safetensors"))
        net.train(false)

        func similarity(_ mine: MLXArray, _ reference: MLXArray) -> Double {
            eval(mine)
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        // Over the reference's own top-k selection: the backbone/projector and the decoder/heads are exact.
        let refTopk = try XCTUnwrap(arrays["topk_ind"])
        let detection = net.detection(pixels, topkOverride: refTopk)
        for (label, mine, key) in [("bb.0", detection.backboneMaps[0], "bb.0"),
                                   ("bb.1", detection.backboneMaps[1], "bb.1"),
                                   ("proj", detection.projected, "proj"),
                                   ("init_ref", detection.initReference, "init_ref"),
                                   ("dec_last", detection.decoderLast, "dec_last"),
                                   ("logits", detection.logits, "output"),
                                   ("pred_boxes", detection.boxes, "pred_boxes")] as [(String, MLXArray, String)] {
            let reference = try XCTUnwrap(arrays[key])
            let value = similarity(mine, reference)
            print("VALIDATION PARITY rf_detr_real (reference selection): \(label) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "the released-weights \(label) matches the reference")
        }

        // End to end with the port's OWN top-k: the logits stay near-exact; the boxes carry any query the
        // float-tie selection swaps, so they are asserted at a tie-reflecting tolerance (the RT-DETR lesson).
        let endToEnd = net.detection(pixels)
        let logitSimilarity = similarity(endToEnd.logits, try XCTUnwrap(arrays["output"]))
        let boxSimilarity = similarity(endToEnd.boxes, try XCTUnwrap(arrays["pred_boxes"]))
        print("VALIDATION PARITY rf_detr_real (own selection): logits cosine \(logitSimilarity), boxes cosine \(boxSimilarity)")
        XCTAssertGreaterThan(logitSimilarity, 0.999, "the end-to-end released-weights logits match the reference")
        XCTAssertGreaterThan(boxSimilarity, 0.97, "the end-to-end released-weights boxes match up to the top-k tie")
    }

    // MARK: Parakeet-TDT speech recognition

    // Parakeet-TDT 0.6B v2 on the RELEASED weights, against NeMo's own EncDecRNNTBPEModel on the validation
    // speech clip, seam by seam: the normalized mel features, the depthwise-striding subsampler, the first
    // conformer layer, the full encoder, the joint's first-frame logits at the blank state, and the greedy
    // token-and-duration decode — which must reproduce the reference's tokens and frame timestamps exactly,
    // and the transcription text through the release's SentencePiece pieces.
    func testParakeetMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_PARAKEET"], let directory = config["IK_VAL_PARAKEET"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_PARAKEET + IK_VAL_PARAKEET (run_reference.py parakeet, real weights)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"]).asArray(Float.self)
        let referenceTokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let referenceTimestamps = try XCTUnwrap(arrays["timestamps"]).asArray(Int32.self).map(Int.init)
        let referenceText = String(decoding: try XCTUnwrap(arrays["text"]).asArray(Int32.self).map { UInt8($0) }, as: UTF8.self)

        let net = NFKMLXParakeetNet(.tdt06B)
        let releaseURL = URL(fileURLWithPath: directory)
        try NFKMLXParakeet.loadWeights(into: net, from: releaseURL.appendingPathComponent("model_weights.ckpt"))

        func check(_ label: String, _ mine: MLXArray, _ key: String, _ threshold: Double = 0.9999) throws {
            let reference = try XCTUnwrap(arrays[key])
            eval(mine)
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY parakeet: \(label) cosine \(similarity)")
            XCTAssertGreaterThan(similarity, threshold, "parakeet \(label) matches the reference")
        }
        let features = net.frontEnd.features(waveform)
        try check("features", features, "features")
        let pre = net.encoder.preEncode(features)
        try check("pre_encode", pre, "pre")
        let posEmb = net.encoder.positionEmbedding(length: pre.dim(1))
        try check("layer0", net.encoder.layers[0](pre, posEmb: posEmb), "layer0")
        let encoded = net.encode(features: features)
        try check("encoded", encoded, "encoded")
        // NeMo's joint log-softmaxes its output on the CPU when `log_softmax` is null — a constant shift
        // over the whole vector that leaves both argmaxes alone, so the port keeps raw logits and the seam
        // is compared in the reference's own log-softmax space.
        let (g, _) = net.decoder.prediction(token: nil, state: nil)
        let logits = net.joint(frame: encoded[0, 0, 0...], prediction: g)
        try check("joint0", logits - logSumExp(logits, axis: -1, keepDims: true), "joint0")

        let tokens = net.decode(encoded: encoded)
        XCTAssertEqual(tokens.map(\.id), referenceTokens, "the greedy TDT tokens match the reference")
        XCTAssertEqual(tokens.map(\.frame), referenceTimestamps, "the emission frames match the reference")
        let vocabURL = try XCTUnwrap(try FileManager.default.contentsOfDirectory(at: releaseURL, includingPropertiesForKeys: nil)
            .first { $0.lastPathComponent.hasSuffix("_tokenizer.vocab") })
        let text = try NFKMLXParakeetVocabulary(vocabURL: vocabURL).text(for: tokens.map(\.id))
        print("VALIDATION PARITY parakeet: transcription \(text.debugDescription)")
        XCTAssertEqual(text, referenceText)
    }

    // The public backend path on the released weights: the unpacked `.nemo` directory → `backendWithDirectoryURL:`
    // → the validation WAV under NFKInputAudio → the reference transcription under NFKOutputText, with one
    // timestamped segment per token under NFKOutputSegments.
    func testParakeetBackendTranscribesTheValidationClip() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_PARAKEET"], let audio = config["IK_VAL_AUDIO"],
              FileManager.default.fileExists(atPath: directory) else {
            throw XCTSkip("set IK_VAL_PARAKEET + IK_VAL_AUDIO")
        }
        let backend = try NFKMLXParakeet.backend(directoryURL: URL(fileURLWithPath: directory))
        let asset = NFKAudioAsset(fileURL: URL(fileURLWithPath: audio), durationSeconds: 3.47, sampleRate: 16000, channelCount: 1)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: asset]))
        print("VALIDATION PARITY parakeet-backend: \(result.text.debugDescription)")
        XCTAssertEqual(result.text, "The quick brown fox jumps over the lazy dog.")
        XCTAssertEqual(result.segments?.count, 19)
        XCTAssertEqual(result.segments?.first?.startSeconds ?? -1, 0, accuracy: 1e-9)
    }

    // The multilingual v3 release through the SAME entry, which is the point of sizing from the
    // release: its tokenizer carries 8192 pieces against v2's 1024, and every other dimension is the
    // v2 geometry, so the prediction embedding and the joint follow the piece table.
    func testParakeetV3BackendTranscribesTheValidationClip() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_PARAKEET_V3"], let audio = config["IK_VAL_AUDIO"],
              FileManager.default.fileExists(atPath: directory) else {
            throw XCTSkip("set IK_VAL_PARAKEET_V3 + IK_VAL_AUDIO")
        }
        let backend = try NFKMLXParakeet.backend(directoryURL: URL(fileURLWithPath: directory))
        let asset = NFKAudioAsset(fileURL: URL(fileURLWithPath: audio), durationSeconds: 3.47, sampleRate: 16000, channelCount: 1)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: asset]))
        print("VALIDATION PARITY parakeet-v3-backend: \(result.text.debugDescription), "
              + "\(result.segments?.count ?? 0) segments")
        XCTAssertEqual(result.text, "The quick brown fox jumps over the lazy dog.")
        XCTAssertGreaterThan(result.segments?.count ?? 0, 0, "one timestamped segment per token")
        XCTAssertEqual(result.segments?.first?.startSeconds ?? -1, 0, accuracy: 1e-9)
    }

    // MARK: RF-DETR instance segmentation

    // The mask head on the RELEASED `Roboflow/rf-detr-seg-nano`, fed the reference's own preprocessed
    // pixels. The detector underneath is already at parity, so the seams that matter are the projector
    // output the head reads, each decoder layer's queries, and each layer's masks; the reference's
    // prediction is the last layer's.
    func testRFDetrSegmentationMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RF_DETR_SEG"], let weights = config["IK_VAL_RF_DETR_SEG"],
              FileManager.default.fileExists(atPath: weights) else {
            throw XCTSkip("set IK_PARITY_RF_DETR_SEG + IK_VAL_RF_DETR_SEG "
                          + "(run_reference.py rf_detr_seg --checkpoint <snapshot> --size 312)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let net = NFKMLXRFDetrSegmentationNet(.segNano)
        try NFKMLXRFDetr.loadWeights(into: net, from: URL(fileURLWithPath: weights))
        net.train(false)

        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)
        let out = net(pixels)
        eval(out.masks, out.logits)

        func check(_ label: String, _ mine: MLXArray, _ reference: MLXArray) {
            XCTAssertEqual(mine.shape, reference.shape, "rf-detr seg \(label) shape")
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY rf-detr-seg: \(label) cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "rf-detr seg \(label) matches the reference")
        }

        for layer in 0 ..< out.masksPerLayer.count {
            guard let reference = arrays["masks.\(layer)"] else { continue }
            check("masks layer \(layer)", out.masksPerLayer[layer], reference)
        }
        check("logits", out.logits, try XCTUnwrap(arrays["logits"]))
        check("boxes", out.boxes, try XCTUnwrap(arrays["pred_boxes"]))
    }

    // MARK: Chatterbox — voice encoder + S3 speech tokenizer

    func testChatterboxVoiceEncoderAndTokenizerMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CHATTERBOX_VOICE"], let directory = config["IK_VAL_CHATTERBOX"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_CHATTERBOX_VOICE + IK_VAL_CHATTERBOX (run_reference.py chatterbox_voice, real weights)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let release = URL(fileURLWithPath: directory)
        let wave16 = try XCTUnwrap(arrays["wav16"]).asArray(Float.self)

        func check(_ label: String, _ mine: MLXArray, _ reference: MLXArray, _ threshold: Double = 0.9999) {
            eval(mine)
            XCTAssertEqual(mine.shape, reference.shape, "chatterbox \(label) shape")
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY chatterbox: \(label) cosine \(similarity)")
            XCTAssertGreaterThan(similarity, threshold, "chatterbox \(label) matches the reference")
        }

        // Voice encoder: the librosa trim is exact, then mel → partials → embedding.
        let voice = NFKMLXChatterboxVoiceEncoderNet(.released)
        try NFKMLXChatterbox.loadVoiceEncoderWeights(into: voice, from: release.appendingPathComponent("ve.safetensors"))
        let trimmed = NFKMLXChatterboxVoiceFrontEnd.trimmed(wave16, topDecibels: 20)
        let referenceTrimmed = try XCTUnwrap(arrays["ve_wav"]).asArray(Float.self)
        XCTAssertEqual(trimmed.count, referenceTrimmed.count, "the trim cuts the same samples")
        XCTAssertEqual(trimmed.first, referenceTrimmed.first)
        let mel = NFKMLXChatterboxVoiceFrontEnd.mel(trimmed, configuration: .released)
        check("ve_mel", mel, try XCTUnwrap(arrays["ve_mel"]))
        let partials = NFKMLXChatterboxVoiceFrontEnd.partials(of: mel, configuration: .released)
        check("ve_partials", voice.embedPartials(partials), try XCTUnwrap(arrays["ve_partials"]))
        check("ve_embed", voice.embed(samples: wave16), try XCTUnwrap(arrays["ve_embed"]))

        // S3 tokenizer: mel, encoder states, and the codes, which must match exactly.
        let tokenizer = NFKMLXS3TokenizerNet(.released)
        try NFKMLXChatterbox.loadTokenizerWeights(into: tokenizer, from: release.appendingPathComponent("s3gen.safetensors"))
        let crop = Array(wave16.prefix(6 * 16000))
        let s3Mel = tokenizer.logMel(crop)
        check("s3_mel", s3Mel, try XCTUnwrap(arrays["s3_mel"]).transposed(1, 0))
        let hidden = tokenizer.hidden(mel: s3Mel)
        check("s3_hidden", hidden, try XCTUnwrap(arrays["s3_hidden"]))
        let referenceCodes = try XCTUnwrap(arrays["s3_codes"]).asArray(Int32.self).map(Int.init)
        let codes = tokenizer.codes(hidden: hidden)
        XCTAssertEqual(codes, referenceCodes, "the FSQ speech codes match the reference exactly")
        XCTAssertEqual(tokenizer.tokenize(crop, maximumCodes: 150), referenceCodes)
        let referenceWave = try XCTUnwrap(arrays["ref_wav16"]).asArray(Float.self)
        let referenceRefCodes = try XCTUnwrap(arrays["s3_ref_codes"]).asArray(Int32.self).map(Int.init)
        let refCodes = tokenizer.tokenize(referenceWave)
        let agreement = zip(refCodes, referenceRefCodes).filter(==).count
        print("VALIDATION PARITY chatterbox: s3_ref_codes agreement \(agreement)/\(referenceRefCodes.count)")
        XCTAssertEqual(refCodes, referenceRefCodes, "the whole-prompt speech codes match the reference exactly")
    }

    // MARK: Chatterbox — T3 text-to-speech-token model

    func testChatterboxT3MatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CHATTERBOX_T3"], let directory = config["IK_VAL_CHATTERBOX"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_CHATTERBOX_T3 + IK_VAL_CHATTERBOX (run_reference.py chatterbox_t3, real weights)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let release = URL(fileURLWithPath: directory)
        func check(_ label: String, _ mine: MLXArray, _ reference: MLXArray, _ threshold: Double = 0.9999) {
            eval(mine)
            XCTAssertEqual(mine.shape, reference.shape, "chatterbox t3 \(label) shape")
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY chatterbox t3: \(label) cosine \(similarity)")
            XCTAssertGreaterThan(similarity, threshold, "chatterbox t3 \(label) matches the reference")
        }

        // The text tokenizer reproduces the reference ids, start and stop tokens included.
        let text = String(decoding: try XCTUnwrap(arrays["text"]).asArray(Int32.self).map { UInt8($0) }, as: UTF8.self)
        let referenceText = try XCTUnwrap(arrays["text_tokens"]).asArray(Int32.self).map(Int.init)
        let tokenizer = try NFKMLXChatterboxTextTokenizer(url: release.appendingPathComponent("tokenizer.json"))
        XCTAssertEqual(tokenizer.encodeForSynthesis(NFKMLXChatterboxTextTokenizer.normalizedPunctuation(text)),
                       referenceText, "the T3 text tokens match the reference")

        let net = NFKMLXT3Net(.released)
        try NFKMLXChatterbox.loadT3Weights(into: net, from: release.appendingPathComponent("t3_cfg.safetensors"))
        let condition = NFKMLXT3Condition(
            speakerEmbedding: try XCTUnwrap(arrays["speaker_emb"]),
            promptTokens: try XCTUnwrap(arrays["cond_tokens"]).asArray(Int32.self).map(Int.init),
            exaggeration: try XCTUnwrap(arrays["emotion_adv"]).item(Float.self))
        let conditionEmbedding = net.conditionEmbedding(condition)
        check("cond_emb", conditionEmbedding[0], try XCTUnwrap(arrays["cond_emb"]))
        let embeddings = net.inputEmbeddings(condition: conditionEmbedding, textTokens: referenceText, guidance: true)
        check("embeds", embeddings, try XCTUnwrap(arrays["embeds"]))

        // Teacher-forced over the reference's own sampled codes: the second start token at position 0,
        // then each code at its position, both guidance rows.
        let speech = try XCTUnwrap(arrays["speech_tokens"]).asArray(Int32.self).map(Int.init)
        let width = embeddings.dim(2)
        var pieces = [embeddings, broadcast(net.speechTokenEmbedding(net.configuration.startSpeechToken, position: 0),
                                            to: [2, 1, width])]
        for (index, token) in speech.dropLast().enumerated() {
            pieces.append(broadcast(net.speechTokenEmbedding(token, position: index + 1), to: [2, 1, width]))
        }
        let logits = net.speechLogits(embeddings: concatenated(pieces, axis: 1))
        let start = conditionEmbedding.dim(1) + referenceText.count + 1
        let mine = logits[0..., start ..< (start + speech.count)]
        let reference = try XCTUnwrap(arrays["tf_logits"])
        check("tf_logits conditional", mine[0], reference[0])
        check("tf_logits unconditional", mine[1], reference[1])
        let agreement = zip(mine[0].argMax(axis: -1).asArray(Int32.self), reference[0].argMax(axis: -1).asArray(Int32.self))
            .filter(==).count
        print("VALIDATION PARITY chatterbox t3: argmax agreement \(agreement)/\(speech.count)")
        XCTAssertEqual(agreement, speech.count, "every teacher-forced position predicts the reference's top code")

        // The first step's processors (guidance, repetition penalty, temperature, min-p, top-p).
        let step0 = mine[0..., 0]
        let guided = (step0[0] + 0.5 * (step0[0] - step0[1])).asArray(Float.self)
        let options = NFKMLXT3SamplingOptions()
        let processed = NFKMLXT3Sampler.processed(guided, generated: [net.configuration.startSpeechToken], options: options)
        let referenceProcessed = try XCTUnwrap(arrays["step0_processed"]).asArray(Float.self)
        XCTAssertEqual(processed.count, referenceProcessed.count)
        var kept = 0, worst: Float = 0
        for (a, b) in zip(processed, referenceProcessed) {
            XCTAssertEqual(a.isFinite, b.isFinite, "min-p keeps the same codes")
            if a.isFinite && b.isFinite { kept += 1; worst = max(worst, abs(a - b)) }
        }
        print("VALIDATION PARITY chatterbox t3: step0 processed keeps \(kept) codes, worst |difference| \(worst)")
        XCTAssertGreaterThan(kept, 0)
        XCTAssertLessThan(worst, 1e-2)
        XCTAssertTrue(processed[speech[0]].isFinite, "the reference's sampled first code is admissible")

        // Generation runs through the cache: a short greedy run yields valid speech codes.
        var greedy = NFKMLXT3SamplingOptions()
        greedy.temperature = 0
        greedy.maximumTokens = 12
        let codes = net.generate(condition: condition, textTokens: referenceText, options: greedy)
        XCTAssertFalse(codes.isEmpty)
        XCTAssertTrue(codes.allSatisfy { $0 < net.configuration.startSpeechToken }, "greedy codes are speech codes: \(codes)")
    }

    // MARK: Chatterbox — S3Gen (x-vector, flow, vocoder)

    func testChatterboxS3GenMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CHATTERBOX_S3GEN"], let directory = config["IK_VAL_CHATTERBOX"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_CHATTERBOX_S3GEN + IK_VAL_CHATTERBOX (run_reference.py chatterbox_s3gen, real weights)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let release = URL(fileURLWithPath: directory)
        func reference(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], "record carries \(key)") }
        @discardableResult
        func check(_ label: String, _ mine: MLXArray, _ reference: MLXArray, _ threshold: Double = 0.9999) -> Double {
            eval(mine)
            XCTAssertEqual(mine.shape, reference.shape, "chatterbox s3gen \(label) shape")
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY chatterbox s3gen: \(label) cosine \(similarity)")
            XCTAssertGreaterThan(similarity, threshold, "chatterbox s3gen \(label) matches the reference")
            return similarity
        }

        let net = NFKMLXS3GenNet()
        try NFKMLXChatterbox.loadS3GenWeights(into: net, from: release.appendingPathComponent("s3gen.safetensors"))

        // The x-vector: Kaldi fbank, the 2-D head, the embedding.
        let wave16 = try reference("ref_wav16").asArray(Float.self)
        let fbank = NFKKaldiFbank.features(wave16)
        check("fbank", fbank, try reference("fbank"))
        let referenceFbank = try reference("fbank").expandedDimensions(axis: 0)
        check("xvector_head", net.speakerEncoder.head(referenceFbank)[0].transposed(1, 0), try reference("xvector_head"))
        check("xvector", net.speakerEncoder(referenceFbank)[0], try reference("xvector"))

        // The 24 kHz prompt mel.
        let wave24 = try reference("ref_wav24").asArray(Float.self)
        check("prompt_mel", NFKChatterboxPromptMel.features(wave24), try reference("prompt_mel"))

        // The flow's conditioning: token embedding, the upsampling conformer, mu, the speaker projection.
        let promptTokens = try reference("prompt_tokens").asArray(Int32.self).map(Int.init)
        let speechTokens = try reference("speech_tokens").asArray(Int32.self).map(Int.init)
        let tokenEmbedding = net.flow.tokenEmbedding(promptTokens + speechTokens)
        check("token_emb", tokenEmbedding[0], try reference("token_emb"))
        let encoded = net.flow.encoder(tokenEmbedding)
        check("encoder_h", encoded[0], try reference("encoder_h"))
        check("mu", net.flow.encoderProjection(encoded)[0], try reference("mu"))
        check("spk80", net.flow.speakerEmbedding(xVector: try reference("xvector"))[0], try reference("spk80"))

        // The estimator on the reference's own conditioning and noise, then the whole Euler solve.
        let mu = try reference("mu").expandedDimensions(axis: 0)
        let speaker = try reference("spk80").expandedDimensions(axis: 0)
        let promptMel = try reference("prompt_mel")
        let total = mu.dim(1)
        let condition = concatenated([promptMel, MLXArray.zeros([total - promptMel.dim(0), 80])], axis: 0).expandedDimensions(axis: 0)
        let noise = try reference("flow_noise").transposed(1, 0).expandedDimensions(axis: 0)
        let span = try reference("t_span").asArray(Float.self)
        for (mine, theirs) in zip(NFKS3FlowNet.timeSpan(steps: 10), span) { XCTAssertEqual(mine, theirs, accuracy: 1e-6) }
        var firstVelocity: MLXArray?
        let melFull = net.flow.solve(noise: noise, mu: mu, speaker: speaker, condition: condition) { step, velocity in
            if step == 0 { firstVelocity = velocity }
        }
        check("estimator0", try XCTUnwrap(firstVelocity).transposed(0, 2, 1), try reference("estimator0"))
        check("mel_full", melFull[0].transposed(1, 0), try reference("mel_full"), 0.999)
        let mel = melFull[0, promptMel.dim(0)...]
        check("mel", mel.transposed(1, 0), try reference("mel"), 0.999)

        // The vocoder: F0, the harmonic source, and the generator, each on the reference's own input.
        let referenceMel = try reference("mel").transposed(1, 0).expandedDimensions(axis: 0)
        let f0 = net.vocoder.f0(mel: referenceMel)
        check("f0", f0[0], try reference("f0"))
        let source = net.vocoder.source(f0: try reference("f0").expandedDimensions(axis: 0), deterministic: true)
        check("source", source[0], try reference("source"), 0.99)
        var decoded = net.vocoder.decode(mel: referenceMel, source: try reference("source").expandedDimensions(axis: 0))[0].asArray(Float.self)
        let trim = net.vocoder.sampleRate / 50
        for index in 0 ..< (2 * trim) {
            decoded[index] *= index < trim ? 0 : (cosf(Float.pi * (1 - Float(index - trim) / Float(trim - 1))) + 1) / 2
        }
        check("wav (reference source)", MLXArray(decoded), try reference("wav"), 0.999)
        let waveform = net.vocoder.waveform(mel: referenceMel[0], deterministicSource: true)
        check("wav (own source)", MLXArray(waveform), try reference("wav"), 0.99)
    }

    // MARK: Chatterbox — the whole pipeline on the released weights

    func testChatterboxSynthesizesSpeechParakeetTranscribes() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_CHATTERBOX"], let audio = config["IK_VAL_AUDIO"],
              let parakeetDirectory = config["IK_VAL_PARAKEET"], FileManager.default.fileExists(atPath: directory) else {
            throw XCTSkip("set IK_VAL_CHATTERBOX + IK_VAL_AUDIO + IK_VAL_PARAKEET")
        }
        let release = URL(fileURLWithPath: directory)
        let tts = try NFKMLXChatterboxTTS(directoryURL: release)
        let voice = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: URL(fileURLWithPath: audio))))
        let conditionals = tts.conditionals(voice: voice.samples, sampleRate: voice.sampleRate)
        XCTAssertEqual(conditionals.t3.speakerEmbedding.shape, [256])
        XCTAssertEqual(conditionals.s3gen.mel.dim(0) / 2, conditionals.s3gen.tokens.count, "the prompt codes are trimmed to half the mel frames")

        // The flow's initial noise and the vocoder's source noise are drawn from MLX's global random
        // state, so an unseeded run synthesizes different audio each time and the transcription below
        // wobbles on a word. T3's own sampler already runs from a fixed seed.
        NFKMLXRandom.seed(20260921)
        let text = "The quick brown fox jumps over the lazy dog."
        let samples = tts.synthesize(text: text, conditionals: conditionals)
        let seconds = Double(samples.count) / Double(tts.sampleRate)
        let rms = sqrt(samples.reduce(0) { $0 + Double($1 * $1) } / Double(max(samples.count, 1)))
        print("VALIDATION PARITY chatterbox-e2e: \(samples.count) samples (\(seconds) s), RMS \(rms)")
        XCTAssertGreaterThan(seconds, 1.5)
        XCTAssertLessThan(seconds, 10)
        XCTAssertGreaterThan(rms, 0.01, "the clip is signal, not silence")

        // Closing the loop: the package's own Parakeet, at parity, must hear the sentence.
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("chatterbox-e2e-\(UUID().uuidString).wav")
        try NFKMLXWaveFile.write(samples: samples, sampleRate: tts.sampleRate, to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let parakeet = try NFKMLXParakeet.backend(directoryURL: URL(fileURLWithPath: parakeetDirectory))
        let asset = NFKAudioAsset(fileURL: url, durationSeconds: seconds, sampleRate: Double(tts.sampleRate), channelCount: 1)
        let heard = try parakeet.runInference(for: NFKInferenceRequest(inputs: [NFKInputAudio: asset])).text ?? ""
        print("VALIDATION PARITY chatterbox-e2e: Parakeet hears \(heard.debugDescription)")
        let normalized = heard.lowercased().filter { $0.isLetter || $0 == " " }
        XCTAssertTrue(normalized.contains("quick brown fox"), "Parakeet transcribes the synthesized sentence: \(heard)")
        XCTAssertTrue(normalized.contains("lazy dog"), "Parakeet transcribes the synthesized sentence: \(heard)")

        // The release's built-in voice reads through the native checkpoint reader.
        let builtin = try tts.builtinConditionals(url: release.appendingPathComponent("conds.pt"))
        XCTAssertEqual(builtin.t3.speakerEmbedding.shape, [256])
        XCTAssertEqual(builtin.t3.promptTokens.count, 150)
        XCTAssertEqual(builtin.s3gen.mel.shape, [2 * builtin.s3gen.tokens.count, 80])
        XCTAssertEqual(builtin.s3gen.xVector.shape, [192])
        XCTAssertEqual(builtin.t3.exaggeration, 0.5, accuracy: 1e-6)
    }

    // The MULTILINGUAL release through the same entry. The two T3 checkpoints carry the same 292
    // tensors and differ only in the text embedding's width (704 English against 2454 multilingual),
    // so the release's own file sizes the model, and `s3gen_v3` drops a `_mel_filters` buffer this
    // package computes rather than reads. A strict apply proves both.
    func testChatterboxMultilingualReleaseLoadsAndSpeaks() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_CHATTERBOX_MTL"], let audio = config["IK_VAL_AUDIO"],
              FileManager.default.fileExists(atPath: directory) else {
            throw XCTSkip("set IK_VAL_CHATTERBOX_MTL + IK_VAL_AUDIO")
        }
        let tts = try NFKMLXChatterboxTTS(directoryURL: URL(fileURLWithPath: directory))
        XCTAssertEqual(tts.t3.configuration.textVocabulary, 2454,
                       "the multilingual checkpoint sizes the text embedding, not a constant")
        // The tokenizer has to be the one that release was trained with. Loading a release beside a
        // tokenizer that stops short still synthesizes audio, so only the widths catch it.
        XCTAssertEqual(tts.textTokenizer.vocabularySize, tts.t3.configuration.textVocabulary,
                       "the tokenizer's table and the checkpoint's text embedding are the same width")

        let voice = try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: URL(fileURLWithPath: audio))))
        let conditionals = tts.conditionals(voice: voice.samples, sampleRate: voice.sampleRate)
        NFKMLXRandom.seed(20260921)
        let samples = tts.synthesize(text: "The quick brown fox jumps over the lazy dog.",
                                     conditionals: conditionals)
        let seconds = Double(samples.count) / Double(tts.sampleRate)
        let rms = sqrt(samples.reduce(0) { $0 + Double($1 * $1) } / Double(max(samples.count, 1)))
        print("VALIDATION chatterbox-multilingual: \(tts.t3.configuration.textVocabulary) text tokens, "
              + String(format: "%.2f s, rms %.4f", seconds, rms))
        XCTAssertGreaterThan(seconds, 1.5)
        XCTAssertLessThan(seconds, 10)
        XCTAssertGreaterThan(rms, 0.01, "the clip is signal, not silence")
    }

    // The multilingual TEXT layer against the reference's own `MTLTokenizer`: lowercase, NFKD, the
    // language's rewriting, the bracketed language tag, and the byte-pair encoder, for one line per
    // language. Chinese Cangjie encoding and Korean Jamo decomposition are ported and measured here.
    // The reference reaches for an optional package for ja, zh segmentation, he and ru, and passes the
    // text through when one is absent; the port implements that fallback, and the record is taken with
    // the two installed ones disabled so it measures the same text layer.
    func testChatterboxMultilingualTokensMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CHATTERBOX_MTL_TOKENS"],
              let directory = config["IK_VAL_CHATTERBOX_MTL"],
              FileManager.default.fileExists(atPath: directory) else {
            throw XCTSkip("set IK_PARITY_CHATTERBOX_MTL_TOKENS + IK_VAL_CHATTERBOX_MTL "
                          + "(run_reference.py chatterbox_mtl_tokens --checkpoint <release>)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokenizer = try NFKMLXChatterboxTextTokenizer(
            url: URL(fileURLWithPath: directory)
                .appendingPathComponent("grapheme_mtl_merged_expanded_v1.json"))
        let cases: [(String, String)] = [
            ("en", "The quick brown fox jumps over the lazy dog."),
            ("fr", "Le renard brun rapide saute par-dessus le chien paresseux."),
            ("de", "Gr\u{00f6}\u{00df}e und Wei\u{00df}, sagte er."),
            ("es", "El veloz zorro marr\u{00f3}n salta sobre el perro perezoso."),
            ("ru", "\u{0411}\u{044b}\u{0441}\u{0442}\u{0440}\u{0430}\u{044f} \u{043b}\u{0438}\u{0441}\u{0430}."),
            ("he", "\u{05e9}\u{05dc}\u{05d5}\u{05dd} \u{05e2}\u{05d5}\u{05dc}\u{05dd}."),
            ("ko", "\u{c548}\u{b155}\u{d558}\u{c138}\u{c694} \u{c138}\u{acc4}."),
            ("ja", "\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}\u{4e16}\u{754c}\u{3002}"),
            ("zh", "\u{5feb}\u{901f}\u{7684}\u{68d5}\u{8272}\u{72d0}\u{72f8}\u{3002}")
        ]
        var report = [String]()
        for (language, text) in cases {
            let reference = try XCTUnwrap(arrays["tokens.\(language)"]).asArray(Int32.self).map(Int.init)
            let mine = tokenizer.encode(NFKMLXChatterboxTextTokenizer.normalizedPunctuation(text),
                                        language: language)
            XCTAssertEqual(mine, reference, "\(language) tokenizes as the reference does")
            report.append("\(language) \(mine == reference ? "exact" : "DIFFERS") (\(reference.count))")
        }
        print("VALIDATION PARITY chatterbox-mtl-tokens: " + report.joined(separator: ", "))
    }

    // The MULTILINGUAL T3 on the released `t3_mtl23ls_v3.safetensors`, teacher-forced over a fixed
    // speech prefix so nothing is sampled. The graph is the English T3's; only the text embedding's
    // width differs, so this measures the release rather than the architecture.
    func testChatterboxMultilingualT3MatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CHATTERBOX_MTL_T3"], let directory = config["IK_VAL_CHATTERBOX_MTL"],
              FileManager.default.fileExists(atPath: directory) else {
            throw XCTSkip("set IK_PARITY_CHATTERBOX_MTL_T3 + IK_VAL_CHATTERBOX_MTL "
                          + "(run_reference.py chatterbox_mtl_t3 --checkpoint <release>)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let release = URL(fileURLWithPath: directory)
        let referenceText = try XCTUnwrap(arrays["text_tokens"]).asArray(Int32.self).map(Int.init)

        // The tokenizer reproduces the reference ids for the tagged line, start and stop included.
        let tokenizer = try NFKMLXChatterboxTextTokenizer(
            url: release.appendingPathComponent("grapheme_mtl_merged_expanded_v1.json"))
        let mineText = tokenizer.encodeForSynthesis(
            NFKMLXChatterboxTextTokenizer.normalizedPunctuation("The quick brown fox jumps over the lazy dog."),
            language: "en")
        XCTAssertEqual(mineText, referenceText, "the multilingual T3 text tokens match the reference")

        let net = try NFKMLXChatterbox.makeT3(from: release.appendingPathComponent("t3_mtl23ls_v3.safetensors"))
        XCTAssertEqual(net.configuration.textVocabulary, 2454)
        let condition = NFKMLXT3Condition(
            speakerEmbedding: try XCTUnwrap(arrays["speaker_emb"]),
            promptTokens: try XCTUnwrap(arrays["cond_tokens"]).asArray(Int32.self).map(Int.init),
            exaggeration: 0.5)
        let conditionEmbedding = net.conditionEmbedding(condition)
        let embeddings = net.inputEmbeddings(condition: conditionEmbedding, textTokens: referenceText,
                                             guidance: true)

        let forced = try XCTUnwrap(arrays["forced"]).asArray(Int32.self).map(Int.init)
        let width = embeddings.dim(2)
        // `inputEmbeddings` already carries the start speech token at position 0, which is the first
        // entry of the reference's forced sequence, so only the rest is appended.
        var pieces = [embeddings]
        for (index, token) in forced.dropFirst().enumerated() {
            pieces.append(broadcast(net.speechTokenEmbedding(token, position: index + 1), to: [2, 1, width]))
        }
        let logits = net.speechLogits(embeddings: concatenated(pieces, axis: 1))
        eval(logits)
        let reference = try XCTUnwrap(arrays["output"])
        XCTAssertEqual(logits.shape, reference.shape, "the teacher-forced logits have the reference's shape")
        for row in 0 ..< 2 {
            let similarity = cosine(logits[row].reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference[row].reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY chatterbox-mtl-t3: row \(row) logit cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "the multilingual T3 matches the reference")
        }
    }

    func testChatterboxBackendSpeaksTheBuiltinVoice() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_CHATTERBOX"], FileManager.default.fileExists(atPath: directory) else {
            throw XCTSkip("set IK_VAL_CHATTERBOX")
        }
        let backend = try NFKMLXChatterbox.backend(directoryURL: URL(fileURLWithPath: directory), voiceURL: nil)
        XCTAssertTrue(backend.isReady)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: "Hello there."]))
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        XCTAssertEqual(asset.sampleRate, 24000, accuracy: 0.5)
        XCTAssertGreaterThan(asset.durationSeconds, 0.3)
        print("VALIDATION PARITY chatterbox-backend: \(asset.durationSeconds) s at \(asset.sampleRate) Hz")
    }

    /// The samples of the WAV a speech result carries.
    private func spokenSamples(_ result: NFKInferenceResult) throws -> [Float] {
        let asset = try XCTUnwrap(result.output(forKey: NFKOutputAudio) as? NFKAudioAsset)
        let url = try XCTUnwrap(asset.fileURL)
        defer { try? FileManager.default.removeItem(at: url) }
        return try XCTUnwrap(NFKMLXWaveFile.read(try Data(contentsOf: url))).samples
    }

    // A request's clip under NFKInputVoiceReference clones the voice the voiceURL factory clones, so the
    // catalog's backend, built in the built-in voice, speaks in any voice a request brings. The flow and
    // vocoder noise come from MLX's global random state, so each run is seeded alike; the two backends
    // load one after the other.
    func testChatterboxClonesTheVoiceARequestCarries() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_CHATTERBOX"], let audio = config["IK_VAL_AUDIO"],
              FileManager.default.fileExists(atPath: directory) else {
            throw XCTSkip("set IK_VAL_CHATTERBOX + IK_VAL_AUDIO")
        }
        let release = URL(fileURLWithPath: directory), clipURL = URL(fileURLWithPath: audio)
        let text = "The quick brown fox."
        let seed: UInt64 = 20261027
        var factory: NFKMLXSpeechBackend? = try NFKMLXChatterbox.backend(directoryURL: release, voiceURL: clipURL)
        NFKMLXRandom.seed(seed)
        let byFactory = try spokenSamples(try XCTUnwrap(factory).runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: text])))
        factory?.unload()
        factory = nil

        let backend = try NFKMLXChatterbox.backend(directoryURL: release, voiceURL: nil)
        XCTAssertTrue(backend.supportedInputKeys.contains(NFKInputVoiceReference))
        let clip = NFKAudioAsset(fileURL: clipURL, durationSeconds: 0, sampleRate: 0, channelCount: 1)
        let cloning = NFKInferenceRequest(inputs: [NFKInputPrompt: text, NFKInputVoiceReference: clip])
        NFKMLXRandom.seed(seed)
        let byRequest = try spokenSamples(try backend.runInference(for: cloning))
        NFKMLXRandom.seed(seed)
        let builtin = try spokenSamples(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: text])))
        print("VALIDATION PARITY chatterbox-clone: factory \(byFactory.count) samples, request \(byRequest.count), built-in \(builtin.count)")
        XCTAssertEqual(byRequest.count, byFactory.count)
        XCTAssertEqual(zip(byRequest, byFactory).map { abs($0 - $1) }.max() ?? 1, 0, accuracy: 1e-4,
                       "the request's clip clones the voice the factory clones")
        XCTAssertNotEqual(builtin, byRequest, "a request without a clip speaks in the built-in voice")

        XCTAssertThrowsError(try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: text, NFKInputVoiceReference: Data("not a wave".utf8)])))
    }

    // MARK: Kokoro-82M (StyleTTS2 / iSTFTNet) — voices

    // A request names its voicepack under NFKParameterVoice; naming the backend's own voice changes nothing,
    // and Kokoro's synthesis is deterministic, so the comparison is exact.
    func testKokoroSpeaksTheVoiceARequestNames() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_KOKORO"],
              FileManager.default.fileExists(atPath: "\(directory)/voices/bm_george.pt") else {
            throw XCTSkip("set IK_VAL_KOKORO to a release with voices/bm_george.pt")
        }
        let backend = try NFKMLXKokoro.backend(directoryURL: URL(fileURLWithPath: directory), voiceName: "af_heart")
        XCTAssertEqual(backend.supportedParameterKeys, [NFKParameterVoice, NFKParameterSampleRate])
        let phonemes = "hˈɛloʊ wˈɜːld"
        func spoken(_ parameters: [String: Any]) throws -> [Float] {
            try spokenSamples(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: phonemes],
                                                                                parameters: parameters)))
        }
        let heart = try spoken([:])
        XCTAssertEqual(try spoken([NFKParameterVoice: "af_heart"]), heart)
        let george = try spoken([NFKParameterVoice: "bm_george"])
        XCTAssertNotEqual(george, heart, "another voicepack speaks differently")
        XCTAssertEqual(try spoken([NFKParameterVoice: "bm_george"]), george, "a voicepack read once is kept")
        XCTAssertEqual(try spoken([:]), heart, "a request without a voice speaks in the backend's own")
        for refused in ["zz_nobody", "../config", 3] as [Any] {
            XCTAssertThrowsError(try spoken([NFKParameterVoice: refused]), "\(refused)")
        }
    }

    // MARK: Kokoro-82M (StyleTTS2 / iSTFTNet) — text path

    // Kokoro's text path on the RELEASED weights, against the vendored KModel, seam by seam: the PL-BERT
    // (Albert) text encoder, the bert_encoder projection, the DurationEncoder, the duration head, the
    // F0/energy predictor, the TextEncoder, and the alignment-expanded asr. The F0/N/asr seams run over
    // the reference's own integer durations, so they are independent of the duration rounding.
    func testKokoroTextPathMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_KOKORO"], let directory = config["IK_VAL_KOKORO"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_KOKORO + IK_VAL_KOKORO (run_reference.py kokoro, real weights)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let ids = try XCTUnwrap(arrays["ids"]).expandedDimensions(axis: 0)             // [1, T]
        let refS = try XCTUnwrap(arrays["ref_s"]).reshaped([1, 256])
        let predDur = try XCTUnwrap(arrays["pred_dur"]).asArray(Int32.self).map(Int.init)

        let net = NFKMLXKokoroNet(.v1)
        let weightsURL = URL(fileURLWithPath: directory).appendingPathComponent("kokoro-v1_0.pth")
        try NFKMLXKokoro.loadTextWeights(into: net, from: weightsURL)

        let seams = net.textPath(ids: ids, refS: refS, durationsOverride: predDur)
        func check(_ label: String, _ mine: MLXArray, _ key: String, _ threshold: Double = 0.9999) {
            guard let reference = arrays[key] else { return }
            eval(mine)
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY kokoro: \(label) cosine \(similarity)")
            XCTAssertGreaterThan(similarity, threshold, "kokoro \(label) matches the reference")
        }
        check("bert", seams.bert, "bert")
        check("d_en", seams.dEn, "d_en")
        check("d", seams.d, "d")
        check("duration", seams.duration, "duration")
        check("f0", seams.f0, "f0")
        check("n", seams.n, "n")
        check("t_en", seams.tEn, "t_en")
        check("asr", seams.asr, "asr")

        // The iSTFTNet decoder, over the reference's F0/N/asr so it is isolated from the text path: the
        // encode output, the generator input, the conv_post output, and the final waveform.
        let f0 = try XCTUnwrap(arrays["f0"]).reshaped([1, -1])
        let energy = try XCTUnwrap(arrays["n"]).reshaped([1, -1])
        let asr = try XCTUnwrap(arrays["asr"]).expandedDimensions(axis: 0)
        // The sine source and the final audio are limited by float32 `sin` precision: the reference
        // multiplies the accumulated phase by the upsample scale (≈18000 rad) before `sin`, where a
        // float32 argument holds ~two fractional digits, so a torch/MLX rounding difference bounds the
        // waveform cosine near 0.99. The encode/gen-in seams are exact; the reconstruction is close.
        check("har_source", net.decoder.generator.sineSource(f0: f0), "dec_har_source", 0.999)
        let (audio, decSeams) = net.decoder.callWithSeams(asr, f0Curve: f0, n: energy, style: refS[0..., 0 ..< 128])
        check("dec_encode", decSeams.encode, "dec_encode")
        check("dec_gen_in", decSeams.genIn, "dec_gen_in")
        check("dec_conv_post", decSeams.convPost, "dec_conv_post", 0.9999)
        check("audio", audio.reshaped([-1]), "output", 0.99)

        // The full consumer path: load the vocabulary and the voicepack, synthesize from the phoneme
        // string (the model's own rounded durations), and reproduce the reference waveform. This
        // additionally exercises loadVocab, loadVoice, and the per-scalar phoneme mapping.
        let vocab = try NFKMLXKokoro.loadVocab(directoryURL: URL(fileURLWithPath: directory))
        let voice = try NFKMLXKokoro.loadVoice(url: URL(fileURLWithPath: directory).appendingPathComponent("voices/af_heart.pt"))
        let phonemeAudio = net.synthesize(phonemes: "həlˈoʊ wˈɜːld", voice: voice, vocab: vocab)
        check("phoneme_audio", phonemeAudio.reshaped([-1]), "output", 0.99)
    }

    // MARK: Wan 3D causal VAE

    // The Wan 3D causal VAE at a tiny random configuration, against diffusers' AutoencoderKLWan (the
    // Wan 2.2 residual path). A 5-frame clip exercises the stateful feat_cache streaming — chunked encode
    // (1 then 4 frames) and per-frame decode, threading the causal convolutions' temporal cache — plus the
    // temporal resample time_convs and the AvgDown3D / DupUp3D shortcuts. The RMS `gamma` loads flattened
    // from its `[C,1,1,1]` layout; the 5-D and 4-D convolution weights load transposed to NDHWC/NHWC.
    func testWanVideoVAEMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_WAN_VAE"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_WAN_VAE (run_reference.py wan_vae)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let video = try XCTUnwrap(arrays["video"]).expandedDimensions(axis: 0)         // [1, T, H, W, 3]
        let referenceLatent = try XCTUnwrap(arrays["latent"])
        let referenceDecoded = try XCTUnwrap(arrays["output"])

        let net = NFKMLXWanVideoVAENet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            if name.hasSuffix(".gamma") { return (name, value.reshaped([-1])) }
            if value.ndim == 5 { return (name, value.transposed(0, 2, 3, 4, 1)) }
            if value.ndim == 4 { return (name, value.transposed(0, 2, 3, 1)) }
            return (name, value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        func seam(_ key: String, _ produce: () -> MLXArray) {
            guard let reference = arrays[key] else { return }
            let mine = produce(); eval(mine)
            print("SEAM wan-vae \(key): cosine \(cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init), reference.reshaped([-1]).asArray(Float.self).map(Double.init)))")
        }
        seam("enc_raw") { net.encodeMoments(video) }
        seam("enc_1frame") { net.encodeMoments(video[0..., 0 ..< 1, 0..., 0..., 0...]) }
        let latentF0 = referenceLatent.expandedDimensions(axis: 0)[0..., 0 ..< 1, 0..., 0..., 0...]
        let stages = net.decodeStages(latentF0)
        seam("dec_conv_in") { stages.convIn }
        seam("dec_mid") { stages.mid }
        seam("dec_up0") { stages.up0 }
        seam("decoded_f0") { net.decode(latentF0) }

        let latent = net.encode(video); eval(latent)
        let latentSimilarity = cosine(latent.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceLatent.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY wan-vae: latent cosine \(latentSimilarity)")
        XCTAssertGreaterThan(latentSimilarity, 0.9999, "the encoded latent matches the reference")

        let decoded = net.decode(referenceLatent.expandedDimensions(axis: 0)); eval(decoded)
        let decodeSimilarity = cosine(decoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceDecoded.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY wan-vae: decode cosine \(decodeSimilarity)")
        XCTAssertGreaterThan(decodeSimilarity, 0.9999, "the decode matches the reference")
    }

    // The Wan 2.1 autoencoder (the non-residual path) at a tiny random configuration, against diffusers'
    // AutoencoderKLWan. Exercises the flat down-block list, the halving upsampler, and the no-patchify
    // path — the pieces that differ from the 2.2 residual VAE.
    func testWanVideoVAE21MatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_WAN_VAE_21"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_WAN_VAE_21 (run_reference.py wan_vae_21)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let video = try XCTUnwrap(arrays["video"]).expandedDimensions(axis: 0)
        let referenceLatent = try XCTUnwrap(arrays["latent"])
        let referenceDecoded = try XCTUnwrap(arrays["output"])

        let net = NFKMLXWanVideoVAENet(.tiny21)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            if name.hasSuffix(".gamma") { return (name, value.reshaped([-1])) }
            if value.ndim == 5 { return (name, value.transposed(0, 2, 3, 4, 1)) }
            if value.ndim == 4 { return (name, value.transposed(0, 2, 3, 1)) }
            return (name, value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let latent = net.encode(video); eval(latent)
        let latentSimilarity = cosine(latent.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceLatent.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY wan-vae-21: latent cosine \(latentSimilarity)")
        XCTAssertGreaterThan(latentSimilarity, 0.9999, "the 2.1 encoded latent matches the reference")

        let decoded = net.decode(referenceLatent.expandedDimensions(axis: 0)); eval(decoded)
        let decodeSimilarity = cosine(decoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceDecoded.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY wan-vae-21: decode cosine \(decodeSimilarity)")
        XCTAssertGreaterThan(decodeSimilarity, 0.9999, "the 2.1 decode matches the reference")
    }

    // MARK: DPM-Solver++ (SANA's sampler)

    // SANA's released DPMSolverMultistepScheduler in its flow-prediction configuration, against diffusers'
    // own, over a fixed velocity sequence (no model). The sigma schedule is checked exactly; the sample
    // trajectory is checked step by step, so the flow→x0 conversion and the first/second-order multistep
    // updates are all covered.
    func testDPMSolverSchedulerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DPM_SOLVER"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DPM_SOLVER (run_reference.py dpm_solver)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceSigmas = try XCTUnwrap(arrays["sigmas"]).asArray(Float.self)
        let referenceTimesteps = try XCTUnwrap(arrays["timesteps"]).asArray(Float.self)
        let initial = try XCTUnwrap(arrays["initial"])
        let velocities = try XCTUnwrap(arrays["velocities"])                // [steps, ...]
        let trajectory = try XCTUnwrap(arrays["trajectory"])               // [steps, ...]
        let steps = referenceTimesteps.count

        var scheduler = NFKMLXDPMSolverScheduler(.sana)
        scheduler.setTimesteps(steps)

        let sigmaError = zip(scheduler.sigmas, referenceSigmas).map { abs($0 - $1) }.max() ?? 0
        let timestepError = zip(scheduler.timesteps, referenceTimesteps).map { abs($0 - $1) }.max() ?? 0
        print("VALIDATION PARITY dpm-solver: worst sigma \(sigmaError), worst timestep \(timestepError)")
        XCTAssertLessThan(sigmaError, 1e-4, "the sigma schedule matches the reference")
        XCTAssertLessThan(timestepError, 1e-3, "the timesteps match the reference")

        var sample = initial
        var worst = 0.0
        for i in 0 ..< steps {
            sample = scheduler.step(velocity: velocities[i], sample: sample, index: i)
            eval(sample)
            let reference = trajectory[i].reshaped([-1]).asArray(Float.self).map(Double.init)
            let mine = sample.reshaped([-1]).asArray(Float.self).map(Double.init)
            worst = max(worst, zip(mine, reference).map { abs($0 - $1) }.max() ?? 0)
        }
        print("VALIDATION PARITY dpm-solver: worst trajectory |difference| \(worst)")
        XCTAssertLessThan(worst, 1e-4, "the sample trajectory matches the reference DPM-Solver++")
    }

    // MARK: UniPC (Wan's sampler)

    // Wan's released UniPCMultistepScheduler in its flow-prediction configuration, against diffusers' own,
    // over a fixed velocity sequence. The sigma schedule is exact and the sample trajectory is checked
    // step by step, so the predictor, the corrector, and the order warm-up are all covered.
    func testUniPCSchedulerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_UNIPC"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_UNIPC (run_reference.py unipc)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceSigmas = try XCTUnwrap(arrays["sigmas"]).asArray(Float.self)
        let initial = try XCTUnwrap(arrays["initial"])
        let velocities = try XCTUnwrap(arrays["velocities"])
        let trajectory = try XCTUnwrap(arrays["trajectory"])
        let steps = try XCTUnwrap(arrays["timesteps"]).asArray(Float.self).count

        var scheduler = NFKMLXUniPCScheduler(.wan)
        scheduler.setTimesteps(steps)
        let sigmaError = zip(scheduler.sigmas, referenceSigmas).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(sigmaError, 1e-4, "the sigma schedule matches the reference")

        var sample = initial
        var worst = 0.0
        for i in 0 ..< steps {
            sample = scheduler.step(velocity: velocities[i], sample: sample, index: i)
            eval(sample)
            let reference = trajectory[i].reshaped([-1]).asArray(Float.self).map(Double.init)
            let mine = sample.reshaped([-1]).asArray(Float.self).map(Double.init)
            worst = max(worst, zip(mine, reference).map { abs($0 - $1) }.max() ?? 0)
        }
        print("VALIDATION PARITY unipc: worst sigma \(sigmaError), worst trajectory |difference| \(worst)")
        XCTAssertLessThan(worst, 1e-4, "the sample trajectory matches the reference UniPC")
    }

    // MARK: Gemma 2 (SANA's text encoder)

    // The Gemma-2 text decoder at a tiny random configuration, against transformers' Gemma2Model. The
    // small sliding window makes the alternating sliding/full layers differ, so the soft-capped GQA, the
    // sandwich norms, and the (1+w) RMS are all covered. Module keys are the checkpoint's, no transpose.
    func testGemma2MatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA2"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_GEMMA2 (run_reference.py gemma2)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asType(.int32)
        let reference = try XCTUnwrap(arrays["output"])

        let net = NFKMLXGemma2Net(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(weights, to: net)

        let output = net(tokens); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma2: last hidden cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the last hidden state matches the reference Gemma2Model")
    }

    // MARK: umT5 (Wan's text encoder)

    // umT5 at a tiny random configuration, against transformers' UMT5EncoderModel. umT5 differs from plain
    // T5 in giving every layer its own relative-position bias, which this exercises; the module keys are
    // the checkpoint's (each block carries a bias table), no transpose.
    func testUMT5MatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_UMT5"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_UMT5 (run_reference.py umt5)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asType(.int32).reshaped([1, -1])
        let reference = try XCTUnwrap(arrays["output"])

        let net = NFKMLXT5Encoder.makeNet(.tinyUMT5)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(weights, to: net)

        let output = net(tokens); eval(output)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY umt5: text embedding cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the text embedding matches the reference umT5 encoder")
    }

    // MARK: The models validated by eye

    // These four ran end to end on real weights and looked right, which is exactly the evidence that
    // passed SAM and Depth Anything while both were missing their input normalization. Each runs through
    // its public backend, so the preprocessing is inside the comparison.

    func testU2NetMatchesTheReferenceSaliency() throws {
        try NFKMLXSupportLevels.skipIfRetired("u2net")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_U2NET")
        let backend = try NFKMLXU2Net.backend(variant: .full, weightsURL: weights("IK_VAL_U2NET"))
        let matte = grayValues(try pixels(from: backend, plate: inputTensor, key: NFKOutputMask))
        let reference = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)

        XCTAssertEqual(matte.count, reference.count, "same matte size as the reference")
        let similarity = cosine(matte, reference)
        let meanAbsolute = zip(matte, reference).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(matte.count)
        print("VALIDATION PARITY u2net: cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.9999, "the saliency matte matches the reference implementation")
        XCTAssertLessThan(meanAbsolute, 0.001, "and agrees pixelwise")
    }

    // HAT is SwinIR's successor: the same window self-attention with a channel-attention convolution
    // branch inside every block and an overlapping cross-attention block closing every group. The
    // record carries the two precomputed relative-position index tables, the first block, the first
    // group's overlapping attention, the first group, and the deep-feature trunk, so a mismatch says
    // which of the two attentions is wrong. The overlapping index is the one that can go wrong
    // silently: the reference's own arithmetic leaves negative entries that PyTorch reads from the end
    // of the table.
    func testHATMatchesTheReference() throws {
        try requireMLXRuntime()
        for (name, variant, weightsKey, parityKey) in [
            ("hat-l-x4", NFKMLXHATVariant.large, "IK_VAL_HAT_L", "IK_PARITY_HAT_L"),
            ("real-hat-gan-x4", .realWorld, "IK_VAL_REAL_HAT_GAN", "IK_PARITY_REAL_HAT_GAN"),
        ] {
            try checkHAT(name: name, variant: variant, weightsKey: weightsKey, parityKey: parityKey)
        }
    }

    private func checkHAT(name: String, variant: NFKMLXHATVariant,
                          weightsKey: String, parityKey: String) throws {
        guard let path = config[parityKey], FileManager.default.fileExists(atPath: path),
              let weightsPath = config[weightsKey], FileManager.default.fileExists(atPath: weightsPath) else {
            print("SKIP \(name): no \(parityKey)")
            return
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let net = NFKMLXHAT.makeNet(NFKMLXHAT.specs(for: variant).configuration)
        try NFKMLXHAT.loadWeights(into: net, from: URL(fileURLWithPath: weightsPath))

        // The index tables are recomputed here rather than loaded, so they are compared exactly.
        let group = net.layers[0]
        let selfIndex = group.residualGroup.blocks[0].attn.index.asArray(Int32.self)
        XCTAssertEqual(selfIndex, try XCTUnwrap(arrays["rpi_sa"]).reshaped([-1]).asArray(Int32.self),
                       "the window relative-position index matches the reference buffer")
        let overlapIndex = group.residualGroup.overlapAttention.index.asArray(Int32.self)
        let referenceOverlap = try XCTUnwrap(arrays["rpi_oca"]).reshaped([-1]).asArray(Int32.self)
        let table: Int32 = 39 * 39                              // (window 16 + overlap window 24 − 1)²
        let wrapped: [Int32] = referenceOverlap.map { entry in
            let remainder: Int32 = entry % table
            return remainder < 0 ? remainder + table : remainder
        }
        XCTAssertEqual(overlapIndex, wrapped,
                       "the overlapping relative-position index matches the reference buffer's wraparound")

        let plate = try XCTUnwrap(arrays["input_image"]).expandedDimensions(axis: 0).asType(.float32)
        let side = plate.dim(1)
        let geometry = net.configuration
        let window = geometry.windowSize
        let shallow = net.convFirst(plate - MLXArray([Float(0.4488), 0.4371, 0.4040]))
        let mask = NFKSwinOps.shiftMask(height: side, width: side, windowSize: window, shift: window / 2)
        let embedded = net.patchEmbed(shallow.reshaped([1, side * side, geometry.dimensions]))
        let block0 = group.residualGroup.blocks[0](embedded, height: side, width: side, mask: mask)
        var deep = block0
        for block in group.residualGroup.blocks.dropFirst() {
            deep = block(deep, height: side, width: side, mask: mask)
        }
        let ocab0 = group.residualGroup.overlapAttention(deep, height: side, width: side)
        let group0 = group(embedded, height: side, width: side, mask: mask)
        let features = net.features(shallow)
        let upscaled = net.upscale(plate)
        eval(shallow, block0, ocab0, group0, features, upscaled)

        for (seam, produced) in [("shallow", shallow), ("block0", block0), ("ocab0", ocab0),
                                 ("group0", group0), ("features", features), ("output", upscaled)] {
            let value = cosine(produced.reshaped([-1]).asArray(Float.self).map(Double.init),
                               try XCTUnwrap(arrays[seam]).reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY \(name): \(seam) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "\(name): the \(seam) seam matches the reference")
        }
    }

    // AdaIN is arbitrary style transfer: the normalized VGG encoder, the adaptive instance
    // normalization between the two feature maps, and the mirrored decoder. The record carries both
    // feature maps and the normalized features, so a mismatch says which of the three is wrong. The
    // unbiased variance in the reference's `calc_mean_std` is the seam that shows in `normalized`
    // while both feature maps still match.
    func testAdaINMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_ADAIN"], FileManager.default.fileExists(atPath: path),
              let encoderPath = config["IK_VAL_ADAIN_VGG"], let decoderPath = config["IK_VAL_ADAIN_DECODER"],
              FileManager.default.fileExists(atPath: encoderPath) else {
            throw XCTSkip("set IK_PARITY_ADAIN (run_reference.py adain), IK_VAL_ADAIN_VGG and IK_VAL_ADAIN_DECODER")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let content = try XCTUnwrap(arrays["input_image"]).expandedDimensions(axis: 0).asType(.float32)
        let style = try XCTUnwrap(arrays["style_image"]).expandedDimensions(axis: 0).asType(.float32)

        let net = NFKMLXAdaIN.makeNet()
        try NFKMLXAdaIN.loadEncoderWeights(into: net.encoder, from: URL(fileURLWithPath: encoderPath))
        try NFKMLXAdaIN.loadDecoderWeights(into: net.decoder, from: URL(fileURLWithPath: decoderPath))

        let contentFeatures = net.encoder.features(content)
        let styleFeatures = net.encoder.features(style)
        let normalized = NFKMLXAdaINNet.adaptiveInstanceNormalization(content: contentFeatures, style: styleFeatures)
        let decoded = net.decoder(normalized)
        eval(contentFeatures, styleFeatures, normalized, decoded)

        for (name, produced) in [("content_features", contentFeatures), ("style_features", styleFeatures),
                                 ("normalized", normalized), ("output", decoded)] {
            let value = cosine(produced.reshaped([-1]).asArray(Float.self).map(Double.init),
                               try XCTUnwrap(arrays[name]).reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY adain: \(name) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "the \(name) seam matches the reference")
        }
    }

    // MetaCLIP is CLIP's architecture on a re-curated training set, which is what makes it a weights
    // change rather than a port: the released tower loads through the same ViT-B/32 configuration and
    // the same key names. The reference is the same transformers `CLIPModel` path, pointed at
    // `facebook/metaclip-b32-400m`, whose tensors are bitwise the authors' own release.
    func testMetaCLIPMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_METACLIP_B32"], FileManager.default.fileExists(atPath: path),
              let weightsPath = config["IK_VAL_METACLIP_B32"], FileManager.default.fileExists(atPath: weightsPath) else {
            throw XCTSkip("set IK_PARITY_METACLIP_B32 (run_reference.py clip with IK_CLIP_REPO) and IK_VAL_METACLIP_B32")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let plate = try XCTUnwrap(arrays["input_image"])
        // Through the public factory, so the port's own preprocessing is inside the comparison.
        let backend = try NFKMLXCLIP.backend(variant: .vitB32, weightsURL: URL(fileURLWithPath: weightsPath))
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: try image(from: plate)]))
        let ours = try XCTUnwrap(result.embedding).map(\.doubleValue)
        let reference = try XCTUnwrap(arrays["output"]).asArray(Float.self).map(Double.init)

        XCTAssertEqual(ours.count, reference.count, "same embedding width as the reference")
        let value = cosine(ours, reference)
        print("VALIDATION PARITY metaclip-b32-400m: image embedding cosine \(value)")
        XCTAssertGreaterThan(value, 0.99, "the MetaCLIP tower matches the reference embedding")
    }

    // IS-Net (DIS) is U²-Net's successor by the same authors: the same Residual U-blocks behind a
    // stride-2 stem, wider stages, and six separate side maps with no fusion convolution. The record
    // carries the stem and the deepest encoder stage beside the five coarser side maps, so a mismatch
    // localizes to the stem, the encoder, or the decoder rather than to "the network".
    func testISNetMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_ISNET"], FileManager.default.fileExists(atPath: path),
              let weightsPath = config["IK_VAL_ISNET"], FileManager.default.fileExists(atPath: weightsPath) else {
            throw XCTSkip("set IK_PARITY_ISNET (run_reference.py isnet --checkpoint isnet-general-use.pth) and IK_VAL_ISNET")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let plate = try XCTUnwrap(arrays["input_image"]).expandedDimensions(axis: 0).asType(.float32)

        let net = NFKMLXISNet.makeNet()
        try NFKMLXISNet.loadWeights(into: net, from: URL(fileURLWithPath: weightsPath))

        // The reference normalizes with mean 0.5 and unit standard deviation.
        let normalized = plate - 0.5
        let pool = MaxPool2d(kernelSize: 2, stride: 2)
        let stem = net.convIn(normalized)
        let stage1 = net.stage1(stem)
        var deep = stage1
        for stage in [net.stage2, net.stage3, net.stage4, net.stage5, net.stage6] {
            deep = stage(pool(deep))
        }
        let sides = net.sides(normalized)
        eval(stem, stage1, deep)
        eval(sides)

        for (name, produced) in [("stem", stem), ("stage1", stage1), ("stage6", deep)] {
            let value = cosine(produced.reshaped([-1]).asArray(Float.self).map(Double.init),
                               try XCTUnwrap(arrays[name]).reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY isnet: \(name) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "the \(name) seam matches the reference")
        }

        for index in 0 ..< 6 {
            let key = index == 0 ? "output" : "side\(index + 1)"
            let value = cosine(sides[index].reshaped([-1]).asArray(Float.self).map(Double.init),
                               try XCTUnwrap(arrays[key]).reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY isnet: side\(index + 1) cosine \(value)")
            XCTAssertGreaterThan(value, 0.9999, "side map \(index + 1) matches the reference")
        }
    }

    // The colorized image goes through two stages that can each be wrong on their own: the network's ab
    // prediction and the Lab round trip that recombines it with the original lightness. The record
    // carries the reference's ab, so a mismatch says which.
    func testColorizerMatchesTheReferenceColorization() throws {
        try NFKMLXSupportLevels.skipIfRetired("colorizer-eccv16")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_COLORIZER")
        let arrays = try loadArrays(url: URL(fileURLWithPath: config["IK_PARITY_COLORIZER"]!))
        let net = NFKMLXColorizer.makeNet()
        try NFKMLXColorizer.loadWeights(into: net, from: weights("IK_VAL_COLORIZER"))

        if let referenceAb = arrays["ab"] {
            let ours = net.abPrediction(inputTensor)
            eval(ours)
            let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = referenceAb.reshaped([-1]).asArray(Float.self).map(Double.init)
            let abSimilarity = cosine(mine, theirs)
            print("VALIDATION PARITY colorizer: ab cosine \(abSimilarity)")
            XCTAssertGreaterThan(abSimilarity, 0.99, "the network's ab prediction matches the reference")
        }

        let backend = try NFKMLXColorizer.backend(weightsURL: weights("IK_VAL_COLORIZER"))
        let ours = rgbValues(try pixels(from: backend, plate: inputTensor))
        let reference = referenceOutput.reshaped([-1]).asArray(Float.self).map { Double(max(0, min(1, $0))) }
        let similarity = cosine(ours, reference)
        let meanAbsolute = zip(ours, reference).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(ours.count)
        print("VALIDATION PARITY colorizer: cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.99, "the colorized image matches the reference implementation")
        XCTAssertLessThan(meanAbsolute, 0.02, "and agrees pixelwise")
    }

    func testZeroDCEMatchesTheReferenceEnhancement() throws {
        try NFKMLXSupportLevels.skipIfRetired("zero-dce")
        try requireMLXRuntime()
        try assertImageParity("IK_PARITY_ZERODCE", model: "zero-dce") {
            try NFKMLXZeroDCE.backend(weightsURL: self.weights("IK_VAL_ZERODCE"))
        }
    }

    func testStyleTransferMatchesTheReferenceStylization() throws {
        try requireMLXRuntime()
        try assertImageParity("IK_PARITY_STYLE", model: "style-transfer") {
            try NFKMLXStyleTransfer.backend(weightsURL: self.weights("IK_VAL_STYLE"))
        }
    }

    func testRealESRGANMatchesTheReferenceUpscale() throws {
        try requireMLXRuntime()
        try assertImageParity("IK_PARITY_REALESRGAN", model: "real-esrgan") {
            try NFKMLXRealESRGAN.backend(variant: .x4, weightsURL: self.weights("IK_VAL_REALESRGAN"))
        }
    }

    /// Scores an image-to-image model's public output against its reference record.
    private func assertImageParity(_ key: String, model: String,
                                   build: () throws -> any NFKInferenceBackend) throws {
        let (inputTensor, referenceOutput) = try record(key)
        let ours = rgbValues(try pixels(from: build(), plate: inputTensor))
        let reference = referenceOutput.reshaped([-1]).asArray(Float.self)
            .map { Double(max(0, min(1, $0))) }                       // the port clamps before it writes

        XCTAssertEqual(ours.count, reference.count, "same output size as the reference")
        let similarity = cosine(ours, reference)
        let meanAbsolute = zip(ours, reference).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(ours.count)
        print("VALIDATION PARITY \(model): cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.99, "\(model) matches the reference implementation")
        XCTAssertLessThan(meanAbsolute, 0.02, "and agrees pixelwise")
    }

    // MARK: DeepLab

    // Segmentation logits at the head's native stride-8 resolution, against torchvision's own model.
    // Comparing before the argmax keeps the check sensitive — a label map hides every difference too
    // small to flip a pixel's winner.
    func testDeepLabMatchesTheReferenceLogits() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_DEEPLAB")
        let net = NFKMLXDeepLab.makeNet()
        try NFKMLXDeepLab.loadWeights(into: net, from: weights("IK_VAL_DEEPLAB"))

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let ours = net.logits(NFKMLXDeepLabNet.normalized(inputTensor).reshaped([1, height, width, 3]))
        eval(ours)

        XCTAssertEqual(Array(ours.shape.dropFirst()), referenceOutput.shape, "same logit grid as the reference")
        let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)

        let classes = referenceOutput.shape[2]
        let ourLabels = ours.reshaped([-1, classes]).argMax(axis: -1).asArray(Int32.self)
        let referenceLabels = referenceOutput.reshaped([-1, classes]).argMax(axis: -1).asArray(Int32.self)
        let matching: Int = zip(ourLabels, referenceLabels).filter { (ours: Int32, reference: Int32) -> Bool in ours == reference }.count
        let agreement = Double(matching) / Double(ourLabels.count)
        print("VALIDATION PARITY deeplab: logit cosine \(similarity), label agreement \(agreement)")
        XCTAssertGreaterThan(similarity, 0.99, "the class logits match the reference implementation")
        XCTAssertGreaterThan(agreement, 0.99, "and the predicted labels agree")
    }

    // MARK: Robust Video Matting

    // The matte against PeterL1n's own MattingNetwork, on the released rvm_mobilenetv3 weights. The
    // full-resolution pass measures the encoder, LR-ASPP, and recurrent decoder; the downsampled pass
    // routes through the deep-guided-filter refiner the first pass never touches, so both halves of
    // the model are scored rather than one hiding behind the other.
    func testRVMMatchesTheReferenceMatte() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceAlpha) = try record("IK_PARITY_RVM")
        guard let path = config["IK_PARITY_RVM"] else { throw XCTSkip("set IK_PARITY_RVM") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))

        let net = NFKMLXRVMNet()
        try NFKMLXRVM.loadWeights(into: net, from: weights("IK_VAL_RVM"))
        net.train(false)

        let frame = inputTensor.reshaped([1, inputTensor.shape[0], inputTensor.shape[1], 3])
        let (foreground, alpha, _) = net.forward(frame, state: NFKMLXRVMNet.initialState)
        eval(foreground, alpha)

        let mine = alpha.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceAlpha.reshaped([-1]).asArray(Float.self).map(Double.init)
        XCTAssertEqual(mine.count, theirs.count, "same matte size as the reference")
        let similarity = cosine(mine, theirs)
        let error = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
        print("VALIDATION PARITY rvm: alpha cosine \(similarity), mean |difference| \(error)")
        XCTAssertGreaterThan(similarity, 0.99, "the alpha matches the reference implementation")
        XCTAssertLessThan(error, 0.05, "and agrees pointwise, not just in shape")

        if let referenceForeground = arrays["foreground"] {
            let foregroundSimilarity = cosine(foreground.reshaped([-1]).asArray(Float.self).map(Double.init),
                                              referenceForeground.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY rvm: foreground cosine \(foregroundSimilarity)")
            XCTAssertGreaterThan(foregroundSimilarity, 0.99, "the composited foreground matches too")
        }

        if let refinedAlpha = arrays["alpha_downsampled"] {
            let (_, halfAlpha, _) = net.forward(frame, state: NFKMLXRVMNet.initialState, downsampleRatio: 0.5)
            eval(halfAlpha)
            let refinedSimilarity = cosine(halfAlpha.reshaped([-1]).asArray(Float.self).map(Double.init),
                                           refinedAlpha.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY rvm: refined (downsample 0.5) alpha cosine \(refinedSimilarity)")
            XCTAssertGreaterThan(refinedSimilarity, 0.99, "the guided-filter pass matches as well")
        }
    }

    // MARK: CodeFormer

    // The restored face against sczhou/CodeFormer's own architecture on the released codeformer.pth,
    // at the real inference settings (fidelity 0.5, AdaIN on). The code-prediction logits are scored
    // first: they are the continuous seam that localizes a mismatch to encoder+transformer vs
    // generator, and they are robust to argmax near-ties the final image is not.
    func testCodeFormerMatchesTheReferenceRestoration() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_CODEFORMER")
        guard let path = config["IK_PARITY_CODEFORMER"] else { throw XCTSkip("set IK_PARITY_CODEFORMER") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))

        let net = NFKMLXCodeFormerNet(.base)
        try NFKMLXCodeFormer.loadWeights(into: net, from: weights("IK_VAL_CODEFORMER"))
        net.train(false)

        if let referenceLogits = arrays["logits"] {
            var latent = inputTensor.reshaped([1, inputTensor.shape[0], inputTensor.shape[1], 3]) * 2 - 1
            for block in net.encoder.blocks {
                latent = block(latent)
            }
            let logits = net.codeLogits(latent)
            eval(logits)
            let logitSimilarity = cosine(logits.reshaped([-1]).asArray(Float.self).map(Double.init),
                                         referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init))
            let ourIndices = logits.argMax(axis: -1).asArray(Int32.self)
            let referenceIndices = referenceLogits.argMax(axis: -1).asArray(Int32.self)
            let matching: Int = zip(ourIndices, referenceIndices).filter { (ours: Int32, reference: Int32) -> Bool in ours == reference }.count
            let agreement = Double(matching) / Double(ourIndices.count)
            print("VALIDATION PARITY codeformer: logit cosine \(logitSimilarity), code agreement \(agreement)")
            XCTAssertGreaterThan(logitSimilarity, 0.99, "the code logits match the reference implementation")
            XCTAssertGreaterThan(agreement, 0.99, "and the predicted codes agree")
        }

        let restored = net.restore(inputTensor)
        eval(restored)
        XCTAssertEqual(restored.shape, referenceOutput.shape, "same restored size as the reference")
        let mine = restored.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        let error = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
        print("VALIDATION PARITY codeformer: restored cosine \(similarity), mean |difference| \(error)")
        XCTAssertGreaterThan(similarity, 0.99, "the restored face matches the reference implementation")
        XCTAssertLessThan(error, 0.05, "and agrees pointwise, not just in shape")

        // The public backend path as a consumer runs it: the CGImage bridge, the factory's fidelity,
        // and the output conversion are all outside the network, so scoring the net alone would leave
        // them unverified.
        try assertImageParity("IK_PARITY_CODEFORMER", model: "codeformer backend") {
            try NFKMLXCodeFormer.backend(weightsURL: weights("IK_VAL_CODEFORMER"))
        }
    }

    // MARK: YOLO

    // The pre-suppression prediction tensor against ultralytics' own YOLOv8n: box centers and sizes in
    // pixels plus class probabilities for all 8400 anchors. Comparing before thresholding and NMS
    // keeps the check sensitive — a wrong DFL decode or anchor grid cannot hide behind a lucky
    // suppression. The boxes and the class probabilities are scored separately because their scales
    // differ by orders of magnitude.
    func testYOLOMatchesTheReferencePredictions() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_YOLO")

        let net = NFKMLXYOLONet(.base)
        try NFKMLXYOLO.loadWeights(into: net, from: weights("IK_VAL_YOLO"))
        net.train(false)

        let ours = net.predictions(inputTensor)
        eval(ours)
        XCTAssertEqual(ours.shape, referenceOutput.shape, "same anchor count and row width as the reference")

        let ourBoxes = ours[0..., 0 ..< 4].reshaped([-1]).asArray(Float.self).map(Double.init)
        let referenceBoxes = referenceOutput[0..., 0 ..< 4].reshaped([-1]).asArray(Float.self).map(Double.init)
        let boxSimilarity = cosine(ourBoxes, referenceBoxes)
        let ourClasses = ours[0..., 4...].reshaped([-1]).asArray(Float.self).map(Double.init)
        let referenceClasses = referenceOutput[0..., 4...].reshaped([-1]).asArray(Float.self).map(Double.init)
        let classSimilarity = cosine(ourClasses, referenceClasses)
        print("VALIDATION PARITY yolo: box cosine \(boxSimilarity), class cosine \(classSimilarity)")
        XCTAssertGreaterThan(boxSimilarity, 0.99, "the decoded boxes match the reference implementation")
        XCTAssertGreaterThan(classSimilarity, 0.99, "and so do the class probabilities")

        // The best anchor's class must agree — the number a consumer actually sees.
        let ourBest = ourClasses.enumerated().max { $0.element < $1.element }!
        let referenceBest = referenceClasses.enumerated().max { $0.element < $1.element }!
        XCTAssertEqual(ourBest.offset % 80, referenceBest.offset % 80, "same top class")
        XCTAssertEqual(ourBest.offset / 80, referenceBest.offset / 80, "at the same anchor")
    }

    // Detections on a NON-SQUARE frame, through the public backend, against ultralytics' own
    // `predict`. The square-plate record above cannot see this path at all: letterboxing is an
    // identity there, so the aspect-preserving scale, the gray padding to a stride multiple, and the
    // mapping back to the caller's own coordinates are only exercised here.
    func testYOLOMatchesTheReferenceDetectionsOnANonSquareFrame() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_YOLO_DETECTIONS"] else { throw XCTSkip("set IK_PARITY_YOLO_DETECTIONS") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let plate = try XCTUnwrap(arrays["plate"])                        // [H, W, 3], 16:9
        let referenceBoxes = try XCTUnwrap(arrays["output"])              // [detections, 4] xyxy normalized
        let referenceClasses = try XCTUnwrap(arrays["classes"]).asArray(Int32.self)

        let backend = try NFKMLXYOLO.backend(weightsURL: weights("IK_VAL_YOLO"), labels: nil)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: try image(from: plate)]))
        let ours = try XCTUnwrap(result.detections)

        XCTAssertEqual(ours.count, referenceClasses.count, "same number of surviving detections")
        let theirs = referenceBoxes.asArray(Float.self)
        var worstOverlap = 1.0
        for (index, detection) in ours.enumerated() where index < referenceClasses.count {
            XCTAssertEqual(Int32(detection.classIndex), referenceClasses[index],
                           "detection \(index) is the same class as the reference's")
            let reference = CGRect(x: CGFloat(theirs[index * 4]), y: CGFloat(theirs[index * 4 + 1]),
                                   width: CGFloat(theirs[index * 4 + 2] - theirs[index * 4]),
                                   height: CGFloat(theirs[index * 4 + 3] - theirs[index * 4 + 1]))
            worstOverlap = min(worstOverlap,
                               Double(NFKMLXYOLONet.intersectionOverUnion(detection.boundingBox, reference)))
        }
        print("VALIDATION PARITY yolo (non-square): \(ours.count) detections, worst box IoU \(worstOverlap)")
        XCTAssertGreaterThan(worstOverlap, 0.98, "every box lands where the reference put it")
    }

    // MARK: RIFE

    // Frame interpolation against the released HDv3 IFNet. The module previously implemented a
    // superseded IFBlock — a flat eight-convolution trunk with one residual and a single combined
    // head — which no released checkpoint fits; this scores the rewrite against the real weights.
    func testRIFEMatchesTheReferenceInterpolation() throws {
        try NFKMLXSupportLevels.skipIfRetired("rife")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_RIFE")
        guard let path = config["IK_PARITY_RIFE"] else { throw XCTSkip("set IK_PARITY_RIFE") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let second = try XCTUnwrap(arrays["frame1"])

        let net = NFKMLXRIFE.makeNet()
        try NFKMLXRIFE.loadWeights(into: net, from: weights("IK_VAL_RIFE"))

        let ours = net.interpolate(inputTensor, second)
        eval(ours)
        XCTAssertEqual(ours.shape, referenceOutput.shape, "same frame size as the reference")
        let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        let error = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
        print("VALIDATION PARITY rife: interpolated cosine \(similarity), mean |difference| \(error)")
        XCTAssertGreaterThan(similarity, 0.99, "the interpolated frame matches the reference implementation")
        XCTAssertLessThan(error, 0.02, "and agrees pixelwise, not just in shape")

        // The public path a consumer actually calls: two CGImages in under the frame keys, one out
        // under NFKOutputImage. The tensor backend's bridging and port wiring sit outside the network,
        // so scoring `interpolate` alone leaves them unmeasured.
        let backend = try NFKMLXRIFE.backend(weightsURL: weights("IK_VAL_RIFE"))
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [
            NFKMLXRIFE.frame0Key: try image(from: inputTensor),
            NFKMLXRIFE.frame1Key: try image(from: second),
        ]))
        let throughBackend = rgbValues(try XCTUnwrap(result.output(forKey: NFKOutputImage).map { $0 as! CGImage }))
        let referencePixels = referenceOutput.reshaped([-1]).asArray(Float.self).map { Double(max(0, min(1, $0))) }
        XCTAssertEqual(throughBackend.count, referencePixels.count, "same frame size through the backend")
        let backendSimilarity = cosine(throughBackend, referencePixels)
        let backendError = zip(throughBackend, referencePixels).map { abs($0 - $1) }.reduce(0, +) / Double(throughBackend.count)
        print("VALIDATION PARITY rife backend: cosine \(backendSimilarity), mean |difference| \(backendError)")
        XCTAssertGreaterThan(backendSimilarity, 0.99, "the backend path matches the reference too")
        XCTAssertLessThan(backendError, 0.02, "within the 8-bit bridge's rounding")
    }

    // A frame whose sides are not a multiple of 32 takes the padding path: RIFE edge-pads up to the
    // coarsest scale's stride and crops back. The parity plate is 256 — a multiple — so the main
    // record cannot speak for an arbitrary frame size.
    func testRIFEMatchesTheReferenceOnAFrameThatNeedsPadding() throws {
        try NFKMLXSupportLevels.skipIfRetired("rife")
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RIFE_ODD"] else { throw XCTSkip("set IK_PARITY_RIFE_ODD") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let first = try XCTUnwrap(arrays["input_image"])
        let second = try XCTUnwrap(arrays["frame1"])
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXRIFE.makeNet()
        try NFKMLXRIFE.loadWeights(into: net, from: weights("IK_VAL_RIFE"))
        let ours = net.interpolate(first, second)
        eval(ours)
        XCTAssertEqual(ours.shape, referenceOutput.shape, "cropped back to the frame it was given")
        let similarity = cosine(ours.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY rife (needs padding): cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the pad-and-crop path matches the reference")
    }

    // MARK: Shipped variants
    //
    // Each of these shares its code with a variant already at parity and differs only in a preset, so
    // the risk is a wrong preset rather than wrong arithmetic — which is exactly what a checkpoint
    // load plus a reference comparison catches.

    // Depth Anything's Base encoder: the same code as Small at a different width and depth, so what
    // this really checks is that the preset matches the release it claims to.
    func testDepthAnythingBaseMatchesTheReferenceMap() throws {
        try NFKMLXSupportLevels.skipIfRetired("depth-anything-v2-base")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_DEPTH_BASE")
        let backend = try NFKMLXDepthAnything.backend(variant: .base, weightsURL: weights("IK_VAL_DEPTH_BASE"))
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: try image(from: inputTensor)]))
        let ours = grayValues(try XCTUnwrap(result.output(forKey: NFKOutputImage).map { $0 as! CGImage }))
        let reference = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)

        XCTAssertEqual(ours.count, reference.count, "same map size as the reference")
        let similarity = cosine(ours, reference)
        let meanAbsolute = zip(ours, reference).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(ours.count)
        print("VALIDATION PARITY depth-base: cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.99, "the Base preset matches the released Base model")
        XCTAssertLessThan(meanAbsolute, 0.05, "and agrees pointwise")
    }

    // YOLOv8s: the same depth as the nano model at twice the width. The releases scale by two
    // independent multiples, so a size is only right if both were read correctly.
    func testYOLOSmallMatchesTheReferencePredictions() throws {
        try NFKMLXSupportLevels.skipIfRetired("yolov8s")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_YOLO_SMALL")

        let net = NFKMLXYOLONet(.small)
        try NFKMLXYOLO.loadWeights(into: net, from: weights("IK_VAL_YOLO_SMALL"))
        net.train(false)

        let ours = net.predictions(inputTensor)
        eval(ours)
        XCTAssertEqual(ours.shape, referenceOutput.shape, "same anchor count and row width as the reference")
        let boxSimilarity = cosine(ours[0..., 0 ..< 4].reshaped([-1]).asArray(Float.self).map(Double.init),
                                   referenceOutput[0..., 0 ..< 4].reshaped([-1]).asArray(Float.self).map(Double.init))
        let classSimilarity = cosine(ours[0..., 4...].reshaped([-1]).asArray(Float.self).map(Double.init),
                                     referenceOutput[0..., 4...].reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY yolo-s: box cosine \(boxSimilarity), class cosine \(classSimilarity)")
        XCTAssertGreaterThan(boxSimilarity, 0.99, "the decoded boxes match the released small model")
        XCTAssertGreaterThan(classSimilarity, 0.99, "and so do the class probabilities")
    }

    // NAFNet's REDS release: the GoPro block distribution at twice the width, so it separates a wrong
    // width from a wrong block layout — the two ways a preset can be wrong.
    func testNAFNetREDSMatchesTheReferenceRestoration() throws {
        try requireMLXRuntime()
        try assertImageParity("IK_PARITY_NAFNET_REDS", model: "nafnet reds") {
            try NFKMLXNAFNet.backend(variant: .reds, weightsURL: weights("IK_VAL_NAFNET_REDS"))
        }
    }

    // YOLOv8m is the first size where BOTH multiples change: wider stages and deeper C2f repeats.
    func testYOLOMediumMatchesTheReferencePredictions() throws {
        try NFKMLXSupportLevels.skipIfRetired("yolov8m")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_YOLO_MEDIUM")

        let net = NFKMLXYOLONet(.medium)
        try NFKMLXYOLO.loadWeights(into: net, from: weights("IK_VAL_YOLO_MEDIUM"))
        net.train(false)

        let ours = net.predictions(inputTensor)
        eval(ours)
        XCTAssertEqual(ours.shape, referenceOutput.shape, "same anchor count and row width as the reference")
        let boxSimilarity = cosine(ours[0..., 0 ..< 4].reshaped([-1]).asArray(Float.self).map(Double.init),
                                   referenceOutput[0..., 0 ..< 4].reshaped([-1]).asArray(Float.self).map(Double.init))
        let classSimilarity = cosine(ours[0..., 4...].reshaped([-1]).asArray(Float.self).map(Double.init),
                                     referenceOutput[0..., 4...].reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY yolo-m: box cosine \(boxSimilarity), class cosine \(classSimilarity)")
        XCTAssertGreaterThan(boxSimilarity, 0.99, "the decoded boxes match the released medium model")
        XCTAssertGreaterThan(classSimilarity, 0.99, "and so do the class probabilities")
    }

    // Depth Anything's Large encoder — the deepest released size, and the last unmeasured preset.
    func testDepthAnythingLargeMatchesTheReferenceMap() throws {
        try NFKMLXSupportLevels.skipIfRetired("depth-anything-v2-large")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_DEPTH_LARGE")
        let backend = try NFKMLXDepthAnything.backend(variant: .large, weightsURL: weights("IK_VAL_DEPTH_LARGE"))
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: try image(from: inputTensor)]))
        let ours = grayValues(try XCTUnwrap(result.output(forKey: NFKOutputImage).map { $0 as! CGImage }))
        let reference = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)

        XCTAssertEqual(ours.count, reference.count, "same map size as the reference")
        let similarity = cosine(ours, reference)
        let meanAbsolute = zip(ours, reference).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(ours.count)
        print("VALIDATION PARITY depth-large: cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.99, "the Large preset matches the released Large model")
        XCTAssertLessThan(meanAbsolute, 0.05, "and agrees pointwise")
    }

    // NAFNet's GoPro deblurrer: the same width as the SIDD denoiser, but twenty-eight of its blocks
    // sit in the last encoder stage rather than the middle. A checkpoint only fits the geometry it was
    // trained as, so this is the check that the preset describes the release.
    func testNAFNetGoProMatchesTheReferenceRestoration() throws {
        try requireMLXRuntime()
        try assertImageParity("IK_PARITY_NAFNET_GOPRO", model: "nafnet gopro") {
            try NFKMLXNAFNet.backend(variant: .goPro, weightsURL: weights("IK_VAL_NAFNET_GOPRO"))
        }
    }

    // Real-ESRGAN's anime release is a six-block generator where the general one has twenty-three.
    func testRealESRGANAnimeMatchesTheReferenceUpscale() throws {
        try requireMLXRuntime()
        try assertImageParity("IK_PARITY_REALESRGAN_ANIME", model: "real-esrgan anime") {
            try NFKMLXRealESRGAN.backend(variant: .anime, weightsURL: weights("IK_VAL_REALESRGAN_ANIME"))
        }
    }

    // `u2netp` is the light saliency network — a separate class in the reference, not a configuration.
    func testU2NetLightMatchesTheReferenceSaliency() throws {
        try NFKMLXSupportLevels.skipIfRetired("u2netp")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_U2NETP")
        let backend = try NFKMLXU2Net.backend(variant: .light, weightsURL: weights("IK_VAL_U2NETP"))
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: try image(from: inputTensor)]))
        let ours = grayValues(try XCTUnwrap(result.output(forKey: NFKOutputMask).map { $0 as! CGImage }))
        let reference = referenceOutput.reshaped([-1]).asArray(Float.self).map { Double(max(0, min(1, $0))) }

        XCTAssertEqual(ours.count, reference.count, "same saliency map size as the reference")
        let similarity = cosine(ours, reference)
        print("VALIDATION PARITY u2netp: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the light network matches the reference implementation")
    }

    // MARK: HiFi-GAN vocoder

    // The first REAL weights on the TTS chain: the released UNIVERSAL_V1 generator, whose geometry is
    // this port's default configuration. The reference fuses its weight normalization before running
    // (`remove_weight_norm`), which is the arithmetic the converter bakes in; the input is a
    // deterministic synthetic mel, because a vocoder is a pure function of its mel and nothing about
    // speech needs assuming.
    func testHiFiGANUniversalMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_HIFIGAN"] else {
            throw XCTSkip("set IK_PARITY_HIFIGAN (run_reference.py hifigan)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let mel = try XCTUnwrap(arrays["mel"])                     // [bins, frames]
        let reference = try XCTUnwrap(arrays["output"]).asArray(Float.self).map(Double.init)

        let net = NFKMLXHiFiGANNet(NFKMLXHiFiGANConfiguration())
        try NFKMLXHiFiGAN.loadWeights(into: net, from: weights("IK_VAL_HIFIGAN"))

        let wave = net.waveform(mel.transposed(1, 0).expandedDimensions(axis: 0))
        eval(wave)
        let ours = wave.reshaped([-1]).asArray(Float.self).map(Double.init)
        XCTAssertEqual(ours.count, reference.count, "same sample count: frames × hop")
        let similarity = cosine(ours, reference)
        print("VALIDATION PARITY hifigan-universal: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the vocoder matches the reference implementation")
    }

    // MARK: MiniMax Music 3 vocoder

    // The Flow-VAE decoder against diffusers' own MiniMaxMusic3Vocoder on the released checkpoint.
    // A vocoder is a pure function of its latent, so its parity is measured on its own; the input is
    // the record's own deterministic standard-normal latent. The reference computes its weight norm as
    // a parametrization at run time, which is the fusion the Swift loader bakes in at load.
    func testMusic3VocoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_MUSIC3_VOCODER"] else {
            throw XCTSkip("set IK_PARITY_MUSIC3_VOCODER (run_reference.py music_vocoder)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latents = try XCTUnwrap(arrays["latents"])              // [128, T], the reference's NCL
        let reference = try XCTUnwrap(arrays["output"])             // [2, samples]

        let net = NFKMLXMusic3.makeVocoder()
        try NFKMLXMusic3.loadVocoderWeights(into: net, from: weights("IK_VAL_MUSIC3_VOCODER"))

        let wave = net.waveform(latents.transposed(1, 0).expandedDimensions(axis: 0))
        eval(wave)
        XCTAssertEqual(wave.shape, [1, latents.shape[1] * 512, 2], "hop 512, stereo")

        let ours = wave[0].transposed(1, 0).reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        XCTAssertEqual(ours.count, theirs.count)
        let similarity = cosine(ours, theirs)
        let worst = zip(ours, theirs).map { abs($0 - $1) }.max() ?? 1
        print("VALIDATION PARITY music3-vocoder: cosine \(similarity), worst |difference| \(worst)")
        XCTAssertGreaterThan(similarity, 0.9999, "the vocoder matches the reference implementation")
    }

    // Stage 2a: the RVQ depth decoder against diffusers' own MiniMaxMusic3RVQDepthDecoder. The
    // record covers every parameter family — the causal transformer forward, all seven codebook
    // heads, the shared projection, and the offset-packed residual embedding table — because the
    // pipeline reads them through different paths and a forward alone touches only the first.
    func testMusic3DepthDecoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_MUSIC3_DEPTH"] else {
            throw XCTSkip("set IK_PARITY_MUSIC3_DEPTH (run_reference.py music_depth)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let net = NFKMLXMusic3.makeDepthDecoder()
        try NFKMLXMusic3.loadDepthWeights(into: net, from: weights("IK_VAL_MUSIC3_DEPTH"))

        func check(_ name: String, _ mine: MLXArray, _ referenceKey: String, floor: Double = 0.9999) throws {
            let reference = try XCTUnwrap(arrays[referenceKey])
            XCTAssertEqual(mine.shape, reference.shape, "\(name) shape")
            eval(mine)
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY music3-depth \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, floor, "\(name) matches the reference")
        }

        let hidden = net.hiddenStates(try XCTUnwrap(arrays["inputs_embeds"]))
        try check("hidden", hidden, "output")
        let lastStep = hidden[0..., hidden.shape[1] - 1]
        let heads = stacked(net.audioHeads.map { $0(lastStep) })
        try check("heads", heads, "head_logits")
        try check("projection", net.projection(try XCTUnwrap(arrays["projection_input"])), "projected")
        let ids = try XCTUnwrap(arrays["embedding_ids"])
        try check("embedding", net.audioEmbeddings(ids), "embedded")
    }

    // Stage 2b: the condition encoder against diffusers' own MiniMaxMusic3ConditionEncoder — the
    // learned softmax blend of the 8 per-codebook hidden states, the scalar gain, the 3-wide
    // projection, and the exact nearest-neighbor resample onto the latent timeline (13 frames → 44).
    func testMusic3ConditionEncoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_MUSIC3_CONDITION"] else {
            throw XCTSkip("set IK_PARITY_MUSIC3_CONDITION (run_reference.py music_condition)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let hidden = try XCTUnwrap(arrays["hidden_states"])         // [frames, 8·4096]
        let reference = try XCTUnwrap(arrays["output"])             // [latents, 2048]

        let net = NFKMLXMusic3.makeConditionEncoder()
        try NFKMLXMusic3.loadConditionWeights(into: net, from: weights("IK_VAL_MUSIC3_CONDITION"))

        let condition = net.condition(hidden.expandedDimensions(axis: 0))
        eval(condition)
        XCTAssertEqual(condition.shape, [1, reference.shape[0], reference.shape[1]],
                       "the resample lands on the reference's latent count")
        let similarity = cosine(condition.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY music3-condition: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the condition encoder matches the reference")
    }

    // Stage 3: the flow-matching DiT against diffusers' own MiniMaxMusic3Transformer1DModel on the
    // released transformer (float32, sharded). Velocities at three timesteps pin the Fourier
    // timestep token, and the zero-condition branch pins the CFG path's unconditional forward.
    func testMusic3DiTMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_MUSIC3_DIT"] else {
            throw XCTSkip("set IK_PARITY_MUSIC3_DIT (run_reference.py music_dit)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latents = try XCTUnwrap(arrays["latents"]).transposed(1, 0).expandedDimensions(axis: 0)
        let condition = try XCTUnwrap(arrays["condition"]).expandedDimensions(axis: 0)

        let net = NFKMLXMusic3.makeDiT()
        try NFKMLXMusic3.loadDiTWeights(into: net, from: weights("IK_VAL_MUSIC3_DIT"))

        let cases: [(String, Float, MLXArray)] = [
            ("t0", 0, condition), ("tmid", 0.5, condition), ("tlate", 1 - 1.0 / 30, condition),
            ("unconditional", 0.5, MLXArray.zeros(condition.shape)),
        ]
        for (name, timestep, conditioning) in cases {
            let reference = try XCTUnwrap(arrays["velocity_\(name)"])       // [128, L]
            let velocity = net.velocity(latents: latents, timestep: MLXArray([timestep]),
                                        condition: conditioning)
            eval(velocity)
            let similarity = cosine(
                velocity[0].transposed(1, 0).reshaped([-1]).asArray(Float.self).map(Double.init),
                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY music3-dit \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "the \(name) velocity matches the reference")
        }
    }

    // Stage 4: the autoregressive stage — the released Qwen3-8B and the depth decoder together,
    // teacher-forced with the reference's own sampled codes so the comparison measures the networks
    // rather than two random streams. Both sides run bf16: the model does not fit this machine at
    // float32. Covered seams: the prompt prefill's last hidden, the first step's raw logits (the
    // head) and guided band (the CFG + top-k-gate arithmetic), and the fused per-frame hidden
    // states that condition synthesis — the cache and the depth interleave live in that last one.
    func testMusic3AutoregressiveStageMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_MUSIC3_AR"] else {
            throw XCTSkip("set IK_PARITY_MUSIC3_AR (run_reference.py music_ar)")
        }
        let languageDirectory = try weights("IK_VAL_MUSIC3_LM")
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let textIDs = try XCTUnwrap(arrays["text_ids"])
        let forcedFrames = try XCTUnwrap(arrays["codes"]).asArray(Int32.self)
        let codebooks = 8
        let frames = (0 ..< forcedFrames.count / codebooks).map { frame in
            (0 ..< codebooks).map { Int(forcedFrames[frame * codebooks + $0]) }
        }

        let configuration = try NFKMLXLanguage.configuration(
            fromHuggingFace: languageDirectory.appendingPathComponent("config.json"))
        let languageModel = NFKMLXLanguage.makeNet(configuration)
        try NFKMLXLanguage.loadWeights(into: languageModel, fromDirectory: languageDirectory,
                                       precision: .checkpoint)
        let depthDecoder = NFKMLXMusic3.makeDepthDecoder()
        try NFKMLXMusic3.loadDepthWeights(into: depthDecoder, from: weights("IK_VAL_MUSIC3_DEPTH"),
                                          precision: .checkpoint)
        let stage = NFKMusic3AutoregressiveStage(languageModel: languageModel,
                                                 depthDecoder: depthDecoder)

        func similarity(_ mine: MLXArray, _ theirs: MLXArray) -> Double {
            cosine(mine.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init),
                   theirs.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        // The prefill and first-step seams, computed the way `generate` computes them.
        let cache = NFKMLXKeyValueCache(layerCount: configuration.layerCount)
        var lastHidden = languageModel.hiddenStates(
            fromEmbeddings: languageModel.embed(textIDs), cache: cache)
        lastHidden = lastHidden[0..., lastHidden.shape[1] - 1]
        eval(lastHidden)
        let prefillSimilarity = similarity(lastHidden, try XCTUnwrap(arrays["prefill_hidden"]))
        print("VALIDATION PARITY music3-ar prefill: cosine \(prefillSimilarity)")
        XCTAssertGreaterThan(prefillSimilarity, 0.999, "the prompt prefill matches")

        let rawLogits = languageModel.logits(fromHidden: lastHidden).asType(.float32)
        eval(rawLogits)
        let referenceLogits = try XCTUnwrap(arrays["first_logits"])
        let logitsSimilarity = similarity(rawLogits, referenceLogits)
        print("VALIDATION PARITY music3-ar first logits: cosine \(logitsSimilarity)")
        XCTAssertGreaterThan(logitsSimilarity, 0.999)

        let offset = NFKMusic3Contract.audioCodeOffset
        let band = offset ..< offset + NFKMusic3Contract.semanticVocabulary
        let guided = stage.guidedSemanticLogits(lastHidden: lastHidden)
        eval(guided)
        let guidedBand = guided[band].asArray(Float.self)
        let referenceBand = try XCTUnwrap(arrays["first_guided"])[band].asArray(Float.self)
        let mineArgmax = guidedBand.indices.max { guidedBand[$0] < guidedBand[$1] }
        let theirsArgmax = referenceBand.indices.max { referenceBand[$0] < referenceBand[$1] }
        XCTAssertEqual(mineArgmax, theirsArgmax, "the guided distribution peaks at the same code")
        // At bf16 the top-50 gate's boundary admits a slightly different tail on each side, so the
        // sets are compared as sets and the values over their intersection — a masked -1e9 against
        // a kept value would otherwise swamp the cosine with a disagreement about one candidate.
        let mineKept = Set(guidedBand.indices.filter { guidedBand[$0] > -1e8 })
        let theirsKept = Set(referenceBand.indices.filter { referenceBand[$0] > -1e8 })
        let shared = mineKept.intersection(theirsKept)
        print("VALIDATION PARITY music3-ar top-k sets: \(shared.count) shared of "
              + "\(mineKept.count)/\(theirsKept.count)")
        XCTAssertGreaterThanOrEqual(shared.count, 40, "the top-50 candidate sets agree")
        let guidedSimilarity = cosine(shared.map { Double(guidedBand[$0]) },
                                      shared.map { Double(referenceBand[$0]) })
        print("VALIDATION PARITY music3-ar guided top-k band: cosine \(guidedSimilarity)")
        XCTAssertGreaterThan(guidedSimilarity, 0.999, "the CFG and top-k gate arithmetic matches")

        // The teacher-forced run: same codes, so the fused hidden states measure prefill, cache,
        // feedback embedding, and the depth interleave end to end.
        let generation = try stage.generate(textIDs: textIDs, maxFrames: 3, forcedFrames: frames)
        let referenceHiddens = try XCTUnwrap(arrays["frame_hiddens"])
        XCTAssertEqual(generation.frameHiddens.shape,
                       [1, referenceHiddens.shape[0], referenceHiddens.shape[1]])
        let hiddensSimilarity = similarity(generation.frameHiddens, referenceHiddens)
        print("VALIDATION PARITY music3-ar frame hiddens: cosine \(hiddensSimilarity)")
        XCTAssertGreaterThan(hiddensSimilarity, 0.99, "the fused per-frame hidden states match")
    }

    // MARK: FastSpeech2 acoustic model

    // The trained acoustic half of the TTS chain: espnet's LJSpeech-trained conformer FastSpeech2,
    // through transformers' implementation as the oracle. Seams first — the encoder output says
    // whether the conformer stack is right, and the DURATIONS gate everything downstream: one frame
    // off and the mel comparison is meaningless, so they are asserted exactly, not by cosine.
    func testFastSpeech2ConformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FASTSPEECH2"] else {
            throw XCTSkip("set IK_PARITY_FASTSPEECH2 (run_reference.py fastspeech2)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceMel = try XCTUnwrap(arrays["output"])
        let referenceEncoded = try XCTUnwrap(arrays["encoder_hidden"])
        let referenceDurations = try XCTUnwrap(arrays["durations"]).asArray(Int32.self).map(Int.init)

        let net = NFKMLXFastSpeech2.makeNet()
        try NFKMLXFastSpeech2.loadWeights(into: net, from: weights("IK_VAL_FASTSPEECH2"))

        let (mel, encoded, durations, pitch, energy) = net.generate(
            MLXArray(tokens).reshaped([1, tokens.count]))
        eval(mel, encoded, pitch, energy)

        let encoderSimilarity = cosine(
            encoded.reshaped([-1]).asArray(Float.self).map(Double.init),
            referenceEncoded.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY fastspeech2 encoder: cosine \(encoderSimilarity)")
        XCTAssertGreaterThan(encoderSimilarity, 0.9999, "the conformer encoder matches")

        print("VALIDATION PARITY fastspeech2 durations: \(durations) vs \(referenceDurations)")
        XCTAssertEqual(durations, referenceDurations, "the predicted durations match exactly")

        for (name, key, mine) in [("pitch", "pitch", pitch), ("energy", "energy", energy)] {
            let reference = try XCTUnwrap(arrays[key])
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY fastspeech2 \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "\(name) prediction matches")
        }

        XCTAssertEqual(mel.shape, [1, referenceMel.shape[0], referenceMel.shape[1]])
        let melSimilarity = cosine(mel.reshaped([-1]).asArray(Float.self).map(Double.init),
                                   referenceMel.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY fastspeech2 mel: cosine \(melSimilarity)")
        XCTAssertGreaterThan(melSimilarity, 0.9999, "the generated mel matches the reference")
    }

    // The COMPLETE trained voice, end to end: real acoustic weights, the release's own phoneme
    // vocabulary, and the real vocoder — text has already become ARPAbet symbols, which is the
    // caller's phonemizer's job. The output is asserted as audio: the right length for the predicted
    // frames, finite, and carrying actual energy.
    func testTheTrainedVoiceSpeaksEndToEnd() throws {
        try requireMLXRuntime()
        // The PAIRED vocoder, not the universal one: espnet's acoustic model emits mels normalized
        // by its training statistics, and the release's own vocoder was trained on exactly those —
        // the universal jik876 generator expects raw log-mels and turns the normalized ones into
        // loud garbage, which Whisper transcribed as "(indistinct)". Measured, not assumed.
        guard let acoustic = config["IK_VAL_FASTSPEECH2"],
              let vocoder = config["IK_VAL_HIFIGAN_LJSPEECH"],
              let vocabulary = config["IK_VOCAB_FASTSPEECH2"] else {
            throw XCTSkip("set IK_VAL_FASTSPEECH2, IK_VAL_HIFIGAN_LJSPEECH, and IK_VOCAB_FASTSPEECH2")
        }
        let voice = try NFKMLXVoice.voice(acousticURL: URL(fileURLWithPath: acoustic),
                                          vocoderURL: URL(fileURLWithPath: vocoder),
                                          vocabularyURL: URL(fileURLWithPath: vocabulary))
        // "Hello world", in the release's ARPAbet-with-stress symbols.
        let samples = voice.speak(phonemes: ["HH", "AH0", "L", "OW1", "W", "ER1", "L", "D"])

        XCTAssertGreaterThan(samples.count, 2048, "several frames of audio at hop 256")
        XCTAssertEqual(samples.count % 256, 0, "the vocoder emits hop samples per mel frame")
        XCTAssertTrue(samples.allSatisfy(\.isFinite))
        let energy = samples.reduce(Float(0)) { $0 + $1 * $1 } / Float(samples.count)
        print("VALIDATION voice: \(samples.count) samples, mean energy \(energy)")
        XCTAssertGreaterThan(energy, 1e-4, "the voice produced sound, not silence")

        // The definitive check: energy cannot tell speech from loud noise, but the package's own
        // Whisper — real weights, at parity — can. TTS says the words; ASR must hear them.
        guard let whisperWeights = config["IK_VAL_WHISPER"] else { return }
        let configuration = NFKMLXWhisperConfiguration()
        let whisper = NFKMLXWhisper.makeNet(configuration)
        try NFKMLXWhisper.loadWeights(into: whisper, from: URL(fileURLWithPath: whisperWeights))

        var heard = NFKMLXAudioRate.matched(samples, from: NFKMLXVoice.sampleRate, to: 16_000)
        let targetSamples = 30 * 16_000
        if heard.count < targetSamples {
            heard += [Float](repeating: 0, count: targetSamples - heard.count)
        }
        let mel = NFKMLXMel.logMel(heard, sampleRate: 16_000, nMels: configuration.nMels)
        let tokens = whisper.transcribe(mel)
        guard let tokenizerDirectory = config["IK_TOKENIZER_WHISPER"],
              let tokenizer = try? NFKTokenizer(forManifest: ["tokenizer": ["type": "bpe-bytelevel"]],
                                                directory: URL(fileURLWithPath: tokenizerDirectory)) else {
            print("VALIDATION voice: transcribed ids \(tokens) (no tokenizer configured)")
            XCTAssertFalse(tokens.isEmpty, "the recognizer heard something in the synthesized clip")
            return
        }
        let transcript = tokenizer.decode(tokens.map { NSNumber(value: $0) }).lowercased()
        print("VALIDATION voice: whisper heard \"\(transcript)\"")
        XCTAssertTrue(transcript.contains("hello") || transcript.contains("world"),
                      "the recognizer heard the words the voice was asked to speak: \(transcript)")
    }

    // MARK: DeepSeek V4 arithmetic

    // The arithmetic was unmeasurable when this port was written — DeepSeek's own inference code
    // imports GPU-only tilelang kernels — and became measurable when transformers main shipped a
    // complete plain-PyTorch implementation. The oracle runs a tiny configuration whose layers are
    // all sliding attention over a sequence shorter than the window, which degenerates the
    // reference's attention to exactly the dense-with-sink path this port computes, and it saves the
    // weights in the RELEASE naming, so the module loads them strictly with no translation here.
    func testDeepSeekTinyMatchesTheReferenceLayerByLayer() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DEEPSEEK_TINY"] else {
            throw XCTSkip("set IK_PARITY_DEEPSEEK_TINY (run_reference.py deepseek_v4)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        // The oracle's own tiny geometry, spelled here rather than read from a file so a drift in
        // either place fails loudly.
        let geometry = NFKMLXDeepSeekConfiguration(
            hiddenSize: 64, layerCount: 4, vocabularySize: 128,
            headCount: 4, headDimensions: 16, ropeHeadDimensions: 4,
            queryLoRARank: 16, outputLoRARank: 16, outputGroups: 2,
            slidingWindow: 16, ropeTheta: 10_000,
            routedExpertCount: 8, activatedExpertCount: 2,
            expertIntermediateSize: 32, routeScale: 1.5, swigluLimit: 10,
            hashLayerCount: 1, compressRatios: [0, 0, 0, 0])   // every layer sliding, like the oracle
        let net = try NFKMLXDeepSeek.makeNet(geometry)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::")
                ? (NFKMLXDeepSeek.moduleKey(forRelease: String(key.dropFirst(3))), value) : nil
        }
        try NFKMLXWeights.apply(weights, to: net)

        let ours = net.hiddenStates(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(ours)

        var report = [String]()
        var firstBad: Int?
        for index in 0 ..< ours.count {
            guard let reference = arrays["hidden.\(index)"] else { break }
            // The reference's LAST entry follows its own convention: the stream after the head
            // collapse and the final norm, not the raw copies.
            let state = index == ours.count - 1 ? net.finalState(ours[index]) : ours[index]
            let mine = state.reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard mine.count == theirs.count else {
                report.append("\(index): shape \(state.shape) vs \(reference.shape)")
                firstBad = firstBad ?? index
                break
            }
            let similarity = cosine(mine, theirs)
            let label = index == 0 ? "embedding" : "after layer \(index - 1)"
            report.append(String(format: "  %-18s cosine %.10f", (label as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation deepseek-v4-tiny:\n" + report.joined(separator: "\n"))
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY deepseek-v4-tiny: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the decoder's arithmetic matches the reference")
    }

    // MARK: SAM 2 image encoder

    // SAM 2's Hiera trunk and FPN neck against facebookresearch's own sources. The FPN levels are
    // scored alongside the vision features: agreeing at the finest level but not the coarsest would
    // point at the neck's top-down fusion rather than the trunk.
    // The largest released Hiera: 48 blocks against tiny's 12, weighted heavily toward the third
    // stage, with a coarser window there and global attention much later. Its config overrides every
    // axis the constructor defaults, so this is the size that says whether the geometry is genuinely
    // configuration-driven or only appears to be.
    func testSAM2LargeEncoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM2_LARGE"] else { throw XCTSkip("set IK_PARITY_SAM2_LARGE") }
        let (inputTensor, _) = try record("IK_PARITY_SAM2_LARGE")
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))

        let net = NFKMLXSAM2.makeEncoder(.large)
        try NFKMLXSAM2.loadWeights(into: net, from: weights("IK_VAL_SAM2_LARGE"))
        net.train(false)

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let levels = net.features(inputTensor.reshaped([1, height, width, 3]))
        eval(levels)

        for (index, name) in ["level0", "level1"].enumerated() {
            guard let reference = arrays[name] else { continue }
            let ours = levels[index].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            XCTAssertEqual(ours.count, theirs.count, "large \(name): same feature volume")
            let similarity = cosine(ours, theirs)
            print("VALIDATION PARITY sam2-large \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "large \(name) matches the reference")
        }
    }

    // The middle released Hiera. Its config sets only the width and head count and takes the rest
    // from the constructor's defaults — the opposite of large, which overrides every axis — so this
    // is the size that says whether the DEFAULTS are right, not only the overrides. Until now its
    // numerics rested on the tiny and large measurements; this is its own.
    func testSAM2BasePlusEncoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM2_BASE_PLUS"] else {
            throw XCTSkip("set IK_PARITY_SAM2_BASE_PLUS")
        }
        let (inputTensor, _) = try record("IK_PARITY_SAM2_BASE_PLUS")
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))

        let net = NFKMLXSAM2.makeEncoder(.basePlus)
        try NFKMLXSAM2.loadWeights(into: net, from: weights("IK_VAL_SAM2_BASE_PLUS"))
        net.train(false)

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let levels = net.features(inputTensor.reshaped([1, height, width, 3]))
        eval(levels)

        for (index, name) in ["level0", "level1"].enumerated() {
            guard let reference = arrays[name] else { continue }
            let ours = levels[index].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            XCTAssertEqual(ours.count, theirs.count, "base_plus \(name): same feature volume")
            let similarity = cosine(ours, theirs)
            print("VALIDATION PARITY sam2-base-plus \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.9999, "base_plus \(name) matches the reference")
        }
    }

    func testSAM2EncoderMatchesTheReference() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_SAM2_ENCODER")
        guard let path = config["IK_PARITY_SAM2_ENCODER"] else { throw XCTSkip("set IK_PARITY_SAM2_ENCODER") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))

        let net = NFKMLXSAM2.makeEncoder()
        try NFKMLXSAM2.loadWeights(into: net, from: weights("IK_VAL_SAM2"))
        net.train(false)

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let levels = net.features(inputTensor.reshaped([1, height, width, 3]))
        eval(levels)

        for (index, name) in ["level0", "level1"].enumerated() {
            guard let reference = arrays[name] else { continue }
            let ours = levels[index].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            XCTAssertEqual(ours.count, theirs.count, "\(name) has the reference's shape")
            let similarity = cosine(ours, theirs)
            print("VALIDATION PARITY sam2-encoder: \(name) cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.99, "\(name) matches the reference implementation")
        }

        let ours = levels.last!.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        XCTAssertEqual(ours.count, theirs.count, "same vision-feature shape as the reference")
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY sam2-encoder: vision features cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the vision features match the reference implementation")
    }

    // SAM 2's prompt encoder and mask decoder, from one positive click. The record carries the
    // reference's own sparse tokens, so the prompt encoder is scored before the decoder consumes it —
    // a shifted prompt and a wrong decoder look identical at the mask.
    func testSAM2DecoderMatchesTheReference() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceMasks) = try record("IK_PARITY_SAM2_DECODER")
        guard let path = config["IK_PARITY_SAM2_DECODER"] else { throw XCTSkip("set IK_PARITY_SAM2_DECODER") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))

        let encoder = NFKMLXSAM2.makeEncoder()
        try NFKMLXSAM2.loadWeights(into: encoder, from: weights("IK_VAL_SAM2"))
        encoder.train(false)
        let decoder = NFKMLXSAM2.makeDecoder()
        let prompt = NFKMLXSAM2.makePromptEncoder()
        try NFKMLXSAM2.loadDecoderWeights(into: decoder, prompt: prompt, from: weights("IK_VAL_SAM2"))
        decoder.train(false)

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let levels = encoder.features(inputTensor.reshaped([1, height, width, 3]))
        let features = levels.last!
        let grid = features.shape[1]

        // The reference clicks at (w/2, h/3) in pixels, shifts by half a pixel to the pixel's centre,
        // and only then normalizes — so the port is handed exactly that, not the idealized fractions.
        let sparse = prompt.sparse(pointX: (Float(width) / 2 + 0.5) / Float(width),
                                   pointY: (Float(height) / 3 + 0.5) / Float(height), positive: true)
        if let referenceSparse = arrays["sparse"] {
            eval(sparse)
            let similarity = cosine(sparse.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    referenceSparse.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY sam2-decoder: sparse prompt cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.99, "the prompt encoder matches the reference")
        }

        let positional = prompt.positionEncoding.grid(grid, grid)
        let dense = prompt.dense(grid: grid)
        let (masks, iou, objectScore, _) = decoder(features: features, positional: positional,
                                                sparse: sparse, dense: dense,
                                                highResolution: [levels[0], levels[1]])
        eval(masks, iou, objectScore)

        // The reference returns the three multimask tokens; the port emits all four, so the
        // comparison drops the single-mask token as `multimask_output=True` does.
        let ours = masks[0, 1...].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceMasks.reshaped([-1]).asArray(Float.self).map(Double.init)
        XCTAssertEqual(ours.count, theirs.count, "same mask logits shape as the reference")
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY sam2-decoder: mask logits cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the mask logits match the reference implementation")

        if let referenceScore = arrays["object_score"] {
            let mine = objectScore.reshaped([-1]).asArray(Float.self)[0]
            let theirs = referenceScore.reshaped([-1]).asArray(Float.self)[0]
            print("VALIDATION PARITY sam2-decoder: object score \(mine) vs \(theirs)")
            XCTAssertEqual(Double(mine), Double(theirs), accuracy: 0.01, "the object score matches")
        }
        // The oracle's MaskDecoder leaves `iou_prediction_use_sigmoid` at its False default, so it
        // records logits; every released configuration sets it True, as the port does.
        if let referenceIoU = arrays["iou"] {
            let mine = iou[0, 1...].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = sigmoid(referenceIoU).reshaped([-1]).asArray(Float.self).map(Double.init)
            print("VALIDATION PARITY sam2-decoder: IoU \(mine) vs \(theirs)")
            for (a, b) in zip(mine, theirs) { XCTAssertEqual(a, b, accuracy: 1e-4, "the IoU estimate matches") }
        }
    }

    // SAM 2's video memory path: the encoder that folds a frame and its mask into a memory, and the
    // rotary attention that conditions the next frame on it. Both are driven with the reference's own
    // tensors so the two modules are measured apart from the tracking loop that would sequence them.
    func testSAM2MemoryPathMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM2_MEMORY"] else { throw XCTSkip("set IK_PARITY_SAM2_MEMORY") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let features = try XCTUnwrap(arrays["features"])         // [64, 64, 256]
        let mask = try XCTUnwrap(arrays["mask"])                 // [1024, 1024, 1]
        let referenceMemory = try XCTUnwrap(arrays["memory"])    // [64, 64, 64]
        let referenceOutput = try XCTUnwrap(arrays["output"])    // [4096, 256]

        let attention = NFKMLXSAM2.makeMemoryAttention()
        let encoder = NFKMLXSAM2.makeMemoryEncoder()
        try NFKMLXSAM2.loadMemoryWeights(into: attention, encoder: encoder, from: weights("IK_VAL_SAM2MEMORY"))
        attention.train(false)
        encoder.train(false)

        let memory = encoder(features: features.reshaped([1] + features.shape),
                             maskLogits: mask.reshaped([1] + mask.shape))
        eval(memory)
        let mine = memory.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceMemory.reshaped([-1]).asArray(Float.self).map(Double.init)
        XCTAssertEqual(mine.count, theirs.count, "same memory shape as the reference")
        let memorySimilarity = cosine(mine, theirs)
        print("VALIDATION PARITY sam2-memory: encoded memory cosine \(memorySimilarity)")
        XCTAssertGreaterThan(memorySimilarity, 0.99, "the memory encoder matches the reference")

        let current = try XCTUnwrap(arrays["current"])           // [4096, 256]
        let currentPosition = try XCTUnwrap(arrays["current_pos"])
        let memoryPosition = try XCTUnwrap(arrays["memory_pos"])
        let memoryTokens = memory.reshaped([1, memory.shape[1] * memory.shape[2], memory.shape[3]])
        let out = attention(current: current.reshaped([1] + current.shape),
                            memory: memoryTokens,
                            currentPosition: currentPosition.reshaped([1] + currentPosition.shape),
                            memoryPosition: memoryPosition.reshaped([1] + memoryPosition.shape))
        eval(out)
        let ours = out.reshaped([-1]).asArray(Float.self).map(Double.init)
        let reference = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        XCTAssertEqual(ours.count, reference.count, "same attention output shape as the reference")
        let similarity = cosine(ours, reference)
        print("VALIDATION PARITY sam2-memory: attention output cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the rotary memory attention matches the reference")
    }

    // Hybrid Transformer Demucs. The record carries each stage boundary as well as the audio, so a
    // failure names the branch that diverged. The reference runs with `use_train_segment` off, which is
    // a padding policy rather than a shape, so both sides separate the clip at its own length.
    func testHTDemucsMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_HTDEMUCS"] else { throw XCTSkip("set IK_PARITY_HTDEMUCS") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let mix = try XCTUnwrap(arrays["waveform"])              // [channels, samples]
        let referenceOutput = try XCTUnwrap(arrays["output"])    // [sources, channels, samples]

        let net = NFKMLXHTDemucs.makeNet()
        try NFKMLXHTDemucs.loadWeights(into: net, from: weights("IK_VAL_HTDEMUCS"))
        let trace = net.trace(mix, padsToTrainingSegment: false)
        eval(trace.waveform)

        for (key, mine) in [("spectrogram", trace.spectrogram), ("bottleneck_in", trace.bottleneckIn),
                            ("bottleneck_out", trace.bottleneckOut), ("freq_out", trace.frequencyOut),
                            ("time_out", trace.timeOut)] {
            let name = key.replacingOccurrences(of: "_", with: "-")
            let theirs = try XCTUnwrap(arrays[key], "the record carries the \(name) seam")
            XCTAssertEqual(mine.shape, theirs.shape, "\(name) has the reference's shape")
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    theirs.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY htdemucs: \(name) cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.99, "the \(name) seam matches the reference")
        }

        let ours = trace.waveform.reshaped([-1]).asArray(Float.self).map(Double.init)
        let reference = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        XCTAssertEqual(ours.count, reference.count, "same separation shape as the reference")
        let similarity = cosine(ours, reference)
        let difference = zip(ours, reference).map { abs($0 - $1) }.reduce(0, +) / Double(ours.count)
        print("VALIDATION PARITY htdemucs: separated stems cosine \(similarity), mean |difference| \(difference)")
        XCTAssertGreaterThan(similarity, 0.99, "the separated stems match the reference")
    }

    // The Stable Diffusion UNet. The text conditioning arrives as a tensor from the record rather than
    // from an encoder, because the port takes a context and the caller brings the tower — the same
    // separation the CLIP text record uses.
    func testSDUNetMatchesTheReference() throws {
        try verifyUNet("sd-unet", .inpainting, record: "IK_PARITY_SD_UNET", weights: "IK_VAL_SDUNET")
    }

    // Marigold is Stable Diffusion 2 geometry: the same blocks at a wider cross-attention, with the
    // transformer's ends projected by a linear layer rather than a 1×1 convolution.
    func testMarigoldUNetMatchesTheReference() throws {
        try verifyUNet("marigold-unet", .marigold, record: "IK_PARITY_MARIGOLD_UNET",
                       weights: "IK_VAL_MARIGOLDUNET")
    }

    // The ×4 upscaler leaves its FIRST level plain where the others leave their last, and folds a noise
    // level into the timestep through a class embedding.
    func testUpscalerUNetMatchesTheReference() throws {
        try verifyUNet("upscaler-unet", .upscaler, record: "IK_PARITY_UPSCALER_UNET",
                       weights: "IK_VAL_UPSCALERUNET")
    }

    // The Stable Diffusion 2.1 UNet: the same geometry Marigold proved, on a text-to-image release.
    func testSD21UNetMatchesTheReference() throws {
        var configuration = NFKMLXSDTextToImageConfiguration.stableDiffusion21.unet
        configuration.inputChannels = 4
        try verifyUNet("sd21-unet", configuration, record: "IK_PARITY_SD21_UNET", weights: "IK_VAL_SD21UNET")
    }

    // SDXL: three levels rather than four, ten transformer blocks deep at the coarsest, and a pooled
    // embedding plus a size descriptor folded into the timestep.
    func testSDXLUNetMatchesTheReference() throws {
        try verifyUNet("sdxl-unet", .sdxl, record: "IK_PARITY_SDXL_UNET", weights: "IK_VAL_SDXLUNET")
    }

    private func verifyUNet(_ name: String, _ configuration: NFKMLXSDUNetConfiguration,
                            record: String, weights key: String) throws {
        try requireMLXRuntime()
        guard let path = config[record] else { throw XCTSkip("set \(record)") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])             // [height, width, inputChannels]
        let context = try XCTUnwrap(arrays["context"])           // [tokens, crossAttentionDimensions]
        let timestep = try XCTUnwrap(arrays["timestep"])
        let reference = try XCTUnwrap(arrays["output"])          // [height, width, 4]

        let net = NFKMLXSDUNet(configuration: configuration)
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: net, from: weights(key))
        net.train(false)
        let added = arrays["pooled"].flatMap { pooled in
            arrays["time_ids"].map {
                NFKSDAddedConditioning(pooled: pooled.reshaped([1] + pooled.shape),
                                       timeIds: $0.reshaped([1] + $0.shape))
            }
        }
        let out = net(latent.reshaped([1] + latent.shape), timestep: timestep,
                      context: context.reshaped([1] + context.shape),
                      classLabel: arrays["class_label"].map { $0.asType(.int32) },
                      added: added)
        eval(out)
        XCTAssertEqual(Array(out.shape.dropFirst()), reference.shape, "the reference's output shape")
        let similarity = cosine(out.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY \(name): predicted noise cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the \(name) UNet matches the reference")
    }

    // The Stable Diffusion autoencoder, both directions. The latent seam separates a bad encoder from a
    // bad decoder, which a decoded image alone cannot.
    func testSDAutoencoderMatchesTheReference() throws {
        try verifyAutoencoder("sd-vae", .stableDiffusion, record: "IK_PARITY_SD_VAE",
                              weights: "IK_VAL_SDVAE")
    }

    // The upscaler's autoencoder is one resolution level shallower than the others.
    func testUpscalerAutoencoderMatchesTheReference() throws {
        try verifyAutoencoder("upscaler-vae", .upscaler, record: "IK_PARITY_UPSCALER_VAE",
                              weights: "IK_VAL_UPSCALERVAE")
    }

    // diffusers' tiled decode of the upscaler's autoencoder on a latent several tiles wide
    // (`run_reference.py sd_vae_tiled`). The untiled decode is the control: it differs from the tiled
    // reference at the seams.
    func testUpscalerTiledDecodeMatchesTheReferenceTiledDecode() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_UPSCALER_VAE_TILED"] else { throw XCTSkip("set IK_PARITY_UPSCALER_VAE_TILED") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])
        let reference = try XCTUnwrap(arrays["output"])
        let net = NFKMLXSDAutoencoder(configuration: .upscaler)
        try NFKMLXStableDiffusionModels.loadVAEWeights(into: net, from: weights("IK_VAL_UPSCALERVAE"))
        net.train(false)
        let batched = latent.reshaped([1] + latent.shape)
        let tiled = net.tiledDecode(batched, sampleSize: NFKMLXSDUpscalerModel.decodeTileSize)[0]
        let untiled = net.decode(batched)[0]
        eval(tiled, untiled)
        XCTAssertEqual(tiled.shape, reference.shape)
        let flat = { (array: MLXArray) in array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        let similarity = cosine(flat(tiled), flat(reference)), control = cosine(flat(untiled), flat(reference))
        let largest = abs(tiled - reference).max().item(Float.self)
        print("VALIDATION PARITY upscaler-vae tiled: decoded image cosine \(similarity), max |Δ| \(largest), "
              + "untiled cosine \(control)")
        XCTAssertGreaterThan(similarity, 0.99, "the tiled decoder matches the reference's")
        XCTAssertGreaterThan(similarity, control)
    }

    private func verifyAutoencoder(_ name: String, _ configuration: NFKMLXSDVAEConfiguration,
                                   record: String, weights key: String) throws {
        try requireMLXRuntime()
        guard let path = config[record] else { throw XCTSkip("set \(record)") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let plate = try XCTUnwrap(arrays["input_image"])         // [height, width, 3] in 0...1
        let referenceLatent = try XCTUnwrap(arrays["latent"])
        let reference = try XCTUnwrap(arrays["output"])

        let net = NFKMLXSDAutoencoder(configuration: configuration)
        try NFKMLXStableDiffusionModels.loadVAEWeights(into: net, from: weights(key))
        net.train(false)
        let image = plate.reshaped([1] + plate.shape) * 2 - 1    // the reference works in -1...1
        let (mean, _) = net.encode(image)
        eval(mean)
        let latentSimilarity = cosine(mean.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceLatent.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY \(name): latent cosine \(latentSimilarity)")
        XCTAssertGreaterThan(latentSimilarity, 0.99, "the encoder matches the reference")

        let decoded = net.decode(mean)
        eval(decoded)
        let similarity = cosine(decoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY \(name): decoded image cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the decoder matches the reference")
    }

    // The DDIM sampler itself. The networks are at parity, but the loop that iterates them is its own
    // arithmetic: the schedule it visits, the signal ratio it reads there, and the update it applies.
    // Driving both sides over the same latents and model outputs isolates that from the UNet.
    func testDDIMSchedulerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SD_SCHEDULER"] else { throw XCTSkip("set IK_PARITY_SD_SCHEDULER") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceTimesteps = try XCTUnwrap(arrays["timesteps"]).asArray(Float.self).map { Int($0) }
        let latentsIn = try XCTUnwrap(arrays["latents_in"])      // [steps, h, w, 4]
        let predictions = try XCTUnwrap(arrays["predictions"])
        let latentsOut = try XCTUnwrap(arrays["output"])

        let scheduler = NFKDDIMScheduler(predictionType: .epsilon)
        let steps = scheduler.steps(referenceTimesteps.count)
        XCTAssertEqual(steps.map(\.train), referenceTimesteps,
                       "the schedule visits the reference's training steps")

        var worst = 1.0
        for (index, step) in steps.enumerated() {
            let next = scheduler.step(prediction: predictions[index], timestep: step,
                                      latent: latentsIn[index])
            eval(next)
            let similarity = cosine(next.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    latentsOut[index].reshaped([-1]).asArray(Float.self).map(Double.init))
            worst = min(worst, similarity)
        }
        print("VALIDATION PARITY sd-scheduler: worst per-step latent cosine \(worst)")
        XCTAssertGreaterThan(worst, 0.9999, "every DDIM step matches the reference")

        let clean = try XCTUnwrap(arrays["clean"])
        let noise = try XCTUnwrap(arrays["noise"])
        let noised = try XCTUnwrap(arrays["noised"])
        let mine = scheduler.addNoise(clean: clean, noise: noise, timestep: steps[0])
        eval(mine)
        let noiseSimilarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                     noised.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY sd-scheduler: add-noise cosine \(noiseSimilarity)")
        XCTAssertGreaterThan(noiseSimilarity, 0.9999, "noising a clean latent matches the reference")
    }

    // MARK: RIFE v4

    // The third IFNet generation, against the released 4.13.2 weights. v4 conditions on a timestep,
    // so unlike HDv3 it can interpolate anywhere between the frames; this scores the midpoint, which
    // is what the earlier generations produce.
    func testRIFEv4MatchesTheReferenceInterpolation() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_RIFEV4")
        guard let path = config["IK_PARITY_RIFEV4"] else { throw XCTSkip("set IK_PARITY_RIFEV4") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let second = try XCTUnwrap(arrays["frame1"])

        let net = NFKMLXRIFEv4.makeNet()
        try NFKMLXRIFEv4.loadWeights(into: net, from: weights("IK_VAL_RIFEV4"))

        let ours = net.interpolate(inputTensor, second)
        eval(ours)
        XCTAssertEqual(ours.shape, referenceOutput.shape, "same frame size as the reference")
        let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        let error = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
        print("VALIDATION PARITY rife-v4: interpolated cosine \(similarity), mean |difference| \(error)")
        XCTAssertGreaterThan(similarity, 0.99, "the interpolated frame matches the reference implementation")
        XCTAssertLessThan(error, 0.02, "and agrees pixelwise, not just in shape")

        // The public path: two CGImages in under the frame keys, one out under NFKOutputImage, through the
        // tensor backend's bridging and port wiring.
        let backend = try NFKMLXRIFEv4.backend(weightsURL: weights("IK_VAL_RIFEV4"))
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [
            NFKMLXRIFE.frame0Key: try image(from: inputTensor),
            NFKMLXRIFE.frame1Key: try image(from: second),
        ]))
        let throughBackend = rgbValues(try XCTUnwrap(result.output(forKey: NFKOutputImage).map { $0 as! CGImage }))
        let referencePixels = referenceOutput.reshaped([-1]).asArray(Float.self).map { Double(max(0, min(1, $0))) }
        XCTAssertEqual(throughBackend.count, referencePixels.count, "same frame size through the backend")
        let backendSimilarity = cosine(throughBackend, referencePixels)
        let backendError = zip(throughBackend, referencePixels).map { abs($0 - $1) }.reduce(0, +) / Double(throughBackend.count)
        print("VALIDATION PARITY rife-v4 backend: cosine \(backendSimilarity), mean |difference| \(backendError)")
        XCTAssertGreaterThan(backendSimilarity, 0.99, "the backend path matches the reference too")
        XCTAssertLessThan(backendError, 0.02, "within the 8-bit bridge's rounding")
    }

    // MARK: BiSeNetV2

    // Against CoinCheung's own BiSeNetV2 on the released Cityscapes checkpoint. That checkpoint
    // predates the repository's current head — it emits `classes × upFactor²` channels and
    // pixel-shuffles — so the oracle substitutes the head the weights were trained with.
    func testBiSeNetV2MatchesTheReferenceLogits() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_BISENETV2")

        let net = NFKMLXBiSeNetV2.makeNet()
        try NFKMLXBiSeNetV2.loadWeights(into: net, from: weights("IK_VAL_BISENETV2"))
        net.train(false)

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let ours = net.logits(NFKMLXBiSeNetNet.normalized(inputTensor.reshaped([1, height, width, 3])))
        eval(ours)
        XCTAssertEqual(Array(ours.shape.dropFirst()), referenceOutput.shape, "same logit grid as the reference")

        let similarity = cosine(ours.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init))
        let classes = referenceOutput.shape[2]
        let ourLabels = ours.reshaped([-1, classes]).argMax(axis: -1).asArray(Int32.self)
        let referenceLabels = referenceOutput.reshaped([-1, classes]).argMax(axis: -1).asArray(Int32.self)
        let matching: Int = zip(ourLabels, referenceLabels).filter { (ours: Int32, reference: Int32) -> Bool in ours == reference }.count
        let agreement = Double(matching) / Double(ourLabels.count)
        print("VALIDATION PARITY bisenetv2: logit cosine \(similarity), label agreement \(agreement)")
        XCTAssertGreaterThan(similarity, 0.99, "the class logits match the reference implementation")
        XCTAssertGreaterThan(agreement, 0.99, "and the predicted labels agree")
    }

    // MARK: siggraph17 colorizer

    // The second released colorizer, against richzhang's own network. The `ab` seam is scored first:
    // the final sRGB passes through a Lab round trip, so comparing only that conflates a network
    // difference with a colour-conversion one — the lesson eccv16 taught when nearest-neighbour
    // resampling scored 0.9993 end to end while its ab prediction was 0.96.
    func testSiggraph17MatchesTheReferenceColorization() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_SIGGRAPH17")
        guard let path = config["IK_PARITY_SIGGRAPH17"] else { throw XCTSkip("set IK_PARITY_SIGGRAPH17") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))

        let net = NFKMLXSiggraphColorizer.makeNet()
        try NFKMLXSiggraphColorizer.loadWeights(into: net, from: weights("IK_VAL_SIGGRAPH17"))
        net.train(false)

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        if let referenceAB = arrays["ab"], let lightness = arrays["lightness"] {
            let ab = net.predictAB(lightness: lightness.reshaped([1, height, width, 1]))
            eval(ab)
            let similarity = cosine(ab.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    referenceAB.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY siggraph17: ab cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.99, "the network's ab prediction matches the reference")
        }

        let colorized = net.colorize(inputTensor)
        eval(colorized)
        let ours = colorized.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY siggraph17: colorized cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "and the colorized image matches end to end")
    }

    // MARK: Whisper

    // Transcription against openai-whisper itself. Whisper was the project's first real-weight
    // success, but its evidence was a hand-run transcript comparison; this is the numeric record every
    // other shipped model has. The mel is scored first: a front-end mismatch and a network mismatch
    // are indistinguishable once both have been reduced to token ids.
    func testWhisperMatchesTheReferenceTranscription() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_WHISPER"] else { throw XCTSkip("set IK_PARITY_WHISPER") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"]).asArray(Float.self)
        let referenceTokens = try XCTUnwrap(arrays["output"]).asArray(Int32.self)

        // This record isolates the NETWORK, so it is decoded under the plain rule the oracle applies
        // beside it: the special and timestamp range masked, nothing else. The reference's own policy
        // is measured separately, below.
        var plain = NFKMLXWhisperConfiguration()
        plain.suppressesBlankStart = false
        let net = NFKMLXWhisper.makeNet(plain)
        try NFKMLXWhisper.loadWeights(into: net, from: weights("IK_VAL_WHISPER"))

        // The same 30-second pad the backend applies: Whisper is trained only on that length, and a
        // short clip fed raw is out of distribution.
        var prepared = waveform
        let targetSamples = 30 * 16000
        if prepared.count < targetSamples {
            prepared += [Float](repeating: 0, count: targetSamples - prepared.count)
        }
        let mel = NFKMLXMel.logMel(prepared, sampleRate: 16000, nMels: net.configuration.nMels)
        eval(mel)
        if let referenceMel = arrays["features"] {
            // The reference stores `[mels, frames]`; the port carries frames first.
            let ours = mel.reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = referenceMel.transposed(1, 0).reshaped([-1]).asArray(Float.self).map(Double.init)
            XCTAssertEqual(ours.count, theirs.count, "same mel grid as the reference")
            let melSimilarity = cosine(ours, theirs)
            print("VALIDATION PARITY whisper: mel cosine \(melSimilarity)")
            XCTAssertGreaterThan(melSimilarity, 0.999, "the log-mel front end matches the reference")
        }

        // The decoder seam, before any suppression policy: a token mismatch alone cannot distinguish a
        // wrong network from a different decoding rule, and this can.
        if let referenceLogits = arrays["first_logits"] {
            let audio = net.encoder(mel)
            let prompt = MLXArray(net.configuration.promptTokens.map { Int32($0) })
                .reshaped([1, net.configuration.promptTokens.count])
            let logits = net.decoder(prompt, audio: audio)[0, net.configuration.promptTokens.count - 1]
            eval(logits)
            let similarity = cosine(logits.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY whisper: first-step logit cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.999, "the decoder matches the reference implementation")
        }

        let tokens = net.transcribe(mel).map { Int32($0) }
        print("VALIDATION PARITY whisper: tokens \(tokens) vs reference \(Array(referenceTokens))")
        XCTAssertEqual(tokens, Array(referenceTokens),
                       "the greedy decode reproduces the reference's tokens under the same suppression")
    }

    // The decoding POLICY, which the network parity test above deliberately holds constant. The
    // reference's `decode` masks its curated non-speech set at every step and, at the first sampled
    // position only, a space and an immediate end of text (`SuppressBlank`). The record carries the
    // tokens those rules produce, so the two policies are compared rather than described — and they
    // differ on this clip, which is what makes the comparison worth making.
    func testWhisperReproducesTheReferenceDecodingRules() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_WHISPER"] else { throw XCTSkip("set IK_PARITY_WHISPER") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard let ruled = arrays["ruled_tokens"], let nonSpeech = arrays["non_speech_tokens"] else {
            throw XCTSkip("the record predates the decoding-rule capture; regenerate it")
        }
        let waveform = try XCTUnwrap(arrays["waveform"]).asArray(Float.self)
        let referenceTokens = ruled.asArray(Int32.self)

        // The reference computes these ids from its own tokenizer; the port's
        // `NFKMLXWhisperSuppression.nonSpeechTokens(using:)` does the same from an `NFKTokenizer`.
        // Taking them from the record here keeps this test about the RULES rather than the vocabulary.
        var configuration = NFKMLXWhisperConfiguration()
        configuration.suppressTokens = nonSpeech.asArray(Int32.self).map(Int.init)
        configuration.suppressesBlankStart = true

        let net = NFKMLXWhisper.makeNet(configuration)
        try NFKMLXWhisper.loadWeights(into: net, from: weights("IK_VAL_WHISPER"))

        var prepared = waveform
        let targetSamples = 30 * 16000
        if prepared.count < targetSamples {
            prepared += [Float](repeating: 0, count: targetSamples - prepared.count)
        }
        let mel = NFKMLXMel.logMel(prepared, sampleRate: 16000, nMels: net.configuration.nMels)
        let tokens = net.transcribe(mel).map { Int32($0) }

        print("VALIDATION PARITY whisper-rules: tokens \(tokens) vs reference \(Array(referenceTokens))")
        XCTAssertEqual(tokens, Array(referenceTokens),
                       "the port applies the reference's suppression rules identically")

        // The space id `SuppressBlank` masks is a constant of the byte-level vocabulary, not a guess.
        if let space = arrays["space_token"] {
            XCTAssertEqual(space.asArray(Int32.self).first.map(Int.init), NFKMLXWhisperNet.spaceToken)
        }
    }

    // Timestamped decoding, which is a different decode rather than a different reading of the same
    // one: the times only exist when `<|notimestamps|>` is left out of the prompt and the timestamp
    // range stays unmasked. `ApplyTimestampRules` then orders the result, and the record carries the
    // ids the reference's own rules produce.
    /// PARITY: the reference's long-form `transcribe` at temperature 0 over a recording of several windows
    /// and a silence, with the language detected: every segment's ids, its times, the text, and the
    /// language, transcribing and translating.
    func testWhisperTranscribesALongRecordingAsTheReferenceDoes() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_WHISPER_TRANSCRIBE"] else { throw XCTSkip("set IK_PARITY_WHISPER_TRANSCRIBE") }
        guard let tokenizerDirectory = config["IK_TOKENIZER_WHISPER"],
              let tokenizer = NFKMLXWhisper.tokenizer(in: URL(fileURLWithPath: tokenizerDirectory)) else {
            throw XCTSkip("set IK_TOKENIZER_WHISPER")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"]).asArray(Float.self)
        var configuration = NFKMLXWhisper.catalogConfiguration(for: .tiny)
        configuration.suppressTokens = try XCTUnwrap(arrays["non_speech_tokens"]).asArray(Int64.self).map(Int.init)
        configuration.timestampBegin = Int(try XCTUnwrap(arrays["timestamp_begin"]).asArray(Int64.self)[0])
        let net = NFKMLXWhisper.makeNet(configuration)
        try NFKMLXWhisper.loadWeights(into: net, from: weights("IK_VAL_WHISPER"), precision: .float32)
        let languages = NFKMLXWhisper.languageTable(for: net)
        func text(_ ids: [Int]) -> String {
            tokenizer.decode(ids.filter { $0 < configuration.timestampBegin }.map { NSNumber(value: $0) })
        }
        func bytes(_ key: String) throws -> String {
            String(decoding: try XCTUnwrap(arrays[key]).asArray(Int64.self).map(UInt8.init), as: UTF8.self)
        }

        for (translates, prefix) in [(false, ""), (true, "translate_")] {
            let run = net.transcribeRecording(waveform, timestamps: true, translates: translates) {
                tokenizer.decode($0.map { NSNumber(value: $0) })
            }
            let bounds = try XCTUnwrap(arrays[prefix + "segment_bounds"]).asArray(Float.self)
            let lengths = try XCTUnwrap(arrays[prefix + "segment_lengths"]).asArray(Int64.self).map(Int.init)
            let referenceTokens = try XCTUnwrap(arrays[prefix + "segment_tokens"]).asArray(Int64.self).map(Int.init)
            var referenceSegments = [[Int]]()
            var start = 0
            for length in lengths {
                referenceSegments.append(Array(referenceTokens[start ..< start + length]))
                start += length
            }
            let task = translates ? "translate" : "transcribe"
            print("VALIDATION PARITY whisper-transcribe \(task): \(run.segments.count) segments vs \(lengths.count), "
                  + "language \(languages.first { $0.value == run.language }?.key ?? "?"), text \(text(run.tokens).debugDescription)")
            XCTAssertEqual(languages.first { $0.value == run.language }?.key, try bytes(prefix + "language_bytes"), "\(task) language")
            XCTAssertEqual(run.segments.map { $0.tokens }, referenceSegments, "\(task): each window decodes and seeks as the reference's")
            for (index, segment) in run.segments.enumerated() where index < lengths.count {
                XCTAssertEqual(segment.start, Double(bounds[2 * index]), accuracy: 1e-4, "\(task) segment \(index) start")
                XCTAssertEqual(segment.end, Double(bounds[2 * index + 1]), accuracy: 1e-4, "\(task) segment \(index) end")
            }
            XCTAssertEqual(text(run.tokens), try bytes(prefix + "text_bytes"), "\(task) text")
        }
    }

    func testWhisperReproducesTheReferenceTimestampRules() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_WHISPER"] else { throw XCTSkip("set IK_PARITY_WHISPER") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard let timed = arrays["timed_tokens"], let begin = arrays["timestamp_begin"],
              let nonSpeech = arrays["non_speech_tokens"] else {
            throw XCTSkip("the record predates the timestamp capture; regenerate it")
        }
        let waveform = try XCTUnwrap(arrays["waveform"]).asArray(Float.self)
        let referenceTokens = timed.asArray(Int32.self)

        var configuration = NFKMLXWhisperConfiguration()
        configuration.suppressTokens = nonSpeech.asArray(Int32.self).map(Int.init)
        configuration.timestampBegin = Int(begin.asArray(Int32.self)[0])

        // The reference drops `<|notimestamps|>` from its own prompt, which is what the port does too.
        XCTAssertEqual(try XCTUnwrap(arrays["timestamp_prompt"]).asArray(Int32.self).map(Int.init),
                       configuration.promptTokens.filter { $0 != configuration.timestampBegin - 1 })

        let net = NFKMLXWhisper.makeNet(configuration)
        try NFKMLXWhisper.loadWeights(into: net, from: weights("IK_VAL_WHISPER"))

        var prepared = waveform
        let targetSamples = 30 * 16000
        if prepared.count < targetSamples {
            prepared += [Float](repeating: 0, count: targetSamples - prepared.count)
        }
        let mel = NFKMLXMel.logMel(prepared, sampleRate: 16000, nMels: net.configuration.nMels)
        let (segments, tokens) = net.transcribeWithTimestamps(mel)

        print("VALIDATION PARITY whisper-timestamps: tokens \(tokens) vs reference "
              + "\(Array(referenceTokens)), segments \(segments.map { ($0.start, $0.end) })")
        XCTAssertEqual(tokens.map { Int32($0) }, Array(referenceTokens),
                       "the port applies the reference's timestamp rules identically")

        // The ids pair into spans, and a span's seconds are its distance from `<|0.00|>`.
        XCTAssertFalse(segments.isEmpty, "a timestamped decode produces at least one span")
        for segment in segments {
            XCTAssertLessThanOrEqual(segment.start, segment.end)
            XCTAssertLessThanOrEqual(segment.end, 30, "a span cannot leave the window")
        }
        let opening = try XCTUnwrap(segments.first)
        XCTAssertEqual(opening.start, Float(Int(referenceTokens[0]) - configuration.timestampBegin)
                       * configuration.timestampPrecision, accuracy: 1e-6)
    }

    // The larger Whisper releases. Every size shares one encoder-decoder structure and differs in a
    // configuration — except large-v3, which also produces 128 mel bands instead of 80 and carries one
    // more language token, shifting `<|transcribe|>` and `<|notimestamps|>`. Both come from the
    // model's own tokenizer on each side rather than from the smallest size's constants.
    func testWhisperLargerSizesMatchTheReference() throws {
        try requireMLXRuntime()
        let sizes: [(String, String, String, NFKMLXWhisperConfiguration)] = [
            ("small", "IK_VAL_WHISPER_SMALL", "IK_PARITY_WHISPER_SMALL", .small),
            ("medium", "IK_VAL_WHISPER_MEDIUM", "IK_PARITY_WHISPER_MEDIUM", .medium),
            ("large-v3", "IK_VAL_WHISPER_LARGE_V3", "IK_PARITY_WHISPER_LARGE_V3", .largeV3),
        ]
        for (name, weightsKey, parityKey, geometry) in sizes {
            guard let path = config[parityKey] else { throw XCTSkip("set \(parityKey)") }
            let arrays = try loadArrays(url: URL(fileURLWithPath: path))
            let waveform = try XCTUnwrap(arrays["waveform"]).asArray(Float.self)
            let referenceTokens = try XCTUnwrap(arrays["output"]).asArray(Int32.self)

            // The record carries the prompt the reference actually used, so a shifted special-token id
            // shows up here rather than as a mysterious token mismatch.
            if let prompt = arrays["prompt"] {
                XCTAssertEqual(prompt.asArray(Int32.self).map(Int.init), geometry.promptTokens,
                               "\(name): the port's prompt is the reference's")
            }

            var plain = geometry
            plain.suppressesBlankStart = false          // this record isolates the network
            let net = NFKMLXWhisper.makeNet(plain)
            try NFKMLXWhisper.loadWeights(into: net, from: weights(weightsKey))

            var prepared = waveform
            let targetSamples = 30 * 16000
            if prepared.count < targetSamples {
                prepared += [Float](repeating: 0, count: targetSamples - prepared.count)
            }
            let mel = NFKMLXMel.logMel(prepared, sampleRate: 16000, nMels: plain.nMels)
            eval(mel)
            XCTAssertEqual(mel.shape[2], plain.nMels, "\(name): the front end produces its own band count")

            if let referenceMel = arrays["features"] {
                let ours = mel.reshaped([-1]).asArray(Float.self).map(Double.init)
                let theirs = referenceMel.transposed(1, 0).reshaped([-1]).asArray(Float.self).map(Double.init)
                XCTAssertEqual(ours.count, theirs.count, "\(name): same mel grid")
                let melSimilarity = cosine(ours, theirs)
                print("VALIDATION PARITY whisper-\(name): mel cosine \(melSimilarity)")
                XCTAssertGreaterThan(melSimilarity, 0.999, "\(name): the front end matches")
            }

            let tokens = net.transcribe(mel).map { Int32($0) }
            print("VALIDATION PARITY whisper-\(name): tokens \(tokens) vs \(Array(referenceTokens))")
            XCTAssertEqual(tokens, Array(referenceTokens), "\(name): greedy decoding matches")
        }
    }

    // MARK: CLIP text tower

    // The image tower has had a parity record since the harness existed; the text tower never did.
    // The record carries the reference's own token ids, because the port embeds ids rather than text —
    // a byte-level BPE vocabulary is a load-time artifact, not part of the network.
    func testCLIPTextTowerMatchesTheReferenceEmbedding() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CLIP_TEXT"] else { throw XCTSkip("set IK_PARITY_CLIP_TEXT") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let referenceOutput = try XCTUnwrap(arrays["output"])

        let net = NFKMLXCLIPNet(.base)
        try NFKMLXCLIP.loadWeights(into: net, from: weights("IK_VAL_CLIP"))

        let embedding = net.encodeText(tokens)
        eval(embedding)
        let ours = embedding.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.asArray(Float.self).map(Double.init)
        XCTAssertEqual(ours.count, theirs.count, "same embedding width as the reference")
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY clip-text: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the text tower matches the reference implementation")
    }

    // The registered model built as the catalog lays its release out (OpenAI's TorchScript checkpoint under
    // its release name, beside the tokenizer files) tokenizes the record's prompt to the reference's ids and
    // embeds it as the text tower does from those ids.
    func testCLIPRegisteredBackendEmbedsTheReferencePrompt() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CLIP_TEXT"] else { throw XCTSkip("set IK_PARITY_CLIP_TEXT") }
        guard let tokenizerPath = config["IK_VAL_CLIP_TOKENIZER"] else { throw XCTSkip("set IK_VAL_CLIP_TOKENIZER") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceTokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let referenceOutput = try XCTUnwrap(arrays["output"]).asArray(Float.self).map(Double.init)

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("clip-release-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let checkpoint = try weights("IK_RAW_CLIP")
        try FileManager.default.createSymbolicLink(at: directory.appendingPathComponent(NFKMLXCLIP.release(for: .vitB32).checkpointName),
                                                   withDestinationURL: checkpoint)
        for name in NFKMLXCLIP.tokenizerFiles {
            try FileManager.default.createSymbolicLink(at: directory.appendingPathComponent(name),
                                                       withDestinationURL: URL(fileURLWithPath: tokenizerPath).appendingPathComponent(name))
        }

        let prompt = "a photograph of a dog running on grass"
        XCTAssertEqual(try NFKMLXCLIP.tokenizer(in: directory).tokens(for: prompt, contextLength: 77), referenceTokens,
                       "the tokenizer reads the prompt as the reference's CLIPTokenizer does")
        NFKMLXCLIP.register()
        let backend = try NFKMLXModelRegistry.backend(named: NFKMLXCLIP.modelName, weightsURL: directory)
        XCTAssertEqual(backend.supportedInputKeys, [NFKInputImage, NFKInputPrompt])
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: prompt]))
        let ours = try XCTUnwrap(result.embedding).map(\.doubleValue)

        let net = NFKMLXCLIPNet(.base)
        try NFKMLXCLIP.loadWeights(into: net, from: checkpoint)
        let fromIds = net.encodeText(referenceTokens)
        eval(fromIds)
        XCTAssertEqual(ours, fromIds.asArray(Float.self).map(Double.init), "the backend embeds the ids the text tower embeds")
        let similarity = cosine(ours, referenceOutput)
        print("VALIDATION PARITY clip-prompt: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.999999, "the prompt's embedding matches the reference's")
    }

    // The catalog's releases as a host downloads them into the default Hugging Face cache: each size's own
    // repository tokenizes the record's prompt to the reference's ids, and clip-vit-b-32 built through the
    // catalog embeds the prompt as the reference does and an image beside it. Skips until the catalog has
    // downloaded a release.
    func testCLIPCatalogDownloadsEmbedTheReferencePrompt() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CLIP_TEXT"] else { throw XCTSkip("set IK_PARITY_CLIP_TEXT") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceTokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let referenceOutput = try XCTUnwrap(arrays["output"]).asArray(Float.self).map(Double.init)
        let prompt = "a photograph of a dog running on grass"

        NFKMLXReferenceModels.registerAll()
        let catalog = NFKModelCatalog()
        XCTAssertTrue(catalog.addDescriptors(fromProviderClassName: "NFKMLXModelDescriptors"))
        let hub = NFKHFHub(cacheDirectoryURL: NFKHFHub.defaultCacheDirectoryURL())
        var tokenized = 0
        for variant in NFKMLXCatalogImage.clipReleases {
            let release = NFKMLXCLIP.release(for: variant)
            let files = NFKMLXCLIP.tokenizerFiles.map { NFKModelFile(path: $0, role: NFKModelFileRoleTokenizer) }
            let tokenizerSource = NFKModelSource.hub(release.repository, revision: release.revision, files: files)
            let status = hub.downloadStatus(source: tokenizerSource)
            guard status.presence == .complete, let snapshot = status.localURL else { continue }
            XCTAssertEqual(try NFKMLXCLIP.tokenizer(in: snapshot).tokens(for: prompt, contextLength: 77), referenceTokens,
                           "\(release.repository)'s tokenizer reads the prompt as the reference's does")
            tokenized += 1
        }
        let name = NFKMLXCLIP.modelName
        let source = try XCTUnwrap(catalog.descriptor(withIdentifier: name)?.defaultVariant?.source)
        guard hub.downloadStatus(source: source).presence == .complete else {
            throw XCTSkip("download the catalog's \(name) into the default Hugging Face cache first (\(tokenized) tokenizers read)")
        }
        let backend = try catalog.backend(forModelIdentifier: name, options: nil)
        XCTAssertEqual(backend.supportedInputKeys, [NFKInputImage, NFKInputPrompt])
        let text = try XCTUnwrap(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputPrompt: prompt])).embedding)
        let similarity = cosine(text.map(\.doubleValue), referenceOutput)
        print("VALIDATION PARITY clip-catalog-prompt: cosine \(similarity), \(tokenized) tokenizers read")
        XCTAssertGreaterThan(similarity, 0.999999, "the catalog's build embeds the prompt as the reference does")
        let image = try XCTUnwrap(try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: NFKMLXCLIPTests.solid(8, 8)])).embedding)
        XCTAssertEqual(image.count, text.count, "the image embeds into the prompt's space")
    }

    // MARK: BiSeNet

    // Segmentation logits against CoinCheung's own BiSeNetV1 on the released Cityscapes weights.
    // Comparing logits rather than the label map keeps the check sensitive — an argmax hides every
    // difference too small to flip a pixel's winner.
    func testBiSeNetMatchesTheReferenceLogits() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_BISENET")

        let net = NFKMLXBiSeNet.makeNet()
        try NFKMLXBiSeNet.loadWeights(into: net, from: weights("IK_VAL_BISENET"))
        net.train(false)

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let ours = net.logits(NFKMLXBiSeNetNet.normalized(inputTensor.reshaped([1, height, width, 3])))
        eval(ours)
        XCTAssertEqual(Array(ours.shape.dropFirst()), referenceOutput.shape, "same logit grid as the reference")

        let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        let classes = referenceOutput.shape[2]
        let ourLabels = ours.reshaped([-1, classes]).argMax(axis: -1).asArray(Int32.self)
        let referenceLabels = referenceOutput.reshaped([-1, classes]).argMax(axis: -1).asArray(Int32.self)
        let matching: Int = zip(ourLabels, referenceLabels).filter { (ours: Int32, reference: Int32) -> Bool in ours == reference }.count
        let agreement = Double(matching) / Double(ourLabels.count)
        print("VALIDATION PARITY bisenet: logit cosine \(similarity), label agreement \(agreement)")
        XCTAssertGreaterThan(similarity, 0.99, "the class logits match the reference implementation")
        XCTAssertGreaterThan(agreement, 0.99, "and the predicted labels agree")
    }

    // MARK: MODNet

    // The portrait matte against ZHKKKe's own MODNet on the released photographic checkpoint. The
    // network splits the work across three branches over one MobileNetV2 encoder, so a single alpha
    // comparison covers the semantic branch, the detail branch, and the fusion that combines them.
    func testMODNetMatchesTheReferenceMatte() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceAlpha) = try record("IK_PARITY_MODNET")

        let net = NFKMLXMODNet.makeNet()
        try NFKMLXMODNet.loadWeights(into: net, from: weights("IK_VAL_MODNET"))
        net.train(false)

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let alpha = net.matte(batched: inputTensor.reshaped([1, height, width, 3]))
        eval(alpha)
        XCTAssertEqual([alpha.shape[1], alpha.shape[2]], referenceAlpha.shape, "same matte size as the reference")

        let mine = alpha.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceAlpha.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        let error = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
        print("VALIDATION PARITY modnet: alpha cosine \(similarity), mean |difference| \(error)")
        XCTAssertGreaterThan(similarity, 0.99, "the matte matches the reference implementation")
        XCTAssertLessThan(error, 0.02, "and agrees pointwise, not just in shape")
    }

    // MARK: NAFNet

    // Restoration against megvii-research's own NAFNet on the released SIDD width-32 denoiser. The
    // model was previously untested against real weights purely because they were thought to be
    // Google-Drive-only; a Hugging Face mirror carries them.
    func testNAFNetMatchesTheReferenceRestoration() throws {
        try requireMLXRuntime()
        try assertImageParity("IK_PARITY_NAFNET", model: "nafnet") {
            try NFKMLXNAFNet.backend(weightsURL: weights("IK_VAL_NAFNET"))
        }
    }

    // MARK: LaMa

    // Inpainting against advimman's own FFCResNetGenerator on the released big-lama weights. This was
    // the sweep's one deliberately unmeasured model: its convolutions zero-padded where the reference
    // reflection-pads, an approximation that cost style transfer a 0.049 mean pixel error. The `raw`
    // seam is the generator's own output before compositing, so a mismatch there is the network while
    // a mismatch only in `output` is the paste-back.
    func testLaMaMatchesTheReferenceInpainting() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_LAMA")
        guard let path = config["IK_PARITY_LAMA"] else { throw XCTSkip("set IK_PARITY_LAMA") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let mask = try XCTUnwrap(arrays["mask"])                          // [H, W], 1 where regenerated

        let net = NFKMLXLaMaNet(NFKMLXLaMaConfiguration())
        try NFKMLXLaMa.loadWeights(into: net, from: weights("IK_VAL_LAMA"))
        net.train(false)

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let ours = net.inpaint(inputTensor, mask: mask.reshaped([height, width, 1]))
        eval(ours)
        XCTAssertEqual(ours.shape, referenceOutput.shape, "same inpainted size as the reference")

        let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        let error = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
        print("VALIDATION PARITY lama: inpainted cosine \(similarity), mean |difference| \(error)")
        XCTAssertGreaterThan(similarity, 0.99, "the inpainted result matches the reference implementation")
        XCTAssertLessThan(error, 0.02, "and agrees pixelwise, not just in shape")
    }

    // MARK: Video super-resolution (BasicVSR)

    // The upscaled clip against mmediting's own BasicVSRNet on the released REDS4 weights. The clip is
    // three genuinely translated crops, so SPyNet's flow, both propagation warps, and the
    // reconstructor all contribute to the number — a wrong flow or padding mode cannot hide.
    func testVideoSRMatchesTheReferenceClip() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_VIDEOSR"] else { throw XCTSkip("set IK_PARITY_VIDEOSR") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let frames = try XCTUnwrap(arrays["frames"])                      // [T, H, W, 3]
        let referenceOutput = try XCTUnwrap(arrays["output"])             // [T, 4H, 4W, 3]

        let net = NFKMLXVideoSRNet(.base)
        try NFKMLXVideoSR.loadWeights(into: net, from: weights("IK_VAL_VIDEOSR"))

        let clip = (0 ..< frames.shape[0]).map { frames[$0] }
        let outputs = net.upscaleSequence(clip)
        let ours = concatenated(outputs.map { $0.reshaped([1] + $0.shape) }, axis: 0)
        eval(ours)
        XCTAssertEqual(ours.shape, referenceOutput.shape, "same upscaled clip shape as the reference")

        let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        let error = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
        print("VALIDATION PARITY videosr: clip cosine \(similarity), mean |difference| \(error)")
        XCTAssertGreaterThan(similarity, 0.99, "the upscaled clip matches the reference implementation")
        XCTAssertLessThan(error, 0.05, "and agrees pointwise, not just in shape")
    }

    // A frame whose sides are not a multiple of the encoder's stride takes a different path: the
    // decoder's source pooling meets an odd dimension (the reference pools with `ceil_mode` and
    // `count_include_pad=False`, so a one-sample remainder averages to itself) and every upsampled
    // feature is cropped back to the skip's size. An even plate exercises neither, so the main parity
    // record cannot speak for a photo of arbitrary size.
    func testRVMMatchesTheReferenceOnAFrameThatIsNotAMultipleOfTheStride() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceAlpha) = try record("IK_PARITY_RVM_ODD")
        let net = NFKMLXRVMNet()
        try NFKMLXRVM.loadWeights(into: net, from: weights("IK_VAL_RVM"))
        net.train(false)

        let frame = inputTensor.reshaped([1, inputTensor.shape[0], inputTensor.shape[1], 3])
        let (_, alpha, _) = net.forward(frame, state: NFKMLXRVMNet.initialState)
        eval(alpha)

        let mine = alpha.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceAlpha.reshaped([-1]).asArray(Float.self).map(Double.init)
        XCTAssertEqual(mine.count, theirs.count, "same matte size as the reference")
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY rvm (odd size): alpha cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99, "the odd-dimension pooling and crops match the reference")
    }

    // MARK: RAFT

    // Optical flow against princeton-vl's own RAFT, on the released raft-things weights. The recurrent
    // update produces the eighth-resolution field; comparing that first separates the network from the
    // convex-mask upsampling that follows it.
    func testRAFTMatchesTheReferenceFlow() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_RAFT")
        guard let path = config["IK_PARITY_RAFT"] else { throw XCTSkip("set IK_PARITY_RAFT") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let second = try XCTUnwrap(arrays["frame1"])

        // The recurrent update is run the same number of times on both sides; a different count is a
        // different answer, so `run_reference.py raft` passes the port's default.
        let net = NFKMLXRAFT.makeNet()
        try NFKMLXRAFT.loadWeights(into: net, from: weights("IK_VAL_RAFT"))

        let ours = net.flowLow(inputTensor, second)
        eval(ours)
        XCTAssertEqual(ours.shape, referenceOutput.shape, "same flow grid as the reference")
        let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        let error = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
        print("VALIDATION PARITY raft: eighth-resolution flow cosine \(similarity), mean |difference| \(error)")
        XCTAssertGreaterThan(similarity, 0.99, "the flow field matches the reference implementation")

        if let referenceUp = arrays["flow_up"] {
            let full = net.flow(inputTensor, second)
            eval(full)
            let upSimilarity = cosine(full.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceUp.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY raft: full-resolution flow cosine \(upSimilarity)")
            XCTAssertGreaterThan(upSimilarity, 0.99, "and so does the upsampled field")
        }
    }

    // MARK: Audio tagger

    // AudioSet tag probabilities against PANNs' own Cnn14. Three seams in one record: the mel front end,
    // the clip embedding, and the probabilities. A sigmoid compresses most of the 527 classes toward
    // zero, so the embedding is where a network difference stays legible.
    func testAudioTaggerMatchesTheReferenceTags() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_AUDIOTAGGER"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_AUDIOTAGGER to an audio_tagger record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"])                  // [samples]
        let reference = try XCTUnwrap(arrays["output"]).asArray(Float.self).map(Double.init)

        let net = NFKMLXAudioTagger.makeNet()
        try NFKMLXAudioTagger.loadWeights(into: net, from: weights("IK_VAL_AUDIOTAGGER"))
        let mel = net.frontEnd.logMel(waveform.asArray(Float.self))
        eval(mel)

        if let referenceFeatures = arrays["features"] {
            XCTAssertEqual(Array(mel.shape.dropFirst()), referenceFeatures.shape, "same spectrogram grid")
            let similarity = cosine(mel.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    referenceFeatures.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY audio-tagger: mel cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.999, "the mel front end matches the reference")
        }
        if let referenceEmbedding = arrays["embedding"] {
            let ours = net.embedding(mel)
            eval(ours)
            let similarity = cosine(ours.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    referenceEmbedding.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY audio-tagger: embedding cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.999, "the clip embedding matches the reference")
        }

        let ours = sigmoid(net.logits(mel))
        eval(ours)
        let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, reference)
        let topReference = reference.enumerated().max { $0.element < $1.element }?.offset
        let topOurs = mine.enumerated().max { $0.element < $1.element }?.offset
        print("VALIDATION PARITY audio-tagger: tag cosine \(similarity), top class \(topOurs ?? -1) vs \(topReference ?? -1)")
        XCTAssertGreaterThan(similarity, 0.99, "the tag probabilities match the reference implementation")
        XCTAssertEqual(topOurs, topReference, "and the highest-scoring class is the same")
    }

    // MARK: Pose

    // Joint heatmaps against microsoft's own SimpleBaseline, run on the released ResNet-50 weights.
    // Comparing the heatmaps rather than the decoded joints keeps the check sensitive: an argmax reports
    // the same cell until a difference is large enough to move the peak.
    func testPoseMatchesTheReferenceHeatmaps() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_POSE")
        let net = NFKMLXPose.makeNet()
        try NFKMLXPose.loadWeights(into: net, from: weights("IK_VAL_POSE"))

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let ours = net.heatmaps(NFKMLXPoseNet.normalized(inputTensor).reshaped([1, height, width, 3]))
        eval(ours)

        XCTAssertEqual(Array(ours.shape.dropFirst()), referenceOutput.shape, "same heatmap grid per joint")
        let mine = ours.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)

        // Every joint's peak cell, which is what the decode reads.
        let joints = referenceOutput.shape[2]
        let ourPeaks = ours.reshaped([-1, joints]).argMax(axis: 0).asArray(Int32.self)
        let referencePeaks = referenceOutput.reshaped([-1, joints]).argMax(axis: 0).asArray(Int32.self)
        let agreement = Double(zip(ourPeaks, referencePeaks).filter(==).count) / Double(joints)
        print("VALIDATION PARITY pose: heatmap cosine \(similarity), peak agreement \(agreement)")
        XCTAssertGreaterThan(similarity, 0.99, "the joint heatmaps match the reference implementation")
        XCTAssertGreaterThan(agreement, 0.99, "and every joint peaks in the same cell")
    }

    // MARK: VAD

    // Frame-level speech probability against NeMo's own MarbleNet. The mel front end is inside the
    // comparison: both sides start from the same waveform and build their own features, so a window,
    // filterbank, or preemphasis difference shows up here.
    func testVADMatchesTheReferenceSpeechProbabilities() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_VAD"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_VAD to a vad record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"])                  // [samples]
        let reference = try XCTUnwrap(arrays["output"]).asArray(Float.self).map(Double.init)

        let net = NFKMLXVAD.makeNet()
        try NFKMLXVAD.loadWeights(into: net, from: weights("IK_VAL_VAD"))
        let samples = waveform.asArray(Float.self)

        // The mel spectrogram first: a front-end mismatch and an encoder mismatch look identical at the
        // output, and only one of them is worth reading the network for.
        if let referenceFeatures = arrays["features"] {
            let features = net.frontEnd.logMel(samples)
            eval(features)
            let mine = features.reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = referenceFeatures.reshaped([-1]).asArray(Float.self).map(Double.init)
            let featureSimilarity = cosine(mine, theirs)
            print("VALIDATION PARITY vad: mel cosine \(featureSimilarity) over \(mine.count) values")
            XCTAssertGreaterThan(featureSimilarity, 0.999, "the mel front end matches the reference")
        }

        let ours = net.speechProbabilities(samples, sampleRate: 16000).map(Double.init)

        XCTAssertEqual(ours.count, reference.count, "one probability per frame, as the reference emits")
        let similarity = cosine(ours, reference)
        let largest = zip(ours, reference).map { abs($0 - $1) }.max() ?? 1
        print("VALIDATION PARITY vad: cosine \(similarity), largest |difference| \(largest)")
        XCTAssertGreaterThan(similarity, 0.99, "the speech probabilities match the reference implementation")
        XCTAssertLessThan(largest, 0.02, "and agree frame by frame, not just in shape")
    }

    // MARK: SwinIR

    // Super-resolution output against the released classical-SR ×4 model. The input side must be a
    // multiple of the window size, so the reference record uses a 64×64 plate.
    func testSwinIRMatchesTheReferenceUpscale() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_SWINIR")
        let net = NFKMLXSwinIRNet(.classicalSRx4)
        try NFKMLXSwinIR.loadWeights(into: net, from: weights("IK_VAL_SWINIR"))

        let upscaled = net.upscale(inputTensor)                 // [4H, 4W, 3]
        eval(upscaled)
        let count = referenceOutput.size
        XCTAssertEqual(upscaled.size, count, "same upscaled volume as the reference")
        let ours = upscaled.reshaped([count]).asArray(Float.self).map(Double.init)
        let reference = referenceOutput.reshaped([count]).asArray(Float.self).map(Double.init)

        let similarity = cosine(ours, reference)
        let meanAbsolute = zip(ours, reference).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(count)
        print("VALIDATION PARITY swinir: cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.999, "the upscale matches the reference implementation")
        XCTAssertLessThan(meanAbsolute, 0.01, "and agrees pixelwise")
    }

    // The ×3 release is a different upsampler, not a different factor: one ×3 pixel-shuffle stage
    // where ×4 runs two ×2 stages. A checkpoint fits only its own scale, so this measures the
    // non-power-of-two path rather than repeating the ×4 one.
    func testSwinIRMatchesTheReferenceUpscaleAtScaleThree() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_SWINIR_X3")
        let net = try NFKMLXSwinIR.makeNet(.classicalSRx3)
        try NFKMLXSwinIR.loadWeights(into: net, from: weights("IK_VAL_SWINIR_X3"))

        let upscaled = net.upscale(inputTensor)                 // [3H, 3W, 3]
        eval(upscaled)
        XCTAssertEqual(upscaled.shape[0], inputTensor.shape[0] * 3, "a ×3 upsampler triples the side")
        let count = referenceOutput.size
        XCTAssertEqual(upscaled.size, count, "same upscaled volume as the reference")
        let ours = upscaled.reshaped([count]).asArray(Float.self).map(Double.init)
        let reference = referenceOutput.reshaped([count]).asArray(Float.self).map(Double.init)

        let similarity = cosine(ours, reference)
        let meanAbsolute = zip(ours, reference).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(count)
        print("VALIDATION PARITY swinir-x3: cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.999, "the ×3 upscale matches the reference implementation")
        XCTAssertLessThan(meanAbsolute, 0.01, "and agrees pixelwise")
    }

    // MARK: RetinaFace

    // The detector the CodeFormer reference pipeline runs. Compared BEFORE suppression, over the whole
    // prediction tensor: a detection-level match alone cannot separate a network mismatch from a
    // threshold or decoding difference, and this can. The anchors are checked too, since a wrong
    // anchor grid decodes plausible boxes in the wrong places.
    func testRetinaFaceMatchesTheReferenceDetector() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RETINAFACE"] else { throw XCTSkip("set IK_PARITY_RETINAFACE") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let input = try XCTUnwrap(arrays["input_image"])
        let referenceBoxes = try XCTUnwrap(arrays["output"])
        let referenceScores = try XCTUnwrap(arrays["scores"])
        let referenceLandmarks = try XCTUnwrap(arrays["landmark_offsets"])
        let referencePriors = try XCTUnwrap(arrays["priors"])

        let net = NFKMLXRetinaFace.makeNet()
        try NFKMLXRetinaFace.loadWeights(into: net, from: weights("IK_VAL_RETINAFACE"))

        let (height, width) = (input.shape[0], input.shape[1])
        let (boxes, scores, landmarks) = net(NFKMLXRetinaFace.prepared(input))
        eval(boxes, scores, landmarks)

        XCTAssertEqual(boxes.shape, referenceBoxes.shape, "the same anchor count as the reference")

        func similarity(_ ours: MLXArray, _ theirs: MLXArray) -> Double {
            cosine(ours.reshaped([-1]).asArray(Float.self).map(Double.init),
                   theirs.reshaped([-1]).asArray(Float.self).map(Double.init))
        }
        let boxSimilarity = similarity(boxes, referenceBoxes)
        let scoreSimilarity = similarity(scores, referenceScores)
        let landmarkSimilarity = similarity(landmarks, referenceLandmarks)
        print("VALIDATION PARITY retinaface: box cosine \(boxSimilarity), "
              + "score \(scoreSimilarity), landmark \(landmarkSimilarity)")
        XCTAssertGreaterThan(boxSimilarity, 0.9999, "the box head matches the reference")
        XCTAssertGreaterThan(scoreSimilarity, 0.9999, "the class head matches the reference")
        XCTAssertGreaterThan(landmarkSimilarity, 0.9999, "the landmark head matches the reference")

        // The anchor grid is generated, not learned, so it has to agree exactly.
        let ours = NFKMLXRetinaFace.anchors(height: height, width: width, configuration: net.configuration)
        eval(ours)
        XCTAssertEqual(ours.shape, referencePriors.shape)
        let anchorError = (ours - referencePriors).abs().max().item(Float.self)
        XCTAssertEqual(anchorError, 0, accuracy: 1e-6, "the anchors are the reference's")
    }

    // End to end through decoding and suppression, against the reference's own detect_faces.
    func testRetinaFaceDetectionsMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RETINAFACE"] else { throw XCTSkip("set IK_PARITY_RETINAFACE") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let input = try XCTUnwrap(arrays["input_image"])
        let reference = try XCTUnwrap(arrays["detections"])          // [n, 15]: box, score, 10 landmarks

        let net = NFKMLXRetinaFace.makeNet()
        try NFKMLXRetinaFace.loadWeights(into: net, from: weights("IK_VAL_RETINAFACE"))
        let found = NFKMLXRetinaFace.detect(tensor: input, using: net)

        let expected = reference.shape[0]
        XCTAssertEqual(found.count, expected, "the same faces as the reference")
        guard expected > 0, let first = found.first else { return }

        let values = reference[0].asArray(Float.self)
        let box = CGRect(x: CGFloat(values[0]), y: CGFloat(values[1]),
                         width: CGFloat(values[2] - values[0]), height: CGFloat(values[3] - values[1]))
        let intersection = first.boundingBox.intersection(box)
        let union = first.boundingBox.union(box)
        let iou = (intersection.width * intersection.height) / (union.width * union.height)
        print("VALIDATION PARITY retinaface: detections \(found.count)/\(expected), box IoU \(iou)")
        XCTAssertGreaterThan(iou, 0.99, "the box matches the reference's")
        XCTAssertEqual(Double(first.confidence), Double(values[4]), accuracy: 1e-4)

        for point in 0 ..< 5 {
            XCTAssertEqual(Double(first.landmarks[point].x), Double(values[5 + point * 2]), accuracy: 1,
                           "landmark \(point) x")
            XCTAssertEqual(Double(first.landmarks[point].y), Double(values[5 + point * 2 + 1]), accuracy: 1,
                           "landmark \(point) y")
        }
    }

    // MARK: Qwen3

    // The dense decoder against transformers' own Qwen3ForCausalLM on the released 0.6B weights.
    // Compared at the LOGITS first: a token match alone would hide a small numeric drift, and the
    // prefill covers every position rather than only the last.
    func testQwen3MatchesTheReferenceLogits() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3"], let directory = config["IK_VAL_QWEN3"] else {
            throw XCTSkip("set IK_PARITY_QWEN3 and IK_VAL_QWEN3")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        let release = URL(fileURLWithPath: directory)
        let configuration = try NFKMLXLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXLanguage.makeNet(configuration)
        try NFKMLXLanguage.loadWeights(into: net,
                                       from: release.appendingPathComponent("model.safetensors"))

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        XCTAssertEqual(logits.shape, [1, referenceLogits.shape[0], referenceLogits.shape[1]])

        let ours = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        let worst = zip(ours, theirs).map { abs($0 - $1) }.max() ?? 0
        print("VALIDATION PARITY qwen3: logit cosine \(similarity), worst |difference| \(worst)")
        XCTAssertGreaterThan(similarity, 0.9999, "the decoder matches the reference implementation")

        // The argmax at every position is what generation actually consumes.
        let vocabulary = referenceLogits.shape[1]
        for position in 0 ..< referenceLogits.shape[0] {
            let base = position * vocabulary
            let ourBest = (0 ..< vocabulary).max { ours[base + $0] < ours[base + $1] }
            let theirBest = (0 ..< vocabulary).max { theirs[base + $0] < theirs[base + $1] }
            XCTAssertEqual(ourBest, theirBest, "position \(position) predicts the same token")
        }
    }

    // Two released Qwen3-0.6B adapters held beside the weights at their own strengths, one over the query and
    // value projections and one over every projection, against PEFT's adapters active together at those
    // strengths (`set_adapter` and `set_scale`), at float32. The logits cover the prompt and the greedy
    // continuation the adapted reference wrote; the backend writes that continuation from the strengths a
    // request sets over adapters loaded at 1.
    func testQwen3HeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3_ADAPTERS"], let directory = config["IK_VAL_QWEN3"],
              let tldr = config["IK_VAL_LORA_QWEN3_06B_TLDR"],
              let recovery = config["IK_VAL_LORA_QWEN3_06B_RECOVERY"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_ADAPTERS, IK_VAL_QWEN3, IK_VAL_LORA_QWEN3_06B_TLDR, and "
                          + "IK_VAL_LORA_QWEN3_06B_RECOVERY")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let reference = try XCTUnwrap(arrays["output"])
        let release = URL(fileURLWithPath: directory)
        let adapters = [URL(fileURLWithPath: tldr), URL(fileURLWithPath: recovery)]
        XCTAssertEqual(strengths.count, adapters.count, "the record holds one strength per adapter")

        let (net, tokenizer) = try NFKMLXLanguage.loadedReleaseWithTokenizer(at: release, precision: .float32)
        let report = try NFKMLXDecoderAdapters.hold(zip(adapters, strengths).map { (url: $0, strength: $1) }, in: net)
        XCTAssertEqual(report, strengths)
        let sequence = tokens + continuation
        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        func logits(at run: [Float]) -> MLXArray {
            let logits = NFKMLXAdapterRun.$strengths.withValue(run) {
                net(MLXArray(sequence).reshaped([1, sequence.count]))[0]
            }
            eval(logits)
            return logits
        }
        let adapted = logits(at: strengths)
        XCTAssertEqual(adapted.shape, reference.shape)
        let similarity = cosine(adapted.reshaped([-1]).asArray(Float.self).map(Double.init), theirs)
        let worst = abs(adapted - reference).max().item(Float.self)
        print("VALIDATION PARITY qwen3-adapters: \(sequence.count) positions at strengths \(strengths), "
              + "logit cosine \(similarity), worst |difference| \(worst)")
        XCTAssertEqual(adapted.argMax(axis: -1).asArray(Int32.self), reference.argMax(axis: -1).asArray(Int32.self),
                       "every position predicts the reference's token")
        let control = cosine(logits(at: strengths.map { _ in 0 }).reshaped([-1]).asArray(Float.self).map(Double.init), theirs)
        print("VALIDATION PARITY qwen3-adapters: control at strength 0: logit cosine \(control)")
        XCTAssertLessThan(control, similarity, "the record tells the adapted model from the base")
        XCTAssertGreaterThan(similarity, 0.99999999999)

        let prompt = "Summarize: The committee met on Tuesday to review the budget and agreed to delay the vote."
        XCTAssertEqual(tokenizer.encode(prompt).map(\.int32Value), tokens, "the oracle's prompt")
        let backend = try NFKMLXLanguage.backend(directoryURL: release, loadOptions: NFKMLXLoadOptions([
            NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32,
            NFKModelLoadOptionAdapters: adapters.map { [NFKModelAdapterPath: $0.path, NFKModelAdapterStrength: 1] },
        ]))
        XCTAssertTrue(backend.supportedParameterKeys?.contains(NFKParameterAdapterStrengths) == true)
        let result = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: prompt],
            parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: continuation.count,
                         NFKParameterAdapterStrengths: strengths.map { NSNumber(value: $0) }]))
        let written = try XCTUnwrap(result.output(forKey: NFKOutputText) as? String)
        XCTAssertEqual(written, tokenizer.decode(continuation.map { NSNumber(value: $0) }),
                       "the backend writes the reference's continuation")
    }

    // Two released gemma-3-1b-it adapters held beside the decoder at their own strengths, one at float32 and one
    // at bfloat16, both over every attention and feed-forward projection, against PEFT's adapters active together
    // at those strengths, at float32: the logits over the prompt and the adapted model's greedy continuation.
    func testGemma3HeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA3_ADAPTERS"], let directory = config["IK_VAL_GEMMA3_1B"],
              let reasoning = config["IK_VAL_LORA_GEMMA3_1B_REASONING"],
              let router = config["IK_VAL_LORA_GEMMA3_1B_TOOL_ROUTER"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3_ADAPTERS, IK_VAL_GEMMA3_1B, IK_VAL_LORA_GEMMA3_1B_REASONING, and "
                          + "IK_VAL_LORA_GEMMA3_1B_TOOL_ROUTER")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let reference = try XCTUnwrap(arrays["output"])
        let release = URL(fileURLWithPath: directory)
        let adapters = [URL(fileURLWithPath: reasoning), URL(fileURLWithPath: router)]
        XCTAssertEqual(strengths.count, adapters.count, "the record holds one strength per adapter")

        let model = try NFKMLXGemma3.model(directoryURL: release, precision: .float32, residency: .resident)
        XCTAssertEqual(try NFKMLXGemma3.holdAdapters(zip(adapters, strengths).map { (url: $0, strength: $1) }, in: model),
                       strengths)
        let sequence = tokens + continuation
        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        func logits(at run: [Float]) -> MLXArray {
            let logits = NFKMLXAdapterRun.$strengths.withValue(run) {
                model.decoder(MLXArray(sequence).reshaped([1, sequence.count]))[0]
            }
            eval(logits)
            return logits
        }
        let adapted = logits(at: strengths)
        XCTAssertEqual(adapted.shape, reference.shape)
        let similarity = cosine(adapted.reshaped([-1]).asArray(Float.self).map(Double.init), theirs)
        let worst = abs(adapted - reference).max().item(Float.self)
        print("VALIDATION PARITY gemma3-adapters: \(sequence.count) positions at strengths \(strengths), "
              + "logit cosine \(similarity), worst |difference| \(worst)")
        XCTAssertEqual(adapted.argMax(axis: -1).asArray(Int32.self), reference.argMax(axis: -1).asArray(Int32.self),
                       "every position predicts the reference's token")
        let control = cosine(logits(at: strengths.map { _ in 0 }).reshaped([-1]).asArray(Float.self).map(Double.init), theirs)
        print("VALIDATION PARITY gemma3-adapters: control at strength 0: logit cosine \(control)")
        XCTAssertLessThan(control, similarity, "the record tells the adapted model from the base")
        XCTAssertGreaterThan(similarity, 0.99999999999)

        let prompt = "Summarize: The committee met on Tuesday to review the budget and agreed to delay the vote."
        XCTAssertEqual(model.promptTokens(prompt).map(Int32.init), tokens, "the oracle's prompt")
        NFKMLXReferenceModels.registerAll()
        let backend = try NFKMLXModelRegistry.backend(named: "gemma-3-1b-it", weightsURL: release, options: [
            NFKModelLoadOptionPrecision: NFKModelPrecisionFloat32,
            NFKModelLoadOptionAdapters: adapters.map { [NFKModelAdapterPath: $0.path, NFKModelAdapterStrength: 1] },
        ])
        XCTAssertTrue(backend.supportedParameterKeys?.contains(NFKParameterAdapterStrengths) == true)
        let result = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: prompt],
            parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: continuation.count,
                         NFKParameterAdapterStrengths: strengths.map { NSNumber(value: $0) }]))
        let written = try XCTUnwrap(result.output(forKey: NFKOutputText) as? String)
        XCTAssertEqual(written, model.decode(continuation.map(Int.init)), "the backend writes the reference's continuation")
    }

    // Two released gemma-4-E2B-it adapters held beside the decoder at their own strengths, one naming the conditional
    // model's `model.language_model.` layers and one the bare text model's `layers.`, against PEFT's adapters active
    // together at those strengths at float32 (`run_reference.py gemma4_adapters`): the logits over the prompt and the
    // adapted model's greedy continuation, and the adapters' own change to them.
    func testGemma4HeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_ADAPTERS"], let directory = config["IK_VAL_GEMMA4"],
              let duplex = config["IK_VAL_LORA_GEMMA4_E2B_DUPLEX"], let d1a = config["IK_VAL_LORA_GEMMA4_E2B_D1A"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_ADAPTERS, IK_VAL_GEMMA4, IK_VAL_LORA_GEMMA4_E2B_DUPLEX, and "
                          + "IK_VAL_LORA_GEMMA4_E2B_D1A")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let reference = try XCTUnwrap(arrays["output"]), referenceBase = try XCTUnwrap(arrays["base_output"])
        let release = URL(fileURLWithPath: directory)
        let adapters = zip([duplex, d1a], strengths).map { (url: URL(fileURLWithPath: $0), strength: $1) }

        // The float32 decoder is released before the backend loads its own, so one copy is held at a time.
        do {
            let net = NFKMLXGemmaLanguage.makeNet(try NFKMLXGemmaLanguage.configuration(
                fromHuggingFace: release.appendingPathComponent("config.json")))
            try NFKMLXGemmaLanguage.loadWeights(into: net, fromDirectory: release)
            XCTAssertEqual(try NFKMLXGemmaLanguage.holdAdapters(adapters, in: net, layerStream: nil), strengths)
            let sequence = MLXArray(tokens + continuation).reshaped([1, tokens.count + continuation.count])
            func logits(at run: [Float]) -> MLXArray {
                let logits = NFKMLXAdapterRun.$strengths.withValue(run) { net(sequence)[0] }
                eval(logits)
                return logits
            }
            let adapted = logits(at: strengths)
            let base = logits(at: strengths.map { _ in 0 })
            XCTAssertEqual(adapted.shape, reference.shape)
            func values(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
            let similarity = cosine(values(adapted), values(reference))
            let change = cosine(values(adapted - base), values(reference - referenceBase))
            print("VALIDATION PARITY gemma4-adapters: \(tokens.count + continuation.count) positions at strengths \(strengths), "
                  + "logit cosine \(similarity), the adapters' change \(change), base \(cosine(values(base), values(referenceBase)))")
            XCTAssertEqual(adapted.argMax(axis: -1).asArray(Int32.self), reference.argMax(axis: -1).asArray(Int32.self),
                           "every position predicts the reference's token")
            XCTAssertGreaterThan(similarity, 0.9999999999)
            XCTAssertGreaterThan(change, 0.9999, "the adapters change the logits as PEFT's do")
        }
        NFKMLXGPU.clearCache()

        // The backend, at the release's bfloat16 (float32 held resident exceeds a 32 GB Mac's working set), holds the
        // adapters, reads the prompt as the oracle's tokenizer did, and runs at a request's strengths.
        let backend = try XCTUnwrap(try NFKMLXGemmaLanguage.backend(directoryURL: release, precision: .checkpoint,
                                                                    residency: .resident, adapters: adapters)
                                    as? NFKMLXGemmaBackend)
        XCTAssertEqual(backend.adapterStrengths, strengths)
        XCTAssertTrue(backend.supportedParameterKeys.contains(NFKParameterAdapterStrengths))
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "Summarize: The committee met on Tuesday to review the budget and agreed to delay the vote."],
            parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: 1,
                         NFKParameterAdapterStrengths: strengths.map { NSNumber(value: $0) }])
        // The release's tokenizer adds no <bos> to a raw prompt; the backend opens a raw prompt with it.
        let tokenizer = try XCTUnwrap(NFKMLXGemmaTokenizer(directoryURL: release))
        let bos = try XCTUnwrap(tokenizer.id(forToken: "<bos>"))
        XCTAssertEqual(try backend.tokens(for: request), [bos] + tokens.map(Int.init), "the oracle's prompt after <bos>")
        XCTAssertNotNil(try backend.runInference(for: request).output(forKey: NFKOutputText) as? String)
    }

    // A released gemma-3n-E2B-it adapter over every attention and feed-forward projection held beside the decoder,
    // against PEFT's adapter at that strength at float32 (`run_reference.py gemma3n_adapters`): the logits over the
    // prompt and the adapted model's greedy continuation, and the adapter's own change to them. Its halves for the
    // key and value projections of the layers that read an earlier layer's keys and values are left out, as
    // transformers computes nothing from those projections.
    func testGemma3nHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA3N_ADAPTERS"], let directory = config["IK_VAL_GEMMA3N_E2B"],
              let bambara = config["IK_VAL_LORA_GEMMA3N_E2B_BAMBARA"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3N_ADAPTERS, IK_VAL_GEMMA3N_E2B, and IK_VAL_LORA_GEMMA3N_E2B_BAMBARA")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let reference = try XCTUnwrap(arrays["output"]), referenceBase = try XCTUnwrap(arrays["base_output"])
        let release = URL(fileURLWithPath: directory)
        let gemma = try NFKMLXGemma3n.load(directoryURL: release, precision: .float32)
        XCTAssertEqual(try NFKMLXGemma3n.holdAdapters([(URL(fileURLWithPath: bambara), strengths[0])], in: gemma), strengths)
        let sequence = MLXArray(tokens + continuation).reshaped([1, tokens.count + continuation.count])
        func logits(at run: [Float]) -> MLXArray {
            let logits = NFKMLXAdapterRun.$strengths.withValue(run) { gemma.model.decoder(sequence)[0] }
            eval(logits)
            return logits
        }
        let adapted = logits(at: strengths), base = logits(at: [0])
        func values(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        let similarity = cosine(values(adapted), values(reference))
        let change = cosine(values(adapted - base), values(reference - referenceBase))
        print("VALIDATION PARITY gemma3n-adapters: strengths \(strengths), logit cosine \(similarity), "
              + "the adapter's change \(change), base \(cosine(values(base), values(referenceBase)))")
        XCTAssertEqual(adapted.argMax(axis: -1).asArray(Int32.self), reference.argMax(axis: -1).asArray(Int32.self),
                       "every position predicts the reference's token")
        XCTAssertGreaterThan(similarity, 0.99999)
        XCTAssertGreaterThan(change, 0.9999, "the adapter changes the logits as PEFT's does")
    }

    /// Holds the two adapters `run_reference.py generated_decoder_adapters` made beside the record at `recordKey`
    /// and compares the logits `forward` gives over its tokens, at its strengths and at 0, with PEFT's: the
    /// adapted logits and the adapters' own change to them.
    private func checkGeneratedAdapters(recordKey: String, name: String,
                                        hold: ([(url: URL, strength: Float)]) throws -> [Float],
                                        forward: (MLXArray) -> MLXArray) throws {
        guard let path = config[recordKey] else { throw XCTSkip("set \(recordKey)") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let folder = URL(fileURLWithPath: path).deletingPathExtension().appendingPathExtension("adapters")
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let adapters = strengths.enumerated().map { index, strength in
            (url: folder.appendingPathComponent("adapter\(index)/adapter_model.safetensors"), strength: strength)
        }
        XCTAssertEqual(try hold(adapters), strengths)
        let tokens = MLXArray(try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)).reshaped([1, -1])
        func logits(at run: [Float]) -> MLXArray {
            let logits = NFKMLXAdapterRun.$strengths.withValue(run) { forward(tokens)[0] }
            eval(logits)
            return logits
        }
        let adapted = logits(at: strengths), base = logits(at: strengths.map { _ in 0 })
        let reference = try XCTUnwrap(arrays["output"]), referenceBase = try XCTUnwrap(arrays["base_output"])
        func values(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        let similarity = cosine(values(adapted), values(reference))
        let change = cosine(values(adapted - base), values(reference - referenceBase))
        print("VALIDATION PARITY \(name)-adapters: strengths \(strengths), logit cosine \(similarity), "
              + "the adapters' change \(change), base \(cosine(values(base), values(referenceBase)))")
        XCTAssertEqual(adapted.argMax(axis: -1).asArray(Int32.self), reference.argMax(axis: -1).asArray(Int32.self),
                       "every position predicts the reference's token")
        XCTAssertGreaterThan(similarity, 0.99999)
        XCTAssertGreaterThan(change, 0.9999, "the adapters change the logits as PEFT's do")
    }

    // Granite 4.0-H 1B's Mamba-2, attention, and shared feed-forward projections with two PEFT adapters held
    // beside them (`generated_decoder_adapters` on IK_VAL_GRANITE).
    func testGraniteHybridHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_GRANITE"] else { throw XCTSkip("set IK_VAL_GRANITE") }
        let release = URL(fileURLWithPath: directory)
        let net = NFKMLXGraniteHybrid.makeNet(try NFKMLXGraniteHybrid.configuration(fromDirectory: release))
        try NFKMLXGraniteHybrid.loadWeights(into: net, fromDirectory: release, precision: .float32)
        try checkGeneratedAdapters(recordKey: "IK_PARITY_GRANITE_ADAPTERS", name: "granite-4.0-h-1b",
                                   hold: { try NFKMLXDecoderAdapters.hold($0, in: net) }, forward: { net($0) })
    }

    // Nemotron Nano 9B v2 cut to fifteen layers, whose Mamba-2, attention, and MLP projections transformers names
    // under `backbone.`, with two PEFT adapters held beside them (`generated_decoder_adapters` on
    // IK_VAL_NEMOTRON_CUT15).
    func testNemotronHHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_NEMOTRON_CUT15"] else { throw XCTSkip("set IK_VAL_NEMOTRON_CUT15") }
        let release = URL(fileURLWithPath: directory)
        let net = NFKMLXNemotronH.makeNet(try NFKMLXNemotronH.configuration(fromDirectory: release))
        try NFKMLXNemotronH.loadWeights(into: net, fromDirectory: release, precision: .float32)
        try checkGeneratedAdapters(recordKey: "IK_PARITY_NEMOTRON_H_ADAPTERS", name: "nemotron-h-cut15",
                                   hold: { try NFKMLXNemotronH.holdAdapters($0, in: net) }, forward: { net($0) })
    }

    // HY-MT1.5 1.8B, the dense Hunyuan decoder the translation backend runs, with two PEFT adapters held beside it
    // (`generated_decoder_adapters` on IK_VAL_HYMT15_1_8B).
    func testHYMTHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_HYMT15_1_8B"] else { throw XCTSkip("set IK_VAL_HYMT15_1_8B") }
        let (net, _) = try NFKMLXLanguage.loadedReleaseWithTokenizer(at: URL(fileURLWithPath: directory), precision: .float32)
        try checkGeneratedAdapters(recordKey: "IK_PARITY_HYMT_ADAPTERS", name: "hy-mt1.5-1.8b",
                                   hold: { try NFKMLXDecoderAdapters.hold($0, in: net) }, forward: { net($0) })
    }

    // Two released whisper-small adapters held beside the weights at their own strengths, one over the attention
    // and feed-forward projections and one over the query and value projections, against PEFT's adapters active
    // together at those strengths, at float32. The port reads transformers' log-mel as given and the record's
    // tokens, so the decoder's logits at every position compare the network and its adapters alone.
    func testWhisperHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_WHISPER_ADAPTERS"], let weights = config["IK_VAL_WHISPER_SMALL"],
              let hadra = config["IK_VAL_LORA_WHISPER_SMALL_HADRA"],
              let igbo = config["IK_VAL_LORA_WHISPER_SMALL_IGBO"] else {
            throw XCTSkip("set IK_PARITY_WHISPER_ADAPTERS, IK_VAL_WHISPER_SMALL, IK_VAL_LORA_WHISPER_SMALL_HADRA, and "
                          + "IK_VAL_LORA_WHISPER_SMALL_IGBO")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let mel = try XCTUnwrap(arrays["mel"])                      // [frames, mels]
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let reference = try XCTUnwrap(arrays["output"])
        let adapters = [URL(fileURLWithPath: hadra), URL(fileURLWithPath: igbo)]
        XCTAssertEqual(strengths.count, adapters.count, "the record holds one strength per adapter")

        let net = NFKMLXWhisperNet(NFKMLXWhisper.configuration(for: .small))
        try NFKMLXWhisper.loadWeights(into: net, from: URL(fileURLWithPath: weights), precision: .float32)
        try NFKMLXDecoderAdapters.hold(zip(adapters, strengths).map { (url: $0, strength: $1) }, in: net,
                                       modulePath: NFKMLXWhisper.adapterModulePath)
        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        func logits(at run: [Float]) -> MLXArray {
            let logits = NFKMLXAdapterRun.$strengths.withValue(run) {
                net.decoder(MLXArray(tokens).reshaped([1, tokens.count]), audio: net.encoder(mel.expandedDimensions(axis: 0)))[0]
            }
            eval(logits)
            return logits
        }
        let adapted = logits(at: strengths)
        XCTAssertEqual(adapted.shape, reference.shape)
        let similarity = cosine(adapted.reshaped([-1]).asArray(Float.self).map(Double.init), theirs)
        let worst = abs(adapted - reference).max().item(Float.self)
        print("VALIDATION PARITY whisper-adapters: \(tokens.count) positions at strengths \(strengths), "
              + "logit cosine \(similarity), worst |difference| \(worst)")
        XCTAssertEqual(adapted.argMax(axis: -1).asArray(Int32.self), reference.argMax(axis: -1).asArray(Int32.self),
                       "every position predicts the reference's token")
        let base = logits(at: strengths.map { _ in 0 })
        let control = cosine(base.reshaped([-1]).asArray(Float.self).map(Double.init), theirs)
        print("VALIDATION PARITY whisper-adapters: control at strength 0: logit cosine \(control)")
        XCTAssertLessThan(control, similarity, "the record tells the adapted model from the base")
        // The port follows openai-whisper's arithmetic, so its base logits sit a float32 distance from transformers';
        // the adapters' own change to the logits is compared apart from it.
        let referenceBase = try XCTUnwrap(arrays["base_output"])
        let baseSimilarity = cosine(base.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    referenceBase.reshaped([-1]).asArray(Float.self).map(Double.init))
        let change = cosine((adapted - base).reshaped([-1]).asArray(Float.self).map(Double.init),
                            (reference - referenceBase).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY whisper-adapters: base network logit cosine \(baseSimilarity); the adapters' change to "
              + "the logits, cosine \(change)")
        XCTAssertGreaterThan(similarity, 0.9999999)
        XCTAssertGreaterThan(change, 0.9999999)
    }

    // MARK: Qwen3-Embedding

    // The retrieval task the embedding record is measured on, declared identically to the oracle's so
    // the tokenizer-agreement check reproduces the reference's ids from the text.
    private static let embeddingTask =
        "Given a web search query, retrieve relevant passages that answer the query"

    // The embedder against the model card's own transformers recipe on the released 0.6B weights: the
    // base decoder's last hidden state, pooled at the LAST token and L2-normalized. The record carries
    // the reference's ids, so this feeds them and compares the embedding — isolating the network and
    // pooling from the tokenizer, which the next test covers on its own.
    func testQwen3EmbeddingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3_EMBEDDING"],
              let directory = config["IK_VAL_QWEN3_EMBEDDING"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_EMBEDDING and IK_VAL_QWEN3_EMBEDDING")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let queryTokens = try XCTUnwrap(arrays["query_tokens"]).asArray(Int32.self).map(Int.init)
        let documentTokens = try XCTUnwrap(arrays["document_tokens"]).asArray(Int32.self).map(Int.init)
        let referenceQuery = try XCTUnwrap(arrays["output"]).asArray(Float.self).map(Double.init)
        let referenceDocument = try XCTUnwrap(arrays["document_embedding"]).asArray(Float.self).map(Double.init)
        let referenceScore = Double(try XCTUnwrap(arrays["score"]).asArray(Float.self)[0])

        let release = URL(fileURLWithPath: directory)
        let configuration = try NFKMLXLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXLanguage.makeNet(configuration)
        // The released checkpoint is the base model (no `model.` prefix), so the embedder's own loader
        // reads it rather than the causal-LM loader.
        try NFKMLXQwen3Embedding.loadWeights(into: net, fromDirectory: release)
        // The recorded ids already carry the appended end token, so the embedder must not add another.
        let embedder = NFKMLXTextEmbedder(net: net, configuration:
            NFKMLXTextEmbedderConfiguration(pooling: .lastToken, appendedToken: nil, normalizes: true))

        let ourQuery = embedder.embed(tokens: queryTokens)
        let ourDocument = embedder.embed(tokens: documentTokens)
        eval(ourQuery, ourDocument)
        let query = ourQuery.asArray(Float.self).map(Double.init)
        let document = ourDocument.asArray(Float.self).map(Double.init)

        let querySimilarity = cosine(query, referenceQuery)
        let documentSimilarity = cosine(document, referenceDocument)
        let score = zip(query, document).map(*).reduce(0, +)
        print("VALIDATION PARITY qwen3-embedding: query cosine \(querySimilarity), "
              + "document cosine \(documentSimilarity), retrieval score \(score) vs \(referenceScore)")
        XCTAssertGreaterThan(querySimilarity, 0.9999, "the query embedding matches the reference")
        XCTAssertGreaterThan(documentSimilarity, 0.9999, "the document embedding matches the reference")
        XCTAssertEqual(score, referenceScore, accuracy: 1e-3, "the retrieval score matches end to end")
    }

    // Token-for-token agreement with the reference tokenizer, so the ids the network reads are the ids
    // the reference read. The GPT-2 default pre-tokenization would produce different, valid-looking ids
    // for the same text, which no embedding would ever reveal.
    func testQwen3EmbeddingTokenizerMatchesTheReference() throws {
        guard let path = config["IK_PARITY_QWEN3_EMBEDDING"],
              let directory = config["IK_VAL_QWEN3_EMBEDDING"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_EMBEDDING and IK_VAL_QWEN3_EMBEDDING")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceQuery = try XCTUnwrap(arrays["query_tokens"]).asArray(Int32.self).map(Int.init)
        let referenceDocument = try XCTUnwrap(arrays["document_tokens"]).asArray(Int32.self).map(Int.init)

        let release = URL(fileURLWithPath: directory)
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: release))
        let (specials, _) = NFKMLXLanguage.specialTokens(inDirectory: release)
        let endToken = specials["<|endoftext|>"] ?? 151_643

        let query = NFKMLXQwen3Embedding.instruct(task: Self.embeddingTask,
                                                  query: "What is the capital of China?")
        let queryIds = tokenizer.encode(query).map(\.intValue) + [endToken]
        let documentIds = tokenizer.encode("The capital of China is Beijing.").map(\.intValue) + [endToken]

        XCTAssertEqual(queryIds, referenceQuery, "the query tokenizes to the reference's ids")
        XCTAssertEqual(documentIds, referenceDocument, "the document tokenizes to the reference's ids")
    }

    // MARK: EmbeddingGemma

    // The bidirectional Gemma 3 encoder + mean pooling + Dense bottleneck against the
    // sentence-transformers pipeline on the released 300M weights. The record carries the reference's
    // per-layer hidden states, so a divergence is located to a layer rather than guessed from the
    // embedding — the harness that debugged the Gemma 4 decoder here.
    func testEmbeddingGemmaMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_EMBEDDINGGEMMA"],
              let directory = config["IK_VAL_EMBEDDINGGEMMA"] else {
            throw XCTSkip("set IK_PARITY_EMBEDDINGGEMMA and IK_VAL_EMBEDDINGGEMMA")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let queryTokens = try XCTUnwrap(arrays["query_tokens"]).asArray(Int32.self).map(Int.init)
        let documentTokens = try XCTUnwrap(arrays["document_tokens"]).asArray(Int32.self).map(Int.init)
        let referenceQuery = try XCTUnwrap(arrays["output"]).asArray(Float.self).map(Double.init)
        let referenceDocument = try XCTUnwrap(arrays["document_embedding"]).asArray(Float.self).map(Double.init)
        let referenceScore = Double(try XCTUnwrap(arrays["score"]).asArray(Float.self)[0])

        let release = URL(fileURLWithPath: directory)
        let net = NFKMLXGemma3EncoderNet(.embeddingGemma300M)
        let (dense2, dense3) = try NFKMLXEmbeddingGemma.loadWeights(into: net, fromDirectory: release)

        // The recorded ids already carry BOS and EOS, so the embedder must not add its own markers.
        let embedder = NFKMLXEmbeddingGemmaEmbedder(
            net: net, dense2: dense2, dense3: dense3,
            configuration: NFKMLXEmbeddingGemmaConfiguration(prependedToken: nil, appendedToken: nil))

        // Per-layer isolation over the query, which is what locates a Gemma convention mistake.
        let states = net.layerStates(MLXArray(queryTokens.map(Int32.init)).reshaped([1, queryTokens.count]))
        eval(states)
        var firstBad: Int?
        var report = [String]()
        for (index, state) in states.enumerated() {
            guard let reference = arrays["hidden.\(index)"] else { break }
            let mine = state[0].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            let similarity = cosine(mine, theirs)
            let name = index == 0 ? "embedding" : "after layer \(index - 1)"
            report.append(String(format: "  %-18s cosine %.10f", (name as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation embeddinggemma:\n" + report.joined(separator: "\n"))
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let ourQuery = embedder.embed(tokens: queryTokens)
        let ourDocument = embedder.embed(tokens: documentTokens)
        eval(ourQuery, ourDocument)
        let query = ourQuery.asArray(Float.self).map(Double.init)
        let document = ourDocument.asArray(Float.self).map(Double.init)
        let querySimilarity = cosine(query, referenceQuery)
        let documentSimilarity = cosine(document, referenceDocument)
        let score = zip(query, document).map(*).reduce(0, +)
        print("VALIDATION PARITY embeddinggemma: query cosine \(querySimilarity), "
              + "document cosine \(documentSimilarity), retrieval score \(score) vs \(referenceScore)")
        XCTAssertGreaterThan(querySimilarity, 0.9999, "the query embedding matches the reference")
        XCTAssertGreaterThan(documentSimilarity, 0.9999, "the document embedding matches the reference")
        XCTAssertEqual(score, referenceScore, accuracy: 1e-3, "the retrieval score matches end to end")
    }

    // Token-for-token agreement with the reference tokenizer. Gemma's tokenizer is a SentencePiece
    // unigram model; NFKUnigramTokenizer reads the converted unigram.json, and the embedder wraps its
    // content ids in BOS and EOS. The whole path reproduces the reference's ids or the network reads a
    // different sentence.
    func testEmbeddingGemmaTokenizerMatchesTheReference() throws {
        guard let path = config["IK_PARITY_EMBEDDINGGEMMA"],
              let directory = config["IK_VAL_EMBEDDINGGEMMA"] else {
            throw XCTSkip("set IK_PARITY_EMBEDDINGGEMMA and IK_VAL_EMBEDDINGGEMMA")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceQuery = try XCTUnwrap(arrays["query_tokens"]).asArray(Int32.self).map(Int.init)
        let referenceDocument = try XCTUnwrap(arrays["document_tokens"]).asArray(Int32.self).map(Int.init)

        let release = URL(fileURLWithPath: directory)
        let tokenizer = try XCTUnwrap(NFKMLXGemmaTokenizer(directoryURL: release))
        // BOS then the content ids then EOS, which is what the embedder builds around the tokenizer.
        func wrapped(_ text: String) -> [Int] {
            [2] + tokenizer.encode(text) + [1]
        }
        XCTAssertEqual(wrapped(NFKMLXEmbeddingGemma.query("What is the capital of China?")),
                       referenceQuery, "the query tokenizes to the reference's ids")
        XCTAssertEqual(wrapped(NFKMLXEmbeddingGemma.document("The capital of China is Beijing.")),
                       referenceDocument, "the document tokenizes to the reference's ids")
    }

    // MARK: ModernBERT reranker

    private static let rerankQuery = "What is the capital of France?"
    private static let rerankRelevant =
        "Paris is the capital and most populous city of France. Situated on the river Seine "
        + "in the north of the country, it has been a major European centre of finance, "
        + "diplomacy, commerce, fashion, and art for centuries. The city is home to landmarks "
        + "such as the Eiffel Tower, the Louvre, and the cathedral of Notre-Dame, and its "
        + "metropolitan area is among the largest in Europe."
    private static let rerankIrrelevant =
        "The Great Barrier Reef is the world's largest coral reef system, off Australia."

    // The cross-encoder against transformers' own ModernBertForSequenceClassification on the released
    // gte-reranker weights. The relevant pair is long enough to engage the local sliding window, and
    // the record carries its per-layer hidden states so a wrong window or convention is located.
    func testModernBertRerankerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_MODERNBERT_RERANKER"],
              let directory = config["IK_VAL_MODERNBERT_RERANKER"] else {
            throw XCTSkip("set IK_PARITY_MODERNBERT_RERANKER and IK_VAL_MODERNBERT_RERANKER")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let relevantTokens = try XCTUnwrap(arrays["relevant_tokens"]).asArray(Int32.self).map(Int.init)
        let irrelevantTokens = try XCTUnwrap(arrays["irrelevant_tokens"]).asArray(Int32.self).map(Int.init)
        let referenceRelevant = Double(try XCTUnwrap(arrays["output"]).asArray(Float.self)[0])
        let referenceIrrelevant = Double(try XCTUnwrap(arrays["irrelevant_score"]).asArray(Float.self)[0])

        let release = URL(fileURLWithPath: directory)
        let net = NFKMLXModernBertRerankerNet(.gteReranker)
        try NFKMLXModernBERTReranker.loadWeights(into: net, fromDirectory: release)

        // Per-layer isolation over the relevant pair, which is what locates a window or norm mistake.
        let states = net.model.layerStates(MLXArray(relevantTokens.map(Int32.init)).reshaped([1, relevantTokens.count]))
        eval(states)
        var firstBad: Int?
        var report = [String]()
        for (index, state) in states.enumerated() {
            guard let reference = arrays["hidden.\(index)"] else { break }
            let mine = state[0].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            let similarity = cosine(mine, theirs)
            report.append(String(format: "  %-16s cosine %.10f", ((index == 0 ? "embedding" : "after layer \(index - 1)") as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation modernbert-reranker:\n" + report.joined(separator: "\n"))
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let relevant = Double(net.score(tokens: relevantTokens).asArray(Float.self)[0])
        let irrelevant = Double(net.score(tokens: irrelevantTokens).asArray(Float.self)[0])
        print("VALIDATION PARITY modernbert-reranker: relevant \(relevant) vs \(referenceRelevant), "
              + "irrelevant \(irrelevant) vs \(referenceIrrelevant)")
        XCTAssertEqual(relevant, referenceRelevant, accuracy: 5e-3, "the relevant score matches")
        XCTAssertEqual(irrelevant, referenceIrrelevant, accuracy: 5e-3, "the irrelevant score matches")
        XCTAssertGreaterThan(relevant, irrelevant, "the reranker ranks the relevant document first")

        // The public ranking API over real weights: the relevant document sorts ahead of the other.
        let reranker = try NFKMLXModernBERTReranker.reranker(directoryURL: release)
        let ranked = reranker.rankedIndices(query: Self.rerankQuery,
                                            documents: [Self.rerankIrrelevant, Self.rerankRelevant])
        XCTAssertEqual(ranked.map(\.intValue), [1, 0], "the reranking puts the relevant document first")
    }

    // Token-for-token agreement: the byte-level BPE tokenizer plus the [CLS] query [SEP] document [SEP]
    // wrapping reproduces the reference's ids.
    func testModernBertRerankerTokenizerMatchesTheReference() throws {
        guard let path = config["IK_PARITY_MODERNBERT_RERANKER"],
              let directory = config["IK_VAL_MODERNBERT_RERANKER"] else {
            throw XCTSkip("set IK_PARITY_MODERNBERT_RERANKER and IK_VAL_MODERNBERT_RERANKER")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceRelevant = try XCTUnwrap(arrays["relevant_tokens"]).asArray(Int32.self).map(Int.init)
        let referenceIrrelevant = try XCTUnwrap(arrays["irrelevant_tokens"]).asArray(Int32.self).map(Int.init)

        let reranker = try NFKMLXModernBERTReranker.reranker(directoryURL: URL(fileURLWithPath: directory))
        XCTAssertEqual(reranker.tokens(query: Self.rerankQuery, document: Self.rerankRelevant),
                       referenceRelevant, "the relevant pair tokenizes to the reference's ids")
        XCTAssertEqual(reranker.tokens(query: Self.rerankQuery, document: Self.rerankIrrelevant),
                       referenceIrrelevant, "the irrelevant pair tokenizes to the reference's ids")
    }

    // MARK: Laya (typed decisions)

    private static let layaState =
        "Subject: Payouts failing for three days. Hello, my weekly payouts to my bank account have failed "
        + "three times in a row since Monday with the message 'transfer rejected by the receiving bank'. "
        + "I have not changed my account details, the account is open, and other merchants pay into it "
        + "without any problem. Support chat told me to wait 48 hours and it has now been 72. I have "
        + "staff to pay on Friday and need this resolved today. Account id 88213, plan Pro, region EU. "
        + "Please escalate this to someone who can actually look at the transfer logs. Thanks, Dana."
    private static let layaRecord: [String: Any] = [
        "account": 88213, "body": "Where is my refund? It was promised in 5 business days.", "plan": "Pro",
        "priority": 2.5, "tags": ["billing", "refund"], "vip": true, "note": NSNull(),
    ]
    /// The oracle's four questions, in its order: a described choice, an undescribed six-way choice
    /// (the `choice:6-10` temperature bucket), a three-level score, and a noul with meanings.
    private static let layaQuestions: [NFKDecisionQuestion] = [
        NFKDecisionQuestion.choiceQuestion(withInstructions: "Which team should handle this?",
                                           options: ["billing", "technical", "sales"],
                                           descriptions: ["billing": "Payments, invoicing, refunds",
                                                          "technical": "Bugs, outages, integrations"]),
        NFKDecisionQuestion.choiceQuestion(withInstructions: "What is the message mainly about?",
                                           options: ["payouts", "refunds", "login", "pricing", "bug report", "other"]),
        NFKDecisionQuestion.scoreQuestion(withInstructions: "How severe is the problem?", levels: ["low", "medium", "high"]),
        NFKDecisionQuestion.noulQuestion(withInstructions: "The customer needs an answer today.",
                                         trueMeaning: "the customer states or implies a deadline within a day",
                                         falseMeaning: "no deadline is stated or implied"),
    ]

    /// One Laya variant against the release's own inference code: the prompt token for token, the raw
    /// marker logits over the reference's ids, the calibrated probabilities the API answers with, the
    /// act probability, the record state's serialization byte for byte, and for the first question the
    /// encoder's per-layer states and the decision head's output through the isolation harness.
    private func layaParity(name: String, recordKey: String, directory: URL) throws {
        guard let path = config[recordKey], let root = config["IK_VAL_LAYA"] else {
            throw XCTSkip("set \(recordKey) and IK_VAL_LAYA")
        }
        _ = root
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let laya = try NFKMLXLaya.laya(directoryURL: directory)

        let serialized = NFKMLXLayaPrompt.serialize(state: Self.layaRecord)
        XCTAssertEqual(Array(serialized.utf8).map { Int32($0) },
                       try XCTUnwrap(arrays["record_bytes"]).asArray(Int32.self), "the record serializes as the reference writes it")

        var worstLogitCosine = 1.0
        var worstProbabilityGap: Float = 0
        for (prefix, state) in [("q", Self.layaState as Any), ("d", Self.layaRecord as Any)] {
            for (index, question) in Self.layaQuestions.enumerated() {
                let key = "\(prefix)\(index)"
                let referenceIds = try XCTUnwrap(arrays["\(key).ids"]).asArray(Int32.self).map(Int.init)
                let referenceMarkers = try XCTUnwrap(arrays["\(key).markers"]).asArray(Int32.self).map(Int.init)
                let prompt = try XCTUnwrap(laya.prompt(state: state, question: question))
                XCTAssertEqual(prompt.tokens, referenceIds, "\(name) \(key): the prompt tokenizes to the reference's ids")
                XCTAssertEqual(prompt.markers, referenceMarkers, "\(name) \(key): the markers sit where the reference puts them")

                let (logits, act) = laya.net.forward(tokens: referenceIds, markers: referenceMarkers, type: question.type)
                eval(logits, act)
                let mine = logits.asArray(Float.self).map(Double.init)
                let theirs = try XCTUnwrap(arrays["\(key).logits"]).asArray(Float.self).map(Double.init)
                let similarity = cosine(mine, theirs)
                worstLogitCosine = min(worstLogitCosine, similarity)
                let gap = zip(mine, theirs).map { abs($0 - $1) }.max() ?? 0
                XCTAssertGreaterThan(similarity, 0.9999, "\(name) \(key): logits")
                XCTAssertLessThan(gap, 2e-2, "\(name) \(key): the largest logit difference")

                let distribution = laya.distribution(state: state, question: question)
                let referenceProbabilities = try XCTUnwrap(arrays["\(key).probabilities"]).asArray(Float.self)
                XCTAssertEqual(distribution.probabilities.count, referenceProbabilities.count)
                for (a, b) in zip(distribution.probabilities, referenceProbabilities) {
                    worstProbabilityGap = max(worstProbabilityGap, abs(a - b))
                    XCTAssertEqual(a, b, accuracy: 2e-3, "\(name) \(key): a calibrated probability")
                }
                let referenceAct = try XCTUnwrap(arrays["\(key).act_probability"]).asArray(Float.self)[0]
                XCTAssertEqual(distribution.actProbability, referenceAct, accuracy: 2e-3, "\(name) \(key): the act probability")

                if prefix == "q", index == 0 {
                    let states = laya.net.encoder.layerStates(MLXArray(referenceIds.map(Int32.init)).reshaped([1, referenceIds.count]))
                    eval(states)
                    var firstBad: Int?
                    var report = [String]()
                    for (layer, state) in states.enumerated() {
                        guard let reference = arrays["hidden.\(layer)"] else { break }
                        let similarity = cosine(state[0].reshaped([-1]).asArray(Float.self).map(Double.init),
                                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
                        report.append(String(format: "  %-16s cosine %.10f", ((layer == 0 ? "embedding" : "after layer \(layer - 1)") as NSString).utf8String!, similarity))
                        if similarity < 0.9999 && firstBad == nil { firstBad = layer }
                    }
                    let headOut = laya.net.headStates(tokens: referenceIds, type: question.type)[0]
                    eval(headOut)
                    let headSimilarity = cosine(headOut.reshaped([-1]).asArray(Float.self).map(Double.init),
                                                try XCTUnwrap(arrays["head_out"]).reshaped([-1]).asArray(Float.self).map(Double.init))
                    report.append(String(format: "  %-16s cosine %.10f", ("decision head" as NSString).utf8String!, headSimilarity))
                    print("VALIDATION isolation \(name):\n" + report.joined(separator: "\n"))
                    XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")
                    XCTAssertGreaterThan(headSimilarity, 0.9999, "the decision head's output")
                }
            }
        }
        print("VALIDATION PARITY \(name): worst logit cosine \(worstLogitCosine), worst probability gap \(worstProbabilityGap)")

        // The public API over real weights: the choice the reference picked is the one answered.
        let answers = laya.decide(state: Self.layaState, questions: ["department": Self.layaQuestions[0], "urgent": Self.layaQuestions[3]])
        let referenceChoice = Int(try XCTUnwrap(arrays["q0.choice"]).asArray(Int32.self)[0])
        XCTAssertEqual(answers["department"]?.choice, Self.layaQuestions[0].options[referenceChoice])
        XCTAssertEqual(answers["urgent"]?.probability ?? -1, Double(try XCTUnwrap(arrays["q3.noul"]).asArray(Float.self)[0]), accuracy: 2e-3)
    }

    func testLayaMatchesTheReference() throws {
        guard let root = config["IK_VAL_LAYA"] else { throw XCTSkip("set IK_VAL_LAYA") }
        try layaParity(name: "laya", recordKey: "IK_PARITY_LAYA", directory: URL(fileURLWithPath: root))
    }

    func testLayaTypedDecisionsMatchesTheReference() throws {
        guard let root = config["IK_VAL_LAYA"] else { throw XCTSkip("set IK_VAL_LAYA") }
        try layaParity(name: "laya-typed-decisions", recordKey: "IK_PARITY_LAYA_TYPED_DECISIONS",
                       directory: URL(fileURLWithPath: root).appendingPathComponent("typed-decisions"))
    }

    // The multilingual variant is mmBERT-base: a local rotary base equal to the global one, and Gemma's
    // tokenizer under a Metaspace pre-tokenizer, which is what this covers beyond the other two.
    func testLayaMultilingualMatchesTheReference() throws {
        guard let root = config["IK_VAL_LAYA"] else { throw XCTSkip("set IK_VAL_LAYA") }
        try layaParity(name: "laya-multilingual", recordKey: "IK_PARITY_LAYA_MULTILINGUAL",
                       directory: URL(fileURLWithPath: root).appendingPathComponent("multilingual"))
    }

    // MARK: SmolVLM2 (vision-language)

    // The whole VLM against transformers' own SmolVLMForConditionalGeneration on the released 500M
    // weights, staged: the SigLIP vision encoder, the pixel-shuffle connector, the fused decoder logits,
    // and the greedy continuation. The record carries the processor's pixel values, so the image
    // processor is out of the comparison and each network is measured on its own.
    func testSmolVLMMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SMOLVLM"], let directory = config["IK_VAL_SMOLVLM2"] else {
            throw XCTSkip("set IK_PARITY_SMOLVLM and IK_VAL_SMOLVLM2")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let inputIds = try XCTUnwrap(arrays["input_ids"]).asArray(Int32.self).map(Int.init)
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])
        let referenceVision = try XCTUnwrap(arrays["vision_hidden"])
        let referenceFeatures = try XCTUnwrap(arrays["image_features"])
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self).map(Int.init)

        let model = try NFKMLXSmolVLM.model(directoryURL: URL(fileURLWithPath: directory))

        // 0. The SigLIP patch + position embeddings and the first encoder layer, when recorded, so a
        // vision divergence is located to the embeddings, a layer, or the norm.
        if let referenceEmbeddings = arrays["vision_embeddings"], let referenceLayer0 = arrays["vision_layer0"] {
            let embeddings = model.vision.embeddings(pixelValues.transposed(0, 2, 3, 1))
            let layer0 = model.vision.encoder.layers[0](embeddings)
            eval(embeddings, layer0)
            let embeddingSimilarity = cosine(embeddings.reshaped([-1]).asArray(Float.self).map(Double.init),
                                             referenceEmbeddings.reshaped([-1]).asArray(Float.self).map(Double.init))
            let layer0Similarity = cosine(layer0.reshaped([-1]).asArray(Float.self).map(Double.init),
                                          referenceLayer0.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION isolation smolvlm: embeddings cosine \(embeddingSimilarity), layer0 cosine \(layer0Similarity)")
            XCTAssertGreaterThan(embeddingSimilarity, 0.9999, "the patch + position embeddings match")
            XCTAssertGreaterThan(layer0Similarity, 0.9999, "the first encoder layer matches")
        }

        // 1. The SigLIP vision encoder, over the reference's own pixel values.
        let vision = model.vision(pixelValues.transposed(0, 2, 3, 1))
        eval(vision)
        let visionSimilarity = cosine(vision.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceVision.reshaped([-1]).asArray(Float.self).map(Double.init))
        // 2. The connector's projected vision tokens.
        let features = model.connector(vision)
        eval(features)
        let featureSimilarity = cosine(features.reshaped([-1]).asArray(Float.self).map(Double.init),
                                       referenceFeatures.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION isolation smolvlm: vision cosine \(visionSimilarity), connector cosine \(featureSimilarity)")
        XCTAssertGreaterThan(visionSimilarity, 0.9999, "the SigLIP encoder matches the reference")
        XCTAssertGreaterThan(featureSimilarity, 0.9999, "the connector matches the reference")

        // 3. The fused decoder logits: the same next token at every position, and the last position exact.
        let logits = model.logits(inputIds: inputIds, pixelValues: pixelValues)
        eval(logits)
        let ourArgmax = logits[0].argMax(axis: -1).asArray(Int32.self)
        let referenceArgmax = referenceLogits.argMax(axis: -1).asArray(Int32.self)
        let agreement = zip(ourArgmax, referenceArgmax).filter { $0 == $1 }.count
        let last = inputIds.count - 1
        let lastSimilarity = cosine(logits[0, last].asArray(Float.self).map(Double.init),
                                    referenceLogits[last].asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY smolvlm: argmax agreement \(agreement)/\(ourArgmax.count), "
              + "last-position logit cosine \(lastSimilarity)")
        XCTAssertEqual(agreement, ourArgmax.count, "every position predicts the reference's token")
        XCTAssertGreaterThan(lastSimilarity, 0.9999, "the last-position logits match")

        // 4. The greedy continuation, token for token.
        let produced = model.generate(inputIds: inputIds, pixelValues: pixelValues,
                                      maxTokens: continuation.count, endTokens: [])
        print("VALIDATION smolvlm continuation: \(produced)")
        XCTAssertEqual(produced, continuation, "the greedy continuation reproduces the reference")
    }

    // The whole consumer path on a real photograph: the CoreGraphics image processor, the prompt, and
    // greedy generation produce a coherent caption. The resize is not the reference's PIL LANCZOS, so
    // this checks the answer is real language rather than a token-identical match.
    func testSmolVLMAnswersAboutARealImage() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_SMOLVLM2"], let facePath = config["IK_VAL_FACE"] else {
            throw XCTSkip("set IK_VAL_SMOLVLM2 and IK_VAL_FACE")
        }
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: facePath) as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw XCTSkip("could not read the validation image")
        }
        let model = try NFKMLXSmolVLM.load(directoryURL: URL(fileURLWithPath: directory))
        let answer = model.answer(image: image, question: "What is in this image?", maxTokens: 24)
        print("VALIDATION smolvlm answer: \(answer)")
        XCTAssertFalse(answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "produces a caption")
        XCTAssertGreaterThan(answer.split(separator: " ").count, 2, "the caption is a multi-word description")
    }

    // The prompt builder plus the byte-level BPE tokenizer reproduce the processor's input ids: the
    // "User:" opener, the 4×4 tiled image structure with a global thumbnail, the question, and the
    // assistant turn, all token for token.
    func testSmolVLMPromptMatchesTheReference() throws {
        guard let path = config["IK_PARITY_SMOLVLM"], let directory = config["IK_VAL_SMOLVLM2"] else {
            throw XCTSkip("set IK_PARITY_SMOLVLM and IK_VAL_SMOLVLM2")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceIds = try XCTUnwrap(arrays["input_ids"]).asArray(Int32.self).map(Int.init)

        let tokenizer = try NFKMLXSmolVLM.tokenizer(inDirectory: URL(fileURLWithPath: directory))
        let prompt = NFKMLXSmolVLM.prompt(rows: 4, cols: 4, question: "What is in this image?")
        let ids = tokenizer.encode(prompt).map(\.intValue)
        XCTAssertEqual(ids, referenceIds, "the expanded prompt tokenizes to the reference's ids")
    }

    // MARK: Qwen3-VL vision tower

    // The Qwen3-VL 2D-rotary ViT + merger + deepstack against transformers' own vision model on the
    // released 2B weights, staged: the patch embedding, the interpolated position embedding, the merged
    // output, and the three deepstack feature maps.
    func testQwen3VLVisionMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3_VL"], let directory = config["IK_VAL_QWEN3_VL"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_VL and IK_VAL_QWEN3_VL")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])
        let g = try XCTUnwrap(arrays["image_grid_thw"]).asArray(Int32.self).map(Int.init)
        let grid = (t: g[0], h: g[1], w: g[2])

        let net = try NFKMLXQwen3VL.visionNet(directoryURL: URL(fileURLWithPath: directory))

        func compare(_ ours: MLXArray, _ reference: MLXArray, _ label: String, threshold: Double = 0.9999) {
            eval(ours)
            let similarity = cosine(ours.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION isolation qwen3vl \(label): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, threshold, "\(label) matches the reference")
        }

        compare(net.patchEmbed(pixelValues), try XCTUnwrap(arrays["patch_embed"]), "patch_embed")
        compare(net.interpolatedPositionEmbedding(grid: grid), try XCTUnwrap(arrays["pos_embeds"]), "pos_embeds")

        let (output, deepstack) = net(pixelValues, grid: grid)
        compare(output, try XCTUnwrap(arrays["vision_output"]), "vision_output")
        for index in 0 ..< deepstack.count {
            compare(deepstack[index], try XCTUnwrap(arrays["deepstack_\(index)"]), "deepstack_\(index)")
        }
    }

    // The Qwen3-VL text decoder integration on the RELEASED weights, against transformers' own
    // Qwen3VLForConditionalGeneration logits: the vision tokens spliced into the decoder embeddings, the
    // interleaved 3-D M-RoPE, and the deepstack injected at the first three layers. The recorded vision
    // features and deepstack (each separately at parity) are fed, so this isolates the decoder-side
    // integration — the M-RoPE, the get_rope_index positions, and the deepstack — that the vision-tower
    // test does not cover. Full-sequence logit cosine, plus the argmax at every position, plus the first
    // generated token.
    func testQwen3VLDecoderMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3_VL"], let directory = config["IK_VAL_QWEN3_VL"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_QWEN3_VL and IK_VAL_QWEN3_VL (run_reference.py qwen3vl)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let inputIds = try XCTUnwrap(arrays["input_ids"]).asArray(Int32.self).map(Int.init)
        let g = try XCTUnwrap(arrays["image_grid_thw"]).asArray(Int32.self).map(Int.init)
        let visionOutput = try XCTUnwrap(arrays["vision_output"])
        let deepstack = [try XCTUnwrap(arrays["deepstack_0"]), try XCTUnwrap(arrays["deepstack_1"]),
                         try XCTUnwrap(arrays["deepstack_2"])]
        let reference = try XCTUnwrap(arrays["output"])                       // [sequence, vocabulary]
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self).map(Int.init)

        let decoder = try NFKMLXQwen3VL.decoder(directoryURL: URL(fileURLWithPath: directory))
        let logits = NFKMLXQwen3VL.logits(decoder: decoder, inputIds: inputIds,
                                          visionFeatures: visionOutput, deepstack: deepstack,
                                          gridT: g[0], gridH: g[1], gridW: g[2])[0]
        eval(logits)

        let similarity = cosine(logits.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY qwen3vl-decoder: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the decoder's logits match the reference")

        let sequence = inputIds.count
        let mineArgmax = logits.argMax(axis: -1).asArray(Int32.self)
        let theirsArgmax = reference.argMax(axis: -1).asArray(Int32.self)
        let agree = zip(mineArgmax, theirsArgmax).filter { $0 == $1 }.count
        print("VALIDATION PARITY qwen3vl-decoder: argmax \(agree)/\(sequence)")
        XCTAssertEqual(agree, sequence, "every position predicts the reference's token")
        XCTAssertEqual(Int(mineArgmax[sequence - 1]), continuation[0],
                       "the last position predicts the first generated token")

        // The cached-decode M-RoPE generation reproduces the reference's greedy continuation token for
        // token, which the single prefill forward above does not exercise — the KV cache and the
        // continuing M-RoPE positions are what this measures.
        let generated = NFKMLXQwen3VL.generate(decoder: decoder, inputIds: inputIds,
                                               visionFeatures: visionOutput, deepstack: deepstack,
                                               gridT: g[0], gridH: g[1], gridW: g[2],
                                               maxTokens: continuation.count, endTokens: [])
        print("VALIDATION PARITY qwen3vl-decoder: continuation \(generated == continuation ? "exact" : "\(generated) vs \(continuation)")")
        XCTAssertEqual(generated, continuation, "the cached generation matches the reference continuation")
    }

    // Two released Qwen3-VL-2B-Instruct adapters held beside the decoder at their own strengths, against PEFT's
    // adapters active together at those strengths at float32 (`run_reference.py qwen3vl_adapters`), on the image
    // prompt of the decoder test above with its recorded vision features: the logits, the adapters' own change to
    // them, and the cached greedy continuation.
    func testQwen3VLHeldAdaptersMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3_VL_ADAPTERS"], let directory = config["IK_VAL_QWEN3_VL"],
              let visProbe = config["IK_VAL_LORA_QWEN3_VL_2B_VISPROBE"],
              let receipts = config["IK_VAL_LORA_QWEN3_VL_2B_RECEIPTS"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_VL_ADAPTERS, IK_VAL_QWEN3_VL, IK_VAL_LORA_QWEN3_VL_2B_VISPROBE, and "
                          + "IK_VAL_LORA_QWEN3_VL_2B_RECEIPTS")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let inputIds = try XCTUnwrap(arrays["input_ids"]).asArray(Int32.self).map(Int.init)
        let g = try XCTUnwrap(arrays["image_grid_thw"]).asArray(Int32.self).map(Int.init)
        let visionOutput = try XCTUnwrap(arrays["vision_output"])
        let deepstack = try (0 ..< 3).map { try XCTUnwrap(arrays["deepstack_\($0)"]) }
        let reference = try XCTUnwrap(arrays["output"]), referenceBase = try XCTUnwrap(arrays["base_output"])
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self).map(Int.init)
        let strengths = try XCTUnwrap(arrays["strengths"]).asArray(Float.self)
        let release = URL(fileURLWithPath: directory)

        let decoder = try NFKMLXQwen3VL.decoder(directoryURL: release)
        let adapters = zip([visProbe, receipts], strengths).map { (url: URL(fileURLWithPath: $0), strength: $1) }
        XCTAssertEqual(try NFKMLXDecoderAdapters.hold(adapters, in: decoder), strengths)
        func logits(at run: [Float]) -> MLXArray {
            let logits = NFKMLXAdapterRun.$strengths.withValue(run) {
                NFKMLXQwen3VL.logits(decoder: decoder, inputIds: inputIds, visionFeatures: visionOutput,
                                     deepstack: deepstack, gridT: g[0], gridH: g[1], gridW: g[2])[0]
            }
            eval(logits)
            return logits
        }
        let adapted = logits(at: strengths)
        let base = logits(at: strengths.map { _ in 0 })
        func values(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        let similarity = cosine(values(adapted), values(reference))
        let change = cosine(values(adapted - base), values(reference - referenceBase))
        print("VALIDATION PARITY qwen3vl-adapters: strengths \(strengths), logit cosine \(similarity), "
              + "the adapters' change \(change), base \(cosine(values(base), values(referenceBase)))")
        XCTAssertEqual(adapted.argMax(axis: -1).asArray(Int32.self), reference.argMax(axis: -1).asArray(Int32.self),
                       "every position predicts the reference's token")
        XCTAssertGreaterThan(similarity, 0.9999)
        XCTAssertGreaterThan(change, 0.999, "the adapters change the logits as PEFT's do")
        let generated = NFKMLXAdapterRun.$strengths.withValue(strengths) {
            NFKMLXQwen3VL.generate(decoder: decoder, inputIds: inputIds, visionFeatures: visionOutput, deepstack: deepstack,
                                   gridT: g[0], gridH: g[1], gridW: g[2], maxTokens: continuation.count, endTokens: [])
        }
        XCTAssertEqual(generated, continuation, "the cached generation writes the adapted reference's continuation")

        NFKMLXReferenceModels.registerAll()
        let backend = try NFKMLXModelRegistry.backend(named: NFKMLXQwen3VL.modelName, weightsURL: release, options: [
            NFKModelLoadOptionAdapters: adapters.map { [NFKModelAdapterPath: $0.url.path, NFKModelAdapterStrength: 1] },
        ])
        XCTAssertTrue(backend.supportedParameterKeys?.contains(NFKParameterAdapterStrengths) == true)
    }

    // The Qwen3-VL image processor's layout: a 256×256 image smart-resizes to itself (a multiple of
    // patch·merge = 32), giving a 1×16×16 grid of 256 patches, each a 1536-wide flattened block. The
    // pixel values are measured against the reference in `testEveryFamilysPreprocessingMatchesTheReference`.
    func testQwen3VLImageProcessorLayout() throws {
        try requireMLXRuntime()
        let processor = NFKMLXQwen3VLImageProcessor()
        XCTAssertEqual(processor.smartResize(height: 256, width: 256).height, 256)
        XCTAssertEqual(processor.smartResize(height: 100, width: 100).height, 256)   // up to min pixels
        let cgImage = try image(from: MLXArray.zeros([256, 256, 3]))
        let (pixelValues, grid) = processor.process(cgImage)
        eval(pixelValues)
        XCTAssertEqual([grid.t, grid.h, grid.w], [1, 16, 16])
        XCTAssertEqual(pixelValues.shape, [256, 1536])
    }

    // The Qwen3-VL consumer path runs end to end on the released weights: the image processor, the
    // vision tower, the prompt splice, and the cached-M-RoPE decoder generate a reply. The synthetic
    // image makes the content meaningless, so this is a smoke test that the whole plumbing runs and
    // produces tokens — the decoder-level parity above is the numeric check.
    func testQwen3VLAnswerRunsOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_QWEN3_VL"] else { throw XCTSkip("set IK_VAL_QWEN3_VL") }
        let model = try NFKMLXQwen3VL.model(directoryURL: URL(fileURLWithPath: directory))
        let plate = (config["IK_PARITY_QWEN3_VL"].flatMap { try? loadArrays(url: URL(fileURLWithPath: $0)) })?["input_image"]
            ?? MLXArray.zeros([256, 256, 3])
        let answer = try model.answer(image: try image(from: plate), question: "What is in this image?",
                                  maxTokens: 8)
        print("VALIDATION smoke qwen3vl-answer: \"\(answer)\"")
        XCTAssertFalse(answer.isEmpty, "the consumer path generates a reply")
    }

    // MARK: Qwen-Image 2.1

    // The Qwen-Image 2.1 transformer at a tiny random configuration, against diffusers' own
    // QwenImage21Transformer2DModel. The sequence carries one condition image inside the caption and a
    // target image after it, and the caption's last slot is padding, so the block-causal mask, the
    // `causal_condition` timestep split, the centered three-axis rotary, and the key-validity mask are
    // all exercised rather than left inert.
    func testQwenImageTransformerMatchesTheReference() throws {
        guard let path = config["IK_PARITY_QWEN_IMAGE"] else {
            throw XCTSkip("set IK_PARITY_QWEN_IMAGE (run_reference.py qwenimage21)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let net = NFKMLXQwenImage.makeNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            return NFKMLXQwenImage.remapReferenceKey(name).map { ($0, value) }
        }
        try NFKMLXWeights.apply(weights, to: net, verifyShapes: true)

        let imageMask = try XCTUnwrap(arrays["img_mask"]).asArray(Int32.self).map { $0 != 0 }
        let encoderMask = try XCTUnwrap(arrays["encoder_mask"]).asArray(Int32.self).map { $0 != 0 }
        let shapes = [(frame: 1, height: 2, width: 2), (frame: 1, height: 4, width: 4)]

        // The token metadata and the rotary table are separate seams, so a divergence localizes.
        let (padMask, imageIds, targetMask) = NFKMLXQwenImageNet.tokenMetadata(imageMask: imageMask,
                                                                              imageShapes: shapes)
        XCTAssertEqual(padMask.map { $0 ? Int32(1) : 0 },
                       try XCTUnwrap(arrays["image_pad_mask"]).asArray(Int32.self))
        XCTAssertEqual(imageIds.map { Int32($0) },
                       try XCTUnwrap(arrays["image_ids"]).asArray(Int32.self))
        XCTAssertEqual(targetMask.map { $0 ? Int32(1) : 0 },
                       try XCTUnwrap(arrays["target_mask"]).asArray(Int32.self))

        let rope = NFKQwenImageRope(theta: NFKMLXQwenImageConfiguration.tiny.ropeTheta,
                                    axesDimensions: NFKMLXQwenImageConfiguration.tiny.axesDimensionsRope)
        let (cosineTable, sineTable) = rope.table(NFKQwenImageRope.positions(imageShapes: shapes,
                                                                             imagePadMask: padMask))
        eval(cosineTable, sineTable)
        let realSimilarity = cosine(cosineTable.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    try XCTUnwrap(arrays["rotary_real"]).reshaped([-1])
                                        .asArray(Float.self).map(Double.init))
        let imaginarySimilarity = cosine(sineTable.reshaped([-1]).asArray(Float.self).map(Double.init),
                                         try XCTUnwrap(arrays["rotary_imag"]).reshaped([-1])
                                             .asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY qwenimage21: rotary cos \(realSimilarity), sin \(imaginarySimilarity)")
        XCTAssertGreaterThan(realSimilarity, 0.9999999)
        XCTAssertGreaterThan(imaginarySimilarity, 0.9999999)

        let output = net(latents: try XCTUnwrap(arrays["latents"]),
                         encoderHidden: try XCTUnwrap(arrays["encoder_hidden_states"]),
                         timestep: try XCTUnwrap(arrays["timestep"]).item(Float.self),
                         imageShapes: shapes, imageMask: imageMask, encoderMask: encoderMask)
        eval(output)
        let reference = try XCTUnwrap(arrays["output"])
        XCTAssertEqual(output.shape, reference.shape)
        let similarity = cosine(output.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY qwenimage21: output cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99999, "the transformer matches the reference")
    }

    // The Qwen-Image 2.1 transformer on the RELEASED 7.1B weights, both sides at the bfloat16 the
    // release ships in — float32 would be 28 GB per side, which this machine does not hold. The
    // caption features are random, so this measures the transformer in isolation on real weights; the
    // tiny-configuration test above is where the arithmetic is measured exactly.
    func testQwenImageTransformerMatchesTheReferenceOnReleasedWeights() throws {
        guard let path = config["IK_PARITY_QWEN_IMAGE_REAL"], let release = config["IK_VAL_QWEN_IMAGE"] else {
            throw XCTSkip("set IK_PARITY_QWEN_IMAGE_REAL and IK_VAL_QWEN_IMAGE")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release).appendingPathComponent("transformer")
        let configuration = try NFKMLXQwenImage.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        let net = NFKMLXQwenImage.makeNet(configuration)
        try NFKMLXQwenImage.loadWeights(into: net, fromDirectory: directory, precision: .checkpoint)

        let imageMask = try XCTUnwrap(arrays["img_mask"]).asArray(Int32.self).map { $0 != 0 }
        let encoderMask = try XCTUnwrap(arrays["encoder_mask"]).asArray(Int32.self).map { $0 != 0 }
        let shapes = [(frame: 1, height: 2, width: 2), (frame: 1, height: 8, width: 8)]
        var mine = [String: MLXArray]()
        let output = net(latents: try XCTUnwrap(arrays["latents"]).asType(.bfloat16),
                         encoderHidden: try XCTUnwrap(arrays["encoder_hidden_states"]).asType(.bfloat16),
                         timestep: try XCTUnwrap(arrays["timestep"]).item(Float.self),
                         imageShapes: shapes, imageMask: imageMask, encoderMask: encoderMask,
                         observer: { name, value in mine[name] = value })
        eval(output)
        for (key, reference) in arrays.filter({ $0.key.hasPrefix("seam::") }).sorted(by: { $0.key < $1.key }) {
            guard let ours = mine[String(key.dropFirst("seam::".count))] else { continue }
            eval(ours)
            let seam = cosine(ours.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                              reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM qwenimage21-real \(key.dropFirst("seam::".count)): cosine \(seam)")
        }
        // The final adaptive norm subtracts each row's mean, and the residual stream's mean is most of
        // its magnitude, so whatever bfloat16 drift the blocks accumulated is amplified by removing it.
        // Normalizing BOTH sides' last block output shows that amplification on its own.
        if let theirs = arrays["seam::block_31"], let ours = mine["block_31"] {
            func centered(_ x: MLXArray) -> [Double] {
                let wide = x.asType(.float32)
                let value = wide - wide.mean(axis: -1, keepDims: true)
                let scaled = value * rsqrt(value.square().mean(axis: -1, keepDims: true) + 1e-6)
                eval(scaled)
                return scaled.reshaped([-1]).asArray(Float.self).map(Double.init)
            }
            print("SEAM qwenimage21-real block_31 normalized: cosine \(cosine(centered(ours), centered(theirs)))")
        }

        let reference = try XCTUnwrap(arrays["output"])
        XCTAssertEqual(output.shape, reference.shape)
        let similarity = cosine(output.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY qwenimage21-real: output cosine \(similarity)")
        // 0.998 rather than the usual 0.999, and the seam above is why: at bfloat16 the residual
        // stream's mean carries most of its magnitude, so the final adaptive norm's mean subtraction
        // amplifies the accumulated rounding by an order of magnitude. The same amplification appears
        // when both sides' own last-block output is normalized, which is a property of the precision
        // rather than of either implementation. The exact arithmetic is the tiny float32 test.
        XCTAssertGreaterThan(similarity, 0.998, "the released transformer matches at its own precision")
    }

    // Qwen-Image 2.1's sampler schedule against diffusers' own FlowMatchEulerDiscreteScheduler at the
    // release's config: dynamic shifting over the 256…8192 range and the 0.02 terminal stretch, at
    // three step counts and two sequence lengths. The pipeline passes its own sigma ramp, which is why
    // the configuration carries `rampEndsAtStepFraction`.
    func testQwenImageSchedulerMatchesTheReference() throws {
        guard let path = config["IK_PARITY_QWEN_IMAGE_SCHEDULER"] else {
            throw XCTSkip("set IK_PARITY_QWEN_IMAGE_SCHEDULER (run_reference.py qwenimage21_scheduler)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        for steps in [4, 20, 50] {
            for sequence in [1024, 4096] {
                var scheduler = NFKMLXFlowMatchScheduler(.qwenImage21)
                scheduler.setTimesteps(steps, sequenceLength: sequence)
                let referenceSigmas = try XCTUnwrap(arrays["sigmas_\(steps)_\(sequence)"]).asArray(Float.self)
                let referenceTimesteps = try XCTUnwrap(arrays["timesteps_\(steps)_\(sequence)"]).asArray(Float.self)
                XCTAssertEqual(scheduler.sigmas.count, referenceSigmas.count)
                var worstSigma = Float(0), worstTimestep = Float(0)
                for index in 0 ..< referenceSigmas.count {
                    worstSigma = Swift.max(worstSigma, abs(scheduler.sigmas[index] - referenceSigmas[index]))
                }
                for index in 0 ..< referenceTimesteps.count {
                    worstTimestep = Swift.max(worstTimestep,
                                              abs(scheduler.timesteps[index] - referenceTimesteps[index]))
                }
                print("VALIDATION PARITY qwenimage21-scheduler \(steps) steps at \(sequence): "
                      + "worst sigma \(worstSigma), worst timestep \(worstTimestep)")
                XCTAssertLessThan(worstSigma, 1e-6, "the sigma schedule matches the reference")
                XCTAssertLessThan(worstTimestep, 1e-3, "the timesteps match the reference")
            }
        }
    }

    // Qwen-Image 2.1's autoencoder on the released weights, against diffusers' own
    // AutoencoderKLQwenImage21. The network is the Wan 2.2 residual VAE under `imageOnly`, so this
    // measures the single-frame specialization and the 4-D convolution layout at once.
    func testQwenImageVAEMatchesTheReference() throws {
        guard let path = config["IK_PARITY_QWEN_IMAGE_VAE"], let release = config["IK_VAL_QWEN_IMAGE"] else {
            throw XCTSkip("set IK_PARITY_QWEN_IMAGE_VAE and IK_VAL_QWEN_IMAGE")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let directory = URL(fileURLWithPath: release).appendingPathComponent("vae")
        let net = try NFKMLXQwenImageVAE.net(directoryURL: directory)
        let (mean, standardDeviation) = try NFKMLXQwenImageVAE.latentStatistics(
            fromHuggingFace: directory.appendingPathComponent("config.json"))

        let frame = try XCTUnwrap(arrays["frame"]).expandedDimensions(axis: 0)      // [1, T, H, W, C]
        let moments = net.encodeMoments(frame)
        eval(moments)
        let zDim = net.configuration.zDim
        let referenceMoments = try XCTUnwrap(arrays["moments"]).expandedDimensions(axis: 0)
        XCTAssertEqual(moments.shape, referenceMoments.shape)
        // The reference's posterior clamps its log-variance, so the measured half is the mean.
        let mineMean = moments[0..., 0..., 0..., 0..., 0 ..< zDim]
        let theirsMean = referenceMoments[0..., 0..., 0..., 0..., 0 ..< zDim]
        let momentSimilarity = cosine(mineMean.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      theirsMean.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY qwenimage21-vae: encoder mean cosine \(momentSimilarity)")
        XCTAssertGreaterThan(momentSimilarity, 0.9999, "the encoder matches the reference")

        let latent = (mineMean - mean) / standardDeviation
        eval(latent)
        let referenceLatent = try XCTUnwrap(arrays["latent"]).expandedDimensions(axis: 0)
        let latentSimilarity = cosine(latent.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceLatent.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY qwenimage21-vae: normalized latent cosine \(latentSimilarity)")
        XCTAssertGreaterThan(latentSimilarity, 0.9999, "the latent normalization matches the reference")

        let decoded = net.decode(referenceLatent * standardDeviation + mean)
        eval(decoded)
        let referenceDecoded = try XCTUnwrap(arrays["decoded"]).expandedDimensions(axis: 0)
        XCTAssertEqual(decoded.shape, referenceDecoded.shape)
        let decodeSimilarity = cosine(decoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      referenceDecoded.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY qwenimage21-vae: decoded cosine \(decodeSimilarity)")
        XCTAssertGreaterThan(decodeSimilarity, 0.9999, "the decoder matches the reference")
    }

    // The Qwen-Image 2.1 pipeline glue against diffusers' own QwenImage21Pipeline, at tiny random
    // models: the latent packing, the image mask the transformer reads, the sampling loop, the slice
    // that takes the target image's rows out of the joint sequence, and the latent normalization
    // across the transformer and the autoencoder. The reference is run twice, with and without the
    // prefix KV cache it uses by default, and this port's single path is held to both — the cache is
    // an optimization over `causal_condition`, so the two must agree.
    func testQwenImagePipelineMatchesTheReference() throws {
        guard let path = config["IK_PARITY_QWEN_IMAGE_PIPELINE"] else {
            throw XCTSkip("set IK_PARITY_QWEN_IMAGE_PIPELINE (run_reference.py qwenimage21_pipeline)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))

        var configuration = NFKMLXQwenImageConfiguration.tiny
        configuration.inChannels = 4
        configuration.outChannels = 4
        let transformer = NFKMLXQwenImage.makeNet(configuration)
        try NFKMLXWeights.apply(arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("t::") else { return nil }
            return NFKMLXQwenImage.remapReferenceKey(String(key.dropFirst(3))).map { ($0, value) }
        }, to: transformer, verifyShapes: true)

        let vae = NFKMLXQwenImageVAE.makeNet(.qwenImage21Tiny)
        try NFKMLXWeights.apply(arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("v::") else { return nil }
            return NFKMLXQwenImageVAE.adapted(key: String(key.dropFirst(3)), value: value)
        }, to: vae, verifyShapes: true)

        let mean = MLXArray([Float(0.1), -0.2, 0.3, -0.4]).reshaped([1, 1, 1, 1, 4])
        let standardDeviation = MLXArray([Float(1.1), 0.9, 1.3, 0.8]).reshaped([1, 1, 1, 1, 4])
        let pipeline = NFKMLXQwenImagePipeline(transformer: transformer, vae: vae, latentMean: mean,
                                               latentStandardDeviation: standardDeviation)

        let embeddings = try XCTUnwrap(arrays["prompt_embeds"])
        let latents = try XCTUnwrap(arrays["latents"])
        let denoised = pipeline.denoise(promptEmbeddings: embeddings, height: 64, width: 64, steps: 4,
                                        latents: latents)
        eval(denoised)
        for variant in ["uncached", "cached"] {
            let reference = try XCTUnwrap(arrays["final_latents_\(variant)"])
            XCTAssertEqual(denoised.shape, reference.shape)
            let similarity = cosine(denoised.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY qwenimage21-pipeline: \(variant) latents cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.99999, "the loop matches the reference (\(variant))")
        }

        // The reference postprocesses to 0…1, which is the decode rescaled.
        let image = pipeline.decode(denoised, height: 4, width: 4)
        let scaled = clip(image / 2 + 0.5, min: 0, max: 1)
        eval(scaled)
        let referenceImage = try XCTUnwrap(arrays["image_uncached"])
        XCTAssertEqual(scaled.shape, referenceImage.shape)
        let imageSimilarity = cosine(scaled.reshaped([-1]).asArray(Float.self).map(Double.init),
                                     referenceImage.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY qwenimage21-pipeline: image cosine \(imageSimilarity)")
        XCTAssertGreaterThan(imageSimilarity, 0.99999, "the decode matches the reference")
    }

    // Qwen-Image 2.1's prompt encoding on the released 8B text encoder, at the bfloat16 it ships in.
    // Three things are measured together: the raw prompt template tokenizes to the reference's ids,
    // the system turn's dropped length is the same, and the features the transformer reads — the last
    // decoder layer BEFORE its final normalization — match.
    func testQwenImagePromptEncodingMatchesTheReference() throws {
        guard let path = config["IK_PARITY_QWEN_IMAGE_TEXT"], let release = config["IK_VAL_QWEN_IMAGE"] else {
            throw XCTSkip("set IK_PARITY_QWEN_IMAGE_TEXT and IK_VAL_QWEN_IMAGE")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let root = URL(fileURLWithPath: release)
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(
            inDirectory: root.appendingPathComponent("processor")))

        let prompt = "A calico cat asleep on a stack of books, warm afternoon light"
        let ids = tokenizer.encode(NFKMLXQwenImagePipeline.promptText(prompt)).map { Int32($0.intValue) }
        XCTAssertEqual(ids, try XCTUnwrap(arrays["input_ids"]).asArray(Int32.self),
                       "the prompt template tokenizes to the reference's ids")
        XCTAssertEqual(NFKMLXQwenImagePipeline.systemTokenCount(tokenizer: tokenizer),
                       Int(try XCTUnwrap(arrays["drop_index"]).asArray(Int32.self)[0]),
                       "the system turn's dropped length is the reference's")

        let decoder = try NFKMLXQwen3VL.decoder(
            directoryURL: root.appendingPathComponent("text_encoder"), precision: .checkpoint)
        // Where a bfloat16 encoder's drift comes from: the per-layer states, against the reference's own.
        let states = decoder.layerStates(MLXArray(ids).reshaped([1, ids.count]))
        for index in [0, 1, 9, 18, 27, 30, 33, 34, 35] {
            guard let theirs = arrays["seam::hidden_\(index)"], index < states.count else { continue }
            let ours = states[index][0]
            eval(ours)
            let seam = cosine(ours.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                              theirs.reshaped([-1]).asArray(Float.self).map(Double.init))
            // The features the pipeline keeps are the tokens after the system turn, and the system
            // turn's states are the ones that carry the sequence's magnitude, so the same drift reads
            // differently over the whole sequence and over the slice.
            let drop = Int(try XCTUnwrap(arrays["drop_index"]).asArray(Int32.self)[0])
            let sliced = cosine(ours[drop...].asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                                theirs[drop...].reshaped([-1]).asArray(Float.self).map(Double.init))
            let first = cosine(ours[drop].asType(.float32).asArray(Float.self).map(Double.init),
                               theirs[drop].asArray(Float.self).map(Double.init))
            let row: [Float] = theirs[drop].asArray(Float.self)
            var square: Double = 0
            for element in row { square += Double(element) * Double(element) }
            print("SEAM qwenimage21-text hidden_\(index): cosine \(seam), after the system turn "
                  + "\(sliced), its first token \(first) at norm \(Int(square.squareRoot()))")
        }

        // The two ways to reach the same pre-norm states: the multimodal path this pipeline uses, and
        // the decoder's own rotary. For a text-only sequence they are the same arithmetic.
        let tokens = MLXArray(ids).reshaped([1, ids.count])
        let direct = decoder.hiddenStates(fromEmbeddings: decoder.embed(tokens), applyFinalNorm: false)[0]
        if let theirs = arrays["seam::hidden_36"] {
            eval(direct)
            let full = cosine(direct.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                              theirs.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM qwenimage21-text direct pre-norm: cosine \(full)")
        }

        let embeddings = NFKMLXQwenImagePipeline.promptEmbeddings(prompt, decoder: decoder,
                                                                  tokenizer: tokenizer)
        eval(embeddings)
        let reference = try XCTUnwrap(arrays["prompt_embeds"])
        XCTAssertEqual(embeddings.shape, reference.shape)
        let similarity = cosine(embeddings.asType(.float32).reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        // Per token, to tell an even drift from a few bad positions.
        var perToken = [String]()
        for index in 0 ..< reference.dim(0) {
            let ours = embeddings[index].asType(.float32).asArray(Float.self).map(Double.init)
            let theirs = reference[index].asArray(Float.self).map(Double.init)
            perToken.append(String(format: "%.5f", cosine(ours, theirs)))
        }
        print("SEAM qwenimage21-text per token: \(perToken.joined(separator: " "))")
        var norms = [Int]()
        for index in 0 ..< reference.dim(0) {
            let value: [Float] = reference[index].asArray(Float.self)
            var total: Double = 0
            for element in value { total += Double(element) * Double(element) }
            norms.append(Int(total.squareRoot()))
        }
        print("SEAM qwenimage21-text reference token norms: \(norms)")
        print("VALIDATION PARITY qwenimage21-text: prompt features cosine \(similarity)")
        // One token of the twenty-two is responsible for the aggregate, and the seam prints say why:
        // that position carries a MASSIVE ACTIVATION, a residual of norm ~9390 from layer 18 through
        // layer 34, which the last two layers cancel down to ~717. Bfloat16 keeps three decimal
        // digits, so the rounding of the large residual survives the cancellation as a few percent of
        // the small result. The encoder's agreement is what the per-token floor measures.
        // The record is transformers at bf16 with eager attention, the rounding a bf16 load reproduces.
        // The reference does not agree with itself more closely than 0.998 per token: its own SDPA run
        // reads 0.99873 on token 1 and 0.97649 on token 0 against its eager run.
        XCTAssertGreaterThan(similarity, 0.995, "the prompt features match at the released precision")
        for index in 1 ..< reference.dim(0) {
            let ours = embeddings[index].asType(.float32).asArray(Float.self).map(Double.init)
            let theirs = reference[index].asArray(Float.self).map(Double.init)
            XCTAssertGreaterThan(cosine(ours, theirs), 0.998,
                                 "token \(index) matches at the released precision")
        }
    }

    // MARK: Qwen3-VL retrieval (embedding and reranking)

    // Qwen3-VL-Embedding on the released weights, end to end on the text path: the prompt this port
    // builds tokenizes to the reference's exact ids (including the `<|endoftext|>` the release's
    // tokenizer post-processor appends, which is the position that is pooled), and the pooled,
    // normalized embedding matches the reference's.
    func testQwen3VLEmbeddingMatchesTheReference() throws {
        guard let path = config["IK_PARITY_QWEN3_VL_EMBEDDING"],
              let directory = config["IK_VAL_QWEN3_VL_EMBEDDING"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_VL_EMBEDDING and IK_VAL_QWEN3_VL_EMBEDDING")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let embedder = try NFKMLXQwen3VLEmbedder.embedder(directoryURL: URL(fileURLWithPath: directory))

        let text = "A photograph of a red bicycle."
        let recordedIds = try XCTUnwrap(arrays["text_prompt_ids"]).asArray(Int32.self).map(Int.init)
        let ids = embedder.promptTokens(text: text)
        print("VALIDATION PARITY qwen3vl-embedding: prompt ids \(ids == recordedIds ? "exact" : "\(ids) vs \(recordedIds)")")
        XCTAssertEqual(ids, recordedIds, "the prompt tokenizes to the reference's ids")

        let reference = try XCTUnwrap(arrays["text_embedding"]).asArray(Float.self).map(Double.init)
        let mine = embedder.embedding(forText: text).map(\.doubleValue)
        XCTAssertEqual(mine.count, reference.count)
        let similarity = cosine(mine, reference)
        print("VALIDATION PARITY qwen3vl-embedding: text embedding cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the text embedding matches the reference")

        // The image path's pixel values come from the reference's resize, so the comparison starts at
        // the vision tower and runs through the decoder to the pooled embedding.
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])
        let grid = try XCTUnwrap(arrays["image_grid_thw"]).asArray(Int32.self).map(Int.init)
        let visionNet = try NFKMLXQwen3VL.visionNet(directoryURL: URL(fileURLWithPath: directory))
        let (visionOutput, deepstack) = visionNet(pixelValues, grid: (grid[0], grid[1], grid[2]))
        eval(visionOutput)
        let visionSimilarity = cosine(visionOutput.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      try XCTUnwrap(arrays["vision_output"]).reshaped([-1])
                                          .asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY qwen3vl-embedding: vision tower cosine \(visionSimilarity)")
        XCTAssertGreaterThan(visionSimilarity, 0.9999, "the vision tower matches the reference")

        let imageIds = try XCTUnwrap(arrays["image_prompt_ids"]).asArray(Int32.self).map(Int.init)
        let decoder = try NFKMLXQwen3VL.decoder(directoryURL: URL(fileURLWithPath: directory))
        let hidden = NFKMLXQwen3VL.hiddenStates(decoder: decoder, inputIds: imageIds,
                                                visionFeatures: visionOutput, deepstack: deepstack,
                                                gridT: grid[0], gridH: grid[1], gridW: grid[2])
        let pooled = NFKMLXQwen3VLEmbedder.pooled(hidden)
        eval(pooled)
        let imageSimilarity = cosine(pooled.asArray(Float.self).map(Double.init),
                                     try XCTUnwrap(arrays["image_embedding"]).asArray(Float.self)
                                         .map(Double.init))
        print("VALIDATION PARITY qwen3vl-embedding: image embedding cosine \(imageSimilarity)")
        XCTAssertGreaterThan(imageSimilarity, 0.9999, "the image embedding matches the reference")
    }

    // Qwen3-VL-Reranker on the released weights, end to end on the text path: the pair prompt
    // tokenizes to the reference's ids, and the score — the sigmoid of the difference between the
    // "yes" and "no" logits at the last position — matches the reference's to the printed precision.
    func testQwen3VLRerankerMatchesTheReference() throws {
        guard let path = config["IK_PARITY_QWEN3_VL_RERANKER"],
              let directory = config["IK_VAL_QWEN3_VL_RERANKER"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_VL_RERANKER and IK_VAL_QWEN3_VL_RERANKER")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let url = URL(fileURLWithPath: directory)
        let reranker = try NFKMLXQwen3VLReranker.reranker(directoryURL: url)

        // The release names the two scored tokens in its own `1_LogitScore` module.
        let scored = try XCTUnwrap(arrays["scored_token_ids"]).asArray(Int32.self).map(Int.init)
        let (yes, no) = NFKMLXQwen3VLReranker.scoredTokens(inDirectory: url)
        XCTAssertEqual([yes, no], scored, "the scored token ids are the release's")

        let query = "How tall is the Eiffel Tower?"
        let pairs = [("relevant", "The Eiffel Tower stands 330 metres tall, including its antennas."),
                     ("irrelevant", "Sourdough bread needs a starter kept at room temperature.")]
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: url))
        var measured = [Double]()
        for (name, document) in pairs {
            let ids = tokenizer.encode(NFKMLXQwen3VLReranker.prompt(
                query: query, queryImageTokens: 0, document: document, documentImageTokens: 0,
                instruction: nil)).map(\.intValue)
            let recordedIds = try XCTUnwrap(arrays["\(name)_ids"]).asArray(Int32.self).map(Int.init)
            XCTAssertEqual(ids, recordedIds, "the \(name) pair tokenizes to the reference's ids")

            let reference = Double(try XCTUnwrap(arrays["\(name)_score"]).asArray(Float.self)[0])
            let mine = reranker.score(query: query, document: document)
            measured.append(mine)
            print("VALIDATION PARITY qwen3vl-reranker: \(name) score \(mine) vs \(reference)")
            XCTAssertEqual(mine, reference, accuracy: 1e-4, "the \(name) score matches the reference")
        }
        XCTAssertGreaterThan(measured[0], measured[1], "the relevant document outranks the irrelevant")

        // The image pair starts at the reference's pixel values, the way the embedding test does.
        let pixelValues = try XCTUnwrap(arrays["image_pixel_values"])
        let grid = try XCTUnwrap(arrays["image_grid_thw"]).asArray(Int32.self).map(Int.init)
        let visionNet = try NFKMLXQwen3VL.visionNet(directoryURL: url)
        let (visionOutput, deepstack) = visionNet(pixelValues, grid: (grid[0], grid[1], grid[2]))
        let imageIds = try XCTUnwrap(arrays["image_ids"]).asArray(Int32.self).map(Int.init)
        let decoder = try NFKMLXQwen3VL.decoder(directoryURL: url)
        let hidden = NFKMLXQwen3VL.hiddenStates(decoder: decoder, inputIds: imageIds,
                                                visionFeatures: visionOutput, deepstack: deepstack,
                                                gridT: grid[0], gridH: grid[1], gridW: grid[2])
        let last = hidden[0..., (hidden.dim(1) - 1)...]
        let score = NFKMLXQwen3VLReranker.score(logits: decoder.logits(fromHidden: last),
                                                yesToken: yes, noToken: no)
        let reference = Double(try XCTUnwrap(arrays["image_score"]).asArray(Float.self)[0])
        print("VALIDATION PARITY qwen3vl-reranker: image score \(score) vs \(reference)")
        XCTAssertEqual(score, reference, accuracy: 1e-4, "the image pair's score matches the reference")
    }

    // MARK: GGUF reader

    // The native GGUF reader's dequantizers against the `gguf` package on a real Q4_K_M model. For the
    // first tensor of each block-quant type (the same one both sides pick in file order), the
    // dequantized values match the reference's.
    func testGGUFDequantizationMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GGUF"], let ggufPath = config["IK_VAL_GGUF"] else {
            throw XCTSkip("set IK_PARITY_GGUF and IK_VAL_GGUF")
        }
        let reference = try loadArrays(url: URL(fileURLWithPath: path))
        let gguf = try NFKMLXGGUF.gguf(contentsOf: URL(fileURLWithPath: ggufPath))

        for type in ["F32", "Q8_0", "Q5_0", "Q4_K", "Q6_K"] {
            guard let recorded = reference[type] else { continue }
            let referenceValues = recorded.asArray(Float.self)
            let name = try XCTUnwrap(gguf.tensorNames.first { gguf.info(forTensor: $0)?.typeName == type },
                                     "the model has a \(type) tensor")
            let ours = try XCTUnwrap(gguf.array(forTensor: name)).reshaped([-1]).asArray(Float.self)
            XCTAssertGreaterThanOrEqual(ours.count, referenceValues.count)

            var worst = Float(0)
            for index in 0 ..< referenceValues.count {
                worst = Swift.max(worst, abs(ours[index] - referenceValues[index]))
            }
            print("VALIDATION PARITY gguf \(type) (\(name)): \(referenceValues.count) values, worst |diff| \(worst)")
            XCTAssertLessThan(worst, 1e-4, "the \(type) dequantization matches the reference")
        }

        // The container's metadata reads too.
        XCTAssertEqual(gguf.metadataString(forKey: "general.architecture"), "llama")
        XCTAssertGreaterThan(gguf.tensorNames.count, 0)
    }

    // MARK: Mixture of experts (tiny-configuration oracles)

    // The released mixture sizes do not fit this machine, so the routed feed-forward is measured
    // at a tiny random configuration against transformers' own implementation, layer by layer, in
    // both released families: Qwen3-MoE (softmax over every expert, top-k, renormalized) and
    // Mixtral (softmax over the selected — the same arithmetic — under different tensor names).
    private func mixtureParity(recordKey: String, mode: String, label: String,
                               geometry: NFKMLXLanguageConfiguration) throws {
        try requireMLXRuntime()
        guard let path = config[recordKey] else {
            throw XCTSkip("set \(recordKey) (run_reference.py \(mode))")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        let net = NFKMLXLanguage.makeNet(geometry)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(NFKMLXLanguage.releaseWeights(weights), to: net, verifyShapes: true)

        let input = MLXArray(tokens).reshaped([1, tokens.count])
        let states = net.layerStates(input)
        eval(states)
        var report = [String]()
        var firstBad: Int?
        for (index, state) in states.enumerated() {
            guard let reference = arrays["hidden.\(index)"] else { break }
            let mine = state.reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard mine.count == theirs.count else {
                report.append("\(index): shape \(state.shape) vs \(reference.shape)")
                firstBad = firstBad ?? index
                break
            }
            let similarity = cosine(mine, theirs)
            let name = index == 0 ? "embedding" : "after layer \(index - 1)"
            report.append(String(format: "  %-18s cosine %.10f", (name as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation \(label):\n" + report.joined(separator: "\n"))
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let logits = net(input)
        eval(logits)
        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY \(label): logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the routed decoder's arithmetic matches the reference")
        let vocabulary = referenceLogits.shape[1]
        for position in 0 ..< referenceLogits.shape[0] {
            let base = position * vocabulary
            let ourBest = (0 ..< vocabulary).max { mine[base + $0] < mine[base + $1] }
            let theirBest = (0 ..< vocabulary).max { theirs[base + $0] < theirs[base + $1] }
            XCTAssertEqual(ourBest, theirBest, "position \(position) predicts the same token")
        }
        try mixtureInBFloat16(mode: mode, label: label, geometry: geometry)
    }

    /// The same tiny geometry at bf16 against the reference at bf16 (`IK_TINY_DTYPE=bfloat16
    /// run_reference.py <mode>`, `records/<mode>_tiny_bf16`), with float32 arithmetic on the same
    /// bf16-rounded weights (`_bf16w`) as the floor: each layer on the reference's own bf16 input within
    /// a quarter of the floor, and the logits within twice it (see NFKMLXBFloat16ParityTests).
    private func mixtureInBFloat16(mode: String, label: String, geometry: NFKMLXLanguageConfiguration) throws {
        let records = NFKMLXValidationConfig.root.appendingPathComponent("records")
        let bf16URL = records.appendingPathComponent("\(mode)_tiny_bf16.safetensors")
        let floorURL = records.appendingPathComponent("\(mode)_tiny_bf16w.safetensors")
        guard FileManager.default.fileExists(atPath: bf16URL.path),
              FileManager.default.fileExists(atPath: floorURL.path) else { return }
        let bf16 = try loadArrays(url: bf16URL), exact = try loadArrays(url: floorURL)
        let net = NFKMLXLanguage.makeNet(geometry)
        let weights = bf16.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value.dtype == .float32 ? value.asType(.bfloat16) : value) : nil
        }
        try NFKMLXWeights.apply(NFKMLXLanguage.releaseWeights(weights), to: net, verifyShapes: true)
        func distance(_ a: MLXArray, _ b: MLXArray) -> Double {
            1 - cosine(a.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init),
                       b.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init))
        }
        let tokens = MLXArray(try XCTUnwrap(bf16["tokens"]).asArray(Int32.self)).reshaped([1, -1])
        let mask = NFKMLXLanguageNet.causalMask(tokens.dim(1), offset: 0)
        // gpt-oss softmaxes two kept logits into weights that scale whole rows, so the last float32 bit
        // of Metal's `exp` against torch's moves a weight by one bf16 unit and a row with it: measured,
        // every expert output exact and one weight in eight one unit apart
        // (`testTheClampedSwiGLUStepsMatchTorchInBFloat16`). It is held to half the floor.
        let bound = geometry.clampedSwiGLU == nil ? 0.25 : 0.5
        var lines = [String]()
        for (index, layer) in net.model.layers.enumerated() {
            let input = try XCTUnwrap(bf16["hidden.\(index)"]).asType(.bfloat16).expandedDimensions(axis: 0)
            var output = layer(input, mask: mask, cache: nil, layer: index)
            if index == net.model.layers.count - 1 { output = net.model.norm(output) }
            eval(output)
            let reference = try XCTUnwrap(bf16["hidden.\(index + 1)"]), floor = distance(reference, try XCTUnwrap(exact["hidden.\(index + 1)"]))
            let ours = distance(output[0], reference)
            lines.append(String(format: "  layer %d isolated %.4f of the floor (%.3e / %.3e)", index, ours / max(floor, 1e-30), ours, floor))
            XCTAssertLessThan(ours, bound * floor, "\(label) layer \(index) at bf16 on the reference's input")
        }
        // Where the record carries layer 0's pieces (`IK_PROBE_LAYERS=0`), each on its recorded input.
        if let mlpIn = bf16["0.mlp.in"], let mlpOut = bf16["0.mlp.out"],
           let normed = bf16["0.input_layernorm.out"], let attended = bf16["0.self_attn.out"] {
            let layer = net.model.layers[0]
            func differing(_ ours: MLXArray, _ theirs: MLXArray) -> Int {
                eval(ours)
                return (ours.asType(.float32).reshaped([-1]) .!= theirs.reshaped([-1])).sum().item(Int.self)
            }
            lines.append("  layer 0 pieces: mlp \(differing(layer.feedForward(mlpIn.asType(.bfloat16).expandedDimensions(axis: 0))[0], mlpOut)) of \(mlpOut.size) differ, attention \(differing(layer.attention(normed.asType(.bfloat16).expandedDimensions(axis: 0), mask: mask, cache: nil, layer: 0)[0], attended)) of \(attended.size)")
            if let feedForward = layer.feedForward as? NFKLMMixtureFeedForward, let routerOut = bf16["0.mlp.router.out"],
               let routerIn = bf16["0.mlp.router.in"] {
                // The reference's router returns dense `[tokens, experts]` scores; the record keeps row 0.
                let (weights, chosen) = feedForward.route(routerIn.asType(.bfloat16))
                let dense = putAlong(MLXArray.zeros([routerIn.dim(0), routerOut.dim(0)], dtype: weights.dtype),
                                     chosen, values: weights, axis: -1)
                lines.append("  layer 0 router, first row: \(differing(dense[0], routerOut)) of \(routerOut.size) differ")
                if let expertsIn = bf16["0.mlp.experts.in"], let expertsOut = bf16["0.mlp.experts.out"] {
                    let (w, c) = feedForward.route(expertsIn.asType(.bfloat16))
                    let routed = NFKReferenceRounding.combined(feedForward.experts(expertsIn.asType(.bfloat16), experts: c),
                                                               weights: w, chosen: c)
                    lines.append("  layer 0 experts: \(differing(routed, expertsOut)) of \(expertsOut.size) differ")
                }
            }
            if let feedForward = layer.feedForward as? NFKLMMixtureFeedForward, let shared = feedForward.sharedExpert,
               let sharedOut = bf16["0.mlp.shared_expert.out"] {
                // The reference runs it on a `[tokens, hidden]` view, so the record keeps its first row.
                lines.append("  layer 0 shared expert, first row: \(differing(shared(mlpIn.asType(.bfloat16))[0], sharedOut)) of \(sharedOut.size) differ")
            }
        }
        let logits = net(tokens)[0]
        let referenceLogits = try XCTUnwrap(bf16["output"]), exactLogits = try XCTUnwrap(exact["output"])
        let (oursExact, floor) = (distance(logits, exactLogits), distance(referenceLogits, exactLogits))
        lines.append(String(format: "  logits ours-vs-f32 %.3e, floor %.3e", oursExact, floor))
        print("VALIDATION bf16 \(label):\n" + lines.joined(separator: "\n"))
        XCTAssertLessThanOrEqual(oursExact, 2 * floor, "\(label) logits at bf16 within twice the floor")
    }

    func testQwen3MoeTinyMatchesTheReferenceLayerByLayer() throws {
        var geometry = NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 3, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
            intermediateSize: 96, vocabularySize: 128, ropeTheta: 10_000, rmsEpsilon: 1e-6,
            tiesWordEmbeddings: false)
        geometry.normalizesQueryAndKey = true
        geometry.expertCount = 8
        geometry.activeExpertCount = 2
        geometry.expertIntermediateSize = 32
        geometry.normalizesExpertWeights = true
        try mixtureParity(recordKey: "IK_PARITY_QWEN3_MOE_TINY", mode: "qwen3_moe",
                          label: "qwen3-moe-tiny", geometry: geometry)
    }

    // Qwen2-MoE adds a shared expert gated by a sigmoid beside the routed ones, leaves the routing
    // weights unnormalized, and carries attention biases.
    func testQwen2MoeTinyMatchesTheReferenceLayerByLayer() throws {
        var geometry = NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 3, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
            intermediateSize: 96, vocabularySize: 128, ropeTheta: 10_000, rmsEpsilon: 1e-6,
            tiesWordEmbeddings: false, normalizesQueryAndKey: false, attentionBias: true)
        geometry.expertCount = 8
        geometry.activeExpertCount = 2
        geometry.expertIntermediateSize = 32
        geometry.normalizesExpertWeights = false
        geometry.sharedExpertIntermediateSize = 48
        try mixtureParity(recordKey: "IK_PARITY_QWEN2_MOE_TINY", mode: "qwen2_moe",
                          label: "qwen2-moe-tiny", geometry: geometry)
    }

    // gpt-oss: sliding-window and full layers alternating, a learned sink logit per head, biases on
    // every attention projection and on the router, fused interleaved experts with biases and the
    // clamped SwiGLU, and YaRN with the correction band left fractional.
    func testGPTOSSTinyMatchesTheReferenceLayerByLayer() throws {
        var geometry = NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 4, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
            intermediateSize: 32, vocabularySize: 128, ropeTheta: 150_000, rmsEpsilon: 1e-5,
            tiesWordEmbeddings: false, normalizesQueryAndKey: false, attentionBias: true)
        geometry.expertCount = 4
        geometry.activeExpertCount = 2
        geometry.expertIntermediateSize = 32
        geometry.normalizesExpertWeights = true
        geometry.slidingWindows = [4, nil, 4, nil]
        geometry.attentionSinks = true
        geometry.outputProjectionBias = true
        geometry.routerBias = true
        geometry.clampedSwiGLU = NFKMLXClampedSwiGLU()
        geometry.ropeScaling = try NFKMLXRoPEScaling.read(
            ["rope_type": "yarn", "factor": 32.0, "beta_fast": 32.0, "beta_slow": 1.0, "truncate": false,
             "original_max_position_embeddings": 4096],
            maximumPositions: 131_072)
        try mixtureParity(recordKey: "IK_PARITY_GPT_OSS_TINY", mode: "gpt_oss",
                          label: "gpt-oss-tiny", geometry: geometry)
    }

    func testMixtralTinyMatchesTheReferenceLayerByLayer() throws {
        var geometry = NFKMLXLanguageConfiguration(
            hiddenSize: 64, layerCount: 3, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
            intermediateSize: 32, vocabularySize: 128, ropeTheta: 10_000, rmsEpsilon: 1e-6,
            tiesWordEmbeddings: false)
        geometry.normalizesQueryAndKey = false
        geometry.expertCount = 4
        geometry.activeExpertCount = 2
        geometry.expertIntermediateSize = 32
        geometry.normalizesExpertWeights = true
        try mixtureParity(recordKey: "IK_PARITY_MIXTRAL_TINY", mode: "mixtral",
                          label: "mixtral-tiny", geometry: geometry)
    }

    // The release's special tokens and end token come from tokenizer_config.json, not vocab.json:
    // a ChatML marker must encode to ONE id, and the end token must be the one the release names.
    func testTheReleaseTokenizerResolvesItsSpecialTokens() throws {
        guard let directory = config["IK_VAL_QWEN3"] else { throw XCTSkip("set IK_VAL_QWEN3") }
        let (specials, endToken) = NFKMLXLanguage.specialTokens(inDirectory: URL(fileURLWithPath: directory))
        XCTAssertEqual(specials["<|im_start|>"], 151644)
        XCTAssertEqual(specials["<|im_end|>"], 151645)
        XCTAssertEqual(endToken, 151645, "Qwen3's eos_token is <|im_end|>")

        var manifest: [String: Any] = ["tokenizer": ["type": "bpe-bytelevel", "pretokenizer": "qwen2",
                                                     "specialTokens": specials]]
        manifest["eosTokenId"] = endToken
        let tokenizer = try NFKTokenizer(forManifest: manifest, directory: URL(fileURLWithPath: directory))
        XCTAssertEqual(tokenizer.eosTokenId, 151645)
        let rendered = NFKMLXLanguageBackend.chatMLPrompt(from: [["role": "user", "content": "Hi"]])
        let ids = tokenizer.encode(rendered).map(\.intValue)
        XCTAssertEqual(ids.first, 151644, "the opening marker is one token: \(ids.prefix(4))")
        XCTAssertTrue(ids.contains(151645))
    }

    // JSON-constrained generation on released weights: whatever the model says, it is a document.
    func testConstrainedGenerationOnQwen3ProducesAJSONObject() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_QWEN3"] else { throw XCTSkip("set IK_VAL_QWEN3") }
        let backend = try NFKMLXLanguage.backend(directoryURL: URL(fileURLWithPath: directory))
        // Qwen3 opens every answer with a <think> block. The grammar forbids it, and what the model
        // does with the leftover probability mass is not an answer (measured: `{}`), so the prompt
        // closes the block itself, the way the release's own template does for its no-think mode.
        let prompt = NFKMLXLanguageBackend.chatMLPrompt(from: [
            ["role": "user", "content": "Describe Paris as a JSON object with the keys city, country, and population."],
        ]) + "<think>\n\n</think>\n\n"
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: prompt],
            parameters: [NFKParameterMaxTokens: 96, NFKParameterTemperature: 0,
                         NFKMLXGenerationParameterKey.outputFormat: "json-object"])
        let text = try XCTUnwrap(backend.runInference(for: request).text)
        print("VALIDATION constrained qwen3-0.6B: \(text.trimmingCharacters(in: .whitespacesAndNewlines))")
        let object = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any],
                                   "the output is a JSON object")
        XCTAssertFalse(object.isEmpty, "the object carries fields")
    }

    // The chain and the counts on released weights: Qwen3 wraps its reasoning in <think> tags, so
    // the reply splits and NFKOutputText holds the answer alone.
    func testQwen3ReportsItsChainAndWhatTheTurnCost() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_QWEN3"] else { throw XCTSkip("set IK_VAL_QWEN3") }
        let url = URL(fileURLWithPath: directory)
        var options = NFKMLXGenerationOptions()
        // The release's own template is what opens the block and what names the markers.
        let template = try XCTUnwrap(NFKMLXLanguage.chatTemplate(inDirectory: url),
                                     "the release ships a chat template")
        options.chatTemplate = .jinja(template: template)
        options.maxTokens = 192
        let backend = try NFKMLXLanguage.backend(directoryURL: url, options: options)
        let request = NFKInferenceRequest(
            inputs: [NFKInputMessages: [["role": "user", "content": "What is 2 + 2? Answer briefly."]]],
            parameters: [NFKParameterTemperature: 0])
        let result = try backend.runInference(for: request)

        let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
        let reasoning = result.output(forKey: NFKOutputReasoning) as? String
        print("VALIDATION reasoning qwen3-0.6B: usage \(usage), chain \((reasoning ?? "").count) characters, "
              + "answer \((result.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines))")

        XCTAssertGreaterThan(usage[NFKUsageInputTokens] ?? 0, 0)
        XCTAssertGreaterThan(usage[NFKUsageOutputTokens] ?? 0, 0)
        XCTAssertEqual(usage[NFKUsageCachedTokens], 0, "nothing was cached on a first request")
        let reasoningTokens = try XCTUnwrap(usage[NFKUsageReasoningTokens],
                                            "a format applied, so the chain's share is known")
        XCTAssertLessThanOrEqual(reasoningTokens, usage[NFKUsageOutputTokens] ?? 0)

        let chain = try XCTUnwrap(reasoning, "Qwen3 thinks before it answers")
        XCTAssertGreaterThan(chain.count, 0)
        XCTAssertGreaterThan(reasoningTokens, 0)
        let answer = try XCTUnwrap(result.text)
        XCTAssertFalse(answer.contains("</think>"), "the markers are not part of the answer")
        XCTAssertFalse(chain.contains("</think>"))
    }

    // What a retained prompt cache served is the cached share of the input, which is the one count
    // that only a second request can show.
    func testAReusedPromptCacheIsReportedAsTheCachedShare() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_QWEN3"] else { throw XCTSkip("set IK_VAL_QWEN3") }
        var options = NFKMLXGenerationOptions()
        options.reusesPromptCache = true
        options.maxTokens = 8
        let backend = try NFKMLXLanguage.backend(directoryURL: URL(fileURLWithPath: directory), options: options)
        func ask(_ text: String) throws -> [String: Int] {
            let request = NFKInferenceRequest(inputs: [NFKInputPrompt: text],
                                              parameters: [NFKParameterTemperature: 0])
            return try XCTUnwrap(backend.runInference(for: request).output(forKey: NFKOutputUsage) as? [String: Int])
        }
        let first = try ask("The capital of France is")
        XCTAssertEqual(first[NFKUsageCachedTokens], 0, "the first request prefills everything")

        let second = try ask("The capital of France is famously")
        print("VALIDATION prompt-cache qwen3-0.6B: first \(first), second \(second)")
        XCTAssertGreaterThan(second[NFKUsageCachedTokens] ?? 0, 0, "the shared prefix came from the cache")
        XCTAssertLessThan(second[NFKUsageCachedTokens] ?? 0, second[NFKUsageInputTokens] ?? 0,
                          "the cached share is part of the input, not all of it")
    }

    // The lightest level closes the block through the release's own template, so the model answers
    // without a chain at all.
    func testTheLightestEffortTurnsQwen3sThinkingOff() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_QWEN3"] else { throw XCTSkip("set IK_VAL_QWEN3") }
        let url = URL(fileURLWithPath: directory)
        var options = NFKMLXGenerationOptions()
        options.chatTemplate = .jinja(template: try XCTUnwrap(NFKMLXLanguage.chatTemplate(inDirectory: url)))
        options.maxTokens = 64
        let backend = try NFKMLXLanguage.backend(directoryURL: url, options: options)
        let request = NFKInferenceRequest(
            inputs: [NFKInputMessages: [["role": "user", "content": "What is 2 + 2? Answer briefly."]]],
            parameters: [NFKParameterTemperature: 0,
                         NFKParameterReasoningEffort: NFKReasoningEffortLight])
        let result = try backend.runInference(for: request)
        let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
        print("VALIDATION reasoning-off qwen3-0.6B: usage \(usage), answer "
              + "\((result.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines))")
        XCTAssertNil(result.output(forKey: NFKOutputReasoning), "the template closed the block")
        XCTAssertEqual(usage[NFKUsageReasoningTokens], 0)
        XCTAssertGreaterThan((result.text ?? "").count, 0, "the model still answers")
    }

    // Schema-constrained generation on released weights: the keys, the types, and the parsed
    // NFKOutputStructured come back exactly as the schema asks, from the core's own request key.
    func testASchemaConstrainedRequestOnQwen3ConformsAndReturnsStructuredOutput() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_QWEN3"] else { throw XCTSkip("set IK_VAL_QWEN3") }
        let backend = try NFKMLXLanguage.backend(directoryURL: URL(fileURLWithPath: directory))
        let prompt = NFKMLXLanguageBackend.chatMLPrompt(from: [
            ["role": "user", "content": "Describe Paris as a JSON object with the keys city, country, and population."],
        ]) + "<think>\n\n</think>\n\n"
        let schema: [String: Any] = [
            "type": "object",
            "properties": ["city": ["type": "string"], "country": ["type": "string"],
                           "population": ["type": "integer"], "landlocked": ["type": "boolean"]],
            "required": ["city", "country", "population"],
            "additionalProperties": false,
        ]
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: prompt],
            parameters: [NFKParameterMaxTokens: 96, NFKParameterTemperature: 0, NFKParameterJSONSchema: schema])
        let result = try backend.runInference(for: request)
        let text = try XCTUnwrap(result.text)
        print("VALIDATION schema-constrained qwen3-0.6B: \(text.trimmingCharacters(in: .whitespacesAndNewlines))")
        let object = try XCTUnwrap(result.structured, "the parsed document rides under NFKOutputStructured")
        XCTAssertTrue(Set(object.keys).isSubset(of: ["city", "country", "population", "landlocked"]))
        XCTAssertTrue(Set(object.keys).isSuperset(of: ["city", "country", "population"]))
        XCTAssertTrue(object["city"] is String)
        XCTAssertTrue(object["country"] is String)
        let population = try XCTUnwrap(object["population"] as? NSNumber)
        XCTAssertEqual(population.doubleValue, population.doubleValue.rounded(), "population is an integer")

        // A schema the grammar cannot enforce is an error, not a silently unconstrained run.
        let refused = NFKInferenceRequest(inputs: [NFKInputPrompt: prompt],
                                          parameters: [NFKParameterJSONSchema: ["allOf": [[String: Any]()]]])
        XCTAssertThrowsError(try backend.runInference(for: refused))
    }

    // Speculative decoding on released weights: a 0.6B draft proposing for the 1.7B target must
    // reproduce the target's own greedy continuation token for token — that is the whole contract —
    // and the acceptance rate and wall-clock ratio are what say whether it was worth it.
    func testSpeculativeDecodingReproducesTheTargetsGreedyRunOnQwen3() throws {
        try requireMLXRuntime()
        guard let targetDirectory = config["IK_VAL_QWEN3_1_7B"], let draftDirectory = config["IK_VAL_QWEN3"] else {
            throw XCTSkip("set IK_VAL_QWEN3_1_7B and IK_VAL_QWEN3")
        }
        let (target, tokenizer) = try NFKMLXLanguage.loadedRelease(at: URL(fileURLWithPath: targetDirectory))
        let (draft, _) = try NFKMLXLanguage.loadedRelease(at: URL(fileURLWithPath: draftDirectory))
        let prompt = try XCTUnwrap(tokenizer).encode("The capital of France is").map(\.intValue)

        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = 64
        options.draftTokens = 4

        var plainSeconds = Date()
        let plain = target.generate(prompt: prompt, options: options)
        let plainElapsed = Date().timeIntervalSince(plainSeconds)

        var report = NFKMLXSpeculativeReport()
        plainSeconds = Date()
        let speculative = target.generate(prompt: prompt, options: options, draft: draft, report: &report)
        let speculativeElapsed = Date().timeIntervalSince(plainSeconds)

        print(String(format: "VALIDATION speculative qwen3-1.7B←0.6B: %d tokens, %d rounds, acceptance %.3f, "
                     + "plain %.2f s, speculative %.2f s, ratio %.2fx",
                     plain.count, report.rounds, report.acceptanceRate, plainElapsed, speculativeElapsed,
                     plainElapsed / speculativeElapsed))
        XCTAssertEqual(speculative, plain, "the speculative run is the target's own greedy run")
        XCTAssertGreaterThan(report.acceptanceRate, 0.5, "a same-family draft agrees most of the time")
    }

    // Whether speculation PAYS, measured where it can: a target whose step is bound by memory traffic
    // rather than kernel launches — Qwen3-4B at its released bf16, 8 GB read per token — drafted by
    // the 0.6B. Both sides warm up first (the first generation compiles kernels and materializes lazy
    // weights, which is what made an earlier reading a warm-up artifact), then each is timed twice and
    // the better run is kept. The output is the target's own greedy run either way.
    func testSpeculativeDecodingPaysOnABandwidthBoundTarget() throws {
        try requireMLXRuntime()
        guard let targetDirectory = config["IK_VAL_QWEN3_4B"], let draftDirectory = config["IK_VAL_QWEN3"] else {
            throw XCTSkip("set IK_VAL_QWEN3_4B and IK_VAL_QWEN3")
        }
        func loaded(_ path: String) throws -> NFKMLXLanguageNet {
            let release = URL(fileURLWithPath: path)
            let net = NFKMLXLanguage.makeNet(try NFKMLXLanguage.configuration(
                fromHuggingFace: release.appendingPathComponent("config.json")))
            try NFKMLXLanguage.loadWeights(into: net, fromDirectory: release, precision: .checkpoint)
            return net
        }
        let target = try loaded(targetDirectory)
        let draft = try loaded(draftDirectory)
        let tokenizer = try XCTUnwrap(NFKMLXLanguage.releaseTokenizer(inDirectory: URL(fileURLWithPath: targetDirectory)))
        let prompt = tokenizer.encode("The history of the Roman Empire begins with").map(\.intValue)
        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = 64
        options.draftTokens = 4

        var warm = options
        warm.maxTokens = 4
        _ = target.generate(prompt: prompt, options: warm)
        _ = target.generate(prompt: prompt, options: warm, draft: draft)

        func timed(_ body: () -> [Int]) -> ([Int], Double) {
            let started = Date()
            let result = body()
            return (result, Date().timeIntervalSince(started))
        }
        var plainBest = Double.infinity, speculativeBest = Double.infinity
        var plain = [Int](), speculative = [Int]()
        var report = NFKMLXSpeculativeReport()
        for _ in 0 ..< 2 {
            let (p, plainSeconds) = timed { target.generate(prompt: prompt, options: options) }
            plain = p
            plainBest = Swift.min(plainBest, plainSeconds)
            var round = NFKMLXSpeculativeReport()
            let (s, speculativeSeconds) = timed { target.generate(prompt: prompt, options: options, draft: draft, report: &round) }
            speculative = s
            speculativeBest = Swift.min(speculativeBest, speculativeSeconds)
            report = round
        }
        print(String(format: "VALIDATION speculative qwen3-4B(bf16)←0.6B(bf16): %d tokens, %d rounds, acceptance %.3f, "
                     + "plain %.2f s (%.1f tok/s), speculative %.2f s (%.1f tok/s), ratio %.2fx",
                     plain.count, report.rounds, report.acceptanceRate, plainBest, Double(plain.count) / plainBest,
                     speculativeBest, Double(speculative.count) / speculativeBest, plainBest / speculativeBest))

        // At bf16 the batched verification pass and the single-token pass round differently, so the
        // two runs can part at a NEAR-TIE. Where they part, the two tokens must be the target's own
        // top two at that position, separated by a small margin — anything else is a real defect.
        let shared = zip(speculative, plain).prefix { $0 == $1 }.count
        if shared < Swift.min(speculative.count, plain.count) {
            let prefix = (prompt + plain.prefix(shared)).map { Int32($0) }
            let logits = target(MLXArray(prefix).reshaped([1, prefix.count]))
            eval(logits)
            let row = logits[0, -1].asType(.float32).asArray(Float.self)
            let ranked = row.indices.sorted { row[$0] > row[$1] }
            let margin = row[ranked[0]] - row[ranked[1]]
            print("VALIDATION speculative bf16 divergence at token \(shared): plain \(plain[shared]) vs speculative "
                  + "\(speculative[shared]); the target's top two there are \(ranked[0]) and \(ranked[1]) with margin \(margin)")
            XCTAssertEqual(Set([plain[shared], speculative[shared]]), Set(ranked.prefix(2)),
                           "the runs part only at the target's own top-two tie")
            XCTAssertLessThan(margin, 0.5, "a near-tie, not a wrong token")
            XCTAssertGreaterThan(shared, 16, "the runs agree well past the prompt before any tie")
        }
        XCTAssertGreaterThan(report.acceptanceRate, 0.3)
        NFKMLXGPU.clearCache()
    }

    // Follow-on to the music embedding win: the SMALLER Qwen3 releases are TIED, so their input
    // embedding IS the logit head — `logits(fromHidden:)` routes through `embedTokens.asLinear`, which
    // becomes a QuantizedEmbedding.asLinear once the embedding is packed. So quantizing the embedding
    // here quantizes the output projection too, the cost the untied music LM avoided. This measures
    // that hit against the Qwen3 logit records, at 4-bit and 8-bit, before any tied model packs its
    // embedding by default. Opt-in: it loads each release several times.
    func testTheTiedEmbeddingQuantizationCostAgainstTheRecord() throws {
        try requireMLXRuntime()
        try XCTSkipUnless(config["IK_QWEN_EMB_PROBE"] == "1",
                          "set IK_QWEN_EMB_PROBE=1 to probe quantizing a tied model's embedding")
        let models = [("qwen3-0.6B", "IK_PARITY_QWEN3", "IK_VAL_QWEN3"),
                      ("qwen3-1.7B", "IK_PARITY_QWEN3_1_7B", "IK_VAL_QWEN3_1_7B")]
        for (label, recordKey, dirKey) in models {
            guard let path = config[recordKey], let directory = config[dirKey] else {
                print("EMB PROBE \(label): skipped (records absent)"); continue
            }
            let arrays = try loadArrays(url: URL(fileURLWithPath: path))
            let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
            let reference = try XCTUnwrap(arrays["output"]).reshaped([-1])
                .asArray(Float.self).map(Double.init)
            let release = URL(fileURLWithPath: directory)
            let configuration = try NFKMLXLanguage.configuration(
                fromHuggingFace: release.appendingPathComponent("config.json"))
            XCTAssertTrue(configuration.tiesWordEmbeddings, "\(label) is expected to be tied")

            func measure(_ prepare: (NFKMLXLanguageNet) throws -> Void) throws -> Double {
                let net = NFKMLXLanguage.makeNet(configuration)
                try NFKMLXLanguage.loadWeights(into: net, fromDirectory: release)
                try prepare(net)
                let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
                eval(logits)
                let ours = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
                NFKMLXGPU.clearCache()
                return cosine(ours, reference)
            }

            func packEmbedding(_ net: NFKMLXLanguageNet, bits: Int) {
                MLXNN.quantize(model: net, groupSize: 64, bits: bits) { _, layer in
                    guard let embedding = layer as? Embedding,
                          !(embedding is QuantizedEmbedding) else { return false }
                    return embedding.weight.shape[1] % 64 == 0
                }
            }
            let baseline = try measure { _ in }
            let linear4 = try measure { try NFKMLXQuantization.quantize(module: $0, bits: 4, groupSize: 64) }
            let linear4embedding4 = try measure {
                try NFKMLXQuantization.quantize(module: $0, bits: 4, groupSize: 64, includeEmbeddings: true)
            }
            let linear8 = try measure { try NFKMLXQuantization.quantize(module: $0, bits: 8, groupSize: 64) }
            let linear8embedding8 = try measure {
                try NFKMLXQuantization.quantize(module: $0, bits: 8, groupSize: 64, includeEmbeddings: true)
            }
            let linear4embedding8 = try measure { net in
                try NFKMLXQuantization.quantize(module: net, bits: 4, groupSize: 64)
                packEmbedding(net, bits: 8)
            }
            print("EMB PROBE \(label): float \(baseline)")
            print("EMB PROBE \(label): 4-bit Linear \(linear4), +4-bit emb \(linear4embedding4), "
                  + "+8-bit emb \(linear4embedding8)")
            print("EMB PROBE \(label): 8-bit Linear \(linear8), +8-bit emb \(linear8embedding8)")
            XCTAssertGreaterThan(baseline, 0.9999, "\(label) baseline reproduces the record")
            // The tied embedding at the SAME width as the Linear layers costs almost nothing beyond
            // the Linear quantization itself, which is the dominant term for these small models.
            XCTAssertGreaterThan(linear8embedding8, linear8 - 0.01,
                                 "\(label): packing the tied embedding at 8-bit is nearly free")
        }
    }

    // End to end: greedy generation through the key-value cache has to reproduce the reference's own
    // continuation exactly. This is what proves the cache, the rotary offsets, and the sampling path
    // together — none of which the single forward pass above exercises.
    func testQwen3ReproducesTheReferenceContinuation() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3"], let directory = config["IK_VAL_QWEN3"] else {
            throw XCTSkip("set IK_PARITY_QWEN3 and IK_VAL_QWEN3")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let reference = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self).map(Int.init)

        let release = URL(fileURLWithPath: directory)
        let configuration = try NFKMLXLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXLanguage.makeNet(configuration)
        try NFKMLXLanguage.loadWeights(into: net,
                                       from: release.appendingPathComponent("model.safetensors"))

        var options = NFKMLXGenerationOptions()
        options.temperature = 0                       // greedy, as the reference generated
        options.maxTokens = reference.count
        let produced = net.generate(prompt: tokens, options: options)

        print("VALIDATION PARITY qwen3: continuation \(produced) vs reference \(reference)")
        XCTAssertEqual(produced, reference, "greedy decoding reproduces the reference's tokens")
    }

    // The 8-bit key-value cache was first measured on a tiny random net. This measures every shipped bit
    // width on the RELEASED Qwen3-0.6B against the reference record, so the 4-bit question is answered
    // by a number rather than left open. Two readings per setting: the last-position logits after a
    // token-by-token decode through the packed cache (every key and value is read back from its packed
    // form, the harshest path), and the greedy continuation against the reference's own.
    func testTheCacheQuantizationBitWidthsAgainstTheQwen3Record() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3"], let directory = config["IK_VAL_QWEN3"] else {
            throw XCTSkip("set IK_PARITY_QWEN3 and IK_VAL_QWEN3")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let referenceContinuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self).map(Int.init)
        let lastRow = referenceLogits[referenceLogits.shape[0] - 1].asArray(Float.self).map(Double.init)
        let theirBest = lastRow.indices.max { lastRow[$0] < lastRow[$1] }

        let release = URL(fileURLWithPath: directory)
        let configuration = try NFKMLXLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXLanguage.makeNet(configuration)
        try NFKMLXLanguage.loadWeights(into: net,
                                       from: release.appendingPathComponent("model.safetensors"))

        struct Reading { let label: String; let logitCosine: Double; let sameArgmax: Bool; let agreeing: Int }
        let settings: [(String, NFKMLXKeyValueCache.Quantization?)] = [
            ("float", nil),
            ("8-bit/64 per-position", .init(bits: 8, groupSize: 64, keyAxis: .headDimension)),
            ("4-bit/64 per-position", .init(bits: 4, groupSize: 64, keyAxis: .headDimension)),
            ("4-bit/32 per-position", .init(bits: 4, groupSize: 32, keyAxis: .headDimension)),
        ]
        var readings: [Reading] = []
        for (label, quantization) in settings {
            let cache = NFKMLXKeyValueCache(layerCount: configuration.layerCount, quantization: quantization)
            var last: [Double] = []
            for token in tokens {
                let logits = net(MLXArray([Int32(token)]).reshaped([1, 1]), cache: cache)
                eval(logits)
                last = logits[0, -1].asArray(Float.self).map(Double.init)
            }
            let ourBest = last.indices.max { last[$0] < last[$1] }

            var options = NFKMLXGenerationOptions()
            options.temperature = 0
            options.maxTokens = referenceContinuation.count
            options.cacheQuantization = quantization
            let produced = net.generate(prompt: tokens, options: options)
            let agreeing = zip(produced, referenceContinuation).prefix { $0 == $1 }.count
            readings.append(Reading(label: label, logitCosine: cosine(last, lastRow),
                                    sameArgmax: ourBest == theirBest, agreeing: agreeing))
            NFKMLXGPU.clearCache()
        }
        for reading in readings {
            print("VALIDATION kv-cache qwen3-0.6B \(reading.label): last-logit cosine \(reading.logitCosine), "
                  + "argmax \(reading.sameArgmax ? "same" : "DIFFERENT"), "
                  + "continuation \(reading.agreeing)/\(referenceContinuation.count) with the reference")
        }
        XCTAssertGreaterThan(readings[0].logitCosine, 0.9999, "the float cache reproduces the record")
        XCTAssertEqual(readings[0].agreeing, referenceContinuation.count, "the float cache reproduces the continuation")
        XCTAssertGreaterThan(readings[1].logitCosine, 0.99, "8-bit tracks the full-precision logits")
        XCTAssertTrue(readings[1].sameArgmax, "8-bit predicts the same next token")
    }

    // Which AXIS a 4-bit cache should quantize along, measured on the released Qwen3-0.6B's own keys
    // and values over a prompt long enough to fill per-channel groups. The shipped cache groups each
    // position along the head dimension (per token); KIVI's observation is that keys carry per-channel
    // outliers, so grouping a channel along the sequence (per channel) keeps their precision. This
    // reports the relative reconstruction error of every layer's K and V under each axis at 4 bits,
    // which is what decides whether a per-channel key layout is worth building into the cache.
    /// A 132-token paragraph, long enough to fill two 64-position key groups.
    private static let longPrompt = "The quick brown fox jumps over the lazy dog while the orchestra tunes in the hall below. "
            + "Autumn light falls across the harbor, where fishing boats unload crates of silver mackerel "
            + "and the market opens its shutters one by one. A librarian catalogues the day's returns, a "
            + "baker scores the crust of a sourdough loaf, and two children argue about whether the moon "
            + "follows the car or the car follows the moon. The train from the capital arrives eleven "
            + "minutes late, as it does on most Tuesdays, and the station clock is corrected by hand. "
            + "By evening the rain has come, soft and persistent, and every window in the town is lit."

    func testTheKeyValueQuantizationAxisDiagnostic() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_QWEN3"] else { throw XCTSkip("set IK_VAL_QWEN3") }
        let release = URL(fileURLWithPath: directory)
        let (net, tokenizer) = try NFKMLXLanguage.loadedRelease(at: release)
        let tokens = try XCTUnwrap(tokenizer).encode(Self.longPrompt).map { Int32($0.intValue) }
        XCTAssertGreaterThan(tokens.count, 128, "the prompt fills at least two 64-position groups")

        let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount)
        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]), cache: cache)
        eval(logits)
        let arrays = cache.exportedArrays()

        func relativeError(_ x: MLXArray, groupSize: Int, bits: Int) -> Double {
            let (packed, scales, biases) = MLX.quantized(x, groupSize: groupSize, bits: bits)
            let back = MLX.dequantized(packed, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
            let error = sqrt(((back - x) * (back - x)).sum()) / sqrt((x * x).sum())
            eval(error)
            return Double(error.item(Float.self))
        }
        struct Row { var perToken64 = 0.0, perToken32 = 0.0, perChannel64 = 0.0, perChannel32 = 0.0 }
        var keyRows = [Row](), valueRows = [Row]()
        for layer in 0 ..< net.configuration.layerCount {
            guard let keys = arrays["layer.\(layer).keys"], let values = arrays["layer.\(layer).values"] else { continue }
            // Per channel: the sequence axis becomes the last axis, trimmed to whole groups.
            let length = keys.dim(2), whole = length - length % 64
            for (source, isKey) in [(keys, true), (values, false)] {
                var row = Row()
                row.perToken64 = relativeError(source, groupSize: 64, bits: 4)
                row.perToken32 = relativeError(source, groupSize: 32, bits: 4)
                let alongSequence = source[0..., 0..., 0 ..< whole, 0...].transposed(0, 1, 3, 2)
                row.perChannel64 = relativeError(alongSequence, groupSize: 64, bits: 4)
                row.perChannel32 = relativeError(alongSequence, groupSize: 32, bits: 4)
                if isKey { keyRows.append(row) } else { valueRows.append(row) }
            }
        }
        func mean(_ rows: [Row], _ pick: (Row) -> Double) -> Double { rows.map(pick).reduce(0, +) / Double(rows.count) }
        func report(_ label: String, _ rows: [Row]) {
            print(String(format: "VALIDATION kv-axis qwen3-0.6B %@ 4-bit mean relative error: per-token g64 %.4f, g32 %.4f; "
                         + "per-channel g64 %.4f, g32 %.4f (over %d layers, %d positions)",
                         label, mean(rows, \.perToken64), mean(rows, \.perToken32), mean(rows, \.perChannel64),
                         mean(rows, \.perChannel32), rows.count, tokens.count))
            let worst = rows.enumerated().max { $0.element.perToken64 < $1.element.perToken64 }!
            print(String(format: "VALIDATION kv-axis qwen3-0.6B %@ worst layer %d: per-token g64 %.4f, per-channel g64 %.4f",
                         label, worst.offset, worst.element.perToken64, worst.element.perChannel64))
        }
        report("keys", keyRows)
        report("values", valueRows)
        NFKMLXGPU.clearCache()
    }

    // The per-channel key layout measured end to end on the released Qwen3-0.6B over the same long
    // prompt the diagnostic used, beside the per-position layout that collapsed at 4 bits. One prefill
    // packs the prompt (two full groups of 64 and a residual), then a greedy continuation runs through
    // the packed cache; both are scored against the float cache.
    func testThePerChannelKeyCacheOnQwen3() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_QWEN3"] else { throw XCTSkip("set IK_VAL_QWEN3") }
        let (net, tokenizer) = try NFKMLXLanguage.loadedRelease(at: URL(fileURLWithPath: directory))
        let tokens = try XCTUnwrap(tokenizer).encode(Self.longPrompt).map(\.intValue)
        XCTAssertGreaterThan(tokens.count, 128)

        struct Reading { let label: String; let logitCosine: Double; let sameArgmax: Bool; let agreeing: Int }
        let settings: [(String, NFKMLXKeyValueCache.Quantization?)] = [
            ("float", nil),
            ("8-bit/64 per-position", .init(bits: 8, groupSize: 64, keyAxis: .headDimension)),
            ("4-bit/64 per-position", .init(bits: 4, groupSize: 64, keyAxis: .headDimension)),
            ("4-bit/32 per-position", .init(bits: 4, groupSize: 32, keyAxis: .headDimension)),
            ("4-bit/64 per-channel", .init(bits: 4, groupSize: 64, keyAxis: .sequence)),
            ("4-bit/32 per-channel", .init(bits: 4, groupSize: 32, keyAxis: .sequence)),
            ("8-bit/64 per-channel", .init(bits: 8, groupSize: 64, keyAxis: .sequence)),
        ]
        var floatLast = [Double]()
        var floatContinuation = [Int]()
        var readings = [Reading]()
        for (label, quantization) in settings {
            let cache = NFKMLXKeyValueCache(layerCount: net.configuration.layerCount, quantization: quantization)
            let logits = net(MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count]), cache: cache)
            eval(logits)
            let last = logits[0, -1].asArray(Float.self).map(Double.init)
            var options = NFKMLXGenerationOptions()
            options.temperature = 0
            options.maxTokens = 24
            options.cacheQuantization = quantization
            let continuation = net.generate(prompt: tokens, options: options)
            if quantization == nil {
                floatLast = last
                floatContinuation = continuation
            }
            let ours = last.indices.max { last[$0] < last[$1] }
            let theirs = floatLast.indices.max { floatLast[$0] < floatLast[$1] }
            readings.append(Reading(label: label, logitCosine: cosine(last, floatLast), sameArgmax: ours == theirs,
                                    agreeing: zip(continuation, floatContinuation).prefix { $0 == $1 }.count))
            NFKMLXGPU.clearCache()
        }
        for reading in readings {
            print("VALIDATION kv-cache long-prompt qwen3-0.6B \(reading.label): last-logit cosine \(reading.logitCosine), "
                  + "argmax \(reading.sameArgmax ? "same" : "DIFFERENT"), "
                  + "continuation \(reading.agreeing)/\(floatContinuation.count) with the float cache")
        }
        let byLabel = Dictionary(uniqueKeysWithValues: readings.map { ($0.label, $0) })
        XCTAssertGreaterThan(byLabel["8-bit/64 per-position"]!.logitCosine, 0.99)
        XCTAssertGreaterThan(byLabel["4-bit/64 per-channel"]!.logitCosine, byLabel["4-bit/64 per-position"]!.logitCosine,
                             "grouping the keys per channel is what 4 bits needs")
        XCTAssertGreaterThan(byLabel["4-bit/32 per-channel"]!.logitCosine, byLabel["4-bit/32 per-position"]!.logitCosine)
        XCTAssertGreaterThan(byLabel["8-bit/64 per-channel"]!.logitCosine, 0.9999,
                             "8-bit per-channel keys reproduce the float cache")
        XCTAssertGreaterThan(byLabel["8-bit/64 per-channel"]!.logitCosine, byLabel["8-bit/64 per-position"]!.logitCosine)
    }

    // The same decoder at a larger size, from a SHARDED release. Every Qwen3 above 0.6B splits its
    // weights across files with an index naming which shard holds each tensor, so this covers the
    // loader's shard path as well as the geometry.
    func testQwen3AtOnePointSevenBillionMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3_1_7B"], let directory = config["IK_VAL_QWEN3_1_7B"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_1_7B and IK_VAL_QWEN3_1_7B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let referenceContinuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self).map(Int.init)

        let release = URL(fileURLWithPath: directory)
        let configuration = try NFKMLXLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        XCTAssertEqual(configuration.hiddenSize, 2048, "the 1.7B geometry is read from its own config")
        let net = NFKMLXLanguage.makeNet(configuration)
        try NFKMLXLanguage.loadWeights(into: net, fromDirectory: release)

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        let ours = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY qwen3-1.7b: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the larger size matches the reference too")

        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = referenceContinuation.count
        let produced = net.generate(prompt: tokens.map(Int.init), options: options)
        XCTAssertEqual(produced, referenceContinuation, "greedy decoding reproduces the reference")
    }

    // The two largest released YOLOv8 sizes. Both run the full depth multiple, so their C2f stages
    // repeat [3, 6, 6, 3] where the smaller sizes repeat less; x is wider still. A wrong width or
    // repeat count fails the strict load with a shape rather than a number, which is what makes these
    // presets self-checking.
    func testYOLOLargeSizesMatchTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("yolov8l", "yolov8x")
        try requireMLXRuntime()
        let sizes: [(String, String, String, NFKMLXYOLOConfiguration)] = [
            ("l", "IK_VAL_YOLO_LARGE", "IK_PARITY_YOLO_LARGE", .large),
            ("x", "IK_VAL_YOLO_XLARGE", "IK_PARITY_YOLO_XLARGE", .extraLarge),
        ]
        for (name, weightsKey, parityKey, geometry) in sizes {
            let (inputTensor, referenceOutput) = try record(parityKey)
            let net = NFKMLXYOLONet(geometry)
            try NFKMLXYOLO.loadWeights(into: net, from: weights(weightsKey))
            net.train(false)

            let ours = net.predictions(inputTensor)
            eval(ours)
            XCTAssertEqual(ours.shape, referenceOutput.shape, "yolov8\(name): same prediction grid")
            let boxes = cosine(ours[0..., 0 ..< 4].reshaped([-1]).asArray(Float.self).map(Double.init),
                               referenceOutput[0..., 0 ..< 4].reshaped([-1]).asArray(Float.self).map(Double.init))
            let classes = cosine(ours[0..., 4...].reshaped([-1]).asArray(Float.self).map(Double.init),
                                 referenceOutput[0..., 4...].reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY yolov8\(name): box cosine \(boxes), class cosine \(classes)")
            XCTAssertGreaterThan(boxes, 0.99, "yolov8\(name) boxes match the release")
            XCTAssertGreaterThan(classes, 0.99, "and so do its class probabilities")
        }
    }

    // The largest size this machine can hold at float32: 4B parameters is about 16 GB of weights on
    // each side, and the oracle and this run are separate processes. Three shards rather than two, a
    // deeper stack (36 layers), and a wider hidden size than 1.7B — all read from the release's own
    // config rather than a preset, which is what makes the family scale by configuration.
    func testQwen3AtFourBillionMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3_4B"], let directory = config["IK_VAL_QWEN3_4B"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_4B and IK_VAL_QWEN3_4B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let referenceContinuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self).map(Int.init)

        let release = URL(fileURLWithPath: directory)
        let configuration = try NFKMLXLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        XCTAssertEqual(configuration.layerCount, 36)
        XCTAssertEqual(configuration.hiddenSize, 2560)
        let net = NFKMLXLanguage.makeNet(configuration)
        try NFKMLXLanguage.loadWeights(into: net, fromDirectory: release)

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        let ours = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY qwen3-4b: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the 4B size matches the reference")

        var options = NFKMLXGenerationOptions()
        options.temperature = 0
        options.maxTokens = referenceContinuation.count
        XCTAssertEqual(net.generate(prompt: tokens.map(Int.init), options: options),
                       referenceContinuation, "greedy decoding reproduces the reference")
    }

    // The x8 release: the same network as x4 with a THIRD ×2 pixel-shuffle stage, which is what the
    // power-of-two branch of the reference upsampler produces. A checkpoint fits only its own scale,
    // so the strict load is itself a check on the stage count.
    func testSwinIRMatchesTheReferenceUpscaleAtScaleEight() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_SWINIR_X8")
        let net = try NFKMLXSwinIR.makeNet(.classicalSRx8)
        try NFKMLXSwinIR.loadWeights(into: net, from: weights("IK_VAL_SWINIR_X8"))
        XCTAssertEqual(NFKMLXSwinIRConfiguration.classicalSRx8.upsampleStages, 3)

        let upscaled = net.upscale(inputTensor)
        eval(upscaled)
        XCTAssertEqual(upscaled.shape[0], inputTensor.shape[0] * 8, "a ×8 upsampler multiplies the side by eight")
        let count = referenceOutput.size
        let ours = upscaled.reshaped([count]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([count]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        let meanAbsolute = zip(ours, theirs).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(count)
        print("VALIDATION PARITY swinir-x8: cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.999, "the ×8 upscale matches the reference")
        XCTAssertLessThan(meanAbsolute, 0.01, "and agrees pixelwise")
    }

    // The lightweight release, which is not the classical network at a smaller size: it reconstructs
    // through `pixelshuffledirect` — ONE convolution to 3·scale² channels and a single shuffle, with
    // neither the convolution before the upsampler nor the one after it. Its checkpoint carries a
    // single `upsample.0`, so a strict load is itself the check that the tail is right.
    func testSwinIRLightweightMatchesTheReference() throws {
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_SWINIR_LIGHT_X2")
        let net = try NFKMLXSwinIR.makeNet(.lightweightSRx2)
        XCTAssertNil(net.convBeforeUpsample, "the direct upsampler has no convolution before it")
        XCTAssertNil(net.convLast, "and none after it")
        try NFKMLXSwinIR.loadWeights(into: net, from: weights("IK_VAL_SWINIR_LIGHT_X2"))

        let upscaled = net.upscale(inputTensor)
        eval(upscaled)
        XCTAssertEqual(upscaled.shape[0], inputTensor.shape[0] * 2)
        let count = referenceOutput.size
        let ours = upscaled.reshaped([count]).asArray(Float.self).map(Double.init)
        let theirs = referenceOutput.reshaped([count]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        let meanAbsolute = zip(ours, theirs).reduce(0.0) { $0 + abs($1.0 - $1.1) } / Double(count)
        print("VALIDATION PARITY swinir-light-x2: cosine \(similarity), mean |difference| \(meanAbsolute)")
        XCTAssertGreaterThan(similarity, 0.999, "the lightweight release matches the reference")
        XCTAssertLessThan(meanAbsolute, 0.01, "and agrees pixelwise")
    }

    // MARK: Gemma 4

    // The Gemma 4 text decoder against transformers' own implementation on the released E2B weights.
    //
    // Reaching this took the per-layer isolation harness below: a structural check passed 600/600
    // while the forward scored 0.0044, and four whole-model guesses moved it to 0.48 without finding
    // the cause. Isolating showed the input to layer 0 was exact and its `input_layernorm` was not,
    // which located the first defect precisely — Gemma 4 normalizes with a PLAIN scale, where Gemma 3
    // used `1 + weight`. Then the MLP (Gemma's activation is gelu, not silu), then the full-attention
    // layers' `proportional` rotary. Each fix was one measurement, not a guess.
    func testGemma4MatchesTheReferenceLogits() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4"], let directory = config["IK_VAL_GEMMA4"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4 and IK_VAL_GEMMA4")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        let release = URL(fileURLWithPath: directory)
        let geometry = try NFKMLXGemmaLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXGemmaLanguage.makeNet(geometry)
        try NFKMLXGemmaLanguage.loadWeights(into: net, fromDirectory: release)

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        XCTAssertEqual(logits.shape, [1, referenceLogits.shape[0], referenceLogits.shape[1]])

        let ours = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY gemma4-e2b: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.999, "the decoder matches the reference implementation")

        let vocabulary = referenceLogits.shape[1]
        for position in 0 ..< referenceLogits.shape[0] {
            let base = position * vocabulary
            let ourBest = (0 ..< vocabulary).max { ours[base + $0] < ours[base + $1] }
            let theirBest = (0 ..< vocabulary).max { theirs[base + $0] < theirs[base + $1] }
            XCTAssertEqual(ourBest, theirBest, "position \(position) predicts the same token")
        }
    }

    // The next released size, measured at the precision it ships in: this side loads at `.checkpoint`
    // (bf16) against the reference at float32 (`run_reference.py gemma4`), so the thresholds are
    // half-precision ones. The structural claim (42 layers, 2 KV heads, kv-shared 18, doubled widths) is
    // what this measures; the E2B float32 record is what pins the arithmetic to more digits.
    func testGemma4E4BMatchesTheReferenceLogits() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_E4B"], let directory = config["IK_VAL_GEMMA4_E4B"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_E4B and IK_VAL_GEMMA4_E4B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        let release = URL(fileURLWithPath: directory)
        let geometry = try NFKMLXGemmaLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXGemmaLanguage.makeNet(geometry)
        try NFKMLXGemmaLanguage.loadWeights(into: net, fromDirectory: release, precision: .checkpoint)

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        XCTAssertEqual(logits.shape, [1, referenceLogits.shape[0], referenceLogits.shape[1]])

        let ours = logits[0].reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY gemma4-e4b: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.99,
                             "the decoder matches the reference at the released precision")

        let vocabulary = referenceLogits.shape[1]
        var agreements = 0
        for position in 0 ..< referenceLogits.shape[0] {
            let base = position * vocabulary
            let ourBest = (0 ..< vocabulary).max { ours[base + $0] < ours[base + $1] }
            let theirBest = (0 ..< vocabulary).max { theirs[base + $0] < theirs[base + $1] }
            if ourBest == theirBest { agreements += 1 }
        }
        print("VALIDATION PARITY gemma4-e4b: argmax agreement \(agreements)/\(referenceLogits.shape[0])")
        XCTAssertEqual(agreements, referenceLogits.shape[0],
                       "every position predicts the same token")
    }

    // The isolation harness. A whole-model cosine says a port is wrong; this says WHERE. The oracle
    // records the state entering the stack and the state each layer produced, so walking them together
    // finds the FIRST layer that diverges — everything after it is downstream of that one mistake.
    func testGemma4LayerByLayerAgainstTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4"], let directory = config["IK_VAL_GEMMA4"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4 and IK_VAL_GEMMA4")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard arrays["hidden.0"] != nil else {
            throw XCTSkip("the record predates the per-layer capture; regenerate it")
        }
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)

        let release = URL(fileURLWithPath: directory)
        let geometry = try NFKMLXGemmaLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXGemmaLanguage.makeNet(geometry)
        try NFKMLXGemmaLanguage.loadWeights(into: net, fromDirectory: release)

        let ours = net.hiddenStates(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(ours)

        var firstBad: Int?
        var report = [String]()
        for index in 0 ..< ours.count {
            guard let reference = arrays["hidden.\(index)"] else { break }
            let mine = ours[index].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard mine.count == theirs.count else {
                report.append("\(index): shape \(ours[index].shape) vs \(reference.shape)")
                firstBad = firstBad ?? index
                break
            }
            let similarity = cosine(mine, theirs)
            let label = index == 0 ? "embedding" : "after layer \(index - 1)"
            report.append(String(format: "  %-18s cosine %.10f", (label as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation gemma4:\n" + report.joined(separator: "\n"))
        if let firstBad {
            let label = firstBad == 0 ? "the embedding" : "layer \(firstBad - 1)"
            print("VALIDATION isolation gemma4: FIRST DIVERGENCE at \(label)")
        } else {
            print("VALIDATION isolation gemma4: every layer matches")
        }
    }

    // MARK: Gemma 4 mixture of experts (the 26B-A4B family)

    // The routed-expert block — the scale-free router norm, the learned per-channel and per-expert
    // scales, the softmax and top-k, and the fused-projection experts summed BESIDE the dense
    // feed-forward — at a tiny random configuration, since the released mixture does not fit. The
    // oracle saves its weights in the release naming (`model.layers.N.experts.gate_up_proj`), which the
    // net's own key paths match once the `model.` prefix is stripped, so no per-tensor remap is needed.
    // Every hidden state is compared so a divergence lands on a layer.
    func testGemma4MixtureTinyMatchesTheReferenceLayerByLayer() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_MOE"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_MOE (run_reference.py gemma4_moe)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        let net = NFKMLXGemmaLanguage.makeNet(.tinyMixture)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::model.") else { return nil }
            return (String(key.dropFirst("w::model.".count)), value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let ours = net.hiddenStates(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(ours)

        var firstBad: Int?
        var report = [String]()
        for index in 0 ..< ours.count {
            guard let reference = arrays["hidden.\(index)"] else { break }
            let mine = ours[index].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard mine.count == theirs.count else {
                report.append("\(index): shape \(ours[index].shape) vs \(reference.shape)")
                firstBad = firstBad ?? index
                break
            }
            let similarity = cosine(mine, theirs)
            let label = index == 0 ? "embedding" : "after layer \(index - 1)"
            report.append(String(format: "  %-18s cosine %.10f", (label as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation gemma4-moe-tiny:\n" + report.joined(separator: "\n"))
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma4-moe-tiny: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the mixture block's arithmetic matches the reference")
    }

    // MARK: Gemma 4 shared key and value projections (the 26B-A4B, 12B and 31B releases)

    // A release that sets `attention_k_eq_v` does two things on its FULL-attention layers only: it
    // drops `v_proj` and takes the value from the key PROJECTION, read before the key norm and the
    // rotary, and it runs `num_global_key_value_heads` in place of `num_key_value_heads`. Neither
    // behavior appears in a release that leaves the flag off, and the three releases that set it are
    // all too large for this machine, so the arithmetic is measured at a tiny random configuration.
    // The reference record carries no `v_proj` for the full layer, so a strict apply also proves the
    // net does not ask for one.
    func testGemma4SharedKeyValueTinyMatchesTheReferenceLayerByLayer() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_SHARED_KV"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_SHARED_KV (run_reference.py gemma4_shared_kv)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        XCTAssertNil(arrays["w::model.layers.1.self_attn.v_proj.weight"],
                     "the reference drops v_proj on a full-attention layer")

        let net = NFKMLXGemmaLanguage.makeNet(.sharedKeyValueTiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::model.") else { return nil }
            return (String(key.dropFirst("w::model.".count)), value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let ours = net.hiddenStates(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(ours)

        var firstBad: Int?
        var report = [String]()
        for index in 0 ..< ours.count {
            guard let reference = arrays["hidden.\(index)"] else { break }
            let mine = ours[index].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard mine.count == theirs.count else {
                report.append("\(index): shape \(ours[index].shape) vs \(reference.shape)")
                firstBad = firstBad ?? index
                break
            }
            let similarity = cosine(mine, theirs)
            let label = index == 0 ? "embedding" : "after layer \(index - 1)"
            report.append(String(format: "  %-18s cosine %.10f", (label as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation gemma4-shared-kv-tiny:\n" + report.joined(separator: "\n"))
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma4-shared-kv-tiny: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the shared key-value layer matches the reference")
    }

    // The Gemma text-generation backend end to end: build it from the released E2B directory and
    // generate greedily. The decoder is already at parity layer by layer, so this exercises the
    // tokenizer and the prefill-only generation loop — the pieces the backend adds — and asserts the
    // output is coherent text rather than empty or garbage.
    func testGemmaBackendGeneratesText() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_GEMMA4"] else { throw XCTSkip("set IK_VAL_GEMMA4") }
        let backend = try NFKMLXGemmaLanguage.backend(directoryURL: URL(fileURLWithPath: directory))
        XCTAssertTrue(backend.isReady)
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "The capital of France is"],
            parameters: [NFKParameterMaxTokens: 8, NFKParameterTemperature: 0])
        let result = try backend.runInference(for: request)
        let text = try XCTUnwrap(result.output(forKey: NFKOutputText) as? String)
        print("VALIDATION gemma backend generated: \(text.debugDescription)")
        XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                       "the backend produces non-empty text")
    }

    // MARK: Gemma 3

    /// Loads a tiny record's `w::model.*` weights into a Gemma 3 net (the release naming, which the
    /// module's keys match once `model.` is stripped) and walks its hidden states against the record.
    private func gemma3Isolation(_ states: [MLXArray], arrays: [String: MLXArray], name: String) -> Int? {
        var firstBad: Int?
        var report = [String]()
        for index in 0 ..< states.count {
            guard let reference = arrays["hidden.\(index)"] else { break }
            let mine = states[index].reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard mine.count == theirs.count else {
                report.append("\(index): shape \(states[index].shape) vs \(reference.shape)")
                firstBad = firstBad ?? index
                break
            }
            let similarity = cosine(mine, theirs)
            let label = index == 0 ? "embedding" : "after layer \(index - 1)"
            report.append(String(format: "  %-18s cosine %.10f", (label as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation \(name):\n" + report.joined(separator: "\n"))
        return firstBad
    }

    /// The per-position argmax agreement between two `[positions, vocabulary]` logit matrices.
    private func argmaxAgreement(_ mine: [Double], _ theirs: [Double], vocabulary: Int) -> Int {
        var agreements = 0
        for position in 0 ..< (mine.count / vocabulary) {
            let base = position * vocabulary
            let ourBest = (0 ..< vocabulary).max { mine[base + $0] < mine[base + $1] }
            let theirBest = (0 ..< vocabulary).max { theirs[base + $0] < theirs[base + $1] }
            if ourBest == theirBest { agreements += 1 }
        }
        return agreements
    }

    // The Gemma 3 decoder's arithmetic at a tiny random configuration against transformers' own
    // Gemma3ForCausalLM: a 4-position window over a sliding/sliding/full pattern (the 12-token prompt
    // makes the sliding layers see less than the full one), a linear rotary scaling on the full layer,
    // an attention soft-cap, and a final logit soft-cap. Then the cache: the reference decodes its
    // greedy continuation through a hybrid cache, and this side's cached step-by-step decode must
    // reproduce it token for token AND read the logits a full teacher-forced pass reads.
    func testGemma3TinyMatchesTheReferenceLayerByLayerAndThroughTheCache() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA3_TINY"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3_TINY (run_reference.py gemma3_tiny)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)
        let fullLogits = try XCTUnwrap(arrays["full_logits"])

        var configuration = NFKMLXGemma3Configuration.tiny
        configuration.finalLogitSoftcap = 30
        let net = NFKMLXGemma3Net(configuration)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::model.") else { return nil }
            return (String(key.dropFirst("w::model.".count)), value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let states = net.layerStates(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(states)
        let firstBad = gemma3Isolation(states, arrays: arrays, name: "gemma3-tiny")
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma3-tiny: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the decoder's arithmetic matches the reference")

        // The cached decode: prefill the prompt, then feed each greedy token back through the cache.
        let cache = NFKMLXGemma3Cache(layerCount: configuration.layerCount, slidingWindow: configuration.slidingWindow)
        var last = net(MLXArray(tokens).reshaped([1, tokens.count]), cache: cache)[0, -1]
        var produced = [Int32]()
        var worstStep = 0.0
        for step in 0 ..< continuation.count {
            // The step's logits are what the full pass reads at the same position.
            let reference = fullLogits[tokens.count - 1 + step].asArray(Float.self).map(Double.init)
            worstStep = max(worstStep, 1 - cosine(last.asArray(Float.self).map(Double.init), reference))
            let next = Int32(last.argMax().item(Int.self))
            produced.append(next)
            last = net(MLXArray([next]).reshaped([1, 1]), cache: cache)[0, -1]
        }
        print("VALIDATION PARITY gemma3-tiny: cached continuation \(produced) vs \(Array(continuation)), worst step 1 - cosine \(worstStep)")
        XCTAssertEqual(produced, Array(continuation), "the cached greedy decode reproduces the reference's")
        XCTAssertLessThan(worstStep, 1e-6, "every cached step reads the logits a full pass reads")
    }

    // Gemma 3n at a tiny configuration that carries every mechanism the family adds: AltUp's four
    // residual copies, the LAuReL detour, the per-layer input embeddings, the Gaussian activation
    // sparsity on the first two layers, and a shared-key-value tail holding one layer of each
    // attention kind.
    func testGemma3nTinyMatchesTheReferenceLayerByLayerAndThroughTheCache() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA3N_TINY"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3N_TINY (run_reference.py gemma3n_tiny)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)
        let fullLogits = try XCTUnwrap(arrays["full_logits"])

        let configuration = NFKMLXGemma3nConfiguration.tiny
        let net = NFKMLXGemma3nNet(configuration)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::model.") else { return nil }
            return (String(key.dropFirst("w::model.".count)), value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let prompt = MLXArray(tokens).reshaped([1, tokens.count])
        let states = net.layerStates(prompt)
        eval(states)
        let firstBad = gemma3Isolation(states, arrays: arrays, name: "gemma3n-tiny")
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let logits = net(prompt)
        eval(logits)
        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma3n-tiny: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the decoder's arithmetic matches the reference")

        // The cached decode: prefill the prompt, then feed each greedy token back through the cache.
        // Key-value SHARING is what this measures beyond the full pass — a shared layer reads the
        // donor's keys including the cache's history, not just the step's own.
        let cache = NFKMLXGemma3nCache(layerCount: configuration.layerCount)
        var last = net(prompt, cache: cache)[0, -1]
        var produced = [Int32]()
        var worstStep = 0.0
        for step in 0 ..< continuation.count {
            let reference = fullLogits[tokens.count - 1 + step].asArray(Float.self).map(Double.init)
            worstStep = max(worstStep, 1 - cosine(last.asArray(Float.self).map(Double.init), reference))
            let next = Int32(last.argMax().item(Int.self))
            produced.append(next)
            last = net(MLXArray([next]).reshaped([1, 1]), cache: cache)[0, -1]
        }
        print("VALIDATION PARITY gemma3n-tiny: cached continuation \(produced) vs \(Array(continuation)), worst step 1 - cosine \(worstStep)")
        XCTAssertEqual(produced, Array(continuation), "the cached greedy decode reproduces the reference's")
        XCTAssertLessThan(worstStep, 1e-6, "every cached step reads the logits a full pass reads")
    }

    // The released E2B decoder, which is what the tiny configuration stands in for. The per-layer
    // isolation runs here too, because a defect that only appears at the released geometry — a
    // per-layer feed-forward width, the real shared-key-value tail — shows up as one layer's number.
    func testGemma3nMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let release = config["IK_VAL_GEMMA3N_E2B"], let record = config["IK_PARITY_GEMMA3N_E2B"] else {
            throw XCTSkip("set IK_VAL_GEMMA3N_E2B and IK_PARITY_GEMMA3N_E2B (run_reference.py gemma3n)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: record))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)

        let directory = URL(fileURLWithPath: release)
        let configuration = try NFKMLXGemma3nLanguage.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        let net = NFKMLXGemma3nNet(configuration)
        try NFKMLXGemma3nLanguage.loadWeights(into: net, fromDirectory: directory)

        let prompt = MLXArray(tokens).reshaped([1, tokens.count])
        let states = net.layerStates(prompt)
        eval(states)
        let firstBad = gemma3Isolation(states, arrays: arrays, name: "gemma3n-e2b")
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let logits = net(prompt)
        eval(logits)
        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let agreement = argmaxAgreement(mine, theirs, vocabulary: configuration.vocabularySize)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma3n-e2b: logit cosine \(similarity), argmax \(agreement)/\(tokens.count)")
        XCTAssertGreaterThan(similarity, 0.9999, "the released decoder matches the reference")
        XCTAssertEqual(agreement, tokens.count, "every position predicts the reference's token")

        // The greedy continuation through the cache, which is what the sharing layers' donor keys and
        // the rotary offsets are measured by.
        let cache = NFKMLXGemma3nCache(layerCount: configuration.layerCount)
        var last = net(prompt, cache: cache)[0, -1]
        var produced = [Int32]()
        for _ in 0 ..< continuation.count {
            let next = Int32(last.argMax().item(Int.self))
            produced.append(next)
            last = net(MLXArray([next]).reshaped([1, 1]), cache: cache)[0, -1]
        }
        print("VALIDATION PARITY gemma3n-e2b: continuation \(produced) vs \(Array(continuation))")
        XCTAssertEqual(produced, Array(continuation), "the cached greedy decode reproduces the reference's")
    }

    // The audio encoder at a tiny configuration. The released encoder reads no future context, so the
    // chunked attention's right reach and the relative-position shift over a span that is not purely
    // causal are measured here and nowhere else.
    func testGemma3nAudioTinyMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA3N_AUDIO"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3N_AUDIO (run_reference.py gemma3n_audio)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let net = NFKMLXGemma3nAudioNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            return (name, NFKMLXGemma3nAudio.converted(name, value))
        }
        try NFKMLXWeights.apply(weights, to: net)

        let mel = try XCTUnwrap(arrays["mel"]).expandedDimensions(axis: 0)
        // The reference marks PADDED frames; this port marks valid ones.
        let valid = (try XCTUnwrap(arrays["mel_mask"]).expandedDimensions(axis: 0) .== Int32(0))

        let subsampled = net.subsample(mel)
        eval(subsampled)
        let frontEnd = cosine(subsampled.reshaped([-1]).asArray(Float.self).map(Double.init),
                              try XCTUnwrap(arrays["subsampled"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma3n-audio-tiny: front end cosine \(frontEnd)")
        XCTAssertGreaterThan(frontEnd, 0.9999, "the cumulative group norm and the strided convolutions match")

        let (encoded, mask) = net(mel, valid: valid)
        eval(encoded)
        let similarity = cosine(encoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma3n-audio-tiny: encoded cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the Conformer matches the reference")

        let referenceMask = try XCTUnwrap(arrays["out_mask"]).asArray(Int32.self).map { $0 == 0 }
        let mine = try XCTUnwrap(mask)[0].asArray(Bool.self)
        XCTAssertEqual(mine, referenceMask, "the frame mask is reduced the way the reference reduces it")
    }

    // The audio encoder on the released weights. It is a pure function of its mel, so a deterministic
    // random mel measures it exactly and no audio file is needed.
    func testGemma3nAudioMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let release = config["IK_VAL_GEMMA3N_E2B"], let record = config["IK_PARITY_GEMMA3N_AUDIO_REAL"] else {
            throw XCTSkip("set IK_VAL_GEMMA3N_E2B and IK_PARITY_GEMMA3N_AUDIO_REAL (run_reference.py gemma3n_audio_real)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: record))
        let directory = URL(fileURLWithPath: release)
        let configuration = try NFKMLXGemma3nAudio.configuration(
            fromHuggingFace: directory.appendingPathComponent("config.json"))
        let net = NFKMLXGemma3nAudioNet(configuration)
        try NFKMLXGemma3nAudio.loadWeights(into: net, fromDirectory: directory)

        let mel = try XCTUnwrap(arrays["mel"]).expandedDimensions(axis: 0)
        let subsampled = net.subsample(mel)
        eval(subsampled)
        let frontEnd = cosine(subsampled.reshaped([-1]).asArray(Float.self).map(Double.init),
                              try XCTUnwrap(arrays["subsampled"]).reshaped([-1]).asArray(Float.self).map(Double.init))

        // The block's own seams, so a divergence lands on a branch rather than on "the block".
        let block = net.conformer[0]
        func seam(_ name: String, _ mine: MLXArray) -> Double {
            eval(mine)
            guard let reference = arrays[name] else { return .nan }
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }
        let afterStart = block.feedForwardStart(subsampled)
        let afterAttention = block.attention(afterStart, valid: nil)
        let afterConvolution = block.convolution(afterAttention)
        let afterEnd = block.feedForwardEnd(afterConvolution)
        print("VALIDATION isolation gemma3n-audio-real: ffw_start \(seam("ffw_start", afterStart)), "
              + "attention \(seam("attention", afterAttention)), lconv \(seam("lconv", afterConvolution)), "
              + "ffw_end \(seam("ffw_end", afterEnd))")

        let first = net.conformer[0](subsampled, valid: nil)
        eval(first)
        let firstBlock = cosine(first.reshaped([-1]).asArray(Float.self).map(Double.init),
                                try XCTUnwrap(arrays["first_block"]).reshaped([-1]).asArray(Float.self).map(Double.init))

        let (encoded, _) = net(mel, valid: nil)
        eval(encoded)
        let similarity = cosine(encoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                try XCTUnwrap(arrays["output"]).reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma3n-audio-real: front end \(frontEnd), first block \(firstBlock), encoded \(similarity)")
        XCTAssertGreaterThan(frontEnd, 0.9999, "the released front end matches")
        XCTAssertGreaterThan(firstBlock, 0.9999, "the released Conformer block matches")
        XCTAssertGreaterThan(similarity, 0.9999, "the released audio encoder matches the reference")
    }

    // The vision tower on the released weights, stage by stage. MobileNetV5 is a convolutional
    // encoder rather than the SigLIP transformer every other vision model here carries, and its
    // asymmetric SAME padding is the kind of defect a shape check cannot see, so the isolation runs
    // over every stage rather than only over the fused grid.
    func testGemma3nVisionMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let release = config["IK_VAL_GEMMA3N_E2B"], let record = config["IK_PARITY_GEMMA3N_VISION_REAL"] else {
            throw XCTSkip("set IK_VAL_GEMMA3N_E2B and IK_PARITY_GEMMA3N_VISION_REAL (run_reference.py gemma3n_vision_real)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: record))
        let net = NFKMLXGemma3nVisionNet()
        try NFKMLXGemma3nVision.loadWeights(into: net, fromDirectory: URL(fileURLWithPath: release))

        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)
        func seam(_ name: String, _ mine: MLXArray) throws -> Double {
            eval(mine)
            let reference = try XCTUnwrap(arrays[name])
            XCTAssertEqual(Array(mine.shape.dropFirst()), reference.shape, "\(name) shape")
            return cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        var hidden = net.stem(pixels)
        var report = ["  stem               cosine \(try seam("stem", hidden))"]
        var captured = [MLXArray]()
        for (index, stage) in net.blocks.enumerated() {
            for block in stage { hidden = block(hidden) }
            report.append("  stage \(index)            cosine \(try seam("stage\(index)", hidden))")
            if index >= net.blocks.count - 2 { captured.append(hidden) }
        }
        let fused = net.fusion(captured)
        let fusedSimilarity = try seam("fused", fused)
        report.append("  fused              cosine \(fusedSimilarity)")
        print("VALIDATION isolation gemma3n-vision:\n" + report.joined(separator: "\n"))

        let whole = net(pixels)
        let wholeSimilarity = try seam("whole", whole)
        print("VALIDATION PARITY gemma3n-vision: fused \(fusedSimilarity), whole \(wholeSimilarity)")
        XCTAssertGreaterThan(fusedSimilarity, 0.9999, "the fusion adapter matches the reference")
        XCTAssertGreaterThan(wholeSimilarity, 0.9999, "the whole tower matches the reference")
    }

    // The WHOLE tri-modal model on the released weights: the vision tower, the embedder, the
    // two-stage splice, and the decoder over the fused sequence. The prompt comes from the record so
    // the token layout is the release processor's, and the pixels come from the record so the resize
    // — CoreGraphics here, PIL there — stays out of the comparison.
    func testGemma3nConditionalGenerationMatchesTheReferenceOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let release = config["IK_VAL_GEMMA3N_E2B"],
              let record = config["IK_PARITY_GEMMA3N_CONDITIONAL_REAL"] else {
            throw XCTSkip("set IK_VAL_GEMMA3N_E2B and IK_PARITY_GEMMA3N_CONDITIONAL_REAL (run_reference.py gemma3n_conditional_real)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: record))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let pixels = try XCTUnwrap(arrays["pixels"]).expandedDimensions(axis: 0)

        let directory = URL(fileURLWithPath: release)
        let gemma = try NFKMLXGemma3n.load(directoryURL: directory)

        // The prompt this port builds must be the ids the release's own processor produced.
        let built = gemma.promptTokens("Describe this image.", withImage: true)
        XCTAssertEqual(built.map(Int32.init), Array(tokens), "the prompt reproduces the processor's ids")

        let ids = MLXArray(tokens).reshaped([1, tokens.count])
        let logits = try gemma.model(ids, image: pixels)
        eval(logits)

        let referenceArgmax = try XCTUnwrap(arrays["argmax"]).asArray(Int32.self)
        let mineArgmax = logits[0].argMax(axis: -1).asArray(Int32.self)
        let agreement = zip(mineArgmax, referenceArgmax).filter { $0 == $1 }.count
        let lastReference = try XCTUnwrap(arrays["last_logits"])
        let lastMine = logits[0, (tokens.count - 16)...]
        let similarity = cosine(lastMine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                lastReference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma3n-conditional: argmax \(agreement)/\(tokens.count), last-16 logit cosine \(similarity)")
        XCTAssertEqual(agreement, tokens.count, "every fused position predicts the reference's token")
        XCTAssertGreaterThan(similarity, 0.9999, "the fused logits match the reference")

        // The greedy continuation through the cache, from the same picture — which is what the
        // sharing layers' donor keys and the spliced soft tokens are measured by past the first step.
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)
        let cache = NFKMLXGemma3nCache(layerCount: gemma.model.decoder.configuration.layerCount)
        var last = try gemma.model(ids, image: pixels, cache: cache)[0, -1]
        var produced = [Int32]()
        for _ in 0 ..< continuation.count {
            let next = Int32(last.argMax().item(Int.self))
            produced.append(next)
            last = try gemma.model(MLXArray([next]).reshaped([1, 1]), cache: cache)[0, -1]
        }
        print("VALIDATION PARITY gemma3n-conditional: continuation \(gemma.decode(produced.map(Int.init)))")
        XCTAssertEqual(produced, Array(continuation), "the cached greedy decode reproduces the reference's")
    }

    // Gemma 3n's audio front end, which pairs HTK's mel scale with Slaney's normalization and cuts
    // its frames one sample longer than the window so the HTK pre-emphasis has a predecessor.
    func testGemma3nMelMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA3N_MEL"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3N_MEL (run_reference.py gemma3n_mel)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"])
        let reference = try XCTUnwrap(arrays["output"])

        let mine = NFKMLXGemma3nAudioFeatures()(waveform)
        eval(mine)
        XCTAssertEqual(Array(mine.shape.dropFirst()), reference.shape, "the frame count and band count match")
        let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma3n-mel: log-mel cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the audio front end matches the reference")
    }

    // MatFormer: E2B is NESTED inside E4B, so slicing the larger release at the smaller one's geometry
    // must reproduce the released E2B exactly. There is no reference implementation of this anywhere —
    // transformers does not implement MatFormer — so the released E2B is the byte oracle, which is the
    // standing the offline converters have for the native checkpoint reader. Both sides are read at
    // the checkpoint's own precision, so the comparison is byte equality rather than a cosine.
    func testGemma3nMatFormerExtractsTheReleasedE2B() throws {
        try requireMLXRuntime()
        guard let small = config["IK_VAL_GEMMA3N_E2B"], let large = config["IK_VAL_GEMMA3N_E4B"] else {
            throw XCTSkip("set IK_VAL_GEMMA3N_E2B and IK_VAL_GEMMA3N_E4B")
        }
        let largeURL = URL(fileURLWithPath: large)
        let base = try NFKMLXGemma3nLanguage.configuration(
            fromHuggingFace: largeURL.appendingPathComponent("config.json"))
        let slice = NFKMLXGemma3nSlice.e2bFromE4B

        // The derived configuration must equal the one the released E2B states.
        let derived = try NFKMLXGemma3n.configuration(slicing: base, by: slice)
        let released = try NFKMLXGemma3nLanguage.configuration(
            fromHuggingFace: URL(fileURLWithPath: small).appendingPathComponent("config.json"))
        XCTAssertEqual(derived.layerCount, released.layerCount)
        XCTAssertEqual(derived.intermediateSizes, released.intermediateSizes)
        XCTAssertEqual(derived.sharedKeyValueLayers, released.sharedKeyValueLayers,
                       "the shared-key-value count is recomputed from the kept layers")
        XCTAssertEqual(derived.layerTypes.map(\.rawValue), released.layerTypes.map(\.rawValue))
        XCTAssertEqual(derived.activationSparsity, released.activationSparsity)

        let sliced = try NFKMLXGemma3n.slicedDecoderWeights(inDirectory: largeURL, slice: slice,
                                                            base: base, precision: .checkpoint)
        let reference = try NFKMLXReleaseWeights.arrays(
            inDirectory: URL(fileURLWithPath: small), precision: .checkpoint,
            remap: { NFKMLXGemma3nLanguage.decoderName(of: $0, configuration: released) })

        let mine = Dictionary(uniqueKeysWithValues: sliced)
        let theirs = Dictionary(uniqueKeysWithValues: reference)
        XCTAssertEqual(Set(mine.keys), Set(theirs.keys), "the slice produces the released tensor set")

        var mismatched = [String]()
        var shapeWrong = [String]()
        // Each released tensor is read as it is compared, and on the CPU: a GPU comparison would wait on
        // the read inside its command buffer, and the per-layer table alone is 4 GB.
        Device.withDefaultDevice(.cpu) {
            for key in theirs.keys.sorted() {
                guard let a = mine[key], let b = theirs[key] else { continue }
                if a.shape != b.shape { shapeWrong.append("\(key) \(a.shape) vs \(b.shape)"); continue }
                if !(a .== b).all().item(Bool.self) { mismatched.append(key) }
            }
        }
        print("VALIDATION PARITY gemma3n-matformer: \(theirs.count) tensors compared, "
              + "\(shapeWrong.count) wrong shape, \(mismatched.count) not byte-identical")
        XCTAssertEqual(shapeWrong, [], "every sliced tensor has the released shape")
        XCTAssertEqual(mismatched, [], "every sliced tensor is byte-identical to the released E2B")
    }

    // A slice that drops a layer computing its own keys and values is refused: some later layer shares
    // that layer's keys, and dropping it would silently re-point the sharing at a different donor.
    func testGemma3nMatFormerRefusesASliceThatWouldMoveAKeyValueDonor() throws {
        let base = NFKMLXGemma3nConfiguration.tiny                       // 6 layers, the last 2 shared
        let safe = NFKMLXGemma3nSlice(keptLayers: [0, 1, 2, 3, 5], intermediateSize: 96)
        XCTAssertNoThrow(try NFKMLXGemma3n.configuration(slicing: base, by: safe),
                         "dropping from the shared region is allowed")

        let unsafe = NFKMLXGemma3nSlice(keptLayers: [0, 1, 3, 4, 5], intermediateSize: 96)
        XCTAssertThrowsError(try NFKMLXGemma3n.configuration(slicing: base, by: unsafe))

        let tooWide = NFKMLXGemma3nSlice(keptLayers: Array(0 ..< 6), intermediateSize: 200)
        XCTAssertThrowsError(try NFKMLXGemma3n.configuration(slicing: base, by: tooWide),
                             "a slice cannot widen the feed-forward")
    }

    // The bidirectional read of the same decoder (EmbeddingGemma's backbone) at a tiny configuration
    // whose window the sequence exceeds — the case that measures the reference's `span / 2 + 1`
    // bound, which no EmbeddingGemma input had reached.
    func testGemma3BidirectionalTinyMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA3_BIDIRECTIONAL_TINY"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3_BIDIRECTIONAL_TINY (run_reference.py gemma3_bidirectional_tiny)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let reference = try XCTUnwrap(arrays["output"])

        // The release states the span (6); the geometry turns it into the bound (4).
        let configuration = NFKMLXGemma3EncoderConfiguration(
            hiddenSize: 64, layerCount: 3, headCount: 4, keyValueHeadCount: 2, headDimensions: 16,
            intermediateSize: 96, vocabularySize: 131, slidingWindow: 6, slidingWindowPattern: 3,
            queryPreAttnScalar: 16)
        XCTAssertEqual(configuration.geometry.slidingWindow, 4)
        let net = NFKMLXGemma3EncoderNet(configuration)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            return (String(key.dropFirst("w::".count)), value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let states = net.layerStates(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(states)
        let firstBad = gemma3Isolation(states, arrays: arrays, name: "gemma3-bidirectional-tiny")
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")
        let similarity = cosine(states.last!.reshaped([-1]).asArray(Float.self).map(Double.init),
                                reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma3-bidirectional-tiny: last hidden cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the bidirectional window matches the reference's bound")
    }

    /// A released Gemma 3 decoder against its record: every hidden state, the logits, the argmax at
    /// every position, and the greedy continuation through the cache.
    private func gemma3Parity(name: String, recordKey: String, directoryKey: String,
                              precision: NFKMLXWeightPrecision = .float32,
                              logitThreshold: Double = 0.999) throws {
        try requireMLXRuntime()
        guard let path = config[recordKey], let directory = config[directoryKey] else {
            throw XCTSkip("set \(recordKey) and \(directoryKey)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)

        let release = URL(fileURLWithPath: directory)
        let geometry = try NFKMLXGemma3Language.configuration(fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXGemma3Language.makeNet(geometry)
        try NFKMLXGemma3Language.loadWeights(into: net, fromDirectory: release, precision: precision)

        let states = net.layerStates(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(states)
        let firstBad = gemma3Isolation(states, arrays: arrays, name: name)
        if precision == .float32 {
            XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")
        }

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        XCTAssertEqual(logits.shape, [1, referenceLogits.shape[0], referenceLogits.shape[1]])
        let mine = logits[0].reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        let agreements = argmaxAgreement(mine, theirs, vocabulary: referenceLogits.shape[1])
        print("VALIDATION PARITY \(name): logit cosine \(similarity), argmax \(agreements)/\(referenceLogits.shape[0])")
        XCTAssertGreaterThan(similarity, logitThreshold, "the decoder matches the reference implementation")
        XCTAssertEqual(agreements, referenceLogits.shape[0], "every position predicts the same token")

        // The greedy continuation through the hybrid cache, which the reference decoded through its own.
        let cache = NFKMLXGemma3Cache(layerCount: geometry.layerCount, slidingWindow: geometry.slidingWindow)
        var last = net(MLXArray(tokens).reshaped([1, tokens.count]), cache: cache)[0, -1]
        var produced = [Int32]()
        for _ in 0 ..< continuation.count {
            let next = Int32(last.argMax().item(Int.self))
            produced.append(next)
            last = net(MLXArray([next]).reshaped([1, 1]), cache: cache)[0, -1]
        }
        let shared = zip(produced, continuation).prefix { $0 == $1 }.count
        print("VALIDATION PARITY \(name): continuation \(produced) vs \(Array(continuation)) (\(shared)/\(continuation.count) shared)")
        if precision == .float32 {
            XCTAssertEqual(produced, Array(continuation), "the cached greedy decode reproduces the reference's continuation")
        } else {
            XCTAssertGreaterThanOrEqual(shared, continuation.count / 2,
                                        "at half precision the continuation follows the reference until a near-tie")
        }
    }

    // The released Gemma 3 text decoders, each against transformers' own implementation on the same
    // prompt: every hidden state exact, the logits, the argmax at every position, and the greedy
    // continuation through the hybrid cache token for token.
    func testGemma3_270MMatchesTheReference() throws {
        try gemma3Parity(name: "gemma3-270m", recordKey: "IK_PARITY_GEMMA3_270M", directoryKey: "IK_VAL_GEMMA3_270M")
    }

    func testGemma3_1BMatchesTheReference() throws {
        try gemma3Parity(name: "gemma3-1b", recordKey: "IK_PARITY_GEMMA3_1B", directoryKey: "IK_VAL_GEMMA3_1B")
    }

    // The 4B is the multimodal release driven text-only: the decoder from the `model.language_model.`
    // subtree, with its 8× linear rotary scaling on the full layers and a 1024-position window.
    func testGemma3_4BMatchesTheReference() throws {
        try gemma3Parity(name: "gemma3-4b", recordKey: "IK_PARITY_GEMMA3_4B", directoryKey: "IK_VAL_GEMMA3_4B")
    }

    // Token-for-token agreement with the reference tokenizer on the probe strings (runs of spaces,
    // multi-byte text, newlines beside a marker, a chat turn with its markers, an image sequence),
    // and the chat template rendered and tokenized to the reference's ids.
    func testGemma3TokenizerAndChatTemplateMatchTheReference() throws {
        guard let path = config["IK_PARITY_GEMMA3_270M"], let directory = config["IK_VAL_GEMMA3_270M"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3_270M and IK_VAL_GEMMA3_270M")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let release = URL(fileURLWithPath: directory)
        let tokenizer = try XCTUnwrap(NFKMLXGemmaTokenizer(directoryURL: release))
        let probes = ["The capital of France is", "  two  spaces ", "naïve café ☕ 你好", "a\nb\n\nc",
                      "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n",
                      "user\n\n\n<start_of_image><image_soft_token><image_soft_token><end_of_image>\n\nDescribe this."]
        for (index, probe) in probes.enumerated() {
            let reference = try XCTUnwrap(arrays["probe.\(index)"]).asArray(Int32.self).map(Int.init)
            XCTAssertEqual(tokenizer.encode(probe), reference, "probe \(index) tokenizes to the reference's ids")
        }
        XCTAssertEqual([2] + tokenizer.encode("The capital of France is"),
                       try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init))

        // The chat template, through the same renderer and tokenizer the backend uses.
        let model = NFKMLXGemma3Model(decoder: NFKMLXGemma3Net(.tiny), vision: nil, projector: nil,
                                      tokenizer: tokenizer, tokens: NFKMLXGemma3Tokens(),
                                      chatTemplate: NFKMLXGemma3.chatTemplate(inDirectory: release))
        XCTAssertNotNil(model.chatTemplate, "the release ships its template")
        let chat = model.chatTokens(messages: [["role": "user", "content": "Describe the sky in one sentence."]])
        XCTAssertEqual(chat, try XCTUnwrap(arrays["chat_tokens"]).asArray(Int32.self).map(Int.init),
                       "the rendered chat tokenizes to the reference's ids")
    }

    // The Gemma text backend end to end on the released 270M: the tokenizer, the template, the cache,
    // and the sampler, producing coherent text for a raw prompt and for a chat.
    func testGemma3BackendGeneratesText() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_GEMMA3_270M"] else { throw XCTSkip("set IK_VAL_GEMMA3_270M") }
        // The Gemma dispatcher routes a gemma3 release to the Gemma 3 backend.
        let backend = try NFKMLXGemmaLanguage.backend(directoryURL: URL(fileURLWithPath: directory))
        XCTAssertTrue(backend is NFKMLXGemma3Backend)
        XCTAssertTrue(backend.isReady)
        let raw = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "The capital of France is"],
            parameters: [NFKParameterMaxTokens: 8, NFKParameterTemperature: 0]))
        let text = try XCTUnwrap(raw.output(forKey: NFKOutputText) as? String)
        print("VALIDATION gemma3 backend generated: \(text.debugDescription)")
        XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

        let chat = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputMessages: [["role": "user", "content": "Name one colour of the rainbow."]]],
            parameters: [NFKParameterMaxTokens: 12, NFKParameterTemperature: 0]))
        let reply = try XCTUnwrap(chat.output(forKey: NFKOutputText) as? String)
        print("VALIDATION gemma3 backend chat reply: \(reply.debugDescription)")
        XCTAssertFalse(reply.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

        // A submitted job streams partial results and finishes with the same text.
        let job = (backend as! NFKMLXGemma3Backend).submitInferenceJob(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "The capital of France is"],
            parameters: [NFKParameterMaxTokens: 8, NFKParameterTemperature: 0]))
        let done = expectation(description: "generation finishes")
        var partials = 0
        job.progressHandler = { (_: NFKInferenceJob) in partials += 1 }
        job.completionHandler = { (_: NFKInferenceJob) in done.fulfill() }
        wait(for: [done], timeout: 120)
        XCTAssertEqual(job.result?.output(forKey: NFKOutputText) as? String, text)
        XCTAssertGreaterThan(partials, 1, "the job reported partial results")
    }

    // The Gemma 3 vision path on the RELEASED 4B weights: the SigLIP tower and the projector, fed the
    // reference's own pixel values so the network is measured rather than the resize — the patch
    // embeddings, encoder layer 0, the tower's last hidden state, and the 256 projected soft tokens.
    func testGemma3VisionPathOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA3_VISION_REAL"], let directory = config["IK_VAL_GEMMA3_4B"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3_VISION_REAL and IK_VAL_GEMMA3_4B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])                 // [3, 896, 896]
        let (vision, projector) = try NFKMLXGemma3.visionParts(directoryURL: URL(fileURLWithPath: directory))

        let pixels = pixelValues.expandedDimensions(axis: 0).transposed(0, 2, 3, 1)
        let embeddings = vision.embeddings(pixels)
        let layer0 = vision.encoder.layers[0](embeddings)
        let hidden = vision(pixels)
        let projected = projector(hidden)
        eval(embeddings, layer0, hidden, projected)

        func report(_ label: String, _ mine: MLXArray, _ key: String) -> Double {
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    arrays[key]!.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY gemma3-vision-real: \(label) cosine \(similarity)")
            return similarity
        }
        XCTAssertGreaterThan(report("patch embeddings", embeddings[0], "vision_embeddings"), 0.9999)
        XCTAssertGreaterThan(report("layer 0", layer0[0], "vision_layer0"), 0.9999)
        XCTAssertGreaterThan(report("vision hidden", hidden[0], "vision_hidden"), 0.9999)
        XCTAssertEqual(projected.shape, [1, 256, 2560])
        XCTAssertGreaterThan(report("projected soft tokens", projected[0], "output"), 0.9999)
    }

    // The FULL Gemma3ForConditionalGeneration on the released 4B: the processor's prompt (reproduced
    // by the chat template and the image expansion), the reference's pixel values through the tower
    // and projector, the splice, and the decoder with the bidirectional attention among the image
    // tokens — the argmax at every position, the logits at the last positions, every hidden state, and
    // the greedy continuation through the cache.
    func testGemma3ConditionalGenerationOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA3_CONDITIONAL_REAL"], let directory = config["IK_VAL_GEMMA3_4B"] else {
            throw XCTSkip("set IK_PARITY_GEMMA3_CONDITIONAL_REAL and IK_VAL_GEMMA3_4B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let tokenTypes = try XCTUnwrap(arrays["token_types"]).asArray(Int32.self)
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])
        let referenceArgmax = try XCTUnwrap(arrays["argmax"]).asArray(Int32.self).map(Int.init)
        let referenceTail = try XCTUnwrap(arrays["output"])                      // the last 16 positions
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self).map(Int.init)

        let model = try NFKMLXGemma3.model(directoryURL: URL(fileURLWithPath: directory))
        XCTAssertTrue(model.acceptsImages)

        // The prompt the processor built, reproduced from the chat template and the image expansion.
        let prompt = model.chatTokens(messages: [["role": "user", "content": "Describe this image in one sentence."]],
                                      withImage: true)
        XCTAssertEqual(prompt, tokens, "the chat template and the image expansion reproduce the processor's ids")
        let blocks = try XCTUnwrap(model.blockIds(for: tokens))
        XCTAssertEqual(blocks.map { $0 >= 0 ? Int32(1) : 0 }, tokenTypes, "the image block is where the processor marks it")

        let vision = try XCTUnwrap(model.vision), projector = try XCTUnwrap(model.projector)
        let soft = projector(vision(pixelValues.expandedDimensions(axis: 0).transposed(0, 2, 3, 1)))
        let hidden = model.decoder.hiddenStates(fromEmbeddings: model.fusedEmbeddings(tokens: tokens, softTokens: soft),
                                                blockIds: blocks)
        let logits = model.decoder.logits(fromHidden: hidden)
        eval(logits)

        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let vocabulary = logits.shape[2]
        var agreements = 0
        for position in 0 ..< tokens.count {
            let base = position * vocabulary
            let best = (0 ..< vocabulary).max { mine[base + $0] < mine[base + $1] }
            if best == referenceArgmax[position] { agreements += 1 }
        }
        let tail = logits[0, (tokens.count - referenceTail.shape[0])...].reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(tail, referenceTail.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma3-conditional-real: last-\(referenceTail.shape[0]) logit cosine \(similarity), argmax \(agreements)/\(tokens.count)")
        XCTAssertGreaterThan(similarity, 0.999, "the full conditional model matches the reference")
        XCTAssertEqual(agreements, tokens.count, "every position predicts the same token")

        // The isolation harness over the fused sequence, so a divergence lands on a layer.
        var states = [MLXArray]()
        if arrays["hidden.0"] != nil {
            // Recompute through the traced forward: the same fused embeddings, layer by layer.
            let embeddings = model.fusedEmbeddings(tokens: tokens, softTokens: soft)
            var trace = embeddings
            states.append(trace)
            let masks = NFKMLXGemma3Masks.make(length: tokens.count, offset: 0,
                                               window: model.decoder.configuration.slidingWindow,
                                               blockIds: blocks, bidirectional: false)
            for (index, layer) in model.decoder.layers.enumerated() {
                let kind = model.decoder.configuration.layerTypes[index]
                trace = layer(trace, mask: kind == .full ? masks.full : masks.sliding, cache: nil, layer: index)
                states.append(trace)
            }
            states[states.count - 1] = model.decoder.norm(trace)
            eval(states)
            let firstBad = gemma3Isolation(states, arrays: arrays, name: "gemma3-conditional-real")
            XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")
        }

        // The greedy continuation through the cache, from the same soft tokens.
        var options = NFKMLXGenerationOptions()
        options.maxTokens = continuation.count
        options.stopTokens = [-1]                                                // run the full length
        let cache = NFKMLXGemma3Cache(layerCount: model.decoder.configuration.layerCount,
                                      slidingWindow: model.decoder.configuration.slidingWindow)
        var last = model.decoder.hiddenStates(fromEmbeddings: model.fusedEmbeddings(tokens: tokens, softTokens: soft),
                                              cache: cache, blockIds: blocks)
        var produced = [Int]()
        for _ in 0 ..< continuation.count {
            let next = model.decoder.logits(fromHidden: last[0..., (last.dim(1) - 1)...]).reshaped([-1]).argMax().item(Int.self)
            produced.append(next)
            last = model.decoder.hiddenStates(fromEmbeddings: model.decoder.embed(MLXArray([Int32(next)]).reshaped([1, 1])),
                                              cache: cache)
        }
        print("VALIDATION PARITY gemma3-conditional-real: continuation \(model.decode(produced).debugDescription) vs \(model.decode(continuation).debugDescription)")
        XCTAssertEqual(produced, continuation, "the cached greedy decode reproduces the reference's answer")
    }

    // The whole consumer path on a real photograph: the CoreGraphics image processor, the chat
    // template with the image expansion, and greedy generation through the cache produce a coherent
    // description. The resize is not the reference's PIL bilinear, so this checks the answer is real
    // language about the picture rather than a token-identical match.
    func testGemma3AnswersAboutARealImage() throws {
        try requireMLXRuntime()
        guard let directory = config["IK_VAL_GEMMA3_4B"], let imagePath = config["IK_VAL_IMAGE"] else {
            throw XCTSkip("set IK_VAL_GEMMA3_4B and IK_VAL_IMAGE")
        }
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: imagePath) as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw XCTSkip("could not read the validation image")
        }
        // One load at the released bfloat16 serves both paths: two float32 copies of the 4B do not fit the
        // working set of a 32 GB machine.
        let gemma = try NFKMLXGemma3.load(directoryURL: URL(fileURLWithPath: directory), precision: .checkpoint)
        let answer = try gemma.answer(image: image, question: "Describe this image in one sentence.")
        print("VALIDATION gemma3 answer: \(answer)")
        XCTAssertGreaterThan(answer.split(separator: " ").count, 3, "the answer is a multi-word description")

        // The same picture through the backend's `NFKInputImage` path.
        let backend = NFKMLXGemma3Backend(model: gemma.model, identifier: NFKMLXGemma3.modelName)
        let result = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputImage: image, NFKInputMessages: [["role": "user", "content": "What is the main subject?"]]],
            parameters: [NFKParameterMaxTokens: 24, NFKParameterTemperature: 0]))
        let reply = try XCTUnwrap(result.output(forKey: NFKOutputText) as? String)
        print("VALIDATION gemma3 backend image reply: \(reply)")
        XCTAssertFalse(reply.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    // MARK: Gemma 4 unified text decoder (the 12B)

    // The unified decoder — a different architecture from the E-series: no per-layer input embeddings
    // and no mixture, but the same attention (learned query/key norms, a scale-free value norm, scale
    // 1, per-layer head widths, the proportional rotary on the full layers). Measured at a tiny
    // configuration over a sliding/sliding/full layer mix, since the 12B does not fit. The oracle saves
    // its weights in the release naming, which the net's keys match once `model.` is stripped.
    func testGemma4UnifiedTinyMatchesTheReferenceLayerByLayer() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_UNIFIED"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_UNIFIED (run_reference.py gemma4_unified)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        let net = NFKMLXGemmaLanguage.makeUnifiedNet(.unifiedTiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::model.") else { return nil }
            return (String(key.dropFirst("w::model.".count)), value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let ours = net.hiddenStates(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(ours)

        var firstBad: Int?
        var report = [String]()
        for index in 0 ..< ours.count {
            guard let reference = arrays["hidden.\(index)"] else { break }
            let mine = ours[index].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard mine.count == theirs.count else {
                report.append("\(index): shape \(ours[index].shape) vs \(reference.shape)")
                firstBad = firstBad ?? index
                break
            }
            let similarity = cosine(mine, theirs)
            let label = index == 0 ? "embedding" : "after layer \(index - 1)"
            report.append(String(format: "  %-18s cosine %.10f", (label as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation gemma4-unified-tiny:\n" + report.joined(separator: "\n"))
        XCTAssertNil(firstBad, "first divergence at \(firstBad.map { $0 == 0 ? "the embedding" : "layer \($0 - 1)" } ?? "-")")

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma4-unified-tiny: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the unified decoder's arithmetic matches the reference")
    }

    // MARK: Gemma 4 vision encoder

    // The vision tower's patch embedder and bidirectional transformer, against transformers' own
    // Gemma4VisionModel (its encoder output, before the pooler). The reference feeds flattened patches
    // and their (x, y) grid, so the learned 2-D position embedding and the sandwich blocks are what
    // this measures. The projections load under `.linear` (Gemma4ClippableLinear), and the reference's
    // `encoder.layers.N` names map onto the net's flattened layer array.
    func testGemma4VisionEncoderMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_VISION"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_VISION (run_reference.py gemma4_vision)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])
        let positionIds = try XCTUnwrap(arrays["position_ids"])
        let reference = try XCTUnwrap(arrays["output"])

        let net = NFKMLXGemmaLanguage.makeVisionNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3)).replacingOccurrences(of: "encoder.layers.",
                                                                      with: "encoder_layers.")
            return (name, value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let patches = pixelValues.shape[0]
        let encoded = net(pixelValues.reshaped([1, patches, pixelValues.shape[1]]),
                          positionIds: positionIds.reshaped([1, patches, 2]).asType(.int32))
        eval(encoded)
        let mine = encoded.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma4-vision-tiny: encoder cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the vision encoder matches the reference")

        // The full tower, through the position-based pooler and the sqrt(hidden) scaling, against the
        // reference's own soft tokens.
        if let pooledReference = arrays["pooled"] {
            let soft = net.softTokens(pixelValues.reshaped([1, patches, pixelValues.shape[1]]),
                                      positionIds: positionIds.reshaped([1, patches, 2]).asType(.int32))
            eval(soft)
            let ours = soft.reshaped([-1]).asArray(Float.self).map(Double.init)
            let refPooled = pooledReference.reshaped([-1]).asArray(Float.self).map(Double.init)
            let pooledSimilarity = cosine(ours, refPooled)
            print("VALIDATION PARITY gemma4-vision-tiny: pooled cosine \(pooledSimilarity)")
            XCTAssertGreaterThan(pooledSimilarity, 0.9999, "the vision pooler matches the reference")
        }
    }

    // The two fixes the released vision weights forced — the 2-D rope and the finite clamp bounds —
    // are each MEASURED to be load-bearing here, not merely asserted. Both were invisible at the tiny
    // random-weight configuration; on the real tower, removing either collapses the encoder cosine.
    func testGemma4VisionRopeAndClampsAreLoadBearingOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_VISION_REAL"], let directory = config["IK_VAL_GEMMA4"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_VISION_REAL and IK_VAL_GEMMA4")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])
        let positionIds = try XCTUnwrap(arrays["position_ids"])
        let reference = try XCTUnwrap(arrays["encoded"])
        let release = URL(fileURLWithPath: directory)
        let patches = pixelValues.shape[0]
        let pixelInput = pixelValues.reshaped([1, patches, pixelValues.shape[1]])
        let positionInput = positionIds.reshaped([1, patches, 2]).asType(.int32)

        func configuration(useClippedLinears: Bool) -> NFKMLXGemma4VisionConfiguration {
            NFKMLXGemma4VisionConfiguration(hiddenSize: 768, layerCount: 16, headCount: 12,
                                            keyValueHeadCount: 12, headDimensions: 64, intermediateSize: 3072,
                                            patchSize: 16, positionEmbeddingSize: 10240, poolingKernelSize: 3,
                                            useClippedLinears: useClippedLinears)
        }
        func load(_ vision: NFKMLXGemma4VisionNet, clamps: Bool) throws {
            try NFKMLXWeights.apply(NFKMLXReleaseWeights.materializedArrays(inDirectory: release, remap: { key in
                guard key.hasPrefix("model.vision_tower.") else { return nil }
                let name = String(key.dropFirst("model.vision_tower.".count))
                    .replacingOccurrences(of: "encoder.layers.", with: "encoder_layers.")
                let isClamp = name.hasSuffix("input_min") || name.hasSuffix("input_max")
                    || name.hasSuffix("output_min") || name.hasSuffix("output_max")
                return (!clamps && isClamp) ? nil : name
            }), to: vision)
        }
        func encoderCosine(_ hidden: MLXArray) -> Double {
            eval(hidden)
            return cosine(hidden.reshaped([-1]).asArray(Float.self).map(Double.init),
                          reference.reshaped([-1]).asArray(Float.self).map(Double.init))
        }

        // Fix 1 removed: run the encoder layers with an identity rope (cos = 1, sin = 0), clamps kept.
        let withoutRope = NFKMLXGemmaLanguage.makeVisionNet(configuration(useClippedLinears: true))
        try load(withoutRope, clamps: true)
        var hidden = withoutRope.patchEmbedder(pixelInput, positionIds: positionInput)
        let identityCosine = MLXArray.ones([1, patches, 64]), identitySine = MLXArray.zeros([1, patches, 64])
        for layer in withoutRope.layers { hidden = layer(hidden, cosine: identityCosine, sine: identitySine) }
        let noRope = encoderCosine(hidden)

        // Fix 2 removed: the release's finite clamps replaced by no clamp at all, rope kept.
        let withoutClamps = NFKMLXGemmaLanguage.makeVisionNet(configuration(useClippedLinears: false))
        try load(withoutClamps, clamps: false)
        let noClamps = encoderCosine(withoutClamps(pixelInput, positionIds: positionInput))

        print("VALIDATION load-bearing gemma4-vision-real: without rope \(noRope), without clamps \(noClamps)")
        // With both, the encoder is 0.9999999999898 (the parity test); dropping either is far from that.
        XCTAssertLessThan(noRope, 0.9, "the 2-D rope is load-bearing on the released weights")
        XCTAssertLessThan(noClamps, 0.99, "the finite clamp bounds are load-bearing on the released weights")
    }

    // MARK: Gemma 4 vision path on the released weights

    // The vision tower, pooler, and multimodal embedder on the RELEASED E2B weights (the release is the
    // full tri-modal Gemma4ForConditionalGeneration, so the vision tower and embedder ship alongside the
    // decoder). Random pixel values over a real grid are fed to both sides, so the tower and the
    // projection into the decoder's space are compared on real weights.
    func testGemma4VisionPathOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_VISION_REAL"], let directory = config["IK_VAL_GEMMA4"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_VISION_REAL and IK_VAL_GEMMA4")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])
        let positionIds = try XCTUnwrap(arrays["position_ids"])
        let pooledReference = try XCTUnwrap(arrays["pooled"])
        let projectedReference = try XCTUnwrap(arrays["output"])
        let release = URL(fileURLWithPath: directory)

        let vision = NFKMLXGemmaLanguage.makeVisionNet(
            NFKMLXGemma4VisionConfiguration(hiddenSize: 768, layerCount: 16, headCount: 12,
                                            keyValueHeadCount: 12, headDimensions: 64, intermediateSize: 3072,
                                            patchSize: 16, positionEmbeddingSize: 10240, poolingKernelSize: 3,
                                            useClippedLinears: true))
        let embedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: 768, textHidden: 1536)

        let visionWeights = try NFKMLXReleaseWeights.materializedArrays(inDirectory: release, remap: { key in
            guard key.hasPrefix("model.vision_tower.") else { return nil }
            return String(key.dropFirst("model.vision_tower.".count))
                .replacingOccurrences(of: "encoder.layers.", with: "encoder_layers.")
        })
        try NFKMLXWeights.apply(visionWeights, to: vision)
        let embedWeights = try NFKMLXReleaseWeights.materializedArrays(inDirectory: release, remap: { key in
            key.hasPrefix("model.embed_vision.") ? String(key.dropFirst("model.embed_vision.".count)) : nil
        })
        try NFKMLXWeights.apply(embedWeights, to: embedder)

        let patches = pixelValues.shape[0]
        let pixelInput = pixelValues.reshaped([1, patches, pixelValues.shape[1]])
        let positionInput = positionIds.reshaped([1, patches, 2]).asType(.int32)
        if let encodedReference = arrays["encoded"] {
            let encoded = vision(pixelInput, positionIds: positionInput)
            eval(encoded)
            let encoderSimilarity = cosine(encoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                           encodedReference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY gemma4-vision-real: encoder \(encoderSimilarity)")
            XCTAssertGreaterThan(encoderSimilarity, 0.9999, "the released vision encoder matches the reference")
        }
        let soft = vision.softTokens(pixelInput, positionIds: positionInput)
        let projected = embedder(soft)
        eval(soft, projected)

        let pooledSimilarity = cosine(soft.reshaped([-1]).asArray(Float.self).map(Double.init),
                                      pooledReference.reshaped([-1]).asArray(Float.self).map(Double.init))
        let projectedSimilarity = cosine(projected.reshaped([-1]).asArray(Float.self).map(Double.init),
                                         projectedReference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma4-vision-real: pooled \(pooledSimilarity), projected \(projectedSimilarity)")
        XCTAssertGreaterThan(pooledSimilarity, 0.9999, "the released vision tower matches the reference")
        XCTAssertGreaterThan(projectedSimilarity, 0.9999, "the released vision embedder matches the reference")
    }

    // The vision tower and embedder on the RELEASED E2B weights over an input padded to its budget, as the
    // processor pads every image that does not fill it: the padding takes no part in the encoder's attention
    // and adds nothing to the pooled cell it is clamped into, as in the reference.
    func testGemma4VisionPathOverAPaddedInputOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_VISION_PADDED_REAL"], let directory = config["IK_VAL_GEMMA4"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_VISION_PADDED_REAL and IK_VAL_GEMMA4")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])
        let positionIds = try XCTUnwrap(arrays["position_ids"]).asType(.int32)
        let encodedReference = try XCTUnwrap(arrays["encoded_real"])
        let pooledReference = try XCTUnwrap(arrays["pooled"])
        let projectedReference = try XCTUnwrap(arrays["output"])
        let release = URL(fileURLWithPath: directory)

        let vision = NFKMLXGemmaLanguage.makeVisionNet(
            NFKMLXGemmaLanguage.visionConfiguration(try XCTUnwrap(
                (try JSONSerialization.jsonObject(with: Data(contentsOf: release.appendingPathComponent("config.json")))
                    as? [String: Any])?["vision_config"] as? [String: Any])))
        let embedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: 768, textHidden: 1536)
        try NFKMLXWeights.apply(NFKMLXReleaseWeights.materializedArrays(inDirectory: release, remap: { key in
            guard key.hasPrefix("model.vision_tower.") else { return nil }
            return String(key.dropFirst("model.vision_tower.".count))
                .replacingOccurrences(of: "encoder.layers.", with: "encoder_layers.")
        }), to: vision)
        try NFKMLXWeights.apply(NFKMLXReleaseWeights.materializedArrays(inDirectory: release, remap: { key in
            key.hasPrefix("model.embed_vision.") ? String(key.dropFirst("model.embed_vision.".count)) : nil
        }), to: embedder)

        let patches = pixelValues.shape[0]
        let real = encodedReference.dim(0)
        let pixelInput = pixelValues.reshaped([1, patches, pixelValues.shape[1]])
        let positionInput = positionIds.reshaped([1, patches, 2])
        let encoded = vision(pixelInput, positionIds: positionInput)[0, ..<real]
        let pooled = vision.softTokens(pixelInput, positionIds: positionInput).reshaped([-1, 768])
        let kept = NFKMLXGemma4ConditionalGeneration.pooledCells(positionIds: positionIds, kernel: 3, cellCount: pooled.dim(0))
        let soft = pooled.take(MLXArray(kept), axis: 0)
        let projected = embedder(soft)
        eval(encoded, soft, projected)
        func similarity(_ a: MLXArray, _ b: MLXArray) -> Double {
            cosine(a.reshaped([-1]).asArray(Float.self).map(Double.init), b.reshaped([-1]).asArray(Float.self).map(Double.init))
        }
        let encoderSimilarity = similarity(encoded, encodedReference)
        let pooledSimilarity = similarity(soft, pooledReference)
        let projectedSimilarity = similarity(projected, projectedReference)
        print("VALIDATION PARITY gemma4-vision-padded-real: encoder \(encoderSimilarity), pooled \(pooledSimilarity), "
              + "projected \(projectedSimilarity)")
        XCTAssertEqual(soft.dim(0), 4, "the padding's cell is stripped")
        XCTAssertGreaterThan(encoderSimilarity, 0.9999, "the padding takes no part in the encoder's attention")
        XCTAssertGreaterThan(pooledSimilarity, 0.9999, "the padding adds nothing to the cell it is clamped into")
        XCTAssertGreaterThan(projectedSimilarity, 0.9999)
    }

    // Two images at a 560-token budget on the RELEASED E2B weights, against transformers' own Gemma4Processor
    // and Gemma4ForConditionalGeneration: the patches and positions the processor writes, the prompt's
    // placeholder expansion, each image's soft-token count, the logits over the fused sequence, and the backend's
    // greedy token through its cached prefill.
    func testTwoGemma4ImagesAtABudgetMatchTheReferenceOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_CONDITIONAL_BUDGET_REAL"], let directory = config["IK_VAL_GEMMA4"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_CONDITIONAL_BUDGET_REAL and IK_VAL_GEMMA4")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceTokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let referencePixels = try XCTUnwrap(arrays["pixel_values"])
        let referencePositions = try XCTUnwrap(arrays["position_ids"]).asType(.int32)
        let referenceCounts = try XCTUnwrap(arrays["soft_token_counts"]).asArray(Int32.self).map(Int.init)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let pictures = try (0 ..< 2).map { try picture(fromRGB: try XCTUnwrap(arrays["picture.\($0)"])) }

        let backend = try NFKMLXGemmaLanguage.gemmaMultimodalBackend(
            directoryURL: URL(fileURLWithPath: directory), precision: .float32, residency: .automatic)
        let model = backend.model
        let prepared = try pictures.map { try model.preparedImage($0, softTokenBudget: 560) }
        XCTAssertEqual(prepared.map(\.count), referenceCounts)
        for (index, image) in prepared.enumerated() {
            XCTAssertEqual(abs(image.pixels - referencePixels[index]).max().item(Float.self), 0, "image \(index)'s patches")
            XCTAssertEqual(image.positions.asType(.int32).asArray(Int32.self), referencePositions[index].asArray(Int32.self),
                           "image \(index)'s positions")
        }
        let request = NFKInferenceRequest(
            inputs: [NFKInputPrompt: "Describe both pictures.", NFKInputImage: pictures[0], NFKInputImages: [pictures[1]]],
            parameters: [NFKMLXGenerationParameterKey.imageTokenBudget: 560, NFKParameterMaxTokens: 1,
                         NFKParameterTemperature: 0, NFKMLXGenerationParameterKey.reusesPromptCache: false])
        let tokens = model.tokenizer.encode(try model.promptText(request, imageTokens: prepared.map(\.count), audioTokens: nil))
        XCTAssertEqual(tokens, referenceTokens, "the prompt expands both images as the processor does")

        let soft = try XCTUnwrap(NFKMLXGemma4MultimodalBackend.softTokens(of: prepared, after: 0) {
            model.chain.visionSoftTokens(prepared: $0)
        })
        let (embeddings, ids) = model.chain.fusedEmbeddings(tokens: tokens, visionSoftTokens: soft, audioSoftTokens: nil)
        let logits = model.decoder.logits(fromEmbeddings: embeddings, tokens: ids).reshaped([tokens.count, -1])
        let last = logits[(tokens.count - referenceLogits.dim(0))...]
        eval(last)
        let similarity = cosine(last.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init))
        let ours = last.argMax(axis: -1).asArray(Int32.self), theirs = referenceLogits.argMax(axis: -1).asArray(Int32.self)
        let agreeing = zip(ours, theirs).filter { $0 == $1 }.count
        print("VALIDATION PARITY gemma4-conditional-budget-real: logit cosine \(similarity), argmax \(agreeing)/\(ours.count)")
        XCTAssertGreaterThan(similarity, 0.9999, "the fused sequence's logits match the reference")
        XCTAssertEqual(agreeing, ours.count)

        let result = try backend.runInference(for: request)
        let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
        XCTAssertEqual(usage[NFKUsageInputTokens], referenceTokens.count)
        XCTAssertEqual(result.output(forKey: NFKOutputText) as? String,
                       model.tokenizer.decode([Int(theirs[theirs.count - 1])], skipSpecial: true),
                       "the backend's cached prefill answers the reference's greedy token")
    }

    /// An opaque picture from `[height, width, 3]` bytes.
    private func picture(fromRGB array: MLXArray) throws -> CGImage {
        let (height, width) = (array.dim(0), array.dim(1))
        let rgb = array.asType(.uint8).asArray(UInt8.self)
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for pixel in 0 ..< width * height {
            for channel in 0 ..< 3 { rgba[pixel * 4 + channel] = rgb[pixel * 3 + channel] }
        }
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                                     bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                                     provider: CGDataProvider(data: Data(rgba) as CFData)!, decode: nil,
                                     shouldInterpolate: false, intent: .defaultIntent))
    }

    /// A mono 16 kHz 16-bit PCM WAV file holding `samples` as they stand.
    private func waveFile(pcm samples: [Int32]) -> Data {
        var data = Data()
        func append<T: FixedWidthInteger>(_ value: T) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        data.append(contentsOf: Array("RIFF".utf8)); append(UInt32(36 + samples.count * 2))
        data.append(contentsOf: Array("WAVEfmt ".utf8)); append(UInt32(16)); append(UInt16(1)); append(UInt16(1))
        append(UInt32(16_000)); append(UInt32(32_000)); append(UInt16(2)); append(UInt16(16))
        data.append(contentsOf: Array("data".utf8)); append(UInt32(samples.count * 2))
        for sample in samples { append(Int16(sample)) }
        return data
    }

    // MedGemma 2 E4B on its RELEASED weights at float32, against the release's own Gemma4Processor, chat template,
    // and Gemma4ForConditionalGeneration: a picture at the release's 1120-token budget before the question and a
    // clip after it. Compares the picture's patches and positions, the clip's mel features, the rendered and
    // expanded prompt, the logits at the last 16 positions, and the backend's greedy reply.
    func testMedGemma2E4BAnswersAPictureAndAClipAsTheReleaseDoes() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_MEDGEMMA2_E4B_CHAT"], let directory = config["IK_VAL_MEDGEMMA2_E4B"] else {
            throw XCTSkip("set IK_PARITY_MEDGEMMA2_E4B_CHAT and IK_VAL_MEDGEMMA2_E4B")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let referenceTokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let referencePixels = try XCTUnwrap(arrays["pixel_values"])
        let referencePositions = try XCTUnwrap(arrays["position_ids"]).asType(.int32)
        let referenceCount = try XCTUnwrap(arrays["soft_token_counts"]).asArray(Int32.self).map(Int.init)
        let referenceFeatures = try XCTUnwrap(arrays["input_features"])
        let featureMask = try XCTUnwrap(arrays["input_features_mask"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let continuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self).map(Int.init)
        let image = try picture(fromRGB: try XCTUnwrap(arrays["picture"]))
        let waveform = try XCTUnwrap(arrays["waveform"]).asArray(Float.self)
        let clip = waveFile(pcm: try XCTUnwrap(arrays["pcm"]).asArray(Int32.self))

        let backend = try NFKMLXGemmaLanguage.gemmaMultimodalBackend(
            directoryURL: URL(fileURLWithPath: directory), precision: .float32, residency: .automatic)
        let model = backend.model
        let prepared = try XCTUnwrap(try model.preparedImage(image))
        XCTAssertEqual([prepared.count], referenceCount, "the release's budget sets the picture's soft tokens")
        XCTAssertEqual(abs(prepared.pixels - referencePixels).max().item(Float.self), 0, "the picture's patches")
        XCTAssertEqual(prepared.positions.asType(.int32).asArray(Int32.self), referencePositions.asArray(Int32.self))

        let request = NFKInferenceRequest(
            inputs: [NFKInputMessages: [["role": "user", "content": "Describe this image and the recording."]],
                     NFKInputImage: image, NFKInputAudio: clip],
            parameters: [NFKParameterMaxTokens: continuation.count, NFKParameterTemperature: 0,
                         NFKMLXGenerationParameterKey.reusesPromptCache: false])
        XCTAssertEqual(try XCTUnwrap(NFKMLXGemmaLanguage.waveform(request)), waveform, "the WAV carries the clip exactly")
        let features = NFKMLXGemma4AudioFeatureExtractor().features(waveform)
        let frames = featureMask.filter { $0 != 0 }.count
        XCTAssertEqual(features.dim(0), frames)
        let featureSimilarity = cosine(features.reshaped([-1]).asArray(Float.self).map(Double.init),
                                       referenceFeatures[..<frames].reshaped([-1]).asArray(Float.self).map(Double.init))
        let audioSoft = try XCTUnwrap(model.chain.audioSoftTokens(for: waveform))
        let tokens = model.tokenizer.encode(try model.promptText(request, imageTokens: [prepared.count],
                                                                 audioTokens: audioSoft.dim(0)))
        XCTAssertEqual(tokens, referenceTokens, "the template renders and the processor expands the prompt as ours does")

        let visionSoft = try XCTUnwrap(model.chain.visionSoftTokens(prepared: prepared))
        let (embeddings, ids) = model.chain.fusedEmbeddings(tokens: tokens, visionSoftTokens: visionSoft,
                                                            audioSoftTokens: audioSoft)
        let logits = model.decoder.logits(fromEmbeddings: embeddings, tokens: ids).reshaped([tokens.count, -1])
        let last = logits[(tokens.count - referenceLogits.dim(0))...]
        eval(last)
        let similarity = cosine(last.reshaped([-1]).asArray(Float.self).map(Double.init),
                                referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init))
        let ours = last.argMax(axis: -1).asArray(Int32.self), theirs = referenceLogits.argMax(axis: -1).asArray(Int32.self)
        let agreeing = zip(ours, theirs).filter { $0 == $1 }.count
        print("VALIDATION PARITY medgemma2-e4b-chat: mel \(featureSimilarity), logit cosine \(similarity), "
              + "argmax \(agreeing)/\(ours.count), \(tokens.count) tokens")
        XCTAssertGreaterThan(featureSimilarity, 0.9999)
        XCTAssertGreaterThan(similarity, 0.9999, "the fused sequence's logits match the reference")
        XCTAssertEqual(agreeing, ours.count)

        let result = try backend.runInference(for: request)
        let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
        XCTAssertEqual(usage[NFKUsageInputTokens], referenceTokens.count)
        let stops: Set<Int> = Set([model.tokenizer.id(forToken: "<turn|>"), model.tokenizer.id(forToken: "<eos>")].compactMap { $0 })
        let expected = Array(continuation.prefix { !stops.contains($0) })
        XCTAssertEqual(result.output(forKey: NFKOutputText) as? String, model.tokenizer.decode(expected, skipSpecial: true),
                       "the backend's greedy reply is the reference's")
    }

    // The 12B on its six-layer cut at float32, against Gemma4UnifiedForConditionalGeneration: a picture through the
    // block embedder, a clip through the frame embedder, and the decoder attending over the picture in both
    // directions on every layer.
    func testTheGemma4TwelveBAnswersAPictureAndAClipAsTheReferenceDoes() throws {
        try measureGemma4Media(record: "IK_PARITY_GEMMA4_12B_MEDIA", release: "IK_VAL_GEMMA4_12B_CUT6", name: "gemma4-12b-media")
    }

    // The 26B-A4B on its six-layer cut at float32, against Gemma4ForConditionalGeneration: a picture through the
    // release's vision tower, and the mixture decoder attending over the picture in both directions on its sliding
    // layers.
    func testTheGemma4MixtureAnswersAPictureAsTheReferenceDoes() throws {
        try measureGemma4Media(record: "IK_PARITY_GEMMA4_26B_MEDIA", release: "IK_VAL_GEMMA4_26B_CUT6", name: "gemma4-26b-media")
    }

    // The 31B on its six-layer cut at float32, as the 26B-A4B's test runs it.
    func testTheGemma4ThirtyOneBAnswersAPictureAsTheReferenceDoes() throws {
        try measureGemma4Media(record: "IK_PARITY_GEMMA4_31B_MEDIA", release: "IK_VAL_GEMMA4_31B_CUT6", name: "gemma4-31b-media")
    }

    // MedGemma 2 26B-A4B on its six-layer cut at float32, as the Gemma 4 26B-A4B's test runs it, at the release's
    // picture budget of 1120.
    func testMedGemma2MixtureAnswersAPictureAsTheReferenceDoes() throws {
        try measureGemma4Media(record: "IK_PARITY_MEDGEMMA2_26B_MEDIA", release: "IK_VAL_MEDGEMMA2_26B_CUT6",
                               name: "medgemma2-26b-media")
    }

    // The 12B on its six-layer cut at float32, against Gemma4UnifiedForConditionalGeneration: 32 of 40 frames
    // through the block embedder, each frame's timestamped run of placeholders, and the decoder attending over
    // each frame in both directions.
    func testTheGemma4TwelveBAnswersAVideoAsTheReferenceDoes() throws {
        try measureGemma4Video(record: "IK_PARITY_GEMMA4_12B_VIDEO", release: "IK_VAL_GEMMA4_12B_CUT6", name: "gemma4-12b-video")
    }

    // The 31B on its six-layer cut at float32, against Gemma4ForConditionalGeneration: 32 of 40 frames through
    // the vision tower.
    func testTheGemma4ThirtyOneBAnswersAVideoAsTheReferenceDoes() throws {
        try measureGemma4Video(record: "IK_PARITY_GEMMA4_31B_VIDEO", release: "IK_VAL_GEMMA4_31B_CUT6", name: "gemma4-31b-video")
    }

    /// A `gemma4_video_real` record against the multimodal backend over `release`: the sampled indices, each
    /// frame's patches and positions, the frames' soft tokens, the rendered and expanded prompt, the frames'
    /// attention blocks, the final hidden state at every position, the logits at the last 16, and the reply
    /// teacher-forced through the cache (``Gemma4PassFigures``).
    private func measureGemma4Video(record: String, release: String, name: String) throws {
        try requireMLXRuntime()
        guard let path = config[record], let directory = config[release] else {
            throw XCTSkip("set \(record) and \(release)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func doubles(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        let frames = try XCTUnwrap(arrays["frames"])
        let indices = try XCTUnwrap(arrays["indices"]).asArray(Int32.self).map(Int.init)
        let referenceTokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let referenceBlocks = try XCTUnwrap(arrays["blocks"]).asArray(Int32.self).map(Int.init)
        let referencePixels = try XCTUnwrap(arrays["pixel_values"])
        let referencePositions = try XCTUnwrap(arrays["position_ids"]).asArray(Int32.self)
        let referenceCount = try XCTUnwrap(arrays["soft_token_counts"]).asArray(Int32.self).map(Int.init)
        let referenceSoft = try XCTUnwrap(arrays["video_soft_tokens"])
        let replyLength = try XCTUnwrap(arrays["continuation"]).dim(0)
        XCTAssertEqual(NFKMLXGemma4Video.frameIndices(total: frames.dim(0), count: NFKMLXGemma4Video.defaultFrameCount),
                       indices, "the released processor's sampling")
        let clip = NFKGemma4Clip(frames: try indices.map { try picture(fromRGB: frames[$0]) }, indices: indices,
                                 framesPerSecond: 4)

        let backend = try NFKMLXGemmaLanguage.gemmaMultimodalBackend(
            directoryURL: URL(fileURLWithPath: directory), precision: .float32, residency: .automatic)
        let model = backend.model
        let video = try model.preparedVideo(clip)
        XCTAssertEqual(Set(video.frames.map(\.count)), Set(referenceCount), "every frame takes the 70 budget's soft tokens")
        let pixels = stacked(video.frames.map(\.pixels))
        XCTAssertEqual(abs(pixels - referencePixels).max().item(Float.self), 0, "the frames' patches, bytes divided by 255")
        XCTAssertEqual(stacked(video.frames.map(\.positions)).asType(.int32).asArray(Int32.self), referencePositions)
        let soft = concatenated(try video.frames.map { try XCTUnwrap(model.chain.visionSoftTokens(prepared: $0)) }, axis: 0)
        let softSimilarity = cosine(doubles(soft), doubles(referenceSoft))

        let request = NFKInferenceRequest(inputs: [NFKInputMessages: [["role": "user", "content": "Describe this video."]]],
                                          parameters: [NFKParameterMaxTokens: replyLength, NFKParameterTemperature: 0,
                                                       NFKMLXGenerationParameterKey.reusesPromptCache: false])
        let tokens = model.tokenizer.encode(try model.promptText(request, imageTokens: [], audioTokens: nil, video: video))
        XCTAssertEqual(tokens, referenceTokens, "the template renders and the processor expands the frames as ours does")
        let blocks = model.chain.mediaBlocks(of: tokens)
        if model.decoder.configuration.mediaAttention != .causal {
            XCTAssertEqual(blocks, referenceBlocks, "each frame is one attention block")
        }
        let (embeddings, ids) = model.chain.fusedEmbeddings(tokens: tokens, visionSoftTokens: nil, audioSoftTokens: nil,
                                                            videoSoftTokens: soft)
        let figures = try gemma4PassFigures(model: model, embeddings: embeddings, ids: ids, blocks: blocks, arrays: arrays)
        print("VALIDATION PARITY \(name): frame soft tokens \(softSimilarity), \(figures.line), \(tokens.count) tokens, "
              + "attention \(model.decoder.configuration.mediaAttention)")
        XCTAssertGreaterThan(softSimilarity, 0.9999, "the frames' soft tokens match the reference")
        assertGemma4PassFigures(figures)

        let result = try backend.respond(to: request, clip: clip)
        XCTAssertNotNil(result.output(forKey: NFKOutputText) as? String, "the backend answers the clip")
    }

    /// What a Gemma 4 pass over a fused prompt gives against a `gemma4_media_real` or `gemma4_video_real` record.
    ///
    /// The six-layer cuts' logits reach the release's soft cap of 30, where the reference's top logit is an exact
    /// tie at nearly every position, so the argmaxes are taken from the tied projection of each side's hidden
    /// state before the cap. The reply runs teacher-forced: the prompt fills the decoder's cache as the backend
    /// fills it, and each of the reference's reply tokens steps through the cache.
    private struct Gemma4PassFigures {
        /// The worst cosine of the final hidden state over the prompt's positions.
        var worstRow: Double
        /// The cosine of the logits at the record's last positions.
        var logits: Double
        /// The positions whose argmax before the cap agrees, of those compared.
        var agreeing: Int, compared: Int
        /// The smallest gap between the reference's two highest logits before the cap at those positions.
        var smallestGap: Double
        /// The worst cosine of the cached decoder's hidden state at each reply token.
        var worstReplyRow: Double
        /// The reply tokens whose argmax before the cap agrees, of the reply's tokens.
        var replyAgreeing: Int, replyCompared: Int

        var line: String {
            "worst hidden row \(worstRow), logit cosine \(logits), argmax before the cap \(agreeing)/\(compared) "
                + "(smallest reference gap \(smallestGap)), cached reply worst row \(worstReplyRow), "
                + "reply argmax \(replyAgreeing)/\(replyCompared)"
        }
    }

    private func gemma4PassFigures(model: NFKGemma4MultimodalModel, embeddings: MLXArray, ids: MLXArray, blocks: [Int]?,
                                   arrays: [String: MLXArray]) throws -> Gemma4PassFigures {
        func doubles(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        func argmaxes(_ hidden: MLXArray) -> [Int32] {
            model.decoder.uncappedLogits(hidden.asType(.float32)).argMax(axis: -1).asArray(Int32.self)
        }
        let referenceHidden = try XCTUnwrap(arrays["hidden"])
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let referenceReply = try XCTUnwrap(arrays["reply_hidden"])
        let reply = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)
        let length = ids.dim(1), compared = referenceLogits.dim(0)
        let (hidden, logits) = model.decoder.normalized(fromEmbeddings: embeddings, tokens: ids, blocks: blocks)
        let rows = hidden.reshaped([length, -1])
        let last = logits.reshaped([length, -1])[(length - compared)...]
        eval(rows, last)
        let worstRow = (0 ..< length).map { cosine(doubles(rows[$0]), doubles(referenceHidden[$0])) }.min() ?? 0
        let lastRows = rows[(length - compared)...], referenceLastRows = referenceHidden[(length - compared)...]
        let agreeing = zip(argmaxes(lastRows), argmaxes(referenceLastRows)).filter { $0 == $1 }.count
        let ranked = sorted(model.decoder.uncappedLogits(referenceLastRows.asType(.float32)), axis: -1)
        let vocabulary = ranked.dim(-1)
        let smallestGap = Double((ranked[0..., vocabulary - 1] - ranked[0..., vocabulary - 2]).min().item(Float.self))

        let cached = model.decoder.cachedGeneration
        let cache = cached.makeCache()
        _ = cached.prefill(ids.reshaped([-1]).asArray(Int32.self).map(Int.init), embeddings: embeddings, blocks: blocks,
                           cache: cache)
        let stepped = reply.map { token -> MLXArray in
            let row = model.decoder.normalized(MLXArray([token]).reshaped([1, 1]), cache: cache).reshaped([-1])
            eval(row)
            return row
        }
        let replyRows = stacked(stepped)
        let worstReplyRow = (0 ..< reply.count).map { cosine(doubles(replyRows[$0]), doubles(referenceReply[$0])) }.min() ?? 0
        let replyAgreeing = zip(argmaxes(replyRows), argmaxes(referenceReply)).filter { $0 == $1 }.count
        return Gemma4PassFigures(worstRow: worstRow, logits: cosine(doubles(last), doubles(referenceLogits)),
                                 agreeing: agreeing, compared: compared, smallestGap: smallestGap,
                                 worstReplyRow: worstReplyRow, replyAgreeing: replyAgreeing, replyCompared: reply.count)
    }

    /// The assertions every Gemma 4 media and video measurement makes of its ``Gemma4PassFigures``.
    private func assertGemma4PassFigures(_ figures: Gemma4PassFigures) {
        XCTAssertGreaterThan(figures.worstRow, 0.9999, "every position's final hidden state matches the reference")
        XCTAssertGreaterThan(figures.logits, 0.9999, "the fused sequence's logits match the reference")
        XCTAssertEqual(figures.agreeing, figures.compared, "the argmax before the soft cap")
        XCTAssertGreaterThan(figures.worstReplyRow, 0.9999, "the cached decoder's hidden state at each reply token")
        XCTAssertEqual(figures.replyAgreeing, figures.replyCompared, "the reply's argmax before the soft cap")
    }

    /// A `gemma4_media_real` record against the multimodal backend over `release`: the picture's patches and
    /// positions, its projected soft tokens, a clip's frames and soft tokens where the record carries one, the
    /// rendered and expanded prompt, the picture's attention blocks, the final hidden state at every position, the
    /// logits at the last 16, and the reply teacher-forced through the cache (``Gemma4PassFigures``).
    private func measureGemma4Media(record: String, release: String, name: String) throws {
        try requireMLXRuntime()
        guard let path = config[record], let directory = config[release] else {
            throw XCTSkip("set \(record) and \(release)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func doubles(_ array: MLXArray) -> [Double] { array.reshaped([-1]).asArray(Float.self).map(Double.init) }
        let referenceTokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let referenceBlocks = try XCTUnwrap(arrays["blocks"]).asArray(Int32.self).map(Int.init)
        let referencePixels = try XCTUnwrap(arrays["pixel_values"])
        let referencePositions = try XCTUnwrap(arrays["position_ids"]).asType(.int32)
        let referenceCount = try XCTUnwrap(arrays["soft_token_counts"]).asArray(Int32.self).map(Int.init)
        let referenceSoft = try XCTUnwrap(arrays["image_soft_tokens"])
        let replyLength = try XCTUnwrap(arrays["continuation"]).dim(0)
        let image = try picture(fromRGB: try XCTUnwrap(arrays["picture"]))
        let waveform = arrays["waveform"]?.asArray(Float.self)

        let backend = try NFKMLXGemmaLanguage.gemmaMultimodalBackend(
            directoryURL: URL(fileURLWithPath: directory), precision: .float32, residency: .automatic)
        let model = backend.model
        let prepared = try model.preparedImage(image)
        XCTAssertEqual([prepared.count], referenceCount, "the release's budget sets the picture's soft tokens")
        XCTAssertEqual(abs(prepared.pixels - referencePixels).max().item(Float.self), 0, "the picture's patches")
        XCTAssertEqual(prepared.positions.asType(.int32).asArray(Int32.self), referencePositions.asArray(Int32.self))
        let visionSoft = try XCTUnwrap(model.chain.visionSoftTokens(prepared: prepared))
        let softSimilarity = cosine(doubles(visionSoft), doubles(referenceSoft))

        var inputs: [String: Any] = [NFKInputMessages: [["role": "user", "content": waveform == nil
                                                            ? "Describe this image." : "Describe this image and the recording."]],
                                     NFKInputImage: image]
        var audioSoft: MLXArray?
        var audioSimilarity = 1.0
        if let waveform {
            let clip = waveFile(pcm: try XCTUnwrap(arrays["pcm"]).asArray(Int32.self))
            inputs[NFKInputAudio] = clip
            let frames = NFKMLXGemma4UnifiedAudio.frames(waveform)
            XCTAssertEqual(abs(frames - (try XCTUnwrap(arrays["input_features"]))).max().item(Float.self), 0, "the clip's frames")
            audioSoft = try XCTUnwrap(model.chain.audioSoftTokens(for: waveform))
            audioSimilarity = cosine(doubles(try XCTUnwrap(audioSoft)), doubles(try XCTUnwrap(arrays["audio_soft_tokens"])))
        }
        let request = NFKInferenceRequest(inputs: inputs, parameters: [
            NFKParameterMaxTokens: replyLength, NFKParameterTemperature: 0,
            NFKMLXGenerationParameterKey.reusesPromptCache: false])
        let tokens = model.tokenizer.encode(try model.promptText(request, imageTokens: [prepared.count],
                                                                 audioTokens: audioSoft?.dim(0)))
        XCTAssertEqual(tokens, referenceTokens, "the template renders and the processor expands the prompt as ours does")
        let blocks = model.chain.mediaBlocks(of: tokens)
        if referenceBlocks.contains(where: { $0 >= 0 }), model.decoder.configuration.mediaAttention != .causal {
            XCTAssertEqual(blocks, referenceBlocks, "the picture is one attention block")
        }

        let (embeddings, ids) = model.chain.fusedEmbeddings(tokens: tokens, visionSoftTokens: visionSoft,
                                                            audioSoftTokens: audioSoft)
        let figures = try gemma4PassFigures(model: model, embeddings: embeddings, ids: ids, blocks: blocks, arrays: arrays)
        print("VALIDATION PARITY \(name): picture soft tokens \(softSimilarity), clip soft tokens \(audioSimilarity), "
              + "\(figures.line), \(tokens.count) tokens, attention \(model.decoder.configuration.mediaAttention)")
        XCTAssertGreaterThan(softSimilarity, 0.9999, "the picture's soft tokens match the reference")
        XCTAssertGreaterThan(audioSimilarity, 0.9999, "the clip's soft tokens match the reference")
        assertGemma4PassFigures(figures)

        let result = try backend.runInference(for: request)
        let usage = try XCTUnwrap(result.output(forKey: NFKOutputUsage) as? [String: Int])
        XCTAssertEqual(usage[NFKUsageInputTokens], referenceTokens.count)
        XCTAssertNotNil(result.output(forKey: NFKOutputText) as? String, "the backend answers the picture")
    }

    // The audio Conformer and its multimodal embedder on the RELEASED E2B weights, fed random mel
    // features. Validates the audio tower and its projection into the decoder's space on real weights.
    func testGemma4AudioPathOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_AUDIO_REAL"], let directory = config["IK_VAL_GEMMA4"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_AUDIO_REAL and IK_VAL_GEMMA4")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let features = try XCTUnwrap(arrays["features"])
        let encodedReference = try XCTUnwrap(arrays["encoded"])
        let projectedReference = try XCTUnwrap(arrays["output"])
        let release = URL(fileURLWithPath: directory)

        let audio = NFKMLXGemmaLanguage.makeAudioNet(
            NFKMLXGemma4AudioConfiguration(hiddenSize: 1024, layerCount: 12, headCount: 8, convKernelSize: 5,
                                           chunkSize: 12, contextLeft: 13, contextRight: 0, rmsEpsilon: 1e-6,
                                           subsampleChannels: [128, 32], outputProjDims: 1536,
                                           useClippedLinears: true))
        let embedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: 1536, textHidden: 1536)

        let audioWeights = try NFKMLXReleaseWeights.materializedArrays(inDirectory: release, remap: { key in
            key.hasPrefix("model.audio_tower.") ? String(key.dropFirst("model.audio_tower.".count)) : nil
        })
        try NFKMLXGemmaLanguage.loadAudioWeights(audioWeights, into: audio)
        let embedWeights = try NFKMLXReleaseWeights.materializedArrays(inDirectory: release, remap: { key in
            key.hasPrefix("model.embed_audio.") ? String(key.dropFirst("model.embed_audio.".count)) : nil
        })
        try NFKMLXWeights.apply(embedWeights, to: embedder)

        let encoded = audio(features.reshaped([1, features.shape[0], features.shape[1]]))
        let projected = embedder(encoded)
        eval(encoded, projected)
        let encoderSimilarity = cosine(encoded.reshaped([-1]).asArray(Float.self).map(Double.init),
                                       encodedReference.reshaped([-1]).asArray(Float.self).map(Double.init))
        let projectedSimilarity = cosine(projected.reshaped([-1]).asArray(Float.self).map(Double.init),
                                         projectedReference.reshaped([-1]).asArray(Float.self).map(Double.init))
        print("VALIDATION PARITY gemma4-audio-real: encoded \(encoderSimilarity), projected \(projectedSimilarity)")
        XCTAssertGreaterThan(encoderSimilarity, 0.9999, "the released audio tower matches the reference")
        XCTAssertGreaterThan(projectedSimilarity, 0.9999, "the released audio embedder matches the reference")
    }

    // The FULL Gemma4ForConditionalGeneration on the released E2B weights, end to end: an image and a
    // placeholder-carrying prompt through the vision tower, the embedder, the splice, and the decoder.
    // This is the numeric end-to-end run the tiny plumbing test stands in for — on real weights, against
    // transformers' own conditional model.
    func testGemma4ConditionalGenerationOnTheReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_CONDITIONAL_REAL"], let directory = config["IK_VAL_GEMMA4"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_CONDITIONAL_REAL and IK_VAL_GEMMA4")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)
        let pixelValues = try XCTUnwrap(arrays["pixel_values"])
        let positionIds = try XCTUnwrap(arrays["position_ids"])
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let release = URL(fileURLWithPath: directory)

        // The E-series decoder from the release's text config.
        let decoder = NFKMLXGemmaLanguage.makeNet(
            try NFKMLXGemmaLanguage.configuration(fromHuggingFace: release.appendingPathComponent("config.json")))
        try NFKMLXGemmaLanguage.loadWeights(into: decoder, fromDirectory: release)

        // The vision tower and its embedder from the release.
        let vision = NFKMLXGemmaLanguage.makeVisionNet(
            NFKMLXGemma4VisionConfiguration(hiddenSize: 768, layerCount: 16, headCount: 12,
                                            keyValueHeadCount: 12, headDimensions: 64, intermediateSize: 3072,
                                            patchSize: 16, positionEmbeddingSize: 10240, poolingKernelSize: 3,
                                            useClippedLinears: true))
        let visionEmbedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: 768, textHidden: 1536)
        try NFKMLXWeights.apply(NFKMLXReleaseWeights.materializedArrays(inDirectory: release, remap: { key in
            key.hasPrefix("model.vision_tower.")
                ? String(key.dropFirst("model.vision_tower.".count)).replacingOccurrences(of: "encoder.layers.", with: "encoder_layers.")
                : nil
        }), to: vision)
        try NFKMLXWeights.apply(NFKMLXReleaseWeights.materializedArrays(inDirectory: release, remap: { key in
            key.hasPrefix("model.embed_vision.") ? String(key.dropFirst("model.embed_vision.".count)) : nil
        }), to: visionEmbedder)

        let model = NFKMLXGemma4ConditionalGeneration(
            decoder: decoder, visionTower: vision, visionEmbedder: visionEmbedder,
            imageTokenId: 258_880, audioTokenId: 258_881, padTokenId: 0)

        // The four image placeholders read the four soft tokens the vision tower produces.
        let patches = pixelValues.shape[0]
        let soft = visionEmbedder(vision.softTokens(pixelValues.reshaped([1, patches, pixelValues.shape[1]]),
                                                    positionIds: positionIds.reshaped([1, patches, 2]).asType(.int32)))
        let (embeddings, ids) = model.fusedEmbeddings(tokens: tokens,
                                                      visionSoftTokens: soft.reshaped([-1, 1536]),
                                                      audioSoftTokens: nil)
        let logits = decoder.logits(fromEmbeddings: embeddings, tokens: ids)
        eval(logits)

        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma4-conditional-real: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.999, "the full conditional model matches the reference")

        let vocabulary = referenceLogits.shape[1]
        var agreements = 0
        for position in 0 ..< referenceLogits.shape[0] {
            let base = position * vocabulary
            let ourBest = (0 ..< vocabulary).max { mine[base + $0] < mine[base + $1] }
            let theirBest = (0 ..< vocabulary).max { theirs[base + $0] < theirs[base + $1] }
            if ourBest == theirBest { agreements += 1 }
        }
        print("VALIDATION PARITY gemma4-conditional-real: argmax \(agreements)/\(referenceLogits.shape[0])")
        XCTAssertEqual(agreements, referenceLogits.shape[0], "every position predicts the same token")
    }

    // MARK: Gemma 4 multimodal fusion

    // The multimodal embedder — a scale-free RMS norm and a projection into the language model's space —
    // against transformers' own Gemma4MultimodalEmbedder, plus the splice that fuses soft tokens into a
    // text embedding sequence at the placeholder positions.
    func testGemma4MultimodalFusion() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_EMBEDDER"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_EMBEDDER (run_reference.py gemma4_embedder)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let soft = try XCTUnwrap(arrays["soft"])
        let reference = try XCTUnwrap(arrays["output"])

        let embedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: 32, textHidden: 48)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            key.hasPrefix("w::") ? (String(key.dropFirst(3)), value) : nil
        }
        try NFKMLXWeights.apply(weights, to: embedder)
        let projected = embedder(soft)
        eval(projected)
        let mine = projected.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma4-embedder: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the multimodal embedder matches the reference")

        // The splice: three soft tokens replace the placeholder positions of a five-token sequence.
        let hidden = 4
        let text = MLXArray((0 ..< 5 * hidden).map { Float($0) }).reshaped([1, 5, hidden])
        let softTokens = MLXArray((0 ..< 3 * hidden).map { Float(100 + $0) }).reshaped([3, hidden])
        let fused = NFKMLXGemma4Fusion.fuse(textEmbeddings: text, softTokens: softTokens,
                                            isPlaceholder: [false, true, true, true, false])
        eval(fused)
        let values = fused.reshaped([-1]).asArray(Float.self)
        // Position 0 and 4 keep their text embeddings; 1,2,3 take the three soft tokens in order.
        XCTAssertEqual(values[0], 0)                              // text position 0, channel 0
        XCTAssertEqual(values[1 * hidden], 100)                  // position 1 = soft token 0
        XCTAssertEqual(values[3 * hidden], 108)                  // position 3 = soft token 2
        XCTAssertEqual(values[4 * hidden], 16)                   // text position 4, channel 0
    }

    // The full Gemma4ForConditionalGeneration chain, wired with tiny random-weight towers and decoder.
    // No released tri-modal weights exist locally, so this is a plumbing check: the image flows through
    // the processor, the vision tower, and the embedder into projected soft tokens, those replace the
    // placeholder embeddings, and the prefill-only loop produces text. Every numeric component is at
    // parity in its own test.
    func testGemma4ConditionalGenerationChain() throws {
        try requireMLXRuntime()
        // A vision tower whose pooling is 1, so an 8×8 image's four patches stay four soft tokens.
        let vision = NFKMLXGemmaLanguage.makeVisionNet(
            NFKMLXGemma4VisionConfiguration(hiddenSize: 32, layerCount: 1, headCount: 4, keyValueHeadCount: 4,
                                            headDimensions: 8, intermediateSize: 48, patchSize: 4,
                                            positionEmbeddingSize: 16, poolingKernelSize: 1))
        let decoder = NFKMLXGemmaLanguage.makeNet(
            NFKMLXGemmaConfiguration(hiddenSize: 16, layerCount: 2, intermediateSize: 32, vocabularySize: 200,
                                     headCount: 2, keyValueHeadCount: 1, headDimensions: 8,
                                     globalHeadDimensions: 8, slidingWindow: 16, perLayerInputSize: 8,
                                     sharedKeyValueLayers: 0, finalLogitSoftcap: 0,
                                     layerTypes: [.sliding, .sliding], perLayerVocabularySize: 200))
        let embedder = NFKMLXGemma4MultimodalEmbedder(multimodalHidden: 32, textHidden: 16)
        let imageToken = 100
        let model = NFKMLXGemma4ConditionalGeneration(
            decoder: decoder, visionTower: vision, visionEmbedder: embedder,
            imageProcessor: NFKMLXGemma4ImageProcessor(patchSize: 4, poolingKernelSize: 1, maxSoftTokens: 4),
            imageTokenId: imageToken, audioTokenId: 101, padTokenId: 0)

        var bytes = [UInt8](repeating: 255, count: 8 * 8 * 4)
        for i in stride(from: 0, to: bytes.count, by: 4) { bytes[i] = UInt8((i / 4) % 200) }
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        let image = CGImage(width: 8, height: 8, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 8 * 4,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!

        let soft = try XCTUnwrap(model.visionSoftTokens(for: image))
        eval(soft)
        XCTAssertEqual(soft.shape, [4, 16])   // four soft tokens projected to the decoder width

        // A prompt with four image placeholders, then two text tokens.
        let prompt = [1, imageToken, imageToken, imageToken, imageToken, 5, 6]
        let (fused, _) = model.fusedEmbeddings(tokens: prompt, visionSoftTokens: soft, audioSoftTokens: nil)
        eval(fused)
        XCTAssertEqual(fused.shape, [1, 7, 16])
        // The placeholder positions carry the soft tokens, not the pad embedding.
        let placeholder = fused[0, 1].asArray(Float.self)
        let text = fused[0, 5].asArray(Float.self)
        XCTAssertNotEqual(placeholder, text)

        let produced = model.generate(promptTokens: prompt, image: image, maxTokens: 3)
        XCTAssertEqual(produced.count, 3)     // the prefill-only loop runs and yields tokens
        print("VALIDATION gemma4-conditional: produced \(produced)")
    }

    // MARK: Gemma 4 audio front end

    // The mel front end — semicausal framing, a Hann window, a magnitude FFT, an HTK triangular mel
    // filterbank, and log — against transformers' own Gemma4AudioFeatureExtractor on a shared waveform.
    // Pure preprocessing, so it matches to floating precision.
    func testGemma4MelFrontEndMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_MEL"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_MEL (run_reference.py gemma4_mel)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let waveform = try XCTUnwrap(arrays["waveform"]).asArray(Float.self)
        let reference = try XCTUnwrap(arrays["output"])

        let features = NFKMLXGemma4AudioFeatureExtractor().features(waveform)
        eval(features)
        XCTAssertEqual(features.shape, [reference.shape[0], reference.shape[1]])
        let mine = features.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma4-mel: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the mel front end matches the reference")
    }

    // MARK: Gemma 4 image processor

    // The image processor's structure — the aspect-ratio-preserving resize dimensions, the patch
    // flattening order, and the (x, y) position ids — against the reference algorithm. The resize
    // pixels are a documented CoreGraphics approximation, so this checks the layout, which is exact.
    func testGemma4ImageProcessorLayout() throws {
        try requireMLXRuntime()
        // Resized dimensions, largest within the 2520-patch budget and divisible by 48.
        let processor = NFKMLXGemma4ImageProcessor()
        let size = processor.resizedSize(width: 200, height: 100)
        XCTAssertEqual(size.height, 528)
        XCTAssertEqual(size.width, 1104)

        // A synthetic gradient at a patch-aligned size, split by a 1×1-pooling processor so there is no
        // padding: R encodes x, G encodes y. Patch (row, col) covers pixels [col·16, row·16].
        let side = 48
        var bytes = [UInt8](repeating: 255, count: side * side * 4)
        for y in 0 ..< side {
            for x in 0 ..< side {
                let base = (y * side + x) * 4
                bytes[base] = UInt8(x); bytes[base + 1] = UInt8(y); bytes[base + 2] = 128
            }
        }
        let provider = CGDataProvider(data: Data(bytes) as CFData)!
        let image = CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32,
                            bytesPerRow: side * 4, space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        let tiles = NFKMLXGemma4ImageProcessor(patchSize: 16, poolingKernelSize: 1, maxSoftTokens: 9)
        let (pixelValues, positionIds) = tiles.process(image)
        XCTAssertEqual(pixelValues.shape, [9, 16 * 16 * 3])
        eval(pixelValues, positionIds)

        // Position ids run row-major as (x, y) = (column, row).
        let positions = positionIds.reshaped([-1]).asArray(Int32.self)
        let expected: [Int32] = [0,0, 1,0, 2,0, 0,1, 1,1, 2,1, 0,2, 1,2, 2,2]
        XCTAssertEqual(Array(positions), expected)

        // Patch (row 1, col 2) is index 1·3 + 2 = 5; its first pixel is the image pixel at (32, 16),
        // so R ≈ 32/255 and G ≈ 16/255 (within CoreGraphics rounding of the identity resize).
        let values = pixelValues.reshaped([-1]).asArray(Float.self)
        let firstPixel = 5 * (16 * 16 * 3)
        XCTAssertEqual(Double(values[firstPixel]), 32.0 / 255, accuracy: 0.02)
        XCTAssertEqual(Double(values[firstPixel + 1]), 16.0 / 255, accuracy: 0.02)
    }

    // MARK: Gemma 4 audio Conformer

    // The audio subsampler — two stride-2 convolutions, a channel LayerNorm, a ReLU, and a linear
    // projection — against transformers' own Gemma4AudioModel subsampler. The convolution kernels load
    // in PyTorch layout and are transposed to MLX's.
    func testGemma4AudioSubSampleMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_AUDIO"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_AUDIO (run_reference.py gemma4_audio)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let features = try XCTUnwrap(arrays["input_features"])
        let reference = try XCTUnwrap(arrays["subsampled"])

        let subsample = NFKMLXGemmaLanguage.makeAudioSubSample(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::subsample_conv_projection.") else { return nil }
            return (String(key.dropFirst("w::subsample_conv_projection.".count)), value)
        }
        try NFKMLXGemmaLanguage.loadAudioWeights(weights, into: subsample)

        let out = subsample(features.reshaped([1, features.shape[0], features.shape[1]]))
        eval(out)
        let mine = out.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma4-audio-subsample: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the audio subsampler matches the reference")
    }

    // The Conformer layers and output projection — the blocked relative-position attention, the light
    // convolution, the macaron feed-forwards — against transformers' own Gemma4AudioModel. The
    // post-subsample hidden state, the position encoding, and the blocked mask come from the reference,
    // so this isolates the Conformer's arithmetic (the hardest part: block conversion, the rel-shift,
    // the softcap) from the subsampler and the mask construction.
    func testGemma4AudioConformerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GEMMA4_AUDIO"] else {
            throw XCTSkip("set IK_PARITY_GEMMA4_AUDIO (run_reference.py gemma4_audio)")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let subsampled = try XCTUnwrap(arrays["subsampled"])
        let positionEmbeddings = try XCTUnwrap(arrays["position_embeddings"])
        let mask = try XCTUnwrap(arrays["attention_mask"])
        let reference = try XCTUnwrap(arrays["output"])

        let net = NFKMLXGemmaLanguage.makeAudioNet(.tiny)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            return (String(key.dropFirst(3)), value)
        }
        try NFKMLXGemmaLanguage.loadAudioWeights(weights, into: net)

        let hidden = subsampled.reshaped([1, subsampled.shape[0], subsampled.shape[1]])
        let maskF = mask.asType(.float32)

        // Isolation: compare each sub-component of layer 0 to the reference's captured seam.
        func score(_ a: MLXArray, _ key: String) {
            guard let ref = arrays[key] else { return }
            eval(a)
            let m = a.reshaped([-1]).asArray(Float.self).map(Double.init)
            let t = ref.reshaped([-1]).asArray(Float.self).map(Double.init)
            print("VALIDATION seam \(key): cosine \(cosine(m, t))")
        }
        let layer0 = net.layers[0]
        let ff1 = layer0.feedForward1(hidden)
        score(ff1, "seam_ff1")
        let attn = layer0.attention(layer0.normPreAttention(ff1), positionEmbeddings: positionEmbeddings, mask: maskF)
        score(attn, "seam_attn")

        let output = net.conformer(hidden, positionEmbeddings: positionEmbeddings, mask: maskF)
        eval(output)
        let mine = output.reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gemma4-audio-conformer: cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the audio Conformer matches the reference")

        // The full tower from the mel features, building its own sliding-window mask rather than being
        // handed one — the end-to-end path.
        if let features = arrays["input_features"] {
            let full = net(features.reshaped([1, features.shape[0], features.shape[1]]))
            eval(full)
            let fullMine = full.reshaped([-1]).asArray(Float.self).map(Double.init)
            let fullSimilarity = cosine(fullMine, theirs)
            print("VALIDATION PARITY gemma4-audio-full: cosine \(fullSimilarity)")
            XCTAssertGreaterThan(fullSimilarity, 0.9999, "the full audio tower matches the reference")
        }
    }

    // MARK: GGUF language model, end to end

    // A GGUF release loaded through the native reader and run through the decoder, against transformers
    // loading the SAME GGUF. This is the whole chain: metadata → configuration, the llama.cpp tensor
    // names remapped onto the module's keys, and the reader's dequantization feeding the forward. The
    // reference feeds its own token ids (a quantized model still has one correct answer), so the logits
    // are compared directly and the greedy continuation token for token; a separate check confirms the
    // rebuilt tokenizer reproduces the reference's ids from the shared text.
    func testGGUFLanguageModelMatchesTheReferenceEndToEnd() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GGUF_LM"], let ggufPath = config["IK_VAL_GGUF"] else {
            throw XCTSkip("set IK_PARITY_GGUF_LM (run_reference.py gguf_lm) and IK_VAL_GGUF")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])
        let referenceContinuation = try XCTUnwrap(arrays["continuation"]).asArray(Int32.self)

        let (net, tokenizer) = try NFKMLXLanguage.loadedGGUF(at: URL(fileURLWithPath: ggufPath))

        // The whole-prompt logits: a quantized model has one correct dequantization, so the two agree
        // closely rather than exactly (the reference and this port each run their own kernels).
        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        XCTAssertEqual(logits.shape, [1, referenceLogits.shape[0], referenceLogits.shape[1]])
        let mine = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(mine, theirs)
        print("VALIDATION PARITY gguf-lm smollm2-135m: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.999, "the GGUF decoder matches transformers loading the same file")

        let vocabulary = referenceLogits.shape[1]
        for position in 0 ..< referenceLogits.shape[0] {
            let base = position * vocabulary
            let ourBest = (0 ..< vocabulary).max { mine[base + $0] < mine[base + $1] }
            let theirBest = (0 ..< vocabulary).max { theirs[base + $0] < theirs[base + $1] }
            XCTAssertEqual(ourBest, theirBest, "position \(position) predicts the same token")
        }

        // Teacher-forced on the reference's own continuation, this port predicts the reference's next
        // token at every step. Feeding the reference sequence keeps the context identical at each
        // position, so this isolates the forward from the compounding a free run would add. The first
        // sampled token from a free run is checked too — the end-to-end greedy step.
        let forced = tokens.map(Int.init) + referenceContinuation.dropLast().map(Int.init)
        let forcedLogits = net(MLXArray(forced).reshaped([1, forced.count]))
        eval(forcedLogits)
        let forcedFlat = forcedLogits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        var agreements = 0
        for step in 0 ..< referenceContinuation.count {
            let position = tokens.count - 1 + step
            let base = position * vocabulary
            let best = (0 ..< vocabulary).max { forcedFlat[base + $0] < forcedFlat[base + $1] }
            if best == Int(referenceContinuation[step]) { agreements += 1 }
        }
        print("VALIDATION gguf-lm teacher-forced continuation: \(agreements)/\(referenceContinuation.count) agree")
        // Quantized weights and two dequantization implementations flip an occasional near-tie, so this
        // is a strong-majority check rather than an exact one; the logit cosine above is the tight bound.
        XCTAssertGreaterThanOrEqual(agreements, referenceContinuation.count - 2,
                                    "teacher-forced, the port predicts the reference's continuation")

        var options = NFKMLXGenerationOptions()
        options.maxTokens = 1
        let firstToken = net.generate(prompt: tokens.map(Int.init), options: options)
        XCTAssertEqual(firstToken.first, Int(referenceContinuation[0]), "the first greedy token matches")

        // The rebuilt tokenizer reproduces the reference's ids from the shared text (the reference
        // prepends its bos token, which the encoder does not add).
        let encoded = try XCTUnwrap(tokenizer).encode("The capital of France is").map(\.intValue)
        XCTAssertEqual(encoded, Array(tokens.dropFirst().map(Int.init)), "the GGUF tokenizer matches the reference")
    }

    // Inside layer 0, sub-step by sub-step. The layer-level harness said layer 0 diverges while its
    // input is exact; this says which part of it.
    func testGemma4Layer0SubSteps() throws {
        try requireMLXRuntime()
        guard let probePath = config["IK_PROBE_GEMMA4_LAYER0"],
              let directory = config["IK_VAL_GEMMA4"] else { throw XCTSkip("set IK_PROBE_GEMMA4_LAYER0") }
        let probe = try loadArrays(url: URL(fileURLWithPath: probePath))
        let tokens = try XCTUnwrap(probe["tokens"]).asArray(Int32.self)

        let release = URL(fileURLWithPath: directory)
        let geometry = try NFKMLXGemmaLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXGemmaLanguage.makeNet(geometry)
        try NFKMLXGemmaLanguage.loadWeights(into: net, fromDirectory: release)

        let hiddenIn = try XCTUnwrap(probe["hidden_in"]).reshaped([1, tokens.count, geometry.hiddenSize])
        let layer = net.layers[0]

        func compare(_ label: String, _ mine: MLXArray, _ key: String) {
            guard let reference = probe[key] else { return }
            eval(mine)
            let a = mine.reshaped([-1]).asArray(Float.self).map(Double.init)
            let b = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard a.count == b.count else {
                print(String(format: "  %-16s SHAPE %@ vs %@", (label as NSString).utf8String!,
                             "\(mine.shape)", "\(reference.shape)"))
                return
            }
            print(String(format: "  %-16s cosine %.10f", (label as NSString).utf8String!, cosine(a, b)))
        }

        let normed = layer.inputNorm(hiddenIn)
        compare("input_norm", normed, "input_norm")

        let (attended, _, _) = layer.attention(normed, mask: nil, shared: nil)
        compare("attn_out", attended, "attn_out")

        let postAttn = layer.postAttentionNorm(attended)
        compare("post_attn_norm", postAttn, "post_attn_norm")

        let residual = hiddenIn + postAttn
        let mlp = layer.feedForward(layer.preFeedForwardNorm(residual))
        compare("mlp_out", mlp, "mlp_out")

        let lifted = residual + layer.postFeedForwardNorm(mlp)
        compare("ple_gate", try XCTUnwrap(layer.perLayerGate)(lifted), "ple_gate")
        print("VALIDATION isolation gemma4-layer0: sub-steps above")
    }

    // MARK: Qwen3.5 hybrid

    // The gated delta-rule recurrence, layer by layer, against transformers' own implementation.
    // Qwen3.5-4B is the smallest release of the family Qwen3.5 / 3.6 / 3.8 share, and the only one
    // that fits here — measuring it is what takes the hybrid decoder from built to verified.
    func testQwen3_5LayerByLayerAgainstTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3_5"], let directory = config["IK_VAL_QWEN3_5"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_5 and IK_VAL_QWEN3_5")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)

        let release = URL(fileURLWithPath: directory)
        let geometry = try NFKMLXHybridLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXHybridLanguage.makeNet(geometry)
        try NFKMLXHybridLanguage.loadWeights(into: net, fromDirectory: release)

        let ours = net.hiddenStates(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(ours)

        var firstBad: Int?
        var report = [String]()
        for index in 0 ..< ours.count {
            guard let reference = arrays["hidden.\(index)"] else { break }
            let mine = ours[index].reshaped([-1]).asArray(Float.self).map(Double.init)
            let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard mine.count == theirs.count else {
                report.append("  \(index): shape \(ours[index].shape) vs \(reference.shape)")
                firstBad = firstBad ?? index
                break
            }
            let similarity = cosine(mine, theirs)
            let kind = index == 0 ? "embedding"
                : "\(geometry.layerTypes[index - 1] == .fullAttention ? "full  " : "linear") \(index - 1)"
            report.append(String(format: "  %-12s cosine %.10f", (kind as NSString).utf8String!, similarity))
            if similarity < 0.9999 && firstBad == nil { firstBad = index }
        }
        print("VALIDATION isolation qwen3.5:\n" + report.joined(separator: "\n"))
        if let firstBad {
            print("VALIDATION isolation qwen3.5: FIRST DIVERGENCE at index \(firstBad)")
        } else {
            print("VALIDATION isolation qwen3.5: every layer matches")
        }
    }

    // Inside the first gated delta-rule layer, sub-step by sub-step.
    func testQwen3_5Layer0SubSteps() throws {
        try requireMLXRuntime()
        guard let probePath = config["IK_PROBE_QWEN3_5_LAYER0"],
              let directory = config["IK_VAL_QWEN3_5"] else { throw XCTSkip("set IK_PROBE_QWEN3_5_LAYER0") }
        let probe = try loadArrays(url: URL(fileURLWithPath: probePath))
        let tokens = try XCTUnwrap(probe["tokens"]).asArray(Int32.self)

        let release = URL(fileURLWithPath: directory)
        let geometry = try NFKMLXHybridLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXHybridLanguage.makeNet(geometry)
        try NFKMLXHybridLanguage.loadWeights(into: net, fromDirectory: release)

        let hiddenIn = try XCTUnwrap(probe["hidden_in"])
            .reshaped([1, tokens.count, geometry.hiddenSize])
        let block = net.model.layers[0]
        let linear = try XCTUnwrap(block.linearAttention)

        func compare(_ label: String, _ mine: MLXArray, _ key: String) {
            guard let reference = probe[key] else { print("  \(label): (not captured)"); return }
            eval(mine)
            let a = mine.reshaped([-1]).asArray(Float.self).map(Double.init)
            let b = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
            guard a.count == b.count else {
                print("  \(label): SHAPE \(mine.shape) vs \(reference.shape)"); return
            }
            print(String(format: "  %-16s cosine %.10f", (label as NSString).utf8String!, cosine(a, b)))
        }

        let normed = block.inputNorm(hiddenIn)
        compare("input_norm", normed, "input_norm")
        compare("qkv", linear.qkvProjection(normed), "qkv")
        compare("z", linear.gateProjection(normed), "z")
        compare("a", linear.decayProjection(normed), "a")
        compare("b", linear.writeProjection(normed), "b")
        compare("linear_attn_out", linear(normed), "linear_attn_out")
        print("VALIDATION isolation qwen3.5-layer0: sub-steps above")
    }

    // The hybrid decoder end to end, and its greedy continuation. The layer harness proves each stage;
    // this proves the logits and the tied output projection on top of them.
    func testQwen3_5MatchesTheReferenceLogits() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN3_5"], let directory = config["IK_VAL_QWEN3_5"] else {
            throw XCTSkip("set IK_PARITY_QWEN3_5 and IK_VAL_QWEN3_5")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        let release = URL(fileURLWithPath: directory)
        let geometry = try NFKMLXHybridLanguage.configuration(
            fromHuggingFace: release.appendingPathComponent("config.json"))
        let net = NFKMLXHybridLanguage.makeNet(geometry)
        try NFKMLXHybridLanguage.loadWeights(into: net, fromDirectory: release)

        let logits = net(MLXArray(tokens).reshaped([1, tokens.count]))
        eval(logits)
        let ours = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY qwen3.5-4b: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the hybrid decoder matches the reference")

        let vocabulary = referenceLogits.shape[1]
        for position in 0 ..< referenceLogits.shape[0] {
            let base = position * vocabulary
            let ourBest = (0 ..< vocabulary).max { ours[base + $0] < ours[base + $1] }
            let theirBest = (0 ..< vocabulary).max { theirs[base + $0] < theirs[base + $1] }
            XCTAssertEqual(ourBest, theirBest, "position \(position) predicts the same token")
        }
    }

    // MARK: Qwen4-Exp

    // Qwen3.8-Flash-Next is 360 GB, so the architecture is measured at the size the oracle builds.
    // The seams are checked before the logits: a mismatch in the hyper-connections, the hashed n-gram
    // lookup, the indexer, or one branch localizes to that mechanism instead of to the stack.
    func testQwen4ExpMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN4_EXP"] else { throw XCTSkip("set IK_PARITY_QWEN4_EXP") }
        try qwen4ExpParity(path: path, configuration: .tiny)
    }

    // The same measurement with the indexer widened to eight heads (`IK_QWEN4_INDEXER_HEADS=8
    // run_reference.py qwen4_exp`, `IK_PARITY_QWEN4_EXP_HEADS8`). At two heads a quarter of the
    // query/block scores rectify to exactly zero and tie, and which tied block `torch.topk` keeps is not
    // a rule, so a matching selection there proves little. At eight a tie needs all eight at zero.
    func testQwen4ExpWithADeterminedIndexerMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_QWEN4_EXP_HEADS8"] else { throw XCTSkip("set IK_PARITY_QWEN4_EXP_HEADS8") }
        var configuration = NFKMLXQwen4ExpConfiguration.tiny
        configuration.indexerHeadCount = 8
        try qwen4ExpParity(path: path, configuration: configuration)
    }

    private func qwen4ExpParity(path: String, configuration: NFKMLXQwen4ExpConfiguration) throws {
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self)
        let referenceLogits = try XCTUnwrap(arrays["output"])

        let net = NFKMLXQwen4Exp.makeNet(configuration)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::") else { return nil }
            let name = String(key.dropFirst(3))
            guard !NFKMLXQwen4Exp.isDropped(key: name) else { return nil }
            return NFKMLXQwen4Exp.adapted(key: name, value: value)
        }
        try NFKMLXWeights.apply(weights, to: net)

        let ids = MLXArray(tokens).reshaped([1, tokens.count])
        let rows = [tokens.map { Int($0) }]

        // The hash tables are derived from the configuration rather than read; the release ships them
        // as buffers, so the derivation is held to the reference's own values.
        let ple = try XCTUnwrap(net.model.languageModel.layers[0].ple)
        let recordedMultipliers = try XCTUnwrap(arrays["w::model.language_model.layers.0.ple.ple_embedding.layer_multipliers"])
        XCTAssertEqual(ple.embedding.multipliers, recordedMultipliers.asArray(Int64.self),
                       "the SplitMix64 hash multipliers match the release's own")
        let recordedSizes = try XCTUnwrap(arrays["w::model.language_model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes"])
        XCTAssertEqual(ple.embedding.headVocabularySizes, recordedSizes.asArray(Int64.self).map(Int.init),
                       "each head's prime vocabulary size matches")
        let recordedOffsets = try XCTUnwrap(arrays["w::model.language_model.layers.0.ple.ple_embedding.ngram_heads_offsets"])
        XCTAssertEqual(ple.embedding.headOffsets, recordedOffsets.asArray(Int64.self).map(Int.init),
                       "the heads' offsets into the one table match")

        let ngramIndices = ple.embedding.indices(tokens: rows)
        eval(ngramIndices)
        let referenceIndices = try XCTUnwrap(arrays["seam.ngram_ids"])
        XCTAssertEqual(ngramIndices[0].asArray(Int32.self), referenceIndices.asArray(Int32.self),
                       "the hashed n-gram rows match, end-of-sequence boundaries included")

        func compare(_ name: String, _ mine: MLXArray, _ key: String, floor: Double = 0.9999) {
            guard let reference = arrays[key] else { return XCTFail("the record has no \(key)") }
            eval(mine)
            let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("SEAM qwen4-exp \(name): cosine \(similarity)")
            XCTAssertGreaterThan(similarity, floor, "\(name) matches the reference")
        }

        compare("ngram features", ple.embedding(ngramIndices), "seam.ngram_features")

        let embedded = net.model.languageModel.embedTokens(ids)
        let hyper = concatenated(Array(repeating: embedded, count: 3), axis: -1)
        compare("ple", ple(hyper, indices: ngramIndices), "seam.ple")

        let layer0 = net.model.languageModel.layers[0]
        let afterPLE = hyper + ple(hyper, indices: ngramIndices)
        let (read, shares) = layer0.attentionResidual(afterPLE)
        compare("hyper-connection read", read, "seam.hc_read")
        compare("hyper-connection shares", try XCTUnwrap(shares), "seam.hc_shares")
        let recurrence = try XCTUnwrap(layer0.linearAttention)(read)
        compare("linear attention", recurrence, "seam.linear_attn")
        let writeShares = try XCTUnwrap(shares)
        let branched = afterPLE + (recurrence.expandedDimensions(axis: -2)
            * writeShares.expandedDimensions(axis: -1)).reshaped([1, tokens.count, -1])
        compare("mixture of experts", layer0.feedForward(layer0.feedForwardResidual(branched).read),
                "seam.moe")

        // The indexer decides what the one sparse layer may see, before any projection runs.
        let positions = broadcast(MLXArray((0 ..< tokens.count).map { Int32($0) }).reshaped([1, 1, tokens.count]),
                                  to: [3, 1, tokens.count])
        let (cosTable, sinTable) = net.rotaryTable(positions: positions)
        let states = net.hiddenStates(ids)
        let sparse = net.model.languageModel.layers[3]
        let selected = try XCTUnwrap(sparse.attention).indexer(
            sparse.attentionResidual(states[3]).read, cos: cosTable, sin: sinTable)
        eval(selected)
        let referenceMask = try XCTUnwrap(arrays["seam.indexer_mask"]).reshaped([tokens.count, tokens.count])
        XCTAssertEqual(selected[0].asType(.int32).asArray(Int32.self),
                       referenceMask.asType(.int32).asArray(Int32.self),
                       "the indexer selects the same tokens")

        let queryPosition = MLXArray((0 ..< tokens.count).map { Int32($0) }).reshaped([tokens.count, 1])
        let keyPosition = MLXArray((0 ..< tokens.count).map { Int32($0) }).reshaped([1, tokens.count])
        let causal = (keyPosition .<= queryPosition).reshaped([1, 1, tokens.count, tokens.count])
        compare("sparse attention",
                try XCTUnwrap(sparse.attention)(sparse.attentionResidual(states[3]).read,
                                                cos: cosTable, sin: sinTable, mask: causal),
                "seam.attn")

        for (index, state) in states.enumerated() {
            compare("hidden \(index)", state[0], "hidden.\(index)")
        }

        let logits = net(ids)
        eval(logits)
        let ours = logits[0].reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, theirs)
        print("VALIDATION PARITY qwen4-exp: logit cosine \(similarity)")
        XCTAssertGreaterThan(similarity, 0.9999, "the Qwen4-Exp decoder matches the reference")

        let vocabulary = referenceLogits.shape[1]
        for position in 0 ..< referenceLogits.shape[0] {
            let base = position * vocabulary
            let ourBest = (0 ..< vocabulary).max { ours[base + $0] < ours[base + $1] }
            let theirBest = (0 ..< vocabulary).max { theirs[base + $0] < theirs[base + $1] }
            XCTAssertEqual(ourBest, theirBest, "position \(position) predicts the same token")
        }
    }

    // MARK: SAM

    // The encoder's neck output is the seam between SAM's ViT and its mask decoder. The reference record
    // uses a 1024×1024 plate, so `ResizeLongestSide` and the square padding are identities on both sides
    // and a mismatch here localizes to the ViT itself.
    func testSAMEncoderMatchesTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("sam-vit-b")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_SAM_ENCODER")
        let net = NFKMLXSAM.makeNet(.vitB)
        try NFKMLXSAM.loadWeights(into: net, from: weights("IK_VAL_SAM"))

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let mean = MLXArray([Float(123.675), 116.28, 103.53])
        let standardDeviation = MLXArray([Float(58.395), 57.12, 57.375])
        let prepared = (inputTensor.reshaped([1, height, width, 3]) * 255 - mean) / standardDeviation
        let features = net.imageEncoder(prepared)               // [1, 64, 64, 256]
        eval(features)

        let ours = features.reshaped([64 * 64 * 256]).asArray(Float.self).map(Double.init)
        let reference = referenceOutput.reshaped([64 * 64 * 256]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, reference)
        print("VALIDATION PARITY sam-encoder: cosine \(similarity) over \(ours.count) values")
        XCTAssertGreaterThan(similarity, 0.99, "the ViT image encoder matches the reference")
    }

    // The full pipeline: encoder → prompt encoder → mask decoder, against the official predictor's mask
    // probabilities for the same plate and the same click point (w/2, h/3).
    func testSAMMaskMatchesTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("sam-vit-b")
        try requireMLXRuntime()
        let (inputTensor, referenceOutput) = try record("IK_PARITY_SAM_MASK")
        let net = NFKMLXSAM.makeNet(.vitB)
        try NFKMLXSAM.loadWeights(into: net, from: weights("IK_VAL_SAM"))

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let mean = MLXArray([Float(123.675), 116.28, 103.53])
        let standardDeviation = MLXArray([Float(58.395), 57.12, 57.375])
        let prepared = (inputTensor.reshaped([1, height, width, 3]) * 255 - mean) / standardDeviation
        let mask = net.segment(prepared, pointX: 0.5, pointY: 1.0 / 3.0)   // [1, m, m, 1] probabilities
        eval(mask)

        // The reference mask is full resolution; ours is the decoder's native grid. Compare at ours.
        let side = mask.shape[1]
        let reference = NFKMLXResample.resizeBilinear(
            referenceOutput.reshaped([1, height, width, 1]), height: side, width: side)
        let ours = mask.reshaped([side * side]).asArray(Float.self).map(Double.init)
        let referenceValues = reference.reshaped([side * side]).asArray(Float.self).map(Double.init)
        let similarity = cosine(ours, referenceValues)
        let agreement = zip(ours, referenceValues).filter { ($0 > 0.5) == ($1 > 0.5) }.count
        let agreementFraction = Double(agreement) / Double(ours.count)
        print("VALIDATION PARITY sam-mask: cosine \(similarity), binary agreement \(agreementFraction)")
        XCTAssertGreaterThan(agreementFraction, 0.95, "the predicted mask matches the reference predictor")
    }

    // Diagnostic, not an assertion: prints the pairwise cosine matrix between our four raw mask-token
    // logits and the reference's, plus both IoU vectors. A permutation shows up off-diagonal, an
    // inversion as a negative cosine, a genuine decoder divergence as small values everywhere.
    func testSAMDecoderTokenMatrixAgainstTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("sam-vit-b")
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SAM_DECODER"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SAM_DECODER to a sam_decoder record")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let inputTensor = try XCTUnwrap(arrays["input_image"])
        let referenceMasks = try XCTUnwrap(arrays["output"])    // [4, 256, 256] logits
        let referenceScores = try XCTUnwrap(arrays["scores"])   // [4]

        let net = NFKMLXSAM.makeNet(.vitB)
        try NFKMLXSAM.loadWeights(into: net, from: weights("IK_VAL_SAM"))

        let (height, width) = (inputTensor.shape[0], inputTensor.shape[1])
        let mean = MLXArray([Float(123.675), 116.28, 103.53])
        let standardDeviation = MLXArray([Float(58.395), 57.12, 57.375])
        let prepared = (inputTensor.reshaped([1, height, width, 3]) * 255 - mean) / standardDeviation

        let embedding = net.imageEncoder(prepared)
        let grid = embedding.shape[1]
        let imagePE = net.promptEncoder.positionEncoding.grid(grid, grid)
        let sparse = net.promptEncoder.sparse(pointX: 0.5, pointY: 1.0 / 3.0, positive: true)
        let dense = net.promptEncoder.dense(grid: grid)
        let (masks, iou) = net.maskDecoder(embedding + dense, imagePE: imagePE, sparse: sparse)
        eval(masks, iou)

        let side = masks.shape[1]
        print("PARITY sam-decoder: ours [\(masks.shape)] iou \(iou.asArray(Float.self)); "
              + "reference scores \(referenceScores.asArray(Float.self))")
        let referenceSized = referenceMasks.shape[1] == side ? referenceMasks
            : NFKMLXResample.resizeBilinear(referenceMasks.reshaped([4, referenceMasks.shape[1], referenceMasks.shape[2], 1]),
                                            height: side, width: side).reshaped([4, side, side])
        for ourToken in 0 ..< 4 {
            var row = [String]()
            let a = masks[0..., 0..., 0..., ourToken ..< (ourToken + 1)]
                .reshaped([side * side]).asArray(Float.self).map(Double.init)
            for referenceToken in 0 ..< 4 {
                let b = referenceSized[referenceToken].reshaped([side * side]).asArray(Float.self).map(Double.init)
                row.append(String(format: "%+.3f", cosine(a, b)))
            }
            print("PARITY sam-decoder token \(ourToken) vs reference: [\(row.joined(separator: ", "))]")
        }
    }

    // MARK: - Zero-DCE training losses

    /// The four zero-reference losses against the reference implementation.
    ///
    /// The record carries the enhanced image and the curve maps the reference scored, so both sides
    /// score identical tensors and a mismatch can only come from the loss arithmetic. Fine-tuning is
    /// the one path where a wrong loss is invisible in the output: a model trained against a subtly
    /// different objective still produces plausible images, just not the ones the method describes.
    ///
    /// `python run_reference.py zero_dce_losses out/zero-dce-losses.safetensors --size 64`
    func testZeroDCETrainingLossesMatchTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_ZERO_DCE_LOSSES"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_ZERO_DCE_LOSSES to a record from run_reference.py zero_dce_losses")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard let original = arrays["input_image"], let enhanced = arrays["enhanced"],
              let curveMaps = arrays["curve_maps"], let reference = arrays["output"] else {
            throw NFKMLXError.noOutput
        }

        let batchedOriginal = original.expandedDimensions(axis: 0)
        let batchedEnhanced = enhanced.expandedDimensions(axis: 0)
        let ours = [
            NFKMLXZeroDCELoss.exposure(batchedEnhanced),
            NFKMLXZeroDCELoss.colorConstancy(batchedEnhanced),
            NFKMLXZeroDCELoss.illuminationSmoothness(curveMaps.expandedDimensions(axis: 0)),
            NFKMLXZeroDCELoss.spatialConsistency(batchedEnhanced, original: batchedOriginal),
        ].map { $0.item(Float.self) }

        let expected = reference.asArray(Float.self)
        let names = ["exposure", "color-constancy", "illumination-smoothness", "spatial-consistency"]
        for (index, name) in names.enumerated() {
            print("PARITY zero-dce \(name): ours \(ours[index]), reference \(expected[index])")
            // Relative tolerance: the losses span four orders of magnitude, so one absolute bound
            // would be vacuous for the largest and unmeetable for the smallest.
            let tolerance = max(abs(expected[index]) * 1e-4, 1e-7)
            XCTAssertEqual(ours[index], expected[index], accuracy: tolerance, name)
        }
    }

    /// SegFormer's segmentation loss against the reference.
    ///
    /// The record carries the logits and labels the reference scored, so the network is factored out
    /// and a mismatch can only be the upsample or the cross-entropy. The upsample is the part worth
    /// pinning: downsampling the labels instead would be cheaper, would still train, and would quietly
    /// discard the thin structures segmentation is judged on.
    ///
    /// `python run_reference.py segformer_loss out/segformer-loss.safetensors --size 64`
    func testSegFormerTrainingLossMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SEGFORMER_LOSS"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SEGFORMER_LOSS to a record from run_reference.py segformer_loss")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard let logits = arrays["logits"], let labels = arrays["labels"],
              let reference = arrays["output"] else {
            throw NFKMLXError.noOutput
        }

        let ours = NFKMLXSegFormerObjective()
            .loss(logits: logits.expandedDimensions(axis: 0), labels: labels)
            .item(Float.self)
        let expected = reference.item(Float.self)
        print("PARITY segformer-loss: ours \(ours), reference \(expected)")
        XCTAssertEqual(ours, expected, accuracy: max(abs(expected) * 1e-4, 1e-7))
    }

    // GTCRN's objective against the repo's own `HybridLoss` module, on spectrograms of the same clean
    // and noisy clips. The waveforms are a seam: they isolate the differentiable inverse STFT the SI-SNR
    // term runs through.
    func testGTCRNTrainingLossMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_GTCRN_LOSS"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_GTCRN_LOSS to a record from run_reference.py gtcrn_loss")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard let predicted = arrays["predicted"], let target = arrays["target"],
              let predictedWaveform = arrays["predicted_waveform"], let reference = arrays["output"] else {
            throw NFKMLXError.noOutput
        }
        // [F, T, 2] → real and imaginary [1, F, T], the network's layout.
        func split(_ spectrum: MLXArray) -> (real: MLXArray, imaginary: MLXArray) {
            (spectrum[0..., 0..., 0].expandedDimensions(axis: 0), spectrum[0..., 0..., 1].expandedDimensions(axis: 0))
        }
        let objective = NFKMLXGTCRNObjective()
        let waveform = NFKGTCRNSynthesis.waveform(real: split(predicted).real, imaginary: split(predicted).imaginary)
        let waveformCosine = cosine(waveform.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    predictedWaveform.reshaped([-1]).asArray(Float.self).map(Double.init))
        let terms = objective.components(predicted: split(predicted), target: split(target))
        let ours = objective.loss(predicted: split(predicted), target: split(target)).item(Float.self)
        let expected = reference.item(Float.self)
        print("PARITY gtcrn-loss: ours \(ours), reference \(expected); waveform cosine \(waveformCosine); "
              + "real \(terms.real.item(Float.self)) vs \(arrays["real_term"]?.item(Float.self) ?? .nan), "
              + "imaginary \(terms.imaginary.item(Float.self)) vs \(arrays["imag_term"]?.item(Float.self) ?? .nan), "
              + "magnitude \(terms.magnitude.item(Float.self)) vs \(arrays["magnitude_term"]?.item(Float.self) ?? .nan)")
        XCTAssertGreaterThan(waveformCosine, 0.99999)
        XCTAssertEqual(ours, expected, accuracy: max(abs(expected) * 1e-4, 1e-6))
    }

    // NU-Wave 2's objective against `NuWave2.common_step` on the released weights: the recorded clip,
    // narrow-band input, band, diffusion time, and noise draw go through the same noising and the same
    // network, and the L1 between the predicted and the drawn noise is compared. The noise estimate is a
    // seam, so a disagreement says whether it is the network or the schedule.
    func testNUWave2TrainingLossMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_NUWAVE2_LOSS"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_NUWAVE2_LOSS to a record from run_reference.py nuwave2_loss")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        guard let audio = arrays["waveform"], let narrowband = arrays["waveform_low"], let band = arrays["band"],
              let time = arrays["time"], let noise = arrays["noise"], let estimate = arrays["estimate"],
              let logSNR = arrays["logsnr"], let reference = arrays["output"] else {
            throw NFKMLXError.noOutput
        }
        let net = try NFKMLXNUWave2.network(weightsURL: weights("IK_VAL_NUWAVE2"))
        let objective = NFKMLXNUWave2Objective()
        let batch = { (x: MLXArray) in x.expandedDimensions(axis: 0) }
        let ours = objective.loss(net, audio: batch(audio), narrowband: batch(narrowband), band: batch(band),
                                  time: time, noise: batch(noise)).item(Float.self)
        let ourLogSNR = objective.logSNR(time: time, configuration: net.configuration).item(Float.self)

        let c = net.configuration
        let alpha = sigmoid(MLXArray(ourLogSNR)).sqrt(), sigma = sigmoid(MLXArray(-ourLogSNR)).sqrt()
        let level = MLXArray([(c.logSNRMaximum - ourLogSNR) / (c.logSNRMaximum - c.logSNRMinimum)])
        let ourEstimate = net(batch(alpha * audio + sigma * noise), narrowband: batch(narrowband),
                              band: batch(band), level: level)
        let estimateCosine = cosine(ourEstimate.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    estimate.asArray(Float.self).map(Double.init))
        let expected = reference.item(Float.self)
        print("PARITY nuwave2-loss: ours \(ours), reference \(expected); logSNR \(ourLogSNR) vs "
              + "\(logSNR.item(Float.self)); noise estimate cosine \(estimateCosine)")
        XCTAssertEqual(ourLogSNR, logSNR.item(Float.self), accuracy: 1e-4)
        XCTAssertGreaterThan(estimateCosine, 0.9999)
        XCTAssertEqual(ours, expected, accuracy: max(abs(expected) * 1e-3, 1e-6))
    }

    // All-In-One's training path against the authors' own sources: the frame targets a fixed
    // annotation becomes, `compute_losses` on seeded logits, and twelve steps of timm's RAdam from
    // recorded gradients (the first five below the rectification threshold, the rest above it).
    func testAllInOneTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_ALLIN1_TRAINING"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_ALLIN1_TRAINING to a record from run_reference.py allin1_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let labels = NFKMLXAllInOneConfiguration.harmonix.labels
        let frames = try array("widen_true_beat").dim(0)
        let targets = try NFKMLXAllInOneTargets(
            beatTimes: try array("beat_times").asArray(Float.self).map(Double.init),
            downbeatTimes: try array("downbeat_times").asArray(Float.self).map(Double.init),
            sectionBoundaries: try array("section_times").asArray(Float.self).map(Double.init),
            sectionLabels: try array("section_labels").asArray(Int32.self).map { labels[Int($0)] },
            frameCount: frames)
        XCTAssertEqual(targets.beat.reshaped([-1]).asArray(Float.self), try array("widen_true_beat").asArray(Float.self))
        XCTAssertEqual(targets.downbeat.reshaped([-1]).asArray(Float.self), try array("widen_true_downbeat").asArray(Float.self))
        XCTAssertEqual(targets.section.reshaped([-1]).asArray(Float.self), try array("widen_true_section").asArray(Float.self))
        XCTAssertEqual(targets.function.reshaped([-1]).asArray(Int32.self), try array("true_function").asArray(Int32.self))

        let logits = NFKMLXAllInOneLogits(beat: try array("logits_beat").expandedDimensions(axis: 0),
                                          downbeat: try array("logits_downbeat").expandedDimensions(axis: 0),
                                          section: try array("logits_section").expandedDimensions(axis: 0),
                                          function: try array("logits_function").expandedDimensions(axis: 0))
        let objective = NFKMLXAllInOneObjective()
        let terms = objective.components(logits, targets: targets)
        let ours = objective.loss(logits, targets: targets).item(Float.self)
        let expected = try array("output").item(Float.self)
        print("PARITY allin1-loss: ours \(ours), reference \(expected); beat \(terms.beat.item(Float.self)) vs "
              + "\(try array("loss_beat").item(Float.self)), downbeat \(terms.downbeat.item(Float.self)) vs "
              + "\(try array("loss_downbeat").item(Float.self)), section \(terms.section.item(Float.self)) vs "
              + "\(try array("loss_section").item(Float.self)), function \(terms.function.item(Float.self)) vs "
              + "\(try array("loss_function").item(Float.self))")
        XCTAssertEqual(ours, expected, accuracy: max(abs(expected) * 1e-5, 1e-7))

        final class Pair: Module {
            @ParameterInfo(key: "weight") var weight: MLXArray
            @ParameterInfo(key: "bias") var bias: MLXArray
            init(weight: MLXArray, bias: MLXArray) {
                _weight.wrappedValue = weight
                _bias.wrappedValue = bias
            }
        }
        let pair = Pair(weight: try array("radam_weight_start"), bias: try array("radam_bias_start"))
        let optimizer = NFKMLXReferenceOptimizers.rAdam(learningRate: try array("radam_rate").item(Float.self),
                                                        weightDecay: try array("radam_weight_decay").item(Float.self))
        var worst: Float = 0
        for step in 0 ..< 12 {
            let gradients = ModuleParameters.unflattened([("weight", try array("radam_weight_grad_\(step)")),
                                                          ("bias", try array("radam_bias_grad_\(step)"))])
            optimizer.update(model: pair, gradients: gradients)
            eval(pair.weight, pair.bias)
            let expectedWeight = try array("radam_weight_\(step)"), expectedBias = try array("radam_bias_\(step)")
            worst = max(worst, abs(pair.weight - expectedWeight).max().item(Float.self),
                        abs(pair.bias - expectedBias).max().item(Float.self))
        }
        print("PARITY allin1-radam: worst parameter difference over 12 steps \(worst)")
        XCTAssertLessThan(worst, 1e-6)
    }

    // MarbleNet's objective and schedule against the release: NeMo's masked cross-entropy on the
    // release's own logits and on ours for the same clip, and `PolynomialHoldDecayAnnealing` as the
    // release configures it over a 40-step run.
    func testVADTrainingMatchesTheRelease() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_VAD_TRAINING"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_VAD_TRAINING to a record from run_reference.py vad_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let referenceLogits = try array("logits").expandedDimensions(axis: 0)
        let labels = try array("labels").expandedDimensions(axis: 0)
        let mask = try array("mask").expandedDimensions(axis: 0)
        let expected = try array("output").item(Float.self)
        let objective = NFKMLXVADObjective()
        let onTheirs = objective.loss(logits: referenceLogits, labels: labels, mask: mask).item(Float.self)

        let net = try NFKMLXVAD.network(weightsURL: weights("IK_VAL_VAD"))
        let (ourMel, validFrames) = net.frontEnd.logMelAndLength(try array("waveform").asArray(Float.self))
        let ourLogits = net.logits(ourMel, validFrames: validFrames)
        // Seams: the mel, and where along the clip the logits part ways.
        if let features = arrays["features"] {
            let melCosine = cosine(ourMel.reshaped([-1]).asArray(Float.self).map(Double.init),
                                   features.reshaped([-1]).asArray(Float.self).map(Double.init))
            let perFrame = abs(ourLogits[0] - referenceLogits[0]).max(axis: -1).asArray(Float.self)
            let worst = perFrame.indices.max { perFrame[$0] < perFrame[$1] } ?? 0
            let interior = perFrame.dropLast(max(1, perFrame.count / 5)).max() ?? 0
            print("SEAM vad-training: mel shape \(ourMel.shape) vs \(features.shape), mel cosine \(melCosine); "
                  + "valid mel frames ours \(validFrames), reference \(arrays["feature_length"]?.item(Int32.self) ?? -1); logit frames "
                  + "\(perFrame.count), worst frame \(worst) at \(perFrame[worst]), worst in the first 80% \(interior); "
                  + "last five \(Array(perFrame.suffix(5)))")
        }
        let logitCosine = cosine(ourLogits.reshaped([-1]).asArray(Float.self).map(Double.init),
                                 referenceLogits.reshaped([-1]).asArray(Float.self).map(Double.init))
        let onOurs = objective.loss(logits: ourLogits, labels: labels, mask: mask).item(Float.self)

        let schedule = NFKMLXLearningRateSchedule.nemoPolynomialHoldDecay(steps: 40, warmupRatio: 0.05, holdRatio: 0.15,
                                                                          power: 2, minimumScale: 1e-8 / 0.01)
        let rates = try array("schedule").asArray(Float.self)
        let worstRate = rates.indices.map { abs(schedule.multiplier($0) - rates[$0]) }.max() ?? .infinity
        print("PARITY vad-training: loss on the reference logits \(onTheirs), on ours \(onOurs), reference \(expected); "
              + "logit cosine \(logitCosine); worst schedule difference over \(rates.count) steps \(worstRate); "
              + "optimizer \(try array("optimizer").asArray(Float.self))")
        XCTAssertEqual(onTheirs, expected, accuracy: max(abs(expected) * 1e-5, 1e-7))
        XCTAssertEqual(onOurs, expected, accuracy: max(abs(expected) * 1e-3, 1e-6))
        XCTAssertLessThan(worstRate, 1e-6)
        XCTAssertEqual(try array("optimizer").asArray(Float.self), [0.01, 0.9, 0.001])
    }

    // MARK: Head-retarget recipes

    /// How one run's change to a parameter compares with the reference's, from the same starting value:
    /// the cosine between the two changes and the ratio of their norms. An absolute difference of the
    /// final values is dominated by the weights the run barely moved; a wrong rate multiple or a
    /// misplaced weight decay shows in the ratio.
    private func updateAgreement(before: MLXArray, after: MLXArray, referenceAfter: MLXArray) -> (cosine: Double, ratio: Double) {
        let ours = (after - before).reshaped([-1]).asArray(Float.self).map(Double.init)
        let theirs = (referenceAfter - before).reshaped([-1]).asArray(Float.self).map(Double.init)
        let norm = { (values: [Double]) in values.reduce(0) { $0 + $1 * $1 }.squareRoot() }
        return (cosine(ours, theirs), norm(ours) / norm(theirs))
    }

    /// A snapshot that survives the next update: `update(parameters:)` repoints a module's own arrays,
    /// so a plain reference would read the post-step values.
    private func snapshot(_ module: Module) -> [String: MLXArray] {
        let copies = Dictionary(uniqueKeysWithValues: module.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(copies.values))
        return copies
    }

    // Silero VAD's decoder fine-tune against snakers4's own `tuning/` (v6.2.1): the chunk targets its
    // dataset builds from the same spans, the decoder's probabilities, the masked binary cross-entropy,
    // and the decoder after two Adam steps, where the folded LSTM bias must move as the reference's pair
    // of biases moves together.
    //
    // `python run_reference.py silero_vad_training out/silero-vad-training.safetensors` (IK_SILERO_SRC)
    func testSileroVADTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SILERO_VAD_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SILERO_VAD_TRAINING to a record from run_reference.py silero_vad_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let waveform = try array("waveform").asArray(Float.self)
        let targets = NFKMLXSileroVAD.chunkTargets(speech: [(0.112, 0.43), (0.55, 0.7)], sampleCount: waveform.count)
        XCTAssertEqual(targets.labels, try array("labels").asArray(Float.self), "the chunk labels")
        XCTAssertEqual(targets.mask, try array("mask").asArray(Float.self), "the noise-weighted mask")

        let net = try NFKMLXSileroVAD.network(weightsURL: weights("IK_VAL_SILERO_VAD"))
        net.encoder.freeze()
        let input = NFKMLXSileroVADNet.chunkedInput(waveform, net.configuration)
        let labels = MLXArray(targets.labels), mask = MLXArray(targets.mask)
        let objective = NFKMLXSileroVADObjective()
        let probabilityDifference = abs(net.decoder(net.encoder(input)) - (try array("probabilities")))
            .max().item(Float.self)

        let before = snapshot(net.decoder)
        let optimizer = NFKMLXSileroVAD.referenceOptimizer(for: net)
        let lossAndGradient = valueAndGrad(model: net) { net, _ in
            [objective.loss(probabilities: net.decoder(net.encoder(input)), labels: labels, mask: mask)]
        }
        var losses = [Float]()
        for step in 0 ..< 3 {
            let (values, gradients) = lossAndGradient(net, [])
            losses.append(values[0].item(Float.self))
            guard step < 2 else { break }
            optimizer.update(model: net, gradients: gradients)
            eval(net)
        }
        let after = Dictionary(uniqueKeysWithValues: net.decoder.parameters().flattened())
        let expectedLosses = try array("losses").asArray(Float.self)
        print("PARITY silero-vad-training: probabilities worst \(probabilityDifference); losses ours \(losses), "
              + "reference \(expectedLosses)")
        XCTAssertLessThan(probabilityDifference, 1e-5)
        for (ours, theirs) in zip(losses, expectedLosses) {
            XCTAssertEqual(ours, theirs, accuracy: max(abs(theirs) * 1e-4, 1e-6))
        }
        for (name, reference) in [("rnn.Wx", "rnn.weight_ih"), ("rnn.Wh", "rnn.weight_hh"), ("rnn.bias", "rnn.bias"),
                                  ("final.weight", "final.weight"), ("final.bias", "final.bias")] {
            let start = try XCTUnwrap(before[name], name)
            let agreement = updateAgreement(before: start, after: try XCTUnwrap(after[name], name),
                                            referenceAfter: try array(reference).reshaped(start.shape))
            print("PARITY silero-vad-training: \(name) update cosine \(agreement.cosine), norm ratio \(agreement.ratio)")
            XCTAssertGreaterThan(agreement.cosine, 0.9999, name)
            XCTAssertEqual(agreement.ratio, 1, accuracy: 1e-3, name)
        }
    }

    // PANNs' transfer recipe against qiuqiangkong/audioset_tagging_cnn (d2f4b8c): a fresh five-class
    // classifier over the frozen Cnn14, scored by `clip_bce` and stepped three times by torch's Adam with
    // AMSGrad.
    //
    // `/usr/bin/python3 run_reference.py audio_tagger_training out/audio-tagger-training.safetensors
    //  --checkpoint Cnn14_mAP=0.431.pth` (IK_PANNS_SRC)
    func testAudioTaggerTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_AUDIO_TAGGER_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_AUDIO_TAGGER_TRAINING to a record from run_reference.py audio_tagger_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        var configuration = NFKMLXAudioTaggerConfiguration.panns
        configuration.classCount = 5
        let net = try NFKMLXAudioTagger.network(weightsURL: weights("IK_VAL_AUDIOTAGGER"), configuration: configuration)
        net.update(parameters: ModuleParameters.unflattened([("fc_audioset.weight", try array("initial.weight") * 1),
                                                             ("fc_audioset.bias", try array("initial.bias") * 1)]))
        net.freeze()
        net.classifier.unfreeze()

        let mel = net.frontEnd.logMel(try array("waveform").asArray(Float.self))
        let embeddingCosine = cosine(net.embedding(mel).reshaped([-1]).asArray(Float.self).map(Double.init),
                                     try array("embedding").asArray(Float.self).map(Double.init))
        let targets = try array("targets").reshaped([1, 5])
        let objective = NFKMLXAudioTaggerObjective()
        let before = snapshot(net.classifier)
        let optimizer = NFKMLXAMSGrad(learningRate: 1e-3)
        let lossAndGradient = valueAndGrad(model: net) { net, _ in [objective.loss(logits: net.logits(mel), targets: targets)] }
        var losses = [Float]()
        for step in 0 ..< 4 {
            let (values, gradients) = lossAndGradient(net, [])
            losses.append(values[0].item(Float.self))
            guard step < 3 else { break }
            optimizer.update(model: net, gradients: gradients)
            eval(net)
        }
        let expectedLosses = try array("losses").asArray(Float.self)
        print("PARITY audio-tagger-training: embedding cosine \(embeddingCosine); losses ours \(losses), "
              + "reference \(expectedLosses)")
        XCTAssertGreaterThan(embeddingCosine, 0.99999)
        for (ours, theirs) in zip(losses, expectedLosses) {
            XCTAssertEqual(ours, theirs, accuracy: max(abs(theirs) * 1e-4, 1e-6))
        }
        for name in ["weight", "bias"] {
            let start = try XCTUnwrap(before[name], name)
            let agreement = updateAgreement(before: start, after: name == "weight" ? net.classifier.weight : try XCTUnwrap(net.classifier.bias),
                                            referenceAfter: try array("final.\(name)"))
            print("PARITY audio-tagger-training: \(name) update cosine \(agreement.cosine), norm ratio \(agreement.ratio)")
            XCTAssertGreaterThan(agreement.cosine, 0.9999, name)
            XCTAssertEqual(agreement.ratio, 1, accuracy: 1e-3, name)
        }
    }

    // DeepLabV3's criterion and schedule against torchvision's own `references/segmentation` (v0.23.0),
    // on the logits it scored: both heads upsampled to the labels, label 255 ignored, the auxiliary term
    // at half weight; and `PolynomialLR` over a 40-step run.
    //
    // `python run_reference.py deeplab_loss out/deeplab-loss.safetensors --size 64`
    // (IK_TORCHVISION_SEGMENTATION_SRC)
    func testDeepLabTrainingLossMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DEEPLAB_LOSS"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DEEPLAB_LOSS to a record from run_reference.py deeplab_loss")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let objective = NFKMLXDeepLabObjective()
        let total = objective.loss(logits: try array("logits"), auxiliaryLogits: try array("auxiliary"),
                                   labels: try array("labels")).item(Float.self)
        let main = objective.loss(logits: try array("logits"), auxiliaryLogits: nil, labels: try array("labels"))
            .item(Float.self)
        let schedule = NFKMLXLearningRateSchedule.poly(steps: 40, power: 0.9)
        let rates = try array("schedule").asArray(Float.self)
        let worstRate = rates.indices.map { abs(schedule.multiplier($0) - rates[$0]) }.max() ?? .infinity
        let expected = try array("output").item(Float.self), expectedMain = try array("main_loss").item(Float.self)
        print("PARITY deeplab-loss: ours \(total) / main \(main), reference \(expected) / \(expectedMain); "
              + "worst schedule difference over \(rates.count) steps \(worstRate)")
        XCTAssertEqual(total, expected, accuracy: max(abs(expected) * 1e-5, 1e-7))
        XCTAssertEqual(main, expectedMain, accuracy: max(abs(expectedMain) * 1e-5, 1e-7))
        XCTAssertLessThan(worstRate, 1e-6)
    }

    // One DeepLabV3 training step on the released weights against torchvision's `train.py`: the loss
    // over both heads with every layer training, and the SGD update of a parameter from each group. Both
    // sides switch the two dropouts off and leave every batch normalization training.
    //
    // `python run_reference.py deeplab_training out/deeplab-training.safetensors --size 64
    //  --checkpoint deeplabv3_resnet50_coco-cd0a2569.pth` (IK_TORCHVISION_SEGMENTATION_SRC)
    func testDeepLabTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DEEPLAB_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DEEPLAB_TRAINING to a record from run_reference.py deeplab_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let net = try NFKMLXDeepLab.network(weightsURL: weights("IK_VAL_DEEPLAB"))
        net.train(true)
        // A dropout reads its own module's switch, and each batch normalization reads its own.
        net.aspp.train(false)
        for branch in net.aspp.convs + [net.aspp.pool, net.aspp.project] {
            branch.train(true)
        }
        net.auxiliary.train(false)
        net.auxiliary.conv.train(true)

        let images = NFKMLXDeepLabNet.normalized(try array("images")), labels = try array("labels")
        let objective = NFKMLXDeepLabObjective()
        let before = snapshot(net)
        let optimizer = NFKMLXDeepLab.referenceOptimizer(for: net)
        let (values, gradients) = valueAndGrad(model: net) { net, _ in
            let logits = net.trainingLogits(images)
            return [objective.loss(logits: logits.main, auxiliaryLogits: logits.auxiliary, labels: labels)]
        }(net, [])
        optimizer.update(model: net, gradients: gradients)
        eval(net)
        net.train(false)

        let loss = values[0].item(Float.self), expected = try array("output").item(Float.self)
        print("PARITY deeplab-training: loss ours \(loss), reference \(expected)")
        XCTAssertEqual(loss, expected, accuracy: max(abs(expected) * 1e-4, 1e-6))
        let after = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        let poolBranch = net.configuration.dilations.count + 1
        for (key, value) in arrays where key.hasPrefix("after.") {
            let name = NFKMLXDeepLab.remapReferenceKey(String(key.dropFirst("after.".count)), poolBranch: poolBranch)
            let reference = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            let agreement = updateAgreement(before: try XCTUnwrap(before[name], name),
                                            after: try XCTUnwrap(after[name], name), referenceAfter: reference)
            print("PARITY deeplab-training: \(name) update cosine \(agreement.cosine), norm ratio \(agreement.ratio)")
            // Four ReLU inputs, two in layer4 and two in the ASPP's 8×8 maps, lie within 1e-5 of zero, so a
            // float32 forward lands them on either side. That alone moves the ASPP's and the backbone's updates
            // by up to 1 − cos 3e-5 against the reference.
            XCTAssertGreaterThan(agreement.cosine, 0.999, name)
            XCTAssertEqual(agreement.ratio, 1, accuracy: 1e-2, name)
        }
    }

    // BiSeNet's OHEM loss and schedule against CoinCheung/BiSeNet (6b4b67a): three heads summed on
    // random logits, which takes the hard-pixel mean; confident logits, which take the top-n branch; and
    // `WarmupPolyLrScheduler` over a 1,500-step run.
    //
    // `python run_reference.py bisenet_loss out/bisenet-loss.safetensors --size 64` (IK_BISENET_SRC)
    func testBiSeNetTrainingLossMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_BISENET_LOSS"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_BISENET_LOSS to a record from run_reference.py bisenet_loss")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let objective = NFKMLXBiSeNetObjective()
        let labels = try array("labels")
        let total = objective.loss(logits: try array("logits.0"),
                                   auxiliaryLogits: [try array("logits.1"), try array("logits.2")],
                                   labels: labels).item(Float.self)
        let confident = objective.ohem(try array("confident"), labels).item(Float.self)
        let schedule = NFKMLXLearningRateSchedule.exponentialWarmupPoly(steps: 1500, power: 0.9, warmupSteps: 1000,
                                                                        warmupRatio: 0.1)
        let rates = try array("schedule").asArray(Float.self)
        let worstRate = rates.indices.map { abs(schedule.multiplier($0) - rates[$0]) }.max() ?? .infinity
        let expected = try array("output").item(Float.self), expectedConfident = try array("confident_loss").item(Float.self)
        print("PARITY bisenet-loss: ours \(total) / confident \(confident), reference \(expected) / "
              + "\(expectedConfident); worst schedule difference over \(rates.count) steps \(worstRate)")
        XCTAssertEqual(total, expected, accuracy: max(abs(expected) * 1e-5, 1e-7))
        XCTAssertEqual(confident, expectedConfident, accuracy: max(abs(expectedConfident) * 1e-5, 1e-7))
        XCTAssertLessThan(worstRate, 1e-6)
    }

    // One BiSeNet V1 training step on the released weights against CoinCheung's `train_amp.py`, run
    // through the shipped recipe end to end: every layer training, the OHEM loss on all three heads,
    // and the reference optimizer's four groups at the warm-up's first factor.
    //
    // `python run_reference.py bisenet_training out/bisenet-training.safetensors --size 64
    //  --checkpoint converted/bisenet.safetensors` (IK_BISENET_SRC; the released `.pth` reads the same)
    func testBiSeNetTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_BISENET_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_BISENET_TRAINING to a record from run_reference.py bisenet_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let net = try NFKMLXBiSeNet.network(weightsURL: weights("IK_VAL_BISENET"))
        let before = snapshot(net)
        let batch = (images: try array("images"), labels: try array("labels"))
        let history = try NFKMLXBiSeNet.fineTune(net, examples: { _ in batch }, trainable: .everything, steps: 1)

        let expected = try array("output").item(Float.self)
        print("PARITY bisenet-training: loss ours \(history), reference \(expected)")
        XCTAssertEqual(history.first ?? .nan, expected, accuracy: max(abs(expected) * 1e-4, 1e-6))
        let after = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, value) in arrays where key.hasPrefix("after.") {
            let name = NFKMLXBiSeNet.remapReferenceKey(String(key.dropFirst("after.".count)))
            let reference = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            let agreement = updateAgreement(before: try XCTUnwrap(before[name], name),
                                            after: try XCTUnwrap(after[name], name), referenceAfter: reference)
            print("PARITY bisenet-training: \(name) update cosine \(agreement.cosine), norm ratio \(agreement.ratio)")
            XCTAssertGreaterThan(agreement.cosine, 0.999, name)
            XCTAssertEqual(agreement.ratio, 1, accuracy: 1e-2, name)
        }
    }

    // The speech denoiser's training against facebookresearch/denoiser (8afd7c1): the released dns48's
    // estimate on a batch of three, each distance `solver.py` offers and the STFT loss's two terms, one
    // step of `train.py`'s Adam on L1 (the folded LSTM bias moving as the reference's pair moves), and
    // the solver's four augmentations chained and replayed from the reference's own draws.
    //
    // `IK_DENOISER_SRC=reference-sources/denoiser/denoiser python run_reference.py denoiser_training
    //  out/denoiser-training.safetensors --checkpoint raw/dns48.th`
    func testDenoiserTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DENOISER_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DENOISER_TRAINING to a record from run_reference.py denoiser_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func scalar(_ key: String) throws -> Float { try array(key).asArray(Float.self)[0] }
        let noisy = try array("noisy"), clean = try array("clean")
        let net = try NFKMLXDenoiser.network(weightsURL: weights("IK_VAL_DENOISER"))

        let estimate = net(noisy.expandedDimensions(axis: -1)).squeezed(axis: -1)
        let estimateDifference = abs(estimate - (try array("estimate"))).max().item(Float.self)
        let l1 = NFKMLXDenoiserObjective(distance: .l1).loss(estimate: estimate, clean: clean).item(Float.self)
        let l2 = NFKMLXDenoiserObjective(distance: .l2).loss(estimate: estimate, clean: clean).item(Float.self)
        let huber = NFKMLXDenoiserObjective(distance: .huber).loss(estimate: estimate, clean: clean).item(Float.self)
        let terms = NFKMLXDenoiserObjective.resolutions.map {
            NFKMLXDenoiserObjective.stftTerms(estimate: estimate, clean: clean, fft: $0.fft, hop: $0.hop, window: $0.window)
        }
        let convergence = terms.map { $0.convergence.item(Float.self) }.reduce(0, +) / Float(terms.count)
        let magnitude = terms.map { $0.magnitude.item(Float.self) }.reduce(0, +) / Float(terms.count)
        print("PARITY denoiser-training: estimate worst \(estimateDifference); L1 \(l1) vs \(try scalar("output")), "
              + "L2 \(l2) vs \(try scalar("loss_l2")), Huber \(huber) vs \(try scalar("loss_huber")), "
              + "STFT convergence \(convergence) vs \(try scalar("stft_sc")), magnitude \(magnitude) vs \(try scalar("stft_mag"))")
        XCTAssertLessThan(estimateDifference, 1e-4)
        for (ours, key) in [(l1, "output"), (l2, "loss_l2"), (huber, "loss_huber"), (convergence, "stft_sc"),
                            (magnitude, "stft_mag")] {
            let theirs = try scalar(key)
            XCTAssertEqual(ours, theirs, accuracy: max(abs(theirs) * 1e-4, 1e-7), key)
        }

        // Adam's first step is close to the sign of each gradient, so the gradients are held to the
        // reference's by relative error, and the step by the loss it reaches and by two updates: the first
        // encoder weight, and the folded LSTM bias, which must move as the reference's two biases together.
        net.train(true)
        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [NFKMLXDenoiserObjective()(net, arrays[0], arrays[1])]
        }(net, [noisy, clean]).1.flattened())
        let referenceGradients: [(String, MLXArray)] = [
            ("encoder.0.conv1.weight", try array("grad::encoder.0.0.weight").transposed(0, 2, 1)),
            ("decoder.4.convt.conv.weight", try array("grad::decoder.4.2.weight").transposed(1, 2, 0).expandedDimensions(axis: 2)),
            ("lstm.lstm.0.bias", try array("grad::lstm.bias_l0")),
        ]
        for (name, reference) in referenceGradients {
            let ours = try XCTUnwrap(gradients[name], name)
            let relative = sqrt(square(ours - reference.reshaped(ours.shape)).sum()).item(Float.self)
                / sqrt(square(reference).sum()).item(Float.self)
            print("PARITY denoiser-training: \(name) gradient relative error \(relative)")
            XCTAssertLessThan(relative, 1e-3, name)
        }

        let before = snapshot(net)
        try NFKMLXDenoiser.fineTune(net, examples: { _ in (noisy, clean) }, steps: 1)
        let after = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        let lossAfter = NFKMLXDenoiserObjective()(net, noisy, clean).item(Float.self)
        print("PARITY denoiser-training: loss after one step \(lossAfter) vs \(try scalar("loss_after_step"))")
        XCTAssertEqual(lossAfter, try scalar("loss_after_step"), accuracy: try scalar("loss_after_step") * 1e-4)
        let references: [(String, MLXArray)] = [
            ("encoder.0.conv1.weight", try array("step::encoder.0.0.weight").transposed(0, 2, 1)),
            ("lstm.lstm.0.bias", try array("step::lstm.bias_l0")),
        ]
        for (name, reference) in references {
            let start = try XCTUnwrap(before[name], name)
            let agreement = updateAgreement(before: start, after: try XCTUnwrap(after[name], name),
                                            referenceAfter: reference.reshaped(start.shape))
            print("PARITY denoiser-training: \(name) update cosine \(agreement.cosine), norm ratio \(agreement.ratio)")
            XCTAssertGreaterThan(agreement.cosine, 0.9999, name)
            XCTAssertEqual(agreement.ratio, 1, accuracy: 1e-3, name)
        }

        let halves = try array("augment.draws").asArray(Float.self)
        var draws = NFKDenoiserReplayedDraws(
            values: Swift.stride(from: 0, to: halves.count, by: 2).map { Double(halves[$0]) + Double(halves[$0 + 1]) },
            permutationValues: try array("augment.permutation").asArray(Int32.self).map(Int.init),
            offsetValues: try array("augment.offsets").asArray(Int32.self).map(Int.init))
        let chain = NFKMLXDenoiserAugmentation(remix: true, bandMask: 0.2, shift: 4000, shiftSame: false, revEcho: 1)
        let augmented = chain.apply(noisy: noisy, clean: clean, draws: &draws)
        let noisyDifference = abs(augmented.noisy - (try array("augment.noisy"))).max().item(Float.self)
        let cleanDifference = abs(augmented.clean - (try array("augment.clean"))).max().item(Float.self)
        print("PARITY denoiser-training: augmented noisy worst \(noisyDifference), clean worst \(cleanDifference); "
              + "\(draws.values.count) draws left")
        XCTAssertTrue(draws.values.isEmpty, "every recorded draw is consumed")
        XCTAssertLessThan(noisyDifference, 1e-5)
        XCTAssertLessThan(cleanDifference, 1e-5)
    }

    // FRCRN's training against ClearerVoice-Studio's own `train/speech_enhancement` (6b3774d): the
    // loader's `audio_norm`, the released network's training-mode waveform and mask, `loss_frcrn_se_16k`'s
    // two terms, the stage seams and their gradients, the gradients of four tensors and the global norm
    // before the clip, and the loss after one step of `train.py`'s L2 Adam. Each is also recorded at
    // float64, and the gradients again with every BatchNorm epsilon at 1e-2, the conditioning control.
    //
    // `IK_FRCRN_TRAIN_SRC=reference-sources/clearervoice-train/train/speech_enhancement
    //  python run_reference.py frcrn_training out/frcrn-training.safetensors --checkpoint frcrn-se/last_best_checkpoint.pt`
    func testFRCRNTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_FRCRN_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FRCRN_TRAINING to a record from run_reference.py frcrn_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func scalar(_ key: String) throws -> Float { try array(key).asArray(Float.self)[0] }
        let rawNoisy = try array("raw_noisy"), noisy = try array("noisy"), clean = try array("clean")
        let leveled = MLXArray((0 ..< 2).flatMap { NFKMLXTrainingData.speechLevelNormalized(rawNoisy[$0].asArray(Float.self)) }, [2, 16_000])
        let levelDifference = abs(leveled - noisy).max().item(Float.self)

        let net = try NFKMLXFRCRN.network(weightsURL: weights("IK_VAL_FRCRN"))
        net.train(true)
        let outputs = net.trainingOutputs(noisy)
        let reference = try array("mask")
        let bins = net.configuration.bins
        let maskDifference = max(abs(outputs.maskReal - reference[0..., 0 ..< bins, 0...]).max().item(Float.self),
                                 abs(outputs.maskImaginary - reference[0..., bins..., 0...]).max().item(Float.self))
        // The waveform is divided by the overlap-added window, which falls toward zero within the first and
        // last hop and magnifies rounding there, so waveforms are compared between those hops.
        let hop = net.configuration.hopSize
        func interior(_ wave: MLXArray) -> MLXArray { wave[0..., hop ..< (wave.dim(1) - hop)] }
        let estimate = try array("estimate"), peak = abs(estimate).max().item(Float.self)
        let estimateDifference = abs(interior(outputs.waveform) - interior(try array("estimate64"))).max().item(Float.self)
        let terms = NFKMLXFRCRNObjective().loss(noisy: noisy, clean: clean, estimate: outputs.waveform,
                                                maskReal: outputs.maskReal, maskImaginary: outputs.maskImaginary)
        print("PARITY frcrn-training: level worst \(levelDifference); mask worst \(maskDifference), estimate from float64 \(estimateDifference) of peak \(peak); "
              + "loss \(terms.total.item(Float.self)) vs \(try scalar("output")), mask \(terms.mask.item(Float.self)) vs \(try scalar("loss_mask")), "
              + "SI-SNR \(terms.scaleInvariantSNR.item(Float.self)) vs \(try scalar("loss_snr"))")
        // Many of the release's BatchNorm channels are nearly dead: their inputs vary less than the epsilon,
        // so their normalized values carry rounding magnified up to 316 times. The forward is held to bounds
        // that admit the reference's own float32 noise. The gradients below are held to float64 tightly,
        // because the staged batch statistics keep a nearly constant channel's digits.
        let maskFloor = abs(reference - (try array("mask64"))).max().item(Float.self)
        let estimateFloor = abs(interior(estimate) - interior(try array("estimate64"))).max().item(Float.self)
        print("PARITY frcrn-training: float32 floor of the reference: mask \(maskFloor), estimate \(estimateFloor)")
        XCTAssertLessThan(levelDifference, 1e-6)
        XCTAssertLessThan(maskDifference, max(1e-3, 2 * maskFloor))
        XCTAssertLessThan(estimateDifference, 1e-4 * peak)
        for (ours, key) in [(terms.total, "output"), (terms.mask, "loss_mask"), (terms.scaleInvariantSNR, "loss_snr")] {
            let theirs = try scalar(key)
            XCTAssertEqual(ours.item(Float.self), theirs, accuracy: max(abs(theirs) * 1e-4, 1e-5), key)
        }

        // The forward in stages, each seam held to the reference's value and to the gradient the loss sends
        // it, so a divergence in the backward is located to a stage.
        let installation = try NFKMLXGradientSafeConvolution.install(in: net)
        let configuration = net.configuration
        let analysis = NFKMLXFRCRNObjective.spectrum(noisy, NFKMLXFRCRNBackend.stft(configuration))
        let spectrum = NFKFRCRNComplex(real: analysis.real.expandedDimensions(axis: 3),
                                       imaginary: analysis.imaginary.expandedDimensions(axis: 3))
        func split(_ seam: MLXArray) -> NFKFRCRNComplex {           // [B, 1, F, T, 2] → [B, F, T, 1] pairs
            NFKFRCRNComplex(real: seam[0..., 0, 0..., 0..., 0].expandedDimensions(axis: 3),
                            imaginary: seam[0..., 0, 0..., 0..., 1].expandedDimensions(axis: 3))
        }
        func relative(_ ours: NFKFRCRNComplex, _ theirs: NFKFRCRNComplex) -> Float {
            let error = square(ours.real - theirs.real).sum() + square(ours.imaginary - theirs.imaginary).sum()
            let size = square(theirs.real).sum() + square(theirs.imaginary).sum()
            return sqrt(error / size).item(Float.self)
        }
        func lossFromMask(_ mask: NFKFRCRNComplex) -> MLXArray {
            let real = (spectrum.real * mask.real - spectrum.imaginary * mask.imaginary).squeezed(axis: 3)
            let imaginary = (spectrum.real * mask.imaginary + spectrum.imaginary * mask.real).squeezed(axis: 3)
            let wave = NFKFRCRNSynthesis(configuration).waveform(real: real, imaginary: imaginary)
            return NFKMLXFRCRNObjective().loss(noisy: noisy, clean: clean, estimate: wave, maskReal: mask.real.squeezed(axis: 3),
                                               maskImaginary: mask.imaginary.squeezed(axis: 3)).total
        }
        let unet1 = net.first(spectrum)
        let unet2 = net.second(unet1)
        let seamValues = [("unet1", relative(unet1, split(try array("seam::unet1")))),
                          ("unet2", relative(unet2, split(try array("seam::unet2"))))]
        // `valueAndGrad` over both parts: mlx-swift's `grad` of an `([MLXArray]) -> MLXArray` returns the
        // first argument's gradient split along its first axis, whatever `argumentNumbers` says.
        let maskGradient = valueAndGrad({ (arrays: [MLXArray]) -> [MLXArray] in
            [lossFromMask(NFKFRCRNComplex(real: arrays[0], imaginary: arrays[1]))]
        }, argumentNumbers: [0, 1])(NFKMLXFRCRNObjective.combine(unet1, unet2)).1
        let unet2Gradient = valueAndGrad({ (arrays: [MLXArray]) -> [MLXArray] in
            [lossFromMask(NFKFRCRNComplex(real: tanh(arrays[0]) + tanh(unet1.real), imaginary: tanh(arrays[1]) + tanh(unet1.imaginary)))]
        }, argumentNumbers: [0, 1])([unet2.real, unet2.imaginary]).1
        let unet1Gradient = valueAndGrad({ (arrays: [MLXArray]) -> [MLXArray] in
            let u1 = NFKFRCRNComplex(real: arrays[0], imaginary: arrays[1])
            let u2 = net.second(u1)
            return [lossFromMask(NFKFRCRNComplex(real: tanh(u2.real) + tanh(u1.real), imaginary: tanh(u2.imaginary) + tanh(u1.imaginary)))]
        }, argumentNumbers: [0, 1])([unet1.real, unet1.imaginary]).1
        let seamGradients = [
            ("cmask", relative(NFKFRCRNComplex(real: maskGradient[0], imaginary: maskGradient[1]), split(try array("seamgrad::cmask")))),
            ("unet2", relative(NFKFRCRNComplex(real: unet2Gradient[0], imaginary: unet2Gradient[1]), split(try array("seamgrad::unet2")))),
            ("unet1", relative(NFKFRCRNComplex(real: unet1Gradient[0], imaginary: unet1Gradient[1]), split(try array("seamgrad::unet1")))),
        ]
        print("PARITY frcrn-training: seam values \(seamValues); seam gradients \(seamGradients)")
        // The gradient reaching the first UNet is recorded only at the reference's float32, whose parameter
        // gradients there land 1.2% to 1.9% from float64; it is held through those gradients, against float64.
        for (name, error) in seamValues + seamGradients.filter({ $0.0 != "unet1" }) {
            XCTAssertLessThan(error, 1e-3, "seam \(name)")
        }

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [NFKMLXFRCRNObjective()(net, arrays[0], arrays[1])]
        }(net, [noisy, clean]).1.flattened())
        installation.restore()
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        print("PARITY frcrn-training: global gradient norm \(norm) vs \(try scalar("gradient_norm")) (float64 \(try scalar("gradient_norm64")))")
        XCTAssertEqual(norm, try scalar("gradient_norm64"), accuracy: try scalar("gradient_norm64") * 1e-3)
        func layout(_ name: String, _ reference: MLXArray) -> MLXArray {
            if name.hasSuffix("conv1.weight") {
                return reference.reshaped([reference.dim(0), reference.dim(2)]).expandedDimensions(axis: 2)
            }
            if name.contains("tconv_") && reference.ndim == 4 {
                return reference.transposed(1, 2, 3, 0)
            }
            return reference.ndim == 4 ? reference.transposed(0, 2, 3, 1) : reference
        }
        for name in ["unet.encoders.0.conv.conv_re.weight", "unet.fsmn.fsmn_re_L1.conv1.weight",
                     "unet.encoders.3.bn.bn_re.weight", "unet2.linear.conv_re.weight"] {
            let ours = try XCTUnwrap(gradients[name], name)
            let theirs = layout(name, try array("grad::\(name)"))
            let theirs64 = layout(name, try array("grad64::\(name)"))
            print("PARITY frcrn-training: \(name) gradient relative error \(distance(ours, theirs)); "
                  + "from float64: ours \(distance(ours, theirs64)), reference float32 \(distance(theirs, theirs64))")
            XCTAssertLessThan(distance(ours, theirs64), 1e-2, name)
        }

        // The conditioning control: the released weights with every BatchNorm epsilon at 1e-2, which bounds
        // a nearly constant channel's amplification at 10. One LeakyReLU input in it, in the second UNet's
        // third encoder (real part, channel 38), lies within 1.5e-4 of zero and carries a cotangent 14 times
        // the layer's RMS, so a float32 forward lands on either side of the kink. The reference's float32
        // lands 5% to 10% from float64 on the first UNet's gradients, and so does the port's. The control's
        // gradients are held no farther from float64 than 1.5 times the reference's float32, or 1e-2, and to
        // float64 tightly with its activations pinned below.
        let control = try NFKMLXFRCRN.network(weightsURL: weights("IK_VAL_FRCRN"))
        for norm in control.modules().compactMap({ $0 as? NFKFRCRNComplexBatchNorm }) {
            func raised(_ old: BatchNorm) -> BatchNorm {
                let fresh = NFKTorchBatchNorm(featureCount: old.weight!.dim(0), eps: 1e-2)
                fresh.update(parameters: old.parameters())
                return fresh
            }
            try norm.update(modules: ModuleChildren.unflattened([("bn_re", raised(norm.re)), ("bn_im", raised(norm.im))]),
                            verify: .noUnusedKeys)
        }
        XCTAssertTrue(control.modules().compactMap { $0 as? BatchNorm }.allSatisfy { $0.eps == 1e-2 })
        control.train(true)
        let controlOutputs = control.trainingOutputs(noisy)
        let controlMask = try array("eps2::mask64")
        let controlMaskDifference = max(abs(controlOutputs.maskReal - controlMask[0..., 0 ..< bins, 0...]).max().item(Float.self),
                                        abs(controlOutputs.maskImaginary - controlMask[0..., bins..., 0...]).max().item(Float.self))
        let controlEstimateDifference = abs(interior(controlOutputs.waveform) - interior(try array("eps2::estimate64"))).max().item(Float.self)
        let controlLoss = NFKMLXFRCRNObjective().loss(noisy: noisy, clean: clean, estimate: controlOutputs.waveform,
                                                      maskReal: controlOutputs.maskReal, maskImaginary: controlOutputs.maskImaginary).total.item(Float.self)
        let controlMaskFloor = abs(try array("eps2::mask") - controlMask).max().item(Float.self)
        let controlLossFloor = abs(try scalar("eps2::loss") - (try scalar("eps2::loss64")))
        print("PARITY frcrn-training: control from float64: mask \(controlMaskDifference), estimate \(controlEstimateDifference), "
              + "loss \(controlLoss) vs \(try scalar("eps2::loss64")); reference float32 mask \(controlMaskFloor), loss \(try scalar("eps2::loss"))")
        // The control's forward still carries float32 noise, so its mask and loss are held no farther from
        // float64 than the reference's own float32.
        XCTAssertLessThan(controlMaskDifference, max(1e-3, controlMaskFloor))
        XCTAssertLessThan(controlEstimateDifference, 1e-4 * peak)
        XCTAssertEqual(controlLoss, try scalar("eps2::loss64"), accuracy: max(abs(try scalar("eps2::loss64")) * 1e-4, controlLossFloor))
        let controlInstallation = try NFKMLXGradientSafeConvolution.install(in: control)
        let controlGradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: control) { net, arrays in
            [NFKMLXFRCRNObjective()(net, arrays[0], arrays[1])]
        }(control, [noisy, clean]).1.flattened())
        controlInstallation.restore()
        let controlNorm = sqrt(controlGradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        print("PARITY frcrn-training: control global gradient norm \(controlNorm) vs \(try scalar("eps2::gradient_norm")) "
              + "(float64 \(try scalar("eps2::gradient_norm64")))")
        let controlNormFloor = abs(try scalar("eps2::gradient_norm") - (try scalar("eps2::gradient_norm64")))
        XCTAssertEqual(controlNorm, try scalar("eps2::gradient_norm64"),
                       accuracy: max(try scalar("eps2::gradient_norm64") * 1e-2, 1.5 * controlNormFloor))
        for name in ["unet.encoders.0.conv.conv_re.weight", "unet.fsmn.fsmn_re_L1.conv1.weight",
                     "unet.encoders.3.bn.bn_re.weight", "unet2.linear.conv_re.weight"] {
            let ours = try XCTUnwrap(controlGradients[name], name)
            let theirs = layout(name, try array("eps2::grad::\(name)"))
            let theirs64 = layout(name, try array("eps2::grad64::\(name)"))
            print("PARITY frcrn-training: control \(name) gradient relative error \(distance(ours, theirs)); "
                  + "from float64: ours \(distance(ours, theirs64)), reference float32 \(distance(theirs, theirs64))")
            XCTAssertLessThan(distance(ours, theirs64), max(1e-2, 1.5 * distance(theirs, theirs64)), "control \(name)")
        }

        // The release's and the control's gradients with every ReLU and LeakyReLU pinned to the side float64's
        // forward takes. The record holds each input within 2e-2 of zero, every input a float32 forward can
        // move across, so the comparison carries no rounding tie: what is left is the backward.
        func pinnedGradients(_ model: NFKMLXFRCRNNet, prefix: String) throws -> [String: MLXArray]? {
            var overrides: [(index: MLXArray, sign: MLXArray, size: Int)] = []
            while let index = arrays["\(prefix)\(overrides.count)::index"] {
                overrides.append((index, try array("\(prefix)\(overrides.count)::sign") .== 1,
                                  try array("\(prefix)\(overrides.count)::size").item(Int.self)))
            }
            guard !overrides.isEmpty else { return nil }
            var position = 0
            // Pins one activation. `parts` are its real and imaginary halves `[B, F, T, C]`, which the reference
            // stacks as one `[B, C, F, T, 2]` tensor, or a single array already in the reference's layout.
            func pinned(_ parts: [MLXArray], slope: Float) -> [MLXArray] {
                let record = overrides[position]
                position += 1
                let positive = parts.map { stopGradient($0) .> 0 }
                var mask = parts.count == 2 ? stacked(positive, axis: 4).transposed(0, 3, 1, 2, 4) : positive[0]
                let shape = mask.shape
                let flat = mask.reshaped([-1])
                precondition(flat.size == record.size, "activation \(position - 1) holds \(flat.size) inputs, the record \(record.size)")
                flat[record.index] = record.sign
                mask = flat.reshaped(shape)
                let masks = parts.count == 2 ? [mask.transposed(0, 2, 3, 1, 4)[.ellipsis, 0], mask.transposed(0, 2, 3, 1, 4)[.ellipsis, 1]] : [mask]
                return zip(parts, masks).map { which($1, $0, slope * $0) }
            }
            func complexPinned(_ h: NFKFRCRNComplex) -> NFKFRCRNComplex {
                let p = pinned([h.real, h.imaginary], slope: 0.01)
                return NFKFRCRNComplex(real: p[0], imaginary: p[1])
            }
            func fsmn(_ f: NFKFRCRNFSMN, _ x: MLXArray) -> MLXArray {
                let projected = f.project(pinned([f.linear(x)], slope: 0)[0])
                let padded = MLX.padded(projected, widths: [IntOrPair(0), IntOrPair((f.order - 1, 0)), IntOrPair(0)], mode: .constant)
                return x + projected + f.memory(padded)
            }
            func complexFSMN(_ re: NFKFRCRNFSMN, _ im: NFKFRCRNFSMN, _ real: MLXArray, _ imaginary: MLXArray) -> (MLXArray, MLXArray) {
                (fsmn(re, real) - fsmn(im, imaginary), fsmn(re, imaginary) + fsmn(im, real))
            }
            func frequencyFSMN(_ m: NFKFRCRNFrequencyFSMN, _ x: NFKFRCRNComplex) -> NFKFRCRNComplex {
                let (b, d, t, c) = (x.real.dim(0), x.real.dim(1), x.real.dim(2), x.real.dim(3))
                func sequences(_ a: MLXArray) -> MLXArray { a.transposed(0, 2, 1, 3).reshaped([b * t, d, c]) }
                func restore(_ a: MLXArray) -> MLXArray { a.reshaped([b, t, d, c]).transposed(0, 2, 1, 3) }
                let (real, imaginary) = complexFSMN(m.re, m.im, sequences(x.real), sequences(x.imaginary))
                return NFKFRCRNComplex(real: restore(real), imaginary: restore(imaginary))
            }
            func timeFSMN(_ m: NFKFRCRNTimeFSMN, _ x: NFKFRCRNComplex) -> NFKFRCRNComplex {
                let (b, d, t, c) = (x.real.dim(0), x.real.dim(1), x.real.dim(2), x.real.dim(3))
                func sequences(_ a: MLXArray) -> MLXArray { a.transposed(0, 2, 1, 3).reshaped([b, t, d * c]) }
                func restore(_ a: MLXArray) -> MLXArray { a.reshaped([b, t, d, c]).transposed(0, 2, 1, 3) }
                let (r1, i1) = complexFSMN(m.re1, m.im1, sequences(x.real), sequences(x.imaginary))
                let (r2, i2) = complexFSMN(m.re2, m.im2, r1, i1)
                return NFKFRCRNComplex(real: restore(r2), imaginary: restore(i2))
            }
            func excite(_ s: NFKFRCRNSqueezeExcite, _ x: NFKFRCRNComplex) -> NFKFRCRNComplex {
                let pooledRe = NFKMLXStagedReduction.mean(x.real, axes: [1, 2])
                let pooledIm = NFKMLXStagedReduction.mean(x.imaginary, axes: [1, 2])
                func gate(_ stack: [Module], _ v: MLXArray) -> MLXArray {
                    sigmoid((stack[2] as! Linear)(pinned([(stack[0] as! Linear)(v)], slope: 0)[0]))
                }
                let gateRe = gate(s.real, pooledRe) - gate(s.imaginary, pooledIm)
                let gateIm = gate(s.real, pooledIm) + gate(s.imaginary, pooledRe)
                let c = x.real.dim(3)
                return NFKFRCRNComplex(real: x.real * gateRe.reshaped([-1, 1, 1, c]), imaginary: x.imaginary * gateIm.reshaped([-1, 1, 1, c]))
            }
            func unet(_ u: NFKFRCRNUNet, _ input: NFKFRCRNComplex) -> NFKFRCRNComplex {
                var x = input
                var excited = [input]
                for i in 0 ..< u.stages {
                    if i > 0 { x = frequencyFSMN(u.encoderMemories[i], x) }
                    x = complexPinned(u.encoders[i].norm(u.encoders[i].conv(x)))
                    excited.append(excite(u.encoderExcites[i], x))
                }
                var p = timeFSMN(u.bottleneck, x)
                for i in 0 ..< u.stages {
                    p = complexPinned(u.decoders[i].norm(u.decoders[i].conv(p)))
                    if i < u.stages - 1 { p = frequencyFSMN(u.decoderMemories[i], p) }
                    if i == u.stages - 1 { break }
                    if i < u.stages - 2 { p = excite(u.decoderExcites[i], p) }
                    let skip = excited[u.stages - 1 - i]
                    p = NFKFRCRNComplex(real: concatenated([p.real, skip.real], axis: 3), imaginary: concatenated([p.imaginary, skip.imaginary], axis: 3))
                }
                return u.linear(p)
            }
            let pinnedInstallation = try NFKMLXGradientSafeConvolution.install(in: model)
            defer { pinnedInstallation.restore() }
            return Dictionary(uniqueKeysWithValues: valueAndGrad(model: model) { model, _ in
                position = 0
                let first = unet(model.first, spectrum)
                let second = unet(model.second, first)
                precondition(position == overrides.count, "every recorded activation is pinned once")
                return [lossFromMask(NFKFRCRNComplex(real: tanh(first.real) + tanh(second.real), imaginary: tanh(first.imaginary) + tanh(second.imaginary)))]
            }(model, [noisy]).1.flattened())
        }
        for (model, prefix, gradientPrefix) in [(net, "kink64::", ""), (control, "eps2::kink64::", "eps2::")] {
            guard let pinned = try pinnedGradients(model, prefix: prefix) else { continue }
            let pinnedNorm = sqrt(pinned.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
            let norm64 = try scalar("\(gradientPrefix)gradient_norm64")
            print("PARITY frcrn-training: \(gradientPrefix.isEmpty ? "release" : "control") with float64's kinks pinned: "
                  + "global norm \(pinnedNorm) vs float64 \(norm64)")
            XCTAssertEqual(pinnedNorm, norm64, accuracy: norm64 * 3e-4, "\(prefix) norm")
            for name in ["unet.encoders.0.conv.conv_re.weight", "unet.fsmn.fsmn_re_L1.conv1.weight",
                         "unet.encoders.3.bn.bn_re.weight", "unet2.linear.conv_re.weight"] {
                let ours = try XCTUnwrap(pinned[name], name)
                let theirs64 = layout(name, try array("\(gradientPrefix)grad64::\(name)"))
                print("PARITY frcrn-training: \(gradientPrefix.isEmpty ? "release" : "control") \(name) with float64's kinks "
                      + "pinned, from float64: \(distance(ours, theirs64))")
                XCTAssertLessThan(distance(ours, theirs64), 3e-4, "\(prefix) \(name)")
            }
        }

        net.train(false)
        try NFKMLXFRCRN.fineTune(net, examples: { _ in (noisy, clean) }, steps: 1)
        net.train(true)
        let lossAfter = NFKMLXFRCRNObjective()(net, noisy, clean).item(Float.self)
        print("PARITY frcrn-training: loss after one step \(lossAfter) vs \(try scalar("loss_after_step")) (float64 \(try scalar("loss_after_step64")))")
        // Adam's first step moves each parameter by about the sign of its gradient, so a component the float32
        // gradient gets wrong steps a full learning rate; the step's fall in the loss is held to 0.5%.
        let fall = try scalar("output") - (try scalar("loss_after_step64"))
        XCTAssertEqual(lossAfter, try scalar("loss_after_step64"), accuracy: 0.005 * fall)
    }

    // MossFormer2 SE's training against ClearerVoice-Studio's own `train/speech_enhancement` (6b3774d): the
    // loader's Kaldi features with and without its dither, the released network's mask with the dropout
    // off, `loss_mossformer2_se_48k`, the gradients of four tensors and the global norm before the clip,
    // and the loss after one step of `train.py`'s Adam. Each is also recorded at float64.
    //
    // `IK_MOSSFORMER2_TRAIN_SRC=reference-sources/clearervoice-train/train/speech_enhancement
    //  python run_reference.py mossformer2_training out/mossformer2-training.safetensors --checkpoint mossformer2-se/last_best_checkpoint.pt`
    func testMossFormer2TrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_MOSSFORMER2_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_MOSSFORMER2_TRAINING to a record from run_reference.py mossformer2_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func scalar(_ key: String) throws -> Float { try array(key).asArray(Float.self)[0] }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let noisy = try array("noisy"), clean = try array("clean"), feature = try array("feature")

        let featureDifference = abs(NFKMLXMossFormer2Factory.features(noisy) - feature).max().item(Float.self)
        var configuration = NFKMLXMossFormer2Configuration()
        var ditherDifference: Float = 0
        for clip in 0 ..< 2 {
            let samples = (noisy[clip] * NFKMLXMossFormer2Backend.waveScale).asArray(Float.self)
            let dithered = NFKMLXKaldiFbank.features(samples: samples, config: configuration,
                                                     dither: try array("dither::\(clip)").asArray(Float.self))
            ditherDifference = max(ditherDifference, abs(dithered[0] - (try array("dithered::\(clip)"))).max().item(Float.self))
        }
        print("PARITY mossformer2-training: features worst \(featureDifference), dithered worst \(ditherDifference) "
              + "of peak \(abs(feature).max().item(Float.self))")
        XCTAssertLessThan(featureDifference, 1e-3)
        XCTAssertLessThan(ditherDifference, 1e-3)

        // The reference's gradient runs in evaluation mode, which only turns its dropout off.
        configuration.dropout = 0
        let net = try NFKMLXMossFormer2Factory.network(weightsURL: weights("IK_VAL_MOSSFORMER2_SE"), configuration: configuration)
        let objective = NFKMLXMossFormer2Objective()
        let mask = net(feature)
        let loss = objective.loss(noisy: noisy, clean: clean, mask: mask).item(Float.self)
        let maskDifference = abs(mask - (try array("mask"))).max().item(Float.self)
        let maskFloor = abs(try array("mask") - (try array("mask64"))).max().item(Float.self)
        let reference = try scalar("output")
        print("PARITY mossformer2-training: mask worst \(maskDifference) (reference float32 floor \(maskFloor)); "
              + "loss \(loss) vs \(reference) (float64 \(try scalar("loss64")))")
        XCTAssertLessThan(maskDifference, max(1e-4, 2 * maskFloor))
        XCTAssertEqual(loss, reference, accuracy: max(abs(reference) * 1e-4, 2 * abs(reference - (try scalar("loss64")))))

        let installation = try NFKMLXGradientSafeConvolution.install(in: net)
        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective(net, arrays[0], arrays[1], arrays[2])]
        }(net, [feature, noisy, clean]).1.flattened())
        installation.restore()
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm64 = try scalar("gradient_norm64")
        print("PARITY mossformer2-training: global gradient norm \(norm) vs \(try scalar("gradient_norm")) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-3, 2 * abs(try scalar("gradient_norm") - norm64)))
        func layout(_ reference: MLXArray) -> MLXArray {
            switch reference.ndim {
            case 4: return reference.transposed(0, 2, 3, 1)
            case 3: return reference.transposed(0, 2, 1)
            default: return reference
            }
        }
        for name in ["mossformer.conv1d_encoder.weight", "mossformer.mdl.intra_mdl.mossformerM.layers.0.to_hidden.mdl.1.weight",
                     "mossformer.mdl.intra_mdl.mossformerM.fsmn.0.gated_fsmn.fsmn.conv1.weight",
                     "mossformer.conv1_decoder.weight"] {
            let key = try XCTUnwrap(NFKMLXMossFormer2Factory.remapReferenceKey(name))
            let ours = try XCTUnwrap(gradients[key], key)
            let theirs = layout(try array("grad::\(name)")), theirs64 = layout(try array("grad64::\(name)"))
            let floor = distance(theirs, theirs64)
            print("PARITY mossformer2-training: \(key) gradient relative error \(distance(ours, theirs)); "
                  + "from float64: ours \(distance(ours, theirs64)), reference float32 \(floor)")
            XCTAssertLessThan(distance(ours, theirs64), max(1e-3, 2 * floor), key)
        }

        try NFKMLXMossFormer2Factory.fineTune(net, examples: { _ in (noisy, clean) }, steps: 1)
        let lossAfter = objective(net, feature, noisy, clean).item(Float.self)
        let after64 = try scalar("loss_after_step64")
        let stepFloor = abs(try scalar("loss_after_step") - after64)
        print("PARITY mossformer2-training: loss after one step \(lossAfter) vs \(try scalar("loss_after_step")) (float64 \(after64))")
        XCTAssertEqual(lossAfter, after64, accuracy: max(abs(after64) * 1e-3, 2 * stepFloor))
    }

    // RetinaFace's training against biubug6/Pytorch_Retinaface at b984b4b: the training forward on the
    // released mobile0.25, `match`'s label for every prior, `MultiBoxLoss`'s three terms, the gradients
    // of five tensors and the global norm, and the loss after one step of `train.py`'s SGD. Each is also
    // recorded at float64.
    //
    // `IK_RETINAFACE_TRAIN_SRC=reference-sources/retinaface
    //  python run_reference.py retinaface_training out/retinaface-training.safetensors --checkpoint raw/detection_mobilenet0.25_Final.pth`
    func testRetinaFaceTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RETINAFACE_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RETINAFACE_TRAINING to a record from run_reference.py retinaface_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func scalar(_ key: String) throws -> Float { try array(key).asArray(Float.self)[0] }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let images = try array("images")
        let faces: [[NFKMLXRetinaFaceAnnotation]] = try (0 ..< 2).map { index in
            let rows = try array("faces::\(index)").asArray(Float.self)
            return stride(from: 0, to: rows.count, by: 15).map { row in
                NFKMLXRetinaFaceAnnotation(x1: rows[row], y1: rows[row + 1], x2: rows[row + 2], y2: rows[row + 3],
                                           landmarks: rows[row + 14] > 0 ? Array(rows[(row + 4) ..< (row + 14)]) : nil)
            }
        }

        let net = try NFKMLXRetinaFace.network(weightsURL: weights("IK_VAL_RETINAFACE"))
        net.train(true)
        let input = NFKMLXRetinaFace.trainingInput(images)
        let outputs = net.logits(input)
        let priors = NFKMLXRetinaFace.anchors(height: images.dim(1), width: images.dim(2), configuration: net.configuration)
        let objective = NFKMLXRetinaFaceObjective()
        let labels = faces.flatMap { objective.match($0, priors: priors.asArray(Float.self), variance: net.configuration.variance).labels }
        let referenceLabels = try array("labels").asArray(Int32.self)
        XCTAssertEqual(labels, referenceLabels, "every prior's label is the reference's")
        let forward = [("boxes", outputs.boxes), ("logits", outputs.logits), ("landmarks", outputs.landmarks)]
            .map { ($0.0, distance($0.1, try! array($0.0))) }
        let terms = objective.loss(boxes: outputs.boxes, logits: outputs.logits, landmarks: outputs.landmarks,
                                   priors: priors, faces: faces, variance: net.configuration.variance)
        let ours = [terms.location, terms.confidence, terms.landmark].map { $0.item(Float.self) }
        let theirs = try array("terms").asArray(Float.self), theirs64 = try array("terms64").asArray(Float.self)
        // The priors the classification term scores: a near tie at the mining boundary ranks differently
        // under different rounding, which moves the gradient and barely moves the loss.
        let matchedPriors = MLXArray(labels, [2, labels.count / 2]) .!= 0
        let selected = objective.selection(NFKMLXRetinaFaceObjective.classificationLoss(outputs.logits, matched: matchedPriors),
                                           matched: matchedPriors).asArray(Float.self)
        let referenceSelected = try array("selected").asArray(Int32.self)
        let differing = zip(selected, referenceSelected).enumerated().filter { Int32($0.element.0) != $0.element.1 }.map(\.offset)
        let mining = try array("mining").reshaped([-1]).asArray(Float.self)
        print("PARITY retinaface-training: forward \(forward); labels matched \(labels.filter { $0 != 0 }.count) of \(labels.count); "
              + "terms \(ours) vs \(theirs) (float64 \(theirs64)); selected \(Int(selected.reduce(0, +))), "
              + "differing priors \(differing) with reference mining losses \(differing.map { mining[$0] })")
        for (name, error) in forward {
            XCTAssertLessThan(error, 1e-4, name)
        }
        for index in 0 ..< 3 {
            XCTAssertEqual(ours[index], theirs[index], accuracy: max(abs(theirs[index]) * 1e-4, 2 * abs(theirs[index] - theirs64[index])))
        }

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective(net, arrays[0], faces)]
        }(net, [input]).1.flattened())
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm64 = try scalar("gradient_norm64")
        print("PARITY retinaface-training: global gradient norm \(norm) vs \(try scalar("gradient_norm")) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-3, 2 * abs(try scalar("gradient_norm") - norm64)))
        // The same gradient over the reference's own selection, which separates the mining's near tie from
        // everything else.
        let referenceSelection = MLXArray(referenceSelected.map(Float.init), [2, referenceSelected.count / 2])
        let pinnedGradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            let outputs = net.logits(arrays[0])
            let terms = objective.loss(boxes: outputs.boxes, logits: outputs.logits, landmarks: outputs.landmarks,
                                       priors: priors, faces: faces, variance: net.configuration.variance,
                                       selected: referenceSelection)
            return [objective.locationWeight * terms.location + terms.confidence + terms.landmark]
        }(net, [input]).1.flattened())
        let names = ["body.stage1.0.0.weight", "body.stage1.1.0.weight", "body.stage1.5.3.weight", "body.stage2.0.3.weight",
                     "body.stage3.0.0.weight", "fpn.output1.0.weight", "fpn.merge1.0.weight", "fpn.output2.0.weight",
                     "ssh1.conv5X5_1.0.weight", "ssh1.conv3X3.0.weight", "ClassHead.0.conv1x1.weight",
                     "LandmarkHead.0.conv1x1.weight"]
        for name in names {
            let key = try XCTUnwrap(NFKMLXRetinaFace.remapReferenceKey(name))
            let mine = try XCTUnwrap(gradients[key], key), pinned = try XCTUnwrap(pinnedGradients[key], key)
            let reference = try array("grad::\(name)").transposed(0, 2, 3, 1)
            let reference64 = try array("grad64::\(name)").transposed(0, 2, 3, 1)
            let floor = distance(reference, reference64)
            print("PARITY retinaface-training: \(key) gradient relative error \(distance(mine, reference)); "
                  + "from float64: ours \(distance(mine, reference64)), over the reference's selection "
                  + "\(distance(pinned, reference64)), reference float32 \(floor)")
            // Rounding ties on the released weights move these gradients. Hard negative mining has a near tie
            // at its boundary, two background priors' losses 2.4e-7 apart, which the reference's selection
            // takes out. One element of stage 1.3's depthwise normalization lies a float32 step above zero
            // here and below it on the CPU, so its LeakyReLU takes the other slope, and the normalization's
            // backward spreads that over its channel and everything upstream. The control below holds the
            // backward itself to the floor. Each tie moves the gradients upstream of it by a fixed amount, up
            // to 9e-4 at the stem; the stem and stage 1.1 sit upstream of every tie measured, so they are held
            // to a bound two ties at once stay within.
            let bound: Float = ["body.stage1.0.0.weight", "body.stage1.1.0.weight"].contains(name) ? 2e-3 : 1e-3
            XCTAssertLessThan(distance(mine, reference64), bound, key)
            XCTAssertLessThan(distance(pinned, reference64), bound, key)
        }

        // The same gradient with every LeakyReLU and ReLU pinned to the side float64's forward takes and the
        // selection pinned to float64's, which takes every rounding tie out: what is left is the backward.
        var masks: [MLXArray] = []
        while let mask = arrays["mask64::\(masks.count)"] {
            masks.append(mask.transposed(0, 2, 3, 1) .== 1)
        }
        if !masks.isEmpty {
            func pinnedLogits(_ net: NFKMLXRetinaFaceNet, _ x: MLXArray) -> (boxes: MLXArray, logits: MLXArray, landmarks: MLXArray) {
                var index = 0
                func kink(_ y: MLXArray, slope: Float) -> MLXArray {
                    defer { index += 1 }
                    return which(masks[index], y, slope * y)
                }
                func convBN(_ m: NFKRetinaConvBN, _ x: MLXArray) -> MLXArray {
                    let y = m.bn(m.conv(x))
                    guard let slope = m.slope else { return y }
                    return kink(y, slope: slope)
                }
                func depthwise(_ b: NFKRetinaDepthwise, _ x: MLXArray) -> MLXArray {
                    kink(b.pwbn(b.pwconv(kink(b.dwbn(b.dwconv(x)), slope: b.slope))), slope: b.slope)
                }
                func ssh(_ s: NFKRetinaSSH, _ x: MLXArray) -> MLXArray {
                    let three = convBN(s.conv3x3, x), five1 = convBN(s.conv5x5a, x)
                    let five = convBN(s.conv5x5b, five1), seven = convBN(s.conv7x7b, convBN(s.conv7x7a, five1))
                    return kink(concatenated([three, five, seven], axis: -1), slope: 0)
                }
                var feature = convBN(net.stem, x)
                for block in net.stage1 { feature = depthwise(block, feature) }
                let c1 = feature
                for block in net.stage2 { feature = depthwise(block, feature) }
                let c2 = feature
                for block in net.stage3 { feature = depthwise(block, feature) }
                // The reference's FPN calls output1, output2, then output3.
                var p1 = convBN(net.output1, c1)
                var p2 = convBN(net.output2, c2)
                let p3 = convBN(net.output3, feature)
                p2 = convBN(net.merge2, p2 + NFKMLXResample.resizeNearest(p3, height: p2.shape[1], width: p2.shape[2]))
                p1 = convBN(net.merge1, p1 + NFKMLXResample.resizeNearest(p2, height: p1.shape[1], width: p1.shape[2]))
                let features = [ssh(net.ssh1, p1), ssh(net.ssh2, p2), ssh(net.ssh3, p3)]
                XCTAssertEqual(index, masks.count, "every recorded activation is pinned once")
                return (concatenated(zip(net.bboxHead, features).map { $0($1, width: 4) }, axis: 1),
                        concatenated(zip(net.classHead, features).map { $0($1, width: 2) }, axis: 1),
                        concatenated(zip(net.landmarkHead, features).map { $0($1, width: 10) }, axis: 1))
            }
            let selected64 = try array("selected64").asArray(Int32.self)
            let selection64 = MLXArray(selected64.map(Float.init), [2, selected64.count / 2])
            let kinkGradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
                let outputs = pinnedLogits(net, arrays[0])
                let terms = objective.loss(boxes: outputs.boxes, logits: outputs.logits, landmarks: outputs.landmarks,
                                           priors: priors, faces: faces, variance: net.configuration.variance,
                                           selected: selection64)
                return [objective.locationWeight * terms.location + terms.confidence + terms.landmark]
            }(net, [input]).1.flattened())
            for name in names {
                let key = try XCTUnwrap(NFKMLXRetinaFace.remapReferenceKey(name))
                let mine = try XCTUnwrap(kinkGradients[key], key)
                let reference = try array("grad::\(name)").transposed(0, 2, 3, 1)
                let reference64 = try array("grad64::\(name)").transposed(0, 2, 3, 1)
                let floor = distance(reference, reference64)
                print("PARITY retinaface-training: \(key) with float64's kinks and selection pinned, from float64: "
                      + "ours \(distance(mine, reference64)), reference float32 \(floor)")
                XCTAssertLessThan(distance(mine, reference64), max(2e-5, 2 * floor), "pinned \(key)")
            }
        }

        // The control: random weights, the same loss and inputs, and the reference's selection on them. A
        // backward that differs from the reference's differs here too.
        let control = NFKMLXRetinaFace.makeNet()
        let controlWeights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("control::weight::"),
                  let name = NFKMLXRetinaFace.remapReferenceKey(String(key.dropFirst("control::weight::".count))) else { return nil }
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(controlWeights, to: control)
        control.train(true)
        let controlSelected = try array("control::selected").asArray(Int32.self)
        let controlSelection = MLXArray(controlSelected.map(Float.init), [2, controlSelected.count / 2])
        let controlGradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: control) { net, arrays in
            let outputs = net.logits(arrays[0])
            let terms = objective.loss(boxes: outputs.boxes, logits: outputs.logits, landmarks: outputs.landmarks,
                                       priors: priors, faces: faces, variance: net.configuration.variance,
                                       selected: controlSelection)
            return [objective.locationWeight * terms.location + terms.confidence + terms.landmark]
        }(control, [input]).1.flattened())
        for name in names {
            let key = try XCTUnwrap(NFKMLXRetinaFace.remapReferenceKey(name))
            let mine = try XCTUnwrap(controlGradients[key], key)
            let reference = try array("control::grad::\(name)").transposed(0, 2, 3, 1)
            let reference64 = try array("control::grad64::\(name)").transposed(0, 2, 3, 1)
            let floor = distance(reference, reference64)
            print("PARITY retinaface-training: control \(key) from float64: ours \(distance(mine, reference64)), "
                  + "reference float32 \(floor)")
            XCTAssertLessThan(distance(mine, reference64), max(1e-4, 2 * floor), "control \(key)")
        }

        net.train(false)
        try NFKMLXRetinaFace.fineTune(net, examples: { _ in (images, faces) }, steps: 1)
        net.train(true)
        let lossAfter = objective(net, input, faces).item(Float.self)
        let after64 = try scalar("loss_after_step64")
        let stepFloor = abs(try scalar("loss_after_step") - after64)
        print("PARITY retinaface-training: loss after one step \(lossAfter) vs \(try scalar("loss_after_step")) (float64 \(after64))")
        XCTAssertEqual(lossAfter, after64, accuracy: max(abs(after64) * 1e-3, 2 * stepFloor))
    }

    // Depth Anything V2's metric fine-tune against Depth-Anything-V2 at a561b84, `metric_depth/train.py`: the
    // released relative encoder under a head as the reference initializes it, the training prediction,
    // `SiLogLoss` over the reference's mask, the gradients of seven tensors and the global norm, and the loss
    // after one step of the two-group AdamW. Each is also recorded at float64.
    //
    // `IK_DEPTH_METRIC_TRAIN_SRC=reference-sources/depth-anything-v2/metric_depth
    //  python run_reference.py depth_anything_metric_training out/depth-metric-training.safetensors --checkpoint raw/depth_v2_small.pth`
    func testDepthAnythingMetricTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DEPTH_METRIC_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DEPTH_METRIC_TRAINING to a record from run_reference.py depth_anything_metric_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func scalar(_ key: String) throws -> Float { try array(key).asArray(Float.self)[0] }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        var configuration = NFKMLXDepthConfiguration.small
        configuration.maxDepth = 20
        let net = try NFKMLXDepthAnything.network(weightsURL: weights("IK_VAL_DEPTH"), configuration: configuration,
                                                  encoderOnly: true)
        // The head starts where the reference's `torch.manual_seed(0)` initialization put it. The layout map
        // reads the full key, so the `depth_head.` prefix comes off afterwards; the strict load checks that
        // every head parameter arrives.
        let head = arrays.compactMap { key, value in key.hasPrefix("head::") ? (String(key.dropFirst("head::".count)), value) : nil }
        let headWeights = NFKMLXDepthAnything.mapped(Dictionary(uniqueKeysWithValues: head), needsConvTranspose: true)
            .map { (String($0.0.dropFirst("depth_head.".count)), $0.1) }
        try NFKMLXWeights.apply(headWeights, to: net.depthHead)

        let images = try array("images"), depth = try array("depth"), valid = try array("valid")
        let input = NFKMLXDepthAnything.trainingInput(images)
        let objective = NFKMLXDepthSiLogObjective()
        let prediction = net(input)
        let loss = objective.loss(prediction: prediction, depth: depth, valid: valid).item(Float.self)
        let predictionDistance = distance(prediction, try array("prediction64"))
        let predictionFloor = distance(try array("prediction"), try array("prediction64"))
        print("PARITY depth-metric-training: prediction from float64 \(predictionDistance) (reference float32 \(predictionFloor)); "
              + "loss \(loss) vs \(try scalar("output")) (float64 \(try scalar("loss64")))")
        XCTAssertLessThanOrEqual(predictionDistance, 2 * predictionFloor)
        XCTAssertEqual(loss, try scalar("loss64"), accuracy: 2 * abs(try scalar("output") - (try scalar("loss64"))))

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective(net, arrays[0], arrays[1], arrays[2])]
        }(net, [input, depth, valid]).1.flattened())
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm64 = try scalar("gradient_norm64")
        print("PARITY depth-metric-training: global gradient norm \(norm) vs \(try scalar("gradient_norm")) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: 2 * abs(try scalar("gradient_norm") - norm64))
        let transposed: Set<String> = ["depth_head.resize_layers.0.weight"]
        for name in ["pretrained.patch_embed.proj.weight", "pretrained.blocks.0.attn.qkv.weight",
                     "pretrained.blocks.11.mlp.fc2.weight", "depth_head.projects.0.weight",
                     "depth_head.resize_layers.0.weight", "depth_head.scratch.refinenet1.out_conv.weight",
                     "depth_head.scratch.output_conv2.2.weight"] {
            func layout(_ value: MLXArray) -> MLXArray {
                guard value.ndim == 4 else { return value }
                return transposed.contains(name) ? value.transposed(1, 2, 3, 0) : value.transposed(0, 2, 3, 1)
            }
            let ours = try XCTUnwrap(gradients[name], name)
            let theirs = layout(try array("grad::\(name)")), theirs64 = layout(try array("grad64::\(name)"))
            let floor = distance(theirs, theirs64)
            print("PARITY depth-metric-training: \(name) gradient relative error \(distance(ours, theirs)); "
                  + "from float64: ours \(distance(ours, theirs64)), reference float32 \(floor)")
            XCTAssertLessThan(distance(ours, theirs64), 2 * floor, name)
        }

        try NFKMLXDepthAnything.fineTune(net, examples: { _ in (images, depth, valid) }, steps: 1)
        let lossAfter = objective(net, input, depth, valid).item(Float.self)
        let after64 = try scalar("loss_after_step64")
        let stepFloor = abs(try scalar("loss_after_step") - after64)
        print("PARITY depth-metric-training: loss after one step \(lossAfter) vs \(try scalar("loss_after_step")) (float64 \(after64))")
        XCTAssertEqual(lossAfter, after64, accuracy: 2 * stepFloor)
    }

    // The SIGGRAPH-17 colorizer's regression phase against richzhang/colorization-pytorch at 66a1cb2: the
    // reference's CIELAB, its grayscale filter and hints replayed from its numpy draws, the released
    // generator's training-mode regression, the 10× L1 term, the gradients of six tensors and the norm, and the
    // L1 term after one step of the phase's Adam. Each is also recorded at float64.
    //
    // `IK_SIGGRAPH17_TRAIN_SRC=reference-sources/colorization/colorization-pytorch
    //  python run_reference.py siggraph17_training out/siggraph17-training.safetensors --checkpoint converted/siggraph17.safetensors`
    func testSiggraphColorizerTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_SIGGRAPH17_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_SIGGRAPH17_TRAINING to a record from run_reference.py siggraph17_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func scalar(_ key: String) throws -> Float { try array(key).asArray(Float.self)[0] }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let images = try array("images")
        let labDifference = abs(NFKMLXSiggraphColorizer.referenceLab(images) - (try array("lab"))).max().item(Float.self)
        // The float64 draws arrive as their bit patterns, since MLX loads no float64 on the GPU.
        func doubles(_ key: String) throws -> [Double] {
            try array(key).asArray(Int64.self).map { Double(bitPattern: UInt64(bitPattern: $0)) }
        }
        var draws = NFKSiggraphReplayedDraws(units: try doubles("draws::rand"),
                                             choices: try array("draws::choice").asArray(Int32.self).map(Int.init),
                                             normals: try doubles("draws::normal"))
        let example = try XCTUnwrap(NFKMLXSiggraphColorizer.trainingExample(images, hintProbability: 0.125, draws: &draws))
        let input = try array("input"), target = try array("target")
        XCTAssertEqual(example.input.shape, input.shape, "the grayscale image is dropped")
        let inputDifference = abs(example.input - input).max().item(Float.self)
        print("PARITY siggraph17-training: lab worst \(labDifference); input worst \(inputDifference), "
              + "target worst \(abs(example.target - target).max().item(Float.self))")
        XCTAssertLessThan(labDifference, 1e-5)
        XCTAssertLessThan(inputDifference, 1e-5)

        let net = try NFKMLXSiggraphColorizer.network(weightsURL: weights("IK_VAL_SIGGRAPH17"))
        net.train(true)
        let objective = NFKMLXSiggraphColorizerObjective()
        let prediction = net(input)
        let loss = objective.loss(prediction: prediction, target: target).item(Float.self)
        let predictionFloor = distance(try array("prediction"), try array("prediction64"))
        print("PARITY siggraph17-training: prediction from float64 \(distance(prediction, try array("prediction64"))) "
              + "(reference float32 \(predictionFloor)); L1 \(loss) vs \(try scalar("l1")) (float64 \(try scalar("l1_64")))")
        XCTAssertLessThan(distance(prediction, try array("prediction64")), max(1e-5, 2 * predictionFloor))
        XCTAssertEqual(loss, try scalar("l1_64"), accuracy: max(abs(try scalar("l1_64")) * 1e-5, 2 * abs(try scalar("l1") - (try scalar("l1_64")))))

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective(net, arrays[0], arrays[1])]
        }(net, [input, target]).1.flattened())
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm64 = try scalar("gradient_norm64")
        print("PARITY siggraph17-training: global gradient norm \(norm) vs \(try scalar("gradient_norm")) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-4, 2 * abs(try scalar("gradient_norm") - norm64)))
        for name in ["model1.0.weight", "model4.6.weight", "model8up.0.weight", "model3short8.0.weight", "model10.1.weight",
                     "model_out.0.weight"] {
            let key = NFKMLXSiggraphColorizer.remapReferenceKey(name)
            func layout(_ value: MLXArray) -> MLXArray {
                guard value.ndim == 4 else { return value }
                return key.hasSuffix("up.weight") ? value.transposed(1, 2, 3, 0) : value.transposed(0, 2, 3, 1)
            }
            let ours = try XCTUnwrap(gradients[key], key)
            let theirs = layout(try array("grad::\(name)")), theirs64 = layout(try array("grad64::\(name)"))
            let floor = distance(theirs, theirs64)
            print("PARITY siggraph17-training: \(key) gradient relative error \(distance(ours, theirs)); "
                  + "from float64: ours \(distance(ours, theirs64)), reference float32 \(floor)")
            XCTAssertLessThan(distance(ours, theirs64), max(1e-4, 2 * floor), key)
        }

        // One update of the reference optimizer on the recorded batch, through the trainer the recipe runs.
        net.train(false)
        try NFKMLXFineTune.run(net, freezing: {}, optimizer: nil, reference: { NFKMLXSiggraphColorizer.referenceOptimizer() },
                               referenceSchedule: { .constant }, steps: 1, arrays: { _ in [input, target] },
                               loss: { net, arrays in objective(net, arrays[0], arrays[1]) }, clipGradientNorm: nil)
        net.train(true)
        let lossAfter = objective(net, input, target).item(Float.self)
        let after64 = try scalar("l1_after_step64")
        print("PARITY siggraph17-training: L1 after one step \(lossAfter) vs \(try scalar("l1_after_step")) (float64 \(after64))")
        XCTAssertEqual(lossAfter, after64, accuracy: max(abs(after64) * 1e-4, 2 * abs(try scalar("l1_after_step") - after64)))
    }

    // The ECCV-16 colorizer's training against richzhang/colorization's `caffe` branch at a1642d6: the
    // reference's own `NNEncLayer`, `NonGrayMaskLayer`, and `PriorBoostLayer`, its `SoftmaxCrossEntropyLoss`
    // and rebalanced backward, and one step of `solver.prototxt`'s Adam, on the released network's PyTorch
    // conversion. Each is also recorded at float64.
    //
    // `IK_ECCV16_TRAIN_SRC=reference-sources/colorization/colorization-caffe IK_REF_SRC=sources/refsrc
    //  python run_reference.py eccv16_training out/eccv16-training.safetensors --checkpoint raw/colorizer_eccv16.pth`
    func testColorizerTrainingMatchesTheReference() throws {
        try NFKMLXSupportLevels.skipIfRetired("colorizer-eccv16")
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_ECCV16_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_ECCV16_TRAINING to a record from run_reference.py eccv16_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let net = try NFKMLXColorizer.network(weightsURL: weights("IK_VAL_COLORIZER"))
        let objective = NFKMLXColorizerObjective()
        let images = try array("images")
        let example = NFKMLXColorizer.trainingExample(images)
        let lightness = try array("lightness"), ab = try array("ab")
        let centers = NFKMLXColorizerObjective.binCenters
        let readout = net.outAb.weight.reshaped([2, -1]).transposed(1, 0) * 110
        let encoded = objective.encoding(ab.reshaped([-1, 2]), binCenters: centers).reshaped([ab.dim(0), ab.dim(1), ab.dim(2), -1])
        print("PARITY eccv16-training: lightness worst \(abs(example.lightness - lightness).max().item(Float.self)), "
              + "ab worst \(abs(example.ab - ab).max().item(Float.self)), centers worst \(abs(centers - (try array("centers"))).max().item(Float.self)), "
              + "release readout worst \(abs(readout - centers).max().item(Float.self)), "
              + "encoding worst \(abs(encoded - (try array("encoded"))).max().item(Float.self))")
        XCTAssertLessThan(abs(example.lightness - lightness).max().item(Float.self), 1e-4)
        XCTAssertLessThan(abs(example.ab - ab).max().item(Float.self), 1e-3)
        XCTAssertEqual(abs(centers - (try array("centers"))).max().item(Float.self), 0)
        XCTAssertLessThan(abs(readout - centers).max().item(Float.self), 1e-3, "the release's readout holds the centers")
        XCTAssertLessThan(abs(encoded - (try array("encoded"))).max().item(Float.self), 1e-4)

        net.train(true)
        let logits = net.logits(lightness)
        let terms = objective.loss(logits: logits, ab: ab, binCenters: centers)
        let reference = try array("loss").asArray(Float.self), reference64 = try array("loss64").asArray(Float.self)
        let floor = distance(try array("logits"), try array("logits64"))
        print("PARITY eccv16-training: logits from float64 \(distance(logits, try array("logits64"))) (reference float32 \(floor)); "
              + "loss \(terms.crossEntropy.item(Float.self)) / \(terms.rebalanced.item(Float.self)) vs \(reference) (float64 \(reference64))")
        XCTAssertLessThan(distance(logits, try array("logits64")), max(1e-5, 2 * floor))
        XCTAssertEqual(terms.crossEntropy.item(Float.self), reference64[0], accuracy: max(reference64[0] * 1e-5, 2 * abs(reference[0] - reference64[0])))
        XCTAssertEqual(terms.rebalanced.item(Float.self), reference64[1], accuracy: max(reference64[1] * 1e-5, 2 * abs(reference[1] - reference64[1])))

        let logitsGradient = grad { (logits: MLXArray) in
            objective.loss(logits: logits, ab: ab, binCenters: centers).rebalanced
        }(logits)
        print("PARITY eccv16-training: logits gradient from float64 \(distance(logitsGradient, try array("logits_grad64"))) "
              + "(reference float32 \(distance(try array("logits_grad"), try array("logits_grad64"))))")
        XCTAssertLessThan(distance(logitsGradient, try array("logits_grad64")),
                          max(1e-5, 2 * distance(try array("logits_grad"), try array("logits_grad64"))))

        // The transposed convolution's seams: its input, its output and that output's ReLU, and the gradient at
        // each, from our forward and from the recorded float64 tensors.
        func seamFloor(_ key: String) throws -> Float { distance(try array(key), try array("\(key)64")) }
        let trunk = net.trunk(lightness)
        let deconvolved = net.deconv8_1(trunk)
        func headLoss(_ rectified: MLXArray) -> MLXArray {
            objective.loss(logits: net.conv8_313(relu(net.conv8_3(relu(net.conv8_2(rectified))))), ab: ab,
                           binCenters: centers).rebalanced
        }
        let reluGradient = grad(headLoss)(relu(deconvolved))
        let deconvGradient = grad { headLoss(relu($0)) }(deconvolved)
        let recordedDeconvGradient = grad { headLoss(relu($0)) }(try array("deconv_output64"))
        let inputGradient = grad { headLoss(relu(net.deconv8_1($0))) }(trunk)
        print("PARITY eccv16-training: deconv input from float64 \(distance(trunk, try array("deconv_input64"))) "
              + "(reference float32 \(try seamFloor("deconv_input"))); output \(distance(deconvolved, try array("deconv_output64"))) "
              + "(\(try seamFloor("deconv_output"))); exact zeros in the output: ours \((deconvolved .== 0).sum().item(Int.self)), "
              + "float64 \((try array("deconv_output64") .== 0).sum().item(Int.self)), of \(deconvolved.size)")
        print("PARITY eccv16-training: gradient at the ReLU output from float64 \(distance(reluGradient, try array("relu_output_grad64"))) "
              + "(\(try seamFloor("relu_output_grad"))); at the deconv output \(distance(deconvGradient, try array("deconv_output_grad64"))) "
              + "(\(try seamFloor("deconv_output_grad"))), from the recorded output \(distance(recordedDeconvGradient, try array("deconv_output_grad64"))); "
              + "at the deconv input \(distance(inputGradient, try array("deconv_input_grad64"))) (\(try seamFloor("deconv_input_grad")))")

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective.loss(logits: net.logits(arrays[0]), ab: arrays[1], binCenters: centers).rebalanced]
        }(net, [lightness, ab]).1.flattened())

        // A few of the transposed convolution's outputs sit within float32 rounding of zero, and relu8_1 passes
        // them on the other side from float64. The gradient below it moves by about 5e-3 for that alone, so the
        // gradients are also taken with relu8_1's side pinned to float64's, which takes the tie out.
        let deconvolved64 = try array("deconv_output64")
        let flipped = (deconvolved .> 0) .!= (deconvolved64 .> 0)
        let flippedMagnitude = MLX.where(flipped, abs(deconvolved), MLXArray(Float(0))).max().item(Float.self)
        print("PARITY eccv16-training: relu8_1 sides that differ from float64: \(flipped.sum().item(Int.self)) of "
              + "\(deconvolved.size), the largest \(flippedMagnitude) from zero")
        let side = (deconvolved64 .> 0).asType(.float32)
        let pinnedGradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            let rectified = net.deconv8_1(net.trunk(arrays[0])) * side
            let logits = net.conv8_313(relu(net.conv8_3(relu(net.conv8_2(rectified)))))
            return [objective.loss(logits: logits, ab: arrays[1], binCenters: centers).rebalanced]
        }(net, [lightness, ab]).1.flattened())
        let trained = gradients.filter { !$0.key.hasPrefix("norm") && !$0.key.hasPrefix("out_ab") }
        let norm = sqrt(trained.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm64 = try array("gradient_norm64").item(Float.self)
        print("PARITY eccv16-training: global gradient norm \(norm) vs \(try array("gradient_norm").item(Float.self)) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-4, 2 * abs(try array("gradient_norm").item(Float.self) - norm64)))
        for name in ["model1.0.weight", "model4.4.weight", "model8.0.weight", "model8.2.weight", "model8.4.weight",
                     "model8.6.weight", "model8.6.bias"] {
            let key = NFKMLXColorizer.remapReferenceKey(name)
            func layout(_ value: MLXArray) -> MLXArray {
                guard value.ndim == 4 else { return value }
                return key == "deconv8_1.weight" ? value.transposed(1, 2, 3, 0) : value.transposed(0, 2, 3, 1)
            }
            let ours = try XCTUnwrap(gradients[key], key), pinned = try XCTUnwrap(pinnedGradients[key], key)
            let theirs = layout(try array("grad::\(name)")), theirs64 = layout(try array("grad64::\(name)"))
            let gradientFloor = distance(theirs, theirs64)
            print("PARITY eccv16-training: \(key) gradient relative error \(distance(ours, theirs)); "
                  + "from float64: ours \(distance(ours, theirs64)), with relu8_1 pinned \(distance(pinned, theirs64)), "
                  + "reference float32 \(gradientFloor)")
            XCTAssertLessThan(distance(ours, theirs64), 1e-2, key)
            XCTAssertLessThan(distance(pinned, theirs64), max(1e-4, 2 * gradientFloor), key)
        }

        net.train(false)
        try NFKMLXColorizer.fineTune(net, examples: { _ in images }, steps: 1)
        net.train(true)
        let after = objective.loss(logits: net.logits(lightness), ab: ab, binCenters: centers)
        let after32 = try array("loss_after_step").asArray(Float.self), after64 = try array("loss_after_step64").asArray(Float.self)
        print("PARITY eccv16-training: loss after one step \(after.crossEntropy.item(Float.self)) / \(after.rebalanced.item(Float.self)) "
              + "vs \(after32) (float64 \(after64))")
        XCTAssertEqual(after.rebalanced.item(Float.self), after64[1], accuracy: max(after64[1] * 1e-4, 2 * abs(after32[1] - after64[1])))
    }

    // RIFE v4's training against the v4.15 training code Practical-RIFE links: the reference's own
    // `Model.update` on the released 4.13.2 network, with the batch doubled by its mirror and the blocks at
    // `[4, 2, 1, 1]`. The last block's frame, the teacher, the loss terms, the gradients and their norm, and the
    // total after one update at 1e-4 with the target encoder moved. Each is also recorded at float64.
    //
    // `IK_RIFE_TRAIN_SRC=reference-sources/practical-rife-train/v4.15/RIFE4.15 IK_VGG19_WEIGHTS=vgg19/vgg19-dcbb9e9d.pth
    //  python run_reference.py rife_v4_training out/rife-v4-training.safetensors --checkpoint converted/rife_v4.safetensors`
    func testRIFEv4TrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RIFEV4_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RIFEV4_TRAINING to a record from run_reference.py rife_v4_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        func floor(_ key: String) throws -> Float { distance(try array(key), try array("\(key)64")) }
        let net = try NFKMLXRIFEv4.network(weightsURL: weights("IK_VAL_RIFEV4"))
        let objective = try NFKMLXRIFEv4Objective(vggWeightsURL: weights("IK_VAL_VGG19"), net: net)
        let scales = try array("scales").asArray(Int32.self).map(Int.init)
        XCTAssertEqual(scales, [4, 2, 1, 1])
        func doubled(_ x: MLXArray) -> MLXArray { concatenated([x, x[0..., 0..., .stride(by: -1)]], axis: 0) }
        let frame0 = try array("frame0"), frame1 = try array("frame1"), middle = try array("middle")
        let timestep = try array("timestep")
        let inputs = [doubled(frame0), doubled(frame1), doubled(middle), concatenated([timestep, timestep], axis: 0)]

        let pass = net.trainingPass(inputs[0], inputs[1], timestep: inputs[3], scales: scales)
        print("PARITY rife-v4-training: frame from float64 \(distance(pass.merged[3], try array("merged64"))) "
              + "(reference float32 \(try floor("merged"))); teacher frame \(distance(pass.teacherMerged, try array("teacher_merged64"))) "
              + "(\(try floor("teacher_merged"))); teacher flow \(distance(pass.teacherFlow, try array("teacher_flow64"))) "
              + "(\(try floor("teacher_flow")))")
        XCTAssertLessThan(distance(pass.merged[3], try array("merged64")), max(1e-5, 2 * (try floor("merged"))))
        XCTAssertLessThan(distance(pass.teacherFlow, try array("teacher_flow64")), max(1e-5, 2 * (try floor("teacher_flow"))))

        let terms = objective.components(pass, target: inputs[2])
        let ours = [terms.l1.item(Float.self), terms.teacher.item(Float.self), terms.consistency.item(Float.self),
                    objective.loss(pass, target: inputs[2]).item(Float.self)]
        let reference = try array("terms").asArray(Float.self), reference64 = try array("terms64").asArray(Float.self)
        print("PARITY rife-v4-training: L1, teacher, consistency, total \(ours) vs \(reference) (float64 \(reference64))")
        for (index, name) in ["L1", "teacher", "consistency", "total"].enumerated() {
            XCTAssertEqual(ours[index], reference64[index],
                           accuracy: max(abs(reference64[index]) * 1e-5, 2 * abs(reference[index] - reference64[index])), name)
        }

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective(net, arrays[0], arrays[1], arrays[2], timestep: arrays[3], scales: scales)]
        }(net, inputs).1.flattened())
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm64 = try array("gradient_norm64").item(Float.self)
        print("PARITY rife-v4-training: global gradient norm \(norm) vs \(try array("gradient_norm").item(Float.self)) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-4, 2 * abs(try array("gradient_norm").item(Float.self) - norm64)))
        for name in ["block0.conv0.0.0.weight", "block0.convblock.7.beta", "block0.lastconv.0.weight",
                     "block2.convblock.3.conv.weight", "block3.conv0.1.0.weight", "block3.lastconv.0.bias",
                     "encode.cnn0.weight", "encode.cnn3.weight"] {
            let key = NFKMLXRIFEv4.remapReferenceKey(name)
            func layout(_ value: MLXArray) -> MLXArray {
                guard value.ndim == 4 else { return value }
                let transposed = key.hasSuffix("lastconv.weight") || key.hasSuffix("cnn3.weight")
                return transposed ? value.transposed(1, 2, 3, 0) : value.transposed(0, 2, 3, 1)
            }
            let mine = try XCTUnwrap(gradients[key], key)
            let theirs = layout(try array("grad::\(name)")), theirs64 = layout(try array("grad64::\(name)"))
            let gradientFloor = distance(theirs, theirs64)
            print("PARITY rife-v4-training: \(key) gradient relative error \(distance(mine, theirs)); "
                  + "from float64: ours \(distance(mine, theirs64)), reference float32 \(gradientFloor)")
            XCTAssertLessThan(distance(mine, theirs64), max(1e-4, 2 * gradientFloor), key)
        }

        // One update of the reference optimizer at 1e-4, clipped at 1, through the trainer the recipe runs, with
        // the target encoder moved after it.
        let target = Dictionary(uniqueKeysWithValues: objective.targetEncoder.parameters().flattened().map { ($0.0, $0.1 * 1) })
        let parametersBefore = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        try NFKMLXFineTune.run(net, freezing: {}, optimizer: nil, reference: { NFKMLXRIFEv4.referenceOptimizer() },
                               referenceSchedule: { .constant }, steps: 1, arrays: { _ in inputs },
                               loss: { net, arrays in objective(net, arrays[0], arrays[1], arrays[2], timestep: arrays[3], scales: scales) },
                               clipGradientNorm: 1, constraint: { objective.updateTarget(from: $0) })
        let parametersAfter = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for name in ["block0.conv0.0.0.weight", "block0.convblock.7.beta", "block0.lastconv.0.weight",
                     "block2.convblock.3.conv.weight", "block3.conv0.1.0.weight", "block3.lastconv.0.bias",
                     "encode.cnn0.weight", "encode.cnn3.weight"] {
            let key = NFKMLXRIFEv4.remapReferenceKey(name)
            func layout(_ value: MLXArray) -> MLXArray {
                guard value.ndim == 4 else { return value }
                let transposed = key.hasSuffix("lastconv.weight") || key.hasSuffix("cnn3.weight")
                return transposed ? value.transposed(1, 2, 3, 0) : value.transposed(0, 2, 3, 1)
            }
            let step = parametersAfter[key]! - parametersBefore[key]!
            let step64 = layout(try array("step64::\(name)")), step32 = layout(try array("step::\(name)"))
            let signs = ((step .> 0) .!= (step64 .> 0)).sum().item(Int.self)
            let referenceSigns = ((step32 .> 0) .!= (step64 .> 0)).sum().item(Int.self)
            let differs = (step .> 0) .!= (step64 .> 0)
            let flippedGradient = MLX.where(differs, abs(layout(try array("grad64::\(name)"))), MLXArray(Float(0))).max()
            print("PARITY rife-v4-training: \(key) step from float64 \(distance(step, step64)) (reference float32 "
                  + "\(distance(step32, step64))); signs that differ from float64: ours \(signs), the reference's float32 "
                  + "\(referenceSigns), of \(step.size), the largest float64 gradient among ours \(flippedGradient.item(Float.self))")
        }
        // The target is the reference's `soft_update`: 0.99 of itself and 0.01 of the updated encoder.
        let encoderAfter = Dictionary(uniqueKeysWithValues: net.encode.parameters().flattened())
        for (key, value) in objective.targetEncoder.parameters().flattened() {
            let expected = target[key]! * 0.99 + encoderAfter[key]! * 0.01
            XCTAssertLessThanOrEqual(abs(value - expected).max().item(Float.self),
                                     abs(expected).max().item(Float.self).ulp, key)
        }
        let move = objective.targetEncoder.parameters().flattened().map { abs($0.1 - target[$0.0]!).max().item(Float.self) }.max()!
        // Adam's first update moves each weight by about the rate in its gradient's direction, so a gradient
        // within float32 rounding of zero steps the other way from float64's; a bias, whose gradient sums over
        // every position, is the likeliest. The pinned update takes float64's step wherever the signs differ,
        // over every tensor, from float64's updated weights.
        func released(_ name: String) -> (key: String, value: (MLXArray) -> MLXArray) {
            let key = NFKMLXRIFEv4.remapReferenceKey(name)
            return (key, { value in
                if key.hasSuffix(".beta") {
                    return value.transposed(0, 2, 3, 1)
                }
                guard value.ndim == 4 else { return value }
                let transposed = key.hasSuffix("lastconv.weight") || key.hasSuffix("cnn3.weight")
                return transposed ? value.transposed(1, 2, 3, 0) : value.transposed(0, 2, 3, 1)
            })
        }
        var stepErrors = [(key: String, error: Float, flips: Int)]()
        var updated64 = [(String, MLXArray)](), pinned = [(String, MLXArray)]()
        for (recorded, value) in arrays where recorded.hasPrefix("after64::") {
            let mapping = released(String(recorded.dropFirst("after64::".count)))
            let before = parametersBefore[mapping.key]!
            let step = parametersAfter[mapping.key]! - before, step64 = mapping.value(value) - before
            let differs = (step .> 0) .!= (step64 .> 0)
            updated64.append((mapping.key, mapping.value(value)))
            pinned.append((mapping.key, before + MLX.where(differs, step64, step)))
            stepErrors.append((mapping.key, distance(step, step64), differs.sum().item(Int.self)))
        }
        let worst = stepErrors.sorted { $0.error > $1.error }.prefix(6)
            .map { "\($0.key) \($0.error) (\($0.flips) signs)" }.joined(separator: ", ")
        print("PARITY rife-v4-training: every step from float64, the worst of \(stepErrors.count): \(worst); "
              + "signs that differ in all: \(stepErrors.map(\.flips).reduce(0, +))")
        XCTAssertEqual(stepErrors.count, net.parameters().flattened().count)

        let lossAfter = objective(net, inputs[0], inputs[1], inputs[2], timestep: inputs[3], scales: scales).item(Float.self)
        let after64 = try array("loss_after_step64").item(Float.self)
        let after32 = try array("loss_after_step").item(Float.self)
        net.update(parameters: ModuleParameters.unflattened(pinned))
        let pinnedAfter = objective(net, inputs[0], inputs[1], inputs[2], timestep: inputs[3], scales: scales).item(Float.self)
        print("PARITY rife-v4-training: total after one update \(lossAfter), with float64's step signs pinned \(pinnedAfter), "
              + "vs \(after32) (float64 \(after64)); target encoder moved \(move) vs "
              + "\(try array("target_move64").item(Float.self))")
        XCTAssertEqual(lossAfter, after64, accuracy: abs(after64) * 1e-3)
        XCTAssertEqual(pinnedAfter, after64, accuracy: max(abs(after64) * 1e-4, 2 * abs(after32 - after64)))

        // Our forward on float64's updated weights and target, which tells a step that differs from a forward
        // that does.
        let target64 = arrays.filter { $0.key.hasPrefix("target_after64::") }.map { recorded, value -> (String, MLXArray) in
            let mapping = released("encode." + recorded.dropFirst("target_after64::".count))
            return (String(mapping.key.dropFirst("encode.".count)), mapping.value(value))
        }
        net.update(parameters: ModuleParameters.unflattened(updated64))
        objective.targetEncoder.update(parameters: ModuleParameters.unflattened(target64))
        let onFloat64Weights = objective(net, inputs[0], inputs[1], inputs[2], timestep: inputs[3], scales: scales).item(Float.self)
        print("PARITY rife-v4-training: total on float64's updated weights and target \(onFloat64Weights) (float64 \(after64))")
        XCTAssertEqual(onFloat64Weights, after64, accuracy: max(abs(after64) * 1e-5, 2 * abs(after32 - after64)))
        // The first update moves each weight by about the rate, so the target moves about 1e-6, which the
        // float32 difference of weights near 10 measures to within one unit in the last place.
        let largestTarget = target.values.map { abs($0).max().item(Float.self) }.max()!
        XCTAssertEqual(move, try array("target_move64").item(Float.self), accuracy: largestTarget.ulp)
    }

    // Zero-DCE++'s training against Li-Chongyi/Zero-DCE_extension's own `Zero-DCE++` code at 09f202b: the released
    // `enhance_net_nopool` with `Myloss.py`'s losses weighted as `lowlight_train.py` weights them, at the script's
    // scale factor 1 and the released 12. The enhanced image, the curve map, the four terms, the gradients and their
    // norm, and the total after one clipped step of the script's Adam. Each is also recorded at float64.
    //
    // `IK_ZERO_DCE_PLUS_TRAIN_SRC=sources/refsrc/zerodce_pp
    //  python run_reference.py zero_dce_plus_training out/zero-dce-plus-training.safetensors --checkpoint zerodce2/Epoch99.pth`
    func testZeroDCEPlusTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_ZERO_DCE_PLUS_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_ZERO_DCE_PLUS_TRAINING to a record from run_reference.py zero_dce_plus_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func values(_ key: String) throws -> [Float] { try array(key).asArray(Float.self) }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let photos = try array("images")

        for scale in [1, 12] {
            let prefix = "s\(scale)::"
            let net = try NFKMLXZeroDCEPlus.network(weightsURL: weights("IK_VAL_ZERO_DCE_PLUS"))
            let objective = NFKMLXZeroDCEPlusObjective(scaleFactor: scale)

            let (enhanced, curve) = net.enhancedWithCurve(photos, scaleFactor: scale)
            for (name, ours) in [("enhanced", enhanced), ("curve", curve)] {
                let floor = distance(try array(prefix + name), try array(prefix + "f64::" + name))
                let error = distance(ours, try array(prefix + "f64::" + name))
                print("PARITY zero-dce-plus-training: scale \(scale) \(name) from float64 \(error) (reference float32 \(floor))")
                XCTAssertLessThan(error, max(1e-7, 2 * floor), "\(name) at scale \(scale)")
            }

            let terms = [objective.smoothnessWeight * NFKMLXZeroDCELoss.illuminationSmoothness(curve),
                         objective.spatialWeight * NFKMLXZeroDCELoss.spatialConsistency(enhanced, original: photos),
                         objective.colorWeight * NFKMLXZeroDCELoss.colorConstancy(enhanced),
                         objective.exposureWeight * NFKMLXZeroDCELoss.exposure(enhanced, wellExposedLevel: objective.wellExposedLevel)]
                .map { $0.item(Float.self) }
            let terms32 = try values(prefix + "terms"), terms64 = try values(prefix + "f64::terms")
            for (index, name) in ["smoothness", "spatial", "color", "exposure"].enumerated() {
                print("PARITY zero-dce-plus-training: scale \(scale) \(name) \(terms[index]) vs \(terms32[index]) (float64 \(terms64[index]))")
                XCTAssertEqual(terms[index], terms64[index],
                               accuracy: max(abs(terms64[index]) * 1e-5, 2 * abs(terms32[index] - terms64[index])), "\(name) at scale \(scale)")
            }
            let loss = objective(net, photos).item(Float.self)
            let loss32 = try values(prefix + "loss")[0], loss64 = try values(prefix + "f64::loss")[0]
            XCTAssertEqual(loss, loss64, accuracy: max(abs(loss64) * 1e-5, 2 * abs(loss32 - loss64)))

            let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
                [objective(net, arrays[0])]
            }(net, [photos]).1.flattened())
            let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
            let norm32 = try values(prefix + "gradient_norm")[0], norm64 = try values(prefix + "f64::gradient_norm")[0]
            print("PARITY zero-dce-plus-training: scale \(scale) global gradient norm \(norm) vs \(norm32) (float64 \(norm64))")
            XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-4, 2 * abs(norm32 - norm64)))
            for name in ["e_conv1.depth_conv.weight", "e_conv1.point_conv.weight", "e_conv4.depth_conv.bias",
                         "e_conv7.point_conv.weight", "e_conv7.point_conv.bias"] {
                func layout(_ value: MLXArray) -> MLXArray { value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value }
                let ours = try XCTUnwrap(gradients[name], name)
                let theirs = layout(try array(prefix + "grad::" + name)), theirs64 = layout(try array(prefix + "f64::grad::" + name))
                let floor = distance(theirs, theirs64)
                print("PARITY zero-dce-plus-training: scale \(scale) \(name) gradient relative error \(distance(ours, theirs)); "
                      + "from float64: ours \(distance(ours, theirs64)), reference float32 \(floor)")
                XCTAssertLessThan(distance(ours, theirs64), max(1e-7, 2 * floor), "\(name) at scale \(scale)")
            }

            try NFKMLXZeroDCEPlus.fineTune(net, photos: { _ in photos }, objective: objective, steps: 1)
            let lossAfter = objective(net, photos).item(Float.self)
            let after32 = try values(prefix + "loss_after_step")[0], after64 = try values(prefix + "f64::loss_after_step")[0]
            print("PARITY zero-dce-plus-training: scale \(scale) loss after one step \(lossAfter) vs \(after32) (float64 \(after64))")
            XCTAssertEqual(lossAfter, after64, accuracy: max(abs(after64) * 1e-5, 2 * abs(after32 - after64)), "scale \(scale)")
        }
    }

    // Demucs v2's training against the v2 branch's own `train.py` and `augment.py` (64ed2cb) on the released
    // checkpoint: the unpadded estimate, the L1 loss over the stems trimmed to its middle, the global gradient
    // norm and eight gradients across the encoder, the bidirectional LSTM, and the decoder, and the loss after
    // one step of its Adam, each held to float64's within twice the reference's own float32 distance. The
    // augmentation chain replays the reference's draws.
    func testDemucsTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_DEMUCS_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_DEMUCS_TRAINING to a record from run_reference.py demucs_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func values(_ key: String) throws -> [Float] { try array(key).asArray(Float.self) }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let stems = try array("stems")
        let net = try NFKMLXDemucs.network(weightsURL: weights("IK_VAL_DEMUCS"))
        let objective = NFKMLXDemucsObjective()
        net.train(true)

        let estimate = net.estimate(stems.sum(axis: 1).transposed(0, 2, 1))
        let stemsFirst = estimate.reshaped([estimate.dim(0), estimate.dim(1), 4, 2]).transposed(0, 2, 3, 1)
        let estimateFloor = distance(try array("estimate"), try array("f64::estimate"))
        let estimateError = distance(stemsFirst, try array("f64::estimate"))
        print("PARITY demucs-training: estimate from float64 \(estimateError) (reference float32 \(estimateFloor))")
        XCTAssertLessThan(estimateError, max(1e-7, 2 * estimateFloor))

        let loss = objective(net, stems).item(Float.self)
        let loss32 = try values("loss")[0], loss64 = try values("f64::loss")[0]
        print("PARITY demucs-training: loss \(loss) vs \(loss32) (float64 \(loss64))")
        XCTAssertEqual(loss, loss64, accuracy: max(abs(loss64) * 1e-5, 2 * abs(loss32 - loss64)))

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective(net, arrays[0])]
        }(net, [stems]).1.flattened())
        // The reference's LSTM carries two biases that each receive the folded bias's gradient, so its norm
        // counts that gradient twice.
        let recurrentBiases = gradients.filter { $0.key.hasPrefix("lstm.") && $0.key.hasSuffix(".bias") && !$0.key.contains("linear") }
        let squares = gradients.values.map { square($0).sum() } + recurrentBiases.values.map { square($0).sum() }
        let norm = sqrt(squares.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm32 = try values("gradient_norm")[0], norm64 = try values("f64::gradient_norm")[0]
        print("PARITY demucs-training: global gradient norm \(norm) vs \(norm32) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-4, 2 * abs(norm32 - norm64)))
        let named: [(reference: String, ours: String, layout: (MLXArray) -> MLXArray)] = [
            ("encoder.0.0.weight", "encoder.0.conv1.weight", { $0.transposed(0, 2, 1) }),
            ("encoder.5.2.bias", "encoder.5.conv2.bias", { $0 }),
            ("lstm.lstm.weight_ih_l0", "lstm.lstm.0.Wx", { $0 }),
            ("lstm.lstm.bias_ih_l1_reverse", "lstm.reverse.1.bias", { $0 }),
            ("lstm.linear.weight", "lstm.linear.weight", { $0 }),
            ("decoder.0.0.weight", "decoder.0.conv1.weight", { $0.transposed(0, 2, 1) }),
            ("decoder.5.2.weight", "decoder.5.convt.conv.weight", { $0.transposed(1, 2, 0).expandedDimensions(axis: 2) }),
            ("decoder.5.2.bias", "decoder.5.convt.conv.bias", { $0 }),
        ]
        for (reference, name, layout) in named {
            let ours = try XCTUnwrap(gradients[name], name)
            let theirs = layout(try array("grad::" + reference)), theirs64 = layout(try array("f64::grad::" + reference))
            let floor = distance(theirs, theirs64)
            print("PARITY demucs-training: \(name) gradient from float64: ours \(distance(ours, theirs64)), "
                  + "reference float32 \(floor)")
            XCTAssertLessThan(distance(ours, theirs64), max(1e-7, 2 * floor), name)
        }

        try NFKMLXDemucs.fineTune(net, stems: { _ in stems }, augmentation: nil, steps: 1)
        net.train(true)
        let lossAfter = objective(net, stems).item(Float.self)
        let after32 = try values("loss_after_step")[0], after64 = try values("f64::loss_after_step")[0]
        print("PARITY demucs-training: loss after one step \(lossAfter) vs \(after32) (float64 \(after64))")
        XCTAssertEqual(lossAfter, after64, accuracy: max(abs(after64) * 1e-5, 2 * abs(after32 - after64)))

        // The v2 branch's remix takes no probability draw; the port draws one, which a probability of 1 ignores.
        var draws = try replayedDemucsDraws(arrays)
        draws.units.append(0)
        let augmented = NFKMLXDemucsAugmentation(shift: 16, signBeforeChannels: true).apply(try array("augment::stems"), draws: &draws)
        let augmentDifference = abs(augmented - (try array("augment::out"))).max().item(Float.self)
        print("PARITY demucs-training: augmentation worst \(augmentDifference)")
        XCTAssertLessThan(augmentDifference, 1e-6)
        XCTAssertTrue(draws.units.isEmpty && draws.integers.isEmpty && draws.uniforms.isEmpty, "every recorded draw is consumed")
    }

    // Hybrid Transformer Demucs's training against demucs 4.0.1's own `solver.py`, `augment.py`, and
    // `get_optimizer`, on the released drums model of `htdemucs_ft` with its dropout at zero: the estimate at
    // the clip's own length through both branches, the drums and the equally weighted losses, the global
    // gradient norm before the clip and ten gradients across both branches, the transformer, and the
    // spectrogram branch's last decoder, and the loss after one step of the fine-tune's AdamW with the
    // transformer's decay and the clip at 5, each held to float64's within twice the reference's own float32
    // distance. The augmentation chain replays the reference's draws.
    func testHTDemucsTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_HTDEMUCS_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_HTDEMUCS_TRAINING to a record from run_reference.py htdemucs_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func values(_ key: String) throws -> [Float] { try array(key).asArray(Float.self) }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let stems = try array("stems")
        var configuration = NFKMLXHTDemucsConfiguration.htdemucs
        configuration.transformerDropout = 0
        let net = try NFKMLXHTDemucs.network(weightsURL: weights("IK_VAL_HTDEMUCS_FT_1"), configuration: configuration)
        let objective = NFKMLXDemucsObjective.stem(0, of: 4)
        net.train(true)

        let estimate = net.estimate(stems.sum(axis: 1))
        let estimateFloor = distance(try array("estimate"), try array("f64::estimate"))
        let estimateError = distance(estimate, try array("f64::estimate"))
        print("PARITY htdemucs-training: estimate from float64 \(estimateError) (reference float32 \(estimateFloor))")
        XCTAssertLessThan(estimateError, max(1e-7, 2 * estimateFloor))

        for (key, ours) in [("loss", objective.loss(estimate: estimate, sources: stems)),
                            ("loss_equal", NFKMLXDemucsObjective().loss(estimate: estimate, sources: stems))] {
            let value = ours.item(Float.self), value32 = try values(key)[0], value64 = try values("f64::" + key)[0]
            print("PARITY htdemucs-training: \(key) \(value) vs \(value32) (float64 \(value64))")
            XCTAssertEqual(value, value64, accuracy: max(abs(value64) * 1e-5, 2 * abs(value32 - value64)), key)
        }

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective(net, arrays[0])]
        }(net, [stems]).1.flattened())
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm32 = try values("gradient_norm")[0], norm64 = try values("f64::gradient_norm")[0]
        print("PARITY htdemucs-training: global gradient norm \(norm) vs \(norm32) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-4, 2 * abs(norm32 - norm64)))
        // The loader's own layout rules: a transposed convolution rotates the other way from a forward one,
        // and the channel samplers are 1×1 convolutions held as linear layers.
        func layout(_ name: String, _ value: MLXArray) -> MLXArray {
            if name.hasSuffix("conv_tr.weight") {
                return value.ndim == 4 ? value.transposed(1, 2, 3, 0) : value.transposed(1, 2, 0)
            }
            if name.hasPrefix("channel_") && value.ndim == 3 { return value.squeezed(axis: 2) }
            if value.ndim == 4 { return value.transposed(0, 2, 3, 1) }
            if value.ndim == 3 { return value.transposed(0, 2, 1) }
            return value
        }
        for reference in ["encoder.0.conv.weight", "tencoder.0.conv.weight", "freq_emb.embedding.weight",
                          "channel_upsampler.weight", "encoder.1.dconv.layers.0.6.scale",
                          "crosstransformer.layers.0.self_attn.in_proj_weight",
                          "crosstransformer.layers.1.cross_attn.out_proj.bias", "crosstransformer.layers_t.4.gamma_2.scale",
                          "decoder.3.conv_tr.weight", "tdecoder.3.conv_tr.bias"] {
            let name = NFKMLXHTDemucs.remapReferenceKey(reference)
            let ours = try XCTUnwrap(gradients[name], name)
            let theirs = layout(name, try array("grad::" + reference)), theirs64 = layout(name, try array("f64::grad::" + reference))
            let floor = distance(theirs, theirs64)
            print("PARITY htdemucs-training: \(name) gradient from float64: ours \(distance(ours, theirs64)), "
                  + "reference float32 \(floor)")
            XCTAssertLessThan(distance(ours, theirs64), max(1e-7, 2 * floor), name)
        }

        var recipe = NFKMLXHTDemucsTrainingRecipe.htdemucsFineTune
        recipe.augmentation = nil
        try NFKMLXHTDemucs.fineTune(net, stems: { _ in stems }, objective: objective, recipe: recipe, steps: 1)
        net.train(true)
        let lossAfter = objective(net, stems).item(Float.self)
        let after32 = try values("loss_after_step")[0], after64 = try values("f64::loss_after_step")[0]
        print("PARITY htdemucs-training: loss after one step \(lossAfter) vs \(after32) (float64 \(after64))")
        XCTAssertEqual(lossAfter, after64, accuracy: max(abs(after64) * 1e-5, 2 * abs(after32 - after64)))

        var draws = try replayedDemucsDraws(arrays)
        let augmented = NFKMLXDemucsAugmentation(shift: 16).apply(try array("augment::stems"), draws: &draws)
        let augmentDifference = abs(augmented - (try array("augment::out"))).max().item(Float.self)
        print("PARITY htdemucs-training: augmentation worst \(augmentDifference)")
        XCTAssertLessThan(augmentDifference, 1e-6)
        XCTAssertTrue(draws.units.isEmpty && draws.integers.isEmpty && draws.uniforms.isEmpty, "every recorded draw is consumed")
    }

    /// A Demucs training record's augmentation draws, each kind in the order the reference took them.
    private func replayedDemucsDraws(_ arrays: [String: MLXArray]) throws -> NFKDemucsReplayedDraws {
        func sequence(_ kind: String) -> [MLXArray] {
            (0...).lazy.map { arrays["augment::\(kind)::\($0)"] }.prefix { $0 != nil }.map { $0! }
        }
        let units = try XCTUnwrap(arrays["augment::units"], "augment::units").asArray(Float.self).map(Double.init)
        return NFKDemucsReplayedDraws(units: units,
                                      integers: sequence("integers").map { $0.asArray(Int32.self).map(Int.init) },
                                      uniforms: sequence("uniforms").map { $0.asArray(Float.self) })
    }

    // NAFNet's training against megvii-research's own basicsr (2b4af71) on the released SIDD width-32 denoiser:
    // the restoration, `PSNRLoss`, the global gradient norm before `clip_grad_norm_`'s 0.01 and ten gradients
    // through the depthwise convolutions, the channel attention, the norms, `beta` and `gamma`, the upsampler,
    // and the ending, then the loss after one step of the option file's AdamW, each held to float64's within
    // twice the reference's own float32 distance. The paired crop and flips replay the reference's draws.
    func testNAFNetTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_NAFNET_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_NAFNET_TRAINING to a record from run_reference.py nafnet_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func values(_ key: String) throws -> [Float] { try array(key).asArray(Float.self) }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let degraded = try array("degraded"), clean = try array("clean")
        let net = try NFKMLXNAFNet.network(weightsURL: weights("IK_VAL_NAFNET"), configuration: .sidd)
        let objective = NFKMLXNAFNetObjective()
        net.train(true)

        let restored = net(degraded)
        let restoredFloor = distance(try array("restored"), try array("f64::restored"))
        let restoredError = distance(restored, try array("f64::restored"))
        print("PARITY nafnet-training: restoration from float64 \(restoredError) (reference float32 \(restoredFloor))")
        XCTAssertLessThan(restoredError, max(1e-7, 2 * restoredFloor))

        let loss = objective.loss(restored: restored, target: clean).item(Float.self)
        let loss32 = try values("loss")[0], loss64 = try values("f64::loss")[0]
        print("PARITY nafnet-training: loss \(loss) vs \(loss32) (float64 \(loss64))")
        XCTAssertEqual(loss, loss64, accuracy: max(abs(loss64) * 1e-5, 2 * abs(loss32 - loss64)))

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective(net, arrays[0], arrays[1])]
        }(net, [degraded, clean]).1.flattened())
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm32 = try values("gradient_norm")[0], norm64 = try values("f64::gradient_norm")[0]
        print("PARITY nafnet-training: global gradient norm \(norm) vs \(norm32) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-4, 2 * abs(norm32 - norm64)))
        for reference in ["intro.weight", "encoders.0.0.norm1.weight", "encoders.3.7.conv2.weight", "encoders.1.1.conv4.bias",
                          "downs.2.weight", "middle_blks.0.beta", "middle_blks.11.sca.1.weight", "ups.0.0.weight",
                          "decoders.3.1.gamma", "ending.bias"] {
            let name = NFKMLXNAFNet.remapReferenceKey(reference)
            let ours = try XCTUnwrap(gradients[name], name)
            // `beta` and `gamma` are `[1, C, 1, 1]` in the reference and `[1, 1, 1, C]` here; a convolution's
            // kernel moves its input channels last.
            func layout(_ value: MLXArray) -> MLXArray {
                if reference.hasSuffix("beta") || reference.hasSuffix("gamma") { return value.reshaped(ours.shape) }
                return value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            }
            let theirs = layout(try array("grad::" + reference)), theirs64 = layout(try array("f64::grad::" + reference))
            let floor = distance(theirs, theirs64)
            print("PARITY nafnet-training: \(name) gradient from float64: ours \(distance(ours, theirs64)), "
                  + "reference float32 \(floor)")
            XCTAssertLessThan(distance(ours, theirs64), max(1e-7, 2 * floor), name)
        }

        var recipe = NFKMLXNAFNetTrainingRecipe.sidd
        recipe.augmentation = nil
        try NFKMLXNAFNet.fineTune(net, examples: { _ in (degraded, clean) }, recipe: recipe, steps: 1)
        net.train(true)
        let lossAfter = objective(net, degraded, clean).item(Float.self)
        let after32 = try values("loss_after_step")[0], after64 = try values("f64::loss_after_step")[0]
        print("PARITY nafnet-training: loss after one step \(lossAfter) vs \(after32) (float64 \(after64))")
        XCTAssertEqual(lossAfter, after64, accuracy: max(abs(after64) * 1e-5, 2 * abs(after32 - after64)))

        let halves = try values("augment::draws")
        var draws = NFKDenoiserReplayedDraws(
            values: Swift.stride(from: 0, to: halves.count, by: 2).map { Double(halves[$0]) + Double(halves[$0 + 1]) },
            permutationValues: [], offsetValues: [])
        let (outDegraded, outClean) = NFKMLXNAFNetAugmentation(patchSize: 32, flip: true, rotation: true)
            .apply(degraded: try array("augment::degraded"), clean: try array("augment::clean"), draws: &draws)
        let augmentDifference = max(abs(outDegraded - (try array("augment::out_degraded"))).max().item(Float.self),
                                    abs(outClean - (try array("augment::out_clean"))).max().item(Float.self))
        print("PARITY nafnet-training: augmentation worst \(augmentDifference); \(draws.values.count) draws left")
        XCTAssertEqual(augmentDifference, 0)
        XCTAssertTrue(draws.values.isEmpty, "every recorded draw is consumed")
    }

    // Fast style transfer's training against the PyTorch examples' own `neural_style.py train` (acc295dc) on
    // torchvision's VGG-16 and a 72×80 style image, in two states of `TransformerNet`. `fresh` is the network
    // the reference's seed draws, on two 64-pixel content images. `trained` is that network after 300 of the
    // reference's updates, on one 32-pixel image whose float64 forward keeps every ReLU input and max-pool gap
    // clear of a tie. Both states run in float64 on the CPU and match the reference's float64 to 1e-10: the
    // stylized output, both weighted terms, thirteen gradients, and the global norm. A fresh network's output
    // is nearly flat, so VGG's max-pools sit on near-ties that float32 resolves by chance, and its float32
    // figures are printed. The trained state holds each float32 figure to float64's within twice the
    // reference's own float32 distance, the loss after one step of the reference's Adam included.
    func testStyleTransferTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_STYLE_TRANSFER_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_STYLE_TRANSFER_TRAINING to a record from run_reference.py style_transfer_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let vggURL = try weights("IK_VAL_VGG16")
        for state in ["fresh", "trained"] {
            try checkStyleTransferTrainingInFloat64(arrays, state: state, vggURL: vggURL)
            try checkStyleTransferTrainingInFloat32(arrays, state: state, vggURL: vggURL, asserting: state == "trained")
        }
        for kind in ["transformer", "vgg_relu", "vgg_pool"] {
            let margin = try XCTUnwrap(arrays["trained::margin::" + kind]).item(Float.self)
            let fresh = try XCTUnwrap(arrays["fresh::margin::" + kind]).item(Float.self)
            print("PARITY style-transfer-training: trained \(kind) margin \(margin) (fresh \(fresh))")
            XCTAssertGreaterThan(margin, kind == "transformer" ? 2e-5 : 5e-6, "the trained record keeps every \(kind) kink clear")
        }
    }

    /// The gradients the style transfer record carries. A bias whose constant reaches an instance norm
    /// through linear layers alone is left out, the convolutions' and each residual block's second norm's:
    /// the norm subtracts it back out, so its gradient is rounding residue in both implementations.
    static let styleTransferTrainingGradients = [
        "conv1.conv2d.weight", "in1.weight", "in1.bias", "conv3.conv2d.weight", "res2.conv1.conv2d.weight",
        "res4.in2.weight", "res5.in1.bias", "deconv1.conv2d.weight", "in4.bias", "deconv2.conv2d.weight",
        "in5.weight", "deconv3.conv2d.weight", "deconv3.conv2d.bias",
    ]

    /// The record's network for `state`, its parameters moved into this module's layout and `dtype`.
    private func styleTransferNetwork(_ arrays: [String: MLXArray], state: String, dtype: DType) throws -> NFKMLXStyleTransferNet {
        let prefix = state + "::init::"
        let net = NFKMLXStyleTransferNet()
        try NFKMLXWeights.apply(arrays.compactMap { key, value in
            key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), Self.styleTransferLayout(value).asType(dtype)) : nil
        }, to: net, verifyShapes: true)
        return net
    }

    /// A torch convolution kernel `[O, I, kH, kW]` as MLX's `[O, kH, kW, I]`; any other tensor as it is.
    private static func styleTransferLayout(_ value: MLXArray) -> MLXArray {
        value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
    }

    private func checkStyleTransferTrainingInFloat64(_ arrays: [String: MLXArray], state: String, vggURL: URL) throws {
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        try Device.withDefaultDevice(.cpu) {
            func exact(_ key: String) throws -> MLXArray {
                try array("\(state)::f64::\(key)").asType(.float64) + array("\(state)::f64lo::\(key)").asType(.float64)
            }
            func distance(_ a: MLXArray, _ b: MLXArray) -> Double {
                sqrt(square(a - b).sum()).item(Double.self) / sqrt(square(b).sum()).item(Double.self)
            }
            let net = try styleTransferNetwork(arrays, state: state, dtype: .float64)
            let trunk = try NFKMLXVGG16Features(weightsURL: vggURL)
            trunk.update(parameters: ModuleParameters.unflattened(trunk.parameters().flattened().map { ($0.0, $0.1.asType(.float64)) }))
            let objective = NFKMLXStyleTransferObjective(perceptualNetwork: trunk, styleImage: try array("style"))
            // The reference scales its float32 pixels by 255 before it widens them.
            let pixels = (try array(state + "::content") * 255).asType(.float64)

            var worst = distance(net(pixels), try exact("stylized"))
            let terms = objective.components(stylized: net(pixels), content: pixels)
            for (name, term) in [("content_loss", terms.content), ("style_loss", terms.style)] {
                worst = max(worst, distance(term.reshaped([1]), try exact(name)))
            }
            // mlx's `vjp` copies an already evaluated primal on its own default device, the GPU, which has no
            // float64; the scope above does not reach it. A primal produced here, on the CPU, is copied here.
            let parameters = net.trainableParameters().flattened()
            let (_, seeded) = vjp({ arrays in
                net.update(parameters: ModuleParameters.unflattened(Array(zip(parameters.map(\.0), arrays))))
                return [objective.loss(stylized: net(pixels), content: pixels)]
            }, primals: parameters.map { $0.1 * 1 }, cotangents: [MLXArray(1.0, dtype: .float64)])
            let gradients = Dictionary(uniqueKeysWithValues: zip(parameters.map(\.0), seeded))
            let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(0.0, dtype: .float64), +))
            worst = max(worst, distance(norm.reshaped([1]), try exact("gradient_norm")))
            for name in Self.styleTransferTrainingGradients {
                let ours = try XCTUnwrap(gradients[name], name)
                worst = max(worst, distance(ours, Self.styleTransferLayout(try exact("grad::" + name))))
            }
            print("PARITY style-transfer-training: \(state) float64 on the CPU, worst distance from the reference's float64 \(worst)")
            XCTAssertLessThan(worst, 1e-10, "the \(state) state's float64 step is the reference's")
        }
    }

    private func checkStyleTransferTrainingInFloat32(_ arrays: [String: MLXArray], state: String, vggURL: URL,
                                                    asserting: Bool) throws {
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays["\(state)::\(key)"], key) }
        func value(_ key: String) throws -> Float { try array(key).item(Float.self) }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let net = try styleTransferNetwork(arrays, state: state, dtype: .float32)
        let objective = try NFKMLXStyleTransferObjective(vggWeightsURL: vggURL, styleImage: try XCTUnwrap(arrays["style"]))
        let content = try array("content")
        let pixels = content * 255

        let stylized = net(pixels)
        let stylizedFloor = distance(try array("stylized"), try array("f64::stylized"))
        let stylizedError = distance(stylized, try array("f64::stylized"))
        print("PARITY style-transfer-training: \(state) stylized from float64 \(stylizedError) (reference float32 \(stylizedFloor))")
        if asserting { XCTAssertLessThan(stylizedError, max(1e-7, 2 * stylizedFloor)) }

        let terms = objective.components(stylized: stylized, content: pixels)
        for (name, term) in [("content_loss", terms.content), ("style_loss", terms.style)] {
            let ours = term.item(Float.self), theirs = try value(name), theirs64 = try value("f64::" + name)
            print("PARITY style-transfer-training: \(state) \(name) \(ours) vs \(theirs) (float64 \(theirs64))")
            if asserting { XCTAssertEqual(ours, theirs64, accuracy: max(abs(theirs64) * 1e-6, 2 * abs(theirs - theirs64)), name) }
        }

        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, inputs in
            [objective(net, inputs[0])]
        }(net, [content]).1.flattened())
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm32 = try value("gradient_norm"), norm64 = try value("f64::gradient_norm")
        print("PARITY style-transfer-training: \(state) global gradient norm \(norm) vs \(norm32) (float64 \(norm64))")
        if asserting { XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-6, 2 * abs(norm32 - norm64))) }
        for name in Self.styleTransferTrainingGradients {
            let ours = try XCTUnwrap(gradients[name], name)
            let theirs = Self.styleTransferLayout(try array("grad::" + name))
            let theirs64 = Self.styleTransferLayout(try array("f64::grad::" + name))
            let floor = distance(theirs, theirs64)
            print("PARITY style-transfer-training: \(state) \(name) gradient from float64: ours \(distance(ours, theirs64)), "
                  + "reference float32 \(floor)")
            if asserting { XCTAssertLessThan(distance(ours, theirs64), max(1e-7, 2 * floor), name) }
        }

        try NFKMLXStyleTransfer.fineTune(net, contentImages: { _ in content }, objective: objective, steps: 1)
        let lossAfter = objective(net, content).item(Float.self)
        let after32 = try value("loss_after_step"), after64 = try value("f64::loss_after_step")
        print("PARITY style-transfer-training: \(state) loss after one step \(lossAfter) vs \(after32) (float64 \(after64))")
        if asserting { XCTAssertEqual(lossAfter, after64, accuracy: max(abs(after64) * 1e-6, 2 * abs(after32 - after64))) }
    }

    // AdaIN's training against naoto0804's own `train.py` (47950d0) on the released normalized VGG and
    // decoder: the decoded image, `net.Net.forward`'s content and style terms, the global gradient norm and
    // the gradient of every decoder convolution, then the loss after one step of the reference's Adam at
    // its first rate, each held to float64's within twice the reference's own float32 distance. The random
    // crops replay torchvision's draws.
    func testAdaINTrainingMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_ADAIN_TRAINING"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_ADAIN_TRAINING to a record from run_reference.py adain_training")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func values(_ key: String) throws -> [Float] { try array(key).asArray(Float.self) }
        func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
            sqrt(square(a - b).sum()).item(Float.self) / sqrt(square(b).sum()).item(Float.self)
        }
        let net = try NFKMLXAdaIN.network(encoderURL: weights("IK_VAL_ADAIN_VGG"), decoderURL: weights("IK_VAL_ADAIN_DECODER"))
        let content = try array("content"), style = try array("style")
        let objective = NFKMLXAdaINObjective()

        let target = NFKMLXAdaINNet.adaptiveInstanceNormalization(content: net.encoder.features(content),
                                                                  style: net.encoder.features(style))
        let decoded = net.decoder(target)
        let decodedFloor = distance(try array("decoded"), try array("f64::decoded"))
        let decodedError = distance(decoded, try array("f64::decoded"))
        print("PARITY adain-training: decoded from float64 \(decodedError) (reference float32 \(decodedFloor))")
        XCTAssertLessThan(decodedError, max(1e-7, 2 * decodedFloor))

        let terms = objective.components(net, content: content, style: style)
        for (name, term) in [("loss_content", terms.content), ("loss_style", terms.style)] {
            let ours = term.item(Float.self), theirs = try values(name)[0], theirs64 = try values("f64::" + name)[0]
            print("PARITY adain-training: \(name) \(ours) vs \(theirs) (float64 \(theirs64))")
            XCTAssertEqual(ours, theirs64, accuracy: max(abs(theirs64) * 1e-6, 2 * abs(theirs - theirs64)), name)
        }

        net.encoder.freeze()
        let gradients = Dictionary(uniqueKeysWithValues: valueAndGrad(model: net) { net, arrays in
            [objective(net, arrays[0], arrays[1])]
        }(net, [content, style]).1.flattened())
        XCTAssertEqual(gradients.count, 18, "the decoder's nine convolutions, and nothing of the encoder")
        let norm = sqrt(gradients.values.map { square($0).sum() }.reduce(MLXArray(Float(0)), +)).item(Float.self)
        let norm32 = try values("gradient_norm")[0], norm64 = try values("f64::gradient_norm")[0]
        print("PARITY adain-training: global gradient norm \(norm) vs \(norm32) (float64 \(norm64))")
        XCTAssertEqual(norm, norm64, accuracy: max(norm64 * 1e-6, 2 * abs(norm32 - norm64)))
        for index in [1, 5, 8, 11, 14, 18, 21, 25, 28] {
            for kind in ["weight", "bias"] {
                let reference = "\(index).\(kind)"
                let ours = try XCTUnwrap(gradients["decoder.layers.\(reference)"], reference)
                func layout(_ value: MLXArray) -> MLXArray { value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value }
                let theirs = layout(try array("grad::" + reference)), theirs64 = layout(try array("f64::grad::" + reference))
                let floor = distance(theirs, theirs64)
                print("PARITY adain-training: decoder \(reference) gradient from float64: ours \(distance(ours, theirs64)), "
                      + "reference float32 \(floor)")
                XCTAssertLessThan(distance(ours, theirs64), max(1e-7, 2 * floor), reference)
            }
        }

        try NFKMLXAdaIN.fineTune(net, examples: { _ in (content, style) }, augmentation: nil, steps: 1)
        let lossAfter = objective(net, content, style).item(Float.self)
        let after32 = try values("loss_after_step")[0], after64 = try values("f64::loss_after_step")[0]
        print("PARITY adain-training: loss after one step \(lossAfter) vs \(after32) (float64 \(after64))")
        XCTAssertEqual(lossAfter, after64, accuracy: max(abs(after64) * 1e-6, 2 * abs(after32 - after64)))

        var draws = NFKDenoiserReplayedDraws(values: try values("augment::draws").map(Double.init),
                                             permutationValues: [], offsetValues: [])
        let (croppedContent, croppedStyle) = NFKMLXAdaINAugmentation(patchSize: 32)
            .apply(content: try array("augment::content"), style: try array("augment::style"), draws: &draws)
        let cropDifference = max(abs(croppedContent - (try array("augment::out_content"))).max().item(Float.self),
                                 abs(croppedStyle - (try array("augment::out_style"))).max().item(Float.self))
        print("PARITY adain-training: crop worst \(cropDifference); \(draws.values.count) draws left")
        XCTAssertEqual(cropDifference, 0)
        XCTAssertTrue(draws.values.isEmpty, "every recorded draw is consumed")
    }

    // Conv-TasNet's objective against asteroid v0.5.2's own `PITLossWrapper(pairwise_neg_sisdr)`, on
    // estimates that are the sources crossed, scaled, shifted, and noised: the pairwise matrix and the
    // loss under the best assignment.
    func testConvTasNetTrainingLossMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_CONVTASNET_LOSS"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_CONVTASNET_LOSS to a record from run_reference.py convtasnet_loss")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let objective = NFKMLXConvTasNetObjective()
        let estimates = try array("estimates"), sources = try array("sources")
        let pairwise = objective.pairwise(estimates: estimates, sources: sources)
        let worstPair = abs(pairwise - (try array("pairwise"))).max().item(Float.self)
        let ours = objective.loss(estimates: estimates, sources: sources).item(Float.self)
        let expected = try array("output").item(Float.self)
        print("PARITY convtasnet-loss: ours \(ours), reference \(expected); worst pairwise difference \(worstPair) "
              + "over \(pairwise.asArray(Float.self))")
        XCTAssertLessThan(worstPair, 1e-4)
        XCTAssertEqual(ours, expected, accuracy: max(abs(expected) * 1e-5, 1e-5))
    }

    // YOLO's objective against ultralytics' own `v8DetectionLoss` on the same head outputs and boxes:
    // the assigned anchors (a seam, since every term follows from them), each gained term, and the
    // batch-scaled total.
    func testYOLOTrainingLossMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_YOLO_LOSS"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_YOLO_LOSS to a record from run_reference.py yolo_loss")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let distribution = try array("box_distribution"), logits = try array("class_logits")
        let strides = try array("strides").asArray(Int32.self).map(Int.init)
        let size = Int(try array("image_size").item(Int32.self))
        let rows = try array("targets").asArray(Float.self)
        var targets = [[NFKMLXYOLOBox]](repeating: [], count: logits.dim(0))
        for row in stride(from: 0, to: rows.count, by: 6) {
            targets[Int(rows[row])].append(NFKMLXYOLOBox(classIndex: Int(rows[row + 1]), x1: rows[row + 2],
                                                         y1: rows[row + 3], x2: rows[row + 4], y2: rows[row + 5]))
        }
        let sizes = strides.map { (height: size / $0, width: size / $0) }
        let objective = NFKMLXYOLOObjective()

        let points = NFKMLXYOLOObjective.anchors(featureSizes: sizes, strides: strides)
        let regMax = distribution.dim(2) / 4
        let bins = MLXArray((0 ..< regMax).map { Float($0) })
        let (batch, anchorCount) = (logits.dim(0), logits.dim(1))
        let distances = (softmax(distribution.reshaped([batch, anchorCount, 4, regMax]), axis: -1) * bins).sum(axis: -1)
        let decoded = concatenated([points.points - distances[0..., 0..., 0 ..< 2], points.points + distances[0..., 0..., 2 ..< 4]], axis: -1)
            * points.strides
        eval(decoded)
        let assignment = NFKYOLOTaskAlignedAssigner(topK: objective.topK, secondTopK: nil, alpha: objective.alpha,
                                                   beta: objective.beta, strides: strides, classes: logits.dim(2))
            .assign(scores: sigmoid(logits).asArray(Float.self), boxes: decoded.asArray(Float.self),
                    anchors: (points.points * points.strides).asArray(Float.self), batch: batch,
                    anchorCount: anchorCount, targets: targets)
        let referenceForeground = try array("foreground").asArray(Int32.self).map(Int.init)
        XCTAssertEqual(assignment.foreground, referenceForeground, "the same anchors are assigned")

        let terms = objective.components(boxDistribution: distribution, classLogits: logits, featureSizes: sizes,
                                         strides: strides, targets: targets)
        let ours = [terms.box, terms.classification, terms.dfl].map { $0.item(Float.self) }
        let expected = try array("components").asArray(Float.self)
        let total = objective.loss(boxDistribution: distribution, classLogits: logits, featureSizes: sizes,
                                   strides: strides, targets: targets).item(Float.self)
        let expectedTotal = try array("output").item(Float.self)
        print("PARITY yolo-loss: ours \(total), reference \(expectedTotal); box, class, dfl \(ours) vs \(expected); "
              + "foreground \(assignment.foreground.count) vs \(referenceForeground.count)")
        for (a, e) in zip(ours, expected) {
            XCTAssertEqual(a, e, accuracy: max(abs(e) * 1e-4, 1e-6))
        }
        XCTAssertEqual(total, expectedTotal, accuracy: max(abs(expectedTotal) * 1e-4, 1e-6))
    }

    // ultralytics' training setup for a three-class YOLOv8n against the trainer's own methods: the
    // decay groups (counted, since the two frameworks name parameters differently), the `auto` rate and
    // decay, the schedule with its warm-up over 20 updates, and `ModelEMA` over three updates.
    func testYOLOTrainingSetupMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_YOLO_TRAINING_SETUP"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_YOLO_TRAINING_SETUP to a record from run_reference.py yolo_training_setup")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }

        let net = try NFKMLXYOLO.network(classCount: 3, weightsURL: nil)
        net.detect.dfl.freeze()
        let keys = net.trainableParameters().flattened().map(\.0)
        let bias = keys.filter { $0.contains("bias") }.count
        let norm = keys.filter { !$0.contains("bias") && $0.hasSuffix(".bn.weight") }.count
        let counts = [keys.count - bias - norm, norm, bias]
        let expectedCounts = try array("group_counts").asArray(Int32.self).map(Int.init)

        let optimizer = NFKMLXYOLO.referenceOptimizer(classCount: 3, batchSize: 2)
        let rates = try XCTUnwrap(NFKMLXLearningRateSchedule.scheduledGroups(of: optimizer))
        let ourDecays = try XCTUnwrap(optimizer as? MultiOptimizer).optimizers.compactMap { ($0 as? NFKMLXAdam)?.weightDecay }
        let expectedRate = try array("rate").item(Float.self)
        let decays = try array("group_decays").asArray(Float.self)
        let schedule = NFKMLXLearningRateSchedule.ultralytics(steps: 20, stepsPerEpoch: 5)
        let reference = try array("schedule").asArray(Float.self)
        let worstRate = reference.indices.map { abs(schedule.multiplier($0) - reference[$0]) }.max() ?? .infinity

        let linear = Linear(3, 2)
        linear.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.ones([2, 3]), "bias": MLXArray.zeros([2])]))
        var average = NFKMLXModelWeightAverage(linear)
        for step in 0 ..< 3 {
            linear.update(parameters: ModuleParameters.unflattened(["weight": MLXArray.ones([2, 3]) * Float(step + 2),
                                                                    "bias": MLXArray.ones([2]) * Float(-(step + 1))]))
            average.update(from: linear)
        }
        average.apply(to: linear)
        let averageGap = max(abs(linear.weight.reshaped([-1]) - (try array("ema_weight"))).max().item(Float.self),
                             abs(linear.bias! - (try array("ema_bias"))).max().item(Float.self))

        print("PARITY yolo-setup: groups \(counts) vs \(expectedCounts); rate \(rates.map(\.1)) vs \(expectedRate); "
              + "decays \(decays); worst schedule difference \(worstRate) over \(reference.count) updates; "
              + "warm-up \(try array("output").item(Float.self)); weight average gap \(averageGap)")
        XCTAssertEqual(counts, expectedCounts)
        XCTAssertTrue(rates.allSatisfy { $0.1 == expectedRate })
        XCTAssertEqual(decays, [0.0005, 0, 0])
        XCTAssertEqual(ourDecays, [0, 0.0005], "no decay on biases and normalization weights, the reference's on the rest")
        XCTAssertLessThan(worstRate, 1e-6)
        XCTAssertLessThan(averageGap, 1e-5)
    }

    // The end-to-end generations' objective against ultralytics' own `E2ELoss`, for YOLOv10n (DFL) and
    // YOLO26n (`reg_max` 1): each branch's terms under its own assigner, and the weighted total at
    // epoch 0 and after the first epoch's weight update.
    func testYOLOEndToEndLossMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_YOLO_E2E_LOSS"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_YOLO_E2E_LOSS to a record from run_reference.py yolo_e2e_loss")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        let size = Int(try array("image_size").item(Int32.self))
        let rows = try array("targets").asArray(Float.self)
        var targets = [[NFKMLXYOLOBox]](repeating: [], count: 2)
        for row in stride(from: 0, to: rows.count, by: 6) {
            targets[Int(rows[row])].append(NFKMLXYOLOBox(classIndex: Int(rows[row + 1]), x1: rows[row + 2],
                                                         y1: rows[row + 3], x2: rows[row + 4], y2: rows[row + 5]))
        }
        let objective = NFKMLXYOLOEndToEndObjective()
        for prefix in ["v10", "y26"] {
            let strides = try array("\(prefix)_strides").asArray(Int32.self).map(Int.init)
            let sizes = strides.map { (height: size / $0, width: size / $0) }
            let many = (distribution: try array("\(prefix)_many_distribution"), logits: try array("\(prefix)_many_logits"))
            let one = (distribution: try array("\(prefix)_one_distribution"), logits: try array("\(prefix)_one_logits"))
            for (name, branch, branchObjective) in [("many", many, objective.oneToMany), ("one", one, objective.oneToOne)] {
                let terms = branchObjective.components(boxDistribution: branch.distribution, classLogits: branch.logits,
                                                       featureSizes: sizes, strides: strides, targets: targets)
                let ours = [terms.box, terms.classification, terms.dfl].map { $0.item(Float.self) }
                let expected = try array("\(prefix)_\(name)_components").asArray(Float.self)
                print("PARITY yolo-e2e \(prefix) \(name): \(ours) vs \(expected)")
                for (a, e) in zip(ours, expected) {
                    XCTAssertEqual(a, e, accuracy: max(abs(e) * 1e-4, 1e-6), "\(prefix) \(name)")
                }
            }
            let totals = try array("\(prefix)_totals").asArray(Float.self)
            for (epoch, expected) in totals.enumerated() {
                let ours = objective.loss(oneToMany: many, oneToOne: one, featureSizes: sizes, strides: strides,
                                          targets: targets, epoch: epoch, epochs: 4).item(Float.self)
                print("PARITY yolo-e2e \(prefix) total at epoch \(epoch): ours \(ours), reference \(expected)")
                XCTAssertEqual(ours, expected, accuracy: max(abs(expected) * 1e-4, 1e-6))
            }
        }
    }

    /// `run_reference.py`'s `RTDETR_LOSS_KEYS`, the order `rtdetr_loss` records its terms in.
    private static let rtDetrLossKeys = ["", "_aux_0", "_aux_1", "_dn_0"].flatMap { suffix in
        ["vfl", "bbox", "giou"].map { "loss_\($0)\(suffix)" }
    }

    func testRTDetrLossMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RTDETR_LOSS"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RTDETR_LOSS to a record from run_reference.py rtdetr_loss")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func predictions(_ name: String) throws -> NFKMLXRTDetrPredictions {
            NFKMLXRTDetrPredictions(logits: try array("\(name)_logits"), boxes: try array("\(name)_boxes"))
        }
        // The third image has no boxes; the record omits its empty tensors.
        var targets = [NFKMLXRTDetrTarget](), positives = [[Int]]()
        for image in 0 ..< 2 {
            targets.append(NFKMLXRTDetrTarget(classes: try array("target\(image)_classes").asArray(Int32.self).map(Int.init),
                                              boxes: try array("target\(image)_boxes")))
            positives.append(try array("target\(image)_positives").asArray(Int32.self).map(Int.init))
        }
        targets.append(NFKMLXRTDetrTarget(classes: [], boxes: MLXArray.zeros([0, 4])))
        positives.append([])

        let losses = NFKMLXRTDetrObjective().losses(
            final: try predictions("final"), auxiliary: [try predictions("aux0"), try predictions("aux1")],
            denoising: [try predictions("dn0")], denoisingPositives: positives,
            denoisingGroups: Int(try array("denoising_groups").item(Int32.self)), targets: targets)
        XCTAssertEqual(Set(losses.keys), Set(Self.rtDetrLossKeys))
        let expected = try array("loss_terms").asArray(Float.self)
        for (key, reference) in zip(Self.rtDetrLossKeys, expected) {
            let ours = try XCTUnwrap(losses[key], key).item(Float.self)
            print("PARITY rtdetr-loss \(key): ours \(ours), reference \(reference)")
            XCTAssertEqual(ours, reference, accuracy: max(abs(reference) * 1e-4, 1e-6), key)
        }
    }

    /// `run_reference.py`'s `RTDETR_TRAINING_LOSS_KEYS`.
    private static let rtDetrTrainingLossKeys = ["", "_aux_0", "_aux_1", "_dn_0", "_dn_1"].flatMap { suffix in
        ["vfl", "bbox", "giou"].map { "loss_\($0)\(suffix)" }
    }

    func testRTDetrTrainingForwardMatchesTheReference() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RTDETR_TRAINING"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RTDETR_TRAINING to a record from run_reference.py rtdetr_training_forward")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func integers(_ key: String) throws -> [Int] { try array(key).asArray(Int32.self).map(Int.init) }

        var configuration = NFKMLXRTDetrConfiguration.tiny
        configuration.denoisingQueries = 12
        let net = NFKMLXRTDetrNet(configuration)
        let weights = arrays.compactMap { key, value -> (String, MLXArray)? in
            guard key.hasPrefix("w::model.") else { return nil }
            return (String(key.dropFirst("w::model.".count)), value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        }
        try NFKMLXWeights.apply(weights, to: net)
        net.train(true)
        net.backbone.train(false)                                         // transformers freezes these

        let targets = try (0 ..< 2).map {
            NFKMLXRTDetrTarget(classes: try integers("target\($0)_classes"), boxes: try array("target\($0)_boxes"))
        }
        let draws = NFKMLXRTDetrDenoisingGroup.Draws(
            labelChance: try array("draw_label_chance").asArray(Float.self), newLabels: try integers("draw_new_labels"),
            signs: try array("draw_signs").asArray(Float.self), magnitudes: try array("draw_magnitudes").asArray(Float.self))
        let group = try XCTUnwrap(NFKMLXRTDetrDenoisingGroup.make(
            targets: targets, classCount: configuration.numLabels, queryCount: configuration.numQueries,
            denoisingQueries: 12, labelNoiseRatio: 0.5, boxNoiseScale: 1) { _, _ in draws })
        XCTAssertEqual(group.count, try integers("denoising_count")[0])
        XCTAssertEqual(group.groups, try integers("denoising_groups")[0])
        XCTAssertEqual(group.positives, try (0 ..< 2).map { try integers("target\($0)_positives") })

        let outputs = net.trainingOutputs(try array("pixels"), denoising: group)
        func compare(_ label: String, _ ours: MLXArray, _ reference: MLXArray) {
            eval(ours)
            let difference = abs(ours - reference).max().item(Float.self)
            let similarity = cosine(ours.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("PARITY rtdetr-training \(label): cosine \(similarity), max difference \(difference)")
            XCTAssertLessThan(difference, 1e-4, label)
        }
        let layers = configuration.decoderLayers
        let matching = Array(outputs.auxiliary.prefix(layers - 1)) + [outputs.final]
        for layer in 0 ..< layers {
            let logits = concatenated([outputs.denoising[layer].logits, matching[layer].logits], axis: 1)
            let boxes = concatenated([outputs.denoising[layer].boxes, matching[layer].boxes], axis: 1)
            compare("layer \(layer) logits", logits, try array("inter_logits")[0..., layer])
            compare("layer \(layer) boxes", boxes, try array("inter_boxes")[0..., layer])
        }
        compare("encoder proposals' logits", outputs.auxiliary[layers - 1].logits, try array("enc_topk_logits"))
        compare("encoder proposals' boxes", outputs.auxiliary[layers - 1].boxes, try array("enc_topk_boxes"))

        let losses = NFKMLXRTDetrObjective().losses(
            final: outputs.final, auxiliary: outputs.auxiliary, denoising: outputs.denoising,
            denoisingPositives: group.positives, denoisingGroups: group.groups, targets: targets)
        XCTAssertEqual(Set(losses.keys), Set(Self.rtDetrTrainingLossKeys))
        for (key, reference) in zip(Self.rtDetrTrainingLossKeys, try array("loss_terms").asArray(Float.self)) {
            let ours = try XCTUnwrap(losses[key], key).item(Float.self)
            print("PARITY rtdetr-training \(key): ours \(ours), reference \(reference)")
            XCTAssertEqual(ours, reference, accuracy: max(abs(reference) * 1e-3, 1e-5), key)
        }
    }

    // Each release's recipe against the original repository's own `YAMLConfig`: the element count under
    // every (rate, weight decay) its optimizer groups assign, which also fixes what is frozen, and the
    // warm-up, clip, and weight average its configuration sets.
    func testRTDetrTrainingSetupMatchesEachReleasesConfiguration() throws {
        try requireMLXRuntime()
        guard let path = config["IK_PARITY_RTDETR_TRAINING_SETUP"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_RTDETR_TRAINING_SETUP to a record from run_reference.py rtdetr_training_setup")
        }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(arrays[key], key) }
        func label(_ rate: Double, _ decay: Double) -> String { String(format: "%.0e/%.0e", rate, decay) }
        let releases: [(String, NFKMLXRTDetrVariant)] = [
            ("v1_r18vd", .r18vd), ("v1_r34vd", .r34vd), ("v1_r50vd", .r50vd), ("v1_r101vd", .r101vd),
            ("v2_r18vd", .v2R18VD), ("v2_r34vd", .v2R34VD), ("v2_r50vd", .v2R50VD), ("v2_r101vd", .v2R101VD),
        ]
        for (name, variant) in releases {
            let net = try NFKMLXRTDetr.network(variant: variant, classCount: 80, weightsURL: nil)
            let recipe = NFKMLXRTDetr.referenceRecipe(for: variant)
            NFKMLXRTDetr.applyFreezing(.everything, recipe: recipe, to: net)
            var ours = [String: Int]()
            for (key, value) in net.trainableParameters().flattened() {
                let group = NFKMLXRTDetr.referenceGroup(for: key, recipe: recipe)
                ours[label(1e-4 * Double(group.rateScale), Double(group.weightDecay)), default: 0] += value.size
            }
            let settings = try array("\(name)_settings").asArray(Float.self)
            let elements = try array("\(name)_elements").asArray(Int64.self)
            var reference = [String: Int]()
            for index in elements.indices {
                reference[label(Double(settings[2 * index]), Double(settings[2 * index + 1]))] = Int(elements[index])
            }
            print("PARITY rtdetr-setup \(name): ours \(ours.sorted { $0.key < $1.key }), reference \(reference.sorted { $0.key < $1.key })")
            XCTAssertEqual(ours, reference, name)

            let meta = try array("\(name)_meta").asArray(Float.self)       // warm-up, clip, EMA, epochs, AMP
            XCTAssertEqual(recipe.warmupSteps, Int(meta[0]), name)
            XCTAssertEqual(meta[1], 0.1, name)
            XCTAssertEqual(meta[2], 1, "\(name) averages its weights")
        }
    }

    // MARK: Stable Diffusion text conditioning

    /// The prompts `run_reference.py`'s `sd_tokenizer` and `sd_text_encoder` modes are measured on.
    /// The Python side declares the same list; a change to one without the other shows up as a
    /// mismatch rather than passing quietly.
    private static let sdPrompts = [
        "a photograph of an astronaut riding a horse",
        "A PHOTO, of  a   cat!!! (highly detailed), 8k",
        "",
        "  spaced   out  text  ",
        "2024 was a year; na\u{ef}ve caf\u{e9} \u{2014} r\u{e9}sum\u{e9}",
    ]

    // The tokenizer is its own seam. A prompt that tokenizes differently reaches the model as a
    // different sentence, and comparing embeddings alone cannot tell that from a wrong weight.
    func testCLIPTokenizerMatchesTheReferenceIds() throws {
        guard let path = config["IK_PARITY_SD_TOKENIZER"] else { throw XCTSkip("set IK_PARITY_SD_TOKENIZER") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let markers = try XCTUnwrap(arrays["markers"]).asArray(Int32.self).map(Int.init)
        let padded = try XCTUnwrap(arrays["output"])             // [prompts, 77]

        let tokenizer = try NFKMLXSDPromptTokenizer(directoryURL: try weights("IK_VAL_SD15_TOKENIZER"))
        XCTAssertEqual([tokenizer.startTokenId, tokenizer.endTokenId, tokenizer.paddingTokenId], markers,
                       "the markers the release's own files name")

        for (index, prompt) in Self.sdPrompts.enumerated() {
            let reference = try XCTUnwrap(arrays["prompt_\(index)"]).asArray(Int32.self).map(Int.init)
            XCTAssertEqual(tokenizer.encode(prompt), reference,
                           "prompt \(index) tokenizes as the reference does")
            XCTAssertEqual(tokenizer.tokens(for: prompt, contextLength: 77),
                           padded[index].asArray(Int32.self).map(Int.init),
                           "and the padded model input matches")
        }
    }

    // The text encoder, against `transformers`' own CLIPTextModel on the released weights, driven with
    // the reference's own token ids. Both hidden states are compared: the releases read different ones
    // (SD 1.x and 2.x the last, SDXL the penultimate), so checking only one leaves the other unmeasured.
    func testSD15TextEncoderMatchesTheReference() throws {
        try verifyTextEncoder("sd15-text", .stableDiffusion15, record: "IK_PARITY_SD15_TEXT",
                              weights: "IK_VAL_SD15_TEXT")
    }

    // The whole text-to-image path: prompt, tokenizer, text encoder, UNet, DDIM sampler, autoencoder.
    // Each piece is measured on its own elsewhere; this is what says they compose into the reference's
    // picture. The run starts from the reference's own initial latent — matching a random source across
    // two implementations proves nothing about either.
    func testSD15TextToImageMatchesTheReference() throws {
        try verifyTextToImage("sd15", .stableDiffusion15, record: "IK_PARITY_SD15_T2I",
                              directory: "IK_VAL_SD15_DIR")
    }

    // SDXL-Turbo: two text towers concatenated, a pooled embedding and a size descriptor folded into
    // the timestep, a schedule counted down from the end of the training range, and one step with no
    // classifier-free guidance.
    func testSDXLTurboTextToImageMatchesTheReference() throws {
        try verifyTextToImage("sdxl-turbo", .sdxlTurbo, record: "IK_PARITY_SDXL_T2I",
                              directory: "IK_VAL_SDXL_DIR")
    }

    // The same release with classifier-free guidance on, which is a different path: the conditional and
    // unconditional predictions run as one batch of two, and an empty negative prompt conditions on
    // zeros rather than on the embedding of an empty sentence.
    func testSDXLTurboGuidedTextToImageMatchesTheReference() throws {
        try verifyTextToImage("sdxl-turbo-guided", .sdxlTurbo, record: "IK_PARITY_SDXL_T2I_GUIDED",
                              directory: "IK_VAL_SDXL_DIR")
    }

    // And with no negative prompt at all, which is what `force_zeros_for_empty_prompt` acts on: SDXL
    // then conditions on zeros rather than on the embedding of an empty sentence.
    func testSDXLTurboWithoutANegativePromptMatchesTheReference() throws {
        try verifyTextToImage("sdxl-turbo-zero-negative", .sdxlTurbo,
                              record: "IK_PARITY_SDXL_T2I_ZERONEG", directory: "IK_VAL_SDXL_DIR")
    }

    // SDXL-Turbo loaded as published (float16), the Objective-C default: its release sets `force_upcast`, so
    // the autoencoder is widened to float32 as diffusers' SDXL pipeline upcasts it, while the UNet stays
    // float16. A float16 latent decodes exactly as through the autoencoder loaded at float32.
    func testSDXLTurboAtItsReleasedPrecisionUpcastsTheAutoencoderAsDiffusersDoes() throws {
        try requireMLXRuntime()
        let directory = try weights("IK_VAL_SDXL_DIR")
        let files = try NFKMLXSDReleaseFiles(directoryURL: directory)
        let model = try NFKMLXSDTextToImageModel(configuration: .sdxlTurbo, files: files, precision: .checkpoint)
        XCTAssertEqual(NFKReferenceRounding.parameterType(of: model.pipeline.unet), .float16, "the UNet loads as published")
        XCTAssertEqual(NFKReferenceRounding.parameterType(of: model.pipeline.vae), .float32, "force_upcast widens the autoencoder")

        let wide = NFKMLXSDAutoencoder(configuration: NFKMLXSDTextToImageConfiguration.sdxlTurbo.vae)
        try NFKMLXStableDiffusionModels.loadVAEWeights(into: wide, from: files.vae, precision: .float32)
        wide.train(false)
        let latent = MLXRandom.normal([1, 16, 16, 4], key: MLXRandom.key(5)).asType(.float16)
        let scale = NFKMLXSDTextToImageConfiguration.sdxlTurbo.vae.scaleFactor
        let decoded = model.pipeline.image(from: latent, scale: scale)
        let expected = wide.decode(latent.asType(.float32) / scale)
        eval(decoded, expected)
        XCTAssertEqual(decoded.dtype, .float32)
        XCTAssertTrue(all(isFinite(decoded)).item(Bool.self), "the decode stays finite")
        XCTAssertTrue(arrayEqual(decoded, expected).item(Bool.self), "decodes as the float32 autoencoder does")
    }

    /// `adapter` names a released LoRA the reference fused into its UNet (`IK_SD_LORA`), merged here at
    /// the scale the record carries. A record made under the LCM sampler carries the sampler's per-step
    /// draws, which the port re-noises with, so the comparison is of the networks and the sampler's
    /// arithmetic.
    private func verifyTextToImage(_ name: String, _ configuration: NFKMLXSDTextToImageConfiguration,
                                   record: String, directory key: String,
                                   adapter adapterKey: String? = nil, held heldKeys: [String] = [],
                                   firstPredictionBar: Double? = nil) throws {
        try requireMLXRuntime()
        // `IK_DIAG_<key>` in this process's environment names a record for this run alone, ahead of the
        // stored key, so a diagnostic record runs without touching the shared configuration.
        let diagnostic = ProcessInfo.processInfo.environment["IK_DIAG_" + record.dropFirst("IK_".count)]
        guard let path = diagnostic ?? config[record] else { throw XCTSkip("set \(record)") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let latent = try XCTUnwrap(arrays["latent"])             // [side, side, 4]
        let settings = try XCTUnwrap(arrays["settings"]).asArray(Float.self)
        let reference = try XCTUnwrap(arrays["output"])          // [height, width, 3] in 0...1
        let (steps, side, guidance) = (Int(settings[0]), Int(settings[1]), settings[2])
        XCTAssertTrue(firstPredictionBar == nil || (arrays["context"] != nil && arrays["first_prediction"] != nil),
                      "a first-prediction bar reads the record's context and first prediction")

        let model = try NFKMLXSDTextToImageModel(
            configuration: configuration,
            files: NFKMLXSDReleaseFiles(directoryURL: try weights(key)))
        model.startLatent = latent
        if let adapterKey {
            let scale = settings.count > 5 && settings[5] > 0 ? settings[5] : 1
            let report = try model.mergeAdapter(url: weights(adapterKey), scale: scale)
            print("VALIDATION PARITY \(name)-text-to-image: adapter merged into \(report.mergedLayers) layers at scale \(scale)")
        }
        // Held adapters load at strength 1 and take the record's strengths through the request, so the
        // per-run path is the one measured.
        var heldStrengths: [Float] = []
        if !heldKeys.isEmpty {
            heldStrengths = try XCTUnwrap(arrays["adapter_strengths"]).asArray(Float.self)
            XCTAssertEqual(heldStrengths.count, heldKeys.count, "the record holds one strength per adapter")
            let report = try model.attachAdapters(try heldKeys.map { (url: try weights($0), strength: Float(1)) })
            print("VALIDATION PARITY \(name)-text-to-image: adapters held beside \(report.adaptedLayers.values.reduce(0, +)) layers (\(report.byteCount) bytes) at strengths \(heldStrengths)")
        }
        if let noises = arrays["noises"] {                       // [steps - 1, side, side, 4]
            XCTAssertTrue([.lcm, .tcd].contains(configuration.sampler), "only the consistency samplers draw noise per step")
            let draws = NFKMLXArrayBox(noises)
            model.samplerNoise = { step in
                step.index < draws.array.dim(0) ? draws.array[step.index] : nil
            }
        }

        // The reference distinguishes an absent negative prompt from an empty one, and the record says
        // which it ran with.
        var inputs: [String: Any] = [NFKInputPrompt: Self.sdPrompts[0]]
        if settings.count < 4 || settings[3] == 0 {
            inputs[NFKInputNegativePrompt] = ""
        }
        var parameters: [String: Any] = [NFKParameterSteps: steps, NFKParameterGuidanceScale: guidance,
                                         NFKParameterWidth: side * 8, NFKParameterHeight: side * 8]
        if !heldStrengths.isEmpty {
            parameters[NFKParameterAdapterStrengths] = heldStrengths
        }
        let request = NFKInferenceRequest(inputs: inputs, parameters: parameters)
        if let referenceContext = arrays["context"] {
            let context = try model.encode(request: request, image: nil)
            // The record stores zeros for the unconditional embedding when the reference ran without
            // classifier-free guidance and never built one; comparing against that measures nothing.
            let unconditional = arrays["uncontext"].flatMap {
                $0.abs().max().item(Float.self) > 0 ? $0 : nil
            }
            for (key, expected) in [("context", referenceContext), ("uncontext", unconditional)].compactMap({ pair in
                pair.1.map { (pair.0, $0) } }) {
                let mine = try XCTUnwrap(context.conditioning[key])
                let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                        expected.reshaped([-1]).asArray(Float.self).map(Double.init))
                print("VALIDATION PARITY \(name)-text-to-image: \(key) cosine \(similarity)")
            }
            if let expected = arrays["first_prediction"] {
                let schedule = model.makeScheduler().steps(steps)
                let mine = model.denoise(latent, schedule[0], context, guidance)
                eval(mine)
                let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                        expected.reshaped([-1]).asArray(Float.self).map(Double.init))
                print("VALIDATION PARITY \(name)-text-to-image: first prediction cosine \(similarity)")
                if let firstPredictionBar {
                    XCTAssertGreaterThan(similarity, firstPredictionBar, "the first guided prediction matches the reference")
                }
                if !heldStrengths.isEmpty {
                    // The control: the same model with every held adapter at strength 0 is the base model,
                    // which the record must tell apart from the adapted one.
                    var control = parameters
                    control[NFKParameterAdapterStrengths] = heldStrengths.map { _ in Float(0) }
                    let baseContext = try model.encode(request: NFKInferenceRequest(inputs: inputs, parameters: control),
                                                       image: nil)
                    let base = model.denoise(latent, schedule[0], baseContext, guidance)
                    eval(base)
                    let baseSimilarity = cosine(base.reshaped([-1]).asArray(Float.self).map(Double.init),
                                                expected.reshaped([-1]).asArray(Float.self).map(Double.init))
                    print("VALIDATION PARITY \(name)-text-to-image: control at strength 0: first prediction cosine \(baseSimilarity)")
                    XCTAssertLessThan(baseSimilarity, similarity, "the record tells the adapted model from the base")
                }
            }
        }

        let theirs = reference.reshaped([-1]).asArray(Float.self).map(Double.init)
        if let trace = arrays["latents"] {
            // Per-step latents isolate a whole-picture mismatch to the step that first diverged.
            let scheduler = model.makeScheduler()
            let schedule = scheduler.steps(steps)
            var current = latent
            let context = try model.encode(request: request, image: nil)
            for (index, step) in schedule.enumerated() {
                current = scheduler.step(prediction: model.denoise(current, step, context, guidance),
                                         timestep: step, latent: current)
                eval(current)
                let similarity = cosine(current.reshaped([-1]).asArray(Float.self).map(Double.init),
                                        trace[index].reshaped([-1]).asArray(Float.self).map(Double.init))
                print("VALIDATION PARITY \(name)-text-to-image: latent after step \(index) (training step \(step.train)) cosine \(similarity)")
            }
            // Each step on the reference's own latents (teacher-forced): the branch predictions and the
            // guided prediction at step k from the reference's latent after step k − 1. A step that
            // matches here while the free-running latents drift puts the drift in the accumulation, not
            // in any one step.
            if let guided = arrays["guided_predictions"] {
                let branches = arrays["branches"]
                for (index, step) in schedule.enumerated() {
                    let input = index == 0 ? latent : trace[index - 1]
                    let mine = model.denoise(input, step, context, guidance)
                    eval(mine)
                    let similarity = cosine(mine.reshaped([-1]).asArray(Float.self).map(Double.init),
                                            guided[index].reshaped([-1]).asArray(Float.self).map(Double.init))
                    var line = "VALIDATION PARITY \(name)-text-to-image: teacher-forced step \(index): guided prediction cosine \(similarity)"
                    if let branches, branches.dim(1) == 2 {
                        let ours = model.branchPredictions(input, step, context, guidance)
                        eval(ours)
                        let pair = (0 ..< 2).map { branch in
                            cosine(ours[branch].reshaped([-1]).asArray(Float.self).map(Double.init),
                                   branches[index][branch].reshaped([-1]).asArray(Float.self).map(Double.init))
                        }
                        line += ", unconditional \(pair[0]), conditional \(pair[1])"
                    }
                    print(line)
                }
            }
            // The decode seam on its own, in float: the reference's final latent through this
            // autoencoder, and this run's final latent, each against the reference picture before the
            // image bridge rounds to eight bits.
            for (label, source) in [("reference final latent", trace[trace.dim(0) - 1]), ("own final latent", current)] {
                let decoded = model.decode(source)
                eval(decoded)
                let mine = decoded.reshaped([-1]).asArray(Float.self).map(Double.init)
                XCTAssertEqual(mine.count, theirs.count, "the reference's picture size")
                let similarity = cosine(mine, theirs)
                let difference = zip(mine, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(mine.count)
                print("VALIDATION PARITY \(name)-text-to-image: \(label) decoded in float: cosine \(similarity), mean |difference| \(difference)")
            }
        }

        let result = try model.makeBackend().runInference(for: request)
        let value = try XCTUnwrap(result.output(forKey: NFKOutputImage))
        let ours = rgbValues(value as! CGImage)

        XCTAssertEqual(ours.count, theirs.count, "the reference's picture size")
        let similarity = cosine(ours, theirs)
        let difference = zip(ours, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(ours.count)
        print("VALIDATION PARITY \(name)-text-to-image: image cosine \(similarity), mean |difference| \(difference)")
        // The public path hands back an eight-bit picture, so its figure cannot exceed the reference
        // picture's own eight-bit rounding. That floor depends on the picture: a dark one with no
        // saturated pixels loses more cosine to the same rounding than a bright one.
        let quantized = theirs.map { ($0 * 255).rounded() / 255 }
        let eightBitFloor = cosine(quantized, theirs)
        let floorDifference = zip(quantized, theirs).map { abs($0 - $1) }.reduce(0, +) / Double(theirs.count)
        print("VALIDATION PARITY \(name)-text-to-image: reference picture's own 8-bit floor: cosine \(eightBitFloor), mean |difference| \(floorDifference)")
        print("VALIDATION PARITY \(name)-text-to-image: image cosine against the 8-bit reference \(cosine(ours, quantized))")
        XCTAssertGreaterThan(similarity, 0.99, "the generated picture matches the reference pipeline")
    }

    // Stable Diffusion 2.x conditions on the OpenCLIP tower: wider, deeper, and activating with the
    // exact GELU rather than the sigmoid approximation SD 1.x uses.
    func testSD21TextEncoderMatchesTheReference() throws {
        try verifyTextEncoder("sd21-text", .stableDiffusion21, record: "IK_PARITY_SD21_TEXT",
                              weights: "IK_VAL_SD21_TEXT")
    }

    // The same chain on a release whose model predicts the velocity rather than the noise, which is a
    // different recovery inside the sampler.
    func testSD21TextToImageMatchesTheReference() throws {
        try verifyTextToImage("sd21", .stableDiffusion21V, record: "IK_PARITY_SD21_T2I",
                              directory: "IK_VAL_SD21_DIR")
    }

    // The LCM-LoRA merged into the SD 1.5 UNet, sampled by the latent consistency scheduler over four
    // steps at guidance 1, from the reference's own initial latent and per-step draws.
    func testLCMLoRATextToImageMatchesTheReference() throws {
        try verifyTextToImage("sd15-lcm-lora", .stableDiffusion15.withSampler(.lcm),
                              record: "IK_PARITY_SD15_LCM_LORA_T2I", directory: "IK_VAL_SD15_DIR",
                              adapter: "IK_VAL_LCM_LORA_SD15")
    }

    // Two released LoRAs held unmerged beside SD 1.5's weights at their own strengths: a kohya style
    // adapter over the UNet and the text tower, stacked with a UNet-only one, against diffusers'
    // `load_lora_weights` + `set_adapters`.
    func testSD15HeldAdaptersTextToImageMatchesTheReference() throws {
        try verifyTextToImage("sd15-adapters", .stableDiffusion15, record: "IK_PARITY_SD15_ADAPTERS_T2I",
                              directory: "IK_VAL_SD15_DIR",
                              held: ["IK_VAL_LORA_SD15_MONET", "IK_VAL_LCM_LORA_SD15"], firstPredictionBar: 0.9999999998)
    }

    // Two kohya SDXL adapters named with the original model's block numbers, one over both text towers and
    // one over the residual blocks' convolutions, held unmerged beside SDXL base's weights.
    func testSDXLHeldAdaptersTextToImageMatchesTheReference() throws {
        try verifyTextToImage("sdxl-adapters", .sdxl, record: "IK_PARITY_SDXL_ADAPTERS_T2I",
                              directory: "IK_VAL_SDXL_BASE_DIR",
                              held: ["IK_VAL_LORA_SDXL_DETAIL", "IK_VAL_LORA_SDXL_IKEA"], firstPredictionBar: 0.9999999998)
    }

    // SDXL-Lightning's four-step adapter merged into the SDXL base UNet, DDIM counted down from the end
    // of the training range with no guidance, both sides.
    func testSDXLLightningTextToImageMatchesTheReference() throws {
        try verifyTextToImage("sdxl-lightning", .sdxlLightning,
                              record: "IK_PARITY_SDXL_LIGHTNING_T2I", directory: "IK_VAL_SDXL_BASE_DIR",
                              adapter: "IK_VAL_SDXL_LIGHTNING_4STEP_LORA")
    }

    // Hyper-SD's N-step adapters are trained for DDIM counted down from the end of the training range
    // with no guidance, as SDXL-Lightning is; the CFG-preserved ones keep classifier-free guidance.
    func testHyperSD15FourStepTextToImageMatchesTheReference() throws {
        try verifyTextToImage("hyper-sd15-4step", .stableDiffusion15.withSampler(.ddimTrailing),
                              record: "IK_PARITY_HYPER_SD15_4STEP_T2I", directory: "IK_VAL_SD15_DIR",
                              adapter: "IK_VAL_HYPER_SD15_4STEP_LORA")
    }

    func testHyperSDXLFourStepTextToImageMatchesTheReference() throws {
        try verifyTextToImage("hyper-sdxl-4step", .sdxl.withSampler(.ddimTrailing),
                              record: "IK_PARITY_HYPER_SDXL_4STEP_T2I", directory: "IK_VAL_SDXL_BASE_DIR",
                              adapter: "IK_VAL_HYPER_SDXL_4STEP_LORA")
    }

    func testHyperSD15EightStepCFGTextToImageMatchesTheReference() throws {
        try verifyTextToImage("hyper-sd15-8step-cfg", .stableDiffusion15.withSampler(.ddimTrailing, steps: 8, guidanceScale: 5),
                              record: "IK_PARITY_HYPER_SD15_8STEP_CFG_T2I", directory: "IK_VAL_SD15_DIR",
                              adapter: "IK_VAL_HYPER_SD15_8STEP_CFG_LORA")
    }

    func testHyperSDXLEightStepCFGTextToImageMatchesTheReference() throws {
        try verifyTextToImage("hyper-sdxl-8step-cfg", .sdxl.withSampler(.ddimTrailing, steps: 8, guidanceScale: 5),
                              record: "IK_PARITY_HYPER_SDXL_8STEP_CFG_T2I", directory: "IK_VAL_SDXL_BASE_DIR",
                              adapter: "IK_VAL_HYPER_SDXL_8STEP_CFG_LORA")
    }

    // The unified adapters run the trajectory consistency sampler at eta 1, from the reference's own
    // initial latent and per-step draws; the record's step count is what the run used (1, or more).
    func testHyperSD15UnifiedTextToImageMatchesTheReference() throws {
        try verifyTextToImage("hyper-sd15-unified", .stableDiffusion15.withSampler(.tcd),
                              record: "IK_PARITY_HYPER_SD15_UNIFIED_T2I", directory: "IK_VAL_SD15_DIR",
                              adapter: "IK_VAL_HYPER_SD15_1STEP_LORA")
    }

    func testHyperSDXLUnifiedTextToImageMatchesTheReference() throws {
        try verifyTextToImage("hyper-sdxl-unified", .sdxl.withSampler(.tcd),
                              record: "IK_PARITY_HYPER_SDXL_UNIFIED_T2I", directory: "IK_VAL_SDXL_BASE_DIR",
                              adapter: "IK_VAL_HYPER_SDXL_1STEP_LORA")
    }

    // A whole latent consistency model: the SD 1.5 geometry with the guidance projection, conditioned on
    // its guidance scale through the time embedding and run without classifier-free guidance.
    func testLCMDreamshaperTextToImageMatchesTheReference() throws {
        try verifyTextToImage("lcm-dreamshaper", .latentConsistency15,
                              record: "IK_PARITY_LCM_DREAMSHAPER_T2I", directory: "IK_VAL_LCM_DREAMSHAPER_DIR")
    }

    // SDXL cross-attends to two towers at once. The first is Stable Diffusion 1.x's, read a layer
    // earlier; the second is wider and deeper still, and is the only one carrying a projection — which
    // is where the pooled embedding its UNet conditions on comes from.
    func testSDXLPrimaryTextEncoderMatchesTheReference() throws {
        try verifyTextEncoder("sdxl-text", .sdxlPrimary, record: "IK_PARITY_SDXL_TEXT",
                              weights: "IK_VAL_SDXL_TEXT")
    }

    func testSDXLSecondaryTextEncoderMatchesTheReference() throws {
        try verifyTextEncoder("sdxl-text-2", .sdxlSecondary, record: "IK_PARITY_SDXL_TEXT2",
                              weights: "IK_VAL_SDXL_TEXT2")
    }

    private func verifyTextEncoder(_ name: String, _ configuration: NFKMLXSDTextEncoderConfiguration,
                                   record: String, weights key: String) throws {
        try requireMLXRuntime()
        guard let path = config[record] else { throw XCTSkip("set \(record)") }
        let arrays = try loadArrays(url: URL(fileURLWithPath: path))
        let tokens = try XCTUnwrap(arrays["tokens"]).asArray(Int32.self).map(Int.init)

        for (label, output, expected) in [("last-hidden-state", NFKSDTextOutput.lastHiddenState, "output"),
                                          ("penultimate", .penultimateHiddenState, "penultimate")] {
            var variant = configuration
            variant.output = output
            let net = try NFKMLXSDTextEncoder.net(configuration: variant, weightsURL: try weights(key))
            let embedding = net.encode(tokens)
            eval(embedding.hidden)
            let reference = try XCTUnwrap(arrays[expected])
            XCTAssertEqual(Array(embedding.hidden.shape.dropFirst()), reference.shape,
                           "the reference's \(label) shape")
            let similarity = cosine(embedding.hidden.reshaped([-1]).asArray(Float.self).map(Double.init),
                                    reference.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY \(name): \(label) cosine \(similarity)")
            XCTAssertGreaterThan(similarity, 0.99, "the \(label) matches the reference")

            guard let pooled = embedding.pooled, let referencePooled = arrays["pooled"] else { continue }
            eval(pooled)
            let pooledSimilarity = cosine(pooled.reshaped([-1]).asArray(Float.self).map(Double.init),
                                          referencePooled.reshaped([-1]).asArray(Float.self).map(Double.init))
            print("VALIDATION PARITY \(name): pooled cosine \(pooledSimilarity)")
            XCTAssertGreaterThan(pooledSimilarity, 0.99, "the pooled embedding matches the reference")
        }
    }

    private func weights(_ key: String) throws -> URL {
        guard let path = config[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key) to a converted safetensors checkpoint")
        }
        return URL(fileURLWithPath: path)
    }
}

/// Carries an array into a `@Sendable` closure; the parity tests read it from one thread.
final class NFKMLXArrayBox: @unchecked Sendable {
    let array: MLXArray
    init(_ array: MLXArray) { self.array = array }
}
