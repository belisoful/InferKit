//
//  NFKMLXVideoSRTrainingTests.swift
//  InferKitMLXTests
//
//  BasicVSR's fine-tune: the loss and every gradient on the reference's own code (`run_reference.py basicvsr_loss`,
//  IK_PARITY_BASICVSR_LOSS), the training clips, the flow network's rate, and a train, save, reload round trip through the
//  clip backend.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import MLXOptimizers
import XCTest
@testable import InferKitMLX

final class NFKMLXVideoSRTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_230)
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

    private func scratch() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("videosr-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    /// Colored waves that move by `step` of the picture's width a frame, at `gain` of full brightness.
    private func waves(side: Int, frame: Int, gain: Double = 1, step: Double = 0.02) throws -> CGImage {
        var bytes = [UInt8](repeating: 255, count: side * side * 4)
        for row in 0 ..< side {
            let y = Double(row) / Double(side)
            for column in 0 ..< side {
                let x = Double(column) / Double(side) + step * Double(frame)
                let place = (row * side + column) * 4
                let red: Double = 0.5 + 0.4 * sin(9 * x + 2 * y)
                let green: Double = 0.5 + 0.4 * cos(6 * y + 3 * x)
                let blue: Double = 0.5 + 0.3 * sin(5 * x)
                bytes[place] = UInt8(255 * gain * red)
                bytes[place + 1] = UInt8(255 * gain * green)
                bytes[place + 2] = UInt8(255 * gain * blue)
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: side * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    /// One clip whose original is a dimmed copy, `[1, T, …]`.
    private func dimmedClip(patch: Int, frames: Int = 3) throws -> (small: MLXArray, large: MLXArray) {
        let dim = try (0 ..< frames).map { try waves(side: patch * 4, frame: $0, gain: 0.5) }
        let bright = try (0 ..< frames).map { try waves(side: patch, frame: $0) }
        let pair = try NFKMLXVideoSR.trainingExample(frames: dim, smallFrames: bright, patchSize: patch)
        return (pair.small.expandedDimensions(axis: 0), pair.large.expandedDimensions(axis: 0))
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

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
    }

    private func path(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key] else {
            throw XCTSkip("set \(key)")
        }
        return URL(fileURLWithPath: path)
    }

    private func gradients(_ net: NFKMLXVideoSRNet, _ item: (small: MLXArray, large: MLXArray), recomputing: Bool)
        -> (outputs: [MLXArray], gradients: [String: MLXArray]) {
        let (outputs, gradients) = valueAndGrad(model: net) { net, arrays in
            let enlarged = net.upscaleForTraining(arrays[0], recomputing: recomputing)
            return [NFKMLXVideoSR.loss(enlarged, arrays[1]), enlarged]
        }(net, [item.small, item.large])
        let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
        eval(outputs + Array(flat.values))
        return (outputs, flat)
    }

    /// The recorded arrays under `prefix`, by this package's names and in its layout.
    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        var result = [String: MLXArray]()
        for (key, value) in record where key.hasPrefix(prefix) {
            let name = NFKMLXVideoSR.remapReferenceKey(String(key.dropFirst(prefix.count)))
            result[name] = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
        }
        return result
    }

    private func compareNorms(_ gradients: [String: MLXArray], _ record: [String: MLXArray], share: Float) throws {
        let norms = part(record, "n::")
        XCTAssertEqual(Set(gradients.keys), Set(norms.keys), "every parameter trains, and the normalization constants do not")
        for (key, norm) in norms {
            let own = sqrt(try XCTUnwrap(gradients[key], key).square().sum()).asType(.float32).item(Float.self)
            let expected = norm.item(Float.self)
            XCTAssertEqual(own, expected, accuracy: share * expected + 1e-8, key)
        }
    }

    // MARK: - The reference's step

    func testTheTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try MLX.loadArrays(url: try path("IK_PARITY_BASICVSR_LOSS"))
        let net = try NFKMLXVideoSR.network(weightsURL: try path("IK_VAL_VIDEOSR"))
        try NFKMLXVideoSR.freeze(net, .everything)
        let item = (small: try XCTUnwrap(record["small"]), large: try XCTUnwrap(record["large"]))
        let (outputs, flat) = gradients(net, item, recomputing: true)
        let loss = outputs[0].item(Float.self), expected = try XCTUnwrap(record["loss"]).item(Float.self)
        XCTAssertEqual(loss, expected, accuracy: 1e-5 * max(expected, 1))
        let forward = cosine(outputs[1], try XCTUnwrap(record["enlarged"]))
        XCTAssertGreaterThan(forward, 0.999999)

        try compareNorms(flat, record, share: 0.01)
        var floor = 1.0, distances = [String: Double]()
        for (key, reference) in part(record, "g::") {
            let value = try XCTUnwrap(flat[key], key), agreement = cosine(value, reference)
            floor = min(floor, agreement)
            distances[key] = NFKFloat64Step.distance(value, reference)
            XCTAssertGreaterThan(agreement, 0.999, key)
        }
        print("VALIDATION PARITY basicvsr-loss: loss \(loss) against \(expected), output cosine \(forward), "
              + "gradient cosine floor \(floor); farthest " + NFKFloat64Step.farthest(distances, reference: part(record, "d::")))
    }

    func testTheFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try MLX.loadArrays(url: try path("IK_PARITY_BASICVSR_LOSS"))
        let net = try NFKMLXVideoSR.network(weightsURL: try path("IK_VAL_VIDEOSR"))
        try NFKMLXVideoSR.freeze(net, .everything)
        try NFKFloat64Step.with(net) {
            let small = try XCTUnwrap(record["small"]).asType(.float64), large = try XCTUnwrap(record["large"]).asType(.float64)
            let (terms, slopes) = NFKFloat64Step.gradients(of: net, terms: 1) {
                [NFKMLXVideoSR.loss(net.upscaleForTraining(small, recomputing: false), large)]
            }
            let loss = terms[0].asType(.float32).item(Float.self), expected = try XCTUnwrap(record["loss"]).item(Float.self)
            XCTAssertEqual(loss, expected, accuracy: 1e-6 * max(expected, 1))
            try compareNorms(slopes, record, share: 1e-4)
            var worst = 0.0, weakest = ""
            for (key, reference) in part(record, "g::") {
                let distance = NFKFloat64Step.distance(try XCTUnwrap(slopes[key], key), reference)
                XCTAssertLessThan(distance, 1e-4, key)
                if distance > worst {
                    (worst, weakest) = (distance, key)
                }
            }
            print("VALIDATION PARITY basicvsr-loss float64: loss \(loss) against \(expected), "
                  + (worst == 0 ? "every recorded gradient equal at float32 resolution" : "worst gradient distance \(worst) at \(weakest)"))
        }
    }

    func testTheFlowNetworkTrainsAtAnEighthOfTheRate() throws {
        try requireMLXRuntime()
        let item = try dimmedClip(patch: 16), net = try NFKMLXVideoSR.network(weightsURL: nil, configuration: .tiny)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 + 0) })
        eval(Array(before.values))
        try NFKMLXVideoSR.freeze(net, .everything)
        let slopes = gradients(net, item, recomputing: true).gradients
        try NFKMLXVideoSR.fineTune(net, examples: { _ in item }, learningRate: 1e-3, steps: 1)
        for (key, value) in net.parameters().flattened() {
            let moved = largest(value - (try XCTUnwrap(before[key])))
            guard !["spynet.mean", "spynet.std"].contains(key) else {
                XCTAssertEqual(moved, 0, key)
                continue
            }
            // Adam's first step moves a value by `rate · |g| / (|g| + 1e-8)`, the rate itself where the gradient is far above 1e-8.
            let slope = largest(try XCTUnwrap(slopes[key], key))
            let expected = 1e-3 * (key.hasPrefix("spynet.") ? 0.125 : 1) * slope / (slope + 1e-8)
            XCTAssertGreaterThan(moved, 0, key)
            XCTAssertEqual(moved, expected, accuracy: 0.05 * expected, key)
        }
    }

    // MARK: - Clips

    func testEveryFrameIsCutAtTheSamePlace() throws {
        try requireMLXRuntime()
        let still = try (0 ..< 3).map { _ in try waves(side: 120, frame: 0) }
        for seed in UInt64(0) ..< 4 {
            let pair = try NFKMLXVideoSR.trainingExample(frames: still, patchSize: 16, seed: seed)
            XCTAssertEqual(pair.small.shape, [3, 16, 16, 3])
            XCTAssertEqual(pair.large.shape, [3, 64, 64, 3])
            XCTAssertEqual(largest(pair.large[0] - pair.large[2]), 0, "one still picture, one patch")
            XCTAssertEqual(largest(pair.small[0] - pair.small[1]), 0)
        }
        let one = try NFKMLXVideoSR.trainingExample(frames: still, patchSize: 16, seed: 1)
        let other = try NFKMLXVideoSR.trainingExample(frames: still, patchSize: 16, seed: 2)
        XCTAssertGreaterThan(largest(one.large - other.large), 0, "another seed cuts another patch")
    }

    func testAnUnusableClipIsRefused() throws {
        try requireMLXRuntime()
        let small = try waves(side: 32, frame: 0), large = try waves(side: 128, frame: 0)
        XCTAssertThrowsError(try NFKMLXVideoSR.trainingExample(frames: []), "no frames")
        XCTAssertThrowsError(try NFKMLXVideoSR.trainingExample(frames: [large, small], patchSize: 8), "two sizes")
        XCTAssertThrowsError(try NFKMLXVideoSR.trainingExample(frames: [large, large], smallFrames: [small], patchSize: 8),
                             "a frame has no small copy")
        let net = try NFKMLXVideoSR.network(weightsURL: nil, configuration: .tiny), item = try dimmedClip(patch: 8)
        XCTAssertThrowsError(try NFKMLXVideoSR.fineTune(net, examples: { _ in (item.small, item.small) }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXVideoSR.fineTune(net, examples: { $0 < 1 ? item : (item.small, item.small) }, steps: 3,
                                                        observer: { _ in steps += 1; return true }))
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // MARK: - Training

    func testRecomputingChangesNoGradient() throws {
        try requireMLXRuntime()
        let net = try NFKMLXVideoSR.network(weightsURL: nil, configuration: .tiny), item = try dimmedClip(patch: 16)
        try NFKMLXVideoSR.freeze(net, .everything)
        let plain = gradients(net, item, recomputing: false).gradients
        let recomputed = gradients(net, item, recomputing: true).gradients
        XCTAssertEqual(Set(plain.keys), Set(recomputed.keys))
        for (key, value) in plain {
            let other = try XCTUnwrap(recomputed[key])
            XCTAssertLessThanOrEqual(largest(value - other), 1e-6 + 1e-3 * largest(value), key)
        }
    }

    func testAPropagationRunLeavesTheFlowNetworkAlone() throws {
        try requireMLXRuntime()
        let net = try NFKMLXVideoSR.network(weightsURL: nil, configuration: .tiny), item = try dimmedClip(patch: 16)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 + 0) })
        eval(Array(before.values))
        try NFKMLXVideoSR.fineTune(net, examples: { _ in item }, trainable: .propagation, steps: 2)
        for (key, value) in net.parameters().flattened() {
            let moved = largest(value - (try XCTUnwrap(before[key])))
            XCTAssertEqual(moved > 0, !key.hasPrefix("spynet."), key)
        }
    }

    func testARunLowersTheLossAndItsFileReloads() throws {
        try requireMLXRuntime()
        let net = try NFKMLXVideoSR.network(weightsURL: nil, configuration: .tiny), item = try dimmedClip(patch: 16)
        let losses = try NFKMLXVideoSR.fineTune(net, examples: { _ in item }, learningRate: 3e-3, steps: 40, seed: 5)
        XCTAssertLessThan(try XCTUnwrap(losses.last), 0.7 * losses[0])
        let file = try scratch().appendingPathComponent("tuned.safetensors")
        try NFKMLXWeights.save(net, to: file)
        let reloaded = try NFKMLXVideoSR.network(weightsURL: file, configuration: .tiny)
        let frames = (0 ..< 3).map { item.small[0, $0] }
        for (own, other) in zip(net.upscaleSequence(frames), reloaded.upscaleSequence(frames)) {
            XCTAssertEqual(largest(own - other), 0)
        }
    }

    func testTheReleaseLearnsADegradationOfItsOwn() throws {
        try requireMLXRuntime()
        let release = try path("IK_VAL_VIDEOSR"), directory = try scratch()
        let original = directory.appendingPathComponent("original.mov"), scan = directory.appendingPathComponent("scan.mov")
        let frames = try (0 ..< 4).map { try waves(side: 192, frame: $0) }
        try NFKMLXVideoFile.write(frames, framesPerSecond: 24, to: original)
        try NFKMLXVideoFile.write(try (0 ..< 4).map { try waves(side: 48, frame: $0, gain: 0.5) }, framesPerSecond: 24, to: scan)
        let options = NFKMLXVideoSRFineTuneOptions()
        options.steps = 60
        options.framesPerExample = 3
        options.patchSize = 32
        options.learningRate = 5e-4
        let file = directory.appendingPathComponent("tuned.safetensors")
        let losses = try NFKMLXVideoSR.fineTune(weightsURL: release, clips: [NFKVideoAsset(fileURL: original)],
                                                smallClips: [NFKVideoAsset(fileURL: scan)], options: options, outputURL: file)
        XCTAssertLessThan(try XCTUnwrap(losses.last).floatValue, 0.5 * losses[0].floatValue)

        let backend = try NFKMLXVideoSR.clipBackend(weightsURL: file)
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputVideo: NFKVideoAsset(fileURL: scan)]))
        let clip = try XCTUnwrap(result.output(forKey: NFKOutputVideo) as? NFKVideoAsset)
        let output = try XCTUnwrap(clip.fileURL)
        defer { try? FileManager.default.removeItem(at: output) }
        let written = try NFKMLXVideoFile.read(output).frames
        XCTAssertEqual(written.count, 4)
        let target = try NFKMLXTrainingData.tensor(frames[1])
        let error = abs(try NFKMLXTrainingData.tensor(written[1]) - target).mean().item(Float.self)
        XCTAssertLessThan(error, 0.25 * target.mean().item(Float.self), "the tuned network restores the brightness")
    }
}
