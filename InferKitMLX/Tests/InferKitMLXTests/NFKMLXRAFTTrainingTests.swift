//
//  NFKMLXRAFTTrainingTests.swift
//  InferKitMLXTests
//
//  RAFT's fine-tune: the loss, the gradients, and the running statistics on the reference's own training code over the
//  released weights (`run_reference.py raft_loss`, IK_PARITY_RAFT_LOSS), the flow files, and train, save, reload round trips
//  through the backend.
//

import CoreGraphics
import ImageIO
import InferKit
import MLX
import MLXNN
import UniformTypeIdentifiers
import XCTest
@testable import InferKitMLX

final class NFKMLXRAFTTrainingTests: XCTestCase {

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

    private func scratchFile(_ name: String = "tuned.safetensors") throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("raft-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory.appendingPathComponent(name)
    }

    /// A smooth texture, drawn `right` and `down` pixels from its place.
    private func texture(width: Int, height: Int, right: Int = 0, down: Int = 0) throws -> CGImage {
        var bytes = [UInt8]()
        bytes.reserveCapacity(width * height * 4)
        for row in 0 ..< height {
            for column in 0 ..< width {
                let x = Float(column - right), y = Float(row - down)
                let red = 128 + 90 * sin(x / 9) * cos(y / 7)
                let green = 128 + 90 * sin((x + 2 * y) / 13)
                let blue = 128 + 90 * cos((x - y) / 11)
                bytes.append(UInt8(red))
                bytes.append(UInt8(green))
                bytes.append(UInt8(blue))
                bytes.append(255)
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    private func field(width: Int, height: Int, right: Float, down: Float, validity: Data? = nil) throws -> NFKMLXFlowField {
        let values = (0 ..< width * height).flatMap { _ in [right, down] }
        return try NFKMLXFlowField(width: width, height: height, vectors: values.withUnsafeBytes { Data($0) }, validity: validity)
    }

    private func largest(_ value: MLXArray) -> Float {
        abs(value.asType(.float32)).max().item(Float.self)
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

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_RAFT_LOSS"] else {
            throw XCTSkip("set IK_PARITY_RAFT_LOSS to the record of run_reference.py raft_loss")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func released() throws -> NFKMLXRAFTNet {
        guard let path = NFKMLXValidationConfig.environment["IK_RAW_RAFT"] else { throw XCTSkip("set IK_RAW_RAFT") }
        return try NFKMLXRAFT.network(weightsURL: URL(fileURLWithPath: path))
    }

    /// The recorded arrays under `prefix`, by this package's names and in its layout.
    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            guard key.hasPrefix(prefix) else { return nil }
            let name = NFKMLXRAFT.remapReferenceKey(String(key.dropFirst(prefix.count)))
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        })
    }

    /// A normalization over the batch or the picture subtracts the mean, so the bias of the convolution before it has no
    /// gradient: both sides hold rounding there, far under the largest gradient.
    private func isCanceled(_ key: String, stage: NFKMLXRAFTStage) -> Bool {
        guard key.hasSuffix(".bias"), !key.hasSuffix("net.conv2.bias"),
              key.hasPrefix("fnet.") || (stage == .chairs && key.hasPrefix("cnet.")) else { return false }
        return ["conv1", "conv2", "downsample"].contains(String(key.split(separator: ".").dropLast().last ?? ""))
    }

    private func compare(_ net: NFKMLXRAFTNet, _ record: [String: MLXArray], stage: NFKMLXRAFTStage, iterations: Int,
                         named name: String) throws {
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        net.prepare(training: .everything, holdsStatistics: stage != .chairs)
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        let arrays = try [array("frame0"), array("frame1"), array("flow"), array("valid")]
        let (results, nested) = valueAndGrad(model: net) { net, arrays in
            let flows = net.flows(arrays[0], arrays[1], iterations: iterations)
            let loss = NFKMLXRAFT.sequenceLoss(flows, flow: arrays[2], valid: arrays[3], decay: stage.updateDecay)
            return [loss, flows[flows.count - 1]]
        }(net, arrays)
        let gradients = Dictionary(uniqueKeysWithValues: nested.flattened())
        eval(results + Array(gradients.values))
        let loss = results[0].item(Float.self), expected = try array(name + ".loss").item(Float.self)
        XCTAssertEqual(loss, expected, accuracy: 1e-4 * expected, name)
        let drift = largest(results[1] - (try array(name + ".flow")))
        XCTAssertLessThan(drift, 0.01, "pixels")
        let norms = part(record, name + ".n::")
        XCTAssertEqual(Set(gradients.keys), Set(norms.keys), "every weight and bias trains, and no running statistic")
        var worst: Float = 0
        let widest = gradients.values.map { largest($0) }.max() ?? 0
        for (key, norm) in norms {
            let value = sqrt(try XCTUnwrap(gradients[key], key).square().sum()).item(Float.self), wanted = norm.item(Float.self)
            guard !isCanceled(key, stage: stage) else {
                let entry = largest(try XCTUnwrap(gradients[key], key))
                XCTAssertLessThan(wanted, 1e-5 * widest, key)
                XCTAssertLessThan(entry, 1e-5 * widest, key)
                print("raft idle \(name) \(key) \(entry) against \(wanted), largest gradient \(widest)")
                continue
            }
            worst = max(worst, abs(value - wanted) / max(wanted, 1e-7))
            XCTAssertEqual(value, wanted, accuracy: 0.01 * wanted + 1e-7, name + " " + key)
        }
        var floor = 1.0
        if name == "sintel" {
            for (key, reference) in part(record, "g::") where !isCanceled(key, stage: stage) {
                let agreement = cosine(try XCTUnwrap(gradients[key], key), reference)
                floor = min(floor, agreement)
                XCTAssertGreaterThan(agreement, 0.9999, key)
            }
        }
        print("raft loss \(name) \(loss) against \(expected), flow within \(drift), gradient cosine \(floor), norm within \(worst)")
    }

    // MARK: - The objective

    func testTheFineTuningStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try released()
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().filter { $0.0.contains("running_") }
            .map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        try compare(net, record, stage: .sintel, iterations: 12, named: "sintel")
        for (key, value) in net.parameters().flattened() where key.contains("running_") {
            XCTAssertEqual(largest(value - (try XCTUnwrap(before[key], key))), 0, key)
        }
    }

    func testTheFirstStageStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record(), net = try released()
        try compare(net, record, stage: .chairs, iterations: 4, named: "chairs")
        // The pass folded the batch's statistics as torch does, whose variance is the unbiased one.
        let held = Dictionary(uniqueKeysWithValues: net.parameters().flattened()), statistics = part(record, "s::")
        XCTAssertEqual(statistics.count, 30)
        for (key, value) in statistics {
            let measured = try XCTUnwrap(held[key], key)
            XCTAssertLessThan(largest(measured - value), 1e-4 * max(largest(value), 1), key)
        }
    }

    func testTheStagesAndTheScheduleAreTheReferences() throws {
        try requireMLXRuntime()
        let record = try record()
        for (stage, name) in [(.chairs, "chairs"), (.things, "things"), (.sintel, "sintel"), (.kitti, "kitti")]
            as [(NFKMLXRAFTStage, String)] {
            let row = try XCTUnwrap(record["stage." + name]).asArray(Float.self)
            XCTAssertEqual([stage.learningRate, stage.weightDecay, stage.updateDecay], row, name)
        }
        let schedule = NFKMLXLearningRateSchedule.linearOneCycle(steps: 200, rise: 0.05)
        let rates = try XCTUnwrap(record["rates"]).asArray(Float.self)
        XCTAssertEqual(rates.count, 100)
        for (step, rate) in rates.enumerated() {
            XCTAssertEqual(schedule.multiplier(step), rate, accuracy: 1e-6, "\(step)")
        }
    }

    func testPixelsWithoutAKnownMotionScoreNothing() throws {
        try requireMLXRuntime()
        let predicted = MLXArray.zeros([1, 2, 2, 2])
        let flow = MLXArray([1, 1, 500, 0, .infinity, 0, 3, 5] as [Float], [1, 2, 2, 2])
        let valid = MLXArray([1, 1, 0, 1] as [Float], [1, 2, 2, 1])
        let loss = NFKMLXRAFT.sequenceLoss([predicted, predicted], flow: flow, valid: valid, decay: 0.5)
        XCTAssertEqual(loss.item(Float.self), 1.5 * 10 / 8, accuracy: 1e-6)
    }

    // MARK: - The network

    func testTheTrainingLookupReadsTheSameNeighborhoods() throws {
        try requireMLXRuntime()
        let (height, width) = (16, 20)
        let levels = NFKRAFTCorrelation.pyramid(MLXRandom.normal([1, height, width, 8]), MLXRandom.normal([1, height, width, 8]))
        let coords = NFKMLXRAFTNet.coordinateGrid(height: height, width: width)
            + MLXRandom.uniform(low: -12, high: 12, [1, height, width, 2])
        eval(levels + [coords])
        let gathered = NFKRAFTCorrelation.gatherLookup(levels, coords: coords, height: height, width: width)
        let read = NFKRAFTCorrelation.trainingLookup(levels, coords: coords.reshaped([height * width, 2]))
        XCTAssertLessThan(largest(read.reshaped(gathered.shape) - gathered), 1e-5 * max(largest(gathered), 1))
    }

    // A training batch computes what inference computes for each pair.
    func testABatchFlowsAsItsPairsDo() throws {
        try requireMLXRuntime()
        let net = NFKMLXRAFT.makeNet(iterations: 3)
        let frame0 = MLXRandom.uniform(low: 0, high: 1, [2, 128, 136, 3]), frame1 = MLXRandom.uniform(low: 0, high: 1, [2, 128, 136, 3])
        let flows = net.flows(frame0, frame1, iterations: 3)
        XCTAssertEqual(flows.map(\.shape), Array(repeating: [2, 128, 136, 2], count: 3))
        for index in 0 ..< 2 {
            let alone = net.flow(frame0[index ..< index + 1], frame1[index ..< index + 1])
            XCTAssertLessThan(largest(flows[2][index] - alone), 1e-3 * max(largest(alone), 1))
        }
    }

    // MARK: - Reading flow

    func testAMiddleburyFileReads() throws {
        try requireMLXRuntime()
        var data = Data()
        for word in [Float(202_021.25).bitPattern, 3, 2] as [UInt32] {
            withUnsafeBytes(of: word.littleEndian) { data.append(contentsOf: $0) }
        }
        let values: [Float] = [1, -2, 0.5, 4, 1e10, 1e10, 7, 8, -9, 10, 11, 12.25]
        for value in values {
            withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) }
        }
        let file = try scratchFile("motion.flo")
        try data.write(to: file)
        let field = try NFKMLXFlowField(contentsOf: file)
        XCTAssertEqual([field.width, field.height], [3, 2])
        XCTAssertNil(field.validity)
        XCTAssertEqual(field.tensor().asArray(Float.self), values)
        XCTAssertEqual(field.known(field.tensor()).asArray(Float.self), [1, 1, 0, 1, 1, 1])
        try data.dropLast(4).write(to: file)
        XCTAssertThrowsError(try NFKMLXFlowField(contentsOf: file))
        XCTAssertThrowsError(try NFKMLXFlowField(width: 2, height: 2, vectors: Data(count: 8), validity: nil))
    }

    func testAKITTIPictureReads() throws {
        try requireMLXRuntime()
        let samples: [UInt16] = [32768, 32768, 1, 32768 + 64, 32768 - 96, 1, 0, 0, 0, 33000, 40000, 1]
        let stored = samples.map(\.littleEndian).withUnsafeBytes { Data($0) }
        let layout = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue | CGBitmapInfo.byteOrder16Little.rawValue)
        let image = try XCTUnwrap(CGImage(width: 2, height: 2, bitsPerComponent: 16, bitsPerPixel: 48, bytesPerRow: 12,
                                          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: layout,
                                          provider: try XCTUnwrap(CGDataProvider(data: stored as CFData)), decode: nil,
                                          shouldInterpolate: false, intent: .defaultIntent))
        let file = try scratchFile("motion.png")
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(file as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        let field = try NFKMLXFlowField(contentsOf: file), motion = field.tensor()
        XCTAssertEqual(motion.asArray(Float.self), [0, 0, 1, -1.5, -512, -512, 3.625, 113])
        XCTAssertEqual(field.known(motion).asArray(Float.self), [1, 1, 0, 1])
    }

    // MARK: - Reading pairs

    func testAnExampleCutsTheMiddleWithoutASeed() throws {
        try requireMLXRuntime()
        let example = try NFKMLXRAFT.trainingExample(
            frame0: try texture(width: 200, height: 160), frame1: try texture(width: 200, height: 160, right: 4, down: -3),
            flow: try field(width: 200, height: 160, right: 4, down: -3), width: 136, height: 128)
        XCTAssertEqual(example.frame0.shape, [128, 136, 3])
        XCTAssertEqual(example.flow[5, 9].asArray(Float.self), [4, -3])
        let whole = try NFKMLXTrainingData.tensor(try texture(width: 200, height: 160))
        XCTAssertEqual(largest(example.frame0 - whole[16 ..< 144, 32 ..< 168]), 0)
        // The first frame's pixel is the second's four columns on and three rows up.
        let overlap = example.frame0[3 ..< 128, 0 ..< 132] - example.frame1[0 ..< 125, 4 ..< 136]
        XCTAssertEqual(largest(overlap), 0)
    }

    // Whatever an example draws, its flow still carries the first frame onto the second.
    func testASeededExampleKeepsItsFlowTrue() throws {
        try requireMLXRuntime()
        let frames = (try texture(width: 260, height: 220), try texture(width: 260, height: 220, right: 6, down: 4))
        let dense = try field(width: 260, height: 220, right: 6, down: 4)
        let sparse = try field(width: 260, height: 220, right: 6, down: 4, validity: Data(repeating: 1, count: 260 * 220))
        var signs = Set<[Bool]>(), sizes = Set<Float>(), sparseSizes = Set<Float>()
        for seed in 0 ..< 16 as Range<UInt64> {
            for motion in [dense, sparse] {
                let example = try NFKMLXRAFT.example(frame0: frames.0, frame1: frames.1, flow: motion, width: 160, height: 128,
                                                     seed: seed, recolors: false)
                XCTAssertEqual(example.frame0.shape, [128, 160, 3])
                let vector = (example.flow.sum(axes: [0, 1]) / example.valid.sum()).asArray(Float.self)
                XCTAssertLessThan(largest(example.valid * (example.flow - MLXArray(vector))), 1e-3, "one motion everywhere")
                // Enlarging a measured field leaves pixels between its vectors.
                XCTAssertGreaterThan(example.valid.mean().item(Float.self), motion === sparse ? 0.4 : 0.999)
                if motion === sparse {
                    sparseSizes.insert(abs(vector[0]))
                } else {
                    sizes.insert(abs(vector[0]))
                }
                signs.insert(vector.map { $0 < 0 } + [motion === sparse])
                // The second frame read where the flow points is the first, up to what resizing smooths.
                let (across, down) = (Int(vector[0].rounded()), Int(vector[1].rounded()))
                let here = example.frame0[32 ..< 96, 40 ..< 120]
                let there = example.frame1[32 + down ..< 96 + down, 40 + across ..< 120 + across]
                let away = example.frame1[32 - down ..< 96 - down, 40 - across ..< 120 - across]
                let error = abs(here - there).mean().item(Float.self)
                XCTAssertLessThan(error, 0.05, "seed \(seed)")
                XCTAssertLessThan(error, 0.5 * abs(here - away).mean().item(Float.self), "seed \(seed)")
            }
        }
        XCTAssertGreaterThan(signs.count, 2)
        XCTAssertGreaterThan(sizes.count, 4)
        XCTAssertGreaterThan(sparseSizes.count, 4)
        XCTAssertFalse(signs.contains { $0[1] && $0[2] }, "a measured field is never turned upside down")
    }

    // Two equal frames stay equal but for the patches, which hold one color each time.
    func testTheColorsChangeTogetherAndPatchesHideTheSecondFrame() throws {
        try requireMLXRuntime()
        let frame = try NFKMLXTrainingData.tensor(try texture(width: 160, height: 128))
        var patched = 0, apart = 0
        for seed in 0 ..< 40 as Range<UInt64> {
            var generator = NFKMLXSplitMix64(seed: seed)
            let (first, second) = NFKMLXRAFT.recolored(frame, frame, dense: false, using: &generator)
            XCTAssertGreaterThan(largest(first - frame), 0)
            let (one, other) = (NFKPillowPicture(first).pixels, NFKPillowPicture(second).pixels)
            let hidden = stride(from: 0, to: one.count, by: 3).filter { one[$0 ..< $0 + 3] != other[$0 ..< $0 + 3] }
            XCTAssertLessThanOrEqual(Set(hidden.map { Array(other[$0 ..< $0 + 3]) }).count, 1)
            patched += hidden.isEmpty ? 0 : 1
            var dense = NFKMLXSplitMix64(seed: seed)
            let pair = NFKMLXRAFT.recolored(frame, frame, dense: true, using: &dense)
            apart += abs(pair.0 - pair.1).mean().item(Float.self) > 0.02 ? 1 : 0
        }
        XCTAssertTrue((8 ... 32).contains(patched), "\(patched) of 40")
        XCTAssertGreaterThan(apart, 0)
    }

    func testMeasuredVectorsMoveAsTheReferenceMovesThem() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_RAFT_SPARSE"] else {
            throw XCTSkip("set IK_PARITY_RAFT_SPARSE to `run_reference.py raft_sparse`'s record")
        }
        let record = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        let vectors = try array("flow").asArray(Float.self), measured = try array("valid").asArray(Float.self)
        let field = try NFKMLXFlowField(width: 50, height: 40, vectors: vectors.withUnsafeBytes { Data($0) },
                                        validity: Data(measured.map { $0 > 0 ? 1 : 0 }))
        func doubles(_ key: String) throws -> [Double] {
            try XCTUnwrap(record[key].flatMap { $0.dtype == .int64 ? $0 : nil }, "\(key) as bit patterns").asArray(Int64.self)
                .map { Double(bitPattern: UInt64(bitPattern: $0)) }
        }
        let factors = try doubles("factors")
        for index in 0 ..< factors.count / 2 {
            let flow = try array("flow.\(index)"), known = try array("valid.\(index)")
            let moved = field.moved(across: factors[2 * index], down: factors[2 * index + 1], width: flow.dim(1), height: flow.dim(0))
            XCTAssertEqual(largest(moved.flow - flow), 0, "\(index)")
            XCTAssertEqual(largest(moved.known[0..., 0..., 0] - known), 0, "\(index)")
        }
    }

    // MARK: - The recipe

    private func examples(right: Int = 5, down: Int = -3) throws -> [NFKMLXFlowTrainingExample] {
        let example = try NFKMLXRAFT.trainingExample(
            frame0: try texture(width: 128, height: 128), frame1: try texture(width: 128, height: 128, right: right, down: down),
            flow: try field(width: 128, height: 128, right: Float(right), down: Float(down)), width: 128, height: 128)
        return [example]
    }

    func testARunOverTheUpdateLeavesTheEncodersAlone() throws {
        try requireMLXRuntime()
        let net = NFKMLXRAFT.makeNet(), pair = try examples()
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        try NFKMLXRAFT.fineTune(net, examples: { _ in pair }, stage: .chairs, trainable: .update, iterations: 2, steps: 2)
        for (name, value) in net.parameters().flattened() {
            let moved = !arrayEqual(value, try XCTUnwrap(before[name])).item(Bool.self)
            if !name.hasPrefix("update.") {
                XCTAssertFalse(moved, name)
            } else if name.hasSuffix("weight") {
                XCTAssertTrue(moved, name)
            }
        }
    }

    func testARunLowersTheLossAndReloadsThroughTheBackend() throws {
        try requireMLXRuntime()
        let net = NFKMLXRAFT.makeNet(), pair = try examples()
        let losses = try NFKMLXRAFT.fineTune(net, examples: { _ in pair }, stage: .chairs, iterations: 4, steps: 30)
        XCTAssertEqual(losses.count, 30)
        XCTAssertLessThan(losses.suffix(3).reduce(0, +), 0.8 * losses.prefix(3).reduce(0, +))
        let file = try scratchFile()
        try NFKMLXWeights.save(net, to: file)
        let reloaded = try NFKMLXRAFT.network(weightsURL: file)
        let (first, second) = (pair[0].frame0, pair[0].frame1)
        XCTAssertEqual(largest(reloaded.flow(first, second) - net.flow(first, second)), 0)
        let request = NFKInferenceRequest(inputs: [NFKMLXRAFT.frame0Key: try texture(width: 128, height: 128),
                                                   NFKMLXRAFT.frame1Key: try texture(width: 128, height: 128, right: 5)])
        XCTAssertNotNil(try NFKMLXRAFT.backend(weightsURL: file).runInference(for: request).output(forKey: NFKOutputImage))
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = NFKMLXRAFT.makeNet(), pair = try examples()
        let small = NFKMLXFlowTrainingExample(frame0: MLXArray.zeros([64, 128, 3]), frame1: MLXArray.zeros([64, 128, 3]),
                                              flow: MLXArray.zeros([64, 128, 2]), valid: MLXArray.ones([64, 128, 1]))
        XCTAssertThrowsError(try NFKMLXRAFT.fineTune(net, examples: { _ in [] }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXRAFT.fineTune(net, examples: { $0 < 1 ? pair : [small] }, iterations: 1, steps: 4,
                                                     observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("at least 128"), "\(error)")
        }
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // MARK: - The release

    /// Fine-tunes the release from Objective-C's entry on three motions of one texture, each labeled `scale` times its motion,
    /// and returns the losses and the end-point error against that label on the first motion, before and after.
    private func runTheRelease(steps: Int, scale: Float) throws -> (losses: [Float], before: Float, after: Float) {
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_RAFT"] else { throw XCTSkip("set IK_VAL_RAFT") }
        let (width, height) = (320, 256), file = try scratchFile(), release = URL(fileURLWithPath: path)
        let motions = [(6, 4), (-5, 3), (9, -7)]
        let options = NFKMLXRAFTFineTuneOptions()
        options.steps = steps
        options.width = 256
        options.height = 192
        NFKMLXGPU.resetPeakMemory()
        let losses = try NFKMLXRAFT.fineTune(
            weightsURL: release,
            firstFrames: motions.map { _ in try texture(width: width, height: height) },
            secondFrames: motions.map { try texture(width: width, height: height, right: $0.0, down: $0.1) },
            flows: motions.map { try field(width: width, height: height, right: scale * Float($0.0), down: scale * Float($0.1)) },
            options: options, outputURL: file).map(\.floatValue)
        let first = try NFKMLXTrainingData.tensor(try texture(width: width, height: height))
        let second = try NFKMLXTrainingData.tensor(try texture(width: width, height: height, right: 6, down: 4))
        func error(_ weights: URL) throws -> Float {
            let flow = try NFKMLXRAFT.network(weightsURL: weights, iterations: 12).flow(first, second)
            let away = flow[32 ..< 224, 32 ..< 288] - MLXArray([6 * scale, 4 * scale])
            return sqrt(away.square().sum(axis: 2)).mean().item(Float.self)
        }
        let before = try error(release), after = try error(file)
        print("raft release: labels at \(scale), losses \(losses), end-point error \(before) then \(after), "
              + "peak \(NFKMLXGPU.peakMemory >> 20) MiB")
        XCTAssertEqual(losses.count, steps)
        return (losses, before, after)
    }

    // The release reads these motions to a tenth of a pixel already, so a short run has nothing to teach and must not harm it.
    func testTheReleaseKeepsWhatItReadsWell() throws {
        try requireMLXRuntime()
        let run = try runTheRelease(steps: 12, scale: 1)
        XCTAssertLessThan(run.after, 2 * run.before)
    }

    // Labels at twice the motion are a rule the release cannot know, so only training lowers the error.
    func testTheReleaseLearnsLabelsOfItsOwn() throws {
        try requireMLXRuntime()
        let run = try runTheRelease(steps: 36, scale: 2)
        XCTAssertLessThan(run.losses.suffix(3).reduce(0, +), run.losses.prefix(3).reduce(0, +))
        XCTAssertLessThan(run.after, run.before)
    }
}
