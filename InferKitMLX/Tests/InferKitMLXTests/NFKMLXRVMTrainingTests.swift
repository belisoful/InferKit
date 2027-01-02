//
//  NFKMLXRVMTrainingTests.swift
//  InferKitMLXTests
//
//  Robust Video Matting's fine-tune: the losses, the gradients, the running statistics, and three updates on the reference's
//  own training code over the released weights (`run_reference.py rvm_loss`, IK_PARITY_RVM_LOSS and
//  IK_PARITY_RVM_RESNET50_LOSS), the footage reader, and train, save, reload round trips through the backend.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXRVMTrainingTests: XCTestCase {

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

    private func scratchFile() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("rvm-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory.appendingPathComponent("tuned.safetensors")
    }

    /// A picture whose pixel at a column and a row is `color`.
    private func picture(_ width: Int, _ height: Int, _ color: (Int, Int) -> [UInt8]) throws -> CGImage {
        var bytes = [UInt8]()
        bytes.reserveCapacity(width * height * 4)
        for row in 0 ..< height {
            for column in 0 ..< width {
                bytes.append(contentsOf: color(column, row))
                bytes.append(255)
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    /// A warm disc's matte, moved by the frame's index.
    private func disc(_ frame: Int, width: Int, height: Int) throws -> CGImage {
        let radius = Float(height) * 0.3, middle = (Float(width) * 0.4 + Float(frame * 3), Float(height) * 0.5)
        return try picture(width, height) { column, row in
            let across = Float(column) - middle.0, down = Float(row) - middle.1
            let covered = min(max((radius - (across * across + down * down).squareRoot()) / 4 + 0.5, 0), 1)
            return Array(repeating: UInt8(covered * 255), count: 3)
        }
    }

    private func subject(frames: Int, width: Int, height: Int) throws -> NFKMLXRVMFootage {
        let color = try picture(width, height) { column, row in [220, UInt8(120 + (column + row) % 60), 90] }
        let scene = try picture(width, height) { column, row in [UInt8(row % 90), UInt8(60 + column % 100), 140] }
        return try NFKMLXRVMFootage(foregrounds: Array(repeating: color, count: frames),
                                    mattes: try (0 ..< frames).map { try disc($0, width: width, height: height) },
                                    backgrounds: [scene])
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

    private func record(_ key: String) throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment[key] else {
            throw XCTSkip("set \(key) to the record of run_reference.py rvm_loss")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func released(_ key: String = "IK_VAL_RVM", _ configuration: NFKMLXRVMConfiguration = .large) throws -> NFKMLXRVMNet {
        guard let path = NFKMLXValidationConfig.environment[key] else { throw XCTSkip("set \(key)") }
        return try NFKMLXRVM.network(weightsURL: URL(fileURLWithPath: path), configuration: configuration)
    }

    /// The recorded arrays under `prefix`, by this package's names and in its layout.
    private func part(_ record: [String: MLXArray], _ prefix: String, _ net: NFKMLXRVMNet) -> [String: MLXArray] {
        let configuration = net.configuration
        return Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            guard key.hasPrefix(prefix) else { return nil }
            let name = NFKMLXRVM.moduleKey(String(key.dropFirst(prefix.count)), resNet: configuration.resNet != nil,
                                           blocks: configuration.blocks)
            return (name, value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)
        })
    }

    private static let passes: [(name: String, pass: NFKRVMTrainingPass, ratio: Float)] = [
        ("matting", .matting, 1), ("refined", .refined, 0.5), ("segmentation", .segmentation, 1)
    ]

    /// The bias a MobileNetV3 block's linear projection ends in, past the last skip feature. Only 1×1 convolutions and their
    /// normalizations read it there, and those take a constant away: both sides hold rounding, and
    /// the reference's own at single precision is the measure of ours.
    private func isIdle(_ key: String, _ configuration: NFKMLXRVMConfiguration) -> Bool {
        let parts = key.split(separator: ".")
        guard configuration.resNet == nil, key.hasSuffix(".project.bn.bias"), parts.count > 2, parts[1] == "blocks",
              let index = Int(parts[2]) else { return false }
        return index > (configuration.captures.max() ?? 0)
    }

    /// With `sides`, the encoder's rectifiers take the float64 step's sides, and each unit that would fall on the other one is
    /// within rounding of zero.
    private func compare(_ net: NFKMLXRVMNet, _ record: [String: MLXArray], _ name: String, sides: NFKRectifierSides? = nil) throws {
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(record[name + "." + key], key) }
        let (_, pass, ratio) = try XCTUnwrap(Self.passes.first { $0.name == name })
        net.prepare(training: .everything, reached: [pass])
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        let arrays = try [array("pictures"), array("truth"), array("foreground")]
        var terms = [String]()
        let exact = sides?.inputs ?? []
        let step = valueAndGrad(model: net) { net, arrays in
            let output = net.trainingOutput(arrays[0], pass: pass, downsampleRatio: ratio)
            guard let foreground = output.foreground else {
                terms = []
                return [NFKMLXRVMObjective.segmentation(output.matte, mask: arrays[1]), output.matte]
            }
            let parts = NFKMLXRVMObjective.terms(foreground: foreground, matte: output.matte, trueForeground: arrays[2],
                                                 trueMatte: arrays[1])
            terms = parts.map(\.key)
            let total = NFKMLXRVMObjective.matting(foreground: foreground, matte: output.matte, trueForeground: arrays[2],
                                                   trueMatte: arrays[1])
            return [total, output.matte] + parts.map(\.value)
        }
        let (results, nested) = sides?.taking { step(net, arrays) } ?? step(net, arrays)
        let gradients = Dictionary(uniqueKeysWithValues: nested.flattened())
        eval(results + Array(gradients.values))
        XCTAssertEqual(terms.count, pass == .segmentation ? 0 : 5)
        if let sides {
            XCTAssertEqual(sides.inputs.count, exact.count)
            var turned = 0, farthest: Float = 0
            for (own, reference) in zip(sides.inputs, exact) {
                let apart = ((own .> 0) .!= (reference .> 0)).asType(.float32)
                turned += Int(apart.sum().item(Float.self))
                farthest = max(farthest, largest(reference * apart) / largest(reference))
            }
            XCTAssertLessThan(farthest, 1e-4, name + ": a unit away from zero falls on the other side")
            print("rvm sides \(name): \(turned) units of \(exact.count) rectifiers turned, the farthest \(farthest) of its layer's largest")
        }
        for (term, value) in zip(["total", ""] + terms, results) where !term.isEmpty {
            let expected = try array(term).item(Float.self)
            XCTAssertEqual(value.item(Float.self), expected, accuracy: 1e-4 * expected + 1e-7, name + " " + term)
        }
        let output = try array("output"), drift = largest(results[1] - output)
        XCTAssertLessThan(drift, 1e-3 * max(largest(output), 1), name)
        let norms = part(record, name + ".n::", net)
        XCTAssertEqual(Set(gradients.keys), Set(norms.keys), "the pass trains what it reaches, and no running statistic")
        // The record names every gradient that is zero in float64, with the reference's own float32 norm there.
        let idle = part(record, name + ".idle::", net)
        XCTAssertEqual(Set(idle.keys), Set(norms.keys.filter { isIdle($0, net.configuration) }), name)
        // Some units sit at a kink, so a float32 step is rounding there: each entry is held to the farthest the reference's own
        // float32 lands when its picture and weights move by one unit in the last place, and to 1 % where that is closer. The
        // float64 steps hold the arithmetic itself.
        let single = part(record, name + ".d::", net), reruns = part(record, name + ".r::", net)
        func limit(_ key: String) throws -> Double {
            Double(max(0.01, largest(try XCTUnwrap(single[key], key)), largest(try XCTUnwrap(reruns[key], key))))
        }
        var worst: Float = 0
        for (key, norm) in norms {
            let value = sqrt(try XCTUnwrap(gradients[key], key).square().sum()).item(Float.self), wanted = norm.item(Float.self)
            guard !isIdle(key, net.configuration) else {
                let rounding = try XCTUnwrap(idle[key], key).item(Float.self)
                XCTAssertLessThanOrEqual(value, 2 * rounding, name + " " + key)
                print("rvm idle \(name) \(key) \(value) against \(rounding)")
                continue
            }
            worst = max(worst, abs(value - wanted) / max(wanted, 1e-7))
            XCTAssertEqual(value, wanted, accuracy: Float(try limit(key)) * wanted + 1e-7, name + " " + key)
        }
        var floor = 1.0, distances = [String: Double]()
        for (key, reference) in part(record, name + ".g::", net) where !isIdle(key, net.configuration) {
            let gradient = try XCTUnwrap(gradients[key], key), distance = NFKFloat64Step.distance(gradient, reference)
            floor = min(floor, cosine(gradient, reference))
            distances[key] = distance
            XCTAssertLessThan(distance, try limit(key), name + " " + key)
        }
        print("rvm loss \(name) farthest: \(NFKFloat64Step.farthest(distances, reference: single))")
        print("rvm loss \(name) \(results[0].item(Float.self)), output within \(drift), gradient cosine \(floor), norm within \(worst)")
    }

    /// The step in float64 on MLX's CPU, where the kinks that scatter a float32 step fall on the same side as the reference's.
    private func compareInFloat64(_ name: String, record: [String: MLXArray]? = nil, net: NFKMLXRVMNet? = nil,
                                  sides: NFKRectifierSides? = nil) throws {
        let record = try record ?? self.record("IK_PARITY_RVM_LOSS"), net = try net ?? released()
        let (_, pass, ratio) = try XCTUnwrap(Self.passes.first { $0.name == name })
        net.prepare(training: .everything, reached: [pass])
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        try NFKFloat64Step.with(net) {
            let arrays = try ["pictures", "truth", "foreground"].map { try XCTUnwrap(record[name + "." + $0], $0).asType(.float64) }
            func step() -> ([MLXArray], [String: MLXArray]) {
                NFKFloat64Step.gradients(of: net, terms: 1) {
                    let output = net.trainingOutput(arrays[0], pass: pass, downsampleRatio: ratio)
                    guard let foreground = output.foreground else {
                        return [NFKMLXRVMObjective.segmentation(output.matte, mask: arrays[1])]
                    }
                    return [NFKMLXRVMObjective.matting(foreground: foreground, matte: output.matte, trueForeground: arrays[2],
                                                       trueMatte: arrays[1])]
                }
            }
            let (terms, slopes) = sides?.recording(step) ?? step()
            let loss = terms[0].item(Float.self), expected = try XCTUnwrap(record[name + ".total"]).item(Float.self)
            XCTAssertEqual(terms[0].dtype, .float64)
            XCTAssertEqual(loss, expected, accuracy: 1e-6 * expected, name)
            let norms = part(record, name + ".n::", net), recorded = part(record, name + ".g::", net)
            XCTAssertEqual(Set(slopes.keys), Set(norms.keys))
            let overall = norms.values.map { $0.item(Float.self) }.max() ?? 0
            var worst = 0.0, weakest = ""
            for (key, norm) in norms {
                let slope = try XCTUnwrap(slopes[key], key), wanted = norm.item(Float.self)
                XCTAssertEqual(slope.dtype, .float64, key)
                let own = sqrt(slope.square().sum()).item(Float.self)
                guard !isIdle(key, net.configuration) else {
                    XCTAssertLessThan(max(own, wanted), 1e-9 * overall, name + " " + key)
                    continue
                }
                XCTAssertEqual(own, wanted, accuracy: 1e-5 * wanted, name + " " + key)
                guard let reference = recorded[key] else { continue }
                let distance = NFKFloat64Step.distance(slope, reference)
                XCTAssertLessThan(distance, 1e-5, name + " " + key)
                if distance > worst {
                    (worst, weakest) = (distance, key)
                }
            }
            print("rvm float64 \(name) \(loss) against \(expected), worst gradient distance \(worst) at \(weakest)")
        }
    }

    // MARK: - The objective

    func testTheMattingFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        try compareInFloat64("matting")
    }

    func testTheGuidedFilterFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        try compareInFloat64("refined")
    }

    func testTheSegmentationFloat64StepMatchesTheReference() throws {
        try requireMLXRuntime()
        try compareInFloat64("segmentation")
    }

    func testTheMattingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_RVM_LOSS"), net = try released()
        try compare(net, record, "matting")
        // The pass folded the clips' statistics as torch does: at 0.01 in the encoder and 0.1 after it.
        let held = Dictionary(uniqueKeysWithValues: net.parameters().flattened()), statistics = part(record, "s::", net)
        XCTAssertEqual(statistics.count, held.keys.filter { $0.contains("running_") }.count)
        for (key, value) in statistics {
            let measured = try XCTUnwrap(held[key], key)
            XCTAssertLessThan(largest(measured - value), 1e-4 * max(largest(value), 1), key)
        }
    }

    func testTheGuidedFilterStepMatchesTheReference() throws {
        try requireMLXRuntime()
        try compare(try released(), try record("IK_PARITY_RVM_LOSS"), "refined")
    }

    func testTheSegmentationStepMatchesTheReference() throws {
        try requireMLXRuntime()
        try compare(try released(), try record("IK_PARITY_RVM_LOSS"), "segmentation")
    }

    // The last stage of this encoder is 4 by 5 on the refined pass, where one unit on the other side of zero lowers every
    // gradient below it by up to 5 %.
    func testTheResNetStepsMatchTheReference() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_RVM_RESNET50_LOSS")
        for (name, _, _) in Self.passes {
            let sides = NFKRectifierSides()
            try compareInFloat64(name, record: record, net: try released("IK_VAL_RVM_RESNET50", .resNet50), sides: sides)
            try compare(try released("IK_VAL_RVM_RESNET50", .resNet50), record, name, sides: sides)
        }
    }

    // The recipe's own optimizer over a matting, a segmentation, and a second matting update.
    func testThreeUpdatesMoveTheWeightsAsTheReferenceMovesThem() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_RVM_LOSS"), net = try released()
        func clips(_ name: String) throws -> [NFKMLXRVMTrainingClip] {
            let pictures = try XCTUnwrap(record[name + ".pictures"]), truth = try XCTUnwrap(record[name + ".truth"])
            let colors = try XCTUnwrap(record[name + ".foreground"])
            return (0 ..< pictures.dim(0)).map { index in
                var clip = NFKMLXRVMTrainingClip(frames: pictures[index], mask: truth[index])
                clip.foreground = name == "matting" ? colors[index] : nil
                return clip
            }
        }
        let expected = part(record, "trained::", net)
        XCTAssertEqual(expected.count, 6)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        let matting = try clips("matting"), segmentation = try clips("segmentation")
        try NFKMLXRVM.fineTune(net, clips: { $0 == 1 ? segmentation : matting }, steps: 3)
        for (key, value) in net.parameters().flattened() {
            guard let wanted = expected[key] else { continue }
            let change = value - (try XCTUnwrap(before[key], key))
            guard !key.hasPrefix("refiner.") else {
                XCTAssertEqual(largest(change), 0, "no pass reached the filter")
                XCTAssertEqual(largest(wanted), 0, key)
                continue
            }
            let agreement = cosine(change, wanted)
            print("rvm update \(key) cosine \(agreement)")
            XCTAssertGreaterThan(agreement, 0.999, key)
            XCTAssertEqual(largest(change), largest(wanted), accuracy: 0.02 * largest(wanted), key)
        }
    }

    func testTheStagesAreTheReferences() throws {
        try requireMLXRuntime()
        let record = try record("IK_PARITY_RVM_LOSS")
        for (index, stage) in [NFKMLXRVMStage.shortClips, .longClips, .fullSize, .refinement].enumerated() {
            let rates = stage.learningRates
            XCTAssertEqual([rates.backbone, rates.context, rates.decoder, rates.refiner],
                           try XCTUnwrap(record["stage.\(index + 1)"]).asArray(Float.self))
        }
    }

    func testAPerfectMatteScoresNothingAndOneFrameHasNoChange() throws {
        try requireMLXRuntime()
        let colors = MLXRandom.uniform(low: 0, high: 1, [1, 2, 66, 70, 3]), matte = MLXRandom.uniform(low: 0, high: 1, [1, 2, 66, 70, 1])
        XCTAssertEqual(NFKMLXRVMObjective.matting(foreground: colors, matte: matte, trueForeground: colors, trueMatte: matte)
            .item(Float.self), 0)
        // A constant difference lies in the mean alone: the pyramid keeps only detail, and nothing changes in time.
        let terms = NFKMLXRVMObjective.terms(foreground: colors, matte: matte + 0.25, trueForeground: colors, trueMatte: matte)
        for (name, value) in terms {
            XCTAssertEqual(value.item(Float.self), name == "pha_l1" ? 0.25 : 0, accuracy: 1e-5, name)
        }
        let first = (colors[0..., 0 ..< 1], matte[0..., 0 ..< 1])
        XCTAssertEqual(NFKMLXRVMObjective.matting(foreground: 1 - first.0, matte: first.1, trueForeground: first.0,
                                                  trueMatte: first.1 * 0).item(Float.self).isFinite, true)
    }

    // MARK: - The network

    // A training clip computes what a live stream computes frame by frame.
    func testAClipMattesAsItsFramesDo() throws {
        try requireMLXRuntime()
        let net = NFKMLXRVMNet(.tiny)
        let clips = MLXRandom.uniform(low: 0, high: 1, [2, 3, 64, 80, 3])
        for (pass, ratio) in [(.matting, 1), (.refined, 0.5)] as [(NFKRVMTrainingPass, Float)] {
            let whole = net.trainingOutput(clips, pass: pass, downsampleRatio: ratio)
            XCTAssertEqual(whole.foreground?.shape, [2, 3, 64, 80, 3])
            for clip in 0 ..< 2 {
                var state = NFKMLXRVMNet.initialState
                for frame in 0 ..< 3 {
                    let alone = net.forward(clips[clip, frame ..< frame + 1], state: state, downsampleRatio: ratio)
                    state = alone.state
                    XCTAssertLessThan(largest(whole.matte[clip, frame] - alone.alpha[0]), 1e-4)
                    XCTAssertLessThan(largest(try XCTUnwrap(whole.foreground)[clip, frame] - alone.foreground[0]), 1e-4)
                }
            }
        }
    }

    // MARK: - Reading footage

    func testAClipCompositesItsFrames() throws {
        try requireMLXRuntime()
        let footage = try subject(frames: 3, width: 96, height: 64)
        let clip = try NFKMLXRVM.trainingClip(footage, length: 4, width: 96, height: 64)
        XCTAssertEqual(clip.frames.shape, [4, 64, 96, 3])
        XCTAssertEqual(clip.matte.shape, [4, 64, 96, 1])
        let second = try NFKMLXTrainingData.tensor(try disc(1, width: 96, height: 64))
        XCTAssertLessThan(largest(clip.matte[1] - second[0..., 0..., 0 ..< 1]), 1e-6)
        XCTAssertEqual(largest(clip.matte[3] - clip.matte[0]), 0, "a short clip repeats")
        let scene = try NFKMLXTrainingData.tensor(try XCTUnwrap(footage.backgrounds)[0])
        let colors = try XCTUnwrap(clip.foreground)
        XCTAssertLessThan(largest(clip.frames - (colors * clip.matte + scene * (1 - clip.matte))), 1e-6)
        // A size of another shape covers the picture and cuts the middle.
        let tall = try NFKMLXRVM.trainingClip(footage, length: 1, width: 64, height: 128)
        XCTAssertEqual(tall.frames.shape, [1, 128, 64, 3])
        XCTAssertGreaterThan(largest(tall.matte), 0.9)
    }

    // Whatever a clip draws, its matte still covers the subject's colors in the frames.
    func testASeededClipKeepsItsMatteTrue() throws {
        try requireMLXRuntime()
        let black = try picture(96, 64) { _, _ in [0, 0, 0] }, white = try picture(96, 64) { _, _ in [255, 255, 255] }
        let mattes = try (0 ..< 6).map { try disc($0, width: 96, height: 64) }
        let footage = try NFKMLXRVMFootage(foregrounds: mattes, mattes: mattes, backgrounds: [black])
        let still = try NFKMLXRVMFootage(foregrounds: [white], mattes: [mattes[0]], backgrounds: [black])
        let masks = try NFKMLXRVMFootage(frames: mattes, masks: mattes)
        var starts = Set<Float>(), drifting = 0
        for seed in 0 ..< 12 as Range<UInt64> {
            let clip = try NFKMLXRVM.clip(footage, length: 5, width: 64, height: 64, seed: seed, recolors: false)
            // The subject's colors are its matte, so the two moved alike.
            let colors = try XCTUnwrap(clip.foreground)
            XCTAssertLessThan(largest(colors.mean(axis: 3, keepDims: true) - clip.matte), 1e-5, "seed \(seed)")
            XCTAssertGreaterThan(largest(clip.matte), 0.5, "seed \(seed)")
            let drift = try NFKMLXRVM.clip(still, length: 5, width: 64, height: 64, seed: seed, recolors: false)
            drifting += largest(drift.matte[4] - drift.matte[0]) > 0 ? 1 : 0
            let whole = try NFKMLXRVM.trainingClip(footage, length: 5, width: 64, height: 64, seed: seed)
            for part in [whole.frames, whole.matte] {
                XCTAssertTrue(part.min().item(Float.self) >= 0 && part.max().item(Float.self) <= 1, "seed \(seed)")
            }
            starts.insert((clip.matte[0] * MLXArray(0 ..< 64).reshaped([1, 64, 1])).mean().item(Float.self))
            let masked = try NFKMLXRVM.clip(masks, length: 5, width: 64, height: 64, seed: seed, recolors: false)
            XCTAssertNil(masked.foreground)
            let expected = (masked.frames[0..., 0..., 0..., 0 ..< 1] .> 0.5).asType(.float32)
            XCTAssertEqual(largest(expected - masked.matte), 0, "a hard mask, in step with its frames")
        }
        XCTAssertGreaterThan(starts.count, 4)
        XCTAssertGreaterThan(drifting, 8, "a still subject nearly always moves")
    }

    func testAnEasingRunsFromNothingToAll() {
        for curve in NFKClipEasing.allCases {
            for shape in NFKClipEasing.Shape.allCases {
                XCTAssertEqual(curve(0, shape), 0, accuracy: 1e-3, "\(curve) \(shape)")
                XCTAssertEqual(curve(1, shape), 1, accuracy: 1e-3, "\(curve) \(shape)")
            }
            XCTAssertEqual(curve(0.5, .both), 0.5, accuracy: 1e-3, "\(curve)")
            XCTAssertEqual(curve(0.3, .into), 1 - curve(0.7, .out), accuracy: 1e-9, "\(curve)")
        }
        XCTAssertEqual(NFKClipEasing.bounce(0.5, .out), 0.71875, accuracy: 1e-9)
        XCTAssertEqual(NFKClipEasing.bounce(0.95, .out), 54.0 / 5 * 0.9025 - 513.0 / 25 * 0.95 + 268.0 / 25, accuracy: 1e-9)
    }

    func testTheFloatChangesMatchTorchvision() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_TENSOR_CHANGES"] else {
            throw XCTSkip("set IK_PARITY_TENSOR_CHANGES to `run_reference.py tensor_changes`'s record")
        }
        let record = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        func array(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], key) }
        func doubles(_ key: String) throws -> [Double] {
            try XCTUnwrap(record[key].flatMap { $0.dtype == .int64 ? $0 : nil }, "\(key) as bit patterns").asArray(Int64.self)
                .map { Double(bitPattern: UInt64(bitPattern: $0)) }
        }
        let clip = try array("clip"), factors = try doubles("factors"), turns = try doubles("turns")
        let changes: [(String, MLXArray)] = [
            ("gray", NFKTensorPicture.gray(clip)), ("brightness", NFKTensorPicture.brightness(clip, factors)),
            ("contrast", NFKTensorPicture.contrast(clip, factors)), ("saturation", NFKTensorPicture.saturation(clip, factors)),
            ("hue", NFKTensorPicture.hue(clip, turns)), ("sharpness", NFKTensorPicture.sharpness(clip, 6.5)),
            ("blurred", NFKTensorPicture.blurred(clip, size: 9, deviation: 4.3)),
        ]
        for (name, result) in changes {
            let error = largest(result - (try array(name)))
            print("tensor changes: \(name) \(error)")
            XCTAssertLessThan(error, 5e-6, name)
        }
    }

    func testFootageThatDoesNotFitIsRefused() throws {
        let small = try picture(64, 64) { _, _ in [9, 9, 9] }, wide = try picture(80, 64) { _, _ in [9, 9, 9] }
        XCTAssertThrowsError(try NFKMLXRVMFootage(foregrounds: [small, small], mattes: [small], backgrounds: [small]))
        XCTAssertThrowsError(try NFKMLXRVMFootage(foregrounds: [small], mattes: [wide], backgrounds: [small]))
        XCTAssertThrowsError(try NFKMLXRVMFootage(foregrounds: [small], mattes: [small], backgrounds: []))
        XCTAssertThrowsError(try NFKMLXRVMFootage(frames: [], masks: []))
        XCTAssertNoThrow(try NFKMLXRVMFootage(foregrounds: [small], mattes: [small], backgrounds: [wide]))
    }

    // MARK: - The recipe

    func testARunOverTheDecoderLeavesTheBackboneAlone() throws {
        try requireMLXRuntime()
        let net = NFKMLXRVMNet(.tiny)
        let clip = try NFKMLXRVM.trainingClip(try subject(frames: 3, width: 64, height: 64), length: 3, width: 64, height: 64)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 * 1) })
        eval(Array(before.values))
        try NFKMLXRVM.fineTune(net, clips: { _ in [clip] }, trainable: .decoder, steps: 2)
        for (name, value) in net.parameters().flattened() {
            let moved = !arrayEqual(value, try XCTUnwrap(before[name])).item(Bool.self)
            if ["backbone.", "refiner.", "project_seg."].contains(where: name.hasPrefix) {
                XCTAssertFalse(moved, name)
            } else if name.hasSuffix("running_mean") || name.hasPrefix("project_mat.") {
                XCTAssertTrue(moved, name)
            }
        }
        XCTAssertFalse(net.training)
    }

    func testARunLowersTheLossAndReloadsThroughTheBackend() throws {
        try requireMLXRuntime()
        let net = try NFKMLXRVM.network(weightsURL: nil), footage = try subject(frames: 4, width: 64, height: 64)
        let clip = try NFKMLXRVM.trainingClip(footage, length: 4, width: 64, height: 64)
        let people = NFKMLXRVMTrainingClip(frames: clip.frames, mask: (clip.matte .> 0.5).asType(.float32))
        // The three passes in turn.
        let losses = try NFKMLXRVM.fineTune(net, clips: { $0 % 3 == 2 ? [people] : [clip] },
                                            downsampleRatio: { $0 % 3 == 1 ? 0.5 : 1 }, stage: .shortClips, steps: 45)
        XCTAssertEqual(losses.count, 45)
        func assertFalls(_ own: [Float], _ name: String) {
            XCTAssertLessThan(own.suffix(3).reduce(0, +), 0.8 * own.prefix(3).reduce(0, +), "\(name): \(own)")
        }
        for (pass, name) in ["matting", "refined"].enumerated() {
            assertFalls(stride(from: pass, to: 45, by: 3).map { losses[$0] }, name)
        }
        // From random weights the matting updates hold the segmentation head back, in the reference too. Alone, it learns.
        let segmenter = try NFKMLXRVM.network(weightsURL: nil)
        assertFalls(try NFKMLXRVM.fineTune(segmenter, clips: { _ in [people] }, stage: .shortClips, steps: 15), "segmentation")
        let file = try scratchFile()
        try NFKMLXWeights.save(net, to: file)
        let frame = clip.frames[0]
        XCTAssertEqual(largest(try NFKMLXRVM.network(weightsURL: file).matte(frame) - net.matte(frame)), 0)
        let request = NFKInferenceRequest(inputs: [NFKInputImage: footage.pictures[0]])
        XCTAssertNotNil(try NFKMLXRVM.backend(weightsURL: file).runInference(for: request).output(forKey: NFKOutputMask))
    }

    /// On the CPU, whose steps repeat exactly. The matting head has trained by the stop and no later clip reaches it, so it
    /// moves on by its momentum alone, in both precisions.
    func testAResumedRunKeepsTheHeadsItsPassesReached() throws {
        try requireMLXRuntime()
        let clip = try NFKMLXRVM.trainingClip(try subject(frames: 2, width: 64, height: 64), length: 2, width: 64, height: 64)
        let people = NFKMLXRVMTrainingClip(frames: clip.frames, mask: (clip.matte .> 0.5).asType(.float32))
        try Device.withDefaultDevice(.cpu) {
            for precision in [NFKMLXTrainingPrecision.float32, .bfloat16] {
                try assertAResumedRunContinuesTheDraws("rvm \(precision)", uncarried: .strays, network: {
                    seededNetwork { NFKMLXRVMNet(.tiny) }
                }) { net, checkpoint, observer in
                    try NFKMLXRVM.fineTune(net, clips: { $0 < 2 ? [clip] : [people] }, stage: .shortClips, steps: 4,
                                           precision: precision, checkpoint: checkpoint, observer: observer)
                }
            }
        }
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = NFKMLXRVMNet(.tiny)
        let clip = try NFKMLXRVM.trainingClip(try subject(frames: 2, width: 64, height: 64), length: 2, width: 64, height: 64)
        XCTAssertThrowsError(try NFKMLXRVM.fineTune(net, clips: { _ in [] }, steps: 1))
        XCTAssertThrowsError(try NFKMLXRVM.fineTune(net, clips: { _ in [clip] }, downsampleRatio: { _ in 0.3 }, steps: 1))
        let masked = NFKMLXRVMTrainingClip(frames: clip.frames, mask: clip.matte)
        var steps = 0
        XCTAssertThrowsError(try NFKMLXRVM.fineTune(net, clips: { $0 < 1 ? [clip] : [clip, masked] }, steps: 4,
                                                    observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("or none does"), "\(error)")
        }
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
    }

    // MARK: - The release

    // The released network learns a subject that is no person, from Objective-C's entry, and mattes it as inference runs.
    // The encoder is held: its running statistics move by 1% an update, too little for a run this short to show at inference.
    func testTheReleaseTrainsAndReloads() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_RVM"] else { throw XCTSkip("set IK_VAL_RVM") }
        let footage = try subject(frames: 6, width: 256, height: 192), file = try scratchFile()
        let options = NFKMLXRVMFineTuneOptions()
        options.steps = 48
        options.length = 5
        options.width = 256
        options.height = 192
        options.downsampleRatio = 0.5
        options.stage = .shortClips
        options.trainable = .decoder
        NFKMLXGPU.resetPeakMemory()
        let losses = try NFKMLXRVM.fineTune(variant: .mobileNetV3, weightsURL: URL(fileURLWithPath: path), footage: [footage],
                                            options: options, outputURL: file)
        XCTAssertEqual(losses.count, 48)
        let clip = try NFKMLXRVM.trainingClip(footage, length: 4, width: 256, height: 192)
        func error(_ weights: URL, _ name: String) throws -> Float {
            let net = try NFKMLXRVM.network(weightsURL: weights)
            XCTAssertFalse(net.training)
            var state = NFKMLXRVMNet.initialState, mattes = [MLXArray]()
            for index in 0 ..< 4 {
                let output = net.forward(clip.frames[index ..< index + 1], state: state, downsampleRatio: 0.5)
                state = output.state
                mattes.append(output.alpha)
            }
            let matte = concatenated(mattes, axis: 0), error = abs(matte - clip.matte).mean().item(Float.self)
            print("rvm release \(name): matte \(matte.min().item(Float.self)) to \(matte.max().item(Float.self)), mean "
                  + "\(matte.mean().item(Float.self)) against \(clip.matte.mean().item(Float.self)), error \(error)")
            return error
        }
        let before = try error(URL(fileURLWithPath: path), "before"), after = try error(file, "after")
        print("rvm release: losses \(losses), peak \(NFKMLXGPU.peakMemory >> 20) MiB")
        XCTAssertLessThan(after, 0.1 * before)
    }
}
