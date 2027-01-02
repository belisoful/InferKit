//
//  NFKMLXRFDetrTrainingTests.swift
//  InferKitMLXTests
//
//  RF-DETR's fine-tune against the `rfdetr` package's own training step (`run_reference.py rf_detr_loss`,
//  IK_PARITY_RF_DETR_LOSS): every loss term over the package's predictions and mask points, the training pass
//  and every parameter's gradient on its weights, and the optimizer groups, for the detector and the
//  segmentation network. Then the training pass against inference, the data adapter, and the train, save, and
//  reload round trip through the factories, at a tiny size and at the released nano.
//

import XCTest
import CoreGraphics
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXRFDetrTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_223)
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

    private func scratchDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("rf-detr-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    private func gap(_ a: MLXArray, _ b: MLXArray) -> Float {
        a.size == 0 && b.size == 0 ? 0 : abs(a - b).max().item(Float.self)
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let (x, y) = (a.reshaped([-1]).asArray(Float.self), b.reshaped([-1]).asArray(Float.self))
        var dot = 0.0, xx = 0.0, yy = 0.0
        for (p, q) in zip(x, y) {
            dot += Double(p) * Double(q)
            xx += Double(p) * Double(p)
            yy += Double(q) * Double(q)
        }
        return xx == 0 && yy == 0 ? 1 : dot / (xx * yy).squareRoot()
    }

    /// The oracle's geometry.
    private static let recorded: NFKMLXRFDetrConfiguration = {
        var configuration = NFKMLXRFDetrConfiguration.tiny
        configuration.backboneImageSize = 84
        configuration.inputResolution = 84
        configuration.c2fNumBlocks = 3
        configuration.decoderNPoints = 2
        configuration.numQueries = 4
        configuration.groupDetr = 3
        configuration.numLabels = 5
        configuration.segmentationIntermediateSize = 128
        return configuration
    }()

    /// One half of the record, its keys without the prefix.
    private func record(_ prefix: String) throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_RF_DETR_LOSS"] else {
            throw XCTSkip("set IK_PARITY_RF_DETR_LOSS (run_reference.py rf_detr_loss)")
        }
        return arrays(prefix, of: try MLX.loadArrays(url: URL(fileURLWithPath: path)))
    }

    private func arrays(_ prefix: String, of record: [String: MLXArray]) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.filter { $0.key.hasPrefix(prefix) }
            .map { (String($0.key.dropFirst(prefix.count)), $0.value) })
    }

    /// Arrays in the release's naming and layout, under the port's.
    private func ported(_ arrays: [String: MLXArray]) throws -> [String: MLXArray] {
        let file = try scratchDirectory().appendingPathComponent("arrays.safetensors")
        try MLX.save(arrays: arrays, url: file)
        return Dictionary(uniqueKeysWithValues: try NFKMLXRFDetr.releaseWeights(from: file))
    }

    private func targets(_ record: [String: MLXArray]) throws -> [NFKMLXRFDetrTarget] {
        try (0 ..< 3).map { image in
            let labels = try XCTUnwrap(record["labels.\(image)"])
            return NFKMLXRFDetrTarget(classes: labels.size == 0 ? [] : labels.asArray(Int32.self).map(Int.init),
                                      boxes: try XCTUnwrap(record["boxes.\(image)"]), masks: record["masks.\(image)"])
        }
    }

    /// The reference's own predictions of one set.
    private func predictions(_ name: String, _ record: [String: MLXArray]) throws -> NFKMLXRFDetrPredictions {
        let masks = try record["\(name).spatial"].map {
            NFKMLXRFDetrMaskFactors(spatial: $0, queries: try XCTUnwrap(record["\(name).queries"]),
                                    bias: try XCTUnwrap(record["w::segmentation_head.bias"]))
        }
        return NFKMLXRFDetrPredictions(logits: try XCTUnwrap(record["\(name).logits"]),
                                       boxes: try XCTUnwrap(record["\(name).boxes"]), masks: masks)
    }

    /// Replays the record's uniform draws in order.
    private func draws(_ record: [String: MLXArray]) -> ([Int]) -> MLXArray {
        let recorded = arrays("draw.", of: record).sorted { $0.key < $1.key }.map(\.value)
        var next = 0
        return { shape in
            defer { next += 1 }
            guard next < recorded.count, recorded[next].shape == shape else {
                XCTFail("draw \(next) asks for \(shape)")
                return MLXArray.zeros(shape)
            }
            return recorded[next]
        }
    }

    private func network(segments: Bool, weights: [String: MLXArray]? = nil) throws -> any NFKRFDetrTrainable {
        let net: any NFKRFDetrTrainable = segments
            ? NFKMLXRFDetrSegmentationNet(Self.recorded) : NFKMLXRFDetrNet(Self.recorded)
        if let weights {
            try NFKMLXWeights.apply(try ported(weights).map { ($0.key, $0.value) }, to: net)
        }
        return net
    }

    // MARK: - Parity

    func testTheObjectiveMatchesTheReference() throws {
        try requireMLXRuntime()
        for prefix in ["det.", "seg."] {
            let record = try record(prefix)
            let outputs = NFKMLXRFDetrTrainingOutputs(final: try predictions("final", record),
                                                      auxiliary: [try predictions("aux0", record)],
                                                      proposals: try predictions("enc", record), groups: 3)
            let objective = NFKMLXRFDetrObjective()
            let terms = objective.losses(outputs, targets: try targets(record), draw: draws(record))
            let expected = arrays("term.", of: record)
            XCTAssertEqual(Set(terms.keys), Set(expected.keys))
            var widest: Float = 0
            for (key, value) in terms {
                let (ours, reference) = (value.item(Float.self), try XCTUnwrap(expected[key]).item(Float.self))
                XCTAssertEqual(ours, reference, accuracy: 1e-5 * max(abs(reference), 1), prefix + key)
                widest = max(widest, abs(ours - reference))
            }
            let total = objective.weighted(terms).item(Float.self)
            let reference = try XCTUnwrap(record["total"]).item(Float.self)
            XCTAssertEqual(total, reference, accuracy: 1e-5 * reference)
            print("VALIDATION PARITY rf_detr_loss \(prefix) objective: total \(total) vs \(reference), "
                  + "\(terms.count) terms, max |Δ| \(widest)")
        }
    }

    func testTheTrainingPassAndItsGradientsMatchTheReference() throws {
        try requireMLXRuntime()
        for (prefix, segments) in [("det.", false), ("seg.", true)] {
            let record = try record(prefix)
            let net = try network(segments: segments, weights: arrays("w::", of: record))
            let pixels = try XCTUnwrap(record["pixels"]), selected = try XCTUnwrap(record["selections"])
            let outputs = net.trainingOutputs(pixels, selected: selected)
            var lowest = 1.0
            for (name, ours) in [("final", outputs.final), ("aux0", outputs.auxiliary[0]), ("enc", outputs.proposals)] {
                let reference = try predictions(name, record)
                var seams = [("logits", ours.logits, reference.logits), ("boxes", ours.boxes, reference.boxes)]
                if segments {
                    let (masks, expected) = (try XCTUnwrap(ours.masks), try XCTUnwrap(reference.masks))
                    seams += [("spatial", masks.spatial, expected.spatial), ("queries", masks.queries, expected.queries)]
                }
                for (seam, value, expected) in seams {
                    let match = cosine(value, expected)
                    lowest = min(lowest, match)
                    XCTAssertGreaterThan(match, 0.99999, "\(prefix)\(name).\(seam)")
                    XCTAssertLessThan(gap(value, expected), 1e-3 * max(abs(expected).max().item(Float.self), 1),
                                      "\(prefix)\(name).\(seam)")
                }
            }
            let own = net.model.trainingSelection(pixels)
            XCTAssertLessThan(gap(own.boxes, outputs.proposals.boxes), 1e-6, "the port ranks the proposals the same way")

            let truth = try targets(record), objective = NFKMLXRFDetrObjective(), draw = draws(record)
            let score = { (parameters: ModuleParameters, arrays: [MLXArray]) -> [MLXArray] in
                net.update(parameters: parameters)
                let outputs = net.trainingOutputs(arrays[0], selected: arrays[1])
                return [objective.weighted(objective.losses(outputs, targets: truth, draw: draw))]
            }
            let (value, nested) = valueAndGrad(score)(net.parameters(), [pixels, selected])
            let gradients = Dictionary(uniqueKeysWithValues: nested.flattened())
            let total = value[0].item(Float.self), wanted = try XCTUnwrap(record["total"]).item(Float.self)
            XCTAssertEqual(total, wanted, accuracy: 1e-4 * wanted)

            let expected = try ported(arrays("g::", of: record))
            let widest = expected.values.map { abs($0).max().item(Float.self) }.max() ?? 0
            var weakest = 1.0
            for (key, gradient) in gradients {
                guard let reference = expected[key] else {
                    XCTAssertEqual(abs(gradient).max().item(Float.self), 0, "the reference gives \(key) no gradient")
                    continue
                }
                // A softmax takes away what a key's bias adds to every score, so both sides hold rounding there.
                guard !key.hasSuffix(".key.bias"), !key.hasSuffix(".k_proj.bias") else {
                    let own = abs(gradient).max().item(Float.self), theirs = abs(reference).max().item(Float.self)
                    XCTAssertLessThan(theirs, 1e-5 * widest, prefix + key)
                    XCTAssertLessThanOrEqual(own, 2 * theirs, prefix + key)
                    print("rf_detr idle \(prefix)\(key) \(own) against \(theirs)")
                    continue
                }
                let match = cosine(gradient, reference)
                weakest = min(weakest, match)
                XCTAssertGreaterThan(match, 0.9999, prefix + key)
            }
            XCTAssertTrue(Set(expected.keys).isSubset(of: Set(gradients.keys)))
            print("VALIDATION PARITY rf_detr_loss \(prefix) training pass: loss \(total) vs \(wanted), predictions lowest "
                  + "cosine \(lowest), \(expected.count) gradients lowest cosine \(weakest)")
        }
    }

    func testTheParameterGroupsMatchTheReference() throws {
        try requireMLXRuntime()
        for prefix in ["det.", "seg."] {
            let record = try record(prefix)
            let rates = arrays("rate::", of: record), decays = arrays("decay::", of: record)
            XCTAssertGreaterThan(rates.count, 100)
            for (name, rate) in rates {
                let key = NFKMLXRFDetr.remapReferenceKey(name)
                    ?? name.replacingOccurrences(of: "transformer.", with: "model.")
                    .replacingOccurrences(of: "in_proj_", with: "q_proj.")
                let group = NFKRFDetrRecipe.group(for: key, configuration: Self.recorded)
                let expected = rate.item(Float.self)
                XCTAssertEqual(group.rateScale * NFKMLXRFDetr.referenceLearningRate, expected, accuracy: 1e-5 * expected, key)
                XCTAssertEqual(group.weightDecay, try XCTUnwrap(decays[name]).item(Float.self), accuracy: 1e-9, key)
            }
        }
    }

    // MARK: - The training pass

    func testTheFirstGroupsPredictionsAreInferences() throws {
        try requireMLXRuntime()
        let pixels = MLXRandom.uniform(0 ..< 1, [2, 84, 84, 3]), queries = Self.recorded.numQueries
        let net = NFKMLXRFDetrSegmentationNet(Self.recorded)
        let outputs = net.trainingOutputs(pixels)
        XCTAssertEqual(outputs.final.logits.shape, [2, 3 * queries, 5])
        for image in 0 ..< 2 {
            let alone = net(pixels[image ..< image + 1])
            XCTAssertLessThan(gap(outputs.final.logits[image, 0 ..< queries], alone.logits), 1e-4)
            XCTAssertLessThan(gap(outputs.final.boxes[image, 0 ..< queries], alone.boxes), 1e-4)
            let factors = try XCTUnwrap(outputs.final.masks)
            let flat = factors.spatial[image].reshaped([-1, factors.spatial.dim(3)])
            let masks = matmul(factors.queries[image, 0 ..< queries], flat.transposed()) + factors.bias
            XCTAssertLessThan(gap(masks.reshaped(alone.masks.shape), alone.masks), 1e-3)
        }
    }

    func testMoreObjectsThanQueriesLeaveSomeUnmatched() throws {
        try requireMLXRuntime()
        // Two groups of two queries against three objects.
        let cost = MLXArray([5, 1, 9, 2, 8, 7, 9, 9, 1, 1, 9, 9] as [Float], [4, 3])
        let matches = NFKMLXRFDetrObjective.assignments(cost, targets: 3, groups: 2)
        XCTAssertEqual(matches.map(\.query), [0, 1, 2, 3])
        XCTAssertEqual(matches.map(\.target), [1, 0, 2, 0])
    }

    func testABatchWithoutObjectsScoresTheClassesAlone() throws {
        try requireMLXRuntime()
        let net = NFKMLXRFDetrSegmentationNet(Self.recorded)
        let empty = NFKMLXRFDetrTarget(classes: [], boxes: MLXArray.zeros([0, 4]))
        let terms = NFKMLXRFDetrObjective().losses(net.trainingOutputs(MLXRandom.uniform(0 ..< 1, [1, 84, 84, 3])),
                                                   targets: [empty])
        for (key, value) in terms {
            let number = value.item(Float.self)
            XCTAssertTrue(number.isFinite, key)
            XCTAssertEqual(number > 0, key.hasPrefix("loss_ce"), key)
        }
    }

    // MARK: - The recipe

    func testTheClassHeadRepeatsItsRows() throws {
        try requireMLXRuntime()
        let bias = MLXArray([1, 2, 3] as [Float])
        XCTAssertEqual(NFKMLXRFDetr.resizedClassHead("class_embed.bias", bias, classCount: 5).asArray(Float.self), [1, 2, 3, 1, 2])
        XCTAssertEqual(NFKMLXRFDetr.resizedClassHead("model.enc_out_class_embed.4.bias", bias, classCount: 2)
            .asArray(Float.self), [1, 2])
        XCTAssertEqual(NFKMLXRFDetr.resizedClassHead("bbox_embed.layers.0.bias", bias, classCount: 2).dim(0), 3)
    }

    private func example(_ configuration: NFKMLXRFDetrConfiguration, masks: Bool) -> NFKMLXRFDetrBatch {
        let side = configuration.inputResolution
        var pixels = [Float](repeating: 0.1, count: side * side * 3), mask = [Float](repeating: 0, count: side * side)
        for y in side / 4 ..< side / 2 {
            for x in side / 4 ..< 3 * side / 4 {
                pixels[(y * side + x) * 3] = 0.9
                mask[y * side + x] = 1
            }
        }
        return NFKMLXRFDetrBatch(
            images: MLXArray(pixels, [1, side, side, 3]),
            targets: [NFKMLXRFDetrTarget(classes: [1], boxes: MLXArray([0.5, 0.375, 0.5, 0.25] as [Float], [1, 4]),
                                         masks: masks ? MLXArray(mask, [1, side, side]) : nil)])
    }

    func testARunLowersTheLossAndFreezesTheBackboneWhenAsked() throws {
        try requireMLXRuntime()
        let net = NFKMLXRFDetrNet(Self.recorded)
        net.initializeHeads()
        let batch = example(net.config, masks: false)
        let backbone = net.model.backbone.backbone.parameters().flattened().map { ($0.0, $0.1 * 1) }
        eval(backbone.map(\.1))
        let head = net.classEmbed.weight * 1
        eval(head)
        let losses = try NFKMLXRFDetr.fineTune(net, batches: { _ in batch }, trainable: .allButTheBackbone,
                                               learningRate: 2e-3, steps: 12, averagesWeights: false, seed: 1)
        XCTAssertEqual(losses.count, 12)
        XCTAssertLessThan(losses[11], losses[0])
        let after = Dictionary(uniqueKeysWithValues: net.model.backbone.backbone.parameters().flattened())
        for (key, value) in backbone {
            XCTAssertEqual(gap(value, try XCTUnwrap(after[key])), 0, key)
        }
        XCTAssertGreaterThan(gap(head, net.classEmbed.weight), 0)
    }

    /// On the CPU, whose steps repeat exactly.
    func testAResumedRunContinuesItsAverage() throws {
        try requireMLXRuntime()
        let batch = example(Self.recorded, masks: true)
        try Device.withDefaultDevice(.cpu) {
            try assertAResumedRunContinuesTheDraws("rf-detr", uncarried: .refuses,
                                                   network: { seededNetwork { NFKMLXRFDetrSegmentationNet(Self.recorded) } }) {
                try NFKMLXRFDetrSegmentation.fineTune($0, batches: { _ in batch }, learningRate: 2e-3, steps: 4, seed: 1,
                                                      checkpoint: $1, observer: $2)
            }
        }
    }

    func testASegmentationRunLowersTheLossWithTheAverageLeftInTheNetwork() throws {
        try requireMLXRuntime()
        let net = NFKMLXRFDetrSegmentationNet(Self.recorded)
        net.initializeHeads()
        let batch = example(net.config, masks: true)
        var weights = [net.classEmbed.weight * 1]
        eval(weights)
        let losses = try NFKMLXRFDetrSegmentation.fineTune(net, batches: { _ in batch }, learningRate: 2e-3, steps: 12, seed: 1,
                                                           observer: { _ in
            weights.append(net.classEmbed.weight * 1)
            eval(weights)
            return true
        })
        XCTAssertLessThan(losses[11], losses[0])
        XCTAssertEqual(weights.count, 13)
        // The package's `ModelEma`: 0.993 · (1 − e^(−updates / 100)), so the first updates count almost whole.
        var average = weights[0]
        for update in 1 ... 12 {
            let decay = Float(0.993 * (1 - exp(-Double(update) / 100)))
            average = average * decay + weights[update] * (1 - decay)
        }
        let apart = gap(weights[12], net.classEmbed.weight), missed = gap(average, net.classEmbed.weight)
        print("rf-detr average: \(apart) from the last weights, \(missed) from the average of the twelve")
        XCTAssertLessThan(missed, 1e-6)
        XCTAssertGreaterThan(apart, 1e-4, "the network holds the average, which is not its last weights")
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = NFKMLXRFDetrNet(Self.recorded), good = example(net.config, masks: false)
        var outside = good
        outside.targets[0].classes = [5]
        XCTAssertThrowsError(try NFKMLXRFDetr.fineTune(net, batches: { _ in outside }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXRFDetr.fineTune(net, batches: { $0 == 0 ? good : outside }, steps: 3,
                                                       observer: { _ in steps += 1; return true }))
        XCTAssertEqual(steps, 1, "a bad batch trains nothing")
        let segmentation = NFKMLXRFDetrSegmentationNet(Self.recorded)
        XCTAssertThrowsError(try NFKMLXRFDetrSegmentation.fineTune(segmentation, batches: { _ in good }, steps: 1),
                             "a segmentation network needs masks")
    }

    // MARK: - Data

    func testABatchReadsImagesDetectionsAndMasks() throws {
        try requireMLXRuntime()
        let image = NFKMLXBackendTestSupport.solidImage(width: 40, height: 20)
        let white = try NFKMLXImageBridge.grayImage([UInt8](repeating: 255, count: 800), width: 40, height: 20)
        let black = try NFKMLXImageBridge.grayImage([UInt8](repeating: 0, count: 800), width: 40, height: 20)
        func detection(_ cls: Int, _ box: CGRect) -> NFKDetection {
            NFKDetection(label: nil, classIndex: cls, confidence: 1, boundingBox: box)
        }
        let batch = try NFKMLXRFDetrBatch(
            images: [image, image],
            detections: [[detection(3, CGRect(x: 0.75, y: 0.25, width: 0.5, height: 0.5)),
                          detection(0, CGRect(x: 1.2, y: 0, width: 0.1, height: 0.1)),
                          detection(1, CGRect(x: 0.1, y: 0.2, width: 0.2, height: 0.4))], []],
            masks: [[white, white, black], []], resolution: 28)
        XCTAssertEqual(batch.images.shape, [2, 28, 28, 3])
        XCTAssertEqual(batch.targets.map(\.classes), [[3, 1], []], "a box outside the image is dropped")
        let boxes = batch.targets[0].boxes.asArray(Float.self)
        for (box, expected) in zip(boxes, [Float(0.875), 0.5, 0.25, 0.5, 0.2, 0.4, 0.2, 0.4]) {
            XCTAssertEqual(box, expected, accuracy: 1e-6)
        }
        let masks = try XCTUnwrap(batch.targets[0].masks)
        XCTAssertEqual(masks.shape, [2, 28, 28])
        XCTAssertEqual(masks.mean(axes: [1, 2]).asArray(Float.self), [1, 0], "its mask with it")
        XCTAssertEqual(batch.targets[1].boxes.shape, [0, 4])
        XCTAssertThrowsError(try NFKMLXRFDetrBatch(images: [image], detections: [], resolution: 28))
    }

    // A box and its mask stay together, and the picture's red square with them.
    func testASeededImageKeepsItsObjectsTrue() throws {
        try requireMLXRuntime()
        let (width, height) = (300, 200), object = CGRect(x: 0.2, y: 0.3, width: 0.3, height: 0.4)
        var bytes = (0 ..< width * height * 4).map { UInt8($0 % 4 == 3 ? 255 : 0) }, marks = [UInt8](repeating: 0, count: width * height)
        for y in 60 ..< 140 {
            for x in 60 ..< 150 {
                bytes[(y * width + x) * 4] = 255
                marks[y * width + x] = 255
            }
        }
        let image = try NFKMLXImageBridge.cgImage(rgba: bytes, width: width, height: height, options: NFKMLXImageOptions())
        let mask = try NFKMLXImageBridge.grayImage(marks, width: width, height: height)
        let detection = NFKDetection(label: nil, classIndex: 1, confidence: 1, boundingBox: object)
        var places = Set<[Float]>(), mirrored = 0
        for seed in 0 ..< 24 as Range<UInt64> {
            let batch = try NFKMLXRFDetrBatch(images: [image], detections: [[detection]], masks: [[mask]], resolution: 112, seed: seed)
            XCTAssertEqual(batch.images.shape, [1, 112, 112, 3])
            guard !batch.targets[0].classes.isEmpty else {
                XCTAssertLessThan(batch.images.mean().item(Float.self), 0.02, "seed \(seed): the object is out of the picture")
                continue
            }
            let red = batch.images[0, 0..., 0..., 0], shown = try XCTUnwrap(batch.targets[0].masks)[0]
            XCTAssertLessThan(abs(red - shown).mean().item(Float.self), 0.03, "seed \(seed)")
            let box = batch.targets[0].boxes.asArray(Float.self)
            func share(_ axis: Int) -> Float { shown.max(axis: axis).mean().item(Float.self) }
            XCTAssertEqual(box[2], share(0), accuracy: 0.03, "seed \(seed)")
            XCTAssertEqual(box[3], share(1), accuracy: 0.03, "seed \(seed)")
            let across = (shown.sum(axis: 0) * (MLXArray(0 ..< 112).asType(.float32) + 0.5)).sum() / shown.sum() / 112
            XCTAssertEqual(box[0], across.item(Float.self), accuracy: 0.03, "seed \(seed)")
            places.insert(box)
            mirrored += abs(box[0] - 0.65) < 1e-4 ? 1 : 0
        }
        XCTAssertGreaterThan(places.count, 5)
        XCTAssertGreaterThan(mirrored, 0, "a whole image is mirrored in some")
    }

    func testAnObjectIsCutWithItsImage() throws {
        try requireMLXRuntime()
        var view = NFKRFDetrView()
        view.region = CGRect(x: 0.5, y: 0, width: 0.5, height: 1)
        let half = try XCTUnwrap(view.box(CGRect(x: 0.25, y: 0.25, width: 0.5, height: 0.5)))
        XCTAssertEqual(half.minX, 0, accuracy: 1e-9)
        XCTAssertEqual(half.width, 0.5, accuracy: 1e-9)
        XCTAssertNil(view.box(CGRect(x: 0.1, y: 0.1, width: 0.2, height: 0.2)))
        view.mirrored = true
        XCTAssertEqual(try XCTUnwrap(view.box(CGRect(x: 0.25, y: 0.25, width: 0.5, height: 0.5))).minX, 0.5, accuracy: 1e-9)
        // A mask on the left leaves nothing on the right, and an empty one says nothing.
        let left = concatenated([MLXArray.ones([1, 8, 4, 3]), MLXArray.zeros([1, 8, 4, 3])], axis: 2)
        XCTAssertNil(view.box(CGRect(x: 0, y: 0, width: 1, height: 1), mask: left))
        XCTAssertNotNil(view.box(CGRect(x: 0, y: 0, width: 1, height: 1), mask: left * 0))
    }

    func testTheTrainingSidesAreThePackages() {
        XCTAssertEqual(NFKMLXRFDetr.specs(for: .base).configuration.trainingResolutions, Array(stride(from: 280, through: 840, by: 56)))
        XCTAssertEqual(NFKMLXRFDetr.specs(for: .nano).configuration.trainingResolutions, Array(stride(from: 224, through: 544, by: 32)))
    }

    // A side with fewer tokens than queries leaves the last queries their learned boxes.
    func testANetworkTrainsAtOtherSides() throws {
        try requireMLXRuntime()
        var configuration = Self.recorded
        let step = configuration.patchSize * configuration.numWindows, tokens = 2 * configuration.numWindows
        configuration.numQueries = tokens * tokens + 3
        let net = NFKMLXRFDetrNet(configuration)
        net.initializeHeads()
        for side in [2 * step, configuration.inputResolution + step] {
            let batch = example(configuration, masks: false).scaled(to: side)
            XCTAssertEqual(batch.images.shape, [1, side, side, 3])
            let outputs = net.trainingOutputs(batch.images)
            XCTAssertEqual(outputs.final.boxes.dim(1), configuration.numQueries * configuration.groupDetr)
            let losses = try NFKMLXRFDetr.fineTune(net, batches: { _ in batch }, steps: 1, averagesWeights: false)
            XCTAssertTrue(losses[0].isFinite, "side \(side)")
        }
        XCTAssertThrowsError(try NFKMLXRFDetr.fineTune(
            net, batches: { _ in self.example(configuration, masks: false).scaled(to: 2 * step + 1) }, steps: 1))
    }

    // MARK: - Round trips

    func testASavedNetworkReloadsThroughTheFactoriesAtItsOwnClassCount() throws {
        try requireMLXRuntime()
        let labels = ["ship", "buoy", "gull"], directory = try scratchDirectory(), masked = try scratchDirectory()
        let net = try NFKMLXRFDetr.network(variant: .nano, classCount: 3, weightsURL: nil)
        XCTAssertThrowsError(try NFKMLXRFDetr.save(net, labels: ["ship"], toDirectory: directory))
        try NFKMLXRFDetr.save(net, labels: labels, toDirectory: directory)
        let file = directory.appendingPathComponent("model.safetensors")
        let backend = try XCTUnwrap(NFKMLXRFDetr.backend(variant: .nano, weightsURL: file, labels: nil) as? NFKMLXRFDetrBackend)
        XCTAssertEqual(backend.labels, labels)

        let again = try NFKMLXRFDetr.network(variant: .nano, classCount: 3, weightsURL: file)
        let saved = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, value) in again.parameters().flattened() {
            XCTAssertEqual(gap(value, try XCTUnwrap(saved[key])), 0, key)
        }

        let segmentation = try NFKMLXRFDetrSegmentation.network(variant: .nano, classCount: 3, weightsURL: nil)
        try NFKMLXRFDetrSegmentation.save(segmentation, labels: labels, toDirectory: masked)
        let reloaded = try NFKMLXRFDetrSegmentation.backend(
            variant: .nano, weightsURL: masked.appendingPathComponent("model.safetensors"), labels: nil)
        XCTAssertEqual((reloaded as? NFKMLXRFDetrSegmentationBackend)?.labels, labels)
    }

    func testASaveKeepsAnotherModelsConfiguration() throws {
        try requireMLXRuntime()
        let directory = try scratchDirectory(), config = directory.appendingPathComponent("config.json")
        try Data(#"{"model_type": "rf_detr"}"#.utf8).write(to: config)
        XCTAssertThrowsError(try NFKMLXRFDetr.requireWritable(directory))
        XCTAssertThrowsError(try NFKMLXRFDetrFineTuning.fineTune(
            variant: .nano, weightsURL: nil, images: [NFKMLXBackendTestSupport.solidImage(width: 8, height: 8)],
            detections: [[]], classNames: ["ship"], options: NFKMLXRFDetrFineTuneOptions(), outputDirectoryURL: directory))
        try Data(#"{"id2label": {"0": "ship"}}"#.utf8).write(to: config)
        XCTAssertNoThrow(try NFKMLXRFDetr.requireWritable(directory))
    }

    func testTheReleasedNanoLearnsAnObject() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_VAL_RFDETR_NANO"] else { throw XCTSkip("set IK_VAL_RFDETR_NANO") }
        var file = URL(fileURLWithPath: path)
        if file.pathExtension != "safetensors" {
            file.appendPathComponent("model.safetensors")
        }
        let net = try NFKMLXRFDetr.network(variant: .nano, classCount: 2, weightsURL: file)
        let batch = example(net.config, masks: false), steps = 20
        let losses = try NFKMLXRFDetr.fineTune(net, batches: { _ in batch }, steps: steps, averagesWeights: false, seed: 0)
        XCTAssertLessThan(losses[steps - 1], losses[0] * 0.5)
        let directory = try scratchDirectory()
        try NFKMLXRFDetr.save(net, labels: ["background", "panel"], toDirectory: directory)
        let saved = directory.appendingPathComponent("model.safetensors")
        let backend = try NFKMLXRFDetr.backend(variant: .nano, weightsURL: saved, labels: nil)
        let image = try NFKMLXImageBridge.cgImage(from: batch.images[0], options: NFKMLXImageOptions())
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: image]))
        let detections = try XCTUnwrap(result.output(forKey: NFKOutputDetections) as? [NFKDetection])
        let best = try XCTUnwrap(detections.max { $0.confidence < $1.confidence })
        XCTAssertEqual(best.label, "panel")
        XCTAssertEqual(best.boundingBox.midX, 0.5, accuracy: 0.05)
        XCTAssertEqual(best.boundingBox.width, 0.5, accuracy: 0.05)
        print("VALIDATION rf-detr-nano fine-tune: loss \(losses[0]) → \(losses[steps - 1]), best \(best.confidence) at "
              + "\(best.boundingBox)")
    }
}
